use super::{Contributions, DVector, FeosState, MixtureInput, Model, State};
use quantity::{JOULE, KELVIN, METER, MOL, PASCAL, SECOND};

const TEMPERATURE_K: std::ops::RangeInclusive<f64> = 285.0..=300.0;
const PRESSURE_PA: std::ops::RangeInclusive<f64> = 10e6..=18e6;
const DENSITY_KG_M3: std::ops::RangeInclusive<f64> = 650.0..=1050.0;

fn within_solver_roundoff(
    value: f64,
    range: &std::ops::RangeInclusive<f64>,
    tolerance: f64,
) -> Option<f64> {
    (*range.start() - tolerance..=*range.end() + tolerance)
        .contains(&value)
        .then(|| value.clamp(*range.start(), *range.end()))
}

struct PureCarbonDioxide(Model);

#[repr(C)]
pub struct PipeState {
    pressure: f64,
    temperature: f64,
    density: f64,
    internal_energy: f64,
    enthalpy: f64,
    sound_speed: f64,
}

impl PureCarbonDioxide {
    fn open(parameters: &str) -> Option<Self> {
        let input: MixtureInput = serde_json::from_str(parameters).ok()?;
        let [record] = input.pure.as_slice() else {
            return None;
        };
        if record.identifier.cas.as_deref() != Some("124-38-9") {
            return None;
        }
        Some(Self(Model::from_json(parameters).ok()?))
    }

    fn properties(&self, state: &FeosState) -> Option<PipeState> {
        let mass = self.0.molar_masses[0];
        let result = PipeState {
            pressure: within_solver_roundoff(
                state.pressure(Contributions::Total).convert_to(PASCAL),
                &PRESSURE_PA,
                0.1,
            )?,
            temperature: within_solver_roundoff(
                state.temperature.convert_to(KELVIN),
                &TEMPERATURE_K,
                1e-6,
            )?,
            density: within_solver_roundoff(
                state.density.convert_to(MOL / METER.powi::<3>()) * mass,
                &DENSITY_KG_M3,
                1e-6,
            )?,
            internal_energy: state
                .molar_internal_energy(Contributions::Total)
                .convert_to(JOULE / MOL)
                / mass,
            enthalpy: state
                .molar_enthalpy(Contributions::Total)
                .convert_to(JOULE / MOL)
                / mass,
            sound_speed: state.speed_of_sound().convert_to(METER / SECOND),
        };
        (result.internal_energy.is_finite()
            && result.enthalpy.is_finite()
            && result.sound_speed.is_finite()
            && result.sound_speed > 0.0)
            .then_some(result)
    }

    fn pt(&self, pressure: f64, temperature: f64) -> Option<PipeState> {
        if !PRESSURE_PA.contains(&pressure) || !TEMPERATURE_K.contains(&temperature) {
            return None;
        }
        let state = self
            .0
            .state(temperature, pressure, &DVector::from_element(1, 1.0), None)
            .ok()?;
        self.properties(&state)
    }

    fn du(&self, density: f64, energy: f64) -> Option<PipeState> {
        if !DENSITY_KG_M3.contains(&density) || !energy.is_finite() {
            return None;
        }
        let mass = self.0.molar_masses[0];
        let state = State::new_nvu(
            &&self.0.eos,
            (mass / density) * METER.powi::<3>(),
            (energy * mass) * JOULE / MOL,
            DVector::from_element(1, 1.0) * MOL,
            Some(TEMPERATURE_K.start().midpoint(*TEMPERATURE_K.end()) * KELVIN),
        )
        .ok()?;
        let recovered = self.properties(&state)?;
        let stable = self.pt(recovered.pressure, recovered.temperature)?;
        ((stable.density - density).abs() <= 1e-6 * density
            && (recovered.internal_energy - energy).abs() <= 1e-3)
            .then_some(recovered)
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn parterre_feos_pipe_open(
    parameters: *const u8,
    length: usize,
) -> *mut std::ffi::c_void {
    if parameters.is_null() {
        return std::ptr::null_mut();
    }
    // SAFETY: the caller supplies length readable bytes for the duration of this call.
    let bytes = unsafe { std::slice::from_raw_parts(parameters, length) };
    std::str::from_utf8(bytes)
        .ok()
        .and_then(PureCarbonDioxide::open)
        .map_or(std::ptr::null_mut(), |model| {
            Box::into_raw(Box::new(model)).cast()
        })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn parterre_feos_pipe_close(model: *mut std::ffi::c_void) {
    if !model.is_null() {
        // SAFETY: the caller transfers the still-owned handle returned by parterre_feos_pipe_open.
        drop(unsafe { Box::from_raw(model.cast::<PureCarbonDioxide>()) });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn parterre_feos_pipe_pt(
    model: *const std::ffi::c_void,
    pressure: f64,
    temperature: f64,
    output: *mut PipeState,
) -> bool {
    // SAFETY: the caller supplies an open model and writable output or a null pointer.
    unsafe { evaluate(model, output, |model| model.pt(pressure, temperature)) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn parterre_feos_pipe_du(
    model: *const std::ffi::c_void,
    density: f64,
    energy: f64,
    output: *mut PipeState,
) -> bool {
    // SAFETY: the caller supplies an open model and writable output or a null pointer.
    unsafe { evaluate(model, output, |model| model.du(density, energy)) }
}

unsafe fn evaluate(
    model: *const std::ffi::c_void,
    output: *mut PipeState,
    solve: impl FnOnce(&PureCarbonDioxide) -> Option<PipeState>,
) -> bool {
    // SAFETY: the caller keeps the nonnull model alive throughout this call.
    let Some(state) = (unsafe { model.cast::<PureCarbonDioxide>().as_ref() }).and_then(solve)
    else {
        return false;
    };
    if output.is_null() {
        return false;
    }
    // SAFETY: the caller supplies writable storage for one PipeState.
    unsafe { output.write(state) };
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    const PARAMETERS: &str = r#"{
        "pure": [{"identifier":{"cas":"124-38-9"}, "molarweight":44.0095,
                   "m":2.53096,"sigma":2.57855,"epsilon_k":153.31864}],
        "ideal_gas": [{"DIPPR107":[29264.390275463145,33845.60160000982,
                                   1297.0495219776558,23386.216714044287,
                                   550.6624296314397]}]
    }"#;

    #[test]
    fn recovers_the_dense_co2_state_in_conserved_coordinates() {
        let model = PureCarbonDioxide::open(PARAMETERS).unwrap();
        for (pressure, temperature) in [
            (12e6, 288.15),
            (14e6, 295.0),
            (17e6, 299.0),
            (10e6, 288.15),
            (18e6, 295.0),
            (12e6, 285.0),
            (12e6, 300.0),
        ] {
            let initial = model.pt(pressure, temperature).unwrap();
            let recovered = model.du(initial.density, initial.internal_energy).unwrap();
            assert!((recovered.pressure - pressure).abs() < 1.0);
            assert!((recovered.temperature - temperature).abs() < 1e-5);
            assert!((recovered.density - initial.density).abs() < 1e-6);
            assert!((recovered.enthalpy - initial.enthalpy).abs() < 1e-2);
            assert!(
                (recovered.enthalpy - recovered.internal_energy - pressure / recovered.density)
                    .abs()
                    < 1e-2
            );
            assert!(recovered.sound_speed > 100.0);
        }
    }

    #[test]
    fn refuses_unqualified_compositions_and_recovery_states() {
        assert!(PureCarbonDioxide::open(&PARAMETERS.replace("124-38-9", "7727-37-9")).is_none());
        let model = PureCarbonDioxide::open(PARAMETERS).unwrap();
        assert!(model.pt(9e6, 290.0).is_none());
        assert!(model.pt(10e6 - 0.01, 290.0).is_none());
        assert!(model.pt(12e6, 301.0).is_none());
        assert!(model.du(500.0, 0.0).is_none());
        assert!(model.du(880.0, f64::NAN).is_none());
        assert!(model.du(880.0, 1e6).is_none());
    }
}
