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

const CARBON_DIOXIDE: &str = "124-38-9";
const NITROGEN: &str = "7727-37-9";
const NITROGEN_FRACTION: std::ops::RangeInclusive<f64> = 0.0..=0.1;

struct DenseCarbonDioxide {
    model: Model,
    carries_nitrogen: bool,
}

#[repr(C)]
pub struct PipeState {
    pressure: f64,
    temperature: f64,
    density: f64,
    internal_energy: f64,
    enthalpy: f64,
    sound_speed: f64,
}

impl DenseCarbonDioxide {
    fn open(parameters: &str) -> Option<Self> {
        let input: MixtureInput = serde_json::from_str(parameters).ok()?;
        let cas: Vec<Option<&str>> = input
            .pure
            .iter()
            .map(|record| record.identifier.cas.as_deref())
            .collect();
        let carries_nitrogen = match cas.as_slice() {
            [Some(CARBON_DIOXIDE)] => false,
            [Some(CARBON_DIOXIDE), Some(NITROGEN)] => true,
            _ => return None,
        };
        let fitted_pair = input.binary.iter().any(|record| {
            let pair = [record.id1.cas.as_deref(), record.id2.cas.as_deref()];
            record.model_record.is_some()
                && pair.contains(&Some(CARBON_DIOXIDE))
                && pair.contains(&Some(NITROGEN))
        });
        if carries_nitrogen && !fitted_pair {
            return None;
        }
        Some(Self {
            model: Model::from_json(parameters).ok()?,
            carries_nitrogen,
        })
    }

    fn moles(&self, nitrogen: f64) -> Option<DVector<f64>> {
        if !NITROGEN_FRACTION.contains(&nitrogen) {
            return None;
        }
        if self.carries_nitrogen {
            Some(DVector::from_vec(vec![1.0 - nitrogen, nitrogen]))
        } else {
            (nitrogen == 0.0).then(|| DVector::from_element(1, 1.0))
        }
    }

    fn molar_mass(&self, moles: &DVector<f64>) -> f64 {
        moles
            .iter()
            .zip(&self.model.molar_masses)
            .map(|(x, m)| x * m)
            .sum()
    }

    fn properties(&self, state: &FeosState, mass: f64) -> Option<PipeState> {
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

    fn pt(&self, pressure: f64, temperature: f64, nitrogen: f64) -> Option<PipeState> {
        if !PRESSURE_PA.contains(&pressure) || !TEMPERATURE_K.contains(&temperature) {
            return None;
        }
        let moles = self.moles(nitrogen)?;
        let state = self.model.state(temperature, pressure, &moles, None).ok()?;
        self.properties(&state, self.molar_mass(&moles))
    }

    fn du(&self, density: f64, energy: f64, nitrogen: f64) -> Option<PipeState> {
        if !DENSITY_KG_M3.contains(&density) || !energy.is_finite() {
            return None;
        }
        let moles = self.moles(nitrogen)?;
        let mass = self.molar_mass(&moles);
        let state = State::new_nvu(
            &&self.model.eos,
            (mass / density) * METER.powi::<3>(),
            (energy * mass) * JOULE / MOL,
            moles * MOL,
            Some(TEMPERATURE_K.start().midpoint(*TEMPERATURE_K.end()) * KELVIN),
        )
        .ok()?;
        let recovered = self.properties(&state, mass)?;
        let stable = self.pt(recovered.pressure, recovered.temperature, nitrogen)?;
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
        .and_then(DenseCarbonDioxide::open)
        .map_or(std::ptr::null_mut(), |model| {
            Box::into_raw(Box::new(model)).cast()
        })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn parterre_feos_pipe_close(model: *mut std::ffi::c_void) {
    if !model.is_null() {
        // SAFETY: the caller transfers the still-owned handle returned by parterre_feos_pipe_open.
        drop(unsafe { Box::from_raw(model.cast::<DenseCarbonDioxide>()) });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn parterre_feos_pipe_pt(
    model: *const std::ffi::c_void,
    pressure: f64,
    temperature: f64,
    nitrogen: f64,
    output: *mut PipeState,
) -> bool {
    // SAFETY: the caller supplies an open model and writable output or a null pointer.
    unsafe {
        evaluate(model, output, |model| {
            model.pt(pressure, temperature, nitrogen)
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn parterre_feos_pipe_du(
    model: *const std::ffi::c_void,
    density: f64,
    energy: f64,
    nitrogen: f64,
    output: *mut PipeState,
) -> bool {
    // SAFETY: the caller supplies an open model and writable output or a null pointer.
    unsafe { evaluate(model, output, |model| model.du(density, energy, nitrogen)) }
}

unsafe fn evaluate(
    model: *const std::ffi::c_void,
    output: *mut PipeState,
    solve: impl FnOnce(&DenseCarbonDioxide) -> Option<PipeState>,
) -> bool {
    // SAFETY: the caller keeps the nonnull model alive throughout this call.
    let Some(state) = (unsafe { model.cast::<DenseCarbonDioxide>().as_ref() }).and_then(solve)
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

    const MIXTURE: &str = r#"{
        "pure": [{"identifier":{"cas":"124-38-9"}, "molarweight":44.0095,
                   "m":2.53096,"sigma":2.57855,"epsilon_k":153.31864},
                 {"identifier":{"cas":"7727-37-9"}, "molarweight":28.0134,
                   "m":1.23831,"sigma":3.30009,"epsilon_k":89.41358,
                   "association_sites":[{"nb":2}]}],
        "binary": [{"id1":{"cas":"124-38-9"},"id2":{"cas":"7727-37-9"},"k_ij":-0.0054}],
        "ideal_gas": [{"DIPPR107":[29264.390275463145,33845.60160000982,
                                   1297.0495219776558,23386.216714044287,
                                   550.6624296314397]},
                      {"DIPPR107":[27793.878903839046,10976.139900805976,
                                   1934.0352953873492,3084.612339099135,
                                   319.2439919231534]}]
    }"#;

    fn assert_round_trip(
        model: &DenseCarbonDioxide,
        pressure: f64,
        temperature: f64,
        nitrogen: f64,
    ) {
        let initial = model.pt(pressure, temperature, nitrogen).unwrap();
        let recovered = model
            .du(initial.density, initial.internal_energy, nitrogen)
            .unwrap();
        assert!((recovered.pressure - pressure).abs() < 1.0);
        assert!((recovered.temperature - temperature).abs() < 1e-5);
        assert!((recovered.density - initial.density).abs() < 1e-6);
        assert!((recovered.enthalpy - initial.enthalpy).abs() < 1e-2);
        assert!(
            (recovered.enthalpy - recovered.internal_energy - pressure / recovered.density).abs()
                < 1e-2
        );
        assert!(recovered.sound_speed > 100.0);
    }

    #[test]
    fn recovers_the_dense_co2_state_in_conserved_coordinates() {
        let model = DenseCarbonDioxide::open(PARAMETERS).unwrap();
        for (pressure, temperature) in [
            (12e6, 288.15),
            (14e6, 295.0),
            (17e6, 299.0),
            (10e6, 288.15),
            (18e6, 295.0),
            (12e6, 285.0),
            (12e6, 300.0),
        ] {
            assert_round_trip(&model, pressure, temperature, 0.0);
        }
    }

    #[test]
    fn recovers_dense_co2_with_nitrogen_in_conserved_coordinates() {
        let model = DenseCarbonDioxide::open(MIXTURE).unwrap();
        for (pressure, temperature, nitrogen) in [
            (12e6, 288.15, 0.02),
            (15e6, 295.0, 0.05),
            (18e6, 300.0, 0.1),
            (10e6, 285.0, 0.1),
            (14e6, 290.0, 0.0),
        ] {
            assert_round_trip(&model, pressure, temperature, nitrogen);
        }
        let pure = DenseCarbonDioxide::open(PARAMETERS).unwrap();
        let without = pure.pt(14e6, 290.0, 0.0).unwrap();
        let with = model.pt(14e6, 290.0, 0.0).unwrap();
        assert!((with.density - without.density).abs() < 1e-9 * without.density);
        assert!(model.pt(14e6, 290.0, 0.05).unwrap().density < without.density);
    }

    #[test]
    fn the_qualified_window_holds_one_stable_phase_up_to_ten_percent_nitrogen() {
        let model = DenseCarbonDioxide::open(MIXTURE).unwrap();
        let split = model
            .model
            .state(290.0, 8e6, &model.moles(0.1).unwrap(), None)
            .unwrap();
        assert!(!split.is_stable(crate::options()).unwrap());
        for temperature in (0..=15).map(|step| 285.0 + step as f64) {
            for pressure in (0..=16).map(|step| 10e6 + 0.5e6 * step as f64) {
                for nitrogen in (0..=10).map(|step| 0.01 * step as f64) {
                    let moles = model.moles(nitrogen).unwrap();
                    let state = model
                        .model
                        .state(temperature, pressure, &moles, None)
                        .unwrap();
                    assert!(
                        state.is_stable(crate::options()).unwrap(),
                        "{nitrogen} N2 splits at {temperature} K and {pressure} Pa"
                    );
                }
            }
        }
    }

    #[test]
    fn refuses_unqualified_compositions_and_recovery_states() {
        assert!(DenseCarbonDioxide::open(&PARAMETERS.replace("124-38-9", "7727-37-9")).is_none());
        let unfitted = MIXTURE.replace(
            r#"{"id1":{"cas":"124-38-9"},"id2":{"cas":"7727-37-9"},"k_ij":-0.0054}"#,
            "",
        );
        assert!(DenseCarbonDioxide::open(&unfitted).is_none());
        for without_kij in [r#""k_ij":null"#, r#""association_sites":[]"#] {
            assert!(
                DenseCarbonDioxide::open(&MIXTURE.replace(r#""k_ij":-0.0054"#, without_kij))
                    .is_none()
            );
        }
        let model = DenseCarbonDioxide::open(PARAMETERS).unwrap();
        assert!(model.pt(14e6, 290.0, 0.02).is_none());
        assert!(model.pt(9e6, 290.0, 0.0).is_none());
        assert!(model.pt(10e6 - 0.01, 290.0, 0.0).is_none());
        assert!(model.pt(12e6, 301.0, 0.0).is_none());
        assert!(model.du(500.0, 0.0, 0.0).is_none());
        assert!(model.du(880.0, f64::NAN, 0.0).is_none());
        assert!(model.du(880.0, 1e6, 0.0).is_none());
        let mixture = DenseCarbonDioxide::open(MIXTURE).unwrap();
        assert!(mixture.pt(14e6, 290.0, 0.11).is_none());
        assert!(mixture.pt(14e6, 290.0, -0.01).is_none());
    }
}
