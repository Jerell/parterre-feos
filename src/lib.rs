//! Spike for issue #424: FeOs PC-SAFT behind a narrow WebAssembly boundary.
//!
//! The boundary accepts parameter records and SI inputs and returns JSON with
//! SI values. It exposes no FeOs types. The three-phase step is Parterre-owned
//! code: FeOs supplies stability analysis, two-phase flashes and fugacities.

use feos::ideal_gas::Dippr;
use feos::pcsaft::{PcSaft, PcSaftAssociationRecord, PcSaftBinaryRecord, PcSaftRecord};
use feos_core::parameter::{BinaryRecord, Identifier, IdentifierOption, Parameters, PureRecord};
use feos_core::{
    Contributions, DensityInitialization, EquationOfState, FeosError, PhaseEquilibrium,
    ReferenceSystem, SolverOptions, State,
};
use nalgebra::{DVector, Matrix2, Vector2};
use quantity::{Density, JOULE, KELVIN, METER, MOL, PASCAL};
use serde::{Deserialize, Serialize};
use wasm_bindgen::prelude::*;

type Eos = EquationOfState<Vec<Dippr>, PcSaft>;
type FeosState<'a> = State<&'a Eos>;

const TRIVIAL_COMPOSITION: f64 = 1e-6;
const DENSE_GAS_RATIO: f64 = 0.5;
const PH_STEP: f64 = 5.0;
const FEED_RETRY_LIMIT: usize = 512;
const PH_HINT_RETRY_LIMIT: usize = 256;

#[derive(Deserialize)]
struct MixtureInput {
    pure: Vec<PureRecord<PcSaftRecord, PcSaftAssociationRecord>>,
    #[serde(default)]
    binary: Vec<BinaryRecord<Identifier, PcSaftBinaryRecord, PcSaftAssociationRecord>>,
    /// One DIPPR ideal-gas heat-capacity record per pure component, in order.
    ideal_gas: Vec<Dippr>,
}

#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct PhaseOutput {
    pub kind: &'static str,
    pub fraction: f64,
    pub mole_fractions: Vec<f64>,
    pub molar_density: f64,
    pub mass_density: f64,
    pub molar_enthalpy: f64,
    pub molar_entropy: f64,
    pub molar_mass: f64,
    pub phase_identification: f64,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct FlashOutput {
    pub temperature: f64,
    pub pressure: f64,
    pub molar_enthalpy: f64,
    pub molar_entropy: f64,
    pub method: &'static str,
    /// Liquid phases of the reported result that are still unstable.
    pub unresolved_instability: bool,
    pub phases: Vec<PhaseOutput>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct StabilityOutput {
    pub stable: bool,
    pub feed_kind: &'static str,
    pub candidates: Vec<PhaseOutput>,
}

pub struct Model {
    eos: Eos,
    molar_masses: Vec<f64>,
}

fn options() -> SolverOptions {
    SolverOptions::default()
}

fn err<E: std::fmt::Display>(e: E) -> String {
    e.to_string()
}

impl Model {
    pub fn from_json(json: &str) -> Result<Self, String> {
        let input: MixtureInput = serde_json::from_str(json).map_err(err)?;
        if input.pure.is_empty() || input.pure.len() != input.ideal_gas.len() {
            return Err("Each pure record needs one ideal-gas record.".into());
        }
        let molar_masses = input.pure.iter().map(|r| r.molarweight * 1e-3).collect();
        let parameters: Parameters<PcSaftRecord, PcSaftBinaryRecord, PcSaftAssociationRecord> =
            Parameters::from_records(input.pure, input.binary, IdentifierOption::Cas)
                .map_err(err)?;
        let eos = EquationOfState::new(input.ideal_gas, PcSaft::new(parameters));
        Ok(Self { eos, molar_masses })
    }

    pub fn components(&self) -> usize {
        self.molar_masses.len()
    }

    fn feed(&self, z: &[f64]) -> Result<DVector<f64>, String> {
        if z.len() != self.components() || z.iter().any(|x| !x.is_finite() || *x < 0.0) {
            return Err("Composition must have one nonnegative fraction per component.".into());
        }
        let total: f64 = z.iter().sum();
        if total <= 0.0 {
            return Err("Composition is empty.".into());
        }
        Ok(DVector::from_iterator(z.len(), z.iter().map(|x| x / total)))
    }

    fn phase(&self, state: &FeosState, fraction: f64) -> Result<PhaseOutput, String> {
        let x = &state.molefracs;
        let molar_mass: f64 = x.iter().zip(&self.molar_masses).map(|(x, m)| x * m).sum();
        let molar_density = state.density.convert_to(MOL / METER.powi::<3>());
        let identification = phase_identification(state)?;
        Ok(PhaseOutput {
            kind: if identification > 1.0 {
                "liquid"
            } else {
                "vapour"
            },
            fraction,
            mole_fractions: x.iter().copied().collect(),
            molar_density,
            mass_density: molar_density * molar_mass,
            molar_enthalpy: state
                .molar_enthalpy(Contributions::Total)
                .convert_to(JOULE / MOL),
            molar_entropy: state
                .molar_entropy(Contributions::Total)
                .convert_to(JOULE / MOL / KELVIN),
            molar_mass,
            phase_identification: identification,
        })
    }

    fn output(
        &self,
        temperature: f64,
        pressure: f64,
        method: &'static str,
        states: &[(f64, FeosState)],
    ) -> Result<FlashOutput, String> {
        let mut phases = states
            .iter()
            .map(|(beta, s)| self.phase(s, *beta))
            .collect::<Result<Vec<_>, _>>()?;
        // A dense supercritical gas can be liquid-like by the identification
        // parameter. When no phase is gas-like, the lightest phase is the
        // vapour if it is less than half as dense as the next phase.
        phases.sort_by(|a, b| a.mass_density.total_cmp(&b.mass_density));
        if phases.len() > 1
            && phases.iter().all(|p| p.kind == "liquid")
            && phases[0].mass_density < DENSE_GAS_RATIO * phases[1].mass_density
        {
            phases[0].kind = "vapour";
        }
        // Vapour first, then liquids by increasing mass density.
        phases.sort_by(|a, b| {
            (a.kind == "liquid")
                .cmp(&(b.kind == "liquid"))
                .then(a.mass_density.total_cmp(&b.mass_density))
        });
        let present: Vec<&FeosState> = states.iter().map(|(_, s)| s).collect();
        let mut unresolved_instability = false;
        for (_, s) in states {
            unresolved_instability |= !new_phases(s, &present)?.is_empty();
        }
        Ok(FlashOutput {
            temperature,
            pressure,
            molar_enthalpy: phases.iter().map(|p| p.fraction * p.molar_enthalpy).sum(),
            molar_entropy: phases.iter().map(|p| p.fraction * p.molar_entropy).sum(),
            method,
            unresolved_instability,
            phases,
        })
    }

    fn state<'a>(
        &'a self,
        t: f64,
        p: f64,
        x: &DVector<f64>,
        init: Option<DensityInitialization>,
    ) -> Result<FeosState<'a>, String> {
        State::new_npt(&&self.eos, t * KELVIN, p * PASCAL, x, init).map_err(err)
    }

    /// Stability analysis of a feed at T and P. Candidates are trial phases
    /// with negative tangent-plane distance.
    pub fn stability(&self, t: f64, p: f64, z: &[f64]) -> Result<StabilityOutput, String> {
        let z = self.feed(z)?;
        let feed = self.state(t, p, &z, None)?;
        let mut candidates = feed.stability_analysis(options()).or_else(|e| {
            retry_witness(&feed, &e, FEED_RETRY_LIMIT)
                .ok()
                .flatten()
                .map(|c| vec![c])
                .ok_or_else(|| err(e))
        })?;
        if candidates.is_empty()
            && let Some(trial) = nearby_binary_phase(&feed, &[])?
        {
            candidates.push(trial);
        }
        Ok(StabilityOutput {
            stable: candidates.is_empty(),
            feed_kind: self.phase(&feed, 1.0)?.kind,
            candidates: candidates
                .iter()
                .map(|s| self.phase(s, 0.0))
                .collect::<Result<_, _>>()?,
        })
    }

    /// Equilibrium phases at T and P, with up to three phases.
    pub fn tp_flash(&self, t: f64, p: f64, z: &[f64]) -> Result<FlashOutput, String> {
        let z = self.feed(z)?;
        let (method, states) = self.tp_states(t, p, &z)?;
        if z.len() == 2 {
            match &states[..] {
                [(_, a)] => check_binary_amounts(a, None)?,
                [(_, a), (_, b)] => check_binary_amounts(a, Some(b))?,
                [_, _, _, ..] => return Err(AMBIGUOUS_AMOUNTS.into()),
                _ => (),
            }
        }
        self.output(t, p, method, &states)
    }

    fn tp_states<'a>(
        &'a self,
        t: f64,
        p: f64,
        z: &DVector<f64>,
    ) -> Result<(&'static str, Vec<(f64, FeosState<'a>)>), String> {
        let feed = self.state(t, p, z, None)?;
        let candidates = match feed.stability_analysis(options()) {
            Ok(candidates) => candidates,
            Err(e) => {
                if let Ok(Some(candidate)) = retry_witness(&feed, &e, FEED_RETRY_LIMIT)
                    && let Some(pair) = multicomponent_substitution(&feed, &candidate)
                    && let Ok(Some(states)) = verified_pair(z, &pair)
                {
                    return Ok(("two-phase", states));
                }
                return Err(err(e));
            }
        };
        if candidates.is_empty() {
            if let Some(trial) = nearby_binary_phase(&feed, &[])? {
                let other = 2.0 * z - &trial.molefracs;
                let companion = self.state(t, p, &other, None)?;
                let states = retry_binary_split(&feed, z, &[trial, companion])?
                    .ok_or("Could not resolve an unstable binary feed.")?;
                return Ok(("two-phase", states));
            }
            return Ok(("single-phase", vec![(1.0, feed)]));
        }
        if z.len() == 2
            && candidates.len() >= 3
            && let Some(states) = retry_binary_split(&feed, z, &candidates)?
        {
            return Ok(("two-phase", states));
        }
        let vle = match feed.tp_flash(None, options(), None) {
            Ok(pair) => pair,
            Err(FeosError::IterationFailed(step)) if step == "rachford_rice" && z.len() == 2 => {
                if let Some(states) = retry_binary_split(&feed, z, &candidates)? {
                    return Ok(("two-phase", states));
                }
                return Err(err(FeosError::IterationFailed(step)));
            }
            Err(FeosError::IterationFailed(step)) if step == "rachford_rice" && z.len() > 2 => {
                if let [candidate] = candidates.as_slice()
                    && let Some(pair) = multicomponent_substitution(&feed, candidate)
                    && let Some(states) = verified_pair(z, &pair)?
                {
                    return Ok(("two-phase", states));
                }
                return Err(err(FeosError::IterationFailed(step)));
            }
            Err(e) => return Err(err(e)),
        };
        let beta = vle.vapor_phase_fraction();
        let two = vec![
            (beta, vle.vapor().clone()),
            (1.0 - beta, vle.liquid().clone()),
        ];
        if distinct(&two[0].1, &two[1].1) {
            if let Some(states) = self.resolve_unstable_pair(t, p, z, &feed, &two, &candidates)? {
                let method = if states.len() == 3 {
                    "three-phase"
                } else {
                    "two-phase"
                };
                return Ok((method, states));
            }
            if z.len() == 2
                && !fugacities_match(z, vle.vapor(), vle.liquid())
                && let Some(states) = refine_binary_split(&feed, vle.vapor(), vle.liquid())
            {
                return Ok(("two-phase", states));
            }
            return Ok(("two-phase", two));
        }
        Err("Two-phase flash collapsed to a trivial solution.".into())
    }

    /// Parterre-owned three-phase step. When either phase of a two-phase result
    /// is unstable, split that phase with a FeOs two-phase flash and converge
    /// all three phases together by successive substitution on fugacities with
    /// a two-unknown Rachford-Rice solve.
    fn resolve_unstable_pair<'a>(
        &'a self,
        t: f64,
        p: f64,
        z: &DVector<f64>,
        feed: &FeosState<'a>,
        two: &[(f64, FeosState<'a>)],
        candidates: &[FeosState<'a>],
    ) -> Result<Option<Vec<(f64, FeosState<'a>)>>, String> {
        let present: Vec<&FeosState> = two.iter().map(|(_, s)| s).collect();
        let mut alternatives = Vec::new();
        let mut seeds = Vec::new();
        for (k, (beta_k, phase)) in two.iter().enumerate() {
            let witnesses = new_phases(phase, &present)?;
            if witnesses.is_empty() {
                continue;
            }
            alternatives.extend(witnesses);
            let split = self
                .state(
                    t,
                    p,
                    &phase.molefracs,
                    Some(DensityInitialization::InitialDensity(phase.density)),
                )?
                .tp_flash(None, options(), None);
            let Ok(split) = split else { continue };
            if !distinct(split.vapor(), split.liquid()) {
                continue;
            }
            let gamma = split.vapor_phase_fraction();
            let (_, other) = &two[1 - k];
            let initial = vec![
                (two[1 - k].0, other.clone()),
                (beta_k * gamma, split.vapor().clone()),
                (beta_k * (1.0 - gamma), split.liquid().clone()),
            ];
            if let Some(result) = self.converge_three_phase(t, p, z, initial)? {
                return Ok(Some(result));
            }
            // The trial vapour can replace a liquid instead of coexisting with both.
            // Reflash the full feed because the split only balances its parent phase.
            seeds.push(PhaseEquilibrium::with_vapor_phase_fraction(
                split.vapor().clone(),
                other.clone(),
                beta_k * gamma,
                None,
            ));
        }
        for seed in seeds {
            if let Ok(pair) = feed.tp_flash(Some(&seed), options().tol(1e-11), None)
                && let Some(states) = verified_pair(z, &pair)?
            {
                return Ok(Some(states));
            }
        }
        if !alternatives.is_empty() {
            if z.len() == 2 {
                let mut starts = candidates.to_vec();
                starts.extend(two.iter().map(|(_, phase)| phase.clone()));
                for witness in alternatives {
                    if starts.iter().all(|s| distinct(s, &witness)) {
                        starts.push(witness);
                    }
                }
                if let Some(states) = retry_binary_split(feed, z, &starts)? {
                    return Ok(Some(states));
                }
            }
            if z.len() > 2
                && candidates.len() == 1
                && let Ok(pair) = feed.tp_flash(None, options().tol(1e-11), None)
                && lower_gibbs(
                    feed,
                    pair.vapor(),
                    pair.liquid(),
                    pair.vapor_phase_fraction(),
                )
                && (0..2).any(|i| {
                    !distinct(pair.vapor(), present[i]) && !distinct(pair.liquid(), present[1 - i])
                })
                && let Some(states) = verified_pair(z, &pair)?
            {
                return Ok(Some(states));
            }
            return Err("Three-phase flash did not resolve an unstable phase.".into());
        }
        Ok(None)
    }

    fn converge_three_phase<'a>(
        &'a self,
        t: f64,
        p: f64,
        z: &DVector<f64>,
        mut phases: Vec<(f64, FeosState<'a>)>,
    ) -> Result<Option<Vec<(f64, FeosState<'a>)>>, String> {
        let n = z.len();
        for _ in 0..500 {
            // Reference phase: the most abundant one.
            let r = (0..3)
                .max_by(|&a, &b| phases[a].0.total_cmp(&phases[b].0))
                .unwrap_or(0);
            let others: Vec<usize> = (0..3).filter(|&k| k != r).collect();
            let ln_phi: Vec<DVector<f64>> = phases.iter().map(|(_, s)| s.ln_phi()).collect();
            let k: Vec<DVector<f64>> = others
                .iter()
                .map(|&o| (&ln_phi[r] - &ln_phi[o]).map(f64::exp))
                .collect();
            let betas = Vector2::new(phases[others[0]].0, phases[others[1]].0);
            let Some(betas) = rachford_rice_2(z, &k, betas) else {
                return Ok(None);
            };
            let denom = DVector::from_fn(n, |i, _| {
                1.0 + betas[0] * (k[0][i] - 1.0) + betas[1] * (k[1][i] - 1.0)
            });
            let x_r = z.component_div(&denom);
            let mut compositions = vec![DVector::zeros(n); 3];
            compositions[r] = x_r.clone();
            compositions[others[0]] = x_r.component_mul(&k[0]);
            compositions[others[1]] = x_r.component_mul(&k[1]);
            let mut next = Vec::with_capacity(3);
            let mut change: f64 = 0.0;
            for (idx, x) in compositions.into_iter().enumerate() {
                let x = &x / x.sum();
                change = change.max((&x - &phases[idx].1.molefracs).amax());
                let beta = match idx {
                    i if i == r => 1.0 - betas[0] - betas[1],
                    i if i == others[0] => betas[0],
                    _ => betas[1],
                };
                let init = DensityInitialization::InitialDensity(phases[idx].1.density);
                next.push((beta, self.state(t, p, &x, Some(init))?));
            }
            phases = next;
            if phases.iter().any(|(b, _)| *b <= 0.0 || *b >= 1.0) {
                return Ok(None);
            }
            if change < 1e-11 {
                let distinct_all = distinct(&phases[0].1, &phases[1].1)
                    && distinct(&phases[0].1, &phases[2].1)
                    && distinct(&phases[1].1, &phases[2].1);
                if !distinct_all {
                    return Ok(None);
                }
                if others
                    .iter()
                    .all(|&o| fugacities_match(z, &phases[o].1, &phases[r].1))
                {
                    return Ok(Some(phases));
                }
            }
        }
        Ok(None)
    }

    /// Pressure/enthalpy flash (molar enthalpy in J/mol). Tries a single-phase
    /// solve, then the FeOs two-phase PH flash started inside the two-phase
    /// region, then a bracketed temperature search over the three-phase TP flash.
    pub fn ph_flash(&self, p: f64, h: f64, z: &[f64], t_guess: f64) -> Result<FlashOutput, String> {
        let z = self.feed(z)?;
        let single = State::new_nph(
            &&self.eos,
            p * PASCAL,
            h * JOULE / MOL,
            &z,
            None,
            Some(t_guess * KELVIN),
        );
        let mut t_hint = t_guess;
        if let Ok(state) = single {
            t_hint = state.temperature.convert_to(KELVIN);
            match state.is_stable(options()) {
                Ok(true) if nearby_binary_phase(&state, &[])?.is_none() => {
                    return self.output(t_hint, p, "single-phase-ph", &[(1.0, state)]);
                }
                Ok(_) => (),
                Err(e) => match retry_witness(&state, &e, PH_HINT_RETRY_LIMIT) {
                    Ok(Some(_)) => return self.ph_bracket(p, h, &z, t_hint, false),
                    Err(FeosError::NotConverged(step)) if step == "stability analysis" => {
                        // Keep each search on one side of the failed temperature.
                        let mut solutions = [t_hint - PH_STEP, t_hint + PH_STEP]
                            .into_iter()
                            .filter(|t| (60.0..=1500.0).contains(t))
                            .filter_map(|t| self.ph_bracket(p, h, &z, t, true).ok());
                        return solutions
                            .next()
                            .filter(|_| solutions.next().is_none())
                            .ok_or_else(|| err(e));
                    }
                    _ => return Err(err(e)),
                },
            }
            let vle = PhaseEquilibrium::ph_flash(
                &&self.eos,
                p * PASCAL,
                h * JOULE / MOL,
                &z,
                state.temperature,
                options(),
            );
            if let Ok(vle) = vle {
                let beta = vle.vapor_phase_fraction();
                let t = vle.vapor().temperature.convert_to(KELVIN);
                let states = vec![
                    (beta, vle.vapor().clone()),
                    (1.0 - beta, vle.liquid().clone()),
                ];
                let out = self.output(t, p, "feos-ph-flash", &states)?;
                if (0.0..=1.0).contains(&beta) && !out.unresolved_instability {
                    return Ok(out);
                }
                t_hint = t;
            }
        }
        self.ph_bracket(p, h, &z, t_hint, false)
    }

    fn ph_bracket(
        &self,
        p: f64,
        h: f64,
        z: &DVector<f64>,
        t_hint: f64,
        local_pair: bool,
    ) -> Result<FlashOutput, String> {
        let residual = |t: f64| -> Result<f64, String> {
            let (_, states) = self.tp_states(t, p, z)?;
            if local_pair {
                let [(beta, a), (_, b)] = states.as_slice() else {
                    return Err("PH trial did not produce two phases.".into());
                };
                if !stable_pair(z, a, b, *beta)?
                    || !lower_gibbs(&self.state(t, p, z, None)?, a, b, *beta)
                {
                    return Err("Could not verify both phases of the PH trial.".into());
                }
            }
            let enthalpy: f64 = states
                .iter()
                .map(|(beta, s)| {
                    beta * s
                        .molar_enthalpy(Contributions::Total)
                        .convert_to(JOULE / MOL)
                })
                .sum();
            Ok(enthalpy - h)
        };
        let (mut lo, mut hi) = (t_hint.clamp(60.0, 1500.0), t_hint.clamp(60.0, 1500.0));
        let mut f_lo = residual(lo)?;
        let mut f_hi = f_lo;
        if local_pair {
            if f_lo > 0. {
                lo -= PH_STEP * 0.5;
                f_lo = residual(lo)?;
            } else {
                hi += PH_STEP * 0.5;
                f_hi = residual(hi)?;
            }
            if !(f_lo.is_finite() && f_hi.is_finite() && f_lo <= 0. && f_hi >= 0.) {
                return Err("No local PH bracket clear of the failed stability trial.".into());
            }
        }
        let mut step = PH_STEP;
        while f_lo > 0.0 {
            lo = (lo - step).max(50.0);
            f_lo = residual(lo)?;
            step *= 2.0;
            if lo <= 50.0 && f_lo > 0.0 {
                return Err("Enthalpy lies below the searched temperature range.".into());
            }
        }
        step = PH_STEP;
        while f_hi < 0.0 {
            hi = (hi + step).min(2000.0);
            f_hi = residual(hi)?;
            step *= 2.0;
            if hi >= 2000.0 && f_hi < 0.0 {
                return Err("Enthalpy lies above the searched temperature range.".into());
            }
        }
        // Local searches need the unscaled endpoint residuals to check monotonicity.
        let mut side = 0;
        for _ in 0..200 {
            let t = if (hi - lo) < 1e-9 {
                0.5 * (lo + hi)
            } else {
                (lo * f_hi - hi * f_lo) / (f_hi - f_lo)
            };
            if local_pair && !(lo..=hi).contains(&t) {
                return Err("PH trial left its local bracket.".into());
            }
            let f = residual(t)?;
            if local_pair && !(f_lo..=f_hi).contains(&f) {
                return Err("Enthalpy reversed within the PH interval.".into());
            }
            if f.abs() >= 1e-6 && lo.next_up() >= hi {
                return Err(format!(
                    "Enthalpy {h} J/mol lies in a jump of h(T) at {t} K; no single temperature state has it."
                ));
            }
            if f.abs() < 1e-6 {
                let (method, states) = self.tp_states(t, p, z)?;
                let mut out = self.output(t, p, method, &states)?;
                out.method = match method {
                    "three-phase" => "tp-bracket-three-phase",
                    "two-phase" => "tp-bracket-two-phase",
                    _ => "tp-bracket-single-phase",
                };
                return Ok(out);
            }
            if f < 0.0 {
                lo = t;
                f_lo = f;
                if !local_pair && side == -1 {
                    f_hi *= 0.5;
                }
                side = -1;
            } else {
                hi = t;
                f_hi = f;
                if !local_pair && side == 1 {
                    f_lo *= 0.5;
                }
                side = 1;
            }
        }
        Err("PH temperature search did not converge.".into())
    }
}

fn retry_witness<'a>(
    feed: &FeosState<'a>,
    failure: &FeosError,
    limit: usize,
) -> Result<Option<FeosState<'a>>, FeosError> {
    if !matches!(failure, FeosError::NotConverged(step) if step == "stability analysis")
        || feed.molefracs.len() < 3
        || !feed.molefracs.iter().all(|&x| x > 0.)
    {
        return Ok(None);
    }
    // More iterations can expose a split, but an empty retry cannot certify stability.
    let candidates = feed.stability_analysis(options().max_iter(limit))?;
    let Ok([candidate]) = <[_; 1]>::try_from(candidates) else {
        return Ok(None);
    };
    let log_activity = |s: &FeosState| s.molefracs.map(f64::ln) + s.ln_phi();
    let tpd = candidate
        .molefracs
        .dot(&(log_activity(&candidate) - log_activity(feed)));
    Ok((tpd.is_finite() && tpd < -1e-8 && distinct(feed, &candidate)).then_some(candidate))
}

fn binary_plane(phase: &FeosState, present: &[&FeosState]) -> DVector<f64> {
    let log = |s: &FeosState| s.molefracs.map(f64::ln) + s.ln_phi();
    // Small fugacity residuals can bias a shallow minimum. Use one line through both Gibbs values.
    if let [a, b] = present {
        let dx = b.molefracs[0] - a.molefracs[0];
        if dx.abs() > TRIVIAL_COMPOSITION && a.molefracs.min() > 0. && b.molefracs.min() > 0. {
            let g = a.molefracs.dot(&log(a));
            let slope = (b.molefracs.dot(&log(b)) - g) / dx;
            return DVector::from_vec(vec![g + a.molefracs[1] * slope, g - a.molefracs[0] * slope]);
        }
    }
    log(phase)
}

fn binary_factor(feed: &FeosState) -> f64 {
    let x = &feed.molefracs;
    let m = feed.n_dln_phi_dnj();
    1.0 + x[0] * x[1] * (m[(0, 0)] + m[(1, 1)] - m[(0, 1)] - m[(1, 0)])
}

fn nearby_binary_phase<'a>(
    feed: &FeosState<'a>,
    present: &[&FeosState],
) -> Result<Option<FeosState<'a>>, String> {
    let x = &feed.molefracs;
    if x.len() != 2 || x.min() <= 0.0 {
        return Ok(None);
    }
    let factor = binary_factor(feed);
    if !factor.is_finite() {
        return Err("Binary Gibbs curvature is undefined.".into());
    }
    let p = feed.pressure(Contributions::Total);
    let mu = binary_plane(feed, present);
    for sign in [-1., 1.] {
        let sample = |step: f64| {
            let y = DVector::from_vec(vec![x[0] + sign * step, x[1] - sign * step]);
            let trial = State::new_npt(&feed.eos, feed.temperature, p, &y, None).map_err(err)?;
            let diff = y.map(f64::ln) + trial.ln_phi() - &mu;
            let tpd = y.dot(&diff);
            let slope = sign * (diff[0] - diff[1]);
            let pressure_error = *((trial.pressure(Contributions::Total) - p) / p).abs();
            let uncertainty =
                pressure_error * (1. + trial.compressibility(Contributions::Total).abs());
            if !(tpd.is_finite() && slope.is_finite() && uncertainty.is_finite()) {
                return Err("Binary tangent plane distance is undefined.".to_string());
            }
            Ok(((tpd < -1e-10 - uncertainty).then_some(trial), slope))
        };
        let mut step = x.min() / 2.;
        let mut outside = None;
        for _ in 0..18 {
            let (trial, slope) = sample(step)?;
            if trial.is_some() {
                return Ok(trial);
            }
            if let Some(mut hi) = outside
                && slope < 0.
            {
                let mut lo = step;
                for _ in 0..16 {
                    let mid = (lo + hi) / 2.;
                    let (trial, slope) = sample(mid)?;
                    if trial.is_some() {
                        return Ok(trial);
                    }
                    if slope < 0. {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
            }
            outside = (slope > 0.).then_some(step);
            step *= std::f64::consts::FRAC_1_SQRT_2;
        }
    }
    if factor <= 0. {
        return Err("Binary phase has nonpositive Gibbs curvature.".into());
    }
    Ok(None)
}

fn binary_fractions(log_ratio: f64) -> Option<DVector<f64>> {
    let ratio = (-log_ratio.abs()).exp();
    if !(ratio > 0.) {
        return None;
    }
    let mut y = DVector::from_vec(vec![1., ratio]) / (1. + ratio);
    if log_ratio < 0. {
        y.swap_rows(0, 1);
    }
    Some(y)
}

fn refine_binary_split<'a>(
    feed: &FeosState<'a>,
    first: &FeosState<'a>,
    second: &FeosState<'a>,
) -> Option<Vec<(f64, FeosState<'a>)>> {
    let mut a = first.clone();
    let mut b = second.clone();
    let z = &feed.molefracs;
    let p = feed.pressure(Contributions::Total);
    let advance = |s: &FeosState<'a>, delta: f64| {
        let log_ratio = s.molefracs[0].ln() - s.molefracs[1].ln() + delta;
        State::new_npt(
            &feed.eos,
            feed.temperature,
            p,
            binary_fractions(log_ratio)?,
            Some(DensityInitialization::InitialDensity(s.density)),
        )
        .ok()
    };
    for iteration in 0..=8 {
        let diff = a.molefracs.map(f64::ln) + a.ln_phi() - b.molefracs.map(f64::ln) - b.ln_phi();
        if !diff.iter().all(|v| v.is_finite()) {
            return None;
        }
        if diff.amax() <= 1e-11 {
            let beta = (z[0] - b.molefracs[0]) / (a.molefracs[0] - b.molefracs[0]);
            if stable_pair(z, &a, &b, beta).ok()? && lower_gibbs(feed, &a, &b, beta) {
                return Some(vec![(beta, a), (1. - beta, b)]);
            }
            return None;
        }
        if iteration == 8 {
            break;
        }
        // Gibbs-Duhem gives d ln(x φ) / d ln(x₁/x₂) = Γ (x₂, −x₁).
        let derivative =
            |s: &FeosState| Vector2::new(s.molefracs[1], -s.molefracs[0]) * binary_factor(s);
        let jacobian = Matrix2::from_columns(&[derivative(&a), -derivative(&b)]);
        let step = jacobian.lu().solve(&Vector2::new(-diff[0], -diff[1]))?;
        a = advance(&a, step[0])?;
        b = advance(&b, step[1])?;
    }
    None
}

fn stationary_binary_phase<'a>(
    reference: &FeosState<'a>,
    mu: &DVector<f64>,
    mut log_ratio: f64,
    mut init: DensityInitialization,
) -> Option<FeosState<'a>> {
    let p = reference.pressure(Contributions::Total);
    for _ in 0..24 {
        let y = binary_fractions(log_ratio)?;
        let s = State::new_npt(&reference.eos, reference.temperature, p, &y, Some(init)).ok()?;
        let diff = y.map(f64::ln) + s.ln_phi() - mu;
        let slope = diff[0] - diff[1];
        let factor = binary_factor(&s);
        if !factor.is_finite() || factor <= 0. {
            return None;
        }
        if slope.abs() < 1e-10 {
            return (y.dot(&diff) <= 1e-9 && s.dp_dv(Contributions::Total).into_reduced() < 0.)
                .then_some(s);
        }
        init = DensityInitialization::InitialDensity(s.density);
        log_ratio -= slope / factor;
    }
    None
}

const AMBIGUOUS_AMOUNTS: &str =
    "Binary phase amounts could not be determined uniquely at this temperature and pressure.";

fn check_binary_amounts(a: &FeosState, b: Option<&FeosState>) -> Result<(), String> {
    if a.molefracs.min() <= 0. || b.is_some_and(|s| s.molefracs.min() <= 0.) {
        return Ok(());
    }
    let mu = match b {
        Some(phase) => binary_plane(a, &[a, phase]),
        None => binary_plane(a, &[]),
    };
    let refine = |s: &FeosState| {
        stationary_binary_phase(
            a,
            &mu,
            s.molefracs[0].ln() - s.molefracs[1].ln(),
            DensityInitialization::InitialDensity(s.density),
        )
        .ok_or("Could not refine the binary equilibrium endpoints.")
    };
    let left = refine(a)?;
    let right = b.map(refine).transpose()?;
    let logit = |x: f64| (x / (1. - x)).ln();
    use DensityInitialization::{Liquid, Vapor};
    let mut starts = vec![
        (logit(0.0001), Liquid),
        (-logit(0.0001), Liquid),
        (mu[0] - mu[1], Vapor),
        (0., Liquid),
    ];
    for phase in std::iter::once(&left).chain(&right) {
        let x = phase.molefracs[0];
        let step = phase.molefracs.min() / 2.;
        starts.push((logit(x - step), Liquid));
        starts.push((logit(x + step), Liquid));
    }
    let mut below = false;
    let mut above = false;
    for (start, init) in starts {
        if let Some(other) = stationary_binary_phase(a, &mu, start, init)
            && distinct(&other, &left)
            && right.as_ref().is_none_or(|r| distinct(&other, r))
        {
            below |= other.molefracs[0] <= left.molefracs[0];
            above |= other.molefracs[0] >= left.molefracs[0];
            if right.is_some() || (below && above) {
                return Err(AMBIGUOUS_AMOUNTS.into());
            }
        }
    }
    Ok(())
}

fn new_phases<'a>(
    phase: &FeosState<'a>,
    present: &[&FeosState],
) -> Result<Vec<FeosState<'a>>, String> {
    let mut candidates = phase.stability_analysis(options()).map_err(err)?;
    candidates.retain(|candidate| present.iter().all(|p| distinct(candidate, p)));
    if candidates.is_empty()
        && let Some(trial) = nearby_binary_phase(phase, present)?
    {
        candidates.push(trial);
    }
    Ok(candidates)
}

/// Phase identification parameter of Venkatarathnam and Oellrich (2011):
/// values above one are liquid-like, below one gas-like. It separates dense
/// gases from liquids where a density threshold does not.
fn phase_identification(state: &FeosState) -> Result<f64, String> {
    let v = state.molar_volume.into_reduced();
    let dp_dv = state.dp_dv(Contributions::Total).into_reduced();
    let d2p_dv2 = state.d2p_dv2(Contributions::Total).into_reduced();
    let dp_dt = state.dp_dt(Contributions::Total).into_reduced();
    let h = 1e-5 * v;
    let dp_dt_at = |volume: f64| -> Result<f64, String> {
        let s = State::new(
            &state.eos,
            state.temperature,
            Density::from_reduced(1.0 / volume),
            &state.molefracs,
        )
        .map_err(err)?;
        Ok(s.dp_dt(Contributions::Total).into_reduced())
    };
    let d2p_dtdv = (dp_dt_at(v + h)? - dp_dt_at(v - h)?) / (2.0 * h);
    Ok(v * (d2p_dtdv / dp_dt - d2p_dv2 / dp_dv))
}

// FeOs 0.10.1 seeds both attempts with the last stability candidate.
// A different pair can bracket a binary feed when those starts fail.
fn retry_binary_split<'a>(
    feed: &FeosState<'a>,
    z: &DVector<f64>,
    candidates: &[FeosState<'a>],
) -> Result<Option<Vec<(f64, FeosState<'a>)>>, String> {
    let mut solution: Option<Vec<(f64, FeosState<'a>)>> = None;
    for (i, a) in candidates.iter().enumerate() {
        for b in &candidates[i + 1..] {
            let (a, b) = if a.density < b.density {
                (a, b)
            } else {
                (b, a)
            };
            let beta = (z[0] - b.molefracs[0]) / (a.molefracs[0] - b.molefracs[0]);
            if !(beta > 0.0 && beta < 1.0) {
                continue;
            }
            let seed =
                PhaseEquilibrium::with_vapor_phase_fraction(a.clone(), b.clone(), beta, None);
            let pair = match feed.tp_flash_(seed, options().tol(1e-12), None) {
                Ok(pair) => pair,
                Err(FeosError::IterationFailed(step)) if step == "rachford_rice" => {
                    let Some(pair) = binary_substitution(feed, a, b) else {
                        continue;
                    };
                    pair
                }
                Err(_) => continue,
            };
            if lower_gibbs(
                feed,
                pair.vapor(),
                pair.liquid(),
                pair.vapor_phase_fraction(),
            ) && let Some(states) = verified_pair(z, &pair)?
            {
                if let Some(previous) = &solution {
                    if states
                        .iter()
                        .any(|(_, phase)| previous.iter().all(|(_, other)| distinct(phase, other)))
                    {
                        return Err(AMBIGUOUS_AMOUNTS.into());
                    }
                } else {
                    solution = Some(states);
                }
            }
        }
    }
    Ok(solution)
}

// FeOs extrapolation can send K outside the two-phase region. For two
// components, sum(x) = sum(K*x) = 1 fixes both endpoints without extrapolation.
fn binary_substitution<'a>(
    feed: &FeosState<'a>,
    a: &FeosState<'a>,
    b: &FeosState<'a>,
) -> Option<PhaseEquilibrium<&'a Eos, 2>> {
    let mut a = a.clone();
    let mut b = b.clone();
    let pressure = feed.pressure(Contributions::Total);
    for _ in 0..200 {
        let ln_k = b.ln_phi() - a.ln_phi();
        let d0 = ln_k[0].exp_m1();
        let d1 = ln_k[1].exp_m1();
        if !(d0.is_finite() && d1.is_finite() && d0.min(d1) < 0. && d0.max(d1) > 0.) {
            return None;
        }
        let x = DVector::from_vec(vec![-d1, d0]) / (d0 - d1);
        let y = ln_k.map(f64::exp).component_mul(&x);
        let update = |composition: DVector<f64>, phase: &FeosState<'a>| {
            State::new_npt(
                &feed.eos,
                feed.temperature,
                pressure,
                composition,
                Some(DensityInitialization::InitialDensity(phase.density)),
            )
            .ok()
        };
        a = update(y, &a)?;
        b = update(x, &b)?;
        if fugacities_match(&feed.molefracs, &a, &b) {
            let beta = (feed.molefracs[0] - b.molefracs[0]) / (a.molefracs[0] - b.molefracs[0]);
            if !(beta > 0. && beta < 1.) {
                return None;
            }
            return Some(PhaseEquilibrium::with_vapor_phase_fraction(
                a, b, beta, None,
            ));
        }
    }
    None
}

fn lower_gibbs(feed: &FeosState, a: &FeosState, b: &FeosState, beta: f64) -> bool {
    let gibbs = |state: &FeosState| {
        state
            .molar_gibbs_energy(Contributions::Total)
            .convert_to(JOULE / MOL)
    };
    let change = beta * gibbs(a) + (1. - beta) * gibbs(b) - gibbs(feed);
    change.is_finite() && change < 0.
}

// FeOs can extrapolate K out of the two-phase interval. Use only
// bracketed, unaccelerated steps when there is a single unstable direction.
fn multicomponent_substitution<'a>(
    feed: &FeosState<'a>,
    candidate: &FeosState<'a>,
) -> Option<PhaseEquilibrium<&'a Eos, 2>> {
    let z = &feed.molefracs;
    let (mut a, mut b) = if candidate.density < feed.density {
        (candidate.clone(), feed.clone())
    } else {
        (feed.clone(), candidate.clone())
    };
    let pressure = feed.pressure(Contributions::Total);
    let update = |composition: DVector<f64>, phase: &FeosState<'a>| {
        State::new_npt(
            &feed.eos,
            feed.temperature,
            pressure,
            composition,
            Some(DensityInitialization::InitialDensity(phase.density)),
        )
        .ok()
    };
    for _ in 0..500 {
        let k = (b.ln_phi() - a.ln_phi()).map(f64::exp);
        let beta = bracketed_fraction(z, &k)?;
        let x = z.component_div(&k.map(|ratio| (1. - beta) + beta * ratio));
        let y = k.component_mul(&x);
        if !x.iter().chain(y.iter()).all(|v| v.is_finite()) {
            return None;
        }
        a = update(y, &a)?;
        b = update(x, &b)?;
        if fugacities_match(z, &a, &b) {
            if lower_gibbs(feed, &a, &b, beta) {
                return Some(PhaseEquilibrium::with_vapor_phase_fraction(
                    a, b, beta, None,
                ));
            }
            return None;
        }
    }
    None
}

fn bracketed_fraction(z: &DVector<f64>, k: &DVector<f64>) -> Option<f64> {
    if !k.iter().all(|v| v.is_finite() && *v > 0.) {
        return None;
    }
    let residual = |beta: f64| {
        z.iter()
            .zip(k)
            .map(|(&amount, &ratio)| amount * (ratio - 1.) / ((1. - beta) + beta * ratio))
            .sum::<f64>()
    };
    let (mut lo, mut hi) = (0., 1.);
    let (left, right) = (residual(lo), residual(hi));
    if !(left.is_finite() && left > 0. && right.is_finite() && right < 0.) {
        return None;
    }
    for _ in 0..55 {
        let mid = (lo + hi) * 0.5;
        let value = residual(mid);
        if !value.is_finite() {
            return None;
        }
        if value > 0. {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let beta = (lo + hi) * 0.5;
    (beta > 0. && beta < 1.).then_some(beta)
}

fn verified_pair<'a>(
    z: &DVector<f64>,
    pair: &PhaseEquilibrium<&'a Eos, 2>,
) -> Result<Option<Vec<(f64, FeosState<'a>)>>, String> {
    let a = pair.vapor();
    let b = pair.liquid();
    let beta = pair.vapor_phase_fraction();
    Ok(stable_pair(z, a, b, beta)?.then(|| vec![(beta, a.clone()), (1.0 - beta, b.clone())]))
}

fn stable_pair(z: &DVector<f64>, a: &FeosState, b: &FeosState, beta: f64) -> Result<bool, String> {
    Ok(beta > 0.0
        && beta < 1.0
        && distinct(a, b)
        && (beta * &a.molefracs + (1.0 - beta) * &b.molefracs - z).amax() <= 1e-10
        && fugacities_match(z, a, b)
        && new_phases(a, &[a, b])?.is_empty()
        && new_phases(b, &[a, b])?.is_empty())
}

fn fugacities_match(z: &DVector<f64>, a: &FeosState, b: &FeosState) -> bool {
    let phi_a = a.ln_phi();
    let phi_b = b.ln_phi();
    (0..z.len()).all(|i| {
        z[i] == 0.0
            || (a.molefracs[i].ln() - b.molefracs[i].ln() + phi_a[i] - phi_b[i]).abs() < 1e-8
    })
}

fn distinct(a: &FeosState, b: &FeosState) -> bool {
    (&a.molefracs - &b.molefracs).amax() > TRIVIAL_COMPOSITION
        || (a.density.convert_to(MOL / METER.powi::<3>())
            / b.density.convert_to(MOL / METER.powi::<3>())
            - 1.0)
            .abs()
            > 1e-4
}

fn split_residual(
    z: &DVector<f64>,
    k: &[DVector<f64>],
    beta: Vector2<f64>,
) -> Option<(Vector2<f64>, Matrix2<f64>)> {
    let mut residual = Vector2::zeros();
    let mut jacobian = Matrix2::zeros();
    for i in 0..z.len() {
        let a = Vector2::new(k[0][i] - 1.0, k[1][i] - 1.0);
        let denominator = 1.0 + beta.dot(&a);
        if !denominator.is_finite() || denominator <= 0.0 {
            return None;
        }
        let ratio = a / denominator;
        residual += z[i] * ratio;
        jacobian -= z[i] * ratio * ratio.transpose();
    }
    residual
        .iter()
        .chain(jacobian.iter())
        .all(|x| x.is_finite())
        .then_some((residual, jacobian))
}

fn rachford_rice_2(
    z: &DVector<f64>,
    k: &[DVector<f64>],
    mut beta: Vector2<f64>,
) -> Option<Vector2<f64>> {
    let (mut residual, mut jacobian) = split_residual(z, k, beta)?;
    for _ in 0..100 {
        let step = jacobian.lu().solve(&residual)?;
        if residual.amax() < 1e-14 && step.amax() < 1e-11 {
            // A Newton path can cross the simplex boundary even for an interior root.
            return (beta[0] > 0.0 && beta[1] > 0.0 && beta.sum() < 1.0).then_some(beta);
        }
        let mut scale = 1.0;
        loop {
            let candidate = beta - step * scale;
            if let Some((next, derivative)) = split_residual(z, k, candidate)
                && next.norm_squared() < residual.norm_squared()
            {
                beta = candidate;
                residual = next;
                jacobian = derivative;
                break;
            }
            scale *= 0.5;
            if scale < 1e-10 {
                return None;
            }
        }
    }
    None
}

// ---- WebAssembly boundary -------------------------------------------------

#[wasm_bindgen]
pub struct Mixture {
    model: Model,
}

fn js<T: Serialize>(value: Result<T, String>) -> Result<String, JsError> {
    value
        .and_then(|v| serde_json::to_string(&v).map_err(err))
        .map_err(|e| JsError::new(&e))
}

#[wasm_bindgen]
impl Mixture {
    /// `{ pure, binary, ideal_gas }` in FeOs JSON record format.
    #[wasm_bindgen(constructor)]
    pub fn new(json: &str) -> Result<Mixture, JsError> {
        Model::from_json(json)
            .map(|model| Mixture { model })
            .map_err(|e| JsError::new(&e))
    }

    pub fn components(&self) -> usize {
        self.model.components()
    }

    /// Temperature in K, pressure in Pa, mole fractions.
    #[wasm_bindgen(js_name = tpFlash)]
    pub fn tp_flash(&self, temperature: f64, pressure: f64, z: &[f64]) -> Result<String, JsError> {
        js(self.model.tp_flash(temperature, pressure, z))
    }

    /// Pressure in Pa, molar enthalpy in J/mol, temperature guess in K.
    #[wasm_bindgen(js_name = phFlash)]
    pub fn ph_flash(
        &self,
        pressure: f64,
        molar_enthalpy: f64,
        z: &[f64],
        temperature_guess: f64,
    ) -> Result<String, JsError> {
        js(self
            .model
            .ph_flash(pressure, molar_enthalpy, z, temperature_guess))
    }

    pub fn stability(&self, temperature: f64, pressure: f64, z: &[f64]) -> Result<String, JsError> {
        js(self.model.stability(temperature, pressure, z))
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod transient;

#[cfg(test)]
mod phase_split_tests {
    use super::*;

    #[test]
    fn near_critical_binary_feeds_need_a_local_stability_check() {
        let model = Model::from_json(r#"{
            "pure":[{"identifier":{"cas":"A"},"molarweight":32,"m":1,"sigma":3.4,"epsilon_k":85},
                    {"identifier":{"cas":"C"},"molarweight":40,"m":1.5,"sigma":3.5,"epsilon_k":240}],
            "binary":[{"id1":{"cas":"A"},"id2":{"cas":"C"},"k_ij":0}],
            "ideal_gas":[{"DIPPR107":[30000,0,100,0,100]},{"DIPPR107":[40000,0,100,0,100]}]
        }"#).unwrap();
        let z = [0.0005, 0.9995];
        let p = 6830200.;
        for (t, x, y) in [
            (373.8413, 0.00046920691963, 0.00053044988927),
            (373.842, 0.00046640353344, 0.00052714822555),
        ] {
            for sample in [0.000471, 0.000474, 0.00051, 0.000525] {
                let feed = [sample, 1. - sample];
                assert!(!model.stability(t, p, &feed).unwrap().stable);
                let pair = model.tp_flash(t, p, &feed).unwrap();
                assert_eq!(pair.phases.len(), 2);
                assert!(!pair.unresolved_instability);
                let vapour = pair.phases.iter().find(|s| s.kind == "vapour").unwrap();
                let expected = (sample - x) / (y - x);
                assert!((vapour.fraction - expected).abs() < 1e-6);
            }
            assert!(!model.stability(t, p, &z).unwrap().stable);
            let flash = model.tp_flash(t, p, &z).unwrap();
            assert_eq!(flash.phases.len(), 2);
            assert!(!flash.unresolved_instability);
            let ph = model.ph_flash(p, flash.molar_enthalpy, &z, t).unwrap();
            assert!((ph.temperature - t).abs() < 1e-6);
            assert_eq!(ph.phases.len(), 2);
            assert!(!ph.unresolved_instability);
            let mut parts = flash
                .phases
                .iter()
                .map(|s| s.mole_fractions[0])
                .collect::<Vec<_>>();
            parts.sort_by(f64::total_cmp);
            assert!((parts[0] - x).abs() < 1e-8 && (parts[1] - y).abs() < 1e-8);
            let recovered = flash
                .phases
                .iter()
                .map(|s| s.mole_fractions[0] * s.fraction)
                .sum::<f64>();
            assert!((recovered - z[0]).abs() < 1e-10);
        }
        for x in [0.0002193999, 0.0002194, 0.0002194001] {
            let flash = model.tp_flash(373.905, p, &[x, 1. - x]).unwrap();
            let vapour = flash.phases.iter().find(|s| s.kind == "vapour").unwrap();
            let beta = (x - 0.0002113766455) / (0.0002329563741 - 0.0002113766455);
            assert!((vapour.fraction - beta).abs() < 1e-6);
        }
        assert!(model.stability(373.85, p, &z).unwrap().stable);
        assert_eq!(model.tp_flash(373.85, p, &z).unwrap().phases.len(), 1);
    }

    #[test]
    fn a_trace_fraction_survives_endpoint_refinement_in_both_orders() {
        let mut input = serde_json::json!({
            "pure":[{"identifier":{"cas":"A"},"molarweight":32,"m":1,"sigma":3.4,"epsilon_k":85},
                    {"identifier":{"cas":"B"},"molarweight":80,"m":3,"sigma":3.7,"epsilon_k":290}],
            "binary":[{"id1":{"cas":"A"},"id2":{"cas":"B"},"k_ij":0}],
            "ideal_gas":[{"DIPPR107":[30000,0,100,0,100]},{"DIPPR107":[50000,0,100,0,100]}]
        });
        for heavy in [1, 0] {
            let model = Model::from_json(&input.to_string()).unwrap();
            let flash = model.tp_flash(180., 100000., &[0.5, 0.5]).unwrap();
            assert_eq!(flash.phases.len(), 2);
            assert!(!flash.unresolved_instability);
            assert!((flash.phases[0].mole_fractions[heavy] - 8.964348e-8).abs() < 1e-12);
            assert!((flash.molar_enthalpy + 29242.601).abs() < 1e-4);
            for key in ["pure", "ideal_gas"] {
                input[key].as_array_mut().unwrap().reverse();
            }
        }
    }

    #[test]
    fn a_metastable_liquid_is_not_stable_against_its_own_vapour() {
        let model = Model::from_json(r#"{
            "pure":[{"identifier":{"cas":"A"},"molarweight":40,"m":1.5,"sigma":3.5,"epsilon_k":240}],
            "ideal_gas":[{"DIPPR107":[40000,0,100,0,100]}]
        }"#).unwrap();
        let z = model.feed(&[1.]).unwrap();
        let liquid = model
            .state(280., 100000., &z, Some(DensityInitialization::Liquid))
            .unwrap();
        let vapour = model
            .state(280., 100000., &z, Some(DensityInitialization::Vapor))
            .unwrap();
        assert!(liquid.density > 10. * vapour.density);
        assert!(liquid.dp_dv(Contributions::Total).into_reduced() < 0.);
        assert!(
            liquid.molar_gibbs_energy(Contributions::Total)
                > vapour.molar_gibbs_energy(Contributions::Total)
        );
        let report = model
            .output(280., 100000., "trial", &[(1., liquid)])
            .unwrap();
        assert!(report.unresolved_instability);
        let stable = model.tp_flash(280., 100000., &[1.]).unwrap();
        assert!(!stable.unresolved_instability);
        assert_eq!(stable.phases[0].kind, "vapour");
        let target = 0.5 * (report.molar_enthalpy + stable.molar_enthalpy);
        assert!(matches!(
            model.ph_flash(100000., target, &[1.], 280.),
            Err(e) if e.contains("jump of h(T)")
        ));
    }

    fn liquid_endpoints(model: &Model, pressure: f64, x: f64) -> [f64; 2] {
        let z = [x, 1. - x];
        let flash = model.tp_flash(300., pressure, &z).unwrap();
        let [a, b] = flash.phases.as_slice() else {
            panic!("expected a pair")
        };
        assert_eq!((a.kind, b.kind), ("liquid", "liquid"));
        assert!(!flash.unresolved_instability);
        assert!(a.fraction > 0. && b.fraction > 0.);
        assert!((a.mole_fractions[0] - b.mole_fractions[0]).abs() > 0.5);
        for (i, amount) in z.iter().enumerate() {
            let total = a.fraction * a.mole_fractions[i] + b.fraction * b.mole_fractions[i];
            assert!((total - amount).abs() < 1e-10);
        }
        [a.mole_fractions[0], b.mole_fractions[0]]
    }

    #[test]
    fn binary_flash_recovers_two_balanced_liquids_when_the_vapour_seed_fails() {
        let model = Model::from_json(r#"{
            "pure":[{"identifier":{"cas":"A"},"molarweight":80,"m":3,"sigma":3.7,"epsilon_k":290},
                    {"identifier":{"cas":"C"},"molarweight":60,"m":2.5,"sigma":3.5,"epsilon_k":320}],
            "binary":[{"id1":{"cas":"A"},"id2":{"cas":"C"},"k_ij":0.1}],
            "ideal_gas":[{"DIPPR107":[50000,0,100,0,100]},{"DIPPR107":[40000,0,100,0,100]}]
        }"#).unwrap();
        for x in [0.2, 0.3447856891355696, 0.5, 0.8] {
            assert!(
                matches!(model.tp_flash(300., 4753.236208, &[x,1.-x]),Err(e) if e.contains("Binary phase amounts"))
            );
        }
        let low = model.tp_flash(300., 4753., &[0.65, 0.35]).unwrap();
        assert_eq!(low.phases[0].kind, "vapour");
        assert_eq!(low.phases[1].kind, "liquid");
        assert!(
            matches!(model.tp_flash(300., 4753.236208, &[0.65, 0.35]),Err(e) if e.contains("Binary phase amounts"))
        );
        liquid_endpoints(&model, 4754., 0.65);
        liquid_endpoints(&model, 6250., 0.65);
        for (p, x) in [(5641., 0.35), (5000., 0.5)] {
            let left = liquid_endpoints(&model, p, x);
            let right = liquid_endpoints(&model, p, 0.65);
            for (a, b) in left.into_iter().zip(right) {
                assert!((a - b).abs() < 1e-8);
            }
        }
    }

    #[test]
    fn binary_liquid_endpoints_survive_a_failed_extrapolation() {
        let model = Model::from_json(
            r#"{
            "pure":[{"identifier":{"cas":"A"},"molarweight":80,"m":3,"sigma":3.7,"epsilon_k":290},
                    {"identifier":{"cas":"B"},"molarweight":60,"m":1.5,"sigma":3.2,"epsilon_k":210,
                     "association_sites":[{"na":1,"nb":1,"epsilon_k_ab":2500,"kappa_ab":0.04}]}],
            "binary":[{"id1":{"cas":"A"},"id2":{"cas":"B"},"k_ij":0.05}],
            "ideal_gas":[{"DIPPR107":[50000,0,100,0,100]},{"DIPPR107":[40000,0,100,0,100]}]
        }"#,
        )
        .unwrap();
        let reference = liquid_endpoints(&model, 100000., 0.075);
        let recovered = liquid_endpoints(&model, 100000., 0.45);
        for (a, b) in reference.into_iter().zip(recovered) {
            assert!((a - b).abs() < 1e-7);
        }
    }

    fn ternary_model() -> Model {
        Model::from_json(r#"{
            "pure":[{"identifier":{"cas":"A"},"molarweight":80,"m":3,"sigma":3.7,"epsilon_k":290},
            {"identifier":{"cas":"B"},"molarweight":32,"m":1,"sigma":3.4,"epsilon_k":85},
            {"identifier":{"cas":"C"},"molarweight":60,"m":2.5,"sigma":3.5,"epsilon_k":320}],
            "binary":[{"id1":{"cas":"A"},"id2":{"cas":"C"},"k_ij":0.15}],
            "ideal_gas":[{"DIPPR107":[50000,0,100,0,100]},{"DIPPR107":[30000,0,100,0,100]},{"DIPPR107":[40000,0,100,0,100]}]
            }"#).unwrap()
    }

    #[test]
    fn a_stable_pair_can_replace_an_unstable_liquid_split() {
        let model = ternary_model();
        let z = [0.75, 0.2, 0.05];
        let flash = model.tp_flash(340., 100000., &z).unwrap();
        assert_eq!(flash.method, "two-phase");
        assert!(!flash.unresolved_instability);
        let [vapour, liquid] = flash.phases.as_slice() else {
            panic!("expected a pair")
        };
        assert_eq!((vapour.kind, liquid.kind), ("vapour", "liquid"));
        assert!(vapour.mole_fractions[1] > 0.7);
        assert!(liquid.mole_fractions[0] > 0.9);
        let recovered = model
            .ph_flash(100000., flash.molar_enthalpy, &z, 300.)
            .unwrap();
        assert!((recovered.temperature - 340.).abs() < 1e-6);
        assert!(!recovered.unresolved_instability);
        assert_eq!(recovered.phases.len(), 2);
        let wetter = model.tp_flash(340., 100000., &[0.6, 0.2, 0.2]).unwrap();
        assert_eq!(wetter.method, "three-phase");
        assert!(!wetter.unresolved_instability);
        for (i, fraction) in z.iter().enumerate() {
            let recovered = vapour.fraction * vapour.mole_fractions[i]
                + liquid.fraction * liquid.mole_fractions[i];
            assert!((recovered - fraction).abs() < 1e-10);
        }
    }

    #[test]
    fn a_steep_three_phase_enthalpy_curve_still_has_a_ph_solution() {
        let model = ternary_model();
        let z = [0.6, 0.02, 0.38];
        let (p, h) = (100_000., -15_600.);
        let flash = model.ph_flash(p, h, &z, 300.).unwrap();
        assert_eq!(flash.method, "tp-bracket-three-phase");
        assert!(!flash.unresolved_instability);
        assert!((flash.molar_enthalpy - h).abs() < 1e-6);
        for (i, fraction) in z.iter().enumerate() {
            let recovered: f64 = flash
                .phases
                .iter()
                .map(|phase| phase.fraction * phase.mole_fractions[i])
                .sum();
            assert!((recovered - fraction).abs() < 1e-10);
        }
    }

    #[test]
    fn a_ternary_feed_near_an_endpoint_recovers_the_stable_tie_line() {
        let model = ternary_model();
        let (t, p) = (440., 40_000_000.);
        let original = model.feed(&[0.1, 0.8, 0.1]).unwrap();
        let state = model.state(t, p, &original, None).unwrap();
        let reference = state.tp_flash(None, options().tol(1e-11), None).unwrap();
        let beta = 0.005;
        let feed =
            &reference.vapor().molefracs * beta + &reference.liquid().molefracs * (1. - beta);
        let result = model.tp_flash(t, p, feed.as_slice()).unwrap();
        assert!(!result.unresolved_instability);
        let [a, b] = result.phases.as_slice() else {
            panic!("expected two stable phases")
        };
        for (expected, fraction) in [(reference.vapor(), beta), (reference.liquid(), 1. - beta)] {
            assert!([a, b].iter().any(|phase| {
                (phase.fraction - fraction).abs() < 1e-7
                    && expected
                        .molefracs
                        .iter()
                        .zip(&phase.mole_fractions)
                        .all(|(x, y)| (x - y).abs() < 1e-7)
            }));
        }
        for (i, amount) in feed.iter().enumerate() {
            let total = a.fraction * a.mole_fractions[i] + b.fraction * b.mole_fractions[i];
            assert!((total - amount).abs() < 1e-10);
        }
    }

    #[test]
    fn a_slow_trial_can_reveal_an_unstable_feed_on_a_known_tie_line() {
        let model = ternary_model();
        let (t, p) = (390., 80_000_000.);
        let z = [0.25, 0.70, 0.05];
        let flash = compare_tie_line(&model, t, p, z, [0.190586656, 0.763732504, 0.045680840]);
        let inverse = model.ph_flash(p, flash.molar_enthalpy, &z, t + 1.).unwrap();
        assert!(!inverse.unresolved_instability);
        assert_eq!(inverse.phases.len(), 2);
        assert!((inverse.molar_enthalpy - flash.molar_enthalpy).abs() < 1e-6);
        assert!((inverse.temperature - t).abs() < 1e-6);
    }

    #[test]
    fn a_delayed_minimum_recovers_both_endpoints_and_the_feed_balance() {
        compare_tie_line(
            &ternary_model(),
            400.,
            30_000_000.,
            [0.55, 0.2, 0.25],
            [0.353100736, 0.171410672, 0.475488591],
        );
    }

    fn compare_tie_line(
        model: &Model,
        t: f64,
        p: f64,
        z: [f64; 3],
        midpoint: [f64; 3],
    ) -> FlashOutput {
        let midpoint = model.feed(&midpoint).unwrap();
        let reference = model
            .state(t, p, &midpoint, None)
            .unwrap()
            .tp_flash(None, options().tol(1e-11), None)
            .unwrap();
        let stability = model.stability(t, p, &z).unwrap();
        assert!(!stability.stable);
        assert_eq!(stability.candidates.len(), 1);
        let flash = model.tp_flash(t, p, &z).unwrap();
        assert!(!flash.unresolved_instability);
        assert_eq!(flash.phases.len(), 2);
        for expected in [reference.vapor(), reference.liquid()] {
            assert!(flash.phases.iter().any(|phase| {
                expected
                    .molefracs
                    .iter()
                    .zip(&phase.mole_fractions)
                    .all(|(x, y)| (x - y).abs() < 1e-7)
            }));
        }
        for (i, amount) in z.iter().enumerate() {
            let recovered: f64 = flash
                .phases
                .iter()
                .map(|phase| phase.fraction * phase.mole_fractions[i])
                .sum();
            assert!((recovered - amount).abs() < 1e-10);
        }
        flash
    }

    #[test]
    fn an_unresolved_homogeneous_trial_can_have_a_separate_stable_ph_interval() {
        let model = ternary_model();
        let (t, p, z) = (400., 65_000_000., &[0.3, 0.65, 0.05]);
        let pt = model.tp_flash(t, p, z).unwrap();
        assert_eq!(pt.phases.len(), 2);
        let ph = model.ph_flash(p, pt.molar_enthalpy, z, t + 1.).unwrap();
        assert!(!ph.unresolved_instability);
        assert_eq!(ph.phases.len(), 2);
        assert!((ph.molar_enthalpy - pt.molar_enthalpy).abs() < 1e-6);
        assert!((ph.temperature - t).abs() < 1e-6);
        for (a, b) in ph.phases.iter().zip(&pt.phases) {
            assert_eq!(a.kind, b.kind);
            assert!((a.fraction - b.fraction).abs() < 1e-7);
            assert!(
                a.mole_fractions
                    .iter()
                    .zip(&b.mole_fractions)
                    .all(|(x, y)| (x - y).abs() < 1e-7)
            );
        }
    }

    #[test]
    fn a_distant_split_cannot_bridge_an_unresolved_stability_trial() {
        let model = ternary_model();
        let (t, p, z) = (390., 80_000_000., &[0.6, 0.2, 0.2]);
        let pt = model.tp_flash(t, p, z).unwrap();
        assert_eq!(pt.phases.len(), 2);
        assert!(
            matches!(model.ph_flash(p,pt.molar_enthalpy,z,t+1.),Err(e) if e.contains("stability analysis"))
        );
    }

    #[test]
    fn an_empty_or_ambiguous_retry_cannot_certify_stability() {
        let model = ternary_model();
        for (t, p, z) in [
            (360., 80_000_000., [0.40, 0.55, 0.05]),
            (300., 25_000_000., [0.65, 0.20, 0.15]),
        ] {
            assert!(
                matches!(model.stability(t, p, &z), Err(e) if e.contains("stability analysis"))
            );
            assert!(matches!(model.tp_flash(t, p, &z), Err(e) if e.contains("stability analysis")));
        }
    }

    #[test]
    fn a_slow_feed_cannot_bypass_the_endpoint_checks() {
        let model = ternary_model();
        let (t, p, z) = (300., 45_000_000., [0.05, 0.20, 0.75]);
        assert!(!model.stability(t, p, &z).unwrap().stable);
        assert!(matches!(model.tp_flash(t, p, &z), Err(e) if e.contains("stability analysis")));
    }

    #[test]
    fn competing_ternary_minima_still_refuse_an_unresolved_split() {
        let model = ternary_model();
        assert!(
            matches!(model.tp_flash(260., 20_000., &[0.125, 0.5, 0.375]), Err(e) if e.contains("rachford_rice"))
        );
    }

    #[test]
    fn invalid_ratios_and_missing_brackets_cannot_produce_phase_fractions() {
        let z = DVector::from_vec(vec![0.25, 0.5, 0.25]);
        for ratio in [0., -1., f64::NAN, f64::INFINITY, f64::from_bits(1)] {
            let k = DVector::from_vec(vec![2., ratio, 0.5]);
            assert!(bracketed_fraction(&z, &k).is_none());
        }
        for ratio in [0.5, 1., 2.] {
            assert!(bracketed_fraction(&z, &DVector::from_element(3, ratio)).is_none());
        }
    }

    #[test]
    fn resolves_three_material_balances_near_a_disappearing_phase() {
        let reference = DVector::from_vec(vec![0.2, 0.6, 0.2]);
        let first = DVector::from_vec(vec![0.6, 0.2, 0.2]);
        let second = DVector::from_vec(vec![0.2, 0.2, 0.6]);
        let k = [
            first.component_div(&reference),
            second.component_div(&reference),
        ];
        for fraction in [0.25, 1e-7] {
            let feed = (0.6 - fraction) * &reference + 0.4 * &first + fraction * &second;
            let beta = rachford_rice_2(&feed, &k, Vector2::new(0.02, 0.96)).unwrap();
            assert!((beta[0] - 0.4).abs() < 1e-12);
            assert!((beta[1] - fraction).abs() < 1e-12);
        }
    }

    #[test]
    fn resolves_an_interior_split_even_when_newton_crosses_a_boundary() {
        let reference = DVector::from_vec(vec![
            0.6838221789106372,
            0.008553204946882702,
            0.3076246161424801,
        ]);
        let first = DVector::from_vec(vec![
            0.3283893535603402,
            0.4444024111405942,
            0.2272082352990656,
        ]);
        let second = DVector::from_vec(vec![
            0.6321342097214094,
            0.16591515585106337,
            0.20195063442752711,
        ]);
        let k = [
            first.component_div(&reference),
            second.component_div(&reference),
        ];
        let a = 0.11228462921542395;
        let b = 0.020435513020773097;
        let feed = a * first + b * second + (1.0 - a - b) * reference;
        let beta = rachford_rice_2(
            &feed,
            &k,
            Vector2::new(0.38516323971188454, 0.0945981703158498),
        )
        .unwrap();
        assert!((beta[0] - a).abs() < 1e-12 && (beta[1] - b).abs() < 1e-12);
    }

    #[test]
    fn rejects_duplicate_phases_and_nonphysical_roots() {
        let feed = DVector::from_vec(vec![0.2, 0.6, 0.2]);
        let identical = DVector::from_element(3, 1.0);
        let start = Vector2::new(0.25, 0.25);
        assert!(rachford_rice_2(&feed, &[identical.clone(), identical], start).is_none());
        let k = [
            DVector::from_vec(vec![3.0, 1.0 / 3.0, 1.0]),
            DVector::from_vec(vec![1.0, 1.0 / 3.0, 3.0]),
        ];
        let outside = DVector::from_vec(vec![0.7, 0.1, 0.2]);
        assert!(rachford_rice_2(&outside, &k, start).is_none());
    }
}
