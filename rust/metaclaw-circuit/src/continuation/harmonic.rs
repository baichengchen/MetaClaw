//! Harmonic source-policy continuation over an immutable model and lattice.
use crate::numerics::norm;
use crate::{DaeModel, Error, Result, hb};
use serde::{Deserialize, Serialize};
use std::time::Instant;

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SourcePolicy {
    FixedDcRfAmplitude,
    FixedRfDcBias,
    AllSourceAmplitude,
}
/// Compose separate DC and nonzero-frequency source contributions. The
/// decomposition is validated, rather than inferred from names or labels.
pub fn harmonic_source(
    lattice: &hb::Lattice,
    dc: &hb::Spectrum,
    rf: &hb::Spectrum,
    parameter: f64,
    policy: SourcePolicy,
) -> Result<hb::Spectrum> {
    if !parameter.is_finite() || (policy != SourcePolicy::FixedRfDcBias && parameter < 0.) {
        return Err(Error::InvalidInput(
            "harmonic continuation source parameter".into(),
        ));
    }
    if dc.dimension != rf.dimension {
        return Err(Error::Dimension);
    }
    let zero = vec![0; lattice.orders.len()];
    dc.get(lattice, 0, &zero)?;
    rf.get(lattice, 0, &zero)?;
    let modes = lattice.modes()?;
    let h = modes.len();
    let mut output = hb::Spectrum::zeros(dc.dimension, lattice)?;
    for state in 0..dc.dimension {
        for (k, mode) in modes.iter().enumerate() {
            let i = state * h + k;
            let a = dc.coefficients[i];
            let b = rf.coefficients[i];
            let is_dc = mode.iter().all(|k| *k == 0);
            if (is_dc && (b.re != 0. || b.im != 0.)) || (!is_dc && (a.re != 0. || a.im != 0.)) {
                return Err(Error::InvalidInput(
                    "DC/RF continuation sources overlap their declared domains".into(),
                ));
            }
            let (dc_scale, rf_scale) = match policy {
                SourcePolicy::FixedDcRfAmplitude => (1., parameter),
                SourcePolicy::FixedRfDcBias => (parameter, 1.),
                SourcePolicy::AllSourceAmplitude => (parameter, parameter),
            };
            output.coefficients[i] = hb::Fourier {
                re: dc_scale * a.re + rf_scale * b.re,
                im: dc_scale * a.im + rf_scale * b.im,
            };
        }
    }
    output.get(lattice, 0, &zero)?;
    Ok(output)
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HarmonicOptions {
    pub solver: hb::Options,
    pub source_policy: SourcePolicy,
    pub family_identity: String,
    pub branch_identity: String,
    pub maximum_points: usize,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HarmonicPoint {
    pub parameter: f64,
    pub input_identity: String,
    pub seed_identity: String,
    pub source: hb::Spectrum,
    pub spectrum: hb::Spectrum,
    pub fresh_residual_norm: f64,
    pub newton_iterations: usize,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HarmonicSolution {
    pub completed: bool,
    pub source_policy: SourcePolicy,
    pub family_identity: String,
    pub branch_identity: String,
    pub points: Vec<HarmonicPoint>,
    pub successful_newton_iterations: usize,
    pub complete_wall_s: f64,
}
#[derive(Clone, Debug)]
pub struct HarmonicFailure {
    pub error: Error,
    pub partial: Box<HarmonicSolution>,
}
fn packed_norm(lattice: &hb::Lattice, source: &hb::Spectrum) -> Result<f64> {
    let modes = lattice.modes()?;
    let mut packed = Vec::new();
    for state in 0..source.dimension {
        for (k, mode) in modes.iter().enumerate() {
            let coefficient = source.coefficients[state * modes.len() + k];
            match mode.iter().find(|k| **k != 0) {
                None => packed.push(coefficient.re),
                Some(k) if *k > 0 => {
                    packed.push(coefficient.re);
                    packed.push(coefficient.im);
                }
                _ => {}
            }
        }
    }
    Ok(norm(&packed))
}
/// Warm-start a requested harmonic bias/power ladder. Every source and model
/// gate is fresh; no solved output is substituted for a new calculation.
pub fn harmonic_sweep(
    model: &impl DaeModel,
    lattice: &hb::Lattice,
    dc: &hb::Spectrum,
    rf: &hb::Spectrum,
    parameters: &[f64],
    initial: Option<&hb::Spectrum>,
    options: &HarmonicOptions,
) -> std::result::Result<HarmonicSolution, HarmonicFailure> {
    let started = Instant::now();
    let mut output = HarmonicSolution {
        completed: false,
        source_policy: options.source_policy,
        family_identity: options.family_identity.clone(),
        branch_identity: options.branch_identity.clone(),
        points: Vec::new(),
        successful_newton_iterations: 0,
        complete_wall_s: 0.,
    };
    let execute = |output: &mut HarmonicSolution| -> Result<()> {
        if options.maximum_points == 0
            || options.maximum_points > 4096
            || parameters.is_empty()
            || parameters.len() > options.maximum_points
            || options.family_identity.is_empty()
            || options.family_identity.len() > 4096
            || options.branch_identity.is_empty()
            || options.branch_identity.len() > 4096
        {
            return Err(Error::InvalidInput(
                "harmonic continuation budget/identity".into(),
            ));
        }
        if options.source_policy != SourcePolicy::AllSourceAmplitude
            && options.solver.continuation_steps != 1
        {
            return Err(Error::Unsupported(
                "inner HB all-source continuation conflicts with fixed DC/RF policy".into(),
            ));
        }
        let frequencies = lattice.frequencies_hz()?;
        model.admit_frequencies(&frequencies)?;
        let mut warm = initial.cloned();
        let mut seed_identity = if initial.is_some() {
            "explicit-initial-spectrum"
        } else {
            "zero-initial-spectrum"
        }
        .to_string();
        for &parameter in parameters {
            let source = harmonic_source(lattice, dc, rf, parameter, options.source_policy)?;
            model.admit_frequencies(&frequencies)?;
            let input_identity =
                serde_json::to_string(&serde_json::json!({"family":options.family_identity,
                "branch":options.branch_identity,"source_policy":options.source_policy,
                "parameter":parameter,"lattice":lattice,"source":source,"solver":options.solver}))
                .map_err(|_| Error::InvalidInput("harmonic point identity".into()))?;
            let solved = hb::solve(model, lattice, &source, &options.solver, warm.as_ref())?;
            let checked = hb::residual(model, lattice, &source, &solved.spectrum)?;
            let residual = norm(&checked);
            if !residual.is_finite()
                || residual
                    > options.solver.newton.absolute_tolerance.max(
                        options.solver.newton.relative_tolerance * packed_norm(lattice, &source)?,
                    )
            {
                return Err(Error::NonConverged {
                    stage: "fresh harmonic continuation residual".into(),
                    residual,
                });
            }
            output.successful_newton_iterations += solved.newton_iterations;
            warm = Some(solved.spectrum.clone());
            output.points.push(HarmonicPoint {
                parameter,
                input_identity: input_identity.clone(),
                seed_identity,
                source,
                spectrum: solved.spectrum,
                fresh_residual_norm: residual,
                newton_iterations: solved.newton_iterations,
            });
            seed_identity = input_identity;
        }
        output.completed = true;
        Ok(())
    };
    let result = execute(&mut output);
    output.complete_wall_s = started.elapsed().as_secs_f64();
    match result {
        Ok(()) => Ok(output),
        Err(error) => Err(HarmonicFailure {
            error,
            partial: Box::new(output),
        }),
    }
}
