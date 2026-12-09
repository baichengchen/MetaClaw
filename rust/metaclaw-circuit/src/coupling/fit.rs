//! Constrained reciprocal passive Foster fitting with an untouched holdout set.
use super::{
    PassiveStateSpace,
    extraction::ExtractionSamples,
    foster::{Coverage, FosterBasis, FosterTerm, psd_projection, synthesize_foster},
};
use crate::{Error, Result};
use nalgebra::{DMatrix, SymmetricEigen};
use num_complex::Complex64;
use serde::{Deserialize, Serialize};
use std::time::Instant;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FitControls {
    /// Chosen before viewing withheld results. Poles are fixed and positive;
    /// PSD matrix coefficients are the only optimization variables.
    pub basis: Vec<FosterBasis>,
    pub training_indices: Vec<usize>,
    pub withheld_indices: Vec<usize>,
    pub maximum_iterations: usize,
    pub coefficient_relative_tolerance: f64,
    pub maximum_training_relative_error: f64,
    pub maximum_withheld_relative_error: f64,
    pub maximum_absolute_error_s: f64,
    pub reciprocal_absolute_tolerance_s: f64,
    pub plan_identity: String,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Comparison {
    pub count: usize,
    pub relative_frobenius_error: f64,
    pub maximum_absolute_error_s: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FitReport {
    pub accepted: bool,
    /// Numerical macromodel only. Calibration/geometry/native convergence and
    /// transistor qualification are separate; this is deliberately never true.
    pub physical_qualified: bool,
    pub failure: Option<String>,
    pub plan_identity: String,
    pub extraction: ExtractionSamples,
    pub terms: Vec<FosterTerm>,
    pub model: PassiveStateSpace,
    pub training: Comparison,
    pub withheld: Comparison,
    pub iterations: usize,
    pub optimization_stationary: bool,
    pub maximum_coefficient_relative_step: f64,
    pub complete_wall_s: f64,
    pub passivity_method: String,
    pub optimization_method: String,
}
fn validate(data: &ExtractionSamples, c: &FitControls) -> Result<()> {
    data.validate()?;
    if c.basis.is_empty()
        || c.basis.len() > 64
        || c.maximum_iterations == 0
        || c.maximum_iterations > 16384
        || c.training_indices.len() < c.basis.len()
        || c.withheld_indices.len() < 2
        || c.plan_identity.trim().is_empty()
        || c.plan_identity.len() > 4096
    {
        return Err(Error::Budget);
    }
    for value in [
        c.coefficient_relative_tolerance,
        c.maximum_training_relative_error,
        c.maximum_withheld_relative_error,
        c.maximum_absolute_error_s,
        c.reciprocal_absolute_tolerance_s,
    ] {
        if !value.is_finite() || value <= 0. {
            return Err(Error::InvalidInput("positive finite fit gates".into()));
        }
    }
    for basis in &c.basis {
        basis.validate()?;
    }
    let mut used = std::collections::BTreeSet::new();
    for &i in c.training_indices.iter().chain(&c.withheld_indices) {
        if i >= data.samples.len() || !used.insert(i) {
            return Err(Error::InvalidInput(
                "disjoint exact training/withheld index roster".into(),
            ));
        }
    }
    if used.len() != data.samples.len() {
        return Err(Error::InvalidInput(
            "every extraction sample must be assigned once".into(),
        ));
    }
    let ports = data.binding.port_names.len();
    for sample in &data.samples {
        for i in 0..ports {
            for j in 0..ports {
                let a = Complex64::from(sample.admittance_s[i * ports + j]);
                let b = Complex64::from(sample.admittance_s[j * ports + i]);
                if (a - b).norm() > c.reciprocal_absolute_tolerance_s {
                    return Err(Error::Unsupported(
                        "nonreciprocal extraction cannot be fitted by reciprocal Foster basis"
                            .into(),
                    ));
                }
            }
        }
    }
    Ok(())
}
fn compare(
    data: &ExtractionSamples,
    model: &PassiveStateSpace,
    indices: &[usize],
) -> Result<Comparison> {
    let mut squared = 0f64;
    let mut reference = 0f64;
    let mut maximum = 0f64;
    let prepared = model.prepare_admittance()?;
    for &i in indices {
        let sample = &data.samples[i];
        let actual = prepared.admittance(sample.frequency_hz)?;
        for (a, b) in actual.iter().zip(&sample.admittance_s) {
            let b = Complex64::from(*b);
            let difference = (*a - b).norm();
            squared = squared.hypot(difference);
            reference = reference.hypot(b.norm());
            maximum = maximum.max(difference);
        }
    }
    let relative = squared / reference.max(f64::MIN_POSITIVE);
    if !relative.is_finite() {
        return Err(Error::NonFinite);
    }
    Ok(Comparison {
        count: indices.len(),
        relative_frobenius_error: relative,
        maximum_absolute_error_s: maximum,
    })
}
pub fn fit_passive(data: &ExtractionSamples, controls: &FitControls) -> Result<FitReport> {
    let started = Instant::now();
    validate(data, controls)?;
    let ports = data.binding.port_names.len();
    let k = controls.basis.len();
    let n = controls.training_indices.len();
    let basis = controls
        .training_indices
        .iter()
        .map(|&i| {
            controls
                .basis
                .iter()
                .map(|b| b.value(data.samples[i].frequency_hz))
                .collect::<Result<Vec<_>>>()
        })
        .collect::<Result<Vec<_>>>()?;
    let mut gram = DMatrix::<f64>::zeros(k, k);
    let mut target = vec![vec![0.; ports * ports]; k];
    for (row, &index) in basis.iter().zip(&controls.training_indices) {
        for i in 0..k {
            for j in 0..k {
                gram[(i, j)] += (row[i].conj() * row[j]).re / (n as f64);
            }
            for (entry, value) in data.samples[index].admittance_s.iter().enumerate() {
                target[i][entry] += (row[i].conj() * Complex64::from(*value)).re / (n as f64);
            }
        }
    }
    if gram.iter().any(|v| !v.is_finite()) || target.iter().flatten().any(|v| !v.is_finite()) {
        return Err(Error::NonFinite);
    }
    let scales: Vec<f64> = (0..k).map(|j| gram[(j, j)].sqrt()).collect();
    if scales.iter().any(|v| !v.is_finite() || *v <= 0.) {
        return Err(Error::Singular);
    }
    // Optimize U_i=scale_i*C_i. Positive scalar scaling preserves each PSD
    // cone while equilibrating weak loss and strong storage basis columns.
    for i in 0..k {
        for j in 0..k {
            gram[(i, j)] /= scales[i] * scales[j];
        }
        for value in &mut target[i] {
            *value /= scales[i];
        }
    }
    let eigen = SymmetricEigen::new(gram.clone());
    let lipschitz = eigen.eigenvalues.max();
    if !lipschitz.is_finite() || lipschitz <= 0. {
        return Err(Error::Singular);
    }
    let step = 1. / lipschitz;
    // Linear least squares is an initializer, never the passivity admission.
    // Solve the stacked real/imag design directly; normal equations square
    // the condition number and can destroy tiny physical dissipation terms.
    let design = DMatrix::from_fn(2 * n, k, |i, j| {
        let value = basis[i / 2][j];
        (if i % 2 == 0 { value.re } else { value.im }) / scales[j]
    });
    let values = DMatrix::from_fn(2 * n, ports * ports, |i, j| {
        let value = data.samples[controls.training_indices[i / 2]].admittance_s[j];
        if i % 2 == 0 { value.re } else { value.im }
    });
    let initial = design
        .svd(true, true)
        .solve(&values, 1e-14 * (n as f64).sqrt())
        .map_err(|_| Error::Singular)?;
    let mut coefficients = (0..k)
        .map(|i| {
            psd_projection(
                &(0..ports * ports)
                    .map(|j| initial[(i, j)])
                    .collect::<Vec<_>>(),
                ports,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let mut accelerated = coefficients.clone();
    let mut momentum = 1f64;
    let mut iterations = 0;
    let mut stationary = false;
    let mut relative_step = f64::MAX;
    // Accelerated projected gradient solves the convex PSD-constrained problem.
    // Full symmetric matrix coefficients retain all mutual-port coupling.
    for iteration in 0..controls.maximum_iterations {
        let mut next = Vec::with_capacity(k);
        for i in 0..k {
            let mut candidate = accelerated[i].clone();
            for entry in 0..ports * ports {
                let gradient = (0..k)
                    .map(|j| gram[(i, j)] * accelerated[j][entry])
                    .sum::<f64>()
                    - target[i][entry];
                candidate[entry] -= step * gradient;
            }
            next.push(psd_projection(&candidate, ports)?);
        }
        let mut delta = 0f64;
        let mut scale = 0f64;
        for i in 0..k {
            for (a, b) in next[i].iter().zip(&coefficients[i]) {
                delta = delta.hypot((a - b) / scales[i]);
                scale = scale.hypot(*a / scales[i]);
            }
        }
        relative_step = delta / scale.max(f64::MIN_POSITIVE);
        if !relative_step.is_finite() {
            return Err(Error::NonFinite);
        }
        let next_momentum = 0.5 * (1. + (1. + 4. * momentum * momentum).sqrt());
        let extrapolation = (momentum - 1.) / next_momentum;
        accelerated = next
            .iter()
            .zip(&coefficients)
            .map(|(a, b)| {
                a.iter()
                    .zip(b)
                    .map(|(a, b)| a + extrapolation * (a - b))
                    .collect::<Vec<_>>()
            })
            .collect();
        coefficients = next;
        momentum = next_momentum;
        iterations = iteration + 1;
        if relative_step <= controls.coefficient_relative_tolerance {
            stationary = true;
            break;
        }
    }
    let terms = controls
        .basis
        .iter()
        .cloned()
        .zip(coefficients)
        .enumerate()
        .map(|(i, (basis, mut coefficient_s))| {
            for value in &mut coefficient_s {
                *value /= scales[i];
            }
            FosterTerm {
                basis,
                coefficient_s,
            }
        })
        .collect::<Vec<_>>();
    let first = data.samples.first().ok_or(Error::Dimension)?.frequency_hz;
    let last = data.samples.last().ok_or(Error::Dimension)?.frequency_hz;
    // A fitted positive-real extension is not measured DC evidence. Only an
    // explicit original DC sample enables the DC path needed by bias/HB.
    let coverage = Coverage {
        minimum_hz: first,
        maximum_hz: last,
        dc_valid: first == 0.,
    };
    let model = synthesize_foster(ports, &terms, &coverage)?;
    let training = compare(data, &model, &controls.training_indices)?;
    let withheld = compare(data, &model, &controls.withheld_indices)?;
    let accepted = training.relative_frobenius_error <= controls.maximum_training_relative_error
        && withheld.relative_frobenius_error <= controls.maximum_withheld_relative_error
        && training.maximum_absolute_error_s <= controls.maximum_absolute_error_s
        && withheld.maximum_absolute_error_s <= controls.maximum_absolute_error_s;
    let failure = (!accepted).then(|| {
        "frozen training/withheld admittance gate failed; model remains unadmitted".into()
    });
    Ok(FitReport{accepted,physical_qualified:false,failure,plan_identity:controls.plan_identity.clone(),extraction:data.clone(),terms,model,
        training,withheld,iterations,optimization_stationary:stationary,maximum_coefficient_relative_step:relative_step,
        complete_wall_s:started.elapsed().as_secs_f64(),passivity_method:"analytic positive-real Foster basis; PSD matrix coefficients; energy-state P=I KYP certificate (not grid-only passivity)".into(),
        optimization_method:"PSD-projected column-scaled direct-design SVD initialization plus FISTA matrix-cone iterations; original sample gates unchanged".into()})
}
