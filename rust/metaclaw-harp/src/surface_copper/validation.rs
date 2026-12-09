//! SF-01 readout and retained-operator checks for exact-discrete solutions
//! (`copper_frequency_validation.py`). Harmonic arrays are never installed
//! into a propagating engine; this does not qualify the physical mesh.
//!
//! Python's `zero_start_check` drives a fresh native Gaussian trajectory and
//! is an engine integration, not ported here; its output comparison
//! ([`compare_outputs`]) and harmonic readout ([`harmonic_outputs`]) are.

use super::{
    C64, Result,
    complex::{ZERO, norm},
    frequency::{HarmonicInput, stretched_curls},
    refuse,
};
use crate::Error;
use core::f64::consts::TAU;

/// Native power-monitor surface (`ev.surface`): field samples and the
/// `(e, h0, h1, w0, w1, area)` Poynting quadrature terms.
#[derive(Clone, Copy, Debug)]
pub struct PowerSurface<'a> {
    pub indices: &'a [usize],
    pub magnetic: &'a [bool],
    pub scales: &'a [f64],
    pub terms: &'a [[f64; 6]],
}

/// Inputs to [`harmonic_outputs`] (the Evaluator facts Python reads).
#[derive(Clone, Copy, Debug)]
pub struct ReadoutInput<'a> {
    pub frequency: f64,
    pub dt: f64,
    pub port_indices: &'a [usize],
    pub g: &'a [f64],
    pub surface: PowerSurface<'a>,
    pub copper_loss: &'a [f64],
    pub dielectric_loss: &'a [f64],
    /// Copper surface poles; `None` uses the volume copper-loss quadrature.
    pub copper_poles: Option<&'a [f64]>,
}

/// SF-01 harmonic outputs (single frequency).
#[derive(Clone, Debug, PartialEq)]
pub struct HarmonicOutputs {
    pub s11: C64,
    pub impedance_ohm: C64,
    pub normalized_voltage: C64,
    pub normalized_current: C64,
    pub prad_over_pinc: f64,
    pub pcu_over_pinc: f64,
    pub pdiel_over_pinc: f64,
    pub incident_power_w: f64,
    pub accepted_power_w: f64,
    pub radiated_power_w: f64,
    pub copper_power_w: f64,
    pub dielectric_power_w: f64,
    pub power_balance_fraction_incident: f64,
    pub surface_field_per_source_v: Vec<C64>,
    pub midpoint_material_power_factor: f64,
}

/// `harmonic_outputs`: production power quadratures applied to phasors.
/// Terminal V is midpoint averaged (`cos(theta/2) g.E`); physical material
/// powers use integer-clock phasors with no midpoint cosine.
pub fn harmonic_outputs(
    input: &ReadoutInput<'_>,
    electric: &[C64],
    magnetic: &[C64],
    copper: &[C64],
) -> Result<HarmonicOutputs> {
    let ne = input.copper_loss.len();
    if electric.len() != ne
        || input.dielectric_loss.len() != ne
        || electric.iter().chain(magnetic).any(|v| !v.is_finite())
    {
        return Err(refuse(
            Error::Shape,
            "Retained harmonic field shape/value mismatch",
        ));
    }
    let s = input.surface;
    if s.indices.len() != s.magnetic.len() || s.indices.len() != s.scales.len() {
        return Err(refuse(
            Error::Shape,
            "Power surface arrays are inconsistent",
        ));
    }
    let theta = TAU * input.frequency * input.dt;
    let cosine = (theta / 2.).cos();
    let mut dot = ZERO;
    for (&i, &g) in input.port_indices.iter().zip(input.g) {
        dot += electric[i].scale(g);
    }
    let voltage = dot.scale(cosine);
    let current = (C64::real(1.) - voltage) / C64::real(50.);
    let mut fields = Vec::with_capacity(s.indices.len());
    for m in 0..s.indices.len() {
        let source = if s.magnetic[m] { magnetic } else { electric };
        let value = *source.get(s.indices[m]).ok_or(refuse(
            Error::InvalidIndex,
            "Power surface index outside the field",
        ))?;
        fields.push(value.scale(s.scales[m]));
    }
    let mut radiation = 0.;
    for t in s.terms {
        let (e, h0, h1) = (t[0] as usize, t[1] as usize, t[2] as usize);
        if [e, h0, h1].iter().any(|&i| i >= fields.len()) {
            return Err(refuse(
                Error::InvalidIndex,
                "Power quadrature term outside the surface",
            ));
        }
        let h = fields[h0].scale(t[3]) + fields[h1].scale(t[4]);
        radiation += 0.5 * t[5] * (fields[e] * h.conj()).re;
    }
    let quadratic = |rates: &[f64]| -> f64 {
        0.5 * rates
            .iter()
            .zip(electric)
            .map(|(r, e)| r * e.norm_sqr())
            .sum::<f64>()
    };
    let mut copper_power = quadratic(input.copper_loss);
    let dielectric = quadratic(input.dielectric_loss);
    if let Some(poles) = input.copper_poles {
        let nk = poles.len();
        if nk == 0 || !copper.len().is_multiple_of(nk) || copper.iter().any(|v| !v.is_finite()) {
            return Err(refuse(
                Error::Shape,
                "Retained copper auxiliary shape/value mismatch",
            ));
        }
        let mut total = 0.;
        for (index, q) in copper.iter().enumerate() {
            total += poles[index % nk] * q.norm_sqr();
        }
        copper_power = 0.5 * total;
    }
    let accepted = 0.5 * (voltage * current.conj()).re;
    let incident = (voltage + current.scale(50.)).norm_sqr() / 400.;
    Ok(HarmonicOutputs {
        s11: (voltage - current.scale(50.)) / (voltage + current.scale(50.)),
        impedance_ohm: voltage / current,
        normalized_voltage: voltage,
        normalized_current: current,
        prad_over_pinc: radiation / incident,
        pcu_over_pinc: copper_power / incident,
        pdiel_over_pinc: dielectric / incident,
        incident_power_w: incident,
        accepted_power_w: accepted,
        radiated_power_w: radiation,
        copper_power_w: copper_power,
        dielectric_power_w: dielectric,
        power_balance_fraction_incident: (accepted - radiation - copper_power - dielectric)
            / incident,
        surface_field_per_source_v: fields,
        midpoint_material_power_factor: cosine * cosine,
    })
}

/// Output comparison errors and the prospective SF-01 limits.
#[derive(Clone, Debug, PartialEq)]
pub struct OutputComparison {
    pub s11_absolute: f64,
    pub impedance_relative: f64,
    pub prad_over_pinc_absolute: f64,
    pub pcu_over_pinc_absolute: f64,
    pub pdiel_over_pinc_absolute: f64,
    pub passed: bool,
}

/// `compare_outputs`: SF-01 diagnostic criteria (distinct from continuum gates).
pub fn compare_outputs(actual: &HarmonicOutputs, reference: &HarmonicOutputs) -> OutputComparison {
    let s11_absolute = (actual.s11 - reference.s11).abs();
    let impedance_relative = (actual.impedance_ohm - reference.impedance_ohm).abs()
        / reference.impedance_ohm.abs().max(1e-300);
    let prad = (actual.prad_over_pinc - reference.prad_over_pinc).abs();
    let pcu = (actual.pcu_over_pinc - reference.pcu_over_pinc).abs();
    let pdiel = (actual.pdiel_over_pinc - reference.pdiel_over_pinc).abs();
    let checks = [
        (s11_absolute, 1e-5),
        (impedance_relative, 1e-4),
        (prad, 1e-5),
        (pcu, 1e-5),
        (pdiel, 1e-5),
    ];
    OutputComparison {
        s11_absolute,
        impedance_relative,
        prad_over_pinc_absolute: prad,
        pcu_over_pinc_absolute: pcu,
        pdiel_over_pinc_absolute: pdiel,
        passed: checks.iter().all(|(v, limit)| v.is_finite() && v <= limit),
    }
}

/// Relative residuals of retained arrays under the current operator.
#[derive(Clone, Debug, PartialEq)]
pub struct RetainedResiduals {
    pub electric_equation: f64,
    pub magnetic_equation: f64,
    pub copper_auxiliary: Option<f64>,
    pub electric_cpml_initial: f64,
    pub magnetic_cpml_initial: f64,
}

impl RetainedResiduals {
    pub fn max(&self) -> f64 {
        [
            self.electric_equation,
            self.magnetic_equation,
            self.copper_auxiliary.unwrap_or(0.),
            self.electric_cpml_initial,
            self.magnetic_cpml_initial,
        ]
        .into_iter()
        .fold(f64::NEG_INFINITY, f64::max)
    }
}

/// Retained harmonic arrays (`electric_phasor` etc.).
#[derive(Clone, Copy, Debug)]
pub struct RetainedArrays<'a> {
    pub electric: &'a [C64],
    pub magnetic: &'a [C64],
    pub copper: &'a [C64],
    pub electric_cpml_initial: &'a [C64],
    pub magnetic_cpml_initial: &'a [C64],
}

/// Numeric part of `retained_operator_check`: apply the current discrete
/// operator to retained arrays without solving again. Python fixes the
/// frequency at 60 GHz; it is explicit here. Receipt identity (preparation
/// keys, native identity) is the caller's separate binding check.
pub fn retained_operator_residuals(
    input: &HarmonicInput<'_>,
    frequency: f64,
    arrays: &RetainedArrays<'_>,
) -> Result<RetainedResiduals> {
    input.layout()?;
    let facts = &input.facts;
    let (e, h) = (arrays.electric, arrays.magnetic);
    if e.len() != facts.ne || h.len() != facts.nh {
        return Err(refuse(
            Error::Shape,
            "Retained harmonic field shape/value mismatch",
        ));
    }
    let theta = TAU * frequency * facts.dt;
    let cosine = (theta / 2.).cos();
    let omega = 2. * (theta / 2.).sin() / facts.dt;
    let curls = stretched_curls(input, frequency)?;
    let effective = C64::imag(omega).div_python(C64::real(cosine)).im;
    let mut copper_error = None;
    if facts.copper.is_some() {
        let q = facts.copper_phasor(e, effective);
        if q.len() != arrays.copper.len() {
            return Err(refuse(
                Error::Shape,
                "Retained copper auxiliary shape/value mismatch",
            ));
        }
        let difference: Vec<C64> = q.iter().zip(arrays.copper).map(|(a, b)| *a - *b).collect();
        copper_error = Some(norm(&difference) / norm(&q).max(1e-300));
    }
    let loss = facts.complex_loss(effective);
    let g = facts.full_g();
    let mut dot = ZERO;
    for (gi, ei) in g.iter().zip(e) {
        dot += ei.scale(*gi);
    }
    let che = curls.ch.matvec(e);
    let curl = curls.ce.matvec(&che);
    let k = C64::imag(cosine).div_python(C64::real(omega));
    let port_factor = C64::imag(cosine).div_python(C64::real(omega * 50.));
    let omega2 = C64::real(omega * omega);
    let rhs: Vec<C64> = g
        .iter()
        .map(|&gi| C64::imag(gi).div_numpy(C64::real(omega * 50.)))
        .collect();
    let difference: Vec<C64> = (0..facts.ne)
        .map(|i| {
            let lhs = ((curl[i].div_numpy(omega2) - e[i]) + (k * loss[i]) * e[i])
                + port_factor.scale(g[i]) * dot;
            lhs - rhs[i]
        })
        .collect();
    let free: Vec<usize> = (0..facts.ne).filter(|&i| facts.pec[i] == 0).collect();
    let project = |value: &[C64]| -> Vec<C64> {
        match facts.port_mode {
            None => free.iter().map(|&i| value[i]).collect(),
            Some(mode) => {
                let mut removed: Vec<usize> = facts
                    .port_indices
                    .iter()
                    .chain(mode.zero_indices)
                    .copied()
                    .collect();
                removed.sort_unstable();
                removed.dedup();
                let length = mode.u.iter().map(|u| u * u).sum::<f64>().sqrt();
                let mut out: Vec<C64> = free
                    .iter()
                    .filter(|i| removed.binary_search(i).is_err())
                    .map(|&i| value[i])
                    .collect();
                let mut trace = ZERO;
                for (&i, &u) in facts.port_indices.iter().zip(mode.u) {
                    trace += value[i].scale(u / length);
                }
                out.push(trace);
                out
            }
        }
    };
    let electric_equation = norm(&project(&difference)) / norm(&project(&rhs));
    let magnetic_residual: Vec<C64> = h
        .iter()
        .zip(&che)
        .map(|(hv, c)| C64::imag(omega) * *hv + *c)
        .collect();
    let magnetic_equation = norm(&magnetic_residual) / norm(&che);
    let check = |actual: &[C64], expected: Vec<C64>| -> f64 {
        let difference: Vec<C64> = actual.iter().zip(&expected).map(|(a, b)| *a - *b).collect();
        norm(&difference) / norm(&expected).max(1e-300)
    };
    let electric_cpml_initial = check(
        arrays.electric_cpml_initial,
        curls
            .he
            .matvec(h)
            .into_iter()
            .map(|v| v * C64::cis(-0.5 * theta))
            .collect(),
    );
    let magnetic_cpml_initial = check(
        arrays.magnetic_cpml_initial,
        curls
            .hh
            .matvec(e)
            .into_iter()
            .map(|v| v * C64::cis(-theta))
            .collect(),
    );
    Ok(RetainedResiduals {
        electric_equation,
        magnetic_equation,
        copper_auxiliary: copper_error,
        electric_cpml_initial,
        magnetic_cpml_initial,
    })
}

/// `retained_operator_check`: residuals plus the tolerance gate (default
/// 1e-10 in Python); a failure is a refusal.
pub fn retained_operator_check(
    input: &HarmonicInput<'_>,
    frequency: f64,
    arrays: &RetainedArrays<'_>,
    tolerance: f64,
) -> Result<RetainedResiduals> {
    let residuals = retained_operator_residuals(input, frequency, arrays)?;
    if residuals.max() > tolerance {
        return Err(refuse(
            Error::InvalidCoefficient,
            "Retained arrays do not satisfy current discrete operator",
        ));
    }
    Ok(residuals)
}
