//! Observed single-line-mode extraction. No field propagation happens here.
//!
//! Phasors use exp(+i omega t), with their DFT using exp(-i omega t).
//! Increasing x points into the network: V(x)=V+ exp(-gamma x)+V- exp(gamma x)
//! and I(x)=(V+ exp(-gamma x)-V- exp(gamma x))/Zc. All input currents must
//! already be referred to the voltage plane and clock. This module is opt-in;
//! the existing real-reference terminal arithmetic is not used or changed.

use crate::observe::Complex64;
use nalgebra::{Complex, DMatrix};

type C = Complex<f64>;

/// Frozen algebraic conditioning floor, independent of any qualification run.
pub const MIN_MODAL_SEPARATION: f64 = 1e-4;
/// Actual linear measurement-error amplification admitted for H interpolation.
/// Unlike the three-voltage separation floor, this is finite at gamma=0.
pub const MAX_CURRENT_INTERPOLATION_AMPLIFICATION: f64 = 1. / MIN_MODAL_SEPARATION;
const RELATIVE_POWER_FLOOR: f64 = 1e-24;
/// Algebraic admission, frozen before the continuation solves.
pub const MAX_MODE_RESIDUAL: f64 = 1e-3;
pub const MAX_NEGATIVE_ATTENUATION_LENGTH: f64 = 0.01;
pub const TELEGRAPH_CONDITION_THRESHOLD: f64 = 1e4;

/// One excitation's three voltage sections, then its centered loop current.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModeObservation {
    /// V(d-s), V(d), V(d+s), with positive d into the structure.
    pub voltages: [Complex64; 3],
    pub current: Complex64,
}

/// Voltage and centered current at each of the same three physical sections.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TelegraphObservation {
    pub voltages: [Complex64; 3],
    pub currents: [Complex64; 3],
}

/// One frequency's least-squares line definition and all excitation waves.
#[derive(Clone, Debug, PartialEq)]
pub struct ModeExtraction {
    pub gamma_per_m: Complex64,
    pub zc_ohm: Complex64,
    pub forward: Vec<Complex64>,
    pub backward: Vec<Complex64>,
    pub incident: Vec<Complex64>,
    pub reflected: Vec<Complex64>,
    /// Relative L2 residual of the three-section voltage recurrence.
    pub gamma_residual: f64,
    /// Relative L2 residual of V+ - V- = Zc I over all excitations.
    pub impedance_residual: f64,
    pub voltage_condition: f64,
    pub wave_condition: f64,
    pub telegraph_residual: Option<f64>,
    pub extraction_method: &'static str,
}

fn native(z: Complex64) -> C {
    C::new(z.re, z.im)
}

fn public(z: C) -> Complex64 {
    Complex64 { re: z.re, im: z.im }
}

fn finite(z: C) -> bool {
    z.re.is_finite() && z.im.is_finite()
}

/// Move a DFT accumulated with the reference clock to the sample's true clock.
/// `offset` is sample time minus reference time. An H sample half a step
/// earlier than E therefore passes -dt/2 and receives exp(+i omega dt/2).
pub fn align_time_sample(
    value: Complex64,
    frequency_hz: f64,
    sample_time_minus_reference_s: f64,
) -> Result<Complex64, String> {
    if !finite(native(value))
        || !frequency_hz.is_finite()
        || frequency_hz < 0.
        || !sample_time_minus_reference_s.is_finite()
    {
        return Err("Line-mode clock correction requires finite samples and frequency".into());
    }
    let angle = -std::f64::consts::TAU * frequency_hz * sample_time_minus_reference_s;
    let corrected = native(value) * C::from_polar(1., angle);
    if !finite(corrected) {
        return Err("Line-mode clock correction produced a nonfinite sample".into());
    }
    Ok(public(corrected))
}

/// Center two H loops at x-h/2 and x+h/2 on the E section x, exactly for a
/// superposition of the forward/backward line mode (including loss).
pub fn centered_staggered_current(
    left: Complex64,
    right: Complex64,
    gamma_per_m: Complex64,
    cell_length_m: f64,
) -> Result<Complex64, String> {
    if ![left, right, gamma_per_m]
        .into_iter()
        .all(|z| finite(native(z)))
        || !cell_length_m.is_finite()
        || cell_length_m <= 0.
    {
        return Err(
            "Line-mode spatial correction requires finite samples and positive spacing".into(),
        );
    }
    let divisor = (native(gamma_per_m) * (0.5 * cell_length_m)).cosh() * 2.;
    let amplification = 2. / divisor.norm();
    if !finite(divisor)
        || !amplification.is_finite()
        || amplification > MAX_CURRENT_INTERPOLATION_AMPLIFICATION
    {
        return Err("Line-mode staggered current is ill-conditioned at this cell spacing".into());
    }
    let corrected = (native(left) + native(right)) / divisor;
    if !finite(corrected) {
        return Err("Line-mode spatial correction produced a nonfinite sample".into());
    }
    Ok(public(corrected))
}

/// Center loops on a graded grid. The two loop centers are respectively
/// `left_distance_m` before and `right_distance_m` after the voltage section.
/// The sinhc form keeps the gamma=0 limit explicit. Admission uses the sum of
/// the two interpolation weight magnitudes, not the vanishing sinh numerator
/// and denominator separately. The voltage-wave separation floor is unchanged.
pub fn centered_offset_current(
    left: Complex64,
    right: Complex64,
    gamma_per_m: Complex64,
    left_distance_m: f64,
    right_distance_m: f64,
) -> Result<Complex64, String> {
    if ![left, right, gamma_per_m]
        .into_iter()
        .all(|z| finite(native(z)))
        || !left_distance_m.is_finite()
        || !right_distance_m.is_finite()
        || left_distance_m <= 0.
        || right_distance_m <= 0.
    {
        return Err(
            "Line-mode graded spatial correction requires finite samples and positive offsets"
                .into(),
        );
    }
    if left_distance_m == right_distance_m {
        return centered_staggered_current(left, right, gamma_per_m, 2. * left_distance_m);
    }
    let gamma = native(gamma_per_m);
    let distance = left_distance_m + right_distance_m;
    let denominator = sinhc(gamma * distance);
    if !finite(denominator) || denominator == C::new(0., 0.) {
        return Err("Line-mode graded current is ill-conditioned at this loop spacing".into());
    }
    let left_weight = sinhc(gamma * right_distance_m) / denominator * (right_distance_m / distance);
    let right_weight = sinhc(gamma * left_distance_m) / denominator * (left_distance_m / distance);
    let amplification = left_weight.norm() + right_weight.norm();
    if !amplification.is_finite() || amplification > MAX_CURRENT_INTERPOLATION_AMPLIFICATION {
        return Err(format!(
            "Line-mode graded current is ill-conditioned (weight amplification {amplification:.6e}, limit {MAX_CURRENT_INTERPOLATION_AMPLIFICATION:.6e})"
        ));
    }
    let corrected = native(left) * left_weight + native(right) * right_weight;
    if !finite(corrected) {
        return Err("Line-mode graded spatial correction produced a nonfinite sample".into());
    }
    Ok(public(corrected))
}

/// Analytic sinh(z)/z at the removable zero. Through z^8 at |z|<=0.1,
/// the omitted z^10/11! term is at most 2.6e-18, below binary64 roundoff.
fn sinhc(z: C) -> C {
    if z.norm_sqr() <= 0.01 {
        let q = z * z;
        C::new(1., 0.)
            + q * (C::new(1. / 6., 0.)
                + q * (C::new(1. / 120., 0.) + q * (C::new(1. / 5040., 0.) + q * (1. / 362880.))))
    } else {
        z.sinh() / z
    }
}

/// Choose a forward phase branch nearest the supplied continuous hint.
/// The real part is measured, never made positive or set to zero.
fn continuous_root(principal: C, hint: C, inverse_sinh: bool) -> Result<C, String> {
    let mut selected = None;
    let mut nearest = f64::INFINITY;
    let roots = if inverse_sinh {
        vec![principal, -principal, C::new(0., std::f64::consts::PI) - principal,
             C::new(0., std::f64::consts::PI) + principal]
    } else {
        vec![principal, -principal]
    };
    for root in roots {
        let branch = ((hint.im - root.im) / std::f64::consts::TAU).round();
        for offset in [-1., 0., 1.] {
            let candidate = root + C::new(0., (branch + offset) * std::f64::consts::TAU);
            if !finite(candidate) {
                continue;
            }
            let distance = (candidate - hint).norm();
            if distance < nearest {
                selected = Some(candidate);
                nearest = distance;
            }
        }
    }
    selected.ok_or_else(|| "Line-mode propagation has no finite continuous root".into())
}

fn admit_gamma(gamma: C, residual: f64, loss_length_m: f64) -> Result<(), String> {
    if !finite(gamma) || gamma.im <= 0. || !loss_length_m.is_finite() || loss_length_m <= 0. {
        return Err("Line-mode propagation requires finite forward gamma and positive box length".into());
    }
    if !residual.is_finite() || residual > MAX_MODE_RESIDUAL {
        return Err(format!("Line-mode recurrence residual {residual:.6e} exceeds {MAX_MODE_RESIDUAL:.6e}"));
    }
    if gamma.re < 0. && gamma.re.abs() * loss_length_m > MAX_NEGATIVE_ATTENUATION_LENGTH {
        return Err(format!("Line-mode negative measured attenuation exceeds its box-length bound (|alpha| L={:.6e}, limit {MAX_NEGATIVE_ATTENUATION_LENGTH:.6e})", gamma.re.abs() * loss_length_m));
    }
    Ok(())
}

fn recurrence_estimate(
    observations: &[ModeObservation],
    spacing_m: f64,
    branch_hint: Complex64,
) -> Result<(C, f64, f64), String> {
    if observations.is_empty()
        || !spacing_m.is_finite()
        || spacing_m <= 0.
        || !finite(native(branch_hint))
        || observations.iter().any(|o| o.voltages.iter().any(|z| !finite(native(*z))))
    {
        return Err("Line-mode extraction requires finite complete observations and positive spacing".into());
    }
    let mut numerator = C::new(0., 0.);
    let mut denominator = 0.;
    let mut voltage_power = 0.;
    for o in observations {
        let [vm, v0, vp] = o.voltages.map(native);
        let center = v0 * 2.;
        numerator += center.conj() * (vm + vp);
        denominator += center.norm_sqr();
        voltage_power += vm.norm_sqr() + center.norm_sqr() + vp.norm_sqr();
    }
    if !voltage_power.is_finite() || voltage_power <= 0.
        || denominator <= RELATIVE_POWER_FLOOR * voltage_power
    {
        return Err("Line-mode propagation estimate has an unresolved voltage node in every excitation".into());
    }
    let recurrence = numerator / denominator;
    let principal = recurrence.acosh();
    if !finite(principal) {
        return Err("Line-mode propagation estimate is nonfinite".into());
    }
    // At exact unity the voltage recurrence contains no phase information;
    // retain the finite hint only to choose the telegraph fallback.
    let gs = if principal == C::new(0., 0.) {
        native(branch_hint) * spacing_m
    } else {
        continuous_root(principal, native(branch_hint) * spacing_m, false)?
    };
    let recurrence_error = observations.iter().map(|o| {
        let [vm, v0, vp] = o.voltages.map(native);
        (vm + vp - recurrence * v0 * 2.).norm_sqr()
    }).sum::<f64>();
    let residual = (recurrence_error / voltage_power).sqrt();
    let difference = (recurrence - C::new(1., 0.)).norm();
    let condition = if difference > 0. { (1. + recurrence.norm()) / difference } else { f64::INFINITY };
    Ok((gs / spacing_m, residual, condition))
}

/// Voltage-only extraction retained for callers with no side-plane currents.
/// Production extraction passes the physical box length to the bounded API.
/// Small measured negative attenuation is admitted; it is never clamped.
pub fn propagation_constant(
    observations: &[ModeObservation],
    spacing_m: f64,
    branch_hint: Complex64,
) -> Result<(Complex64, f64), String> {
    propagation_constant_with_length(observations, spacing_m, branch_hint, 2. * spacing_m)
}

pub fn propagation_constant_with_length(
    observations: &[ModeObservation],
    spacing_m: f64,
    branch_hint: Complex64,
    loss_length_m: f64,
) -> Result<(Complex64, f64), String> {
    let (gamma, residual, _) = recurrence_estimate(observations, spacing_m, branch_hint)?;
    if (gamma * spacing_m).sinh().norm() < MIN_MODAL_SEPARATION {
        return Err(format!("Line-mode voltage sections are ill-conditioned near a half-wave spacing (|sinh(gamma s)|={:.6e})", (gamma * spacing_m).sinh().norm()));
    }
    admit_gamma(gamma, residual, loss_length_m)?;
    Ok((public(gamma), residual))
}

fn voltage_wave_condition(gs: C) -> f64 {
    let p = gs.exp();
    let m = (-gs).exp();
    let plus = (p + m).norm_sqr() + 2.;
    let minus = (p - m).norm_sqr();
    (plus.max(minus) / plus.min(minus)).sqrt()
}

/// Extract the propagation constant, impedance and forward/backward waves from
/// all excitations at one frequency. Currents must share the voltage plane and
/// time; use `propagation_constant` and the centering helpers first.
pub fn extract_frequency(
    observations: &[ModeObservation],
    spacing_m: f64,
    branch_hint: Complex64,
) -> Result<ModeExtraction, String> {
    let (gamma, gamma_residual) = propagation_constant(observations, spacing_m, branch_hint)?;
    if observations.iter().any(|o| !finite(native(o.current))) {
        return Err("Line-mode extraction requires finite currents".into());
    }
    let gs = native(gamma) * spacing_m;
    let p = gs.exp();
    let m = (-gs).exp();
    let voltage_power = observations
        .iter()
        .map(|o| {
            let [vm, v0, vp] = o.voltages.map(native);
            vm.norm_sqr() + (v0 * 2.).norm_sqr() + vp.norm_sqr()
        })
        .sum::<f64>();
    // Symmetric three-row least squares, solved in sum/difference coordinates.
    // Their orthogonality avoids subtracting two almost-equal determinants.
    let plus_norm = (p + m).norm_sqr() + 2.;
    let minus_norm = (p - m).norm_sqr();
    let mut forward = Vec::with_capacity(observations.len());
    let mut backward = Vec::with_capacity(observations.len());
    let mut differences = Vec::with_capacity(observations.len());
    let mut z_numerator = C::new(0., 0.);
    let mut current_power = 0.;
    let mut difference_power = 0.;
    for o in observations {
        let [vm, v0, vp] = o.voltages.map(native);
        let common = ((p + m).conj() * (vm + vp) + v0 * 2.) / (2. * plus_norm);
        let differential = (p - m).conj() * (vm - vp) / (2. * minus_norm);
        let f = common + differential;
        let b = common - differential;
        let difference = f - b;
        let current = native(o.current);
        forward.push(f);
        backward.push(b);
        differences.push(difference);
        z_numerator += current.conj() * difference;
        current_power += current.norm_sqr();
        difference_power += difference.norm_sqr();
    }
    if !current_power.is_finite()
        || !difference_power.is_finite()
        || current_power <= 0.
        || difference_power <= RELATIVE_POWER_FLOOR * voltage_power
    {
        return Err(
            "Line-mode impedance estimate has an unresolved current node in every excitation"
                .into(),
        );
    }
    let zc = z_numerator / current_power;
    if !finite(zc) || zc.re <= 0. {
        return Err("Line-mode impedance estimate must have a finite positive real part".into());
    }
    let impedance_error = observations
        .iter()
        .zip(&differences)
        .map(|(o, d)| (*d - zc * native(o.current)).norm_sqr())
        .sum::<f64>();
    let root_zc = zc.sqrt();
    let incident = forward.iter().map(|z| public(*z / root_zc)).collect();
    let reflected = backward.iter().map(|z| public(*z / root_zc)).collect();
    Ok(ModeExtraction {
        gamma_per_m: gamma,
        zc_ohm: public(zc),
        forward: forward.into_iter().map(public).collect(),
        backward: backward.into_iter().map(public).collect(),
        incident,
        reflected,
        gamma_residual,
        impedance_residual: (impedance_error / difference_power).sqrt(),
        voltage_condition: recurrence_estimate(observations, spacing_m, branch_hint)?.2,
        wave_condition: voltage_wave_condition(gs),
        telegraph_residual: None,
        extraction_method: "three_voltage",
    })
}

/// Extract using first-derivative V/I information where the voltage second
/// difference is ill-conditioned. Currents must be centered on their matching
/// voltage planes and aligned to the E clock before calling this function.
/// The exact finite-spacing telegraph identity is sinh(gamma*s)^2=s^2*A*B;
/// no small-spacing approximation or assumed impedance is used.
pub fn extract_frequency_with_currents(
    observations: &[TelegraphObservation],
    spacing_m: f64,
    branch_hint: Complex64,
    loss_length_m: f64,
) -> Result<ModeExtraction, String> {
    if observations.iter().any(|o| o.currents.iter().any(|z| !finite(native(*z)))) {
        return Err("Line-mode extraction requires finite currents at all three planes".into());
    }
    let voltage_observations: Vec<_> = observations.iter().map(|o| ModeObservation {
        voltages: o.voltages, current: o.currents[1],
    }).collect();
    let (_, _, condition) = recurrence_estimate(&voltage_observations, spacing_m, branch_hint)?;
    if condition <= TELEGRAPH_CONDITION_THRESHOLD {
        let result = extract_frequency(&voltage_observations, spacing_m, branch_hint)?;
        admit_gamma(native(result.gamma_per_m), result.gamma_residual, loss_length_m)?;
        return Ok(result);
    }
    let mut a_numerator = C::new(0., 0.);
    let mut b_numerator = C::new(0., 0.);
    let mut current_power = 0.;
    let mut voltage_power = 0.;
    let mut dv_power = 0.;
    let mut di_power = 0.;
    for o in observations {
        let [vm, v0, vp] = o.voltages.map(native);
        let [im, i0, ip] = o.currents.map(native);
        let dv = (vm - vp) / (2. * spacing_m);
        let di = (im - ip) / (2. * spacing_m);
        a_numerator += i0.conj() * dv;
        b_numerator += v0.conj() * di;
        current_power += i0.norm_sqr();
        voltage_power += v0.norm_sqr();
        dv_power += dv.norm_sqr();
        di_power += di.norm_sqr();
    }
    if !(current_power > 0. && voltage_power > 0. && dv_power > 0. && di_power > 0.) {
        return Err("Line-mode telegraph estimate has an unresolved voltage, current or derivative node".into());
    }
    let a = a_numerator / current_power;
    let b = b_numerator / voltage_power;
    let principal = ((a * b).sqrt() * spacing_m).asinh();
    let gs = continuous_root(principal, native(branch_hint) * spacing_m, true)?;
    let gamma = gs / spacing_m;
    let q = gs.sinh() / spacing_m;
    let zc = a / q;
    if !finite(zc) || zc.re <= 0. {
        return Err("Line-mode telegraph impedance must have a finite positive real part".into());
    }
    let mut a_error = 0.;
    let mut b_error = 0.;
    let mut recurrence_error = 0.;
    let mut recurrence_power = 0.;
    for o in observations {
        let [vm, v0, vp] = o.voltages.map(native);
        let [im, i0, ip] = o.currents.map(native);
        a_error += ((vm - vp) / (2. * spacing_m) - a * i0).norm_sqr();
        b_error += ((im - ip) / (2. * spacing_m) - b * v0).norm_sqr();
        recurrence_error += (vm + vp - gs.cosh() * v0 * 2.).norm_sqr();
        recurrence_power += vm.norm_sqr() + (2. * v0).norm_sqr() + vp.norm_sqr();
    }
    let a_residual = (a_error / dv_power).sqrt();
    let b_residual = (b_error / di_power).sqrt();
    let telegraph_residual = a_residual.max(b_residual);
    let gamma_residual = (recurrence_error / recurrence_power).sqrt();
    admit_gamma(gamma, gamma_residual, loss_length_m)?;
    if !telegraph_residual.is_finite() || telegraph_residual > MAX_MODE_RESIDUAL {
        return Err(format!("Line-mode telegraph residual {telegraph_residual:.6e} exceeds {MAX_MODE_RESIDUAL:.6e}"));
    }
    let mut forward = Vec::with_capacity(observations.len());
    let mut backward = Vec::with_capacity(observations.len());
    let root_zc = zc.sqrt();
    for o in observations {
        let v = native(o.voltages[1]);
        let zi = zc * native(o.currents[1]);
        forward.push((v + zi) * 0.5);
        backward.push((v - zi) * 0.5);
    }
    Ok(ModeExtraction {
        gamma_per_m: public(gamma), zc_ohm: public(zc),
        incident: forward.iter().map(|z| public(*z / root_zc)).collect(),
        reflected: backward.iter().map(|z| public(*z / root_zc)).collect(),
        forward: forward.into_iter().map(public).collect(),
        backward: backward.into_iter().map(public).collect(),
        gamma_residual, impedance_residual: a_residual,
        voltage_condition: condition,
        wave_condition: voltage_wave_condition(gs),
        telegraph_residual: Some(telegraph_residual),
        extraction_method: "voltage_current_telegraph",
    })
}

/// Full mixed-basis scattering matrix B A^-1. Rows are ports; columns are
/// independent excitations. SVD supplies the 2-norm condition number, and a
/// failed admission always includes that number in its refusal sentence.
pub fn mixed_scattering(
    incident: &[Vec<Complex64>],
    reflected: &[Vec<Complex64>],
    condition_limit: f64,
) -> Result<(Vec<Vec<Complex64>>, f64), String> {
    let n = incident.len();
    if n == 0
        || reflected.len() != n
        || incident.iter().chain(reflected).any(|r| r.len() != n)
        || incident
            .iter()
            .chain(reflected)
            .flatten()
            .any(|z| !finite(native(*z)))
        || !condition_limit.is_finite()
        || condition_limit < 1.
    {
        return Err("Mixed-basis extraction requires finite complete square wave matrices".into());
    }
    let a = DMatrix::from_fn(n, n, |i, j| native(incident[i][j]));
    let b = DMatrix::from_fn(n, n, |i, j| native(reflected[i][j]));
    let singular = a.singular_values();
    let largest = singular.iter().copied().fold(0., f64::max);
    let smallest = singular.iter().copied().fold(f64::INFINITY, f64::min);
    let condition = if smallest > 0. {
        largest / smallest
    } else {
        f64::INFINITY
    };
    if !condition.is_finite() || condition > condition_limit {
        return Err(format!(
            "Mixed-basis incident matrix is ill-conditioned (condition number {condition:.6e}, limit {condition_limit:.6e})"
        ));
    }
    let solution = a
        .transpose()
        .lu()
        .solve(&b.transpose())
        .ok_or_else(|| {
            format!("Mixed-basis incident matrix is singular (condition number {condition:.6e})")
        })?
        .transpose();
    if solution.iter().any(|z| !finite(*z)) {
        return Err(format!(
            "Mixed-basis extraction is nonfinite (condition number {condition:.6e})"
        ));
    }
    Ok((
        (0..n)
            .map(|i| (0..n).map(|j| public(solution[(i, j)])).collect())
            .collect(),
        condition,
    ))
}
