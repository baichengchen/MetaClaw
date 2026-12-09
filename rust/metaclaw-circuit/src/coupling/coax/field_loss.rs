//! Balanced coherent conductor-loss measurements. Native authority stays external.
use super::{TerminalThermalCsd, terminal_thermal_csd};
use crate::{Error, Result, hb::Fourier};
use nalgebra::DMatrix;
use num_complex::Complex64 as C;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BalancedLossMeasurements {
    pub common_w: f64,
    pub differential_w: f64,
    pub real_plus_w: f64,
    pub real_minus_w: f64,
    pub imaginary_plus_w: f64,
    pub imaginary_minus_w: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FieldLossControls {
    pub reference_ohms: [f64; 2],
    pub temperature_k: f64,
    pub minimum_resolved_direct_loss_w: f64,
    pub maximum_voltage_basis_condition: f64,
    pub maximum_relative_solve_residual: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CoherentLossDrive {
    pub role: String,
    pub incident_wave_sqrt_w: [Fourier; 2],
    pub port_powers_w: [f64; 2],
    pub port_phases_deg: [f64; 2],
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BalancedLossDesign {
    pub weaker_common_differential_index: usize,
    pub beta: f64,
    pub drives: Vec<CoherentLossDrive>,
}
/// NEW prospective measurement-consistency gate. Zero here is consistency only.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CoherentPowerConsistency {
    pub measured_w: [f64; 6],
    pub predicted_w: [f64; 6],
    pub relative_error: [f64; 6],
    pub exact_zero_consistency_only: [bool; 6],
    pub relative_limit: f64,
    pub native_null_authority: bool,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FieldLossThermalReference {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub six_power_consistency: Option<CoherentPowerConsistency>,
    pub design: BalancedLossDesign,
    pub measurements: BalancedLossMeasurements,
    pub controls: FieldLossControls,
    pub q_common_differential: Vec<Fourier>,
    pub voltage_basis_rms_v_per_sqrt_w: Vec<Fourier>,
    pub terminal_loss_admittance_s: Vec<Fourier>,
    pub terminal_thermal_csd: TerminalThermalCsd,
    pub normalized_cross_magnitude: f64,
    pub voltage_basis_condition: f64,
    pub relative_congruence_residual: f64,
    pub numerical_checks_accepted: bool,
    pub physical_qualified: bool,
    pub limitation: String,
}

/// Check ALL six actual normalized physical drive vectors against a Hermitian
/// common/differential Gram. No power floor or epsilon slack enters this NEW
/// .001 relative gate. Both exact zeros confer no native resolution authority.
pub fn coherent_power_consistency(
    q: &[Fourier],
    measured: &BalancedLossMeasurements,
    drives: &[CoherentLossDrive],
) -> Result<CoherentPowerConsistency> {
    if q.len() != 4
        || drives.len() != 6
        || q.iter().any(|z| !z.re.is_finite() || !z.im.is_finite())
        || q[0].im != 0.
        || q[3].im != 0.
        || C::from(q[1]) != C::from(q[2]).conj()
    {
        return Err(invalid(
            "complete finite Hermitian Q and six actual drive vectors required",
        ));
    }
    let values = [
        measured.common_w,
        measured.differential_w,
        measured.real_plus_w,
        measured.real_minus_w,
        measured.imaginary_plus_w,
        measured.imaginary_minus_w,
    ];
    let mut predicted = [0.; 6];
    let mut errors = [0.; 6];
    let mut zero = [false; 6];
    for i in 0..6 {
        if drives[i].role
            != [
                "common",
                "differential",
                "real_plus",
                "real_minus",
                "imaginary_plus",
                "imaginary_minus",
            ][i]
            || !values[i].is_finite()
            || values[i] < 0.
            || values[i] > 1.
        {
            return Err(invalid(
                "finite nonnegative ordered measured coherent powers required",
            ));
        }
        let a = drives[i].incident_wave_sqrt_w.map(C::from);
        if a.iter().any(|z| !z.re.is_finite() || !z.im.is_finite())
            || (a.iter().map(C::norm_sqr).sum::<f64>() - 1.).abs() > 64. * f64::EPSILON
            || (0..2).any(|k| {
                !drives[i].port_powers_w[k].is_finite()
                    || !(0. ..=1.).contains(&drives[i].port_powers_w[k])
                    || !drives[i].port_phases_deg[k].is_finite()
                    || (drives[i].port_powers_w[k] - a[k].norm_sqr()).abs() > 64. * f64::EPSILON
                    || (C::from_polar(
                        drives[i].port_powers_w[k].sqrt(),
                        drives[i].port_phases_deg[k].to_radians(),
                    ) - a[k])
                        .norm()
                        > 64. * f64::EPSILON
            })
        {
            return Err(invalid(
                "actual coherent vectors must have unit incident power",
            ));
        }
        let cd = [(a[0] + a[1]) / 2_f64.sqrt(), (a[0] - a[1]) / 2_f64.sqrt()];
        predicted[i] = q[0].re * cd[0].norm_sqr()
            + q[3].re * cd[1].norm_sqr()
            + 2. * (cd[0].conj() * C::from(q[1]) * cd[1]).re;
        if !predicted[i].is_finite() || predicted[i] < 0. {
            return Err(invalid(
                "predicted coherent power is negative/nonfinite; no clipping",
            ));
        }
        let scale = values[i].abs().max(predicted[i].abs());
        if scale == 0. {
            zero[i] = true;
        } else {
            errors[i] = (values[i] - predicted[i]).abs() / scale;
        }
    }
    if errors.iter().any(|x| !x.is_finite() || *x > 0.001) {
        return Err(invalid(&format!(
            "NEW six-power consistency .001 failed: measured={values:?}; predicted={predicted:?}; relative_error={errors:?}; no floor/slack"
        )));
    }
    Ok(CoherentPowerConsistency {
        measured_w: values,
        predicted_w: predicted,
        relative_error: errors,
        exact_zero_consistency_only: zero,
        relative_limit: 0.001,
        native_null_authority: false,
    })
}

fn validate_design(design: &BalancedLossDesign) -> Result<()> {
    if design.weaker_common_differential_index > 1
        || !design.beta.is_finite()
        || design.beta <= 512. * f64::EPSILON
        || design.beta > 1.
        || design.drives.len() != 6
    {
        return Err(invalid("bounded explicit balanced source design required"));
    }
    let weak = design.beta * design.beta;
    let mut diagonal = [1., 1.];
    diagonal[design.weaker_common_differential_index] = weak;
    let expected = balanced_loss_sources(diagonal[0], diagonal[1], weak / 2.)?;
    if design.drives.iter().zip(&expected.drives).any(|(a, b)| {
        a.role != b.role
            || a.port_powers_w
                .iter()
                .zip(b.port_powers_w)
                .any(|(x, y)| !x.is_finite() || (*x - y).abs() > 64. * f64::EPSILON)
            || a.port_phases_deg
                .iter()
                .zip(b.port_phases_deg)
                .any(|(x, y)| {
                    !x.is_finite() || (*x - y).abs() > 64. * f64::EPSILON * y.abs().max(1.)
                })
            || a.incident_wave_sqrt_w
                .iter()
                .zip(b.incident_wave_sqrt_w)
                .any(|(x, y)| {
                    !x.re.is_finite()
                        || !x.im.is_finite()
                        || (C::from(*x) - C::from(y)).norm() > 64. * f64::EPSILON
                })
    }) {
        return Err(invalid(
            "explicit balanced design differs from its actual normalized drive vectors",
        ));
    }
    Ok(())
}
fn invalid(message: &str) -> Error {
    Error::InvalidInput(message.into())
}
fn drive(role: &str, cd: [C; 2]) -> Result<CoherentLossDrive> {
    let a = [
        (cd[0] + cd[1]) / 2_f64.sqrt(),
        (cd[0] - cd[1]) / 2_f64.sqrt(),
    ];
    let power = a.map(|z| z.norm_sqr());
    if power.iter().any(|p| !p.is_finite() || *p < 0.)
        || (power.iter().sum::<f64>() - 1.).abs() > 64. * f64::EPSILON
    {
        return Err(Error::NonFinite);
    }
    Ok(CoherentLossDrive {
        role: role.into(),
        incident_wave_sqrt_w: a.map(Fourier::from),
        port_powers_w: power,
        port_phases_deg: a.map(|z| {
            if z == C::default() {
                0.
            } else {
                let p = z.arg().to_degrees();
                if p == -180. { 180. } else { p }
            }
        }),
    })
}
/// All six vectors have one watt total incidence; coefficients are sqrt(watts).
pub fn balanced_loss_sources(
    common_w: f64,
    differential_w: f64,
    minimum_resolved_direct_loss_w: f64,
) -> Result<BalancedLossDesign> {
    if !minimum_resolved_direct_loss_w.is_finite()
        || minimum_resolved_direct_loss_w <= 0.
        || [common_w, differential_w]
            .iter()
            .any(|v| !v.is_finite() || *v < minimum_resolved_direct_loss_w || *v > 1.)
    {
        return Err(invalid(
            "resolved positive direct common/differential loss required; measured zero has no null authority",
        ));
    }
    let weak = usize::from(differential_w < common_w);
    let losses = [common_w, differential_w];
    let beta = losses[weak].sqrt() / losses[1 - weak].sqrt();
    if !beta.is_finite() || beta <= 512. * f64::EPSILON || beta > 1. {
        return Err(invalid(
            "balanced source coefficient is not numerically representable",
        ));
    }
    let normal = (1. + beta * beta).sqrt();
    let mut drives = vec![
        drive("common", [C::new(1., 0.), C::default()])?,
        drive("differential", [C::default(), C::new(1., 0.)])?,
    ];
    for (name, strong) in [
        ("real_plus", C::new(beta, 0.)),
        ("real_minus", C::new(-beta, 0.)),
        ("imaginary_plus", C::new(0., beta)),
        ("imaginary_minus", C::new(0., -beta)),
    ] {
        let mut v = [C::default(); 2];
        v[weak] = C::new(1. / normal, 0.);
        v[1 - weak] = strong / normal;
        drives.push(drive(name, v)?);
    }
    Ok(BalancedLossDesign {
        weaker_common_differential_index: weak,
        beta,
        drives,
    })
}
/// Column basis is common/differential, rows are the two physical RMS ports.
/// This formula requires separately proven real-reference power-wave authority.
pub fn real_reference_voltage_basis(
    scattering: &[Fourier],
    reference_ohms: [f64; 2],
) -> Result<Vec<Fourier>> {
    if scattering.len() != 4 {
        return Err(Error::Dimension);
    }
    if reference_ohms != [50., 50.]
        || scattering
            .iter()
            .any(|z| !z.re.is_finite() || !z.im.is_finite())
    {
        return Err(invalid(
            "explicit real 50-ohm complete two-port scattering basis required",
        ));
    }
    let u = DMatrix::from_row_slice(
        2,
        2,
        &[
            C::new(1., 0.),
            C::new(1., 0.),
            C::new(1., 0.),
            C::new(-1., 0.),
        ],
    ) / C::new(2_f64.sqrt(), 0.);
    let s = DMatrix::from_row_slice(
        2,
        2,
        &scattering.iter().copied().map(C::from).collect::<Vec<_>>(),
    );
    let v = (DMatrix::<C>::identity(2, 2) + s) * u * C::new(50_f64.sqrt(), 0.);
    Ok((0..2)
        .flat_map(|i| (0..2).map(move |j| (i, j)))
        .map(|(i, j)| v[(i, j)].into())
        .collect())
}
/// Reconstruct all correlations without subtracting a strong loss to get weak loss.
/// Caller supplies independently calibrated coherent RMS terminal-voltage columns.
pub fn field_loss_thermal_reference(
    measurements: &BalancedLossMeasurements,
    voltage_basis_rms_v_per_sqrt_w: &[Fourier],
    controls: &FieldLossControls,
) -> Result<FieldLossThermalReference> {
    let design = balanced_loss_sources(
        measurements.common_w,
        measurements.differential_w,
        controls.minimum_resolved_direct_loss_w,
    )?;
    field_loss_thermal_reference_with_design(
        measurements,
        voltage_basis_rms_v_per_sqrt_w,
        controls,
        &design,
    )
}

/// Same original resolution/PSD/conditioning gates, with an explicit source
/// design for physical partitions measured under a shared coherent roster.
pub fn field_loss_thermal_reference_with_design(
    measurements: &BalancedLossMeasurements,
    voltage_basis_rms_v_per_sqrt_w: &[Fourier],
    controls: &FieldLossControls,
    design: &BalancedLossDesign,
) -> Result<FieldLossThermalReference> {
    validate_design(design)?;
    if controls.reference_ohms != [50., 50.]
        || !controls.temperature_k.is_finite()
        || controls.temperature_k <= 0.
        || !controls.maximum_voltage_basis_condition.is_finite()
        || !(1.0..=1e12).contains(&controls.maximum_voltage_basis_condition)
        || !controls.maximum_relative_solve_residual.is_finite()
        || controls.maximum_relative_solve_residual <= 0.
        || controls.maximum_relative_solve_residual > 1e-10
    {
        return Err(invalid(
            "bounded real-reference field-loss conditioning, temperature and residual controls required",
        ));
    }
    if !controls.minimum_resolved_direct_loss_w.is_finite()
        || controls.minimum_resolved_direct_loss_w <= 0.
        || [measurements.common_w, measurements.differential_w]
            .iter()
            .any(|v| !v.is_finite() || *v < controls.minimum_resolved_direct_loss_w || *v > 1.)
    {
        return Err(invalid(
            "resolved positive direct common/differential loss required; measured zero has no null authority",
        ));
    }
    let observed = [
        measurements.real_plus_w,
        measurements.real_minus_w,
        measurements.imaginary_plus_w,
        measurements.imaginary_minus_w,
    ];
    if observed
        .iter()
        .any(|v| !v.is_finite() || *v < 0. || *v > 1.)
    {
        return Err(invalid(
            "finite nonnegative average-watt coherent losses required",
        ));
    }
    let factor = (1. + design.beta * design.beta) / (4. * design.beta);
    let weak_cross = C::new(
        (observed[0] - observed[1]) * factor,
        (observed[3] - observed[2]) * factor,
    );
    let cross = if design.weaker_common_differential_index == 0 {
        weak_cross
    } else {
        weak_cross.conj()
    };
    let normalized_cross = cross.re.hypot(cross.im)
        / measurements.common_w.sqrt()
        / measurements.differential_w.sqrt();
    if !normalized_cross.is_finite() || normalized_cross > 1. + 64. * f64::EPSILON {
        return Err(invalid(
            "coherent loss cross term violates the Cauchy positive-semidefinite bound",
        ));
    }
    if voltage_basis_rms_v_per_sqrt_w.len() != 4 {
        return Err(Error::Dimension);
    }
    if voltage_basis_rms_v_per_sqrt_w
        .iter()
        .any(|z| !z.re.is_finite() || !z.im.is_finite())
    {
        return Err(Error::NonFinite);
    }
    let v = DMatrix::from_row_slice(
        2,
        2,
        &voltage_basis_rms_v_per_sqrt_w
            .iter()
            .copied()
            .map(C::from)
            .collect::<Vec<_>>(),
    );
    let scale = v
        .iter()
        .map(|z| z.re.abs().max(z.im.abs()))
        .fold(0_f64, f64::max);
    if scale == 0. {
        return Err(Error::Singular);
    }
    let vn = v.map(|z| z / scale);
    let svd = vn
        .clone()
        .try_svd(false, false, 1e-14, 10000)
        .ok_or_else(|| invalid("voltage basis singular-value convergence failed"))?;
    let low = svd
        .singular_values
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let high = svd.singular_values.iter().copied().fold(0_f64, f64::max);
    let condition = high / low;
    if !condition.is_finite() || condition > controls.maximum_voltage_basis_condition {
        return Err(invalid(
            "coherent voltage basis is singular or exceeds its declared condition limit",
        ));
    }
    let inverse = vn
        .lu()
        .solve(&DMatrix::<C>::identity(2, 2))
        .ok_or(Error::Singular)?
        .map(|z| z / scale);
    let q = DMatrix::from_row_slice(
        2,
        2,
        &[
            C::new(measurements.common_w, 0.),
            cross,
            cross.conj(),
            C::new(measurements.differential_w, 0.),
        ],
    );
    let q_values = [q[(0, 0)], q[(0, 1)], q[(1, 0)], q[(1, 1)]].map(Fourier::from);
    let six_power_consistency =
        coherent_power_consistency(&q_values, measurements, &design.drives)?;
    let g = inverse.adjoint() * &q * inverse;
    if g.iter().any(|z| !z.re.is_finite() || !z.im.is_finite()) {
        return Err(Error::NonFinite);
    }
    let residual = (v.adjoint() * &g * &v - &q).norm() / q.norm();
    if !residual.is_finite() {
        return Err(Error::NonFinite);
    }
    let row_major = |m: &DMatrix<C>| {
        (0..2)
            .flat_map(|i| (0..2).map(move |j| (i, j)))
            .map(|(i, j)| m[(i, j)].into())
            .collect::<Vec<Fourier>>()
    };
    let terminal = row_major(&g);
    let thermal = terminal_thermal_csd(
        &terminal.iter().copied().map(C::from).collect::<Vec<_>>(),
        controls.temperature_k,
    )?;
    let accepted =
        thermal.positive_semidefinite && residual <= controls.maximum_relative_solve_residual;
    Ok(FieldLossThermalReference{six_power_consistency:Some(six_power_consistency),design:design.clone(),measurements:measurements.clone(),controls:controls.clone(),q_common_differential:row_major(&q),
        voltage_basis_rms_v_per_sqrt_w:voltage_basis_rms_v_per_sqrt_w.to_vec(),terminal_loss_admittance_s:terminal,
        terminal_thermal_csd:thermal,normalized_cross_magnitude:normalized_cross,voltage_basis_condition:condition,relative_congruence_residual:residual,
        numerical_checks_accepted:accepted,physical_qualified:false,
        limitation:"Math only: requires source-bound complete loss partitions at declared temperature, real-reference coherent V/I calibration and independent mesh/mode/field authority. Eight measured frequencies do not qualify unmeasured sidebands; no native terminal-Y failure is replaced.".into()})
}
