//! Weak-channel-aware comparisons for the distinct saved-field loss reference.
use super::{
    BalancedLossDesign, BalancedLossMeasurements, FieldLossControls, field_loss_thermal_reference,
    field_loss_thermal_reference_with_design, terminal_thermal_csd,
};
use crate::{Error, Result, hb::Fourier};
use nalgebra::{DMatrix, DVector, linalg::SymmetricEigen};
use num_complex::Complex64 as C;
use serde::Serialize;

#[derive(Clone, Debug, Serialize)]
pub struct FieldLossModelComparison {
    pub assumed_precision_interpretation_verified: bool,
    pub assumed_precision_loss_uncertainty_indicator_w: [f64; 6],
    pub loss_resolution_floor_over_direct_loss: [f64; 2],
    pub native_loss_admittance_s: Vec<Fourier>,
    pub model_loss_admittance_s: Vec<Fourier>,
    pub native_eigenvalues_s: [f64; 2],
    pub model_eigenvalues_s: [f64; 2],
    pub native_loss_condition: f64,
    pub eigenvalue_resolution_floor_s: f64,
    pub floor_dominated: bool,
    pub full_matrix_frobenius_relative: f64,
    pub full_matrix_whitened_relative: f64,
    pub weak_eigenvalue_relative: f64,
    pub strong_eigenvalue_relative: f64,
    pub complex_q_cross_normalized_error: f64,
    pub native_q_cross_w: Fourier,
    pub model_q_cross_w: Fourier,
    pub model_output_noise_from_all_channels_v2_hz: f64,
    pub model_output_noise_from_terminal_source_v2_hz: f64,
    pub field_source_output_noise_at_model_transfer_v2_hz: f64,
    pub model_terminal_noise_self_consistency_relative: f64,
    pub field_source_output_noise_relative: f64,
    pub output_noise_floor_v2_hz: f64,
    pub output_noise_floor_dominated: bool,
    pub native_direct_complex_quadratic_v2_hz: Fourier,
    pub model_direct_complex_quadratic_v2_hz: Fourier,
    pub direct_quadratic_roundoff_bound_v2_hz: f64,
    pub numerical_comparison_accepted: bool,
    pub physical_qualified: bool,
    pub limitation: String,
}
fn invalid(message: &str) -> Error {
    Error::InvalidInput(message.into())
}
fn row_major(a: &DMatrix<C>) -> Vec<Fourier> {
    (0..2)
        .flat_map(|i| (0..2).map(move |j| (i, j)))
        .map(|(i, j)| Fourier::from(a[(i, j)]))
        .collect()
}
fn eigenvalues(a: &DMatrix<C>) -> Result<[f64; 2]> {
    let values = SymmetricEigen::new(a.clone()).eigenvalues;
    let mut result = [values[0], values[1]];
    crate::finite(&result)?;
    result.sort_by(f64::total_cmp);
    Ok(result)
}
fn direct_quadratic(h: &[C; 2], g: &DMatrix<C>, factor: f64) -> (C, f64) {
    let mut value = C::default();
    let mut absolute = 0.;
    for i in 0..2 {
        for j in 0..2 {
            let term = h[i] * g[(i, j)] * h[j].conj() * factor;
            value += term;
            absolute += term.norm();
        }
    }
    (value, 128. * f64::EPSILON * absolute)
}

/// Independent native Norton source at the unchanged model biased-AC transfer.
/// This is not an independent native-output-transfer or time-domain reference.
pub fn compare_field_loss_model(
    measurements: &BalancedLossMeasurements,
    voltage_basis: &[Fourier],
    controls: &FieldLossControls,
    model_admittance_s: &[Fourier],
    model_port_transfer_v_per_a: &[Fourier],
    model_output_noise_from_all_channels_v2_hz: f64,
) -> Result<FieldLossModelComparison> {
    compare_with_design(
        measurements,
        voltage_basis,
        controls,
        model_admittance_s,
        model_port_transfer_v_per_a,
        model_output_noise_from_all_channels_v2_hz,
        None,
    )
}

pub fn compare_field_loss_model_with_design(
    measurements: &BalancedLossMeasurements,
    voltage_basis: &[Fourier],
    controls: &FieldLossControls,
    model_admittance_s: &[Fourier],
    model_port_transfer_v_per_a: &[Fourier],
    model_output_noise_from_all_channels_v2_hz: f64,
    design: &BalancedLossDesign,
) -> Result<FieldLossModelComparison> {
    compare_with_design(
        measurements,
        voltage_basis,
        controls,
        model_admittance_s,
        model_port_transfer_v_per_a,
        model_output_noise_from_all_channels_v2_hz,
        Some(design),
    )
}

fn compare_with_design(
    measurements: &BalancedLossMeasurements,
    voltage_basis: &[Fourier],
    controls: &FieldLossControls,
    model_admittance_s: &[Fourier],
    model_port_transfer_v_per_a: &[Fourier],
    model_output_noise_from_all_channels_v2_hz: f64,
    design: Option<&BalancedLossDesign>,
) -> Result<FieldLossModelComparison> {
    if model_admittance_s.len() != 4
        || model_port_transfer_v_per_a.len() != 2
        || model_admittance_s
            .iter()
            .chain(model_port_transfer_v_per_a)
            .any(|v| !v.re.is_finite() || !v.im.is_finite())
        || !model_output_noise_from_all_channels_v2_hz.is_finite()
        || model_output_noise_from_all_channels_v2_hz <= 0.
    {
        return Err(invalid(
            "complete finite model operator/transfer and full passive-noise contribution required",
        ));
    }
    // Recompute the source from measurements; caller-supplied acceptance flags
    // or serialized G/CSD cannot substitute for the measured Gram/PSD checks.
    let reference = match design {
        Some(design) => {
            field_loss_thermal_reference_with_design(measurements, voltage_basis, controls, design)?
        }
        None => field_loss_thermal_reference(measurements, voltage_basis, controls)?,
    };
    let factor = 2. * 1.380649e-23 * controls.temperature_k;
    let native_g = reference.terminal_thermal_csd.matrix() / C::new(factor, 0.);
    let model_y = model_admittance_s
        .iter()
        .copied()
        .map(C::from)
        .collect::<Vec<_>>();
    let model_csd = terminal_thermal_csd(&model_y, controls.temperature_k)?;
    if !model_csd.positive_semidefinite {
        return Err(invalid("model terminal thermal source is not PSD"));
    }
    let model_g = model_csd.matrix() / C::new(factor, 0.);
    let scale = native_g.iter().map(|v| v.norm()).fold(0., f64::max);
    if !scale.is_finite() || scale <= 0. {
        return Err(invalid("positive resolved native loss scale required"));
    }
    let native_normal = &native_g / C::new(scale, 0.);
    let model_normal = &model_g / C::new(scale, 0.);
    let native_eig = eigenvalues(&native_normal)?.map(|v| v * scale);
    let model_eig = eigenvalues(&model_normal)?.map(|v| v * scale);
    if native_eig[0] <= 0. || model_eig[0] <= 0. {
        return Err(invalid(
            "positive weak loss eigenchannel required; no clipping/null inference",
        ));
    }
    let condition = native_eig[1] / native_eig[0];
    if !condition.is_finite() || condition > 1e12 {
        return Err(invalid(
            "native loss matrix exceeds explicit conditioning limit1e12",
        ));
    }
    let v = DMatrix::from_row_slice(
        2,
        2,
        &voltage_basis
            .iter()
            .copied()
            .map(C::from)
            .collect::<Vec<_>>(),
    );
    let largest_voltage = v.clone().svd(false, false).singular_values.max();
    let floor = controls.minimum_resolved_direct_loss_w / largest_voltage / largest_voltage;
    if !floor.is_finite() || floor <= 0. {
        return Err(invalid(
            "derived loss eigenvalue resolution scale underflow",
        ));
    }
    let native_l = native_normal.clone().cholesky().ok_or(Error::Singular)?.l();
    let model_l = model_normal.clone().cholesky().ok_or(Error::Singular)?.l();
    let inverse = native_l
        .clone()
        .lu()
        .solve(&DMatrix::identity(2, 2))
        .ok_or(Error::Singular)?;
    let delta = &model_normal - &native_normal;
    let whitened = &inverse * &delta * inverse.adjoint();
    let whitened_error = eigenvalues(&whitened)?
        .iter()
        .map(|v| v.abs())
        .fold(0., f64::max);
    let frobenius = delta.norm() / native_normal.norm();
    let weak = (model_eig[0] - native_eig[0]).abs() / native_eig[0].max(floor);
    let strong = (model_eig[1] - native_eig[1]).abs() / native_eig[1].max(floor);
    let model_q = v.adjoint() * &model_g * &v;
    let native_cross = C::from(reference.q_common_differential[1]);
    let model_cross = model_q[(0, 1)];
    let cross_scale = measurements
        .common_w
        .max(controls.minimum_resolved_direct_loss_w)
        .sqrt()
        * measurements
            .differential_w
            .max(controls.minimum_resolved_direct_loss_w)
            .sqrt();
    let cross = (model_cross - native_cross).norm() / cross_scale;
    let h = [
        C::from(model_port_transfer_v_per_a[0]),
        C::from(model_port_transfer_v_per_a[1]),
    ];
    let hc = DVector::from_vec(h.iter().map(C::conj).collect());
    // Positive Cholesky evaluation retains every covariance/cross term while
    // avoiding cancellation of large terminal entries in a weak output channel.
    let native_noise = (native_l.adjoint() * &hc).norm_squared() * scale * factor;
    let model_noise = (model_l.adjoint() * &hc).norm_squared() * scale * factor;
    let noise_floor = factor * 50. * 1e-20;
    let noise_scale = native_noise.abs().max(model_noise.abs()).max(noise_floor);
    let noise_error = (native_noise - model_noise).abs() / noise_scale;
    let self_error = (model_noise - model_output_noise_from_all_channels_v2_hz).abs()
        / model_noise
            .abs()
            .max(model_output_noise_from_all_channels_v2_hz)
            .max(noise_floor);
    let (native_direct, native_roundoff) = direct_quadratic(&h, &native_g, factor);
    let (model_direct, model_roundoff) = direct_quadratic(&h, &model_g, factor);
    let bound = native_roundoff.max(model_roundoff);
    let direct_consistent = (native_direct - C::new(native_noise, 0.)).norm() <= native_roundoff
        && (model_direct - C::new(model_noise, 0.)).norm() <= model_roundoff;
    let floor_dominated = native_eig[0] < floor;
    let noise_floor_dominated = native_noise.abs().max(model_noise.abs()) < noise_floor;
    let uncertainty = [
        measurements.common_w,
        measurements.differential_w,
        measurements.real_plus_w,
        measurements.real_minus_w,
        measurements.imaginary_plus_w,
        measurements.imaginary_minus_w,
    ]
    .map(|loss| {
        2. * controls.minimum_resolved_direct_loss_w.sqrt() * loss.sqrt()
            + controls.minimum_resolved_direct_loss_w
    });
    crate::finite(&[
        condition,
        floor,
        frobenius,
        whitened_error,
        weak,
        strong,
        cross,
        native_noise,
        model_noise,
        noise_floor,
        noise_error,
        self_error,
        bound,
        native_direct.re,
        native_direct.im,
        model_direct.re,
        model_direct.im,
    ])?;
    Ok(FieldLossModelComparison{
        assumed_precision_interpretation_verified:false,
        assumed_precision_loss_uncertainty_indicator_w:uncertainty,
        loss_resolution_floor_over_direct_loss:[controls.minimum_resolved_direct_loss_w/measurements.common_w,
            controls.minimum_resolved_direct_loss_w/measurements.differential_w],
        native_loss_admittance_s:row_major(&native_g),model_loss_admittance_s:row_major(&model_g),
        native_eigenvalues_s:native_eig,model_eigenvalues_s:model_eig,native_loss_condition:condition,
        eigenvalue_resolution_floor_s:floor,floor_dominated,full_matrix_frobenius_relative:frobenius,
        full_matrix_whitened_relative:whitened_error,weak_eigenvalue_relative:weak,strong_eigenvalue_relative:strong,
        complex_q_cross_normalized_error:cross,native_q_cross_w:native_cross.into(),model_q_cross_w:model_cross.into(),
        model_output_noise_from_all_channels_v2_hz,model_output_noise_from_terminal_source_v2_hz:model_noise,
        field_source_output_noise_at_model_transfer_v2_hz:native_noise,
        model_terminal_noise_self_consistency_relative:self_error,field_source_output_noise_relative:noise_error,
        output_noise_floor_v2_hz:noise_floor,output_noise_floor_dominated:noise_floor_dominated,
        native_direct_complex_quadratic_v2_hz:native_direct.into(),model_direct_complex_quadratic_v2_hz:model_direct.into(),
        direct_quadratic_roundoff_bound_v2_hz:bound,
        numerical_comparison_accepted:reference.numerical_checks_accepted&&!floor_dominated&&!noise_floor_dominated&&direct_consistent
            &&frobenius<=0.03&&whitened_error<=0.03&&weak<=0.03&&strong<=0.03&&cross<=0.03&&noise_error<=0.03&&self_error<=1e-7,
        physical_qualified:false,
        limitation:"Independent saved-field Norton source injected at unchanged model transfer; not native output transfer. Resolution floors/1%V-I calibration are not weak-loss accuracy bounds. Native source/mesh/mode/complete-partition and original passivity gates remain separate.".into(),
    })
}
