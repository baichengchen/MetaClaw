//! Native passive-port loading at an already solved model DUT.
//! This does not re-solve the nonlinear circuit or bound its perturbed response.
use super::UniformCoax;
use crate::{
    Error, Result,
    coupling::{
        PassiveStateSpace,
        extraction::{ExtractionSamples, SourceKind},
    },
    hb::Fourier,
};
use metaclaw_contracts::native_quantity::representation_equal;
use num_complex::Complex64 as C;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DutLoadingControls {
    pub plan_identity: String,
    pub fundamental_hz: f64,
    pub maximum_harmonic: usize,
    pub current_floor_a: f64,
    pub power_floor_w: f64,
    pub maximum_entry_y_error_s: f64,
    pub maximum_current_normalized_error: f64,
    pub maximum_power_normalized_error: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DutPortHarmonic {
    pub harmonic: usize,
    pub frequency_hz: f64,
    pub rms_voltages_v: [Fourier; 2],
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NativeDutLoadingRow {
    pub harmonic: usize,
    pub frequency_hz: f64,
    pub admittance_origin: String,
    pub rms_voltages_v: [Fourier; 2],
    pub native_currents_entering_a: [Fourier; 2],
    pub model_currents_entering_a: [Fourier; 2],
    pub native_minus_model_kcl_stamp_a: [Fourier; 2],
    pub native_port_powers_w: [f64; 2],
    pub model_port_powers_w: [f64; 2],
    pub native_net_real_power_w: f64,
    pub model_net_real_power_w: f64,
    pub native_minus_model_real_power_w: f64,
    pub maximum_entry_y_error_s: f64,
    pub current_difference_norm_a: f64,
    pub current_scale_a: f64,
    pub current_normalized_error: f64,
    pub power_scale_w: f64,
    pub power_normalized_error: f64,
    pub current_floor_dominated: bool,
    pub power_floor_dominated: bool,
    pub y_accepted: bool,
    pub current_accepted: bool,
    pub power_accepted: bool,
    pub passive_power_accepted: bool,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NativeDutLoadingAudit {
    pub schema: String,
    pub controls: DutLoadingControls,
    pub native_run_id: String,
    pub numerical_checks_accepted: bool,
    pub physical_qualified: bool,
    pub independent_native_nonlinear_resolve: bool,
    pub response_perturbation_bound: bool,
    pub rows: Vec<NativeDutLoadingRow>,
    pub limitation: String,
}

pub fn audit_native_dut_loading(
    geometry: &UniformCoax,
    model: &PassiveStateSpace,
    native: &ExtractionSamples,
    harmonics: &[DutPortHarmonic],
    controls: &DutLoadingControls,
) -> Result<NativeDutLoadingAudit> {
    audit_native_dut_loading_with_limits(
        geometry,
        model,
        native,
        harmonics,
        controls,
        &crate::coupling::CouplingResourceLimits::default(),
    )
}
pub fn audit_native_dut_loading_with_limits(
    geometry: &UniformCoax,
    model: &PassiveStateSpace,
    native: &ExtractionSamples,
    harmonics: &[DutPortHarmonic],
    controls: &DutLoadingControls,
    limits: &crate::coupling::CouplingResourceLimits,
) -> Result<NativeDutLoadingAudit> {
    geometry.validate()?;
    native.validate()?;
    model.validate_with_limits(limits)?;
    if geometry.reference_ohms != 50.
        || model.ports != 2
        || native.binding.reference_ohms != [50., 50.]
        || native.binding.port_names != ["P1", "P2"]
        || native.binding.geometry_id != native.provenance.geometry_artifact
        || native.provenance.native_run_id.as_deref() != Some(native.binding.extraction_id.as_str())
        || native.binding.reference_planes
            != [
                "actual-annular-face:z=0m".to_string(),
                format!("actual-annular-face:z={}m", geometry.length_m),
            ]
        || !matches!(native.provenance.source_kind, SourceKind::NativeOutput)
        || controls.plan_identity.trim().is_empty()
        || !controls.fundamental_hz.is_finite()
        || controls.fundamental_hz <= 0.
        || !(1..=31).contains(&controls.maximum_harmonic)
        || harmonics.len() != controls.maximum_harmonic + 1
        || [
            controls.current_floor_a,
            controls.power_floor_w,
            controls.maximum_entry_y_error_s,
            controls.maximum_current_normalized_error,
            controls.maximum_power_normalized_error,
        ]
        .iter()
        .any(|v| !v.is_finite() || *v <= 0.)
        || controls.maximum_entry_y_error_s > 0.001
        || controls.maximum_current_normalized_error > 0.01
        || controls.maximum_power_normalized_error > 0.03
        || !representation_equal(
            controls.power_floor_w,
            50. * controls.current_floor_a.powi(2),
        )
    {
        return Err(Error::InvalidInput("bounded source-bound native DUT loading audit; frozen1%current/3%power gates and explicit50ohm floors".into()));
    }
    let prepared = model.prepare_admittance_with_limits(limits)?;
    let mut rows = Vec::new();
    for (h, row) in harmonics.iter().enumerate() {
        let f = h as f64 * controls.fundamental_hz;
        if row.harmonic != h
            || !representation_equal(row.frequency_hz, f)
            || row
                .rms_voltages_v
                .iter()
                .any(|v| !v.re.is_finite() || !v.im.is_finite())
            || h == 0 && row.rms_voltages_v.iter().any(|v| v.im != 0.)
        {
            return Err(Error::InvalidInput(
                "complete ordered DC+h1..H finite RMS port coefficients".into(),
            ));
        }
        let y_native = if h == 0 {
            geometry
                .response(0., 256)?
                .admittance_s
                .iter()
                .copied()
                .map(C::from)
                .collect::<Vec<_>>()
        } else {
            let found = native
                .samples
                .iter()
                .filter(|r| representation_equal(r.frequency_hz, f))
                .collect::<Vec<_>>();
            if found.len() != 1 {
                return Err(Error::InvalidInput("exact native retained harmonic sample; no interpolation or time-domain substitution".into()));
            }
            found[0].admittance_s.iter().copied().map(C::from).collect()
        };
        let y_model = prepared.admittance(f)?;
        let volt = row.rms_voltages_v.map(C::from);
        let apply = |y: &[C]| {
            [
                y[0] * volt[0] + y[1] * volt[1],
                y[2] * volt[0] + y[3] * volt[1],
            ]
        };
        let ni = apply(&y_native);
        let mi = apply(&y_model);
        let di = [ni[0] - mi[0], ni[1] - mi[1]];
        let norm = |v: &[C; 2]| v.iter().map(C::norm_sqr).sum::<f64>().sqrt();
        let raw_current_scale = norm(&ni).max(norm(&mi)).max(norm(&volt) / 50.);
        let current_scale = raw_current_scale.max(controls.current_floor_a);
        let delta_i = norm(&di);
        let current_error = delta_i / current_scale;
        let np = [(volt[0] * ni[0].conj()).re, (volt[1] * ni[1].conj()).re];
        let mp = [(volt[0] * mi[0].conj()).re, (volt[1] * mi[1].conj()).re];
        let pn = np.iter().sum::<f64>();
        let pm = mp.iter().sum::<f64>();
        let raw_power_scale = pn.abs().max(pm.abs());
        let power_scale = raw_power_scale.max(controls.power_floor_w);
        let delta_p = pn - pm;
        let power_error = delta_p.abs() / power_scale;
        let y_error = y_native
            .iter()
            .zip(&y_model)
            .map(|(a, b)| (*a - *b).norm())
            .fold(0_f64, f64::max);
        if [
            current_scale,
            delta_i,
            current_error,
            pn,
            pm,
            delta_p,
            power_scale,
            power_error,
            y_error,
        ]
        .iter()
        .any(|v| !v.is_finite())
        {
            return Err(Error::NonFinite);
        }
        rows.push(NativeDutLoadingRow {
            harmonic: h,
            frequency_hz: f,
            admittance_origin: if h == 0 {
                "exact-bulk-geometry-DC-not-native-RF"
            } else {
                "actual-native-retained-harmonic"
            }
            .into(),
            rms_voltages_v: row.rms_voltages_v,
            native_currents_entering_a: ni.map(Fourier::from),
            model_currents_entering_a: mi.map(Fourier::from),
            native_minus_model_kcl_stamp_a: di.map(Fourier::from),
            native_port_powers_w: np,
            model_port_powers_w: mp,
            native_net_real_power_w: pn,
            model_net_real_power_w: pm,
            native_minus_model_real_power_w: delta_p,
            maximum_entry_y_error_s: y_error,
            current_difference_norm_a: delta_i,
            current_scale_a: current_scale,
            current_normalized_error: current_error,
            power_scale_w: power_scale,
            power_normalized_error: power_error,
            current_floor_dominated: raw_current_scale < controls.current_floor_a,
            power_floor_dominated: raw_power_scale < controls.power_floor_w,
            y_accepted: y_error <= controls.maximum_entry_y_error_s,
            current_accepted: current_error <= controls.maximum_current_normalized_error,
            power_accepted: power_error <= controls.maximum_power_normalized_error,
            passive_power_accepted: pn >= -controls.power_floor_w && pm >= -controls.power_floor_w,
        });
    }
    Ok(NativeDutLoadingAudit {schema:"metaclaw.native-passive-port-loading-at-model-DUT/1".into(),controls:controls.clone(),
        native_run_id:native.provenance.native_run_id.clone().ok_or(Error::Dimension)?,
        numerical_checks_accepted:rows.iter().all(|r|r.y_accepted&&r.current_accepted&&r.power_accepted&&r.passive_power_accepted),
        physical_qualified:false,independent_native_nonlinear_resolve:false,response_perturbation_bound:false,rows,
        limitation:"Native passive port loading residual at the already solved model DUT; not an independent native nonlinear re-solve or response perturbation bound. Floor-dominated rows are absolute numerical indicators; source/mesh/mode/field/loss and circuit solver qualification remain separate.".into() })
}
