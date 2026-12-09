//! Field indicators only; raw S supplies incident-power bookkeeping, never Y.
use super::{
    CoaxValidationControls, NativeCoaxObservation, NativeObservationComparison, UniformCoax,
    compare_observations, same_frequency, same_frequency_roster,
};
use crate::{
    Error, Result,
    coupling::{
        Binding,
        extraction::{Provenance, RawDiagnosticStatus, SourceKind},
    },
    hb::Fourier,
};
use num_complex::Complex64 as C;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RawCoaxIncidentScattering {
    pub frequency_hz: f64,
    /// Row-major S11,S12,S21,S22. Used ONLY in incident-power closure.
    pub scattering: [Fourier; 4],
}

#[derive(Clone, Debug, Serialize)]
pub struct RawUnqualifiedCoaxFields {
    pub status: RawDiagnosticStatus,
    pub binding: Binding,
    pub provenance: Provenance,
    pub geometry: UniformCoax,
    pub requested_controls: CoaxValidationControls,
    pub maximum_quadrature_relative: f64,
    pub observations: Vec<NativeObservationComparison>,
    pub limitations: Vec<String>,
}

/// Reuse the exact production peak/RMS, E/H, V/I, quadrature and copper-loss
/// arithmetic despite raw S failing admission. Binding and finite complete
/// rosters remain mandatory. No admitted network, Y, model or acceptance flag
/// is returned, and S is never used to alter any field or reference quantity.
pub fn diagnose_native_coax_fields(
    geometry: &UniformCoax,
    binding: &Binding,
    provenance: &Provenance,
    incident_scattering: &[RawCoaxIncidentScattering],
    observations: &[NativeCoaxObservation],
    controls: &CoaxValidationControls,
) -> Result<RawUnqualifiedCoaxFields> {
    geometry.validate()?;
    binding.validate(2)?;
    if incident_scattering.len() < 3 || incident_scattering.len() > 16384 {
        return Err(Error::Budget);
    }
    if geometry.reference_ohms != 50.
        || binding.reference_ohms != [50., 50.]
        || binding.port_names != ["P1", "P2"]
        || binding.reference_planes
            != [
                "actual-annular-face:z=0m".to_string(),
                format!("actual-annular-face:z={}m", geometry.length_m),
            ]
        || binding.geometry_id != provenance.geometry_artifact
        || provenance.native_run_id.as_deref() != Some(binding.extraction_id.as_str())
        || !matches!(provenance.source_kind, SourceKind::NativeOutput)
        || provenance.network_artifact.trim().is_empty()
        || provenance.material_ids.is_empty()
        || provenance.material_ids.iter().any(|v| v.trim().is_empty())
        || provenance.limitations.iter().any(|v| v.trim().is_empty())
        || controls.plan_identity.trim().is_empty()
        || controls.required_rf_frequencies_hz.is_empty()
        || controls.required_observation_frequencies_hz.is_empty()
        || !same_frequency_roster(
            &incident_scattering
                .iter()
                .map(|s| s.frequency_hz)
                .collect::<Vec<_>>(),
            &controls.required_rf_frequencies_hz,
        )
        || !same_frequency_roster(
            &observations
                .iter()
                .map(|s| s.frequency_hz)
                .collect::<Vec<_>>(),
            &controls.required_observation_frequencies_hz,
        )
    {
        return Err(Error::InvalidInput(
            "exact raw native source/port/plane/reference/frequency binding".into(),
        ));
    }
    let mut previous = None;
    for row in incident_scattering {
        if !row.frequency_hz.is_finite()
            || row.frequency_hz < 0.
            || previous.is_some_and(|f| row.frequency_hz <= f)
            || row
                .scattering
                .iter()
                .any(|v| !v.re.is_finite() || !v.im.is_finite())
        {
            return Err(Error::InvalidInput(
                "finite increasing complete raw incident scattering".into(),
            ));
        }
        previous = Some(row.frequency_hz);
    }
    for tolerance in [
        controls.complex_s_relative,
        controls.copper_loss_relative,
        controls.voltage_current_relative,
        controls.fields_relative,
        controls.quadrature_relative,
        controls.power_closure_incident_relative,
    ] {
        if !tolerance.is_finite() || tolerance <= 0. {
            return Err(Error::InvalidInput(
                "frozen positive comparison gates".into(),
            ));
        }
    }
    for row in observations {
        crate::finite(&[row.frequency_hz])?;
        for point in &row.points_m {
            crate::finite(point)?;
        }
    }
    let (results, max_quad) =
        compare_observations(geometry, observations, controls, |frequency| {
            let row = incident_scattering
                .iter()
                .find(|s| same_frequency(s.frequency_hz, frequency))
                .ok_or(Error::Dimension)?;
            Ok(row.scattering.map(C::from))
        })?;
    crate::finite(&[max_quad])?;
    for result in &results {
        crate::finite(&[
            result.electric_relative,
            result.magnetic_relative,
            result.native_copper_loss_w,
            result.reference_copper_loss_w,
            result.copper_loss_relative,
            result.power_closure_incident_relative,
        ])?;
        for integral in &result.integrals {
            crate::finite(&[
                integral.relative_error,
                integral.rms_value.re,
                integral.rms_value.im,
                integral.reference_rms_value.re,
                integral.reference_rms_value.im,
            ])?;
        }
    }
    Ok(RawUnqualifiedCoaxFields {
        status:RawDiagnosticStatus::RawUnqualified,binding:binding.clone(),provenance:provenance.clone(),geometry:geometry.clone(),requested_controls:controls.clone(),
        maximum_quadrature_relative:max_quad,observations:results,
        limitations:vec!["RAW UNQUALIFIED field/current/loss indicators only; no native-input, Y, passive model, CSD or physical admission".into(),
            "Raw S is used only for incident-power closure; its passivity and native port normalization remain unqualified".into(),
            "All original production arithmetic and requested gates are retained; failed indicators never promote the input".into()],
    })
}
