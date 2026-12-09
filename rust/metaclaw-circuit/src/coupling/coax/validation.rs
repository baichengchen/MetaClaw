//! Independent numerical comparison for the declared uniform TEM coupon.
//! Native source/material/port/process authority is a separate mandatory gate.
use super::UniformCoax;
use crate::{
    Error, Result,
    coupling::extraction::{ExtractionSamples, SourceKind},
    hb::Fourier,
};
use nalgebra::DMatrix;
use num_complex::Complex64 as C;
use serde::{Deserialize, Serialize};
mod field_diagnostic;
pub use field_diagnostic::{
    RawCoaxIncidentScattering, RawUnqualifiedCoaxFields, diagnose_native_coax_fields,
};

// Native quantity policy: finite nonzero literals may differ by at most64 ULP
// after unit conversion. Zero stays exact; a physical frequency change does
// not acquire a scientific tolerance from this serialization allowance.
fn same_frequency(a: f64, b: f64) -> bool {
    a >= 0. && b >= 0. && metaclaw_contracts::native_quantity::representation_equal(a, b)
}
fn same_frequency_roster(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(&a, &b)| same_frequency(a, b))
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NativeQuadratureGroup {
    pub kind: String,
    pub count: usize,
    pub start: usize,
    pub z_m: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NativeCoaxObservation {
    pub frequency_hz: f64,
    pub points_m: Vec<[f64; 3]>,
    /// Native Fields Calculator complex peak phasors, SI V/m and A/m.
    pub electric_peak: Vec<[Fourier; 3]>,
    pub magnetic_peak: Vec<[Fourier; 3]>,
    pub quadrature_groups: Vec<NativeQuadratureGroup>,
    /// Actual SurfaceLossDensity integrated separately over both conductors.
    pub copper_loss_w: [f64; 2],
    pub field_convention: String,
    pub incident_powers_w: [f64; 2],
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CoaxValidationControls {
    #[serde(default)]
    pub reference_law: CoaxReferenceLaw,
    pub required_rf_frequencies_hz: Vec<f64>,
    pub required_observation_frequencies_hz: Vec<f64>,
    pub reference_radial_cells: usize,
    pub complex_s_relative: f64,
    pub copper_loss_relative: f64,
    pub voltage_current_relative: f64,
    pub fields_relative: f64,
    pub quadrature_relative: f64,
    pub power_closure_incident_relative: f64,
    pub plan_identity: String,
}
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CoaxReferenceLaw {
    #[default]
    FiniteCylinder,
    DcCompletedPlanar,
}
impl CoaxValidationControls {
    fn reference(&self, g: &UniformCoax, f: f64) -> Result<super::CoaxResponse> {
        match self.reference_law {
            CoaxReferenceLaw::FiniteCylinder => g.response(f, self.reference_radial_cells),
            CoaxReferenceLaw::DcCompletedPlanar => {
                if f != 0. && f < 1e8 {
                    return Err(Error::Unsupported(
                        "planar completion nonzero lowband physical reference is unqualified"
                            .into(),
                    ));
                }
                g.planar_completion_response(f)
            }
        }
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NativeIntegral {
    pub kind: String,
    pub count: usize,
    pub z_m: f64,
    pub rms_value: Fourier,
    pub reference_rms_value: Fourier,
    pub relative_error: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NativeObservationComparison {
    pub frequency_hz: f64,
    pub electric_relative: f64,
    pub magnetic_relative: f64,
    pub native_copper_loss_w: f64,
    pub reference_copper_loss_w: f64,
    pub copper_loss_relative: f64,
    pub power_closure_incident_relative: f64,
    pub integrals: Vec<NativeIntegral>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NativeCoaxComparison {
    pub schema: String,
    pub plan_identity: String,
    #[serde(default)]
    pub reference_law: CoaxReferenceLaw,
    pub numerical_checks_accepted: bool,
    pub physical_qualified: bool,
    pub maximum_complex_s_relative: f64,
    pub maximum_quadrature_relative: f64,
    pub observations: Vec<NativeObservationComparison>,
    pub required_remaining_gates: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NativeCoaxMeshComparison {
    pub schema: String,
    pub numerical_checks_accepted: bool,
    pub physical_qualified: bool,
    pub maximum_complex_s_relative: f64,
    pub maximum_magnitude_change_db_above_minus40db: f64,
    pub maximum_fields_relative: f64,
    pub maximum_voltage_current_relative: f64,
    pub maximum_copper_loss_relative: f64,
    pub both_independent_reference_checks_accepted: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NativeSweepComparison {
    pub numerical_checks_accepted: bool,
    pub physical_qualified: bool,
    pub frequencies_hz: Vec<f64>,
    pub complex_s_relative: Vec<f64>,
    pub maximum_complex_s_relative: f64,
    pub frozen_tolerance: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NativePortGamma {
    pub port: String,
    pub mode: usize,
    pub native_expression: String,
    pub alpha_per_m: f64,
    pub beta_rad_per_m: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NativePortSpectrum {
    pub geometry: UniformCoax,
    pub binding: crate::coupling::Binding,
    pub provenance: crate::coupling::extraction::Provenance,
    pub frequency_hz: f64,
    /// Explicit SI interpretation of the original native complex observations.
    pub unit_context: String,
    pub modes: Vec<NativePortGamma>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NativePortSpectrumComparison {
    pub numerical_checks_accepted: bool,
    pub physical_qualified: bool,
    pub frequency_hz: f64,
    pub reference_tem_gamma_per_m: Fourier,
    pub fundamental_complex_relative: Vec<(String, f64)>,
    pub higher_mode_beta_over_alpha: Vec<(String, usize, Option<f64>)>,
    pub higher_mode_decay_lengths_m: Vec<(String, usize, Option<f64>)>,
    pub cutoff_frequency_inferred: bool,
    pub required_remaining_gates: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NativeGammaRefinementRow {
    pub port: String,
    pub mode: usize,
    pub complex_absolute_difference_per_m: f64,
    pub alpha_absolute_difference_per_m: f64,
    pub beta_absolute_difference_rad_per_m: f64,
    pub complex_indicator: f64,
    pub alpha_indicator: f64,
    pub beta_indicator: f64,
    pub complex_floor_dominated: bool,
    pub alpha_floor_dominated: bool,
    pub beta_floor_dominated: bool,
    pub indicators_accepted: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NativePortSpectrumRefinement {
    pub numerical_checks_accepted: bool,
    pub physical_qualified: bool,
    pub original_native_run_ids: [String; 2],
    pub frozen_indicator_tolerance: f64,
    pub complex_norm_floor_per_m: f64,
    pub alpha_floor_per_m: f64,
    pub beta_floor_rad_per_m: f64,
    pub rows: Vec<NativeGammaRefinementRow>,
    pub floor_acceptance_meaning: String,
}

/// Floor-dominated nearzero comparisons are absolute numerical indicators,
/// not attenuation-loss admission or a physical cutoff-frequency proof.
pub fn compare_native_port_spectra(
    geometry: &UniformCoax,
    previous: &NativePortSpectrum,
    current: &NativePortSpectrum,
) -> Result<NativePortSpectrumRefinement> {
    let a = compare_native_port_spectrum(geometry, previous)?;
    let b = compare_native_port_spectrum(geometry, current)?;
    if previous.provenance.native_run_id == current.provenance.native_run_id
        || previous.provenance.network_artifact == current.provenance.network_artifact
        || previous.provenance.geometry_artifact == current.provenance.geometry_artifact
        || previous.provenance.material_ids != current.provenance.material_ids
        || previous.binding.reference_planes != current.binding.reference_planes
        || previous.binding.port_names != current.binding.port_names
        || previous.binding.reference_ohms != current.binding.reference_ohms
        || previous.binding.wave_convention != current.binding.wave_convention
        || previous.unit_context != current.unit_context
    {
        return Err(Error::InvalidInput("distinct native runs/artifacts with unchanged physical spectrum source and modal identities".into()));
    }
    let floor = 1e-9;
    let mut rows = Vec::new();
    for expected in &previous.modes {
        let actual = current
            .modes
            .iter()
            .find(|v| v.port == expected.port && v.mode == expected.mode)
            .ok_or(Error::Dimension)?;
        let complex = C::new(expected.alpha_per_m, expected.beta_rad_per_m);
        let delta = C::new(
            actual.alpha_per_m - expected.alpha_per_m,
            actual.beta_rad_per_m - expected.beta_rad_per_m,
        );
        let alpha = delta.re.abs();
        let beta = delta.im.abs();
        let norm = delta.norm();
        let complex_indicator = norm / complex.norm().max(floor);
        let alpha_indicator = alpha / expected.alpha_per_m.abs().max(floor);
        let beta_indicator = beta / expected.beta_rad_per_m.abs().max(floor);
        if [
            norm,
            alpha,
            beta,
            complex_indicator,
            alpha_indicator,
            beta_indicator,
        ]
        .iter()
        .any(|v| !v.is_finite())
        {
            return Err(Error::NonFinite);
        }
        rows.push(NativeGammaRefinementRow {
            port: expected.port.clone(),
            mode: expected.mode,
            complex_absolute_difference_per_m: norm,
            alpha_absolute_difference_per_m: alpha,
            beta_absolute_difference_rad_per_m: beta,
            complex_indicator,
            alpha_indicator,
            beta_indicator,
            complex_floor_dominated: complex.norm() < floor,
            alpha_floor_dominated: expected.alpha_per_m.abs() < floor,
            beta_floor_dominated: expected.beta_rad_per_m.abs() < floor,
            indicators_accepted: complex_indicator <= 0.005
                && alpha_indicator <= 0.005
                && beta_indicator <= 0.005,
        });
    }
    Ok(NativePortSpectrumRefinement {numerical_checks_accepted:a.numerical_checks_accepted
        && b.numerical_checks_accepted && rows.iter().all(|v|v.indicators_accepted),physical_qualified:false,
        original_native_run_ids:[previous.binding.extraction_id.clone(),current.binding.extraction_id.clone()],
        frozen_indicator_tolerance:0.005,complex_norm_floor_per_m:floor,alpha_floor_per_m:floor,beta_floor_rad_per_m:floor,
        rows,floor_acceptance_meaning:"Floor-dominated acceptance is an absolute numerical indicator only; separate native copper-loss admission, source/mode/convergence/resource authority remain required".into()})
}

/// Assess six source-bound native Gamma rows at the upper retained frequency.
/// Evanescence at one lossy frequency does not establish a numeric cutoff.
pub fn compare_native_port_spectrum(
    expected_geometry: &UniformCoax,
    spectrum: &NativePortSpectrum,
) -> Result<NativePortSpectrumComparison> {
    expected_geometry.validate()?;
    spectrum.geometry.validate()?;
    spectrum.binding.validate(2)?;
    let p = &spectrum.provenance;
    let actual = &spectrum.geometry;
    let same_geometry = [
        (actual.inner_radius_m, expected_geometry.inner_radius_m),
        (
            actual.outer_bore_radius_m,
            expected_geometry.outer_bore_radius_m,
        ),
        (actual.outer_radius_m, expected_geometry.outer_radius_m),
        (actual.length_m, expected_geometry.length_m),
        (actual.conductivity_s_m, expected_geometry.conductivity_s_m),
        (
            actual.dielectric_relative_permittivity,
            expected_geometry.dielectric_relative_permittivity,
        ),
        (actual.reference_ohms, expected_geometry.reference_ohms),
    ]
    .iter()
    .all(|(a, b)| (a - b).abs() <= b.abs() * 1e-12 + 1e-15);
    if !same_geometry
        || spectrum.frequency_hz != 14.01e9
        || spectrum.unit_context != "alpha:Np/m;beta:rad/m;time:+jwt"
        || spectrum.binding.port_names != ["P1", "P2"]
        || spectrum.binding.reference_ohms != [50., 50.]
        || spectrum.binding.reference_planes
            != [
                "actual-annular-face:z=0m".to_string(),
                format!("actual-annular-face:z={}m", expected_geometry.length_m),
            ]
        || spectrum.binding.geometry_id != p.geometry_artifact
        || p.native_run_id.as_deref() != Some(spectrum.binding.extraction_id.as_str())
        || !matches!(p.source_kind, SourceKind::NativeOutput)
        || p.geometry_artifact.trim().is_empty()
        || p.network_artifact.trim().is_empty()
        || p.material_ids.is_empty()
        || p.material_ids.iter().any(|v| v.trim().is_empty())
        || spectrum.modes.len() != 6
    {
        return Err(Error::InvalidInput("exact same-geometry six-mode native port spectrum with explicit source, planes and SI units".into()));
    }
    let reference = C::from(expected_geometry.response(14.01e9, 256)?.propagation_per_m);
    let mut fundamental = Vec::new();
    let mut ratios = Vec::new();
    let mut lengths = Vec::new();
    let mut accepted = true;
    let mut expressions = std::collections::BTreeSet::new();
    for port in ["P1", "P2"] {
        for mode in 1..=3 {
            let rows = spectrum
                .modes
                .iter()
                .filter(|v| v.port == port && v.mode == mode)
                .collect::<Vec<_>>();
            if rows.len() != 1 {
                return Err(Error::InvalidInput(
                    "unique exact port/mode Gamma roster".into(),
                ));
            }
            let row = rows[0];
            if !row.alpha_per_m.is_finite()
                || !row.beta_rad_per_m.is_finite()
                || row.native_expression != format!("Gamma({port}:{mode})")
                || !expressions.insert(&row.native_expression)
            {
                return Err(Error::InvalidInput(
                    "finite uniquely identified native Gamma observations".into(),
                ));
            }
            if mode == 1 {
                let error = (C::new(row.alpha_per_m, row.beta_rad_per_m) - reference).norm()
                    / reference.norm();
                if !error.is_finite() {
                    return Err(Error::NonFinite);
                }
                accepted &= row.alpha_per_m >= 0. && row.beta_rad_per_m > 0. && error <= 0.03;
                fundamental.push((port.to_string(), error));
            } else {
                if row.alpha_per_m <= 0. {
                    accepted = false;
                }
                let (ratio, decay) = if row.alpha_per_m > 0. {
                    let ratio = row.beta_rad_per_m.abs() / row.alpha_per_m;
                    let decay = 1. / row.alpha_per_m;
                    if !ratio.is_finite() || !decay.is_finite() {
                        return Err(Error::NonFinite);
                    }
                    (Some(ratio), Some(decay))
                } else {
                    (None, None)
                };
                accepted &= ratio.is_some_and(|v| v <= 0.1);
                ratios.push((port.to_string(), mode, ratio));
                lengths.push((port.to_string(), mode, decay));
            }
        }
    }
    Ok(NativePortSpectrumComparison {
        numerical_checks_accepted: accepted,
        physical_qualified: false,
        frequency_hz: spectrum.frequency_hz,
        reference_tem_gamma_per_m: Fourier::from(reference),
        fundamental_complex_relative: fundamental,
        higher_mode_beta_over_alpha: ratios,
        higher_mode_decay_lengths_m: lengths,
        cutoff_frequency_inferred: false,
        required_remaining_gates: vec!["Native source/material/annulus/three-mode ordering readback and actual 2D eigen convergence/resource authority".into(),
            "Independent 3D network/field/loss and both mesh refinements; actual transistor composition".into()],
    })
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NativeModelComparison {
    pub numerical_checks_accepted: bool,
    pub physical_qualified: bool,
    pub maximum_absolute_admittance_error_s: f64,
    pub maximum_complex_s_relative: f64,
    pub copper_loss_relative: Vec<(f64, f64)>,
    pub maximum_copper_loss_relative: f64,
    pub frozen_absolute_admittance_tolerance_s: f64,
    pub frozen_complex_s_tolerance: f64,
    pub frozen_copper_loss_tolerance: f64,
}

/// Validate a previously frozen causal model against untouched native samples
/// and measured conductor loss. Complex-network error alone cannot admit loss.
pub fn compare_model_native_coax(
    model: &crate::coupling::PassiveStateSpace,
    network: &ExtractionSamples,
    observations: &[NativeCoaxObservation],
    controls: &CoaxValidationControls,
) -> Result<NativeModelComparison> {
    compare_model_native_coax_with_limits(
        model,
        network,
        observations,
        controls,
        &crate::coupling::CouplingResourceLimits::default(),
    )
}
pub fn compare_model_native_coax_with_limits(
    model: &crate::coupling::PassiveStateSpace,
    network: &ExtractionSamples,
    observations: &[NativeCoaxObservation],
    controls: &CoaxValidationControls,
    limits: &crate::coupling::CouplingResourceLimits,
) -> Result<NativeModelComparison> {
    network.validate()?;
    let prepared = model.prepare_admittance_with_limits(limits)?;
    if model.ports != 2
        || !model.dc_valid
        || controls.required_rf_frequencies_hz.is_empty()
        || controls.required_observation_frequencies_hz.is_empty()
        || !matches!(network.provenance.source_kind, SourceKind::NativeOutput)
        || network.binding.reference_ohms != [50., 50.]
        || !same_frequency_roster(
            &network
                .samples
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
            "bound native roster and causal two-port DC model required".into(),
        ));
    }
    let mut maximum_y = 0_f64;
    let mut maximum_s = 0_f64;
    for sample in &network.samples {
        let y = prepared.admittance(sample.frequency_hz)?;
        for (a, b) in y.iter().zip(&sample.admittance_s) {
            maximum_y = maximum_y.max((*a - C::from(*b)).norm());
        }
        maximum_s = maximum_s.max(relative_vectors(
            &sample_scattering(&y.into_iter().map(Fourier::from).collect::<Vec<_>>())?,
            &sample_scattering(&sample.admittance_s)?,
        )?);
    }
    let mut losses = Vec::new();
    for row in observations {
        let expected = row.copper_loss_w.iter().sum::<f64>();
        if !expected.is_finite() || expected <= 0. || row.incident_powers_w != [1., 0.] {
            return Err(Error::InvalidInput(
                "positive measured finite-copper loss and explicit matched 1W incidence".into(),
            ));
        }
        let y = prepared.admittance(row.frequency_hz)?;
        let mut matched = DMatrix::from_row_slice(2, 2, &y);
        for j in 0..2 {
            matched[(j, j)] += 1. / 50.;
        }
        let rhs = nalgebra::DVector::from_vec(vec![C::new(2. / 50_f64.sqrt(), 0.), C::new(0., 0.)]);
        let voltage = matched.lu().solve(&rhs).ok_or(Error::Singular)?;
        let actual = model
            .port_power(row.frequency_hz, voltage.as_slice())?
            .entering_w;
        losses.push((row.frequency_hz, (actual - expected).abs() / expected));
    }
    let maximum_loss = losses.iter().map(|v| v.1).fold(0_f64, f64::max);
    Ok(NativeModelComparison {
        numerical_checks_accepted: maximum_y <= 0.001 && maximum_s <= 0.03 && maximum_loss <= 0.03,
        physical_qualified: false,
        maximum_absolute_admittance_error_s: maximum_y,
        maximum_complex_s_relative: maximum_s,
        copper_loss_relative: losses,
        maximum_copper_loss_relative: maximum_loss,
        frozen_absolute_admittance_tolerance_s: 0.001,
        frozen_complex_s_tolerance: 0.03,
        frozen_copper_loss_tolerance: 0.03,
    })
}

/// Compare interpolated network outputs with separate direct frequency solves.
/// Both datasets must retain the same actual run, material and physical ports.
pub fn compare_native_sweeps(
    network: &ExtractionSamples,
    direct: &ExtractionSamples,
    required_frequencies_hz: &[f64],
    tolerance: f64,
) -> Result<NativeSweepComparison> {
    network.validate()?;
    direct.validate()?;
    if !tolerance.is_finite()
        || tolerance <= 0.
        || tolerance > 0.03
        || !matches!(network.provenance.source_kind, SourceKind::NativeOutput)
        || !matches!(direct.provenance.source_kind, SourceKind::NativeOutput)
        || network.provenance.native_run_id != direct.provenance.native_run_id
        || network.provenance.geometry_artifact != direct.provenance.geometry_artifact
        || network.provenance.material_ids != direct.provenance.material_ids
        || network.binding.geometry_id != direct.binding.geometry_id
        || network.binding.extraction_id != direct.binding.extraction_id
        || network.binding.port_names != direct.binding.port_names
        || network.binding.reference_planes != direct.binding.reference_planes
        || network.binding.wave_convention != direct.binding.wave_convention
        || network.binding.reference_ohms != [50., 50.]
        || direct.binding.reference_ohms != [50., 50.]
        || !same_frequency_roster(
            &direct
                .samples
                .iter()
                .map(|s| s.frequency_hz)
                .collect::<Vec<_>>(),
            required_frequencies_hz,
        )
    {
        return Err(Error::InvalidInput(
            "same-run bound native direct/interpolating sweep comparison".into(),
        ));
    }
    let mut errors = Vec::new();
    for sample in &direct.samples {
        let interpolated = network
            .samples
            .iter()
            .find(|s| same_frequency(s.frequency_hz, sample.frequency_hz))
            .ok_or_else(|| {
                Error::InvalidInput(
                    "every direct frequency must be retained in the interpolating output".into(),
                )
            })?;
        errors.push(relative_vectors(
            &sample_scattering(&interpolated.admittance_s)?,
            &sample_scattering(&sample.admittance_s)?,
        )?);
    }
    let maximum = errors.iter().copied().fold(0_f64, f64::max);
    Ok(NativeSweepComparison {
        numerical_checks_accepted: maximum <= tolerance,
        physical_qualified: false,
        frequencies_hz: required_frequencies_hz.to_vec(),
        complex_s_relative: errors,
        maximum_complex_s_relative: maximum,
        frozen_tolerance: tolerance,
    })
}

/// Frozen successive-mesh checks, separate from each mesh's independent
/// reference/field/current/loss acceptance. This does not promote either mesh.
pub fn compare_native_coax_meshes(
    geometry: &UniformCoax,
    previous: (&ExtractionSamples, &[NativeCoaxObservation]),
    current: (&ExtractionSamples, &[NativeCoaxObservation]),
    controls: &CoaxValidationControls,
) -> Result<NativeCoaxMeshComparison> {
    let (a, b) = (previous.0, current.0);
    if a.provenance.native_run_id.is_none()
        || a.provenance.native_run_id == b.provenance.native_run_id
        || a.provenance.network_artifact == b.provenance.network_artifact
        || a.binding.extraction_id != a.provenance.native_run_id.as_deref().unwrap_or("")
        || b.binding.extraction_id != b.provenance.native_run_id.as_deref().unwrap_or("")
        || a.binding.geometry_id != a.provenance.geometry_artifact
        || b.binding.geometry_id != b.provenance.geometry_artifact
        || a.binding.port_names != b.binding.port_names
        || a.binding.reference_planes != b.binding.reference_planes
        || a.binding.reference_ohms != b.binding.reference_ohms
        || a.binding.wave_convention != b.binding.wave_convention
        || a.binding.circuit_id != b.binding.circuit_id
        || a.provenance.material_ids != b.provenance.material_ids
    {
        return Err(Error::InvalidInput(
            "distinct native mesh runs/artifacts with the same physical port, plane, material and circuit binding".into(),
        ));
    }
    let previous_report = compare_native_coax(geometry, previous.0, previous.1, controls)?;
    let current_report = compare_native_coax(geometry, current.0, current.1, controls)?;
    let mut maximum_s = 0_f64;
    let mut maximum_db = 0_f64;
    let mut maximum_fields = 0_f64;
    let mut maximum_vi = 0_f64;
    let mut maximum_loss = 0_f64;
    for (a, b) in previous.0.samples.iter().zip(&current.0.samples) {
        let a = sample_scattering(&a.admittance_s)?;
        let b = sample_scattering(&b.admittance_s)?;
        maximum_s = maximum_s.max(relative_vectors(&a, &b)?);
        for (a, b) in a.iter().zip(&b) {
            if a.norm() >= 0.01 && b.norm() >= 0.01 {
                maximum_db = maximum_db.max((20. * (a.norm() / b.norm()).log10()).abs());
            }
        }
    }
    for (a, b) in previous.1.iter().zip(current.1) {
        if a.points_m != b.points_m {
            return Err(Error::InvalidInput(
                "identical physical native mesh-comparison point roster".into(),
            ));
        }
        for (a, b) in [
            (&a.electric_peak, &b.electric_peak),
            (&a.magnetic_peak, &b.magnetic_peak),
        ] {
            maximum_fields = maximum_fields.max(relative_vectors(
                &a.iter().flatten().copied().map(C::from).collect::<Vec<_>>(),
                &b.iter().flatten().copied().map(C::from).collect::<Vec<_>>(),
            )?);
        }
        let a = a.copper_loss_w.iter().sum::<f64>();
        let b = b.copper_loss_w.iter().sum::<f64>();
        if b <= 0. {
            return Err(Error::InvalidInput(
                "positive finite conductor loss for mesh comparison".into(),
            ));
        }
        maximum_loss = maximum_loss.max((a - b).abs() / b);
    }
    for (a, b) in previous_report
        .observations
        .iter()
        .zip(&current_report.observations)
    {
        if a.integrals.len() != b.integrals.len() {
            return Err(Error::Dimension);
        }
        for (a, b) in a.integrals.iter().zip(&b.integrals) {
            if a.kind != b.kind || a.count != b.count || a.z_m != b.z_m {
                return Err(Error::InvalidInput(
                    "same native V/I quadratures across meshes".into(),
                ));
            }
            maximum_vi = maximum_vi.max(
                (C::from(a.rms_value) - C::from(b.rms_value)).norm() / C::from(b.rms_value).norm(),
            );
        }
    }
    let independent =
        previous_report.numerical_checks_accepted && current_report.numerical_checks_accepted;
    Ok(NativeCoaxMeshComparison {
        schema: "metaclaw.coax-native-successive-mesh-comparison/1".into(),
        numerical_checks_accepted: independent
            && maximum_s <= 0.03
            && maximum_db <= 0.2
            && maximum_fields <= 0.03
            && maximum_vi <= 0.03
            && maximum_loss <= 0.03,
        physical_qualified: false,
        maximum_complex_s_relative: maximum_s,
        maximum_magnitude_change_db_above_minus40db: maximum_db,
        maximum_fields_relative: maximum_fields,
        maximum_voltage_current_relative: maximum_vi,
        maximum_copper_loss_relative: maximum_loss,
        both_independent_reference_checks_accepted: independent,
    })
}

pub fn sample_scattering(y: &[Fourier]) -> Result<[C; 4]> {
    if y.len() != 4 {
        return Err(Error::Dimension);
    }
    let y = DMatrix::from_row_slice(2, 2, &y.iter().copied().map(C::from).collect::<Vec<_>>());
    let unit = DMatrix::identity(2, 2);
    let plus = &unit + y.scale(50.);
    let s = plus
        .lu()
        .solve(&(unit - y.scale(50.)))
        .ok_or(Error::Singular)?;
    let result = [s[(0, 0)], s[(0, 1)], s[(1, 0)], s[(1, 1)]];
    if result
        .iter()
        .any(|v| !v.re.is_finite() || !v.im.is_finite())
    {
        return Err(Error::NonFinite);
    }
    Ok(result)
}

fn relative_vectors(actual: &[C], expected: &[C]) -> Result<f64> {
    if actual.len() != expected.len() || actual.is_empty() {
        return Err(Error::Dimension);
    }
    let denominator = expected.iter().map(C::norm_sqr).sum::<f64>();
    if denominator <= 0. {
        return Err(Error::InvalidInput("nonzero vector comparison norm".into()));
    }
    Ok((actual
        .iter()
        .zip(expected)
        .map(|(a, b)| (*a - *b).norm_sqr())
        .sum::<f64>()
        / denominator)
        .sqrt())
}

pub fn compare_native_coax(
    geometry: &UniformCoax,
    network: &ExtractionSamples,
    observations: &[NativeCoaxObservation],
    controls: &CoaxValidationControls,
) -> Result<NativeCoaxComparison> {
    geometry.validate()?;
    network.validate()?;
    if !matches!(network.provenance.source_kind, SourceKind::NativeOutput)
        || network.binding.reference_ohms != [50., 50.]
        || geometry.reference_ohms != 50.
        || !same_frequency_roster(
            &network
                .samples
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
        || controls.plan_identity.trim().is_empty()
        || controls.required_rf_frequencies_hz.is_empty()
        || controls.required_observation_frequencies_hz.is_empty()
    {
        return Err(Error::InvalidInput(
            "exact native network/reference/frequency roster".into(),
        ));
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
    let mut max_s = 0_f64;
    for sample in &network.samples {
        let native = sample_scattering(&sample.admittance_s)?;
        let reference = controls.reference(geometry, sample.frequency_hz)?;
        max_s = max_s.max(relative_vectors(
            &native,
            &reference
                .scattering
                .iter()
                .copied()
                .map(C::from)
                .collect::<Vec<_>>(),
        )?);
    }
    let (results, max_quad) =
        compare_observations(geometry, observations, controls, |frequency| {
            let sample = network
                .samples
                .iter()
                .find(|s| same_frequency(s.frequency_hz, frequency))
                .ok_or(Error::Dimension)?;
            sample_scattering(&sample.admittance_s)
        })?;
    let accepted = max_s <= controls.complex_s_relative
        && max_quad <= controls.quadrature_relative
        && results.iter().all(|v| {
            v.electric_relative <= controls.fields_relative
                && v.magnetic_relative <= controls.fields_relative
                && v.copper_loss_relative <= controls.copper_loss_relative
                && v.power_closure_incident_relative <= controls.power_closure_incident_relative
                && v.integrals
                    .iter()
                    .all(|x| x.relative_error <= controls.voltage_current_relative)
        });
    Ok(NativeCoaxComparison{schema:"metaclaw.coax-native-independent-comparison/1".into(),plan_identity:controls.plan_identity.clone(),reference_law:controls.reference_law,
        numerical_checks_accepted:accepted,physical_qualified:false,maximum_complex_s_relative:max_s,maximum_quadrature_relative:max_quad,
        observations:results,required_remaining_gates:vec!["Authoritative native source/material/port/reference-plane/process/resource/solve convergence evidence".into(),
            "Both successive independent mesh comparisons".into(),"Actual unchanged transistor coupling and harmonic/bias power ledger".into()]})
}

// Shared observation arithmetic. Production supplies only its strict admitted
// network lookup; the separate raw helper uses S solely for incident closure.
fn compare_observations(
    geometry: &UniformCoax,
    observations: &[NativeCoaxObservation],
    controls: &CoaxValidationControls,
    scattering_at: impl Fn(f64) -> Result<[C; 4]>,
) -> Result<(Vec<NativeObservationComparison>, f64)> {
    let mut results = Vec::new();
    let mut max_quad = 0_f64;
    for observation in observations {
        let count = observation.points_m.len();
        if count != 576
            || observation.electric_peak.len() != count
            || observation.magnetic_peak.len() != count
            || observation.field_convention != "HFSS-FieldsCalculator-peak:+jwt"
            || observation.incident_powers_w != [1., 0.]
            || observation.quadrature_groups.len() != 12
            || observation
                .copper_loss_w
                .iter()
                .any(|v| !v.is_finite() || *v < 0.)
            || observation
                .electric_peak
                .iter()
                .chain(&observation.magnetic_peak)
                .flatten()
                .any(|v| !v.re.is_finite() || !v.im.is_finite())
        {
            return Err(Error::InvalidInput(
                "complete native SI fields, source and copper-loss observations".into(),
            ));
        }
        let reference = controls.reference(geometry, observation.frequency_hz)?;
        let electric: Vec<[C; 3]> = observation
            .electric_peak
            .iter()
            .map(|v| v.map(|x| C::from(x) / 2_f64.sqrt()))
            .collect();
        let magnetic: Vec<[C; 3]> = observation
            .magnetic_peak
            .iter()
            .map(|v| v.map(|x| C::from(x) / 2_f64.sqrt()))
            .collect();
        let expected: Vec<_> = observation
            .points_m
            .iter()
            .map(|&p| geometry.rms_fields(&reference, p))
            .collect::<Result<_>>()?;
        let e_error = relative_vectors(
            &electric.iter().flatten().copied().collect::<Vec<_>>(),
            &expected.iter().flat_map(|v| v.0).collect::<Vec<_>>(),
        )?;
        let h_error = relative_vectors(
            &magnetic.iter().flatten().copied().collect::<Vec<_>>(),
            &expected.iter().flat_map(|v| v.1).collect::<Vec<_>>(),
        )?;
        let mut integrals = Vec::new();
        let mut visited = vec![false; count];
        for group in &observation.quadrature_groups {
            if ![32, 64].contains(&group.count)
                || !group.z_m.is_finite()
                || group
                    .start
                    .checked_add(group.count)
                    .is_none_or(|end| end > count)
                || ![
                    geometry.length_m * 0.25,
                    geometry.length_m * 0.5,
                    geometry.length_m * 0.75,
                ]
                .contains(&group.z_m)
            {
                return Err(Error::InvalidInput(
                    "declared native quadrature roster".into(),
                ));
            }
            let (v_reference, i_reference) = geometry.rms_voltage_current(&reference, group.z_m)?;
            let mut value = C::default();
            for j in 0..group.count {
                let index = group.start + j;
                if visited[index] {
                    return Err(Error::InvalidInput(
                        "overlapping native quadrature groups".into(),
                    ));
                }
                visited[index] = true;
                let p = observation.points_m[index];
                if (p[2] - group.z_m).abs() > 1e-12 {
                    return Err(Error::InvalidInput("native quadrature z binding".into()));
                }
                if group.kind == "ampere_circle" {
                    let r = (geometry.inner_radius_m + geometry.outer_bore_radius_m) / 2.;
                    let theta = std::f64::consts::TAU * (j as f64 + 0.5) / group.count as f64;
                    if (p[0] - r * theta.cos()).abs() > 1e-12
                        || (p[1] - r * theta.sin()).abs() > 1e-12
                    {
                        return Err(Error::InvalidInput(
                            "native Ampere circle coordinates".into(),
                        ));
                    }
                    value += (magnetic[index][1] * p[0] - magnetic[index][0] * p[1])
                        * std::f64::consts::TAU
                        / group.count as f64;
                } else if group.kind == "voltage_radial_line" {
                    let dr = (geometry.outer_bore_radius_m - geometry.inner_radius_m)
                        / group.count as f64;
                    if (p[0] - geometry.inner_radius_m - dr * (j as f64 + 0.5)).abs() > 1e-12
                        || p[1] != 0.
                    {
                        return Err(Error::InvalidInput(
                            "native voltage line coordinates".into(),
                        ));
                    }
                    value += electric[index][0] * dr;
                } else {
                    return Err(Error::InvalidInput("known physical quadrature kind".into()));
                }
            }
            let expected = if group.kind == "ampere_circle" {
                i_reference
            } else {
                v_reference
            };
            let relative = (value - expected).norm() / expected.norm();
            integrals.push(NativeIntegral {
                kind: group.kind.clone(),
                count: group.count,
                z_m: group.z_m,
                rms_value: value.into(),
                reference_rms_value: expected.into(),
                relative_error: relative,
            });
        }
        if visited.iter().any(|v| !v) {
            return Err(Error::InvalidInput("unbound native field points".into()));
        }
        for item in integrals.iter().filter(|v| v.count == 32) {
            let fine: Vec<_> = integrals
                .iter()
                .filter(|v| v.count == 64 && v.kind == item.kind && v.z_m == item.z_m)
                .collect();
            if fine.len() != 1 {
                return Err(Error::InvalidInput(
                    "independent32/64 quadrature pairing".into(),
                ));
            }
            max_quad = max_quad.max(
                (C::from(item.rms_value) - C::from(fine[0].rms_value)).norm()
                    / C::from(fine[0].rms_value).norm(),
            );
        }
        let s = scattering_at(observation.frequency_hz)?;
        let native_loss = observation.copper_loss_w.iter().sum::<f64>();
        let reference_loss = 1.
            - C::from(reference.scattering[0]).norm_sqr()
            - C::from(reference.scattering[2]).norm_sqr();
        if reference_loss <= 0. {
            return Err(Error::NonFinite);
        }
        results.push(NativeObservationComparison {
            frequency_hz: observation.frequency_hz,
            electric_relative: e_error,
            magnetic_relative: h_error,
            native_copper_loss_w: native_loss,
            reference_copper_loss_w: reference_loss,
            copper_loss_relative: (native_loss - reference_loss).abs() / reference_loss,
            power_closure_incident_relative: (1. - s[0].norm_sqr() - s[2].norm_sqr() - native_loss)
                .abs(),
            integrals,
        });
    }
    Ok((results, max_quad))
}
