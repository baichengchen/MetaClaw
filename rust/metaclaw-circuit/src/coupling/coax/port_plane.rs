//! Coherent native port-plane V/I calibration, separate from interior fields.
use super::{CoherentLossDrive, NativeQuadratureGroup, UniformCoax};
use crate::{Error, Result, hb::Fourier};
use num_complex::Complex64 as C;
use serde::{Deserialize, Serialize};
mod refinement;
pub use refinement::{
    TerminalIntegralRefinement, TerminalMatrixRefinement, TerminalRefinementFamily,
    TerminalRefinementInput, TerminalRefinementLevel, TerminalRefinementModel,
    compare_terminal_integral_refinements,
};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PortPlaneRoster {
    pub points_m: Vec<[f64; 3]>,
    pub groups: Vec<NativeQuadratureGroup>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CoherentPortPlaneFields {
    pub frequency_hz: f64,
    pub source: CoherentLossDrive,
    pub points_m: Vec<[f64; 3]>,
    pub groups: Vec<NativeQuadratureGroup>,
    /// Explicit SI native peak phasors, time convention exp(+j omega t).
    pub electric_peak: Vec<[Fourier; 3]>,
    pub magnetic_peak: Vec<[Fourier; 3]>,
    pub field_convention: String,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CoherentPortPlaneCalibration {
    pub frequency_hz: f64,
    pub source: CoherentLossDrive,
    pub voltage_rms_coarse_v: [Fourier; 2],
    pub voltage_rms_fine_v: [Fourier; 2],
    pub entering_current_rms_coarse_a: [Fourier; 2],
    pub entering_current_rms_fine_a: [Fourier; 2],
    pub expected_voltage_rms_v: [Fourier; 2],
    pub expected_entering_current_rms_a: [Fourier; 2],
    pub voltage_normalized_error: f64,
    pub current_normalized_error: f64,
    pub voltage_quadrature_indicator: f64,
    pub current_quadrature_indicator: f64,
    pub voltage_floor_dominated: bool,
    pub current_floor_dominated: bool,
    pub native_real_net_power_w: f64,
    pub scattering_real_net_power_w: f64,
    pub incident_normalized_power_residual: f64,
    pub numerical_calibration_accepted: bool,
    pub physical_qualified: bool,
    pub limitation: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PortPlaneIntegralLevel {
    pub count: usize,
    pub voltage_rms_v: [Fourier; 2],
    pub entering_current_rms_a: [Fourier; 2],
    pub voltage_normalized_error: f64,
    pub current_normalized_error: f64,
    pub native_real_net_power_w: f64,
    pub incident_normalized_power_residual: f64,
    pub numerical_calibration_accepted: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PortPlaneVectorRefinement {
    pub coarse_count: usize,
    pub fine_count: usize,
    pub voltage_quadrature_indicator: f64,
    pub current_quadrature_indicator: f64,
    pub local_vector_indicator_accepted: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PortPlaneIntegralSeries {
    pub frequency_hz: f64,
    pub source: CoherentLossDrive,
    pub levels: Vec<PortPlaneIntegralLevel>,
    pub adjacent_vector_refinements: Vec<PortPlaneVectorRefinement>,
    pub expected_voltage_rms_v: [Fourier; 2],
    pub expected_entering_current_rms_a: [Fourier; 2],
    pub voltage_floor_dominated: bool,
    pub current_floor_dominated: bool,
    pub scattering_real_net_power_w: f64,
    pub all_level_calibrations_accepted: bool,
    pub physical_qualified: bool,
}

struct ValidatedPortFields {
    voltage: Vec<[C; 2]>,
    current: Vec<[C; 2]>,
    expected_v: [C; 2],
    expected_i: [C; 2],
    incident: f64,
    scattering_power: f64,
}

struct ExpectedWaveResponse {
    voltage: [C; 2],
    current: [C; 2],
    incident: f64,
    net_power: f64,
}

/// Exact midpoint rosters: both physical annular planes, not interior samples.
pub fn coherent_port_plane_roster(g: &UniformCoax) -> Result<PortPlaneRoster> {
    coherent_port_plane_roster_with_counts(g, &[32, 64])
}

/// Explicit opt-in midpoint refinements; the legacy roster stays 32/64.
/// At most four successive power-of-two levels and 3,840 total points.
pub fn coherent_port_plane_roster_with_counts(
    g: &UniformCoax,
    counts: &[usize],
) -> Result<PortPlaneRoster> {
    g.validate()?;
    if !(2..=4).contains(&counts.len())
        || counts
            .iter()
            .any(|n| !(32..=512).contains(n) || !n.is_power_of_two())
        || counts.windows(2).any(|pair| pair[1] != 2 * pair[0])
    {
        return Err(invalid(
            "two to four successive midpoint levels within 32..512 required",
        ));
    }
    let mut points = Vec::with_capacity(4 * counts.iter().sum::<usize>());
    let mut groups = Vec::with_capacity(4 * counts.len());
    let radius = (g.inner_radius_m + g.outer_bore_radius_m) / 2.;
    for &count in counts {
        for z in [0., g.length_m] {
            let start = points.len();
            for j in 0..count {
                let theta = std::f64::consts::TAU * (j as f64 + 0.5) / count as f64;
                points.push([radius * theta.cos(), radius * theta.sin(), z]);
            }
            groups.push(NativeQuadratureGroup {
                kind: "ampere_circle".into(),
                count,
                start,
                z_m: z,
            });
            let start = points.len();
            for j in 0..count {
                points.push([
                    g.inner_radius_m
                        + (g.outer_bore_radius_m - g.inner_radius_m) * (j as f64 + 0.5)
                            / count as f64,
                    0.,
                    z,
                ]);
            }
            groups.push(NativeQuadratureGroup {
                kind: "voltage_radial_line".into(),
                count,
                start,
                z_m: z,
            });
        }
    }
    Ok(PortPlaneRoster {
        points_m: points,
        groups,
    })
}
fn norm(v: &[C; 2]) -> f64 {
    v[0].norm().hypot(v[1].norm())
}
fn error(a: &[C; 2], b: &[C; 2], floor: f64) -> f64 {
    norm(&[a[0] - b[0], a[1] - b[1]]) / norm(b).max(floor)
}
fn invalid(message: &str) -> Error {
    Error::InvalidInput(message.into())
}

fn expected_wave_response(
    scattering: &[Fourier],
    source: &CoherentLossDrive,
) -> Result<ExpectedWaveResponse> {
    if scattering.len() != 4
        || source.role.trim().is_empty()
        || scattering
            .iter()
            .any(|v| !v.re.is_finite() || !v.im.is_finite())
    {
        return Err(invalid(
            "complete finite scattering and declared coherent source required",
        ));
    }
    let a = source.incident_wave_sqrt_w.map(C::from);
    for (i, value) in a.iter().enumerate() {
        let power = source.port_powers_w[i];
        let phase = source.port_phases_deg[i];
        if !value.re.is_finite()
            || !value.im.is_finite()
            || !power.is_finite()
            || power < 0.
            || !phase.is_finite()
            || power == 0. && *value != C::default()
            || (power - value.norm_sqr()).abs() > 64. * f64::EPSILON
            || (C::from_polar(power.sqrt(), phase.to_radians()) - *value).norm()
                > 64. * f64::EPSILON
        {
            return Err(invalid(
                "coherent power-wave sqrt(watt)/power/phase identity differs",
            ));
        }
    }
    let incident = a.iter().map(C::norm_sqr).sum::<f64>();
    if !incident.is_finite() || (incident - 1.).abs() > 64. * f64::EPSILON {
        return Err(invalid("one watt total coherent incidence required"));
    }
    let s = scattering.iter().copied().map(C::from).collect::<Vec<_>>();
    let b = [s[0] * a[0] + s[1] * a[1], s[2] * a[0] + s[3] * a[1]];
    Ok(ExpectedWaveResponse {
        voltage: [50_f64.sqrt() * (a[0] + b[0]), 50_f64.sqrt() * (a[1] + b[1])],
        current: [(a[0] - b[0]) / 50_f64.sqrt(), (a[1] - b[1]) / 50_f64.sqrt()],
        incident,
        net_power: incident - b.iter().map(C::norm_sqr).sum::<f64>(),
    })
}

/// The caller must separately establish source/units/geometry/mode authority.
/// This accepts finite raw S for diagnosis but does not admit S as passive.
fn integrate_and_validate(
    g: &UniformCoax,
    scattering: &[Fourier],
    fields: &CoherentPortPlaneFields,
    counts: &[usize],
) -> Result<ValidatedPortFields> {
    let roster = coherent_port_plane_roster_with_counts(g, counts)?;
    if g.reference_ohms != 50.
        || !fields.frequency_hz.is_finite()
        || fields.frequency_hz <= 0.
        || fields.field_convention != "HFSS-FieldsCalculator-peak:+jwt"
        || scattering.len() != 4
        || fields.source.role.trim().is_empty()
        || fields.points_m.len() != roster.points_m.len()
        || fields.electric_peak.len() != roster.points_m.len()
        || fields.magnetic_peak.len() != roster.points_m.len()
        || fields.groups.len() != roster.groups.len()
    {
        return Err(invalid(
            "complete source-bound two-port plane field roster required",
        ));
    }
    if scattering
        .iter()
        .chain(fields.electric_peak.iter().flatten())
        .chain(fields.magnetic_peak.iter().flatten())
        .any(|v| !v.re.is_finite() || !v.im.is_finite())
    {
        return Err(Error::NonFinite);
    }
    for (actual, expected) in fields.points_m.iter().zip(&roster.points_m) {
        if actual
            .iter()
            .zip(expected)
            .any(|(a, b)| !a.is_finite() || (a - b).abs() > 1e-12)
        {
            return Err(invalid(
                "actual annular plane quadrature coordinates differ",
            ));
        }
    }
    for (actual, expected) in fields.groups.iter().zip(&roster.groups) {
        if actual.kind != expected.kind
            || actual.count != expected.count
            || actual.start != expected.start
            || actual.z_m != expected.z_m
        {
            return Err(invalid(
                "exact ordered port-plane quadrature groups required",
            ));
        }
    }
    let expected = expected_wave_response(scattering, &fields.source)?;
    let mut voltage = vec![[C::default(); 2]; counts.len()];
    let mut current = voltage.clone();
    for group in &fields.groups {
        let level = counts
            .iter()
            .position(|n| *n == group.count)
            .ok_or_else(|| invalid("undeclared terminal integral level"))?;
        let port = usize::from(group.z_m == g.length_m);
        let mut value = C::default();
        for j in 0..group.count {
            let index = group.start + j;
            let point = fields.points_m[index];
            if group.kind == "ampere_circle" {
                let h = fields.magnetic_peak[index].map(C::from);
                value += (h[1] * point[0] - h[0] * point[1]) * std::f64::consts::TAU
                    / group.count as f64
                    / 2_f64.sqrt();
            } else {
                value += C::from(fields.electric_peak[index][0])
                    * (g.outer_bore_radius_m - g.inner_radius_m)
                    / group.count as f64
                    / 2_f64.sqrt();
            }
        }
        if group.kind == "ampere_circle" {
            current[level][port] = if port == 0 { value } else { -value };
        } else {
            voltage[level][port] = value;
        }
    }
    Ok(ValidatedPortFields {
        voltage,
        current,
        expected_v: expected.voltage,
        expected_i: expected.current,
        incident: expected.incident,
        scattering_power: expected.net_power,
    })
}

fn level_metrics(
    data: &ValidatedPortFields,
    index: usize,
    count: usize,
) -> Result<PortPlaneIntegralLevel> {
    let voltage = data.voltage[index];
    let current = data.current[index];
    let ve = error(&voltage, &data.expected_v, 50e-12);
    let ie = error(&current, &data.expected_i, 1e-12);
    let native_power = (voltage[0] * current[0].conj() + voltage[1] * current[1].conj()).re;
    let power_indicator = (native_power - data.scattering_power).abs() / data.incident;
    if [ve, ie, native_power, power_indicator]
        .iter()
        .any(|v| !v.is_finite())
    {
        return Err(Error::NonFinite);
    }
    Ok(PortPlaneIntegralLevel {
        count,
        voltage_rms_v: voltage.map(Fourier::from),
        entering_current_rms_a: current.map(Fourier::from),
        voltage_normalized_error: ve,
        current_normalized_error: ie,
        native_real_net_power_w: native_power,
        incident_normalized_power_residual: power_indicator,
        numerical_calibration_accepted: ve <= 0.01 && ie <= 0.01 && power_indicator <= 0.005,
    })
}

/// Return every declared integral level; no finest/passing basis is selected.
pub fn integrate_coherent_port_planes_with_counts(
    g: &UniformCoax,
    scattering: &[Fourier],
    fields: &CoherentPortPlaneFields,
    counts: &[usize],
) -> Result<PortPlaneIntegralSeries> {
    let data = integrate_and_validate(g, scattering, fields, counts)?;
    let levels = counts
        .iter()
        .enumerate()
        .map(|(i, n)| level_metrics(&data, i, *n))
        .collect::<Result<Vec<_>>>()?;
    let mut adjacent = Vec::new();
    for i in 1..counts.len() {
        let vq = error(&data.voltage[i - 1], &data.voltage[i], 50e-12);
        let iq = error(&data.current[i - 1], &data.current[i], 1e-12);
        if !vq.is_finite() || !iq.is_finite() {
            return Err(Error::NonFinite);
        }
        adjacent.push(PortPlaneVectorRefinement {
            coarse_count: counts[i - 1],
            fine_count: counts[i],
            voltage_quadrature_indicator: vq,
            current_quadrature_indicator: iq,
            local_vector_indicator_accepted: vq <= 0.003 && iq <= 0.003,
        });
    }
    Ok(PortPlaneIntegralSeries {
        frequency_hz: fields.frequency_hz,
        source: fields.source.clone(),
        all_level_calibrations_accepted: levels.iter().all(|v| v.numerical_calibration_accepted),
        levels,
        adjacent_vector_refinements: adjacent,
        expected_voltage_rms_v: data.expected_v.map(Fourier::from),
        expected_entering_current_rms_a: data.expected_i.map(Fourier::from),
        voltage_floor_dominated: norm(&data.expected_v) < 50e-12,
        current_floor_dominated: norm(&data.expected_i) < 1e-12,
        scattering_real_net_power_w: data.scattering_power,
        physical_qualified: false,
    })
}

/// Legacy 32/64 contract; unchanged arithmetic, source checks and gates.
pub fn calibrate_coherent_port_planes(
    g: &UniformCoax,
    scattering: &[Fourier],
    fields: &CoherentPortPlaneFields,
) -> Result<CoherentPortPlaneCalibration> {
    let data = integrate_and_validate(g, scattering, fields, &[32, 64])?;
    let final_level = level_metrics(&data, 1, 64)?;
    let voltage = data.voltage;
    let current = data.current;
    let expected_v = data.expected_v;
    let expected_i = data.expected_i;
    let vf = 50e-12;
    let af = 1e-12;
    let ve = final_level.voltage_normalized_error;
    let ie = final_level.current_normalized_error;
    let vq = error(&voltage[0], &voltage[1], vf);
    let iq = error(&current[0], &current[1], af);
    let native_power = final_level.native_real_net_power_w;
    let scattering_power = data.scattering_power;
    let power_indicator = final_level.incident_normalized_power_residual;
    if [
        ve,
        ie,
        vq,
        iq,
        native_power,
        scattering_power,
        power_indicator,
    ]
    .iter()
    .any(|v| !v.is_finite())
    {
        return Err(Error::NonFinite);
    }
    Ok(CoherentPortPlaneCalibration {
        frequency_hz:fields.frequency_hz,source:fields.source.clone(),
        voltage_rms_coarse_v:voltage[0].map(Fourier::from),
        voltage_rms_fine_v:voltage[1].map(Fourier::from),
        entering_current_rms_coarse_a:current[0].map(Fourier::from),
        entering_current_rms_fine_a:current[1].map(Fourier::from),
        expected_voltage_rms_v:expected_v.map(Fourier::from),
        expected_entering_current_rms_a:expected_i.map(Fourier::from),
        voltage_normalized_error:ve,current_normalized_error:ie,
        voltage_quadrature_indicator:vq,current_quadrature_indicator:iq,
        voltage_floor_dominated:norm(&expected_v)<vf,current_floor_dominated:norm(&expected_i)<af,
        native_real_net_power_w:native_power,scattering_real_net_power_w:scattering_power,
        incident_normalized_power_residual:power_indicator,
        numerical_calibration_accepted:ve<=0.01&&ie<=0.01&&vq<=0.003&&iq<=0.003&&power_indicator<=0.005,
        physical_qualified:false,
        limitation:"Coherent terminal calibration only. Native source/real-reference/mode/material/mesh authority, passive admission and complete thermal loss partitions remain separate; incident-normalized power cannot resolve every weak dissipative channel.".into(),
    })
}
