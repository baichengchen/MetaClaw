//! Scalar metrics of the analytical planar lens solver: Tx/Rx intensities,
//! the reciprocal two-way response, goal-point field metrics, the fixed 17x17
//! transverse diagnostic plane and the objective status gate (Gate C).
//!
//! Numerical port of `METRIC_BINDINGS`, `_intensity`, `_radar`,
//! `_field_metrics`, `_diagnostic_points`, `_diagnostic_metrics` and
//! `objective_status` (python/metaclaw_solvers/lens/analytical.py lines 24-36
//! and 718-838). Every number is a relative |E|^2 quantity of the same unit-L2
//! aperture excitation: candidate fields are never renormalized, declared
//! weights are applied as given, absolute watts, gain and SNR stay null, a
//! missing numeric target is `unspecified` and nothing here is a Maxwell or
//! full-wave result.
use crate::planar_geometry::goal_direction;
use metaclaw_contracts::ApiError;
use num_complex::Complex64;
use serde_json::{Value, json};
use std::collections::BTreeMap;

type Result<T> = std::result::Result<T, ApiError>;

/// Three complex Cartesian field components per point.
pub type VectorFields = Vec<[Complex64; 3]>;

/// Samples per axis of the transverse diagnostic plane through each goal point.
pub const DIAGNOSTIC_AXIS: usize = 17;
/// Half-span of the diagnostic plane in focal radii.
pub const DIAGNOSTIC_SPAN_RADIUS_MULTIPLE: usize = 3;
/// Floor of every ratio denominator and enhancement argument.
pub const RATIO_FLOOR: f64 = 1e-30;
/// Objective metrics whose default sense is `minimize` (`lens_contract.MINIMIZED_METRICS`).
pub const MINIMIZED_METRICS: [&str; 3] =
    ["focus_position_error_m", "spot_size_m", "sidelobe_ratio"];
/// Goal radius bounds in metres (`lens_contract` goal validation).
const RADIUS_RANGE: (f64, f64) = (1e-6, 100.0);

/// What each objective metric is bound to; carried into every result so a
/// number never appears without its observation plane, polarization and reference.
pub const METRIC_BINDINGS: [(&str, &str); 11] = [
    (
        "target_intensity",
        "beam-weighted relative |E|^2 summed over all polarization components of the Tx illumination at the requested goal points (records[].metrics.requested_focus_m, world frame); identical unit-L2 excitation normalization, no per-candidate renormalization",
    ),
    (
        "receive_sensitivity",
        "beam-weighted relative |E|^2 of the reciprocal Rx excitation at the requested goal points",
    ),
    (
        "two_way_sensitivity",
        "beam-weighted relative |h_rx . h_tx|^2 at the requested goal points; weak isotropic point scatterer with identity polarization dyadic, receive combiner conjugated",
    ),
    (
        "target_enhancement_dB",
        "10 log10(target_intensity / same-excitation bare target intensity)",
    ),
    (
        "two_way_enhancement_dB",
        "10 log10(two_way_sensitivity / same-excitation bare two-way sensitivity)",
    ),
    (
        "focus_position_error_m",
        "distance from the nearest requested goal point to the largest sampled Tx |E|^2 on the declared observation grid (scene.observation, unchanged plane); a boundary maximum is not a focus",
    ),
    (
        "spot_size_m",
        "twice the intensity-weighted RMS radius inside the requested focal disk on the fixed 17x17 transverse diagnostic plane through each goal point (plane normal = goal.direction, span = 3 radii)",
    ),
    (
        "focal_region_fraction",
        "sampled intensity inside the requested focal disk divided by the intensity on the whole diagnostic plane; not system efficiency",
    ),
    (
        "sidelobe_ratio",
        "largest sampled intensity outside the focal disk over the largest inside it, on the diagnostic plane",
    ),
    (
        "local_slab_transmission_fraction",
        "incident-intensity-weighted local |t|^2 over transmissive lenses; analytical auxiliary, not solved flux",
    ),
    (
        "local_slab_reflection_fraction",
        "incident-intensity-weighted local |Gamma|^2 over reflective lenses; analytical auxiliary, not solved flux",
    ),
];

/// Binding text of a declared objective metric.
pub fn metric_binding(metric: &str) -> Option<&'static str> {
    METRIC_BINDINGS
        .iter()
        .find(|(key, _)| *key == metric)
        .map(|(_, text)| *text)
}

fn invalid<T>(message: impl Into<String>) -> Result<T> {
    Err(ApiError::invalid(message))
}

fn check_fields(name: &str, fields: &[[Complex64; 3]]) -> Result<()> {
    if fields
        .iter()
        .flatten()
        .all(|c| c.re.is_finite() && c.im.is_finite())
    {
        Ok(())
    } else {
        invalid(format!("{name} fields must be finite"))
    }
}

fn check_nonnegative(name: &str, values: &[f64]) -> Result<()> {
    if values.iter().all(|v| v.is_finite() && *v >= 0.0) {
        Ok(())
    } else {
        invalid(format!("{name} must be finite and nonnegative"))
    }
}

fn check_points(name: &str, points: &[[f64; 3]]) -> Result<()> {
    if !points.is_empty() && points.iter().flatten().all(|v| v.is_finite()) {
        Ok(())
    } else {
        invalid(format!(
            "{name} must be a nonempty list of finite xyz points"
        ))
    }
}

fn field_of<'a>(
    map: &'a BTreeMap<String, VectorFields>,
    key: &str,
    count: usize,
) -> Result<&'a [[Complex64; 3]]> {
    match map.get(key) {
        Some(field) if field.len() == count => Ok(field.as_slice()),
        Some(_) => invalid(format!("{key} fields must have one entry per point")),
        None => invalid(format!("{key} fields are missing")),
    }
}

/// Sequential `a @ b`.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).fold(0.0, |acc, (x, y)| acc + x * y)
}

fn max_of(values: impl IntoIterator<Item = f64>) -> f64 {
    values.into_iter().fold(f64::NEG_INFINITY, f64::max)
}

/// `np.argmax`: the first index of the largest value.
fn first_argmax(values: &[f64]) -> usize {
    values
        .iter()
        .enumerate()
        .fold(0, |best, (i, &v)| if v > values[best] { i } else { best })
}

/// `np.add.reduce` of a contiguous float64 vector (NumPy pairwise summation).
fn pairwise_sum(values: &[f64]) -> f64 {
    let n = values.len();
    if n < 8 {
        return values.iter().fold(0.0, |acc, &v| acc + v);
    }
    if n <= 128 {
        let mut lanes = [0.0; 8];
        lanes.copy_from_slice(&values[..8]);
        let mut i = 8;
        while i < n - (n % 8) {
            for (lane, &value) in lanes.iter_mut().zip(&values[i..i + 8]) {
                *lane += value;
            }
            i += 8;
        }
        let mut total = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
            + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
        for &value in &values[i..] {
            total += value;
        }
        return total;
    }
    let mut half = n / 2;
    half -= half % 8;
    pairwise_sum(&values[..half]) + pairwise_sum(&values[half..])
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn norm3(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

/// `np.linspace(start, stop, num)` for `num >= 2` and a nonzero step.
fn linspace(start: f64, stop: f64, num: usize) -> Vec<f64> {
    let step = (stop - start) / (num - 1) as f64;
    let mut out: Vec<f64> = (0..num).map(|i| i as f64 * step + start).collect();
    if let Some(last) = out.last_mut() {
        *last = stop;
    }
    out
}

/// `sum_i |E_i|^2` over the three components of every point (port of `_intensity`).
pub fn intensity(field: &[[Complex64; 3]]) -> Result<Vec<f64>> {
    check_fields("field", field)?;
    Ok(field
        .iter()
        .map(|e| e.iter().fold(0.0, |acc, c| acc + c.norm() * c.norm()))
        .collect())
}

/// `|sum_i tx_i rx_i|^2` per point without conjugation (port of `_radar`):
/// reciprocal transfer through a weak isotropic point scatterer with identity
/// polarization dyadic, propagation occurring exactly once per leg.
pub fn radar(tx: &[[Complex64; 3]], rx: &[[Complex64; 3]]) -> Result<Vec<f64>> {
    check_fields("tx", tx)?;
    check_fields("rx", rx)?;
    if tx.len() != rx.len() {
        return invalid("tx and rx fields must have the same point count");
    }
    Ok(tx
        .iter()
        .zip(rx)
        .map(|(t, r)| (t[0] * r[0] + t[1] * r[1] + t[2] * r[2]).norm().powi(2))
        .collect())
}

/// Goal-point metrics of one frequency/beam state (port of `_field_metrics`).
///
/// `fields` holds `tx` and `rx` on the observation `points`; `goal_fields`
/// holds `tx`, `rx`, `bare_tx` and `bare_rx` on the goal samples, one per
/// declared weight. Weights are applied as declared (no normalization), the
/// sampled peak is the first maximum of the Tx intensity, enhancements are
/// `10 log10` of floored ratios, and absolute watts, gain and SNR stay null.
pub fn field_metrics(
    points: &[[f64; 3]],
    fields: &BTreeMap<String, VectorFields>,
    goal_fields: &BTreeMap<String, VectorFields>,
    weights: &[f64],
) -> Result<Value> {
    check_points("points", points)?;
    check_nonnegative("weights", weights)?;
    if weights.is_empty() {
        return invalid("weights must contain one entry per goal point");
    }
    let tx = intensity(field_of(fields, "tx", points.len())?)?;
    let rx = intensity(field_of(fields, "rx", points.len())?)?;
    let goal_tx = field_of(goal_fields, "tx", weights.len())?;
    let goal_rx = field_of(goal_fields, "rx", weights.len())?;
    let bare_tx = field_of(goal_fields, "bare_tx", weights.len())?;
    let bare_rx = field_of(goal_fields, "bare_rx", weights.len())?;
    let peak = first_argmax(&tx);
    let target = intensity(goal_tx)?;
    let target_radar = radar(goal_tx, goal_rx)?;
    let weighted = dot(weights, &target);
    let bare = dot(weights, &intensity(bare_tx)?);
    let two_way = dot(weights, &target_radar);
    let two_way_bare = dot(weights, &radar(bare_tx, bare_rx)?);
    let receive = dot(weights, &intensity(goal_rx)?);
    let enhancement_db = |value: f64, reference: f64| {
        10.0 * (value.max(RATIO_FLOOR) / reference.max(RATIO_FLOOR)).log10()
    };
    Ok(json!({
        "target_intensity": weighted, "bare_target_intensity": bare,
        "target_enhancement_dB": enhancement_db(weighted, bare),
        "two_way_sensitivity": two_way, "bare_two_way_sensitivity": two_way_bare,
        "two_way_enhancement_dB": enhancement_db(two_way, two_way_bare),
        "receive_sensitivity": receive,
        "target_point_intensity": target, "target_point_two_way": target_radar,
        "sampled_peak_m": points[peak], "sampled_peak_intensity": tx[peak],
        "sampled_peak_rx_intensity": max_of(rx.iter().copied()),
        "received_power_W": Value::Null, "gain_dBi": Value::Null, "SNR_dB": Value::Null,
        "normalization": "same unit L2 aperture weights, relative E squared; no absolute source calibration",
    }))
}

/// The 17x17 transverse diagnostic plane through every centre (port of
/// `_diagnostic_points`): plane normal `goal_direction`, in-plane basis
/// `axis_x = normal x anchor` (anchor x unless |normal_x| >= 0.9, then y)
/// normalized and `axis_y = normal x axis_x`, span `+-3 radius_m` per axis,
/// y-major / x-minor. Returns the points (centre outer, sample inner) and the
/// 289 in-plane sample radii.
pub fn diagnostic_points(
    spec: &Value,
    beam: &Value,
    centers: &[[f64; 3]],
) -> Result<(Vec<[f64; 3]>, Vec<f64>)> {
    check_points("centers", centers)?;
    let normal = goal_direction(spec, beam)?;
    let radius = match beam
        .get("goal")
        .and_then(|g| g.get("radius_m"))
        .and_then(Value::as_f64)
    {
        Some(r) if r.is_finite() && (RADIUS_RANGE.0..=RADIUS_RANGE.1).contains(&r) => r,
        _ => return invalid("goal.radius_m must be a finite number between 1e-6 and 100"),
    };
    let anchor = if normal[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let raw = cross(normal, anchor);
    let length = norm3(raw);
    if length <= 0.0 {
        return invalid("goal.direction must not be parallel to its anchor axis");
    }
    let axis_x = raw.map(|v| v / length);
    let axis_y = cross(normal, axis_x);
    let extent = radius * DIAGNOSTIC_SPAN_RADIUS_MULTIPLE as f64;
    let line = linspace(-extent, extent, DIAGNOSTIC_AXIS);
    let mut offsets: Vec<[f64; 3]> = Vec::with_capacity(DIAGNOSTIC_AXIS * DIAGNOSTIC_AXIS);
    for &y in &line {
        for &x in &line {
            offsets.push(std::array::from_fn(|j| x * axis_x[j] + y * axis_y[j]));
        }
    }
    let radii: Vec<f64> = offsets.iter().map(|o| norm3(*o)).collect();
    let points: Vec<[f64; 3]> = centers
        .iter()
        .flat_map(|c| {
            offsets
                .iter()
                .map(move |o| std::array::from_fn(|j| c[j] + o[j]))
        })
        .collect();
    Ok((points, radii))
}

/// Spot size, focal-region fraction and sidelobe ratio on the diagnostic
/// plane (port of `_diagnostic_metrics`). `values` holds `weights.len()`
/// consecutive blocks of `radii.len()` intensities; the disk is `radii <= radius`.
pub fn diagnostic_metrics(
    values: &[f64],
    radii: &[f64],
    radius: f64,
    weights: &[f64],
) -> Result<Value> {
    check_nonnegative("intensity", values)?;
    check_nonnegative("radii", radii)?;
    check_nonnegative("weights", weights)?;
    if !radius.is_finite() || radius < 0.0 {
        return invalid("radius must be finite and nonnegative");
    }
    if weights.is_empty() || radii.is_empty() || values.len() != weights.len() * radii.len() {
        return invalid("intensity must hold one block of diagnostic samples per weight");
    }
    let inside: Vec<bool> = radii.iter().map(|r| *r <= radius).collect();
    let squared: Vec<f64> = radii
        .iter()
        .zip(&inside)
        .filter(|(_, i)| **i)
        .map(|(r, _)| r * r)
        .collect();
    if squared.is_empty() || squared.len() == radii.len() {
        return invalid("the diagnostic plane needs samples inside and outside the focal disk");
    }
    let (mut spot, mut fractions, mut sidelobes) = (Vec::new(), Vec::new(), Vec::new());
    for row in values.chunks(radii.len()) {
        let region: Vec<f64> = row
            .iter()
            .zip(&inside)
            .filter(|(_, i)| **i)
            .map(|(v, _)| *v)
            .collect();
        let exterior = max_of(
            row.iter()
                .zip(&inside)
                .filter(|(_, i)| !**i)
                .map(|(v, _)| *v),
        );
        let total = pairwise_sum(&region);
        let power = total.max(RATIO_FLOOR);
        fractions.push(total / pairwise_sum(row).max(RATIO_FLOOR));
        spot.push(2.0 * (dot(&region, &squared) / power).sqrt());
        sidelobes.push(exterior / max_of(region.iter().copied()).max(RATIO_FLOOR));
    }
    Ok(json!({
        "spot_size_m": dot(weights, &spot), "focal_region_fraction": dot(weights, &fractions),
        "sidelobe_ratio": dot(weights, &sidelobes),
        "diagnostic_sampling": {"shape": [DIAGNOSTIC_AXIS, DIAGNOSTIC_AXIS], "span_radius_multiple": DIAGNOSTIC_SPAN_RADIUS_MULTIPLE,
                                "spot_definition": "twice intensity-weighted RMS radius inside requested focal disk",
                                "region_definition": "sample intensity sum in disk / sum on diagnostic plane; not system efficiency",
                                "sidelobe_definition": "peak outside requested focal disk / peak inside, on diagnostic plane"},
    }))
}

/// Gate C (port of `objective_status`): one row per declared objective with
/// its aggregated value and `met` / `not_met` / `unspecified` status, plus the
/// summary. A missing numeric target is `unspecified`, never a pass; a sense
/// other than `minimize` compares `value >= target`. Returns `(rows, summary)`.
pub fn objective_status(spec: &Value, metrics: &Value) -> Result<(Value, Value)> {
    let Some(observation) = spec.get("observation").filter(|o| o.is_object()) else {
        return invalid("spec.observation must be an object");
    };
    let Some(optimization) = spec.get("optimization").filter(|o| o.is_object()) else {
        return invalid("spec.optimization must be an object");
    };
    if !metrics.is_object() {
        return invalid("metrics must be an object");
    }
    let required = |object: &Value, key: &str, name: &str| -> Result<Value> {
        object
            .get(key)
            .cloned()
            .ok_or_else(|| ApiError::invalid(format!("{name}.{key} is required")))
    };
    let polarization = |side: &str| -> Result<Value> {
        spec.get(side)
            .and_then(|s| s.get("polarization"))
            .cloned()
            .ok_or_else(|| ApiError::invalid(format!("spec.{side}.polarization is required")))
    };
    let explicit_points = match observation.get("points_m") {
        None => 0,
        Some(Value::Array(points)) => points.len(),
        Some(_) => return invalid("observation.points_m must be a list"),
    };
    let observation_context = json!({
        "plane": required(observation, "plane", "observation")?, "origin_m": required(observation, "origin_m", "observation")?,
        "range_m": required(observation, "range_m", "observation")?, "lateral_m": required(observation, "lateral_m", "observation")?,
        "offset_m": observation.get("offset_m").cloned().unwrap_or(json!(0.0)),
        "grid_shape": required(observation, "grid_shape", "observation")?, "explicit_points": explicit_points,
    });
    let polarization_context = json!({
        "tx_local": polarization("tx")?, "rx_local": polarization("rx")?,
        "handling": "all complex Cartesian components summed for intensity; receive combiner conjugated",
    });
    let reference = "identical unit-L2 aperture excitation per beam; relative |E|^2 units; bare comparison uses the same excitation";
    let objectives = match optimization.get("objectives") {
        None => &[][..],
        Some(Value::Array(list)) => list.as_slice(),
        Some(_) => return invalid("optimization.objectives must be a list"),
    };
    let (mut rows, mut declared, mut met) = (Vec::with_capacity(objectives.len()), 0usize, 0usize);
    for objective in objectives {
        let key = objective
            .get("metric")
            .and_then(Value::as_str)
            .ok_or_else(|| ApiError::invalid("objective.metric must be a string"))?;
        let Some(binding) = metric_binding(key) else {
            return invalid(format!("objective metric {key:?} has no declared binding"));
        };
        let sense = match objective.get("sense") {
            None if MINIMIZED_METRICS.contains(&key) => "minimize",
            None => "maximize",
            Some(Value::String(sense)) => sense.as_str(),
            Some(_) => return invalid("objective.sense must be a string"),
        };
        let value = metrics
            .get(key)
            .and_then(Value::as_f64)
            .ok_or_else(|| ApiError::invalid(format!("metrics.{key} must be a number")))?;
        let target = match objective.get("target") {
            None | Some(Value::Null) => None,
            Some(target) => Some(target.as_f64().filter(|t| t.is_finite()).ok_or_else(|| {
                ApiError::invalid("objective.target must be a finite number or null")
            })?),
        };
        let weight = match objective.get("weight") {
            None => json!(1.0),
            Some(weight) if weight.as_f64().is_some_and(|w| w.is_finite() && w >= 0.0) => {
                weight.clone()
            }
            Some(_) => return invalid("objective.weight must be finite and nonnegative"),
        };
        let status = match target {
            None => "unspecified",
            Some(target) => {
                declared += 1;
                let satisfied = if sense == "minimize" {
                    value <= target
                } else {
                    value >= target
                };
                met += usize::from(satisfied);
                if satisfied { "met" } else { "not_met" }
            }
        };
        rows.push(json!({
            "metric": key, "sense": sense, "weight": weight, "value": value, "target": target, "target_status": status,
            "aggregation": required(optimization, "aggregation", "optimization")?, "binding": binding,
            "observation": observation_context, "polarization": polarization_context, "reference": reference,
        }));
    }
    let overall = if declared == 0 {
        "unspecified"
    } else if met == declared {
        "met"
    } else {
        "not_met"
    };
    let summary = json!({
        "declared_targets": declared, "met": met, "not_met": declared - met, "unspecified": rows.len() - declared,
        "overall": overall,
        "rule": "overall is met only when every declared numeric target is met; objectives without a target are unspecified and never count as a pass",
    });
    Ok((Value::Array(rows), summary))
}
