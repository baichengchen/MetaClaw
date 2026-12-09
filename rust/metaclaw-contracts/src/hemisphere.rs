//! Shared desktop/runtime contract for the existing scalar hemisphere model.
//! Patches are surface quadrature terms, not Maxwell cells or full-wave evidence.
use crate::ApiError;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::f64::consts::{FRAC_PI_2, TAU};

type Result<T> = std::result::Result<T, ApiError>;
pub const C0: f64 = 299_792_458.0;
pub const SCHEMA: &str = "metahz.lens-hemisphere/v2";
pub const CANDIDATE_SCHEMA: &str = "metahz.lens-hemisphere-candidate/v2";
pub const RESULT_SCHEMA: &str = "metahz.lens-hemisphere-result/v2";
pub const MAX_PATCHES: u64 = 100_000_000;
pub const ARTIFACTS: [&str; 6] = [
    "scene.yaml",
    "candidate.yaml",
    "metrics.yaml",
    "fields.npz",
    "fields.csv",
    "result.yaml",
];

pub fn default_scene() -> Value {
    json!({"schema":SCHEMA,"id":"hemisphere-60ghz-r249-3km",
        "name":"Hemispherical radome · 60 GHz · approximately 100 million patches · 3 km",
        "revision":1,"frequency_Hz":60e9,"center_m":[0,0,0],"source_m":[0,0,0],"target_m":[0,0,3000],
        "shell":{"inner_radius_m":2.49,"polar_limit_rad":FRAC_PI_2,"nominal_pitch_m":C0/60e9/8.0},
        "material":{"name":"Bambu PLA (assumed)","epsilon_r":2.57,"loss_tangent":0.015,"status":"user_assumed","reference_frequency_Hz":60e9},
        "realization":{"min_thickness_m":0.010,"max_thickness_m":0.0185,"thickness_step_m":0.0001},
        "design":{"coefficients_rad":[0,0,0,0],"bounds_rad":[[-3.2,3.2],[-1.6,1.6],[-1.6,1.6],[-1.6,1.6]],"coefficient_step_rad":0.1},
        "solver":{"fidelity":"analytical","patch_chunk_size":65536},
        "observation":{"offsets_m":[[0,0,0],[3,0,0],[-3,0,0],[0,3,0],[0,-3,0],[0,0,-1000],[0,0,1000]]},
        "optimization":{"mode":"ado","seed":19,"max_evaluations":6,"max_seconds":900.0,"max_memory_mb":512}})
}

fn require(ok: bool, message: &str) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(ApiError::invalid(message))
    }
}
fn number(v: &Value, name: &str, low: f64, high: f64) -> Result<f64> {
    v.as_f64()
        .filter(|x| x.is_finite() && *x >= low && *x <= high)
        .ok_or_else(|| ApiError::invalid(format!("{name} must be finite in [{low}, {high}]")))
}
fn integer(v: &Value, name: &str, low: u64, high: u64) -> Result<u64> {
    // Match the Python runtime's strict integer admission. Browser JSON writes
    // integral Number values as integer tokens; YAML 1.0 remains a float.
    v.as_u64()
        .filter(|n| *n >= low && *n <= high)
        .ok_or_else(|| ApiError::invalid(format!("{name} must be an integer in [{low}, {high}]")))
}
fn text(v: &Value, name: &str) -> Result<()> {
    require(
        v.as_str()
            .is_some_and(|s| !s.is_empty() && s.chars().count() <= 200),
        &format!("{name} must be a bounded nonempty string"),
    )
}
fn array<'a>(v: &'a Value, name: &str, len: usize) -> Result<&'a [Value]> {
    v.as_array()
        .filter(|a| a.len() == len)
        .map(Vec::as_slice)
        .ok_or_else(|| ApiError::invalid(format!("{name} requires {len} entries")))
}
fn vector(v: &Value, name: &str) -> Result<[f64; 3]> {
    let a = array(v, name, 3)?;
    Ok([
        number(&a[0], name, -1e6, 1e6)?,
        number(&a[1], name, -1e6, 1e6)?,
        number(&a[2], name, -1e6, 1e6)?,
    ])
}
fn keys(v: &Value, template: &Value, name: &str) -> Result<()> {
    require(
        v.as_object()
            .zip(template.as_object())
            .is_some_and(|(a, b)| a.len() == b.len() && a.keys().all(|k| b.contains_key(k))),
        &format!("{name} has missing or unsupported fields"),
    )
}
/// Exact JSON binding, treating 1 and 1.0 alike as the existing browser does.
pub fn same_json(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(_), Value::Number(_)) => a.as_f64() == b.as_f64(),
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(x, y)| same_json(x, y))
        }
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len()
                && a.iter()
                    .all(|(k, v)| b.get(k).is_some_and(|x| same_json(v, x)))
        }
        _ => a == b,
    }
}
pub fn valid_run_id(v: &str) -> bool {
    !v.is_empty()
        && v.len() <= 128
        && v.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}
fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Layout {
    pub rings: usize,
    pub patches: u64,
    pub rim_sectors: usize,
}
#[derive(Debug, Clone)]
pub struct RingLayout {
    pub counts: Vec<usize>,
    pub offsets: Vec<u64>,
}
impl RingLayout {
    pub fn summary(&self) -> Layout {
        Layout {
            rings: self.counts.len(),
            patches: *self.offsets.last().unwrap_or(&0),
            rim_sectors: *self.counts.last().unwrap_or(&0),
        }
    }
}
/// Bounded ring metadata only: no allocation proportional to physical patch count.
pub fn ring_layout(scene: &Value) -> Result<RingLayout> {
    let s = &scene["shell"];
    let r = number(&s["inner_radius_m"], "inner radius", 0.01, 1e4)?;
    let pitch = number(&s["nominal_pitch_m"], "nominal pitch", 1e-6, 0.1)?;
    require(
        s["polar_limit_rad"].as_f64() == Some(FRAC_PI_2),
        "An exact upper hemisphere is required",
    )?;
    require(pitch <= r, "Nominal pitch exceeds the inner radius")?;
    let rings = ((FRAC_PI_2 * r / pitch + 0.5).floor() as usize).max(2);
    require(rings <= 100_000, "Too many polar rings")?;
    let dt = FRAC_PI_2 / rings as f64;
    let mut counts = Vec::with_capacity(rings);
    let mut offsets = Vec::with_capacity(rings + 1);
    offsets.push(0u64);
    let mut count = 0u64;
    for j in 0..rings {
        let n = ((TAU * r * ((j as f64 + 0.5) * dt).sin() / pitch + 0.5).floor() as usize).max(3);
        count = count
            .checked_add(n as u64)
            .ok_or_else(|| ApiError::invalid("Patch count overflow"))?;
        require(
            count <= MAX_PATCHES,
            "Hemispherical shell exceeds 100 million patches",
        )?;
        counts.push(n);
        offsets.push(count);
    }
    Ok(RingLayout { counts, offsets })
}
pub fn layout(scene: &Value) -> Result<Layout> {
    Ok(ring_layout(scene)?.summary())
}

pub fn validate_coefficients(scene: &Value, values: &Value) -> Result<()> {
    let d = &scene["design"];
    let step = number(&d["coefficient_step_rad"], "coefficient step", 0.001, 1.0)?;
    let bounds = array(&d["bounds_rad"], "coefficient bounds", 4)?;
    for (x, b) in array(values, "phase coefficients", 4)?.iter().zip(bounds) {
        let b = array(b, "coefficient bound", 2)?;
        let lo = number(&b[0], "lower bound", -10.0, 10.0)?;
        let hi = number(&b[1], "upper bound", lo + 0.001, 10.0)?;
        let x = number(x, "phase coefficient", lo, hi)?;
        let lattice = (x - lo) / step;
        require(
            (lattice - lattice.round_ties_even()).abs() <= 1e-6,
            "Phase coefficient is outside the declared lattice",
        )?;
    }
    Ok(())
}
pub fn validate_scene(s: &Value) -> Result<()> {
    let template = default_scene();
    keys(s, &template, "Hemisphere scene")?;
    for key in [
        "shell",
        "material",
        "realization",
        "design",
        "solver",
        "observation",
        "optimization",
    ] {
        keys(&s[key], &template[key], key)?;
    }
    require(s["schema"] == SCHEMA, "Unsupported hemisphere schema")?;
    text(&s["id"], "id")?;
    text(&s["name"], "name")?;
    integer(&s["revision"], "revision", 0, i32::MAX as u64)?;
    let f = number(&s["frequency_Hz"], "frequency", 1e9, 300e9)?;
    let center = vector(&s["center_m"], "center")?;
    let source = vector(&s["source_m"], "source")?;
    let target = vector(&s["target_m"], "target")?;
    ring_layout(s)?;
    let r = s["shell"]["inner_radius_m"].as_f64().unwrap();
    require(
        distance(source, center) < r - 0.001,
        "Source must have 1 mm clearance inside the shell",
    )?;
    require(
        target[2] > center[2] + r + 1.0,
        "Target must be beyond the hemispherical apex",
    )?;
    let m = &s["material"];
    text(&m["name"], "material name")?;
    require(
        m["status"] == "user_assumed",
        "Explicit assumed material status is required",
    )?;
    require(
        m["reference_frequency_Hz"].as_f64() == Some(f),
        "Material extrapolation is not supported",
    )?;
    let er = number(&m["epsilon_r"], "relative permittivity", 1.01, 20.0)?;
    number(&m["loss_tangent"], "loss tangent", 0.0, 0.2)?;
    let re = &s["realization"];
    let low = number(&re["min_thickness_m"], "minimum thickness", 0.0001, 0.1)?;
    let high = number(&re["max_thickness_m"], "maximum thickness", low + 1e-6, 0.1)?;
    let step = number(&re["thickness_step_m"], "thickness step", 1e-6, high - low)?;
    require(
        high - low >= C0 / f / (er.sqrt() - 1.0) + step,
        "Thickness range needs a full 2π span plus one quantization step",
    )?;
    validate_coefficients(s, &s["design"]["coefficients_rad"])?;
    require(
        s["solver"]["fidelity"] == "analytical",
        "Only scalar analytical fidelity is supported",
    )?;
    integer(&s["solver"]["patch_chunk_size"], "patch chunk", 256, 65536)?;
    let offsets = s["observation"]["offsets_m"]
        .as_array()
        .ok_or_else(|| ApiError::invalid("Observation offsets required"))?;
    require(
        (1..=9).contains(&offsets.len()) && same_json(&offsets[0], &json!([0, 0, 0])),
        "One to nine probes are required, with target first",
    )?;
    for v in offsets {
        let o = vector(v, "observation offset")?;
        require(
            o[0].abs() <= 100.0
                && o[1].abs() <= 100.0
                && o[2].abs() <= 1000.0
                && target[2] + o[2] > center[2] + r + 1.0,
            "Observation probe outside the declared region",
        )?;
    }
    let o = &s["optimization"];
    require(o["mode"] == "ado", "Only ADO search is admitted")?;
    integer(&o["seed"], "seed", 0, i32::MAX as u64)?;
    integer(&o["max_evaluations"], "maximum evaluations", 5, 24)?;
    number(&o["max_seconds"], "wall time budget", 10.0, 3600.0)?;
    integer(&o["max_memory_mb"], "memory budget", 256, 2048)?;
    Ok(())
}

/// Validate an actual retained scalar result; never upgrades its physics status.
pub fn validate_result(
    r: &Value,
    expected_run: Option<&str>,
    expected_scene: Option<&Value>,
) -> Result<()> {
    let scene = &r["scene"];
    validate_scene(scene)?;
    validate_scene(&r["source_scene"])?;
    let run = r["run_id"].as_str().unwrap_or("");
    require(
        r["schema"] == RESULT_SCHEMA && valid_run_id(run) && expected_run.is_none_or(|x| x == run),
        "Hemisphere result/run mismatch",
    )?;
    require(
        same_json(scene, &r["source_scene"]) && expected_scene.is_none_or(|x| same_json(x, scene)),
        "Result does not bind the exact source scene",
    )?;
    require(
        r["fidelity"] == "analytical"
            && r["requested_solver"] == "analytical"
            && r["action"] == "evaluate",
        "Mislabeled hemisphere operation",
    )?;
    let c = &r["candidate"];
    keys(
        c,
        &json!({"schema":null,"id":null,"representation":null,"control":null,"coefficients_rad":null}),
        "candidate",
    )?;
    text(&c["id"], "candidate id")?;
    require(
        c["schema"] == CANDIDATE_SCHEMA
            && c["representation"] == "quantized_hemisphere_shell_height_function"
            && c["control"] == "design"
            && c["id"] == r["candidate_id"]
            && same_json(&c["coefficients_rad"], &scene["design"]["coefficients_rad"]),
        "Unbound hemisphere candidate",
    )?;
    let count = layout(scene)?.patches;
    let e = &r["evaluation"];
    require(
        e["physical_patch_count"].as_u64() == Some(count)
            && e["evaluated_patch_count"].as_u64() == Some(count)
            && e["full_surface_evaluated"] == true
            && e["full_wave"] == false
            && e["surface_rule"] == "spherical_ring_exact_area_midpoint",
        "Incomplete or mislabeled hemisphere evaluation",
    )?;
    number(&e["elapsed_seconds"], "elapsed time", 0.0, 1e9)?;
    let target = vector(&scene["target_m"], "target")?;
    let offsets = scene["observation"]["offsets_m"].as_array().unwrap();
    let points: Vec<[f64; 3]> = offsets
        .iter()
        .map(|v| {
            let a = vector(v, "offset").unwrap();
            [target[0] + a[0], target[1] + a[1], target[2] + a[2]]
        })
        .collect();
    require(
        same_json(&r["observation"]["points_m"], &json!(points))
            && e["probe_count"].as_u64() == Some(points.len() as u64),
        "Observation probes differ from the scene",
    )?;
    for kind in ["bare", "lens"] {
        for part in ["real", "imag"] {
            for x in array(
                &r["observation"][kind][part],
                "complex observations",
                points.len(),
            )? {
                number(x, "complex field", -1e100, 1e100)?;
            }
        }
    }
    let m = &r["metrics"];
    for k in [
        "target_intensity",
        "bare_target_intensity",
        "local_slab_transmission_fraction",
    ] {
        number(&m[k], k, 0.0, 1e100)?;
    }
    number(&m["target_enhancement_dB"], "enhancement", -1e6, 1e6)?;
    for (kind, metric) in [
        ("bare", "bare_target_intensity"),
        ("lens", "target_intensity"),
    ] {
        let v = &r["observation"][kind];
        let intensity =
            v["real"][0].as_f64().unwrap().powi(2) + v["imag"][0].as_f64().unwrap().powi(2);
        require(
            (m[metric].as_f64().unwrap() - intensity).abs() <= 1e-20_f64.max(intensity * 1e-8),
            "Target metric differs from the recorded field",
        )?;
    }
    let p = &r["geometry_preview"];
    let points = p["points_m"]
        .as_array()
        .ok_or_else(|| ApiError::invalid("Geometry preview missing"))?;
    require(
        points.len() <= 10000 && p["semantics"].is_string(),
        "Invalid bounded geometry preview",
    )?;
    for point in points {
        vector(point, "preview point")?;
    }
    for h in array(&p["thickness_m"], "preview thickness", points.len())? {
        number(h, "preview thickness", 0.0, 0.1)?;
    }
    for id in array(&p["patch_ids"], "preview patch IDs", points.len())? {
        integer(id, "preview patch ID", 0, count - 1)?;
    }
    let prov = &r["provenance"];
    require(
        prov["scientific_validation"] == false && prov["calibrated"] == false,
        "Scalar result cannot claim physical validation",
    )?;
    require(
        r["limitations"]
            .as_array()
            .is_some_and(|a| !a.is_empty() && a.iter().all(Value::is_string)),
        "Scalar limitations missing",
    )?;
    require(
        r["artifacts"].as_array().is_some_and(|a| {
            a.iter()
                .all(|v| v.as_str().is_some_and(|s| ARTIFACTS.contains(&s)))
        }),
        "Invalid logical artifact inventory",
    )?;
    Ok(())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Patch {
    pub id: u64,
    pub ring: usize,
    pub sector: usize,
    pub point_m: [f64; 3],
    pub normal: [f64; 3],
    pub area_m2: f64,
    pub theta_rad: f64,
    pub phi_rad: f64,
    pub thickness_m: f64,
    pub phase_rad: f64,
}
/// Prepared immutable geometry shared by display and streaming scalar evaluation.
/// Memory grows with the number of polar rings, never the physical patch count.
pub struct Shell {
    rings: RingLayout,
    center: [f64; 3],
    source: [f64; 3],
    target: [f64; 3],
    radius: f64,
    dt: f64,
    k: f64,
    slope: f64,
    low: f64,
    step: f64,
    max_step: f64,
    coefficients: [f64; 4],
    reference: f64,
}
impl Shell {
    pub fn new(scene: &Value) -> Result<Self> {
        validate_scene(scene)?;
        let rings = ring_layout(scene)?;
        let source = vector(&scene["source_m"], "source")?;
        let target = vector(&scene["target_m"], "target")?;
        let k = TAU * scene["frequency_Hz"].as_f64().unwrap() / C0;
        let low = scene["realization"]["min_thickness_m"].as_f64().unwrap();
        let high = scene["realization"]["max_thickness_m"].as_f64().unwrap();
        let step = scene["realization"]["thickness_step_m"].as_f64().unwrap();
        Ok(Self {
            dt: FRAC_PI_2 / rings.counts.len() as f64,
            rings,
            center: vector(&scene["center_m"], "center")?,
            source,
            target,
            radius: scene["shell"]["inner_radius_m"].as_f64().unwrap(),
            k,
            slope: k * (scene["material"]["epsilon_r"].as_f64().unwrap().sqrt() - 1.0),
            low,
            step,
            max_step: ((high - low) / step + 1e-10).floor(),
            coefficients: std::array::from_fn(|i| {
                scene["design"]["coefficients_rad"][i].as_f64().unwrap()
            }),
            reference: distance(target, source),
        })
    }
    pub fn rings(&self) -> &RingLayout {
        &self.rings
    }
    pub fn patch(&self, id: u64) -> Result<Patch> {
        let Self {
            rings,
            center,
            source,
            target,
            radius,
            dt,
            k,
            slope,
            low,
            step,
            max_step,
            coefficients: c,
            reference,
        } = self;
        require(
            id < rings.summary().patches,
            "Preview patch ID out of range",
        )?;
        let ring = rings.offsets.partition_point(|&offset| offset <= id) - 1;
        let sector = (id - rings.offsets[ring]) as usize;
        let theta_low = ring as f64 * dt;
        let theta_high = (ring + 1) as f64 * dt;
        let theta = ((theta_low.cos() + theta_high.cos()) / 2.0).acos();
        let phi = TAU * (sector as f64 + 0.5) / rings.counts[ring] as f64;
        let normal = [
            theta.sin() * phi.cos(),
            theta.sin() * phi.sin(),
            theta.cos(),
        ];
        let point = std::array::from_fn(|i| center[i] + radius * normal[i]);
        let u = theta.sin().powi(2);
        let phase = k * (distance(point, *source) + distance(*target, point) - reference)
            + c[0]
            + c[1] * u
            + c[2] * u * u
            + c[3] * u * (2.0 * phi).cos();
        let raw = low + (-phase - slope * low).rem_euclid(TAU) / slope;
        let thickness = low + ((raw - low) / step).round_ties_even().clamp(0.0, *max_step) * step;
        Ok(Patch {
            id,
            ring,
            sector,
            point_m: point,
            normal,
            area_m2: radius
                * radius
                * (TAU / rings.counts[ring] as f64)
                * (theta_low.cos() - theta_high.cos()),
            theta_rad: theta,
            phi_rad: phi,
            thickness_m: thickness,
            phase_rad: phase,
        })
    }
}
/// Generate only requested design samples. No field value or solver result is fabricated.
pub fn patch_samples(scene: &Value, ids: &[u64]) -> Result<Vec<Patch>> {
    require(
        ids.len() <= 10000,
        "Display sampling is limited to 10,000 patches",
    )?;
    let shell = Shell::new(scene)?;
    ids.iter().map(|&id| shell.patch(id)).collect()
}
fn sampled_indices(count: usize, requested: usize) -> Vec<usize> {
    let n = count.min(requested);
    if n == 1 {
        return vec![0];
    }
    (0..n)
        .map(|i| ((i as f64 * (count - 1) as f64) / (n - 1) as f64).round_ties_even() as usize)
        .collect()
}
pub fn geometry_preview(
    scene: &Value,
    sample_rings: usize,
    sectors_per_ring: usize,
) -> Result<Value> {
    require(
        sample_rings > 0
            && sectors_per_ring > 0
            && sample_rings
                .checked_mul(sectors_per_ring)
                .is_some_and(|x| x <= 10000),
        "Invalid bounded display sampling",
    )?;
    validate_scene(scene)?;
    let rings = ring_layout(scene)?;
    let selected = sampled_indices(rings.counts.len(), sample_rings);
    let mut ids = Vec::new();
    for &j in &selected {
        for k in sampled_indices(rings.counts[j], sectors_per_ring) {
            ids.push(rings.offsets[j] + k as u64);
        }
    }
    let patches = patch_samples(scene, &ids)?;
    Ok(
        json!({"sample_ring_count":selected.len(),"points_m":patches.iter().map(|p|p.point_m).collect::<Vec<_>>(),
        "thickness_m":patches.iter().map(|p|p.thickness_m).collect::<Vec<_>>(),"patch_ids":ids,
        "semantics":"bounded samples of the radial shell; not a reduced solver mesh"}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn default_geometry_is_bounded_and_exactly_admitted() {
        let s = default_scene();
        validate_scene(&s).unwrap();
        assert_eq!(layout(&s).unwrap().patches, 99_860_316);
        assert_eq!(layout(&s).unwrap().rings, 6262);
        let preview = geometry_preview(&s, 17, 32).unwrap();
        assert!(preview["patch_ids"].as_array().unwrap().len() <= 544);
        let ids = vec![0, layout(&s).unwrap().patches - 1];
        for p in patch_samples(&s, &ids).unwrap() {
            assert!((distance(p.point_m, [0.0; 3]) - 2.49).abs() < 1e-14);
            assert!(p.area_m2 > 0.0 && p.point_m[2] > 0.0);
            assert!((0.01..=0.0185).contains(&p.thickness_m));
        }
    }
    #[test]
    fn rejects_scope_budget_and_material_changes_before_large_allocations() {
        for (pointer, value) in [
            ("/unexpected", json!(1)),
            ("/solver/fidelity", json!("full_wave")),
            ("/material/reference_frequency_Hz", json!(59e9)),
            ("/shell/nominal_pitch_m", json!(1e-6)),
            ("/source_m", json!([0, 0, 2.49])),
            ("/design/coefficients_rad", json!([0.03, 0, 0, 0])),
            ("/optimization/mode", json!("ga")),
            ("/solver/patch_chunk_size", json!(true)),
            ("/observation/offsets_m", json!([])),
        ] {
            let mut s = default_scene();
            if pointer == "/unexpected" {
                s["unexpected"] = value;
            } else {
                *s.pointer_mut(pointer).unwrap() = value;
            }
            assert!(validate_scene(&s).is_err(), "{pointer}");
        }
        assert!(geometry_preview(&default_scene(), 10001, 1).is_err());
        assert!(patch_samples(&default_scene(), &[MAX_PATCHES]).is_err());
    }
    #[test]
    fn numeric_json_binding_preserves_coordinates_and_values() {
        assert!(same_json(
            &json!({"x":[0,1,2]}),
            &json!({"x":[0.0,1.0,2.0]})
        ));
        assert!(!same_json(&json!([1.0]), &json!([1.0000000000000002])));
        assert!(!valid_run_id("../another-run"));
        assert!(valid_run_id("lens-run-123"));
    }
}
