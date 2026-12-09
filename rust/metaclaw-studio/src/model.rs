//! Browser-independent authoring and result contracts. No solver or fabricated RF data.
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeSet;

pub const STORAGE_KEY: &str = "metaclaw.rust-studio.desktop.v1";
pub const API: &str = "/api/antenna/live/workspace";
pub const MAX_DOCUMENT: usize = 8 * 1024 * 1024;
pub type Result<T> = std::result::Result<T, String>;

pub fn validate_field_view(v: &Value, job: &Value) -> Result<()> {
    if v["schema"] != "metaclaw.rust-field-view/1"
        || v["native_run_id"] != job["id"]
        || v["scene_ref"]["id"] != job["scene"]["id"]
        || v["scene_ref"]["revision"] != job["scene"]["revision"]
        || v["frequency_hz"] != 60e9
        || v["incident_power_w"] != 1.
        || v["incident_phase_rad"] != 0.
        || v["fresh_solve_performed"] != false
    {
        return Err("Field evidence owner or normalization differs".into());
    }
    for key in [
        "points_m",
        "E_magnitude_v_m",
        "H_magnitude_a_m",
        "region_ids",
        "weights_m2",
    ] {
        if v[key].as_array().is_none_or(|a| a.len() != 5038) {
            return Err("Field sample count differs".into());
        }
    }
    for i in 0..5038 {
        point(&v["points_m"][i])?;
        for key in ["E_magnitude_v_m", "H_magnitude_a_m"] {
            if number(&v[key][i])? < 0. {
                return Err("Negative field magnitude".into());
            }
        }
        positive(&v["weights_m2"][i])?;
        if !["air_near", "air_far", "substrate_mid"]
            .contains(&v["region_ids"][i].as_str().unwrap_or(""))
        {
            return Err("Unknown sample region".into());
        }
    }
    Ok(())
}

/// Exact numerical data equality across YAML's `1.0` and JSON's `1` spellings.
/// This is not a tolerance: adjacent binary64 values remain different, and an
/// integer beyond the exact floating-point range is never rounded for comparison.
pub fn same_data(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(a), Value::Number(b)) => {
            if a == b {
                return true;
            }
            let int_float = |integer: &serde_json::Number, float: &serde_json::Number| {
                let Some(f) = float.as_f64() else {
                    return false;
                };
                if f.fract() != 0. {
                    return false;
                }
                if let Some(i) = integer.as_u64() {
                    (0. ..18_446_744_073_709_551_616.).contains(&f) && f as u64 == i
                } else if let Some(i) = integer.as_i64() {
                    (-9_223_372_036_854_775_808. ..9_223_372_036_854_775_808.).contains(&f)
                        && f as i64 == i
                } else {
                    false
                }
            };
            if a.is_f64() && !b.is_f64() {
                int_float(b, a)
            } else if b.is_f64() && !a.is_f64() {
                int_float(a, b)
            } else {
                false
            }
        }
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| same_data(a, b))
        }
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len()
                && a.iter()
                    .all(|(k, v)| b.get(k).is_some_and(|other| same_data(v, other)))
        }
        _ => a == b,
    }
}

pub fn decode(text: &str) -> Result<Value> {
    if text.len() > MAX_DOCUMENT {
        return Err("Document exceeds 8 MiB".into());
    }
    let yaml: serde_yaml_ng::Value =
        serde_yaml_ng::from_str(text).map_err(|_| "Invalid YAML/JSON document")?;
    fn bounded(v: &serde_yaml_ng::Value, depth: usize, count: &mut usize) -> Result<()> {
        *count += 1;
        if depth > 64 || *count > 500_000 {
            return Err("Document nesting or node limit exceeded".into());
        }
        match v {
            serde_yaml_ng::Value::Tagged(_) => return Err("YAML tags are unsupported".into()),
            serde_yaml_ng::Value::Sequence(a) => {
                for x in a {
                    bounded(x, depth + 1, count)?;
                }
            }
            serde_yaml_ng::Value::Mapping(a) => {
                for (k, x) in a {
                    if !k.is_string() {
                        return Err("Mapping keys must be strings".into());
                    }
                    bounded(x, depth + 1, count)?;
                }
            }
            serde_yaml_ng::Value::Number(n) if n.as_f64().is_some_and(|n| !n.is_finite()) => {
                return Err("Nonfinite number".into());
            }
            _ => {}
        }
        Ok(())
    }
    bounded(&yaml, 0, &mut 0)?;
    serde_json::to_value(yaml).map_err(|_| "Document contains unsupported values".into())
}

pub fn identifier(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 128
        && s.as_bytes()[0].is_ascii_alphanumeric()
        && s.bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"_.:-".contains(&c))
}
pub fn array<'a>(v: &'a Value, key: &str) -> Result<&'a Vec<Value>> {
    v[key]
        .as_array()
        .ok_or_else(|| format!("{key}: array required"))
}
fn number(v: &Value) -> Result<f64> {
    v.as_f64()
        .filter(|n| n.is_finite())
        .ok_or("Finite number required".into())
}
fn positive(v: &Value) -> Result<f64> {
    let n = number(v)?;
    if n > 0. {
        Ok(n)
    } else {
        Err("Positive value required".into())
    }
}
fn name(v: &Value) -> Result<&str> {
    v.as_str()
        .filter(|s| identifier(s))
        .ok_or("Valid identifier required".into())
}
fn exact_keys(v: &Value, required: &[&str], optional: &[&str]) -> Result<()> {
    let m = v.as_object().ok_or("Object required")?;
    if required.iter().any(|k| !m.contains_key(*k))
        || m.keys()
            .any(|k| !required.contains(&k.as_str()) && !optional.contains(&k.as_str()))
    {
        return Err("Object has missing or unknown contract fields".into());
    }
    Ok(())
}
pub fn bounds(v: &Value, sheet: bool) -> Result<[f64; 6]> {
    let a = v
        .as_array()
        .filter(|a| a.len() == 6)
        .ok_or("Six metre bounds required")?;
    let mut b = [0.; 6];
    for i in 0..6 {
        b[i] = number(&a[i])?;
    }
    let widths = [b[1] - b[0], b[3] - b[2], b[5] - b[4]];
    if b.iter().any(|n| n.abs() > 100.)
        || widths.iter().any(|n| *n < 0.)
        || widths.iter().filter(|n| **n == 0.).count() != usize::from(sheet)
    {
        return Err("Invalid solid/sheet extents".into());
    }
    Ok(b)
}
fn point(v: &Value) -> Result<[f64; 3]> {
    let a = v
        .as_array()
        .filter(|a| a.len() == 3)
        .ok_or("3D endpoint required")?;
    Ok([number(&a[0])?, number(&a[1])?, number(&a[2])?])
}
fn inside(p: [f64; 3], b: [f64; 6]) -> bool {
    (0..3).all(|i| p[i] >= b[2 * i] - 1e-12 && p[i] <= b[2 * i + 1] + 1e-12)
}
fn overlap(a: [f64; 6], b: [f64; 6]) -> bool {
    (0..3).all(|i| a[2 * i + 1].min(b[2 * i + 1]) - a[2 * i].max(b[2 * i]) > 1e-12)
}
fn crosses(line: [[f64; 3]; 2], b: [f64; 6]) -> bool {
    let Some(axis) = (0..3).find(|i| line[0][*i] != line[1][*i]) else {
        return false;
    };
    if (0..3)
        .any(|i| i != axis && (line[0][i] < b[2 * i] - 1e-12 || line[0][i] > b[2 * i + 1] + 1e-12))
    {
        return false;
    }
    let lo = line[0][axis].min(line[1][axis]) + 1e-12;
    let hi = line[0][axis].max(line[1][axis]) - 1e-12;
    lo.max(b[2 * axis]) < hi.min(b[2 * axis + 1])
        || b[2 * axis] == b[2 * axis + 1] && lo < b[2 * axis] && b[2 * axis] < hi
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SceneRoute {
    LumpedPort,
    PlaneWave,
    WavePort,
}

pub const PLANE_WAVE_RESULT_SCHEMA: &str = "metaclaw.harp-plane-wave-result/1";
pub const WAVE_PORT_RESULT_SCHEMA: &str = "metaclaw.harp-wave-scene-result/1";

/// Selects the scene's excitation route from its declared fields only.
pub fn scene_route(scene: &Value) -> Result<SceneRoute> {
    let ports = array(scene, "ports")?;
    if ports.iter().any(|port| port["type"] == "wave") {
        if ports.iter().any(|port| port["type"] != "wave") {
            return Err("Wave and lumped ports cannot share one scene.".into());
        }
        if scene.get("excitation").is_some() {
            return Err("Plane-wave excitation cannot be combined with wave ports.".into());
        }
        Ok(SceneRoute::WavePort)
    } else if scene.get("excitation").is_some() {
        Ok(SceneRoute::PlaneWave)
    } else {
        Ok(SceneRoute::LumpedPort)
    }
}

fn validate_material_loss(loss: &Value, scalar_epsilon: bool) -> Result<()> {
    let frequency_keys = ["at_hz", "f_low_hz", "f_high_hz"];
    let (key, limit) = match loss["kind"].as_str() {
        Some("conductivity") => {
            exact_keys(loss, &["kind", "sigma_s_m"], &[])?;
            ("sigma_s_m", 1e8)
        }
        Some("loss_tangent") => {
            exact_keys(
                loss,
                &["kind", "tan_delta"],
                &["model", "at_hz", "f_low_hz", "f_high_hz"],
            )?;
            if loss.get("model").is_some_and(|model| {
                !matches!(model.as_str(), Some("per_frequency" | "djordjevic_sarkar"))
            }) {
                return Err("Unsupported loss tangent model".into());
            }
            ("tan_delta", 10.)
        }
        Some("djordjevic_sarkar") => {
            exact_keys(
                loss,
                &["kind", "eps_r", "tan_delta", "at_hz", "f_low_hz", "f_high_hz"],
                &[],
            )?;
            if !scalar_epsilon {
                return Err("dispersive materials require scalar epsilon_r".into());
            }
            if !(1. ..=1000.).contains(&number(&loss["eps_r"])?) {
                return Err("Invalid material loss".into());
            }
            ("tan_delta", 10.)
        }
        Some("debye") => {
            exact_keys(loss, &["kind", "poles"], &["epsilon_inf"])?;
            if !scalar_epsilon {
                return Err("dispersive materials require scalar epsilon_r".into());
            }
            let poles = loss["poles"]
                .as_array()
                .filter(|poles| (1..=32).contains(&poles.len()))
                .ok_or("Invalid Debye pole")?;
            for pole in poles {
                exact_keys(pole, &["delta_epsilon", "tau_seconds"], &[])
                    .map_err(|_| "Invalid Debye pole")?;
                if positive(&pole["delta_epsilon"]).is_err()
                    || positive(&pole["tau_seconds"]).is_err()
                {
                    return Err("Invalid Debye pole".into());
                }
            }
            if let Some(epsilon) = loss.get("epsilon_inf")
                && !(1. ..=1000.).contains(&number(epsilon)?)
            {
                return Err("Invalid material loss".into());
            }
            return Ok(());
        }
        _ => return Err("Explicit material loss required".into()),
    };
    if !(0. ..=limit).contains(&number(&loss[key])?) {
        return Err("Invalid material loss".into());
    }
    for key in frequency_keys {
        if loss.get(key).is_some_and(|v| !positive(v).is_ok_and(|n| n <= 1e13)) {
            return Err("Invalid dispersive frequency".into());
        }
    }
    Ok(())
}

fn validate_wave_ports(ports: &[Value]) -> Result<()> {
    let mut ids = BTreeSet::new();
    for port in ports {
        exact_keys(
            port,
            &["id", "type", "normal_axis", "direction", "sheet_bounds_m", "modes"],
            &["deembed_m", "beta_probe_planes", "line_observer"],
        )
        .map_err(|_| "Invalid wave port")?;
        let id = name(&port["id"]).map_err(|_| "Invalid wave port")?;
        if !ids.insert(id)
            || !matches!(port["normal_axis"].as_str(), Some("x" | "y" | "z"))
            || !matches!(port["direction"].as_i64(), Some(1 | -1))
            || port["sheet_bounds_m"].as_array().is_none_or(|sheet| {
                sheet.len() != 6 || sheet.iter().any(|value| number(value).is_err())
            })
        {
            return Err("Invalid wave port".into());
        }
    }
    Ok(())
}

/// Local structural admission. The runtime remains authoritative for physical support.
pub fn validate_scene(s: &Value) -> Result<()> {
    if serde_json::to_vec(s).map_err(|e| e.to_string())?.len() > 1024 * 1024 {
        return Err("Scene exceeds 1 MiB".into());
    }
    exact_keys(
        s,
        &[
            "schema",
            "id",
            "revision",
            "name",
            "units",
            "provenance",
            "materials",
            "dielectrics",
            "conductors",
            "initial_conductor_ids",
            "ports",
            "frequencies_hz",
            "targets",
            "mesh",
            "boundary",
        ],
        &["excitations", "excitation"],
    )?;
    let route = scene_route(s)?;
    if s["schema"] != "metaclaw.antenna-scene/1"
        || s["units"] != "m"
        || s["revision"].as_u64().is_none_or(|n| n > 2_147_483_647)
        || s["name"]
            .as_str()
            .is_none_or(|n| n.trim().is_empty() || n.len() > 200)
        || !s["provenance"].is_object()
    {
        return Err("Invalid scene identity, revision or SI units".into());
    }
    name(&s["id"])?;
    let materials = array(s, "materials")?;
    let dielectrics = array(s, "dielectrics")?;
    let conductors = array(s, "conductors")?;
    let ports = array(s, "ports")?;
    let valid_route_counts = match route {
        SceneRoute::LumpedPort => conductors.len() >= 2 && ports.len() == 1,
        SceneRoute::PlaneWave => ports.len() <= 1,
        SceneRoute::WavePort => (1..=16).contains(&ports.len()),
    };
    if materials.len() > 64
        || dielectrics.len() > 4096
        || conductors.len() > 4096
        || !valid_route_counts
    {
        return Err("Unsupported scene object count".into());
    }
    let mut material_ids = BTreeSet::new();
    let mut geometry_ids = BTreeSet::new();
    let mut boxes = Vec::new();
    for m in materials {
        let e = if m.get("epsilon_r_diagonal").is_some() {
            "epsilon_r_diagonal"
        } else {
            "epsilon_r"
        };
        let u = if m.get("mu_r_diagonal").is_some() {
            "mu_r_diagonal"
        } else {
            "mu_r"
        };
        exact_keys(m, &["id", e, u, "loss"], &[])?;
        if !material_ids.insert(name(&m["id"])?) {
            return Err("Duplicate material".into());
        }
        for k in [e, u] {
            let values = if k.ends_with("diagonal") {
                m[k].as_array()
                    .filter(|a| a.len() == 3)
                    .ok_or("Three diagonal entries required")?
                    .clone()
            } else {
                vec![m[k].clone()]
            };
            for v in values {
                if !(1. ..=1000.).contains(&number(&v)?) {
                    return Err("Material tensor outside supported range".into());
                }
            }
        }
        validate_material_loss(&m["loss"], e == "epsilon_r")?;
    }
    for d in dielectrics {
        exact_keys(d, &["id", "material_id", "bounds_m"], &[])?;
        if !geometry_ids.insert(name(&d["id"])?) || !material_ids.contains(name(&d["material_id"])?)
        {
            return Err("Duplicate geometry or unknown dielectric material".into());
        }
        let b = bounds(&d["bounds_m"], false)?;
        if boxes.iter().any(|other| overlap(b, *other)) {
            return Err("Dielectric overlap requires a partition".into());
        }
        boxes.push(b);
    }
    for c in conductors {
        exact_keys(
            c,
            &["id", "kind", "role", "bounds_m"],
            &["material_id", "constitutive_model"],
        )?;
        if !geometry_ids.insert(name(&c["id"])?)
            || !["fixed", "design"].contains(&c["role"].as_str().unwrap_or(""))
            || !["sheet", "solid"].contains(&c["kind"].as_str().unwrap_or(""))
        {
            return Err("Invalid or duplicate conductor".into());
        }
        let b = bounds(&c["bounds_m"], c["kind"] == "sheet")?;
        if c.get("material_id").is_some() || c.get("constitutive_model").is_some() {
            let m = materials
                .iter()
                .find(|m| m["id"] == c["material_id"])
                .ok_or("Unknown metal material")?;
            if c["kind"] != "solid"
                || c["role"] != "fixed"
                || c["constitutive_model"] != "finite_conductivity"
                || m["epsilon_r"] != 1.
                || m["mu_r"] != 1.
                || m["loss"]["kind"] != "conductivity"
                || positive(&m["loss"]["sigma_s_m"]).is_err()
            {
                return Err("Finite metal requires a fixed isotropic conductive solid".into());
            }
            if boxes.iter().any(|d| overlap(b, *d))
                || conductors.iter().any(|other| {
                    other["id"] != c["id"]
                        && bounds(&other["bounds_m"], other["kind"] == "sheet")
                            .is_ok_and(|ob| overlap(b, ob))
                })
            {
                return Err("Finite metal overlaps geometry".into());
            }
        }
    }
    match route {
        SceneRoute::PlaneWave => {
            if s["excitation"]["type"] != "plane_wave" {
                return Err("Unsupported scene excitation".into());
            }
            if s.get("excitations").is_some() {
                return Err("Plane-wave excitation cannot be combined with driven lumped ports.".into());
            }
        }
        SceneRoute::WavePort => {
            validate_wave_ports(ports)?;
            if s.get("excitations").is_some() {
                return Err("Wave ports enumerate their own port-mode excitations".into());
            }
        }
        SceneRoute::LumpedPort => {}
    }
    let aperture = if route != SceneRoute::WavePort && !ports.is_empty() {
        let p = &s["ports"][0];
        exact_keys(
            p,
            &[
                "id",
                "type",
                "reference_ohm",
                "positive_conductor_ids",
                "negative_conductor_ids",
                "sheet_bounds_m",
                "integration_line_m",
                "deembed_m",
            ],
            &["representation"],
        )?;
        name(&p["id"])?;
        if p["type"] != "lumped"
            || p["reference_ohm"].as_f64() != Some(50.)
            || p["deembed_m"].as_f64() != Some(0.)
        {
            return Err("One 50 ohm lumped port without deembedding required".into());
        }
        if p.get("representation").is_some()
            && ![
                "uniform_current_profile_v1",
                "uniform_tangential_electric_mode_v1",
                "single_mode_tangential_trace_v1",
            ]
            .contains(&p["representation"].as_str().unwrap_or(""))
        {
            return Err("Unsupported port representation".into());
        }
        let aperture = bounds(&p["sheet_bounds_m"], true)?;
        let endpoints = array(p, "integration_line_m")?;
        if endpoints.len() != 2 {
            return Err("Two integration endpoints required".into());
        }
        let line = [point(&endpoints[0])?, point(&endpoints[1])?];
        if line.iter().any(|p| !inside(*p, aperture))
            || (0..3).filter(|i| line[0][*i] != line[1][*i]).count() != 1
        {
            return Err("Port requires an axis-aligned line inside its aperture".into());
        }
        for (i, k) in ["positive_conductor_ids", "negative_conductor_ids"]
            .iter()
            .enumerate()
        {
            let ids = array(p, k)?;
            let mut unique = BTreeSet::new();
            if ids.is_empty() || ids.len() > 64 {
                return Err("Port terminals required".into());
            }
            for id in ids {
                let id = name(id)?;
                if !unique.insert(id)
                    || !conductors
                        .iter()
                        .any(|c| c["id"] == id && c["role"] == "fixed")
                {
                    return Err("Invalid fixed port terminal".into());
                }
            }
            if !conductors.iter().any(|c| {
                ids.contains(&c["id"])
                    && bounds(&c["bounds_m"], c["kind"] == "sheet").is_ok_and(|b| inside(line[i], b))
            }) {
                return Err("Port endpoint does not contact terminal".into());
            }
        }
        if array(p, "positive_conductor_ids")?
            .iter()
            .any(|id| array(p, "negative_conductor_ids").is_ok_and(|ids| ids.contains(id)))
        {
            return Err("Port terminals overlap".into());
        }
        if conductors.iter().any(|c| {
            c["role"] == "fixed"
                && bounds(&c["bounds_m"], c["kind"] == "sheet").is_ok_and(|b| crosses(line, b))
        }) {
            return Err("Conductor crosses source gap".into());
        }
        if route == SceneRoute::LumpedPort
            && let Some(excitations) = s.get("excitations")
        {
            let ex = excitations
                .as_array()
                .filter(|a| a.len() == 1)
                .ok_or("One excitation required")?;
            let e = &ex[0];
            let k = match e["kind"].as_str() {
                Some("lumped_voltage") => "amplitude_v",
                Some("lumped_current") => "amplitude_a",
                _ => return Err("Unsupported excitation".into()),
            };
            exact_keys(e, &["id", "kind", "port_id", k, "phase_rad"], &[])?;
            name(&e["id"])?;
            if e["port_id"] != p["id"]
                || positive(&e[k])? > 1e6
                || number(&e["phase_rad"])?.abs() > std::f64::consts::PI
            {
                return Err("Invalid excitation".into());
            }
        }
        Some(aperture)
    } else {
        None
    };
    let frequencies = array(s, "frequencies_hz")?;
    if frequencies.is_empty() || frequencies.len() > 1024 {
        return Err("Frequency roster required".into());
    }
    let fs: Vec<f64> = frequencies.iter().map(number).collect::<Result<_>>()?;
    if fs.iter().any(|f| *f <= 0. || *f > 1e13) || fs.windows(2).any(|w| w[1] <= w[0]) {
        return Err("Frequencies must increase".into());
    }
    let targets = array(s, "targets")?;
    let mut target_ids = BTreeSet::new();
    if aperture.is_none() && !targets.is_empty() {
        return Err("Matching targets need a lumped port".into());
    }
    if targets.len() > 32 || (route == SceneRoute::LumpedPort && targets.is_empty()) {
        return Err("Matching targets required".into());
    }
    for t in targets {
        exact_keys(
            t,
            &["id", "start_hz", "stop_hz", "max_s11_db", "weight"],
            &[],
        )?;
        let a = number(&t["start_hz"])?;
        let b = number(&t["stop_hz"])?;
        if !target_ids.insert(name(&t["id"])?)
            || a > b
            || a < fs[0]
            || b > fs[fs.len() - 1]
            || !fs.iter().any(|f| *f >= a && *f <= b)
            || !(-100. ..=0.).contains(&number(&t["max_s11_db"])?)
            || positive(&t["weight"])? > 1e6
        {
            return Err("Invalid target".into());
        }
    }
    exact_keys(&s["mesh"], &["axes_m", "pml_cells"], &[])?;
    exact_keys(&s["mesh"]["axes_m"], &["x", "y", "z"], &[])?;
    let pml = s["mesh"]["pml_cells"]
        .as_u64()
        .filter(|n| (1..=32).contains(n))
        .ok_or("PML count 1–32 required")? as usize;
    let boundary = &s["boundary"];
    let faces = boundary["type"] == "faces";
    exact_keys(
        boundary,
        if faces {
            &["type", "padding_m", "faces"]
        } else {
            &["type", "padding_m"]
        },
        &[],
    )?;
    if boundary["type"] != "open" && !faces || positive(&boundary["padding_m"])? > 100. {
        return Err("Explicit open/faces boundary required".into());
    }
    if faces {
        exact_keys(
            &boundary["faces"],
            &["x_low", "x_high", "y_low", "y_high", "z_low", "z_high"],
            &[],
        )?;
        for axis in ["x", "y", "z"] {
            let lo = &boundary["faces"][format!("{axis}_low")];
            let hi = &boundary["faces"][format!("{axis}_high")];
            if [lo, hi].iter().any(|v| {
                !["pml", "mur", "pec", "pmc", "periodic"].contains(&v.as_str().unwrap_or(""))
            }) || (lo == "periodic") != (hi == "periodic")
            {
                return Err("Unsupported boundary faces".into());
            }
        }
    }
    let all_boxes = boxes
        .iter()
        .copied()
        .chain(
            conductors
                .iter()
                .map(|c| bounds(&c["bounds_m"], c["kind"] == "sheet"))
                .collect::<Result<Vec<_>>>()?,
        )
        .chain(aperture)
        .collect::<Vec<_>>();
    let mut cells = 1u64;
    for (i, axis) in ["x", "y", "z"].iter().enumerate() {
        let nodes = array(&s["mesh"]["axes_m"], axis)?
            .iter()
            .map(number)
            .collect::<Result<Vec<_>>>()?;
        if nodes.len() < 2 * pml + 3
            || nodes.len() > 1025
            || nodes.iter().any(|n| n.abs() > 100.)
            || nodes.windows(2).any(|w| w[1] <= w[0])
        {
            return Err("Invalid increasing mesh nodes".into());
        }
        let lo = if !faces || boundary["faces"][format!("{axis}_low")] == "pml" {
            pml
        } else {
            1
        };
        let hi = if !faces || boundary["faces"][format!("{axis}_high")] == "pml" {
            pml
        } else {
            1
        };
        if all_boxes.iter().any(|b| {
            b[2 * i] < nodes[lo] - 1e-12 || b[2 * i + 1] > nodes[nodes.len() - hi - 1] + 1e-12
        }) {
            return Err("Geometry intersects PML/outside mesh".into());
        }
        cells *= (nodes.len() - 1) as u64;
    }
    if cells > 64_000_000 {
        return Err("Mesh exceeds 64 million cells".into());
    }
    validate_candidate(
        s,
        &json!({"id":"initial","conductor_ids":s["initial_conductor_ids"]}),
    )
}

pub fn validate_candidate(scene: &Value, c: &Value) -> Result<()> {
    exact_keys(c, &["id", "conductor_ids"], &[])?;
    name(&c["id"])?;
    let mut seen = BTreeSet::new();
    let route = scene_route(scene)?;
    let line = if route == SceneRoute::LumpedPort
        || (route == SceneRoute::PlaneWave && scene["ports"].get(0).is_some())
    {
        let endpoints = &scene["ports"][0]["integration_line_m"];
        Some([point(&endpoints[0])?, point(&endpoints[1])?])
    } else {
        None
    };
    for id in array(c, "conductor_ids")? {
        let id = name(id)?;
        if !seen.insert(id) {
            return Err("Duplicate candidate conductor".into());
        }
        let object = array(scene, "conductors")?
            .iter()
            .find(|x| x["id"] == id && x["role"] == "design")
            .ok_or("Candidate references unknown/non-design conductor")?;
        let object_bounds = bounds(&object["bounds_m"], object["kind"] == "sheet")?;
        if line.is_some_and(|line| crosses(line, object_bounds)) {
            return Err("Candidate crosses source gap".into());
        }
    }
    Ok(())
}

pub fn job_active(job: &Value) -> bool {
    matches!(job["status"].as_str(), Some("queued" | "running"))
}
/// Proof of the immutable input checks. Construction always performs both
/// validators. A job may reuse it only for the same scene and candidate.
pub struct ValidatedSceneCandidate {
    scene: Value,
    candidate: Value,
}

fn exact_input(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(a), Value::Number(b)) if a.is_f64() && b.is_f64() =>
            a.as_f64().unwrap().to_bits() == b.as_f64().unwrap().to_bits(),
        (Value::Array(a), Value::Array(b)) =>
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| exact_input(a, b)),
        (Value::Object(a), Value::Object(b)) =>
            a.len() == b.len() && a.iter().all(|(key, a)| b.get(key).is_some_and(|b| exact_input(a, b))),
        _ => a == b,
    }
}

impl ValidatedSceneCandidate {
    pub fn new(scene: &Value, candidate: &Value) -> Result<Self> {
        validate_scene(scene)?;
        validate_candidate(scene, candidate)?;
        Ok(Self { scene: scene.clone(), candidate: candidate.clone() })
    }

    pub fn matches(&self, scene: &Value, candidate: &Value) -> bool {
        exact_input(&self.scene, scene) && exact_input(&self.candidate, candidate)
    }
}

#[cfg(test)]
mod validated_input_tests {
    use super::*;

    #[test]
    fn input_proof_refuses_changed_scene_candidate_and_signed_zero() {
        let scene = starter_scene();
        let candidate = json!({"id":"initial","conductor_ids":scene["initial_conductor_ids"]});
        let proof = ValidatedSceneCandidate::new(&scene, &candidate).unwrap();
        assert!(proof.matches(&scene, &candidate));
        let mut changed = scene.clone();
        changed["revision"] = json!(scene["revision"].as_u64().unwrap() + 1);
        assert!(!proof.matches(&changed, &candidate));
        assert!(!proof.matches(&scene, &json!({"id":"other","conductor_ids":[]})));
        assert!(!exact_input(&json!(-0.0), &json!(0.0)));
        let job = json!({"id":"a".repeat(32),"status":"running","algorithm":"evaluate",
            "scene":scene,"requested_candidate":candidate,"solver":"harp_v1",
            "settings":{},"candidates":[],"best_candidate_id":null});
        assert_eq!(validate_job(&job, None, None), validate_job_with_input(&job, None, None, Some(&proof)));
        let mut invalid = job;
        invalid["scene"]["schema"] = Value::Null;
        assert!(validate_job_with_input(&invalid, None, None, Some(&proof)).is_err());
    }
}

pub fn validate_job(job: &Value, request: Option<&Value>, expected_id: Option<&str>) -> Result<()> {
    validate_job_with_input(job, request, expected_id, None)
}

pub fn validate_job_with_input(
    job: &Value,
    request: Option<&Value>,
    expected_id: Option<&str>,
    proof: Option<&ValidatedSceneCandidate>,
) -> Result<()> {
    let id = job["id"].as_str().ok_or("Job ID absent")?;
    if id.len() != 32
        || !id
            .bytes()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
        || expected_id.is_some_and(|x| x != id)
    {
        return Err("Job owner changed".into());
    }
    if ![
        "queued",
        "running",
        "succeeded",
        "failed",
        "cancelled",
        "interrupted",
    ]
    .contains(&job["status"].as_str().unwrap_or(""))
        || job["algorithm"] != "evaluate"
    {
        return Err("Unsupported job state/algorithm".into());
    }
    let proof = proof.filter(|p| p.matches(&job["scene"], &job["requested_candidate"]));
    if proof.is_none() {
        validate_scene(&job["scene"])?;
        validate_candidate(&job["scene"], &job["requested_candidate"])?;
    }
    if let Some(r) = request {
        if !same_data(&job["scene"], &r["scene"])
            || job["solver"] != r["solver"]
            || job["requested_candidate"] != r["candidate"]
        {
            return Err("Job differs from submitted scene/solver/candidate".into());
        }
        if r["settings"]
            .as_object()
            .is_none_or(|m| m.iter().any(|(k, v)| !same_data(&job["settings"][k], v)))
        {
            return Err("Job settings differ from request".into());
        }
    }
    let route = scene_route(&job["scene"])?;
    let mut ids = BTreeSet::new();
    for entry in array(job, "candidates")? {
        let candidate = &entry["candidate"];
        if !proof.is_some_and(|p| exact_input(&p.candidate, candidate)) {
            validate_candidate(&job["scene"], candidate)?;
        }
        if candidate != &job["requested_candidate"] || !ids.insert(name(&candidate["id"])?) {
            return Err("Candidate owner mismatch".into());
        }
        let r = &entry["result"];
        let scene_matches = if r.get("scene_ref").is_some() {
            r.get("scene").is_none()
                && r["scene_ref"]
                    == json!({"id":job["scene"]["id"],"revision":job["scene"]["revision"]})
        } else {
            same_data(&r["scene"], &job["scene"])
        };
        if !scene_matches
            || r["candidate"] != *candidate
            || r["solver"] != job["solver"]
            || !same_data(&r["frequencies_hz"], &job["scene"]["frequencies_hz"])
            || (route == SceneRoute::LumpedPort && r["reference_ohm"].as_f64() != Some(50.))
        {
            return Err("RF result detached from scene/candidate/frequencies".into());
        }
        if r["evidence"]["execution"] != "completed"
            || r["evidence"]["native_run_id"]
                .as_str()
                .is_none_or(str::is_empty)
            || !r["resources"].is_object()
        {
            return Err("Completed native evidence required".into());
        }
        if r["evidence"]["operation"] == "retained_solution_export_only"
            && (r["evidence"]["fresh_solve_performed"] != false
                || r["evidence"]["original_native_run_id"]
                    .as_str()
                    .is_none_or(str::is_empty)
                || r["evidence"]["original_native_run_id"] == r["evidence"]["native_run_id"])
        {
            return Err("Retained export original owner absent".into());
        }
        match route {
            SceneRoute::LumpedPort => {
                let s11 = array(r, "s11")?;
                let z = array(r, "impedance_ohm")?;
                if s11.len() != array(&job["scene"], "frequencies_hz")?.len() || z.len() != s11.len() {
                    return Err("Incomplete RF arrays".into());
                }
                for (s, z) in s11.iter().zip(z) {
                    let pair = |v: &Value| -> Result<[f64; 2]> {
                        let a = v
                            .as_array()
                            .filter(|a| a.len() == 2)
                            .ok_or("Complex pair required")?;
                        Ok([number(&a[0])?, number(&a[1])?])
                    };
                    let [sr, si] = pair(s)?;
                    let [zr, zi] = pair(z)?;
                    // Normalize before division to avoid overflow with large finite impedance.
                    let scale = zr.abs().max(zi.abs()).max(50.);
                    let a = (zr - 50.) / scale;
                    let b = zi / scale;
                    let c = (zr + 50.) / scale;
                    let den = c * c + b * b;
                    let re = (a * c + b * b) / den;
                    let im = (b * c - a * b) / den;
                    if zr < -0.05
                        || sr.hypot(si) > 1.001
                        || !re.is_finite()
                        || !im.is_finite()
                        || (sr - re).hypot(si - im) > 1e-5 * re.hypot(im).max(1.)
                    {
                        return Err("RF passivity or S11/Z consistency failed".into());
                    }
                }
            }
            SceneRoute::PlaneWave | SceneRoute::WavePort => {
                let (route_name, schema) = match route {
                    SceneRoute::PlaneWave => ("plane_wave", PLANE_WAVE_RESULT_SCHEMA),
                    SceneRoute::WavePort => ("wave_port", WAVE_PORT_RESULT_SCHEMA),
                    SceneRoute::LumpedPort => unreachable!(),
                };
                let native = &r["native_result"];
                if r["route"] != route_name
                    || r["result_schema"] != schema
                    || !native.is_object()
                    || native["schema"] != schema
                    || native["status"] != "completed"
                {
                    return Err("Feature result detached from its scene route".into());
                }
            }
        }
        number(&entry["score"]["value"])?;
    }
    if !job["best_candidate_id"].is_null()
        && !ids.contains(
            job["best_candidate_id"]
                .as_str()
                .ok_or("Invalid best candidate")?,
        )
    {
        return Err("Best candidate is not a result owner".into());
    }
    if job["status"] == "succeeded" && ids.is_empty() {
        return Err("Success without a native result".into());
    }
    Ok(())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Workspace {
    pub schema: String,
    pub scene: Value,
    pub solver: String,
    pub settings: Value,
    pub pane: String,
    pub selected: Option<String>,
    pub job: Option<Value>,
    pub submitted: Option<Value>,
    pub unknown_submission: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pending_evaluation_request_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pending_evaluation_input: Option<Value>,
}
impl Default for Workspace {
    fn default() -> Self {
        Self {
            schema: "metaclaw.rust-studio/1".into(),
            scene: starter_scene(),
            solver: "harp_v1".into(),
            settings: json!({"seconds":600,"host_memory_bytes":34359738368u64,"device_memory_bytes":17179869184u64,"storage_bytes":68719476736u64,"time_steps":500000,"duration_ns":20,"harp_mode":"direct"}),
            pane: "model".into(),
            selected: Some("signal".into()),
            job: None,
            submitted: None,
            unknown_submission: false,
            pending_evaluation_request_id: None,
            pending_evaluation_input: None,
        }
    }
}
impl Workspace {
    pub fn restore(text: &str) -> Result<Self> {
        let s: Self =
            serde_json::from_value(decode(text)?).map_err(|_| "Invalid workspace envelope")?;
        if s.schema != "metaclaw.rust-studio/1"
            || !["model", "results", "coverage"].contains(&s.pane.as_str())
        {
            return Err("Unsupported workspace version/pane".into());
        }
        validate_scene(&s.scene)?;
        s.request()?;
        if s.pending_evaluation_request_id.is_some() != s.pending_evaluation_input.is_some() {
            return Err("Saved evaluation identity and input must be retained together".into());
        }
        if let Some(id) = &s.pending_evaluation_request_id {
            if !evaluation_request_id(id) || s.pending_evaluation_input.is_none() {
                return Err("Saved evaluation request identity/input is invalid".into());
            }
            let input = s.pending_evaluation_input.as_ref().unwrap();
            let bound = Workspace {
                scene: input["scene"].clone(),
                solver: input["solver"].as_str().unwrap_or("").into(),
                settings: input["settings"].clone(),
                ..Default::default()
            };
            if !same_data(input, &bound.request()?) {
                return Err("Saved evaluation input has noncanonical fields".into());
            }
            if s.unknown_submission && !same_data(input, &s.request()?) {
                return Err("Uncertain evaluation input differs from the retained draft".into());
            }
        }
        if let Some(job) = &s.job {
            validate_job(job, s.submitted.as_ref(), None)?;
        }
        Ok(s)
    }
    pub fn active(&self) -> bool {
        self.job.as_ref().is_some_and(job_active)
    }
    pub fn editable(&self) -> Result<()> {
        if self.active() || self.unknown_submission {
            Err("Resolve the active or uncertain request before editing".into())
        } else {
            Ok(())
        }
    }
    pub fn replace_scene(&mut self, scene: Value) -> Result<()> {
        self.editable()?;
        validate_scene(&scene)?;
        let mut candidate = self.clone();
        candidate.scene = scene.clone();
        candidate.request()?;
        self.scene = scene;
        self.selected = None;
        Ok(())
    }
    pub fn edit_object(&mut self, section: &str, id: &str, value: Value) -> Result<()> {
        self.editable()?;
        if !["conductors", "dielectrics", "materials", "ports"].contains(&section) {
            return Err("Unsupported editor section".into());
        }
        let mut scene = self.scene.clone();
        let a = scene[section].as_array_mut().ok_or("Missing collection")?;
        let object = a
            .iter_mut()
            .find(|x| x["id"] == id)
            .ok_or("Object absent")?;
        if value["id"] != id {
            return Err("Object ID is immutable; use scene editor for topology changes".into());
        }
        *object = value;
        scene["revision"] = json!(scene["revision"].as_u64().ok_or("Revision absent")? + 1);
        validate_scene(&scene)?;
        self.scene = scene;
        Ok(())
    }
    pub fn request(&self) -> Result<Value> {
        validate_scene(&self.scene)?;
        if !["harp_v1", "ansys_pyaedt", "witwin_maxwell", "pngf"].contains(&self.solver.as_str())
            || !self.settings.is_object()
        {
            return Err("Unsupported solver/settings".into());
        }
        for key in [
            "seconds",
            "host_memory_bytes",
            "device_memory_bytes",
            "storage_bytes",
            "time_steps",
            "duration_ns",
        ] {
            positive(&self.settings[key])?;
        }
        if let Some(observer) = self.settings.get("field_observer") {
            if self.solver != "harp_v1" || self.settings["harp_mode"] != "direct" {
                return Err("Point fields require the declared HARP Direct request".into());
            }
            crate::antenna_fields::validate_observer(observer, &self.scene)?;
        }
        Ok(
            json!({"scene":self.scene,"solver":self.solver,"candidate":{"id":"initial","conductor_ids":self.scene["initial_conductor_ids"]},"settings":self.settings}),
        )
    }
    pub fn accept_job(
        &mut self,
        job: Value,
        request: &Value,
        expected_id: Option<&str>,
    ) -> Result<()> {
        if self.request()? != *request {
            return Err("Draft changed while request was pending".into());
        }
        validate_job(&job, Some(request), expected_id)?;
        self.job = Some(job);
        self.submitted = Some(request.clone());
        self.unknown_submission = false;
        Ok(())
    }
    /// Explicit saved-result GET admission. This is neither submission nor
    /// recovery of an uncertain request, and never replaces the authored draft.
    pub fn open_saved_result(
        &mut self,
        id: &str,
        job: Value,
        request: &Value,
    ) -> Result<()> {
        self.editable()?;
        if self.scene["id"] == crate::antenna_presets::METAMATERIAL {
            return Err("Metamaterial saved results belong to its discovery history".into());
        }
        if !evaluation_request_id(id) || job["status"] != "succeeded" {
            return Err("An exact lowercase job ID and a completed successful result are required".into());
        }
        let mut updated = self.clone();
        updated.accept_job(job, request, Some(id))?;
        updated.pane = "results".into();
        *self = updated;
        Ok(())
    }
    /// Caller must durably persist this workspace before sending the returned
    /// body. The scientific request remains the same four-field value.
    pub fn begin_keyed_evaluation(&mut self, id: String, readiness: &Value) -> Result<Value> {
        self.editable()?;
        let request = self.request()?;
        if !evaluation_request_id(&id)
            || self.pending_evaluation_request_id.as_ref() == Some(&id)
            || !validate_readiness(readiness, &request)?
            || readiness["supports_client_request_id"] != true
        {
            return Err(
                "Runtime must admit this exact input and saved request recovery before evaluation"
                    .into(),
            );
        }
        let mut body = request.clone();
        body["client_request_id"] = json!(id);
        self.pending_evaluation_request_id = Some(id);
        self.pending_evaluation_input = Some(request.clone());
        if self.job.is_none() {
            self.submitted = Some(request);
        }
        self.unknown_submission = true;
        Ok(body)
    }
    /// Explicit GET-only reconciliation. No response causes a new submission.
    pub fn reconcile_evaluation_request(&mut self, response: &Value) -> Result<String> {
        let id = self
            .pending_evaluation_request_id
            .as_ref()
            .ok_or("This saved request has no recoverable client identity")?;
        if response["schema"] != "metaclaw.antenna-evaluation-request/1"
            || response["client_request_id"] != *id
            || !response["found"].is_boolean()
        {
            return Err("Evaluation request readback has another identity or schema".into());
        }
        if response["found"] == false {
            if !response["request"].is_null()
                || !response["job_id"].is_null()
                || !response["job"].is_null()
                || response["completion_unknown"] == true
            {
                return Err("Contradictory missing evaluation request readback".into());
            }
            self.unknown_submission = false;
            return Ok("Runtime confirms no dispatch for this saved request. A new evaluation remains explicit.".into());
        }
        let request = self
            .pending_evaluation_input
            .as_ref()
            .ok_or("Saved evaluation input missing")?;
        let job_id = response["job_id"]
            .as_str()
            .filter(|id| evaluation_request_id(id))
            .ok_or("Bound evaluation job identity missing")?;
        if !same_data(&response["request"], request) || !response["completion_unknown"].is_boolean()
        {
            return Err("Saved evaluation input differs from runtime binding".into());
        }
        let mut candidate = self.clone();
        if response["job"].is_null() {
            if response["completion_unknown"] != true {
                return Err("Bound evaluation has no verified job or explicit uncertainty".into());
            }
        } else {
            candidate.accept_job(response["job"].clone(), request, Some(job_id))?;
        }
        candidate.unknown_submission = response["completion_unknown"] == true;
        *self = candidate;
        Ok(if self.unknown_submission {
            "Saved request found; completion remains unknown. No new evaluation was submitted."
        } else {
            "Exact saved request and owned job recovered without submitting another evaluation."
        }
        .into())
    }
    pub fn current_job(&self) -> Option<&Value> {
        self.job.as_ref().filter(|job| {
            let settings = self
                .submitted
                .as_ref()
                .map_or(&job["settings"], |r| &r["settings"]);
            same_data(&job["scene"], &self.scene)
                && job["solver"] == self.solver
                && settings.is_object()
                && same_data(settings, &self.settings)
        })
    }
    pub fn persist(&self) -> Result<String> {
        let text = serde_json::to_string(self).map_err(|e| e.to_string())?;
        if text.len() > MAX_DOCUMENT {
            Err(
                "Workspace exceeds browser persistence budget; export retained job separately"
                    .into(),
            )
        } else {
            Ok(text)
        }
    }
}

pub fn evaluation_request_id(id: &str) -> bool {
    id.len() == 32
        && id
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

pub fn validate_readiness(response: &Value, request: &Value) -> Result<bool> {
    if response["solver"] != request["solver"]
        || response["scene_id"] != request["scene"]["id"]
        || response["scene_revision"] != request["scene"]["revision"]
        || !response["ready"].is_boolean()
        || !response["requirements"].is_array()
    {
        return Err("Readiness owner mismatch".into());
    }
    Ok(response["ready"] == true)
}

/// Input geometry only. It deliberately contains no recorded RF or solver output.
pub fn starter_scene() -> Value {
    let nodes: Vec<f64> = (-8..=8).map(|i| f64::from(i) * 0.0005).collect();
    json!({"schema":"metaclaw.antenna-scene/1","id":"rust-studio-two-terminal","revision":0,"name":"Two-terminal antenna model","units":"m",
      "provenance":{"authoring":"metaclaw-studio","scope":"Unsolved authoring seed; no native or scientific qualification"},
      "materials":[{"id":"PLA","epsilon_r":2.57,"mu_r":1.0,"loss":{"kind":"loss_tangent","tan_delta":0.015}}],
      "dielectrics":[{"id":"substrate","material_id":"PLA","bounds_m":[-0.0025,0.0025,-0.0015,0.0015,-0.0005,0.0]}],
      "conductors":[{"id":"signal","kind":"sheet","role":"fixed","bounds_m":[0.00025,0.002, -0.00025,0.00025,0.,0.]},{"id":"return","kind":"sheet","role":"fixed","bounds_m":[-0.002,-0.00025,-0.00025,0.00025,0.,0.]}],
      "initial_conductor_ids":[],"ports":[{"id":"port1","type":"lumped","reference_ohm":50,"positive_conductor_ids":["signal"],"negative_conductor_ids":["return"],"sheet_bounds_m":[-0.00025,0.00025,-0.00025,0.00025,0.,0.],"integration_line_m":[[0.00025,0.,0.],[-0.00025,0.,0.]],"deembed_m":0}],
      "frequencies_hz":[60e9],"targets":[{"id":"match","start_hz":60e9,"stop_hz":60e9,"max_s11_db":-10,"weight":1}],
      "mesh":{"axes_m":{"x":nodes,"y":nodes,"z":nodes},"pml_cells":2},"boundary":{"type":"open","padding_m":0.001}})
}


#[cfg(test)]
mod scene_route_tests {
    use super::*;

    fn plane_wave_excitation() -> Value {
        json!({"type":"plane_wave","theta_deg":35.,"phi_deg":41.,
            "polarization":{"type":"linear","angle_deg":20.},"electric_peak_v_m":1.,
            "bounds_m":[[0.04,0.12],[0.04,0.12],[0.04,0.12]],
            "pulse":{"center_frequency_hz":1e9,"bandwidth_hz":0.8e9}})
    }

    fn plane_wave_scene() -> Value {
        let mut scene = starter_scene();
        scene["ports"] = json!([]);
        scene["targets"] = json!([]);
        scene["excitation"] = plane_wave_excitation();
        scene
    }

    fn guide_ports() -> [Value; 2] {
        let dx = 0.02286 / 16.;
        let port = |id, k, direction| {
            json!({"id":id,"type":"wave","normal_axis":"z","direction":direction,
                "sheet_bounds_m":[0.,16.*dx,0.,8.*dx,k as f64*dx,k as f64*dx],
                "modes":[{"family":"te","m":1,"n":0}],"deembed_m":22.*dx})
        };
        [port("P1", 26, 1), port("P2", 74, -1)]
    }

    #[test]
    fn dispersive_loss_fields_are_admitted() {
        let mut scene = starter_scene();
        for loss in [
            json!({"kind":"loss_tangent","tan_delta":0.015,"model":"djordjevic_sarkar",
                "at_hz":60e9,"f_low_hz":1e9,"f_high_hz":1e12}),
            json!({"kind":"loss_tangent","tan_delta":0.015,"model":"per_frequency"}),
            json!({"kind":"djordjevic_sarkar","eps_r":2.57,"tan_delta":0.015,
                "at_hz":60e9,"f_low_hz":1e9,"f_high_hz":1e12}),
            json!({"kind":"debye","epsilon_inf":2.,"poles":[
                {"delta_epsilon":0.4,"tau_seconds":1e-12},
                {"delta_epsilon":0.17,"tau_seconds":2e-12}]}),
        ] {
            scene["materials"][0]["loss"] = loss;
            validate_scene(&scene).unwrap();
        }
    }

    #[test]
    fn malformed_dispersive_loss_is_refused() {
        let mut scene = starter_scene();
        let pole = json!({"delta_epsilon":0.57,"tau_seconds":1e-12});
        for loss in [
            json!({"kind":"loss_tangent","tan_delta":0.015,"model":"unknown"}),
            json!({"kind":"loss_tangent","tan_delta":0.015,"at_hz":-1.}),
            json!({"kind":"debye","poles":[{"delta_epsilon":0.57,"tau_seconds":1e-12,"extra":0}]}),
            json!({"kind":"debye","poles":vec![pole.clone();33]}),
        ] {
            scene["materials"][0]["loss"] = loss;
            assert!(validate_scene(&scene).is_err());
        }
        scene["materials"][0] = json!({"id":"PLA","epsilon_r_diagonal":[2.57,2.57,2.57],
            "mu_r":1.,"loss":{"kind":"debye","poles":[pole]}});
        assert!(validate_scene(&scene).is_err());
    }

    #[test]
    fn plane_wave_scene_without_port_is_admitted() {
        let scene = plane_wave_scene();
        validate_scene(&scene).unwrap();
        let initial = json!({"id":"initial","conductor_ids":scene["initial_conductor_ids"]});
        validate_candidate(&scene, &initial).unwrap();
    }

    #[test]
    fn plane_wave_scene_with_receive_port_is_admitted() {
        let mut scene = starter_scene();
        scene["excitation"] = plane_wave_excitation();
        validate_scene(&scene).unwrap();
    }

    #[test]
    fn plane_wave_refuses_driven_excitations_and_wave_ports() {
        let mut scene = plane_wave_scene();
        scene["excitations"] = json!([]);
        assert_eq!(
            validate_scene(&scene).unwrap_err(),
            "Plane-wave excitation cannot be combined with driven lumped ports."
        );
        scene.as_object_mut().unwrap().remove("excitations");
        scene["ports"] = json!(guide_ports());
        assert_eq!(
            validate_scene(&scene).unwrap_err(),
            "Plane-wave excitation cannot be combined with wave ports."
        );
    }

    #[test]
    fn wave_port_scene_is_admitted() {
        let mut scene = starter_scene();
        scene["ports"] = json!(guide_ports());
        scene["targets"] = json!([]);
        assert_eq!(scene_route(&scene).unwrap(), SceneRoute::WavePort);
        validate_scene(&scene).unwrap();
    }

    #[test]
    fn mixed_wave_and_lumped_ports_are_refused() {
        let mut scene = starter_scene();
        let [wave, _] = guide_ports();
        scene["ports"].as_array_mut().unwrap().push(wave);
        assert_eq!(
            validate_scene(&scene).unwrap_err(),
            "Wave and lumped ports cannot share one scene."
        );
    }

    #[test]
    fn feature_jobs_require_route_results_not_s11() {
        let scene = plane_wave_scene();
        let candidate = json!({"id":"initial","conductor_ids":scene["initial_conductor_ids"]});
        let id = "a".repeat(32);
        let mut job = json!({"id":id,"status":"succeeded","algorithm":"evaluate",
            "scene":scene,"requested_candidate":candidate,"solver":"harp_v1","settings":{},
            "best_candidate_id":"initial","candidates":[{"candidate":candidate,"score":{"value":0},
                "result":{"scene_ref":{"id":scene["id"],"revision":scene["revision"]},
                    "candidate":candidate,"solver":"harp_v1","frequencies_hz":scene["frequencies_hz"],
                    "route":"plane_wave","result_schema":PLANE_WAVE_RESULT_SCHEMA,
                    "native_result":{"schema":PLANE_WAVE_RESULT_SCHEMA,"status":"completed"},
                    "resources":{},"evidence":{"execution":"completed","native_run_id":id}}}]});
        validate_job(&job, None, None).unwrap();
        job["candidates"][0]["result"]["route"] = json!("wave_port");
        assert_eq!(
            validate_job(&job, None, None).unwrap_err(),
            "Feature result detached from its scene route"
        );
        job["scene"] = starter_scene();
        job["candidates"][0]["result"]["reference_ohm"] = json!(50);
        assert_eq!(validate_job(&job, None, None).unwrap_err(), "s11: array required");
    }
}
