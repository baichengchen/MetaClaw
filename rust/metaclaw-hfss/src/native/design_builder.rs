//! Production no-launch unit-cell builder, ported from simir/design_builders.py.
//! Its PEC-backed periodic material cell is a distinct application from the
//! frozen finite-copper patch. Geometry generation is never a native solution.
use super::design_yaml;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub request: Value,
    pub created_at: String,
}
fn number(v: &Value, key: &str, low: f64, high: f64) -> Result<f64, String> {
    v[key]
        .as_f64()
        .filter(|x| x.is_finite() && *x >= low && *x <= high)
        .ok_or_else(|| format!("{key} must be a finite number in [{low}, {high}]"))
}
fn frame(id: &str, parent: Value, center: [f64; 3]) -> Value {
    json!({"id":id,"parent":parent,"transform":{"translation":center,"rotation":{"kind":"euler_xyz","value":[0.0,0.0,0.0]},"scale":[1.0,1.0,1.0]}})
}
fn material_id(name: &str) -> String {
    let mut out = String::new();
    for c in name.trim().to_lowercase().chars() {
        if c.is_ascii_lowercase() || c.is_ascii_digit() {
            out.push(c);
        } else if !out.ends_with('_') {
            out.push('_');
        }
    }
    let out = out.trim_matches('_');
    let out = if out.is_empty() { "item" } else { out };
    if out.starts_with("mat_") {
        out.to_string()
    } else {
        format!("mat_{out}")
    }
}
fn timestamp(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.len() < 20
        || bytes.len() > 64
        || !s.is_ascii()
        || bytes[4] != b'-'
        || bytes[7] != b'-'
        || bytes[10] != b'T'
        || bytes[13] != b':'
        || bytes[16] != b':'
    {
        return false;
    }
    let n = |a: usize, b: usize| s.get(a..b).and_then(|v| v.parse::<u32>().ok());
    let (Some(year), Some(month), Some(day), Some(hour), Some(minute), Some(second)) =
        (n(0, 4), n(5, 7), n(8, 10), n(11, 13), n(14, 16), n(17, 19))
    else {
        return false;
    };
    if year == 0 || !(1..=12).contains(&month) || hour > 23 || minute > 59 || second > 59 {
        return false;
    }
    let max = match month {
        4 | 6 | 9 | 11 => 30,
        2 => {
            if year % 4 == 0 && (year % 100 != 0 || year % 400 == 0) {
                29
            } else {
                28
            }
        }
        _ => 31,
    };
    if day == 0 || day > max {
        return false;
    }
    let mut rest = &s[19..];
    if rest.starts_with('.') {
        let count = rest[1..].bytes().take_while(u8::is_ascii_digit).count();
        if count == 0 {
            return false;
        }
        rest = &rest[1 + count..];
    }
    if rest == "Z" {
        return true;
    }
    rest.len() == 6
        && rest.starts_with(['+', '-'])
        && rest.as_bytes()[3] == b':'
        && rest[1..3].parse::<u32>().is_ok_and(|v| v <= 23)
        && rest[4..6].parse::<u32>().is_ok_and(|v| v <= 59)
}
pub fn build(input: &Request) -> Result<Value, String> {
    let request = &input.request;
    let keys = [
        "frequency_ghz",
        "edge_lambda",
        "void_lambda",
        "pitch_lambda",
        "material_name",
        "eps_r",
        "loss_tangent",
    ];
    let obj = request
        .as_object()
        .ok_or("Unit-cell request must be a mapping")?;
    if keys.iter().any(|k| !obj.contains_key(*k))
        || obj
            .keys()
            .any(|k| !keys.contains(&k.as_str()) && k != "sweep_points")
    {
        return Err("Unit-cell request has missing or unknown fields".into());
    }
    // ISO input comes from the host clock. Reject a missing timezone rather than
    // treating an arbitrary local timestamp as UTC.
    let t = &input.created_at;
    if !timestamp(t) {
        return Err("created_at needs an explicit ISO timestamp and timezone".into());
    }
    let f = number(request, "frequency_ghz", 1., 100.)?;
    let edge = number(request, "edge_lambda", 0.05, 0.9)?;
    let void = number(request, "void_lambda", 0.001, 0.89)?;
    let pitch = number(request, "pitch_lambda", 0.05, 2.)?;
    if void >= edge || pitch < edge {
        return Err("Require 0 < void_lambda < edge_lambda <= pitch_lambda".into());
    }
    let er = number(request, "eps_r", 1., 100.)?;
    let loss = number(request, "loss_tangent", 0., 1.)?;
    let name = request["material_name"]
        .as_str()
        .ok_or("material_name must be text")?;
    if name.trim().is_empty() || name.chars().count() > 64 || name.chars().any(|c| c < ' ') {
        return Err("material_name must be 1–64 printable characters".into());
    }
    let points = match request.get("sweep_points") {
        None => 21,
        Some(v) => v
            .as_u64()
            .filter(|n| (3..=101).contains(n) && n % 2 == 1)
            .ok_or("sweep_points must be an odd integer from 3 to 101")?,
    };
    let mut cfg = request.clone();
    cfg["sweep_points"] = json!(points);
    let lam = 299792458.0 / (f * 1e9) * 1000.;
    let a = edge * lam;
    let v = void * lam;
    let p = pitch * lam;
    let wall = (a - v) / 2.;
    let slabs = [
        ([0., 0., wall / 2.], [a, a, wall]),
        ([0., 0., a - wall / 2.], [a, a, wall]),
        ([-(a + v) / 4., 0., a / 2.], [wall, a, v]),
        ([(a + v) / 4., 0., a / 2.], [wall, a, v]),
        ([0., -(a + v) / 4., a / 2.], [v, wall, v]),
        ([0., (a + v) / 4., a / 2.], [v, wall, v]),
    ];
    let mid = material_id(name.trim());
    let property = |value: f64| json!({"kind":"constant","value":value,"source_ref":"source_user"});
    let mut sigma = property(0.);
    sigma["unit"] = json!("S/m");
    let material = json!({"id":mid,"name":name.trim(),"aliases":[name.trim()],"domains":{"em":{"relative_permittivity":property(er),"relative_permeability":property(1.),"loss_tangent":property(loss),"conductivity":sigma}},"composition":[],"provenance":[{"id":"source_user","kind":"user","label":"Explicit design material constants; not measured or vendor certified"}],"backend_names":{}});
    let mut frames = vec![frame("world", Value::Null, [0.; 3])];
    let mut nodes = vec![];
    let mut refinements = vec![];
    let mut ops = vec![];
    for (i, (center, size)) in slabs.into_iter().enumerate() {
        let id = format!("dielectric_wall_{i}");
        let fid = format!("frame_{id}");
        frames.push(frame(&fid, json!("world"), center));
        nodes.push(json!({"id":id,"kind":"object","label":id,"semantic_tags":[],"frame":fid,"geometry":{"kind":"box","parameters":{"size":size}},"material_slots":[{"slot":"body","material_id":mid}]}));
        refinements.push(json!({"id":format!("mesh_wall_{i}"),"target":id,"max_cell_size":{"value":size.into_iter().fold(f64::INFINITY,f64::min)/2.,"unit":"mm"}}));
        // The original preview intentionally preserves integer zero coordinates.
        let center_json: Vec<Value> = center
            .into_iter()
            .map(|n| if n == 0. { json!(0) } else { json!(n) })
            .collect();
        ops.push(json!({"op":"box","name":format!("wall_{i}"),"center":center_json,"size":size,"material":name,"eps_r":er}));
    }
    frames.push(frame("frame_ground", json!("world"), [0.; 3]));
    nodes.push(json!({"id":"ground","kind":"object","label":"ground","semantic_tags":[],"frame":"frame_ground","geometry":{"kind":"plane","parameters":{"size":[p,p],"orientation":"XY"}},"material_slots":[]}));
    ops.push(json!({"op":"ground_plane","z":0,"size":[p,p],"material":"PEC","thickness":0}));
    let rid = design_yaml::identity(&cfg)?;
    let policy =
        include_bytes!("../../../../python/simulation/adapters/assets/resource-policy-v1.yaml");
    let doc = json!({"schema":{"name":"metaclaw.simir","version":"0.1"},"metadata":{"id":format!("design_{}",&rid[..24]),"created_at":t,"intent":{"task_type":"custom","summary":"Ground-backed periodic hollow dielectric cube; explicit material assumptions; normal-incidence two-mode Floquet S11","audience":"unknown","metrics":[]},"source_refs":[{"id":"source_user","kind":"user","label":format!("Explicit design request {rid}")}],"canonical_design":{"kind":"hollow_cube_unit_cell","request":cfg,"request_sha256":rid,"request_encoding":design_yaml::ENCODING}},"units":{"length":"mm","frequency":"GHz","angle":"deg","time":"ns","temperature":"K"},"frames":frames,"materials":[material],"nodes":nodes,"relations":[],"sensors":[],"boundaries":[{"id":"pec_ground","kind":"pec","target":"ground","properties":{"assignment":"object"}},{"id":"periodic_xy","kind":"periodic","target":"domain","properties":{"axes":["x","y"],"phase_delay":"UseScanAngle","phase_delay_param1":"0deg","phase_delay_param2":"0deg"}}],"excitations":[{"id":"P1","kind":"floquet_port","frame":"world","frequency":{"value":f,"unit":"GHz"},"polarization":"TE","waveform":{"location":"top","modes":2,"renormalize":false,"port_offset":{"value":lam/4.,"unit":"mm"},"deembed_distance":{"value":lam/4.,"unit":"mm"}}}],"studies":[{"id":"study_design","kind":"fem_frequency_domain","target_nodes":nodes.iter().map(|n| n["id"].clone()).collect::<Vec<_>>(),"frequency":{"value":f,"unit":"GHz"},"mesh":{"resolution":"adaptive","local_refinements":refinements},"solver_hints":{"hfss_solution_type":"modal","evidence_policy":{"max_delta_s":0.02,"minimum_passes":2,"minimum_converged_passes":2,"maximum_passes":12,"percent_refinement":30,"basis_order":1,"current_adapter_applies_setup_policy":true},"resource_policy":{"policy_id":"hfss-acquisition-resource-ramp-v1","policy_uri":"python/simulation/adapters/assets/resource-policy-v1.yaml","policy_sha256":crate::session::sha256_hex(policy),"policy_byte_count":policy.len(),"requested_tasks":1,"requested_cores":4,"requested_gpus":0,"require_vendor_actual_equals_requested":true,"require_configuration_restoration":true}},"sweeps":[{"name":"DesignSweep","start":{"value":0.9*f,"unit":"GHz"},"stop":{"value":1.1*f,"unit":"GHz"},"points":points,"sweep_type":"Discrete"}],"outputs":[{"kind":"s_parameters","target":"full_network","format":"touchstone","properties":{"sweep":"DesignSweep"}},{"kind":"s_parameters","target":"S11","format":"csv","properties":{"report_name":"Design_S11","expression":"dB(S(1,1))","setup_sweep":"DesignSweep"}}]}],"adapter_policy":{"preferred_targets":["hfss"],"accuracy_mode":"engineering","require_loss_report":true,"allow_surrogates":false}});
    let did = design_yaml::identity(&doc)?;
    Ok(
        json!({"request":cfg,"simir":doc,"geometry_ir":ops,"request_sha256":rid,"simir_sha256":did,"dimensions":{"units":"mm","wavelength_mm":lam,"edge_mm":a,"void_mm":v,"wall_mm":wall,"pitch_mm":p,"port_offset_mm":lam/4.},"sampling":{"kind":"Discrete","points":points,"start_ghz":0.9*f,"stop_ghz":1.1*f},"assumptions":["Declared constant dielectric properties; PLA is a label, not measured material provenance.","Ideal zero-thickness PEC backing at z=0; vacuum background and centered void.","Infinite periodic XY array; normal incidence. S11 is a Floquet modal response, not an isolated antenna measurement."],"solver_execution_verified":false}),
    )
}

#[cfg(test)]
mod tests {
    #[test]
    fn generated_hollow_cell_is_admitted_by_actual_canonical_native_plan() {
        let built=super::build(&super::Request { request:serde_json::json!({"frequency_ghz":60,"edge_lambda":0.5,"void_lambda":0.3,"pitch_lambda":0.6,"material_name":"custom PLA","eps_r":2.57,"loss_tangent":0.015}),created_at:"2026-10-14T00:00:00Z".into() }).unwrap();
        let p = crate::native::scene::Preparation {
            schema: crate::native::scene::SCHEMA.into(),
            run_root: std::env::temp_dir().join("uc-plan-source-only"),
            project_name: "Cell".into(),
            design_name: "Design1".into(),
            simir: built["simir"].clone(),
        };
        let plan = p.plan().unwrap();
        assert_eq!(plan.canonical.unwrap().kind, "hollow_cube_unit_cell");
        assert_eq!(plan.setup.sweeps[0].points, 21);
        assert_eq!(plan.solids.len(), 6);
        assert!(plan.unit_cell.is_some());
    }
    #[test]
    fn explicit_clock_rejects_malformed_or_naive_calendar_values() {
        for v in [
            "2026-10-14T00:00:00.001Z",
            "2024-02-29T12:59:59+00:00",
            "2026-10-13T17:00:00-07:00",
        ] {
            assert!(super::timestamp(v), "{v}");
        }
        for v in [
            "badT0Z",
            "2026-02-29T00:00:00Z",
            "2026-10-14T00:00:00",
            "2026-13-01T00:00:00Z",
            "2026-10-14T25:00:00Z",
            "2026-10-14T00:00:00+99:00",
            "2026-10-14T00:00:00.Z",
        ] {
            assert!(!super::timestamp(v), "{v}");
        }
    }
}
