//! Original fixed-geometry, fresh-frequency, port-only sweep protocol.
use super::{Result, contract, hex, id, json, store};
use metaclaw_rfdesign::flexible_wire::{C, sweep::policy};
use serde_json::Value;
use std::path::Path;
#[cfg(test)]
mod tests;
pub const MAX_BYTES: u64 = 2 << 20;
pub const SCHEMA: &str = "metaclaw.flexible-frequency-sweep/1";
pub const POINT: &str = "metaclaw.flexible-frequency-point/1";
pub const SCOPE: &str = "PORT_ONLY_BROADBAND_QUALIFICATION_PENDING";
fn number(v: &Value) -> Result<f64> {
    v.as_f64()
        .filter(|v| v.is_finite())
        .ok_or("Sweep number is not finite".into())
}
fn pair(v: &Value) -> Result<C> {
    let a = v
        .as_array()
        .filter(|a| a.len() == 2)
        .ok_or("Sweep complex pair missing")?;
    let z = C(number(&a[0])?, number(&a[1])?);
    if !z.abs().is_finite() {
        return Err("Sweep complex norm overflows".into());
    }
    Ok(z)
}
fn close(a: C, b: C) -> bool {
    (a - b).abs() <= 1e-12 + 1e-10 * b.abs()
}
fn require(ok: bool, message: &str) -> Result<()> {
    if ok { Ok(()) } else { Err(message.into()) }
}
pub fn physical(j: &Value) -> Value {
    json!({"project":j["project"],"state_index":j["state_index"],"frequencies_hz":j["frequencies_hz"]})
}
pub fn validate_request(v: &Value) -> Result<()> {
    require(
        v.as_object().is_some_and(|o| {
            o.len() == 3
                && ["project", "state_index", "frequencies_hz"]
                    .iter()
                    .all(|k| o.contains_key(*k))
        }),
        "Sweep requires only project, state index and frequencies",
    )?;
    require(
        contract::validate_project(&v["project"])? == contract::Model::Wire,
        "Printed frequency port path is not yet admitted",
    )?;
    let n = v["state_index"]
        .as_u64()
        .filter(|n| *n <= 30)
        .ok_or("Sweep bend index must be0..30")?;
    contract::curvature(n as usize)?;
    let f = v["frequencies_hz"]
        .as_array()
        .filter(|f| (2..=41).contains(&f.len()))
        .ok_or("Sweep requires2..41 points")?;
    let f = f.iter().map(number).collect::<Result<Vec<_>>>()?;
    require(
        f.iter().all(|v| (1e9..=4e9).contains(v)) && f.windows(2).all(|w| w[0] < w[1]),
        "Sweep frequencies must increase strictly within1..4GHz",
    )
}
pub fn request(body: &Value) -> Result<(String, Value)> {
    require(
        body.as_object().is_some_and(|o| {
            o.len() == 4
                && [
                    "client_request_id",
                    "project",
                    "state_index",
                    "frequencies_hz",
                ]
                .iter()
                .all(|k| o.contains_key(*k))
        }),
        "Sweep submit requires exact client request ID, project, state index and frequencies",
    )?;
    let key = body["client_request_id"]
        .as_str()
        .filter(|s| hex(s, 32))
        .ok_or("Invalid sweep client request ID")?;
    let mut v = physical(body);
    validate_request(&v)?;
    v["operation"] = json!("sweep");
    Ok((key.into(), v))
}
pub fn initialize(j: &mut Value, request: &Value) -> Result<()> {
    validate_request(&physical(request))?;
    let q = contract::curvature(request["state_index"].as_u64().unwrap() as usize)?;
    let object = j.as_object_mut().ok_or("Sweep job object absent")?;
    for key in [
        "completed_states",
        "current_state",
        "playback",
        "field_scale_v_per_m",
        "field_scale_a_per_m",
    ] {
        object.remove(key);
    }
    for (k,v) in json!({"schema":SCHEMA,"state_index":request["state_index"],"curvature_m_inv":q,"frequencies_hz":request["frequencies_hz"],"samples":[],"point_source_run_ids":[],"current_point_index":null,"current_frequency_hz":null,"scope":SCOPE,"summary":summary(&[],request["frequencies_hz"].as_array().unwrap().len())}).as_object().unwrap(){object.insert(k.clone(),v.clone());}
    Ok(())
}
pub fn summary(samples: &[Value], total: usize) -> Value {
    let best=samples.iter().min_by(|a,b|pair(&a["s11"]).unwrap().abs().total_cmp(&pair(&b["s11"]).unwrap().abs())).map(|s|json!({"point_index":s["point_index"],"frequency_hz":s["frequency_hz"],"s11_db":s["s11_db"],"abs_s11":pair(&s["s11"]).unwrap().abs(),"at_sweep_boundary":s["point_index"]==0||s["point_index"]==total-1}));
    let mut zeros = Vec::new();
    for s in samples {
        if s["z_in_ohm"][1].as_f64() == Some(0.) {
            zeros.push(json!({"kind":"sample_zero","frequency_hz":s["frequency_hz"],"lower_frequency_hz":s["frequency_hz"],"upper_frequency_hz":s["frequency_hz"],"lower_point_index":s["point_index"],"upper_point_index":s["point_index"]}));
        }
    }
    for w in samples.windows(2) {
        let a = w[0]["z_in_ohm"][1].as_f64().unwrap();
        let b = w[1]["z_in_ohm"][1].as_f64().unwrap();
        if (a < 0. && b > 0.) || (a > 0. && b < 0.) {
            let scale = a.abs().max(b.abs());
            let t = (a.abs() / scale) / (a.abs() / scale + b.abs() / scale);
            let f = w[0]["frequency_hz"].as_f64().unwrap();
            let end = w[1]["frequency_hz"].as_f64().unwrap();
            zeros.push(json!({"kind":"linear_interpolation","frequency_hz":f+t*(end-f),"lower_frequency_hz":f,"upper_frequency_hz":end,"lower_point_index":w[0]["point_index"],"upper_point_index":w[1]["point_index"]}));
        }
    }
    zeros.sort_by(|a, b| {
        a["frequency_hz"]
            .as_f64()
            .unwrap()
            .total_cmp(&b["frequency_hz"].as_f64().unwrap())
    });
    json!({"best_sampled_match":best,"reactance_zero_crossings":zeros,"sample_count":samples.len(),"complete":samples.len()==total})
}
pub fn validate_sample(s: &Value, r: &Value, index: usize) -> Result<()> {
    let keys = [
        "sample_id",
        "model",
        "state_index",
        "curvature_m_inv",
        "point_index",
        "frequency_hz",
        "z_in_ohm",
        "s11",
        "voltage_v",
        "current_a",
        "s11_db",
        "accepted_power_w",
        "true_relative_residual",
        "solve_elapsed_s",
        "solver_policy",
        "status",
        "converged",
        "diagnostics",
    ];
    require(
        s.as_object()
            .is_some_and(|o| o.len() == keys.len() && keys.iter().all(|k| o.contains_key(*k))),
        "Sweep sample fields differ",
    )?;
    require(
        s["sample_id"].as_str().is_some_and(|s| hex(s, 32))
            && s["model"] == "wire"
            && s["state_index"] == r["state_index"]
            && s["point_index"] == index
            && s["frequency_hz"] == r["frequencies_hz"][index]
            && number(&s["curvature_m_inv"])?
                == contract::curvature(r["state_index"].as_u64().unwrap() as usize)?,
        "Sweep point identity differs",
    )?;
    require(
        s["status"] == "computed_unqualified"
            && s["converged"] == true
            && s["solver_policy"] == policy(),
        "Sweep policy, convergence or qualification differs",
    )?;
    let d = &s["diagnostics"];
    require(
        d.is_object()
            && d["frequency_hz"] == s["frequency_hz"]
            && d["curvature_m_inv"] == s["curvature_m_inv"]
            && d["postprocessing"] == "port_only"
            && d["fields_computed"] == false
            && d["radiation_computed"] == false
            && serde_json::to_vec(d).map_err(|e| e.to_string())?.len() <= 16 << 10,
        "Unbound or oversized sweep diagnostics",
    )?;
    let v = pair(&s["voltage_v"])?;
    let i = pair(&s["current_a"])?;
    let z = pair(&s["z_in_ohm"])?;
    let refl = pair(&s["s11"])?;
    let p = number(&s["accepted_power_w"])?;
    let residual = number(&s["true_relative_residual"])?;
    require(
        v.abs() <= 20. * (1. + 1e-9)
            && i.abs() <= 0.4 * (1. + 1e-9)
            && i.abs() >= 1e-20
            && (v + i * 50.).abs() >= 1e-15
            && p > 0.
            && (0.0..=1e-8).contains(&residual)
            && number(&s["solve_elapsed_s"])? > 0.,
        "Sweep unresolved/passive port, residual or timing gate failed",
    )?;
    require(
        close(z, v / i)
            && ((v + i * 50.) / 20. - C(1., 0.)).abs() <= 1e-10
            && close(refl, (v - i * 50.) / (v + i * 50.))
            && refl.abs() <= 1. + 1e-10
            && close(C(p, 0.), C(0.5 * (v * i.conj()).0, 0.)),
        "Sweep port algebra/normalization failed",
    )?;
    if refl.abs() == 0. {
        require(
            s["s11_db"].is_null(),
            "Exact zero reflection must have null dB",
        )?;
    } else {
        let db = 20. * refl.abs().log10();
        require(
            (number(&s["s11_db"])? - db).abs() <= 1e-10_f64.max(1e-10 * db.abs()),
            "Sweep complex S11/dB differs",
        )?;
    }
    Ok(())
}
pub fn validate_job(j: &Value) -> Result<()> {
    let r = physical(j);
    validate_request(&r)?;
    require(
        j["schema"] == SCHEMA
            && j["operation"] == "sweep"
            && j["scope"] == SCOPE
            && j["qualified"] == false
            && j["run_id"].as_str().is_some_and(|s| hex(s, 12))
            && ["queued", "running", "success", "error", "cancelled"]
                .contains(&j["status"].as_str().unwrap_or("")),
        "Sweep job identity/status differs",
    )?;
    require(
        j["curvature_m_inv"].as_f64()
            == Some(contract::curvature(
                j["state_index"].as_u64().unwrap() as usize
            )?)
            && j["worker_active"].is_boolean(),
        "Sweep bend/activity missing",
    )?;
    let samples = j["samples"].as_array().ok_or("Sweep samples absent")?;
    let total = r["frequencies_hz"].as_array().unwrap().len();
    require(samples.len() <= total, "Sweep prefix too long")?;
    let mut ids = std::collections::BTreeSet::new();
    for (index, s) in samples.iter().enumerate() {
        validate_sample(s, &r, index)?;
        require(
            ids.insert(s["sample_id"].as_str().unwrap()),
            "Duplicate sample identity",
        )?;
    }
    require(
        j["point_source_run_ids"].as_array().is_some_and(|a| {
            a.len() == samples.len() && a.iter().all(|v| v.as_str().is_some_and(|s| hex(s, 12)))
        }),
        "Sweep original point owner missing",
    )?;
    require(
        [
            "queued",
            "reattaching",
            "solving",
            "complete",
            "cancelled",
            "error",
        ]
        .contains(&j["phase"].as_str().unwrap_or(""))
            && j["solver_progress"].is_null(),
        "Sweep phase/progress unsupported",
    )?;
    require(
        j["phase"] != "complete" || samples.len() == total,
        "Completed sweep lacks points",
    )?;
    let ix = &j["current_point_index"];
    require(
        if ix.is_null() {
            j["current_frequency_hz"].is_null()
        } else {
            ix.as_u64().is_some_and(|i| {
                (i as usize) < total && j["current_frequency_hz"] == r["frequencies_hz"][i as usize]
            })
        },
        "Sweep active point differs",
    )?;
    require(
        j["summary"] == summary(samples, total),
        "Stored sweep summary differs from actual samples",
    )
}
pub fn point(j: &Value, s: &Value, source: &str) -> Value {
    json!({"schema":POINT,"run_id":j["run_id"],"request":physical(j),"numerical_source_run_id":source,"sample":s})
}
pub fn validate_point(v: &Value, j: &Value, index: usize) -> Result<()> {
    require(
        v.as_object().is_some_and(|o| {
            o.len() == 5
                && [
                    "schema",
                    "run_id",
                    "request",
                    "numerical_source_run_id",
                    "sample",
                ]
                .iter()
                .all(|k| o.contains_key(*k))
        }) && v["schema"] == POINT
            && v["run_id"] == j["run_id"]
            && v["request"] == physical(j)
            && v["numerical_source_run_id"]
                .as_str()
                .is_some_and(|s| hex(s, 12)),
        "Sweep durable point envelope differs",
    )?;
    validate_sample(&v["sample"], &physical(j), index)
}
/// Recover every admitted point written before a status update, preserving a
/// contiguous prefix and refusing unexpected/gapped artifacts.
pub fn durable_points(dir: &Path, j: &Value) -> Result<Vec<Value>> {
    let total = j["frequencies_hz"]
        .as_array()
        .ok_or("Frequencies absent")?
        .len();
    let expected = (0..total)
        .map(|i| format!("point-{i:02}.json"))
        .collect::<std::collections::BTreeSet<_>>();
    for entry in std::fs::read_dir(dir).map_err(|e| e.to_string())? {
        let entry = entry.map_err(|e| e.to_string())?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with("point-") {
            require(
                expected.contains(&name),
                "Unexpected durable sweep point file",
            )?;
            store::safe(&entry.path())?;
        }
    }
    let published = j["samples"].as_array().ok_or("Published samples absent")?;
    let mut points = Vec::new();
    let mut gap = false;
    for index in 0..total {
        let p = dir.join(format!("point-{index:02}.json"));
        if !p.exists() {
            gap = true;
            continue;
        }
        require(!gap, "Saved sweep points are not a contiguous prefix")?;
        let p = store::json(&p, store::SMALL)?;
        validate_point(&p, j, index)?;
        if index < published.len() {
            require(
                p["sample"] == published[index]
                    && p["numerical_source_run_id"] == j["point_source_run_ids"][index],
                "Published sample differs from durable point",
            )?;
        }
        points.push(p);
    }
    require(
        points.len() >= published.len(),
        "Published sweep point is missing",
    )?;
    Ok(points)
}
pub fn absorb(j: &mut Value, p: &Value, index: usize) -> Result<()> {
    validate_point(p, j, index)?;
    require(
        j["samples"].as_array().map(Vec::len) == Some(index),
        "Sweep durable points are not a contiguous prefix",
    )?;
    j["samples"]
        .as_array_mut()
        .unwrap()
        .push(p["sample"].clone());
    j["point_source_run_ids"]
        .as_array_mut()
        .ok_or("Point sources absent")?
        .push(p["numerical_source_run_id"].clone());
    j["summary"] = summary(
        j["samples"].as_array().unwrap(),
        j["frequencies_hz"].as_array().unwrap().len(),
    );
    Ok(())
}
pub fn apply_progress(j: &mut Value, p: &Value, dir: &Path) -> Result<()> {
    require(
        p["run_id"] == j["run_id"] && physical(p) == physical(j),
        "Sweep progress owner/input differs",
    )?;
    validate_job(p)?;
    let old = j["samples"]
        .as_array()
        .ok_or("Prior sweep prefix absent")?
        .len();
    let samples = p["samples"].as_array().unwrap();
    require(
        samples.len() >= old && samples[..old] == j["samples"].as_array().unwrap()[..],
        "Sweep progress changed retained prefix",
    )?;
    require(
        p["point_source_run_ids"].as_array().unwrap()[..old]
            == j["point_source_run_ids"].as_array().unwrap()[..],
        "Sweep progress changed original point owners",
    )?;
    for (index, s) in samples.iter().enumerate() {
        let point = store::json(&dir.join(format!("point-{index:02}.json")), store::SMALL)?;
        validate_point(&point, p, index)?;
        require(
            point["sample"] == *s
                && point["numerical_source_run_id"] == p["point_source_run_ids"][index],
            "Sweep progress differs from durable point",
        )?;
    }
    for k in [
        "samples",
        "point_source_run_ids",
        "current_point_index",
        "current_frequency_hz",
        "phase",
        "summary",
        "solver_progress",
    ] {
        j[k] = p[k].clone();
    }
    Ok(())
}
pub fn sample(j: &Value, index: usize, raw: &Value, elapsed: f64) -> Result<Value> {
    let s = pair(&raw["s11"])?;
    let mut d = raw["diagnostics"].clone();
    d["report_scope"] = json!("compact_port_sweep_timings_residual_and_resource_summary");
    d["full_solver_trace_retained"] = json!(false);
    let value = json!({"sample_id":id(32)?,"model":"wire","state_index":j["state_index"],"curvature_m_inv":j["curvature_m_inv"],"point_index":index,"frequency_hz":j["frequencies_hz"][index],"z_in_ohm":raw["z_in_ohm"],"s11":raw["s11"],"voltage_v":raw["voltage_v"],"current_a":raw["current_a"],"s11_db":if s.abs()==0. {None}else{Some(20.*s.abs().log10())},"accepted_power_w":raw["accepted_power_w"],"true_relative_residual":raw["true_relative_residual"],"solve_elapsed_s":elapsed,"solver_policy":policy(),"status":"computed_unqualified","converged":true,"diagnostics":d});
    validate_sample(&value, &physical(j), index)?;
    Ok(value)
}
