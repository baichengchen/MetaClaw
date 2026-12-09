//! Runtime documents of the original `/api/filter/studio/*` routes
//! (`python/simulation/filter_studio_service.py`), admitted structurally, plus the
//! durable desktop extension that the paired runtime integration must serve.
//!
//! Original routes, unchanged: `GET jobs` (this owner's saved runs), `POST jobs`
//! `{spec, search}` → 202 `{job_id, status}` or 409 `{error, job_id?, owned}`,
//! `GET jobs/<id>`, `POST jobs/<id>/stop`, `GET jobs/<id>/export?candidate=&format=`.
//! The desktop evaluates bounded designs with its own engine, so it does not call
//! `POST evaluate` or `GET presets`.
//!
//! Desktop extension (runtime-owned, never assumed):
//! * `GET capabilities` → [`CAPABILITIES_SCHEMA`]. An unconfigured search owner
//!   answers `available: false` with a reason; nothing else is ready by default.
//! * `POST jobs` also carries `client_request_id` (32 lowercase hex), saved by the
//!   browser before the request. A repeated identical body returns its original job;
//!   a different body under the same identity is refused.
//! * `GET requests/<client_request_id>` → [`REQUEST_SCHEMA`] for reconciliation.
use super::{edit, engine};
use crate::model::Result;
use serde_json::Value;

pub const API: &str = "/api/filter/studio";
pub const CAPABILITIES_SCHEMA: &str = "metaclaw.filter-studio.capabilities/1";
pub const JOBS_SCHEMA: &str = "metaclaw.filter-studio.jobs/1";
pub const RESULT_SCHEMA: &str = "metaclaw.filter-studio.result/1";
pub const REQUEST_SCHEMA: &str = "metaclaw.filter-studio.request/1";
pub const GEOMETRY_SCHEMA: &str = "metaclaw.filter-geometry/1.0";
pub const STATUSES: [&str; 4] = ["running", "completed", "stopped", "failed"];
pub const FORMATS: [&str; 4] = ["s2p", "yaml", "svg", "dxf"];
/// `filter_studio_service.MAX_REQUEST_BYTES` and the saved-job size bound.
pub const MAX_REQUEST: usize = 512 * 1024;
pub const MAX_RESPONSE: usize = 16 << 20;
pub const MAX_LIST: usize = 50;

fn require(ok: bool, why: &str) -> Result<()> {
    if ok { Ok(()) } else { Err(why.into()) }
}
fn text(v: &Value) -> &str {
    v.as_str().unwrap_or("")
}
fn lower_hex(s: &str) -> bool {
    s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}
/// The original service's 16-character job identity.
pub fn job_id(s: &str) -> bool {
    s.len() == 16 && lower_hex(s)
}
pub fn request_id(s: &str) -> bool {
    s.len() == 32 && lower_hex(s)
}
pub fn namespace(s: &str) -> bool {
    (12..=64).contains(&s.len()) && lower_hex(s)
}
/// `filter_studio_service._CANDIDATE_ID`.
pub fn candidate_id(s: &str) -> bool {
    let b = s.as_bytes();
    !b.is_empty()
        && b.len() <= 80
        && b[0].is_ascii_alphanumeric()
        && b.iter().all(|c| c.is_ascii_alphanumeric() || b"_.:-".contains(c))
}
fn stamp(v: &Value) -> bool {
    v.as_f64().is_some_and(|t| t.is_finite() && t >= 0.0)
}
fn optional_stamp(v: &Value) -> bool {
    v.is_null() || stamp(v)
}
fn bounded(v: &Value, n: usize) -> bool {
    v.as_str().is_some_and(|s| s.chars().count() <= n)
}
fn objects(v: &Value) -> bool {
    v.as_array().is_some_and(|a| a.iter().all(Value::is_object))
}
fn numeric_or_null(v: &Value, n: usize) -> bool {
    v.as_array().is_some_and(|a| a.len() == n && a.iter().all(|x| x.is_null() || x.is_number()))
}

/// `FilterStudioStore._candidate_shape` plus the identity and grid the views rely on.
/// Structural admission only: no circuit solve and no scientific acceptance.
pub fn candidate(v: &Value) -> Result<()> {
    require(
        v["id"].as_str().is_some_and(candidate_id)
            && v["label"].is_string()
            && v["source"].is_string()
            && v["feasible"].is_boolean()
            && ["design", "divider", "metrics", "geometry", "fidelity"].iter().all(|k| v[*k].is_object())
            && [
                "frequencies_hz",
                "s11_db",
                "s21_db",
                "s21_phase_deg",
                "group_delay_ns",
                "paths",
                "cross_couplings",
                "path_contributions",
                "violations",
            ]
            .iter()
            .all(|k| v[*k].is_array()),
        "Filter candidate lacks the original candidate fields",
    )?;
    let points = v["frequencies_hz"].as_array().map_or(0, Vec::len);
    require(
        points >= 2
            && v["frequencies_hz"]
                .as_array()
                .is_some_and(|f| f.iter().all(|x| x.as_f64().is_some_and(f64::is_finite))),
        "Candidate frequency grid is invalid",
    )?;
    require(
        ["s11_db", "s21_db", "s21_phase_deg", "group_delay_ns"].iter().all(|k| numeric_or_null(&v[*k], points)),
        "Candidate response arrays differ from its frequency grid",
    )?;
    require(
        ["paths", "cross_couplings", "path_contributions", "violations"].iter().all(|k| objects(&v[*k]))
            && v["paths"]
                .as_array()
                .is_some_and(|ps| ps.iter().all(|p| objects(&p["resonators"]) && objects(&p["sections"])))
            && v["path_contributions"].as_array().is_some_and(|cs| {
                cs.iter()
                    .all(|c| numeric_or_null(&c["magnitude"], points) && numeric_or_null(&c["phase_deg"], points))
            }),
        "Candidate paths or per-path contributions differ from the original record",
    )?;
    let g = &v["geometry"];
    require(
        g["board"].is_object()
            && objects(&g["polygons"])
            && objects(&g["ports"])
            && g["polygons"].as_array().is_some_and(|ps| ps.iter().all(|p| p["points"].is_array())),
        "Candidate geometry is incomplete",
    )?;
    require(
        ["split_percent", "branch_impedance_ohm", "branch_length_mm"].iter().all(|k| v["divider"][*k].is_array())
            && v["metrics"]["transmission_zeros_hz"].is_array()
            && v["fidelity"]["neglected"].is_array()
            && v["design"].as_object().is_some_and(|d| d.values().all(Value::is_number)),
        "Candidate divider, metrics, design or fidelity record is incomplete",
    )
}

/// `FilterStudioStore._result_shape`; control candidates must carry their own spec.
pub fn result(v: &Value) -> Result<()> {
    require(
        v["schema"] == RESULT_SCHEMA
            && matches!(text(&v["status"]), "completed" | "stopped")
            && ["candidates", "controls", "history"].iter().all(|k| v[*k].is_array())
            && objects(&v["history"])
            && v.get("control_runs").is_none_or(objects),
        "Filter search result differs from metaclaw.filter-studio.result/1",
    )?;
    for key in ["candidates", "controls"] {
        for c in v[key].as_array().into_iter().flatten() {
            candidate(c)?;
        }
    }
    for c in v["controls"].as_array().into_iter().flatten() {
        require(c["control_spec"].is_object(), "A control candidate lacks the exact specification it was searched with")?;
    }
    if !v["best"].is_null() {
        candidate(&v["best"])?;
    }
    Ok(())
}

pub fn progress(v: &Value) -> Result<()> {
    let numeric = |k: &str| v[k].is_null() || v[k].is_number();
    require(
        v.is_object()
            && ["generation", "generations", "evaluations", "elapsed_s", "best_fitness", "feasible_fraction"]
                .iter()
                .all(|k| numeric(k))
            && (v["phase"].is_null() || matches!(text(&v["phase"]), "search" | "polish" | "controls"))
            && v.get("grid").is_none_or(|g| g.is_null() || matches!(text(g), "coarse" | "full"))
            && ["job_elapsed_s", "job_evaluations", "control_index", "control_count"]
                .iter()
                .all(|k| v.get(*k).is_none_or(|x| x.is_null() || x.is_number())),
        "Invalid filter search progress",
    )
}

/// `GET jobs/<id>` readback (`FilterStudioService.status`).
pub fn job(v: &Value, id: Option<&str>) -> Result<()> {
    let status = text(&v["status"]);
    require(
        v["job_id"].as_str().is_some_and(job_id)
            && id.is_none_or(|id| v["job_id"] == id)
            && STATUSES.contains(&status)
            && v["spec"]["schema"] == engine::SPEC_SCHEMA
            && v["search"].is_object()
            && (v["error"].is_null() || bounded(&v["error"], 8000))
            && v.get("persistence_error").is_none_or(|e| e.is_null() || bounded(e, 4000))
            && v.get("created_at").is_none_or(stamp)
            && v.get("finished_at").is_none_or(optional_stamp),
        "Invalid filter search job readback",
    )?;
    if !v["progress"].is_null() {
        progress(&v["progress"])?;
    }
    if !v["best"].is_null() {
        candidate(&v["best"])?;
    }
    if !v["result"].is_null() {
        result(&v["result"])?;
    }
    require(status != "completed" || v["result"].is_object(), "A completed search returned no result")?;
    require(status != "failed" || v["error"].is_string(), "A failed search returned no recorded reason")
}

/// `GET jobs`: bounded owner-scoped run summaries (`job_summary`).
pub fn jobs(v: &Value) -> Result<&Vec<Value>> {
    let rows = v["jobs"]
        .as_array()
        .filter(|r| r.len() <= MAX_LIST)
        .ok_or("Saved filter run list is invalid")?;
    require(v["schema"] == JOBS_SCHEMA && v["has_more"].is_boolean(), "Saved filter run list is invalid")?;
    for r in rows {
        let best = &r["best"];
        require(
            r["job_id"].as_str().is_some_and(job_id)
                && STATUSES.contains(&text(&r["status"]))
                && stamp(&r["created_at"])
                && optional_stamp(&r["finished_at"])
                && r["has_result"].is_boolean()
                && (best.is_null()
                    || (best.is_object()
                        && best["id"].as_str().is_some_and(candidate_id)
                        && bounded(&best["label"], 400)
                        && best["feasible"].is_boolean()
                        && (best["mask_margin_db"].is_null() || best["mask_margin_db"].is_number()))),
            "Saved filter run summary is invalid",
        )?;
    }
    Ok(rows)
}

/// `POST jobs` acknowledgement: the job identity and its status at acceptance.
pub fn started(v: &Value) -> Result<(String, String)> {
    let id = v["job_id"].as_str().filter(|id| job_id(id)).ok_or("The runtime did not acknowledge the search with a valid job id")?;
    let status = text(&v["status"]);
    require(STATUSES.contains(&status), "The runtime acknowledged the search with an unknown status")?;
    Ok((id.into(), status.into()))
}

pub fn stopped(v: &Value, id: &str) -> Result<()> {
    require(
        v["job_id"] == id && STATUSES.contains(&text(&v["status"])),
        "Stop reply belongs to a different search",
    )
}

/// 409 from `POST jobs`: the running job when it belongs to this caller.
pub fn conflict(v: &Value) -> Option<String> {
    v["job_id"].as_str().filter(|id| v["owned"] == true && job_id(id)).map(str::to_owned)
}

/// Capability document. `Ok(false)`: admitted, but no search may be submitted.
pub fn capabilities(v: &Value) -> Result<bool> {
    require(
        v["schema"] == CAPABILITIES_SCHEMA
            && v["available"].is_boolean()
            && v.get("reason").is_none_or(|r| r.is_null() || bounded(r, 4000)),
        "Runtime does not describe the Filter Studio desktop contract",
    )?;
    if v["available"] != true {
        return Ok(false);
    }
    require(
        v["namespace_id"].as_str().is_some_and(namespace)
            && v["supports_client_request_id"] == true
            && v["full_wave"] == false
            && v["engine"]["model"] == engine::MODEL_ID
            && v["search"]["available"].is_boolean()
            && v["search"].get("reason").is_none_or(|r| r.is_null() || bounded(r, 4000))
            && v["history"].is_boolean()
            && v["exports"].as_array().is_some_and(|f| f.len() <= 4 && f.iter().all(|x| FORMATS.contains(&text(x)))),
        "Runtime Filter Studio contract is incomplete: it must own durable request identities, the quasi-static engine identity and search availability",
    )?;
    Ok(v["search"]["available"] == true)
}

/// The exact body saved before `POST jobs`.
pub fn submission(v: &Value) -> Result<()> {
    let keys: Vec<&str> = v.as_object().map(|o| o.keys().map(String::as_str).collect()).unwrap_or_default();
    require(
        keys.len() == 3
            && ["spec", "search", "client_request_id"].iter().all(|k| keys.contains(k))
            && v["spec"]["schema"] == engine::SPEC_SCHEMA
            && v["client_request_id"].as_str().is_some_and(request_id),
        "Saved filter search request differs from {spec, search, client_request_id}",
    )?;
    edit::check_search(&v["search"])
}

/// `GET requests/<client_request_id>` binding.
pub fn binding(v: &Value) -> Result<()> {
    require(
        v["schema"] == REQUEST_SCHEMA
            && v["client_request_id"].as_str().is_some_and(request_id)
            && v["namespace_id"].as_str().is_some_and(namespace)
            && v["job_id"].as_str().is_some_and(job_id)
            && v["body"].is_object(),
        "Runtime request binding is invalid",
    )
}

/// Lookup reply: `Ok(false)` when the runtime holds no request under that identity
/// (`found: false`, so it was never accepted); `Ok(true)` for an admitted binding.
pub fn binding_found(v: &Value, client_request_id: &str, namespace_id: &str) -> Result<bool> {
    require(
        v["schema"] == REQUEST_SCHEMA && v["client_request_id"] == client_request_id && v["namespace_id"] == namespace_id,
        "Runtime request lookup belongs to another request or namespace",
    )?;
    if v["found"] == false {
        return Ok(false);
    }
    binding(v)?;
    Ok(true)
}

pub fn export_path(job: &str, candidate: &str, format: &str) -> Result<String> {
    require(
        job_id(job) && candidate_id(candidate) && FORMATS.contains(&format),
        "Export needs an exact run, candidate and format",
    )?;
    Ok(format!("/jobs/{job}/export?candidate={candidate}&format={format}"))
}

/// The server-provided name only when it is a plain file name (original `exportFilename`).
pub fn export_name(disposition: Option<&str>, candidate: &str, format: &str) -> String {
    let name = disposition.and_then(|d| {
        let at = d.to_ascii_lowercase().find("filename=")?;
        let rest = d[at + 9..].trim_start_matches('"');
        let end = rest.find(['"', ';']).unwrap_or(rest.len());
        Some(rest[..end].trim().to_string())
    });
    match name {
        Some(n)
            if !n.is_empty()
                && n.len() <= 128
                && !n.starts_with('.')
                && n.bytes().all(|b| b.is_ascii_alphanumeric() || b"_.-".contains(&b)) =>
        {
            n
        }
        _ => format!("filter-{}.{format}", candidate.replace(':', "-")),
    }
}
