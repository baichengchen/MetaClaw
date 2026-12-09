//! Original and agreed endpoints, durable native-run ownership and verified admission.
//! `POST /api/designs/unit-cell` (no launch) and `GET /api/designs/native-s11/<job>` are
//! `python/simulation/design_workflows.py:113-144`; `GET /api/job/<job>` is
//! `python/simulation/app.py:11477-11505`; the read-only retained-run routes are
//! `python/simulation/unit_cell_campaign_routes.py:130-142`. The native run uses the contract
//! agreed with the HFSS owner: `POST /api/simulations/run {client_request_id, native_request}`,
//! `GET /api/designs/requests/<client_request_id>` and `POST /api/job/<job>/cancel`.
//! A descriptor never asserts that a runtime serves its path.
use super::design::{self, Design};
use crate::model::{Result, same_data};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

pub const BUILD_PATH: &str = "/api/designs/unit-cell";
pub const RUN_PATH: &str = "/api/simulations/run";
pub const REQUESTS_PATH: &str = "/api/designs/requests/";
pub const JOB_PATH: &str = "/api/job/";
pub const NATIVE_S11_PATH: &str = "/api/designs/native-s11/";
pub const RETAINED_RUNS_PATH: &str = "/api/unit-cell/retained-runs";
/// `native-design-workflow.js:64-72`: one read every 3 s, at most 1500 reads.
pub const POLL_DELAY_MS: u32 = 3000;
pub const MAX_POLLS: u32 = 1500;
pub const TERMINAL: [&str; 8] = [
    "completed",
    "success",
    "succeeded",
    "error",
    "failed",
    "cancelled",
    "refused",
    "launch_failed",
];
pub const NATIVE_TIERS: [&str; 3] = [
    "native_not_admitted",
    "native_admitted_label",
    "hfss_screen",
];
/// Display order of `statuses` in `retained_run_view` (retained_run.py:402-404).
pub const STATUS_ORDER: [&str; 6] = [
    "uc_001",
    "uc_002_plan_approval",
    "m0_zero_seat_baseline",
    "m1_canonical_kinds_v2",
    "m2_interpretation_proof",
    "m3_first_family_library",
];

/// One paired request: POST exactly when a body is present (the shared `api` effect).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub body: Option<Value>,
    /// The original or agreed caller.
    pub source: String,
}
impl Request {
    fn get(path: String, source: &str) -> Self {
        Self {
            path,
            body: None,
            source: source.into(),
        }
    }
    fn post(path: String, body: Value, source: &str) -> Self {
        Self {
            path,
            body: Some(body),
            source: source.into(),
        }
    }
    pub fn method(&self) -> &'static str {
        if self.body.is_some() { "POST" } else { "GET" }
    }
}
pub fn build_request(body: Value) -> Request {
    Request::post(
        BUILD_PATH.into(),
        body,
        "python/simulation/static/native-design-workflow.js:52",
    )
}
/// The agreed run body: a fresh 32-hex id and the prepared legacy `native_request`, unchanged.
pub fn run_body(client_request_id: &str, native_request: &Value) -> Value {
    json!({"client_request_id": client_request_id, "native_request": native_request})
}
pub fn run_request(body: Value) -> Request {
    Request::post(
        RUN_PATH.into(),
        body,
        "agreed HFSS-owner contract (replaces native-design-workflow.js:63)",
    )
}
pub fn recovery_request(client_request_id: &str) -> Request {
    Request::get(
        format!("{REQUESTS_PATH}{}", encode_component(client_request_id)),
        "agreed HFSS-owner contract",
    )
}
pub fn job_request(job_id: &str) -> Request {
    Request::get(
        format!("{JOB_PATH}{}", encode_component(job_id)),
        "python/simulation/static/native-design-workflow.js:65",
    )
}
/// The shared transport sends a mapping for every POST, so the empty body is `{}`.
pub fn cancel_request(job_id: &str) -> Request {
    Request::post(
        format!("{JOB_PATH}{}/cancel", encode_component(job_id)),
        json!({}),
        "agreed HFSS-owner contract",
    )
}
pub fn trace_request(job_id: &str) -> Request {
    Request::get(
        format!("{NATIVE_S11_PATH}{}", encode_component(job_id)),
        "python/simulation/static/native-design-workflow.js:32",
    )
}
pub fn listing_request() -> Request {
    Request::get(
        RETAINED_RUNS_PATH.into(),
        "python/simulation/static/unit-cell-campaign.js:129",
    )
}
/// The floor is sent as trimmed raw text; the route alone validates it (0 < dB <= 200).
pub fn view_request(run_id: &str, floor: &str) -> Request {
    let floor = design::js_trim(floor);
    let query = if floor.is_empty() {
        String::new()
    } else {
        format!("?r2_floor_db={}", encode_component(floor))
    };
    Request::get(
        format!("{RETAINED_RUNS_PATH}/{}{query}", encode_component(run_id)),
        "python/simulation/static/unit-cell-campaign.js:114",
    )
}
/// `encodeURIComponent`.
pub fn encode_component(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || b"-_.!~*'()".contains(&b) {
            out.push(char::from(b));
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}
/// `data.success === false` on a 2xx reply (native-design-workflow.js:8).
pub fn refused(data: &Value) -> Option<String> {
    if data["success"] != false {
        return None;
    }
    let text = |v: &Value| v.as_str().filter(|s| !s.is_empty()).map(str::to_string);
    Some(
        text(&data["error"])
            .or_else(|| text(&data["message"]))
            .unwrap_or_else(|| "Request refused".into()),
    )
}

pub fn hex(s: &str, len: usize) -> bool {
    s.len() == len
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}
pub fn hex64(v: &Value) -> bool {
    v.as_str().is_some_and(|s| hex(s, 64))
}
pub fn job_id(s: &str) -> bool {
    hex(s, 32)
}
pub fn run_id(s: &str) -> bool {
    let b = s.as_bytes();
    !b.is_empty()
        && b.len() <= 128
        && b[0].is_ascii_alphanumeric()
        && b.iter()
            .all(|c| c.is_ascii_alphanumeric() || b"._-".contains(c))
}
/// An exact loopback runtime origin, as `connection()` admits it.
pub fn owner(base: &str) -> bool {
    let rest = base
        .strip_prefix("http://")
        .or_else(|| base.strip_prefix("https://"))
        .unwrap_or("");
    let port = ["localhost", "127.0.0.1", "[::1]"]
        .iter()
        .find_map(|h| rest.strip_prefix(h));
    port.is_some_and(|p| {
        p.is_empty()
            || p.strip_prefix(':')
                .and_then(|p| p.parse::<u16>().ok())
                .is_some_and(|p| p > 0)
    })
}

/// An admitted `/api/designs/unit-cell` reply bound to the generation that requested it.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Prepared {
    pub generation: u64,
    pub reply: Value,
}
impl Prepared {
    pub fn design(&self) -> Result<Design> {
        design::admit_request(&self.reply["request"])
    }
    pub fn compatible(&self) -> bool {
        self.reply["compatibility"]["compatible"] == true
    }
    pub fn native_request(&self) -> &Value {
        &self.reply["native_request"]
    }
}
/// Binds a prepared reply to the mapping that was sent: echo, millimetre geometry,
/// sampling, SimIR identity and the unchanged native request must all agree exactly.
pub fn admit_prepared(sent: &Value, reply: &Value) -> Result<Design> {
    let expected = design::admit_request(sent)?;
    if !same_data(&reply["request"], &expected.request) {
        return Err("The prepared unit cell echoes a different request".into());
    }
    if !same_data(&reply["dimensions"], &expected.dimensions())
        || !same_data(&reply["geometry_ir"], &expected.geometry_ir())
        || !same_data(&reply["sampling"], &expected.sampling())
    {
        return Err(
            "Prepared millimetre geometry or sampling differs from the original builder".into(),
        );
    }
    if reply["success"] != true
        || reply["solver_execution_verified"] != false
        || !hex64(&reply["request_sha256"])
        || !hex64(&reply["simir_sha256"])
        || !reply["compatibility"]["compatible"].is_boolean()
        || reply["assumptions"]
            .as_array()
            .is_none_or(|a| a.is_empty() || a.iter().any(|s| !s.is_string()))
    {
        return Err("Prepared unit cell lacks its original evidence fields".into());
    }
    let native = &reply["native_request"];
    if native["engine"] != "hfss_simir"
        || native["skill_key"] != "direct_request"
        || native["overrides"].as_object().is_none_or(|o| o.len() != 2)
        || native["overrides"]["allow_launch"] != true
        || !same_data(&native["overrides"]["simir"], &reply["simir"])
    {
        return Err("Prepared native request is not the unchanged canonical SimIR".into());
    }
    simir(&reply["simir"], &reply["request_sha256"], &expected)?;
    Ok(expected)
}
fn simir(doc: &Value, request_sha256: &Value, d: &Design) -> Result<()> {
    let canonical = &doc["metadata"]["canonical_design"];
    let study = &doc["studies"][0];
    let sweep = &study["sweeps"][0];
    let port = &doc["excitations"][0];
    let quantity = |value: f64, unit: &str| json!({"value": value, "unit": unit});
    let nodes: Vec<&str> = doc["nodes"]
        .as_array()
        .map(|n| n.iter().filter_map(|n| n["id"].as_str()).collect())
        .unwrap_or_default();
    let expected_nodes = [
        "dielectric_wall_0",
        "dielectric_wall_1",
        "dielectric_wall_2",
        "dielectric_wall_3",
        "dielectric_wall_4",
        "dielectric_wall_5",
        "ground",
    ];
    if canonical["kind"] != design::KIND
        || !same_data(&canonical["request"], &d.request)
        || canonical["request_sha256"] != *request_sha256
        || doc["studies"].as_array().is_none_or(|s| s.len() != 1)
        || study["sweeps"].as_array().is_none_or(|s| s.len() != 1)
        || sweep["name"] != "DesignSweep"
        || sweep["sweep_type"] != "Discrete"
        || sweep["points"].as_i64() != Some(d.points)
        || !same_data(&sweep["start"], &quantity(0.9 * d.frequency_ghz, "GHz"))
        || !same_data(&sweep["stop"], &quantity(1.1 * d.frequency_ghz, "GHz"))
        || doc["excitations"].as_array().is_none_or(|e| e.len() != 1)
        || port["kind"] != "floquet_port"
        || port["waveform"]["location"] != "top"
        || port["waveform"]["modes"] != 2
        || !same_data(
            &port["waveform"]["port_offset"],
            &quantity(d.port_offset_mm(), "mm"),
        )
        || !same_data(
            &port["waveform"]["deembed_distance"],
            &quantity(d.port_offset_mm(), "mm"),
        )
        || nodes != expected_nodes
    {
        return Err(
            "Prepared SimIR is not the canonical hollow-cube document for this request".into(),
        );
    }
    Ok(())
}

/// Durable native-run ownership. Only `Refused` and `Terminal` release the numerical lock.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunState {
    /// Saved before the POST; the POST outcome is not yet known.
    Submitting,
    /// The POST may have been accepted (transport loss, 5xx, reload or invalid reply).
    Unknown,
    /// The runtime answered conclusively that it has no record of this request id.
    Absent,
    /// Bound to its job id.
    Accepted,
    /// The bound job reached a terminal status.
    Terminal,
    /// The runtime refused the POST definitively; no job exists for it.
    Refused,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Run {
    pub client_request_id: String,
    /// Paired runtime origin the request was saved for. Never a credential.
    pub owner: String,
    /// The exact POST body `{client_request_id, native_request}`.
    pub request: Value,
    /// The prepared input generation the request was built from.
    pub generation: u64,
    pub state: RunState,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub job_id: Option<String>,
    /// The latest job reply; the terminal one is the original "Native job evidence".
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub job: Option<Value>,
    #[serde(default)]
    pub polls: u32,
    /// Admitted `metaclaw.native-design-s11/1` evidence for this job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evidence: Option<Value>,
    /// The last transport or refusal outcome, verbatim.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}
impl Run {
    pub fn locks(&self) -> bool {
        !matches!(self.state, RunState::Terminal | RunState::Refused)
    }
    pub fn validate(&self) -> Result<()> {
        let bound = matches!(self.state, RunState::Accepted | RunState::Terminal);
        if !hex(&self.client_request_id, 32)
            || !owner(&self.owner)
            || self.request["client_request_id"] != self.client_request_id.as_str()
            || self.request.as_object().is_none_or(|o| o.len() != 2)
            || self.request["native_request"]["engine"] != "hfss_simir"
            || self
                .job_id
                .as_deref()
                .is_some_and(|id| !job_id(id) || id != self.client_request_id)
            || bound != self.job_id.is_some()
            || self.polls > MAX_POLLS
            || (self.evidence.is_some() && self.state != RunState::Terminal)
            || self.note.as_ref().is_some_and(|n| n.len() > 4096)
        {
            return Err("Saved native unit-cell run is invalid".into());
        }
        if let (Some(job), Some(id)) = (&self.job, &self.job_id) {
            admit_job(job, id)?;
            if (self.state == RunState::Terminal) != terminal(job) {
                return Err("Saved native unit-cell run state differs from its job".into());
            }
        }
        Ok(())
    }
    /// `job.result || job`, shown under "Native job evidence".
    pub fn evidence_document(&self) -> Option<&Value> {
        let job = self.job.as_ref().filter(|j| terminal(j))?;
        Some(if truthy(&job["result"]) {
            &job["result"]
        } else {
            job
        })
    }
}
pub fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|x| x != 0.),
        Value::String(s) => !s.is_empty(),
        _ => true,
    }
}
fn js_text(v: &Value) -> String {
    match v {
        Value::Null => String::new(),
        Value::String(s) => s.clone(),
        Value::Number(n) => n.as_f64().map(super::view::js_string).unwrap_or_default(),
        other => other.to_string(),
    }
}
/// The new native service uses the request id as its exact durable job id.
pub fn admit_queued(data: &Value, client_request_id: &str) -> Result<String> {
    if data["success"] != true || data["client_request_id"] != client_request_id {
        return Err("Queued HFSS job echoes a different client request id".into());
    }
    let id = data["job_id"]
        .as_str()
        .filter(|id| job_id(id) && *id == client_request_id)
        .ok_or("Queued HFSS job has no valid job id")?;
    Ok(id.to_string())
}
/// The request binding `{client_request_id, native_request, job_id, job?}` for this exact run.
pub fn admit_binding(data: &Value, run: &Run) -> Result<(String, Option<Value>)> {
    if data["found"] != true
        || data["client_request_id"] != run.client_request_id.as_str()
        || !same_data(&data["native_request"], &run.request["native_request"])
    {
        return Err("Runtime records this client request id with a different native request (conflict); nothing was submitted".into());
    }
    let id = data["job_id"]
        .as_str()
        .filter(|id| job_id(id) && *id == run.client_request_id)
        .ok_or("Recorded request has no valid job id")?
        .to_string();
    let job = match &data["job"] {
        Value::Null => None,
        job => {
            admit_job(job, &id)?;
            Some(job.clone())
        }
    };
    Ok((id, job))
}
/// Only this authenticated exact-owner response establishes absence. A generic
/// HTTP 404 may mean the runtime does not implement the route.
pub fn admit_absent(data: &Value, client_request_id: &str) -> Result<()> {
    if data["client_request_id"] != client_request_id
        || data["found"] != false
        || data.as_object().is_none_or(|o| o.len() != 2)
    {
        return Err("Runtime has not established that this exact request is absent".into());
    }
    Ok(())
}
pub fn admit_job(data: &Value, id: &str) -> Result<()> {
    if data["job_id"] != id || !data["status"].is_string() {
        return Err("Job reply belongs to a different HFSS job".into());
    }
    Ok(())
}
pub fn terminal(job: &Value) -> bool {
    job["status"]
        .as_str()
        .is_some_and(|s| TERMINAL.contains(&s))
}
/// `HFSS ${job.status}: ${job.phase||''} ${job.phase_detail||''}`.
pub fn job_status_text(job: &Value) -> String {
    let or_empty = |v: &Value| if truthy(v) { js_text(v) } else { String::new() };
    format!(
        "HFSS {}: {} {}",
        js_text(&job["status"]),
        or_empty(&job["phase"]),
        or_empty(&job["phase_detail"])
    )
}
/// `${job.error||job.result?.message||job.status}` before a trace failure.
pub fn job_failure_text(job: &Value) -> String {
    if truthy(&job["error"]) {
        js_text(&job["error"])
    } else if truthy(&job["result"]["message"]) {
        js_text(&job["result"]["message"])
    } else {
        js_text(&job["status"])
    }
}
fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= (1e-8 * a.abs().max(b.abs())).max(1.)
}
/// Verified admission of `/api/designs/native-s11/<job>` for the prepared design:
/// the original plot precondition, the receipt flags and the exact discrete grid.
pub fn admit_evidence(evidence: &Value, d: &Design) -> Result<()> {
    let samples = evidence["samples"]
        .as_array()
        .filter(|s| {
            s.len() >= 2
                && s.iter().all(|p| {
                    p["frequencyHz"].as_f64().is_some_and(f64::is_finite)
                        && p["s11Db"].as_f64().is_some_and(f64::is_finite)
                })
        })
        .ok_or("Native sampled trace is invalid")?;
    if evidence["schema"] != "metaclaw.native-design-s11/1"
        || evidence["success"] != true
        || evidence["nativeSweepObserved"] != true
        || evidence["scientificSpecificationValidated"] != false
        || !evidence["convergenceVerified"].is_boolean()
        || !evidence["solverExecutionVerified"].is_boolean()
        || !hex64(&evidence["provenance"]["artifact"]["sha256"])
        || !hex64(&evidence["provenance"]["input"]["sha256"])
    {
        return Err("Native S11 reply is not a verified native-design-s11 receipt".into());
    }
    let grid = d.frequencies_hz();
    let frequencies: Vec<f64> = samples
        .iter()
        .filter_map(|p| p["frequencyHz"].as_f64())
        .collect();
    if frequencies.len() != grid.len()
        || frequencies.windows(2).any(|w| w[1] <= w[0])
        || frequencies
            .iter()
            .zip(&grid)
            .any(|(f, g)| *f <= 0. || !close(*f, *g))
    {
        return Err("Native S11 frequencies differ from the prepared discrete grid".into());
    }
    Ok(())
}

/// The read-only retained-run panel (`unit-cell-campaign.js`).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Campaign {
    pub status: String,
    pub listed: bool,
    /// Readable listing entries in source order.
    pub runs: Vec<Value>,
    pub selected: String,
    /// Raw `#ucCampaignFloor` text.
    pub floor: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub view: Option<RetainedView>,
}
impl Default for Campaign {
    fn default() -> Self {
        Self {
            status: "Listing retained canonical unit-cell runs…".into(),
            listed: false,
            runs: Vec::new(),
            selected: String::new(),
            floor: String::new(),
            view: None,
        }
    }
}
impl Campaign {
    pub fn validate(&self) -> Result<()> {
        if self.status.len() > 4096
            || self.floor.len() > 256
            || self.runs.len() > 10_000
            || self.runs.iter().any(|r| listing_entry(r).is_err())
            || (!self.selected.is_empty()
                && !self
                    .runs
                    .iter()
                    .any(|r| r["run_id"] == self.selected.as_str()))
        {
            return Err("Saved retained-run panel is invalid".into());
        }
        if let Some(view) = &self.view {
            admit_view_value(&view.view, view.view["run_id"].as_str().unwrap_or_default())?;
        }
        Ok(())
    }
    pub fn option_text(run: &Value) -> String {
        use super::view::js_string;
        let n = |v: &Value| v.as_f64().map(js_string).unwrap_or_default();
        format!(
            "{} · {} · {} pts · {}–{} GHz",
            js_text(&run["run_id"]),
            js_text(&run["kind"]),
            n(&run["frequency_points"]),
            n(&run["band_ghz"][0]),
            n(&run["band_ghz"][1])
        )
    }
}
fn listing_entry(run: &Value) -> Result<()> {
    if run["readable"] != true
        || !run["run_id"].as_str().is_some_and(run_id)
        || !run["kind"].is_string()
        || run["frequency_points"].as_u64().is_none()
        || run["band_ghz"].as_array().is_none_or(|b| {
            b.len() != 2 || b.iter().any(|x| !x.as_f64().is_some_and(f64::is_finite))
        })
    {
        return Err("Retained run listing entry is invalid".into());
    }
    Ok(())
}
/// `metaclaw.unit-cell-retained-runs/1`; unreadable runs are omitted like the original select.
pub fn admit_listing(data: &Value) -> Result<Vec<Value>> {
    let runs = data["runs"]
        .as_array()
        .ok_or("Retained run listing has no runs")?;
    if data["schema"] != "metaclaw.unit-cell-retained-runs/1"
        || data["read_only"] != true
        || data["solver_launched"] != false
    {
        return Err("Listing is not the read-only retained-run contract".into());
    }
    let mut readable = Vec::new();
    for run in runs {
        if run["readable"] == true {
            listing_entry(run)?;
            readable.push(run.clone());
        }
    }
    Ok(readable)
}
/// One admitted retained-run view with the source display order of its statuses.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RetainedView {
    pub view: Value,
    pub status_order: Vec<String>,
    /// `JSON.stringify(view.mode_to_axis_map)` (sorted keys), when established.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub axis_map: Option<String>,
}
fn finite(v: &Value) -> bool {
    v.as_f64().is_some_and(f64::is_finite)
}
fn admit_view_value(view: &Value, run: &str) -> Result<()> {
    let bad = || Err("Retained run view is not the read-only view contract".to_string());
    let frequencies = view["frequencies_ghz"]
        .as_array()
        .filter(|f| f.len() >= 2 && f.iter().all(finite));
    let (Some(frequencies), Some(modes), Some(series), Some(chips)) = (
        frequencies,
        view["mode_order"].as_array(),
        view["series"].as_array(),
        view["chips"].as_array(),
    ) else {
        return bad();
    };
    if view["schema"] != "metamaxwell.unit-cell-retained-run-view/1"
        || view["run_id"] != run
        || !view["kind"].is_string()
        || !view["display_tier"].is_string()
        || !view["convergence_scope"].is_string()
        || !finite(&view["reference_plane"]["port_offset_mm"])
        || view["row_tags"]
            .as_array()
            .is_none_or(|r| r.len() != frequencies.len())
        || !view["diagnosis"]["summary"].is_string()
        || view["diagnosis"]["reasons"]
            .as_array()
            .is_none_or(|r| r.iter().any(|s| !s.is_string()))
        || view["statuses"]
            .as_object()
            .is_none_or(|s| s.values().any(|v| !v.is_string()))
        || !view["scientific_validation"].is_string()
        || !view["r2_floor_status"].is_string()
        || modes.is_empty()
        || chips
            .iter()
            .any(|c| !c["rung"].is_string() || !c["established"].is_boolean())
    {
        return bad();
    }
    for s in series {
        let points = s["points"]
            .as_array()
            .filter(|p| p.len() == frequencies.len());
        if !s["mode"].is_string()
            || points.is_none_or(|p| {
                p.iter().zip(frequencies).any(|(p, f)| {
                    let (a, b) = (
                        p["frequency_ghz"].as_f64().unwrap_or(f64::NAN),
                        f.as_f64().unwrap_or(f64::NAN),
                    );
                    (a - b).abs().is_nan()
                        || (a - b).abs() > 1e-9 * a.abs().max(b.abs()).max(1.)
                        || !finite(&p["magnitude"])
                        || !finite(&p["phase_deg"])
                })
            })
        {
            return bad();
        }
    }
    if modes
        .iter()
        .any(|m| !m.is_string() || !series.iter().any(|s| s["mode"] == *m))
    {
        return bad();
    }
    Ok(())
}
/// `metamaxwell.unit-cell-retained-run-view/1` for the requested run and raw floor text.
pub fn admit_view(data: &Value, run: &str, floor: &str) -> Result<RetainedView> {
    admit_view_value(data, run)?;
    let floor = design::js_trim(floor);
    let floor_matches = if floor.is_empty() {
        data["r2_floor_db"].is_null()
    } else {
        match floor.parse::<f64>() {
            Ok(f) => data["r2_floor_db"].as_f64() == Some(f),
            // Python float() spellings Rust does not parse (for example `1_0`).
            Err(_) => finite(&data["r2_floor_db"]),
        }
    };
    if !floor_matches {
        return Err("Retained run view was built for a different R2 floor".into());
    }
    let statuses = data["statuses"].as_object();
    let mut status_order: Vec<String> = STATUS_ORDER
        .iter()
        .filter(|k| statuses.is_some_and(|s| s.contains_key(**k)))
        .map(|k| k.to_string())
        .collect();
    if let Some(s) = statuses {
        status_order.extend(
            s.keys()
                .filter(|k| !STATUS_ORDER.contains(&k.as_str()))
                .cloned(),
        );
    }
    let axis_map = if truthy(&data["mode_to_axis_map"]) {
        Some(
            serde_json::to_string(&data["mode_to_axis_map"])
                .map_err(|_| "Mode-to-axis map is not data")?,
        )
    } else {
        None
    };
    Ok(RetainedView {
        view: data.clone(),
        status_order,
        axis_map,
    })
}
