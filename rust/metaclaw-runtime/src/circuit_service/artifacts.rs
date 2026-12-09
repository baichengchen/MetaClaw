//! Layout job artifacts, host-observed progress and completed-job device facts.
//! The host checks names, sizes and links only; the worker owns physics and the
//! meaning of every file it writes beside `result.json`.
use super::{Protocol, Record, Result, Service, storage, valid_id};
use crate::filter_designer_service::Reply;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
    time::Duration,
};

/// Largest body of one artifact response; larger files are read with `Range`.
pub const MAX_ARTIFACT_RESPONSE_BYTES: u64 = 64 << 20;
/// Part of a job's artifact budget kept for its input copies, durable record,
/// result JSON, logs and capture header. The rest may hold a field capture.
pub(super) const CAPTURE_RESERVE: u64 = 96 << 20;
/// `metaclaw-layout-em-worker --capabilities` field_capture.default_max_capture_bytes.
const DEFAULT_CAPTURE_BYTES: u64 = 536_870_912;
pub(super) const NAME_PATTERN: &str = "^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$";
const MAX_ARTIFACTS: usize = 64;
/// Served by their own verified job routes, not as artifacts.
const RESERVED: [&str; 3] = ["input.json", "result.json", "failure.json"];

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(super) struct Artifact {
    pub name: String,
    pub bytes: u64,
    pub media_type: String,
}

pub(super) fn valid_name(name: &str) -> bool {
    let bytes = name.as_bytes();
    !bytes.is_empty()
        && bytes.len() <= 128
        && bytes[0].is_ascii_alphanumeric()
        && bytes
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(b))
        && !name.contains("..")
}

fn touchstone(lower: &str) -> bool {
    lower.rsplit_once('.').is_some_and(|(_, ext)| {
        ext.len() >= 3
            && ext.starts_with('s')
            && ext.ends_with('p')
            && ext[1..ext.len() - 1].bytes().all(|b| b.is_ascii_digit())
    })
}

fn media_type(name: &str) -> &'static str {
    let lower = name.to_ascii_lowercase();
    if lower.ends_with(".json") {
        "application/json"
    } else if lower.ends_with(".csv") {
        "text/csv; charset=utf-8"
    } else if lower.ends_with(".txt") || lower.ends_with(".log") || touchstone(&lower) {
        "text/plain; charset=utf-8"
    } else {
        "application/octet-stream"
    }
}

/// `/api/layout-em/jobs/{id}/artifacts/{name}` tail split, or None for any
/// other layout route (including the JSON artifact list).
pub fn artifact_route(path: &str) -> Option<(&str, &str)> {
    let tail = path.strip_prefix("/api/layout-em/")?;
    match tail.split('/').collect::<Vec<_>>().as_slice() {
        ["jobs", id, "artifacts", name] => Some((id, name)),
        _ => None,
    }
}

/// Whole-job allowance for the requested capture ceiling (worker default
/// 512 MiB). Malformed values are the worker's refusal, not the host's.
pub(super) fn admit_capture(request: &Value, limit: u64) -> Result<()> {
    let Some(capture) = request["input"]
        .get("field_capture")
        .filter(|v| v.is_object())
    else {
        return Ok(());
    };
    let Some(requested) = capture
        .get("max_capture_bytes")
        .map_or(Some(DEFAULT_CAPTURE_BYTES), Value::as_u64)
    else {
        return Ok(());
    };
    let allowed = limit.saturating_sub(CAPTURE_RESERVE);
    if requested > allowed {
        return Err(format!(
            "Field capture max_capture_bytes {requested} exceeds this host's {allowed}-byte capture allowance (job artifact limit {limit} bytes less {CAPTURE_RESERVE} reserved); set field_capture.max_capture_bytes to at most {allowed} or raise layout_em_profile.max_artifact_bytes"
        ));
    }
    Ok(())
}

pub(super) fn capture_allowances(limits: &BTreeMap<String, u64>) -> BTreeMap<String, u64> {
    limits
        .iter()
        .filter(|(schema, _)| schema.as_str() != "metahz.layout-em-input/1")
        .map(|(schema, limit)| (schema.clone(), limit.saturating_sub(CAPTURE_RESERVE)))
        .collect()
}

fn dataset_schema(result: Option<&Value>) -> Result<()> {
    let schema = result.and_then(|r| r["dataset"]["schema"].as_str());
    if schema.is_none_or(|s| !Protocol::LayoutEm.dataset_schemas().contains(&s)) {
        return Err(format!(
            "Layout result dataset schema {} is not admitted by this host",
            schema.unwrap_or("(absent)")
        ));
    }
    Ok(())
}

fn regular_size(path: &Path) -> Result<u64> {
    storage::safe(path)?;
    let meta = std::fs::symlink_metadata(path).map_err(|e| e.to_string())?;
    if !meta.is_file() {
        return Err("Layout artifact is not a regular file".into());
    }
    Ok(meta.len())
}

/// The compact capture reference must name files listed with its byte counts.
fn capture_reference(result: Option<&Value>, list: &[Artifact]) -> Result<()> {
    let Some(reference) = result
        .map(|r| &r["dataset"]["field_capture"])
        .filter(|v| v.is_object())
    else {
        return Ok(());
    };
    for (file, bytes) in [("file", "data_bytes"), ("header_file", "header_bytes")] {
        let name = reference[file].as_str();
        let expected = reference[bytes].as_u64();
        let found = name.and_then(|name| list.iter().find(|a| a.name == name));
        if found.is_none() || expected.is_some_and(|n| found.is_some_and(|a| a.bytes != n)) {
            return Err(
                "Field capture reference does not match the files written beside result.json"
                    .into(),
            );
        }
    }
    Ok(())
}

/// Inventory after a completed worker exit. Directories below the output are
/// not listed; names outside the allow-list are not served.
pub(super) fn collect(job: &Path, limit: u64, result: Option<&Value>) -> Result<Vec<Artifact>> {
    dataset_schema(result)?;
    let total = storage::tree_bytes(job)?;
    if total > limit {
        return Err(format!(
            "Layout job directory holds {total} bytes, above its {limit}-byte artifact limit"
        ));
    }
    let output = job.join("process/output");
    let mut list = Vec::new();
    for child in std::fs::read_dir(&output).map_err(|e| e.to_string())? {
        let path = child.map_err(|e| e.to_string())?.path();
        let Some(name) = path.file_name().and_then(|v| v.to_str()) else {
            continue;
        };
        if !valid_name(name) || RESERVED.contains(&name) {
            continue;
        }
        storage::safe(&path)?;
        if !std::fs::symlink_metadata(&path)
            .map_err(|e| e.to_string())?
            .is_file()
        {
            continue;
        }
        list.push(Artifact {
            name: name.into(),
            bytes: regular_size(&path)?,
            media_type: media_type(name).into(),
        });
    }
    if list.len() > MAX_ARTIFACTS {
        return Err("Layout job artifact count exceeds 64".into());
    }
    list.sort_by(|a, b| a.name.cmp(&b.name));
    capture_reference(result, &list)?;
    Ok(list)
}

/// Reopen and download check: the manifest still matches the stored files.
pub(super) fn verify_saved(job: &Path, row: &Record) -> Result<()> {
    dataset_schema(row.result.as_ref())?;
    let Some(list) = &row.artifacts else {
        return Ok(());
    };
    let limit = row.artifact_limit_bytes.unwrap_or(u64::MAX);
    let mut total = 0u64;
    for artifact in list {
        if !valid_name(&artifact.name)
            || RESERVED.contains(&artifact.name.as_str())
            || artifact.media_type != media_type(&artifact.name)
            || regular_size(&job.join("process/output").join(&artifact.name))? != artifact.bytes
        {
            return Err("Saved layout artifact changed".into());
        }
        total = total.saturating_add(artifact.bytes);
    }
    if total > limit || list.len() > MAX_ARTIFACTS {
        return Err("Saved layout artifacts exceed the job's artifact limit".into());
    }
    capture_reference(row.result.as_ref(), list)
}

/// The current layout worker passes a no-op progress callback, so fraction and
/// phase stay null. Elapsed time comes from the host's own clock or receipt.
pub(super) fn progress(row: &Record, running: Option<Duration>) -> Value {
    let wall = &row.request["input"]["settings"]["max_wall_s"];
    let (source, elapsed) = match running {
        Some(elapsed) => ("host_clock", json!(elapsed.as_secs_f64())),
        None => match &row.receipt {
            Some(receipt) => (
                "host_receipt",
                serde_json::to_value(receipt.observed_request_to_cleanup_s).unwrap_or(Value::Null),
            ),
            None => ("none", Value::Null),
        },
    };
    json!({"worker_reports_progress":false,"fraction":null,"phase":null,
        "source":source,"elapsed_seconds":elapsed,"wall_limit_seconds":wall})
}

/// What the completed dataset's resources block says about the device. No
/// device is inferred from the request or from the build flags.
pub(super) fn device_facts(row: &Record, success: &str) -> Value {
    if row.status != success {
        return Value::Null;
    }
    let Some(result) = &row.result else {
        return Value::Null;
    };
    let resources = &result["dataset"]["resources"];
    let requested = &row.request["input"]["settings"]["device"];
    let name = resources["device_name"]
        .as_str()
        .filter(|s| !s.is_empty() && s.len() <= 256 && !s.chars().any(char::is_control));
    let (Some(ordinal), Some(name)) = (resources["device_ordinal"].as_u64(), name) else {
        return json!({"kind":"not_recorded","requested_device":requested,
            "source":"dataset.resources",
            "note":"The completed dataset records no CUDA device; none is inferred"});
    };
    let keys = [
        "frequency_group_index",
        "discretization",
        "excitation",
        "device_ordinal",
        "device_name",
        "device_peak_bytes",
        "reserved_device_bytes",
    ];
    let runs: Vec<Value> = resources["device_runs"]
        .as_array()
        .map(|runs| {
            runs.iter()
                .filter(|run| run.is_object())
                .map(|run| {
                    let mut copy = serde_json::Map::new();
                    for key in keys {
                        if let Some(v) = run.get(key).filter(|v| !v.is_object() && !v.is_array()) {
                            copy.insert(key.into(), v.clone());
                        }
                    }
                    Value::Object(copy)
                })
                .collect()
        })
        .unwrap_or_default();
    let on_device = runs
        .iter()
        .filter(|run| run["device_ordinal"].as_u64() == Some(ordinal) && run["device_name"] == name)
        .count();
    let peak = runs
        .iter()
        .filter_map(|run| run["device_peak_bytes"].as_u64())
        .max();
    json!({"kind":"cuda","device":format!("cuda:{ordinal}"),"name":name,
        "requested_device":requested,
        "memory_total_bytes":resources["device_memory_total_bytes"],
        "memory_free_bytes_at_admission":resources["device_memory_free_bytes_at_admission"],
        "max_run_device_peak_bytes":peak,
        "peak_estimated_device_bytes_in_flight":resources["peak_estimated_device_bytes_in_flight"],
        "peak_scope":resources["device_memory_peak_scope"],
        "runs":runs,"runs_on_device":on_device,"source":"dataset.resources"})
}

fn reply(status: u16, media: &str, headers: BTreeMap<String, String>, body: Vec<u8>) -> Reply {
    Reply {
        status,
        content_type: media.into(),
        headers,
        body,
    }
}

pub(crate) fn error(status: u16, message: &str) -> Reply {
    let mut headers = BTreeMap::new();
    headers.insert("Accept-Ranges".into(), "bytes".into());
    reply(
        status,
        "application/json",
        headers,
        serde_json::to_vec(&json!({"error":message})).unwrap_or_default(),
    )
}

enum Range {
    Whole,
    Part(u64, u64),
    Unsatisfiable,
}

/// One `bytes=` range: `a-b`, `a-` or `-n`. Multipart ranges are refused.
fn parse_range(header: Option<&str>, total: u64) -> std::result::Result<Range, &'static str> {
    let Some(header) = header else {
        return Ok(Range::Whole);
    };
    let spec = header
        .trim()
        .strip_prefix("bytes=")
        .ok_or("Only a single bytes= range is supported")?;
    if spec.contains(',') {
        return Err("Multipart ranges are not supported");
    }
    let (first, last) = spec.split_once('-').ok_or("Malformed range")?;
    let number = |s: &str| {
        (!s.is_empty() && s.len() <= 20 && s.bytes().all(|b| b.is_ascii_digit()))
            .then(|| s.parse::<u64>().ok())
            .flatten()
    };
    let (start, end) = match (first.trim(), last.trim()) {
        ("", suffix) => {
            let n = number(suffix).ok_or("Malformed range")?;
            if n == 0 || total == 0 {
                return Ok(Range::Unsatisfiable);
            }
            (total.saturating_sub(n), total - 1)
        }
        (a, "") => (number(a).ok_or("Malformed range")?, total.saturating_sub(1)),
        (a, b) => {
            let (a, b) = (
                number(a).ok_or("Malformed range")?,
                number(b).ok_or("Malformed range")?,
            );
            if b < a {
                return Err("Malformed range");
            }
            (a, b.min(total.saturating_sub(1)))
        }
    };
    if start >= total {
        return Ok(Range::Unsatisfiable);
    }
    Ok(Range::Part(start, end))
}

impl Service {
    /// Bounded binary read of one stored artifact of a completed layout job,
    /// with single-range `Range` support. Larger bodies are read in parts of at
    /// most [`MAX_ARTIFACT_RESPONSE_BYTES`]; a longer range is shortened and
    /// `Content-Range` states what was sent.
    pub fn artifact_download(&mut self, id: &str, name: &str, ranges: &[String]) -> Reply {
        if self.protocol != Protocol::LayoutEm {
            return error(404, "Artifact route absent");
        }
        if let Err(message) = self.tick() {
            return error(503, &message);
        }
        if !valid_id(id) || !valid_name(name) || RESERVED.contains(&name) {
            return error(404, "Layout artifact name refused");
        }
        if ranges.len() > 1 {
            return error(400, "Only one Range header is accepted");
        }
        if !self.jobs.contains_key(id) {
            return error(404, "Layout job absent");
        }
        let row = match self.checked_row(id) {
            Ok(row) => row,
            Err(message) => return error(409, &message),
        };
        if row.status != self.protocol.success() {
            return error(409, "Layout artifacts exist only for a completed job");
        }
        let Some(artifact) = row
            .artifacts
            .as_deref()
            .unwrap_or_default()
            .iter()
            .find(|a| a.name == name)
            .cloned()
        else {
            return error(404, "Layout artifact absent");
        };
        let limit = row
            .artifact_limit_bytes
            .unwrap_or_else(|| self.artifact_limit(&row.request));
        if artifact.bytes > limit {
            return error(409, "Layout artifact exceeds the job's artifact limit");
        }
        let total = artifact.bytes;
        let mut headers = BTreeMap::new();
        headers.insert("Accept-Ranges".into(), "bytes".into());
        headers.insert(
            "Access-Control-Expose-Headers".into(),
            "Accept-Ranges, Content-Range, Content-Length, Content-Disposition".into(),
        );
        headers.insert(
            "Content-Disposition".into(),
            format!("attachment; filename=\"{name}\""),
        );
        let (status, start, end) = match parse_range(ranges.first().map(String::as_str), total) {
            Err(message) => return error(400, message),
            Ok(Range::Unsatisfiable) => {
                let mut refused = error(416, "Range not satisfiable");
                refused
                    .headers
                    .insert("Content-Range".into(), format!("bytes */{total}"));
                return refused;
            }
            Ok(Range::Whole) if total > MAX_ARTIFACT_RESPONSE_BYTES => {
                let mut refused = error(
                    413,
                    "Artifact exceeds the 64 MiB single-response bound; read it with Range: bytes=start-end",
                );
                refused
                    .headers
                    .insert("X-MetaClaw-Artifact-Bytes".into(), total.to_string());
                return refused;
            }
            Ok(Range::Whole) => (200, 0, total.saturating_sub(1)),
            Ok(Range::Part(start, end)) => {
                (206, start, end.min(start + MAX_ARTIFACT_RESPONSE_BYTES - 1))
            }
        };
        let path = self.directory(id).join("process/output").join(name);
        let read = || -> Result<Vec<u8>> {
            storage::safe(&path)?;
            let mut file = File::open(&path).map_err(|e| e.to_string())?;
            let meta = file.metadata().map_err(|e| e.to_string())?;
            if !meta.is_file() || meta.len() != total {
                return Err("Saved layout artifact changed".into());
            }
            if total == 0 {
                return Ok(Vec::new());
            }
            file.seek(SeekFrom::Start(start))
                .map_err(|e| e.to_string())?;
            let length = end - start + 1;
            let mut body = Vec::with_capacity(length as usize);
            file.take(length)
                .read_to_end(&mut body)
                .map_err(|e| e.to_string())?;
            if body.len() as u64 != length {
                return Err("Saved layout artifact changed".into());
            }
            Ok(body)
        };
        match read() {
            Ok(body) => {
                if status == 206 {
                    headers.insert(
                        "Content-Range".into(),
                        format!("bytes {start}-{end}/{total}"),
                    );
                }
                reply(status, &artifact.media_type, headers, body)
            }
            Err(message) => error(409, &message),
        }
    }
}
