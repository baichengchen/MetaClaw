//! Origin-owned prepared Metamaterial evaluations. This API fixes physical
//! inputs and reuses the ordinary native job owner; it never stores RF answers
//! in a reusable operator or manufactures a completed solve on replay.
use super::{API, AntennaProfile, Result, State};
use metaclaw_harp::scene::metamaterial_family::{Family, manifest_for_preset};
use metaclaw_studio::{antenna_presets, model::same_data};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    sync::OnceLock,
    time::Instant,
};

pub(super) const PREFIX: &str = "/api/antenna/live/workspace/metamaterial-family";
const DESCRIPTOR: &str = "metaclaw.metamaterial-prepared-family/1";
const RECORD: &str = "metaclaw.metamaterial-family-request/1";
const RECORD_LIMIT: u64 = 4 * 1024 * 1024;
const HISTORY_LIMIT: usize = 4096;

fn family() -> Result<Family> {
    static MANIFEST: OnceLock<std::result::Result<Value, String>> = OnceLock::new();
    let manifest = MANIFEST.get_or_init(|| {
        let original = antenna_presets::seed(antenna_presets::METAMATERIAL)?;
        manifest_for_preset(&original.scene)
    });
    Ok(Family::from_manifest(
        manifest.as_ref().map_err(Clone::clone)?,
    )?)
}

fn baseline(family: &Family) -> Value {
    json!({"id":"initial","conductor_ids":family.manifest()["baseline_conductor_ids"]})
}

fn descriptor(family: &Family) -> Result<Value> {
    let candidate = baseline(family);
    let request = family.request(&candidate)?;
    let editable: Vec<_> = request["scene"]["conductors"]
        .as_array()
        .ok_or("family conductor catalogue missing")?
        .iter()
        .filter(|v| v["role"] == "design")
        .map(|v| v["id"].clone())
        .collect();
    Ok(json!({"schema":DESCRIPTOR,"available":true,
        "family_id":family.manifest()["family_id"],"label":"Metamaterial antenna · local reduced",
        "scene":request["scene"],"settings":request["settings"],"baseline_candidate":candidate,
        "editable_conductor_ids":editable,"max_changed_tiles":family.manifest()["max_changed_tiles"],
        "execution":{"mode":"reduced","implementation":"hybrid_response","device":"cuda",
            "precision":"FP32 E/H; FP64 local states, factors and spectral accumulators","full_grid_retained":true},
        "accuracy_scope":"Three exact target samples at 2.45, 5.5 and 6.5 GHz. Bounded PEC tile edits of the fixed hollow Metamaterial antenna. Each changed candidate is qualified and every evaluation is freshly propagated; identical candidates may reuse qualification. Inspect its executed mode and qualification. Native admission alone does not establish the stricter family comparison or independent physical convergence.",
        "family_contract":family.description()}))
}

fn key(value: &str) -> bool {
    value.len() == 32
        && value
            .bytes()
            .all(|v| v.is_ascii_digit() || (b'a'..=b'f').contains(&v))
}

fn require_reuse_capability(identity: &Value) -> Result<()> {
    if identity["worker_profile"] != "general_pec_modes"
        || identity["metamaterial_factor_reuse_protocol"] != 1
    {
        return Err("Configured worker lacks Metamaterial preparation reuse protocol1; update that local or remote worker before a family solve".into());
    }
    Ok(())
}

fn require_reuse_result(result: &Value) -> Result<()> {
    if result["evidence"]["actual_mode"] != "hybrid_response"
        || result["fresh_solve_performed"] != true
        || result["dynamic_state_reset"] != true
    {
        return Err(
            "Family result did not execute fresh Reduced mode; native evidence retained".into(),
        );
    }
    let n = result["frequencies_hz"]
        .as_array()
        .ok_or("Family result frequencies absent")?
        .len();
    let rows = result["mode_plan"]["qualification"]["local_preparation"]
        .as_array()
        .filter(|v| !v.is_empty() && v.len() == n)
        .ok_or("Family result lacks per-frequency factor preparation receipts")?;
    for row in rows {
        let reused = row["factor_storage_reused_from_previous_design"]
            .as_bool()
            .ok_or("Family worker result lacks explicit preparation reuse evidence")?;
        let origin = row
            .get("factor_preparation_origin_native_run_id")
            .ok_or("Family worker result lacks factor origin evidence")?;
        if (reused && !origin.as_str().is_some_and(key)) || (!reused && !origin.is_null()) {
            return Err("Family factor origin is inconsistent with declared reuse".into());
        }
    }
    let forwards = result["native_forwards"]
        .as_array()
        .filter(|v| v.len() == n)
        .ok_or("Family result lacks fresh-forward roster")?;
    for row in forwards {
        if row["dynamic_state_reset"] != true
            || row["gpu_fence_verified"] != true
            || row["fresh_solve_counter"]
                .as_u64()
                .zip(row["fresh_solve_counter_before"].as_u64())
                .is_none_or(|(after, before)| after <= before)
        {
            return Err("Family result lacks fresh solve counters, reset or fence".into());
        }
    }
    Ok(())
}

fn safe(path: &Path) -> Result<()> {
    for part in path.ancestors() {
        let meta = fs::symlink_metadata(part)?;
        #[cfg(windows)]
        let linked = {
            use std::os::windows::fs::MetadataExt;
            meta.file_attributes() & 0x400 != 0
        };
        #[cfg(not(windows))]
        let linked = meta.file_type().is_symlink();
        if linked {
            return Err("family storage contains a link or reparse point".into());
        }
    }
    Ok(())
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Reservation {
    schema: String,
    family_id: String,
    client_request_id: String,
    origin: String,
    request: Value,
}

impl Reservation {
    fn validate(&self, family: &Family) -> Result<()> {
        if self.schema != RECORD
            || !key(&self.client_request_id)
            || self.family_id != family.manifest()["family_id"]
            || self.origin.is_empty()
            || self.origin.len() > 2048
            || self.origin.chars().any(char::is_control)
            || !same_data(&self.request, &family.request(&self.request["candidate"])?)
        {
            return Err("family reservation has changed owner, inputs or identity".into());
        }
        Ok(())
    }
    fn tag(&self, mut job: Value) -> Result<Value> {
        metaclaw_studio::model::validate_job(&job, Some(&self.request), None)?;
        if !same_data(&job["settings"], &self.request["settings"]) {
            return Err("family job settings differ from the frozen preparation".into());
        }
        if job["status"] == "succeeded" {
            for candidate in job["candidates"]
                .as_array()
                .ok_or("Family candidates missing")?
            {
                require_reuse_result(&candidate["result"])?;
            }
        }
        job["prepared_family_id"] = json!(self.family_id);
        Ok(job)
    }
}

struct Store {
    directory: PathBuf,
}
struct Owned {
    records: Vec<Reservation>,
    unavailable: Vec<Value>,
}

fn unavailable(id: Option<&str>, code: &str) -> Value {
    // Do not disclose raw parser/I/O errors or paths from an unreadable record.
    json!({"id":id.filter(|v|key(v)),"reason_code":code,"evidence_preserved":true})
}
impl Store {
    fn new(current: &Path, archive: Option<&Path>) -> Result<Self> {
        safe(current)?;
        let current = fs::canonicalize(current)?;
        let base = if let Some(archive) = archive {
            safe(archive)?;
            let base = fs::canonicalize(archive)?;
            let parts: Vec<_> = current
                .strip_prefix(&base)
                .map_err(|_| "family current session is outside archive")?
                .iter()
                .collect();
            if parts.len() != 2
                || parts[1] != "jobs"
                || !parts[0]
                    .to_str()
                    .and_then(|v| v.strip_prefix("session-"))
                    .is_some_and(key)
            {
                return Err("family archive requires an owned installed session".into());
            }
            base
        } else {
            current
        };
        Ok(Self {
            directory: base.join("metamaterial-family-requests"),
        })
    }
    fn path(&self, id: &str) -> Result<PathBuf> {
        if !key(id) {
            return Err("client_request_id must be 32 lowercase hexadecimal characters".into());
        }
        Ok(self.directory.join(format!("{id}.json")))
    }
    fn read(&self, id: &str) -> Result<Option<Reservation>> {
        let path = self.path(id)?;
        if self.directory.exists() {
            safe(&self.directory)?;
        }
        let meta = match fs::symlink_metadata(&path) {
            Ok(meta) => meta,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e.into()),
        };
        safe(&path)?;
        if !meta.is_file() || meta.len() > RECORD_LIMIT {
            return Err("family record size/type refused".into());
        }
        let value: Reservation = serde_json::from_slice(&fs::read(path)?)?;
        if value.client_request_id != id {
            return Err("family record filename identity differs".into());
        }
        Ok(Some(value))
    }
    fn reserve(&self, record: &Reservation) -> Result<()> {
        if let Some(old) = self.read(&record.client_request_id)? {
            if !same_data(&serde_json::to_value(&old)?, &serde_json::to_value(record)?) {
                return Err(
                    "client_request_id already belongs to another family request or origin".into(),
                );
            }
            return Ok(());
        }
        fs::create_dir_all(&self.directory)?;
        safe(&self.directory)?;
        let bytes = serde_json::to_vec(record)?;
        if bytes.len() as u64 > RECORD_LIMIT {
            return Err("family reservation exceeds byte limit".into());
        }
        // An interrupted write remains a refusing tombstone. Never infer a new
        // evaluation from an incomplete record or overwrite a prior owner.
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(self.path(&record.client_request_id)?)?;
        file.write_all(&bytes)?;
        file.sync_all()?;
        Ok(())
    }
    fn owned(&self, origin: &str) -> Result<Owned> {
        if !self.directory.exists() {
            return Ok(Owned {
                records: Vec::new(),
                unavailable: Vec::new(),
            });
        }
        safe(&self.directory)?;
        let mut records = Vec::new();
        let mut unavailable_entries = Vec::new();
        for (index, entry) in fs::read_dir(&self.directory)?.enumerate() {
            if index >= HISTORY_LIMIT {
                return Err("family history exceeds bounded record limit".into());
            }
            let entry = match entry {
                Ok(entry) => entry,
                Err(_) => {
                    unavailable_entries.push(unavailable(None, "record_unreadable"));
                    continue;
                }
            };
            let name = entry.file_name();
            let Some(key) = name
                .to_str()
                .and_then(|v| v.strip_suffix(".json"))
                .filter(|v| self::key(v))
            else {
                unavailable_entries.push(unavailable(None, "record_unreadable"));
                continue;
            };
            let record = match self.read(key) {
                Ok(Some(record)) => record,
                // Owner is not proven: omit identity as well as raw error.
                _ => {
                    unavailable_entries.push(unavailable(None, "record_unreadable"));
                    continue;
                }
            };
            if record.origin == origin {
                records.push(record);
            }
        }
        records.sort_by(|a, b| a.client_request_id.cmp(&b.client_request_id));
        Ok(Owned {
            records,
            unavailable: unavailable_entries,
        })
    }
}

impl State {
    pub(super) fn metamaterial_family_api(
        &mut self,
        path: &str,
        post: bool,
        input: Value,
        origin: &str,
    ) -> Result<Value> {
        let configured =
            self.antenna_profile == AntennaProfile::GeneralPecModes && self.worker.configured();
        if path == PREFIX && !post {
            let value: Result<Value> = if !configured {
                Err("The installed HARP local-mode worker and kernels are not configured".into())
            } else if self.unknown || self.worker.is_closed() || !self.evaluation_capability() {
                Err("HARP evaluator ownership or durable evaluation storage is unavailable".into())
            } else {
                if let Some(identity) = self.worker.ready_identity()
                    && require_reuse_capability(identity).is_err() {
                        return Ok(
                            json!({"schema":DESCRIPTOR,"available":false,"reason":"The selected local or remote worker lacks Metamaterial preparation reuse protocol1. Update the selected worker or choose the current installed local worker."}),
                        );
                    }
                family().and_then(|v| descriptor(&v)).map(|mut v| {
                    v["worker_preflight"] = json!(if self.worker.ready_identity().is_some() {
                        "passed"
                    } else {
                        "required_before_first_solve"
                    });
                    v["worker_capability_required"] =
                        json!({"metamaterial_factor_reuse_protocol":1});
                    v
                })
            };
            return Ok(value.unwrap_or_else(|_|json!({"schema":DESCRIPTOR,"available":false,
                "reason":"The installed family inputs, worker ownership or durable evaluation storage are unavailable; check runtime status"})));
        }
        if !configured {
            return Err("Metamaterial local reduced execution is not configured".into());
        }
        let family = family()?;
        let store = Store::new(&self.root, self.archive_root.as_deref())?;
        if path == format!("{PREFIX}/evaluate") && post {
            let accepted = Instant::now();
            let object = input
                .as_object()
                .ok_or("family evaluation body must be an object")?;
            if object.len() != 3
                || !["client_request_id", "family_id", "candidate"]
                    .iter()
                    .all(|k| object.contains_key(*k))
            {
                return Err(
                    "family evaluation accepts only client_request_id, family_id and candidate"
                        .into(),
                );
            }
            let record = Reservation {
                schema: RECORD.into(),
                family_id: input["family_id"]
                    .as_str()
                    .ok_or("family_id required")?
                    .into(),
                client_request_id: input["client_request_id"]
                    .as_str()
                    .ok_or("client_request_id required")?
                    .into(),
                origin: origin.into(),
                request: family.request(&input["candidate"])?,
            };
            record.validate(&family)?;
            // A conflicting generic reservation must not poison family history.
            let previous = self.evaluation_request_api(
                &format!("{API}/evaluation-requests/{}", record.client_request_id),
                false,
                Value::Null,
                origin,
            )?;
            if previous["found"] == true && !same_data(&previous["request"], &record.request) {
                return Err("client_request_id already belongs to different native inputs".into());
            }
            if previous["found"] != true
                && (self.unknown
                    || self.worker.is_closed()
                    || self.readiness(&record.request)["ready"] != true)
            {
                return Err("Family evaluation is not admitted; no reservation was created".into());
            }
            if previous["found"] != true {
                if self.active.is_some()
                    || self.discovery_busy()
                    || self.external_compute_busy("antenna")
                {
                    return Err(
                        "An active compute owner must finish before family worker preflight".into(),
                    );
                }
                // Listing stays lazy; the first explicit evaluation checks the
                // actual owned handshake before any numerical solve is sent.
                if let Err(e) = self.worker.start() {
                    self.unknown =
                        self.worker.phase() == crate::worker_registry::Phase::CompletionUnknown;
                    return Err(e);
                }
                require_reuse_capability(
                    self.worker
                        .ready_identity()
                        .ok_or("Family worker handshake missing")?,
                )?;
            }
            store.reserve(&record)?;
            let mut request = record.request.clone();
            request["client_request_id"] = json!(record.client_request_id);
            let job =
                self.evaluation_request_api(&format!("{API}/evaluations"), true, request, origin)?;
            if previous["found"] != true && self.active.as_deref() == job["id"].as_str() {
                // Include lazy startup and capability admission in the existing
                // accepted-to-durable timer, rather than moving work off-clock.
                self.active_started = Some(accepted);
            }
            return record.tag(job);
        }
        let history = path == format!("{PREFIX}/jobs") && !post;
        let requested = path.strip_prefix(&format!("{PREFIX}/jobs/"));
        if !history && requested.is_none() {
            return Err("unsupported Metamaterial family route".into());
        }
        let (wanted, cancel) = if let Some(tail) = requested {
            if post {
                let wanted = tail
                    .strip_suffix("/cancel")
                    .ok_or("unsupported family job action")?;
                if !input.is_null() && input != json!({}) {
                    return Err("family cancellation accepts no input fields".into());
                }
                (Some(wanted), true)
            } else {
                (Some(tail), false)
            }
        } else {
            (None, false)
        };
        if wanted.is_some_and(|v| !key(v)) {
            return Err("invalid family job identity".into());
        }
        let mut jobs = Vec::new();
        let mut pending = Vec::new();
        let owned = store.owned(origin)?;
        let mut unavailable_entries = owned.unavailable;
        for record in owned.records {
            if record.validate(&family).is_err() {
                unavailable_entries.push(unavailable(
                    Some(&record.client_request_id),
                    "family_inputs_changed",
                ));
                continue;
            }
            let view = match self.evaluation_request_api(
                &format!("{API}/evaluation-requests/{}", record.client_request_id),
                false,
                Value::Null,
                origin,
            ) {
                Ok(view) => view,
                Err(_) => {
                    unavailable_entries.push(unavailable(
                        Some(&record.client_request_id),
                        "native_record_unavailable",
                    ));
                    continue;
                }
            };
            if view["found"] != true {
                pending.push(
                    json!({"client_request_id":record.client_request_id,"status":"not_dispatched"}),
                );
                continue;
            }
            if !same_data(&view["request"], &record.request) {
                unavailable_entries.push(unavailable(
                    Some(&record.client_request_id),
                    "native_inputs_differ",
                ));
                continue;
            }
            if let Some(wanted) = wanted {
                if view["job_id"] != wanted {
                    continue;
                }
                if cancel {
                    return record.tag(self.api(
                        &format!("{API}/jobs/{wanted}/cancel"),
                        true,
                        Value::Null,
                    )?);
                }
                if !view["job"].is_object() {
                    return Err(
                        "reserved family job completion is unknown; no new solve was submitted"
                            .into(),
                    );
                }
                return record.tag(view["job"].clone());
            }
            if !view["job"].is_object() {
                pending.push(json!({"client_request_id":record.client_request_id,"job_id":view["job_id"],"status":"completion_unknown"}));
                continue;
            }
            let job = match record.tag(view["job"].clone()) {
                Ok(job) => job,
                Err(_) => {
                    unavailable_entries.push(unavailable(
                        Some(&record.client_request_id),
                        "native_job_binding_invalid",
                    ));
                    continue;
                }
            };
            jobs.push(json!({"id":job["id"],"status":job["status"],"candidate_id":job["requested_candidate"]["id"],
                "created_at":job["started_unix_ms"],"prepared_family_id":record.family_id}));
        }
        if wanted.is_some() {
            return Err("family job is absent or belongs to another browser origin".into());
        }
        jobs.sort_by(|a, b| b["created_at"].as_u64().cmp(&a["created_at"].as_u64()));
        Ok(
            json!({"schema":"metaclaw.metamaterial-prepared-jobs/1","family_id":family.manifest()["family_id"],"jobs":jobs,"unresolved_requests":pending,
                "unavailable_entries":unavailable_entries}),
        )
    }
}

#[cfg(test)]
mod tests;
