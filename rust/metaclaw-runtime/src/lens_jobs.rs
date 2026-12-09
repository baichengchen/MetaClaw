//! Owned asynchronous lens jobs. Scalar hemisphere and admitted
//! planar families share process ownership; neither claims full-wave fidelity.
//! Call `close` explicitly: handle destruction is not completion evidence.
use crate::lens_process::LensProcess;
use metaclaw_contracts::{ApiError, ErrorCode, hemisphere as contract};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs::{self, OpenOptions},
    io::{Cursor, Read, Write},
    path::{Path, PathBuf},
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

type Result<T> = std::result::Result<T, ApiError>;
type ArtifactBundle = BTreeMap<String, Vec<u8>>;
const MAX_FILE: u64 = 2 * 1024 * 1024;
const MAX_JOBS: usize = 4096;
const MAX_ARCHIVE_SESSIONS: usize = 1024;
const MAX_INVENTORY_ENTRIES: usize = 4 * MAX_JOBS;
const CLOSE_SECONDS: u64 = 5;
const JOB_SCHEMA: &str = "metaclaw.lens-job/1";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    scene: Value,
    action: String,
    solver: String,
    search_mode: String,
    #[serde(default)]
    client_request_id: Option<String>,
}

struct Active {
    id: String,
    owner: LensProcess,
    started: Instant,
    deadline: Duration,
    cancel_at: Option<Instant>,
}

/// A create-new service lease prevents competing owners. An abandoned lease
/// requires explicit operator reconciliation; restart never guesses PID ownership.
pub struct LensJobs {
    root: PathBuf,
    archive: Option<PathBuf>,
    source_binding: Value,
    worker_executable: PathBuf,
    active: Option<Active>,
    counter: u64,
    closed: bool,
    model_selection: Option<crate::lens_model::Selection>,
}

fn error(code: ErrorCode, message: impl Into<String>) -> ApiError {
    ApiError::new(code, message)
}
fn invalid(message: impl Into<String>) -> ApiError {
    ApiError::invalid(message)
}
fn planar(scene: &Value) -> bool {
    scene["schema"] == metaclaw_lens::planar_contract::SCHEMA
}
/// Both procedural radome schemas: v1 for saved jobs, v2 for the current preset.
fn radome(scene: &Value) -> bool {
    scene["schema"] == metaclaw_lens::radome_contract::SCHEMA
        || scene["schema"] == metaclaw_lens::radome_contract::SCHEMA_V2
}
/// Procedural radome capability: the v2 HARP cell-table scene is current; v1
/// scenes remain admitted for saved jobs (`legacy_scene_schemas`).
fn radome_capability() -> Value {
    use metaclaw_lens::{radome, radome_contract as rc, radome_design as rd};
    let mut cap = json!({"supported":true,"scene_schema":rc::SCHEMA_V2,"result_schema":rc::RESULT_SCHEMA_V2,
        "legacy_scene_schemas":[rc::SCHEMA],"legacy_result_schemas":[rc::RESULT_SCHEMA],
        "preset":rc::current_default_scene(),"fidelity_status":"analytical_approximation","full_wave":false,
        "supported_action":"evaluate","max_cells":rc::MAX_CELLS,"artifacts":metaclaw_lens::radome_result::ARTIFACTS,"reason":null});
    match rd::design() {
        Ok(d) => {
            cap["design"] = json!({"id":rd::DESIGN_ID,"revision_utc":d.revision_utc,"status":d.status,
                "cell_count":d.tessellation.cell_count,"ring_count":d.tessellation.rings.len()});
            cap["limitations"] = json!(radome::limitations_v2(d));
        }
        Err(error) => {
            cap["supported"] = json!(false);
            cap["reason"] = json!(error.message);
            cap["limitations"] = json!(radome::LIMITATIONS_V2);
        }
    }
    cap
}
fn valid_action(scene: &Value, action: &str) -> bool {
    if planar(scene) && scene.get("distant_focus").is_some() {
        return action == "distant_focus"
            && scene["distant_focus"]["operation"]
                .as_str()
                .is_some_and(|v| metaclaw_lens::distant::OPERATIONS.contains(&v));
    }
    action == "evaluate" || (radome(scene) || planar(scene)) && action == "optimize"
}
pub(crate) fn valid_solver(scene: &Value, action: &str, solver: &str) -> bool {
    solver == "analytical"
        || (planar(scene)
            && scene.get("distant_focus").is_none()
            && matches!(action, "evaluate" | "optimize")
            && matches!(solver, "pngf" | "hybrid"))
}
fn validate_scene(scene: &Value) -> Result<()> {
    if planar(scene) {
        metaclaw_lens::planar_contract::validate_scene(scene).map(|_| ())
    } else if radome(scene) {
        metaclaw_lens::radome_contract::validate_scene(scene).map(|_| ())
    } else {
        contract::validate_scene(scene)
    }
}
fn memory_limit(scene: &Value) -> Result<u64> {
    scene["optimization"]["max_memory_mb"]
        .as_f64()
        .filter(|v| v.is_finite() && *v >= 16. && *v <= 32768.)
        .map(|v| (v * 1048576.).floor() as u64)
        .ok_or_else(|| invalid("Finite declared process memory limit required"))
}
fn now() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
}
pub(crate) fn utc_iso(milliseconds: u64) -> Result<String> {
    if milliseconds > 253_402_300_799_999 {
        return Err(invalid("Saved timestamp exceeds ISO UTC year range"));
    }
    let seconds = milliseconds / 1000;
    let mut days = seconds / 86400;
    let mut year = 1970u64;
    let leap = |y: u64| y.is_multiple_of(4) && (!y.is_multiple_of(100) || y.is_multiple_of(400));
    while days >= if leap(year) { 366 } else { 365 } {
        days -= if leap(year) { 366 } else { 365 };
        year += 1;
    }
    let months = [
        31,
        if leap(year) { 29 } else { 28 },
        31,
        30,
        31,
        30,
        31,
        31,
        30,
        31,
        30,
        31,
    ];
    let mut month = 0;
    while days >= months[month] {
        days -= months[month];
        month += 1;
    }
    let day_seconds = seconds % 86400;
    Ok(format!(
        "{year:04}-{:02}-{:02}T{:02}:{:02}:{:02}.{:03}Z",
        month + 1,
        days + 1,
        day_seconds / 3600,
        (day_seconds % 3600) / 60,
        day_seconds % 60,
        milliseconds % 1000
    ))
}
fn public_status(status: &Value, input: &Value) -> Result<Value> {
    let mut value = status.clone();
    value["status"] = status["state"].clone();
    value["scene_revision"] = input["scene"]["revision"].clone();
    value["scene_schema"] = input["scene"]["schema"].clone();
    for key in ["action", "solver", "search_mode"] {
        value[key] = input[key].clone();
    }
    if input["client_request_id"].is_string() {
        value["client_request_id"] = input["client_request_id"].clone();
    }
    let created = input["accepted_unix_ms"]
        .as_u64()
        .ok_or_else(|| invalid("Saved acceptance time missing"))?;
    let updated = status["updated_unix_ms"]
        .as_u64()
        .or_else(|| status["finished_unix_ms"].as_u64())
        .or_else(|| status["cancel_requested_unix_ms"].as_u64())
        .unwrap_or(created);
    value["created_at"] = json!(utc_iso(created)?);
    value["updated_at"] = json!(utc_iso(updated)?);
    if status["error"].is_object() {
        value["error_detail"] = status["error"].clone();
        value["error"] = status["error"]["message"].clone();
    }
    value["resources"] = status.get("resources").cloned().unwrap_or(json!({"workspace_estimate_bytes":input["workspace_estimate_bytes"],"workspace_estimate_is_measured_memory":false,"maximum_evaluator_seconds":input["maximum_evaluator_seconds"],"hard_process_memory_limit":true,"job_memory_limit_bytes":input["job_memory_limit_bytes"],"memory_limit_scope":"Windows Job aggregate committed bytes including descendants; not RSS"}));
    Ok(value)
}
fn write(path: &Path, bytes: &[u8], exclusive: bool) -> Result<()> {
    let mut options = OpenOptions::new();
    options.write(true);
    if exclusive {
        options.create_new(true);
    } else {
        options.create(true).truncate(true);
    }
    let mut file = options.open(path)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(())
}
fn save_json(path: &Path, value: &Value) -> Result<()> {
    let temporary = path.with_extension("pending");
    write(
        &temporary,
        &serde_json::to_vec(value).map_err(|e| invalid(e.to_string()))?,
        false,
    )?;
    fs::rename(temporary, path)?;
    Ok(())
}
fn read(path: &Path, base: &Path) -> Result<Vec<u8>> {
    read_limit(path, base, MAX_FILE)
}
fn read_limit(path: &Path, base: &Path, limit: u64) -> Result<Vec<u8>> {
    if fs::symlink_metadata(path)?.file_type().is_symlink()
        || !path.canonicalize()?.starts_with(base)
    {
        return Err(invalid("Saved artifact escapes its owned root"));
    }
    let mut data = Vec::new();
    fs::File::open(path)?
        .take(limit + 1)
        .read_to_end(&mut data)?;
    if data.len() as u64 > limit {
        return Err(invalid("Saved artifact exceeds its size limit"));
    }
    Ok(data)
}
fn json_file(path: &Path, base: &Path) -> Result<Value> {
    serde_json::from_slice(&read(path, base)?).map_err(|e| invalid(e.to_string()))
}
fn valid_id(id: &str) -> bool {
    id.len() == 32 && id.bytes().all(|c| c.is_ascii_hexdigit())
}

fn no_reparse(path: &Path) -> Result<()> {
    // Check intermediate directories as well as the leaf. Windows junctions
    // need the reparse attribute; FileType::is_symlink alone is insufficient.
    for ancestor in path.ancestors() {
        let metadata = fs::symlink_metadata(ancestor)?;
        #[cfg(windows)]
        let linked = {
            use std::os::windows::fs::MetadataExt;
            metadata.file_attributes() & 0x400 != 0
        };
        #[cfg(not(windows))]
        let linked = metadata.file_type().is_symlink();
        if linked {
            return Err(invalid("Lens storage contains a link or reparse point"));
        }
    }
    Ok(())
}

fn owned_directory(path: &Path, anchor: &Path) -> Result<Option<PathBuf>> {
    let metadata = match fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    no_reparse(path)?;
    let canonical = path.canonicalize()?;
    if !metadata.is_dir() || !canonical.starts_with(anchor) {
        return Err(invalid("Lens directory escapes its declared storage"));
    }
    Ok(Some(canonical))
}

/// Only flat jobs and the installed session-<32hex>/jobs/lens/<32hex>
/// layout are inspected. Never recursively walk arbitrary application storage.
struct JobInventory {
    entries: usize,
    sessions: usize,
    jobs: BTreeMap<String, PathBuf>,
}
impl JobInventory {
    fn scan(&mut self, base: &Path, sessions: bool) -> Result<()> {
        for entry in fs::read_dir(base)? {
            self.entries += 1;
            if self.entries > MAX_INVENTORY_ENTRIES {
                return Err(invalid(
                    "Lens storage entry count exceeds bounded inventory",
                ));
            }
            let entry = entry?;
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if valid_id(&name) {
                let dir = owned_directory(&entry.path(), base)?
                    .ok_or_else(|| invalid("Lens job disappeared during inventory"))?;
                if let Some(prior) = self.jobs.get(name.as_ref()) {
                    // The active directory can also be beneath the declared
                    // session archive. Count that exact directory only once.
                    if prior != &dir {
                        return Err(error(
                            ErrorCode::UnknownCompletion,
                            "Duplicate lens run identity in distinct stored jobs; reconciliation required",
                        ));
                    }
                } else {
                    self.jobs.insert(name.into_owned(), dir);
                    if self.jobs.len() > MAX_JOBS {
                        return Err(invalid("Lens saved-job count exceeds bounded inventory"));
                    }
                }
            } else if sessions && name.strip_prefix("session-").is_some_and(valid_id) {
                self.sessions += 1;
                if self.sessions > MAX_ARCHIVE_SESSIONS {
                    return Err(invalid(
                        "Lens archive session count exceeds bounded inventory",
                    ));
                }
                let session = owned_directory(&entry.path(), base)?
                    .ok_or_else(|| invalid("Lens session disappeared during inventory"))?;
                if let Some(jobs) = owned_directory(&session.join("jobs"), base)?
                    && let Some(lens) = owned_directory(&jobs.join("lens"), base)?
                {
                    self.scan(&lens, false)?;
                }
            }
        }
        Ok(())
    }
}

fn stored_job_dirs(root: &Path, archive: Option<&Path>) -> Result<Vec<PathBuf>> {
    let mut inventory = JobInventory {
        entries: 0,
        sessions: 0,
        jobs: BTreeMap::new(),
    };
    inventory.scan(root, false)?;
    if let Some(archive) = archive {
        inventory.scan(archive, true)?;
    }
    Ok(inventory.jobs.into_values().collect())
}

#[cfg(test)]
mod archive_limits {
    use super::*;
    #[test]
    fn aggregate_entries_sessions_and_jobs_are_bounded_before_reading_contents() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tmp")
            .join(format!(
                "lens-inventory-bounds-{}-{}",
                std::process::id(),
                now()
            ));
        fs::create_dir(&root).unwrap();
        let root = root.canonicalize().unwrap();
        let id = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        fs::create_dir(root.join(id)).unwrap();
        let mut entries = JobInventory {
            entries: MAX_INVENTORY_ENTRIES,
            sessions: 0,
            jobs: BTreeMap::new(),
        };
        assert!(
            entries
                .scan(&root, true)
                .unwrap_err()
                .message
                .contains("entry count")
        );
        let jobs = (0..MAX_JOBS)
            .map(|i| (format!("{i:032x}"), root.join(format!("{i:032x}"))))
            .collect();
        let mut count = JobInventory {
            entries: 0,
            sessions: 0,
            jobs,
        };
        assert!(
            count
                .scan(&root, false)
                .unwrap_err()
                .message
                .contains("saved-job count")
        );
        fs::remove_dir(root.join(id)).unwrap();
        fs::create_dir(root.join(format!("session-{id}"))).unwrap();
        let mut sessions = JobInventory {
            entries: 0,
            sessions: MAX_ARCHIVE_SESSIONS,
            jobs: BTreeMap::new(),
        };
        assert!(
            sessions
                .scan(&root, true)
                .unwrap_err()
                .message
                .contains("session count")
        );
        let parent = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tmp")
            .canonicalize()
            .unwrap();
        assert!(root.starts_with(parent));
        fs::remove_dir_all(root).unwrap();
    }
}
fn id() -> Result<String> {
    let mut bytes = [0u8; 16];
    getrandom::fill(&mut bytes).map_err(|e| error(ErrorCode::Io, e.to_string()))?;
    Ok(bytes.iter().map(|b| format!("{b:02x}")).collect())
}
fn job_dirs(base: &Path) -> Result<Vec<PathBuf>> {
    stored_job_dirs(base, None)
}

impl LensJobs {
    pub fn busy(&self) -> bool {
        self.active.is_some()
    }
    pub fn configure_model(
        &mut self,
        selection: Option<crate::lens_model::Selection>,
    ) -> Result<()> {
        if self.active.is_some() || self.closed {
            return Err(invalid(
                "Cannot change model during an active or closed lens session",
            ));
        }
        if let Some(s) = &selection {
            s.validate()?;
        }
        self.model_selection = selection;
        Ok(())
    }
    pub fn configured_capabilities(&self) -> Value {
        let mut caps = Self::capabilities();
        if let Some(s) = &self.model_selection {
            if let Err(error) = s.provider_status() {
                caps["search_modes"]["ado"]["reason"] = json!(error.message);
                caps["search_modes"]["ado"]["selection"] = s.public_context();
                return caps;
            }
            caps["procedural_radome"]["supported_actions"] = json!(["evaluate", "optimize"]);
            caps["procedural_radome"]["ado_search_available"] = json!(true);
            caps["planar"]["supported_actions"] = json!(["evaluate", "optimize"]);
            caps["planar"]["ado_search_available"] = json!(true);
            caps["actions"] = json!(["evaluate", "optimize", "distant_focus"]);
            caps["ado_search_available"] = json!(true);
            caps["search_modes"]["ado"] = json!({"supported":true,"model":s.model,"provider":s.provider,"scene_schema":metaclaw_lens::radome_contract::SCHEMA_V2,"scene_schemas":[metaclaw_lens::radome_contract::SCHEMA_V2,metaclaw_lens::radome_contract::SCHEMA,metaclaw_lens::planar_contract::SCHEMA],"selection":s.public_context(),"reason":"Procedural and planar searches use the explicitly saved model connection. Availability is checked at execution; no download or fallback."});
            for solver in ["pngf", "hybrid"] { caps["solvers"][solver]["actions"] = json!(["evaluate", "optimize"]); }
        }
        caps
    }
    pub fn capabilities() -> Value {
        let mut caps = json!({"schema":"metahz.lens-capabilities/v1","api_version":1,"ready":true,"readiness":"partial","available":true,
            "hemisphere_radome":{"supported":true,"scene_schema":contract::SCHEMA,"result_schema":contract::RESULT_SCHEMA,"preset":contract::default_scene(),"fidelity_status":"analytical_approximation","full_wave":false,"supported_action":"evaluate","reason":null},
            "families":[contract::SCHEMA],"solvers":{"analytical":{"supported":true,"fidelity_status":"analytical_approximation"}},"actions":["evaluate"],
            "search_modes":{"ado":{"supported":false,"evaluate_protocol_supported":true,"reason":"Single-design analytical evaluation only; ADO search is not implemented in this Rust route"}},"ado_search_available":false,"full_wave":false,
            "implementation":"metaclaw-lens Rust","max_active_jobs":1,"max_patches":contract::MAX_PATCHES,
            "hard_process_memory_limit":true,"resource_execution":"owned_windows_job_process",
            "runtime":{"execution":"owned Rust CPU worker","gpu":false,"memory_limit_supported":true,"memory_limit_scope":"Windows Job aggregate committed bytes including descendants; not RSS"},
            "cancel_check_max_patches":65536,"close_wait_seconds":CLOSE_SECONDS,
            "artifacts":contract::ARTIFACTS,"scientific_validation":false,"supports_client_request_id":true,
            "limitations":metaclaw_lens::hemisphere::LIMITATIONS});
        match metaclaw_lens::planar_contract::presets() {
            Ok(mut presets) => {
                caps["default_scene"] = presets["default"].clone();
                presets.as_object_mut().unwrap().remove("default");
                caps["family_examples"] = presets;
                caps["planar"] = json!({"supported":true,"scene_schema":metaclaw_lens::planar_contract::SCHEMA,"result_schema":metaclaw_lens::planar_contract::RESULT_SCHEMA,"families":["dielectric_thickness","dielectric_grin","metal_zone_plate","transmitarray","ideal_phase_sheet"],"supported_action":"evaluate","full_wave":false,"artifacts":crate::lens_planar::ARTIFACTS,"limits":{"lenses":2,"aperture_elements":256,"observation_points":50000},"distant_focus_specialized":false,"reason":null});
            }
            Err(error) => caps["planar"] = json!({"supported":false,"reason":error.message}),
        }
        caps["procedural_radome"] = radome_capability();
        caps["families"] = json!([
            contract::SCHEMA,
            metaclaw_lens::planar_contract::SCHEMA,
            metaclaw_lens::radome_contract::SCHEMA_V2,
            metaclaw_lens::radome_contract::SCHEMA
        ]);
        caps["actions"] = json!(["evaluate", "distant_focus"]);
        caps["planar"]["distant_focus_specialized"] = json!(true);
        caps["planar"]["supported_distant_operations"] = json!(metaclaw_lens::distant::OPERATIONS);
        for solver in ["pngf", "hybrid"] {
            caps["solvers"][solver] = json!({"supported":true,
                "fidelity_status":"experimental_dielectric_discrete_dipole",
                "scene_schema":metaclaw_lens::planar_contract::SCHEMA,"actions":["evaluate"],
                "full_wave":false,"independent_continuum_qualification":false,
                "limitations":"Passive transmissive dielectric volumes only; exact geometry admission; E fields, no copper/H fields or physical full-wave qualification"});
        }
        caps
    }

    pub fn new(_root: PathBuf, _archive: Option<PathBuf>, _source_binding: Value) -> Result<Self> {
        Err(error(
            ErrorCode::Unsupported,
            "An explicit isolated Rust lens worker executable is required; the in-process thread route has been retired",
        ))
    }

    pub fn new_with_worker(
        root: PathBuf,
        archive: Option<PathBuf>,
        source_binding: Value,
        worker_executable: PathBuf,
    ) -> Result<Self> {
        if !worker_executable.is_absolute() || !worker_executable.is_file() {
            return Err(invalid("Missing explicit Rust lens worker executable"));
        }
        let worker_executable = worker_executable.canonicalize()?;
        if !root.is_absolute() || !source_binding.as_object().is_some_and(|x| !x.is_empty()) {
            return Err(invalid(
                "Lens storage must be absolute and source identity must be declared",
            ));
        }
        fs::create_dir_all(&root)?;
        let root = root.canonicalize()?;
        let archive = archive
            .map(|p| {
                if !p.is_absolute() {
                    return Err(invalid("Lens archive must be absolute"));
                }
                p.canonicalize().map_err(Into::into)
            })
            .transpose()?;
        if archive.as_ref().is_some_and(|p| p == &root) {
            return Err(invalid("Active and archive roots must differ"));
        }
        let mut counter = 0;
        for dir in job_dirs(&root)? {
            let input = json_file(&dir.join("input.json"), &root)?;
            counter = counter.max(
                input["dispatch_counter"]
                    .as_u64()
                    .ok_or_else(|| invalid("Missing saved dispatch counter"))?,
            );
        }
        let lease_path = root.join("service.lease");
        let mut lease = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&lease_path)?;
        let lease_bytes = serde_json::to_vec(&json!({"pid":std::process::id(),"created_unix_ms":now(),"source_binding":source_binding})).unwrap();
        if let Err(e) = lease
            .write_all(&lease_bytes)
            .and_then(|()| lease.sync_all())
        {
            drop(lease);
            fs::remove_file(&lease_path).map_err(|cleanup| {
                error(
                    ErrorCode::CleanupFailed,
                    format!("Lease write failed: {e}; owned lease cleanup failed: {cleanup}"),
                )
            })?;
            return Err(e.into());
        }
        drop(lease);
        let service = Self {
            root,
            archive,
            source_binding,
            worker_executable,
            active: None,
            counter,
            closed: false,
            model_selection: None,
        };
        // A normally released lease can contain an interrupted job if the final
        // status write failed. Never treat a retained running marker as a result.
        for dir in job_dirs(&service.root)? {
            let mut status = json_file(&dir.join("status.json"), &service.root)?;
            if matches!(status["state"].as_str(), Some("running" | "cancelling")) {
                status["state"] = json!("interrupted");
                status["completion_known"] = json!(false);
                status["updated_unix_ms"] = json!(now());
                save_json(&dir.join("status.json"), &status)?;
            }
        }
        Ok(service)
    }

    pub fn dispatch(&mut self, request: Value) -> Result<Value> {
        self.poll()?;
        if self.closed {
            return Err(invalid("Lens service is closed"));
        }
        let request: Request =
            serde_json::from_value(request).map_err(|e| invalid(e.to_string()))?;
        if !valid_action(&request.scene, &request.action)
            || !valid_solver(&request.scene, &request.action, &request.solver)
            || request.search_mode != "ado"
        {
            return Err(error(
                ErrorCode::Unsupported,
                "Requested scene, action and solver combination is unsupported; no alternative will be dispatched",
            ));
        }
        validate_scene(&request.scene)?;
        if request.action == "optimize" && self.model_selection.is_none() {
            return Err(invalid("Select an installed local model before ADO search"));
        }
        if let Some(key) = &request.client_request_id {
            if !(32..=128).contains(&key.len()) || !key.bytes().all(|c| c.is_ascii_hexdigit()) {
                return Err(invalid(
                    "client_request_id must contain 32..128 hexadecimal characters",
                ));
            }
            let mut matched = None;
            for dir in self.stored_jobs()? {
                let saved = json_file(&dir.join("input.json"), &dir)?;
                if saved["schema"] != JOB_SCHEMA
                    || saved["run_id"].as_str() != dir.file_name().and_then(|n| n.to_str())
                {
                    return Err(invalid(
                        "Retained lens request identity differs from storage",
                    ));
                }
                if saved["client_request_id"] == *key {
                    if !contract::same_json(&saved["scene"], &request.scene)
                        || saved["action"] != request.action
                        || saved["solver"] != request.solver
                        || saved["search_mode"] != request.search_mode
                    {
                        return Err(invalid(
                            "client_request_id already binds a different complete request",
                        ));
                    }
                    if matched.is_some() {
                        return Err(error(
                            ErrorCode::UnknownCompletion,
                            "More than one retained job binds the client request; reconciliation required",
                        ));
                    }
                    matched = Some(
                        saved["run_id"]
                            .as_str()
                            .filter(|id| valid_id(id))
                            .ok_or_else(|| invalid("Retained request has invalid run identity"))?
                            .to_owned(),
                    );
                }
            }
            if let Some(id) = matched {
                return self.status(&id);
            }
        }
        if self.active.is_some() {
            return Err(error(
                ErrorCode::ResourceUnavailable,
                "One lens job is already active",
            ));
        }
        if planar(&request.scene) && request.action == "optimize" {
            let initial = metaclaw_lens::planar_candidate::compile_candidate(
                &request.scene, None, "search-admission", &mut || Ok(()))?;
            let vars = metaclaw_lens::planar_search::variables(&request.scene, &initial)?;
            let objectives = metaclaw_lens::planar_search::objectives(&request.scene)?;
            let minimum = if request.solver == "hybrid" { 7 } else { 5 };
            if vars.is_empty() || request.scene["optimization"]["max_evaluations"].as_u64().unwrap_or(0) < minimum {
                return Err(invalid("ADO requires an unlocked bounded variable and five evaluations (seven for Hybrid)"));
            }
            if request.solver != "analytical" && objectives.iter().any(|v| v["metric"] == "local_slab_transmission_fraction") {
                return Err(invalid("Local slab transmission is an analytical diagnostic, not solved PNGF transmission efficiency"));
            }
        }
        let mut numerical_admission = Value::Null;
        let (workspace, physical_count) = if request.solver != "analytical" {
            let physical = metaclaw_lens::planar_candidate::compile_candidate(
                &request.scene,
                None,
                "numerical-admission",
                &mut || Ok(()),
            )?;
            numerical_admission =
                metaclaw_lens::pngf_result::preflight(&request.scene, &physical, &mut || Ok(()))?;
            if numerical_admission["admissible"] != true {
                return Err(error(
                    ErrorCode::Unsupported,
                    format!(
                        "PNGF geometry/resource admission refused: {}",
                        numerical_admission["reason"]
                            .as_str()
                            .unwrap_or("explicit admission evidence absent")
                    ),
                ));
            }
            (
                numerical_admission["complete_evaluation_estimate_bytes"]
                    .as_u64()
                    .ok_or_else(|| invalid("Numerical complete workspace estimate absent"))?,
                numerical_admission["voxel_count"].clone(),
            )
        } else if request.action == "distant_focus" {
            let estimate = metaclaw_lens::distant::estimate(&request.scene)?;
            (
                estimate["workspace_bytes"]
                    .as_u64()
                    .ok_or_else(|| invalid("Distant estimate absent"))?,
                Value::Null,
            )
        } else if planar(&request.scene) {
            let estimate = metaclaw_lens::planar_result::estimate_cost(&request.scene)?;
            let bytes = estimate["field_storage_bytes"]
                .as_u64()
                .and_then(|a| {
                    estimate["analytical_chunk_bytes"]
                        .as_u64()
                        .and_then(|b| a.checked_add(b))
                })
                .ok_or_else(|| invalid("Planar workspace estimate overflow"))?;
            (bytes, Value::Null)
        } else if radome(&request.scene) {
            let count = if metaclaw_lens::radome_contract::is_v2(&request.scene) {
                metaclaw_lens::radome_design::CELL_COUNT
            } else {
                request.scene["grid_shape"][0].as_u64().unwrap()
                    * request.scene["grid_shape"][1].as_u64().unwrap()
            };
            // Streaming storage is one (position, complex correction) per cell,
            // bounded to the declared chunk; process commitment is enforced
            // independently by the existing Windows Job owner.
            let chunk = request.scene["solver"]["cell_chunk_size"]
                .as_u64()
                .unwrap()
                .min(count);
            (
                chunk
                    .checked_mul(64)
                    .and_then(|x| x.checked_add(2 * 1024 * 1024))
                    .ok_or_else(|| invalid("Procedural workspace estimate overflow"))?,
                json!(count),
            )
        } else {
            let layout = contract::layout(&request.scene)?;
            (
                (layout.rings as u64)
                    .checked_mul(4096)
                    .and_then(|n| n.checked_add(1024 * 1024))
                    .ok_or_else(|| invalid("Workspace estimate overflow"))?,
                json!(layout.patches),
            )
        };
        if workspace > memory_limit(&request.scene)? {
            return Err(error(
                ErrorCode::ResourceUnavailable,
                "Numerical workspace estimate exceeds declared memory budget",
            ));
        }
        if job_dirs(&self.root)?.len() >= MAX_JOBS {
            return Err(error(
                ErrorCode::ResourceUnavailable,
                "Saved-job limit reached",
            ));
        }
        let id = id()?;
        let dir = self.root.join(&id);
        fs::create_dir(&dir)?;
        self.counter = self
            .counter
            .checked_add(1)
            .ok_or_else(|| invalid("Dispatch counter overflow"))?;
        let mut input = json!({"schema":JOB_SCHEMA,"run_id":id,"scene":request.scene,"action":request.action,"solver":request.solver,"search_mode":"ado","client_request_id":request.client_request_id,
            "dispatch_counter":self.counter,"source_binding":self.source_binding,"accepted_unix_ms":now(),"worker_executable":self.worker_executable,"job_memory_limit_bytes":memory_limit(&request.scene)?,
            "workspace_estimate_bytes":workspace,"workspace_estimate_is_measured_memory":false,
            "physical_patch_count":physical_count,"maximum_evaluator_seconds":request.scene["optimization"]["max_seconds"]});
        if !numerical_admission.is_null() {
            input["numerical_admission"] = numerical_admission;
        }
        if request.action == "optimize" {
            input["model_selection"] = json!(self.model_selection.as_ref().unwrap());
        }
        write(
            &dir.join("input.json"),
            &serde_json::to_vec(&input).unwrap(),
            true,
        )?;
        let status = json!({"schema":JOB_SCHEMA,"run_id":id,"dispatch_counter":self.counter,"state":"running","fresh_solve_started":false,"fresh_solve_count":0,
            "completion_known":false,"accepted_unix_ms":input["accepted_unix_ms"],"source_binding":self.source_binding});
        save_json(&dir.join("status.json"), &status)?;
        let public = public_status(&status, &input)?;
        let memory = memory_limit(&request.scene)?;
        let owner = match LensProcess::spawn(
            &self.worker_executable,
            &[dir.join("input.json").to_string_lossy().into_owned()],
            &dir,
            memory,
        ) {
            Ok(owner) => owner,
            Err(e) => {
                let mut failed = status.clone();
                failed["state"] = json!("failed");
                failed["error"] = serde_json::to_value(&e).unwrap();
                save_json(&dir.join("status.json"), &failed)?;
                return Err(e);
            }
        };
        // Keep the owner before fallible post-spawn persistence. Explicit close
        // will still fence this exact process if the identity journal fails.
        self.active = Some(Active {
            id,
            owner,
            started: Instant::now(),
            deadline: Duration::from_secs_f64(
                request.scene["optimization"]["max_seconds"]
                    .as_f64()
                    .unwrap()
                    + 2.0,
            ),
            cancel_at: None,
        });
        let active = self.active.as_ref().unwrap();
        if let Err(e) = save_json(&dir.join("process.json"), active.owner.identity()) {
            let cleanup = self.close();
            return Err(error(
                ErrorCode::CleanupFailed,
                format!("Worker identity persistence failed: {e}; explicit close: {cleanup:?}"),
            ));
        }
        Ok(public)
    }

    pub fn poll(&mut self) -> Result<()> {
        let Some(active) = self.active.as_mut() else {
            return Ok(());
        };
        let dir = self.root.join(&active.id);
        let path = dir.join("status.json");
        let mut status = json_file(&path, &self.root)?;
        let old = status.clone();
        for (file, key) in [
            ("worker-started.json", "worker_started"),
            ("progress.json", "progress"),
        ] {
            if dir.join(file).is_file() {
                let data = json_file(&dir.join(file), &self.root)?;
                if data["run_id"] != active.id
                    || data["worker_pid"] != active.owner.identity()["pid"]
                    || data["dispatch_counter"] != status["dispatch_counter"]
                {
                    return Err(invalid("Stale native worker progress identity"));
                }
                if key == "worker_started" {
                    status["fresh_solve_started"] = json!(true);
                    status["fresh_solve_count"] = json!(1);
                } else {
                    status[key] = data["progress"].clone();
                }
            }
        }
        if active.started.elapsed() >= active.deadline && active.cancel_at.is_none() {
            save_json(
                &dir.join("cancel.json"),
                &json!({"run_id":active.id,"reason":"parent wall-time bound"}),
            )?;
            active.cancel_at = Some(Instant::now());
            status["state"] = json!("cancelling");
        }
        if active
            .cancel_at
            .is_some_and(|at| at.elapsed() >= Duration::from_secs(3))
            && !active.owner.exited()?
        {
            let receipt = active.owner.terminate_and_wait(Duration::from_secs(2))?;
            status["process_cleanup"] = receipt;
        }
        status["resources"] = active.owner.resources()?;
        if active.owner.exited()? && status["resources"]["active_job_processes"] == 0 {
            let cleanup = active.owner.finish()?;
            status["process_cleanup"] = cleanup.clone();
            status["process_reaped"] = json!(true);
            status["finished_unix_ms"] = json!(now());
            status["completion_known"] = json!(true);
            let terminal = (|| -> Result<Value> {
                let terminal = json_file(&dir.join("worker-terminal.json"), &self.root)?;
                if terminal["run_id"] != active.id
                    || terminal["worker_pid"] != active.owner.identity()["pid"]
                    || terminal["dispatch_counter"] != status["dispatch_counter"]
                {
                    return Err(invalid("Stale native worker terminal identity"));
                }
                if cleanup["exit_code"] != 0 {
                    return Err(error(
                        ErrorCode::NativeFailure,
                        format!("Owned lens worker exited: {}", cleanup["exit_code"]),
                    ));
                }
                if terminal["state"] == "succeeded" {
                    let input = json_file(&dir.join("input.json"), &self.root)?;
                    verify_output(&dir, &input)?;
                } else if !matches!(terminal["state"].as_str(), Some("failed" | "cancelled")) {
                    return Err(invalid("Unknown native worker terminal state"));
                }
                Ok(terminal)
            })();
            match terminal {
                Ok(t) => {
                    status["state"] = t["state"].clone();
                    status["error"] = t["error"].clone();
                    status["outputs_verified"] = json!(t["state"] == "succeeded");
                }
                Err(e) => {
                    status["state"] = json!("failed");
                    status["error"] = serde_json::to_value(e).unwrap();
                }
            }
            // Preserve process closure before any status write can fail.
            self.active.take();
        }
        if status != old {
            status["updated_unix_ms"] = json!(now());
            save_json(&path, &status)?;
        }
        Ok(())
    }

    fn locate(&self, id: &str) -> Result<PathBuf> {
        if !valid_id(id) {
            return Err(invalid("Invalid lens job identity"));
        }
        self.stored_jobs()?
            .into_iter()
            .find(|p| p.file_name().and_then(|n| n.to_str()) == Some(id))
            .ok_or_else(|| invalid("Lens job does not exist in declared storage"))
    }

    fn stored_jobs(&self) -> Result<Vec<PathBuf>> {
        stored_job_dirs(&self.root, self.archive.as_deref())
    }

    pub fn status(&mut self, id: &str) -> Result<Value> {
        self.poll()?;
        let dir = self.locate(id)?;
        let value = json_file(&dir.join("status.json"), &dir.canonicalize()?)?;
        if value["schema"] != JOB_SCHEMA || value["run_id"] != id {
            return Err(invalid("Stale lens status identity"));
        }
        let input = json_file(&dir.join("input.json"), &dir.canonicalize()?)?;
        if input["schema"] != JOB_SCHEMA
            || input["run_id"] != id
            || input["dispatch_counter"] != value["dispatch_counter"]
            || input["source_binding"] != value["source_binding"]
        {
            return Err(invalid("Stale lens input/status identity"));
        }
        let mut public = public_status(&value, &input)?;
        if input["action"] == "optimize" && (radome(&input["scene"]) || planar(&input["scene"])) {
            let name = if radome(&input["scene"]) {
                "radome-checkpoint.yaml"
            } else {
                "best-checkpoint.yaml"
            };
            if dir.join(name).is_file() {
                public["checkpoint_artifacts"] = json!([name]);
            }
            if dir.join("search-progress.json").is_file() {
                let row: Value = serde_json::from_slice(&read_limit(
                    &dir.join("search-progress.json"),
                    &dir.canonicalize()?,
                    8 * 1024 * 1024,
                )?)
                .map_err(|e| invalid(e.to_string()))?;
                if row["run_id"] != id || row["dispatch_counter"] != input["dispatch_counter"] {
                    return Err(invalid("Search progress owner differs"));
                }
                public["search"] = row["search"].clone();
            }
        }
        Ok(public)
    }

    /// Exact accepted input for lost-ack reconciliation, including failed or
    /// cancelled jobs. Reading this endpoint cannot submit numerical work.
    pub fn input(&mut self, id: &str) -> Result<Value> {
        let status = self.status(id)?;
        let dir = self.locate(id)?;
        let input = json_file(&dir.join("input.json"), &dir.canonicalize()?)?;
        if input["schema"] != JOB_SCHEMA
            || input["run_id"] != id
            || input["dispatch_counter"] != status["dispatch_counter"]
            || input["source_binding"] != status["source_binding"]
            || !valid_action(&input["scene"], input["action"].as_str().unwrap_or(""))
            || !valid_solver(
                &input["scene"],
                input["action"].as_str().unwrap_or(""),
                input["solver"].as_str().unwrap_or(""),
            )
            || input["search_mode"] != "ado"
        {
            return Err(invalid("Saved lens input/status binding differs"));
        }
        validate_scene(&input["scene"])?;
        Ok(input)
    }

    pub fn list(&mut self) -> Result<Value> {
        self.poll()?;
        let mut jobs = Vec::new();
        for dir in self.stored_jobs()? {
            let id = dir.file_name().unwrap().to_string_lossy();
            let status = json_file(&dir.join("status.json"), &dir)?;
            if status["schema"] != JOB_SCHEMA || status["run_id"] != id.as_ref() {
                return Err(invalid("Stale lens inventory identity"));
            }
            let input = json_file(&dir.join("input.json"), &dir)?;
            if input["schema"] != JOB_SCHEMA
                || input["run_id"] != id.as_ref()
                || input["dispatch_counter"] != status["dispatch_counter"]
                || input["source_binding"] != status["source_binding"]
            {
                return Err(invalid("Stale lens inventory input identity"));
            }
            jobs.push(public_status(&status, &input)?);
        }
        jobs.sort_by(|a, b| {
            b["accepted_unix_ms"]
                .as_u64()
                .cmp(&a["accepted_unix_ms"].as_u64())
        });
        Ok(
            json!({"jobs":jobs,"active":self.active.as_ref().map(|a| &a.id),"dispatch_counter":self.counter,"closed":self.closed}),
        )
    }

    /// Reopening reads and checks every logical output, including exact numeric
    /// NPZ/CSV values. It never calls the evaluator or advances a counter.
    pub fn reopen(&mut self, id: &str) -> Result<Value> {
        self.reopen_bundle(id).map(|(result, _)| result)
    }

    fn reopen_bundle(&mut self, id: &str) -> Result<(Value, ArtifactBundle)> {
        let status = self.status(id)?;
        if status["state"] != "succeeded"
            || status["outputs_verified"] != true
            || (status["process_reaped"] != true && status["thread_joined"] != true)
        {
            return Err(invalid("Lens job has no verified completed result"));
        }
        let dir = self.locate(id)?;
        let input = json_file(&dir.join("input.json"), &dir.canonicalize()?)?;
        if input["run_id"] != id
            || input["dispatch_counter"] != status["dispatch_counter"]
            || input["source_binding"] != status["source_binding"]
        {
            return Err(invalid("Saved lens input/status binding differs"));
        }
        verify_bundle(&dir, &input)
    }

    pub fn artifact(&mut self, id: &str, name: &str) -> Result<Vec<u8>> {
        if name == "best-checkpoint.yaml" || name.starts_with("checkpoint-fields-") {
            let input = self.input(id)?;
            if !planar(&input["scene"]) || input["action"] != "optimize" {
                return Err(invalid("No planar ADO checkpoint belongs to this job"));
            }
            let (record, pointer, fields) =
                crate::lens_planar::read_checkpoint(&self.locate(id)?, &input)?;
            if name == "best-checkpoint.yaml" {
                return Ok(pointer);
            }
            if record["fields_artifact"] == name {
                return Ok(fields);
            }
            return Err(invalid(
                "Requested checkpoint generation is stale or absent",
            ));
        }
        if name == "radome-checkpoint.yaml" {
            let input = self.input(id)?;
            if !radome(&input["scene"]) || input["action"] != "optimize" {
                return Err(invalid("No procedural ADO checkpoint belongs to this job"));
            }
            let dir = self.locate(id)?.canonicalize()?;
            let bytes = read_limit(&dir.join(name), &dir, 8 * 1024 * 1024)?;
            let value: Value =
                serde_yaml_ng::from_slice(&bytes).map_err(|e| invalid(e.to_string()))?;
            metaclaw_lens::radome_result::validate_checkpoint(&value, id, &input["scene"])?;
            return Ok(bytes);
        }
        if !contract::ARTIFACTS.contains(&name)
            && !crate::lens_planar::ARTIFACTS.contains(&name)
            && name != "trace.yaml"
        {
            return Err(invalid("Unknown lens artifact"));
        }
        let (_, mut bundle) = self.reopen_bundle(id)?;
        // Serve the exact verified buffer, without a second filesystem read.
        bundle
            .remove(name)
            .ok_or_else(|| invalid("Missing verified artifact"))
    }

    pub fn cancel(&mut self, id: &str) -> Result<Value> {
        self.poll()?;
        let Some(active) = self.active.as_mut().filter(|a| a.id == id) else {
            return self.status(id);
        };
        let dir = self.root.join(id);
        let path = dir.join("status.json");
        let mut status = json_file(&path, &self.root)?;
        save_json(
            &dir.join("cancel.json"),
            &json!({"run_id":id,"reason":"user cancellation"}),
        )?;
        active.cancel_at.get_or_insert_with(Instant::now);
        status["state"] = json!("cancelling");
        status["cancel_requested_unix_ms"] = json!(now());
        status["updated_unix_ms"] = status["cancel_requested_unix_ms"].clone();
        save_json(&path, &status)?;
        let input = json_file(&dir.join("input.json"), &self.root)?;
        public_status(&status, &input)
    }

    /// Cooperatively cancel, then force only this private Job if needed. A
    /// status-I/O failure cannot skip process exit and empty-Job verification.
    pub fn close(&mut self) -> Result<Value> {
        if self.closed {
            return Ok(json!({"closed":true,"idempotent":true,"active":false}));
        }
        let started = Instant::now();
        let mut errors = Vec::new();
        let mut cleanup = Value::Null;
        if let Some(active) = self.active.as_mut() {
            if let Err(e) = save_json(
                &self.root.join(&active.id).join("cancel.json"),
                &json!({"run_id":active.id,"reason":"service close"}),
            ) {
                errors.push(e.to_string());
            }
            active.cancel_at.get_or_insert_with(Instant::now);
        }
        while self.active.is_some() {
            if let Err(e) = self.poll()
                && errors.is_empty()
            {
                errors.push(e.to_string());
            }
            // Normal completion belongs to poll(), which persists the terminal
            // job and process receipt together. A child can exit between poll
            // and this block; taking it here would leave a false running job.
            // This fallback is only for a failed status/terminal persistence path.
            if !errors.is_empty()
                && let Some(active) = self.active.as_mut()
            {
                if active.owner.exited()? && active.owner.resources()?["active_job_processes"] == 0
                {
                    cleanup = active.owner.finish()?;
                    self.active.take();
                } else if started.elapsed() >= Duration::from_secs(3) {
                    cleanup = active.owner.terminate_and_wait(Duration::from_secs(2))?;
                    self.active.take();
                }
            }
            if self.active.is_some() {
                thread::sleep(Duration::from_millis(5));
            }
        }
        let receipt = json!({"closed":errors.is_empty(),"idempotent":false,"active":false,"owned_processes_reaped":true,"process_cleanup":cleanup,"errors":errors,"dispatch_counter":self.counter,"elapsed_seconds":started.elapsed().as_secs_f64(),"closed_unix_ms":now()});
        if let Err(e) = save_json(&self.root.join("close.json"), &receipt) {
            errors.push(e.to_string());
        }
        if !errors.is_empty() {
            return Err(error(
                ErrorCode::CleanupFailed,
                format!(
                    "Lens owned process reaped; status/receipt errors: {}",
                    errors.join("; ")
                ),
            ));
        }
        fs::remove_file(self.root.join("service.lease"))?;
        self.closed = true;
        Ok(receipt)
    }
}
impl Drop for LensJobs {
    fn drop(&mut self) {
        if !self.closed {
            let _ = self.close();
        }
    }
}

/// Isolated binary entrypoint. No caller-controlled solver or output path is
/// selected here: all work stays inside the exact accepted job directory.
pub fn worker_run(input_path: &Path) -> Result<()> {
    if !input_path.is_absolute()
        || input_path.file_name().and_then(|x| x.to_str()) != Some("input.json")
    {
        return Err(invalid("Expected absolute owned input.json"));
    }
    let dir = input_path
        .parent()
        .ok_or_else(|| invalid("Missing worker directory"))?
        .canonicalize()?;
    let input = json_file(input_path, &dir)?;
    let run_id = input["run_id"]
        .as_str()
        .filter(|s| valid_id(s))
        .ok_or_else(|| invalid("Invalid worker run identity"))?;
    if dir.file_name().and_then(|s| s.to_str()) != Some(run_id)
        || input["schema"] != JOB_SCHEMA
        || !valid_action(&input["scene"], input["action"].as_str().unwrap_or(""))
        || !valid_solver(
            &input["scene"],
            input["action"].as_str().unwrap_or(""),
            input["solver"].as_str().unwrap_or(""),
        )
        || input["search_mode"] != "ado"
        || input["dispatch_counter"].as_u64().is_none_or(|x| x == 0)
    {
        return Err(invalid("Worker input is not an admitted lens evaluation"));
    }
    let executable = std::env::current_exe()?.canonicalize()?;
    if input["worker_executable"]
        .as_str()
        .is_none_or(|p| Path::new(p).canonicalize().ok().as_ref() != Some(&executable))
    {
        return Err(error(
            ErrorCode::OwnershipMismatch,
            "Actual lens worker executable differs from request",
        ));
    }
    validate_scene(&input["scene"])?;
    let identity = json!({"run_id":run_id,"dispatch_counter":input["dispatch_counter"],"worker_pid":std::process::id(),"worker_executable":executable});
    let outcome = (|| -> Result<()> {
        if planar(&input["scene"]) {
            return crate::lens_planar::run(&dir, &input, &identity);
        }
        if radome(&input["scene"]) {
            crate::lens_radome::run(&dir, &input, &identity)?;
            verify_output(&dir, &input)?;
            return Ok(());
        }
        let candidate = metaclaw_lens::hemisphere::candidate(
            &input["scene"],
            &format!("{run_id}-design"),
            "design",
        )?;
        crate::atomic_json_new(&dir.join("worker-started.json"), &identity)?;
        let mut progress_error = None;
        let mut result = metaclaw_lens::hemisphere::evaluate(
            &input["scene"],
            &candidate,
            true,
            || dir.join("cancel.json").exists(),
            |p| {
                let mut record = identity.clone();
                record["progress"] = serde_json::to_value(p).unwrap();
                if let Err(e) = save_json(&dir.join("progress.json"), &record) {
                    progress_error = Some(e);
                }
            },
        )?;
        if let Some(e) = progress_error {
            return Err(e);
        }
        result["run_id"] = json!(run_id);
        result["requested_solver"] = json!("analytical");
        result["action"] = json!("evaluate");
        result["search_mode"] = json!("ado");
        result["runtime"] = json!({"dispatch_counter":input["dispatch_counter"],"fresh_solve":true,"source_binding":input["source_binding"],"backend":"rust_hemisphere_analytical","worker_pid":std::process::id(),"worker_executable":executable});
        if dir.join("cancel.json").exists() {
            return Err(error(
                ErrorCode::Cancelled,
                "Cancelled before output saving",
            ));
        }
        metaclaw_lens::outputs::save(&dir.join("outputs"), &mut result)?;
        verify_output(&dir, &input)?;
        if dir.join("cancel.json").exists() {
            return Err(error(
                ErrorCode::Cancelled,
                "Cancelled during output saving",
            ));
        }
        Ok(())
    })();
    let mut terminal = identity;
    match outcome {
        Ok(()) => {
            terminal["state"] = json!("succeeded");
        }
        Err(e) => {
            terminal["state"] = json!(if e.code == ErrorCode::Cancelled {
                "cancelled"
            } else {
                "failed"
            });
            terminal["error"] = serde_json::to_value(e).unwrap();
        }
    }
    crate::atomic_json_new(&dir.join("worker-terminal.json"), &terminal)
}

fn verify_output(job: &Path, input: &Value) -> Result<Value> {
    verify_bundle(job, input).map(|(result, _)| result)
}

fn verify_bundle(job: &Path, input: &Value) -> Result<(Value, ArtifactBundle)> {
    if planar(&input["scene"]) {
        return crate::lens_planar::verify_bundle(job, input);
    }
    let base = job.canonicalize()?;
    let out = job.join("outputs");
    if fs::symlink_metadata(&out)?.file_type().is_symlink()
        || !out.canonicalize()?.starts_with(&base)
    {
        return Err(invalid("Lens outputs escape job"));
    }
    let mut bundle = ArtifactBundle::new();
    let names = if radome(&input["scene"]) {
        metaclaw_lens::radome_result::artifacts(input["action"].as_str().unwrap_or(""))
    } else {
        contract::ARTIFACTS.to_vec()
    };
    for name in &names {
        let limit = if names.contains(&"trace.yaml") && ["trace.yaml", "result.yaml"].contains(name)
        {
            8 * 1024 * 1024
        } else {
            MAX_FILE
        };
        bundle.insert(name.to_string(), read_limit(&out.join(name), &base, limit)?);
    }
    let parse = |name: &str| -> Result<Value> {
        serde_yaml_ng::from_slice(&bundle[name]).map_err(|e| invalid(e.to_string()))
    };
    let result = parse("result.yaml")?;
    if radome(&input["scene"]) {
        metaclaw_lens::radome_result::validate_result(
            &result,
            input["run_id"].as_str(),
            Some(&input["scene"]),
        )?;
    } else {
        contract::validate_result(&result, input["run_id"].as_str(), Some(&input["scene"]))?;
    }
    if input["schema"] != JOB_SCHEMA
        || !valid_action(&input["scene"], input["action"].as_str().unwrap_or(""))
        || input["solver"] != "analytical"
        || input["search_mode"] != "ado"
        || result["artifacts"] != json!(names)
        || result["action"] != input["action"]
        || result["search_mode"] != "ado"
        || result["runtime"]["fresh_solve"] != true
        || result["runtime"]["dispatch_counter"] != input["dispatch_counter"]
        || result["runtime"]["source_binding"] != input["source_binding"]
    {
        return Err(invalid("Lens result ownership or logical artifacts differ"));
    }
    for (file, key) in [
        ("scene.yaml", "scene"),
        ("candidate.yaml", "candidate"),
        ("metrics.yaml", "metrics"),
    ] {
        if !contract::same_json(&parse(file)?, &result[key]) {
            return Err(invalid(format!("{file} differs from result")));
        }
    }
    if names.contains(&"trace.yaml")
        && !contract::same_json(&parse("trace.yaml")?, &result["search"])
    {
        return Err(invalid("ADO trace artifact differs from result"));
    }
    verify_fields(&bundle["fields.npz"], &bundle["fields.csv"], &result)?;
    Ok((result, bundle))
}

fn verify_fields(npz: &[u8], csv: &[u8], result: &Value) -> Result<()> {
    let mut archive = zip::ZipArchive::new(Cursor::new(npz)).map_err(|e| invalid(e.to_string()))?;
    if archive.len() != 6 {
        return Err(invalid("Incorrect field array roster"));
    }
    let obs = &result["observation"];
    let points = obs["points_m"].as_array().unwrap();
    let n = points.len();
    for (name, value) in [
        (
            "schema",
            if radome(&result["scene"]) {
                metaclaw_lens::radome_result::FIELDS_SCHEMA
            } else {
                "metahz.lens-hemisphere-fields/v2"
            },
        ),
        ("run_id", result["run_id"].as_str().unwrap()),
        ("candidate_id", result["candidate_id"].as_str().unwrap()),
    ] {
        let bytes: Vec<u8> = value
            .chars()
            .flat_map(|c| (c as u32).to_le_bytes())
            .collect();
        verify_npy(
            &mut archive,
            name,
            &format!("<U{}", value.chars().count()),
            "()",
            &bytes,
        )?;
    }
    let coordinates: Vec<u8> = points
        .iter()
        .flat_map(|p| {
            p.as_array()
                .unwrap()
                .iter()
                .flat_map(|x| x.as_f64().unwrap().to_le_bytes())
        })
        .collect();
    verify_npy(
        &mut archive,
        "points_m",
        "<f8",
        &format!("({n}, 3,)"),
        &coordinates,
    )?;
    for name in ["bare", "lens"] {
        let bytes: Vec<u8> = (0..n)
            .flat_map(|i| {
                [
                    obs[name]["real"][i].as_f64().unwrap(),
                    obs[name]["imag"][i].as_f64().unwrap(),
                ]
                .into_iter()
                .flat_map(f64::to_le_bytes)
            })
            .collect();
        verify_npy(&mut archive, name, "<c16", &format!("({n},)"), &bytes)?;
    }
    let text = std::str::from_utf8(csv).map_err(|_| invalid("Invalid fields CSV encoding"))?;
    let mut lines = text.lines();
    if lines.next() != Some("x_m,y_m,z_m,bare_real,bare_imag,lens_real,lens_imag") {
        return Err(invalid("Invalid fields CSV header"));
    }
    for (i, p) in points.iter().enumerate() {
        let values = lines
            .next()
            .ok_or_else(|| invalid("Missing fields CSV row"))?
            .split(',')
            .map(|s| {
                s.parse::<f64>()
                    .map_err(|_| invalid("Invalid fields CSV number"))
            })
            .collect::<Result<Vec<_>>>()?;
        let expected = [
            p[0].as_f64().unwrap(),
            p[1].as_f64().unwrap(),
            p[2].as_f64().unwrap(),
            obs["bare"]["real"][i].as_f64().unwrap(),
            obs["bare"]["imag"][i].as_f64().unwrap(),
            obs["lens"]["real"][i].as_f64().unwrap(),
            obs["lens"]["imag"][i].as_f64().unwrap(),
        ];
        if values != expected {
            return Err(invalid("Fields CSV numeric values differ"));
        }
    }
    if lines.next().is_some() {
        return Err(invalid("Unexpected fields CSV rows"));
    }
    Ok(())
}

fn verify_npy(
    archive: &mut zip::ZipArchive<Cursor<&[u8]>>,
    name: &str,
    dtype: &str,
    shape: &str,
    expected: &[u8],
) -> Result<()> {
    let mut data = Vec::new();
    archive
        .by_name(&format!("{name}.npy"))
        .map_err(|e| invalid(e.to_string()))?
        .take(MAX_FILE + 1)
        .read_to_end(&mut data)?;
    if data.len() < 10 || data.len() as u64 > MAX_FILE || &data[..8] != b"\x93NUMPY\x01\x00" {
        return Err(invalid("Invalid or oversized NPY field array"));
    }
    let end = 10 + u16::from_le_bytes([data[8], data[9]]) as usize;
    if end > data.len() {
        return Err(invalid("Truncated NPY header"));
    }
    let header = std::str::from_utf8(&data[10..end]).map_err(|_| invalid("Invalid NPY header"))?;
    let expected_header =
        format!("{{'descr': '{dtype}', 'fortran_order': False, 'shape': {shape}, }}");
    if header.trim() != expected_header || &data[end..] != expected {
        return Err(invalid(format!(
            "{name} array dtype, shape, identity or values differ"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod clock_tests {
    use super::*;
    #[test]
    fn utc_timestamp_conversion_keeps_milliseconds_and_leap_day() {
        assert_eq!(utc_iso(0).unwrap(), "1970-01-01T00:00:00.000Z");
        assert_eq!(
            utc_iso(951_827_696_123).unwrap(),
            "2000-02-29T12:34:56.123Z"
        );
        assert_eq!(
            utc_iso(253_402_300_799_999).unwrap(),
            "9999-12-31T23:59:59.999Z"
        );
        assert!(utc_iso(u64::MAX).is_err());
    }
}
