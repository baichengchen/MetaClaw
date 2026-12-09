//! Leased canonical array transactions. This service owns source revisions only;
//! no solver, extraction, candidate optimization or device readiness is inferred.
mod beam_api;
mod beam_jobs;
/// Persistent imported HFSS projects use a distinct, versioned namespace. They
/// cannot be opened as canonical array projects or acquire a second array writer.
pub mod designer;
use metaclaw_rfdesign::{delivery, project, records::s};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs::{self, File, OpenOptions},
    io::Read,
    path::{Path, PathBuf},
};
pub type Result<T> = std::result::Result<T, String>;
pub fn canonical_project_id(design_id: &str) -> Result<&'static str> {
    match design_id {
        "design_monolithic_on_die" => Ok("rfic_4x4_binary_tx_dev_monolithic_on_die"),
        "design_single_die_aip" => Ok("rfic_4x4_binary_tx_dev_single_die_aip"),
        _ => Err("Unknown canonical RFIC design identity".into()),
    }
}
const MAX_DOCUMENT: u64 = 16 * 1024 * 1024;
const MAX_TOTAL: u64 = 256 * 1024 * 1024;
const MAX_PROJECTS: usize = 64;
const MAX_ENTRIES: usize = 10001;
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub root: PathBuf,
}
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Entry {
    schema: String,
    sequence: usize,
    request: Option<Value>,
    project: Value,
}
struct Current {
    directory: PathBuf,
    sequence: usize,
    project: Value,
}
pub struct Service {
    root: PathBuf,
    namespace_id: String,
    projects: BTreeMap<String, Current>,
    bytes: u64,
    failed: bool,
    beam: Option<beam_jobs::Jobs>,
    closing: bool,
    retained_close: Option<Value>,
    // The thread-owning field must drop before the namespace lease fallback.
    lease: File,
}
fn no_links_before_create(path: &Path) -> Result<()> {
    for a in path.ancestors() {
        match fs::symlink_metadata(a) {
            Ok(_) => return crate::field_view::no_links(a).map_err(|e| e.to_string()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.to_string()),
        }
    }
    Err("RFIC root requires an existing owned ancestor".into())
}
fn read(path: &Path) -> Result<(Entry, u64)> {
    crate::field_view::no_links(path).map_err(|e| e.to_string())?;
    let m = fs::symlink_metadata(path).map_err(|e| e.to_string())?;
    if !m.is_file() || m.len() > MAX_DOCUMENT {
        return Err("RFIC journal entry is not a bounded regular file".into());
    }
    let mut raw = vec![];
    File::open(path)
        .map_err(|e| e.to_string())?
        .take(MAX_DOCUMENT + 1)
        .read_to_end(&mut raw)
        .map_err(|e| e.to_string())?;
    if raw.len() as u64 > MAX_DOCUMENT {
        return Err("RFIC journal entry grew past its bound".into());
    }
    let entry = serde_json::from_slice(&raw).map_err(|e| format!("Invalid RFIC journal: {e}"))?;
    Ok((entry, raw.len() as u64))
}
impl Service {
    pub fn open(config: Config) -> Result<Self> {
        if !config.root.is_absolute() {
            return Err("RFIC root must be absolute".into());
        }
        no_links_before_create(&config.root)?;
        fs::create_dir_all(&config.root).map_err(|e| e.to_string())?;
        crate::field_view::no_links(&config.root).map_err(|e| e.to_string())?;
        let root = fs::canonicalize(config.root).map_err(|e| e.to_string())?;
        let lock = root.join("owner.lock");
        no_links_before_create(&lock)?;
        let lease = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock)
            .map_err(|e| e.to_string())?;
        lease
            .try_lock()
            .map_err(|_| "Another process owns this RFIC source root")?;
        let mut service = Self {
            root,
            namespace_id: String::new(),
            lease,
            projects: BTreeMap::new(),
            bytes: 0,
            failed: false,
            beam: None,
            closing: false,
            retained_close: None,
        };
        let mut dirs = vec![];
        for item in fs::read_dir(&service.root).map_err(|e| e.to_string())? {
            let item = item.map_err(|e| e.to_string())?;
            let name = item.file_name();
            let name = name.to_str().ok_or("Non-text RFIC root entry")?;
            if name == "owner.lock" || name == "namespace.json" || name == "beam-jobs" {
                continue;
            }
            if name.len() != 5
                || !name.starts_with('p')
                || !name[1..].bytes().all(|b| b.is_ascii_digit())
            {
                return Err("Unexpected RFIC root entry; retained for inspection".into());
            }
            crate::field_view::no_links(&item.path()).map_err(|e| e.to_string())?;
            if !item.file_type().map_err(|e| e.to_string())?.is_dir() {
                return Err("RFIC project must be a directory".into());
            }
            dirs.push(item.path());
        }
        dirs.sort();
        if dirs.len() > MAX_PROJECTS {
            return Err("RFIC project allowance exceeded".into());
        }
        for dir in dirs {
            service.load(&dir)?;
        }
        // Validate every pre-existing entry first. Never assign a fresh owner
        // to a corrupt or interrupted historical root.
        if service.root.join("beam-jobs").exists() && !service.root.join("namespace.json").exists()
        {
            return Err(
                "Analytical job history has no existing namespace owner; retained for inspection"
                    .into(),
            );
        }
        service.namespace_id = crate::source_namespace::open(
            &service.root,
            "metaclaw.rust-rfic-source-namespace/1",
            !service.failed,
        )?;
        service.beam = Some(beam_jobs::Jobs::open(
            service.root.join("beam-jobs"),
            service.namespace_id.clone(),
        )?);
        Ok(service)
    }
    fn load(&mut self, dir: &Path) -> Result<()> {
        let mut files = vec![];
        for item in fs::read_dir(dir).map_err(|e| e.to_string())? {
            let item = item.map_err(|e| e.to_string())?;
            let name = item.file_name().to_string_lossy().to_string();
            // A partial file is an unacknowledged interrupted commit, never a
            // reason to promote its contents. Keep it and refuse mutations.
            if name.ends_with(".partial") {
                self.failed = true;
                continue;
            }
            if name.len() != 13
                || !name.ends_with(".json")
                || !name[..8].bytes().all(|b| b.is_ascii_digit())
            {
                return Err("Unexpected RFIC journal entry".into());
            }
            files.push(item.path());
        }
        files.sort();
        if files.is_empty() {
            self.failed = true;
            return Ok(());
        }
        if files.len() > MAX_ENTRIES {
            return Err("RFIC transaction allowance exceeded".into());
        }
        let mut current = None;
        for (index, file) in files.iter().enumerate() {
            if file.file_name().unwrap().to_string_lossy() != format!("{index:08}.json") {
                return Err("RFIC journal sequence is missing or reordered".into());
            }
            let (entry, bytes) = read(file)?;
            self.bytes = self
                .bytes
                .checked_add(bytes)
                .ok_or("RFIC journal size overflow")?;
            if self.bytes > MAX_TOTAL {
                return Err("RFIC source storage allowance exceeded".into());
            }
            if entry.schema != "metaclaw.rust-rfic-source-entry/1" || entry.sequence != index {
                return Err("RFIC journal envelope differs".into());
            }
            if index == 0 {
                if entry.request.is_some() {
                    return Err("Initial RFIC project cannot carry a transaction".into());
                }
                delivery::replay_project(&entry.project).map_err(|e| e.to_string())?;
            } else {
                let prior = current.as_ref().ok_or("Missing RFIC journal predecessor")?;
                let request = entry
                    .request
                    .as_ref()
                    .ok_or("Missing RFIC journal transaction")?;
                let replay =
                    project::apply_transaction(prior, request).map_err(|e| e.to_string())?;
                if replay["status"] != "applied" || replay["project"] != entry.project {
                    return Err("RFIC journal does not replay to its exact saved project".into());
                }
            }
            current = Some(entry.project);
        }
        let project = current.unwrap();
        let id = s(&project["project_id"]).to_string();
        if self.projects.contains_key(&id) {
            return Err("Duplicate RFIC project identity in owned root".into());
        }
        self.projects.insert(
            id,
            Current {
                directory: dir.into(),
                sequence: files.len() - 1,
                project,
            },
        );
        Ok(())
    }
    pub fn capabilities(&self) -> Value {
        json!({"schema":"metaclaw.rust-rfic-source-capabilities/1","namespace_id":self.namespace_id,"available":!self.failed,"architectures":["monolithic_on_die","single_die_aip"],"transaction_schema":"metahz.rfdesign-transaction-result/v1","expected_revision_required":true,"idempotency_supported":true,"operations":metaclaw_rfdesign::operations::DESIGN_OPS.into_iter().filter(|s|*s!="bind_process_geometry").chain(metaclaw_rfdesign::operations::STATE_OPS).collect::<Vec<_>>(),"process_geometry_bindings":false,"retained_evaluation_admission":false,"solver_available":false,"analytical_array_factor":!self.failed,"analytical_busy":self.busy(),"analytical_request_recovery":true,"fabrication_qualified":false})
    }
    /// Original desktop readiness projection, limited to implemented source work.
    pub fn readiness(&self) -> Value {
        let mut capabilities = json!({"edit":{"ready":!self.failed},"export":{"ready":!self.failed},"integrated_cosim":{"available":false,"ready":false,"reason":"Extracted component and finite-array models are not assembled"}});
        for name in [
            "evaluate_word",
            "find_word",
            "cancel",
            "beam_evaluate",
            "beam_search",
            "ado",
            "component_campaign",
            "process_geometry",
            "process_extraction",
            "learning_physical",
            "learning_filter",
            "learning_evaluation",
            "analytical_array_factor",
        ] {
            capabilities[name] = json!({"available":false,"ready":false,"reason":"The array service does not execute this operation"});
        }
        for name in [
            "evaluate_word",
            "find_word",
            "beam_evaluate",
            "beam_search",
            "analytical_array_factor",
            "cancel",
        ] {
            capabilities[name] = json!({"available":!self.failed,"ready":!self.failed && (!self.busy() || name=="cancel"),"reason":if self.busy(){"An analytical controller is active or requires recovery"}else{"Ideal isotropic signed array factor only; no physical RF evidence"}});
        }
        json!({"schema":"metahz.rfic-array-readiness/1","ready":!self.failed,"edit_operations":self.capabilities()["operations"],"designs":self.projects.values().map(|c|json!({"design_id":c.project["design_id"],"architecture":c.project["architecture"],"current_revision_id":c.project["revision"]["design_revision_id"]})).collect::<Vec<_>>(),"capabilities":capabilities,"operating_models":[{"id":"analytical_array_factor","label":"Ideal analytical array factor","available":!self.failed,"ready":!self.failed&&!self.busy(),"evidence_domain":"analytical","physical_rf_evidence":false}],"limitations":["Development geometry is not fabrication-qualified or a physical RF result","Process binding, circuit/EM extraction and physical transmitter optimization remain unavailable"],"physical_rf_qualified":false})
    }
    /// Original project/physical/history envelope. A historical request returns
    /// the first saved snapshot at that design revision, matching original
    /// service setdefault semantics; phase words do not rewrite that snapshot.
    pub fn design(&self, id: &str, revision: Option<&str>) -> Result<Value> {
        let current = self.projects.get(id).ok_or("Unknown RFIC project")?;
        let mut selected = current.project.clone();
        if let Some(revision) = revision {
            let mut found = None;
            let mut prior = None;
            for sequence in 0..=current.sequence {
                let (entry, _) = read(&current.directory.join(format!("{sequence:08}.json")))?;
                if entry.schema != "metaclaw.rust-rfic-source-entry/1" || entry.sequence != sequence
                {
                    return Err("Retained RFIC journal envelope differs".into());
                }
                match prior.as_ref() {
                    None => {
                        if entry.request.is_some() {
                            return Err("Initial RFIC snapshot carries a transaction".into());
                        }
                        delivery::replay_project(&entry.project).map_err(|e| e.to_string())?;
                    }
                    Some(previous) => {
                        let request = entry
                            .request
                            .as_ref()
                            .ok_or("Missing retained RFIC transaction")?;
                        let replay = project::apply_transaction(previous, request)
                            .map_err(|e| e.to_string())?;
                        if replay["status"] != "applied" || replay["project"] != entry.project {
                            return Err("Retained RFIC journal no longer replays exactly".into());
                        }
                    }
                }
                if found.is_none() && entry.project["revision"]["design_revision_id"] == revision {
                    found = Some(entry.project.clone());
                }
                prior = Some(entry.project);
            }
            // An external replacement may itself be valid. Bind the whole
            // reread chain to the current project held under this live lease.
            if prior.as_ref() != Some(&current.project) {
                return Err("Retained RFIC journal differs from the owned current project".into());
            }
            selected = found.ok_or("Unknown retained RFIC design revision")?;
        }
        let physical = project::generate_physical(&selected).map_err(|e| e.to_string())?;
        Ok(
            json!({"project":selected,"physical_model":physical,"history":current.project["history"]}),
        )
    }
    pub fn list(&self) -> Result<Value> {
        Ok(json!(self.projects.values().map(|c|json!({"project_id":c.project["project_id"],"design_id":c.project["design_id"],"architecture":c.project["architecture"],"revision":c.project["revision"],"state_revision":c.project["operating_state"]["state_revision"]})).collect::<Vec<_>>()))
    }
    pub fn get(&self, id: &str) -> Result<Value> {
        self.projects
            .get(id)
            .map(|c| c.project.clone())
            .ok_or("Unknown RFIC project".into())
    }
    pub fn bundle(&self, id: &str) -> Result<Value> {
        delivery::export_bundle(&self.get(id)?).map_err(|e| e.to_string())
    }
    pub fn create(&mut self, architecture: &str, project_id: &str) -> Result<Value> {
        let p =
            project::create_project(architecture, Some(project_id)).map_err(|e| e.to_string())?;
        if let Some(current) = self.projects.get(project_id) {
            if current.project["architecture"] == architecture {
                return Ok(current.project.clone());
            }
            return Err("RFIC project ID already belongs to another architecture".into());
        }
        self.adopt(p)
    }
    pub fn import_source_bundle(&mut self, bundle: &Value) -> Result<Value> {
        let admitted = delivery::reopen_source_bundle(bundle).map_err(|e| e.to_string())?;
        let p = admitted["project"].clone();
        let id = s(&p["project_id"]);
        if let Some(current) = self.projects.get(id) {
            if current.project == p {
                return Ok(current.project.clone());
            }
            return Err(
                "RFIC import cannot replace an existing owned project; reload its current revision"
                    .into(),
            );
        }
        self.adopt(p)
    }
    fn writable(&self) -> Result<()> {
        if self.closing {
            Err("RFIC source owner is closing or closed".into())
        } else if self.failed {
            Err("RFIC source ownership has an unresolved interrupted write; inspect retained journal before mutation".into())
        } else {
            Ok(())
        }
    }
    fn adopt(&mut self, p: Value) -> Result<Value> {
        self.writable()?;
        if self.projects.len() >= MAX_PROJECTS {
            return Err("RFIC project allowance exhausted".into());
        }
        // Project identifiers are data, never Windows path segments (':' is a
        // legal canonical ID). The root lease owns these bounded directory IDs.
        let directory = (0..MAX_PROJECTS)
            .map(|n| self.root.join(format!("p{n:04}")))
            .find(|p| !p.exists())
            .ok_or("RFIC project directory allowance exhausted")?;
        no_links_before_create(&directory)?;
        fs::create_dir(&directory).map_err(|e| e.to_string())?;
        let entry = Entry {
            schema: "metaclaw.rust-rfic-source-entry/1".into(),
            sequence: 0,
            request: None,
            project: p.clone(),
        };
        if let Err(e) = self.commit(&directory, &entry) {
            self.failed = true;
            return Err(e);
        }
        self.projects.insert(
            s(&p["project_id"]).into(),
            Current {
                directory,
                sequence: 0,
                project: p.clone(),
            },
        );
        Ok(p)
    }
    fn commit(&mut self, dir: &Path, entry: &Entry) -> Result<()> {
        let bytes = serde_json::to_vec_pretty(entry)
            .map_err(|e| e.to_string())?
            .len() as u64
            + 1;
        if bytes > MAX_DOCUMENT || self.bytes.saturating_add(bytes) > MAX_TOTAL {
            return Err("RFIC source journal byte allowance exhausted".into());
        }
        crate::field_view::no_links(dir).map_err(|e| e.to_string())?;
        let path = dir.join(format!("{:08}.json", entry.sequence));
        if let Err(e) = crate::atomic_json_new(&path, entry) {
            self.failed = true;
            return Err(format!(
                "RFIC transaction was not acknowledged durable; retained files require reconciliation: {e}"
            ));
        }
        self.bytes += bytes;
        Ok(())
    }
    pub fn transact(&mut self, id: &str, request: &Value) -> Result<Value> {
        self.writable()?;
        let current = self.projects.get(id).ok_or("Unknown RFIC project")?;
        let mut result =
            project::apply_transaction(&current.project, request).map_err(|e| e.to_string())?;
        if ["applied", "replayed"].contains(&s(&result["status"])) {
            result["physical_model"] =
                project::generate_physical(&result["project"]).map_err(|e| e.to_string())?;
        }
        if result["status"] != "applied" {
            return Ok(result);
        }
        let sequence = current.sequence + 1;
        if sequence >= MAX_ENTRIES {
            return Err("RFIC transaction allowance exhausted".into());
        }
        let directory = current.directory.clone();
        let entry = Entry {
            schema: "metaclaw.rust-rfic-source-entry/1".into(),
            sequence,
            request: Some(request.clone()),
            project: result["project"].clone(),
        };
        self.commit(&directory, &entry)?;
        let current = self.projects.get_mut(id).unwrap();
        current.sequence = sequence;
        current.project = entry.project;
        Ok(result)
    }
    pub fn close(mut self) -> Result<Value> {
        self.close_owned()
    }
    /// Keep the service and its namespace lease alive if cooperative close fails.
    pub fn close_owned(&mut self) -> Result<Value> {
        if let Some(receipt) = &self.retained_close {
            return Ok(receipt.clone());
        }
        self.closing = true;
        let analytical = self.close_bounded(std::time::Duration::from_secs(30))?;
        if analytical["cleanup_verified"] != true {
            return Err("RFIC analytical cleanup is unverified; namespace owner retained".into());
        }
        self.lease.unlock().map_err(|e| e.to_string())?;
        let receipt = json!({"schema":"metaclaw.rust-rfic-source-close/1","lease_released":true,"cleanup_verified":analytical["cleanup_verified"],"analytical":analytical,"unresolved_write":self.failed,"native_jobs_started":0});
        self.retained_close = Some(receipt.clone());
        Ok(receipt)
    }
}

#[cfg(test)]
mod close_tests {
    use super::*;
    #[test]
    fn repeated_close_retains_failed_owner_and_preserves_successor_lease() {
        let mut bytes = [0u8; 8];
        getrandom::fill(&mut bytes).unwrap();
        let name = bytes.iter().map(|v| format!("{v:02x}")).collect::<String>();
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tmp/rfic-close-tests").join(name);
        fs::create_dir_all(&root).unwrap();
        let config = Config { root: root.canonicalize().unwrap() };
        let mut first = Service::open(config.clone()).unwrap();
        // Inject an unavailable analytical owner: close must fail while retaining lease.
        let beam = first.beam.take();
        assert!(first.close_owned().is_err());
        assert!(first.close_owned().is_err());
        assert!(first.retained_close.is_none());
        assert!(Service::open(config.clone()).is_err());
        assert!(first.writable().is_err());
        first.beam = beam;
        let receipt = first.close_owned().unwrap();
        assert_eq!(receipt["cleanup_verified"], true);
        assert_eq!(first.close_owned().unwrap(), receipt);
        let mut successor = Service::open(config.clone()).unwrap();
        assert_eq!(first.close_owned().unwrap(), receipt);
        drop(first);
        assert!(Service::open(config).is_err());
        successor.close_owned().unwrap();
        drop(successor);
        fs::remove_dir_all(root).unwrap();
    }
}
