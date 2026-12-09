//! One asynchronous durable discovery controller. The HTTP owner keeps draining
//! its numerical bridge while `poll` joins only an already-finished thread.
use super::{
    Config,
    bridge::{EvaluationBridge, NativeHandle, NativeState, Reconciliation},
    catalogue::{Catalogue, Limits, experiments},
    journal::Journal,
    point_fields,
    provider::{ConfiguredModel, ModelProvider, ModelRequest},
    search_context,
};
use metaclaw_ado::{
    budget::{Change, Event, Kind, State as BudgetState, Status as BudgetStatus},
    command::Command,
    reply,
    scoring::{self, Score},
    selection::{self, CandidateScore, Effect, Effects, Experiment},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File, OpenOptions},
    io::Read,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, TryLockError,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};
type Result<T> = std::result::Result<T, String>;
const SCHEMA: &str = "metaclaw.rust-ado-run/1";
fn journal_created_ms(root: &Path) -> Option<u64> {
    let path = root.join("journal/command.json");
    crate::field_view::no_links(&path).ok()?;
    let metadata = fs::symlink_metadata(path).ok()?;
    if !metadata.is_file() || metadata.file_type().is_symlink() { return None; }
    metadata.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok()?.as_millis().try_into().ok()
}
fn latest_history_run(runs: &[Value]) -> Option<String> {
    // Any missing or tied timestamp makes automatic ordering ambiguous.
    let mut dated = runs.iter().map(|v| Some((v["created_unix_ms"].as_u64()?, v["id"].as_str()?)))
        .collect::<Option<Vec<_>>>()?;
    dated.sort_by_key(|v| v.0);
    let last = dated.last()?;
    if dated.len() > 1 && dated[dated.len()-2].0 == last.0 { return None; }
    Some(last.1.to_owned())
}
// Scene-specific prompt; the previous generic v6 remains retained unchanged.
const SYSTEM: &str = include_str!("prompts/scene_selection_v1.md");
#[cfg(test)]
#[path = "service_tests.rs"]
mod tests;
#[cfg(test)]
pub(crate) fn stopped_channel_resume_fixture(root:&Path, bridge:Box<dyn EvaluationBridge>)->(Service,Value) {
    tests::stopped_channel_resume_fixture(root,bridge)
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Candidate {
    id: String,
    parent: Option<String>,
    experiment: Option<Experiment>,
    conductor_ids: Vec<String>,
    mask_key: String,
    handle: Option<NativeHandle>,
    score: Option<Score>,
    status: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    native_accounting: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    point_field_feedback: Option<point_fields::Summary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    rf_feedback: Option<search_context::RfFeedback>,
}
/// Terminal cancellation is a partial native execution. Progress indices are
/// transient; only the bound, fenced per-forward receipts establish how many
/// forwards completed. An absent roster keeps the entire admission charged.
fn failed_native_work(
    job: &Value,
    input: &Value,
    handle: &NativeHandle,
    admitted: u32,
) -> Result<Option<u32>> {
    if job["id"] != handle.job_id
        || job["scene"] != input["scene"]
        || job["requested_candidate"] != input["candidate"]
        || job["settings"] != input["settings"]
    {
        return Err("Native failure receipt is detached from the charged input".into());
    }
    let cleanup = &job["cleanup"];
    let Some(rows) = cleanup.get("completed_native_forwards") else {
        return Ok(None);
    };
    let rows = rows
        .as_array()
        .ok_or("Terminal forward roster is invalid")?;
    if cleanup["native_run_id"] != handle.job_id
        || cleanup["gpu_fence_verified"] != true
        || cleanup["dynamic_state_reset"] != true
        || rows.len() > admitted as usize
    {
        return Err(
            "Terminal forward roster lacks exact owner, fence, reset or admission bound".into(),
        );
    }
    for (index, row) in rows.iter().enumerate() {
        if row["index"].as_u64() != Some(index as u64)
            || row["native_run_id"] != format!("{}-f{index:04}", handle.job_id)
            || row["execution"] != "completed"
            || row["gpu_fence_verified"] != true
            || row["dynamic_state_reset"] != true
        {
            return Err("Terminal forward roster is unordered, detached or unfenced".into());
        }
    }
    Ok(Some(rows.len() as u32))
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Record {
    schema: String,
    id: String,
    status: String,
    phase: String,
    budget: BudgetState,
    candidates: Vec<Candidate>,
    decisions: Vec<Value>,
    beam: Vec<String>,
    pending: Option<Value>,
    reason: Option<String>,
    round: u32,
    stagnant: u32,
    exhausted: Vec<String>,
    qualification: String,
    field_selection: String,
    provider: Value,
    cleanup: Value,
}
impl Record {
    fn new(id: &str) -> Self {
        Self {
            schema: SCHEMA.into(),
            id: id.into(),
            status: "running".into(),
            phase: "admitting".into(),
            budget: BudgetState::default(),
            candidates: vec![],
            decisions: vec![],
            beam: vec![],
            pending: None,
            reason: None,
            round: 0,
            stagnant: 0,
            exhausted: vec![],
            qualification: "not_performed".into(),
            field_selection: "no_parent_regional_field_evidence".into(),
            provider: Value::Null,
            cleanup: Value::Null,
        }
    }
    fn value(&self) -> Value {
        serde_json::to_value(self).expect("finite admitted record")
    }
}
struct Finished {
    bridge: Box<dyn EvaluationBridge>,
    record: Record,
    model: Box<dyn ModelProvider>,
}
type SharedSnapshot = Arc<Mutex<Arc<Record>>>;
/// Only the controller publishes. HTTP keeps its last complete publication so
/// ordinary progress contention never becomes a failed status request.
struct SnapshotReader {
    shared: SharedSnapshot,
    last: Mutex<Arc<Record>>,
}
impl SnapshotReader {
    fn new(record: &Record) -> Self {
        let initial = Arc::new(record.clone());
        Self {
            shared: Arc::new(Mutex::new(initial.clone())),
            last: Mutex::new(initial),
        }
    }
    fn read(&self) -> Result<Arc<Record>> {
        let latest = match self.shared.try_lock() {
            Ok(record) => Some(record.clone()),
            Err(TryLockError::WouldBlock) => None,
            Err(TryLockError::Poisoned(_)) => {
                return Err(
                    "Discovery publication lock poisoned; ownership must be reconciled".into(),
                );
            }
        };
        let mut last = self
            .last
            .lock()
            .map_err(|_| "Discovery status reader lock poisoned")?;
        if let Some(latest) = latest {
            let previous = std::mem::replace(&mut *last, latest.clone());
            drop(last);
            // The final owner can deallocate a large record; never do that
            // while holding the controller's publication lock.
            drop(previous);
            Ok(latest)
        } else {
            Ok(last.clone())
        }
    }
}
fn publish_snapshot(snapshot: &SharedSnapshot, record: &Record) {
    // Cloning candidate/decision arrays is outside the short pointer swap.
    let next = Arc::new(record.clone());
    if let Ok(mut current) = snapshot.lock() {
        let previous = std::mem::replace(&mut *current, next);
        drop(current);
        drop(previous);
    }
}
struct Active {
    id: String,
    stop: Arc<AtomicBool>,
    pause: Arc<AtomicBool>,
    snapshot: SnapshotReader,
    thread: JoinHandle<Finished>,
}
pub struct Service {
    config: Config,
    model: ConfiguredModel,
    _lease: File,
    bridge: Option<Box<dyn EvaluationBridge>>,
    active: Option<Active>,
    closing: bool,
    closed: bool,
    last_close: Value,
    blocked_owner: Option<String>,
    unresolved_runs: BTreeSet<String>,
    retired_model: Option<Box<dyn ModelProvider>>,
    terminal_records: BTreeMap<String, Record>,
}
fn run_id(id: &str) -> bool {
    id.len() == 32
        && id
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}
fn random_id() -> Result<String> {
    let mut b = [0u8; 16];
    getrandom::fill(&mut b).map_err(|_| "Discovery random identity unavailable")?;
    Ok(b.iter().map(|b| format!("{b:02x}")).collect())
}
fn regular_json(path: &Path, max: u64) -> Result<Value> {
    crate::field_view::no_links(path).map_err(|e| e.to_string())?;
    let m = fs::symlink_metadata(path).map_err(|e| e.to_string())?;
    if !m.is_file() || m.file_type().is_symlink() || m.len() > max {
        return Err("Discovery document is linked, non-regular or oversized".into());
    }
    let mut raw = vec![];
    File::open(path)
        .map_err(|e| e.to_string())?
        .take(max + 1)
        .read_to_end(&mut raw)
        .map_err(|e| e.to_string())?;
    if raw.len() as u64 > max {
        return Err("Discovery document grew past bound".into());
    }
    serde_json::from_slice(&raw).map_err(|_| "Invalid discovery document".into())
}
impl Service {
    pub fn open(config: Config, bridge: Box<dyn EvaluationBridge>) -> Result<Self> {
        config.validate()?;
        let model = ConfiguredModel::from_config(&config)?;
        super::check_before_create(&config.root)?;
        fs::create_dir_all(&config.root).map_err(|e| e.to_string())?;
        crate::field_view::no_links(&config.root).map_err(|e| e.to_string())?;
        let lease_path = config.root.join("service.lock");
        super::check_before_create(&lease_path)?;
        let lease = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(lease_path)
            .map_err(|e| e.to_string())?;
        lease
            .try_lock()
            .map_err(|_| "Another process owns discovery storage")?;
        for path in [config.root.join("campaigns"), config.bridge_root()] {
            super::check_before_create(&path)?;
            fs::create_dir_all(&path).map_err(|e| e.to_string())?;
            crate::field_view::no_links(&path).map_err(|e| e.to_string())?;
        }
        let mut service = Self {
            config,
            model,
            _lease: lease,
            bridge: Some(bridge),
            active: None,
            closing: false,
            closed: false,
            last_close: Value::Null,
            blocked_owner: None,
            unresolved_runs: BTreeSet::new(),
            retired_model: None,
            terminal_records: BTreeMap::new(),
        };
        // A fresh host does not erase a durable campaign's numerical ownership.
        // Reads project previously running controllers as interrupted; none is
        // restarted or resubmitted until an explicit exact-owner recovery.
        for id in service.inventory()? {
            let record = service.status(&id)?;
            if !["completed", "stopped", "failed"]
                .contains(&record["status"].as_str().unwrap_or(""))
            {
                if super::provider_reconciliation::read(&service.path(&id)?, &record)?.is_none() {
                    service.unresolved_runs.insert(id);
                }
            } else if record["phase"] == "closed" && record["cleanup"]["cleanup_verified"] == true {
                // Startup has replayed and verified this immutable terminal journal.
                // Keep it like a run completed in this process. Replaying hundreds
                // of entries on each browser poll would block the HTTP owner and
                // its heartbeat. The service lease excludes another writer;
                // every new host still independently validates the durable journal.
                service.terminal_records.insert(id, serde_json::from_value(record)
                    .map_err(|_| "Invalid verified terminal discovery record")?);
            }
        }
        Ok(service)
    }
    pub fn capabilities(&self) -> Value {
        let context = self.model.public_context();
        json!({"schema":"metaclaw.rust-ado-capabilities/1","available":self.config.enabled&&self.model.name().is_some()&&!self.closing&&self.blocked_owner.is_none()&&self.unresolved_runs.is_empty(),"preset_ids":["metamaterial-antenna"],"search_modes":["ado"],"one_active_campaign":true,"client_request_id_supported":true,"explicit_parent_policy_activation_supported":true,"graceful_pause_supported":true,"topology_discovery_creation_supported":true,"coupled_topology_discovery_creation_supported":true,"execution_policies":["legacy_global_four_family/1",super::parent_policy::REVISION,super::parent_policy::TOPOLOGY_REVISION,super::parent_policy::COUPLED_REVISION],"model_name":self.model.name(),"model_engine":context["engine"],"model_context":context,"rust_inference":false,"point_field_feedback":"exact_parent_target_frequency_vector_peaks_if_observed","field_selection":"no_parent_regional_field_evidence","qualification":"not_performed","native_admission":"existing workspace numerical owner checks every exact request","fresh_evaluation_cost":"complete admitted per-frequency forward count"})
    }
    /// The suite owns persistence of this explicit selection. A running or
    /// unresolved campaign cannot be rebound, including to a model with the
    /// same name on a different endpoint. The legacy profile is independent.
    pub fn uses_saved_model_service(&self) -> bool {
        self.config.model_runtime_config.as_os_str().is_empty()
    }
    pub fn configure_model_service(
        &mut self,
        selection: Option<crate::lens_model::Selection>,
    ) -> Result<()> {
        if !self.config.model_runtime_config.as_os_str().is_empty() {
            return Err(
                "Legacy discovery model profile cannot be replaced by suite selection".into(),
            );
        }
        let mut next = self.config.clone();
        next.model_service = selection;
        let model = ConfiguredModel::from_config(&next)?;
        if model.binding() == self.model.binding() {
            return Ok(());
        }
        self.poll()?;
        if self.closing || self.active_run().is_some() {
            return Err("Discovery model selection is locked by active or unresolved work".into());
        }
        self.model = model;
        self.config = next;
        Ok(())
    }
    #[cfg(test)]
    fn verify_provider_binding(&self, path: &Path) -> Result<()> {
        self.verify_provider_binding_record(path, &[])
    }
    fn verify_provider_binding_record(&self, path: &Path, decisions: &[Value]) -> Result<()> {
        let file = path.join("model-service-binding.json");
        let receipt=super::parent_policy::retained(decisions)?;
        match self.model.binding() {
            Some(binding) => super::parent_policy::verify_binding(&regular_json(&file,16384)?, &binding, receipt.as_ref()),
            None if receipt.is_none() && fs::symlink_metadata(&file)
                .is_err_and(|e| e.kind() == std::io::ErrorKind::NotFound)
                && self.model.name().is_some() => Ok(()),
            _ => Err("Discovery provider unavailable or differs from retained service binding".into()),
        }
    }
    /// Explicit clean-stop activation. No model or numerical dispatch occurs.
    /// Marker is installed before the journal append, so interrupted activation
    /// refuses old and new execution until the exact activation is retried.
    pub fn activate_dual_band_exploration(&mut self, id: &str) -> Result<Value> {
        self.poll()?;
        if !self.config.enabled || self.closing || self.active_run().is_some() {
            return Err("Parent policy activation requires an enabled idle owner".into());
        }
        let path=self.path(id)?;
        let command:Command=serde_json::from_value(regular_json(&path.join("journal/command.json"),8<<20)?)
            .map_err(|_|"Invalid frozen discovery command")?;
        command.validate()?;
        if Some(command.model.name.as_str())!=self.model.name() {return Err("Frozen provider name differs from configured model".into());}
        let mut journal=Journal::open(&path.join("journal"),&command)?;
        let mut record:Record=serde_json::from_value(journal.record().clone()).map_err(|_|"Invalid retained discovery state")?;
        if record.id!=id || record.schema!=SCHEMA || record.budget!=*journal.state() {return Err("Retained discovery projection differs from its journal".into());}
        validate_clean_resume(&journal,&record)?;
        let policy=super::parent_policy::Policy::admit(&command.objective,&command.input["scene"]["targets"],command.search.beam_width as usize)?;
        if policy.catalogue_revision!=super::catalogue::VERSION {return Err("Combined execution policy requires the matching installed catalogue version".into());}
        if let Some(row)=super::parent_policy::retained(&record.decisions)? {
            if serde_json::from_value::<super::parent_policy::Policy>(row["policy"].clone()).map_err(|_|"Invalid retained policy")?!=policy {
                return Err("A different parent policy is already activated".into());
            }
            self.verify_provider_binding_record(&path,&record.decisions)?;
            return Ok(record.value());
        }
        let binding=self.model.binding().ok_or("Parent policy activation requires a bound model service")?;
        let parent_id=record.beam.first().map(String::as_str).or_else(||record.candidates.iter().find(|c|c.status=="evaluated").map(|c|c.id.as_str())).ok_or("Activation requires a measured parent")?;
        let marker=super::parent_policy::activation(&policy,record.round,record.budget.revision,parent_id);
        let saved=regular_json(&path.join("model-service-binding.json"),16384)?;
        let mut base=saved.clone();let prior=base.as_object_mut().ok_or("Invalid provider binding")?.remove("execution_policy");
        if base!=binding || prior.as_ref().is_some_and(|value|value!=&marker) {return Err("Provider binding or incomplete activation differs; refused".into());}
        let backup=path.join("model-service-binding.before-parent-policy.json");
        if backup.exists() {
            if regular_json(&backup,16384)?!=binding {return Err("Original provider-binding preservation differs".into());}
        } else {crate::atomic_json_new(&backup,&binding).map_err(|e|e.to_string())?;}
        let mut marked=binding;marked["execution_policy"]=marker.clone();
        if saved!=marked {
            let temporary=path.join("model-service-binding.parent-policy.pending.json");
            if temporary.exists() {
                if regular_json(&temporary,16384)?!=marked {return Err("Pending activation write differs; refused".into());}
            } else {crate::atomic_json_new(&temporary,&marked).map_err(|e|e.to_string())?;}
            fs::rename(&temporary,path.join("model-service-binding.json")).map_err(|e|e.to_string())?;
        }
        record.decisions.push(marker);
        journal.append(None,record.value())?;
        self.terminal_records.insert(id.into(),record.clone());
        Ok(record.value())
    }
    fn path(&self, id: &str) -> Result<PathBuf> {
        if !run_id(id) {
            return Err(
                "Discovery run identity must be 32 lowercase hexadecimal characters".into(),
            );
        }
        Ok(self.config.root.join("campaigns").join(id))
    }
    pub fn start(&mut self, command: Command) -> Result<Value> {
        let id = random_id()?;
        self.start_with_id(&id, command)
    }
    /// Browser saves this id and exact command before POST. Duplicate creation
    /// returns the same durable run; a conflicting command is refused.
    pub fn start_with_id(&mut self, id: &str, command: Command) -> Result<Value> {
        self.start_with_policy(id,command,None)
    }
    /// New campaign only. The explicit route freezes the policy before model
    /// startup; it cannot reactivate or reinterpret a historical campaign.
    pub fn start_dual_wifi_topology(&mut self,id:&str,command:Command)->Result<Value> {
        self.start_with_policy(id,command,Some(super::parent_policy::TOPOLOGY_REVISION))
    }
    pub fn start_coupled_topology(&mut self,id:&str,command:Command)->Result<Value> {
        self.start_with_policy(id,command,Some(super::parent_policy::COUPLED_REVISION))
    }
    fn start_with_policy(&mut self,id:&str,command:Command,revision:Option<&str>)->Result<Value> {
        let clock=Instant::now();
        self.poll()?;
        command.validate()?;
        let path = self.path(id)?;
        if path.exists() {
            let original: Command =
                serde_json::from_value(regular_json(&path.join("journal/command.json"), 8 << 20)?)
                    .map_err(|_| "Invalid frozen discovery command")?;
            if original != command {
                return Err("Discovery request ID is bound to another exact command".into());
            }
            let saved=self.status(id)?;
            let rows:Vec<Value>=serde_json::from_value(saved["decisions"].clone()).map_err(|_|"Invalid retained decisions")?;
            let retained=super::parent_policy::retained(&rows)?;
            let marked=retained.as_ref().and_then(|v|v["policy"]["revision"].as_str()).filter(|r|*r!=super::parent_policy::REVISION);
            if revision!=marked {return Err("Discovery request ID is bound to a different execution policy".into());}
            return Ok(saved);
        }
        if !self.config.enabled || self.closing {
            return Err("Discovery service is disabled or closing".into());
        }
        if self.active_run().is_some() {
            return Err("One discovery campaign is already active".into());
        }
        if Some(command.model.name.as_str()) != self.model.name() {
            return Err(
                "Discovery command model differs from configured provider; substitution refused"
                    .into(),
            );
        }
        if self.inventory()?.len() >= self.config.max_campaigns {
            return Err("Discovery retained campaign allowance exhausted".into());
        }
        let policy=if let Some(revision)=revision {
            let coupled=revision==super::parent_policy::COUPLED_REVISION;
            let p=if coupled {super::parent_policy::Policy::admit_coupled(&command.objective,&command.input["scene"]["targets"],command.search.beam_width as usize)?}
                else{super::parent_policy::Policy::admit_topology(&command.objective,&command.input["scene"]["targets"],command.search.beam_width as usize)?};
            let ids:Vec<String>=serde_json::from_value(command.input["candidate"]["conductor_ids"].clone()).map_err(|_|"Initial design IDs invalid")?;
            let catalogue=Catalogue::from_input(&command.input)?;
            let limits=Limits{max_items:command.search.max_experiments_per_parent as usize,max_run:10,families:p.catalogue_families.clone(),..Limits::default()};
            if coupled {catalogue.build_coupled(&ids,&limits)?;}else{catalogue.build_topology(&ids,&limits)?;}
            if self.model.binding().is_none(){return Err("Topology discovery requires a version-bound model service".into());}
            Some(p)
        }else{None};
        let marker=policy.as_ref().map(|p|{let mut v=super::parent_policy::activation(p,0,0,"c000000");v["source"]=json!(if p.coupled(){"explicit_new_campaign_coupled_topology_route"}else{"explicit_new_campaign_topology_route"});v});
        super::check_before_create(&path)?;
        fs::create_dir(&path).map_err(|e| e.to_string())?;
        if let Some(mut binding) = self.model.binding() {
            if let Some(marker)=&marker {binding["execution_policy"]=marker.clone();}
            crate::atomic_json_new(&path.join("model-service-binding.json"), &binding)
                .map_err(|e| e.to_string())?;
        }
        let mut journal = Journal::open(&path.join("journal"), &command)?;
        let mut record = Record::new(id);
        if let Some(marker)=marker {record.decisions.push(marker);}
        journal.append(None, record.value())?;
        self.launch(path, journal, record, false, clock)
    }
    fn launch(
        &mut self,
        path: PathBuf,
        journal: Journal,
        record: Record,
        recover: bool,
        clock: Instant,
    ) -> Result<Value> {
        let model = self
            .model
            .clone()
            .create(path.join(format!("model-stderr-{}.log", journal.sequence())))?;
        let bridge = self
            .bridge
            .take()
            .ok_or("Discovery numerical bridge unavailable")?;
        let stop = Arc::new(AtomicBool::new(false));
        let snapshot = SnapshotReader::new(&record);
        let signal = stop.clone();
        let pause = Arc::new(AtomicBool::new(false));
        let pause_signal = pause.clone();
        let shared = snapshot.shared.clone();
        let id = record.id.clone();
        let immediate = record.value();
        let thread = thread::spawn(move || {
            let handles = ControllerHandles { stop: signal, pause: pause_signal, snapshot: shared };
            controller_with_pause(journal, record, bridge, model, handles, recover, clock)
        });
        self.terminal_records.remove(&id);
        self.active = Some(Active {
            id,
            stop,
            pause,
            snapshot,
            thread,
        });
        Ok(immediate)
    }
    /// Explicit recovery reconciles the original charged request. It never
    /// resubmits an uncertain or proven never-started native request by itself.
    pub fn recover(&mut self, id: &str) -> Result<Value> {
        self.poll()?;
        if self.active.is_some()
            || self.blocked_owner.is_some()
            || self.closing
            || !self.config.enabled
        {
            return Err("Discovery owner is active or closing".into());
        }
        let path = self.path(id)?;
        let command: Command =
            serde_json::from_value(regular_json(&path.join("journal/command.json"), 8 << 20)?)
                .map_err(|_| "Invalid frozen discovery command")?;
        if Some(command.model.name.as_str()) != self.model.name() {
            return Err("Frozen provider name differs from configured model".into());
        }
        let journal = Journal::open(&path.join("journal"), &command)?;
        let mut record: Record = serde_json::from_value(journal.record().clone())
            .map_err(|_| "Invalid retained discovery state")?;
        if record.schema != SCHEMA || record.id != id || record.budget != *journal.state() {
            return Err("Retained discovery projection differs from its journal".into());
        }
        self.verify_provider_binding_record(&path,&record.decisions)?;
        if !["running", "interrupted"].contains(&record.status.as_str()) {
            return Ok(record.value());
        }
        if record.cleanup["cleanup_verified"] != true {
            if let Some(terminal) = self.terminal_records.get(id)
                && terminal.cleanup["cleanup_verified"] == true
                    && record.budget.pending.as_ref().is_some_and(|p| {
                        matches!(p.operation.kind, Kind::Evaluation | Kind::Verification)
                    })
                {
                    record.cleanup = terminal.cleanup.clone();
                }
            if record.cleanup["cleanup_verified"] != true
                && let Some(receipt) = super::recovery_receipt::read(
                    &self.config.root,
                    &path,
                    id,
                    journal.sequence(),
                    &record.budget,
                )? {
                    record.cleanup = receipt;
                }
        }
        self.launch(path, journal, record, true, Instant::now())
    }
    /// Explicitly continue only a clean stopped campaign. This is distinct from
    /// recovery of an interrupted request and never resets its frozen budget.
    pub fn resume(&mut self, id: &str) -> Result<Value> {
        let started = Instant::now();
        self.poll()?;
        if self.closing || !self.config.enabled {
            return Err("Resume requires an enabled idle discovery owner".into());
        }
        if self.active.as_ref().is_some_and(|active| active.id == id) {
            return self.status(id);
        }
        if self.active_run().is_some() || self.closing || !self.config.enabled || self.bridge.is_none() {
            return Err("Resume requires an enabled idle discovery owner".into());
        }
        let path = self.path(id)?;
        let command: Command = serde_json::from_value(regular_json(&path.join("journal/command.json"), 8 << 20)?)
            .map_err(|_| "Invalid frozen discovery command")?;
        command.validate()?;
        if Some(command.model.name.as_str()) != self.model.name() {
            return Err("Frozen provider name differs from configured model".into());
        }
        let mut journal = Journal::open(&path.join("journal"), &command)?;
        let mut record: Record = serde_json::from_value(journal.record().clone())
            .map_err(|_| "Invalid retained discovery state")?;
        if record.id != id || record.schema != SCHEMA || record.budget != *journal.state() {
            return Err("Retained discovery projection differs from its journal".into());
        }
        self.verify_provider_binding_record(&path,&record.decisions)?;
        // ChannelBridge is drained by this HTTP owner. Never wait on it here:
        // queue the durable same-ID intent, then admit on the controller thread.
        prepare_clean_resume(&mut journal, &mut record)?;
        self.launch(path, journal, record, true, started)
    }
    fn inventory(&self) -> Result<Vec<String>> {
        let mut out = vec![];
        crate::field_view::no_links(&self.config.root.join("campaigns"))
            .map_err(|e| e.to_string())?;
        for entry in fs::read_dir(self.config.root.join("campaigns")).map_err(|e| e.to_string())? {
            let entry = entry.map_err(|e| e.to_string())?;
            let id = entry
                .file_name()
                .to_str()
                .ok_or("Nontext discovery inventory")?
                .to_owned();
            let kind = entry.file_type().map_err(|e| e.to_string())?;
            if !run_id(&id) || !kind.is_dir() || kind.is_symlink() {
                return Err("Unexpected or linked discovery inventory".into());
            }
            crate::field_view::no_links(&entry.path()).map_err(|e| e.to_string())?;
            out.push(id);
            if out.len() > self.config.max_campaigns {
                return Err("Discovery inventory exceeds configured allowance".into());
            }
        }
        out.sort();
        Ok(out)
    }
    /// Exact durable input used by the browser to reconcile its saved request.
    /// Reading it never starts a controller, model or native evaluation.
    pub fn input(&self, id: &str) -> Result<Value> {
        let path = self.path(id)?;
        let command: Command =
            serde_json::from_value(regular_json(&path.join("journal/command.json"), 8 << 20)?)
                .map_err(|_| "Invalid frozen discovery command")?;
        command.validate()?;
        Ok(json!({"id":id,"command":command}))
    }
    pub fn status(&self, id: &str) -> Result<Value> {
        let path = self.path(id)?;
        if let Some(active) = &self.active
            && active.id == id
        {
            // Serialization runs after all publication locks have been released.
            return Ok(active.snapshot.read()?.value());
        }
        if let Some(record) = self.terminal_records.get(id) {
            return Ok(record.value());
        }
        let command: Command =
            serde_json::from_value(regular_json(&path.join("journal/command.json"), 8 << 20)?)
                .map_err(|_| "Invalid frozen discovery command")?;
        let journal = Journal::open(&path.join("journal"), &command)?;
        let mut record: Record = serde_json::from_value(journal.record().clone())
            .map_err(|_| "Invalid retained discovery state")?;
        if record.id != id || record.schema != SCHEMA || record.budget != *journal.state() {
            return Err("Discovery projection differs from its owning journal".into());
        }
        if record.status == "running" {
            record.status = "interrupted".into();
            record.reason=Some("Previous controller ended; explicit recovery must reconcile the exact pending request".into());
        }
        journal.close()?;
        Ok(record.value())
    }
    pub fn history(&self) -> Result<Value> {
        let runs = self
            .inventory()?
            .iter()
            .map(|id| self.status(id).map(|v| {
                // Storage chronology only, not a solver start/finish timestamp.
                // Reads never rewrite journals or infer chronology from UUIDs.
                let created = journal_created_ms(&self.config.root.join("campaigns").join(id));
                json!({"id":v["id"],"status":v["status"],"phase":v["phase"],"round":v["round"],"beam":v["beam"],"budget":{"design_evaluations":v["budget"]["design_evaluations"],"native_forwards":v["budget"]["native_forwards"],"model_calls":v["budget"]["model_calls"]},"reason":v["reason"],"qualification":v["qualification"],"created_unix_ms":created,"timestamp_source":"owned_command_file_modified_time"})
            }))
            .collect::<Result<Vec<_>>>()?;
        let latest = latest_history_run(&runs);
        let active = self.active.as_ref().map(|a| a.id.as_str());
        Ok(json!({"schema":"metaclaw.rust-ado-history/1","runs":runs,"active_run_id":active,"latest_run_id":latest,"new_evaluations_started":0}))
    }
    /// Pause schedules no new work. A selected-service request keeps its
    /// admitted deadline (at most 120 s); unlike hard stop its socket stays open
    /// for a terminal receipt. Native work uses the existing cancel/fence path.
    pub fn request_pause(&mut self, id: &str) -> Result<Value> {
        self.path(id)?;
        if let Some(active) = &self.active && active.id == id {
            active.pause.store(true, Ordering::Release);
            return Ok(json!({"id":id,"pause_requested":true,"completion_verified":false,
                "model_request_drain_seconds_max":120,"native_cleanup":"existing_bounded_cancel_and_fence",
                "hard_stop_requested":active.stop.load(Ordering::Acquire)}));
        }
        self.status(id)
    }
    pub fn request_stop(&mut self, id: &str) -> Result<Value> {
        self.path(id)?;
        if let Some(active) = &self.active
            && active.id == id
        {
            active.stop.store(true, Ordering::Release);
            return Ok(json!({"id":id,"stop_requested":true,"completion_verified":false}));
        }
        self.status(id)
    }
    /// Settle only the legacy rejected local model request. Original scientific
    /// results, budget and failed cleanup projection remain immutable evidence.
    pub fn reconcile_provider_rejection(&mut self, id: &str) -> Result<Value> {
        self.poll()?;
        if self.active.is_some() || self.closing {
            return Err("Provider reconciliation requires an idle controller".into());
        }
        let record=self.status(id)?;
        let receipt=super::provider_reconciliation::reconcile(&self.path(id)?, &record)?;
        self.unresolved_runs.remove(id);
        if self.blocked_owner.as_deref()==Some(id) {
            self.blocked_owner=None;
            self.retired_model=None;
        }
        self.last_close=json!({"cleanup_verified":true,"reconciliation_run_id":id,"reconciliation":receipt["evidence"],"original_failed_receipt_retained":true});
        Ok(receipt)
    }
    /// Explicit attested cancellation recovery. Retain the failed journal and
    /// admitted work; append a stopped projection only after proof validates.
    pub fn reconcile_provider_cancellation(&mut self, id: &str) -> Result<Value> {
        self.poll()?;
        if !self.config.enabled || self.active.is_some() || self.closing {
            return Err("Cancellation reconciliation requires an enabled idle controller".into());
        }
        let path=self.path(id)?;
        let command:Command=serde_json::from_value(regular_json(&path.join("journal/command.json"),8<<20)?)
            .map_err(|_|"Invalid frozen discovery command")?;
        command.validate()?;
        let mut journal=Journal::open(&path.join("journal"),&command)?;
        let record:Record=serde_json::from_value(journal.record().clone()).map_err(|_|"Invalid retained discovery record")?;
        if record.schema!=SCHEMA || record.id!=id || record.budget!=*journal.state()
            || record.pending.is_some() || record.budget.pending.is_some() || record.budget.status!=BudgetStatus::Ready {
            return Err("Cancellation reconciliation requires the exact settled journal owner".into());
        }
        self.verify_provider_binding_record(&path,&record.decisions)?;
        let binding=self.model.binding().ok_or("Cancellation reconciliation requires the frozen external service binding")?;
        let receipt=match super::provider_cancellation::read(&path,&record.value(),&binding)? {
            Some(receipt)=>receipt,
            None=>super::provider_cancellation::reconcile(&path,&record.value(),&binding)?,
        };
        let recovered=if record.status=="stopped" {record.clone()} else {
            let recovered:Record=serde_json::from_value(super::provider_cancellation::recovered_record(&record.value(),&receipt)?)
                .map_err(|_|"Invalid reconciled discovery projection")?;
            if recovered.id!=record.id || recovered.schema!=record.schema || recovered.budget!=record.budget
                || serde_json::to_value(&recovered.candidates).map_err(|e|e.to_string())?!=serde_json::to_value(&record.candidates).map_err(|e|e.to_string())?
                || recovered.beam!=record.beam || recovered.round!=record.round || recovered.stagnant!=record.stagnant
                || recovered.exhausted!=record.exhausted || recovered.decisions.len()!=record.decisions.len()+1
                || recovered.decisions[..record.decisions.len()]!=record.decisions[..] {
                return Err("Cancellation recovery altered retained numerical work or budget".into());
            }
            journal.append(None,recovered.value())?;
            recovered
        };
        if recovered.status!="stopped" || recovered.cleanup["cleanup_verified"]!=true {
            return Err("Cancellation attestation did not produce a clean stopped state".into());
        }
        self.terminal_records.insert(id.into(),recovered.clone());
        self.unresolved_runs.remove(id);
        if self.blocked_owner.as_deref()==Some(id) {self.blocked_owner=None;self.retired_model=None;}
        self.last_close=json!({"cleanup_verified":self.unresolved_runs.is_empty()&&self.blocked_owner.is_none(),
            "reconciliation_run_id":id,"cancellation_receipt":super::provider_cancellation::receipt_name(&recovered.value())?,"cancellation_attestation":receipt["evidence"],"original_failed_receipt_retained":true});
        Ok(recovered.value())
    }
    /// Local immutable evidence only: never calls the queued native bridge from
    /// the HTTP owner. A separate fresh admission is still required by resume.
    pub fn settle_native_failure(&mut self,id:&str)->Result<Value>{
        self.poll()?;
        if !self.config.enabled||self.active.is_some()||self.closing {return Err("Native settlement requires an enabled idle controller".into());}
        let path=self.path(id)?;
        let command:Command=serde_json::from_value(regular_json(&path.join("journal/command.json"),8<<20)?).map_err(|_|"Invalid frozen command")?;
        let mut journal=Journal::open(&path.join("journal"),&command)?;
        let record:Record=serde_json::from_value(journal.record().clone()).map_err(|_|"Invalid native settlement record")?;
        if record.id!=id||record.schema!=SCHEMA||record.budget!=*journal.state(){return Err("Native settlement journal owner differs".into());}
        self.verify_provider_binding_record(&path,&record.decisions)?;
        let receipt=super::native_failure::load_or_create(&path,&record.value())?;
        let original:Record=serde_json::from_value(receipt["original_record"].clone()).map_err(|_|"Invalid original failed record")?;
        let request=original.budget.pending.as_ref().ok_or("Original pending request absent")?.operation.request_id.clone();
        let event=Event{expected_revision:original.budget.revision,change:Change::SettleFailed{request_id:request,evidence_id:super::native_failure::receipt_name(&original.value())?}};
        let (next,dispatch)=original.budget.fold(&command.budget,&event)?;
        if dispatch.is_some(){return Err("Failure settlement must never dispatch".into());}
        let recovered:Record=serde_json::from_value(super::native_failure::recovered_record(&receipt,&next)?).map_err(|_|"Invalid settled projection")?;
        if record.status=="stopped" {
            if record.value()!=recovered.value(){return Err("Stopped state is not this exact settled projection".into());}
        } else {
            if record.value()!=original.value(){return Err("Failed state changed after settlement evidence was captured".into());}
            journal.append(Some(event),recovered.value())?;
        }
        self.terminal_records.insert(id.into(),recovered.clone());self.unresolved_runs.remove(id);
        if self.blocked_owner.as_deref()==Some(id){self.blocked_owner=None;self.retired_model=None;}
        self.last_close=json!({"cleanup_verified":self.blocked_owner.is_none()&&self.unresolved_runs.is_empty(),"provider":recovered.cleanup,"native_failure_settlement":super::native_failure::receipt_name(&recovered.value())?,"gpu_fence_verified":false,"device_health_verified":false,"fresh_resource_admission_required":true});
        Ok(recovered.value())
    }
    pub(crate) fn settled_native_failure(&mut self,id:&str)->Result<Value>{
        self.poll()?;
        if self.active.is_some(){return Err("An active controller cannot retire a failed worker".into());}
        let record=self.status(id)?;
        if record["status"]!="stopped"{return Err("Settle the exact failed native request before retiring its worker".into());}
        let receipt=super::native_failure::load_or_create(&self.path(id)?,&record)?;
        let budget:BudgetState=serde_json::from_value(record["budget"].clone()).map_err(|_|"Invalid settled budget")?;
        if record!=super::native_failure::recovered_record(&receipt,&budget)?{return Err("Worker retirement requires the unchanged settled projection".into());}
        Ok(receipt)
    }
    pub fn poll(&mut self) -> Result<()> {
        if self.active.as_ref().is_some_and(|a| a.thread.is_finished()) {
            let active = self.active.take().unwrap();
            let id = active.id.clone();
            let finished = match active.thread.join() {
                Ok(finished) => finished,
                Err(_) => {
                    self.blocked_owner = Some(id);
                    self.last_close = json!({"cleanup_verified":false,"reason":"Discovery controller panicked outside cleanup; ownership must be reconciled"});
                    return Err(
                        "Discovery controller panicked; ownership must be reconciled".into(),
                    );
                }
            };
            if !["completed", "stopped", "failed"].contains(&finished.record.status.as_str()) {
                self.unresolved_runs.insert(id.clone());
            } else {
                self.unresolved_runs.remove(&id);
            }
            self.terminal_records
                .insert(id.clone(), finished.record.clone());
            self.last_close = finished.record.cleanup;
            self.bridge = Some(finished.bridge);
            if self.last_close["cleanup_verified"] != true {
                self.blocked_owner = Some(id);
                self.retired_model = Some(finished.model);
            }
        }
        if self.closing && self.active.is_none() {
            self.closed = true;
        }
        Ok(())
    }
    pub fn begin_close(&mut self) {
        self.closing = true;
        if let Some(a) = &self.active {
            a.stop.store(true, Ordering::Release);
        } else {
            self.closed = true;
        }
    }
    pub fn active_run(&self) -> Option<&str> {
        self.active
            .as_ref()
            .map(|a| a.id.as_str())
            .or(self.blocked_owner.as_deref())
            .or_else(|| self.unresolved_runs.first().map(String::as_str))
    }
    pub fn is_closed(&self) -> bool {
        self.closed
    }
    pub fn close_receipt(&self) -> Value {
        json!({"controller_joined":self.active.is_none(),"closed":self.closed,"cleanup_verified":self.closed&&self.active.is_none()&&self.blocked_owner.is_none()&&self.unresolved_runs.is_empty()&&(self.last_close.is_null()||self.last_close["cleanup_verified"]==true),"provider":self.last_close,"blocked_owner":self.blocked_owner,"unresolved_runs":self.unresolved_runs,"numerical_cleanup_owner":"workspace service; this receipt does not assert worker shutdown"})
    }
}

fn validate_clean_resume(journal: &Journal, record: &Record) -> Result<()> {
    let command = journal.command();
    if record.status != "stopped" || record.phase != "closed"
        || record.cleanup["cleanup_verified"] != true
        || journal.state().pending.is_some() || journal.state().status != BudgetStatus::Ready
        || record.budget != *journal.state() || record.round >= command.search.max_rounds
        || record.stagnant >= command.search.stagnant_rounds
        || command.budget.max_model_calls.saturating_sub(record.budget.model_calls) < 2
        || command.budget.max_active_seconds - record.budget.active_seconds()
            - command.budget.verification_reserve_seconds < 3.
        || !record.candidates.iter().any(|c| c.status == "evaluated" && c.score.is_some())
    {
        return Err("Resume requires a clean stopped campaign with settled work and remaining search".into());
    }
    Ok(())
}

fn prepare_clean_resume(journal: &mut Journal, record: &mut Record) -> Result<()> {
    validate_clean_resume(journal, record)?;
    record.status = "running".into();
    record.phase = "resuming".into();
    record.reason = Some("Explicit resume queued; controller admission precedes model or native dispatch, with frozen command and charged history retained".into());
    journal.append(None, record.value())?;
    Ok(())
}

fn preview_resume_budget(journal: &Journal, record: &Record, forwards: u32) -> Result<()> {
    let command=journal.command();
    // Preview cumulative minimum admission on a clone, never on the journal:
    // warmup, one new model choice and one evaluation each need an available
    // call and at least one second. Actual durations are charged by controller;
    // this does not promise those operations complete within their deadlines.
    let mut preview=journal.state().clone();
    for (i,kind) in [Kind::ModelWarm,Kind::Model,Kind::Evaluation].into_iter().enumerate() {
        let id=format!("{}-resume-check-{}-{i}",record.id,journal.sequence());
        let native_forwards=if kind==Kind::Evaluation {forwards} else {0};
        let payload=if kind==Kind::Evaluation {command.input.clone()} else {json!({})};
        let event=preview.plan(&command.budget,kind,id.clone(),payload,native_forwards)?;
        preview=preview.fold(&command.budget,&event)?.0;
        preview=preview.fold(&command.budget,&Event{expected_revision:preview.revision,
            change:Change::Complete{request_id:id,reported_seconds:1.,observed_seconds:1.,actual_native_forwards:native_forwards}})?.0;
    }
    Ok(())
}

struct Runner {
    journal: Journal,
    record: Record,
    bridge: Box<dyn EvaluationBridge>,
    model: Box<dyn ModelProvider>,
    stop: Arc<AtomicBool>,
    pause: Arc<AtomicBool>,
    snapshot: SharedSnapshot,
    clock: Instant,
    prior_provider_cleanup_unknown: bool,
}
#[cfg(test)]
fn controller(journal:Journal,record:Record,bridge:Box<dyn EvaluationBridge>,model:Box<dyn ModelProvider>,
    stop:Arc<AtomicBool>,snapshot:SharedSnapshot,recover:bool)->Finished {
    let handles=ControllerHandles{stop,pause:Arc::new(AtomicBool::new(false)),snapshot};
    controller_with_pause(journal,record,bridge,model,handles,recover,Instant::now())
}
/// State the service shares with a running controller thread.
struct ControllerHandles {
    stop: Arc<AtomicBool>,
    pause: Arc<AtomicBool>,
    snapshot: SharedSnapshot,
}
fn controller_with_pause(
    journal: Journal,
    record: Record,
    bridge: Box<dyn EvaluationBridge>,
    model: Box<dyn ModelProvider>,
    handles: ControllerHandles,
    recover: bool,
    clock: Instant,
) -> Finished {
    let ControllerHandles { stop, pause, snapshot } = handles;
    let prior_provider = record.provider.clone();
    let prior_provider_cleanup_unknown = recover && record.cleanup["cleanup_verified"] != true;
    let mut runner = Runner {
        journal,
        record,
        bridge,
        model,
        stop,
        pause,
        snapshot,
        clock,
        prior_provider_cleanup_unknown,
    };
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| runner.run(recover)))
        .unwrap_or_else(|_| Err("Discovery controller panicked; closing owned resources".into()));
    if let Err(e) = result {
        if let Some(pending) = runner.journal.state().pending.clone()
            && runner.journal.state().status != BudgetStatus::ManualReconciliation
        {
            let _ = runner.unknown(&pending.operation.request_id, e.clone());
        }
        runner.record.status =
            if runner.journal.state().status == BudgetStatus::ManualReconciliation {
                "manual_reconciliation"
            } else if runner.stop_requested() {
                "stopped"
            } else {
                "failed"
            }
            .into();
        runner.record.reason = Some(e);
    }
    runner.record.phase = "closing_provider".into();
    runner.publish();
    let current_cleanup = runner.model.close();
    runner.record.cleanup = if prior_provider_cleanup_unknown {
        json!({"cleanup_verified":false,"current_provider":current_cleanup,"previous_provider":prior_provider,"reason":"Previous host ended without a verified model process close; a new provider cannot establish previous resource cleanup"})
    } else {
        current_cleanup
    };
    runner.record.cleanup["pause_requested"] = json!(runner.pause.load(Ordering::Acquire));
    runner.record.cleanup["hard_stop_requested"] = json!(runner.stop.load(Ordering::Acquire));
    runner.record.cleanup["pause_policy"] = json!("drain_model_terminal_then_stop_scheduling/1");
    runner.record.provider = runner.model.describe();
    if runner.journal.state().pending.is_none()
        && let Err(e) = runner.overhead()
    {
        runner.record.status = "durability_failed".into();
        runner.record.reason = Some(e);
    }
    runner.record.phase = "closed".into();
    if runner.record.cleanup["cleanup_verified"] != true
        && runner.record.status != "manual_reconciliation"
    {
        runner.record.status = "cleanup_failed".into();
    }
    if let Err(e) = runner.save(None) {
        runner.record.status = "durability_failed".into();
        runner.record.reason = Some(e);
        runner.publish();
    }
    let Runner {
        journal,
        record,
        bridge,
        model,
        ..
    } = runner;
    let _ = journal.close();
    Finished {
        record,
        bridge,
        model,
    }
}
impl Runner {
    fn stop_requested(&self) -> bool {
        self.stop.load(Ordering::Acquire) || self.pause.load(Ordering::Acquire)
    }
    fn publish(&self) {
        publish_snapshot(&self.snapshot, &self.record);
    }
    fn save(&mut self, event: Option<Event>) -> Result<()> {
        let next = if let Some(e) = &event {
            self.journal
                .state()
                .fold(&self.journal.command().budget, e)?
                .0
        } else {
            self.journal.state().clone()
        };
        self.record.budget = next;
        self.record.pending=self.record.budget.pending.as_ref().map(|p|json!({"request_id":p.operation.request_id,"kind":p.operation.kind,"native_forwards":p.operation.native_forwards}));
        self.journal.append(event, self.record.value())?;
        self.publish();
        Ok(())
    }
    fn overhead(&mut self) -> Result<()> {
        let seconds = self.clock.elapsed().as_secs_f64();
        self.clock = Instant::now();
        let e = Event {
            expected_revision: self.journal.state().revision,
            change: Change::Overhead { seconds },
        };
        self.save(Some(e))
    }
    fn charge(
        &mut self,
        kind: Kind,
        id: String,
        payload: Value,
        forwards: u32,
    ) -> Result<metaclaw_ado::budget::Operation> {
        self.overhead()?;
        let event = self.journal.state().plan(
            &self.journal.command().budget,
            kind,
            id,
            payload,
            forwards,
        )?;
        let operation = match &event.change {
            Change::Charge { operation } => operation.clone(),
            _ => unreachable!(),
        };
        self.save(Some(event))?;
        self.clock = Instant::now();
        Ok(operation)
    }
    fn complete(&mut self, id: &str, actual: u32, reported: f64) -> Result<()> {
        let event = Event {
            expected_revision: self.journal.state().revision,
            change: Change::Complete {
                request_id: id.into(),
                reported_seconds: reported,
                observed_seconds: self.clock.elapsed().as_secs_f64(),
                actual_native_forwards: actual,
            },
        };
        self.save(Some(event))?;
        self.clock = Instant::now();
        Ok(())
    }
    fn unknown(&mut self, id: &str, detail: String) -> Result<()> {
        self.record.reason = Some(detail);
        let e = Event {
            expected_revision: self.journal.state().revision,
            change: Change::Unknown {
                request_id: id.into(),
            },
        };
        self.save(Some(e))?;
        self.clock = Instant::now();
        Ok(())
    }
    fn input(&self, c: &Candidate) -> Value {
        let mut input = self.journal.command().input.clone();
        input["candidate"]["id"] = json!(c.id);
        input["candidate"]["conductor_ids"] = json!(c.conductor_ids);
        input
    }
    fn measured(
        &self,
        job: &Value,
        c: &Candidate,
        handle: &NativeHandle,
    ) -> Result<(
        Score,
        u32,
        f64,
        Option<point_fields::Summary>,
        search_context::RfFeedback,
    )> {
        let input = self.input(c);
        if job["id"] != handle.job_id
            || job["scene"] != input["scene"]
            || job["settings"] != input["settings"]
            || job["requested_candidate"] != input["candidate"]
            || job["solver"] != "harp_v1"
        {
            return Err("Native result is not bound to the exact charged discovery request".into());
        }
        metaclaw_studio::model::validate_job(job, None, Some(&handle.job_id))?;
        let rows = job["candidates"]
            .as_array()
            .ok_or("Native job has no candidates")?;
        let row = rows
            .iter()
            .find(|r| r["candidate"] == input["candidate"])
            .ok_or("Native job omitted charged candidate")?;
        let r = &row["result"];
        let forwards = r["evidence"]["native_forward_count"]
            .as_u64()
            .and_then(|v| u32::try_from(v).ok())
            .ok_or("Native forward receipt missing")?;
        if r["native_run_id"] != handle.job_id
            || r["fresh_solve_performed"] != true
            || r["gpu_fence_verified"] != true
            || r["evidence"]["execution"] != "completed"
        {
            return Err("Native discovery result lacks fresh execution/fence ownership".into());
        }
        let freq = r["frequencies_hz"]
            .as_array()
            .ok_or("Native frequency samples missing")?;
        let s11 = r["s11"].as_array().ok_or("Native S11 samples missing")?;
        if freq.len() != s11.len() {
            return Err("Native RF sample roster differs".into());
        }
        let mut samples = vec![];
        for (f, s) in freq.iter().zip(s11) {
            let hz = f
                .as_f64()
                .filter(|v| v.is_finite() && *v >= 1.0 && v.fract() == 0.0)
                .ok_or("Native frequency invalid")? as u64;
            let parts = s
                .as_array()
                .filter(|a| a.len() == 2)
                .ok_or("Native S11 pair invalid")?;
            let re = parts[0].as_f64().ok_or("Native S11 real invalid")?;
            let im = parts[1].as_f64().ok_or("Native S11 imaginary invalid")?;
            samples.push((hz, 20.0 * re.hypot(im).max(1e-15).log10()));
        }
        let reported = job["application_timing"]["accepted_to_verified_durable_s"]
            .as_f64()
            .filter(|s| s.is_finite() && *s >= 0.0)
            .unwrap_or(0.0);
        Ok((
            scoring::score(&samples, &self.journal.command().objective)?,
            forwards,
            reported,
            point_fields::summarize(job, r, &c.id, &self.journal.command().objective)?,
            search_context::rf(r, &self.journal.command().objective)?,
        ))
    }
    fn await_native(
        &mut self,
        index: usize,
        op: &metaclaw_ado::budget::Operation,
        handle: NativeHandle,
    ) -> Result<()> {
        self.record.candidates[index].handle = Some(handle.clone());
        self.record.phase = "evaluating".into();
        self.save(None)?;
        let deadline = Instant::now() + Duration::from_secs_f64(op.timeout_seconds);
        let mut cancel_at = None;
        loop {
            if (self.stop_requested() || Instant::now() >= deadline)
                && cancel_at.is_none()
            {
                self.record.phase = "cancelling".into();
                self.publish();
                let _ = self.bridge.cancel(&handle);
                cancel_at = Some(Instant::now());
            }
            match self.bridge.read(&handle) {
                Ok(NativeState::Completed { job }) => {
                    let (score, actual, reported, fields, rf) =
                        self.measured(&job, &self.record.candidates[index], &handle)?;
                    if actual != op.native_forwards {
                        self.complete(&op.request_id, actual, reported)?;
                        return Err(
                            "Native completed forward count differs from charged exact admission"
                                .into(),
                        );
                    }
                    self.record.candidates[index].score = Some(score);
                    self.record.candidates[index].point_field_feedback = fields;
                    self.record.candidates[index].rf_feedback = Some(rf);
                    self.record.candidates[index].status = "evaluated".into();
                    self.complete(&op.request_id, actual, reported)?;
                    return if cancel_at.is_some() {
                        Err("Discovery stop/deadline reached; terminal result retained".into())
                    } else {
                        Ok(())
                    };
                }
                Ok(NativeState::Failed { job, detail }) => {
                    let input = self.input(&self.record.candidates[index]);
                    let observed = failed_native_work(&job, &input, &handle, op.native_forwards)?;
                    self.record.candidates[index].native_accounting = Some(
                        json!({"observed_completed_forwards":observed,"admission_charge_retained":op.native_forwards,"conservative_count_when_unobserved":observed.is_none()}),
                    );
                    self.record.candidates[index].status = "failed".into();
                    self.complete(&op.request_id, observed.unwrap_or(op.native_forwards), 0.0)?;
                    return Err(format!("Native evaluation failed: {detail}"));
                }
                Ok(NativeState::Unknown { detail }) | Err(detail) => {
                    self.unknown(&op.request_id, detail.clone())?;
                    return Err(format!("Native completion unknown: {detail}"));
                }
                Ok(NativeState::Running { progress }) => {
                    self.record.pending = Some(
                        json!({"request_id":op.request_id,"job_id":handle.job_id,"progress":progress}),
                    );
                    self.publish();
                }
            }
            if cancel_at.is_some_and(|t| t.elapsed() > Duration::from_secs(10)) {
                self.unknown(
                    &op.request_id,
                    "Cancellation terminal receipt unavailable".into(),
                )?;
                return Err("Native cancellation remains unverified".into());
            }
            thread::sleep(Duration::from_millis(50));
        }
    }
    fn evaluate(&mut self, index: usize) -> Result<()> {
        let input = self.input(&self.record.candidates[index]);
        let admission = self.bridge.admit(&input)?;
        if admission.native_forwards == 0 {
            return Err("Native admission has zero forwards".into());
        }
        let id = format!("{}-eval-{index:06}", self.record.id);
        let op = self.charge(
            Kind::Evaluation,
            id,
            input.clone(),
            admission.native_forwards,
        )?;
        let handle = match self
            .bridge
            .submit(&op.request_id, &input, op.timeout_seconds)
        {
            Ok(h) => h,
            Err(e) => {
                self.unknown(&op.request_id, e.clone())?;
                return Err(format!("Native submission ownership unknown: {e}"));
            }
        };
        self.await_native(index, &op, handle)
    }
    fn validate_recovery(&mut self) -> Result<()> {
        for i in 0..self.record.candidates.len() {
            let c = self.record.candidates[i].clone();
            if c.status == "evaluated" {
                let h = c
                    .handle
                    .as_ref()
                    .ok_or("Retained candidate has no native owner")?;
                let NativeState::Completed { job } = self.bridge.read(h)? else {
                    return Err("Retained native result could not be reverified".into());
                };
                let (score, _, _, fields, rf) = self.measured(&job, &c, h)?;
                if c.score.as_ref() != Some(&score) {
                    return Err(
                        "Retained candidate score differs from reverified native samples".into(),
                    );
                }
                if c.rf_feedback.as_ref().is_some_and(|saved| *saved != rf) {
                    return Err(
                        "Retained RF feedback differs from exact native observations".into(),
                    );
                }
                self.record.candidates[i].rf_feedback = Some(rf);
                if c.point_field_feedback.is_some() && c.point_field_feedback != fields {
                    return Err(
                        "Retained point feedback differs from exact native observations".into(),
                    );
                }
            }
        }
        let Some(pending) = self.journal.state().pending.clone() else {
            return Ok(());
        };
        if self.journal.state().status == BudgetStatus::ManualReconciliation {
            return Err(
                "Manual reconciliation is required for the retained uncertain request".into(),
            );
        }
        if matches!(pending.operation.kind, Kind::Model | Kind::ModelWarm) {
            self.unknown(
                &pending.operation.request_id,
                "Controller ended before model response was durable".into(),
            )?;
            return Err("Interrupted model operation charged conservatively; explicit new campaign required".into());
        }
        let index = self
            .record
            .candidates
            .iter()
            .position(|c| self.input(c) == pending.operation.payload)
            .ok_or("Pending request does not match a retained candidate")?;
        match self.bridge.reconcile(&pending.operation.request_id,&pending.operation.payload)?{Reconciliation::Completed{handle,job}=>{let (score,actual,reported,fields,rf)=self.measured(&job,&self.record.candidates[index],&handle)?;self.record.candidates[index].handle=Some(handle);self.record.candidates[index].score=Some(score);self.record.candidates[index].point_field_feedback=fields;self.record.candidates[index].rf_feedback=Some(rf);self.record.candidates[index].status="evaluated".into();self.complete(&pending.operation.request_id,actual,reported.max(pending.operation.timeout_seconds))},Reconciliation::Running{handle}=>self.await_native(index,&pending.operation,handle),Reconciliation::Failed{handle,job,detail}=>{let observed=failed_native_work(&job,&pending.operation.payload,&handle,pending.operation.native_forwards)?;self.record.candidates[index].native_accounting=Some(json!({"observed_completed_forwards":observed,"admission_charge_retained":pending.operation.native_forwards,"conservative_count_when_unobserved":observed.is_none()}));self.record.candidates[index].handle=Some(handle);self.record.candidates[index].status="failed".into();self.complete(&pending.operation.request_id,observed.unwrap_or(pending.operation.native_forwards),pending.operation.timeout_seconds)?;Err(format!("Retained native job failed: {detail}"))},Reconciliation::NeverStarted=>Err("Charged request is proven never started; no automatic resubmission. Retained for explicit operator reconciliation".into()),Reconciliation::Unknown{detail}=>{self.unknown(&pending.operation.request_id,detail.clone())?;Err(detail)}}
    }
    fn beam(&mut self) -> Result<()> {
        let candidates = self
            .record
            .candidates
            .iter()
            .map(|c| CandidateScore {
                candidate_id: c.id.clone(),
                mask_key: c.mask_key.clone(),
                status: c.status.clone(),
                objective: c.score.as_ref().map(|s| s.objective),
            })
            .collect::<Vec<_>>();
        self.record.beam = selection::beam(
            &candidates,
            self.journal.command().search.beam_width as usize,
        )?;
        if let Some(selection)=self.parent_selection()? {self.record.beam=selection.beam;}
        Ok(())
    }
    fn catalogue_limits(&self, max_items:usize) -> Result<Limits> {
        let mut limits=Limits{max_items,..Limits::default()};
        if let Some(policy)=self.execution_policy()? {
            if policy.topology() {limits.max_run=10;}
            limits.families=policy.catalogue_families;
        }
        Ok(limits)
    }
    fn execution_policy(&self) -> Result<Option<super::parent_policy::Policy>> {
        let Some(row)=super::parent_policy::retained(&self.record.decisions)? else {return Ok(None)};
        let policy:super::parent_policy::Policy=serde_json::from_value(row["policy"].clone()).map_err(|_|"Invalid retained parent policy")?;
        let command=self.journal.command();
        policy.validate(&command.objective,&command.input["scene"]["targets"],command.search.beam_width as usize)?;
        let expected=if policy.coupled(){super::catalogue::COUPLED_VERSION}else if policy.topology(){super::catalogue::TOPOLOGY_VERSION}else{super::catalogue::VERSION};
        if policy.catalogue_revision!=expected {return Err("Activated catalogue version differs from installed implementation".into());}
        Ok(Some(policy))
    }
    fn build_catalogue(&self,catalogue:&Catalogue,ids:&[String])->Result<Value> {
        let limits=self.catalogue_limits(self.journal.command().search.max_experiments_per_parent as usize)?;
        let policy=self.execution_policy()?;
        if policy.as_ref().is_some_and(|p|p.coupled()){catalogue.build_coupled(ids,&limits)}else if policy.is_some_and(|p|p.topology()) {catalogue.build_topology(ids,&limits)}else{catalogue.build(ids,&limits)}
    }
    fn parent_selection(&self) -> Result<Option<super::parent_policy::Selection>> {
        let Some(policy)=self.execution_policy()? else {return Ok(None)};
        let command=self.journal.command();
        let measured=self.record.candidates.iter().map(|c|super::parent_policy::Measured{id:&c.id,mask:&c.mask_key,status:&c.status,score:c.score.as_ref()}).collect::<Vec<_>>();
        super::parent_policy::select(&policy,&command.objective,&measured,&self.record.exhausted).map(Some)
    }
    fn effects(&self) -> Effects {
        let mut out: Effects = BTreeMap::new();
        for c in &self.record.candidates {
            if let (Some(parent), Some(experiment), Some(score)) =
                (&c.parent, &c.experiment, &c.score)
                && let Some(ps) = self
                    .record
                    .candidates
                    .iter()
                    .find(|p| &p.id == parent)
                    .and_then(|p| p.score.as_ref())
            {
                out.entry(parent.clone()).or_default().insert(
                    experiment.experiment_id.clone(),
                    Effect {
                        diversity_class: experiment.diversity_class.clone(),
                        delta_objective: score.objective - ps.objective,
                    },
                );
            }
        }
        out
    }
    fn run(&mut self, recover: bool) -> Result<()> {
        let command = self.journal.command().clone();
        command.validate()?;
        let catalogue = Catalogue::from_input(&command.input)?;
        self.parent_selection()?;
        let resuming = recover && self.record.phase == "resuming";
        if self.stop_requested() {return Err("Discovery stop requested".into());}
        if resuming {
            let baseline=self.record.candidates.first().ok_or("Resume baseline is absent")?;
            let admission=self.bridge.admit(&self.input(baseline))?;
            preview_resume_budget(&self.journal,&self.record,admission.native_forwards)?;
        }
        if recover {
            self.validate_recovery()?;
            if self.prior_provider_cleanup_unknown {
                return Err("Previous model process cleanup requires authoritative operator reconciliation before another model startup".into());
            }
        }
        if self.stop_requested() {
            return Err("Discovery stop requested".into());
        }
        if self.record.candidates.is_empty() {
            let ids: Vec<String> =
                serde_json::from_value(command.input["candidate"]["conductor_ids"].clone())
                    .map_err(|_| "Initial design IDs invalid")?;
            self.build_catalogue(&catalogue,&ids)?;
            self.record.candidates.push(Candidate {
                id: "c000000".into(),
                parent: None,
                experiment: None,
                mask_key: catalogue.key(&ids)?,
                conductor_ids: ids,
                handle: None,
                score: None,
                status: "pending".into(),
                native_accounting: None,
                point_field_feedback: None,
                rf_feedback: None,
            });
            self.save(None)?;
        }
        // Admit the baseline before model startup, then warm the configured
        // provider before spending a native evaluation on an unavailable model.
        if !resuming {self.bridge.admit(&self.input(&self.record.candidates[0]))?;}
        let warm_id = format!(
            "{}-warm-{:06}",
            self.record.id,
            self.journal.state().model_calls
        );
        let op = self.charge(
            Kind::ModelWarm,
            warm_id,
            json!({"model":command.model.name}),
            0,
        )?;
        self.record.phase = "warming_model".into();
        self.publish();
        let warm = self
            .model
            .warm(&op.request_id, op.timeout_seconds.min(120.), &self.stop);
        self.record.provider = self.model.describe();
        self.complete(&op.request_id, 0, self.clock.elapsed().as_secs_f64())?;
        warm?;
        if self.stop_requested() {return Err("Discovery paused/stopped after model inventory; no native dispatch".into());}
        if self.record.candidates[0].status == "pending" {
            self.evaluate(0)?;
        }
        self.beam()?;
        if self.record.beam.is_empty() {
            return Err("No admitted baseline result".into());
        }
        while self.record.round < command.search.max_rounds {
            if self.stop_requested() {
                return Err("Discovery stop requested".into());
            }
            self.beam()?;
            let best = self
                .record
                .candidates
                .iter()
                .find(|c| Some(&c.id) == self.record.beam.first())
                .and_then(|c| c.score.as_ref())
                .ok_or("Discovery beam is empty")?;
            if command.search.stop_when_targets_met && best.all_met {
                return self.finish("targets_met");
            }
            if self.record.stagnant >= command.search.stagnant_rounds {
                return self.finish("stagnation");
            }
            let Some(parent_id) = selection::active_parent(
                &self.record.beam,
                &self.record.exhausted,
                self.record.round,
            )
            .map(str::to_owned) else {
                return self.finish("catalogue_exhausted");
            };
            let parent = self
                .record
                .candidates
                .iter()
                .find(|c| c.id == parent_id)
                .unwrap()
                .clone();
            let parent_input = self.input(&parent);
            let admission = self.bridge.admit(&parent_input)?;
            if let Err(e) = self.journal.state().plan(
                &command.budget,
                Kind::Evaluation,
                format!("{}-budget-preview-{:06}", self.record.id, self.record.round),
                parent_input,
                admission.native_forwards,
            ) {
                return self.finish(&format!("budget_exhausted: {e}"));
            }
            let full = self.build_catalogue(&catalogue,&parent.conductor_ids)?;
            let listing = experiments(&full)?;
            selection::validate(
                &listing,
                command.search.max_experiments_per_parent as usize,
                None,
            )?;
            let evaluated = self
                .record
                .candidates
                .iter()
                .filter(|c| c.score.is_some())
                .map(|c| (c.mask_key.clone(), c.id.clone()))
                .collect();
            let effects = self.effects();
            let (legal, excluded) = selection::exclude_duplicates(
                &listing,
                &parent.id,
                &parent.mask_key,
                &evaluated,
                &effects,
            );
            if legal.is_empty() {
                self.record.exhausted.push(parent.id);
                self.save(None)?;
                continue;
            }
            let policy=self.execution_policy()?;
            let (eligible,lane)=if policy.as_ref().is_some_and(|p|p.coupled()) {
                search_context::coupled_lane(&legal,self.record.round)
            }else if policy.is_some_and(|p|p.topology()) {
                search_context::topology_lane(&legal,self.record.round)
            }else{(legal.clone(),Value::Null)};
            let (shown, omitted) = search_context::shortlist(
                &eligible,
                command.search.max_prompt_experiments as usize,
                selection::attempt_seed(command.model.master_seed, self.record.round, 0) as u64,
            );
            let choice = self.choose(&parent, &eligible, (&shown, omitted), &excluded, &effects, &lane)?;
            if self.stop_requested() {
                return Err("Discovery stopped after model selection; no new native design dispatched".into());
            }
            let item = full["items"]
                .as_array()
                .unwrap()
                .iter()
                .find(|i| i["edit_id"] == choice)
                .ok_or("Selected edit missing from complete catalogue")?;
            let selected = legal
                .iter()
                .find(|e| e.experiment_id == choice)
                .ok_or("Selected edit is not legal")?
                .clone();
            let ids: Vec<String> = serde_json::from_value(item["result_tile_ids"].clone())
                .map_err(|e| e.to_string())?;
            let prior_specialists=self.parent_selection()?.and_then(|v|v.sampled_worst_excess_db);
            let index = self.record.candidates.len();
            self.record.candidates.push(Candidate {
                id: format!("c{index:06}"),
                parent: Some(parent.id.clone()),
                experiment: Some(selected),
                conductor_ids: ids,
                mask_key: item["mask_key"].as_str().unwrap().into(),
                handle: None,
                score: None,
                status: "pending".into(),
                native_accounting: None,
                point_field_feedback: None,
                rf_feedback: None,
            });
            self.save(None)?;
            match self.evaluate(index) {
                Ok(()) => {}
                Err(e) if e.contains("budget") || e.contains("allowance") => {
                    return self.finish(&format!("budget_exhausted: {e}"));
                }
                Err(e) => return Err(e),
            }
            let previous = self
                .record
                .beam
                .first()
                .and_then(|id| self.record.candidates.iter().find(|c| &c.id == id))
                .and_then(|c| c.score.as_ref())
                .map(|s| s.objective);
            self.beam()?;
            let current = self
                .record
                .beam
                .first()
                .and_then(|id| self.record.candidates.iter().find(|c| &c.id == id))
                .and_then(|c| c.score.as_ref())
                .map(|s| s.objective);
            let specialist_progress=prior_specialists.zip(self.parent_selection()?.and_then(|v|v.sampled_worst_excess_db))
                .is_some_and(|(before,after)|before.into_iter().zip(after).any(|(a,b)|scoring::accepted(a,b,command.objective.min_improvement_db)));
            if specialist_progress || previous.zip(current).is_some_and(|(previous, current)| {
                scoring::accepted(previous, current, command.objective.min_improvement_db)
            }) {
                self.record.stagnant = 0;
            } else {
                self.record.stagnant += 1;
            }
            self.record.round += 1;
            self.save(None)?;
        }
        self.finish("max_rounds")
    }
    fn finish(&mut self, reason: &str) -> Result<()> {
        self.record.status = "completed".into();
        self.record.phase = "finished".into();
        self.record.reason = Some(reason.into());
        self.overhead()?;
        self.save(None)
    }
    fn choose(
        &mut self,
        parent: &Candidate,
        legal: &[Experiment],
        shortlist: (&[Experiment], usize),
        excluded: &[selection::Excluded],
        effects: &Effects,
        lane: &Value,
    ) -> Result<String> {
        let (shown, omitted) = shortlist;
        let command = self.journal.command().clone();
        let mut rejection = None;
        for attempt in 0..=command.model.repair_attempts {
            if self.stop_requested() {return Err("Discovery pause/stop requested before another model call".into());}
            let serial = self.journal.state().model_calls;
            let id = format!("{}-model-{serial:06}", self.record.id);
            let (request, context, prompt_receipt) =
                self.prompt_with_lane(parent, shown, omitted, rejection.as_ref(), &id, lane)?;
            let operation = self.charge(
                Kind::Model,
                id,
                serde_json::to_value(&request).map_err(|e| e.to_string())?,
                0,
            )?;
            self.record.phase = "selecting".into();
            self.publish();
            let answer = self.model.select(
                &operation.request_id,
                &request,
                operation.timeout_seconds.min(120.),
                &self.stop,
            );
            let answer = match answer {
                Ok(a) => a,
                Err(e) => {
                    let description = self.model.describe();
                    let receipt = &description["last_request"];
                    if receipt["request_id"] == operation.request_id
                        && ((receipt["completion"] == "observed_terminal_rejected"
                        && receipt["terminal_observed"] == true)
                        || receipt["completion"] == "rejected_before_inference")
                    {
                        self.record.decisions.push(json!({"round":self.record.round,"parent_id":parent.id,
                            "attempt":attempt,"request_id":operation.request_id,"prompt":prompt_receipt,
                            "accepted":false,"completion":receipt["completion"],"reply":receipt,
                            "validation":{"code":"provider_terminal_rejected","message":e},
                            "field_use":"no_accepted_model_selection"}));
                        let elapsed = receipt["elapsed_seconds"]
                            .as_f64()
                            .filter(|v| v.is_finite() && *v >= 0.)
                            .ok_or("Terminal model receipt lacks elapsed time")?;
                        let retry_context = receipt["retryable_prompt_context"] == true;
                        self.complete(&operation.request_id, 0, elapsed)?;
                        if retry_context && attempt < command.model.repair_attempts {
                            rejection = Some(reply::Rejection { code:"prompt_context_allowance_exceeded".into(),
                                message:"Observed server prompt count exceeded reserved context; use a smaller menu under a new charged request".into() });
                            continue;
                        }
                        return Err(format!(
                            "Completed model reply rejected; retained response and charged call: {e}"
                        ));
                    }
                    self.unknown(&operation.request_id, e.clone())?;
                    return Err(format!("Configured model unavailable: {e}"));
                }
            };
            let mut context = context;
            context.duplicate_ids = excluded
                .iter()
                .map(|e| e.experiment.experiment_id.clone())
                .collect();
            let validation=reply::validate(&answer.content,&answer.done_reason,&context).and_then(|v|if v.evidence_refs.len()==1{Ok(v)}else{Err(reply::Rejection{code:"evidence_refs_count".into(),message:"This bounded prompt requires exactly one measured evidence reference".into()})});
            let point_refs = validation
                .as_ref()
                .map(|v| {
                    v.evidence_refs
                        .iter()
                        .filter(|r| r.starts_with("point-field:"))
                        .cloned()
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default();
            let field_use = if !point_refs.is_empty() {
                "current_parent_point_fields_cited"
            } else if parent
                .point_field_feedback
                .as_ref()
                .is_some_and(|v| !v.observed_targets.is_empty())
            {
                "current_parent_point_fields_shown_not_cited"
            } else {
                "no_parent_field_evidence"
            };
            self.record.decisions.push(json!({"search_lane":lane,"parent_selection":self.parent_selection()?,"round":self.record.round,"parent_id":parent.id,"attempt":attempt,"request_id":operation.request_id,"prompt":prompt_receipt,"reply":answer,"accepted":validation.is_ok(),"validation":match &validation{Ok(v)=>json!(v),Err(e)=>json!(e)},"field_use":field_use,"point_field_refs_cited":point_refs,"model_explanation":"unverified hypothesis; measured effect follows native evaluation"}));
            self.complete(&operation.request_id, 0, answer.elapsed_seconds)?;
            match validation {
                Ok(reply) => return Ok(reply.experiment_id),
                Err(error) => {
                    if error.code == "truncated_output" {
                        return Err("Truncated model output refused; no partial repair".into());
                    }
                    rejection = Some(error);
                }
            }
        }
        if command.model.invalid_reply_policy == "stop" {
            return Err("Configured invalid-reply policy stopped discovery; no fallback edit was dispatched".into());
        }
        let fallback = selection::deterministic_choice(&parent.id, legal, effects)?;
        self.record.decisions.push(json!({"search_lane":lane,"parent_selection":self.parent_selection()?,"round":self.record.round,"parent_id":parent.id,"deterministic_fallback":fallback,"reason":"Two closed-contract replies rejected","field_use":"no_parent_field_evidence"}));
        self.save(None)?;
        Ok(fallback.experiment_id)
    }
    #[cfg(test)]
    fn prompt(
        &mut self,
        parent: &Candidate,
        shown: &[Experiment],
        omitted: usize,
        rejection: Option<&reply::Rejection>,
        id: &str,
    ) -> Result<(ModelRequest, reply::Context, Value)> {
        self.prompt_with_lane(parent,shown,omitted,rejection,id,&Value::Null)
    }
    fn prompt_with_lane(
        &mut self,parent:&Candidate,shown:&[Experiment],omitted:usize,
        rejection:Option<&reply::Rejection>,id:&str,lane:&Value,
    ) -> Result<(ModelRequest, reply::Context, Value)> {
        let description = self.model.describe();
        let context_tokens = description["context_tokens"]
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .ok_or("Provider context bound missing")?;
        let output_tokens = description["output_tokens"]
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .ok_or("Provider output bound missing")?;
        let command = self.journal.command().clone();
        let target_score = parent
            .score
            .as_ref()
            .ok_or("Prompt parent is not measured")?;
        let measured = search_context::measured_feedback(target_score,
            parent.rf_feedback.as_ref().ok_or("Prompt parent RF is absent")?)?;
        let parent_effects = search_context::tried_summary(target_score.objective,
            self.record.candidates.iter().filter(|candidate| candidate.parent.as_deref() == Some(parent.id.as_str()))
                .filter_map(|candidate| candidate.experiment.as_ref().map(|experiment|
                    (candidate.id.as_str(), experiment.experiment_id.as_str(), candidate.score.as_ref().map(|score| score.objective)))));
        for (level, (summary, menu)) in [
            (40, shown.len()),
            (0, shown.len().min(12)),
            (0, shown.len().min(6)),
            (0, shown.len().min(3)),
        ]
        .into_iter()
        .enumerate()
        {
            if rejection.is_some_and(|r| r.code == "prompt_context_allowance_exceeded") && level < 2
            {
                continue;
            }
            if self.stop_requested() {return Err("Discovery pause/stop requested during prompt preparation".into());}
            let selected = &shown[..menu];
            let rows=selected.iter().map(|e|json!([e.experiment_id,e.diversity_class,e.region_ids,search_context::edit_summary(e,summary)])).collect::<Vec<_>>();
            let mut aliases = BTreeMap::from([("r1".into(), format!("obs:{}", parent.id))]);
            let mut refs = vec![format!("obs:{}", parent.id)];
            let mut point_positions = BTreeMap::new();
            let point_rows = parent.point_field_feedback.as_ref().map(|fields| fields.observed_targets.iter().enumerate().map(|(i, row)| {
                let alias = format!("r{}", i + 2);
                let reference = format!("point-field:{}:{}:{}", parent.id, fields.native_run_id, row.frequency_hz);
                aliases.insert(alias.clone(), reference.clone()); refs.push(reference);
                point_positions.insert(row.e_peak_v_per_m.point_id.clone(), row.e_peak_v_per_m.position_m);
                point_positions.insert(row.h_peak_a_per_m.point_id.clone(), row.h_peak_a_per_m.position_m);
                Ok(json!([alias,row.frequency_hz,search_context::display_number(row.e_peak_v_per_m.magnitude)?,row.e_peak_v_per_m.point_id,search_context::display_number(row.h_peak_a_per_m.magnitude)?,row.h_peak_a_per_m.point_id]))
            }).collect::<Result<Vec<_>>>()).transpose()?.unwrap_or_default();
            let mut user = json!({"schema":"metaclaw.rust-ado-rf-prompt/2","numeric_display":{"significant_digits":6,"scope":"S11 dB, complex S11/Zin and E/H magnitudes only; exact native records and scoring unchanged"},"run_id":self.record.id,"round":self.record.round,"goal_data":command.goal_text,"min_improvement_db":command.objective.min_improvement_db,"band_status":search_context::band_feedback(target_score,&command.input["scene"]["targets"]),"parent":{"id":parent.id,"ref":"r1","measurements":measured,"support":command.input["scene"]["provenance"]["support"],"topology":search_context::topology(&parent.conductor_ids)?},"field_levels":"none: sparse point vectors do not establish regional influence or a signed edit sensitivity","point_fields":{"columns":["ref","frequency_hz","E_vector_peak_V_per_m","E_point_id","H_vector_peak_A_per_m","H_point_id"],"rows":point_rows,"point_positions_m":point_positions,"native_run_id":parent.point_field_feedback.as_ref().map(|v|&v.native_run_id),"point_count":parent.point_field_feedback.as_ref().map(|v|v.point_count),"available_power_w":parent.point_field_feedback.as_ref().map(|v|v.available_power_w),"meaning":"largest complex-vector norm among requested physical points at each exact target; no interpolation, integral, surface current or predicted improvement","missing_targets_hz":parent.point_field_feedback.as_ref().map(|v|&v.missing_target_frequencies_hz)},"tried_at_parent":parent_effects,"menu_policy":"geometry feature coverage; deterministic seed/round rotation; no RF ranking","experiment_columns":["experiment_id","class","regions","summary"],"experiments":rows,"omitted":omitted+shown.len()-menu,"budget":{"remaining_designs":command.budget.max_design_evaluations.saturating_sub(self.journal.state().design_evaluations),"remaining_native_forwards":command.budget.max_native_forwards.saturating_sub(self.journal.state().native_forwards),"remaining_model_calls":command.budget.max_model_calls.saturating_sub(self.journal.state().model_calls)},"rejection":rejection,"invalid_reply_policy":command.model.invalid_reply_policy});
            if self.execution_policy()?.is_some_and(|p|p.coupled()) {
                let parts=Catalogue::from_input(&command.input)?.coupled_components(&parent.conductor_ids)?;
                user["parent"]["components"]=json!({"active_selected_tiles":parts["active"]["selected_tile_ids"].as_array().map(Vec::len),
                    "fixed_signal_pads":2,"passive":parts["passive"].as_array().unwrap().iter().map(|p|json!({"template":p["template"],"shape":p["shape"],"tile_count":p["tile_ids"].as_array().map(Vec::len)})).collect::<Vec<_>>(),
                    "meaning":parts["meaning"]});
                // Template geometry must survive every prompt reduction.
                // Compact edit IDs identify choices; they do not explain them.
                user["passive_edits"]=json!(selected.iter().filter(|e|e.diversity_class.ends_with("_passive"))
                    .map(|e|json!([e.experiment_id,e.summary.split(", regions ").next().unwrap_or(&e.summary)]))
                    .collect::<Vec<_>>());
            }
            if !lane.is_null() {
                user["search_lane"]=json!({"name":lane["lane"],"empty_fallback":lane["empty_lane_fallback"],"eligible":lane["eligible_count"],"total_legal":lane["legal_count"]});
                user["parent_roles"]=self.parent_selection()?.map(|p|json!({"global":p.global_winner,"minimax":p.balanced_parent,"low":p.exploration_parent,"high":p.high_band_parent})).unwrap_or(Value::Null);
                user["recent_band_outcomes"]=search_context::recent_band_outcomes(target_score,&command.input["scene"]["targets"],
                    self.record.candidates.iter().filter(|c|c.parent.as_deref()==Some(parent.id.as_str())).map(|c|(c.id.as_str(),c.score.as_ref())))?;
            }
            let user = serde_json::to_string(&user).map_err(|e| e.to_string())?;
            let request = ModelRequest {
                system: SYSTEM.into(),
                user,
                seed: selection::attempt_seed(
                    command.model.master_seed,
                    self.record.round,
                    self.journal.state().model_calls,
                ),
                output_tokens,
                context_tokens,
            };
            let longest = selected
                .iter()
                .max_by_key(|e| e.experiment_id.len())
                .ok_or("Empty model menu")?;
            let bound=serde_json::to_string(&json!({"experiment_id":longest.experiment_id,"evidence_refs":["r1"],"explanation":"x".repeat(100)})).map_err(|e|e.to_string())?.len();
            if bound > output_tokens as usize {
                return Err("Canonical model reply cannot fit configured output allowance".into());
            }
            let available = command.budget.max_active_seconds
                - self.journal.state().active_seconds()
                - command.budget.verification_reserve_seconds
                - self.clock.elapsed().as_secs_f64();
            if available < 1.0 {
                return Err("Discovery time allowance exhausted before prompt count".into());
            }
            if description["prompt_preferred_bytes"]
                .as_u64()
                .or_else(|| description["prompt_bytes_max"].as_u64())
                .is_some_and(|limit| {
                    request.system.len().saturating_add(request.user.len()) as u64 > limit
                })
            {
                continue;
            }
            let admission = self.model.admit_prompt(
                &format!("{id}-count-{level}"),
                &request.system,
                &request.user,
                available.min(command.budget.model_timeout_seconds).min(120.),
                &self.stop,
            )?;
            if admission.tokens.is_some_and(|tokens| {
                tokens.saturating_add(output_tokens).saturating_add(64) > context_tokens
            }) {
                continue;
            }
            let context = reply::Context {
                experiment_ids: selected.iter().map(|e| e.experiment_id.clone()).collect(),
                ref_ids: refs,
                aliases,
                omitted_ids: shown[menu..]
                    .iter()
                    .map(|e| e.experiment_id.clone())
                    .collect(),
                ..Default::default()
            };
            let receipt = json!({"schema":"metaclaw.rust-ado-rf-prompt/2","system_text":request.system,"user_text":request.user,"token_count_kind":admission.token_count_kind,"tokens":admission.tokens,"input_bytes":admission.input_bytes,"reply_max_bytes":bound,"reduction_level":level,"context":context,"field_rows_shown":0,"point_field_rows_shown":point_rows.len()});
            return Ok((request, context, receipt));
        }
        Err("Measured prompt exceeds configured context even after bounded reductions".into())
    }
}
