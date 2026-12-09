//! Private loopback desktop runtime. Owns one native worker and durable job state.
//! The HTTP thread never runs or fabricates a numerical solution.
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    io::{BufReader, Write},
    path::{Path, PathBuf},
    process::{Child, ChildStdin, Command, Stdio},
    sync::{Arc, Mutex, mpsc},
    time::{Duration, Instant},
};
use tiny_http::{Header, Response, Server, StatusCode};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
const API: &str = "/api/antenna/live/workspace";
pub const PROFILE: &str = "harp-direct-surface-copper-60ghz-rust-private-v2";
pub const SCENE_PROFILE: &str = "harp-rust-pec-scene-direct-v1";
pub const SCENE_MODES_PROFILE: &str = "harp-rust-pec-scene-modes-v1";
mod ado_bridge;
mod antenna_assistant;
mod antenna_projects;
mod historical_archive;
mod job_wait;
mod discovery;
pub mod rfic_bridge;
mod designer_bridge;
mod suite_bridge;
mod learning_bridge;
mod closed_form_bridge;
mod scene_ris;
mod unit_cell_bridge;
mod vna_http;
pub(crate) mod original_unit_cell;
pub(crate) mod static_export;
mod t1_bridge;
mod filter_bridge;
#[cfg(test)]
#[path = "filter_designer_service/host_tests.rs"]
mod filter_designer_tests;
#[cfg(test)]
#[path = "board_service/host_tests.rs"]
mod board_host_tests;
#[cfg(test)]
#[path = "board_service/assistant_http_tests.rs"]
mod board_assistant_http_tests;
#[cfg(test)]
#[path = "circuit_service/host_tests.rs"]
mod circuit_host_tests;
#[cfg(test)]
#[path = "layout_em_service/host_tests.rs"]
mod layout_em_host_tests;
#[cfg(test)]
#[path = "unit_cell_harp/host_tests.rs"]
mod unit_cell_harp_host_tests;
mod flexible_bridge;
pub mod whole_device_bridge;
mod worker_slot;
mod evaluation_requests;
mod metamaterial_family;
mod copper_edit_bank;
mod hfss_verification;
mod port_resweep;
pub use copper_edit_bank::{PREPARE_COMMAND as COPPER_BANK_PREPARE_COMMAND, prepare_child as copper_bank_prepare_child};

#[derive(Default, Clone, Copy, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AntennaProfile {
    #[default]
    FrozenCopper,
    GeneralPecDirect,
    GeneralPecModes,
}

#[derive(Clone, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LocalModeKernels {
    pub local: PathBuf,
    pub hybrid: PathBuf,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub port: u16,
    pub static_root: PathBuf,
    pub jobs_root: PathBuf,
    #[serde(default)]
    pub worker: PathBuf,
    #[serde(default)]
    pub profiles: PathBuf,
    #[serde(default)]
    pub kernel: PathBuf,
    /// Omission preserves legacy eager startup. Dashboard installations defer GPU ownership until admitted dispatch.
    #[serde(default)]
    pub defer_antenna_start: bool,
    pub token_env: String,
    #[serde(default)]
    pub worker_arguments: Option<Vec<String>>,
    #[serde(default)]
    pub archive_root: Option<PathBuf>,
    #[serde(default)]
    pub historical_antenna_archive: Option<PathBuf>,
    /// Explicit private candidate identity. Absent keeps lens execution disabled.
    #[serde(default)]
    pub lens_source_binding: Option<Value>,
    /// Private installed Rust worker; required when lens execution is configured.
    #[serde(default)]
    pub lens_worker: Option<PathBuf>,
    #[serde(default)]
    pub lens_archive_root: Option<PathBuf>,
    /// Explicit saved local model selection; omitted keeps search disabled.
    #[serde(default)]
    pub lens_model: Option<crate::lens_model::Selection>,
    /// Explicit hosted-page trust. Omission preserves local-only access.
    #[serde(default)]
    pub hosted_browser: Option<crate::browser_access::HostedBrowser>,
    #[serde(default)]
    pub antenna_profile: AntennaProfile,
    /// Explicit packaged HFSS coordinator; omitted preserves the old routes.
    #[serde(default)]
    pub hfss_profile: Option<crate::hfss_service::Config>,
    /// ANT-027 PyAEDT candidate verification; omitted keeps the feature unavailable.
    #[serde(default)]
    pub hfss_verification_profile: Option<hfss_verification::Config>,
    /// Explicit installed receipt; source execution leaves this absent.
    #[serde(default)]
    pub installed_manifest: Option<PathBuf>,
    /// Optional leased discovery controller; model paths are never browser input.
    #[serde(default)]
    pub discovery_profile: Option<crate::ado_service::Config>,
    #[serde(default)]
    pub local_mode_kernels: Option<LocalModeKernels>,
    /// One explicit browser-owner namespace; other origins cannot share its drafts.
    #[serde(default)]
    pub rfic_profile: Option<rfic_bridge::Config>,
    /// Imported HFSS source/task owner; omitted keeps its desktop routes unavailable.
    #[serde(default)]
    pub designer_profile: Option<crate::designer_http::Config>,
    /// Persisted, explicitly admitted reduced families; paths are deployment-owned.
    #[serde(default)]
    pub whole_device_profile: Option<crate::whole_device_service::Config>,
    /// Original amplifier workflow, with explicit native/model/allocation policy.
    #[serde(default)]
    pub amplifier_profile: Option<crate::amplifier_service::Config>,
    #[serde(default)]
    pub amplifier_browser_origin: Option<String>,
    /// Optional CPU circuit worker; operator paths never come from browser JSON.
    #[serde(default)]
    pub circuit_profile: Option<crate::circuit_service::Config>,
    /// Optional HARP layout-EM worker; keeps a distinct durable job namespace.
    #[serde(default)]
    pub layout_em_profile: Option<crate::circuit_service::Config>,
    /// Persistent board parsing and planning; numerical work has its own owner.
    #[serde(default)]
    pub board_profile: Option<crate::board_service::Config>,
    /// Geometry draft worker (`metaclaw_core.geometry.assistant_worker`) and
    /// its assistant; not admitted in an installed suite yet.
    #[serde(default)]
    pub geometry_profile: Option<crate::geometry_service::Config>,
    #[serde(default)]
    pub suite_models: Option<crate::suite_service::models::Config>,
    #[serde(default)]
    pub suite_remote: Option<crate::suite_service::connections::Config>,
    #[serde(default)]
    pub t1_profile: Option<crate::t1_service::application::Config>,
    #[serde(default)]
    pub filter_profile: Option<crate::filter_service::Config>,
    #[serde(default)]
    pub flexible_profile: Option<crate::flexible_service::Config>,
    #[serde(default)]
    pub t1_browser_origin: Option<String>,
    #[serde(default)]
    pub suite_profiles: Option<crate::suite_service::profiles::Config>,
    #[serde(default)]
    pub suite_manifest: Option<PathBuf>,
    #[serde(default)]
    pub suite_learning: Option<crate::suite_service::learning_tools::Config>,
    #[serde(default)]
    pub suite_circuits: Option<crate::suite_service::circuits::Config>,
    #[serde(default)]
    pub suite_prepared_families: Option<crate::suite_service::prepared_families::Config>,
    /// Unit-cell HARP worker; omitted keeps `/api/unit-cell/harp/` unavailable.
    #[serde(default)]
    pub unit_cell_harp_profile: Option<crate::unit_cell_harp::Config>,
}
fn write(path: &Path, value: &Value) -> Result<()> {
    let temp = path.with_extension("partial");
    let mut f = std::io::BufWriter::with_capacity(1 << 16, fs::File::create_new(&temp)?);
    serde_json::to_writer_pretty(&mut f, value)?;
    f.write_all(b"\n")?;
    let f = f.into_inner().map_err(|error| error.into_error())?;
    f.sync_all()?;
    drop(f);
    fs::rename(temp, path)?;
    Ok(())
}
fn token_equal(a: &str, b: &str) -> bool {
    a.len() == b.len() && a.bytes().zip(b.bytes()).fold(0u8, |x, (a, b)| x | (a ^ b)) == 0
}
fn request_keys(r: &Value, candidate: bool) -> bool {
    let Some(keys) = r.as_object() else {
        return false;
    };
    keys.len() == if candidate { 4 } else { 3 }
        && keys.keys().all(|k| {
            ["scene", "solver", "settings"].contains(&k.as_str()) || candidate && k == "candidate"
        })
}
fn require_material_model_worker(models: Option<&Value>, identity: Option<&Value>) -> Result<()> {
    let needs_material_receipt = models.and_then(Value::as_array).is_some_and(|rows| !rows.is_empty());
    if needs_material_receipt
        && identity.and_then(|ready| ready["material_model_reporting_version"].as_u64()) != Some(1)
    {
        return Err("Configured scene worker lacks material-model reporting; update the worker before evaluating".into());
    }
    Ok(())
}

fn id() -> Result<String> {
    let mut b = [0u8; 16];
    getrandom::fill(&mut b).map_err(|_| "OS random unavailable")?;
    Ok(b.iter().map(|x| format!("{x:02x}")).collect())
}

struct Worker {
    child: Child,
    stdin: Arc<Mutex<ChildStdin>>,
    rx: mpsc::Receiver<Value>,
    closed: bool,
    close_terminal_events: Vec<Value>,
    ready_identity: Option<Value>,
}
impl Worker {
    fn spawn(c: &worker_slot::Launch, wake: Option<Arc<job_wait::WorkerWake>>) -> Result<Self> {
        let mut command = Command::new(fs::canonicalize(&c.worker)?);
        if let Some(arguments) = &c.worker_arguments {
            if arguments.len() > 16 || arguments.iter().any(|a| a.len() > 4096 || a.contains('\0'))
            {
                return Err("worker arguments refused".into());
            }
            command.args(arguments);
        } else if c.antenna_profile != AntennaProfile::FrozenCopper {
            command
                .arg(fs::canonicalize(&c.kernel)?)
                .arg(c.jobs_root.join("outputs"))
                .arg("0");
            if c.antenna_profile == AntennaProfile::GeneralPecModes {
                let kernels = c
                    .local_mode_kernels
                    .as_ref()
                    .ok_or("explicit local mode kernels required")?;
                command
                    .arg(fs::canonicalize(&kernels.local)?)
                    .arg(fs::canonicalize(&kernels.hybrid)?);
            }
        } else {
            command.args([
                fs::canonicalize(&c.profiles)?,
                fs::canonicalize(&c.kernel)?,
                c.jobs_root.join("outputs"),
            ]);
        }
        if c.antenna_profile != AntennaProfile::FrozenCopper {
            command.env("METACLAW_HARP_HTTP_SETUP_REUSE", "1");
        }
        if c.antenna_profile == AntennaProfile::GeneralPecDirect && c.worker_arguments.is_none() {
            command.env("METACLAW_HARP_HTTP_RESULT_PREFETCH", "1");
        } else {
            command.env_remove("METACLAW_HARP_HTTP_RESULT_PREFETCH");
        }
        command
            .current_dir(&c.jobs_root)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::from(fs::File::create_new(
                c.jobs_root.join("native.stderr"),
            )?));
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            command.creation_flags(0x0800_0000);
        }
        crate::filter_designer_service::process::remove_withheld(&mut command);
        let mut child = command.spawn()?;
        let stdout = child.stdout.take().ok_or("worker stdout missing")?;
        let stdin = Arc::new(Mutex::new(
            child.stdin.take().ok_or("worker stdin missing")?,
        ));
        let (tx, rx) = mpsc::sync_channel(crate::worker_stream::EVENT_QUEUE_CAPACITY);
        std::thread::spawn(move || {
            crate::worker_stream::forward_events_with_notify(BufReader::new(stdout), tx, || {
                if let Some(wake) = &wake {
                    wake.notify();
                }
            });
        });
        let w = Self {
            child,
            stdin,
            rx,
            closed: false,
            close_terminal_events: Vec::new(),
            ready_identity: None,
        };
        Ok(w)
    }
    fn handshake(&mut self, c: &worker_slot::Launch) -> Result<()> {
        write(
            &c.jobs_root.join("WORKER_START.json"),
            &json!({"pid":self.child.id(),"executable":c.worker,"arguments":c.worker_arguments,"parent_executable":std::env::current_exe()?,"scope":"owned private runtime child"}),
        )?;
        match self.rx.recv_timeout(Duration::from_secs(30)) {
            Ok(v)
                if v["event"] == "ready"
                    && v["numerical_runtime"] == "rust"
                    && (c.antenna_profile == AntennaProfile::FrozenCopper
                        || v["schema"] == "metaclaw.rust-scene-worker/1")
                    && (c.antenna_profile != AntennaProfile::GeneralPecModes
                        || v["worker_profile"] == "general_pec_modes") =>
            {
                write(&c.jobs_root.join("WORKER_IDENTITY.json"), &v)?;
                self.ready_identity = Some(v);
                Ok(())
            }
            _ => Err("Rust worker startup unverified".into()),
        }
    }
    fn send(&mut self, v: &Value) -> Result<()> {
        let mut frame = serde_json::to_vec(v)?;
        frame.push(b'\n');
        let mut stdin = self.stdin.lock().map_err(|_| "worker lock poisoned")?;
        stdin.write_all(&frame)?;
        stdin.flush()?;
        Ok(())
    }
    fn close(&mut self) -> Result<Value> {
        if self.closed {
            return Ok(
                json!({"event":"closed","gpu_fence_verified":true,"owned_resources_released":true,"idempotent":true}),
            );
        }
        self.send(&json!({"command":"close"}))?;
        let start = Instant::now();
        loop {
            let remaining = Duration::from_secs(70)
                .checked_sub(start.elapsed())
                .ok_or("owned worker close exceeded deadline")?;
            let v = self.rx.recv_timeout(remaining)?;
            if matches!(v["event"].as_str(), Some("result" | "failed")) {
                if self.close_terminal_events.len() >= 2 {
                    return Err("unexpected additional terminal events during owned close".into());
                }
                self.close_terminal_events.push(v.clone());
            }
            if v["event"] == "closed"
                && v["gpu_fence_verified"] == true
                && v["owned_resources_released"] == true
            {
                let exit = loop {
                    if let Some(exit) = self.child.try_wait()? {
                        break exit;
                    }
                    if start.elapsed() > Duration::from_secs(70) {
                        return Err("owned Rust worker did not exit after cleanup".into());
                    }
                    std::thread::sleep(Duration::from_millis(10));
                };
                if !exit.success() {
                    return Err("owned worker returned unsuccessful exit after cleanup".into());
                }
                self.closed = true;
                return Ok(v);
            }
            if v["event"] == "connection_lost"
                || v["event"] == "failed"
                || v["event"] == "protocol_failure"
            {
                return Err("worker completion unknown".into());
            }
        }
    }
}
struct EarlyVerification {
    id: String,
    completed: Result<(Value, Value, std::result::Result<(), String>)>,
    verification_s: f64,
    timing: crate::scene_results::VerifyTiming,
    validate_job_s: f64,
}

struct State {
    assistant: antenna_assistant::Service,
    antenna_projects: Option<antenna_projects::Projects>,
    antenna_projects_error: Option<String>,
    models: BTreeMap<String, Value>,
    jobs: BTreeMap<String, Value>,
    active: Option<String>,
    active_started: Option<Instant>,
    unknown: bool,
    worker: worker_slot::Slot,
    root: PathBuf,
    shutdown: bool,
    archive_root: Option<PathBuf>,
    historical_antenna_archive: Option<historical_archive::Archive>,
    lens: Option<crate::lens_jobs::LensJobs>,
    hfss: Option<crate::hfss_service::Service>,
    hfss_verification: Option<hfss_verification::Service>,
    rfic: Option<crate::rfic_service::Service>,
    rfic_origin: String,
    designer: Option<crate::designer_http::Bridge>,
    designer_origin: String,
    designer_error: Option<String>,
    whole_device: Option<crate::whole_device_service::Service>,
    whole_device_origin: String,
    amplifier: Option<crate::amplifier_service::Service>,
    amplifier_origin: String,
    circuit: Option<crate::circuit_service::Service>,
    layout_em: Option<crate::layout_em_service::Service>,
    installed_identity: Option<crate::installed_identity::InstalledIdentity>,
    discovery: Option<crate::ado_service::Service>,
    discovery_endpoint: Option<ado_bridge::Endpoint>,
    antenna_profile: AntennaProfile,
    plan_memo: Mutex<Option<(Value, Arc<metaclaw_harp::scene::ScenePlan>)>>,
    validated_input: Option<metaclaw_studio::model::ValidatedSceneCandidate>,
    verify_memo: Option<crate::scene_results::VerifyMemo>,
    early_verification: Option<EarlyVerification>,
    #[cfg(test)]
    plan_memo_hits: std::sync::atomic::AtomicUsize,
    suite_models: Option<crate::suite_service::models::Models>,
    suite_remote: Option<crate::suite_service::connections::Connections>,
    t1: Option<crate::t1_service::application::Service>,
    filter: Option<crate::filter_service::Service>,
    filter_designer: crate::filter_designer_service::Service,
    board: crate::board_service::Service,
    /// RT-013: the board owner while it is lent to one request's thread.
    board_loan: BoardLoan,
    geometry: crate::board_service::Service,
    flexible: Option<crate::flexible_service::Service>,
    flexible_origin: String,
    t1_origin: String,
    suite_profiles: Option<crate::suite_service::profiles::Profiles>,
    suite_identity: Option<crate::installed_identity::suite::SuiteIdentity>,
    suite_profile_error: Option<String>,
    suite_learning: Option<crate::suite_service::learning_tools::Service>,
    suite_circuits: Option<crate::suite_service::circuits::Circuits>,
    suite_circuit_errors: BTreeMap<String,String>,
    suite_prepared_families: Option<crate::suite_service::prepared_families::PreparedFamilies>,
    suite_prepared_family_error: Option<String>,
    copper_bank: copper_edit_bank::Service,
    unit_cell_harp: Option<crate::unit_cell_harp::Service>,
}
fn circuit_browser_origin_allowed(request_origin: &str, local_origin: &str, trusted_origin: Option<&str>) -> bool {
    request_origin == local_origin || trusted_origin == Some(request_origin)
}
impl State {
    fn circuit_api(&mut self,tail:&str,post:bool,input:Option<Value>,request_origin:&str,local_origin:&str,trusted_origin:Option<&str>)->Result<Value>{
        if !circuit_browser_origin_allowed(request_origin,local_origin,trusted_origin){return Err("Circuit browser owner differs".into());}
        if self.circuit.is_none()&&!post&&tail=="capabilities"{return Ok(json!({"available":false,"ready":false,"reason":"No circuit worker configured","physical_qualified":false}));}
        if post&&tail=="jobs"&&self.external_compute_busy("circuit"){return Err("Another compute owner is active or unfenced".into());}
        self.circuit.as_mut().ok_or("Circuit service is not configured")?.request(tail,post,input).map_err(Into::into)
    }
    fn layout_em_api(&mut self,tail:&str,post:bool,input:Option<Value>,request_origin:&str,local_origin:&str,trusted_origin:Option<&str>)->Result<Value>{
        if !circuit_browser_origin_allowed(request_origin,local_origin,trusted_origin){return Err("Layout EM browser owner differs".into());}
        if self.layout_em.is_none()&&!post&&tail=="capabilities"{return Ok(json!({"schema":"metaclaw.layout-em-worker-capabilities/1","available":false,"ready":false,"reason":"No layout EM worker configured","physical_qualified":false}));}
        if post&&tail=="jobs"&&self.external_compute_busy("layout-em"){return Err("Another compute owner is active or unfenced".into());}
        self.layout_em.as_mut().ok_or("Layout EM service is not configured")?.request(tail,post,input).map_err(Into::into)
    }
    fn external_compute_busy(&self, owner: &str) -> bool {
        (owner != "assistant" && self.assistant.busy())
            || (owner != "antenna" && (self.active.is_some() || self.unknown || self.discovery_busy()))
            || (owner != "lens" && self.lens.as_ref().is_some_and(|s| s.busy()))
            || (owner != "hfss" && self.hfss.as_ref().is_some_and(|s| s.busy()))
            || (owner != "hfss-verification" && self.hfss_verification.as_ref().is_some_and(|s| s.busy()))
            || (owner != "reduced" && self.whole_device.as_ref().is_some_and(|s| s.busy()))
            || (owner != "amplifier" && self.amplifier.as_ref().is_some_and(|s| s.busy()))
            || (owner != "circuit" && self.circuit.as_ref().is_some_and(|s| s.busy()))
            || (owner != "layout-em" && self.layout_em.as_ref().is_some_and(|s| s.busy()))
            || (owner != "unit-cell" && self.unit_cell_harp.as_ref().is_some_and(|s| s.busy()))
            || (owner != "t1" && self.t1.as_ref().is_some_and(|s| s.busy()))
            || (owner != "rfic" && self.rfic.as_ref().is_some_and(|s| s.busy()))
            || (owner != "filter" && self.filter.as_ref().is_some_and(|s| s.busy()))
            || (owner != "filter-designer" && self.filter_designer.busy())
            || (owner != "flexible" && self.flexible.as_ref().is_some_and(|s| s.busy()))
            || (owner != "board-assistant" && self.board_assistant_busy())
            || (owner != "geometry-assistant" && self.geometry.assistant_busy())
            || (owner != "designer" && (self.designer_error.is_some() || self.designer.as_ref().is_some_and(|s| s.busy() || s.unresolved())))
    }
    fn with_installation(&self, mut engine: Value) -> Value {
        if let Some(identity) = &self.installed_identity {
            engine["installation_status"] = json!("installed");
            engine["installation"] = identity.health();
        }
        if let Some(identity) = &self.suite_identity {
            engine["installation_status"] = json!("installed");
            engine["installation"] = identity.health();
        }
        engine
    }
    fn validate_dispatch_input(&mut self, r: &Value) -> Result<()> {
        if !self.validated_input.as_ref().is_some_and(|proof| proof.matches(&r["scene"], &r["candidate"])) {
            self.validated_input = Some(metaclaw_studio::model::ValidatedSceneCandidate::new(
                &r["scene"], &r["candidate"],
            )?);
        }
        Ok(())
    }
    fn dispatch_native(&mut self, r: Value, owner: Option<&str>) -> Result<Value> {
        let accepted = Instant::now();
        let accepted_unix_ns = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?.as_nanos().to_string();
        if self.external_compute_busy("antenna") {
            return Err(
                "another compute owner is active or unfenced; finish or cancel it first".into(),
            );
        }
        if owner.is_none() && self.discovery_busy() {
            return Err(
                "discovery owns the numerical evaluator; stop or finish that campaign first".into(),
            );
        }
        if !request_keys(&r, true) {
            return Err(
                "Unknown or missing request fields; output/source overrides are unsupported".into(),
            );
        }
        if self.active.is_some() || self.unknown {
            return Err("active or uncertain solve must be reconciled".into());
        }
        let readiness = self.readiness(&r);
        if readiness["ready"] != true {
            return Err("installed Rust request admission refused".into());
        }
        self.validate_dispatch_input(&r)?;
        if !self.general_scene()
            && r["candidate"]
                != json!({"id":"initial","conductor_ids":r["scene"]["initial_conductor_ids"]})
        {
            return Err("candidate differs from absolute frozen scene".into());
        }
        // Physical admission above precedes any deferred GPU context startup.
        let admission_s = accepted.elapsed().as_secs_f64();
        let worker_reused = self.worker.pid().is_some();
        let worker_start = Instant::now();
        if let Err(error) = self.worker.start() {
            self.unknown = self.worker.phase() == crate::worker_registry::Phase::CompletionUnknown;
            return Err(error);
        }
        let worker_start_s = worker_start.elapsed().as_secs_f64();
        require_material_model_worker(readiness.get("material_models"), self.worker.ready_identity())?;
        let dispatch_prepare = Instant::now();
        let (design, model) = if self.general_scene() {
            (String::from("scene"), r.clone())
        } else {
            let (design, model) = self
                .models
                .iter()
                .find(|(_, m)| metaclaw_studio::model::same_data(&m["scene"], &r["scene"]))
                .ok_or("profile not found")?;
            (design.clone(), model.clone())
        };
        let id = match owner {
            Some(owner) if crate::studio_history::valid_id(owner) => owner.to_string(),
            Some(_) => return Err("invalid preallocated native owner".into()),
            None => id()?,
        };
        if self.jobs.contains_key(&id) || self.root.join(format!("{id}.json")).exists() {
            return Err("native job identity is already reserved".into());
        }
        let job = json!({"id":id,"status":"queued","algorithm":"evaluate","scene":r["scene"],"solver":r["solver"],"settings":r["settings"],"requested_candidate":r["candidate"],"candidates":[],"best_candidate_id":null,
            "progress":{},"resources":{},"error":null,
            "started_unix_ms":std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_millis()});
        let command = json!({"command":"solve","request_id":id,"design_id":design,"model":model});
        self.jobs.insert(id.clone(), job);
        self.save(&id)?;
        self.active = Some(id.clone());
        self.early_verification = None;
        self.active_started = Some(accepted);
        let dispatch_prepare_s = dispatch_prepare.elapsed().as_secs_f64();
        let worker_send = Instant::now();
        if let Err(e) = self.worker.send(&command) {
            self.unknown = true;
            self.jobs.get_mut(&id).unwrap()["status"] = json!("interrupted");
            self.save(&id)?;
            return Err(e);
        }
        self.jobs.get_mut(&id).unwrap()["application_dispatch_timing"] = json!({
            "admission_s":admission_s,"worker_start_s":worker_start_s,
            "accepted_unix_ns":accepted_unix_ns,
            "dispatch_prepare_s":dispatch_prepare_s,"worker_send_s":worker_send.elapsed().as_secs_f64(),
            "accepted_to_dispatch_s":accepted.elapsed().as_secs_f64(),
            "worker_process_reused":worker_reused,"worker_pid":self.worker.pid(),
            "scope":"host monotonic wall clock; worker_start includes handshake only when first started"});
        Ok(Self::status_reply(self.jobs[&id].clone()))
    }
    fn hfss_api(&mut self, path: &str, post: bool, request: Value) -> Result<Value> {
        if path == "/api/hfss/jobs" && post && self.external_compute_busy("hfss") {
            return Err("another compute owner is active or unfenced".into());
        }
        if path == "/api/hfss/capabilities" && !post {
            return Ok(self.hfss.as_ref().map_or_else(
                || json!({"available":false,"reason":"No installed HFSS coordinator configured","analyze_authorized":false}),
                crate::hfss_service::Service::capabilities,
            ));
        }
        let hfss = self
            .hfss
            .as_mut()
            .ok_or("HFSS coordinator is not configured")?;
        if path == "/api/hfss/jobs" {
            return Ok(if post {
                hfss.dispatch(request)?
            } else {
                hfss.list()?
            });
        }
        let tail = path
            .strip_prefix("/api/hfss/jobs/")
            .ok_or("unsupported HFSS route")?;
        if let Some((id, action)) = tail.split_once('/') {
            return Ok(match (post, action) {
                (true, "cancel") => hfss.cancel(id)?,
                (false, "input") => hfss.input(id)?,
                (false, "result") => hfss.result(id)?,
                _ => return Err("unsupported HFSS job route or method".into()),
            });
        }
        if post {
            return Err("unsupported HFSS job method".into());
        }
        Ok(hfss.status(tail)?)
    }
    fn general_scene(&self) -> bool {
        self.antenna_profile != AntennaProfile::FrozenCopper
    }
    fn profile(&self) -> &'static str {
        match self.antenna_profile {
            AntennaProfile::GeneralPecDirect => SCENE_PROFILE,
            AntennaProfile::GeneralPecModes => SCENE_MODES_PROFILE,
            AntennaProfile::FrozenCopper => PROFILE,
        }
    }
    fn scene_plan(
        &self,
        r: &Value,
    ) -> std::result::Result<Arc<metaclaw_harp::scene::ScenePlan>, String> {
        let key = json!({"scene":r["scene"],"candidate":r.get("candidate"),"settings":r["settings"]});
        let mut memo = self.plan_memo.lock().map_err(|_| "scene plan memo poisoned")?;
        if let Some((old_key, plan)) = memo.as_ref()
            && !r.get("candidate").is_some_and(Value::is_null)
            && metaclaw_harp::scene::reuse::exact_json(old_key, &key)
        {
            #[cfg(test)]
            self.plan_memo_hits.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Ok(Arc::clone(plan));
        }
        let plan = if self.antenna_profile == AntennaProfile::GeneralPecModes {
            metaclaw_harp::scene::ScenePlan::from_mode_request(
                &r["scene"],
                r.get("candidate"),
                &r["settings"],
            )
            .map(|(plan, _)| plan)
        } else {
            metaclaw_harp::scene::ScenePlan::from_request(
                &r["scene"],
                r.get("candidate"),
                &r["settings"],
            )
        }?;
        let plan = Arc::new(plan);
        *memo = Some((key, Arc::clone(&plan)));
        Ok(plan)
    }
    fn scene_modes(&self) -> Value {
        if self.antenna_profile == AntennaProfile::GeneralPecModes {
            json!(["direct", "hybrid", "hybrid_response", "adaptive"])
        } else {
            json!(["direct"])
        }
    }
    fn lens_api(&mut self, path: &str, post: bool, request: Value) -> Result<Value> {
        if path == "/api/lens/jobs" && post && self.external_compute_busy("lens") {
            return Err("another compute owner is active or unfenced".into());
        }
        if path == "/api/lens/capabilities" && !post {
            return Ok(if let Some(lens) = &self.lens {
                lens.configured_capabilities()
            } else {
                json!({"schema":"metaclaw.lens-capabilities/1","available":false,"reason":"No lens implementation identity configured for this private runtime","full_wave":false,"scientific_validation":false})
            });
        }
        let lens = self
            .lens
            .as_mut()
            .ok_or("lens execution is not configured")?;
        if path == "/api/lens/jobs" {
            return if post {
                Ok(lens.dispatch(request)?)
            } else {
                Ok(lens.list()?)
            };
        }
        let tail = path
            .strip_prefix("/api/lens/jobs/")
            .ok_or("unsupported lens route")?;
        if let Some((id, action)) = tail.split_once('/') {
            return match (post, action) {
                (true, "cancel") => Ok(lens.cancel(id)?),
                (false, "input") => Ok(lens.input(id)?),
                (false, "result") => Ok(lens.reopen(id)?),
                _ => Err("unsupported lens job route or method".into()),
            };
        }
        if post {
            return Err("unsupported lens job method".into());
        }
        Ok(lens.status(tail)?)
    }
    fn lens_artifact(&mut self, path: &str) -> Result<Option<(String, Vec<u8>)>> {
        let Some(tail) = path.strip_prefix("/api/lens/jobs/") else {
            return Ok(None);
        };
        let Some((id, name)) = tail.split_once("/artifacts/") else {
            return Ok(None);
        };
        let lens = self
            .lens
            .as_mut()
            .ok_or("lens execution is not configured")?;
        Ok(Some((name.into(), lens.artifact(id, name)?)))
    }
    fn result(&self, id: &str) -> Result<(Value, PathBuf)> {
        if let Some(job) = self.jobs.get(id) {
            return Ok((job.clone(), self.root.join("outputs").join(id)));
        }
        if let Some(root) = &self.archive_root
            && let Some(result) = if self.general_scene() {
                crate::scene_results::reopen(root, id)?
            } else {
                crate::studio_history::reopen(root, id, &self.models)?
            }
        {
            return Ok(result);
        }
        Err("job absent".into())
    }
    fn status_reply(mut job: Value) -> Value {
        // Older jobs only recorded progress when a worker emitted it. Leave
        // candidate resources on the result and preserve any job-level reports.
        if let Some(fields) = job.as_object_mut() {
            fields.entry("progress").or_insert_with(|| json!({}));
            fields.entry("resources").or_insert_with(|| json!({}));
            fields.entry("error").or_insert(Value::Null);
        }
        if metaclaw_studio::model::job_active(&job) {
            job["job_status_wait_max_ms"] = json!(job_wait::MAX_WAIT_MS);
        }
        job
    }
    fn close_worker(&mut self) -> Result<Value> {
        if self.discovery_busy() {
            return Err(
                "discovery owns the numerical evaluator; close its controller first".into(),
            );
        }
        match self.worker.close() {
            Ok(receipt) => Ok(receipt),
            Err(error) => {
                self.unknown = true;
                write(
                    &self.root.join(format!("CLOSE_FAILURE-{}.json", id()?)),
                    &json!({"worker_pid":self.worker.pid(),"cleanup_verified":false,"error":error.to_string()}),
                )?;
                Err(error)
            }
        }
    }
    fn settings() -> Value {
        json!({"seconds":600,"host_memory_bytes":34359738368u64,"device_memory_bytes":27917287424u64,"storage_bytes":8589934592u64,"time_steps":23766,"duration_ns":0.3,"harp_mode":"direct","numerical_profile_id":PROFILE})
    }
    fn readiness(&self, r: &Value) -> Value {
        if self.general_scene() {
            if crate::scene_feature_routes::wave_requested(r) {
                if !request_keys(r, r.get("candidate").is_some())
                    || self.unknown
                    || self.worker.is_closed()
                {
                    return json!({"schema":"metaclaw.antenna-readiness/1","scene_id":r["scene"]["id"],"scene_revision":r["scene"]["revision"],"solver":r["solver"],"ready":false,"requirements":[{"id":"rust_scene_direct","status":"unavailable","message":"HARP scene Direct requires exact request fields and known live worker ownership"}]});
                }
                return crate::scene_feature_routes::wave_readiness(r, self.profile());
            }
            let plan = if request_keys(r, r.get("candidate").is_some())
                && r["solver"] == "harp_v1"
                && !self.unknown
                && !self.worker.is_closed()
            {
                self.scene_plan(r)
            } else {
                Err("HARP scene Direct requires exact request fields and known live worker ownership".into())
            };
            return match plan {
                Ok(plan) => {
                    let mut readiness = json!({"schema":"metaclaw.antenna-readiness/1","scene_id":r["scene"]["id"],"scene_revision":r["scene"]["revision"],"solver":r["solver"],"ready":true,"requirements":[],"profile_id":self.profile(),"resource":plan.resource(),"requested_mode":r["settings"]["harp_mode"],"actual_mode":"determined by native execution","runtime_resource_check":"performed again before native allocation","scientific_qualification":false});
                    if let Some(models) = plan.resource().get("material_models") {
                        readiness["material_models"] = models.clone();
                    }
                    readiness
                }
                Err(error) => {
                    json!({"schema":"metaclaw.antenna-readiness/1","scene_id":r["scene"]["id"],"scene_revision":r["scene"]["revision"],"solver":r["solver"],"ready":false,"requirements":[{"id":"rust_scene_direct","status":"unavailable","message":error}]})
                }
            };
        }
        let exact = self
            .models
            .values()
            .any(|m| metaclaw_studio::model::same_data(&r["scene"], &m["scene"]));
        let ready = exact
            && request_keys(r, r.get("candidate").is_some())
            && r["solver"] == "harp_v1"
            && metaclaw_studio::model::same_data(&r["settings"], &Self::settings())
            && !self.unknown
            && !self.worker.is_closed();
        json!({"schema":"metaclaw.antenna-readiness/1","scene_id":r["scene"]["id"],"scene_revision":r["scene"]["revision"],"solver":r["solver"],"ready":ready,"requirements":if ready{json!([])}else{json!([{"id":"frozen_rust_profile","status":"unavailable","message":"Requires an exact installed six-design profile, frozen settings and known worker lifecycle"}])}})
    }
    fn save(&self, id: &str) -> Result<()> {
        write(&self.root.join(format!("{id}.json")), &self.jobs[id])
    }
    #[cfg(test)]
    fn consume(&mut self) -> Result<()> {
        let mut pending = Vec::new();
        self.consume_deferred(&mut pending).and(self.flush_job_timing(&mut pending))
    }
    fn flush_job_timing(&self, pending: &mut Vec<String>) -> Result<()> {
        for id in pending.drain(..) {
            write(&self.root.join(format!("{id}.timing.json")), &self.jobs[&id]["application_timing"])?;
        }
        Ok(())
    }
    fn start_early_verification(&mut self, id: String) {
        let started = Instant::now();
        let mut timing = crate::scene_results::VerifyTiming::default();
        let mut validate_job_s = 0.;
        let completed = (|| {
            if self.early_verification.is_some() {
                return Err("duplicate durable result event".into());
            }
            let mut job = self.jobs.get(&id).ok_or("active job missing")?.clone();
            job["status"] = json!("succeeded");
            job["best_candidate_id"] = job["requested_candidate"]["id"].clone();
            let result = crate::scene_results::verify_durable(
                &self.root.join("outputs").join(&id), &job, &mut self.verify_memo,
                self.plan_memo.get_mut().map_err(|_| "scene plan memo poisoned")?.as_ref(),
                &mut timing,
            )?;
            job["candidates"] = json!([{"candidate":job["requested_candidate"],"result":result,
                "score":{"value":0.,"kind":"single_evaluation_no_optimization"}}]);
            let validate = Instant::now();
            let validation = metaclaw_studio::model::validate_job_with_input(
                &job, None, Some(&id), self.validated_input.as_ref());
            validate_job_s = validate.elapsed().as_secs_f64();
            let candidates = job["candidates"].take();
            Ok((job["best_candidate_id"].take(), candidates, validation))
        })();
        self.early_verification = Some(EarlyVerification {
            id, completed, verification_s: started.elapsed().as_secs_f64(), timing, validate_job_s,
        });
    }
    fn consume_deferred(&mut self, pending_timing: &mut Vec<String>) -> Result<()> {
        self.worker.before_drain();
        // A noisy worker cannot monopolize the HTTP/control loop. Remaining
        // events stay in the bounded queue until the next turn.
        let drain_started = Instant::now();
        let mut progress_dirty = None;
        for _ in 0..64 {
            if drain_started.elapsed() >= Duration::from_millis(25) {
                break;
            }
            let Ok(v) = self.worker.try_recv() else {
                break;
            };
            let Some(id) = self.active.clone() else {
                if !self.unknown && v["event"] == "closed" && v["closure_kind"] == "idle_timeout" {
                    match self.worker.observe_idle_close(&v) {
                        Ok(()) => continue,
                        Err(error) => {
                            self.unknown = true;
                            write(&self.root.join(format!("IDLE_WORKER_FAILURE-{}.json", id()?)),
                                &json!({"event":"invalid_idle_close","worker_pid":self.worker.pid(),
                                    "error":error.to_string(),"cleanup_verified":false,"completion_unknown":true}))?;
                            continue;
                        }
                    }
                }
                if crate::worker_stream::unexpected_idle_event(&v, self.worker.is_closed())
                    && !self.unknown
                {
                    self.unknown = true;
                    write(
                        &self
                            .root
                            .join(format!("IDLE_WORKER_FAILURE-{}.json", id()?)),
                        &json!({"event":"unexpected_idle_worker_event","worker_pid":self.worker.pid(),"cleanup_verified":false,"completion_unknown":true}),
                    )?;
                }
                continue;
            };
            if v["request_id"].as_str().is_some_and(|r| r != id) {
                self.unknown = true;
                return Err("native result owner differs".into());
            }
            if v["event"] == "result_durable"
                && self.antenna_profile == AntennaProfile::GeneralPecDirect
                && v["request_id"].as_str() == Some(id.as_str())
            {
                self.start_early_verification(id);
                continue;
            }
            let terminal_received_s = self.active_started.map(|start| start.elapsed().as_secs_f64());
            let worker_through_delivery_readback_s = v["request_through_delivery_readback_s"].as_f64();
            let result_handling = Instant::now();
            let mut verify_timing = crate::scene_results::VerifyTiming::default();
            let mut validate_job_s = 0.;
            let mut early_verification_s = 0.;
            let j = self.jobs.get_mut(&id).ok_or("active job missing")?;
            match v["event"].as_str() {
                Some("progress" | "preparing") => {
                    j["status"] = json!("running");
                    j["progress"] = v;
                    // Progress is a snapshot, not a transaction. Persist the
                    // newest snapshot once per drain instead of serializing the
                    // complete scene for every queued numerical step message.
                    progress_dirty = Some(id.clone());
                    continue;
                }
                Some("result") => {
                    let r = &v["result"];
                    if r["native_run_id"] != id
                        || !crate::scene_feature_routes::has_completion_fence(r)
                    {
                        self.unknown = true;
                        j["status"] = json!("interrupted");
                    } else if r["status"] == "cancelled" {
                        j["status"] = json!("cancelled");
                        j["cleanup"] = r.clone();
                    } else if crate::scene_feature_routes::is_feature_result(r)
                        && r["status"] == "completed"
                    {
                        if self.early_verification.as_ref().is_some_and(|early| early.id == id) {
                            self.early_verification = None;
                        }
                        j["status"] = json!("succeeded");
                        j["best_candidate_id"] = j["requested_candidate"]["id"].clone();
                        match crate::scene_feature_routes::verify(
                            &self.root.join("outputs").join(&id), j, r,
                        ) {
                            Ok(result) => {
                                j["candidates"] = json!([{"candidate":j["requested_candidate"],"result":result,"score":{"value":0.,"kind":"single_evaluation_no_optimization"}}]);
                                let validate_job_started = Instant::now();
                                let validation = metaclaw_studio::model::validate_job_with_input(
                                    j, None, Some(&id), self.validated_input.as_ref(),
                                );
                                validate_job_s = validate_job_started.elapsed().as_secs_f64();
                                if let Err(e) = validation {
                                    j["status"] = json!("interrupted");
                                    j["error"] = json!(e);
                                    self.unknown = true;
                                }
                            }
                            Err(e) => {
                                j["status"] = json!("interrupted");
                                j["error"] = json!(e);
                                self.unknown = true;
                            }
                        }
                    } else if r["status"] == "completed" && r["fresh_solve_performed"] == true {
                        if let Some(early) = self.early_verification.take() {
                            if early.id != id { return Err("durable result owner differs".into()); }
                            let (best, candidates, validation) = early.completed?;
                            crate::scene_results::bind_delivery(
                                &self.root.join("outputs").join(&id),
                                &candidates[0]["result"], r,
                            )?;
                            early_verification_s = early.verification_s;
                            verify_timing = early.timing;
                            validate_job_s = early.validate_job_s;
                            if let Err(e) = validation {
                                j["status"] = json!("interrupted");
                                j["error"] = json!(e);
                                self.unknown = true;
                            } else {
                                j["status"] = json!("succeeded");
                            }
                            j["best_candidate_id"] = best;
                            j["candidates"] = candidates;
                        } else {
                        j["status"] = json!("succeeded");
                        j["best_candidate_id"] = j["requested_candidate"]["id"].clone();
                        let result = if self.antenna_profile == AntennaProfile::GeneralPecModes {
                            crate::scene_results::verify_modes(
                                &self.root.join("outputs").join(&id),
                                j,
                                r,
                            )?
                        } else if self.antenna_profile != AntennaProfile::FrozenCopper {
                            crate::scene_results::verify_cached_timed(
                                &self.root.join("outputs").join(&id),
                                j,
                                r,
                                &mut self.verify_memo,
                                self.plan_memo.get_mut().map_err(|_| "scene plan memo poisoned")?.as_ref(),
                                &mut verify_timing,
                            )?
                        } else {
                            json!({"scene_ref":{"id":j["scene"]["id"],"revision":j["scene"]["revision"]},"candidate":j["requested_candidate"],"solver":"harp_v1","frequencies_hz":[60e9],"reference_ohm":50,"s11":[r["s11"]],"impedance_ohm":[r["zin"]],"resources":r,"evidence":{"execution":"completed","native_run_id":id,"fresh_solve_performed":true,"implementation":"Rust physical preparation and Rust GPU kernels"},"fields":{"available":true,"file":"payload.npz","points":5038},"powers":r["powers"]})
                        };
                        j["candidates"] = json!([{"candidate":j["requested_candidate"],"result":result,"score":{"value":0.,"kind":"single_evaluation_no_optimization"}}]);
                        let validate_job_started = Instant::now();
                        let validation = metaclaw_studio::model::validate_job_with_input(
                            j, None, Some(&id), self.validated_input.as_ref(),
                        );
                        validate_job_s = validate_job_started.elapsed().as_secs_f64();
                        if let Err(e) = validation {
                            j["status"] = json!("interrupted");
                            j["error"] = json!(e);
                            self.unknown = true;
                        }
                        }
                    } else {
                        j["status"] = json!("interrupted");
                        self.unknown = true;
                    }
                    self.active = None;
                }
                Some("failed") => {
                    j["status"] = json!(if v["gpu_cleanup_verified"] == true {
                        "failed"
                    } else {
                        "interrupted"
                    });
                    j["error"] = v.clone();
                    self.unknown = v["gpu_cleanup_verified"] != true;
                    self.active = None;
                }
                Some("connection_lost" | "protocol_failure" | "closed") => {
                    j["status"] = json!("interrupted");
                    // Keep failure and partial work unscored. An exact fenced
                    // remote close may retire this owner after local child exit.
                    self.unknown = self.worker.observe_failure_close(&v, &id).is_err();
                    j["error"] = v;
                    self.active = None;
                }
                _ => continue,
            }
            self.early_verification = None;
            let result_handling_s = result_handling.elapsed().as_secs_f64();
            let result_save = Instant::now();
            self.save(&id)?;
            let durable_job_write_s = result_save.elapsed().as_secs_f64();
            progress_dirty = None;
            if self.active.is_none()
                && let Some(start) = self.active_started.take()
            {
                let dispatch = self.jobs[&id]["application_dispatch_timing"].clone();
                let round_trip_s = terminal_received_s.zip(dispatch["accepted_to_dispatch_s"].as_f64())
                    .map(|(terminal, sent)| terminal - sent);
                let verified_durable_unix_ns = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)?.as_nanos().to_string();
                let timing = json!(crate::studio_history::SceneTiming {
                    accepted_to_verified_durable_s: start.elapsed().as_secs_f64(),
                    verified_durable_unix_ns,
                    dispatch,
                    dispatch_to_terminal_received_s: round_trip_s,
                    worker_through_delivery_readback_s,
                    result_verification_and_update_s: result_handling_s,
                    durable_job_write_s,
                    early_result_verification_s: early_verification_s,
                    verification_scene_plan_s: verify_timing.scene_plan_s,
                    verification_prepare_forward_s: verify_timing.prepare_forward_s,
                    verification_array_checks_s: verify_timing.arrays_s,
                    verification_validate_job_s: validate_job_s,
                    endpoint: crate::studio_history::DURABLE_TIMING_ENDPOINT,
                    scope: "host monotonic wall clock; dispatch-to-terminal includes worker execution, transport and control-loop wait; verification is separate",
                });
                self.jobs.get_mut(&id).ok_or("job missing")?["application_timing"] = timing;
                pending_timing.push(id);
            }
        }
        if let Some(id) = progress_dirty {
            self.save(&id)?;
        }
        if self.active.is_none() && !self.unknown
            && let Err(error) = self.worker.poll_idle_close() {
                self.unknown = true;
                write(&self.root.join(format!("IDLE_WORKER_FAILURE-{}.json", id()?)),
                    &json!({"event":"idle_close_exit_unconfirmed","worker_pid":self.worker.pid(),
                        "error":error.to_string(),"cleanup_verified":false,"completion_unknown":true}))?;
            }
        Ok(())
    }
    fn hfss_verification_api(&mut self, path: &str, post: bool, r: &Value) -> Result<Option<Value>> {
        if post && matches!(path, "/readiness" | "/evaluations") && r["solver"] == "ansys_pyaedt" {
            let source = r["source_job_id"].as_str().filter(|id| hfss_verification::valid_job_id(id))
                .and_then(|id| self.result(id).ok().map(|(job, _)| job));
            let busy = self.external_compute_busy("hfss-verification");
            if path == "/readiness" {
                let reply = match &self.hfss_verification {
                    Some(service) => service.readiness(r, source.as_ref(), busy),
                    None => {
                        let mut reply = hfss_verification::unconfigured_readiness(r);
                        hfss_verification::apply_unconfigured_context(&mut reply, r, source.as_ref(), busy);
                        reply
                    }
                };
                return Ok(Some(reply));
            }
            let service = self.hfss_verification.as_mut().ok_or(hfss_verification::NOT_CONFIGURED)?;
            return service.submit(r, source.as_ref(), busy).map(Some);
        }
        if let Some(tail) = path.strip_prefix("/jobs/")
            && let Some(service) = self.hfss_verification.as_mut()
        {
            if !post && service.owns(tail) {
                return service.status(tail).map(Some);
            }
            if post && let Some(id) = tail.strip_suffix("/cancel") && service.owns(id) {
                return service.stop(id).map(Some);
            }
        }
        Ok(None)
    }

    fn api(&mut self, path: &str, post: bool, r: Value) -> Result<Value> {
        if path == "/api/lifecycle/status" && !post {
            return Ok(json!({"schema":"metaclaw.runtime-lifecycle/1","running":true,
                "shutdown_allowed":!self.external_compute_busy("tray") && !self.copper_bank.preparing(),
                "active_or_uncertain":self.external_compute_busy("tray"),
                "copper_edit_bank_preparation_active":self.copper_bank.preparing()}));
        }
        // This check and cleanup run in the same serialized HTTP dispatch. Never
        // use a prior status observation as authorization to cancel active work.
        let path = if path == "/api/lifecycle/shutdown-idle" && post {
            if self.external_compute_busy("tray") || self.copper_bank.preparing() {
                return Err("Runtime is busy or completion is uncertain; active work was preserved".into());
            }
            "/api/shutdown"
        } else { path };
        if path.starts_with("/api/closed-form/v1/") {return closed_form_bridge::dispatch(path,post,r).map_err(Into::into);}
        if let Some(tail) = path.strip_prefix(crate::rfic_math::PREFIX) {
            return crate::rfic_math::dispatch(tail, post, r).map_err(Into::into);
        }
        if let Some(tail)=path.strip_prefix(crate::unit_cell_harp::PREFIX) {let busy=self.external_compute_busy("unit-cell");return crate::unit_cell_harp::dispatch(self.unit_cell_harp.as_mut(),busy,tail,post,r).map_err(Into::into);}
        if unit_cell_bridge::owns(path) {return self.unit_cell_api(path,post,r);}
        if path.starts_with(&format!("{API}/reduced/")) {
            let external_busy = self.external_compute_busy("reduced");
            return whole_device_bridge::dispatch(
                self.whole_device.as_mut(),
                external_busy,
                path,
                post,
                r,
            )
            .map_err(Into::into);
        }
        if path.starts_with("/api/rfic/") {
            return self.rfic_api(path, post, r);
        }
        if path.starts_with(&format!("{API}/discover")) {
            return self.discovery_api(path, post, r);
        }
        if path.starts_with("/api/hfss/") {
            return self.hfss_api(path, post, r);
        }
        if path.starts_with("/api/lens/") {
            return self.lens_api(path, post, r);
        }
        if path == "/api/engine-health" && !post {
            // One GPU and one license probe per response; every branch below
            // returns the same `metaclaw.readiness/1` record and probe block.
            let gpu = crate::engine_health::system_gpu_probe();
            let license = crate::engine_health::system_ansys_license_probe();
            let probes = json!({"gpu":gpu,"license":{"ansys_hfss":{"probe":license,"readiness":crate::engine_health::license_readiness("Ansys HFSS license",&license)}}});
            // The package and route facts match `/api/suite/status`: a payload or
            // remote client on disk is the package, a saved route is the service.
            let configured = self.worker.configured();
            let profiles = self.suite_profiles.as_ref().and_then(|s|s.payload().ok()).unwrap_or(Value::Null);
            let harp_package = configured||profiles["profiles"].as_array().is_some_and(|rows|rows.iter().any(|row|row["local_payload_present"]==true||row["remote_client_present"]==true));
            let profile_error = self.suite_profile_error.clone();
            let no_route = !configured&&harp_package&&profile_error.is_none();
            let refusal = profile_error.as_deref().or(no_route.then_some("No HARP route is saved"));
            let route_action = (no_route||profile_error.is_some()).then_some("Open Solver engines, choose where HARP runs and save the route.");
            let readiness = |worker_status:&str| json!(crate::engine_health::harp_readiness(harp_package,worker_status,refusal,route_action,&gpu));
            if self.worker.pid().is_none() {
                let worker_status = match self.worker.phase(){crate::worker_registry::Phase::Configured=>"configured_not_started",crate::worker_registry::Phase::Unconfigured=>"not_configured",_=>"startup_failed"};
                let engine = json!({"available":configured,"configured":configured,"status":if configured{"package_configured"}else{"not_configured"},"worker_status":worker_status,"profile_id":self.profile(),"profile_accepting_requests":self.worker.can_dispatch()&&!self.unknown,"ready_for_execution":false,"scientific_ready":false,"domain":if self.general_scene(){"Admitted PEC Cartesian scenes; physical admission required"}else{"Exact retained finite-copper 60 GHz profiles only"},"readiness":readiness(worker_status)});
                return Ok(
                    json!({"schema":"metaclaw.engine-health/2","engines":{"harp_v1":self.with_installation(engine)},"probes":probes}),
                );
            }
            if self.general_scene() {
                let alive = self.worker.running()?;
                let worker_status = if self.unknown{"unknown"}else if self.worker.is_closed(){"closed"}else if !alive{"exited"}else if self.active.is_some(){"busy"}else{"idle"};
                let engine = json!({"status":"package_present","available":true,"profile_id":self.profile(),"profile_accepting_requests":alive && !self.worker.is_closed() && !self.unknown,"worker_status":worker_status,"readiness":readiness(worker_status),"restart_required":self.worker.idle_close_receipt().is_some(),"worker_close_reason":self.worker.idle_close_receipt().map(|r|r["closure_kind"].clone()),"modes":self.scene_modes(),"domain":"admitted PEC Cartesian scenes, rank-one 50ohm lumped port, sampled dielectric loss","ready_for_execution":false,"scientific_ready":false,"installation_status":"requires_installation_receipt"});
                return Ok(
                    json!({"schema":"metaclaw.engine-health/2","engines":{"harp_v1":self.with_installation(engine)},"probes":probes}),
                );
            }
            use crate::engine_health::{WorkerHealth, direct_profile};
            let worker_status = if self.unknown {
                WorkerHealth::CompletionUnknown
            } else if self.worker.is_closed() {
                WorkerHealth::Closed
            } else if !self.worker.running()? {
                // The reader may still hold the terminal close before EOF.
                // Exit alone admits no fence or new dispatch; consume() settles
                // ownership from the ordered events rather than this snapshot.
                WorkerHealth::Exited
            } else if self.active.is_some() {
                WorkerHealth::Busy
            } else {
                WorkerHealth::Idle
            };
            let mut engine = serde_json::to_value(direct_profile(PROFILE, self.models.keys().map(String::as_str).collect(), worker_status))?;
            engine["restart_required"] = json!(self.worker.idle_close_receipt().is_some());
            engine["worker_close_reason"] = self.worker.idle_close_receipt().map_or(Value::Null, |r|r["closure_kind"].clone());
            // Same record as the other branches, now with the GPU probe.
            let worker_status = engine["worker_status"].as_str().unwrap_or("completion_unknown").to_string();
            engine["readiness"] = readiness(&worker_status);
            return Ok(json!({"schema":"metaclaw.engine-health/2","engines":{"harp_v1":self.with_installation(engine)},"probes":probes}));
        }
        if path == "/api/hello" && !post {
            // scene.ris: the native RIS coverage relay (scene_ris) is always compiled in; the web
            // client's risScene gate requires this capability before it posts a coverage job.
            let mut capabilities = vec!["antenna.workspace", "suite.dashboard", "scene.ris"];
            if self.historical_antenna_archive.is_some() {capabilities.push("antenna.archive.read");}
            if self.filter_designer.available() {capabilities.push("filter.designer");}
            let (board_available, board_starting) = self.board_hello();
            if board_available {capabilities.push("board.studio");capabilities.push("board.assistant");} else if board_starting {capabilities.push("board.studio.starting");}
            if self.suite_learning.is_some() {capabilities.push("learning.tools");}
            if self.flexible.is_some() {capabilities.push("antenna.flexible.original-cpu");}
            if self.t1.is_some() {capabilities.push("rfic.circuit-t1");}
            if self.circuit.as_ref().is_some_and(|s|s.capabilities()["ready"]==true) {capabilities.push("circuit.cpu.numerical");}
            if self.layout_em.as_ref().is_some_and(|s|s.capabilities()["ready"]==true) {capabilities.push("layout.em.harp.cpu");}
            if let Some(service) = &self.layout_em {
                let layout = service.capabilities();
                if layout["ready"] == true {
                    if layout["worker"]["input_schemas"].as_array().is_some_and(|schemas| schemas.contains(&json!("metahz.layout-em-input/2"))) {
                        capabilities.push("layout.em.board");
                        capabilities.push("layout.em.artifacts");
                    }
                    if layout["worker"]["input_schemas"].as_array().is_some_and(|schemas| schemas.contains(&json!("metahz.layout-em-input/4"))) {
                        capabilities.push("layout.em.board.stack");
                    }
                    if layout["gpu"] == true { capabilities.push("layout.em.harp.cuda"); }
                }
            }
            if self.lens.is_some() {
                capabilities.push("lens.hemisphere.analytical");
            }
            if self.hfss.is_some() {
                capabilities.push("hfss.coordinator.no-analyze");
            }
            if self.hfss_verification.as_ref().is_some_and(|service| service.available()) {
                capabilities.push(hfss_verification::FEATURE);
            }
            if self.discovery.is_some() {
                capabilities.push("antenna.discovery.ado");
            }
            if self.whole_device.is_some() {
                capabilities.push("antenna.reduced.persisted-family.cpu");
            }
            if self.amplifier.is_some() {
                capabilities.push("rfic.amplifier.sg13g2");
            }
            if self.unit_cell_harp.as_ref().is_some_and(|s| s.installed()) {capabilities.push("unit-cell.harp");}
            return Ok(
                json!({"success":true,"product":"metaclaw","protocol":"metaclaw.configurator/1","contract":"metaclaw.webui-runtime/1","configurator":{"paired":true,"pairing_required":false,"origin_allowed":true,"multi_principal":false},"capabilities":capabilities,"implementation":"private-rust-runtime-v2"}),
            );
        }
        if path == "/api/shutdown" && post {
            // RT-013: a board request still on its own thread holds the board
            // owner; nothing is closed until it has been answered and returned.
            self.reclaim_board(false);
            if self.board_lent() {
                return Ok(json!({"event":"shutdown_pending","owned_resources_released":false,"board":{"request_in_flight":true}}));
            }
            if let Some(service)=self.designer.as_mut() {
                if service.busy() {return Err("Imported-HFSS operation is active; shutdown withheld".into());}
                let receipt=service.close()?;
                write(&self.root.join("DESIGNER_CLEANUP.json"),&receipt)?;
            }
            let assistant=self.assistant.close();
            if assistant["pending"]==true {return Ok(json!({"event":"shutdown_pending","owned_resources_released":false,"assistant":assistant}));}
            if assistant["cleanup_verified"]!=true {return Err("Assistant cleanup is unverified; shutdown withheld".into());}
            if let Some(service)=self.flexible.as_mut(){let receipt=service.close()?;write(&self.root.join("FLEXIBLE_CLEANUP.json"),&receipt)?;if receipt["cleanup_verified"]!=true{return Err("Flexible cleanup is unverified; shutdown withheld".into());}}
            if let Some(service) = self.filter.as_mut() {
                let receipt=service.close_bounded(Duration::from_millis(20))?;
                if receipt["cleanup_verified"]!=true {
                    return Ok(json!({"event":"shutdown_pending","owned_resources_released":false,"filter":receipt}));
                }
                write(&self.root.join("FILTER_CLEANUP.json"),&receipt)?;
            }
            if let Some(service) = self.t1.as_mut() {
                service.begin_close()?;
                let receipt = service.close_receipt();
                if receipt["controller_active"] == true {
                    return Ok(json!({"event":"shutdown_pending","owned_resources_released":false,"t1":receipt}));
                }
                let receipt = service.close()?;
                write(&self.root.join("T1_CLOSE.json"), &receipt)?;
                if receipt["cleanup_verified"] != true {
                    return Err("T1 cleanup is unverified; shutdown withheld".into());
                }
            }
            if let Some(service) = self.circuit.as_mut() {
                let receipt=service.close()?;
                write(&self.root.join("CIRCUIT_CLOSE.json"),&receipt)?;
                if receipt["cleanup_verified"]!=true {return Err("Circuit cleanup is unverified; shutdown withheld".into());}
            }
            if let Some(service) = self.layout_em.as_mut() {
                let receipt=service.close()?;
                write(&self.root.join("LAYOUT_EM_CLOSE.json"),&receipt)?;
                if receipt["cleanup_verified"]!=true {return Err("Layout EM cleanup is unverified; shutdown withheld".into());}
            }
            if let Some(service) = self.unit_cell_harp.as_mut() {
                let receipt=service.close();
                write(&self.root.join("UNIT_CELL_HARP_CLOSE.json"),&receipt)?;
                if receipt["cleanup_verified"]!=true {return Err("Unit-cell worker cleanup is unverified; shutdown withheld".into());}
            }
            if let Some(receipt) = self.close_copper_bank()? {
                write(&self.root.join(format!("COPPER_EDIT_BANK_CLOSE-{}.json", id()?)), &receipt)?;
                if receipt["cleanup_verified"] != true {return Err("Copper-edit bank cleanup is unverified; shutdown withheld".into());}
            }
            if let Some(service) = self.amplifier.as_mut() {
                service.begin_close()?;
                let receipt = service.close_receipt();
                if receipt["closed"] != true {
                    return Ok(
                        json!({"event":"shutdown_pending","owned_resources_released":false,"amplifier":receipt}),
                    );
                }
                write(&self.root.join("AMPLIFIER_CLOSE.json"), &receipt)?;
                if receipt["cleanup_verified"] != true {
                    return Err("amplifier cleanup is unverified; shutdown withheld".into());
                }
            }
            if let Some(pending) = self.begin_discovery_close()? {
                return Ok(pending);
            }
            if self.active.is_some() || self.unknown {
                return Err("shutdown requires known idle ownership".into());
            }
            if self.hfss_verification.as_ref().is_some_and(|service| service.busy()) {
                return Err("HFSS candidate verification is active or its cleanup is unresolved; shutdown withheld".into());
            }
            if let Some(hfss) = self.hfss.as_mut() {
                let receipt = hfss.close()?;
                if receipt["pending_owned_completion"] == true {
                    return Ok(
                        json!({"event":"shutdown_pending","owned_resources_released":false,"hfss":receipt}),
                    );
                }
                write(&self.root.join("HFSS_CLOSE.json"), &receipt)?;
                if receipt["closed"] != true || receipt["cleanup_verified"] != true {
                    return Err("HFSS cleanup is unverified; shutdown withheld".into());
                }
            }
            let closed = self.close_worker()?;
            if let Some(service) = self.whole_device.as_mut() {
                let receipt = service.close()?;
                write(&self.root.join("REDUCED_CLOSE.json"), &receipt)?;
                if receipt["cleanup_verified"] != true {
                    return Err("reduced worker cleanup is unverified; shutdown withheld".into());
                }
            }
            if let Some(lens) = self.lens.as_mut() {
                let receipt = lens.close()?;
                write(&self.root.join("LENS_CLOSE.json"), &receipt)?;
            }
            if let Some(receipt) = self.close_rfic()? {
                write(&self.root.join("RFIC_CLOSE.json"), &receipt)?;
            }
            if !self.filter_designer.close() {
                return Err("Filter Designer worker cleanup is unverified; shutdown withheld".into());
            }
            if !self.board.close() {
                return Err("Board service worker cleanup is unverified; shutdown withheld".into());
            }
            if !self.geometry.close() {
                return Err("Geometry service worker cleanup is unverified; shutdown withheld".into());
            }
            write(&self.root.join("SHUTDOWN.json"), &closed)?;
            self.shutdown = true;
            return Ok(closed);
        }
        let path = path.strip_prefix(API).ok_or("unsupported route")?;
        if let Some(reply) = self.hfss_verification_api(path, post, &r)? {
            return Ok(reply);
        }
        if path == "/catalog" && !post {
            if !self.worker.configured() {
                return Ok(
                    json!({"schema":"metaclaw.antenna-solvers/1","solvers":[],"preview_profiles":[],"scene_profiles":[],"available":false,"reason":"No antenna worker profile configured; dashboard and other installed services remain available"}),
                );
            }
            if self.general_scene() {
                let feature = self.hfss_verification.as_ref().map_or_else(
                    hfss_verification::unconfigured_feature, hfss_verification::Service::feature,
                );
                return Ok(
                    json!({"schema":"metaclaw.antenna-solvers/1","solvers":[{"id":"harp_v1","name":"MetaHz HARP","modes":self.scene_modes()}],"verification_features":[feature],"scene_features":crate::scene_feature_routes::catalog(),"preview_profiles":[],"supports_client_request_id":self.evaluation_capability(),"copper_edit_bank":{"protocol":copper_edit_bank::PROTOCOL,"route":copper_edit_bank::PREFIX},"legacy_unkeyed_requests":"accepted without replay protection","scene_profiles":[{"id":self.profile(),"conductor_model":"PEC","modes":self.scene_modes(),"scope":"Exact admission required; no inherited finite-copper benchmark qualification"}]}),
                );
            }
            return Ok(
                json!({"schema":"metaclaw.antenna-solvers/1","solvers":[{"id":"harp_v1","name":"HARP Rust Direct","modes":["direct"]}],"preview_profiles":[{"id":PROFILE,"enabled":true,"scope":"Private migration test; default runtime unchanged","settings":Self::settings(),"scenes":self.models.iter().map(|(id,m)|(id.clone(),m["scene"].clone())).collect::<serde_json::Map<String,Value>>()}]}),
            );
        }
        if path == "/readiness" && post {
            let mut readiness = self.readiness(&r);
            readiness["supports_client_request_id"] = json!(self.evaluation_capability());
            return Ok(readiness);
        }
        if path == "/evaluations" && post {
            return self.dispatch_native(r, None);
        }
        if let Some(tail) = path.strip_prefix("/jobs/") {
            let id = tail.split('/').next().ok_or("job missing")?;
            if id.len() != 32 || !id.bytes().all(|c| c.is_ascii_hexdigit()) {
                return Err("invalid job ID".into());
            }
            if post && tail == format!("{id}/resweep") {
                if !self.general_scene() {
                    return Err("Port re-sweep requires an antenna scene result.".into());
                }
                if self.active.is_some() || self.discovery_busy() {
                    return Err("Port re-sweep requires an idle antenna executor.".into());
                }
                let (job, output) = self.result(id)?;
                return port_resweep::resweep(&output, &job, &r);
            }
            if !post && tail == format!("{id}/fields") {
                let (job, output) = self.result(id)?;
                if job["status"] != "succeeded" {
                    return Err("completed owned result required".into());
                }
                if self.general_scene() {
                    return crate::scene_results::fields(&output, &job);
                }
                let model = self
                    .models
                    .values()
                    .find(|m| metaclaw_studio::model::same_data(&m["scene"], &job["scene"]))
                    .ok_or("field scene is outside installed profiles")?;
                return crate::field_view::load(&output, &job, model);
            }
            if post && tail == format!("{id}/cancel") {
                if self.active.as_deref() != Some(id) {
                    return Err("no active owned job".into());
                }
                self.worker.send(&json!({"command":"cancel"}))?;
            } else if post || tail != id {
                return Err("invalid job route".into());
            }
            return self.result(id).map(|(job, _)| Self::status_reply(job));
        }
        if path == format!("/profiles/{}/close", self.profile()) && post {
            if self.active.is_some() || self.unknown {
                return Err("cannot close uncertain/active profile".into());
            }
            return self.close_worker();
        }
        if path == format!("/profiles/{}/status", self.profile()) && !post {
            return Ok(
                json!({"active_job":self.active,"completion_unknown":self.unknown,"worker_closed":self.worker.is_closed(),"restart_required":self.worker.idle_close_receipt().is_some(),"worker_close_reason":self.worker.idle_close_receipt().map(|r|r["closure_kind"].clone()),"accepted_jobs":self.jobs.len(),"completed_jobs":self.jobs.values().filter(|j|j["status"]=="succeeded").count(),"owns_worker_pid":self.worker.pid()}),
            );
        }
        Err("unsupported route".into())
    }
}

/// RS-1: an installed host runs the board package of its manifest with the
/// managed Python that version.yaml names, never an interpreter from the
/// binding.
fn board_binding_admitted(c: &Config) -> Result<()> {
    if c.suite_manifest.is_some() && c.board_profile.as_ref().is_some_and(|b| b.python.is_some()) {
        return Err("Installed board_profile must not name a Python; the managed Python of version.yaml is used".into());
    }
    if c.suite_manifest.is_some() && c.geometry_profile.as_ref().is_some_and(|config| config.python.is_some()) {
        return Err("Installed geometry_profile must use the registered Geometry CAD runtime".into());
    }
    Ok(())
}

/// RS-1: the bound board package is the installed payload's.
fn verify_board_package(identity: &crate::installed_identity::suite::SuiteIdentity, config: &crate::board_service::Config) -> Result<()> {
    identity.verify_file(&config.python_package_root.join("metaclaw_board/worker.py"), "board/python/metaclaw_board/worker.py")?;
    Ok(())
}

pub fn serve(c: Config) -> Result<()> {
    if c.suite_manifest.is_some() {
        antenna_assistant::configure_installed_aedt(&std::env::current_exe()?, c.archive_root.as_deref());
    }
    serve_as(c, &std::env::current_exe)
}

/// `serve` with the host executable's path supplied by the caller. The
/// installed suite is identified from that path, so a test can stand a
/// fixture slot in for it and reach the checks that bind each service to the
/// manifest (RS-1); `serve` passes the running executable.
fn serve_as(mut c: Config, executable: &dyn Fn() -> std::io::Result<PathBuf>) -> Result<()> {
    // RS-2: before anything can be started, the variable that carries the
    // control token is withheld from the Filter Designer and board Python
    // workers and from Claude Code. Other children still inherit it.
    crate::filter_designer_service::process::withhold_from_children(&c.token_env);
    if c.suite_profiles.is_some() && (!c.worker.as_os_str().is_empty() || !c.defer_antenna_start || c.installed_manifest.is_some()) {
        return Err("Suite profile selection requires an initially unconfigured deferred worker and its separate installation receipt".into());
    }
    board_binding_admitted(&c)?;
    let suite_identity=c.suite_manifest.as_ref().map(|path| {
        let identity=crate::installed_identity::suite::SuiteIdentity::load(path,&executable()?,&c.static_root)?;
        identity.verify_profiles(c.suite_profiles.as_ref().ok_or("Installed suite profiles absent")?)?;
        if let Some(config)=&c.suite_learning {identity.verify_learning(config)?;}
        if let Some(config)=&c.flexible_profile {identity.verify_flexible(config)?;}
        if let Some(config)=&c.circuit_profile {identity.verify_file(&config.worker_executable,"bin/metaclaw-circuit.exe")?;}
        if let Some(config)=&c.layout_em_profile {identity.verify_file(&config.worker_executable,"bin/metaclaw-layout-em-worker.exe")?;}
        if let Some(config)=&c.board_profile {verify_board_package(&identity,config)?;}
        if let Some(config)=&c.geometry_profile {
            crate::geometry_service::installed::verify_worker(&identity,config,c.board_profile.as_ref())?;
        }
        if let Some(config)=&c.suite_circuits {
            identity.verify_file(&config.t1_worker,"bin/metaclaw-t1-worker.exe")?;
            identity.verify_file(&config.amplifier_worker,"bin/metaclaw-amplifier-worker.exe")?;
            for file in &config.t1_source_files {
                identity.verify_file(&config.t1_source_root.join(file),&format!("circuit-sources/t1/{file}"))?;
            }
        }
        if let Some(path)=&c.lens_worker {identity.verify_file(path,"bin/metaclaw-lens-worker.exe")?;}
        if let Some(profile)=&c.hfss_profile {identity.verify_file(&profile.worker,"bin/metaclaw-hfss-native.exe")?;}
        if let Some(profile)=&c.t1_profile {identity.verify_file(&profile.native.worker_executable,"bin/metaclaw-t1-worker.exe")?;}
        if let Some(profile)=&c.amplifier_profile {identity.verify_amplifier(profile)?;}
        if let Some(profile)=&c.whole_device_profile {identity.verify_whole_device(profile)?;}
        Ok::<_,Box<dyn std::error::Error+Send+Sync>>(identity)
    }).transpose()?;
    let suite_profiles=c.suite_profiles.clone().map(crate::suite_service::profiles::Profiles::open).transpose()?;
    let suite_learning=c.suite_learning.clone().map(crate::suite_service::learning_tools::Service::open).transpose()?;
    let suite_circuits=c.suite_circuits.clone().map(crate::suite_service::circuits::Circuits::open).transpose()?;
    let mut suite_circuit_errors=BTreeMap::new();
    let mut t1_from_settings=false;
    let mut amplifier_from_settings=false;
    if let Some(owner)=&suite_circuits {
        let resolved=owner.resolve();
        suite_circuit_errors=resolved.errors;
        if resolved.t1.is_some() && c.t1_profile.is_some() || resolved.amplifier.is_some() && c.amplifier_profile.is_some() {
            return Err("Circuit services have conflicting packaged and visitor configurations".into());
        }
        let public_origin=c.rfic_profile.as_ref().and_then(|s|s.browser_origin.clone());
        if resolved.t1.is_some() {c.t1_profile=resolved.t1;c.t1_browser_origin=public_origin.clone();t1_from_settings=true;}
        if resolved.amplifier.is_some() {c.amplifier_profile=resolved.amplifier;c.amplifier_browser_origin=public_origin;amplifier_from_settings=true;}
    }
    let suite_remote = c.suite_remote.clone().map(crate::suite_service::connections::Connections::open).transpose()?;
    let mut suite_models = c
        .suite_models
        .clone()
        .map(crate::suite_service::models::Models::open)
        .transpose()?;
    // Share authoring documents through the existing durable per-user settings
    // owner, never an ephemeral solve/session root or a browser-selected path.
    let (antenna_projects, antenna_projects_error) = match c.suite_models.as_ref() {
        Some(config) => match config.setup_path.parent().ok_or_else(|| "Suite settings parent missing".to_string())
            .and_then(|root| antenna_projects::Projects::open(root).map_err(|error| format!("Saved antenna projects could not be opened; existing evidence is retained: {error}"))) {
            Ok(service) => (Some(service), None),
            Err(error) => (None, Some(error.to_string())),
        },
        None => (None, None),
    };
    if let (Some(models),Some(connections))=(&mut suite_models,&suite_remote) {models.configure_remote(connections.selected()?)?;}
    if !c.worker.as_os_str().is_empty() && c.antenna_profile == AntennaProfile::GeneralPecModes {
        let kernels = c
            .local_mode_kernels
            .as_ref()
            .ok_or("explicit local mode kernels required before worker launch")?;
        for path in [&kernels.local, &kernels.hybrid] {
            crate::field_view::no_links(path)?;
            if !path.is_absolute() || !path.is_file() {
                return Err("local mode kernel absent or not absolute".into());
            }
        }
    } else if c.local_mode_kernels.is_some() {
        return Err("local kernels supplied for a different worker profile".into());
    }
    let installed_identity = match &c.installed_manifest {
        Some(path) => {
            let identity = crate::installed_identity::InstalledIdentity::load(
                path,
                &std::env::current_exe()?,
                &c.worker,
                &c.static_root,
                &c.kernel,
            )?;
            let expected = match c.antenna_profile {
                AntennaProfile::FrozenCopper => PROFILE,
                AntennaProfile::GeneralPecDirect => SCENE_PROFILE,
                AntennaProfile::GeneralPecModes => SCENE_MODES_PROFILE,
            };
            identity.verify_hfss_worker(c.hfss_profile.as_ref().map(|v| v.worker.as_path()))?;
            identity.verify_whole_device_profile(c.whole_device_profile.as_ref())?;
            if identity.profile() != expected {
                return Err("installed receipt and configured numerical profile differ".into());
            }
            if c.antenna_profile == AntennaProfile::GeneralPecModes {
                let kernels = c
                    .local_mode_kernels
                    .as_ref()
                    .ok_or("installed local kernels absent")?;
                identity.verify_mode_kernels(&kernels.local, &kernels.hybrid)?;
            }
            Some(identity)
        }
        None => None,
    };
    // Visitor family/model paths are separate from executable identity. Never
    // run the historical packaged-family verifier on this local overlay.
    let mut suite_prepared_family_error = None;
    let suite_prepared_families = c.suite_prepared_families.clone().and_then(|config| {
        let opened: Result<_> = (|| {
            if c.installed_manifest.is_some() {
                return Err("Saved family settings require the suite installation boundary, not a historical preview profile".into());
            }
            if let Some(identity) = &suite_identity {
                identity.verify_prepared_families(&config)?;
            }
            Ok(crate::suite_service::prepared_families::PreparedFamilies::open(config)?)
        })();
        match opened {
            Ok(owner) => Some(owner),
            Err(error) => { suite_prepared_family_error = Some(error.to_string()); None }
        }
    });
    let mut prepared_profile = None;
    let mut prepared_profile_conflict = c.whole_device_profile.is_some()
        && suite_prepared_family_error.is_some();
    if let Some(owner) = &suite_prepared_families {
        let payload = owner.payload()?;
        // Malformed settings cannot prove that the saved selection is empty.
        prepared_profile_conflict = c.whole_device_profile.is_some()
            && (payload["configured"] == true || payload["revision"].is_null());
        if prepared_profile_conflict {
            suite_prepared_family_error = Some("Conflicting explicit and saved prepared-family selections; clear one selection and restart".into());
        } else {
            let resolved = owner.resolve();
            prepared_profile = resolved.profile;
            suite_prepared_family_error = resolved.error;
            if let Some(profile) = prepared_profile.as_mut() {
                profile.browser_origin = c.rfic_profile.as_ref().and_then(|p| p.browser_origin.clone());
            }
        }
    }
    if c.port == 0 || c.port == 8505 {
        return Err("explicit isolated loopback port required".into());
    }
    let token = std::env::var(&c.token_env).map_err(|_| "pairing token environment absent")?;
    if token.len() < 64 || token.len() > 256 || !token.bytes().all(|c| c.is_ascii_alphanumeric()) {
        return Err("bounded random token required".into());
    }
    let static_root = fs::canonicalize(&c.static_root)?;
    let mut browser_access = crate::browser_access::BrowserAccess::new(c.hosted_browser.clone())?;
    let address = format!("127.0.0.1:{}", c.port);
    let origin = format!("http://{address}");
    // Reserve the listener before creating any child process. A conflicting port
    // must never leave an orphaned numerical owner.
    let server = Arc::new(Server::http(&address)?);
    fs::create_dir(&c.jobs_root)?;
    let mut models = BTreeMap::new();
    for id in
        if !c.worker.as_os_str().is_empty() && c.antenna_profile == AntennaProfile::FrozenCopper {
            vec!["D0", "C01", "C07", "C03", "C12", "C18"]
        } else {
            vec![]
        }
    {
        models.insert(
            id.into(),
            serde_json::from_slice::<Value>(&fs::read(c.profiles.join(format!("{id}.json")))?)?,
        );
    }
    if c.lens_source_binding.is_none()
        && (c.lens_archive_root.is_some() || c.lens_worker.is_some() || c.lens_model.is_some())
    {
        return Err("lens worker/archive requires an explicit lens implementation identity".into());
    }
    let rfic_origin = c
        .rfic_profile
        .as_ref()
        .and_then(|profile| profile.browser_origin.clone())
        .unwrap_or_else(|| origin.clone());
    if rfic_origin != origin && !browser_access.allowed(&rfic_origin) {
        return Err("RFIC namespace origin must be local or explicitly trusted".into());
    }
    let designer_origin=c.designer_profile.as_ref().and_then(|profile|profile.browser_origin.clone()).unwrap_or_else(||origin.clone());
    if designer_origin!=origin&&!browser_access.allowed(&designer_origin) {
        return Err("Imported-HFSS namespace origin must be local or explicitly trusted".into());
    }
    let mut designer=None;
    let mut designer_error=None;
    let whole_device_origin = if let Some(profile) = prepared_profile.as_ref()
        .or(c.whole_device_profile.as_ref())
    {
        profile.browser_origin.clone().unwrap_or_else(|| origin.clone())
    } else if c.suite_prepared_families.is_some() {
        rfic_origin.clone()
    } else {
        origin.clone()
    };
    if whole_device_origin != origin && !browser_access.allowed(&whole_device_origin) {
        return Err("reduced namespace origin must be local or explicitly trusted".into());
    }
    if c.discovery_profile.is_some() && c.antenna_profile == AntennaProfile::FrozenCopper {
        return Err("discovery requires the admitted general scene profile".into());
    }
    let amplifier_origin = c
        .amplifier_browser_origin
        .clone()
        .unwrap_or_else(|| origin.clone());
    if (c.amplifier_browser_origin.is_some() && c.amplifier_profile.is_none())
        || (amplifier_origin != origin && !browser_access.allowed(&amplifier_origin))
    {
        return Err(
            "amplifier namespace requires a configured service and explicitly trusted origin"
                .into(),
        );
    }
    let t1_origin = c.t1_browser_origin.clone().unwrap_or_else(|| origin.clone());
    if (c.t1_browser_origin.is_some() && c.t1_profile.is_none())
        || (t1_origin != origin && !browser_access.allowed(&t1_origin)) {
        return Err("T1 namespace requires a configured service and explicitly trusted origin".into());
    }
    let mut t1 = None;
    let mut filter = None;
    let mut flexible = None;
    let flexible_origin=c.flexible_profile.as_ref().and_then(|p|p.browser_origin.clone()).unwrap_or_else(||origin.clone());
    if flexible_origin!=origin&&!browser_access.allowed(&flexible_origin){return Err("Flexible namespace origin must be local or explicitly trusted".into());}
    let (
        mut lens,
        mut hfss,
        mut rfic,
        mut whole_device,
        mut discovery,
        mut discovery_endpoint,
        mut amplifier,
        mut circuit,
        mut layout_em,
    ) = (None, None, None, None, None, None, None, None, None);
    let mut unit_cell_harp = None;
    let mut hfss_verification = None;
    // Keep every successfully opened owner visible until the entire startup succeeds.
    // A later dependency failure explicitly closes earlier owners, before returning.
    let started: Result<worker_slot::Slot> = (|| {
        if let Some(binding) = &c.lens_source_binding {
            if !binding.as_object().is_some_and(|object| !object.is_empty()) {
                return Err("nonempty lens implementation identity required".into());
            }
            lens = Some(crate::lens_jobs::LensJobs::new_with_worker(
                c.jobs_root.join("lens"),
                c.lens_archive_root.clone(),
                json!({"runtime_executable":std::env::current_exe()?,"runtime_package_version":env!("CARGO_PKG_VERSION"),"numerical_package":"metaclaw-lens","declared_candidate":binding}),
                c.lens_worker
                    .clone()
                    .ok_or("configured Rust lens worker required")?,
            )?);
            lens.as_mut()
                .unwrap()
                .configure_model(match &c.lens_model {
                    Some(selection) => Some(selection.clone()),
                    None => suite_models.as_ref().map(|models|models.selection(None)).transpose()?.flatten(),
                })?;
        }
        if let Some(profile) = c.hfss_profile.clone() {
            hfss = Some(crate::hfss_service::Service::new(profile)?);
        }
        if let Some(profile) = c.hfss_verification_profile.clone() {
            hfss_verification = Some(hfss_verification::Service::open(
                profile, c.jobs_root.join("hfss-verification"),
            )?);
        }
        let mut discovery_config=c.discovery_profile.clone();
        if let Some(profile)=discovery_config.as_mut()
            && profile.model_runtime_config.as_os_str().is_empty() && profile.model_service.is_none() {
                profile.model_service=suite_models.as_ref().map(|models|models.selection(Some("antenna"))).transpose()?.flatten();
            }
        (discovery, discovery_endpoint) = discovery::open(discovery_config)?;
        if let Some(profile)=c.filter_profile.clone() {filter=Some(crate::filter_service::Service::new(profile)?);}
        if let Some(mut profile)=c.flexible_profile.clone(){profile.browser_origin=Some(flexible_origin.clone());flexible=Some(crate::flexible_service::Service::open(profile)?);}
        if let Some(profile) = &c.rfic_profile {
            rfic = Some(crate::rfic_service::Service::open(
                crate::rfic_service::Config {
                    root: profile.root.clone(),
                },
            )?);
            let service = rfic.as_mut().ok_or("RFIC owner missing")?;
            for architecture in ["monolithic_on_die", "single_die_aip"] {
                service.create(
                    architecture,
                    &format!("rfic_4x4_binary_tx_dev_{architecture}"),
                )?;
            }
        }
        (designer,designer_error)=designer_bridge::open(c.designer_profile.clone(),&origin,&c.jobs_root);
        if !prepared_profile_conflict && let Some(profile) = c.whole_device_profile.clone() {
            whole_device = Some(crate::whole_device_service::Service::open(profile)?);
        }
        if let Some(profile) = prepared_profile.take() {
            match crate::whole_device_service::Service::open(profile) {
                Ok(service) => whole_device = Some(service),
                Err(error) => suite_prepared_family_error = Some(error),
            }
        }
        if let Some(profile)=c.circuit_profile.clone() {circuit=Some(crate::circuit_service::Service::open(profile)?);}
        if let Some(profile)=c.layout_em_profile.clone() {layout_em=Some(crate::layout_em_service::Service::open(profile)?);}
        if let Some(profile)=c.unit_cell_harp_profile.clone() {
            // A package without verified worker files keeps the routes and reports unavailable.
            let unverified=suite_identity.as_ref().and_then(|identity| identity.verify_file(&profile.worker_executable,crate::unit_cell_harp::WORKER_FILE)
                .and_then(|_| identity.verify_file(&profile.kernel,crate::unit_cell_harp::KERNEL_FILE)).err().map(|_| "Installed unit-cell worker files are not verified".to_string()));
            unit_cell_harp=Some(crate::unit_cell_harp::Service::open(profile,&c.jobs_root,unverified)?);
        }
        if let Some(profile) = c.amplifier_profile.clone() {
            match crate::amplifier_service::Service::open(profile) {
                Ok(service)=>amplifier=Some(service),
                Err(error) if amplifier_from_settings=>{suite_circuit_errors.insert("amplifier".into(),error);},
                Err(error)=>return Err(error.into()),
            }
        }
        if let Some(profile) = c.t1_profile.clone() {
            match crate::t1_service::application::Service::open(profile) {
                Ok(service)=>t1=Some(service),
                Err(error) if t1_from_settings=>{suite_circuit_errors.insert("t1".into(),error);},
                Err(error)=>return Err(error.into()),
            }
        }
        let mut worker = worker_slot::Slot::new(&c);
        worker.attach_wake(&server);
        if worker.configured() && !c.defer_antenna_start
            && let Err(error) = worker.start() {
                // An uncertain startup retains the exact child in the live host
                // so the control plane can close/reconcile it. Never drop it.
                if worker.phase() != crate::worker_registry::Phase::CompletionUnknown {
                    return Err(error);
                }
        }
        Ok(worker)
    })();
    let worker = match started {
        Ok(worker) => worker,
        Err(error) => {
            if let Some(service)=circuit.as_mut(){let cleanup=service.close();let _=write(&c.jobs_root.join("CIRCUIT_STARTUP_CLEANUP.json"),&json!({"receipt":cleanup.as_ref().ok(),"error":cleanup.as_ref().err()}));}
            if let Some(service)=layout_em.as_mut(){let cleanup=service.close();let _=write(&c.jobs_root.join("LAYOUT_EM_STARTUP_CLEANUP.json"),&json!({"receipt":cleanup.as_ref().ok(),"error":cleanup.as_ref().err()}));}
            if let Some(service)=designer.as_mut(){let cleanup=service.close();let _=write(&c.jobs_root.join("DESIGNER_STARTUP_CLEANUP.json"),&json!({"receipt":cleanup.as_ref().ok(),"error":cleanup.as_ref().err().map(|e|e.to_string())}));}
            if let Some(service)=flexible.as_mut(){let cleanup=service.close();let _=write(&c.jobs_root.join("FLEXIBLE_STARTUP_CLEANUP.json"),&json!({"receipt":cleanup.as_ref().ok(),"error":cleanup.as_ref().err()}));}
            if let Some(service)=filter.as_mut() {
                let cleanup=service.close_bounded(Duration::from_secs(30));
                let _=write(&c.jobs_root.join("FILTER_STARTUP_CLEANUP.json"),&json!({"receipt":cleanup.as_ref().ok(),"error":cleanup.as_ref().err()}));
            }
            if let Some(service) = t1.as_mut() {
                let cleanup = service.close_bounded(Duration::from_secs(30));
                let _ = write(&c.jobs_root.join("T1_STARTUP_CLEANUP.json"), &json!({"receipt":cleanup.as_ref().ok(),"error":cleanup.err()}));
            }
            if let Some(service) = amplifier.as_mut() {
                let cleanup = service.close();
                let _ = write(
                    &c.jobs_root.join("AMPLIFIER_STARTUP_CLEANUP.json"),
                    &json!({"receipt":cleanup.as_ref().ok(),"error":cleanup.err()}),
                );
            }
            if let Some(service) = whole_device.as_mut() {
                let cleanup = service.close();
                let _ = write(
                    &c.jobs_root.join("REDUCED_STARTUP_CLEANUP.json"),
                    &json!({"receipt":cleanup.as_ref().ok(),"error":cleanup.err()}),
                );
            }
            if let Some(service) = rfic.take() {
                let cleanup = service.close();
                let _ = write(
                    &c.jobs_root.join("RFIC_STARTUP_CLEANUP.json"),
                    &json!({"receipt":cleanup.as_ref().ok(),"error":cleanup.err()}),
                );
            }
            if let Some(service) = discovery.as_mut() {
                service.begin_close();
                let cleanup = service.poll();
                let _ = write(
                    &c.jobs_root.join("DISCOVERY_STARTUP_CLEANUP.json"),
                    &json!({"receipt":service.close_receipt(),"error":cleanup.err().map(|e|e.to_string())}),
                );
            }
            if let Some(hfss) = hfss.as_mut() {
                let cleanup = hfss.close();
                let _ = write(
                    &c.jobs_root.join("HFSS_STARTUP_CLEANUP.json"),
                    &json!({"receipt":cleanup.as_ref().ok(),"error":cleanup.err().map(|e|e.to_string())}),
                );
            }
            if let Some(lens) = lens.as_mut() {
                let cleanup = lens.close();
                let _ = write(
                    &c.jobs_root.join("LENS_STARTUP_CLEANUP.json"),
                    &json!({"verified":cleanup.is_ok(),"receipt":cleanup.as_ref().ok(),"error":cleanup.err().map(|e|e.to_string())}),
                );
            }
            return Err(error);
        }
    };
    let unknown = worker.phase() == crate::worker_registry::Phase::CompletionUnknown;
    let board_pg1 = layout_em
        .as_ref()
        .is_some_and(crate::layout_em_service::Service::board_pg1_eligible);
    let mut state = State {
        assistant: antenna_assistant::Service::default(),
        models,
        jobs: BTreeMap::new(),
        active: None,
        active_started: None,
        unknown,
        worker,
        root: c.jobs_root.clone(),
        shutdown: false,
        archive_root: c.archive_root.clone(),
        historical_antenna_archive: c.historical_antenna_archive.as_deref().and_then(|root| {
            match historical_archive::Archive::open(root) {
                Ok(archive) => Some(archive),
                Err(reason) => { eprintln!("Historical antenna archive refused: {reason}"); None }
            }
        }),
        lens,
        hfss,
        hfss_verification,
        rfic,
        rfic_origin,
        designer,
        designer_origin,
        designer_error,
        whole_device,
        whole_device_origin,
        amplifier,
        amplifier_origin,
        circuit,
        layout_em,
        installed_identity,
        discovery,
        discovery_endpoint,
        antenna_profile: c.antenna_profile,
        plan_memo: Mutex::new(None),
        validated_input: None,
        verify_memo: None,
        early_verification: None,
        #[cfg(test)]
        plan_memo_hits: std::sync::atomic::AtomicUsize::new(0),
        suite_models,
        antenna_projects,
        antenna_projects_error,
        suite_remote,
        t1,
        filter,
        filter_designer: crate::filter_designer_service::Service::new(c.designer_profile.as_ref().and_then(|p|p.filter_designer.clone())),
        board: crate::board_service::Service::new(c.board_profile.clone())
            .with_layout_board_pg1(board_pg1),
        board_loan: BoardLoan::default(),
        geometry: crate::geometry_service::new(c.geometry_profile.clone()),
        flexible,
        flexible_origin,
        t1_origin,
        suite_profiles,
        suite_identity,
        suite_profile_error: None,
        suite_learning,
        suite_circuits,
        suite_circuit_errors,
        suite_prepared_families,
        suite_prepared_family_error,
        copper_bank: copper_edit_bank::Service::new(),
        unit_cell_harp,
    };
    if let Some(profiles)=state.suite_profiles.as_ref() {
        let prepared=profiles.effective_selection().and_then(|selection|selection.as_ref().map(|s|{
            s.admit_discovery(state.discovery.is_some())?;
            profiles.prepare(s,&state.root)
        }).transpose());
        match prepared {
            Ok(Some(binding)) => {
                state.antenna_profile=binding.antenna_profile;
                state.models=state.worker.configure_unstarted(binding,state.root.clone())?;
            },
            Ok(None)=>{},
            Err(error)=>state.suite_profile_error=Some(error),
        }
    }
    println!(
        "{}",
        json!({"event":"listening","url":origin,"default_changed":false,"pairing_token_logged":false})
    );
    let outcome = serve_requests(
        &server,
        &static_root,
        &address,
        &origin,
        &token,
        &mut state,
        &mut browser_access,
    );
    if let Err(error) = &outcome {
        // A service error is not an accepted completed evaluation. Mark the
        // durable ledger before waiting for cooperative cleanup; close may
        // receive a last terminal event, which is retained separately below.
        let active = state.active.clone();
        let interruption = if let Some(owner) = &active {
            state.unknown = true;
            if let Some(job) = state.jobs.get_mut(owner) {
                job["status"] = json!("interrupted");
                job["error"] = json!({"code":"runtime_service_failure","completion_unknown":true,"message":error.to_string()});
            }
            Some(state.save(owner).map_err(|e| e.to_string()))
        } else {
            None
        };
        let assistant_cleanup = state.assistant.close_bounded();
        state.filter_designer.close();
        let board_cleanup = state.board.close();
        let _ = write(&state.root.join("BOARD_FAILURE_CLEANUP.json"), &json!({"cleanup_verified":board_cleanup}));
        let geometry_cleanup = state.geometry.close();
        let _ = write(&state.root.join("GEOMETRY_FAILURE_CLEANUP.json"), &json!({"cleanup_verified":geometry_cleanup}));
        let designer_cleanup=state.designer.as_mut().map(|service|service.close());
        if let Some(cleanup)=&designer_cleanup {let _=write(&state.root.join("DESIGNER_FAILURE_CLEANUP.json"),&json!({"receipt":cleanup.as_ref().ok(),"error":cleanup.as_ref().err().map(|e|e.to_string())}));}
        let _ = write(&state.root.join("ASSISTANT_FAILURE_CLEANUP.json"), &assistant_cleanup);
        let discovery_cleanup = state.close_discovery_after_failure();
        let cleanup = state.worker.close();
        let lens_cleanup = state.lens.as_mut().map(|lens| lens.close());
        if let Some(cleanup) = &lens_cleanup {
            let _ = write(
                &state.root.join("LENS_FAILURE_CLEANUP.json"),
                &json!({"verified":cleanup.is_ok(),"receipt":cleanup.as_ref().ok(),"error":cleanup.as_ref().err().map(|e|e.to_string())}),
            );
        }
        let hfss_cleanup = state.hfss.as_mut().map(close_hfss_after_failure);
        let rfic_cleanup = state.close_rfic();
        let reduced_cleanup = state.whole_device.as_mut().map(|service| service.close());
        let amplifier_cleanup = state.amplifier.as_mut().map(|service| service.close());
        let circuit_cleanup = state.circuit.as_mut().map(|service| service.close());
        let layout_em_cleanup = state.layout_em.as_mut().map(|service| service.close());
        let unit_cell_cleanup = state.unit_cell_harp.as_mut().map(|service| service.close());
        if let Some(cleanup)=&unit_cell_cleanup{let _=write(&state.root.join("UNIT_CELL_HARP_FAILURE_CLEANUP.json"),cleanup);}
        if let Some(cleanup)=&circuit_cleanup{let _=write(&state.root.join("CIRCUIT_FAILURE_CLEANUP.json"),&json!({"receipt":cleanup.as_ref().ok(),"error":cleanup.as_ref().err()}));}
        if let Some(cleanup)=&layout_em_cleanup{let _=write(&state.root.join("LAYOUT_EM_FAILURE_CLEANUP.json"),&json!({"receipt":cleanup.as_ref().ok(),"error":cleanup.as_ref().err()}));}
        let filter_cleanup=state.filter.as_mut().map(|s|s.close_bounded(Duration::from_secs(30)));
        let flexible_cleanup=state.flexible.as_mut().map(|s|s.close());
        if let Some(cleanup)=&flexible_cleanup{let _=write(&state.root.join("FLEXIBLE_FAILURE_CLEANUP.json"),&json!({"receipt":cleanup.as_ref().ok(),"error":cleanup.as_ref().err()}));}
        if let Some(cleanup)=&filter_cleanup {let _=write(&state.root.join("FILTER_FAILURE_CLEANUP.json"),&json!({"receipt":cleanup.as_ref().ok(),"error":cleanup.as_ref().err()}));}
        let t1_cleanup = state.t1.as_mut().map(|service| service.close_bounded(Duration::from_secs(30)));
        if let Some(cleanup) = &t1_cleanup {
            let _ = write(&state.root.join("T1_FAILURE_CLEANUP.json"), &json!({"receipt":cleanup.as_ref().ok(),"error":cleanup.as_ref().err()}));
        }
        if let Some(cleanup) = &amplifier_cleanup {
            let _ = write(
                &state.root.join("AMPLIFIER_FAILURE_CLEANUP.json"),
                &json!({"receipt":cleanup.as_ref().ok(),"error":cleanup.as_ref().err()}),
            );
        }
        if let Some(cleanup) = &reduced_cleanup {
            let _ = write(
                &state.root.join("REDUCED_FAILURE_CLEANUP.json"),
                &json!({"receipt":cleanup.as_ref().ok(),"error":cleanup.as_ref().err()}),
            );
        }
        let _ = write(
            &state.root.join("RFIC_FAILURE_CLEANUP.json"),
            &json!({"receipt":rfic_cleanup.as_ref().ok(),"error":rfic_cleanup.as_ref().err().map(|e|e.to_string())}),
        );
        let all_cleanup = cleanup.is_ok()
            && board_cleanup
            && circuit_cleanup.as_ref().is_none_or(|r|r.as_ref().is_ok_and(|v|v["cleanup_verified"]==true))
            && layout_em_cleanup.as_ref().is_none_or(|r|r.as_ref().is_ok_and(|v|v["cleanup_verified"]==true))
            && unit_cell_cleanup.as_ref().is_none_or(|v|v["cleanup_verified"]==true)
            && designer_cleanup.as_ref().is_none_or(|r|r.is_ok())
            && assistant_cleanup["cleanup_verified"]==true
            && flexible_cleanup.as_ref().is_none_or(|r|r.as_ref().is_ok_and(|v|v["cleanup_verified"]==true))
            && filter_cleanup.as_ref().is_none_or(|r|r.as_ref().is_ok_and(|v|v["cleanup_verified"]==true))
            && t1_cleanup.as_ref().is_none_or(|r|r.as_ref().is_ok_and(|v|v["cleanup_verified"]==true))
            && lens_cleanup.as_ref().is_none_or(|r| r.is_ok())
            && rfic_cleanup.is_ok()
            && reduced_cleanup
                .as_ref()
                .is_none_or(|r| r.as_ref().is_ok_and(|v| v["cleanup_verified"] == true))
            && amplifier_cleanup
                .as_ref()
                .is_none_or(|r| r.as_ref().is_ok_and(|v| v["cleanup_verified"] == true))
            && discovery_cleanup
                .as_ref()
                .is_none_or(|v| v["cleanup_verified"] == true)
            && hfss_cleanup
                .as_ref()
                .is_none_or(|v| v["cleanup_verified"] == true);
        let receipt = json!({"event":"service_failure","worker_pid":state.worker.pid(),"error":error.to_string(),"cleanup_verified":all_cleanup,"cleanup":cleanup.as_ref().ok(),"cleanup_error":cleanup.err().map(|e|e.to_string()),"hfss_cleanup":hfss_cleanup,"discovery_cleanup":discovery_cleanup,"active_job":active,"interruption_saved":interruption.as_ref().map(|r|r.is_ok()),"interruption_error":interruption.and_then(|r|r.err()),"terminal_events_during_close":state.worker.terminal_events(),"automatic_resubmit":false});
        // Storage may be the original failure. Failure to retain a receipt
        // cannot upgrade unknown completion or hide the original error.
        let _ = write(&state.root.join("SERVICE_FAILURE.json"), &receipt);
    }
    outcome
}

fn close_hfss_after_failure(hfss: &mut crate::hfss_service::Service) -> Value {
    let start = Instant::now();
    loop {
        match hfss.close() {
            Ok(mut receipt) => {
                if receipt["pending_owned_completion"] != true {
                    receipt["failure_cleanup_elapsed_s"] = json!(start.elapsed().as_secs_f64());
                    return receipt;
                }
                if start.elapsed() >= Duration::from_secs(300) {
                    return json!({"closed":false,"cleanup_verified":false,"completion":"unknown","reason":"operational HFSS cancellation fence cutoff exceeded","elapsed_s":start.elapsed().as_secs_f64(),"last_receipt":receipt,"foreign_processes_touched":false});
                }
            }
            Err(error) => {
                return json!({"closed":false,"cleanup_verified":false,"completion":"unknown","error":error.to_string(),"elapsed_s":start.elapsed().as_secs_f64(),"foreign_processes_touched":false});
            }
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

fn read_http_body(request: &mut tiny_http::Request) -> Result<Value> {
    use std::io::Read;
    let projects = antenna_projects::owns(request.url());
    let designer=request.url().starts_with(crate::designer_http::PREFIX);
    let layout = request.url().starts_with("/api/layout-em/");
    // A four-MiB native request is nested in a small idempotent-submission envelope.
    let limit = if layout { crate::circuit_service::MAX_SUBMISSION_BYTES } else if designer { crate::designer_http::REQUEST_LIMIT } else if projects { antenna_projects::REQUEST_LIMIT } else { 2 * 1024 * 1024 };
    if request.body_length().is_some_and(|n| n > limit) {
        return Err("body limit".into());
    }
    let mut bytes = Vec::new();
    request
        .as_reader()
        .take(limit as u64 + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() > limit {
        return Err("body limit".into());
    }
    if bytes.is_empty() {
        return Ok(Value::Null);
    }
    let text = std::str::from_utf8(&bytes).map_err(|_| "body encoding")?;
    if designer { return crate::rfic_service::designer::decode_json(&bytes).map_err(Into::into); }
    if projects { return serde_json::from_str(text).map_err(Into::into); }
    metaclaw_studio::model::decode(text).map_err(Into::into)
}

/// RT-013: a board worker round trip (a large `POST /api/board/boards` takes
/// 15-30 s in the worker) runs on its own thread, so the serve loop goes on
/// answering `/api/hello`, job polls and every other route meanwhile.
///
/// The board owner is not shared: it is *lent*. The serve loop moves the
/// `board_service::Service` out of `State` (a worker-less placeholder stands
/// in its place), the request thread serves exactly one request with it and
/// sends it back before it writes the reply, and the serve loop puts it back.
/// No lock is held anywhere, so nothing can wait on the board owner except a
/// later board request, which is parked until the owner is back (as it waited
/// before, in the accept queue). While it is lent, hello, the compute gate and
/// the assistant exclusivity read the snapshot taken when it was lent.
#[derive(Default)]
struct BoardLoan {
    out: Option<BoardOut>,
    /// The board worker's last known admission: hello's own answer, or
    /// whether the last lent request reached the worker.
    available: bool,
    /// Threads that have returned the owner and may still write their reply.
    finishing: Vec<std::thread::JoinHandle<()>>,
}

struct BoardOut {
    returned: mpsc::Receiver<LentBoard>,
    thread: std::thread::JoinHandle<()>,
    starting: bool,
    assistant_busy: bool,
    assistant_running: bool,
}

/// The lent board owner. `admitted` is set by the request thread.
struct LentBoard {
    service: crate::board_service::Service,
    admitted: bool,
}

// SAFETY: `board_service::Service` is not `Send` only because, on Windows,
// its worker Job object (and an assistant run's Job) holds a raw kernel
// HANDLE. A kernel handle has no thread affinity: it may be used and closed
// from any thread. Every other field is `Send` (child process, pipes,
// channels, join handles, `Cell<u64>`). The owner is moved, never shared: the
// serve loop gives it up entirely while it is lent and touches only the
// placeholder and the snapshot until it is sent back, so at most one thread
// can reach it at any time. No `Sync` is claimed.
unsafe impl Send for LentBoard {}

/// One lent board request: the owner, the request and its reply frame.
struct BoardJob {
    lent: LentBoard,
    request: tiny_http::Request,
    frame: ReplyFrame,
}

/// Board requests (worker routes and the board assistant's) that arrive
/// while the owner is lent wait for it in arrival order; beyond this bound
/// they are refused with a 503 instead of holding more connections.
const MAX_PARKED_BOARD_REQUESTS: usize = 32;

impl State {
    fn board_lent(&self) -> bool {
        self.board_loan.out.is_some()
    }

    fn board_assistant_busy(&self) -> bool {
        self.board_loan
            .out
            .as_ref()
            .map_or_else(|| self.board.assistant_busy(), |out| out.assistant_busy)
    }

    fn board_assistant_running(&self) -> bool {
        self.board_loan
            .out
            .as_ref()
            .map_or_else(|| self.board.assistant_running(), |out| out.assistant_running)
    }

    /// Hello's view of the board owner: (available, starting). It never waits
    /// for a lent owner; while one request holds it, the snapshot answers.
    fn board_hello(&mut self) -> (bool, bool) {
        self.reclaim_board(false);
        if let Some(out) = &self.board_loan.out {
            return (!out.starting && self.board_loan.available, out.starting);
        }
        let available = self.board.available();
        self.board_loan.available = available;
        (available, !available && self.board.starting())
    }

    /// Takes the lent board owner back once its request thread has sent it
    /// (with `wait`, waits for that). A thread lost before it sent the owner
    /// dropped it, which closed its worker; the placeholder then stays.
    fn reclaim_board(&mut self, wait: bool) {
        let Some(out) = self.board_loan.out.as_ref() else {
            return;
        };
        let returned = if wait {
            out.returned
                .recv()
                .map_err(|_| mpsc::TryRecvError::Disconnected)
        } else {
            out.returned.try_recv()
        };
        match returned {
            Err(mpsc::TryRecvError::Empty) => return,
            Ok(lent) => {
                self.board_loan.available = lent.admitted;
                // The worker-less placeholder is dropped here; it owns nothing.
                self.board = lent.service;
            }
            Err(mpsc::TryRecvError::Disconnected) => {
                eprintln!("{}", json!({"event":"board_request_thread_lost"}));
                self.board_loan.available = false;
            }
        }
        if let Some(out) = self.board_loan.out.take() {
            self.board_loan.finishing.push(out.thread);
        }
        self.join_board_threads(false);
    }

    /// Joins the request threads that have finished writing (with `all`,
    /// every one of them; they hold no owner any more, only their reply).
    fn join_board_threads(&mut self, all: bool) {
        let mut index = 0;
        while index < self.board_loan.finishing.len() {
            if all || self.board_loan.finishing[index].is_finished() {
                let thread = self.board_loan.finishing.swap_remove(index);
                if thread.join().is_err() {
                    eprintln!("{}", json!({"event":"board_request_thread_panicked"}));
                }
            } else {
                index += 1;
            }
        }
    }

    /// Lends the board owner to a new thread that serves `request`. When no
    /// thread can be started, the request is served here, as before RT-013.
    fn lend_board(&mut self, mut request: tiny_http::Request, frame: ReplyFrame) {
        debug_assert!(!self.board_lent());
        let (job_sender, jobs) = mpsc::channel::<BoardJob>();
        let (sender, returned) = mpsc::channel::<LentBoard>();
        let spawned = std::thread::Builder::new()
            .name("metaclaw-board-request".into())
            .spawn(move || {
                if let Ok(job) = jobs.recv() {
                    serve_lent_board(job, sender);
                }
            });
        let thread = match spawned {
            Ok(thread) => thread,
            Err(error) => {
                eprintln!("{}", json!({"event":"board_request_thread_refused","error":error.kind().to_string()}));
                let reply = self.board.http(&mut request);
                frame.respond(request, reply);
                return;
            }
        };
        let starting = self.board.starting();
        let assistant_busy = self.board.assistant_busy();
        let assistant_running = self.board.assistant_running();
        let service = std::mem::replace(&mut self.board, crate::board_service::Service::new(None));
        let job = BoardJob { lent: LentBoard { service, admitted: false }, request, frame };
        if let Err(mpsc::SendError(job)) = job_sender.send(job) {
            // The thread is waiting on `job`; it cannot be gone, but if it
            // is, the owner comes straight back and the request is served here.
            let BoardJob { lent, mut request, frame } = job;
            self.board = lent.service;
            let reply = self.board.http(&mut request);
            frame.respond(request, reply);
            self.board_loan.finishing.push(thread);
            return;
        }
        self.board_loan.out = Some(BoardOut { returned, thread, starting, assistant_busy, assistant_running });
    }
}

/// The request thread: one board request, the owner sent back, then the reply.
fn serve_lent_board(job: BoardJob, returned: mpsc::Sender<LentBoard>) {
    let BoardJob { mut lent, mut request, frame } = job;
    let reply = lent.service.http(&mut request);
    lent.admitted = reply.status != 503;
    // Sent before the reply is written: a client that has its answer and asks
    // again always finds the owner back. If the serve loop is gone, the owner
    // is dropped here, which closes its worker.
    let _ = returned.send(lent);
    frame.respond(request, reply);
}

/// What a reply needs from the serve loop's checks besides its own status,
/// type, headers and body: the CORS grant (RT-013 builds board replies on
/// their request thread with exactly the serve loop's rules).
#[derive(Clone)]
struct ReplyFrame {
    /// The trusted hosted origin when the request passed the local-peer, Host
    /// and duplicate-header checks on an API or paper route.
    cors: Option<String>,
    /// A trusted hosted origin made the request: our `Vary` replaces a worker's.
    hosted: bool,
    job_status: bool,
    /// An OPTIONS preflight that asked for private-network access.
    private_network: bool,
}

impl ReplyFrame {
    // Every response here is fully buffered with a known byte length.
    // Keep Content-Length framing for API artifacts as well as static WASM;
    // large chunked artifact bodies can stall the browser until its deadline.
    fn response(
        &self,
        status: u16,
        media: &str,
        body: Vec<u8>,
        worker_headers: BTreeMap<String, String>,
        attachment: Option<String>,
    ) -> Result<Response<std::io::Cursor<Vec<u8>>>> {
        let mut response = Response::from_data(body)
            .with_status_code(StatusCode(status))
            .with_chunked_threshold(usize::MAX);
        for (k, v) in [
            ("Content-Type", media),
            ("Cache-Control", "no-store"),
            ("X-Content-Type-Options", "nosniff"),
            ("Referrer-Policy", "no-referrer"),
        ] {
            response.add_header(Header::from_bytes(k, v).map_err(|_| "response header")?);
        }
        // No wildcard, credentials or cross-origin static/private-token grants.
        if let Some(hosted) = self.cors.as_deref() {
            for (key, value) in [
                ("Access-Control-Allow-Origin", hosted),
                ("Vary", if self.job_status || worker_headers.contains_key("Vary") {"Origin, Accept"} else {"Origin"}),
                (
                    "Access-Control-Allow-Headers",
                    "Accept, Content-Type, X-MetaClaw-Control-Token, X-Antenna-Client-Version, Range",
                ),
                ("Access-Control-Allow-Methods", "GET, POST, PUT, OPTIONS"),
                ("Access-Control-Max-Age", "600"),
            ] {
                if let Ok(hdr) = Header::from_bytes(key, value) {
                    response.add_header(hdr);
                }
            }
            if self.private_network && status == 204
                && let Ok(hdr) = Header::from_bytes("Access-Control-Allow-Private-Network", "true") {
                    response.add_header(hdr);
                }
        }
        if let Some(name) = attachment {
            let safe_name: String = name.chars().filter(|c| !matches!(c, '\r' | '\n' | '"' | '\\')).collect();
            if let Ok(hdr) = Header::from_bytes(
                "Content-Disposition",
                format!("attachment; filename=\"{safe_name}\""),
            ) {
                response.add_header(hdr);
            }
        }
        for (name, value) in worker_headers {
            if name == "Vary" && self.hosted {continue;}
            if let Ok(hdr) = Header::from_bytes(name.as_bytes(), value.as_bytes()) {
                response.add_header(hdr);
            } else {
                eprintln!("metaclaw-runtime: skipped invalid worker header {name:?}");
            }
        }
        if self.job_status
            && let Ok(dur) = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
                && let Ok(hdr) = Header::from_bytes("X-MetaClaw-Response-Ready-Ns", dur.as_nanos().to_string()) {
                    response.add_header(hdr);
                }
        Ok(response)
    }

    /// Writes a worker reply. A reply whose content type is not a valid
    /// header value cannot be framed and is a 502 (off the serve loop, it can
    /// no longer end the runtime as a serve-loop error would).
    fn respond(&self, request: tiny_http::Request, reply: crate::filter_designer_service::Reply) {
        let response = self.response(reply.status, &reply.content_type, reply.body, reply.headers, None);
        let _ = match response {
            Ok(response) => request.respond(response),
            Err(_) => request.respond(Response::empty(StatusCode(502))),
        };
    }
}

#[allow(clippy::too_many_arguments)]
fn serve_requests(
    server: &Server,
    static_root: &Path,
    address: &str,
    origin: &str,
    token: &str,
    state: &mut State,
    browser_access: &mut crate::browser_access::BrowserAccess,
) -> Result<()> {
    let original_export = static_export::Export::load(static_root)?;
    let mut vna_worker = None;
    let mut waits: Vec<job_wait::Pending> = Vec::new();
    // RT-013: board requests that wait for the lent board owner.
    let mut board_parked: std::collections::VecDeque<tiny_http::Request> = std::collections::VecDeque::new();
    let mut pending_timing = Vec::new();
    let served = (|| -> Result<()> {
    loop {
        state.reclaim_board(false);
        if let Err(error) = state.consume_deferred(&mut pending_timing) {
            eprintln!("metaclaw-runtime: consume_deferred error: {error}");
        }
        state.poll_copper_bank();
        state.assistant.poll();
        if let Some(service)=state.designer.as_mut()
            && let Err(error)=service.poll(){state.designer_error=Some(error.to_string());}
        if let Err(error) = state.poll_discovery() {
            eprintln!("metaclaw-runtime: poll_discovery error: {error}");
        }
        if let Some(hfss) = state.hfss.as_mut()
            && let Err(error) = hfss.poll() {
                eprintln!("metaclaw-runtime: hfss poll error: {error}");
            }
        if let Some(service) = state.hfss_verification.as_mut()
            && let Err(error) = service.poll() {
                eprintln!("metaclaw-runtime: hfss verification poll error: {error}");
            }
        if let Some(lens) = state.lens.as_mut()
            && let Err(error) = lens.poll() {
                eprintln!("metaclaw-runtime: lens poll error: {error}");
            }
        if let Some(service) = state.whole_device.as_mut()
            && let Err(error) = service.poll() {
                eprintln!("metaclaw-runtime: whole_device poll error: {error}");
            }
        if let Some(service) = state.amplifier.as_mut()
            && let Err(error) = service.poll() {
                eprintln!("metaclaw-runtime: amplifier poll error: {error}");
            }
        if let Some(service) = state.circuit.as_mut()
            && let Err(error) = service.tick() {
                eprintln!("metaclaw-runtime: circuit tick error: {error}");
            }
        if let Some(service) = state.layout_em.as_mut()
            && let Err(error) = service.tick() {
                eprintln!("metaclaw-runtime: layout_em tick error: {error}");
            }
        if let Some(service)=state.unit_cell_harp.as_mut(){service.poll();}
        if let Some(service) = state.t1.as_mut()
            && let Err(error) = service.poll() {
                eprintln!("metaclaw-runtime: t1 poll error: {error}");
            }
        if let Some(service) = state.rfic.as_mut()
            && let Err(error) = service.poll() {
                eprintln!("metaclaw-runtime: rfic poll error: {error}");
            }
        if let Some(service) = state.filter.as_mut()
            && let Err(error) = service.poll() {
                eprintln!("metaclaw-runtime: filter poll error: {error}");
            }
        state.filter_designer.poll();
        // One assistant job at a time across the board and geometry owners.
        // A lent board owner is polled once it is back (RT-013).
        let geometry_running = state.geometry.assistant_running();
        if !state.board_lent() {
            state.board.poll_assistant_beside(geometry_running);
        }
        let board_running = state.board_assistant_running();
        state.geometry.poll_assistant_beside(board_running);
        if let Some(service) = state.flexible.as_mut()
            && let Err(error) = service.poll() {
                eprintln!("metaclaw-runtime: flexible poll error: {error}");
            }
        let now = Instant::now();
        let tick = Duration::from_millis(if state.copper_bank_waiting() { 1 } else { 20 });
        let (mut request, parked) = if let Some(index) = waits.iter()
            .position(|wait| wait.ready(state.active.as_deref(), now))
        {
            (waits.remove(index).request, true)
        } else if !state.board_lent() && let Some(request) = board_parked.pop_front() {
            // The board owner is back: the board request that waited for it
            // goes through every check again, in arrival order.
            (request, true)
        } else {
            if let Err(error) = state.flush_job_timing(&mut pending_timing) {
                eprintln!("metaclaw-runtime: flush_job_timing error: {error}");
            }
            let timeout = waits.iter().map(|wait| wait.expires.saturating_duration_since(now))
                .fold(tick, Duration::min);
            let Some(request) = server.recv_timeout(timeout)? else { continue; };
            (request, false)
        };
        // A board reply this client already has means its owner is back.
        state.reclaim_board(false);
        let post = request.method() == &tiny_http::Method::Post;
        let get = request.method() == &tiny_http::Method::Get;
        let put = request.method() == &tiny_http::Method::Put;
        let options = request.method() == &tiny_http::Method::Options;
        let url = request.url().to_owned();
        let status_wait = get.then(|| job_wait::status_wait(&url)).flatten();
        let path = status_wait.map_or(url.as_str(), |(path, _, _)| path).to_owned();
        // WEB-042: one assistant service. A request of the unified entry is
        // read as its surface's own route from here on, so every check below
        // (pairing, browser owner, the lent board, the compute gate) is the
        // one the surface already has; the earlier routes are its aliases.
        let entry = assistant_entry(&path);
        let unified_board = matches!(
            &entry,
            Some(AssistantEntry::Surface { surface: crate::assistant_core::Surface::Board, alias: false, .. })
        );
        let assistant_service = match &entry {
            Some(AssistantEntry::Service) => Some(true),
            Some(AssistantEntry::Unknown) => Some(false),
            _ => None,
        };
        let path = match entry {
            Some(AssistantEntry::Surface { path: inner, .. }) => inner,
            _ => path,
        };
        let header = |name: &'static str| {
            request
                .headers()
                .iter()
                .find(|h| h.field.equiv(name))
                .map(|h| h.value.as_str().to_string())
        };
        let host = header("Host");
        let requested_origin = header("Origin");
        let control = header("X-MetaClaw-Control-Token");
        let preflight_method = header("Access-Control-Request-Method");
        let preflight_headers = header("Access-Control-Request-Headers");
        let private_network = header("Access-Control-Request-Private-Network");
        let ranges: Vec<String> = request
            .headers()
            .iter()
            .filter(|h| h.field.equiv("Range"))
            .map(|h| h.value.as_str().to_string())
            .collect();
        let json_suite_status = path == "/api/suite/status" && get
            && header("Accept").is_some_and(|v| v.split(',').any(|m| m.trim() == "application/json"));
        let job_status = get && job_wait::is_status_path(&path);
        let json_job = job_status && header("Accept").as_deref() == Some("application/json")
            && request.headers().iter().filter(|h| h.field.equiv("Accept")).count() == 1;
        let duplicate_security_header = [
            "Host",
            "Origin",
            "X-MetaClaw-Control-Token",
            "Access-Control-Request-Method",
            "Access-Control-Request-Headers",
            "Access-Control-Request-Private-Network",
        ]
        .iter()
        .any(|name| {
            request
                .headers()
                .iter()
                .filter(|h| h.field.equiv(name))
                .count()
                > 1
        });
        let hosted_origin = requested_origin.as_deref().filter(|x| *x != origin);
        let trusted_hosted_origin = hosted_origin.filter(|o| browser_access.allowed(o));
        let local_peer = request
            .remote_addr()
            .is_some_and(|peer| peer.ip().is_loopback());
        let authenticated = if let Some(hosted) = trusted_hosted_origin {
            browser_access.authenticated(hosted, control.as_deref(), Instant::now())
        } else if hosted_origin.is_none() {
            control.as_deref().is_some_and(|x| token_equal(x, token))
        } else {
            false
        };
        let frame = ReplyFrame {
            cors: (local_peer
                && !duplicate_security_header
                && host.as_deref() == Some(address)
                && (path.starts_with("/api/") || learning_bridge::paper_resource(&path)))
                .then_some(trusted_hosted_origin)
                .flatten()
                .map(str::to_owned),
            hosted: trusted_hosted_origin.is_some(),
            job_status,
            private_network: options && private_network.as_deref() == Some("true"),
        };
        let mut status = 200;
        let mut media = "application/yaml";
        let mut filter_designer_media = None;
        let mut filter_designer_headers = BTreeMap::new();
        let mut attachment: Option<String> = None;
        let body: Vec<u8>;
        if duplicate_security_header
            || !local_peer
            || host.as_deref() != Some(address)
            || hosted_origin.is_some() && trusted_hosted_origin.is_none()
        {
            status = 403;
            body = b"error: origin refused\n".to_vec();
        } else if options && trusted_hosted_origin.is_some() && (path.starts_with("/api/") || learning_bridge::paper_resource(&path)) {
            let valid = (matches!(preflight_method.as_deref(), Some("GET" | "POST"))
                || (preflight_method.as_deref() == Some("PUT")
                    && path.starts_with(crate::board_service::PREFIX)))
                && preflight_headers.as_ref().is_none_or(|headers| {
                    headers.split(',').all(|h| {
                        [
                            "accept",
                            "content-type",
                            "x-metaclaw-control-token",
                            "x-antenna-client-version",
                            "range",
                        ]
                        .contains(&h.trim().to_ascii_lowercase().as_str())
                    })
                })
                && private_network.as_deref().is_none_or(|v| v == "true");
            status = if valid { 204 } else { 403 };
            body = Vec::new();
        } else if !get && !post && !(put && path.starts_with(crate::board_service::PREFIX)) {
            status = 405;
            body = b"error: method refused\n".to_vec();
        } else if path == "/api/pair" && post && requested_origin.as_deref() == Some(origin) {
            let reply=json!({"token":token,"origin":origin,"scope":"single-user-private-local"});
            if header("Accept").as_deref()==Some("application/json") {
                media="application/json";body=serde_json::to_vec(&reply)?;
            } else {body=serde_yaml_ng::to_string(&reply)?.into_bytes();}
        } else if path == "/api/hello" && get && trusted_hosted_origin.is_some() {
            let value = browser_access.hello(
                state.api(&path, false, Value::Null)?,
                trusted_hosted_origin.unwrap_or_default(),
                authenticated,
            );
            body = serde_yaml_ng::to_string(&value)?.into_bytes();
        } else if path == "/api/configurator/pair" && post && trusted_hosted_origin.is_some() {
            let result = read_http_body(&mut request)
                .map_err(|_| (422, "invalid pairing payload"))
                .and_then(|value| {
                    browser_access.pair(
                        trusted_hosted_origin.unwrap_or_default(),
                        &value,
                        Instant::now(),
                    )
                });
            let value = match result {
                Ok(value) => value,
                Err((code, message)) => {
                    status = code;
                    json!({"success":false,"error":message})
                }
            };
            body = serde_yaml_ng::to_string(&value)?.into_bytes();
        } else if path.starts_with("/api/") || learning_bridge::paper_resource(&path) {
            if !authenticated {
                status = 403;
                body = b"error: pairing required\n".to_vec();
            } else if path.starts_with(vna_http::PREFIX) {
                vna_http::submit(&mut vna_worker, request, frame);
                continue;
            } else if let Some(tail) = path.strip_prefix(historical_archive::PREFIX) {
                if !get {
                    status = 405;
                    body = b"error: historical antenna archive is read-only\n".to_vec();
                } else if let Some((content_type, bytes)) =
                    state.historical_antenna_archive.as_ref().and_then(|archive| archive.read(tail))
                {
                    media = content_type;
                    body = bytes;
                } else {
                    status = 404;
                    body = b"error: requested historical antenna record is unavailable\n".to_vec();
                }
            } else if let Some(tail) = path.strip_prefix(scene_ris::PREFIX) {
                (status, body) = scene_ris::dispatch(tail, post, &mut request);
            } else if !parked
                && let Some((_, job, duration)) = status_wait
                && !duration.is_zero()
                && state.active.as_deref() == Some(job)
                && waits.len() < job_wait::MAX_WAITERS
                && request.body_length().is_none_or(|length| length == 0)
                && header("Transfer-Encoding").is_none()
                && header("Upgrade").is_none()
            {
                waits.push(job_wait::Pending {
                    request, job: job.to_owned(), expires: Instant::now() + duration,
                });
                continue;
            } else if let Some(known) = assistant_service {
                // WEB-042: the service's own contract listing; no model, worker or solver is asked.
                media = "application/json";
                if !known {
                    status = 404;
                    body = b"{\"error\":\"Unknown assistant service route\"}".to_vec();
                } else if !get {
                    status = 405;
                    body = b"{\"error\":\"method refused\"}".to_vec();
                } else {
                    body = serde_json::to_vec(&assistant_service_capabilities())?;
                }
            } else if path.starts_with("/api/lifecycle/") && hosted_origin.is_some() {
                status = 403;
                body = b"error: runtime lifecycle control is local-only\n".to_vec();
            } else if path.starts_with("/api/circuit/") && !circuit_browser_origin_allowed(requested_origin.as_deref().unwrap_or(origin),origin,trusted_hosted_origin) {
                status=403;media="application/json";body=b"{\"error\":\"Circuit browser owner differs\"}".to_vec();
            } else if path.starts_with("/api/layout-em/") && !circuit_browser_origin_allowed(requested_origin.as_deref().unwrap_or(origin),origin,trusted_hosted_origin) {
                status=403;media="application/json";body=b"{\"error\":\"Layout EM browser owner differs\"}".to_vec();
            } else if path.starts_with(crate::unit_cell_harp::PREFIX) && !circuit_browser_origin_allowed(requested_origin.as_deref().unwrap_or(origin),origin,trusted_hosted_origin) {
                status=403;media="application/json";body=b"{\"error\":\"Unit-cell browser owner differs\"}".to_vec();
            } else if path.starts_with(crate::board_service::PREFIX) && !circuit_browser_origin_allowed(requested_origin.as_deref().unwrap_or(origin),origin,trusted_hosted_origin) {
                status=403;media="application/json";body=b"{\"error\":\"Board service browser owner differs\"}".to_vec();
            } else if path.starts_with(crate::geometry_service::PREFIX) && !circuit_browser_origin_allowed(requested_origin.as_deref().unwrap_or(origin),origin,trusted_hosted_origin) {
                status=403;media="application/json";body=b"{\"error\":\"Geometry service browser owner differs\"}".to_vec();
            } else if path.starts_with(crate::materials_http::PREFIX) && !circuit_browser_origin_allowed(requested_origin.as_deref().unwrap_or(origin),origin,trusted_hosted_origin) {
                status=403;media="application/json";body=b"{\"error\":\"Materials browser owner differs\"}".to_vec();
            } else if path.starts_with(crate::designer_http::PREFIX)
                && requested_origin.as_deref().unwrap_or(origin)!=state.designer_origin
                && requested_origin.as_deref().unwrap_or(origin)!=origin {
                status=403;media="application/json";body=b"{\"error\":\"Designer browser owner differs\"}".to_vec();
            } else if path.starts_with("/api/rfic/")
                && !path.starts_with("/api/rfic/amplifier/")
                && !path.starts_with("/api/rfic/circuit-t1/")
                && requested_origin.as_deref().unwrap_or(origin) != state.rfic_origin
            {
                status = 403;
                body = b"error: RFIC browser owner differs\n".to_vec();
            } else if path.starts_with("/api/rfic/circuit-t1/")
                && requested_origin.as_deref().unwrap_or(origin) != state.t1_origin {
                status = 403;
                body = b"error: T1 browser owner differs\n".to_vec();
            } else if path.starts_with("/api/rfic/amplifier/")
                && requested_origin.as_deref().unwrap_or(origin) != state.amplifier_origin
            {
                status = 403;
                body = b"error: amplifier browser owner differs\n".to_vec();
            } else if path.starts_with(flexible_bridge::PREFIX)
                && requested_origin.as_deref().unwrap_or(origin) != state.flexible_origin
            {
                status=403;body=b"error: Flexible browser owner differs\n".to_vec();
            } else if path.starts_with(&format!("{API}/reduced/"))
                && requested_origin.as_deref().unwrap_or(origin) != state.whole_device_origin
            {
                status = 403;
                body = b"error: reduced browser owner differs\n".to_vec();
            } else if path.starts_with(crate::board_service::PREFIX) && state.board_lent() {
                // RT-013: worker and assistant board routes wait for the lent
                // owner; every other route is answered meanwhile.
                if board_parked.len() < MAX_PARKED_BOARD_REQUESTS {
                    board_parked.push_back(request);
                    continue;
                }
                status = 503;
                media = "application/json; charset=utf-8";
                body = b"{\"error\":\"Board service is busy with earlier requests\",\"kind\":\"WorkerError\"}".to_vec();
            } else if let Some(reply) = crate::layout_em_service::artifact_http(state.layout_em.as_mut(), get, &path, &ranges) {
                // Binary layout artifacts: bounded, single-range reads.
                status = reply.status;
                filter_designer_media = Some(reply.content_type);
                filter_designer_headers = reply.headers;
                body = reply.body;
            } else if crate::board_service::Service::owns_assistant(&path) || crate::geometry_service::owns_assistant(&path) {
                // Host-owned chat loop; outside the compute gate (see board_service/assistant.rs).
                // Saved default_llm, plus the configured local provider for the
                // host preference when no default is saved.
                let mut default_model = match state.suite_models.as_ref() {
                    Some(models) => crate::board_service::assistant::ModelChoice {
                        saved: models.selection(None),
                        local: models.payload().ok().and_then(|p| p["providers"][0]["endpoint"].as_str().map(|endpoint| crate::lens_model::Selection {
                            provider: "ollama".into(), model: "inventory-only".into(), base_url: endpoint.into(), remote: None,
                        })),
                        claude: None,
                    },
                    None => crate::board_service::assistant::ModelChoice::saved(Err("Dashboard model settings are not installed in this runtime".into())),
                };
                // The signed-in Claude Code program, when found, is the default provider.
                // Only capabilities and submit read it: status polls, list and cancel
                // never start the probe on this serve loop.
                let geometry = crate::geometry_service::owns_assistant(&path);
                if crate::board_service::Service::assistant_uses_models(request.method().as_str(), &path)
                    || crate::geometry_service::assistant_uses_models(request.method().as_str(), &path) {
                    default_model.claude = Some(crate::board_service::assistant::ClaudeCode::discover());
                }
                let reply = if geometry {
                    let busy = state.external_compute_busy("geometry-assistant") || state.board_assistant_busy();
                    state.geometry.assistant_http(&mut request, default_model, busy, requested_origin.as_deref().unwrap_or(origin))
                } else {
                    let busy = state.external_compute_busy("board-assistant") || state.geometry.assistant_busy();
                    // WEB-042: the unified entry and the earlier route end in the same
                    // `assistant_request`; every reply passes the shared contract check.
                    let reply = if unified_board {
                        unified_board_assistant(&mut state.board, &mut request, &path, default_model, busy, requested_origin.as_deref().unwrap_or(origin))
                    } else {
                        state.board.assistant_http(&mut request, default_model, busy, requested_origin.as_deref().unwrap_or(origin))
                    };
                    admit_board_assistant_reply(reply)
                };
                status = reply.status;
                filter_designer_media = Some(reply.content_type);
                filter_designer_headers = reply.headers;
                body = reply.body;
            } else if path.starts_with(crate::board_service::PREFIX) {
                // RT-013: the worker round trip (and the upload's body read)
                // runs on the request's own thread with the lent owner.
                state.lend_board(request, frame);
                continue;
            } else if path.starts_with(crate::geometry_service::PREFIX) {
                let reply = state.geometry.http(&mut request);
                status = reply.status;
                filter_designer_media = Some(reply.content_type);
                filter_designer_headers = reply.headers;
                body = reply.body;
            } else if path.starts_with(crate::materials_http::PREFIX) {
                let reply = crate::materials_http::http(&mut request);
                status = reply.status;
                filter_designer_media = Some(reply.content_type);
                filter_designer_headers = reply.headers;
                body = reply.body;
            } else if path.starts_with(crate::filter_designer_service::PREFIX) {
                let route = path.split('?').next().unwrap_or(&path);
                if post && ["/api/filter/designer/evaluate", "/api/filter/designer/optimize"].contains(&route)
                    && state.external_compute_busy("filter-designer") {
                    status=409; body=b"error: Another compute owner is active or unresolved\n".to_vec();
                } else {
                    let reply = state.filter_designer.http(&mut request);
                    status = reply.status;
                    filter_designer_media = Some(reply.content_type);
                    filter_designer_headers = reply.headers;
                    body = reply.body;
                }
            } else {
                let value = read_http_body(&mut request).and_then(|r| {
                    if antenna_projects::owns(&path) {
                        return state.antenna_projects_api(&path,post,r).map(|v|(Some(v),None));
                    }
                    if antenna_assistant::owns(&path) {
                        return state.assistant_api(&path,post,r,requested_origin.as_deref().unwrap_or(origin))
                            .and_then(admit_design_assistant_reply).map(|v|(Some(v),None));
                    }
                    if path=="/api/hello" && get && hosted_origin.is_none() {
                        return Ok((Some(browser_access.local_hello(state.api(&path,false,r)?)),None));
                    }
                    if path == copper_edit_bank::PREFIX || path.starts_with(&format!("{}/",copper_edit_bank::PREFIX)) {
                        return state.copper_bank_api(&path,post,r,requested_origin.as_deref().unwrap_or(origin)).map(|v|(Some(v),None));
                    }
                    if path == metamaterial_family::PREFIX || path.starts_with(&format!("{}/",metamaterial_family::PREFIX)) {
                        return state.metamaterial_family_api(&path,post,r,requested_origin.as_deref().unwrap_or(origin))
                            .map(|v|(Some(v),None));
                    }
                    if path.starts_with(&format!("{API}/evaluation-requests/"))
                        || path == format!("{API}/evaluations") && post && r.get("client_request_id").is_some()
                            && r.get("solver") != Some(&json!("ansys_pyaedt"))
                    {
                        return state.evaluation_request_api(&path, post, r, requested_origin.as_deref().unwrap_or(origin))
                            .map(|v| (Some(v), None));
                    }
                    if path.starts_with("/api/filter/studio/") {
                        return match state.filter_api(&path,post,r,requested_origin.as_deref().unwrap_or(origin))? {
                            filter_bridge::Reply::Json(v)=>Ok((Some(v),None)),
                            filter_bridge::Reply::Artifact{bytes,media:content_type,name}=>{media=content_type;Ok((None,Some((name,bytes))))},
                        };
                    }
                    if path.starts_with(flexible_bridge::PREFIX){return state.flexible_api(&path,post,r,requested_origin.as_deref().unwrap_or(origin)).map(|v|(Some(v),None));}
                    if path.starts_with(crate::designer_http::PREFIX) {
                        let reply=state.designer_api(&path,post,r)?;
                        status=reply.status;
                        return Ok((Some(crate::designer_http::public_payload(reply.value)),None));
                    }
                    if learning_bridge::owns(&path) {
                        let service=state.suite_learning.as_ref().ok_or("Learning resources are not installed")?;
                        let (route,input)=learning_bridge::input(&path,post,r)?;
                        if !post && let Some(name)=route.strip_prefix("/papers/") {
                            media="application/pdf";
                            return Ok((None,Some((name.into(),service.paper_resource(name)?))));
                        }
                        let inference=post && (route=="/api/calc" && input.get("query").is_some() || route=="/api/terminology/translate" && input["model_assist"]==true);
                        if inference && state.external_compute_busy("learning") {return Err("Finish active compute before requesting model interpretation".into());}
                        let model=state.suite_models.as_ref().map(|models|models.selection(if route=="/api/calc"{Some("calculator")}else{None})).transpose()?.flatten();
                        return service.dispatch_with_model(&route,post,&input,model.as_ref()).map(|v|(Some(v),None)).map_err(Into::into);
                    }
                    if path.starts_with("/api/rfic/circuit-t1/") {
                        let external_busy=state.external_compute_busy("t1");
                        return match t1_bridge::dispatch(state.t1.as_mut(), external_busy, &path, post, Some(&r))? {
                            crate::t1_service::application::Reply::Json(value) => Ok((Some(value),None)),
                            crate::t1_service::application::Reply::Artifact{name,content_type,bytes} => {media=content_type;Ok((None,Some((name,bytes))))},
                        };
                    }
                    if path.starts_with("/api/suite/") || path == "/api/runtime/remote-llm" {
                        return state.suite_api(&path,post,r,requested_origin.as_deref().unwrap_or(origin))
                            .map(|v|(Some(v),None));
                    }
                    if let Some(tail)=path.strip_prefix("/api/circuit/") {
                        if !get&&!post{return Err("Circuit API accepts GET or POST".into());}
                        return state.circuit_api(tail,post,if post{Some(r)}else{None},requested_origin.as_deref().unwrap_or(origin),origin,trusted_hosted_origin).map(|v|(Some(v),None));
                    }
                    if let Some(tail)=path.strip_prefix("/api/layout-em/") {
                        if !get&&!post{return Err("Layout EM API accepts GET or POST".into());}
                        return state.layout_em_api(tail,post,if post{Some(r)}else{None},requested_origin.as_deref().unwrap_or(origin),origin,trusted_hosted_origin).map(|v|(Some(v),None));
                    }
                    if let Some(tail) = path.strip_prefix("/api/rfic/amplifier/") {
                        if state.amplifier.is_none() && !post && ["capabilities", "readiness"].contains(&tail) {
                            return Ok((Some(json!({"available":false,"ready":false,"capability":"rfic.amplifier.sg13g2","reason":"No installed amplifier service configured","native_dispatches":0})),None));
                        }
                        if post && tail == "jobs" && state.external_compute_busy("amplifier") {
                            return Err("another compute owner is active or unfenced".into());
                        }
                        let service = state.amplifier.as_mut().ok_or("amplifier service is not configured")?;
                        return match service.dispatch(tail,post,r)? {
                            crate::amplifier_service::Reply::Json(value) => Ok((Some(value),None)),
                            crate::amplifier_service::Reply::Artifact{name,content_type,bytes} => {
                                media = content_type;
                                Ok((None,Some((name,bytes))))
                            },
                        };
                    }
                    if path == "/api/configurator/pairing" && get {
                        if hosted_origin.is_some() { return Err("pairing code is local-only".into()); }
                        return Ok((Some(browser_access.local_code(Instant::now())?),None));
                    }
                    if path == "/api/configurator/unpair" && post {
                        let hosted = trusted_hosted_origin.ok_or("hosted session required")?;
                        return Ok((Some(json!({"success":true,"revoked":browser_access.unpair(hosted,control.as_deref().unwrap_or_default())})),None));
                    }
                    if !post && let Some((name, data)) = state.lens_artifact(&path)? {
                        return Ok((None, Some((name, data))));
                    }
                    if !post && let Some((name, data)) = state.rfic_artifact(&path)? {
                        return Ok((None, Some((name, data))));
                    }
                    state.api(&path, post, r).map(|v| (Some(v), None))
                });
                match value {
                    Ok((Some(v), None)) => {
                        if path.starts_with("/api/rfic/array4x4/") && post {
                            status = match v["status"].as_str() {
                                Some("conflict") => 409,
                                Some("rejected") => 422,
                                _ => status,
                            };
                        }
                        let limit =
                            if path.starts_with("/api/lens/jobs/") && path.ends_with("/result") {
                                48 * 1024 * 1024
                            } else if path.starts_with(crate::unit_cell_harp::PREFIX) {
                                72 * 1024 * 1024
                            } else {
                                16 * 1024 * 1024
                            };
                        if json_job {
                            let (code, encoded) = job_wait::json_status(&v);
                            status = code;
                            media = "application/json";
                            body = encoded;
                        } else if path.starts_with("/api/circuit/") || path.starts_with("/api/layout-em/") || path.starts_with(crate::unit_cell_harp::PREFIX) || path.starts_with(crate::designer_http::PREFIX) || json_suite_status || antenna_projects::owns(&path) || path.starts_with("/api/lifecycle/") || learning_bridge::owns(&path) || ["/api/rfic/amplifier/model", "/api/rfic/amplifier/candidate"]
                            .contains(&path.as_str())
                        {
                            // Compact project JSON keeps the 12 MiB document
                            // contract independent of array indentation growth.
                            let encoded = if antenna_projects::owns(&path) || path.starts_with("/api/layout-em/") || path.starts_with(crate::unit_cell_harp::PREFIX) { serde_json::to_vec(&v)? } else { serde_json::to_vec_pretty(&v)? };
                            if encoded.len() > limit {
                                status = 422;
                                body =
                                    b"error: amplifier model exceeds bounded transport\n".to_vec();
                            } else {
                                media = "application/json";
                                body = encoded;
                            }
                        } else {
                            let (reply_status, encoded) = yaml_api_response(&path, &v);
                            if reply_status != 200 {
                                status = reply_status;
                            }
                            body = encoded;
                        }
                    }
                    Ok((None, Some((name, data)))) => {
                        media = if path.starts_with("/api/filter/studio/") || learning_bridge::paper_resource(&path) || path.starts_with("/api/rfic/amplifier/") || path.starts_with("/api/rfic/circuit-t1/") {
                            media
                        } else if name.ends_with(".npz") || name.ends_with(".stl") {
                            "application/octet-stream"
                        } else if name.ends_with(".csv") {
                            "text/csv; charset=utf-8"
                        } else if name.ends_with(".json") {
                            "application/json"
                        } else {
                            "application/yaml"
                        };
                        attachment = Some(name);
                        body = data;
                    }
                    Ok(_) => return Err("invalid API response".into()),
                    Err(e) => {
                        status=e.downcast_ref::<antenna_projects::Error>().map_or_else(||e.downcast_ref::<crate::filter_service::Error>().map_or(422,|v|v.status),|v|v.status);
                        if let Some(error)=e.downcast_ref::<crate::designer_http::Error>() {status=error.status;}
                        let detail=if let Some(v)=e.downcast_ref::<crate::filter_service::Error>() {
                            let mut payload=v.extra.clone();
                            if !payload.is_object(){payload=json!({});}
                            payload["error"]=json!(v.message); payload
                        }else{json!({"error":e.to_string()})};
                        if path.starts_with(crate::designer_http::PREFIX) {
                            let mut detail=detail;
                            detail["error"]=json!(crate::designer_http::public_error(&e.to_string()));
                            if let Some(code)=e.downcast_ref::<crate::designer_http::Error>().and_then(|error|error.code) {
                                detail["code"]=json!(code);
                            }
                            media="application/json";body=serde_json::to_vec(&detail)?;
                        } else if path.starts_with("/api/circuit/") || path.starts_with("/api/layout-em/") || path.starts_with(crate::unit_cell_harp::PREFIX) {
                            media="application/json";body=serde_json::to_vec(&detail)?;
                        } else if antenna_projects::owns(&path) {
                            media="application/json";
                            body=serde_json::to_vec(e.downcast_ref::<antenna_projects::Error>().map_or(&detail,|v|&v.payload))?;
                        } else { body=serde_yaml_ng::to_string(&detail)?.into_bytes(); }
                    }
                }
            }
        } else if !post
            && (original_export.as_ref().and_then(|export| export.file(&path)).is_some()
                || original_unit_cell::file(&path).is_some()
                || original_export.is_none() && (desktop_entry(&path) || math_asset(&path) || [
                "/",
                "/index.html",
                "/bootstrap.js",
                "/studio.css",
                "/pkg/metaclaw_studio.js",
                "/pkg/metaclaw_studio_bg.wasm",
            ]
            .contains(&path.as_str())))
        {
            let name = if let Some(file) = original_export.as_ref().and_then(|export| export.file(&path)) {
                file
            } else if let Some(file) = original_unit_cell::file(&path) {
                file
            } else if desktop_entry(&path) {
                "index.html"
            } else {
                &path[1..]
            };
            media = if let Some(content_type) = static_export::media(name) {
                content_type
            } else if name.ends_with("wasm") {
                "application/wasm"
            } else if name.ends_with("js") || name.ends_with("mjs") {
                "text/javascript"
            } else if name.ends_with("css") {
                "text/css"
            } else {
                "text/html"
            };
            // RT-011: a static file this root does not hold (or a linked path) is a 404 for
            // that request; the error must never leave the serve loop and end the runtime.
            match static_file(static_root, name) {
                Some(bytes) => body = bytes,
                None => {
                    status = 404;
                    media = "text/plain; charset=utf-8";
                    body = b"Not found".to_vec();
                }
            }
        } else {
            status = 404;
            body = b"Not found".to_vec();
        }
        let response = frame.response(
            status,
            filter_designer_media.as_deref().unwrap_or(media),
            body,
            filter_designer_headers,
            attachment,
        )?;
        let _ = request.respond(response);
        if state.shutdown {
            for wait in waits {
                let _ = wait.request.respond(Response::empty(StatusCode(503)));
            }
            for parked in board_parked.drain(..) {
                let _ = parked.respond(Response::empty(StatusCode(503)));
            }
            return Ok(());
        }
    }
    })();
    // RT-013: however the loop ended, the board owner is back in `State`
    // (its owner closes it) and no request thread outlives the loop.
    state.reclaim_board(true);
    state.join_board_threads(true);
    if let Some(worker) = vna_worker {
        worker.close();
    }
    for parked in board_parked {
        let _ = parked.respond(Response::empty(StatusCode(503)));
    }
    served.and(state.flush_job_timing(&mut pending_timing))
}

// ---------------------------------------------------------------------------
// WEB-042: one assistant service for the studio.
//
// `/api/assistant/v1` is the one assistant entry. It routes by surface:
//
//   GET  /api/assistant/v1/capabilities                       this service's contract listing
//   *    /api/assistant/v1/design[/...]                       design edits (circuit, transmitter)
//   GET  /api/assistant/v1/board/capabilities                 board assistant capabilities
//   *    /api/assistant/v1/board/boards/<id>[/jobs[/<job>[/cancel]]]   board assistant jobs
//
// Both surfaces keep their own back end (`antenna_assistant`, the board
// service's `assistant`), state the same `assistant_core` contract and are
// reached through the same dispatch below. The earlier routes
// (`/api/antenna/live/workspace/assistant/rfic...`, `/api/board/...assistant...`)
// stay as aliases of the same handlers. On either spelling a reply that claims
// an accepted or applied edit is refused before it leaves the host:
// `edits_accepted_by_assistant` is 0, and only the user's Accept in the page
// changes a design or a board.

/// The unified assistant entry (WEB-042).
pub(crate) const ASSISTANT_PREFIX: &str = "/api/assistant/v1";
const ASSISTANT_SERVICE_SCHEMA: &str = "metahz.assistant-service/1";

/// What an assistant request is, whichever spelling it arrived with.
#[derive(Debug, PartialEq, Eq)]
enum AssistantEntry {
    /// `/api/assistant/v1/capabilities`: the service's own contract listing.
    Service,
    /// A request of one surface. `path` is the surface's own route (the
    /// query string, when there is one, is kept); `alias` is true when the
    /// request arrived on that route itself.
    Surface {
        surface: crate::assistant_core::Surface,
        path: String,
        alias: bool,
    },
    /// Under the unified prefix, but no route of the service.
    Unknown,
}

/// The board assistant route of a unified `board/...` tail, or None.
fn board_assistant_path(tail: &str) -> Option<String> {
    if tail == "capabilities" {
        return Some(crate::board_service::assistant::CAPABILITIES_PATH.to_owned());
    }
    let parts: Vec<&str> = tail.split('/').collect();
    let [collection, board, rest @ ..] = parts.as_slice() else {
        return None;
    };
    if *collection != "boards" || board.is_empty() {
        return None;
    }
    let mut inner = format!("{}boards/{board}/assistant", crate::board_service::PREFIX);
    for part in rest {
        inner.push('/');
        inner.push_str(part);
    }
    Some(inner)
}

/// Reads a request path as an assistant request: the unified entry, or one of
/// the two surfaces' own routes. None for every other path. Pure.
fn assistant_entry(path: &str) -> Option<AssistantEntry> {
    use crate::assistant_core::Surface;
    let (route, query) = match path.split_once('?') {
        Some((route, query)) => (route, Some(query)),
        None => (path, None),
    };
    if let Some(rest) = route.strip_prefix(ASSISTANT_PREFIX) {
        // `/api/assistant/v10` is not this service.
        if !rest.is_empty() && !rest.starts_with('/') {
            return None;
        }
        let rest = rest.strip_prefix('/').unwrap_or("");
        let (surface, tail) = match rest.split_once('/') {
            Some((surface, tail)) => (surface, Some(tail)),
            None => (rest, None),
        };
        let inner = match (surface, tail) {
            ("capabilities", None) => return Some(AssistantEntry::Service),
            ("design", None) => Some((Surface::Design, antenna_assistant::RFIC_STUDIO_PREFIX.to_owned())),
            ("design", Some(tail)) if !tail.is_empty() => Some((
                Surface::Design,
                format!("{}/{tail}", antenna_assistant::RFIC_STUDIO_PREFIX),
            )),
            ("board", Some(tail)) => board_assistant_path(tail).map(|inner| (Surface::Board, inner)),
            _ => None,
        };
        // A unified request reaches a surface only through a route that
        // surface owns; nothing else of the board or antenna API is reachable.
        let owned = |surface: Surface, inner: &str| match surface {
            Surface::Board => crate::board_service::Service::owns_assistant(inner),
            Surface::Design => antenna_assistant::owns(inner),
        };
        return Some(match inner {
            Some((surface, inner)) if owned(surface, &inner) => AssistantEntry::Surface {
                surface,
                path: match query {
                    Some(query) => format!("{inner}?{query}"),
                    None => inner,
                },
                alias: false,
            },
            _ => AssistantEntry::Unknown,
        });
    }
    let surface = if crate::board_service::Service::owns_assistant(path) {
        Surface::Board
    } else if antenna_assistant::owns(path) {
        Surface::Design
    } else {
        return None;
    };
    Some(AssistantEntry::Surface { surface, path: path.to_owned(), alias: true })
}

/// `GET /api/assistant/v1/capabilities`: both surfaces, their routes and the
/// one contract. Nothing is probed: no model, worker or solver is asked.
fn assistant_service_capabilities() -> Value {
    use crate::assistant_core::{ACCEPTED_KEY, CONTRACT_KEY, EDITS_ACCEPTED_BY_ASSISTANT, Surface, contract};
    let surface = |surface: Surface, alias: &str| {
        json!({"route":format!("{ASSISTANT_PREFIX}/{}", surface.name()),"alias":alias,CONTRACT_KEY:contract(surface)})
    };
    json!({"schema":ASSISTANT_SERVICE_SCHEMA,"prefix":ASSISTANT_PREFIX,"read_only":true,
        "assistant_accepts_edits":false,ACCEPTED_KEY:EDITS_ACCEPTED_BY_ASSISTANT,
        "surfaces":{
            "board":surface(Surface::Board,"/api/board/boards/{board}/assistant"),
            "design":surface(Surface::Design,antenna_assistant::RFIC_STUDIO_PREFIX)}})
}

/// The contract check of a design assistant reply before it leaves the host.
fn admit_design_assistant_reply(view: Value) -> Result<Value> {
    crate::assistant_core::verify(crate::assistant_core::Surface::Design, &view)?;
    Ok(view)
}

/// The contract check of a board assistant reply before it leaves the host. A
/// successful JSON reply that claims an accepted or applied edit becomes a
/// 502 with the reason; every other reply is returned as it is.
fn admit_board_assistant_reply(reply: crate::filter_designer_service::Reply) -> crate::filter_designer_service::Reply {
    if !(200..300).contains(&reply.status) {
        return reply;
    }
    let Ok(view) = serde_json::from_slice::<Value>(&reply.body) else {
        return reply;
    };
    match crate::assistant_core::verify(crate::assistant_core::Surface::Board, &view) {
        Ok(()) => reply,
        Err(reason) => assistant_refusal(502, &reason),
    }
}

fn assistant_refusal(status: u16, message: &str) -> crate::filter_designer_service::Reply {
    crate::filter_designer_service::Reply {
        status,
        content_type: "application/json; charset=utf-8".into(),
        headers: BTreeMap::new(),
        body: serde_json::to_vec(&json!({"error":message,"kind":"AssistantContract"})).unwrap_or_default(),
    }
}

/// A board assistant request that arrived on the unified entry: the body is
/// read with the board assistant's own bound, then the board service's
/// `assistant_request` answers for the surface route `path`, exactly as it
/// does for the earlier route.
fn unified_board_assistant(
    board: &mut crate::board_service::Service,
    request: &mut tiny_http::Request,
    path: &str,
    default_model: crate::board_service::assistant::ModelChoice,
    compute_busy: bool,
    origin: &str,
) -> crate::filter_designer_service::Reply {
    use std::io::Read;
    let limit = crate::board_service::assistant::MAX_SUBMISSION_BYTES;
    if request.body_length().is_some_and(|n| n > limit) {
        return assistant_refusal(413, "Assistant submission is too large");
    }
    let mut body = Vec::new();
    if request
        .as_reader()
        .take(limit as u64 + 1)
        .read_to_end(&mut body)
        .is_err()
    {
        return assistant_refusal(400, "Cannot read request body");
    }
    if body.len() > limit {
        return assistant_refusal(413, "Assistant submission is too large");
    }
    let content_type = request
        .headers()
        .iter()
        .find(|h| h.field.equiv("Content-Type"))
        .map_or(String::new(), |h| h.value.as_str().to_owned());
    let method = request.method().as_str().to_owned();
    board.assistant_request(&method, path, &content_type, &body, default_model, compute_busy, origin)
}

/// The bytes of a static file under `static_root`, or None when it is absent,
/// unreadable or reached through a link or reparse point (RT-011).
fn static_file(static_root: &Path, name: &str) -> Option<Vec<u8>> {
    let file = static_root.join(name);
    crate::field_view::no_links(&file).ok()?;
    fs::read(file).ok()
}

// Each reply has a bounded encoder; a large/corrupt logical result must not
// unwind the service loop or remove the durable result from its owner.
fn desktop_entry(path: &str) -> bool {
    path == "/index.html" || metaclaw_studio::deployment::page_for_path(path).is_some()
}
fn math_asset(path:&str)->bool {
    path.strip_prefix("/vendor/katex/").is_some_and(|relative|{
        !relative.is_empty() && relative.len()<180 && relative.split('/').all(|s|!s.is_empty()&&!s.starts_with('.')&&s.bytes().all(|b|b.is_ascii_alphanumeric()||b"._-".contains(&b)))
            && [".mjs",".css",".woff2",".woff",".ttf",".txt"].iter().any(|extension|relative.ends_with(extension))
    })
}

fn yaml_api_response(path: &str, value: &Value) -> (u16, Vec<u8>) {
    let detailed = path.starts_with("/api/lens/jobs/") && path.ends_with("/result");
    let (bytes, nodes) = if discovery_record_response(path, value) {
        // A 1024-design campaign retains every measured candidate, decision and
        // charged request. Its history is a document, not a small control reply.
        // Keep this allowance local; inputs and unrelated replies stay bounded
        // by their existing limits. The browser uses the same explicit limits.
        (64 << 20, 2_000_000)
    } else if detailed {
        (48 << 20, 4_500_000)
    } else {
        (16 << 20, 100_000)
    };
    match metaclaw_contracts::yaml_output::encode_with_nodes(value, bytes, nodes) {
        Ok(text) => (200, text.into_bytes()),
        Err(error) => (
            422,
            format!(
                "error: {}\ncode: response_limit\nresult_preserved: true\n",
                serde_json::to_string(&error.to_string()).expect("string serializes")
            )
            .into_bytes(),
        ),
    }
}

fn discovery_record_response(path: &str, value: &Value) -> bool {
    if value["schema"] != "metaclaw.rust-ado-run/1" {
        return false;
    }
    let Some(id) = value["id"].as_str().filter(|id| id.len() == 32
        && id.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))) else {
        return false;
    };
    let Some(tail) = path.strip_prefix("/api/antenna/live/workspace/discoveries") else {
        return false;
    };
    if tail.is_empty() { return true; } // A successfully admitted new run.
    let Some(tail) = tail.strip_prefix('/') else { return false; };
    let (route_id, action) = tail.split_once('/').unwrap_or((tail, ""));
    route_id == id && ["", "stop", "pause", "recover", "resume",
        "activate-dual-band-exploration", "reconcile-provider-cancellation",
        "reconcile-provider-rejection", "settle-native-failure"].contains(&action)
}

#[cfg(test)]
mod tests {
    #[cfg(windows)]
    #[test]
    fn material_models_refuse_an_old_worker_before_dispatch() {
        let models = json!([{"used_model":"djordjevic_sarkar"}]);
        assert!(require_material_model_worker(Some(&models), None).is_err());
        assert!(require_material_model_worker(Some(&models), Some(&json!({}))).is_err());
        assert!(require_material_model_worker(Some(&models), Some(&json!({"material_model_reporting_version":1}))).is_ok());
        assert!(require_material_model_worker(Some(&json!([{"used_model":"per_frequency"}])), None).is_err());
        assert!(require_material_model_worker(Some(&json!([{"used_model":"debye"}])), None).is_err());
        assert!(require_material_model_worker(Some(&json!([])), None).is_ok());
        assert!(require_material_model_worker(None, None).is_ok());
    }

    #[test]
    fn previously_closed_worker_still_returns_terminal_event_for_host_shutdown() {
        use super::*;
        use std::os::windows::process::CommandExt;
        // A reaped inert child represents the already-closed ownership state;
        // no numerical process or GPU fence is manufactured by this fixture.
        let mut child=Command::new("cmd.exe").args(["/d","/c","exit","0"])
            .creation_flags(0x08000000).stdin(Stdio::piped()).stdout(Stdio::null()).spawn().unwrap();
        let stdin=Arc::new(Mutex::new(child.stdin.take().unwrap()));
        assert!(child.wait().unwrap().success());
        let (_sender,rx)=mpsc::sync_channel(1);
        let mut worker=Worker {child,stdin,rx,closed:true,close_terminal_events:vec![],ready_identity:None};
        for _ in 0..2 {
            let receipt=worker.close().unwrap();
            assert_eq!(receipt["event"],"closed");
            assert_eq!(receipt["gpu_fence_verified"],true);
            assert_eq!(receipt["owned_resources_released"],true);
            assert_eq!(receipt["idempotent"],true);
        }
    }
    use super::*;
    pub(super) fn lifecycle_fixture(root: PathBuf) -> State {
        let config: Config = serde_json::from_value(json!({"port":18071,"static_root":root,
            "jobs_root":root,"defer_antenna_start":true,"token_env":"TEST_UNUSED"})).unwrap();
        State {
            assistant: antenna_assistant::Service::default(),
            antenna_projects:None,antenna_projects_error:None,
            models:BTreeMap::new(),jobs:BTreeMap::new(),active:None,active_started:None,
            unknown:false,worker:worker_slot::Slot::new(&config),root,shutdown:false,
            archive_root:None,historical_antenna_archive:None,lens:None,hfss:None,hfss_verification:None,rfic:None,rfic_origin:String::new(),
            designer:None,designer_origin:String::new(),designer_error:None,
            whole_device:None,whole_device_origin:String::new(),amplifier:None,
            amplifier_origin:String::new(),circuit:None,layout_em:None,installed_identity:None,discovery:None,
            discovery_endpoint:None,antenna_profile:AntennaProfile::GeneralPecModes,
            plan_memo:Mutex::new(None),validated_input:None,verify_memo:None,early_verification:None,plan_memo_hits:std::sync::atomic::AtomicUsize::new(0),
            suite_models:None,suite_remote:None,t1:None,filter:None,flexible:None,
            filter_designer:crate::filter_designer_service::Service::new(None),
        board:crate::board_service::Service::new(None),
            board_loan:BoardLoan::default(),
            geometry:crate::geometry_service::new(None),
            flexible_origin:String::new(),t1_origin:String::new(),suite_profiles:None,
            suite_identity:None,suite_profile_error:None,suite_learning:None,
            suite_circuits:None,suite_circuit_errors:BTreeMap::new(),suite_prepared_families:None,
            suite_prepared_family_error:None,
            copper_bank:copper_edit_bank::Service::new(),
            unit_cell_harp:None,
        }
    }
    #[test]
    fn scene_feature_catalog_and_wave_readiness_are_routed() {
        let root = std::env::temp_dir();
        let mut state = lifecycle_fixture(root.clone());
        let config: Config = serde_json::from_value(json!({
            "port":18071,"static_root":root,"jobs_root":root,"token_env":"TEST_UNUSED",
            "defer_antenna_start":true,"worker":"unused-test-worker.exe"
        })).unwrap();
        state.worker = worker_slot::Slot::new(&config);
        let catalog = state.api(&format!("{API}/catalog"), false, Value::Null).unwrap();
        assert_eq!(catalog["scene_features"].as_array().unwrap().len(), 3);
        let request = serde_yaml_ng::from_str(include_str!(
            "../../../demos/metaRayBan_antenna/site/public/api-reference/example-wave-port.yaml"
        )).unwrap();
        let readiness = state.api(&format!("{API}/readiness"), true, request).unwrap();
        assert_eq!(readiness["resource"]["route"], "wave_port", "{readiness}");
    }
    /// HARP-054: the body-loading settings of an EM Studio evaluation reach
    /// the scene planner unchanged (the job and the scene worker receive the
    /// same `settings` object), a request without them plans as before, and a
    /// refused budget is reported as the solver's own admission message.
    #[test]
    fn body_loading_power_settings_reach_scene_admission() {
        let root = std::env::temp_dir();
        let mut state = lifecycle_fixture(root.clone());
        let config: Config = serde_json::from_value(json!({
            "port":18071,"static_root":root,"jobs_root":root,"token_env":"TEST_UNUSED",
            "defer_antenna_start":true,"worker":"unused-test-worker.exe"
        })).unwrap();
        state.worker = worker_slot::Slot::new(&config);
        let a: Vec<_> = (-2..=16).map(|i| f64::from(i) * 0.001).collect();
        let scene = json!({"schema":"metaclaw.antenna-scene/1","id":"body-loading-settings","revision":0,"name":"Body-loading settings fixture","units":"m","provenance":{"scope":"unqualified admission fixture"},
            "materials":[{"id":"substrate","epsilon_r":3.2,"mu_r":1.,"loss":{"kind":"conductivity","sigma_s_m":0.01}},
                         {"id":"head-tissue","epsilon_r":39.2,"mu_r":1.,"loss":{"kind":"conductivity","sigma_s_m":1.8}}],
            "dielectrics":[{"id":"board","material_id":"substrate","bounds_m":[0.004,0.008,0.004,0.008,0.005,0.006]},
                           {"id":"head-0","material_id":"head-tissue","bounds_m":[0.004,0.008,0.004,0.008,0.003,0.005]}],
            "conductors":[
                {"id":"negative","kind":"sheet","role":"fixed","bounds_m":[0.004,0.008,0.004,0.005,0.006,0.006]},
                {"id":"positive","kind":"sheet","role":"fixed","bounds_m":[0.004,0.008,0.006,0.008,0.006,0.006]}],
            "initial_conductor_ids":[],"ports":[{"id":"P1","type":"lumped","reference_ohm":50,"positive_conductor_ids":["positive"],"negative_conductor_ids":["negative"],"sheet_bounds_m":[0.005,0.006,0.005,0.006,0.006,0.006],"integration_line_m":[[0.0055,0.006,0.006],[0.0055,0.005,0.006]],"deembed_m":0}],
            "frequencies_hz":[2.4e9,2.45e9,2.5e9],"targets":[{"id":"band","start_hz":2.4e9,"stop_hz":2.5e9,"max_s11_db":-10,"weight":1}],"mesh":{"axes_m":{"x":a,"y":a,"z":a},"pml_cells":1},"boundary":{"type":"open","padding_m":0.001}});
        let request = |settings: Value| json!({"scene":scene,"solver":"harp_v1","settings":settings});
        let plain = request(json!({"harp_mode":"direct","duration_ns":0.02,"power_outputs":true}));
        let wired = request(json!({"harp_mode":"direct","duration_ns":0.02,"power_outputs":true,
            "dielectric_loss_by_material":true,"power_monitor_max_bytes":1u64 << 30}));
        for r in [&plain, &wired] {
            let readiness = state.api(&format!("{API}/readiness"), true, r.clone()).unwrap();
            assert_eq!(readiness["ready"], true, "{readiness}");
        }
        assert!(!state.scene_plan(&plain).unwrap().loss_by_material());
        let plan = state.scene_plan(&wired).unwrap();
        assert!(plan.loss_by_material());
        assert_eq!(plan.effective_settings()["power_monitor_max_bytes"], json!(1u64 << 30));
        assert_eq!(plan.effective_settings()["dielectric_loss_by_material"], true);
        for (settings, message) in [
            (json!({"harp_mode":"direct","duration_ns":0.02,"dielectric_loss_by_material":true}),
             "dielectric_loss_by_material requires complete native power_outputs"),
            (json!({"harp_mode":"direct","duration_ns":0.02,"power_outputs":true,"power_monitor_max_bytes":0}),
             "power_monitor_max_bytes must be a positive integer"),
            (json!({"harp_mode":"direct","duration_ns":0.02,"power_outputs":true,"power_monitor_max_bytes":64u64 << 30}),
             "power_monitor_max_bytes exceeds host_memory_bytes or device_memory_bytes"),
        ] {
            let readiness = state.api(&format!("{API}/readiness"), true, request(settings)).unwrap();
            assert_eq!(readiness["ready"], false, "{readiness}");
            assert_eq!(readiness["requirements"][0]["message"], message, "{readiness}");
        }
    }
    #[test]
    fn idle_close_and_eof_settle_exact_owner_without_replay_or_unknown_job() {
        let root=std::env::current_dir().unwrap().join("tmp").join(format!("idle-host-{}",id().unwrap()));
        fs::create_dir_all(&root).unwrap();
        let mut state=lifecycle_fixture(root.clone());
        let (slot,tx,event)=worker_slot::Slot::exited_fixture(&root,0);state.worker=slot;
        tx.send(event).unwrap();tx.send(json!({"event":"connection_lost"})).unwrap();
        state.consume().unwrap();assert!(!state.unknown);assert!(state.jobs.is_empty());
        let health=state.api("/api/engine-health",false,json!({})).unwrap();
        assert_eq!(health["engines"]["harp_v1"]["worker_status"],"closed");
        assert_eq!(health["engines"]["harp_v1"]["restart_required"],true);
        assert_eq!(health["engines"]["harp_v1"]["profile_accepting_requests"],false);
        assert!(state.worker.start().is_err());
        let closed=state.close_worker().unwrap();assert_eq!(closed["cleanup_verified"],true);
        // A result after verified close is still an unsolicited result.
        tx.send(json!({"event":"result"})).unwrap();state.consume().unwrap();assert!(state.unknown);
        drop(state);fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn idle_close_never_settles_an_active_or_uncertain_job() {
        for active in [true,false] {
            let root=std::env::current_dir().unwrap().join("tmp").join(format!("idle-host-refuse-{}",id().unwrap()));
            fs::create_dir_all(&root).unwrap();let mut state=lifecycle_fixture(root.clone());
            let (slot,tx,event)=worker_slot::Slot::exited_fixture(&root,0);state.worker=slot;
            if active {state.active=Some("inflight".into());state.jobs.insert("inflight".into(),json!({"status":"running"}));}
            else {state.unknown=true;}
            tx.send(event).unwrap();state.consume().unwrap();assert!(state.unknown);
            assert!(state.worker.idle_close_receipt().is_none());
            if active {assert_eq!(state.jobs["inflight"]["status"],"interrupted");}
            assert!(!root.join("IDLE_WORKER_CLOSED.json").exists());
            drop(state);fs::remove_dir_all(root).unwrap();
        }
    }
    #[test]
    fn fenced_transport_failure_preserves_partial_job_and_reaps_exact_owner() {
        for corrupt in ["none", "owner", "request", "fence", "exit", "legacy"] {
            let root=std::env::current_dir().unwrap().join("tmp").join(format!("failure-host-{}",id().unwrap()));
            fs::create_dir_all(&root).unwrap();
            let mut state=lifecycle_fixture(root.clone());
            let (slot,tx,closed)=worker_slot::Slot::exited_fixture(&root,1);state.worker=slot;
            state.active=Some("partial".into());
            state.jobs.insert("partial".into(),json!({"status":"running","progress":{"forward_index":4},"candidates":[]}));
            let mut event=json!({"event":"protocol_failure","request_id":"partial","reason":"Deadline",
                "worker_identity":closed["worker_identity"],"result_admitted":false,"automatic_replay":false,
                "cleanup_verified":true,"cleanup_error":null,
                "cleanup":{"event":"closed","gpu_fence_verified":true,"owned_resources_released":true},
                "post_cleanup_diagnostics":{"stage":"complete","channel_closed":true,"channel_eof":true,"exit_status_after_close":0}});
            match corrupt {
                "owner"=>event["worker_identity"]["pid"]=json!(99),
                "request"=>event["request_id"]=Value::Null,
                "fence"=>event["cleanup"]["gpu_fence_verified"]=json!(false),
                "exit"=>event["post_cleanup_diagnostics"]["exit_status_after_close"]=json!(1),
                "legacy"=>event["post_cleanup_diagnostics"]=Value::Null,
                _=>{}
            }
            tx.send(event.clone()).unwrap();tx.send(json!({"event":"connection_lost"})).unwrap();
            state.consume().unwrap();
            assert_eq!(state.jobs["partial"]["status"],"interrupted");
            assert_eq!(state.jobs["partial"]["error"],event);
            assert_eq!(state.jobs["partial"]["progress"]["forward_index"],4);
            assert_eq!(state.jobs["partial"]["candidates"],json!([]));
            assert_eq!(state.unknown,corrupt!="none");
            if corrupt=="none" {
                let receipt=state.worker.idle_close_receipt().unwrap();
                assert_eq!(receipt["closure_kind"],"transport_failure");
                assert_eq!(receipt["failed_request_id"],"partial");
                assert_eq!(receipt["owned_process_exited"],true);
                assert_eq!(receipt["process_exit_status"],1);
                assert!(state.worker.start().is_err());
                assert_eq!(state.close_worker().unwrap()["cleanup_verified"],true);
            } else {assert!(state.worker.idle_close_receipt().is_none());}
            drop(state);fs::remove_dir_all(root).unwrap();
        }
    }
    #[test]
    fn idle_shutdown_rechecks_after_status_and_preserves_active_or_uncertain_work() {
        let root=std::env::current_dir().unwrap().join("tmp").join(format!("tray-refusal-{}",id().unwrap()));
        let mut state=lifecycle_fixture(root.clone());
        assert_eq!(state.api("/api/lifecycle/status",false,Value::Null).unwrap()["shutdown_allowed"],true);
        state.active=Some("started-after-status".into());
        state.jobs.insert("started-after-status".into(),json!({"status":"running"}));
        assert!(state.api("/api/lifecycle/shutdown-idle",true,json!({})).is_err());
        assert_eq!(state.active.as_deref(),Some("started-after-status"));
        assert_eq!(state.jobs["started-after-status"]["status"],"running");
        assert!(!state.shutdown); assert!(!root.exists());
        state.active=None; state.unknown=true;
        assert_eq!(state.api("/api/lifecycle/status",false,Value::Null).unwrap()["shutdown_allowed"],false);
        assert!(state.api("/api/lifecycle/shutdown-idle",true,json!({})).is_err());
        assert!(state.unknown); assert!(!state.shutdown); assert!(!root.exists());
    }
    #[test]
    fn rfic_math_capabilities_dispatch_through_studio_api() {
        let root=std::env::current_dir().unwrap().join("tmp").join(format!("rfic-math-route-{}",id().unwrap()));
        let mut state=lifecycle_fixture(root.clone());
        let caps=state.api("/api/rfic-math/v1/capabilities",false,Value::Null).unwrap();
        assert_eq!(caps,crate::rfic_math::capabilities());
        assert_eq!(caps["schema"],crate::rfic_math::SCHEMA);
        assert_eq!(caps["physical_rf_qualified"],false);
        assert!(state.api("/api/rfic-math/v1/capabilities",true,json!({})).is_err());
        assert!(!state.shutdown); assert!(!root.exists());
    }
    #[test]
    fn idle_shutdown_releases_only_deferred_owner_and_writes_receipt() {
        let root=std::env::current_dir().unwrap().join("tmp").join(format!("tray-close-{}",id().unwrap()));
        fs::create_dir_all(&root).unwrap();
        let mut state=lifecycle_fixture(root.clone());
        let receipt=state.api("/api/lifecycle/shutdown-idle",true,json!({})).unwrap();
        assert_eq!(receipt["event"],"closed");
        assert_eq!(receipt["owned_resources_released"],true);
        assert_eq!(receipt["processes_started"],0);
        assert!(state.shutdown); assert!(root.join("SHUTDOWN.json").exists());
        fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn oversized_reply_preserves_owner_and_next_request() {
        let value = json!({"values":vec![0.5;100_001]});
        let (status, body) = yaml_api_response("/api/control", &value);
        assert_eq!(status, 422);
        let refusal: Value = serde_yaml_ng::from_slice(&body).unwrap();
        assert_eq!(refusal["code"], "response_limit");
        assert_eq!(refusal["result_preserved"], true);
        let (status, body) = yaml_api_response("/api/lens/jobs/owned/result", &value);
        assert_eq!(status, 200);
        // The expanded lens budget cannot leak into the next control response.
        assert_eq!(yaml_api_response("/api/control", &value).0, 422);
        assert_eq!(
            yaml_api_response("/api/hello", &json!({"healthy":true})).0,
            200
        );
        assert!(!body.is_empty());
    }
    #[test]
    fn discovery_history_has_its_own_bounded_reply_without_relaxing_control() {
        let id = "a6b2c0aee65141f1a4e624cd1e891848";
        let path = format!("/api/antenna/live/workspace/discoveries/{id}");
        let value = json!({"schema":"metaclaw.rust-ado-run/1","id":id,
            "candidates":vec![0.5;100_001]});
        let (status, body) = yaml_api_response(&path, &value);
        assert_eq!(status, 200);
        let decoded:Value = serde_yaml_ng::from_slice(&body).unwrap();
        assert_eq!(decoded, value);
        for action in ["pause", "resume", "settle-native-failure"] {
            assert_eq!(yaml_api_response(&format!("{path}/{action}"), &value).0, 200);
        }
        for bad in ["/api/control".to_owned(),format!("{path}/input"),
            format!("{path}/unknown"),format!("{path}?large=true"),
            "/api/antenna/live/workspace/discoveries/00000000000000000000000000000000".into()] {
            assert_eq!(yaml_api_response(&bad, &value).0, 422, "{bad}");
        }
        let oversized = json!({"schema":"metaclaw.rust-ado-run/1","id":id,
            "candidates":vec![0;2_000_001]});
        let (status, refusal) = yaml_api_response(&path, &oversized);
        assert_eq!(status,422);
        assert_eq!(serde_yaml_ng::from_slice::<Value>(&refusal).unwrap()["result_preserved"],true);
        assert_eq!(yaml_api_response("/api/hello", &json!({"healthy":true})).0, 200);
    }
    #[test]
    #[ignore = "Read-only retained campaign response; requires an explicit retained JSON file"]
    fn retained_campaign_1024_response_preserves_full_history() {
        let file=std::env::var("ADO_RESPONSE_RECORD").unwrap();
        let raw=fs::read(file).unwrap();
        assert!(raw.len()<=16<<20);
        let root:Value=serde_json::from_slice(&raw).unwrap();
        let mut record=root.get("run").unwrap_or(&root).clone();
        let candidates=record["candidates"].as_array().unwrap();
        let candidate=candidates.iter().filter(|c|c["status"]=="evaluated")
            .max_by_key(|c|serde_json::to_vec(c).unwrap().len()).unwrap().clone();
        let decision=record["decisions"].as_array().unwrap().iter()
            .max_by_key(|d|serde_json::to_vec(d).unwrap().len()).unwrap().clone();
        // Capacity fixture only: retained measured payloads are repeated to
        // exercise the requested allowance, never presented as fresh results.
        while record["candidates"].as_array().unwrap().len()<1024 {
            record["candidates"].as_array_mut().unwrap().push(candidate.clone());
        }
        while record["decisions"].as_array().unwrap().len()<1024 {
            record["decisions"].as_array_mut().unwrap().push(decision.clone());
        }
        let path=format!("/api/antenna/live/workspace/discoveries/{}",record["id"].as_str().unwrap());
        let (status,body)=yaml_api_response(&path,&record);
        assert_eq!(status,200);
        assert_eq!(serde_yaml_ng::from_slice::<Value>(&body).unwrap(),record);
        println!("1024-design retained-data capacity fixture: YAML={} bytes, compact JSON={} bytes; full history round-trips",body.len(),serde_json::to_vec(&record).unwrap().len());
    }
    #[test]
    fn no_silent_output_or_source_override() {
        let mut r = json!({"scene":{},"settings":{},"solver":"harp_v1","candidate":{}});
        assert!(request_keys(&r, true));
        r["outputs"] = json!(["S11"]);
        assert!(!request_keys(&r, true));
        r.as_object_mut().unwrap().remove("outputs");
        r.as_object_mut().unwrap().remove("settings");
        assert!(!request_keys(&r, true));
    }
    #[test]
    fn circuit_browser_origin_requires_local_or_the_exact_configured_origin() {
        let local = "http://127.0.0.1:8171";
        let hosted = "https://metahz.ai";
        assert!(circuit_browser_origin_allowed(local, local, None));
        assert!(circuit_browser_origin_allowed(hosted, local, Some(hosted)));
        for untrusted in ["https://metahz.ai.attacker.invalid", "https://other.invalid", "null", "https://metahz.ai/"] {
            assert!(!circuit_browser_origin_allowed(untrusted, local, Some(hosted)));
            assert!(!circuit_browser_origin_allowed(untrusted, local, None));
        }
        assert!(!circuit_browser_origin_allowed(hosted, local, None));
        assert!(!circuit_browser_origin_allowed(hosted, local, Some("https://metaclaw-ds8.pages.dev")));
    }
    #[test]
    fn exact_control_token() {
        assert!(token_equal("abc", "abc"));
        assert!(!token_equal("abc", "abcd"));
        assert!(!token_equal("abc", "abd"));
    }
}

#[cfg(test)]
mod assistant_entry_tests {
    use super::*;
    use crate::assistant_core::{self, Surface};

    const BOARD: &str = "0123456789abcdef01234567";
    fn surface(path: &str) -> (Surface, String, bool) {
        match assistant_entry(path) {
            Some(AssistantEntry::Surface { surface, path, alias }) => (surface, path, alias),
            other => panic!("{path} is not a surface request: {other:?}"),
        }
    }

    #[test]
    fn the_unified_entry_routes_design_requests_to_the_design_edit_surface() {
        let prefix = antenna_assistant::RFIC_STUDIO_PREFIX;
        assert_eq!(surface("/api/assistant/v1/design"), (Surface::Design, prefix.to_owned(), false));
        assert_eq!(
            surface("/api/assistant/v1/design/requests"),
            (Surface::Design, format!("{prefix}/requests"), false)
        );
        assert_eq!(
            surface("/api/assistant/v1/design/requests/abc/cancel"),
            (Surface::Design, format!("{prefix}/requests/abc/cancel"), false)
        );
        // Every design route of the entry is one the design assistant owns.
        assert!(antenna_assistant::owns(&surface("/api/assistant/v1/design/requests/abc").1));
    }

    #[test]
    fn the_unified_entry_routes_board_requests_to_the_board_assistant_surface() {
        assert_eq!(
            surface("/api/assistant/v1/board/capabilities"),
            (Surface::Board, crate::board_service::assistant::CAPABILITIES_PATH.to_owned(), false)
        );
        let submit = format!("/api/board/boards/{BOARD}/assistant");
        assert_eq!(
            surface(&format!("/api/assistant/v1/board/boards/{BOARD}")),
            (Surface::Board, submit.clone(), false)
        );
        for tail in ["jobs", "jobs/j1", "jobs/j1/cancel"] {
            let (kind, path, alias) = surface(&format!("/api/assistant/v1/board/boards/{BOARD}/{tail}"));
            assert_eq!((kind, alias), (Surface::Board, false));
            assert_eq!(path, format!("{submit}/{tail}"));
            assert!(crate::board_service::Service::owns_assistant(&path));
        }
        // The query string travels with the request.
        assert_eq!(
            surface(&format!("/api/assistant/v1/board/boards/{BOARD}/jobs/j1?wait=2")).1,
            format!("{submit}/jobs/j1?wait=2")
        );
    }

    #[test]
    fn the_earlier_routes_are_aliases_of_the_same_surfaces() {
        let board = format!("/api/board/boards/{BOARD}/assistant");
        assert_eq!(surface(&board), (Surface::Board, board.clone(), true));
        let capabilities = crate::board_service::assistant::CAPABILITIES_PATH;
        assert_eq!(surface(capabilities), (Surface::Board, capabilities.to_owned(), true));
        let design = format!("{}/requests", antenna_assistant::RFIC_STUDIO_PREFIX);
        assert_eq!(surface(&design), (Surface::Design, design.clone(), true));
        // The alias and the unified spelling name the same surface route.
        assert_eq!(surface("/api/assistant/v1/design/requests").1, design);
        assert_eq!(surface(&format!("/api/assistant/v1/board/boards/{BOARD}")).1, board);
    }

    #[test]
    fn nothing_but_assistant_routes_is_reachable_through_the_entry() {
        assert_eq!(assistant_entry("/api/assistant/v1/capabilities"), Some(AssistantEntry::Service));
        for unknown in [
            "/api/assistant/v1",
            "/api/assistant/v1/",
            "/api/assistant/v1/design/",
            "/api/assistant/v1/board",
            "/api/assistant/v1/board/boards",
            "/api/assistant/v1/board/boards//jobs",
            "/api/assistant/v1/board/layer",
            "/api/assistant/v1/geometry/capabilities",
            "/api/assistant/v1/capabilities/extra",
        ] {
            assert_eq!(assistant_entry(unknown), Some(AssistantEntry::Unknown), "{unknown}");
        }
        for other in [
            "/api/assistant/v10/design",
            "/api/assistant",
            "/api/hello",
            "/api/board/capabilities",
            "/api/board/boards",
            "/api/board/boards/0123456789abcdef01234567/edit-accept",
            "/api/circuit/capabilities",
        ] {
            assert_eq!(assistant_entry(other), None, "{other}");
        }
        // The worker's accept route has no spelling under the entry: a board tail always ends in the assistant routes.
        let (_, path, _) = surface(&format!("/api/assistant/v1/board/boards/{BOARD}/edit-accept"));
        assert_eq!(path, format!("/api/board/boards/{BOARD}/assistant/edit-accept"));
    }

    #[test]
    fn the_service_states_one_contract_with_zero_accepted_edits_for_both_surfaces() {
        let view = assistant_service_capabilities();
        assert_eq!(view["schema"], ASSISTANT_SERVICE_SCHEMA);
        assert_eq!(view["prefix"], ASSISTANT_PREFIX);
        assert_eq!(view[assistant_core::ACCEPTED_KEY], 0);
        assert_eq!(view["assistant_accepts_edits"], false);
        for surface in [Surface::Board, Surface::Design] {
            let listed = &view["surfaces"][surface.name()];
            assert_eq!(listed[assistant_core::CONTRACT_KEY], assistant_core::contract(surface));
            assert_eq!(listed[assistant_core::CONTRACT_KEY][assistant_core::ACCEPTED_KEY], 0);
            let route = listed["route"].as_str().unwrap();
            assert_eq!(route, format!("{ASSISTANT_PREFIX}/{}", surface.name()));
            assert!(assistant_core::verify(surface, listed).is_ok());
        }
        assert!(assistant_core::verify(Surface::Design, &view).is_ok());
    }

    #[test]
    fn a_design_reply_that_claims_an_accepted_edit_never_leaves_the_host() {
        let mut stated = json!({"request_id":"a","status":"succeeded","edit":{"operations":[]}});
        assistant_core::stamp(&mut stated, Surface::Design);
        assert_eq!(admit_design_assistant_reply(stated.clone()).unwrap(), stated);
        for claim in [
            json!({"edits_accepted_by_assistant":1}),
            json!({"edits_accepted_by_assistant":"0"}),
            json!({"edit":{"operations":[],"applied":true}}),
            json!({"proposal":{"accepted_by_assistant":true}}),
        ] {
            let error = admit_design_assistant_reply(claim).unwrap_err().to_string();
            assert!(error.contains("never accepts or applies an edit"), "{error}");
        }
    }

    #[test]
    fn a_board_reply_that_claims_an_accepted_edit_becomes_a_refusal() {
        let reply = |status: u16, body: Vec<u8>| crate::filter_designer_service::Reply {
            status,
            content_type: "application/json; charset=utf-8".into(),
            headers: BTreeMap::new(),
            body,
        };
        let mut job = json!({"schema":"metaclaw.board-assistant-job/1","id":"j1","state":"completed"});
        assistant_core::stamp(&mut job, Surface::Board);
        let stated = serde_json::to_vec(&job).unwrap();
        let admitted = admit_board_assistant_reply(reply(200, stated.clone()));
        assert_eq!((admitted.status, admitted.body), (200, stated));

        let claimed = serde_json::to_vec(&json!({"id":"j1","edits_accepted_by_assistant":2})).unwrap();
        let refused = admit_board_assistant_reply(reply(200, claimed.clone()));
        assert_eq!(refused.status, 502);
        let said: Value = serde_json::from_slice(&refused.body).unwrap();
        assert_eq!(said["kind"], "AssistantContract");
        assert!(said["error"].as_str().unwrap().contains("accepted edits"));

        // A refusal of the service and a body that is not JSON carry no claim: they pass as they are.
        assert_eq!(admit_board_assistant_reply(reply(409, claimed)).status, 409);
        let text = admit_board_assistant_reply(reply(200, b"not json".to_vec()));
        assert_eq!((text.status, text.body), (200, b"not json".to_vec()));
    }
}
