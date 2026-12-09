//! Original analytical array jobs under the enclosing RFIC namespace lease.
//! A complete revision and request are committed before the CPU controller starts.
use crate::amplifier_service::storage as files;
use metaclaw_rfdesign::{
    products,
    records::{closed, number, s},
};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread::JoinHandle,
    time::{Duration, Instant},
};
type Result<T> = std::result::Result<T, String>;
const MAX: usize = 16 << 20;
const TOTAL: u64 = 256 << 20;
const SCHEMA: &str = "metaclaw.rfic-analytical-job/1";
fn id(v: &str) -> bool {
    v.len() == 12
        && v.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}
fn key(v: &str) -> bool {
    !v.is_empty()
        && v.len() <= 128
        && v.as_bytes()[0].is_ascii_alphanumeric()
        && v.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_.:-".contains(&b))
}
fn active(v: &Value) -> bool {
    ["queued", "running", "cancelling"].contains(&s(&v["state"]))
}
fn put(path: &Path, v: &Value, replace: bool) -> Result<()> {
    let bytes = serde_json::to_vec(v).map_err(|e| e.to_string())?;
    if bytes.len() > MAX {
        return Err("Analytical array document exceeds 16 MiB".into());
    }
    files::save(path, &bytes, replace)
}
pub(super) fn original_request(v: &Value) -> Result<Value> {
    closed(
        v,
        "request",
        &[
            "revision_id",
            "phase_bits",
            "word",
            "mode",
            "operating_model",
            "request",
            "locked_bits",
            "idempotency_key",
        ],
        &[],
    )
    .map_err(|e| e.to_string())?;
    if v["operating_model"] != "analytical_array_factor" {
        return Err("Requested physical operating model is unavailable; no analytical substitution was made".into());
    }
    if !["evaluate_word", "find_word"].contains(&s(&v["mode"]))
        || v["locked_bits"] != json!({})
        || !key(s(&v["idempotency_key"]))
    {
        return Err("Unsupported analytical mode, locked bits or request identity".into());
    }
    let bits = v["phase_bits"]
        .as_array()
        .filter(|b| b.len() == 16)
        .ok_or("Exactly sixteen integer phase bits required")?;
    let mut word = 0u64;
    for (i, b) in bits.iter().enumerate() {
        let n = b
            .as_u64()
            .filter(|n| *n <= 1)
            .ok_or("Phase bits must be integers zero or one")?;
        word |= n << i;
    }
    if v["word"].as_u64() != Some(word) {
        return Err("Logical word and phase bits disagree".into());
    }
    if !s(&v["revision_id"]).starts_with("rev_") || s(&v["revision_id"]).len() > 32 {
        return Err("A bounded canonical revision identity is required".into());
    }
    let r = &v["request"];
    closed(
        r,
        "request.request",
        &["theta_rad", "phi_rad", "frequency_hz"],
        &[],
    )
    .map_err(|e| e.to_string())?;
    let theta = number(&r["theta_rad"], "theta_rad").map_err(|e| e.to_string())?;
    number(&r["phi_rad"], "phi_rad").map_err(|e| e.to_string())?;
    let frequency = number(&r["frequency_hz"], "frequency_hz").map_err(|e| e.to_string())?;
    // The public legacy caller accepts theta through pi. The pure scientific
    // contract separately refuses the unsupported back hemisphere before work.
    if !(0.0..=std::f64::consts::PI).contains(&theta) || frequency <= 0.0 {
        return Err("Analytical direction or frequency is outside its domain".into());
    }
    let mut beam = json!({"frequency_hz":r["frequency_hz"],"target":{"theta_rad":r["theta_rad"],"phi_rad":r["phi_rad"]},"grid":{"theta_count":91,"phi_count":72}});
    if v["mode"] == "evaluate_word" {
        beam["phase_bits"] = v["phase_bits"].clone()
    }
    Ok(beam)
}
fn public(v: &Value) -> Value {
    let state = &v["state"];
    let run = &v["run_id"];
    json!({"job_id":run,"run_id":run,"state":state,"status":state,"operation":"beam","job_kind":"beam","result_ids":if state=="succeeded"{vec![format!("result_{}",s(run))]}else{vec![]},"design_id":v["design_id"],"design_revision_id":v["design_revision_id"],"component_id":null,"created_at":v["created_at"],"updated_at":v["updated_at"],"error":v["error"],"execution":v["execution"]})
}
struct Completed {
    result: Result<Value>,
    elapsed: f64,
    cancelled: bool,
}
struct Running {
    id: String,
    cancel: Arc<AtomicBool>,
    began: Instant,
    thread: JoinHandle<Completed>,
}
pub(super) struct Jobs {
    root: PathBuf,
    namespace: String,
    rows: BTreeMap<String, Value>,
    running: Option<Running>,
    unknown: bool,
    closing: bool,
}
impl Jobs {
    /// Caller must already hold the enclosing RFIC source namespace lease.
    pub fn open(root: PathBuf, namespace: String) -> Result<Self> {
        files::directory(&root)?;
        let mut me = Self {
            root,
            namespace,
            rows: BTreeMap::new(),
            running: None,
            unknown: false,
            closing: false,
        };
        for entry in fs::read_dir(&me.root).map_err(|e| e.to_string())? {
            let p = entry.map_err(|e| e.to_string())?.path();
            files::safe(&p)?;
            if p.file_name().and_then(|x| x.to_str()) == Some("close-timeout.json") {
                me.unknown = true;
                continue;
            }
            let name = p
                .file_name()
                .and_then(|x| x.to_str())
                .ok_or("Non-text analytical job identity")?;
            if !id(name) || !p.is_dir() || me.rows.len() >= 4096 {
                return Err("Unexpected analytical job inventory; retained for inspection".into());
            }
            for item in fs::read_dir(&p).map_err(|e| e.to_string())? {
                let q = item.map_err(|e| e.to_string())?.path();
                files::safe(&q)?;
                if !q.is_file()
                    || !matches!(
                        q.file_name().and_then(|x| x.to_str()),
                        Some("input.json" | "job.json" | "result.json" | "close.json")
                    )
                {
                    return Err(
                        "Unexpected analytical job artifact; retained for inspection".into(),
                    );
                }
            }
            let mut job = files::json(&p.join("job.json"), MAX as u64)?;
            let input = files::json(&p.join("input.json"), MAX as u64)?;
            me.bind(name, &job, &input)?;
            if active(&job) {
                // A persisted dispatch cannot be silently restarted after the
                // old host disappears. Preserve its request and unknown state.
                job["state"] = json!("blocked");
                job["error"] = json!(
                    "Previous analytical controller completion is unknown; no automatic retry"
                );
                job["execution"]["worker_completion_status"] = json!("unknown");
                job["updated_at"] = json!(files::now()?);
                put(&p.join("job.json"), &job, true)?;
                me.unknown = true;
            }
            if job["execution"]["worker_completion_status"] == "unknown" {
                me.unknown = true
            }
            me.rows.insert(name.into(), job);
        }
        if tree_bytes(&me.root)? > TOTAL {
            return Err("Analytical array storage exceeds 256 MiB".into());
        }
        Ok(me)
    }
    fn bind(&self, id: &str, job: &Value, input: &Value) -> Result<()> {
        let beam = original_request(&input["submission"])?;
        if input["schema"] != "metaclaw.rfic-analytical-input/1" || input["beam"] != beam {
            return Err("Saved analytical input differs from the original public request".into());
        }
        let p = &input["project"];
        if job["schema"] != SCHEMA
            || job["run_id"] != id
            || job["namespace_id"] != self.namespace
            || input["namespace_id"] != self.namespace
            || input["run_id"] != id
            || job["design_id"] != p["design_id"]
            || job["design_revision_id"] != p["revision"]["design_revision_id"]
            || input["submission"]["revision_id"] != job["design_revision_id"]
            || input["idempotency_key"] != input["submission"]["idempotency_key"]
            || job["idempotency_key"] != input["idempotency_key"]
        {
            return Err("Analytical job namespace, request or frozen revision differs".into());
        }
        if metaclaw_rfdesign::records::has_errors(&metaclaw_rfdesign::project::validate_project(p))
        {
            return Err("Captured analytical project is invalid".into());
        }
        if ![
            "queued",
            "running",
            "cancelling",
            "cancelled",
            "succeeded",
            "failed",
            "blocked",
        ]
        .contains(&s(&job["state"]))
        {
            return Err("Invalid analytical job state".into());
        }
        Ok(())
    }
    pub fn busy(&self) -> bool {
        self.running.is_some() || self.unknown
    }
    pub fn duplicate(&self, design: &str, request: &Value) -> Result<Option<Value>> {
        let key = s(&request["idempotency_key"]);
        for (run, job) in &self.rows {
            if job["idempotency_key"] == key {
                let input = self.input(run)?;
                if input["submission"] != *request || job["design_id"] != design {
                    return Err("Idempotency key reused for a different analytical request".into());
                }
                return Ok(Some(public(job)));
            }
        }
        Ok(None)
    }
    pub fn submit(&mut self, project: Value, request: Value) -> Result<Value> {
        let beam = original_request(&request)?;
        if let Some(prior) = self.duplicate(s(&project["design_id"]), &request)? {
            return Ok(prior);
        }
        if self.closing || self.busy() {
            return Err("An array analytical owner is active or has unknown completion".into());
        }
        if self.rows.len() >= 4096 || tree_bytes(&self.root)? > TOTAL - (2 * MAX) as u64 {
            return Err("Analytical job allowance exhausted; saved results remain readable".into());
        }
        if project["revision"]["design_revision_id"] != request["revision_id"] {
            return Err("Requested analytical revision differs from captured project".into());
        }
        let run = files::id()?[..12].to_owned();
        let dir = self.root.join(&run);
        fs::create_dir(&dir).map_err(|e| e.to_string())?;
        files::safe(&dir)?;
        let at = files::now()?;
        let input = json!({"schema":"metaclaw.rfic-analytical-input/1","namespace_id":self.namespace,"run_id":run,"idempotency_key":request["idempotency_key"],"submission":request,"project":project,"beam":beam});
        let mut job = json!({"schema":SCHEMA,"namespace_id":self.namespace,"run_id":run,"idempotency_key":request["idempotency_key"],"design_id":project["design_id"],"design_revision_id":project["revision"]["design_revision_id"],"state":"queued","created_at":at,"updated_at":at,"error":null,"execution":{"kind":"owned_cpu_controller","worker_completion_status":"pending","thread_joined":false,"native_called":false}});
        put(&dir.join("input.json"), &input, false)?;
        put(&dir.join("job.json"), &job, false)?;
        self.rows.insert(run.clone(), job.clone());
        let cancel = Arc::new(AtomicBool::new(false));
        let signal = cancel.clone();
        let mode = s(&request["mode"]).to_owned();
        let thread = std::thread::Builder::new()
            .name("rfic-analytical-beam".into())
            .spawn(move || {
                let began = Instant::now();
                let stop = || signal.load(Ordering::SeqCst);
                let result = if mode == "find_word" {
                    metaclaw_rfdesign::beam::search_binary_word_analytical_with_cancel(
                        &project, &beam, &stop,
                    )
                } else {
                    metaclaw_rfdesign::beam::evaluate_beam_analytical_with_cancel(
                        &project, &beam, &stop,
                    )
                }
                .map_err(|e| e.to_string());
                Completed {
                    result,
                    elapsed: began.elapsed().as_secs_f64(),
                    cancelled: stop(),
                }
            })
            .map_err(|e| e.to_string());
        match thread {
            Ok(thread) => {
                self.running = Some(Running {
                    id: run.clone(),
                    cancel,
                    began: Instant::now(),
                    thread,
                });
                job["state"] = json!("running");
                job["execution"]["worker_completion_status"] = json!("running");
            }
            Err(e) => {
                job["state"] = json!("failed");
                job["error"] = json!(format!("Analytical controller did not start: {e}"));
                job["execution"]["worker_completion_status"] = json!("stopped");
                job["execution"]["thread_joined"] = json!(true);
                put(
                    &dir.join("close.json"),
                    &json!({"cleanup_verified":true,"thread_joined":true,"native_called":false}),
                    false,
                )?;
            }
        }
        // If this write fails, the owned thread and its lease stay retained.
        if let Err(e) = put(&dir.join("job.json"), &job, true) {
            self.unknown = true;
            return Err(e);
        }
        self.rows.insert(run, job.clone());
        Ok(public(&job))
    }
    pub fn poll(&mut self) -> Result<()> {
        if let Some(a) = &self.running
            && a.began.elapsed() > Duration::from_secs(30)
        {
            a.cancel.store(true, Ordering::SeqCst);
        }
        if !self
            .running
            .as_ref()
            .is_some_and(|a| a.thread.is_finished())
        {
            return Ok(());
        }
        let a = self.running.take().unwrap();
        let dir = self.root.join(&a.id);
        // Join before any fallible persistence operation. Failure cannot detach
        // an active controller or discard its saved owner.
        let completion = a.thread.join();
        let mut job = self.rows[&a.id].clone();
        let mut errors = Vec::new();
        match files::now() {
            Ok(at) => job["updated_at"] = json!(at),
            Err(e) => errors.push(e),
        }
        job["execution"]["thread_joined"] = json!(true);
        match completion {
            Err(_) => {
                self.unknown = true;
                job["state"] = json!("blocked");
                job["error"] = json!("Analytical controller panicked; completion remains unknown");
                job["execution"]["worker_completion_status"] = json!("unknown");
            }
            Ok(done) => {
                job["execution"]["worker_completion_status"] = json!("stopped");
                job["execution"]["elapsed_seconds"] = json!(done.elapsed);
                if done.cancelled || a.cancel.load(Ordering::SeqCst) {
                    job["state"] = json!("cancelled");
                    job["error"] = json!("Analytical job cancelled; no result published");
                } else {
                    let admitted = done.result.and_then(|value| {
                        let input = self.input(&a.id)?;
                        self.validate_result(&value, &input)?;
                        put(&dir.join("result.json"), &value, false)?;
                        Ok(())
                    });
                    match admitted {
                        Ok(()) => job["state"] = json!("succeeded"),
                        Err(e) => {
                            job["state"] = json!("failed");
                            job["error"] = json!(e);
                        }
                    }
                }
            }
        }
        let close = json!({"cleanup_verified":!self.unknown,"thread_joined":true,"native_called":false,"elapsed_seconds":job["execution"]["elapsed_seconds"]});
        if let Err(e) = put(&dir.join("close.json"), &close, false) {
            errors.push(e)
        }
        if !errors.is_empty() {
            self.unknown = true;
            job["state"] = json!("blocked");
            job["error"] = json!(format!(
                "Controller joined, but durable completion was not acknowledged: {}",
                errors.join("; ")
            ));
        }
        if let Err(e) = put(&dir.join("job.json"), &job, true) {
            self.unknown = true;
            errors.push(e)
        }
        self.rows.insert(a.id, job);
        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors.join("; "))
        }
    }
    fn validate_result(&self, value: &Value, input: &Value) -> Result<()> {
        let search = input["submission"]["mode"] == "find_word";
        let beam = if search { &value["evaluation"] } else { value };
        let project = &input["project"];
        let request = &input["submission"];
        let expected = products::provenance_for(project, &["analytical_beam_preview"])
            .map_err(|e| e.to_string())?;
        if value["schema"]
            != if search {
                "metahz.rfdesign-analytical-word-search/v1"
            } else {
                "metahz.rfdesign-analytical-beam/v1"
            }
            || beam["schema"] != "metahz.rfdesign-analytical-beam/v1"
            || value["evidence_domain"] != "analytical"
            || value["physical_rf_evidence"] != false
            || beam["provenance"] != expected
            || beam["frequency_hz"].as_f64() != request["request"]["frequency_hz"].as_f64()
            || beam["domain"]["theta_count"] != 91
            || beam["domain"]["phi_count"] != 72
            || beam["physical_rf_evidence"] != false
        {
            return Err(
                "Analytical result differs from its exact request, revision or evidence domain"
                    .into(),
            );
        }
        let theta = request["request"]["theta_rad"].as_f64();
        let phi = request["request"]["phi_rad"]
            .as_f64()
            .unwrap()
            .rem_euclid(std::f64::consts::TAU);
        if beam["requested"]["theta_rad"].as_f64() != theta
            || beam["requested"]["phi_rad"].as_f64() != Some(phi)
        {
            return Err("Analytical result direction differs from its saved request".into());
        }
        let bits = beam["phase_bits"]
            .as_array()
            .filter(|x| x.len() == 16)
            .ok_or("Analytical result lacks sixteen bits")?;
        let mut word = 0u64;
        for (i, b) in bits.iter().enumerate() {
            word |= b.as_u64().filter(|n| *n <= 1).ok_or("Invalid result bit")? << i;
        }
        if beam["register_word"].as_u64() != Some(word)
            || (!search && beam["phase_bits"] != request["phase_bits"])
            || (search
                && (value["selected"]["phase_bits"] != beam["phase_bits"]
                    || value["selected"]["register_word"].as_u64() != Some(word)
                    || value["apply_with"] != json!({"op":"set_phase_word","word":word})
                    || value["applies_to_project"] != false))
        {
            return Err("Analytical selected word differs from its record".into());
        }
        if serde_json::to_vec(value).map_err(|e| e.to_string())?.len() > MAX {
            return Err("Analytical result exceeds bound".into());
        }
        Ok(())
    }
    pub fn input(&self, run: &str) -> Result<Value> {
        if !id(run) || !self.rows.contains_key(run) {
            return Err("Unknown owned analytical job".into());
        }
        let input = files::json(&self.root.join(run).join("input.json"), MAX as u64)?;
        self.bind(run, &self.rows[run], &input)?;
        Ok(input)
    }
    pub fn request(&self, key_text: &str) -> Result<Value> {
        if !key(key_text) {
            return Err("Invalid analytical request identity".into());
        }
        for (run, job) in &self.rows {
            if job["idempotency_key"] == key_text {
                return Ok(json!({"job":public(job),"input":self.input(run)?}));
            }
        }
        Err("No saved analytical request with this identity".into())
    }
    pub fn status(&self, run: &str) -> Result<Value> {
        self.rows
            .get(run)
            .map(public)
            .ok_or("Unknown owned analytical job".into())
    }
    pub fn history(&self) -> Value {
        let mut rows = self.rows.values().collect::<Vec<_>>();
        rows.sort_by(|a, b| b["created_at"].as_str().cmp(&a["created_at"].as_str()));
        json!({"jobs":rows.into_iter().take(500).map(public).collect::<Vec<_>>()})
    }
    pub fn result(&self, run: &str) -> Result<Value> {
        let input = self.input(run)?;
        let job = &self.rows[run];
        if job["state"] != "succeeded" {
            return Err("Analytical job has no complete admitted result".into());
        }
        let dir = self.root.join(run);
        let close = files::json(&dir.join("close.json"), 64 << 10)?;
        if close["cleanup_verified"] != true || close["thread_joined"] != true {
            return Err("Analytical result owner did not close".into());
        }
        let mut result = files::json(&dir.join("result.json"), MAX as u64)?;
        self.validate_result(&result, &input)?;
        result["result_id"] = json!(format!("result_{run}"));
        result["job_id"] = json!(run);
        result["created_at"] = job["created_at"].clone();
        Ok(result)
    }
    pub fn cancel(&mut self, run: &str) -> Result<Value> {
        if let Some(a) = &self.running
            && a.id == run
        {
            a.cancel.store(true, Ordering::SeqCst);
            let job = self.rows.get_mut(run).unwrap();
            job["state"] = json!("cancelling");
            job["updated_at"] = json!(files::now()?);
            put(&self.root.join(run).join("job.json"), job, true)?;
        }
        self.status(run)
    }
    pub fn begin_close(&mut self) -> Value {
        self.closing = true;
        if let Some(a) = &self.running {
            a.cancel.store(true, Ordering::SeqCst);
        }
        self.receipt()
    }
    pub fn receipt(&self) -> Value {
        json!({"schema":"metaclaw.rfic-analytical-close/1","cleanup_verified":self.running.is_none()&&!self.unknown,"controller_active":self.running.is_some(),"completion_unknown":self.unknown,"native_jobs_started":0})
    }
    pub fn close_bounded(&mut self, timeout: Duration) -> Result<Value> {
        if timeout > Duration::from_secs(30) {
            return Err("Analytical close bound exceeds thirty seconds".into());
        }
        self.begin_close();
        let began = Instant::now();
        while self.running.is_some() {
            self.poll()?;
            if self.running.is_none() {
                break;
            }
            if began.elapsed() >= timeout {
                self.unknown = true;
                let receipt = self.receipt();
                let p = self.root.join("close-timeout.json");
                put(&p, &receipt, p.exists())?;
                return Err(
                    "Analytical controller close timed out; namespace owner retained".into(),
                );
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        Ok(self.receipt())
    }
}
impl Drop for Jobs {
    fn drop(&mut self) {
        if let Some(a) = self.running.take() {
            a.cancel.store(true, Ordering::SeqCst);
            let _ = a.thread.join();
        }
    }
}

// The shared amplifier monitor intentionally limits one process to 256 files.
// Array history has its own bounded 4096-job inventory and never recurses.
fn tree_bytes(root: &Path) -> Result<u64> {
    let mut total = 0u64;
    let mut count = 0usize;
    for e in fs::read_dir(root).map_err(|e| e.to_string())? {
        let p = e.map_err(|e| e.to_string())?.path();
        files::safe(&p)?;
        if p.is_dir() {
            count += 1;
            if count > 4096 {
                return Err("Analytical job count exceeds bound".into());
            }
            let mut artifacts = 0;
            for child in fs::read_dir(p).map_err(|e| e.to_string())? {
                let p = child.map_err(|e| e.to_string())?.path();
                files::safe(&p)?;
                let m = fs::metadata(p).map_err(|e| e.to_string())?;
                artifacts += 1;
                if artifacts > 10 || !m.is_file() || m.len() > MAX as u64 {
                    return Err("Analytical artifact inventory exceeds bound".into());
                }
                total = total
                    .checked_add(m.len())
                    .ok_or("Analytical storage overflow")?;
            }
        } else {
            let m = fs::metadata(p).map_err(|e| e.to_string())?;
            if !m.is_file() || m.len() > MAX as u64 {
                return Err("Invalid analytical root artifact".into());
            }
            total = total
                .checked_add(m.len())
                .ok_or("Analytical storage overflow")?;
        }
    }
    Ok(total)
}
