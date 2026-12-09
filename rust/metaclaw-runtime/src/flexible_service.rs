//! Original Flexible CPU jobs. Numerical qualification is separate from process completion.
mod frame;
#[cfg(all(windows, feature = "flexible-printed"))]
mod printed;
mod resources;
mod store;
mod sweep;
#[cfg(test)]
mod tests;
pub mod worker;
use metaclaw_studio::flexible::{self as contract, Model};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    fs::{File, OpenOptions},
    path::{Path, PathBuf},
    time::{Duration, Instant},
};
pub type Result<T> = std::result::Result<T, String>;
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub root: PathBuf,
    pub worker_executable: PathBuf,
    pub source_binding: Value,
    #[serde(default)]
    pub browser_origin: Option<String>,
    #[serde(default = "memory")]
    pub memory_limit_bytes: u64,
    /// Explicit original printed policy; absence keeps that model unavailable.
    #[serde(default)]
    pub printed_memory_limit_bytes: Option<u64>,
    #[serde(default = "seconds")]
    pub max_seconds: u64,
}
fn memory() -> u64 {
    512 << 20
}
fn seconds() -> u64 {
    600
}
fn hex(s: &str, n: usize) -> bool {
    s.len() == n
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}
fn id(n: usize) -> Result<String> {
    let mut b = vec![0; n / 2];
    getrandom::fill(&mut b).map_err(|e| e.to_string())?;
    Ok(b.iter().map(|b| format!("{b:02x}")).collect())
}
fn now() -> Result<String> {
    crate::amplifier_service::storage::now()
}
fn order(operation: &str) -> Vec<usize> {
    if operation == "flat" {
        vec![15]
    } else {
        (15..31).chain((0..15).rev()).collect()
    }
}
fn request(body: &Value) -> Result<(String, Value)> {
    let o = body
        .as_object()
        .ok_or("Flexible request must be an object")?;
    if o.len() != 3
        || !["client_request_id", "project", "operation"]
            .iter()
            .all(|k| o.contains_key(*k))
    {
        return Err(
            "Flexible request requires only client_request_id, project and operation".into(),
        );
    }
    let key = body["client_request_id"]
        .as_str()
        .filter(|s| hex(s, 32))
        .ok_or("client_request_id must be 32 lowercase hexadecimal characters")?;
    let model = contract::validate_project(&body["project"])?;
    if model == Model::Printed && !cfg!(all(windows, feature = "flexible-printed")) {
        return Err("Original printed surface solver postprocessing is not yet admitted; no replacement solver is selected".into());
    }
    if !["flat", "bends"].contains(&body["operation"].as_str().unwrap_or("")) {
        return Err("Flexible operation must be flat or bends".into());
    }
    Ok((
        key.into(),
        json!({"project":body["project"],"operation":body["operation"]}),
    ))
}
fn resume_input(old: &Value, body: &Value) -> Result<(String, Value)> {
    let (key, requested) = request(body)?;
    if !["success", "error", "cancelled"].contains(&old["status"].as_str().unwrap_or(""))
        || old["completion_unknown"] == true
    {
        return Err("Only a closed prior run can be resumed".into());
    }
    if !metaclaw_studio::model::same_data(&requested["project"], &old["project"]) {
        return Err("A changed physical project requires a new run".into());
    }
    Ok((key, requested))
}
#[cfg(windows)]
struct Active {
    run: String,
    process: crate::lens_process::LensProcess,
    started: Instant,
    cancel: Option<Instant>,
    failure: Option<String>,
    drain_started: Option<Instant>,
    last_progress: Option<Value>,
}
pub struct Service {
    config: Config,
    lease: File,
    namespace: String,
    #[cfg(windows)]
    active: Option<Active>,
    blocked: Option<String>,
    closed: bool,
    close_receipt: Option<Value>,
}
impl Service {
    pub fn open(mut config: Config) -> Result<Self> {
        if !config.root.is_absolute()
            || !config.worker_executable.is_absolute()
            || !(64 << 20..=2048 << 20).contains(&config.memory_limit_bytes)
            || config
                .printed_memory_limit_bytes
                .is_some_and(|n| n != resources::PRINTED_BYTES)
            || !(1..=3600).contains(&config.max_seconds)
            || config
                .source_binding
                .as_object()
                .is_none_or(|v| v.is_empty())
        {
            return Err("Flexible configuration needs an absolute executable/root, nonempty source binding, 64–2048 MiB and 1–3600 seconds".into());
        }
        store::safe(&config.worker_executable)?;
        if !config.worker_executable.is_file() {
            return Err("Flexible worker executable is missing".into());
        }
        store::directory(&config.root)?;
        config.root = config.root.canonicalize().map_err(|e| e.to_string())?;
        config.worker_executable = config
            .worker_executable
            .canonicalize()
            .map_err(|e| e.to_string())?;
        let lock = config.root.join("owner.lock");
        if lock.exists() {
            store::safe(&lock)?;
        }
        let lease = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(lock)
            .map_err(|e| e.to_string())?;
        lease
            .try_lock()
            .map_err(|_| "Another Flexible dispatcher owns this root")?;
        store::directory(&config.root.join("jobs"))?;
        store::directory(&config.root.join("requests"))?;
        for entry in std::fs::read_dir(&config.root).map_err(|e| e.to_string())? {
            let entry = entry.map_err(|e| e.to_string())?;
            store::safe(&entry.path())?;
            if ![
                "owner.lock",
                "namespace.json",
                "browser-owner.json",
                "jobs",
                "requests",
            ]
            .contains(&entry.file_name().to_str().unwrap_or(""))
            {
                return Err(
                    "Unexpected Flexible root entry; retained evidence needs explicit recovery"
                        .into(),
                );
            }
        }
        let mut blocked = None;
        for run in store::ids(&config.root.join("jobs"), 12)? {
            let path = config.root.join("jobs").join(&run);
            let mut j = store::job(&path.join("job.json"))?;
            validate_job(&j, &run)?;
            if ["queued", "running"].contains(&j["status"].as_str().unwrap_or("")) {
                // No PID-only adoption or assumption that an interrupted child has closed.
                j["status"] = json!("error");
                j["error"] = json!(
                    "Interrupted dispatcher; owned process completion requires explicit retained cleanup evidence"
                );
                j["phase"] = json!(if j["operation"] == "sweep" {
                    "error"
                } else {
                    "interrupted"
                });
                j["worker_active"] = json!(false);
                j["completion_unknown"] = json!(true);
                j["updated_at"] = json!(now()?);
                store::save(&path.join("job.json"), &j, true)?;
            }
            if j["completion_unknown"] == true {
                blocked = Some(format!("Unresolved interrupted ownership in run {run}"));
            }
        }
        for key in store::ids(&config.root.join("requests"), 32)? {
            let b = store::json(&config.root.join("requests").join(&key), store::SMALL)?;
            if b["client_request_id"] != key || !b["run_id"].as_str().is_some_and(|s| hex(s, 12)) {
                return Err("Malformed Flexible request reservation".into());
            }
        }
        let namespace = crate::source_namespace::open(
            &config.root,
            "metaclaw.flexible-source-namespace/1",
            true,
        )?;
        if let Some(origin) = &config.browser_origin {
            let binding = json!({"schema":"metaclaw.flexible-browser-owner/1","origin":origin,"namespace_id":namespace});
            let path = config.root.join("browser-owner.json");
            if path.exists() {
                if store::json(&path, store::SMALL)? != binding {
                    return Err(
                        "Flexible stored browser owner differs; use its original namespace".into(),
                    );
                }
            } else {
                store::save(&path, &binding, false)?;
            }
        } else if config.root.join("browser-owner.json").exists() {
            return Err("Flexible stored browser owner cannot be removed".into());
        }
        Ok(Self {
            config,
            lease,
            namespace,
            #[cfg(windows)]
            active: None,
            blocked,
            closed: false,
            close_receipt: None,
        })
    }
    pub fn catalog(&self) -> Value {
        let ready = cfg!(windows) && !self.closed && self.blocked.is_none();
        let printed = resources::cap(&self.config, Model::Printed);
        json!({"schema":"metaclaw.flexible-antenna/1","namespace_id":self.namespace,"available":!self.closed,"ready":ready,"reason":self.blocked,"supports_client_request_id":true,"models":{"wire":"flex_wire_mom_v1","printed":"flex_surface_mom_v1"},"qualification":"reported_per_state","model_availability":{"wire":{"project":contract::project(Model::Wire),"ready":ready,"operations":["flat","bends"],"qualified":false},"printed":{"project":contract::project(Model::Printed),"ready":ready && printed.is_ok(),"reason":printed.err(),"operations":["flat","bends"],"qualified":false,"resource_admission":"current free memory and spool checked before dispatch and each state"}},"frequency_sweep":{"ready":ready,"models":{"wire":ready,"printed":false},"schema":"metaclaw.flexible-frequency-sweep/1","min_hz":1e9,"max_hz":4e9,"max_points":41,"default_frequencies_hz":(0..11).map(|i|2e9+i as f64*1e8).collect::<Vec<_>>(),"scope":"PORT_ONLY_BROADBAND_QUALIFICATION_PENDING","reason":null},"source_binding":self.config.source_binding,"limits":{"memory_limit_bytes":self.config.memory_limit_bytes,"printed_memory_limit_bytes":self.config.printed_memory_limit_bytes,"max_seconds":self.config.max_seconds,"cpu_threads":1}})
    }
    pub fn busy(&self) -> bool {
        #[cfg(windows)]
        {
            self.active.is_some() || self.blocked.is_some()
        }
        #[cfg(not(windows))]
        {
            self.blocked.is_some()
        }
    }
    fn path(&self, run: &str) -> Result<PathBuf> {
        if !hex(run, 12) {
            return Err("Invalid Flexible run ID".into());
        }
        let p = self.config.root.join("jobs").join(run);
        store::safe(&p)?;
        if !p.is_dir() {
            return Err("Flexible run is absent".into());
        }
        Ok(p)
    }
    pub fn get(&self, run: &str) -> Result<Value> {
        let v = store::job(&self.path(run)?.join("job.json"))?;
        validate_job(&v, run)?;
        Ok(v)
    }
    pub fn list(&self) -> Result<Value> {
        let mut jobs = Vec::new();
        for run in store::ids(&self.config.root.join("jobs"), 12)? {
            jobs.push(self.get(&run)?);
        }
        jobs.sort_by(|a, b| b["created_at"].as_str().cmp(&a["created_at"].as_str()));
        Ok(json!({"jobs":jobs,"namespace_id":self.namespace}))
    }
    pub fn by_request(&self, key: &str) -> Result<Value> {
        if !hex(key, 32) {
            return Err("Invalid client request ID".into());
        }
        let r = store::json(&self.config.root.join("requests").join(key), store::SMALL)?;
        self.get(r["run_id"].as_str().ok_or("Invalid reservation run")?)
    }
    pub fn frame(&self, run: &str, state: usize) -> Result<Value> {
        let j = self.get(run)?;
        if !j["completed_states"]
            .as_array()
            .is_some_and(|a| a.contains(&json!(state)))
        {
            return Err("Frame is not durably completed in this run".into());
        }
        let f = store::json(
            &self.path(run)?.join(format!("frame-{state:02}.json")),
            store::FRAME,
        )?;
        contract::frame::admit(&f, &j["project"], state, Some(run))?;
        Ok(f)
    }
    pub fn lookup(&self, key: &str) -> Result<Value> {
        if !hex(key, 32) {
            return Err("Invalid client request ID".into());
        }
        if !self.config.root.join("requests").join(key).exists() {
            return Ok(
                json!({"found":false,"client_request_id":key,"namespace_id":self.namespace}),
            );
        }
        let mut job = self.by_request(key)?;
        job["found"] = json!(true);
        Ok(job)
    }
    pub fn submit(&mut self, body: &Value) -> Result<Value> {
        let (key, request) = request(body)?;
        self.dispatch(key, request, None)
    }
    pub fn submit_sweep(&mut self, body: &Value) -> Result<Value> {
        let (key, request) = sweep::request(body)?;
        self.dispatch(key, request, None)
    }
    pub fn list_kind(&self, is_sweep: bool) -> Result<Value> {
        let list = self.list()?;
        let items = list["jobs"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|j| (j["operation"] == "sweep") == is_sweep)
            .map(|j| {
                if !is_sweep {
                    return j.clone();
                }
                let mut v = sweep::physical(j);
                for key in [
                    "run_id",
                    "status",
                    "created_at",
                    "updated_at",
                    "resumed_from_run_id",
                    "worker_active",
                    "client_request_id",
                    "namespace_id",
                ] {
                    v[key] = j[key].clone();
                }
                v["sample_count"] = json!(j["samples"].as_array().map(Vec::len).unwrap_or(0));
                v
            })
            .collect::<Vec<_>>();
        Ok(if is_sweep {
            json!({"sweeps":items,"namespace_id":self.namespace})
        } else {
            json!({"jobs":items,"namespace_id":self.namespace})
        })
    }
    pub fn get_kind(&self, run: &str, is_sweep: bool) -> Result<Value> {
        let j = self.get(run)?;
        if (j["operation"] == "sweep") != is_sweep {
            return Err("Flexible job route differs from its operation".into());
        }
        Ok(j)
    }
    pub fn point(&self, run: &str, index: usize) -> Result<Value> {
        let j = self.get_kind(run, true)?;
        if j["samples"].as_array().is_none_or(|a| index >= a.len()) {
            return Err("Sweep point is not durably completed".into());
        }
        let p = store::json(
            &self.path(run)?.join(format!("point-{index:02}.json")),
            store::SMALL,
        )?;
        sweep::validate_point(&p, &j, index)?;
        if p["sample"] != j["samples"][index]
            || p["numerical_source_run_id"] != j["point_source_run_ids"][index]
        {
            return Err("Sweep point differs from retained sequence".into());
        }
        Ok(p)
    }
    pub fn resume_sweep(&mut self, run: &str, body: &Value) -> Result<Value> {
        let old = self.get_kind(run, true)?;
        let key = body["client_request_id"]
            .as_str()
            .filter(|s| hex(s, 32))
            .ok_or("Sweep resume requires client request ID")?;
        if body.as_object().map(|o| o.len()) != Some(1)
            || !["success", "error", "cancelled"].contains(&old["status"].as_str().unwrap_or(""))
            || old["completion_unknown"] == true
        {
            return Err(
                "Sweep resume requires only a fresh client ID and closed prior owner".into(),
            );
        }
        let mut r = sweep::physical(&old);
        r["operation"] = json!("sweep");
        self.dispatch(key.into(), r, Some(run.into()))
    }
    pub fn resume(&mut self, run: &str, body: &Value) -> Result<Value> {
        let old = self.get_kind(run, false)?;
        let (key, requested) = resume_input(&old, body)?;
        self.dispatch(key, requested, Some(run.into()))
    }
    fn dispatch(&mut self, key: String, request: Value, resume: Option<String>) -> Result<Value> {
        let binding =
            json!({"client_request_id":key,"request":request,"resumed_from_run_id":resume});
        let reservation = self.config.root.join("requests").join(&key);
        if reservation.exists() {
            let old = store::json(&reservation, store::SMALL)?;
            for k in ["client_request_id", "request", "resumed_from_run_id"] {
                if old[k] != binding[k] {
                    return Err("Client request ID belongs to a different exact request".into());
                }
            }
            return self.get(old["run_id"].as_str().ok_or("Reservation is incomplete")?);
        }
        self.poll()?;
        if self.closed || self.busy() {
            return Err("Flexible dispatcher is closed, busy or has unresolved ownership".into());
        }
        let model = contract::validate_project(&request["project"])?;
        let memory_limit = resources::cap(&self.config, model)?;
        #[cfg(not(windows))]
        {
            let _ = (binding, reservation);
            return Err("Owned Flexible CPU worker currently requires Windows Job support".into());
        }
        #[cfg(windows)]
        {
            let run = id(12)?;
            let dir = self.config.root.join("jobs").join(&run);
            std::fs::create_dir(&dir).map_err(|e| e.to_string())?;
            let mut j = json!({"run_id":run,"client_request_id":key,"namespace_id":self.namespace,"status":"queued","error":null,"project":request["project"],"operation":request["operation"],"created_at":now()?,"updated_at":now()?,"completed_states":[],"current_state":null,"phase":"queued","solver_progress":null,"playback":contract::playback(),"field_scale_v_per_m":null,"field_scale_a_per_m":null,"worker_active":false,"resumed_from_run_id":resume,"qualified":false,"source_binding":self.config.source_binding});
            if request["operation"] == "sweep" {
                sweep::initialize(&mut j, &request)?;
            }
            store::save(&dir.join("job.json"), &j, false)?;
            let mut record = binding;
            record["run_id"] = json!(run);
            store::save(&reservation, &record, false)?;
            let preparation = (|| -> Result<()> {
                if let Some(old) = &resume {
                    let prior = self.get(old)?;
                    if j["operation"] == "sweep" {
                        if prior["operation"] != "sweep"
                            || sweep::physical(&prior) != sweep::physical(&j)
                        {
                            return Err("Sweep resume exact physical request differs".into());
                        }
                        for (index, mut p) in sweep::durable_points(&self.path(old)?, &prior)?
                            .into_iter()
                            .enumerate()
                        {
                            p["run_id"] = json!(run);
                            sweep::validate_point(&p, &j, index)?;
                            store::save(&dir.join(format!("point-{index:02}.json")), &p, false)?;
                            sweep::absorb(&mut j, &p, index)?;
                        }
                    } else {
                        for state in prior["completed_states"]
                            .as_array()
                            .ok_or("Prior states missing")?
                        {
                            let n = state.as_u64().ok_or("Invalid state")? as usize;
                            if !order(j["operation"].as_str().ok_or("Resume operation missing")?)
                                .contains(&n)
                            {
                                continue;
                            }
                            let mut f = self.frame(old, n)?;
                            f["run_id"] = json!(run);
                            f["numerical_source_run_id"] = f
                                .get("numerical_source_run_id")
                                .cloned()
                                .unwrap_or(json!(old));
                            f["reattached_from_run_id"] = json!(old);
                            if let Some(far) = f.get_mut("far_field") {
                                far["identity"]["run_id"] = json!(run);
                            }
                            contract::frame::admit(&f, &j["project"], n, Some(&run))?;
                            store::save(&dir.join(format!("frame-{n:02}.json")), &f, false)?;
                            absorb(&mut j, &f)?;
                        }
                    }
                }
                #[cfg(all(windows, feature = "flexible-printed"))]
                if model == Model::Printed {
                    let mut plans = Vec::new();
                    for state in order(j["operation"].as_str().ok_or("Operation missing")?) {
                        if !j["completed_states"]
                            .as_array()
                            .is_some_and(|v| v.contains(&json!(state)))
                        {
                            let mut plan = resources::printed(&dir, state, memory_limit)?;
                            plan["state_index"] = json!(state);
                            plans.push(plan);
                        }
                    }
                    j["resource_admission"] = json!(plans);
                }
                store::save(
                    &dir.join("input.json"),
                    &json!({"schema":"metaclaw.flexible-worker-input/1","job":j,"memory_limit_bytes":memory_limit,"max_seconds":self.config.max_seconds}),
                    false,
                )?;
                Ok(())
            })();
            if let Err(e) = preparation {
                j["status"] = json!("error");
                j["phase"] = json!(if j["operation"] == "sweep" {
                    "error"
                } else {
                    "preparation_failed"
                });
                j["error"] = json!(e);
                store::save(&dir.join("job.json"), &j, true)?;
                return Ok(j);
            }
            let args = vec![
                "--run-dir".into(),
                dir.to_str().ok_or("Non-Unicode Flexible root")?.into(),
            ];
            match crate::lens_process::LensProcess::spawn(
                &self.config.worker_executable,
                &args,
                &dir,
                memory_limit,
            ) {
                Ok(mut process) => {
                    if let Err(e) = store::save(&dir.join("OWNER.json"), process.identity(), false)
                    {
                        let cleanup = process
                            .terminate_and_wait(Duration::from_secs(3))
                            .map_err(|x| x.to_string());
                        let _ = store::save(
                            &dir.join("CLEANUP.json"),
                            &json!({"cleanup":cleanup.as_ref().ok(),"error":cleanup.as_ref().err()}),
                            false,
                        );
                        self.blocked = cleanup.err();
                        return Err(e);
                    }
                    j["status"] = json!("running");
                    j["phase"] = json!(if j["operation"] == "sweep" {
                        "queued"
                    } else {
                        "starting"
                    });
                    j["worker_active"] = json!(true);
                    self.active = Some(Active {
                        run: run.clone(),
                        process,
                        started: Instant::now(),
                        cancel: None,
                        failure: None,
                        drain_started: None,
                        last_progress: None,
                    });
                    store::save(&dir.join("job.json"), &j, true)?;
                    Ok(j)
                }
                Err(e) => {
                    j["status"] = json!("error");
                    j["phase"] = json!(if j["operation"] == "sweep" {
                        "error"
                    } else {
                        "start_failed"
                    });
                    j["error"] = json!(e.to_string());
                    store::save(&dir.join("job.json"), &j, true)?;
                    Ok(j)
                }
            }
        }
    }
    pub fn cancel(&mut self, run: &str) -> Result<Value> {
        self.poll()?;
        let j = self.get(run)?;
        #[cfg(windows)]
        if let Some(a) = self.active.as_mut().filter(|a| a.run == run) {
            let p = self.config.root.join("jobs").join(run).join("cancel.json");
            if !p.exists() {
                store::save(&p, &json!({"run_id":run,"requested_at":now()?}), false)?;
            }
            if a.cancel.is_none() {
                a.cancel = Some(Instant::now());
            }
        }
        Ok(j)
    }
    pub fn poll(&mut self) -> Result<()> {
        #[cfg(windows)]
        if self.active.is_some() {
            self.poll_active()?;
        }
        Ok(())
    }
    #[cfg(windows)]
    fn poll_active(&mut self) -> Result<()> {
        let a = self.active.as_ref().ok_or("Missing active run")?;
        let run = a.run.clone();
        let dir = self.path(&run)?;
        let elapsed = a.started.elapsed();
        if elapsed.as_secs() >= self.config.max_seconds && a.cancel.is_none() {
            let p = dir.join("cancel.json");
            if !p.exists() {
                store::save(
                    &p,
                    &json!({"run_id":run,"reason":"wall_time_budget","requested_at":now()?}),
                    false,
                )?;
            }
            self.active.as_mut().unwrap().cancel = Some(Instant::now());
        }
        let a = self.active.as_mut().unwrap();
        let mut forced = a
            .cancel
            .is_some_and(|t| t.elapsed() >= Duration::from_secs(5));
        let ended = a.process.exited().map_err(|e| e.to_string())?;
        // A signalled primary handle can precede Windows Job accounting and
        // console-descendant exit. Keep ownership while that bounded drain runs.
        if ended && a.process.resources().map_err(|e| e.to_string())?["active_job_processes"] != 0 {
            let drain = a.drain_started.get_or_insert_with(Instant::now);
            if drain.elapsed() < Duration::from_secs(3) && !forced {
                return Ok(());
            }
            forced = true;
        }
        let progress = dir.join("progress.json");
        if progress.exists() && !ended {
            let update = (|| -> Result<()> {
                let p = store::job(&progress)?;
                if self.active.as_ref().and_then(|a| a.last_progress.as_ref()) == Some(&p) {
                    return Ok(());
                }
                let mut j = self.get(&run)?;
                apply_progress(&mut j, &p, &dir)?;
                j["worker_active"] = json!(true);
                store::save(&dir.join("job.json"), &j, true)?;
                self.active.as_mut().unwrap().last_progress = Some(p);
                Ok(())
            })();
            if let Err(error) = update {
                let a = self.active.as_mut().unwrap();
                a.failure = Some(error);
                if a.cancel.is_none() {
                    a.cancel = Some(Instant::now());
                }
                let cancel = dir.join("cancel.json");
                if !cancel.exists() {
                    let _ = store::save(
                        &cancel,
                        &json!({"run_id":run,"reason":"invalid_progress"}),
                        false,
                    );
                }
            }
        }
        if !ended && !forced {
            return Ok(());
        }
        let a = self.active.as_mut().unwrap();
        let cleanup = if ended && !forced {
            a.process.finish()
        } else {
            a.process.terminate_and_wait(Duration::from_secs(3))
        }
        .map_err(|e| e.to_string());
        let cleanup = match cleanup {
            Ok(v) => v,
            Err(e) => {
                self.blocked = Some(e.clone());
                return Err(e);
            }
        };
        store::save(&dir.join("CLEANUP.json"), &cleanup, false)?;
        let mut j = self.get(&run)?;
        let terminal = store::job(&dir.join("terminal.json"));
        let result = terminal.and_then(|p| {
            apply_progress(&mut j, &p, &dir)?;
            if !["success", "cancelled", "error"].contains(&p["status"].as_str().unwrap_or("")) {
                return Err("Worker terminal status missing".into());
            }
            if p["status"] == "success" && (cleanup["exit_code"] != 0 || !complete(&j)) {
                return Err("Worker success lacks exact completed frames and zero exit".into());
            }
            j["status"] = p["status"].clone();
            j["phase"] = p["phase"].clone();
            j["error"] = p["error"].clone();
            j["worker_elapsed_s"] = p["worker_elapsed_s"].clone();
            Ok(())
        });
        if let Err(e) = result {
            j["status"] = json!(if self.active.as_ref().unwrap().cancel.is_some() {
                "cancelled"
            } else {
                "error"
            });
            j["phase"] = json!(if j["operation"] == "sweep" {
                "error"
            } else {
                "incomplete"
            });
            j["error"] = json!(e);
        }
        if forced {
            j["status"] = json!("cancelled");
            j["phase"] = json!("cancelled");
            j["error"] = json!("Owned worker exceeded cooperative cancellation grace");
        }
        if let Some(error) = self.active.as_ref().and_then(|a| a.failure.as_ref()) {
            j["status"] = json!("error");
            j["phase"] = json!(if j["operation"] == "sweep" {
                "error"
            } else {
                "failed_progress_admission"
            });
            j["error"] = json!(error);
        }
        j["worker_active"] = json!(false);
        j["updated_at"] = json!(now()?);
        j["cleanup"] = cleanup;
        store::save(&dir.join("job.json"), &j, true)?;
        self.active = None;
        Ok(())
    }
    pub fn close(&mut self) -> Result<Value> {
        if let Some(receipt) = &self.close_receipt {
            return Ok(receipt.clone());
        }
        self.closed = true;
        #[cfg(windows)]
        if let Some(a) = self.active.as_ref() {
            let run = a.run.clone();
            let _ = self.cancel(&run);
            let begin = Instant::now();
            while self.active.is_some() && begin.elapsed() < Duration::from_secs(9) {
                if let Err(error) = self.poll() {
                    self.blocked = Some(error);
                    break;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
        }
        #[cfg(windows)]
        if let Some(a) = self.active.as_mut() {
            let cleanup = a
                .process
                .terminate_and_wait(Duration::from_secs(3))
                .map_err(|e| e.to_string())?;
            let path = self
                .config
                .root
                .join("jobs")
                .join(&a.run)
                .join("CLOSE_CLEANUP.json");
            store::save(&path, &cleanup, path.exists())?;
            self.active = None;
        }
        let verified = !self.busy();
        if verified {
            self.lease.unlock().map_err(|e| e.to_string())?;
        }
        let receipt = json!({"schema":"metaclaw.flexible-close/1","cleanup_verified":verified,"namespace_id":self.namespace,"error":self.blocked});
        // Shutdown may be retried while another optional service is still closing.
        // Cache only after verified cleanup and successful lease release; `closed`
        // above stops new dispatch but does not by itself prove cleanup succeeded.
        if verified {
            self.close_receipt = Some(receipt.clone());
        }
        Ok(receipt)
    }
}
impl Drop for Service {
    fn drop(&mut self) {
        let _ = self.close();
    }
}
fn validate_job(j: &Value, run: &str) -> Result<()> {
    let model = contract::validate_project(&j["project"])?;
    if j["operation"] == "sweep" {
        sweep::validate_job(j)?;
    } else {
        contract::workspace::job(j, model)?;
    }
    if j["run_id"] != run {
        return Err("Flexible job path/owner differs".into());
    }
    Ok(())
}
fn complete(j: &Value) -> bool {
    if j["operation"] == "sweep" {
        j["samples"].as_array().map(Vec::len) == j["frequencies_hz"].as_array().map(Vec::len)
    } else {
        j["completed_states"].as_array().map(Vec::len)
            == Some(order(j["operation"].as_str().unwrap_or("")).len())
    }
}
fn absorb(j: &mut Value, f: &Value) -> Result<()> {
    let n = f["state_index"].as_u64().ok_or("Frame state missing")?;
    let states = j["completed_states"]
        .as_array_mut()
        .ok_or("Job states missing")?;
    let first = states.is_empty();
    if !states.contains(&json!(n)) {
        states.push(json!(n));
    }
    for k in ["field_scale_v_per_m", "field_scale_a_per_m"] {
        j[k] = json!(
            j[k].as_f64()
                .unwrap_or(0.)
                .max(f[k].as_f64().ok_or("Frame scale missing")?)
        );
    }
    j["qualified"] = json!(f["status"] == "qualified" && (first || j["qualified"] == true));
    Ok(())
}
fn apply_progress(j: &mut Value, p: &Value, dir: &Path) -> Result<()> {
    if j["operation"] == "sweep" {
        sweep::apply_progress(j, p, dir)?;
        j["updated_at"] = json!(now()?);
        return Ok(());
    }
    if p["run_id"] != j["run_id"]
        || p["project"] != j["project"]
        || p["operation"] != j["operation"]
    {
        return Err("Worker progress differs from exact job".into());
    }
    let model = contract::validate_project(&p["project"])?;
    contract::workspace::job(p, model)?;
    if j["completed_states"].as_array().is_none_or(|prior| {
        prior.iter().any(|n| {
            !p["completed_states"]
                .as_array()
                .is_some_and(|states| states.contains(n))
        })
    }) {
        return Err("Worker progress dropped a durably completed state".into());
    }
    for state in p["completed_states"]
        .as_array()
        .ok_or("Progress states absent")?
    {
        let n = state.as_u64().ok_or("Progress state invalid")? as usize;
        let f = store::json(&dir.join(format!("frame-{n:02}.json")), store::FRAME)?;
        contract::frame::admit(&f, &j["project"], n, j["run_id"].as_str())?;
        absorb(j, &f)?;
    }
    for k in ["current_state", "phase", "solver_progress"] {
        j[k] = p[k].clone();
    }
    j["updated_at"] = json!(now()?);
    Ok(())
}
