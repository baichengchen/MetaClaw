//! Owned, durable Filter Studio CPU search. Authentication stays in the host.
//! Numerical results remain quasi-static circuit approximations, not full wave.
mod store;
#[cfg(test)]
mod tests;
use metaclaw_rfdesign::filter;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    fs::{File, OpenOptions},
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread::JoinHandle,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
pub const MAX_REQUEST_BYTES: usize = 512 << 10;
#[derive(Debug, Clone, Serialize)]
pub struct Error {
    pub status: u16,
    pub message: String,
    pub extra: Value,
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.message)
    }
}
impl std::error::Error for Error {}
impl Error {
    fn bad(s: impl Into<String>) -> Self {
        Self {
            status: 400,
            message: s.into(),
            extra: json!({}),
        }
    }
    fn missing(s: impl Into<String>) -> Self {
        Self {
            status: 404,
            message: s.into(),
            extra: json!({}),
        }
    }
    fn storage(s: impl Into<String>) -> Self {
        Self {
            status: 503,
            message: s.into(),
            extra: json!({}),
        }
    }
    fn conflict(s: impl Into<String>, extra: Value) -> Self {
        Self {
            status: 409,
            message: s.into(),
            extra,
        }
    }
}
pub type Result<T> = std::result::Result<T, Error>;
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub root: PathBuf,
    pub source_binding: Value,
}
fn hex(s: &str, n: usize) -> bool {
    s.len() == n
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}
fn owner(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 128
        && s.as_bytes()[0].is_ascii_alphanumeric()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_.:@-".contains(&b))
}
fn timestamp(v: &Value) -> bool {
    v.as_f64().is_some_and(|x| x.is_finite() && x >= 0.)
}
fn now() -> Result<f64> {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|t| t.as_secs_f64())
        .map_err(|e| Error::storage(e.to_string()))
}
fn closed(v: &Value, keys: &[&str]) -> Result<()> {
    let m = v
        .as_object()
        .ok_or_else(|| Error::bad("A JSON object is required"))?;
    let extra = m
        .keys()
        .filter(|k| !keys.contains(&k.as_str()))
        .cloned()
        .collect::<Vec<_>>();
    if !extra.is_empty() {
        return Err(Error::bad(format!(
            "Unknown field(s): {}",
            extra.join(", ")
        )));
    }
    if serde_json::to_vec(v)
        .map_err(|e| Error::bad(e.to_string()))?
        .len()
        > MAX_REQUEST_BYTES
    {
        return Err(Error {
            status: 413,
            message: "Request body is too large".into(),
            extra: json!({}),
        });
    }
    Ok(())
}
fn int_bound(v: &Value, name: &str, low: u64, high: u64) -> Result<()> {
    if v.is_null() {
        return Ok(());
    }
    let x = v
        .as_f64()
        .filter(|x| x.is_finite() && x.fract() == 0.)
        .ok_or_else(|| Error::bad(format!("{name} must be an integer")))?;
    if x < low as f64 || x > high as f64 {
        return Err(Error::bad(format!(
            "{name} must be between {low} and {high}"
        )));
    }
    Ok(())
}
fn spec(v: &Value) -> Result<Value> {
    if !v.is_object() {
        return Err(Error::bad("spec must be a JSON object"));
    }
    int_bound(&v["points"], "spec.points", 2, 2001)?;
    filter::normalize_spec(v).map_err(Error::bad)
}
fn search(v: &Value) -> Result<Value> {
    if !v.is_null() && !v.is_object() {
        return Err(Error::bad("search must be a JSON object"));
    }
    int_bound(&v["population"], "search.population", 1, 256)?;
    int_bound(&v["generations"], "search.generations", 1, 2000)?;
    if !v["max_seconds"].is_null() {
        let x = v["max_seconds"]
            .as_f64()
            .filter(|x| x.is_finite())
            .ok_or_else(|| Error::bad("search.max_seconds must be a number"))?;
        if x <= 0. || x > 600. {
            return Err(Error::bad(
                "search.max_seconds must be above 0 and at most 600",
            ));
        }
    }
    filter::search::normalize_search(v).map_err(Error::bad)
}
#[derive(Default)]
struct Progress {
    sequence: u64,
    latest: Option<Value>,
}
struct Active {
    id: String,
    owner: String,
    job: Value,
    stop: Arc<AtomicBool>,
    progress: Arc<Mutex<Progress>>,
    thread: JoinHandle<std::result::Result<Value, String>>,
    last_sequence: u64,
    last_checkpoint: Instant,
}
type Runner =
    fn(&Value, &Value, &AtomicBool, &mut dyn FnMut(Value)) -> std::result::Result<Value, String>;
pub struct Service {
    config: Config,
    store: store::Store,
    lease: File,
    active: Option<Active>,
    closing: bool,
    closed: bool,
    persistence_error: Option<String>,
    runner: Runner,
    dispatch_count: u64,
}
impl Service {
    pub fn new(config: Config) -> Result<Self> {
        if !config.root.is_absolute()
            || !config.source_binding.is_object()
            || config
                .source_binding
                .as_object()
                .is_none_or(|m| m.is_empty())
        {
            return Err(Error::bad(
                "Filter service needs an absolute trusted root and source binding",
            ));
        }
        crate::amplifier_service::storage::directory(&config.root).map_err(Error::storage)?;
        let lock = config.root.join("rust-filter-owner.lock");
        if lock.exists() {
            crate::field_view::no_links(&lock).map_err(|e| Error::storage(e.to_string()))?;
        }
        let lease = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(lock)
            .map_err(|e| Error::storage(e.to_string()))?;
        lease.try_lock().map_err(|_| {
            Error::conflict("Another process owns this Filter Studio root", json!({}))
        })?;
        let store = match store::Store::open(&config.root.join("jobs.sqlite3")) {
            Ok(v) => v,
            Err(e) => {
                let _ = lease.unlock();
                return Err(e);
            }
        };
        Ok(Self {
            config,
            store,
            lease,
            active: None,
            closing: false,
            closed: false,
            persistence_error: None,
            runner: filter::search::run_search_until_stopped,
            dispatch_count: 0,
        })
    }
    pub fn capabilities(&self) -> Value {
        json!({"schema":"metaclaw.filter-studio.capabilities/1","available":!self.closed,"ready":!self.closed,"namespace_id":self.store.namespace,"supports_client_request_id":true,"engine":{"model":filter::MODEL_ID},"search":{"available":!self.closed&&!self.closing&&self.persistence_error.is_none(),"reason":self.persistence_error},"history":true,"exports":["s2p","yaml","svg","dxf"],"model":filter::MODEL_ID,"full_wave":false,"native_solver":false,"durable_request_lookup":true,"client_request_id":true,"owned_cpu_thread":true,"hard_process_memory_limit":false,"cooperative_cancel":true,"max_population":256,"max_generations":2000,"max_seconds":600,"max_seconds_scope":"per main/control stage; preparation additional","max_points":2001,"fresh_dispatch_count":self.dispatch_count,"source_binding":self.config.source_binding})
    }
    pub fn busy(&self) -> bool {
        self.active.is_some() || self.persistence_error.is_some()
    }
    fn usable(&self) -> Result<()> {
        if self.closed {
            return Err(Error::storage("Filter service is closed"));
        }
        Ok(())
    }
    pub fn presets(&self) -> Result<Value> {
        self.usable()?;
        filter::presets().map_err(Error::bad)
    }
    pub fn evaluate(&mut self, body: &Value) -> Result<Value> {
        self.usable()?;
        self.poll()?;
        if self.closing || self.busy() {
            return Err(Error::conflict(
                "Filter CPU owner is busy or closing",
                json!({}),
            ));
        }
        closed(body, &["spec", "design"])?;
        let spec = spec(&body["spec"])?;
        if !body["design"].is_null() && !body["design"].is_object() {
            return Err(Error::bad("design must be a JSON object or null"));
        }
        let candidate = if body["design"].is_null() {
            filter::search::evaluate_seed(&spec)
        } else {
            filter::evaluate(&spec, Some(&body["design"]))
        }
        .map_err(Error::bad)?;
        if !store::candidate(&candidate) {
            return Err(Error::storage(
                "Filter evaluator returned an invalid candidate",
            ));
        }
        Ok(json!({"candidate":candidate}))
    }
    pub fn start(&mut self, body: &Value, principal: &str) -> Result<Value> {
        self.usable()?;
        if !owner(principal) {
            return Err(Error::bad("Invalid Filter Studio owner"));
        }
        closed(body, &["spec", "search", "client_request_id"])?;
        let key = body
            .get("client_request_id")
            .map(|v| {
                v.as_str()
                    .filter(|v| hex(v, 32))
                    .ok_or_else(|| Error::bad("client_request_id must be 32 lowercase hex"))
            })
            .transpose()?;
        let mut exact = body.clone();
        exact.as_object_mut().unwrap().remove("client_request_id");
        // Deduplication precedes busy/validation: an accepted request never becomes
        // a new solve because another job started or software was updated.
        if let Some(key) = key
            && let Some((id, old)) = self.store.request(key, principal)?
        {
            if !metaclaw_studio::model::same_data(&old, &exact) {
                return Err(Error::conflict(
                    "Request key is already bound to a different filter input",
                    json!({"client_request_id":key}),
                ));
            }
            let job = self.status(&id, principal)?;
            let bound = self.saved(&id, principal)?;
            if bound["client_request_id"] != key
                || !metaclaw_studio::model::same_data(&bound["input_request"], &exact)
            {
                return Err(Error::storage(
                    "Filter request row differs from its saved job owner",
                ));
            }
            return Ok(
                json!({"job_id":id,"status":job["status"],"client_request_id":key,"replayed":true}),
            );
        }
        self.poll()?;
        if self.closing || self.persistence_error.is_some() {
            return Err(Error::storage(
                "Filter owner is closing or durable completion is unresolved",
            ));
        }
        if let Some(a) = &self.active {
            return Err(Error::conflict(
                "A Filter Studio search is already running; stop it or wait.",
                if a.owner == principal {
                    json!({"job_id":a.id,"owned":true})
                } else {
                    json!({"owned":false})
                },
            ));
        }
        let (spec, search) = filter::search::validate_search_inputs(
            &spec(&body["spec"])?,
            &search(&body["search"])?,
        )
        .map_err(Error::bad)?;
        let mut bytes = [0u8; 8];
        getrandom::fill(&mut bytes).map_err(|e| Error::storage(e.to_string()))?;
        let id = bytes.iter().map(|b| format!("{b:02x}")).collect::<String>();
        let at = now()?;
        let mut job = json!({"schema":"metaclaw.filter-studio.saved-job/1","job_id":id,"status":"running","owner":principal,"spec":spec,"search":search,"progress":{"generation":0,"generations":search["generations"],"evaluations":0,"elapsed_s":0.0,"best_fitness":null,"feasible_fraction":0.0,"phase":"search"},"best":null,"result":null,"error":null,"created_at":at,"finished_at":null,"execution":{"kind":"owned_rust_cpu_thread","fresh_dispatch":true,"thread_joined":false,"source_binding":self.config.source_binding},"input_request":exact,"client_request_id":key});
        job["namespace_id"] = json!(self.store.namespace);
        self.store.save(&job, key.map(|k| (k, &exact)), None)?;
        let stop = Arc::new(AtomicBool::new(false));
        let signal = stop.clone();
        let progress = Arc::new(Mutex::new(Progress::default()));
        let events = progress.clone();
        let runner = self.runner;
        let spawned = std::thread::Builder::new()
            .name(format!("filter-studio-{id}"))
            .spawn(move || {
                let mut emit = |event: Value| {
                    if let Ok(mut p) = events.lock() {
                        p.sequence = p.sequence.saturating_add(1);
                        p.latest = Some(event);
                    } else {
                        signal.store(true, Ordering::SeqCst);
                    }
                };
                runner(&spec, &search, &signal, &mut emit)
            });
        match spawned {
            Ok(thread) => {
                self.dispatch_count += 1;
                self.active = Some(Active {
                    id: id.clone(),
                    owner: principal.into(),
                    job,
                    stop,
                    progress,
                    thread,
                    last_sequence: 0,
                    last_checkpoint: Instant::now(),
                });
            }
            Err(e) => {
                job["status"] = json!("failed");
                job["error"] = json!(format!("Search thread did not start: {e}"));
                job["finished_at"] = json!(now()?);
                job["execution"]["thread_joined"] = json!(true);
                job["execution"]["fresh_dispatch"] = json!(false);
                self.store.save(&job, None, None)?;
                return Err(Error::storage(
                    "Search thread did not start; original request remains recorded",
                ));
            }
        }
        Ok(json!({"job_id":id,"status":"running","client_request_id":key,"replayed":false}))
    }
    pub fn poll(&mut self) -> Result<()> {
        // Joining precedes fallible completion publication. A storage error must
        // never drop an unfinished JoinHandle or silently release ownership.
        if self.active.as_ref().is_some_and(|a| a.thread.is_finished()) {
            let mut a = self.active.take().unwrap();
            let outcome = a.thread.join();
            let mut errors = Vec::new();
            if let Ok(p) = a.progress.lock()
                && let Some(v) = &p.latest
            {
                apply_progress(&mut a.job, v);
            }
            a.job["execution"]["thread_joined"] = json!(true);
            match now() {
                Ok(at) => a.job["finished_at"] = json!(at),
                Err(e) => errors.push(e.message),
            }
            match outcome {
                Ok(Ok(result)) if store::result(&result) => {
                    a.job["status"] = result["status"].clone();
                    if result["best"].is_object() {
                        a.job["best"] = result["best"].clone();
                    }
                    a.job["result"] = result;
                }
                Ok(Ok(_)) => {
                    a.job["status"] = json!("failed");
                    a.job["error"] = json!("Filter engine returned an invalid result");
                }
                Ok(Err(e)) => {
                    a.job["status"] = json!("failed");
                    a.job["error"] = json!(e.chars().take(1000).collect::<String>());
                }
                Err(_) => {
                    a.job["status"] = json!("failed");
                    a.job["error"] = json!("Owned filter thread panicked and was joined");
                }
            }
            if let Err(e) = self.store.save(&a.job, None, None) {
                errors.push(e.message);
            }
            if a.job["result"].is_object() {
                let folder = self.config.root.join(&a.id);
                let saved = (|| {
                    crate::amplifier_service::storage::directory(&folder)?;
                    let value = json!({"job_id":a.id,"status":a.job["status"],"spec":a.job["spec"],"search":a.job["search"],"result":a.job["result"]});
                    let bytes = metaclaw_contracts::yaml_output::encode_with_nodes(
                        &value,
                        store::MAX,
                        store::NODES,
                    )
                    .map_err(|e| e.to_string())?;
                    crate::amplifier_service::storage::save(
                        &folder.join("result.yaml"),
                        bytes.as_bytes(),
                        false,
                    )
                })();
                if let Err(e) = saved {
                    errors.push(format!("Result file publication: {e}"));
                }
            }
            if !errors.is_empty() {
                self.persistence_error = Some(errors.join("; "));
                return Err(Error::storage(self.persistence_error.clone().unwrap()));
            }
            return Ok(());
        }
        if let Some(a) = &mut self.active {
            let progress = a
                .progress
                .lock()
                .map_err(|_| Error::storage("Filter progress lock poisoned"))?;
            if progress.sequence != a.last_sequence
                && let Some(event) = &progress.latest
            {
                let first_candidate = a.job["best"].is_null() && event["best"].is_object();
                apply_progress(&mut a.job, event);
                if (first_candidate || a.last_checkpoint.elapsed() >= Duration::from_secs(5))
                    && let Err(e) =
                        self.store
                            .save(&a.job, None, Some((progress.sequence, &a.job["progress"])))
                {
                    a.stop.store(true, Ordering::SeqCst);
                    self.persistence_error = Some(e.message.clone());
                    return Err(e);
                }
                if first_candidate || a.last_checkpoint.elapsed() >= Duration::from_secs(5) {
                    a.last_checkpoint = Instant::now();
                }
                a.last_sequence = progress.sequence;
            }
        }
        Ok(())
    }
    fn saved(&self, id: &str, principal: &str) -> Result<Value> {
        let mut v = self.store.load(id, principal)?;
        if let Some(a) = &self.active
            && a.id == id
            && a.owner == principal
        {
            return Ok(a.job.clone());
        }
        if v["status"] == "running" {
            v["status"] = json!("stopped");
            v["error"] = json!(
                "Runtime restarted before this search finished; saved progress is available. Start a new search to continue."
            );
            v["execution"]["recovered_interrupted"] = json!(true);
        }
        Ok(v)
    }
    pub fn status(&mut self, id: &str, principal: &str) -> Result<Value> {
        self.usable()?;
        self.poll()?;
        let v = self.saved(id, principal)?;
        Ok(public(&v, self.persistence_error.as_deref()))
    }
    pub fn list_jobs(&mut self, principal: &str) -> Result<Value> {
        self.usable()?;
        if !owner(principal) {
            return Err(Error::bad("Invalid Filter Studio owner"));
        }
        self.poll()?;
        let (ids, more) = self.store.ids(principal)?;
        let mut rows = vec![];
        for id in ids {
            rows.push(store::summary(&self.saved(&id, principal)?));
        }
        Ok(json!({"schema":"metaclaw.filter-studio.jobs/1","jobs":rows,"limit":50,"has_more":more}))
    }
    pub fn request(&mut self, key: &str, principal: &str) -> Result<Value> {
        self.usable()?;
        if !hex(key, 32) || !owner(principal) {
            return Err(Error::bad("Invalid filter request identity or owner"));
        }
        let Some((id, request)) = self.store.request(key, principal)? else {
            return Ok(
                json!({"schema":"metaclaw.filter-studio.request/1","namespace_id":self.store.namespace,"client_request_id":key,"found":false}),
            );
        };
        let job = self.status(&id, principal)?;
        let saved = self.saved(&id, principal)?;
        if saved["client_request_id"] != key
            || !metaclaw_studio::model::same_data(&saved["input_request"], &request)
        {
            return Err(Error::storage("Filter request/job ownership differs"));
        }
        let mut body = request.clone();
        body["client_request_id"] = json!(key);
        Ok(
            json!({"schema":"metaclaw.filter-studio.request/1","namespace_id":self.store.namespace,"client_request_id":key,"found":true,"request":request,"body":body,"job_id":id,"status":job["status"],"job":job}),
        )
    }
    pub fn input(&mut self, id: &str, principal: &str) -> Result<Value> {
        self.usable()?;
        self.poll()?;
        let v = self.saved(id, principal)?;
        Ok(
            json!({"job_id":id,"client_request_id":v["client_request_id"],"request":v["input_request"],"spec":v["spec"],"search":v["search"]}),
        )
    }
    pub fn events(&mut self, id: &str, principal: &str, after: u64) -> Result<Value> {
        self.status(id, principal)?;
        self.store.events(id, after)
    }
    pub fn stop(&mut self, id: &str, principal: &str) -> Result<Value> {
        let job = self.status(id, principal)?;
        if let Some(a) = &mut self.active
            && a.id == id
            && a.owner == principal
        {
            a.stop.store(true, Ordering::SeqCst);
            a.job["execution"]["cancel_requested"] = json!(true);
            if let Err(e) = self.store.save(&a.job, None, None) {
                self.persistence_error = Some(e.message.clone());
                return Err(e);
            }
        }
        Ok(json!({"job_id":id,"status":job["status"],"stop_requested":job["status"]=="running"}))
    }
    pub fn result(&mut self, id: &str, principal: &str) -> Result<Value> {
        let job = self.status(id, principal)?;
        if !job["result"].is_object() {
            return Err(Error::conflict(
                "This job has no complete result",
                json!({"job_id":id}),
            ));
        }
        Ok(job)
    }
    /// Select the original result/control/current-best candidate without solving.
    /// The root export route passes this exact pair to the common core exporter.
    pub fn export_input(
        &mut self,
        id: &str,
        candidate: Option<&str>,
        format: &str,
        principal: &str,
    ) -> Result<(Value, Value, String)> {
        let format = format.to_ascii_lowercase();
        if !["s2p", "yaml", "svg", "dxf"].contains(&format.as_str()) {
            return Err(Error::bad("format must be s2p, yaml, svg or dxf"));
        }
        let job = self.status(id, principal)?;
        let r = &job["result"];
        let mut pool = vec![&r["best"]];
        for key in ["candidates", "controls"] {
            if let Some(a) = r[key].as_array() {
                pool.extend(a);
            }
        }
        pool.push(&job["best"]);
        let pool = pool
            .into_iter()
            .filter(|v| v.is_object())
            .collect::<Vec<_>>();
        if pool.is_empty() {
            return Err(Error::conflict(
                "This job has no candidate to export yet",
                json!({}),
            ));
        }
        let chosen = if let Some(c) = candidate {
            if c.is_empty()
                || c.len() > 80
                || !c.as_bytes()[0].is_ascii_alphanumeric()
                || !c
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"_.:-".contains(&b))
            {
                return Err(Error::bad("candidate must be a candidate id"));
            }
            pool.into_iter()
                .find(|v| v["id"] == c)
                .ok_or_else(|| Error::missing(format!("Unknown candidate: {c}")))?
        } else {
            pool[0]
        };
        Ok((
            if chosen["control_spec"].is_object() {
                chosen["control_spec"].clone()
            } else {
                job["spec"].clone()
            },
            chosen.clone(),
            format,
        ))
    }
    pub fn export(
        &mut self,
        id: &str,
        candidate: Option<&str>,
        format: &str,
        principal: &str,
    ) -> Result<(Vec<u8>, String, String)> {
        let (spec, candidate, format) = self.export_input(id, candidate, format, principal)?;
        filter::operations::export_candidate(&spec, &candidate, &format).map_err(Error::bad)
    }
    pub fn begin_close(&mut self) -> Value {
        self.closing = true;
        if let Some(a) = &self.active {
            a.stop.store(true, Ordering::SeqCst);
        }
        self.close_receipt()
    }
    pub fn close_receipt(&self) -> Value {
        json!({"cleanup_verified":self.closed,"controller_active":self.active.is_some(),"thread_joined":self.active.is_none(),"durable_error":self.persistence_error,"fresh_dispatch_count":self.dispatch_count,"native_called":false})
    }
    pub fn close_bounded(&mut self, timeout: Duration) -> Result<Value> {
        self.begin_close();
        let start = Instant::now();
        let mut error = None;
        loop {
            if let Err(e) = self.poll() {
                error = Some(e);
            }
            if self.active.is_none() {
                if !self.closed {
                    self.lease
                        .unlock()
                        .map_err(|e| Error::storage(e.to_string()))?;
                    self.closed = true;
                }
                return if let Some(e) = error {
                    Err(e)
                } else {
                    Ok(self.close_receipt())
                };
            }
            if start.elapsed() >= timeout {
                return Ok(self.close_receipt());
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }
}
impl Drop for Service {
    fn drop(&mut self) {
        if let Some(a) = self.active.take() {
            a.stop.store(true, Ordering::SeqCst);
            let _ = a.thread.join();
        }
        let _ = self.lease.unlock();
    }
}
fn apply_progress(job: &mut Value, event: &Value) {
    let mut p = serde_json::Map::new();
    for key in [
        "generation",
        "generations",
        "evaluations",
        "elapsed_s",
        "best_fitness",
        "feasible_fraction",
        "phase",
    ] {
        p.insert(key.into(), event[key].clone());
    }
    for key in [
        "grid",
        "job_elapsed_s",
        "job_evaluations",
        "control_index",
        "control_count",
    ] {
        if let Some(v) = event.get(key) {
            p.insert(key.into(), v.clone());
        }
    }
    job["progress"] = Value::Object(p);
    if event["best"].is_object() {
        job["best"] = event["best"].clone();
    }
}
fn public(job: &Value, error: Option<&str>) -> Value {
    let mut value = serde_json::Map::new();
    for k in [
        "job_id",
        "status",
        "progress",
        "best",
        "result",
        "error",
        "spec",
        "search",
        "created_at",
        "finished_at",
        "execution",
        "client_request_id",
    ] {
        value.insert(k.into(), job[k].clone());
    }
    value.insert("persistence_error".into(), json!(error));
    Value::Object(value)
}
