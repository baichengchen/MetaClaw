//! Rust ownership of the existing configured local model JSONL worker. This is
//! external Transformers inference, not a claim of Rust inference or a substitute
//! model. Protocol, prompt, queue, output and every wait have explicit bounds.
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeSet,
    fs::{self, File, OpenOptions},
    io::{BufRead, BufReader, Read, Write},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};
type Result<T> = std::result::Result<T, String>;
mod ollama;
pub(super) use ollama::ConfiguredModel;
pub(crate) use ollama::{prompt_rejection as context_rejection, terminal_token_count};
/// A missing count is never represented as zero. Ollama supplies actual counts
/// only with its terminal reply; the retained Transformers path counts first.
#[derive(Debug, Clone, Serialize)]
pub struct PromptAdmission {
    pub tokens: Option<u32>,
    pub token_count_kind: &'static str,
    pub input_bytes: usize,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelRequest {
    pub system: String,
    pub user: String,
    pub seed: u32,
    pub output_tokens: u32,
    pub context_tokens: u32,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelReply {
    pub content: String,
    pub done_reason: String,
    pub model: String,
    pub elapsed_seconds: f64,
    pub prompt_tokens: u32,
    pub output_tokens: u32,
    pub receipt: Value,
}
pub trait ModelProvider: Send {
    fn describe(&self) -> Value;
    fn warm(&mut self, request_id: &str, timeout_seconds: f64, stop: &AtomicBool) -> Result<Value>;
    fn count_prompt(
        &mut self,
        request_id: &str,
        system: &str,
        user: &str,
        timeout_seconds: f64,
        stop: &AtomicBool,
    ) -> Result<u32>;
    fn admit_prompt(
        &mut self,
        request_id: &str,
        system: &str,
        user: &str,
        timeout_seconds: f64,
        stop: &AtomicBool,
    ) -> Result<PromptAdmission> {
        Ok(PromptAdmission {
            tokens: Some(self.count_prompt(request_id, system, user, timeout_seconds, stop)?),
            token_count_kind: "tokenizer_framed",
            input_bytes: system.len() + user.len(),
        })
    }
    fn select(
        &mut self,
        request_id: &str,
        request: &ModelRequest,
        timeout_seconds: f64,
        stop: &AtomicBool,
    ) -> Result<ModelReply>;
    /// Explicit owned-child exit/wait and pipe-thread receipt. Call even on error.
    fn close(&mut self) -> Value;
}
#[derive(Clone)]
pub struct LocalConfig {
    data: Value,
    expected: Value,
}
fn bounded_file(path: &Path, max: u64) -> Result<Vec<u8>> {
    let meta = fs::symlink_metadata(path).map_err(|_| "Configured file is unavailable")?;
    if !meta.is_file() || meta.file_type().is_symlink() || meta.len() > max {
        return Err("Configured file is linked, non-regular or oversized".into());
    }
    let mut out = vec![];
    File::open(path)
        .map_err(|e| e.to_string())?
        .take(max + 1)
        .read_to_end(&mut out)
        .map_err(|e| e.to_string())?;
    if out.len() as u64 > max {
        return Err("Configured file exceeds its read bound".into());
    }
    Ok(out)
}
impl LocalConfig {
    pub fn from_runtime_file(path: &Path) -> Result<Self> {
        let raw = bounded_file(path, 256 * 1024)?;
        let runtime: Value =
            serde_yaml_ng::from_slice(&raw).map_err(|_| "Invalid configured discovery document")?;
        if runtime["schema"] != "metaclaw.harp-discovery-runtime-config/1"
            || runtime["adapter_factory"]
                != "simulation.harp_discovery_composition:product_adapters"
        {
            return Err("Existing product discovery configuration schema/factory required".into());
        }
        let mut model = runtime["model"].clone();
        if model.get("python_executable").is_none() {
            model["python_executable"] = runtime["python_executable"].clone();
        }
        Self::from_model(model)
    }
    fn from_model(model: Value) -> Result<Self> {
        let mut data = json!({"device":"cuda","dtype":"bfloat16","attn":"sdpa","worker_args":[],"env":{},"max_output_tokens":200,"max_input_tokens":4096,"max_call_seconds":120.0,"startup_timeout_seconds":180.0,"cancel_grace_seconds":10.0,"stop_timeout_seconds":30.0,"count_timeout_seconds":30.0,"max_output_bytes":16384,"max_line_bytes":262144,"max_prompt_bytes":65536,"stderr_path":null,"preflight":null,"request_prefix":"lm"});
        let required = [
            "model_name",
            "model_path",
            "python_executable",
            "worker_script",
            "expected_parameter_count",
        ];
        for (k, v) in model
            .as_object()
            .ok_or("Configured model mapping required")?
        {
            if data.get(k).is_none() && !required.contains(&k.as_str()) {
                return Err(format!("Unsupported configured model field: {k}"));
            }
            data[k] = v.clone();
        }
        for k in [
            "model_name",
            "model_path",
            "python_executable",
            "worker_script",
            "device",
            "dtype",
            "attn",
            "request_prefix",
        ] {
            if data[k]
                .as_str()
                .is_none_or(|s| s.trim().is_empty() || s.len() > 32768 || s.contains('\0'))
            {
                return Err(format!("Configured model {k} is invalid"));
            }
        }
        if data["model_name"].as_str().unwrap().len() > 128
            || data["expected_parameter_count"]
                .as_u64()
                .is_none_or(|n| n == 0)
        {
            return Err(
                "Explicit bounded model name and positive expected parameter count required".into(),
            );
        }
        for (k, min, max) in [
            ("max_output_tokens", 1, 200),
            ("max_input_tokens", 1, 32768),
            ("max_output_bytes", 1, 1 << 20),
            ("max_line_bytes", 1024, 8 << 20),
            ("max_prompt_bytes", 1, 4 << 20),
        ] {
            if data[k].as_u64().is_none_or(|v| v < min || v > max) {
                return Err(format!("Configured model {k} is outside its bound"));
            }
        }
        if data["max_output_bytes"].as_u64() > data["max_line_bytes"].as_u64() {
            return Err("Output byte bound exceeds frame bound".into());
        }
        for k in [
            "max_call_seconds",
            "startup_timeout_seconds",
            "cancel_grace_seconds",
            "stop_timeout_seconds",
            "count_timeout_seconds",
        ] {
            if data[k]
                .as_f64()
                .is_none_or(|v| !v.is_finite() || v <= 0.0 || v > 86400.0)
            {
                return Err(format!("Configured model {k} is invalid"));
            }
        }
        if data["worker_args"].as_array().is_none_or(|a| {
            a.len() > 128
                || a.iter().any(|v| {
                    v.as_str()
                        .is_none_or(|s| s.len() > 32768 || s.contains('\0'))
                })
        }) || data["env"].as_object().is_none_or(|m| {
            m.len() > 128
                || m.iter().any(|(k, v)| {
                    k.is_empty()
                        || k.contains(['=', '\0'])
                        || v.as_str()
                            .is_none_or(|s| s.len() > 32768 || s.contains('\0'))
                })
        }) {
            return Err("Configured model arguments/environment exceed bounds".into());
        }
        let p = &data["preflight"];
        if p.as_object().is_none_or(|m| m.len() != 2)
            || ["max_used_mib", "max_util_pct"]
                .iter()
                .any(|k| p[*k].as_u64().is_none())
        {
            return Err(
                "Product model requires explicit max_used_mib/max_util_pct preflight thresholds"
                    .into(),
            );
        }
        for k in ["model_path", "python_executable", "worker_script"] {
            let path = Path::new(data[k].as_str().unwrap());
            if !path.is_absolute() || !path.exists() {
                return Err(format!(
                    "Configured model {k} is not an existing absolute path"
                ));
            }
        }
        let model_path = Path::new(data["model_path"].as_str().unwrap());
        let cfg: Value =
            serde_json::from_slice(&bounded_file(&model_path.join("config.json"), 1 << 20)?)
                .map_err(|_| "Unreadable model architecture declaration")?;
        let architecture = cfg["architectures"]
            .as_array()
            .and_then(|a| a.first())
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .ok_or("Model declares no architecture")?;
        let expected = json!({"architecture":architecture,"model_type":cfg["model_type"].as_str(),"model_path":fs::canonicalize(model_path).map_err(|e|e.to_string())?,"parameter_count":data["expected_parameter_count"]});
        Ok(Self { data, expected })
    }
    pub fn name(&self) -> &str {
        self.data["model_name"].as_str().unwrap()
    }
    pub fn output_tokens(&self) -> u32 {
        self.number("max_output_tokens") as u32
    }
    pub fn context_tokens(&self) -> u32 {
        self.number("max_input_tokens") as u32
    }
    fn number(&self, k: &str) -> u64 {
        self.data[k].as_u64().unwrap()
    }
    fn seconds(&self, k: &str) -> f64 {
        self.data[k].as_f64().unwrap()
    }
    fn text(&self, k: &str) -> &str {
        self.data[k].as_str().unwrap()
    }
}
struct WriteMessage {
    bytes: Vec<u8>,
    answer: mpsc::SyncSender<Result<()>>,
}
struct Process {
    child: Child,
    input: Option<mpsc::SyncSender<WriteMessage>>,
    output: Option<mpsc::Receiver<Result<Value>>>,
    threads: Vec<JoinHandle<()>>,
    stop: Arc<AtomicBool>,
    pid: u32,
    failed: bool,
}
fn frame(reader: &mut impl BufRead, limit: usize) -> Result<Option<Value>> {
    let mut line = vec![];
    reader
        .take(limit as u64 + 1)
        .read_until(b'\n', &mut line)
        .map_err(|_| "Model output read failed")?;
    if line.is_empty() {
        return Ok(None);
    }
    if line.len() > limit || !line.ends_with(b"\n") {
        return Err("Model frame exceeds bound or ended without newline".into());
    }
    let v: Value = serde_json::from_slice(&line).map_err(|_| "Model frame is malformed JSON")?;
    if !v.is_object() || v["event"].as_str().is_none() {
        return Err("Model frame has no event envelope".into());
    }
    Ok(Some(v))
}
fn hidden(c: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        c.creation_flags(0x08000000);
    }
}
fn remaining(deadline: Instant) -> Result<Duration> {
    deadline
        .checked_duration_since(Instant::now())
        .filter(|d| !d.is_zero())
        .ok_or_else(|| "Model deadline exceeded".into())
}
fn duration(seconds: f64) -> Result<Duration> {
    if !seconds.is_finite() || seconds <= 0.0 || seconds > 86400.0 {
        return Err("Invalid model deadline".into());
    }
    Ok(Duration::from_secs_f64(seconds))
}
impl Process {
    fn spawn(cfg: &LocalConfig, stderr_path: &Path) -> Result<Self> {
        let stderr = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(stderr_path)
            .map_err(|e| e.to_string())?;
        let mut c = Command::new(cfg.text("python_executable"));
        c.args(["-X", "utf8", "-u", cfg.text("worker_script")]);
        for arg in cfg.data["worker_args"].as_array().unwrap() {
            c.arg(arg.as_str().unwrap());
        }
        c.args([
            "--model-path",
            cfg.text("model_path"),
            "--device",
            cfg.text("device"),
            "--dtype",
            cfg.text("dtype"),
            "--attn",
            cfg.text("attn"),
            "--max-new-tokens-cap",
            &cfg.output_tokens().to_string(),
            "--max-input-tokens-cap",
            &cfg.context_tokens().to_string(),
        ]);
        for (k, v) in cfg.data["env"].as_object().unwrap() {
            c.env(k, v.as_str().unwrap());
        }
        // These offline safeguards cannot be overridden by saved environment.
        c.env("HF_HUB_OFFLINE", "1")
            .env("TRANSFORMERS_OFFLINE", "1")
            .env("PYTHONUTF8", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        hidden(&mut c);
        crate::filter_designer_service::process::remove_withheld(&mut c);
        let mut child = c
            .spawn()
            .map_err(|_| "Configured model worker could not be started")?;
        let pid = child.id();
        let stdout = child.stdout.take().unwrap();
        let mut stdin = child.stdin.take().unwrap();
        let mut error = child.stderr.take().unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let reader_stop = stop.clone();
        let writer_stop = stop.clone();
        let (tx, rx) = mpsc::sync_channel(8);
        let (itx, irx) = mpsc::sync_channel::<WriteMessage>(1);
        let limit = cfg.number("max_line_bytes") as usize;
        let reader = thread::spawn(move || {
            let mut reader = BufReader::new(stdout);
            loop {
                let message = match frame(&mut reader, limit) {
                    Ok(Some(v)) => Ok(v),
                    Ok(None) => Err("Model worker output closed".into()),
                    Err(e) => Err(e),
                };
                let terminal = message.is_err();
                let mut pending = message;
                loop {
                    match tx.try_send(pending) {
                        Ok(()) => break,
                        Err(mpsc::TrySendError::Disconnected(_)) => return,
                        Err(mpsc::TrySendError::Full(v)) => pending = v,
                    }
                    if reader_stop.load(Ordering::Acquire) {
                        return;
                    }
                    thread::sleep(Duration::from_millis(5));
                }
                if terminal {
                    return;
                }
            }
        });
        let writer = thread::spawn(move || {
            while let Ok(message) = irx.recv() {
                if writer_stop.load(Ordering::Acquire) {
                    break;
                }
                let answer = stdin
                    .write_all(&message.bytes)
                    .and_then(|_| stdin.flush())
                    .map_err(|_| "Model request pipe write failed".into());
                let failed = answer.is_err();
                let _ = message.answer.try_send(answer);
                if failed {
                    break;
                }
            }
        });
        let errors = thread::spawn(move || {
            let mut file = stderr;
            let mut remaining = 8 * 1024 * 1024usize;
            let mut buf = [0u8; 8192];
            while let Ok(n) = error.read(&mut buf) {
                if n == 0 {
                    break;
                }
                let saved = n.min(remaining);
                if saved > 0 {
                    if file.write_all(&buf[..saved]).is_err() {
                        remaining = 0;
                    } else {
                        remaining -= saved;
                    }
                }
            }
            let _ = file.sync_all();
        });
        Ok(Self {
            child,
            input: Some(itx),
            output: Some(rx),
            threads: vec![reader, writer, errors],
            stop,
            pid,
            failed: false,
        })
    }
    fn send(&mut self, v: &Value, deadline: Instant, stop: &AtomicBool) -> Result<()> {
        let mut bytes = serde_json::to_vec(v).map_err(|e| e.to_string())?;
        bytes.push(b'\n');
        if bytes.len() > 8 * 1024 * 1024 {
            return Err("Model outgoing frame exceeds bound".into());
        }
        let (tx, rx) = mpsc::sync_channel(1);
        self.input
            .as_ref()
            .ok_or("Model input closed")?
            .try_send(WriteMessage { bytes, answer: tx })
            .map_err(|_| "Model input queue unavailable")?;
        loop {
            if stop.load(Ordering::Acquire) {
                return Err("Discovery stop requested during model write".into());
            }
            match rx.recv_timeout(remaining(deadline)?.min(Duration::from_millis(50))) {
                Ok(answer) => return answer,
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(_) => return Err("Model request writer closed".into()),
            }
        }
    }
    fn receive(
        &mut self,
        id: &str,
        want: &str,
        deadline: Instant,
        stop: &AtomicBool,
        startup: bool,
    ) -> Result<Value> {
        let mut stale = 0;
        loop {
            if stop.load(Ordering::Acquire) {
                return Err("Discovery stop requested".into());
            }
            let slice = remaining(deadline)?.min(Duration::from_millis(50));
            let event = match self
                .output
                .as_ref()
                .ok_or("Model output closed")?
                .recv_timeout(slice)
            {
                Ok(v) => v?,
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(_) => return Err("Model output queue closed".into()),
            };
            if !(startup && event["event"] == "ready") && event["id"].as_str() != Some(id) {
                stale += 1;
                if stale > 64 {
                    return Err("Model stale event bound exceeded".into());
                }
                continue;
            }
            if event["event"] == "error" {
                return Err(format!(
                    "Model worker error {}",
                    event["code"].as_str().unwrap_or("unspecified")
                ));
            }
            if event["event"] != want {
                return Err("Unexpected model event for current request".into());
            }
            return Ok(event);
        }
    }
    fn close(&mut self, seconds: f64) -> Value {
        let started = Instant::now();
        let deadline = started + Duration::from_secs_f64(seconds.clamp(0.1, 86400.0));
        let stop = AtomicBool::new(false);
        let mut acknowledged = false;
        if !self.failed && self.child.try_wait().ok().flatten().is_none() {
            acknowledged = self
                .send(
                    &json!({"op":"shutdown","id":"rust-provider-shutdown"}),
                    deadline,
                    &stop,
                )
                .and_then(|_| self.receive("rust-provider-shutdown", "bye", deadline, &stop, false))
                .is_ok();
        }
        self.input.take();
        let mut exit = None;
        let mut forced = self.failed;
        if forced {
            let _ = self.child.kill();
        }
        loop {
            match self.child.try_wait() {
                Ok(Some(e)) => {
                    exit = Some(e);
                    break;
                }
                Err(_) => break,
                _ => {}
            }
            if Instant::now() >= deadline {
                forced = true;
                let _ = self.child.kill();
                break;
            }
            thread::sleep(Duration::from_millis(10));
        }
        if forced {
            let reap_until = Instant::now() + Duration::from_secs(5);
            while Instant::now() < reap_until {
                if let Ok(Some(e)) = self.child.try_wait() {
                    exit = Some(e);
                    break;
                }
                thread::sleep(Duration::from_millis(10));
            }
        }
        self.stop.store(true, Ordering::Release);
        self.output.take();
        let pipe_until = Instant::now() + Duration::from_secs(2);
        while self.threads.iter().any(|t| !t.is_finished()) && Instant::now() < pipe_until {
            thread::sleep(Duration::from_millis(5));
        }
        let threads_joined = self.threads.iter().all(JoinHandle::is_finished);
        let mut join_errors = 0;
        let mut unfinished = vec![];
        for handle in self.threads.drain(..) {
            if handle.is_finished() {
                if handle.join().is_err() {
                    join_errors += 1;
                }
            } else {
                unfinished.push(handle);
            }
        }
        self.threads = unfinished;
        json!({"pid":self.pid,"shutdown_acknowledged":acknowledged,"forced_leaf_termination":forced,"process_reaped":exit.is_some(),"exit_code":exit.and_then(|e|e.code()),"pipe_threads_joined":threads_joined,"thread_join_errors":join_errors,"cleanup_verified":exit.is_some()&&threads_joined&&join_errors==0,"elapsed_seconds":started.elapsed().as_secs_f64(),"scope":"owned configured model child and pipe threads; no GPU-memory cleanup inference"})
    }
}
pub struct LocalModel {
    config: LocalConfig,
    stderr_path: PathBuf,
    process: Option<Process>,
    identity: Option<Value>,
    closed: Option<Value>,
    ids: BTreeSet<String>,
}
impl LocalModel {
    pub fn new(config: LocalConfig, stderr_path: PathBuf) -> Self {
        Self {
            config,
            stderr_path,
            process: None,
            identity: None,
            closed: None,
            ids: BTreeSet::new(),
        }
    }
    fn reserve(&mut self, id: &str) -> Result<()> {
        if !metaclaw_ado::identifier(id) || self.ids.len() >= 65536 || !self.ids.insert(id.into()) {
            return Err("Model request identity is invalid, reused or exceeds bound".into());
        }
        Ok(())
    }
    fn preflight(&self) -> Result<Value> {
        let mut c = Command::new("nvidia-smi");
        c.args([
            "--query-gpu=memory.total,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
        hidden(&mut c);
        crate::filter_designer_service::process::remove_withheld(&mut c);
        let mut child = c.spawn().map_err(|_| "Model GPU preflight unavailable")?;
        let stdout = child.stdout.take().unwrap();
        let reader = thread::spawn(move || {
            let mut raw = vec![];
            let result = stdout.take(65537).read_to_end(&mut raw);
            (result, raw)
        });
        let until = Instant::now() + Duration::from_secs(20);
        let success = loop {
            if let Some(e) = child.try_wait().map_err(|e| e.to_string())? {
                break e.success();
            }
            if Instant::now() >= until {
                let _ = child.kill();
                let _ = child.wait();
                break false;
            }
            thread::sleep(Duration::from_millis(10));
        };
        let (read, raw) = reader
            .join()
            .map_err(|_| "Model GPU preflight reader failed")?;
        if !success || read.is_err() || raw.len() > 65536 {
            return Err("Model GPU preflight failed or exceeded bound".into());
        }
        let text = String::from_utf8(raw).map_err(|_| "Model GPU preflight is not UTF-8")?;
        let fields: Vec<_> = text
            .lines()
            .next()
            .unwrap_or("")
            .split(',')
            .map(str::trim)
            .map(str::parse::<u64>)
            .collect();
        if fields.len() != 3 || fields.iter().any(std::result::Result::is_err) {
            return Err("Model GPU preflight is incomplete".into());
        }
        let used = *fields[1].as_ref().unwrap();
        let util = *fields[2].as_ref().unwrap();
        if used
            > self.config.data["preflight"]["max_used_mib"]
                .as_u64()
                .unwrap()
            || util
                > self.config.data["preflight"]["max_util_pct"]
                    .as_u64()
                    .unwrap()
        {
            return Err("Configured model GPU preflight thresholds refused current load".into());
        }
        Ok(json!({"source":"nvidia-smi","used_mib":used,"util_pct":util,"passed":true}))
    }
    fn bind(&self, ready: &Value, pid: u32) -> Result<()> {
        let observed = ready["model_path"]
            .as_str()
            .and_then(|p| fs::canonicalize(p).ok());
        let expected: PathBuf = serde_json::from_value(self.config.expected["model_path"].clone())
            .map_err(|_| "Model path identity invalid")?;
        if ready["architecture"] != self.config.expected["architecture"]
            || (!self.config.expected["model_type"].is_null()
                && ready["model_type"] != self.config.expected["model_type"])
            || ready["parameter_count"] != self.config.expected["parameter_count"]
            || observed.as_ref() != Some(&expected)
            || ready["pid"].as_u64() != Some(u64::from(pid))
        {
            return Err("Configured model identity mismatch; owned worker will be closed".into());
        }
        Ok(())
    }
    fn fail_closed(&mut self, error: String) -> String {
        if let Some(p) = &mut self.process {
            p.failed = true;
        }
        let receipt = self.close();
        format!(
            "{error}; model cleanup_verified={}",
            receipt["cleanup_verified"]
        )
    }
}
impl ModelProvider for LocalModel {
    fn describe(&self) -> Value {
        json!({"name":self.config.name(),"engine":"configured_external_transformers_worker","rust_inference":false,"expected_parameter_count":self.config.expected["parameter_count"],"architecture":self.config.expected["architecture"],"bound":self.identity.is_some(),"observed":self.identity,"context_tokens":self.config.context_tokens(),"output_tokens":self.config.output_tokens()})
    }
    fn warm(&mut self, id: &str, seconds: f64, stop: &AtomicBool) -> Result<Value> {
        self.reserve(id)?;
        if self.process.is_some() {
            return Err("Configured model already owns a process".into());
        }
        let started = Instant::now();
        let deadline =
            started + duration(seconds.min(self.config.seconds("startup_timeout_seconds")))?;
        let preflight = self.preflight()?;
        if stop.load(Ordering::Acquire) {
            return Err("Discovery stop requested before model spawn".into());
        }
        remaining(deadline)?;
        let p = Process::spawn(&self.config, &self.stderr_path)?;
        let pid = p.pid;
        self.process = Some(p);
        let ready = self
            .process
            .as_mut()
            .unwrap()
            .receive(id, "ready", deadline, stop, true);
        let ready = match ready.and_then(|r| {
            self.bind(&r, pid)?;
            Ok(r)
        }) {
            Ok(r) => r,
            Err(e) => return Err(self.fail_closed(e)),
        };
        self.identity = Some(ready.clone());
        Ok(
            json!({"request_id":id,"ready":ready,"preflight":preflight,"elapsed_seconds":started.elapsed().as_secs_f64()}),
        )
    }
    fn count_prompt(
        &mut self,
        id: &str,
        system: &str,
        user: &str,
        seconds: f64,
        stop: &AtomicBool,
    ) -> Result<u32> {
        self.reserve(id)?;
        if system.len() + user.len() > self.config.number("max_prompt_bytes") as usize {
            return Err("Model prompt exceeds configured byte bound".into());
        }
        let deadline =
            Instant::now() + duration(seconds.min(self.config.seconds("count_timeout_seconds")))?;
        let p = self.process.as_mut().ok_or("Model is not warm")?;
        let result=p.send(&json!({"op":"count","id":id,"messages":[{"role":"system","content":system},{"role":"user","content":user}]}),deadline,stop).and_then(|_|p.receive(id,"count",deadline,stop,false));
        match result {
            Ok(v) if v["framed"] == true => v["tokens"]
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or("Invalid framed model token count".into()),
            Ok(_) => Err(self.fail_closed("Unframed count response refused".into())),
            Err(e) => Err(self.fail_closed(e)),
        }
    }
    fn select(
        &mut self,
        id: &str,
        r: &ModelRequest,
        seconds: f64,
        stop: &AtomicBool,
    ) -> Result<ModelReply> {
        self.reserve(id)?;
        if r.system.trim().is_empty()
            || r.user.trim().is_empty()
            || r.system.len() + r.user.len() > self.config.number("max_prompt_bytes") as usize
            || r.output_tokens == 0
            || r.output_tokens > self.config.output_tokens()
            || r.context_tokens == 0
            || r.context_tokens > self.config.context_tokens()
        {
            return Err("Model selection request exceeds configured bounds".into());
        }
        let started = Instant::now();
        let deadline = started + duration(seconds.min(self.config.seconds("max_call_seconds")))?;
        let p = self.process.as_mut().ok_or("Model is not warm")?;
        let answer=p.send(&json!({"op":"generate","id":id,"messages":[{"role":"system","content":r.system},{"role":"user","content":r.user}],"max_new_tokens":r.output_tokens,"max_input_tokens":r.context_tokens,"seed":r.seed}),deadline,stop).and_then(|_|p.receive(id,"result",deadline,stop,false));
        let value = match answer {
            Ok(v) => v,
            Err(e) => {
                let cancel_deadline = Instant::now()
                    + Duration::from_secs_f64(self.config.seconds("cancel_grace_seconds"));
                let clean = AtomicBool::new(false);
                let acknowledged = p
                    .send(&json!({"op":"cancel","id":id}), cancel_deadline, &clean)
                    .and_then(|_| p.receive(id, "cancelled", cancel_deadline, &clean, false))
                    .is_ok();
                if !acknowledged {
                    return Err(self.fail_closed(e));
                }
                return Err(format!("{e}; model cancellation acknowledged"));
            }
        };
        let text = value["text"]
            .as_str()
            .filter(|s| s.len() <= self.config.number("max_output_bytes") as usize)
            .ok_or("Model response text exceeds configured bound")?;
        let prompt_tokens = value["input_tokens"]
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .ok_or("Missing model input token receipt")?;
        let output_tokens = value["output_tokens"]
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .ok_or("Missing model output token receipt")?;
        if prompt_tokens > r.context_tokens || output_tokens > r.output_tokens {
            return Err(self.fail_closed("Model token receipt exceeds charged request".into()));
        }
        Ok(ModelReply {
            content: text.into(),
            done_reason: if value["finish_reason"] == "eos" {
                "stop".into()
            } else {
                value["finish_reason"].as_str().unwrap_or("unknown").into()
            },
            model: self.config.name().into(),
            elapsed_seconds: started.elapsed().as_secs_f64(),
            prompt_tokens,
            output_tokens,
            receipt: value,
        })
    }
    fn close(&mut self) -> Value {
        if let Some(mut p) = self.process.take() {
            let receipt = p.close(self.config.seconds("stop_timeout_seconds"));
            if receipt["cleanup_verified"] != true {
                self.process = Some(p);
            }
            self.closed = Some(receipt.clone());
            receipt
        } else {
            self.closed.clone().unwrap_or_else(
                || json!({"status":"not_running","cleanup_verified":true,"process_reaped":false}),
            )
        }
    }
}
impl Drop for LocalModel {
    fn drop(&mut self) {
        if let Some(p) = &mut self.process {
            let _ = p.child.kill();
            p.stop.store(true, Ordering::Release);
        } /* Explicit close receipt, never Drop, establishes cleanup. */
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;
    static SERIAL: AtomicU64 = AtomicU64::new(0);
    const SCRIPT: &str = r#"
import json,os,sys,time
mode=os.environ['SOFTWARE_MODEL_MODE']
path=sys.argv[sys.argv.index('--model-path')+1]
def out(v): print(json.dumps(v),flush=True)
out(dict(event='ready',model_path=path,architecture='SoftwareFixture',model_type='fixture',parameter_count=2 if mode=='identity' else 1,pid=os.getpid()))
if mode=='never_read':
    time.sleep(20);sys.exit(0)
for line in sys.stdin:
    req=json.loads(line);op=req['op'];rid=req['id']
    if op=='shutdown': out(dict(event='bye',id=rid));break
    if op=='cancel': out(dict(event='cancelled',id=rid));continue
    if op=='count': out(dict(event='count',id=rid,tokens=17,framed=True));continue
    if op=='generate':
        if mode=='cancel': continue
        if mode=='malformed': print('invalid',flush=True);continue
        if mode=='oversized': print('x'*300000,flush=True);continue
        out(dict(event='result',id='stale-request',text='must not be accepted'))
        out(dict(event='result',id=rid,text='{"experiment_id":"legal","evidence_refs":["r1"],"explanation":"Measured response motivates this edit"}',input_tokens=17,output_tokens=24,finish_reason='eos',generate_s=.001))
"#;
    fn fixture(mode: &str) -> (PathBuf, LocalModel) {
        let repo = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf();
        let root = repo.join("tmp/ado-provider-tests").join(format!(
            "{mode}-{}-{}",
            std::process::id(),
            SERIAL.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(root.join("model")).unwrap();
        let python = std::env::var_os("METACLAW_TEST_PYTHON")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                PathBuf::from(std::env::var_os("USERPROFILE").unwrap())
                    .join("anaconda3/envs/metaclawsim/python.exe")
            });
        assert!(
            python.is_file(),
            "Set METACLAW_TEST_PYTHON to the configured CPython fixture interpreter"
        );
        fs::write(
            root.join("model/config.json"),
            br#"{"architectures":["SoftwareFixture"],"model_type":"fixture"}"#,
        )
        .unwrap();
        fs::write(root.join("worker.py"), SCRIPT).unwrap();
        let config=LocalConfig::from_model(json!({"model_name":"software-fixture","model_path":root.join("model"),"python_executable":python,"worker_script":root.join("worker.py"),"expected_parameter_count":1,"preflight":{"max_used_mib":0,"max_util_pct":0},"env":{"SOFTWARE_MODEL_MODE":mode},"max_call_seconds":2.0,"cancel_grace_seconds":0.2,"stop_timeout_seconds":0.2})).unwrap();
        let model = LocalModel::new(config, root.join("stderr.log"));
        (root, model)
    }
    fn warm_fixture(m: &mut LocalModel) -> Result<()> {
        // Test-only software protocol injection: never calls warm/preflight,
        // imports Transformers, attaches a GPU or fabricates product readiness.
        let p = Process::spawn(&m.config, &m.stderr_path)?;
        let pid = p.pid;
        m.process = Some(p);
        let ready = m.process.as_mut().unwrap().receive(
            "fixture-ready",
            "ready",
            Instant::now() + Duration::from_secs(5),
            &AtomicBool::new(false),
            true,
        )?;
        m.bind(&ready, pid)?;
        m.identity = Some(ready);
        Ok(())
    }
    fn cleanup(root: PathBuf) {
        let approved = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("tmp/ado-provider-tests")
            .canonicalize()
            .unwrap();
        let resolved = root.canonicalize().unwrap();
        assert!(resolved.starts_with(&approved) && resolved != approved);
        fs::remove_dir_all(resolved).unwrap();
    }
    fn request() -> ModelRequest {
        ModelRequest {
            system: "Software protocol fixture".into(),
            user: "Choose the listed legal edit".into(),
            seed: 42,
            output_tokens: 200,
            context_tokens: 4096,
        }
    }
    #[test]
    fn software_child_identity_framed_count_stale_reply_and_explicit_reap() {
        let (root, mut model) = fixture("normal");
        warm_fixture(&mut model).unwrap();
        let stop = AtomicBool::new(false);
        assert_eq!(
            model
                .count_prompt("count-1", "system", "user", 1.0, &stop)
                .unwrap(),
            17
        );
        let reply = model.select("select-1", &request(), 1.0, &stop).unwrap();
        assert_eq!(reply.done_reason, "stop");
        assert!(reply.content.contains("Measured response"));
        assert!(model.select("select-1", &request(), 1.0, &stop).is_err());
        let receipt = model.close();
        assert_eq!(receipt["cleanup_verified"], true);
        assert_eq!(receipt["shutdown_acknowledged"], true);
        assert_eq!(receipt["process_reaped"], true);
        cleanup(root);
    }
    #[test]
    fn software_identity_mismatch_and_broken_frames_never_return_selection() {
        for mode in ["identity", "malformed", "oversized"] {
            let (root, mut model) = fixture(mode);
            let warm = warm_fixture(&mut model);
            if mode == "identity" {
                assert!(warm.is_err());
                model.process.as_mut().unwrap().failed = true;
            } else {
                warm.unwrap();
                assert!(
                    model
                        .select("select-1", &request(), 0.5, &AtomicBool::new(false))
                        .is_err()
                );
            }
            assert_eq!(model.close()["cleanup_verified"], true);
            cleanup(root);
        }
    }
    #[test]
    fn software_cooperative_cancel_and_stop_during_blocked_pipe_write_are_bounded() {
        let (root, mut model) = fixture("cancel");
        warm_fixture(&mut model).unwrap();
        let error = model
            .select("select-1", &request(), 0.05, &AtomicBool::new(false))
            .unwrap_err();
        assert!(error.contains("cancellation acknowledged"));
        assert_eq!(model.close()["cleanup_verified"], true);
        cleanup(root);
        let (root, mut model) = fixture("never_read");
        warm_fixture(&mut model).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let signal = stop.clone();
        let stopper = thread::spawn(move || {
            thread::sleep(Duration::from_millis(50));
            signal.store(true, Ordering::Release);
        });
        let started = Instant::now();
        let result = model.process.as_mut().unwrap().send(
            &json!({"op":"generate","payload":"x".repeat(1024*1024)}),
            Instant::now() + Duration::from_secs(20),
            &stop,
        );
        assert!(result.is_err());
        assert!(started.elapsed() < Duration::from_secs(2));
        stopper.join().unwrap();
        model.process.as_mut().unwrap().failed = true;
        assert_eq!(model.close()["cleanup_verified"], true);
        cleanup(root);
    }
    #[test]
    fn framing_stops_newline_free_output_at_the_bound() {
        let mut endless = BufReader::new(std::io::repeat(b'x'));
        assert!(frame(&mut endless, 1024).is_err());
        assert!(frame(&mut std::io::Cursor::new(b"{\"event\":\"result\"}"), 1024).is_err());
    }
}
