//! JSONL bridge for the installed native Rust worker. Downloads are part of
//! delivery: a remote completion is never emitted locally before its files.
use crate::{
    Error, preset,
    transport::{Connection, WorkerChannel, WorkerSpec},
};
use serde_json::{Value, json};
use std::{
    collections::VecDeque,
    fs,
    io::{BufRead, Read, Write},
    path::{Path, PathBuf},
    sync::mpsc,
    time::{Duration, Instant},
};

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub schema: String,
    pub preset_store: PathBuf,
    pub preset_id: String,
    pub known_hosts: Option<PathBuf>,
    pub remote_slot: String,
    pub remote_session: String,
    pub local_outputs_root: PathBuf,
    pub startup_timeout_s: u64,
    pub request_timeout_s: u64,
    pub idle_timeout_s: u64,
    pub close_timeout_s: u64,
    pub transfer_timeout_s: u64,
    pub max_artifact_bytes: u64,
    #[serde(default)]
    pub worker_profile: WorkerProfile,
}
#[derive(Default, Clone, Copy, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkerProfile {
    #[default]
    FrozenCopper,
    GeneralPecDirect,
    GeneralPecModes,
}
impl WorkerProfile {
    fn schema(self) -> &'static str {
        match self {
            Self::FrozenCopper => "metaclaw.rust-harp-worker/1",
            Self::GeneralPecDirect | Self::GeneralPecModes => "metaclaw.rust-scene-worker/1",
        }
    }
    fn admits(self, request: &Value) -> bool {
        request["model"].is_object()
            && match self {
                Self::FrozenCopper => matches!(
                    request["design_id"].as_str(),
                    Some("D0" | "C01" | "C07" | "C03" | "C12" | "C18")
                ),
                Self::GeneralPecDirect | Self::GeneralPecModes => {
                    request["design_id"] == "scene"
                        && request["model"]["solver"] == "harp_v1"
                        && request["model"]["scene"].is_object()
                        && request["model"]["candidate"].is_object()
                        && request["model"]["settings"].is_object()
                }
            }
    }
}
impl Config {
    pub fn load(path: &Path) -> Result<Self, Error> {
        let mut bytes = Vec::new();
        fs::File::open(path)
            .map_err(|_| Error::InvalidRequest)?
            .take(65537)
            .read_to_end(&mut bytes)
            .map_err(|_| Error::InvalidRequest)?;
        if bytes.len() > 65536 {
            return Err(Error::InvalidRequest);
        }
        let value: Self = serde_json::from_slice(&bytes).map_err(|_| Error::InvalidRequest)?;
        value.validate()?;
        Ok(value)
    }
    fn validate(&self) -> Result<(), Error> {
        if self.schema != "metaclaw.rust-ssh-proxy/1"
            || !self.preset_store.is_absolute()
            || !self.local_outputs_root.is_absolute()
            || self
                .known_hosts
                .as_ref()
                .is_some_and(|path| !path.is_absolute())
            || !self.remote_slot.starts_with('/')
            || self.remote_slot.ends_with('/')
            || !self
                .remote_slot
                .split('/')
                .all(|p| p.is_empty() || safe_id(p))
            || !self
                .remote_session
                .strip_prefix(&format!("{}/sessions/", self.remote_slot))
                .is_some_and(safe_id)
            || !(1..=60).contains(&self.startup_timeout_s)
            || !(1..=3600).contains(&self.request_timeout_s)
            || !(1..=86400).contains(&self.idle_timeout_s)
            || !(1..=120).contains(&self.close_timeout_s)
            || !(1..=600).contains(&self.transfer_timeout_s)
            || self.max_artifact_bytes == 0
            || self.max_artifact_bytes > 2 * 1024 * 1024 * 1024
        {
            return Err(Error::InvalidRequest);
        }
        Ok(())
    }
    fn worker(&self) -> WorkerSpec {
        if self.worker_profile != WorkerProfile::FrozenCopper {
            let modes = self.worker_profile == WorkerProfile::GeneralPecModes;
            let mut arguments = vec![
                format!("{}/kernels/metaclaw_harp_device.ptx", self.remote_slot),
                self.remote_session.clone(),
                "0".into(),
            ];
            if modes {
                arguments.extend([
                    format!("{}/kernels/metaclaw_harp_local.ptx", self.remote_slot),
                    format!("{}/kernels/metaclaw_harp_hybrid.ptx", self.remote_slot),
                ]);
            }
            return WorkerSpec {
                executable: format!(
                    "{}/bin/{}",
                    self.remote_slot,
                    if modes {
                        "metaclaw-scene-modes-worker"
                    } else {
                        "metaclaw-scene-worker"
                    }
                ),
                arguments,
            };
        }
        WorkerSpec {
            executable: format!("{}/bin/metaclaw-harp-worker", self.remote_slot),
            arguments: vec![
                format!("{}/profiles", self.remote_slot),
                format!("{}/kernels/metaclaw_harp_device.ptx", self.remote_slot),
                self.remote_session.clone(),
            ],
        }
    }
}
fn safe_id(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 96
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_-".contains(&b))
}
fn emit(value: &Value) -> Result<(), Error> {
    let mut out = std::io::stdout().lock();
    serde_json::to_writer(&mut out, value).map_err(|_| Error::ChannelFailed)?;
    out.write_all(b"\n")
        .and_then(|_| out.flush())
        .map_err(|_| Error::ChannelFailed)
}
fn save(path: &Path, value: &Value) -> Result<(), Error> {
    let mut out = fs::File::create_new(path).map_err(|_| Error::TransferFailed)?;
    serde_json::to_writer_pretty(&mut out, value).map_err(|_| Error::TransferFailed)?;
    out.write_all(b"\n")
        .and_then(|_| out.sync_all())
        .map_err(|_| Error::TransferFailed)
}

/// Pinned-key authenticated connection only; never launches a remote command.
pub fn check(config: &Config) -> Result<Value, Error> {
    let started = Instant::now();
    let preset = preset::load_preset(&config.preset_store, &config.preset_id)?;
    let trust_source = if preset.host_key.is_some() {
        "preset_pin"
    } else {
        "explicit_known_hosts"
    };
    let connection = Connection::connect_trusted(&preset, config.known_hosts.as_deref())?;
    connection.close()?;
    Ok(
        json!({"schema":"metaclaw.rust-ssh-check/1","authenticated":true,"saved_host_key_verified":true,"host_key_trust_source":trust_source,"credential_store_mutated":false,"remote_command_started":false,"numerical_job_started":false,"connection_closed":true,"elapsed_s":started.elapsed().as_secs_f64()}),
    )
}

/// Explicitly sanitized connection availability; never exposes address,
/// username, key bytes or credential contents.
pub fn preset_status(config: &Config) -> Result<Value, Error> {
    let preset = preset::load_preset(&config.preset_store, &config.preset_id)?;
    let metadata = preset.metadata();
    Ok(
        json!({"schema":"metaclaw.rust-ssh-preset-status/1","password_configured":metadata.password_configured,"host_key_trusted":metadata.host_key_trusted,"remote_command_started":false}),
    )
}

struct Active {
    id: String,
    model: Value,
    started: Instant,
    timing: RequestTiming,
}

#[derive(Clone, Copy, Debug, serde::Serialize)]
struct RequestTiming {
    execution_seconds: f64,
    delivery_allowance_seconds: u64,
    total_seconds: f64,
}
impl RequestTiming {
    fn admit(config: &Config, request: &Value) -> Result<Self, Error> {
        if config.worker_profile == WorkerProfile::FrozenCopper {
            return Ok(Self { execution_seconds: config.request_timeout_s as f64,
                delivery_allowance_seconds: 0, total_seconds: config.request_timeout_s as f64 });
        }
        let seconds = request["model"]["settings"]["seconds"].as_f64().ok_or(Error::InvalidRequest)?;
        if !seconds.is_finite() || seconds < 1. || seconds > config.request_timeout_s as f64 {
            return Err(Error::InvalidRequest);
        }
        Ok(Self { execution_seconds: seconds, delivery_allowance_seconds: config.transfer_timeout_s,
            total_seconds: seconds + config.transfer_timeout_s as f64 })
    }
    fn duration(self) -> Duration { Duration::from_secs_f64(self.total_seconds) }
    fn delivery_deadline(self, started: Instant, now: Instant, transfer_seconds: u64) -> Instant {
        (started + self.duration()).min(now + Duration::from_secs(transfer_seconds))
    }
}

pub fn run(config: &Config) -> Result<(), Error> {
    let started = Instant::now();
    let preset = preset::load_preset(&config.preset_store, &config.preset_id)?;
    let trust_source = if preset.host_key.is_some() {
        "preset_pin"
    } else {
        "explicit_known_hosts"
    };
    // A dedicated transfer connection cannot hold the worker channel's mutex.
    let connection = Connection::connect_trusted(&preset, config.known_hosts.as_deref())?;
    let mut transfer = Connection::connect_trusted(&preset, config.known_hosts.as_deref())?;
    drop(preset);
    fs::create_dir(&config.local_outputs_root).map_err(|_| Error::InvalidRequest)?;
    let local = fs::canonicalize(&config.local_outputs_root).map_err(|_| Error::InvalidRequest)?;
    save(
        &local.join("LAUNCH_ATTEMPT.json"),
        &json!({"schema":"metaclaw.rust-ssh-launch/1","remote_executable":config.worker().executable,"remote_session":config.remote_session,"authenticated":true,"completion":"pending","replay_allowed":false}),
    )?;
    let mut worker = match connection.start_worker(&config.worker()) {
        Ok(worker) => worker,
        Err(error) => {
            let receipt = json!({"event":"protocol_failure","stage":"remote_exec","reason":error.to_string(),"remote_completion_unknown":true,"cleanup_verified":false,"reconciliation_required":true,"replay_allowed":false});
            let _ = save(&local.join("TRANSPORT_FAILURE.json"), &receipt);
            let _ = emit(&receipt);
            let _ = transfer.close();
            return Err(error);
        }
    };
    let mut failure = FailureTrace { remote_failure: None, owner: json!({}) };
    let outcome = pump(
        config,
        &local,
        &mut worker,
        &mut transfer,
        started,
        trust_source,
        &mut failure,
    );
    if let Err(error) = outcome {
        let failure_diagnostics = worker.close_diagnostics();
        let cleanup = close_owned(&mut worker, Duration::from_secs(config.close_timeout_s));
        let cleanup_error = cleanup.as_ref().err().map(ToString::to_string);
        let receipt = json!({"event":"protocol_failure","reason":error.to_string(),
            "request_id":failure.owner["request_id"],"worker_identity":failure.owner["worker_identity"],
            "request_timing":failure.owner["request_timing"],"close_diagnostics":failure_diagnostics,
            "post_cleanup_diagnostics":worker.close_diagnostics(),
            "cleanup_verified":cleanup.is_ok(),"cleanup_error":cleanup_error,"cleanup":cleanup.ok(),
            "remote_completion_unknown":true,"original_remote_failure":failure.remote_failure,
            "result_admitted":false,"automatic_replay":false});
        let _ = save(&local.join("TRANSPORT_FAILURE.json"), &receipt);
        let _ = emit(&receipt);
    }
    let closed = transfer.close();
    outcome.and(closed)
}

/// What a failed session must still report: the request and worker that
/// owned the channel, and the remote failure retained before transport loss.
struct FailureTrace {
    remote_failure: Option<Value>,
    owner: Value,
}

fn pump(
    config: &Config,
    local: &Path,
    worker: &mut WorkerChannel,
    transfer: &mut Connection,
    started: Instant,
    trust_source: &str,
    failure: &mut FailureTrace,
) -> Result<(), Error> {
    let mut ready = worker.read_json(Duration::from_secs(config.startup_timeout_s), 1048576)?;
    if ready["event"] != "ready"
        || ready["numerical_runtime"] != "rust"
        || ready["schema"] != config.worker_profile.schema()
        || ready["pid"].as_u64().is_none()
        || (config.worker_profile == WorkerProfile::GeneralPecModes
            && ready["worker_profile"] != "general_pec_modes")
    {
        return Err(Error::OwnershipUnknown);
    }
    ready["transport"] = json!({"implementation":"native Rust SSH/libssh2","pid":std::process::id(),"startup_s":started.elapsed().as_secs_f64(),"saved_host_key_verified":true,"host_key_trust_source":trust_source,"local_outputs_root":local});
    save(&local.join("READY.json"), &ready)?;
    emit(&ready)?;
    failure.owner["worker_identity"] = ready.clone();
    let (tx, rx) = mpsc::sync_channel(8);
    std::thread::spawn(move || {
        let mut input = std::io::stdin().lock();
        loop {
            let mut line = Vec::new();
            let read = input
                .by_ref()
                .take(8 * 1024 * 1024 + 1)
                .read_until(b'\n', &mut line);
            match read {
                Ok(0) => break,
                Ok(_) if line.len() <= 8 * 1024 * 1024 && line.ends_with(b"\n") => {
                    if tx
                        .send(
                            serde_json::from_slice::<Value>(&line)
                                .map_err(|_| Error::InvalidRequest),
                        )
                        .is_err()
                    {
                        return;
                    }
                }
                _ => {
                    let _ = tx.send(Err(Error::InvalidRequest));
                    return;
                }
            }
        }
        let _ = tx.send(Ok(json!({"command":"input_eof"})));
    });
    let mut active: Option<Active> = None;
    let mut pending_cancels = VecDeque::new();
    let mut closing: Option<Instant> = None;
    let mut idle_close = false;
    let mut last_input = Instant::now();
    loop {
        if let Some(end) = closing
            && Instant::now() >= end
        {
            return Err(Error::CleanupUnconfirmed);
        }
        if let Some(work) = &active
            && work.started.elapsed() >= work.timing.duration() {
                return Err(Error::Deadline);
            }
        if let Ok(request) = rx.try_recv() {
            let request = request?;
            last_input = Instant::now();
            match request["command"].as_str() {
                Some("solve") if active.is_none() && closing.is_none() => {
                    let id = request["request_id"]
                        .as_str()
                        .filter(|s| safe_id(s))
                        .ok_or(Error::InvalidRequest)?;
                    if !config.worker_profile.admits(&request) {
                        return Err(Error::InvalidRequest);
                    }
                    let timing = RequestTiming::admit(config, &request)?;
                    save(&local.join(format!("REQUEST_TIMING-{id}.json")), &json!({
                        "request_id":id,"timing":timing,"execution_cap_seconds":config.request_timeout_s}))?;
                    failure.owner["request_id"] = json!(id);
                    failure.owner["request_timing"] = json!(timing);
                    active = Some(Active {
                        id: id.to_owned(),
                        model: request["model"].clone(),
                        started: Instant::now(),
                        timing,
                    });
                    worker.write_json(&request, Duration::from_secs(5))?;
                }
                Some("cancel") if closing.is_none() => {
                    if let Some(work) = &active {
                        send_cancel(worker, &mut pending_cancels, &work.id)?;
                    } else {
                        // Delivery has already completed. Never cancel a different
                        // future request, or turn an idle refusal into transport loss.
                        emit(&json!({"event":"cancel_requested","native_active":false,"disposition":"already_terminal"}))?;
                    }
                }
                Some("close" | "input_eof") if closing.is_none() => {
                    if let Some(work) = &active {
                        send_cancel(worker, &mut pending_cancels, &work.id)?;
                    }
                    worker.write_json(&json!({"command":"close"}), Duration::from_secs(5))?;
                    closing = Some(Instant::now() + Duration::from_secs(config.close_timeout_s));
                }
                Some("close" | "input_eof") if closing.is_some() => {}
                _ => return Err(Error::InvalidRequest),
            }
        }
        // An idle lease expiring is an owned close, not a failed numerical
        // request. Poll queued input first so an already queued solve wins.
        if idle_expired(active.is_some(), closing.is_some(), last_input.elapsed(), config.idle_timeout_s) {
            worker.write_json(&json!({"command":"close"}), Duration::from_secs(5))?;
            closing = Some(Instant::now() + Duration::from_secs(config.close_timeout_s));
            idle_close = true;
        }
        let mut event = match worker.read_json(Duration::from_millis(50), 8 * 1024 * 1024) {
            Ok(value) => value,
            Err(Error::Deadline) => continue,
            Err(error) => return Err(error),
        };
        match event["event"].as_str() {
            Some("result") => {
                let work = active.take().ok_or(Error::OwnershipUnknown)?;
                bind_result(&event["result"], &work.id)?;
                let deadline = work.timing.delivery_deadline(work.started, Instant::now(), config.transfer_timeout_s);
                let mut control = DeliveryControl {
                    worker,
                    input: &rx,
                    closing: &mut closing,
                    close_timeout: Duration::from_secs(config.close_timeout_s),
                    deadline,
                    cancel_after_completion: false,
                };
                deliver(config, local, transfer, &mut control, &work, &mut event)?;
                event["request_id"] = json!(work.id);
                last_input = Instant::now();
            }
            Some("closed") => {
                save(&local.join("REMOTE_CLOSED_EVENT.json"), &event)?;
                if closing.is_none()
                    || active.is_some()
                    || event["gpu_fence_verified"] != true
                    || event["owned_resources_released"] != true
                {
                    return Err(Error::CleanupUnconfirmed);
                }
                let exit = worker.close(Duration::from_secs(config.close_timeout_s))?;
                if exit != 0 {
                    return Err(Error::CleanupUnconfirmed);
                }
                event["transport"] = json!({"channel_exit_status":exit,"remote_worker_closed_receipt":true,"local_proxy_pid":std::process::id()});
                if idle_close {
                    event = idle_closed_event(event, &ready, config.idle_timeout_s)?;
                }
                save(&local.join("CLOSED.json"), &event)?;
                emit(&event)?;
                return Ok(());
            }
            Some("failed") => {
                let work = active.take().ok_or(Error::OwnershipUnknown)?;
                let retained = failed_envelope(config, &work.id, &work.model, &event)?;
                save(&local.join(format!("REMOTE_FAILED_EVENT-{}.json", work.id)), &retained)?;
                failure.remote_failure = Some(retained);
                if event["gpu_cleanup_verified"] != true {
                    return Err(Error::CleanupUnconfirmed);
                }
            }
            Some("preparing" | "progress") => {
                if active.as_ref().is_none_or(|v| event["request_id"] != v.id) {
                    return Err(Error::OwnershipUnknown);
                }
            }
            Some("cancel_requested" | "idle_or_foreign_cancel_refused") => {
                event = acknowledge_cancel(&mut pending_cancels, event)?;
            }
            _ => return Err(Error::ChannelFailed),
        }
        emit(&event)?;
        if matches!(event["event"].as_str(), Some("result" | "failed")) {
            failure.owner["request_id"] = Value::Null;
            failure.owner["request_timing"] = Value::Null;
        }
    }
}

fn idle_expired(active: bool, closing: bool, elapsed: Duration, timeout_s: u64) -> bool {
    !active && !closing && elapsed >= Duration::from_secs(timeout_s)
}

/// This proves the remote fence and channel exit only. The host must separately
/// reap this exact local proxy before admitting a clean terminal owner.
fn idle_closed_event(mut event: Value, ready: &Value, timeout_s: u64) -> Result<Value, Error> {
    if event["event"] != "closed" || event["gpu_fence_verified"] != true
        || event["owned_resources_released"] != true
        || event["transport"]["channel_exit_status"] != 0
        || event["transport"]["remote_worker_closed_receipt"] != true
        || event["transport"]["local_proxy_pid"] != ready["transport"]["pid"]
        || ready["transport"]["pid"].as_u64().is_none()
        || ready["pid"].as_u64().is_none()
    { return Err(Error::CleanupUnconfirmed); }
    event["closure_kind"] = json!("idle_timeout");
    event["idle_timeout_s"] = json!(timeout_s);
    event["worker_identity"] = ready.clone();
    event["automatic_replay"] = json!(false);
    Ok(event)
}

/// Keep the original native diagnostic before secondary close errors. Retention
/// confers neither a GPU fence nor a successful numerical result.
fn failed_envelope(config: &Config, id: &str, model: &Value, event: &Value) -> Result<Value, Error> {
    if !safe_id(id) || event["event"] != "failed" || event["request_id"] != id
        || serde_json::to_vec(event).map_err(|_|Error::InvalidRequest)?.len() > 1048576
        || event["failure_receipt"].as_str().is_some_and(|v| {
            if v == format!("{}/{id}/FAILED.json",config.remote_session) {return false;}
            let suffix=v.strip_prefix(&format!("{}/refusal-",config.remote_session))
                .and_then(|s|s.strip_suffix(&format!("-{id}.json")));
            !suffix.is_some_and(|s|s.len()==6&&s.bytes().all(|b|b.is_ascii_digit()))
        })
    { return Err(Error::OwnershipUnknown); }
    Ok(json!({"schema":"metaclaw.remote-failed-envelope/1","request_id":id,
        "remote_session":config.remote_session,"remote_executable":config.worker().executable,
        "input":model,"remote_event":event,"result_admitted":false,"gpu_fence_verified":false}))
}

fn send_cancel(
    worker: &mut WorkerChannel,
    pending: &mut VecDeque<String>,
    id: &str,
) -> Result<(), Error> {
    if !pending.iter().any(|value| value == id) {
        if pending.len() >= 8 {
            return Err(Error::OutputLimit);
        }
        worker.write_json(
            &json!({"command":"cancel","request_id":id}),
            Duration::from_secs(5),
        )?;
        pending.push_back(id.into());
    }
    Ok(())
}

/// A worker can finish between command transmission and cancellation handling.
/// This only acknowledges a recorded request; the result still determines whether
/// a solve was cancelled, completed, or failed. Unsolicited events stay errors.
fn acknowledge_cancel(pending: &mut VecDeque<String>, event: Value) -> Result<Value, Error> {
    let id = pending.pop_front().ok_or(Error::OwnershipUnknown)?;
    if event.get("request_id").is_some_and(|value| value != &id) {
        return Err(Error::OwnershipUnknown);
    }
    let accepted = match event["event"].as_str() {
        Some("cancel_requested") => true,
        Some("idle_or_foreign_cancel_refused") => false,
        _ => return Err(Error::ChannelFailed),
    };
    Ok(json!({"event":"cancel_requested","request_id":id,"native_accepted":accepted,"native_acknowledgement":event}))
}

fn bind_result(result: &Value, id: &str) -> Result<(), Error> {
    if result["native_run_id"] != id || result["gpu_fence_verified"] != true {
        return Err(Error::OwnershipUnknown);
    }
    match result["status"].as_str() {
        Some("completed") if result["fresh_solve_performed"] == true => {
            for (role, name) in [
                ("payload", "payload.npz"),
                ("native", "native.npz"),
                ("case", "case.json"),
                ("receipt", "RESULT.json"),
            ] {
                if result["artifacts"][role] != name {
                    return Err(Error::InvalidRequest);
                }
            }
        }
        Some("cancelled") if result["dynamic_state_reset"] == true => {}
        _ => return Err(Error::InvalidRequest),
    }
    Ok(())
}
fn read_json(path: &Path) -> Result<Value, Error> {
    let mut bytes = Vec::new();
    fs::File::open(path)
        .map_err(|_| Error::TransferFailed)?
        .take(8 * 1024 * 1024 + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| Error::TransferFailed)?;
    if bytes.len() > 8 * 1024 * 1024 {
        return Err(Error::OutputLimit);
    }
    serde_json::from_slice(&bytes).map_err(|_| Error::TransferFailed)
}
/// Fixed role roster only. A worker cannot turn qualification metadata into an
/// arbitrary local/remote path, or silently omit an executed reference.
fn mode_artifacts(result: &Value, current: &str) -> Result<Option<(String, Vec<String>)>, Error> {
    let Some(plan) = result.get("mode_plan") else {
        return Ok(None);
    };
    let origin = plan["qualification_origin"]["native_run_id"]
        .as_str()
        .filter(|id| safe_id(id))
        .ok_or(Error::InvalidRequest)?;
    if plan["qualification_origin"]["qualification_receipt"] != "QUALIFICATION.json"
        || plan["production_complete_cost_receipt"] != "MODE_COST.json"
        || plan["qualification"]["native_run_id"] != origin
        || plan["qualification"]["schema"] != "metaclaw.scene-local-qualification/1"
        || plan["qualification_reused"].as_bool() != Some(origin != current)
    {
        return Err(Error::OwnershipUnknown);
    }
    let rows = plan["qualification"]["complete_reference_trials"]
        .as_array()
        .filter(|v| v.len() <= 3)
        .ok_or(Error::InvalidRequest)?;
    let mut modes = std::collections::BTreeSet::new();
    let mut files = vec!["QUALIFICATION.json".into()];
    for row in rows {
        let mode = row["mode"]
            .as_str()
            .filter(|m| matches!(*m, "direct" | "hybrid" | "hybrid_response"))
            .ok_or(Error::InvalidRequest)?;
        if !modes.insert(mode) || row["native_run_id"] != format!("{origin}-q-{mode}") {
            return Err(Error::OwnershipUnknown);
        }
        for (role, name) in [
            ("native", "native.npz"),
            ("payload", "payload.npz"),
            ("receipt", "RESULT.json"),
        ] {
            let relative = format!("qualification-{mode}/{name}");
            if row["artifacts"][role] != relative {
                return Err(Error::InvalidRequest);
            }
            files.push(relative);
        }
    }
    Ok(Some((origin.into(), files)))
}
struct DeliveryControl<'a> {
    worker: &'a mut WorkerChannel,
    input: &'a mpsc::Receiver<Result<Value, Error>>,
    closing: &'a mut Option<Instant>,
    close_timeout: Duration,
    deadline: Instant,
    cancel_after_completion: bool,
}
impl DeliveryControl<'_> {
    fn remaining(&self) -> Result<Duration, Error> {
        self.deadline
            .min(self.closing.unwrap_or(self.deadline))
            .checked_duration_since(Instant::now())
            .filter(|v| !v.is_zero())
            .ok_or(Error::Deadline)
    }
    fn poll(&mut self) -> Result<(), Error> {
        self.remaining()?;
        if let Ok(request) = self.input.try_recv() {
            let request = request?;
            match request["command"].as_str() {
                Some("cancel") => {
                    self.cancel_after_completion = true;
                    // The fenced native result is already in hand. Finish its
                    // mandatory delivery and record the late request; there is
                    // no active numerical state left to cancel.
                }
                Some("close" | "input_eof") => {
                    if self.closing.is_none() {
                        self.worker.write_json(
                            &json!({"command":"close"}),
                            self.remaining()?.min(Duration::from_secs(5)),
                        )?;
                        *self.closing = Some(Instant::now() + self.close_timeout);
                    }
                }
                _ => return Err(Error::InvalidRequest),
            }
        }
        Ok(())
    }
}
fn deliver(
    config: &Config,
    local: &Path,
    transfer: &mut Connection,
    control: &mut DeliveryControl<'_>,
    work: &Active,
    event: &mut Value,
) -> Result<(), Error> {
    let download = Instant::now();
    let out = local.join(&work.id);
    fs::create_dir(&out).map_err(|_| Error::TransferFailed)?;
    let remote = format!("{}/{}", config.remote_session, work.id);
    let files: &[&str] = if event["result"]["status"] == "completed" {
        &[
            "payload.npz",
            "native.npz",
            "case.json",
            "RESULT.json",
            "DELIVERY.json",
        ]
    } else {
        &["case.json", "CANCELLED.json", "DELIVERY.json"]
    };
    let mut receipts = serde_json::Map::new();
    for name in files {
        let receipt = transfer.download_with(
            &format!("{remote}/{name}"),
            &out.join(name),
            config.max_artifact_bytes,
            control.remaining()?,
            || control.poll(),
        )?;
        receipts.insert(
            (*name).into(),
            serde_json::to_value(receipt).map_err(|_| Error::TransferFailed)?,
        );
    }
    // The independently saved delivery and model must belong to this exact
    // command. Do not replace either file with the protocol response.
    if read_json(&out.join("DELIVERY.json"))? != event["result"]
        || read_json(&out.join("case.json"))? != work.model
    {
        return Err(Error::OwnershipUnknown);
    }
    let receipt_name = if event["result"]["status"] == "completed" {
        "RESULT.json"
    } else {
        "CANCELLED.json"
    };
    let saved = read_json(&out.join(receipt_name))?;
    for (key, value) in saved.as_object().ok_or(Error::TransferFailed)? {
        if event["result"].get(key) != Some(value) {
            return Err(Error::OwnershipUnknown);
        }
    }
    let mut reused_origin = Value::Null;
    if let Some((origin, files)) = mode_artifacts(&saved, &work.id)? {
        if config.worker_profile != WorkerProfile::GeneralPecModes {
            return Err(Error::OwnershipUnknown);
        }
        let receipt = transfer.download_with(
            &format!("{remote}/MODE_COST.json"),
            &out.join("MODE_COST.json"),
            config.max_artifact_bytes,
            control.remaining()?,
            || control.poll(),
        )?;
        receipts.insert(
            "MODE_COST.json".into(),
            serde_json::to_value(receipt).map_err(|_| Error::TransferFailed)?,
        );
        if origin == work.id {
            for name in files {
                let destination = out.join(&name);
                fs::create_dir_all(destination.parent().ok_or(Error::InvalidRequest)?)
                    .map_err(|_| Error::TransferFailed)?;
                let receipt = transfer.download_with(
                    &format!("{remote}/{name}"),
                    &destination,
                    config.max_artifact_bytes,
                    control.remaining()?,
                    || control.poll(),
                )?;
                receipts.insert(
                    name,
                    serde_json::to_value(receipt).map_err(|_| Error::TransferFailed)?,
                );
            }
        } else {
            // Reuse is only in this worker session; the origin must already have
            // been durably delivered here. Host admission replays its arrays.
            let previous = local.join(&origin);
            if read_json(&previous.join("TRANSPORT.json"))?["all_required_artifacts_durable"]
                != true
                || read_json(&previous.join("QUALIFICATION.json"))?
                    != saved["mode_plan"]["qualification"]
            {
                return Err(Error::OwnershipUnknown);
            }
            for name in &files {
                let file = previous.join(name);
                let metadata = fs::symlink_metadata(&file).map_err(|_| Error::TransferFailed)?;
                if !metadata.is_file() || metadata.file_type().is_symlink() {
                    return Err(Error::OwnershipUnknown);
                }
            }
            reused_origin =
                json!({"native_run_id":origin,"files":files,"fresh_reference_runs":false});
        }
    }
    let timing = json!({"implementation":"native Rust SSH/libssh2","download_and_verification_s":download.elapsed().as_secs_f64(),"request_to_local_verified_output_s":work.started.elapsed().as_secs_f64(),"local_output_directory":out,"artifacts":receipts,"all_required_artifacts_durable":true,"remote_receipts_preserved":true});
    control.poll()?;
    let mut timing = timing;
    timing["request_limits"] = json!(work.timing);
    timing["reused_qualification_origin"] = reused_origin;
    timing["cancel_requested_after_native_completion"] = json!(control.cancel_after_completion);
    save(&out.join("TRANSPORT.json"), &timing)?;
    event["result"]["transport"] = timing;
    Ok(())
}
fn close_owned(worker: &mut WorkerChannel, timeout: Duration) -> Result<Value, Error> {
    let deadline = Instant::now() + timeout;
    worker.write_json(&json!({"command":"cancel"}), Duration::from_secs(5))?;
    worker.write_json(&json!({"command":"close"}), Duration::from_secs(5))?;
    loop {
        let value = worker.read_json(
            deadline.saturating_duration_since(Instant::now()),
            8 * 1024 * 1024,
        )?;
        if value["event"] == "closed" {
            if value["gpu_fence_verified"] != true
                || value["owned_resources_released"] != true
                || worker.close(deadline.saturating_duration_since(Instant::now()))? != 0
            {
                return Err(Error::CleanupUnconfirmed);
            }
            return Ok(value);
        }
        if Instant::now() >= deadline {
            return Err(Error::CleanupUnconfirmed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn idle_expiry_enters_close_only_without_active_work_or_prior_close() {
        assert!(idle_expired(false, false, Duration::from_secs(3600), 3600));
        assert!(!idle_expired(true, false, Duration::from_secs(4000), 3600));
        assert!(!idle_expired(false, true, Duration::from_secs(4000), 3600));
        assert!(!idle_expired(false, false, Duration::from_secs(3599), 3600));
    }
    #[test]
    fn idle_close_requires_fence_remote_exit_and_exact_ready_owner() {
        let ready = json!({"pid":42,"transport":{"pid":17}});
        let event = json!({"event":"closed","gpu_fence_verified":true,"owned_resources_released":true,
            "transport":{"channel_exit_status":0,"remote_worker_closed_receipt":true,"local_proxy_pid":17}});
        let receipt = idle_closed_event(event.clone(), &ready, 3600).unwrap();
        assert_eq!(receipt["closure_kind"], "idle_timeout");
        assert_eq!(receipt["worker_identity"], ready);
        assert_eq!(receipt["automatic_replay"], false);
        for (path, value) in [
            ("/gpu_fence_verified", json!(false)), ("/owned_resources_released", json!(false)),
            ("/transport/channel_exit_status", json!(1)), ("/transport/local_proxy_pid", json!(18)),
            ("/transport/remote_worker_closed_receipt", json!(false)),
        ] {
            let mut bad = event.clone(); *bad.pointer_mut(path).unwrap() = value;
            assert_eq!(idle_closed_event(bad, &ready, 3600), Err(Error::CleanupUnconfirmed));
        }
    }
    fn failure_config()->Config {
        serde_json::from_value(json!({"schema":"metaclaw.rust-ssh-proxy/1","preset_store":"C:/owned","preset_id":"owned","known_hosts":null,
            "remote_slot":"/owned","remote_session":"/owned/sessions/session","local_outputs_root":"C:/owned/out",
            "startup_timeout_s":10,"request_timeout_s":600,"idle_timeout_s":600,"close_timeout_s":30,"transfer_timeout_s":60,"max_artifact_bytes":1048576,"worker_profile":"general_pec_modes"})).unwrap()
    }
    #[test]
    fn general_request_deadline_uses_validated_solve_limit_and_delivery_tail() {
        let mut config = failure_config();
        config.request_timeout_s = 3600;
        config.transfer_timeout_s = 120;
        let start = Instant::now();
        for seconds in [600., 3600.] {
            let limits = RequestTiming::admit(&config, &json!({"model":{"settings":{"seconds":seconds}}})).unwrap();
            assert_eq!(limits.execution_seconds, seconds);
            assert_eq!(limits.total_seconds, seconds + 120.);
            assert_eq!(limits.delivery_deadline(start, start + Duration::from_secs_f64(seconds), 120),
                start + Duration::from_secs_f64(seconds + 120.));
            assert!(Duration::from_secs(600) < limits.duration());
        }
        for invalid in [json!(0), json!(-1), json!(3601), json!("3600"), Value::Null] {
            assert!(RequestTiming::admit(&config, &json!({"model":{"settings":{"seconds":invalid}}})).is_err());
        }
        config.request_timeout_s = 600;
        assert!(RequestTiming::admit(&config, &json!({"model":{"settings":{"seconds":3600}}})).is_err());
        config.worker_profile = WorkerProfile::FrozenCopper;
        let frozen = RequestTiming::admit(&config, &json!({"model":{}})).unwrap();
        assert_eq!(frozen.total_seconds, 600.);
        assert_eq!(frozen.delivery_allowance_seconds, 0);
    }
    #[test]
    fn failed_remote_envelope_retains_original_without_admitting_unfenced_result(){
        let c=failure_config();let e=json!({"event":"failed","request_id":"owned","gpu_cleanup_verified":false,"reason":"cuCtxCreate: CUDA driver status 999","failure_receipt":"/owned/sessions/session/owned/FAILED.json"});
        let r=failed_envelope(&c,"owned",&json!({"physical":"unchanged"}),&e).unwrap();
        assert_eq!(r["remote_event"],e);assert_eq!(r["result_admitted"],false);assert_eq!(r["gpu_fence_verified"],false);
        assert!(failed_envelope(&c,"foreign",&json!({}),&e).is_err());
        let mut escaped=e.clone();escaped["failure_receipt"]=json!("/owned/sessions/session/other/FAILED.json");assert!(failed_envelope(&c,"owned",&json!({}),&escaped).is_err());
        escaped=e;escaped["reason"]=json!("x".repeat(1048577));assert!(failed_envelope(&c,"owned",&json!({}),&escaped).is_err());
    }
    #[test]
    fn late_cancel_refusal_is_correlated_without_claiming_a_cancelled_solve() {
        let mut pending = VecDeque::from([String::from("owned")]);
        let event = acknowledge_cancel(&mut pending, json!({"event":"idle_or_foreign_cancel_refused"})).unwrap();
        assert_eq!(event["request_id"], "owned");
        assert_eq!(event["native_accepted"], false);
        assert!(event.get("result").is_none());
        assert!(pending.is_empty());
        assert_eq!(acknowledge_cancel(&mut pending, json!({"event":"idle_or_foreign_cancel_refused"})), Err(Error::OwnershipUnknown));
    }
    #[test]
    fn cancellation_acknowledgements_reject_foreign_and_unsolicited_owners() {
        let mut pending = VecDeque::from([String::from("owned")]);
        assert_eq!(acknowledge_cancel(&mut pending, json!({"event":"cancel_requested","request_id":"foreign"})), Err(Error::OwnershipUnknown));
        assert_eq!(acknowledge_cancel(&mut pending, json!({"event":"cancel_requested"})), Err(Error::OwnershipUnknown));
        let mut pending = VecDeque::from([String::from("owned")]);
        assert_eq!(acknowledge_cancel(&mut pending, json!({"event":"cancel_requested"})).unwrap()["native_accepted"], true);
    }
    #[test]
    fn explicit_scene_route_cannot_masquerade_as_frozen_copper() {
        let v = json!({"design_id":"scene","model":{"scene":{},"candidate":{},"settings":{},"solver":"harp_v1"}});
        assert!(WorkerProfile::GeneralPecDirect.admits(&v));
        assert!(!WorkerProfile::FrozenCopper.admits(&v));
        let patch = json!({"design_id":"D0","model":{}});
        assert!(WorkerProfile::FrozenCopper.admits(&patch));
        assert!(!WorkerProfile::GeneralPecDirect.admits(&patch));
        assert_ne!(
            WorkerProfile::GeneralPecDirect.schema(),
            WorkerProfile::FrozenCopper.schema()
        );
    }
    #[test]
    fn rejects_foreign_result_and_artifact_traversal() {
        let mut v = json!({"native_run_id":"owned","gpu_fence_verified":true,"fresh_solve_performed":true,"status":"completed","artifacts":{"payload":"payload.npz","native":"native.npz","case":"case.json","receipt":"RESULT.json"}});
        bind_result(&v, "owned").unwrap();
        assert_eq!(bind_result(&v, "foreign"), Err(Error::OwnershipUnknown));
        v["artifacts"]["payload"] = json!("../foreign.npz");
        assert_eq!(bind_result(&v, "owned"), Err(Error::InvalidRequest));
    }
    #[test]
    fn cancelled_requires_reset_and_exact_owner() {
        let mut v = json!({"native_run_id":"owned","gpu_fence_verified":true,"status":"cancelled","dynamic_state_reset":true});
        bind_result(&v, "owned").unwrap();
        v["dynamic_state_reset"] = json!(false);
        assert_eq!(bind_result(&v, "owned"), Err(Error::InvalidRequest));
    }
    #[test]
    fn identifiers_cannot_escape_session_or_artifacts() {
        assert!(safe_id("run-C01_02"));
        for v in ["", "../run", "run/sub", "run\\sub", "run;exec", "run\n"] {
            assert!(!safe_id(v));
        }
    }
    #[test]
    fn modes_delivery_roster_binds_executed_trials_and_original_owner() {
        let mut result = json!({"mode_plan":{"qualification_origin":{"native_run_id":"first","qualification_receipt":"QUALIFICATION.json"},"production_complete_cost_receipt":"MODE_COST.json","qualification_reused":false,"qualification":{"schema":"metaclaw.scene-local-qualification/1","native_run_id":"first","complete_reference_trials":[{"mode":"direct","native_run_id":"first-q-direct","artifacts":{"native":"qualification-direct/native.npz","payload":"qualification-direct/payload.npz","receipt":"qualification-direct/RESULT.json"}}]}}});
        let (origin, files) = mode_artifacts(&result, "first").unwrap().unwrap();
        assert_eq!(origin, "first");
        assert_eq!(files.len(), 4);
        assert!(mode_artifacts(&result, "second").is_err());
        result["mode_plan"]["qualification_reused"] = json!(true);
        assert!(mode_artifacts(&result, "second").is_ok());
        result["mode_plan"]["qualification"]["complete_reference_trials"][0]["artifacts"]["native"] =
            json!("../foreign/native.npz");
        assert!(mode_artifacts(&result, "second").is_err());
        assert!(mode_artifacts(&json!({}), "direct").unwrap().is_none());
    }
}
