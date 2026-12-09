//! Bounded discovery-to-workspace channel. Only the HTTP owner's State dispatches
//! native work. Request reservations precede dispatch and survive host restarts.
use super::{API, State, id, write};
use crate::ado_service::bridge::{
    Admission, EvaluationBridge, NativeHandle, NativeState, Reconciliation, Result,
};
use serde_json::{Value, json};
use std::{
    fs,
    io::Read,
    path::{Path, PathBuf},
    sync::mpsc,
    time::{Duration, Instant},
};

enum Operation {
    Admit(Value),
    Submit(String, Value, f64),
    Read(NativeHandle),
    Cancel(NativeHandle),
    Reconcile(String, Value),
}
enum Reply {
    Admission(Admission),
    Handle(NativeHandle),
    State(NativeState),
    Cancelled,
    Reconciled(Reconciliation),
}
struct Envelope {
    operation: Operation,
    expires: Instant,
    reply: mpsc::SyncSender<Result<Reply>>,
}
pub(super) struct ChannelBridge {
    sender: mpsc::SyncSender<Envelope>,
}
pub(super) struct Endpoint {
    root: PathBuf,
    receiver: mpsc::Receiver<Envelope>,
}

pub(super) fn channel(root: &Path) -> Result<(ChannelBridge, Endpoint)> {
    if !root.is_absolute() {
        return Err("absolute discovery binding root required".into());
    }
    // Service::open creates this directory under its stable root lease.
    let root = root.to_path_buf();
    let (sender, receiver) = mpsc::sync_channel(1);
    Ok((ChannelBridge { sender }, Endpoint { root, receiver }))
}
impl ChannelBridge {
    fn call(&self, operation: Operation) -> Result<Reply> {
        let expires = Instant::now() + Duration::from_secs(30);
        let (reply, receiver) = mpsc::sync_channel(1);
        let mut pending = Envelope {
            operation,
            expires,
            reply,
        };
        loop {
            match self.sender.try_send(pending) {
                Ok(()) => break,
                Err(mpsc::TrySendError::Disconnected(_)) => {
                    return Err("numerical owner channel closed; completion unknown".into());
                }
                Err(mpsc::TrySendError::Full(value)) => pending = value,
            }
            if Instant::now() >= expires {
                return Err("numerical owner queue deadline; reconcile exact request".into());
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        receiver
            .recv_timeout(expires.saturating_duration_since(Instant::now()))
            .map_err(|_| "numerical owner response unavailable; completion unknown".to_string())?
    }
}
impl EvaluationBridge for ChannelBridge {
    fn admit(&mut self, input: &Value) -> Result<Admission> {
        match self.call(Operation::Admit(input.clone()))? {
            Reply::Admission(v) => Ok(v),
            _ => Err("bridge reply kind".into()),
        }
    }
    fn submit(&mut self, rid: &str, input: &Value, timeout: f64) -> Result<NativeHandle> {
        match self.call(Operation::Submit(rid.into(), input.clone(), timeout))? {
            Reply::Handle(v) => Ok(v),
            _ => Err("bridge reply kind".into()),
        }
    }
    fn read(&mut self, h: &NativeHandle) -> Result<NativeState> {
        match self.call(Operation::Read(h.clone()))? {
            Reply::State(v) => Ok(v),
            _ => Err("bridge reply kind".into()),
        }
    }
    fn cancel(&mut self, h: &NativeHandle) -> Result<()> {
        match self.call(Operation::Cancel(h.clone()))? {
            Reply::Cancelled => Ok(()),
            _ => Err("bridge reply kind".into()),
        }
    }
    fn reconcile(&mut self, rid: &str, input: &Value) -> Result<Reconciliation> {
        match self.call(Operation::Reconcile(rid.into(), input.clone()))? {
            Reply::Reconciled(v) => Ok(v),
            _ => Err("bridge reply kind".into()),
        }
    }
}
fn read(path: &Path) -> Result<Value> {
    crate::field_view::no_links(path).map_err(|e| e.to_string())?;
    let mut bytes = Vec::new();
    fs::File::open(path)
        .map_err(|e| e.to_string())?
        .take(4 * 1024 * 1024 + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    if bytes.len() > 4 * 1024 * 1024 {
        return Err("native binding exceeds four MiB".into());
    }
    serde_json::from_slice(&bytes).map_err(|e| e.to_string())
}
fn request_path(root: &Path, rid: &str) -> Result<PathBuf> {
    if rid.is_empty()
        || rid.len() > 128
        || !rid
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"_-".contains(&c))
    {
        return Err("unsafe discovery request id".into());
    }
    Ok(root.join(format!("{rid}.json")))
}
fn input_of(job: &Value) -> Value {
    json!({"scene":job["scene"],"candidate":job["requested_candidate"],"settings":job["settings"],"solver":job["solver"]})
}
fn verify_binding(binding: &Value, rid: &str, input: &Value) -> Result<NativeHandle> {
    let owner = binding["job_id"]
        .as_str()
        .filter(|v| crate::studio_history::valid_id(v))
        .ok_or("invalid reserved native owner")?;
    if binding["schema"] != "metaclaw.discovery-native-binding/1"
        || binding["request_id"] != rid
        || binding["input"] != *input
    {
        return Err("discovery request id/input binding differs".into());
    }
    Ok(NativeHandle {
        job_id: owner.into(),
    })
}
impl Endpoint {
    pub(super) fn drain(&mut self, state: &mut State) {
        let started = Instant::now();
        for _ in 0..4 {
            if started.elapsed() > Duration::from_millis(10) {
                break;
            }
            let Ok(message) = self.receiver.try_recv() else {
                break;
            };
            let result = if Instant::now() >= message.expires {
                Err("discovery bridge operation expired before execution".into())
            } else {
                self.execute(state, message.operation)
            };
            let _ = message.reply.try_send(result);
        }
    }
    fn state(&self, state: &State, h: &NativeHandle) -> Result<NativeState> {
        if !crate::studio_history::valid_id(&h.job_id) {
            return Err("invalid native handle".into());
        }
        if let Some(job) = state.jobs.get(&h.job_id) {
            return match job["status"].as_str() {
                Some("queued" | "running") => Ok(NativeState::Running {
                    progress: job["progress"].clone(),
                }),
                Some("succeeded") => state
                    .result(&h.job_id)
                    .map(|(job, _)| NativeState::Completed { job })
                    .map_err(|e| e.to_string()),
                Some("failed" | "cancelled") => Ok(NativeState::Failed {
                    job: job.clone(),
                    detail: job["status"].to_string(),
                }),
                _ => Ok(NativeState::Unknown {
                    detail: "native completion is interrupted or unknown".into(),
                }),
            };
        }
        match state.result(&h.job_id) {
            Ok((job, _)) => Ok(NativeState::Completed { job }),
            Err(_) => Ok(NativeState::Unknown {
                detail: "native job absent from live owner or verified completed archive".into(),
            }),
        }
    }
    fn reconcile(&self, state: &State, rid: &str, input: &Value) -> Result<Reconciliation> {
        let path = request_path(&self.root, rid)?;
        if !path.exists() {
            if path.with_extension("partial").exists() {
                return Ok(Reconciliation::Unknown {
                    detail: "incomplete durable native reservation".into(),
                });
            }
            return Ok(Reconciliation::NeverStarted);
        }
        let binding = read(&path)?;
        let handle = verify_binding(&binding, rid, input)?;
        match self.state(state, &handle)? {
            NativeState::Running { .. } => Ok(Reconciliation::Running { handle }),
            NativeState::Completed { job } => {
                if input_of(&job) != *input {
                    return Err("completed job differs from reserved request".into());
                }
                Ok(Reconciliation::Completed { handle, job })
            }
            NativeState::Failed { job, detail } => {
                if input_of(&job) != *input {
                    return Err("failed job differs from reserved request".into());
                }
                Ok(Reconciliation::Failed {
                    handle,
                    job,
                    detail,
                })
            }
            NativeState::Unknown { detail } => Ok(Reconciliation::Unknown { detail }),
        }
    }
    fn execute(&mut self, state: &mut State, operation: Operation) -> Result<Reply> {
        crate::field_view::no_links(&self.root).map_err(|e| e.to_string())?;
        if !self.root.is_dir() {
            return Err("leased native binding directory absent".into());
        }
        match operation {
            Operation::Admit(input) => {
                let admission = state.readiness(&input);
                if admission["ready"] != true {
                    return Err(admission.to_string());
                }
                let plan = state.scene_plan(&input)?;
                let native_forwards = u32::try_from(plan.forward_count())
                    .map_err(|_| "native forward count overflow")?;
                Ok(Reply::Admission(Admission {
                    native_forwards,
                    admission,
                }))
            }
            Operation::Submit(rid, input, timeout) => {
                if !timeout.is_finite() || timeout <= 0. || timeout > 86400. {
                    return Err("invalid controller deadline".into());
                }
                match self.reconcile(state, &rid, &input)? {
                    Reconciliation::Running { handle }
                    | Reconciliation::Completed { handle, .. }
                    | Reconciliation::Failed { handle, .. } => return Ok(Reply::Handle(handle)),
                    Reconciliation::Unknown { detail } => return Err(detail),
                    Reconciliation::NeverStarted => {}
                }
                if state.active.is_some()
                    || state.unknown
                    || state.readiness(&input)["ready"] != true
                {
                    return Err(
                        "numerical owner is busy, unknown or refuses input; no dispatch".into(),
                    );
                }
                let owner = id().map_err(|e| e.to_string())?;
                let path = request_path(&self.root, &rid)?;
                // The lease-holding discovery service is the sole producer of
                // this stable directory. The durable reservation is the last
                // step before entering the existing single native owner.
                let binding = json!({"schema":"metaclaw.discovery-native-binding/1","request_id":rid,"input":input,"job_id":owner,"phase":"dispatch_may_have_started","job_directory":state.root,"controller_timeout_seconds":timeout});
                write(&path, &binding).map_err(|e| e.to_string())?;
                state
                    .dispatch_native(input, Some(&owner))
                    .map_err(|e| e.to_string())?;
                Ok(Reply::Handle(NativeHandle { job_id: owner }))
            }
            Operation::Read(handle) => Ok(Reply::State(self.state(state, &handle)?)),
            Operation::Cancel(handle) => {
                state
                    .api(
                        &format!("{API}/jobs/{}/cancel", handle.job_id),
                        true,
                        Value::Null,
                    )
                    .map_err(|e| e.to_string())?;
                Ok(Reply::Cancelled)
            }
            Operation::Reconcile(rid, input) => {
                Ok(Reply::Reconciled(self.reconcile(state, &rid, &input)?))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn resume_http_owner_returns_before_channel_drain_and_admission_failure_dispatches_nothing() {
        let parent=std::env::current_dir().unwrap().join("tmp/ado-channel-resume-tests");
        let root=parent.join(super::super::id().unwrap());
        fs::create_dir_all(&root).unwrap();
        let discovery_root=root.join("discovery");
        let (bridge,endpoint)=channel(&discovery_root.join("native-requests")).unwrap();
        let (service,original)=crate::ado_service::service::stopped_channel_resume_fixture(&discovery_root,Box::new(bridge));
        let rid=original["id"].as_str().unwrap();
        let mut state=super::super::tests::lifecycle_fixture(root.join("jobs"));
        state.discovery=Some(service);state.discovery_endpoint=Some(endpoint);
        // Deliberately do not drain the channel while the HTTP owner handles
        // /resume. A synchronous admit would block for30s and return an error.
        let started=Instant::now();
        let queued=state.discovery_api(&format!("{API}/discoveries/{rid}/resume"),true,json!({})).unwrap();
        assert!(started.elapsed()<Duration::from_secs(5));
        assert_eq!(queued["status"],"running");assert_eq!(queued["phase"],"resuming");
        assert_eq!(queued["budget"],original["budget"]);assert_eq!(queued["candidates"],original["candidates"]);
        assert_eq!(queued["decisions"],original["decisions"]);
        let deadline=Instant::now()+Duration::from_secs(5);
        loop {
            state.poll_discovery().unwrap();
            if state.discovery.as_ref().unwrap().active_run().is_none(){break;}
            assert!(Instant::now()<deadline,"controller failed to settle after owner drain");
            std::thread::sleep(Duration::from_millis(2));
        }
        let final_record=state.discovery.as_ref().unwrap().status(rid).unwrap();
        assert_eq!(final_record["status"],"failed");assert_eq!(final_record["phase"],"closed");
        assert!(final_record["reason"].as_str().unwrap().contains("known live worker ownership"));
        assert_eq!(final_record["cleanup"]["cleanup_verified"],true);
        assert_eq!(final_record["provider"]["warmed"],false);
        for key in ["design_evaluations","native_forwards","model_calls","charged_seconds","request_ids"] {
            assert_eq!(final_record["budget"][key],original["budget"][key],"{key}");
        }
        assert!(final_record["budget"]["overhead_seconds"].as_f64().unwrap()>original["budget"]["overhead_seconds"].as_f64().unwrap());
        assert_eq!(final_record["candidates"],original["candidates"]);assert_eq!(final_record["decisions"],original["decisions"]);
        assert!(state.jobs.is_empty()&&state.active.is_none()&&!state.unknown);
        assert!(state.worker.pid().is_none());
        assert!(state.discovery_endpoint.as_ref().unwrap().receiver.try_recv().is_err());
        state.discovery.as_mut().unwrap().begin_close();state.poll_discovery().unwrap();
        assert_eq!(state.discovery.as_ref().unwrap().close_receipt()["cleanup_verified"],true);
        drop(state);
        let owned=root.canonicalize().unwrap();let allowed=parent.canonicalize().unwrap();
        assert!(owned.starts_with(&allowed)&&owned!=allowed);fs::remove_dir_all(owned).unwrap();
    }
    #[test]
    fn scoped_request_names_and_exact_native_binding() {
        let root = Path::new("C:/owned/native-requests");
        assert!(request_path(root, "run_01-eval-000001").is_ok());
        for bad in ["", "../foreign", "a/b", "x.json", "a:b"] {
            assert!(request_path(root, bad).is_err());
        }
        let input = json!({"scene":{"id":"same"}});
        let binding = json!({"schema":"metaclaw.discovery-native-binding/1","request_id":"r","job_id":"0123456789abcdef0123456789abcdef","input":input});
        assert!(verify_binding(&binding, "r", &input).is_ok());
        assert!(verify_binding(&binding, "r", &json!({"scene":{"id":"different"}})).is_err());
    }
}
