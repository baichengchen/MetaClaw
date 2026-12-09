//! Optional numerical owner. Configuration/status never creates a GPU context.
use super::*;
use crate::worker_registry::{Owner, Phase};

pub(super) struct Launch {
    pub worker: PathBuf,
    pub profiles: PathBuf,
    pub kernel: PathBuf,
    pub jobs_root: PathBuf,
    pub worker_arguments: Option<Vec<String>>,
    pub antenna_profile: AntennaProfile,
    pub local_mode_kernels: Option<LocalModeKernels>,
}
impl Launch {
    fn from_config(c: &Config) -> Self {
        Self {
            worker: c.worker.clone(),
            profiles: c.profiles.clone(),
            kernel: c.kernel.clone(),
            jobs_root: c.jobs_root.clone(),
            worker_arguments: c.worker_arguments.clone(),
            antenna_profile: c.antenna_profile,
            local_mode_kernels: c.local_mode_kernels.clone(),
        }
    }
}
pub(super) struct Slot {
    owner: Owner<Worker>,
    launch: Option<Launch>,
    failed_retirement: Option<Value>,
    idle_closing: Option<(Value, Instant)>,
    clean_idle_close: Option<Value>,
    wake: Option<Arc<job_wait::WorkerWake>>,
}
#[cfg(all(test, windows))]
#[path = "worker_reuse_tests.rs"]
mod worker_reuse_tests;
impl Slot {
    pub(super) fn new(c: &Config) -> Self {
        let configured = !c.worker.as_os_str().is_empty();
        Self {
            owner: Owner::new(configured),
            launch: configured.then(|| Launch::from_config(c)),
            failed_retirement: None,
            idle_closing: None,
            clean_idle_close: None,
            wake: None,
        }
    }
    pub(super) fn attach_wake(&mut self, server: &Arc<Server>) {
        self.wake = Some(Arc::new(job_wait::WorkerWake::new(server)));
    }
    pub(super) fn before_drain(&self) {
        if let Some(wake) = &self.wake {
            wake.before_drain();
        }
    }
    pub(super) fn configured(&self) -> bool {
        self.launch.is_some()
    }
    pub(super) fn ready_identity(&self) -> Option<&Value> {
        self.owner
            .current()
            .and_then(|worker| worker.ready_identity.as_ref())
    }
    pub(super) fn unstarted(&self) -> bool {
        self.owner.current().is_none()
            && matches!(self.owner.phase(), Phase::Unconfigured | Phase::Configured)
    }
    /// The host serializes this with profile persistence and first checks
    /// unstarted(), no current jobs, and all dependent services idle.
    pub(super) fn configure_unstarted(
        &mut self,
        binding: crate::suite_service::profiles::Binding,
        jobs_root: PathBuf,
    ) -> Result<std::collections::BTreeMap<String, Value>> {
        if !self.unstarted() {
            return Err("Started worker identity cannot be replaced in this session".into());
        }
        self.launch = Some(Launch {
            worker: binding.worker,
            profiles: binding.profiles,
            kernel: binding.kernel,
            jobs_root,
            worker_arguments: binding.worker_arguments,
            antenna_profile: binding.antenna_profile,
            local_mode_kernels: binding.local_mode_kernels,
        });
        self.owner = Owner::new(true);
        Ok(binding.models)
    }
    pub(super) fn can_dispatch(&self) -> bool {
        self.owner.dispatchable() && self.idle_closing.is_none()
    }
    pub(super) fn is_closed(&self) -> bool {
        !self.can_dispatch()
    }
    pub(super) fn idle_close_receipt(&self) -> Option<&Value> {
        self.clean_idle_close.as_ref()
    }
    pub(super) fn observe_idle_close(&mut self, event: &Value) -> Result<()> {
        if self.owner.phase() != Phase::Running || self.idle_closing.is_some() {
            return Err("Idle close belongs to an inadmissible worker lifecycle".into());
        }
        let w = self.owner.current().ok_or("Idle close has no owned worker")?;
        let ready = w.ready_identity.as_ref().ok_or("Idle close has no ready identity")?;
        if !crate::worker_stream::valid_idle_close(event, ready, w.child.id()) {
            return Err("Idle close does not bind the exact fenced remote owner".into());
        }
        self.idle_closing = Some((event.clone(), Instant::now()));
        Ok(())
    }
    pub(super) fn observe_failure_close(&mut self, event: &Value, request_id: &str) -> Result<()> {
        if self.owner.phase() != Phase::Running || self.idle_closing.is_some() {
            return Err("Failure close belongs to an inadmissible worker lifecycle".into());
        }
        let w = self.owner.current().ok_or("Failure close has no owned worker")?;
        let ready = w.ready_identity.as_ref().ok_or("Failure close has no ready identity")?;
        if !crate::worker_stream::valid_failure_close(event, ready, w.child.id(), request_id) {
            return Err("Failure close lacks exact post-cleanup owner evidence".into());
        }
        self.idle_closing = Some((event.clone(), Instant::now()));
        Ok(())
    }
    /// Called from the serialized control loop. No PID lookup, process kill or
    /// replay: only the existing Child handle can establish local proxy exit.
    pub(super) fn poll_idle_close(&mut self) -> Result<()> {
        let Some((event, started)) = &self.idle_closing else { return Ok(()); };
        let w = self.owner.current_mut().ok_or("Idle close owner disappeared")?;
        let Some(exit) = w.child.try_wait()? else {
            if started.elapsed() >= Duration::from_secs(10) {
                self.owner.poison();
                return Err("Fenced idle proxy did not exit within ten seconds".into());
            }
            return Ok(());
        };
        let failed_request = event["event"] == "protocol_failure";
        if !exit.success() && !failed_request {
            self.owner.poison();
            return Err("Fenced idle proxy exited unsuccessfully".into());
        }
        let receipt = json!({"event":"closed","closure_kind":if failed_request {"transport_failure"} else {"idle_timeout"},
            "failed_request_id":if failed_request {event["request_id"].clone()} else {Value::Null},
            "worker_pid":w.child.id(),"worker_identity":w.ready_identity,
            "proxy_close_event":event,"process_exit_status":exit.code(),
            "owned_process_exited":true,"gpu_fence_verified":true,
            "owned_resources_released":true,"cleanup_verified":true,
            "restart_required":true,"automatic_replay":false});
        let launch = self.launch.as_ref().ok_or("Idle close launch binding absent")?;
        write(&launch.jobs_root.join(if failed_request {"FAILED_WORKER_CLOSED.json"} else {"IDLE_WORKER_CLOSED.json"}), &receipt)?;
        w.closed = true;
        self.owner.closed(true);
        self.clean_idle_close = Some(receipt);
        self.idle_closing = None;
        Ok(())
    }
    pub(super) fn phase(&self) -> Phase {
        self.owner.phase()
    }
    pub(super) fn pid(&self) -> Option<u32> {
        self.owner.current().map(|w| w.child.id())
    }
    pub(super) fn terminal_events(&self) -> &[Value] {
        self.owner
            .current()
            .map_or(&[], |w| w.close_terminal_events.as_slice())
    }
    pub(super) fn running(&mut self) -> Result<bool> {
        if self.failed_retirement.is_some() || self.idle_closing.is_some(){return Ok(false);}
        let Some(worker) = self.owner.current_mut() else {
            return Ok(false);
        };
        if worker.closed {
            return Ok(false);
        }
        if worker.child.try_wait()?.is_some() {
            // The ordered reader may still be forwarding its final close and
            // EOF. start() refuses an exited child; consume() determines whether
            // its terminal evidence is clean or uncertain.
            return Ok(false);
        }
        Ok(self.owner.phase() == Phase::Running)
    }
    pub(super) fn try_recv(&self) -> std::result::Result<Value, mpsc::TryRecvError> {
        self.owner
            .current()
            .map_or(Err(mpsc::TryRecvError::Empty), |w| w.rx.try_recv())
    }
    pub(super) fn send(&mut self, v: &Value) -> Result<()> {
        if self.owner.phase() != Phase::Running || self.idle_closing.is_some() {
            return Err("Numerical worker is not running with admitted ownership".into());
        }
        self.owner
            .current_mut()
            .ok_or("Numerical worker absent")?
            .send(v)
    }
    pub(super) fn start(&mut self) -> Result<()> {
        if self.idle_closing.is_some() || self.clean_idle_close.is_some() {
            return Err("Numerical worker closed after its idle lease; restart with fresh worker paths required".into());
        }
        if self.owner.phase() == Phase::Running {
            if self.running()? {
                return Ok(());
            }
            return Err("Numerical worker exit requires reconciliation".into());
        }
        self.owner.begin()?;
        let launch = self
            .launch
            .as_ref()
            .ok_or("Numerical worker is not configured")?;
        let worker = match Worker::spawn(launch, self.wake.clone()) {
            Ok(w) => w,
            Err(e) => {
                self.owner.startup_failed(true);
                return Err(e);
            }
        };
        self.owner.attach(worker)?;
        let started = self
            .owner
            .current_mut()
            .ok_or("Worker owner absent")?
            .handshake(launch);
        if let Err(error) = started {
            let cleanup = self
                .owner
                .current_mut()
                .ok_or("Worker owner absent")?
                .close();
            self.owner.startup_failed(cleanup.is_ok());
            let _ = write(
                &launch.jobs_root.join("STARTUP_FAILURE.json"),
                &json!({"worker_pid":self.pid(),"startup_error":error.to_string(),"cleanup_verified":cleanup.is_ok(),"cleanup_error":cleanup.err().map(|e|e.to_string()),"automatic_retry":false}),
            );
            return Err(error);
        }
        self.owner.ready()?;
        Ok(())
    }
    pub(super) fn close(&mut self) -> Result<Value> {
        if let Some(receipt)=&self.failed_retirement{return Ok(receipt.clone());}
        while self.idle_closing.is_some() {
            self.poll_idle_close()?;
            if self.idle_closing.is_some() { std::thread::sleep(Duration::from_millis(10)); }
        }
        if let Some(receipt)=&self.clean_idle_close{return Ok(receipt.clone());}
        let Some(w) = self.owner.current_mut() else {
            self.owner.closed(true);
            return Ok(
                json!({"event":"closed","no_worker_started":true,"owned_resources_released":true,"cleanup_verified":true,"gpu_fence_verified":null,"processes_started":0}),
            );
        };
        let result = w.close();
        self.owner.closed(result.is_ok());
        result
    }
    /// Explicit maintenance closure of an already-exited exact child. No kill,
    /// GPU fence or reusable worker is inferred; restarting is mandatory.
    pub(super) fn retire_failed(&mut self,receipt:&Value,jobs_root:&Path)->Result<Value>{
        let proof=&receipt["proof"];
        crate::field_view::no_links(jobs_root)?;
        let bound=PathBuf::from(proof["jobs_root"].as_str().ok_or("Retirement jobs owner absent")?);
        crate::field_view::no_links(&bound)?;
        if fs::canonicalize(bound)?!=fs::canonicalize(jobs_root)?||proof["gpu_fence_verified"]!=false
            ||proof["device_health_verified"]!=false||proof["operator_attested"]!=true {return Err("Retirement proof belongs to another native owner".into());}
        if let Some(prior)=&self.failed_retirement {
            if prior["request_id"]==proof["evidence"]["request_id"] {return Ok(prior.clone());}
            return Err("Another failed worker was already retired".into());
        }
        let worker=self.owner.current_mut().ok_or("No launched local worker to retire")?;
        if Some(u64::from(worker.child.id()))!=proof["worker_launch"]["pid"].as_u64()
            ||worker.ready_identity.as_ref()!=Some(&proof["worker_identity"]) {return Err("Live child identity differs from failed owner".into());}
        let exit=worker.child.try_wait()?.ok_or("Owned proxy is still running; retirement refused")?;
        let result=json!({"event":"closed","closure_kind":"failed_owner_process_exit","request_id":proof["evidence"]["request_id"],
            "worker_pid":worker.child.id(),"process_exit_status":exit.code(),"owned_process_exited":true,"remote_process_absence_operator_attested":true,
            "gpu_fence_verified":false,"device_health_verified":false,"owned_resources_released":false,
            "host_maintenance_allowed":true,"fresh_resource_admission_required":true,"restart_required":true});
        write(&jobs_root.join("FAILED_OWNER_RETIREMENT.json"),&result)?;
        self.owner.retire_failed();self.failed_retirement=Some(result.clone());Ok(result)
    }
    #[cfg(test)]
    pub(super) fn exited_fixture(root: &Path, code: i32) -> (Self, mpsc::Sender<Value>, Value) {
        let c: Config = serde_json::from_value(json!({"port":8999,"static_root":"unused",
            "jobs_root":root,"token_env":"TEST","worker":"software-fixture","defer_antenna_start":true})).unwrap();
        #[cfg(windows)] let mut command = {
            use std::os::windows::process::CommandExt;
            let mut c = Command::new("cmd.exe");
            c.args(["/d", "/c", &format!("exit {code}")]).creation_flags(0x0800_0000); c
        };
        #[cfg(not(windows))] let mut command = {
            let mut c = Command::new("sh"); c.args(["-c", &format!("exit {code}")]); c
        };
        let mut child = command.stdin(Stdio::piped()).stdout(Stdio::null()).stderr(Stdio::null()).spawn().unwrap();
        let stdin = Arc::new(Mutex::new(child.stdin.take().unwrap()));
        let pid = child.id(); child.wait().unwrap();
        let ready = json!({"event":"ready","numerical_runtime":"rust","pid":42,
            "transport":{"implementation":"native Rust SSH/libssh2","pid":pid,"local_outputs_root":root.join("outputs")}});
        let event = json!({"event":"closed","closure_kind":"idle_timeout","idle_timeout_s":3600,
            "worker_identity":ready,"gpu_fence_verified":true,"owned_resources_released":true,"automatic_replay":false,
            "transport":{"local_proxy_pid":pid,"channel_exit_status":0,"remote_worker_closed_receipt":true}});
        let (tx, rx) = mpsc::channel();
        let mut slot = Self::new(&c);
        slot.owner.begin().unwrap();
        slot.owner.attach(Worker {child,stdin,rx,closed:false,close_terminal_events:vec![],ready_identity:Some(ready)}).unwrap();
        slot.owner.ready().unwrap();
        (slot, tx, event)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn clean_idle_close_requires_exact_fenced_owner_and_actual_successful_exit() {
        let root = std::env::current_dir().unwrap().join("tmp").join(format!("idle-owner-{}", id().unwrap()));
        fs::create_dir_all(&root).unwrap();
        let (mut slot, _tx, event) = Slot::exited_fixture(&root, 0);
        // A liveness check racing the reader must not erase a later exact close.
        assert!(!slot.running().unwrap());
        assert!(slot.start().is_err());
        for (path, value) in [
            ("/gpu_fence_verified", json!(false)), ("/owned_resources_released", json!(false)),
            ("/worker_identity/pid", json!(43)), ("/transport/local_proxy_pid", json!(0)),
            ("/transport/channel_exit_status", json!(1)), ("/automatic_replay", json!(true)),
        ] {
            let mut bad = event.clone(); *bad.pointer_mut(path).unwrap() = value;
            assert!(slot.observe_idle_close(&bad).is_err());
            assert!(slot.idle_close_receipt().is_none());
        }
        slot.observe_idle_close(&event).unwrap();
        assert!(!slot.can_dispatch()); assert!(slot.start().is_err());
        slot.poll_idle_close().unwrap();
        let r = slot.idle_close_receipt().unwrap().clone();
        assert_eq!(r["process_exit_status"], 0); assert_eq!(r["restart_required"], true);
        assert_eq!(slot.phase(), Phase::Closed); assert_eq!(slot.close().unwrap(), r);
        assert!(root.join("IDLE_WORKER_CLOSED.json").exists());
        drop(slot); fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn fenced_remote_idle_close_does_not_hide_unsuccessful_local_exit() {
        let root = std::env::current_dir().unwrap().join("tmp").join(format!("idle-owner-failed-{}", id().unwrap()));
        fs::create_dir_all(&root).unwrap();
        let (mut slot, _tx, event) = Slot::exited_fixture(&root, 7);
        slot.observe_idle_close(&event).unwrap();
        assert!(slot.poll_idle_close().is_err());
        assert_eq!(slot.phase(), Phase::CompletionUnknown);
        assert!(slot.idle_close_receipt().is_none()); assert!(!slot.can_dispatch());
        assert!(!root.join("IDLE_WORKER_CLOSED.json").exists());
        drop(slot); fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn idle_close_local_exit_deadline_preserves_uncertainty_and_owned_child() {
        let root = std::env::current_dir().unwrap().join("tmp").join(format!("idle-owner-deadline-{}", id().unwrap()));
        fs::create_dir_all(&root).unwrap();
        let (mut slot, _tx, mut event) = Slot::exited_fixture(&root, 0);
        #[cfg(windows)] let mut command = {
            use std::os::windows::process::CommandExt;
            let mut c=Command::new("cmd.exe");c.args(["/d","/c","set /p held="]).creation_flags(0x0800_0000);c
        };
        #[cfg(not(windows))] let mut command = {
            let mut c=Command::new("sh");c.args(["-c","read held"]);c
        };
        // Inert child waits on its owned stdin. No numerical/native worker.
        let mut child=command.stdin(Stdio::piped()).stdout(Stdio::null()).stderr(Stdio::null()).spawn().unwrap();
        let stdin=Arc::new(Mutex::new(child.stdin.take().unwrap()));let pid=child.id();
        assert!(child.try_wait().unwrap().is_none());
        let w=slot.owner.current_mut().unwrap();w.child=child;w.stdin=stdin;
        w.ready_identity.as_mut().unwrap()["transport"]["pid"]=json!(pid);
        event["worker_identity"]=w.ready_identity.clone().unwrap();event["transport"]["local_proxy_pid"]=json!(pid);
        slot.observe_idle_close(&event).unwrap();slot.poll_idle_close().unwrap();
        assert!(slot.idle_close_receipt().is_none());assert!(!slot.can_dispatch());
        slot.idle_closing.as_mut().unwrap().1=Instant::now()-Duration::from_secs(11);
        assert!(slot.poll_idle_close().is_err());assert_eq!(slot.phase(),Phase::CompletionUnknown);
        assert!(slot.owner.current_mut().unwrap().child.try_wait().unwrap().is_none());
        // Fixture cleanup is explicit and targets only this test's Child handle.
        let w=slot.owner.current_mut().unwrap();w.child.kill().unwrap();w.child.wait().unwrap();
        assert!(!root.join("IDLE_WORKER_CLOSED.json").exists());drop(slot);fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn configured_metadata_has_no_process_or_context() {
        let c:Config=serde_json::from_value(json!({"port":8999,"static_root":"unused","jobs_root":"unused","token_env":"TEST","worker":"missing-worker","defer_antenna_start":true})).unwrap();
        let mut s = Slot::new(&c);
        assert!(s.configured());
        assert!(s.can_dispatch());
        assert_eq!(s.pid(), None);
        assert!(!s.running().unwrap());
        let r = s.close().unwrap();
        assert_eq!(r["no_worker_started"], true);
        assert!(r["gpu_fence_verified"].is_null());
    }
    #[test]
    fn settings_only_configuration_refuses_dispatch() {
        let c: Config = serde_json::from_value(
            json!({"port":8999,"static_root":"unused","jobs_root":"unused","token_env":"TEST"}),
        )
        .unwrap();
        let mut s = Slot::new(&c);
        assert!(!s.configured());
        assert!(s.start().is_err());
        assert!(s.pid().is_none());
        assert_eq!(s.close().unwrap()["processes_started"], 0);
    }
    #[test]
    fn failed_owner_retirement_is_exact_terminal_and_never_a_gpu_fence(){
        let root=std::env::current_dir().unwrap().join("tmp").join(format!("retire-failed-{}",id().unwrap()));fs::create_dir_all(&root).unwrap();
        let c:Config=serde_json::from_value(json!({"port":8999,"static_root":"unused","jobs_root":root,"token_env":"TEST","worker":"software-fixture","defer_antenna_start":true})).unwrap();
        let mut slot=Slot::new(&c);
        #[cfg(windows)] let mut command={let mut c=Command::new("cmd.exe");c.args(["/c","exit","0"]);c};
        #[cfg(not(windows))] let mut command={let mut c=Command::new("sh");c.args(["-c","exit 0"]);c};
        let mut child=command.stdin(std::process::Stdio::piped()).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null()).spawn().unwrap();
        let stdin=Arc::new(Mutex::new(child.stdin.take().unwrap()));let pid=child.id();child.wait().unwrap();
        let (_tx,rx)=mpsc::channel();let ready=json!({"pid":42,"transport":{"pid":pid}});
        slot.owner.begin().unwrap();slot.owner.attach(Worker{child,stdin,rx,closed:false,close_terminal_events:vec![],ready_identity:Some(ready.clone())}).unwrap();slot.owner.ready().unwrap();slot.owner.poison();
        let mut receipt=json!({"proof":{"jobs_root":root,"gpu_fence_verified":false,"device_health_verified":false,"operator_attested":true,"worker_launch":{"pid":pid},"worker_identity":ready,"evidence":{"request_id":"owned"}}});
        receipt["proof"]["worker_launch"]["pid"]=json!(pid+1);assert!(slot.retire_failed(&receipt,&root).is_err());
        receipt["proof"]["worker_launch"]["pid"]=json!(pid);
        let result=slot.retire_failed(&receipt,&root).unwrap();assert_eq!(result["gpu_fence_verified"],false);assert_eq!(result["owned_resources_released"],false);assert_eq!(result["host_maintenance_allowed"],true);
        assert_eq!(slot.phase(),Phase::RetiredAfterFailure);assert!(!slot.can_dispatch());assert!(!slot.running().unwrap());assert!(slot.start().is_err());
        assert_eq!(slot.close().unwrap(),result);assert_eq!(slot.retire_failed(&receipt,&root).unwrap(),result);
        drop(slot);fs::remove_dir_all(root).unwrap();
    }
}
