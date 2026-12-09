//! Actual T1 controller boundary: captured sources, owned native worker, local
//! model transport and exact retained replay. No simulator or model fallback.
use super::{
    Result,
    domain::Boundary,
    guard::{self, Guard},
    journal::{Journal, Outcome},
    ledger, native, provider,
    store::Store,
};
use crate::amplifier_service::storage as files;
use metaclaw_amplifier::t1::{circuit, protocol::*, records};
use metaclaw_contracts::ApiError;
use serde_json::{Value, json};
use std::sync::atomic::Ordering;

pub struct RuntimeBoundary {
    pub guard: Guard,
    pub native: native::Config,
    cleanup_verified: bool,
}
impl RuntimeBoundary {
    pub fn new(guard: Guard, native: native::Config) -> Result<Self> {
        if guard.campaign["source_identity"]["ngspice_executable"]
            != json!(native.ngspice_executable)
            || guard.campaign["source_identity"]["ngspice_version"] != native.expected_version
        {
            return Err("Native configuration differs from campaign identity".into());
        }
        Ok(Self {
            guard,
            native,
            cleanup_verified: true,
        })
    }
    pub fn close_receipt(&self, store: &Store) -> Result<Value> {
        let usage = ledger::snapshot(store)?;
        let unresolved = usage["unresolved_execution_ids"]
            .as_array()
            .ok_or("Missing unresolved execution inventory")?;
        Ok(
            json!({"schema":"metaclaw.rfic-t1-controller-close/1","cleanup_verified":self.cleanup_verified&&unresolved.is_empty(),"unresolved_execution_ids":unresolved,"external_model_server_owned":false,"cleanup_only":true,"charged_family_counts":usage["counts"]}),
        )
    }
    fn log(&self, trial: &Value) -> Result<String> {
        let dir = self.guard.root.join(text(&trial["run_directory"])?);
        let mut text = String::new();
        for name in ["native.log", "native.stdout", "native.stderr"] {
            let p = dir.join(name);
            if p.exists() {
                let bytes = files::bytes(&p, 8 << 20)?;
                text.push_str(&String::from_utf8_lossy(&bytes));
                text.push('\n');
            }
        }
        Ok(text)
    }
    fn finish(
        &self,
        store: &mut Store,
        trial: &Value,
        status: &str,
        measurements: Option<&Value>,
        error: Option<&Value>,
        recovered: bool,
    ) -> Result<Value> {
        Journal::new(
            store,
            text(&self.guard.campaign["id"])?,
            text(&self.guard.campaign["arm"])?,
        )?
        .finish(
            trial,
            "t1_trial",
            Outcome {
                status,
                measurements,
                error,
                recovered,
                at: &files::now()?,
            },
        )
    }
    fn raw(&self, trial: &Value) -> Result<Value> {
        native::readback(
            &self.guard.root.join(text(&trial["run_directory"])?),
            &self.guard.root.join("snapshot/models"),
            trial,
        )
    }
    fn resolution(&self, store: &mut Store, trial: &Value) -> Result<Value> {
        Journal::new(
            store,
            text(&self.guard.campaign["id"])?,
            text(&self.guard.campaign["arm"])?,
        )?
        .resolution(trial, "t1_trial")
    }
    fn fail(&self, reason: &str, detail: &str) -> Result<()> {
        self.guard.terminal("failed", reason, detail)
    }
}
impl Boundary for RuntimeBoundary {
    fn now(&mut self) -> Result<String> {
        files::now()
    }
    fn readiness(&mut self, store: &Store) -> Result<Value> {
        let mut blockers = vec![];
        let mut checks = json!({});
        if let Err(e) = self.guard.source_identity() {
            blockers.push(e);
        }
        match native::model_files(&self.guard.root.join("snapshot/models")) {
            Ok(_) => checks["snapshot_models"] = json!("admitted_interface_present"),
            Err(e) => blockers.push(format!("SNAPSHOT_MODELS_INVALID: {e}")),
        }
        let usage = ledger::snapshot(store)?;
        if usage["allocation"] != self.guard.campaign["allocation"] {
            blockers.push("LEDGER_ALLOCATION_MISMATCH".into());
        }
        if !usage["unresolved_execution_ids"]
            .as_array()
            .ok_or("Missing unresolved executions")?
            .is_empty()
        {
            blockers.push("LEDGER_RUNNING_UNCLOSED: explicit reconciliation required".into());
        }
        let used = guard::tree_bytes(&self.guard.root)?;
        checks["storage"] = json!({"used_bytes":used,"aggregate_cap_bytes":guard::ARM_BYTES,"launch_admissible":launch_storage_admissible(used)});
        if !launch_storage_admissible(used) {
            blockers.push("STORAGE_EXHAUSTED".into());
        }
        checks["snapshot"] = json!({"sources":self.guard.campaign["snapshot"]["sources"].as_array().map(Vec::len),"models":self.guard.campaign["snapshot"]["models"].as_array().map(Vec::len),"comparison":"direct_byte_equality"});
        checks["budget"] = json!({"native_charged":usage["counts"]["t1_trial"],"native_limit":38,"model_charged":usage["counts"]["model"],"model_limit":self.guard.campaign["allocation"]["families"]["model"],"charged_seconds":usage["charged_seconds"],"total_seconds":self.guard.campaign["allocation"]["total_seconds"]});
        // Readiness performs only -v in an owned process. The scientific smoke and
        // final composition stages have independent, explicitly charged ledgers.
        if blockers.is_empty() {
            let parent = self.guard.root.join("readiness");
            files::directory(&parent)?;
            let dir = parent.join(files::id()?);
            std::fs::create_dir(&dir).map_err(|e| e.to_string())?;
            #[cfg(windows)]
            let probe = native::probe(&self.native, &dir);
            #[cfg(not(windows))]
            let probe: Result<Value> = Err("T1 native process ownership requires Windows".into());
            match probe {
                Ok(v) => checks["ngspice"] = v,
                Err(e) => {
                    // A failed probe with no close receipt may own an unresolved process; the
                    // service must not declare clean shutdown merely because readiness failed.
                    let closed = files::json(&dir.join("probe-close.json"), 1 << 20).ok();
                    if closed
                        .as_ref()
                        .is_none_or(|v| v["child_exited"] != true || v["active_job_processes"] != 0)
                    {
                        self.cleanup_verified = false;
                    }
                    blockers.push(format!("NGSPICE_UNAVAILABLE_OR_CHANGED: {e}"));
                }
            }
        }
        if self.guard.campaign["arm"] == "ado" && blockers.is_empty() {
            let name = text(&self.guard.campaign["planner"]["model"])?;
            let endpoint = text(&self.guard.campaign["planner"]["endpoint"])?;
            let mut check = || {
                if self.guard.cancel.load(Ordering::SeqCst) {
                    Err(ApiError::invalid("T1 readiness cancelled"))
                } else {
                    Ok(())
                }
            };
            match crate::lens_model::request(endpoint, "/api/tags", None, 5., &mut check) {
                Ok(v) => {
                    let installed = v["models"]
                        .as_array()
                        .is_some_and(|a| a.iter().any(|m| m["name"] == name));
                    checks["model"] =
                        json!({"model":name,"installed":installed,"inference_requested":false});
                    if !installed {
                        blockers.push("MODEL_NOT_INSTALLED".into());
                    }
                }
                Err(e) => blockers.push(format!("MODEL_UNAVAILABLE: {e}")),
            }
        }
        Ok(
            json!({"schema":"metahz.rfic-circuit-t1-readiness/1","campaign_id":self.guard.campaign["id"],"arm":self.guard.campaign["arm"],"ready":blockers.is_empty(),"blockers":blockers,"checks":checks,"native_launched":false,"model_inference_requested":false,"snapshot_files_that_must_not_change":self.guard.campaign["snapshot"]["sources"]}),
        )
    }
    fn source_identity(&mut self) -> Result<()> {
        self.guard.source_identity()
    }
    fn before_launch(&mut self) -> Result<()> {
        self.guard.before_launch()
    }
    fn native(&mut self, store: &mut Store, trial: &Value) -> Result<()> {
        self.guard.before_launch()?;
        #[cfg(windows)]
        let execution = native::execute(
            store,
            &self.guard.root,
            &self.guard.campaign,
            trial,
            &self.native,
            &self.guard.cancel,
        );
        #[cfg(not(windows))]
        let execution: Result<native::Execution> =
            Err("T1 native process ownership requires Windows".into());
        let run = match execution {
            Ok(v) => v,
            Err(e) => {
                let resolution = self.resolution(store, trial)?;
                if resolution["kind"] == "blocked" {
                    self.cleanup_verified = false;
                    self.guard
                        .terminal("blocked", "native_completion_unverified", &e)?;
                    return Err(e);
                }
                let error = json!({"type":"NativeBoundaryError","message":e.chars().take(2000).collect::<String>()});
                if resolution["kind"] == "not_launched" {
                    self.finish(store, trial, "not_launched", None, Some(&error), false)?;
                } else {
                    self.finish(store, trial, "fatal", None, Some(&error), false)?;
                }
                self.fail("fatal_before_or_after_native_dispatch", &e)?;
                return Err(e);
            }
        };
        if !run.cleanup_verified {
            self.cleanup_verified = false;
            self.guard.terminal(
                "blocked",
                "native_completion_unverified",
                run.error.as_deref().unwrap_or("Native cleanup unverified"),
            )?;
            return Err("Owned native cleanup remains unknown".into());
        }
        if let Some(outcome) = run.outcome {
            self.finish(
                store,
                trial,
                text(&outcome["status"])?,
                Some(&outcome),
                None,
                false,
            )?;
            return Ok(());
        }
        let message = run
            .error
            .unwrap_or_else(|| "Native operation failed".into());
        let error = json!({"type":"NativeBoundaryError","message":message.chars().take(2000).collect::<String>()});
        let status = if run.cancelled {
            "interrupted"
        } else if message.starts_with("T1 worker failed")
            && circuit::log_outcome(&self.log(trial)?) == "native_nonconvergence"
        {
            "native_nonconvergence"
        } else {
            "fatal"
        };
        if run.cancelled {
            let path = self
                .guard
                .root
                .join(text(&trial["run_directory"])?)
                .join("cancel.observed");
            if !path.exists() {
                files::save(
                    &path,
                    b"Cancellation observed by owning controller before explicit process reaping\n",
                    false,
                )?;
            }
        }
        self.finish(store, trial, status, None, Some(&error), false)?;
        if status == "native_nonconvergence" {
            return Ok(());
        }
        if status == "fatal" {
            self.fail("fatal_native_or_postprocessing", &message)?;
        }
        Err(message)
    }
    fn model(
        &mut self,
        store: &mut Store,
        state: &Value,
        parent: &str,
        round: u64,
        trials: &[Value],
        repair: Option<&str>,
    ) -> Result<(Value, Value)> {
        let timeout = self.guard.before_model()?;
        let result = provider::propose(
            store,
            provider::Request {
                root: &self.guard.root,
                campaign: &self.guard.campaign,
                state,
                parent,
                round,
                trials,
                repair,
                timeout,
                cancel: &self.guard.cancel,
            },
        );
        if let Err(e) = &result {
            let usage = ledger::snapshot(store)?;
            if !usage["unresolved_execution_ids"]
                .as_array()
                .ok_or("Missing unresolved executions")?
                .is_empty()
            {
                self.cleanup_verified = false;
            }
            self.fail("model_request_error", e)?;
        }
        result
    }
    fn resolve(&mut self, store: &mut Store, trial: &Value) -> Result<Value> {
        self.guard.source_identity()?;
        let resolution = self.resolution(store, trial)?;
        let error = json!({"type":"RecoveredExecution","message":resolution["receipt"]["error"].as_str().unwrap_or("Retained exact execution receipt")});
        match text(&resolution["kind"])? {
   "not_launched"=>self.finish(store,trial,"not_launched",None,Some(&json!({"type":"NotLaunched","message":"No ledger receipt; no native process was started"})),true),
   "replay"=>{let outcome=self.raw(trial)?;self.finish(store,trial,text(&outcome["status"])?,Some(&outcome),None,true)},
   "inspect_failure"=>{
    let marker=self.guard.root.join(text(&trial["run_directory"])?).join("cancel.observed");
    if marker.exists(){files::bytes(&marker,16<<10)?;self.finish(store,trial,"interrupted",None,Some(&error),true)}
    else if circuit::log_outcome(&self.log(trial)?)=="native_nonconvergence"{self.finish(store,trial,"native_nonconvergence",None,Some(&error),true)}
    else{Err("Failed receipt lacks cancellation evidence or a pinned nonconvergence signature".into())}
   },
   "blocked"=>{self.cleanup_verified=false;Err("native_running_unclosed: retained completion remains unknown".into())},
   _=>Err("Unrecognized recovery decision".into()),
  }
    }
    fn replay(&mut self, trial: &Value) -> Result<()> {
        records::checked_trial(trial)?;
        if trial["status"] == "native_nonconvergence" {
            if circuit::log_outcome(&self.log(trial)?) != "native_nonconvergence" {
                return Err("Retained log no longer supports nonconvergence".into());
            }
        } else {
            let outcome = self.raw(trial)?;
            for key in [
                "status",
                "dc",
                "metrics",
                "S",
                "rank",
                "eligible",
                "feasible",
                "frequencies_Hz",
            ] {
                if outcome[key] != trial[key] {
                    return Err(format!("Retained {key} differs from committed Rust trial"));
                }
            }
        }
        let p = self
            .guard
            .root
            .join(text(&trial["run_directory"])?)
            .join("native-receipt.yaml");
        if p.exists() && files::yaml(&p, 1 << 20)?["id"] != trial["native"]["execution_id"] {
            return Err("Retained native receipt belongs to another execution".into());
        }
        Ok(())
    }
    fn cancelled(&mut self) -> Result<bool> {
        self.guard.cancelled()
    }
    fn terminal(&mut self, status: &str, reason: &str, detail: &str) -> Result<()> {
        self.guard.terminal(status, reason, detail)
    }
}
