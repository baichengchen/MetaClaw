//! Resident original finite-window owner. The immutable model and qualification
//! bundle are admitted once; every production result advances fresh counters.
use super::{
    original::OriginalFamily,
    window,
    window_evaluator::{Evaluator, validate_result},
    window_evidence::WindowEvidence,
    window_payload,
    worker::{self, checked, write},
};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    time::Instant,
};
#[derive(Clone, Copy)]
pub struct Limits {
    pub numerical: window::Limits,
    pub maximum_output_bytes: usize,
    pub maximum_queries: usize,
    pub query_seconds: f64,
    pub session_seconds: f64,
}
pub struct Session<'a> {
    evaluator: Evaluator<'a>,
    root: PathBuf,
    canonical: PathBuf,
    limits: Limits,
    remaining: usize,
    admission: Value,
    started: Instant,
    queries: usize,
    closed: bool,
    poisoned: bool,
}
impl<'a> Session<'a> {
    pub fn new(
        model: &'a OriginalFamily,
        evidence: &'a WindowEvidence,
        root: &Path,
        limits: Limits,
        admission: Value,
    ) -> Result<Self, String> {
        if limits.maximum_output_bytes < 16384
            || limits.maximum_output_bytes > 1 << 30
            || limits.maximum_queries == 0
            || limits.maximum_queries > 1024
            || !limits.query_seconds.is_finite()
            || !(0. < limits.query_seconds && limits.query_seconds <= 3600.)
            || !limits.session_seconds.is_finite()
            || limits.session_seconds < limits.query_seconds
            || limits.session_seconds > 86400.
        {
            return Err("finite-window worker limits".into());
        }
        checked(root.parent().ok_or("session parent")?)?;
        if !root.is_absolute()
            || root
                .file_name()
                .and_then(|s| s.to_str())
                .is_none_or(|s| !worker::safe_id(s))
        {
            return Err("safe absolute session directory required".into());
        }
        let evaluator = Evaluator::new(model, evidence, limits.numerical)?;
        fs::create_dir(root).map_err(|e| e.to_string())?;
        checked(root)?;
        let canonical = root.canonicalize().map_err(|e| e.to_string())?;
        let mut session = Self {
            evaluator,
            root: root.to_owned(),
            canonical,
            limits,
            remaining: limits.maximum_output_bytes,
            admission,
            started: Instant::now(),
            queries: 0,
            closed: false,
            poisoned: false,
        };
        write(
            &session.root.join("ADMISSION.json"),
            &session.admission,
            &mut session.remaining,
        )?;
        Ok(session)
    }
    fn owner(&self) -> Result<(), String> {
        checked(&self.root)?;
        if self.root.canonicalize().map_err(|e| e.to_string())? != self.canonical {
            return Err("session owner changed".into());
        }
        Ok(())
    }
    pub fn deadline_reached(&self) -> bool {
        self.started.elapsed().as_secs_f64() >= self.limits.session_seconds
    }
    pub fn fresh_solve_count(&self) -> u64 {
        self.evaluator.fresh_solve_count()
    }
    pub fn evaluate(
        &mut self,
        id: &str,
        query: &Value,
        mut cancel: impl FnMut() -> bool,
    ) -> Result<Value, String> {
        if self.closed || self.poisoned {
            return Err("worker closed or publication owner poisoned".into());
        }
        self.owner()?;
        if !worker::safe_id(id)
            || self.queries >= self.limits.maximum_queries
            || self.deadline_reached()
        {
            return Err("request identity/count/deadline refused".into());
        }
        let directory = self.root.join(id);
        fs::create_dir(&directory).map_err(|e| e.to_string())?;
        checked(&directory)?;
        self.queries += 1;
        let begin = Instant::now();
        let before = self.fresh_solve_count();
        let operation = (|| -> Result<Value, String> {
            write(&directory.join("QUERY.json"), query, &mut self.remaining)?;
            self.evaluator
                .set_query(query, "reduced", "whole_device_window", "cpu", "float64")?;
            let count = query["frequencies_hz"]
                .as_array()
                .ok_or("frequencies")?
                .len();
            if count
                .checked_mul(4096)
                .and_then(|v| v.checked_add(65536))
                .is_none_or(|v| v > self.remaining)
            {
                return Err("complete output storage budget".into());
            }
            let session_start = self.started;
            let mut result = self.evaluator.evaluate(|| {
                cancel()
                    || begin.elapsed().as_secs_f64() >= self.limits.query_seconds
                    || session_start.elapsed().as_secs_f64() >= self.limits.session_seconds
            })?;
            let output_start = Instant::now();
            if cancel() {
                return Err("cancelled before publication".into());
            }
            result["request_id"] = json!(id);
            result["artifact_bytes"] = self.admission["artifact_bytes"].clone();
            result["initial_setup_wall_s"] = self.admission["load_and_admission_s"].clone();
            result["worker_cost_scope"] = json!({"admission":self.admission,"admission_charged_once_per_worker":true,"native_fallback_calls":0,"operational_reference_solves":0});
            let payload_bytes = window_payload::save(
                &directory.join("payload.npz"),
                query,
                &result,
                &mut self.remaining,
            )?;
            result["output_wall_s"] = json!(output_start.elapsed().as_secs_f64());
            result["complete_evaluation_wall_s"] = json!(begin.elapsed().as_secs_f64());
            result["timing_scope"] = json!(
                "initial setup is charged once per worker; complete evaluation includes admitted query, fresh reduced solve and durable eight-array payload; DELIVERY.json separately includes RESULT readback and completion marker"
            );
            validate_result(query, &result)?;
            let result_bytes = write(&directory.join("RESULT.json"), &result, &mut self.remaining)?;
            self.owner()?;
            if cancel()
                || begin.elapsed().as_secs_f64() >= self.limits.query_seconds
                || self.deadline_reached()
            {
                return Err("cancel/deadline after partial output; no completion marker".into());
            }
            let delivery = json!({"schema":"metaclaw.finite-window-worker-delivery/1","request_id":id,"payload_file":"payload.npz","payload_bytes":payload_bytes,"result_file":"RESULT.json","result_bytes":result_bytes,"query_file":"QUERY.json","fresh_solve_count":self.fresh_solve_count(),"request_to_result_readback_s":begin.elapsed().as_secs_f64(),"durable_file_contents_read_back":true,"required_array_count":8,"native_fallback_calls":0,"full_grid_update_calls":0});
            write(
                &directory.join("DELIVERY.json"),
                &delivery,
                &mut self.remaining,
            )?;
            write(
                &directory.join("complete.pending"),
                &delivery,
                &mut self.remaining,
            )?;
            fs::rename(
                directory.join("complete.pending"),
                directory.join("complete.json"),
            )
            .map_err(|e| e.to_string())?;
            Ok(
                json!({"event":"result","request_id":id,"result":result,"delivery":delivery,"output_directory":directory,"request_to_completion_marker_s":begin.elapsed().as_secs_f64()}),
            )
        })();
        match operation {
            Ok(v) => Ok(v),
            Err(error) => {
                let failure = json!({"event":"failed","request_id":id,"error":error,"elapsed_s":begin.elapsed().as_secs_f64(),"fresh_solve_count_before":before,"fresh_solve_count_after":self.fresh_solve_count(),"last_factor_attempt":{"condition":self.evaluator.last_factor_attempt().eigenvector_condition,"relative_defect":self.evaluator.last_factor_attempt().eigen_relative_defect,"backward_error":self.evaluator.last_factor_attempt().backward_error,"window_amplified_backward":self.evaluator.last_factor_attempt().window_amplified_backward},"native_fallback_calls":0,"completion_published":false});
                if self.owner().is_err()
                    || write(
                        &directory.join("FAILURE.json"),
                        &failure,
                        &mut self.remaining,
                    )
                    .is_err()
                {
                    self.poisoned = true;
                    return Err(format!(
                        "{error}; failed to retain failure; worker poisoned"
                    ));
                }
                Ok(failure)
            }
        }
    }
    pub fn close(&mut self, reason: &str) -> Result<Value, String> {
        if self.closed {
            return Err("worker already closed".into());
        }
        self.evaluator.close();
        self.closed = true;
        let receipt = json!({"event":"closed","reason":reason,"attempted_queries":self.queries,"fresh_solve_count":self.fresh_solve_count(),"owned_numerical_resources_released":true,"gpu_context_created":false,"full_grid_steps":0,"session_wall_s":self.started.elapsed().as_secs_f64(),"poisoned":self.poisoned});
        self.owner()?;
        write(
            &self.root.join("CLOSED.json"),
            &receipt,
            &mut self.remaining,
        )?;
        Ok(receipt)
    }
}
impl Drop for Session<'_> {
    fn drop(&mut self) {
        self.evaluator.close();
    }
}
impl super::protocol::Session for Session<'_> {
    fn deadline_reached(&self) -> bool {
        Session::deadline_reached(self)
    }
    fn fresh_solve_count(&self) -> u64 {
        Session::fresh_solve_count(self)
    }
    fn evaluate(
        &mut self,
        id: &str,
        query: &Value,
        cancel: impl FnMut() -> bool,
    ) -> Result<Value, String> {
        Session::evaluate(self, id, query, cancel)
    }
    fn close(&mut self, reason: &str) -> Result<Value, String> {
        Session::close(self, reason)
    }
}
