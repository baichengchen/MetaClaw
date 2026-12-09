//! Scoped resident FP64 full-grid worker for one original family query.
//! Preparation/qualification are owned by the caller, outside this process
//! loop. The loop owns dynamic arrays and drops them before its close receipt.
//! It neither accepts a serialized admission flag nor selects a faster mode.
use super::{
    window_arrays,
    window_evidence::validate_query,
    window_payload,
    worker::{self, checked, write},
};
use crate::float64::session::Session as Native;
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    time::Instant,
};
mod entry;
pub use entry::run;

#[derive(Clone, Copy)]
pub struct Limits {
    pub maximum_output_bytes: usize,
    pub maximum_queries: usize,
    pub query_seconds: f64,
    pub session_seconds: f64,
}
impl Limits {
    pub fn validate(self) -> Result<(), String> {
        if !(128 << 10..=1 << 30).contains(&self.maximum_output_bytes)
            || !(1..=1024).contains(&self.maximum_queries)
            || !self.query_seconds.is_finite()
            || !(0. < self.query_seconds && self.query_seconds <= 3600.)
            || !self.session_seconds.is_finite()
            || self.session_seconds < self.query_seconds
            || self.session_seconds > 86400.
        {
            return Err("native worker limits".into());
        }
        Ok(())
    }
}
pub struct Session<'a> {
    native: Option<Native<'a>>,
    root: PathBuf,
    canonical: PathBuf,
    query: Value,
    admission: Value,
    limits: Limits,
    remaining: usize,
    control_remaining: usize,
    started: Instant,
    attempted_queries: usize,
    completed: u64,
    attempted_steps: usize,
    mode: String,
    poisoned: bool,
}
impl<'a> Session<'a> {
    /// `native` must come from Direct preparation or an in-process native
    /// qualification token. Metadata does not construct or admit an engine.
    pub fn new(
        native: Native<'a>,
        root: &Path,
        query: &Value,
        limits: Limits,
        admission: Value,
    ) -> Result<Self, String> {
        limits.validate()?;
        validate_query(query)?;
        if native.config().observer.is_some()
            || query["frequencies_hz"] != json!(native.config().frequencies)
            || native.completed_solves() != 0
            || native.attempted_solves() != 0
        {
            return Err(
                "native worker requires fresh RF-only state and exact frequency binding".into(),
            );
        }
        checked(root.parent().ok_or("native session parent")?)?;
        if !root.is_absolute()
            || root
                .file_name()
                .and_then(|s| s.to_str())
                .is_none_or(|s| !worker::safe_id(s))
        {
            return Err("safe absolute native session directory required".into());
        }
        fs::create_dir(root).map_err(|e| e.to_string())?;
        checked(root)?;
        let canonical = root.canonicalize().map_err(|e| e.to_string())?;
        let mode = native.mode().to_owned();
        let mut owner = Self {
            native: Some(native),
            root: root.to_owned(),
            canonical,
            query: query.clone(),
            admission,
            limits,
            remaining: limits.maximum_output_bytes - (64 << 10),
            control_remaining: 64 << 10,
            started: Instant::now(),
            attempted_queries: 0,
            completed: 0,
            attempted_steps: 0,
            mode,
            poisoned: false,
        };
        write(
            &owner.root.join("ADMISSION.json"),
            &json!({"query":owner.query,"admission":owner.admission,
            "actual_mode":owner.mode,"actual_device":"cpu","precision":"float64/complex128","native_trajectory_qualification_owner":"caller-held immutable owner; metadata is not admission"}),
            &mut owner.control_remaining,
        )?;
        Ok(owner)
    }
    fn owner(&self) -> Result<(), String> {
        checked(&self.root)?;
        if self.root.canonicalize().map_err(|e| e.to_string())? != self.canonical {
            return Err("native session directory owner changed".into());
        }
        Ok(())
    }
    pub fn deadline_reached(&self) -> bool {
        self.started.elapsed().as_secs_f64() >= self.limits.session_seconds
    }
    pub fn fresh_solve_count(&self) -> u64 {
        self.completed
    }
    pub fn evaluate(
        &mut self,
        id: &str,
        query: &Value,
        mut cancel: impl FnMut() -> bool,
    ) -> Result<Value, String> {
        if self.native.is_none() || self.poisoned {
            return Err("native worker closed or publication poisoned".into());
        }
        self.owner()?;
        validate_query(query)?;
        if query != &self.query {
            return Err(
                "fixed native query changed; release and reconstruct its physical owner".into(),
            );
        }
        if !worker::safe_id(id)
            || self.attempted_queries >= self.limits.maximum_queries
            || self.deadline_reached()
        {
            return Err("native request identity/count/deadline refused".into());
        }
        let directory = self.root.join(id);
        fs::create_dir(&directory).map_err(|e| e.to_string())?;
        checked(&directory)?;
        self.attempted_queries += 1;
        let begin = Instant::now();
        let before = self.completed;
        let mut propagated = 0;
        let operation = (|| -> Result<Value, String> {
            write(&directory.join("QUERY.json"), query, &mut self.remaining)?;
            let count = query["frequencies_hz"]
                .as_array()
                .ok_or("frequencies")?
                .len();
            if count
                .checked_mul(4096)
                .and_then(|n| n.checked_add(65536))
                .is_none_or(|n| n > self.remaining)
            {
                return Err("native complete output budget".into());
            }
            let start = self.started;
            let limits = self.limits;
            let native = self.native.as_mut().ok_or("closed native owner")?;
            let outcome = native.evaluate(|| {
                cancel()
                    || begin.elapsed().as_secs_f64() >= limits.query_seconds
                    || start.elapsed().as_secs_f64() >= limits.session_seconds
            });
            propagated = native.state().completed_steps;
            self.completed = native.completed_solves();
            let mut result = outcome?;
            if cancel() {
                return Err("native cancelled before publication".into());
            }
            result["schema"] = json!("metaclaw.harp-finite-window-native-result/1");
            result["request_id"] = json!(id);
            result["query"] = query.clone();
            result["family_id"] = query["family_id"].clone();
            result["model_id"] = self.admission["model_id"].clone();
            result["actual_mode"] = json!(self.mode);
            result["actual_device"] = json!("cpu");
            result["precision"] = json!("float64/complex128");
            result["publication_origin"] = json!("fresh_production");
            result["initial_setup_wall_s"] = self.admission["load_and_admission_s"].clone();
            result["physical_convergence"] = json!("not_established");
            let output = Instant::now();
            window_arrays::validate(&result)?;
            let payload_bytes = window_payload::save_arrays(
                &directory.join("payload.npz"),
                &result,
                &mut self.remaining,
            )?;
            result["output_wall_s"] = json!(output.elapsed().as_secs_f64());
            result["complete_evaluation_wall_s"] = json!(begin.elapsed().as_secs_f64());
            result["timing_scope"] = json!(
                "fresh reset/full FP64 propagation/RF extraction/durable eight-array payload; one-time caller preparation and qualification separate; delivery includes RESULT readback and completion publication"
            );
            let result_bytes = write(&directory.join("RESULT.json"), &result, &mut self.remaining)?;
            self.owner()?;
            if cancel()
                || begin.elapsed().as_secs_f64() >= self.limits.query_seconds
                || self.deadline_reached()
            {
                return Err(
                    "native cancel/deadline after partial output; no completion marker".into(),
                );
            }
            let delivery = json!({"schema":"metaclaw.finite-window-native-delivery/1","request_id":id,"payload_file":"payload.npz","payload_bytes":payload_bytes,"result_file":"RESULT.json","result_bytes":result_bytes,
                "query_file":"QUERY.json","fresh_solve_count":self.completed,"completed_steps":propagated,"request_to_result_readback_s":begin.elapsed().as_secs_f64(),"durable_file_contents_read_back":true,"required_array_count":8,"native_fallback_calls":0});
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
        self.attempted_steps = self
            .attempted_steps
            .checked_add(propagated)
            .ok_or("native step counter overflow")?;
        match operation {
            Ok(value) => Ok(value),
            Err(error) => {
                let failure = json!({"event":"failed","request_id":id,"error":error,"elapsed_s":begin.elapsed().as_secs_f64(),"fresh_solve_count_before":before,"fresh_solve_count_after":self.completed,"completed_steps_this_attempt":propagated,"completion_published":false});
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
                        "{error}; failure receipt unavailable; native worker poisoned"
                    ));
                }
                Ok(failure)
            }
        }
    }
    pub fn close(&mut self, reason: &str) -> Result<Value, String> {
        let mut native = self.native.take().ok_or("native worker already closed")?;
        native.close();
        drop(native);
        let receipt = json!({"event":"closed","reason":reason,"attempted_queries":self.attempted_queries,
            "fresh_solve_count":self.completed,"full_grid_steps":self.attempted_steps,"owned_dynamic_resources_released":true,
            "immutable_preparation_lifetime":"caller scope until process exit","gpu_context_created":false,"session_wall_s":self.started.elapsed().as_secs_f64(),"poisoned":self.poisoned});
        self.owner()?;
        write(
            &self.root.join("CLOSED.json"),
            &receipt,
            &mut self.control_remaining,
        )?;
        Ok(receipt)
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
