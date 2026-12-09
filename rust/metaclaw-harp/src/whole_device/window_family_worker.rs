//! Durable protocol owner for the scoped original family dispatcher. The
//! reduced-only worker remains unchanged. Immutable family/query and selected
//! numerical owners outlive this loop, and close releases dynamic state.
use super::{
    window_dispatcher::Selected,
    window_native_worker::Limits,
    window_payload,
    worker::{self, checked, write},
};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    time::Instant,
};
mod entry;
pub use entry::run;
pub use entry::run_with_backend;
/// Frozen deployment identity used by both the worker and its read-only host.
pub fn runtime_identity(package: &Value) -> Value {
    json!({"package_identity":package,"numerical_runtime":"rust","device":"cpu","precision":"float64/complex128","cpu_threads":1,"worker_profile":"finite_window_family_cpu"})
}
pub struct Session<'s, 'a> {
    selected: &'s mut Selected<'a>,
    root: PathBuf,
    canonical: PathBuf,
    limits: Limits,
    remaining: usize,
    control_remaining: usize,
    start: Instant,
    attempted: usize,
    closed: bool,
    poisoned: bool,
}
impl<'s, 'a> Session<'s, 'a> {
    pub fn new(
        selected: &'s mut Selected<'a>,
        root: &Path,
        limits: Limits,
        admission: &Value,
    ) -> Result<Self, String> {
        limits.validate()?;
        checked(root.parent().ok_or("family owner parent")?)?;
        if !root.is_absolute()
            || root
                .file_name()
                .and_then(|v| v.to_str())
                .is_none_or(|v| !worker::safe_id(v))
        {
            return Err("safe new family owner directory required".into());
        }
        fs::create_dir(root).map_err(|e| e.to_string())?;
        checked(root)?;
        let canonical = root.canonicalize().map_err(|e| e.to_string())?;
        let mut value = Self {
            selected,
            root: root.to_owned(),
            canonical,
            limits,
            remaining: limits.maximum_output_bytes - (64 << 10),
            control_remaining: 64 << 10,
            start: Instant::now(),
            attempted: 0,
            closed: false,
            poisoned: false,
        };
        write(
            &root.join("ADMISSION.json"),
            admission,
            &mut value.control_remaining,
        )?;
        Ok(value)
    }
    fn owner(&self) -> Result<(), String> {
        checked(&self.root)?;
        if self.root.canonicalize().map_err(|e| e.to_string())? != self.canonical {
            return Err("family owner directory changed".into());
        }
        Ok(())
    }
    pub fn deadline_reached(&self) -> bool {
        self.start.elapsed().as_secs_f64() >= self.limits.session_seconds
    }
    pub fn fresh_solve_count(&self) -> u64 {
        self.selected.fresh_solve_count()
    }
    pub fn evaluate(
        &mut self,
        id: &str,
        query: &Value,
        mut cancel: impl FnMut() -> bool,
    ) -> Result<Value, String> {
        if self.closed || self.poisoned {
            return Err("family worker closed/poisoned".into());
        }
        self.owner()?;
        if !worker::safe_id(id)
            || query != self.selected.query()
            || self.attempted >= self.limits.maximum_queries
            || self.deadline_reached()
        {
            return Err("family request identity/query/count/deadline".into());
        }
        let directory = self.root.join(id);
        fs::create_dir(&directory).map_err(|e| e.to_string())?;
        checked(&directory)?;
        self.attempted += 1;
        let start = Instant::now();
        let before = self.fresh_solve_count();
        let outcome = (|| -> Result<Value, String> {
            let count = query["frequencies_hz"]
                .as_array()
                .ok_or("frequencies")?
                .len();
            if count
                .checked_mul(8192)
                .and_then(|n| n.checked_add(65536))
                .is_none_or(|n| n > self.remaining)
            {
                return Err("complete family output budget".into());
            }
            write(&directory.join("QUERY.json"), query, &mut self.remaining)?;
            let session_start = self.start;
            let limits = self.limits;
            let mut result=self.selected.evaluate(query,|output|{
                let n=window_payload::save_arrays(&directory.join("payload.npz"),output,&mut self.remaining)?;
                Ok(json!({"payload_file":"payload.npz","payload_bytes":n,"required_array_count":8,"durable_file_contents_read_back":true}))
            },||cancel() || start.elapsed().as_secs_f64()>=limits.query_seconds || session_start.elapsed().as_secs_f64()>=limits.session_seconds)?;
            result["request_id"] = json!(id);
            let bytes = write(&directory.join("RESULT.json"), &result, &mut self.remaining)?;
            self.owner()?;
            if cancel()
                || start.elapsed().as_secs_f64() >= limits.query_seconds
                || self.deadline_reached()
            {
                return Err("family cancel/deadline after partial output".into());
            }
            let delivery = json!({"schema":"metaclaw.finite-window-family-delivery/1","request_id":id,"result_file":"RESULT.json","result_bytes":bytes,"query_file":"QUERY.json","payload":result["payload_receipt"],"fresh_solve_count":self.fresh_solve_count(),"request_to_result_readback_s":start.elapsed().as_secs_f64(),"publication_origin":result["evidence"]["publication_origin"]});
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
            if cancel()
                || start.elapsed().as_secs_f64() >= limits.query_seconds
                || self.deadline_reached()
            {
                return Err("family cancellation before completion commit".into());
            }
            fs::rename(
                directory.join("complete.pending"),
                directory.join("complete.json"),
            )
            .map_err(|e| e.to_string())?;
            Ok(
                json!({"event":"result","request_id":id,"result":result,"delivery":delivery,"output_directory":directory,"request_to_completion_marker_s":start.elapsed().as_secs_f64()}),
            )
        })();
        match outcome {
            Ok(v) => Ok(v),
            Err(error) => {
                let failure = json!({"event":"failed","request_id":id,"error":error,"elapsed_s":start.elapsed().as_secs_f64(),"fresh_solve_count_before":before,"fresh_solve_count_after":self.fresh_solve_count(),"completion_published":false});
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
                        "{error}; failure receipt unavailable; family worker poisoned"
                    ));
                }
                Ok(failure)
            }
        }
    }
    pub fn close(&mut self, reason: &str) -> Result<Value, String> {
        if self.closed {
            return Err("family worker already closed".into());
        }
        self.closed = true;
        let numerical = self.selected.close();
        let released = numerical["selected_dynamic_owner_released"] == true;
        let receipt = json!({"event":"closed","reason":reason,"attempted_queries":self.attempted,"fresh_solve_count":self.fresh_solve_count(),"numerical_close":numerical,"owned_numerical_resources_released":released,"gpu_context_created":numerical["gpu_context_created"],"session_wall_s":self.start.elapsed().as_secs_f64(),"poisoned":self.poisoned});
        self.owner()?;
        write(
            &self.root.join("CLOSED.json"),
            &receipt,
            &mut self.control_remaining,
        )?;
        if !released {
            return Err(format!("family numerical cleanup failed: {receipt}"));
        }
        Ok(receipt)
    }
}
impl super::protocol::Session for Session<'_, '_> {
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
