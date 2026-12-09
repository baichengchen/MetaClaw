//! Scene-worker adapter to the shared resident multiport owner and extractor.
//! The existing singleton route does not enter this module.
#[path = "../../metaclaw-harp/src/bin/scene_multiport/timing.rs"]
mod request_timing;
#[path = "../../metaclaw-harp/src/bin/scene_multiport/propagation.rs"]
mod propagation;
#[path = "../../metaclaw-harp/src/bin/scene_multiport/cuda.rs"]
mod scene_cuda;
mod scene_driver {
    pub use crate::driver::KernelArena;
    pub fn synchronize(
        arena: &KernelArena,
        _requested: std::time::Duration,
    ) -> Result<std::time::Duration, String> {
        arena.synchronize().map_err(|e| format!("{e:?}"))?;
        Ok(std::time::Duration::from_secs(60))
    }
}
use crate::artifact::write_json;
use metaclaw_harp::scene::ScenePlan;
use scene_cuda::SceneCudaOwner;
use serde_json::{Value, json};
use std::{
    fs::{self, OpenOptions},
    io::Write,
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};
pub(crate) struct Failure {
    pub message: String,
    pub cleanup_verified: bool,
}
fn failure(message: impl ToString, cleanup_verified: bool) -> Failure {
    Failure {
        message: message.to_string(),
        cleanup_verified,
    }
}
fn save_result(
    path: &Path,
    value: &Value,
    control: &propagation::Control<'_>,
    storage_cap: u64,
) -> Result<(), String> {
    let bytes = serde_json::to_vec_pretty(value).map_err(|e| e.to_string())?;
    if bytes.len() as u64 + 1 > storage_cap {
        return Err("Scene multiport result exceeds storage budget".into());
    }
    control.check()?;
    let pending = path.with_extension("json.partial");
    let mut file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&pending)
        .map_err(|e| e.to_string())?;
    file.write_all(&bytes)
        .and_then(|()| file.write_all(b"\n"))
        .and_then(|()| file.sync_all())
        .map_err(|e| e.to_string())?;
    drop(file);
    fs::rename(pending, path).map_err(|e| e.to_string())
}
pub(crate) struct Execution<'a> {
    pub plan: &'a ScenePlan,
    pub run: &'a str,
    pub out: &'a Path,
    pub device: usize,
    pub cap: usize,
    pub cancel: &'a AtomicBool,
    pub deadline: Instant,
    pub total_steps: &'a mut usize,
    pub forwards: &'a mut Vec<Value>,
    pub progress: &'a mut dyn FnMut(usize, usize),
}
impl Execution<'_> {
    pub fn run(&mut self) -> Result<Value, Failure> {
        let started = Instant::now();
        let mut phases = request_timing::Phases::new(started);
        let cancel = self.cancel;
        let cancelled = || cancel.load(Ordering::Acquire);
        let mut control = propagation::Control {
            run_id: self.run,
            deadline: self.deadline,
            cancelled: &cancelled,
            progress: &mut *self.progress,
        };
        control.check().map_err(|e| failure(e, true))?;
        phases.mark("admission");
        let mut prepared = self
            .plan
            .prepare_multiport()
            .map_err(|e| failure(e, true))?;
        let effective = self.plan.effective_settings();
        let host_bytes = prepared
            .estimated_host_bytes(self.plan)
            .map_err(|e| failure(e, true))?;
        let host_cap = effective["host_memory_bytes"]
            .as_u64()
            .ok_or_else(|| failure("Host memory cap is missing", true))?;
        let host_available =
            crate::driver::host_available_memory().map_err(|e| failure(e, true))?;
        if host_bytes as u64 > host_cap.min(host_available.saturating_sub(256 * 1024 * 1024)) {
            return Err(failure(
                "Scene multiport host allocation exceeds available memory or its budget",
                true,
            ));
        }
        let geometry_preparation_s = started.elapsed().as_secs_f64();
        phases.mark("geometry_preparation");
        control.check().map_err(|e| failure(e, true))?;
        let setup = Instant::now();
        let terminals = prepared.terminals();
        let mut owner = SceneCudaOwner::new_with_tiling(
            prepared.config(&terminals, self.plan.excitation_columns()[0]),
            self.device,
            self.cap,
            propagation::allows_tiled_operator(self.plan),
        )
        .map_err(|e| failure(e, false))?;
        let device_preparation_s = setup.elapsed().as_secs_f64();
        phases.mark("device_preparation");
        let work = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            propagation::run(
                self.plan,
                &mut prepared,
                &mut owner,
                &mut control,
                self.forwards,
                self.total_steps,
                &mut phases,
            )
        }))
        .unwrap_or_else(|_| Err("Scene multiport execution panicked".into()));
        let close_started = Instant::now();
        let close = owner.close();
        let close_s = close_started.elapsed().as_secs_f64();
        phases.mark("device_teardown");
        let cleanup = owner.receipt();
        let verified = close.is_ok();
        write_json(&self.out.join("MULTIPORT_CUDA.json"), &cleanup)
            .map_err(|e| failure(e, verified))?;
        close.map_err(|e| failure(e, false))?;
        phases.mark("cuda_receipt_write");
        let work = work.and_then(|v| {
            control.check()?;
            Ok(v)
        });
        let mut result = match work {
            Ok(value) => value,
            Err(reason) if reason == "owner_cancel" || reason == "aggregate_deadline" => {
                let value = json!({"status":"cancelled","native_run_id":self.run,"reason":reason,
                    "gpu_fence_verified":true,"dynamic_state_reset":false,"owned_resources_released":true,
                    "fresh_solve_performed":*self.total_steps>0,"completed_native_forwards":self.forwards,"completed_steps_total":*self.total_steps,
                    "cuda":cleanup});
                write_json(&self.out.join("CANCELLED.json"), &value)
                    .map_err(|e| failure(e, true))?;
                return Ok(value);
            }
            Err(message) => return Err(failure(message, true)),
        };
        result["status"] = json!("completed");
        result["native_run_id"] = json!(self.run);
        result["executor"] = json!(scene_cuda::executor_for_precision(
            cleanup["field_precision"].as_str().ok_or_else(|| failure("Missing CUDA field precision", verified))?
        ));
        result["scene"] = self.plan.scene.clone();
        result["candidate"] = self.plan.candidate.clone();
        result["settings"] = effective;
        result["resource"] = self.plan.resource().clone();
        result["port_ids"] = json!(self.plan.port_ids());
        result["native_forwards"] = json!(self.forwards);
        result["completed_steps_total"] = json!(*self.total_steps);
        result["cuda"] = cleanup;
        result["static_preparation_count"] = json!(1);
        result["host_numerical_bytes"] = json!(host_bytes);
        result["accuracy_qualified"] = json!(false);
        result["field_precision"] = result["cuda"]["field_precision"].clone();
        result["cpml_effective"] = self.plan.cpml_effective().clone();
        phases.mark("result_metadata");
        let phase_table = phases.snapshot();
        result["timing"] = json!({"geometry_preparation_s":geometry_preparation_s,"device_preparation_s":device_preparation_s,
            "preparation_s":geometry_preparation_s+device_preparation_s,"close_s":close_s,"wall_s":phase_table["interval_s"],"phase_table":phase_table,
            "completion_timing_artifact":"REQUEST_TIMING.json"});
        result["artifacts"] =
            json!({"case":"case.json","receipt":"RESULT.json","cuda":"MULTIPORT_CUDA.json","timing":"REQUEST_TIMING.json"});
        let write_started = Instant::now();
        save_result(
            &self.out.join("RESULT.json"),
            &result,
            &control,
            result["settings"]["storage_bytes"]
                .as_u64()
                .ok_or_else(|| failure("Storage cap missing", true))?,
        )
        .map_err(|e| failure(e, true))?;
        let result_write_s = write_started.elapsed().as_secs_f64();
        let request_complete_s = started.elapsed().as_secs_f64();
        let completion = json!({"frozen_wall":result["timing"],"result_write_s":result_write_s,
            "request_complete_s":request_complete_s,"scope":"through durable RESULT.json; this timing receipt write is excluded from itself"});
        write_json(&self.out.join("REQUEST_TIMING.json"), &completion).map_err(|e| failure(e, true))?;
        result["timing"]["result_write_s"] = json!(result_write_s);
        result["timing"]["request_complete_s"] = json!(request_complete_s);
        Ok(result)
    }
}
