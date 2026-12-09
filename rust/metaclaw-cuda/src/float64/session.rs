//! Fresh complete-window GPU endpoint for the shared original family caller.
use super::{CudaNative, Mode};
use metaclaw_harp::{
    float64::backend::{self, Factory, Input, NativeSession, Owner},
    whole_device::window_arrays,
};
use serde_json::{Value, json};
use std::time::Instant;
pub struct CudaFactory<'a> {
    pub ptx: &'a str,
    pub device: i32,
    pub allocation_cap: usize,
    pub reserve_bytes: usize,
}
struct Session {
    owner: Option<CudaNative>,
    frequencies: Vec<f64>,
    resistance: f64,
    steps: usize,
    dt: f64,
    mode: &'static str,
    attempted: u64,
    completed: u64,
}
impl Factory for CudaFactory<'_> {
    fn device(&self) -> &'static str {
        "cuda"
    }
    fn create<'a>(&self, input: Input<'a>, maximum_bytes: usize) -> Result<Owner<'a>, String> {
        let config = match &input {
            Input::Direct(c) => **c,
            Input::Local { plan, .. } => plan.config(),
        };
        let mode = match &input {
            Input::Direct(_) => Mode::Direct(&config),
            Input::Local { plan, maps: None } => Mode::Hybrid(plan),
            Input::Local {
                plan,
                maps: Some(m),
            } => Mode::LocalResponse(plan, m),
        };
        let name = mode.name();
        let required = mode
            .allocation_bytes()
            .map_err(|e| format!("FP64 allocation {e:?}"))?;
        // Qualification can prepare several alternatives. Observe headroom
        // immediately before each owner, not only at the process ready probe.
        let resources = crate::driver::resource_probe(self.device)
            .map_err(|e| format!("FP64 allocation resource probe {e:?}"))?;
        let cap = resources
            .admit_allocation(
                required,
                self.allocation_cap.min(maximum_bytes),
                self.reserve_bytes,
            )
            .map_err(|e| format!("FP64 device admission {e:?}"))?;
        let owner = CudaNative::new(mode, self.ptx, self.device, cap)
            .map_err(|e| format!("FP64 CUDA setup {e:?}"))?;
        Ok(backend::Owner::new(Box::new(Session {
            owner: Some(owner),
            frequencies: config.frequencies.to_vec(),
            resistance: config.resistance,
            steps: config.pulse.len(),
            dt: config.dt,
            mode: name,
            attempted: 0,
            completed: 0,
        })))
    }
}
impl NativeSession for Session {
    fn evaluate(&mut self, cancel: &mut dyn FnMut() -> bool) -> Result<Value, String> {
        let owner = self.owner.as_mut().ok_or("FP64 GPU session closed")?;
        self.attempted = self.attempted.checked_add(1).ok_or("attempt counter")?;
        let start = Instant::now();
        owner.reset().map_err(|e| format!("FP64 reset {e:?}"))?;
        let completed = owner
            .advance(self.steps, &mut *cancel)
            .map_err(|e| format!("FP64 propagation {e:?}"))?;
        if completed != self.steps || cancel() {
            return Err(format!(
                "FP64 CUDA cancelled after {completed} complete steps"
            ));
        }
        let o = owner.outputs().map_err(|e| format!("FP64 output {e:?}"))?;
        if o.port[4] != self.steps as f64
            || o.observer_samples.iter().any(|&n| n != self.steps as u64)
        {
            return Err("FP64 CUDA complete clock".into());
        }
        let mut result =
            window_arrays::from_spectrum(&self.frequencies, &o.port_dft, self.resistance)?;
        result["observer_dft"] = json!(
            o.observer_dft
                .iter()
                .map(|z| [z.re, z.im])
                .collect::<Vec<_>>()
        );
        result["observer_samples"] = json!(o.observer_samples);
        self.completed = self.completed.checked_add(1).ok_or("solve counter")?;
        result["native"] = json!({"mode":self.mode,"device":"cuda","precision":"float64/complex128","completed_steps":completed,"dt_s":self.dt,"fresh_solve_count":self.completed,"attempted_solve_count":self.attempted,"source_clock":if self.mode=="direct"{"(n+1/2)*dt"}else{"n*dt"},"observer_e_clock":"(n+1)*dt","observer_h_clock":"(n+1/2)*dt","initial_state":"zero","propagation_s":o.propagation_wall_s,"propagation_gpu_s":o.propagation_gpu_s,"complete_gpu_evaluation_s":start.elapsed().as_secs_f64(),"explicit_allocation_bytes":owner.allocated_bytes(),"timing_scope":"reset, full FP64 propagation, fence/finite check, compact device readback and RF/raw-observer extraction; immutable preparation/JIT and output delivery separate"});
        Ok(result)
    }
    fn close(&mut self) -> Result<Value, String> {
        if let Some(owner) = self.owner.take() {
            owner
                .close()
                .map_err(|e| format!("FP64 CUDA close {e:?}"))?;
        }
        Ok(
            json!({"device":"cuda","explicit_close":true,"gpu_context_created":true,"gpu_fence_verified":true,"owned_resources_released":true}),
        )
    }
}
