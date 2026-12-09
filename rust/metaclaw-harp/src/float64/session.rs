//! Resident FP64 native CPU endpoint. Every evaluation resets all dynamic
//! state and runs the declared complete source window; cancellation publishes
//! no arrays. Local plans/maps are borrowed immutable owners, never rebuilt in
//! the step loop. Lifecycle and output-persistence costs remain caller-owned.
use super::{
    executor::{Config, Direct, State},
    hybrid::{Hybrid, Plan},
};
use crate::{local_coupling::float64::Maps, whole_device::window_arrays};
use serde_json::{Value, json};
use std::time::Instant;
enum Engine<'a> {
    Direct(Direct<'a>),
    Local(Hybrid<'a>),
}
pub struct Session<'a> {
    engine: Engine<'a>,
    config: Config<'a>,
    mode: &'static str,
    completed_solves: u64,
    attempted_solves: u64,
    closed: bool,
}
impl<'a> Session<'a> {
    pub fn direct(config: Config<'a>, maximum_bytes: usize) -> Result<Self, String> {
        let engine =
            Direct::new(config, maximum_bytes).map_err(|e| format!("FP64 Direct: {e:?}"))?;
        Ok(Self {
            engine: Engine::Direct(engine),
            config,
            mode: "direct",
            completed_solves: 0,
            attempted_solves: 0,
            closed: false,
        })
    }
    pub fn local(
        plan: &'a Plan<'a>,
        maps: Option<&'a Maps<'a>>,
        maximum_bytes: usize,
    ) -> Result<Self, String> {
        let engine =
            Hybrid::new(plan, maps, maximum_bytes).map_err(|e| format!("FP64 local: {e:?}"))?;
        Ok(Self {
            engine: Engine::Local(engine),
            config: plan.config(),
            mode: if maps.is_some() {
                "hybrid_response"
            } else {
                "hybrid"
            },
            completed_solves: 0,
            attempted_solves: 0,
            closed: false,
        })
    }
    pub fn state(&self) -> &State {
        match &self.engine {
            Engine::Direct(e) => e.state(),
            Engine::Local(e) => e.state(),
        }
    }
    pub fn mode(&self) -> &str {
        self.mode
    }
    /// Immutable preparation binding for a scoped process owner. Dynamic
    /// buffers stay owned by this session and release when it is dropped.
    pub fn config(&self) -> Config<'a> {
        self.config
    }
    pub fn completed_solves(&self) -> u64 {
        self.completed_solves
    }
    pub fn attempted_solves(&self) -> u64 {
        self.attempted_solves
    }
    pub fn evaluate(&mut self, mut cancel: impl FnMut() -> bool) -> Result<Value, String> {
        if self.closed {
            return Err("native FP64 session closed".into());
        }
        self.attempted_solves = self
            .attempted_solves
            .checked_add(1)
            .ok_or("native attempt counter overflow")?;
        let start = Instant::now();
        match &mut self.engine {
            Engine::Direct(e) => e.reset(),
            Engine::Local(e) => e.reset(),
        }
        let steps = self.config.pulse.len();
        let completed = match &mut self.engine {
            Engine::Direct(e) => e
                .advance(steps, &mut cancel)
                .map_err(|e| format!("native FP64 Direct: {e:?}"))?,
            Engine::Local(e) => e
                .advance(steps, &mut cancel)
                .map_err(|e| format!("native FP64 local: {e:?}"))?,
        };
        let propagation_s = start.elapsed().as_secs_f64();
        if completed != steps || cancel() {
            return Err(format!(
                "native FP64 cancelled after {completed} complete steps"
            ));
        }
        let s = self.state();
        if s.completed_steps != steps
            || s.port[4] != steps as f64
            || s.observer_samples.iter().any(|&n| n != steps as u64)
        {
            return Err("native FP64 completion counters".into());
        }
        let mut result = window_arrays::from_spectrum(
            self.config.frequencies,
            &s.port_dft,
            self.config.resistance,
        )?;
        // These raw clock-bound observer arrays are retained, not claimed as a
        // normalized application field output. The RF-only finite-window owner
        // refuses observer requests until its own shared field reader is wired.
        result["observer_dft"] = json!(
            s.observer_dft
                .iter()
                .map(|z| [z.re, z.im])
                .collect::<Vec<_>>()
        );
        result["observer_samples"] = json!(s.observer_samples);
        self.completed_solves = self
            .completed_solves
            .checked_add(1)
            .ok_or("native solve counter overflow")?;
        result["native"] = json!({"mode":self.mode,"device":"cpu","precision":"float64/complex128",
            "completed_steps":completed,"dt_s":self.config.dt,"fresh_solve_count":self.completed_solves,
            "attempted_solve_count":self.attempted_solves,"source_clock":if self.mode=="direct"{"(n+1/2)*dt"}else{"n*dt"},
            "observer_e_clock":"(n+1)*dt","observer_h_clock":"(n+1/2)*dt","initial_state":"zero",
            "propagation_s":propagation_s,"complete_cpu_evaluation_s":start.elapsed().as_secs_f64(),
            "timing_scope":"reset, complete propagation and RF/raw-observer extraction; output persistence and outer delivery excluded"});
        Ok(result)
    }
    /// Explicitly invalidate the session. Owned arrays release when it drops;
    /// callers retain that drop/outer process closure separately.
    pub fn close(&mut self) {
        self.closed = true;
    }
}
