//! Separate original REAL=double owner. Dense CPML, rank-one PEC ports,
//! admitted exterior observers and, on the Direct route ([`Mode::Physical`]),
//! surface-admittance copper, the uniform-current port mode and the closed
//! power monitor. The frozen FP32 owner is unchanged.
//! CUDA uses projected full/local maps as the original CUDA implementation did;
//! CPU full-local inverse-after-RHS rounding is a separate differential oracle.
use crate::driver::KernelArena;
use metaclaw_contracts::{ApiError, ErrorCode};
use metaclaw_harp::{
    float64::{
        executor::{Config, Physics, State},
        hybrid::Plan,
    },
    local_coupling::float64::Maps,
    observe::Complex64,
};
use std::time::Instant;
pub mod session;
mod operator_probe;
pub(crate) mod slab;
mod storage;
mod sweep_dft;
use storage::{Buffers, invalid};

/// A validated local plan and, optionally, its exact projected response basis.
/// No caller-supplied raw matrix can bypass physical/local-support admission.
pub enum Mode<'a> {
    Direct(&'a Config<'a>),
    /// Direct with an admitted FP64 terminal, copper and power monitor. The
    /// distributed-edge terminal is refused on this device route.
    Physical(&'a Config<'a>, &'a Physics<'a>),
    /// Direct with compact causal dielectric poles. The electric coefficients
    /// already include this binding's trapezoidal denominator.
    Dispersive(&'a Config<'a>, &'a Physics<'a>, &'a metaclaw_harp::dispersive_scene::PreparedDispersion),
    Hybrid(&'a Plan<'a>),
    LocalResponse(&'a Plan<'a>, &'a Maps<'a>),
}
impl Mode<'_> {
    pub fn config(&self) -> Config<'_> {
        match self {
            Self::Direct(c) | Self::Physical(c, _) | Self::Dispersive(c, _, _) => **c,
            Self::Hybrid(p) | Self::LocalResponse(p, _) => p.config(),
        }
    }
    /// Bound physics; the original rank-one contract except on `Physical`.
    pub fn physics(&self) -> Physics<'_> {
        match self {
            Self::Physical(_, p) | Self::Dispersive(_, p, _) => **p,
            _ => Physics::default(),
        }
    }
    pub fn name(&self) -> &'static str {
        match self {
            Self::Direct(_) | Self::Physical(..) | Self::Dispersive(..) => "direct",
            Self::Hybrid(_) => "hybrid",
            Self::LocalResponse(_, _) => "hybrid_response",
        }
    }
    /// Exact device allocation roster, excluding CUDA context/module/graph
    /// driver overhead. No CUDA context or numerical state is created.
    pub fn allocation_bytes(&self) -> Result<usize, ApiError> {
        storage::allocation_bytes(self)
    }
    pub fn dispersion(&self) -> Option<&metaclaw_harp::dispersive_scene::PreparedDispersion> {
        match self { Self::Dispersive(_, _, d) if !d.indices.is_empty() => Some(d), _ => None }
    }
}

pub struct CudaNative {
    arena: KernelArena,
    buffers: Buffers,
    module: usize,
    graph: usize,
    completed: usize,
    total: usize,
    failed: bool,
    solve_counter: u64,
    wall_s: f64,
    gpu_s: f64,
    field_dft: Option<sweep_dft::FieldDft>,
    cap: usize,
    dt: f64,
    field_dft_supported: bool,
    sweep_resistance: Option<f64>,
}
pub struct Outputs {
    pub port: [f64; 5],
    pub port_dft: Vec<Complex64>,
    pub history: Vec<[f64; 3]>,
    pub observer_dft: Vec<Complex64>,
    pub observer_samples: Vec<u64>,
    /// Copper auxiliary state, row-major `surface x pole` (empty without Cu).
    pub copper_state: Vec<f64>,
    /// Closed-surface monitor DFT, row-major `monitor x frequency`.
    pub surface_dft: Vec<Complex64>,
    /// Element, frequency, midpoint V/I/resistor-V/resistor-I.
    pub lumped_dft: Vec<Complex64>,
    pub completed_steps: usize,
    pub solve_counter: u64,
    pub propagation_wall_s: f64,
    pub propagation_gpu_s: f64,
}
impl CudaNative {
    /// Native allocation requires prior caller resource admission. Every owned
    /// device allocation, including descriptors and sentinels, is charged.
    pub fn new(mode: Mode<'_>, ptx: &str, device: i32, cap: usize) -> Result<Self, ApiError> {
        storage::admit(&mode, cap)?;
        let mut arena = KernelArena::create(device)?;
        let setup = (|| {
            let module = arena.load_ptx(ptx)?;
            let buffers = Buffers::new(&mut arena, &mode, cap)?;
            arena.begin_capture()?;
            for &(name, descriptor, count) in &buffers.stages {
                // SAFETY: Buffers binds the exact ABI, disjoint write sets and
                // ordered stages to this arena's live, validated allocations.
                unsafe {
                    arena.launch_descriptor(module, name, descriptor, count)?;
                }
            }
            let graph = arena.end_capture()?;
            Ok((module, buffers, graph))
        })();
        let (module, buffers, graph) = match setup {
            Ok(v) => v,
            Err(e) => {
                return match arena.close() {
                    Ok(()) => Err(e),
                    Err(cleanup) => Err(ApiError::new(
                        ErrorCode::CleanupFailed,
                        format!("FP64 setup {e:?}; cleanup {cleanup:?}"),
                    )),
                };
            }
        };
        Ok(Self {
            arena,
            buffers,
            module,
            graph,
            completed: 0,
            total: mode.config().pulse.len(),
            failed: false,
            solve_counter: 0,
            wall_s: 0.,
            gpu_s: 0.,
            field_dft: None,
            cap,
            dt: mode.config().dt,
            field_dft_supported: matches!(mode, Mode::Direct(_) | Mode::Physical(..)),
            sweep_resistance: match (&mode, mode.physics().terminal) {
                (Mode::Direct(_) | Mode::Physical(..) | Mode::Dispersive(..),
                    metaclaw_harp::float64::executor::Terminal::RankOne
                    | metaclaw_harp::float64::executor::Terminal::Uniform(_)) => {
                    Some(mode.config().resistance)
                }
                _ => None,
            },
        })
    }
    pub fn allocated_bytes(&self) -> usize {
        self.buffers.bytes + self.field_dft.as_ref().map_or(0, |dft| dft.bytes)
    }
    pub fn completed_steps(&self) -> usize {
        self.completed
    }
    pub(crate) fn sweep_resistance(&self) -> Option<f64> {
        self.sweep_resistance
    }
    pub fn failed(&self) -> bool {
        self.failed
    }
    pub fn reset(&mut self) -> Result<(), ApiError> {
        self.arena.synchronize()?;
        for &id in &self.buffers.dynamic {
            self.arena.zero(id)?;
        }
        if let Some(dft) = &self.field_dft {
            self.arena.zero(dft.accum)?;
        }
        self.arena.synchronize()?;
        self.completed = 0;
        self.failed = false;
        self.wall_s = 0.;
        self.gpu_s = 0.;
        Ok(())
    }
    /// Cancellation is checked before each submitted complete step. Completion
    /// is fenced every 64 steps and before return, including early cancellation.
    pub fn advance(
        &mut self,
        count: usize,
        mut cancel: impl FnMut() -> bool,
    ) -> Result<usize, ApiError> {
        if self.failed || count > self.total.saturating_sub(self.completed) {
            return Err(invalid("FP64 invalid trajectory clock"));
        }
        let before = self.completed;
        let start = Instant::now();
        let result = (|| {
            self.arena.begin_timing()?;
            for _ in 0..count {
                if cancel() {
                    break;
                }
                self.arena.replay(self.graph)?;
                if let Some(dft) = &self.field_dft {
                    self.arena.replay(dft.graph)?;
                }
                self.completed += 1;
                if self.completed.is_multiple_of(64) {
                    self.arena.synchronize()?;
                }
            }
            self.arena.synchronize()?;
            self.gpu_s += self.arena.finish_timing()?;
            self.verify_finite()?;
            if before < self.total && self.completed == self.total {
                self.solve_counter += 1;
            }
            Ok(self.completed - before)
        })();
        self.wall_s += start.elapsed().as_secs_f64();
        if result.is_err() {
            self.failed = true;
        }
        result
    }
    pub fn verify_finite(&self) -> Result<(), ApiError> {
        self.arena.synchronize()?;
        self.arena.zero(self.buffers.finite_flag)?;
        for &(descriptor, count) in &self.buffers.finite {
            // SAFETY: Each descriptor covers one complete live FP64 allocation;
            // the shared finite kernel only atomically writes its owned flag.
            unsafe {
                self.arena
                    .launch_descriptor(self.module, "harp_rust_finite", descriptor, count)?;
            }
        }
        self.arena.synchronize()?;
        if self.arena.read(self.buffers.finite_flag)? != [0; 4] {
            return Err(invalid("nonfinite FP64 GPU state"));
        }
        Ok(())
    }
    pub fn outputs(&self) -> Result<Outputs, ApiError> {
        if self.failed {
            return Err(invalid("poisoned FP64 GPU owner"));
        }
        self.verify_finite()?;
        let (port, port_dft, history, observer_dft, observer_samples) =
            self.buffers.outputs(&self.arena)?;
        let (copper_state, surface_dft) = self.buffers.physics_outputs(&self.arena)?;
        if port[4] != self.completed as f64 {
            return Err(invalid("FP64 device/host clock mismatch"));
        }
        Ok(Outputs {
            port,
            port_dft,
            history,
            observer_dft,
            observer_samples,
            copper_state,
            surface_dft,
            lumped_dft: self.buffers.lumped_outputs(&self.arena)?,
            completed_steps: self.completed,
            solve_counter: self.solve_counter,
            propagation_wall_s: self.wall_s,
            propagation_gpu_s: self.gpu_s,
        })
    }
    /// Explicit diagnostic full-volume copy, excluded from compact output cost.
    pub fn diagnostic_state(&self) -> Result<State, ApiError> {
        let o = self.outputs()?;
        Ok(State {
            e: self.buffers.read64(&self.arena, 0)?,
            h: self.buffers.read64(&self.arena, 1)?,
            he: self.buffers.read64(&self.arena, 2)?,
            hh: self.buffers.read64(&self.arena, 3)?,
            port: o.port,
            port_dft: o.port_dft,
            history: o.history,
            observer_dft: o.observer_dft,
            observer_samples: o.observer_samples,
            completed_steps: o.completed_steps,
            lumped: self.buffers.lumped_runtime(&self.arena)?,
        })
    }
    pub fn reduced_state(&self) -> Result<Vec<f64>, ApiError> {
        self.arena.synchronize()?;
        self.buffers.reduced_state(&self.arena)
    }
    pub fn close(self) -> Result<(), ApiError> {
        self.arena.close()
    }
}
