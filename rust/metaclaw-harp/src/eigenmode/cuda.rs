//! Safe, explicit ownership boundary for the opt-in eigenmode CUDA trajectory.
//! The worker registers its fixed-image implementation; library-only requests
//! without that implementation are refused rather than sent to a CPU solver.
use crate::{Layout, float64::Coefficients, observe::Complex64};
use serde_json::Value;
use std::sync::OnceLock;

#[derive(Clone, Copy)]
pub struct Config<'a> {
    pub layout: Layout,
    pub coefficients: Coefficients<'a>,
    pub dt_s: f64,
    pub steps: usize,
    pub source_indices: &'a [usize],
    pub probe_indices: &'a [usize],
    pub sample_stride: usize,
    pub device: usize,
    pub memory_limit_bytes: usize,
}

pub struct Drive<'a> {
    /// Logical trajectory length within the resident allocation.
    pub steps: usize,
    /// Soft additive source on normalized electric state, one value per step.
    pub pulse: &'a [f64],
    pub weights: &'a [f64],
    pub capture_frequency_hz: Option<f64>,
    pub capture_start_step: usize,
}

pub struct Output {
    /// Channel-major normalized electric state, sampled after source injection.
    pub probes: Vec<Vec<f64>>,
    /// Negative-sign Fourier integrals of normalized states, dt included.
    pub electric_dft: Vec<Complex64>,
    pub magnetic_dft: Vec<Complex64>,
    pub steps: usize,
    pub elapsed_s: f64,
}

pub trait Executor {
    /// Resets fields, histories, DFT and clock, retaining all allocations/graphs.
    fn run(&mut self, drive: Drive<'_>) -> Result<Output, String>;
    /// Explicit completion fence and context close; no destructor-only receipt.
    fn close(&mut self) -> Result<Value, String>;
}

pub type Factory = for<'a> fn(Config<'a>) -> Result<Box<dyn Executor>, String>;
static FACTORY: OnceLock<Factory> = OnceLock::new();

pub fn register_factory(factory: Factory) -> Result<(), String> {
    FACTORY
        .set(factory)
        .map_err(|_| "Eigenmode CUDA owner is already registered.".into())
}

pub fn create(config: Config<'_>) -> Result<Box<dyn Executor>, String> {
    validate(&config)?;
    FACTORY
        .get()
        .ok_or("Eigenmode analysis requires the canonical CUDA worker.")?(config)
}

pub fn validate(c: &Config<'_>) -> Result<(), String> {
    c.coefficients
        .validate(&c.layout)
        .map_err(|e| format!("Invalid eigenmode Yee coefficients: {e:?}."))?;
    if !c.dt_s.is_finite()
        || c.dt_s <= 0.
        || c.steps < 4
        || c.steps > 10_000_000
        || c.sample_stride == 0
        || c.sample_stride > c.steps
        || c.memory_limit_bytes == 0
    {
        return Err("Invalid eigenmode time grid or memory budget.".into());
    }
    for indices in [c.source_indices, c.probe_indices] {
        if indices.is_empty() || indices.len() > 4096 {
            return Err(
                "Eigenmode sources and probes require 1 to 4096 distinct free electric edges."
                    .into(),
            );
        }
        let mut seen = std::collections::BTreeSet::new();
        if indices
            .iter()
            .any(|&i| i >= c.layout.count(true) || c.coefficients.pec[i] != 0 || !seen.insert(i))
        {
            return Err(
                "Eigenmode source or probe edges repeat, touch PEC, or exceed the grid.".into(),
            );
        }
    }
    c.steps
        .div_ceil(c.sample_stride)
        .checked_mul(c.probe_indices.len())
        .and_then(|n| n.checked_mul(8))
        .ok_or("Eigenmode probe allocation overflows.")?;
    Ok(())
}
