//! The production representation selected for one workload: direct explicit,
//! implicit local (hybrid) or reduced response. Every variant advances whole
//! bounded chunks through the owned kernel; per-step whole-domain stepping is
//! offered only for qualification references and calibration trajectories.
use super::embedding::ReducedHybridStepper;
use super::error::GenericResult;
use super::interface::HybridStepper;
use super::kernel::Pulse;
use super::mesh::YeeMesh;
use super::native::DirectStepper;
use super::observations::ObservationState;
use super::state::YeeState;
use crate::local_coupling::scalar::Real;
use serde_json::{Map, Value};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub enum Stepper<T> {
    Direct(DirectStepper<T>),
    Hybrid(Box<HybridStepper<T>>),
    Reduced(Box<ReducedHybridStepper<T>>),
}

impl<T: Real> Stepper<T> {
    pub fn mesh(&self) -> &Arc<YeeMesh> {
        match self {
            Self::Direct(s) => &s.mesh,
            Self::Hybrid(s) => &s.mesh,
            Self::Reduced(s) => &s.mesh,
        }
    }
    pub fn dt_s(&self) -> f64 {
        match self {
            Self::Direct(s) => s.dt_s,
            Self::Hybrid(s) => s.dt_s,
            Self::Reduced(s) => s.dt_s,
        }
    }
    pub fn preparation(&self) -> &Map<String, Value> {
        match self {
            Self::Direct(s) => &s.preparation,
            Self::Hybrid(s) => &s.preparation,
            Self::Reduced(s) => &s.preparation,
        }
    }
    pub fn preparation_mut(&mut self) -> &mut Map<String, Value> {
        match self {
            Self::Direct(s) => &mut s.preparation,
            Self::Hybrid(s) => &mut s.preparation,
            Self::Reduced(s) => &mut s.preparation,
        }
    }
    /// `getattr(stepper, 'indices', [])`.
    pub fn local_indices(&self) -> &[usize] {
        match self {
            Self::Direct(_) => &[],
            Self::Hybrid(s) => &s.indices,
            Self::Reduced(s) => &s.indices,
        }
    }
    /// Reduced basis `(values, rows, rank)`.
    pub fn basis(&self) -> Option<(&[T], usize, usize)> {
        match self {
            Self::Reduced(s) => Some((&s.basis, s.indices.len(), s.rank)),
            _ => None,
        }
    }
    pub fn zero_state(&self, lanes: usize) -> GenericResult<YeeState<T>> {
        YeeState::zeros(self.mesh(), lanes)
    }
    pub fn advance_observed(
        &mut self,
        state: &mut YeeState<T>,
        patterns: &[T],
        pulse: Pulse<'_, T>,
        observer: Option<&mut ObservationState<T>>,
        local_pulse: Option<Pulse<'_, T>>,
    ) -> GenericResult<()> {
        match self {
            Self::Direct(s) => s.advance_observed(state, patterns, pulse, observer, local_pulse),
            Self::Hybrid(s) => s.advance_observed(state, patterns, pulse, observer, local_pulse),
            Self::Reduced(s) => s.advance_observed(state, patterns, pulse, observer, local_pulse),
        }
    }
    pub fn step(&mut self, state: &mut YeeState<T>, drive: Option<&[T]>) -> GenericResult<()> {
        match self {
            Self::Direct(s) => s.step(state, drive),
            Self::Hybrid(s) => s.step(state, drive),
            Self::Reduced(s) => s.step(state, drive),
        }
    }
    pub fn energy(&self, state: &YeeState<T>) -> Vec<f64> {
        match self {
            Self::Direct(s) => s.energy(state),
            Self::Hybrid(s) => s.energy(state),
            Self::Reduced(s) => s.energy(state),
        }
    }
    /// The numerical mode name of this representation.
    pub fn mode(&self) -> &'static str {
        match self {
            Self::Direct(_) => "direct",
            Self::Hybrid(_) => "hybrid",
            Self::Reduced(_) => "hybrid_response",
        }
    }
    pub fn region_modes(&self) -> Value {
        self.preparation()
            .get("actual_region_modes")
            .cloned()
            .unwrap_or(Value::Null)
    }
}
