//! Transactional reuse of the existing bounded FP64 local factors.
//!
//! This is an opt-in preparation helper, not another solver or a field cache.
//! The existing `Plan::prepare_with_cache` derives the four incident magnetic
//! edges for every local electric edge, then checks the exact represented
//! coefficients, shared-interface curl, ordering, timestep and port geometry.
//! Its existing CPML, size, loss and source guards remain authoritative.
//! A changed compatible operator gets fresh factors; unsupported physics is
//! returned to the caller for its existing full fresh execution route.

use super::hybrid::HybridError;
use crate::float64::{
    executor::Config,
    hybrid::{Plan, Preparation},
};
use serde_json::{Value, json};
use std::sync::Arc;
use std::time::Instant;

/// Internal result evidence. Preparation time includes dependency validation.
#[derive(Clone, Debug)]
pub struct FactorRecord {
    pub cache_hit: bool,
    pub rebuilt: bool,
    pub forced_fresh: bool,
    pub reason: &'static str,
    pub electric_states: usize,
    pub magnetic_interface_states: usize,
    pub electric_indices: Vec<usize>,
    pub magnetic_interface_indices: Vec<usize>,
    pub preparation_seconds: f64,
    pub factor_storage_bytes: usize,
}

impl FactorRecord {
    pub fn to_json(&self) -> Value {
        json!({
            "cache_hit": self.cache_hit,
            "rebuilt": self.rebuilt,
            "forced_fresh": self.forced_fresh,
            "reason": self.reason,
            "electric_states": self.electric_states,
            "magnetic_interface_states": self.magnetic_interface_states,
            "electric_indices": self.electric_indices,
            "magnetic_interface_indices": self.magnetic_interface_indices,
            "preparation_seconds": self.preparation_seconds,
            "factor_storage_bytes": self.factor_storage_bytes,
            "dynamic_state_reused": false,
            "precision": "float64"
        })
    }
}

/// Owns one accepted preparation. A staged candidate cannot modify this owner.
#[derive(Default)]
pub struct FactorCache64 {
    accepted: Option<Preparation>,
    generation: Arc<()>,
}

/// Plan and immutable factors for one candidate, before acceptance.
pub struct StagedFactors64<'a> {
    plan: Plan<'a>,
    based_on: Arc<()>,
    record: FactorRecord,
}

impl<'a> StagedFactors64<'a> {
    pub fn plan(&self) -> &Plan<'a> {
        &self.plan
    }
    pub fn record(&self) -> &FactorRecord {
        &self.record
    }
}

impl FactorCache64 {
    /// Try exact factor reuse, rebuilding only on an actual binding mismatch.
    /// All other refusals stay explicit; they must not silently change physics.
    /// Source waveform changes may reuse factors but never transient states.
    pub fn stage<'a>(
        &self,
        config: Config<'a>,
        electric: &[usize],
        loss: &[f64],
        force_fresh: bool,
    ) -> Result<StagedFactors64<'a>, HybridError> {
        let started = Instant::now();
        let (plan, reason) = if force_fresh {
            (
                Plan::prepare(config, electric, loss)?,
                "Forced fresh preparation.",
            )
        } else if let Some(previous) = &self.accepted {
            match Plan::prepare_with_cache(config, electric, loss, Some(previous)) {
                Ok(plan) => (
                    plan,
                    "The local operator and its dependencies are unchanged.",
                ),
                Err(HybridError::FactorBinding) => (
                    Plan::prepare(config, electric, loss)?,
                    "The local operator or its dependencies changed; factors were rebuilt.",
                ),
                Err(error) => return Err(error),
            }
        } else {
            (
                Plan::prepare(config, electric, loss)?,
                "First local preparation.",
            )
        };
        let n = plan.electric_indices().len();
        let nh = plan.magnetic_indices().len();
        let hit = plan.reused_factors();
        let electric_indices = plan.electric_indices().to_vec();
        let magnetic_interface_indices = plan.magnetic_indices().to_vec();
        // Operator owns curl, source, Schur, old-action and inverse arrays.
        // This is numeric factor storage, excluding allocator/Arc bookkeeping
        // and the separately reported native-index binding vectors.
        let factor_storage_bytes = 8 * (n * nh + n + 3 * n * n);
        Ok(StagedFactors64 {
            plan,
            based_on: Arc::clone(&self.generation),
            record: FactorRecord {
                cache_hit: hit,
                rebuilt: !hit,
                forced_fresh: force_fresh,
                reason,
                electric_states: n,
                magnetic_interface_states: nh,
                electric_indices,
                magnetic_interface_indices,
                preparation_seconds: started.elapsed().as_secs_f64(),
                factor_storage_bytes,
            },
        })
    }

    /// Publish only after the caller has completed and accepted this candidate.
    /// A stale or foreign stage is rejected without touching the accepted entry.
    pub fn commit(&mut self, staged: &StagedFactors64<'_>) -> Result<(), &'static str> {
        if !Arc::ptr_eq(&self.generation, &staged.based_on) {
            return Err("The staged factor update belongs to a different accepted snapshot.");
        }
        self.accepted = Some(staged.plan.preparation());
        self.generation = Arc::new(());
        Ok(())
    }

    pub fn has_accepted_factors(&self) -> bool {
        self.accepted.is_some()
    }
}

#[cfg(test)]
#[path = "incremental_tests.rs"]
mod tests;
