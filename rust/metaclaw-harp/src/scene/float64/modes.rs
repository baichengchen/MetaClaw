//! Original rank-one FP64 physical local preparation and factor/basis reuse.
//! This does not cache dynamic states, output admission, or measured costs.
use super::PreparedScene64;
use crate::{
    float64::{
        executor::Config,
        hybrid::{Plan, Preparation},
    },
    local_coupling::partition::Partition,
    scene::{
        Result, mapped,
        modes::{Policy, Request},
    },
};
use serde_json::{Value, json};

#[derive(Clone)]
pub struct ReusableModes {
    policy: Policy,
    factors: Preparation,
    basis: Vec<f64>,
    rank: usize,
    receipt: Value,
}
pub struct PreparedModes<'a> {
    prepared: &'a PreparedScene64,
    policy: Policy,
    partition: Partition,
    pulse: Vec<f64>,
    factors: Option<Preparation>,
    basis: Vec<f64>,
    rank: usize,
    receipt: Value,
}
impl<'a> PreparedModes<'a> {
    pub fn prepare(
        prepared: &'a PreparedScene64,
        policy: &Policy,
        previous: Option<&ReusableModes>,
    ) -> Result<Self> {
        if policy.request() == Request::Direct {
            return Err("local FP64 preparation requires a local request".into());
        }
        // Local FP64 modes are rank-one only; refuse bound copper, distributed
        // port or power monitors instead of silently dropping them.
        prepared.rank_one_config()?;
        if previous.is_some_and(|p| &p.policy != policy) {
            return Err("cached FP64 local policy differs".into());
        }
        let partition = Partition::prepare(
            prepared.mesh.layout,
            &prepared.mesh.pec,
            &prepared.indices,
            &prepared.g,
            policy.nodes(),
        )
        .map_err(mapped)?;
        let mut value = Self {
            prepared,
            policy: policy.clone(),
            partition,
            pulse: prepared.local_source().map_err(mapped)?,
            factors: previous.map(|p| p.factors.clone()),
            basis: Vec::new(),
            rank: 0,
            receipt: Value::Null,
        };
        let plan = value.plan()?;
        let factors = plan.preparation();
        if let Some(previous) = previous {
            value.factors = Some(factors);
            value.basis = previous.basis.clone();
            value.rank = previous.rank;
            value.receipt = previous.receipt.clone();
            value.receipt["factor_cache_hit"] = json!(true);
            value.receipt["basis_cache_hit"] = json!(true);
            return Ok(value);
        }
        let dimension = plan.electric_indices().len();
        let magnetic = plan.magnetic_indices().len();
        let (basis, rank, trials) = if matches!(
            policy.request(),
            Request::HybridResponse | Request::Adaptive
        ) {
            let selection = plan
                .operator()
                .select_basis(policy.nodes().is_some())
                .map_err(mapped)?;
            let trials: Vec<_> = selection
                .trials()
                .iter()
                .map(|t| {
                    json!({"rank":t.rank,
                "max_relative_interface_input_error":t.input_relative_error,
                "max_relative_reconstructed_schur_response_error":t.response_relative_error,
                "terminal_response_absolute_error":t.terminal_absolute_error,
                "passivity_min_reduced_schur_eigenvalue":t.minimum_schur_eigenvalue,
                "accepted":t.accepted,"threshold":0.01})
                })
                .collect();
            (selection.basis().to_vec(), selection.rank(), trials)
        } else {
            (Vec::new(), dimension, Vec::new())
        };
        value.factors = Some(factors);
        value.basis = basis;
        value.rank = rank;
        value.receipt = json!({"local_dimension":dimension,"touched_magnetic_dimension":magnetic,
            "achieved_dimension":rank,"rank_trials":trials,"source_clock":"n*dt",
            "state_precision":"E/H/CPML float64; local reduced state float64","factor_precision":"float64",
            "port":"original rank-one 50 ohm","exterior_observer_only":true,
            "factor_cache_hit":false,"basis_cache_hit":false,"whole_device_family_admitted":false,
            "trajectory_qualified":false,"dynamic_state_reused":false});
        Ok(value)
    }
    pub fn config(&self) -> Config<'_> {
        let mut c = self.prepared.config();
        c.pulse = &self.pulse;
        c
    }
    pub fn plan(&self) -> Result<Plan<'_>> {
        Plan::prepare_with_cache(
            self.config(),
            self.partition.electric_indices(),
            &self.prepared.mesh.loss,
            self.factors.as_ref(),
        )
        .map_err(mapped)
    }
    pub fn basis(&self) -> &[f64] {
        &self.basis
    }
    pub fn rank(&self) -> usize {
        self.rank
    }
    pub fn is_reduction(&self) -> bool {
        self.rank < self.partition.electric_indices().len()
    }
    /// Original CPU response endpoint requires an explicit node-star policy.
    /// A port-only algebraic reduction is not an executable CPU response mode.
    pub fn response_executable(&self) -> bool {
        self.policy.nodes().is_some() && self.is_reduction()
    }
    pub fn receipt(&self) -> &Value {
        &self.receipt
    }
    pub fn factors(&self) -> &Preparation {
        self.factors.as_ref().expect("prepared factors")
    }
    pub fn reusable(&self) -> ReusableModes {
        ReusableModes {
            policy: self.policy.clone(),
            factors: self.factors().clone(),
            basis: self.basis.clone(),
            rank: self.rank,
            receipt: self.receipt.clone(),
        }
    }
}
