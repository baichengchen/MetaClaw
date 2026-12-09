//! Opt-in physical local modes for the future general-scene worker.
//! The ordinary ScenePlan constructor remains Direct-only. `reduced` denotes
//! the separate finite-window family route, never legacy local reduction.
use super::{PreparedScene, Result, ScenePlan, mapped};
use crate::{
    direct::Config,
    local_coupling::{
        hybrid::{Plan, integer_source},
        partition::Partition,
        preparation::LocalPreparation,
        qualification::Mode,
    },
};
use serde_json::{Value, json};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Request {
    Direct,
    Hybrid,
    HybridResponse,
    Adaptive,
}
impl Request {
    pub fn name(self) -> &'static str {
        match self {
            Self::Direct => "direct",
            Self::Hybrid => "hybrid",
            Self::HybridResponse => "hybrid_response",
            Self::Adaptive => "adaptive",
        }
    }
}
pub fn mode_name(mode: Mode) -> &'static str {
    match mode {
        Mode::Direct => "direct",
        Mode::Hybrid => "hybrid",
        Mode::Reduced => "hybrid_response",
    }
}

/// Exact reusable qualification identity. The worker and saved-result reader
/// use the same values; request labels and resource ceilings are not physics.
/// This is an input binding, not proof that its qualification was executed.
pub fn qualification_binding(plan: &ScenePlan) -> Value {
    let mut settings = plan.effective_settings();
    for key in [
        "seconds",
        "host_memory_bytes",
        "device_memory_bytes",
        "storage_bytes",
        "time_steps",
    ] {
        settings
            .as_object_mut()
            .expect("admitted settings")
            .remove(key);
    }
    json!({"scene":plan.scene,"conductors":plan.candidate["conductor_ids"],"settings":settings})
}

/// A declared original node-star policy. No auto-selected physical partition.
#[derive(Clone, Debug, PartialEq)]
pub struct Policy {
    request: Request,
    nodes: Option<Vec<[usize; 3]>>,
}
impl Policy {
    pub fn parse(settings: &Value) -> Result<Self> {
        let request = match settings.get("harp_mode").and_then(Value::as_str) {
            None if settings.get("harp_mode").is_none() => Request::Direct,
            Some("direct") => Request::Direct,
            Some("hybrid") => Request::Hybrid,
            Some("hybrid_response") => Request::HybridResponse,
            Some("adaptive") => Request::Adaptive,
            Some("reduced" | "whole_device_rom") => {
                return Err("prepared physical family and finite-window query required; local reduction is hybrid_response".into());
            }
            _ => return Err("unknown HARP scene mode".into()),
        };
        let nodes = if let Some(value) = settings.get("native_response") {
            let object = value.as_object().ok_or("native_response object required")?;
            if object.len() != 3
                || value["schema"] != "metaclaw.harp-native-response/1"
                || value["trajectory_complex_s_limit"].as_f64() != Some(0.03)
            {
                return Err("exact native_response/1 policy with fixed 0.03 limit required".into());
            }
            let raw = value["interior_nodes"]
                .as_array()
                .ok_or("interior_nodes required")?;
            if raw.is_empty() || raw.len() > 512 {
                return Err("native_response requires 1..512 explicit nodes".into());
            }
            let mut nodes = Vec::with_capacity(raw.len());
            for node in raw {
                let xyz = node
                    .as_array()
                    .filter(|v| v.len() == 3)
                    .ok_or("integer node triple required")?;
                let mut point = [0usize; 3];
                for (out, coordinate) in point.iter_mut().zip(xyz) {
                    *out = usize::try_from(
                        coordinate
                            .as_u64()
                            .ok_or("unsigned integer node required")?,
                    )
                    .map_err(mapped)?;
                }
                if nodes.contains(&point) {
                    return Err("duplicate response node".into());
                }
                nodes.push(point);
            }
            Some(nodes)
        } else {
            None
        };
        if request == Request::Direct && nodes.is_some() {
            return Err("Direct request cannot claim a local response partition".into());
        }
        if request != Request::Direct && settings.get("field_observer").is_some() && nodes.is_none()
        {
            return Err(
                "local fields require explicit native_response/1 exterior support admission".into(),
            );
        }
        Ok(Self { request, nodes })
    }
    pub fn request(&self) -> Request {
        self.request
    }
    pub fn nodes(&self) -> Option<&[[usize; 3]]> {
        self.nodes.as_deref()
    }
    pub fn trajectory_limit(&self) -> f64 {
        if self.nodes.is_some() { 0.03 } else { 0.01 }
    }
}

impl ScenePlan {
    /// Future explicit mode route; does not broaden installed Direct callers.
    pub fn from_mode_request(
        scene: &Value,
        candidate: Option<&Value>,
        settings: &Value,
    ) -> Result<(Self, Policy)> {
        // A local request remains ineligible even if mode qualification would
        // fall back to Direct. Python requires explicitly requested Direct.
        if settings.get("port_record") == Some(&Value::Bool(true))
            && settings.get("harp_mode").is_some_and(|m| m != "direct")
        {
            return Err("port_record requires Direct propagation".into());
        }
        if settings.get("automatic_duration").is_some()
            && settings.get("harp_mode").is_some_and(|m| m != "direct")
        {
            return Err("Automatic duration requires explicit Direct propagation".into());
        }
        let policy = Policy::parse(settings)?;
        if policy.request() != Request::Direct
            && scene.get("lumped_elements").and_then(Value::as_array).is_some_and(|v| !v.is_empty())
        {
            return Err("Lumped elements require explicit Direct propagation.".into());
        }
        let mut direct = settings.clone();
        let object = direct.as_object_mut().ok_or("settings object required")?;
        object.remove("native_response");
        object.insert("harp_mode".into(), json!("direct"));
        let blocker = if policy.request() == Request::Direct { None }
            else { Some("local Hybrid/Reduced/Adaptive modes do not propagate pole states") };
        let mut plan = super::parse::plan_with_model_context(scene, candidate, &direct, false, blocker)?;
        if policy.request() != Request::Direct {
            if plan.dispersive_materials.iter().any(Option::is_some) {
                return Err("dispersive materials currently require Direct mode".into());
            }
            if plan.symmetry().is_some() || plan.boundary_walls().pmc.iter().any(|&v| v) {
                return Err("PMC and symmetry scenes currently require Direct propagation.".into());
            }
            if plan.spectral_request().is_some() {
                return Err("Radiation and spectral exports require Direct propagation.".into());
            }
            if plan.requires_multiport() {
                return Err("Multiport scenes require Direct propagation".into());
            }
            // contract.physical_route_rejections: Direct-only physics.
            if !plan.finite.is_empty() {
                return Err("Finite-conductivity scene currently requires HARP Direct on this evaluation route".into());
            }
            if plan.distributed {
                return Err("Distributed edge port currently requires native Direct propagation without a local response".into());
            }
            if plan.copper_options.is_some() {
                return Err("Finite copper surface states currently require Direct mode".into());
            }
            if plan.power {
                return Err(
                    "Copper and physical power settings require the implemented HARP Direct route"
                        .into(),
                );
            }
        }
        plan.settings = settings.clone();
        Ok((plan, policy))
    }
}

/// Select only from fully measured, admitted same-output modes.
pub fn select_mode(
    request: Request,
    hybrid: bool,
    reduced: bool,
    costs: &[(Mode, f64)],
) -> Result<Mode> {
    if costs.iter().any(|(_, c)| !c.is_finite() || *c <= 0.) {
        return Err("positive complete evaluation costs required".into());
    }
    if !hybrid {
        return Ok(Mode::Direct);
    }
    if request == Request::Adaptive {
        return costs
            .iter()
            .filter(|(m, _)| *m != Mode::Reduced || reduced)
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(m, _)| *m)
            .ok_or_else(|| "missing measured mode costs".into());
    }
    Ok(if request == Request::HybridResponse && reduced {
        Mode::Reduced
    } else {
        Mode::Hybrid
    })
}

/// Owns only local factors and source samples, borrowing the full-grid arrays.
/// Exact cache compatibility is checked by the existing LocalPreparation API.
pub struct PreparedModes<'a> {
    prepared: &'a PreparedScene,
    policy: Policy,
    partition: Partition,
    pulse: Vec<f64>,
    cache: Option<LocalPreparation>,
    basis: Vec<f64>,
    rank: usize,
    receipt: Value,
}
#[derive(Clone)]
pub struct ReusableModes {
    policy: Policy,
    factors: LocalPreparation,
    basis: Vec<f64>,
    rank: usize,
    receipt: Value,
}
impl ReusableModes {
    /// Pointer identity of immutable factor storage, separate from a reused
    /// solution or qualification token. The basis still has exact value binding.
    pub fn shares_factor_storage(&self, other: &Self) -> bool {
        self.factors.shares_factor_storage(&other.factors)
            && self.policy == other.policy
            && self.rank == other.rank
            && self.basis == other.basis
    }
}
impl<'a> PreparedModes<'a> {
    pub fn prepare(
        prepared: &'a PreparedScene,
        policy: &Policy,
        previous: Option<&ReusableModes>,
    ) -> Result<Self> {
        if !prepared.lumped_elements.is_empty() {
            return Err("Lumped elements require explicit Direct propagation.".into());
        }
        if policy.request == Request::Direct {
            return Err("local preparation requires a local mode request".into());
        }
        if prepared.dispersive.is_some() {
            return Err("dispersive materials currently require Direct mode".into());
        }
        if previous.is_some_and(|p| &p.policy != policy) {
            return Err("cached mode policy differs".into());
        }
        let partition = Partition::prepare(
            prepared.mesh.layout,
            &prepared.mesh.pec,
            &prepared.indices,
            &prepared.g_geometry,
            policy.nodes(),
        )
        .map_err(mapped)?;
        let source = prepared.source;
        let pulse = integer_source(
            prepared.pulse.len(),
            prepared.dt,
            source.amplitude,
            source.frequency_hz,
            source.width_hz,
            source.phase,
        )
        .map_err(mapped)?;
        let mut value = Self {
            prepared,
            policy: policy.clone(),
            partition,
            pulse,
            cache: previous.map(|p| p.factors.clone()),
            basis: vec![],
            rank: 0,
            receipt: Value::Null,
        };
        let plan = value.plan()?;
        let cache = plan.local_preparation();
        if let Some(previous) = previous {
            value.cache = Some(cache);
            value.basis = previous.basis.clone();
            value.rank = previous.rank;
            value.receipt = previous.receipt.clone();
            return Ok(value);
        }
        let dimension = plan.electric_indices().len();
        let magnetic = plan.magnetic_indices().len();
        let (basis, rank, trials) =
            if matches!(policy.request, Request::HybridResponse | Request::Adaptive) {
                let selection = plan
                    .operator()
                    .select_basis(policy.nodes.is_some())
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
                (vec![], dimension, vec![])
            };
        value.cache = Some(cache);
        value.basis = basis;
        value.rank = rank;
        value.receipt = json!({"local_dimension":dimension,"touched_magnetic_dimension":magnetic,
            "achieved_dimension":rank,"rank_trials":trials,"source_clock":"n*dt",
            "exterior_observer_only":true,"factor_precision":"float64","state_precision":"E/H float32; local reduced state float64",
            "port":"original rank-one 50 ohm","whole_device_family_admitted":false});
        Ok(value)
    }
    pub fn config(&self) -> Config<'_> {
        let mut c = self.prepared.config();
        c.pulse = &self.pulse;
        c
    }
    pub fn plan(&self) -> Result<Plan<'_>> {
        self.plan_with_storage(true)
    }
    /// Same admitted equations; dense history is useful for original CPU ABI
    /// comparisons, while the general GPU worker always uses packed history.
    pub fn plan_with_storage(&self, packed: bool) -> Result<Plan<'_>> {
        let mut config = self.config();
        config.packed_cpml = packed;
        self.partition
            .bind_with_cache(&self.prepared.mesh, config, self.cache.as_ref())
            .map_err(mapped)
    }
    pub fn source_geometry(&self) -> &[f64] {
        self.partition.source_geometry()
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
    pub fn local_preparation(&self) -> &LocalPreparation {
        self.cache.as_ref().expect("prepared factors")
    }
    pub fn receipt(&self) -> &Value {
        &self.receipt
    }
    pub fn reusable(&self) -> ReusableModes {
        ReusableModes {
            policy: self.policy.clone(),
            factors: self.local_preparation().clone(),
            basis: self.basis.clone(),
            rank: self.rank,
            receipt: self.receipt.clone(),
        }
    }
}
