//! Original RF-only CPU native candidate caller. It runs actual complete
//! trajectories, invokes the same durable output callback for every candidate,
//! and retains rejected work. Native local admission and the stricter finite-
//! window comparison remain separate. It performs no whole-device selection.
use super::{
    PreparedScene64,
    modes::{PreparedModes, ReusableModes},
};
use crate::{
    float64::{
        backend::{self, Factory, Input, Owner},
        session::Session,
    },
    scene::modes::{Policy, Request},
    whole_device::window_arrays,
};
use serde_json::{Value, json};
use std::{collections::BTreeMap, time::Instant};

pub struct Candidates<'a> {
    prepared: &'a PreparedScene64,
    local: PreparedModes<'a>,
    policy: Policy,
    maximum_bytes: usize,
    preparation_s: f64,
    backend: &'a dyn Factory,
}
/// In-process qualification belongs to the exact immutable candidate owner.
/// Deserializing a JSON pass flag cannot construct this token.
pub struct Qualification<'a, 'b> {
    owner: &'a Candidates<'b>,
    admitted: Vec<&'static str>,
    fresh: BTreeMap<String, Value>,
    receipt: Value,
}
impl<'a> Candidates<'a> {
    /// Source-private activation after the shared persisted-plan reader has
    /// replayed actual reference arrays. No serialized pass flag alone can
    /// call this path. The dispatcher separately binds model/bundle/width.
    pub(crate) fn admit_saved(
        &self,
        saved: &crate::whole_device::window_plan::SavedPlan,
    ) -> Result<Qualification<'_, 'a>, String> {
        let contract = &saved.identity()["bundle"]["contract"];
        if contract["dt_s"].as_f64().map(f64::to_bits) != Some(self.prepared.dt.to_bits())
            || contract["sample_count"].as_u64() != Some(self.prepared.pulse.len() as u64)
            || contract["frequencies_hz"] != json!(self.prepared.frequencies)
            || saved.identity()["candidate_pool"] != self.policy.request().name()
            || saved.native_modes().contains(&"hybrid_response")
                && !self.local.response_executable()
        {
            return Err(
                "persisted native proof differs from rebuilt physical clock/policy/basis".into(),
            );
        }
        Ok(Qualification {
            owner: self,
            admitted: saved.native_modes().to_vec(),
            fresh: BTreeMap::new(),
            receipt: json!({"source":"persisted_actual_references_replayed","planning_solve_count":0,"reference_physical_steps":0,"historical":saved.record()["native_preparation"],"preparation":self.preparation_receipt()}),
        })
    }
    pub fn prepare(
        prepared: &'a PreparedScene64,
        policy: &Policy,
        previous: Option<&ReusableModes>,
        maximum_bytes: usize,
    ) -> Result<Self, String> {
        Self::prepare_with_backend(prepared, policy, previous, maximum_bytes, &backend::CPU)
    }
    pub fn prepare_with_backend(
        prepared: &'a PreparedScene64,
        policy: &Policy,
        previous: Option<&ReusableModes>,
        maximum_bytes: usize,
        backend: &'a dyn Factory,
    ) -> Result<Self, String> {
        if !["cpu", "cuda"].contains(&backend.device()) {
            return Err("unsupported original native backend".into());
        }
        if prepared.observer.is_some() {
            return Err("finite-window native candidate caller is RF-only; general field normalization is separate".into());
        }
        // This caller runs the rank-one Direct/local sessions only.
        prepared.rank_one_config()?;
        if prepared
            .config()
            .workspace_bytes()
            .map_err(|e| format!("{e:?}"))?
            > maximum_bytes
        {
            return Err("native candidate workspace cap".into());
        }
        let start = Instant::now();
        let local = PreparedModes::prepare(prepared, policy, previous)?;
        Ok(Self {
            prepared,
            local,
            policy: policy.clone(),
            maximum_bytes,
            preparation_s: start.elapsed().as_secs_f64(),
            backend,
        })
    }
    pub fn reusable(&self) -> ReusableModes {
        self.local.reusable()
    }
    pub fn preparation_receipt(&self) -> Value {
        json!({"local":self.local.receipt(),"preparation_s":self.preparation_s})
    }
    fn session<T>(
        &self,
        mode: &str,
        action: impl FnOnce(&mut Session<'_>) -> Result<T, String>,
    ) -> Result<T, String> {
        self.owned_session(mode, |mut session| {
            let result = action(&mut session);
            session.close();
            result
        })
    }
    fn owned_session<T>(
        &self,
        mode: &str,
        action: impl FnOnce(Session<'_>) -> Result<T, String>,
    ) -> Result<T, String> {
        if self.backend.device() != "cpu" {
            return Err("CPU-only compatibility entrypoint on CUDA candidate owner".into());
        }
        if mode == "direct" {
            return action(Session::direct(self.prepared.config(), self.maximum_bytes)?);
        }
        let plan = self.local.plan()?;
        let maps = if mode == "hybrid_response" {
            if !self.local.response_executable() {
                return Err("no executable smaller CPU response basis".into());
            }
            Some(
                plan.project(self.local.basis(), self.local.rank())
                    .map_err(|e| format!("{e:?}"))?,
            )
        } else if mode == "hybrid" {
            None
        } else {
            return Err("unknown native candidate".into());
        };
        action(Session::local(&plan, maps.as_ref(), self.maximum_bytes)?)
    }
    fn owned_backend<T>(
        &self,
        mode: &str,
        action: impl FnOnce(Owner<'_>) -> Result<T, String>,
    ) -> Result<T, String> {
        if mode == "direct" {
            return action(self.backend.create(
                Input::Direct(Box::new(self.prepared.config())),
                self.maximum_bytes,
            )?);
        }
        let plan = self.local.plan()?;
        let maps = if mode == "hybrid_response" {
            if !self.local.response_executable() {
                return Err("no executable explicit node-star response basis".into());
            }
            Some(
                plan.project(self.local.basis(), self.local.rank())
                    .map_err(|e| format!("{e:?}"))?,
            )
        } else if mode == "hybrid" {
            None
        } else {
            return Err("unknown native candidate".into());
        };
        action(self.backend.create(
            Input::Local {
                plan: &plan,
                maps: maps.as_ref(),
            },
            self.maximum_bytes,
        )?)
    }
    fn backend_session<T>(
        &self,
        mode: &str,
        action: impl FnOnce(&mut Owner<'_>) -> Result<T, String>,
    ) -> Result<T, String> {
        self.owned_backend(mode, |mut owner| {
            let result = action(&mut owner);
            let close = owner.close();
            match (result, close) {
                (Ok(v), Ok(_)) => Ok(v),
                (Err(e), Ok(_)) => Err(e),
                (r, Err(e)) => Err(format!(
                    "native close failed: {e}; operation error: {:?}",
                    r.err()
                )),
            }
        })
    }
    /// The callback must durably write/read back the actual eight-array output
    /// and return its receipt. Its elapsed work is inside every measured cost;
    /// a failed write rejects calibration instead of inventing a cheaper row.
    pub fn qualify(
        &self,
        mut save: impl FnMut(&str, &Value) -> Result<Value, String>,
        mut cancel: impl FnMut() -> bool,
    ) -> Result<Qualification<'_, 'a>, String> {
        let start = Instant::now();
        if matches!(
            self.policy.request(),
            Request::Adaptive | Request::HybridResponse
        ) && !self.local.response_executable()
        {
            return Ok(Qualification {
                owner: self,
                admitted: vec!["direct"],
                fresh: BTreeMap::new(),
                receipt: json!({"source":"no_executable_reduction","reference_physical_steps":0,"planning_solve_count":0,"local_qualification_skipped":true,"candidates":[],"preparation":self.preparation_receipt(),"reason":"no strictly smaller executable CPU basis; original Direct choice before full-workload trials","direct_speed_advantage_inferred":false}),
            });
        }
        let mut names = vec!["direct", "hybrid"];
        if self.local.response_executable() {
            names.push("hybrid_response");
        }
        let mut outputs = BTreeMap::new();
        let mut costs = BTreeMap::new();
        let mut delivery = BTreeMap::new();
        for name in &names {
            if cancel() {
                return Err("native qualification cancelled".into());
            }
            // Allocation/rebinding is charged separately, as original native
            // preparation. The complete evaluation timer starts after context
            // construction and includes reset, extraction and durable output.
            let (output, cost, receipt) = self.backend_session(name, |session| {
                let begin = Instant::now();
                let output = session.evaluate(&mut cancel)?;
                let receipt = save(name, &output)?;
                if cancel() {
                    return Err("native qualification cancelled after output".into());
                }
                Ok((output, begin.elapsed().as_secs_f64(), receipt))
            })?;
            outputs.insert((*name).to_owned(), output);
            costs.insert(*name, cost);
            delivery.insert(*name, receipt);
        }
        let hybrid_passed=window_arrays::compare(&outputs["direct"],&outputs["hybrid"])?["maximum_complex_s11_error"].as_f64().unwrap()<=self.policy.trajectory_limit();
        let mut admitted = vec!["direct"];
        let mut rows = vec![];
        for name in &names {
            let direct = window_arrays::compare(&outputs["direct"], &outputs[*name])?;
            let hybrid = window_arrays::compare(&outputs["hybrid"], &outputs[*name])?;
            let local_gate = *name == "direct"
                || (hybrid_passed
                    && [
                        direct["maximum_complex_s11_error"].as_f64().unwrap(),
                        hybrid["maximum_complex_s11_error"].as_f64().unwrap(),
                    ]
                    .iter()
                    .all(|v| *v <= self.policy.trajectory_limit()));
            if *name != "direct" && local_gate {
                admitted.push(name);
            }
            rows.push(json!({"implementation":name,"device":self.backend.device(),"native_admitted":local_gate,
                "native_trajectory_limit":self.policy.trajectory_limit(),"versus_direct":direct["maximum_complex_s11_error"],"versus_hybrid":hybrid["maximum_complex_s11_error"],
                "eligible":local_gate && direct["passed"]==true,"accuracy":direct,"complete_evaluation_s":costs[name],"first_factor_s":0.,
                "prepared_activation_estimate_s":self.preparation_s,"fresh":true,"physical_steps":self.prepared.pulse.len(),
                "durable_output":delivery[name],"measurement_scope":"fresh complete reset/FP64 propagation/RF extraction/caller durable output; immutable preparation charged separately"}));
        }
        let receipt = json!({"source":"fresh_owned_reference_runs","reference_physical_steps":names.len()*self.prepared.pulse.len(),"planning_solve_count":names.len(),
            "candidates":rows,"native_admitted_modes":admitted,"preparation":self.preparation_receipt(),"calibration_wall_s":start.elapsed().as_secs_f64(),"physical_convergence":"not_established"});
        Ok(Qualification {
            owner: self,
            admitted,
            fresh: outputs,
            receipt,
        })
    }
}
impl Qualification<'_, '_> {
    pub fn with_backend_owner<T>(
        &self,
        mode: &str,
        action: impl FnOnce(Owner<'_>) -> Result<T, String>,
    ) -> Result<T, String> {
        if !self.admitted.contains(&mode) {
            return Err("native mode failed original trajectory admission".into());
        }
        self.owner.owned_backend(mode, action)
    }
    pub fn receipt(&self) -> &Value {
        &self.receipt
    }
    /// A fresh selected planning result may be delivered exactly once. JSON
    /// reopened from disk never enters this in-process map.
    pub fn take_fresh(&mut self, mode: &str) -> Option<Value> {
        if !self.admitted.contains(&mode) {
            return None;
        }
        self.fresh.remove(mode)
    }
    /// Native trajectory admission only. A finite-window adaptive dispatcher
    /// must additionally admit the strict .0025 comparison in receipt rows.
    pub fn with_native<T>(
        &self,
        mode: &str,
        action: impl FnOnce(&mut Session<'_>) -> Result<T, String>,
    ) -> Result<T, String> {
        if !self.admitted.contains(&mode) {
            return Err("native mode failed original trajectory admission".into());
        }
        self.owner.session(mode, action)
    }
    /// Keep a selected process loop inside the immutable plan/map lifetimes.
    /// The callback owns dynamic state, so explicit close can actually drop it
    /// before emitting its cleanup receipt. No self-referential owner or copy
    /// of full-grid coefficients is required.
    pub fn with_native_owner<T>(
        &self,
        mode: &str,
        action: impl FnOnce(Session<'_>) -> Result<T, String>,
    ) -> Result<T, String> {
        if !self.admitted.contains(&mode) {
            return Err("native mode failed original trajectory admission".into());
        }
        self.owner.owned_session(mode, action)
    }
}
