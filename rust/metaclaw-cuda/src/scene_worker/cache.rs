//! One bounded, immutable preparation entry per worker. Fresh dynamic state is
//! always produced by the engine; this cache never contains numerical answers.
use super::*;
use metaclaw_harp::scene::{PreparedScene, SceneDeviceForward, modes::Policy, reuse::exact_json};

pub(super) enum Forward {
    Host(PreparedScene),
    Device(SceneDeviceForward),
}
impl Forward {
    pub(super) fn prepare(plan: &ScenePlan, index: usize, device: bool) -> Result<Self> {
        if device && let Some(prepared) = plan.prepare_device_forward(index)? {
            return Ok(Self::Device(prepared));
        }
        Ok(Self::Host(plan.prepare_forward(index)?))
    }
}
pub(super) struct PreparationCache {
    model: Value,
    plan: Option<Arc<ScenePlan>>,
    forwards: Vec<Option<Arc<Forward>>>,
    bytes: usize,
}
impl PreparationCache {
    pub(super) fn new() -> Self {
        Self {
            model: Value::Null,
            plan: None,
            forwards: Vec::new(),
            bytes: 0,
        }
    }
    pub(super) fn plan(
        &mut self,
        model: &Value,
        local_modes: bool,
    ) -> Result<(Arc<ScenePlan>, Policy, bool)> {
        let policy = Policy::parse(&model["settings"])?;
        if exact_json(&self.model, model) {
            if let Some(plan) = &self.plan {
                return Ok((plan.clone(), policy, true));
            }
        }
        let plan = if policy.request() == metaclaw_harp::scene::modes::Request::Direct
            && model["settings"].get("native_response").is_none()
        {
            ScenePlan::from_request_reusing(
                &model["scene"],
                model.get("candidate"),
                &model["settings"],
                self.plan.as_deref(),
            )?
        } else if local_modes {
            ScenePlan::from_mode_request(
                &model["scene"],
                model.get("candidate"),
                &model["settings"],
            )?
            .0
        } else {
            ScenePlan::from_request(&model["scene"], model.get("candidate"), &model["settings"])?
        };
        let retarget = self
            .plan
            .as_ref()
            .is_some_and(|old| plan.can_retarget_preparation(old));
        if retarget {
            let old = self.plan.as_ref().expect("retarget plan");
            let retarget_result = self.forwards.iter_mut().flatten().try_for_each(|forward| {
                let forward = Arc::get_mut(forward)
                    .ok_or("preparation is still borrowed by an active request")?;
                match forward {
                    Forward::Host(v) => plan.retarget_prepared(old, v),
                    Forward::Device(v) => plan.retarget_device_prepared(old, v),
                }
            });
            if let Err(error) = retarget_result {
                self.forwards.clear();
                self.forwards.resize_with(old.forward_count(), || None);
                self.bytes = 0;
                return Err(error.into());
            }
        } else {
            self.forwards.clear();
            self.bytes = 0;
        }
        self.forwards.resize_with(plan.forward_count(), || None);
        let plan = Arc::new(plan);
        self.plan = Some(plan.clone());
        self.model = model.clone();
        Ok((plan, policy, false))
    }
    pub(super) fn forward(
        &mut self,
        plan: &ScenePlan,
        index: usize,
        device: bool,
    ) -> Result<(Arc<Forward>, bool)> {
        if let Some(forward) = &self.forwards[index] {
            return Ok((forward.clone(), true));
        }
        let forward = Forward::prepare(plan, index, device)?;
        // A conservative per-forward upper bound, never an unbounded model history.
        let estimate = plan.resource()["estimated_host_bytes"]
            .as_u64()
            .unwrap_or(u64::MAX) as usize;
        let limit = (plan.effective_settings()["host_memory_bytes"]
            .as_u64()
            .unwrap_or(0)
            / 4)
        .min(2 * 1024 * 1024 * 1024) as usize;
        let forward = Arc::new(forward);
        if estimate <= limit.saturating_sub(self.bytes) {
            self.bytes += estimate;
            self.forwards[index] = Some(forward.clone());
        }
        Ok((forward, false))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn model() -> Value {
        let mut model: Value = serde_json::from_str(include_str!(
            "../../examples/support/scene_mode_fixture.json"
        ))
        .unwrap();
        model["solver"] = json!("harp_v1");
        model["settings"]["harp_mode"] = json!("direct");
        model["settings"]
            .as_object_mut()
            .unwrap()
            .remove("native_response");
        model["settings"]
            .as_object_mut()
            .unwrap()
            .remove("field_observer");
        model["scene"]["materials"][0]["loss"] = json!({"kind":"conductivity","sigma_s_m":0.0});
        model
    }
    #[test]
    fn repeats_share_plan_and_arrays_and_excitation_change_moves_them() {
        let mut cache = PreparationCache::new();
        let mut model = model();
        let (plan, _, hit) = cache.plan(&model, false).unwrap();
        assert!(!hit);
        let (forward, hit) = cache.forward(&plan, 0, false).unwrap();
        assert!(!hit);
        let old_ptr = match forward.as_ref() {
            Forward::Host(v) => v.ca.as_ptr(),
            _ => unreachable!(),
        };
        drop(forward);
        let (repeat, _, hit) = cache.plan(&model, false).unwrap();
        assert!(hit && Arc::ptr_eq(&plan, &repeat));
        drop(repeat);
        drop(plan);
        model["settings"]["source_amplitude"] = json!(0.75);
        let (changed, _, hit) = cache.plan(&model, false).unwrap();
        assert!(!hit);
        let (forward, hit) = cache.forward(&changed, 0, false).unwrap();
        assert!(hit);
        let fresh = changed.prepare_forward(0).unwrap();
        let Forward::Host(v) = forward.as_ref() else {
            unreachable!()
        };
        assert_eq!(old_ptr, v.ca.as_ptr());
        assert_eq!(v.ca, fresh.ca);
        assert_eq!(v.cb, fresh.cb);
        assert_eq!(v.pulse, fresh.pulse);
        assert_eq!(v.frequencies, fresh.frequencies);
    }

    #[test]
    fn source_change_preserves_sampled_material_forward_binding() {
        let mut cache = PreparationCache::new();
        let mut model = model();
        model["scene"]["materials"][0]["loss"] = json!({"kind":"loss_tangent","tan_delta":0.02,"model":"per_frequency"});
        let (plan, _, _) = cache.plan(&model, false).unwrap();
        let (forward, _) = cache.forward(&plan, 1, false).unwrap();
        let pointer = match forward.as_ref() {
            Forward::Host(v) => v.ca.as_ptr(),
            _ => unreachable!(),
        };
        drop(forward);
        drop(plan);
        model["settings"]["source_phase_rad"] = json!(0.3);
        let (plan, _, _) = cache.plan(&model, false).unwrap();
        let (forward, reused) = cache.forward(&plan, 1, false).unwrap();
        assert!(reused);
        let Forward::Host(v) = forward.as_ref() else {
            unreachable!()
        };
        let fresh = plan.prepare_forward(1).unwrap();
        assert_eq!(pointer, v.ca.as_ptr());
        assert_eq!(v.forward_index, 1);
        assert_eq!(v.frequencies, fresh.frequencies);
        assert_eq!(v.material_conductivities, fresh.material_conductivities);
        assert_eq!(v.pulse, fresh.pulse);
    }
}
