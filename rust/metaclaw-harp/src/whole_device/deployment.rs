//! One explicit physical compilation and complete family admission per worker.
//! Online queries retain no mesh, reconstruction basis or source process.
use super::{
    artifact::{self, Binding, Limits as ArtifactLimits},
    evaluator::PreparedOnline,
    native::Limits as NativeLimits,
};
use crate::scene::ScenePlan;
use serde_json::{Value, json};
use std::{path::Path, time::Instant};

#[derive(Clone, Copy)]
pub struct Limits {
    pub physical_workspace_bytes: usize,
    pub native: NativeLimits,
    pub artifact: ArtifactLimits,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            physical_workspace_bytes: 512 << 20,
            native: NativeLimits::default(),
            artifact: ArtifactLimits::default(),
        }
    }
}
pub struct Admitted {
    pub online: PreparedOnline,
    pub cost: Value,
}
/// Expected binding is supplied by the deployment owner, not copied from the
/// artifact's own declarations. Width metadata is checked by exact native
/// coefficient re-projection; the original family can never substitute by name.
pub fn load(
    path: &Path,
    binding: &Binding<'_>,
    insert_id: &str,
    interval: [f64; 2],
    limits: Limits,
    mut cancel: impl FnMut() -> bool,
) -> Result<Admitted, String> {
    let start = Instant::now();
    let request = binding.physical_input;
    let object = request
        .as_object()
        .ok_or("physical request object required")?;
    if !["scene", "settings"]
        .iter()
        .all(|k| object.contains_key(*k))
        || object
            .keys()
            .any(|k| !["scene", "settings", "candidate", "solver"].contains(&k.as_str()))
        || request.get("solver").is_some_and(|s| s != "harp_v1")
    {
        return Err("exact physical request envelope required".into());
    }
    if cancel() {
        return Err("deployment cancelled before preparation".into());
    }
    let plan = ScenePlan::from_request(
        &request["scene"],
        request.get("candidate"),
        &request["settings"],
    )?;
    let contract = super::evaluator::roster(&binding.online_contract["frequencies_hz"])
        .map_err(|e| format!("{e:?}"))?;
    if plan.frequencies() != contract {
        return Err("frozen query roster differs from physical request".into());
    }
    let domain = plan.prepare_width_domain(insert_id, interval, limits.physical_workspace_bytes)?;
    let physical_s = start.elapsed().as_secs_f64();
    let tick = Instant::now();
    let online = domain.with_family(limits.native, &mut cancel, |width, cancel| {
        let loaded = artifact::load(path, binding, width, limits.artifact, cancel)
            .map_err(|e| format!("artifact: {e:?}"))?;
        PreparedOnline::from_loaded(loaded).map_err(|e| format!("caller: {e:?}"))
    })?;
    if cancel() {
        return Err("deployment cancelled during admission".into());
    }
    let admission_s = tick.elapsed().as_secs_f64();
    Ok(Admitted {
        online,
        cost: json!({"physical_preparation_s":physical_s,"native_family_and_artifact_admission_s":admission_s,"complete_admission_s":start.elapsed().as_secs_f64(),"native_steps":0,"native_reference_solves":0,"basis_reprojection":"once during offline admission","retained_full_grid_arrays":0,"scope":"admission only; no held-out/output qualification or native fallback performed"}),
    })
}
