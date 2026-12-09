//! Bounded radiating Metamaterial copper-edit family for the existing local
//! response solver. The immutable family reuses operators, never RF answers.
//! Full-grid HARP/CPML propagation remains necessary for every accepted edit.
use super::{
    PreparedScene, Result, ScenePlan, geometry,
    modes::{Policy, PreparedModes, ReusableModes},
};
use serde_json::{Value, json};
use std::collections::BTreeSet;
pub mod qualification;

pub const SCHEMA: &str = "metaclaw.metamaterial-local-family/1";

/// Canonical bounded target-sample family derived from the caller's existing
/// physical preset. The existing preset owns geometry/materials; this function
/// owns only the declared reduction region and execution/output contract.
pub fn manifest_for_preset(original: &Value) -> Result<Value> {
    let frequencies = original["frequencies_hz"]
        .as_array()
        .filter(|v| !v.is_empty())
        .ok_or("original frequency roster required")?;
    let first = frequencies[0]
        .as_f64()
        .ok_or("numeric frequency required")?;
    let last = frequencies
        .last()
        .and_then(Value::as_f64)
        .ok_or("numeric frequency required")?;
    let center = (first + last) / 2.;
    let width = (center * 0.2).max(last - first);
    let targets = json!([2.45e9, 5.5e9, 6.5e9]);
    if targets
        .as_array()
        .unwrap()
        .iter()
        .any(|f| !frequencies.iter().any(|v| v.as_f64() == f.as_f64()))
    {
        return Err("original preset must contain all three exact target samples".into());
    }
    let mut scene = original.clone();
    scene["frequencies_hz"] = targets.clone();
    let mut coordinates = Vec::new();
    for x in [-0.0005, 0., 0.0005] {
        for y in [-0.001, -0.0005, 0.] {
            for z in [0.0015, 0.002, 0.0025] {
                coordinates.push([x, y, z]);
            }
        }
    }
    let nodes = nodes_at(&scene, &coordinates)?;
    let mut points = Vec::new();
    for x in -1..=1 {
        for y in -1..=1 {
            points.push(json!({"id":format!("above-{x}-{y}"),"position_m":[f64::from(x)*0.003,f64::from(y)*0.003,0.008]}));
        }
    }
    let settings = json!({"harp_mode":"direct","duration_ns":20.,"source_frequency_hz":center,"source_width_hz":width,
        "time_steps":500000,"seconds":600.,"host_memory_bytes":34359738368u64,"device_memory_bytes":17179869184u64,"storage_bytes":68719476736u64,
        "field_observer":{"schema":"metaclaw.harp-field-observer/1","points":points,"components":["Ex","Ey","Ez","Hx","Hy","Hz"],"frequencies_hz":targets,
        "source_floor_abs_v_s":1e-30,"source_floor_relative":1e-6,"available_power_w":1.,"max_accumulator_bytes":1048576}});
    let manifest = json!({"schema":SCHEMA,"family_id":"metamaterial-hollow-local-targets-v1","baseline_conductor_ids":scene["initial_conductor_ids"],
        "scene":scene,"settings":settings,"interior_nodes":nodes,"max_changed_tiles":16});
    Family::from_manifest(&manifest)?;
    Ok(manifest)
}

/// Trusted deployment input. Online requests may select only existing tile IDs;
/// source, material, port, grid, boundary, observers and clock are immutable.
pub struct Family {
    manifest: Value,
    scene: Value,
    settings: Value,
    baseline: BTreeSet<String>,
    editable: BTreeSet<String>,
    maximum_changes: usize,
    policy: Policy,
    factors: Vec<Option<ReusableModes>>,
    description: Value,
}

fn ids(value: &Value) -> Result<BTreeSet<String>> {
    let raw = value.as_array().ok_or("tile IDs must be an array")?;
    if raw.len() > 4096 {
        return Err("tile ID count exceeds 4096".into());
    }
    let result: BTreeSet<_> = raw
        .iter()
        .map(|id| {
            id.as_str()
                .map(str::to_owned)
                .ok_or("tile ID must be text".into())
        })
        .collect::<Result<_>>()?;
    if result.len() != raw.len() {
        return Err("duplicate tile ID".into());
    }
    Ok(result)
}

impl Family {
    /// No propagation is performed. All possible editable conductor edges are
    /// checked against the local stars, including currently unselected tiles.
    pub fn from_manifest(manifest: &Value) -> Result<Self> {
        let object = manifest
            .as_object()
            .ok_or("family manifest object required")?;
        let keys = [
            "schema",
            "family_id",
            "scene",
            "settings",
            "interior_nodes",
            "baseline_conductor_ids",
            "max_changed_tiles",
        ];
        if object.len() != keys.len()
            || keys.iter().any(|k| !object.contains_key(*k))
            || manifest["schema"] != SCHEMA
        {
            return Err("exact Metamaterial local-family schema required".into());
        }
        let family_id = manifest["family_id"].as_str().ok_or("family ID required")?;
        if family_id.is_empty()
            || family_id.len() > 128
            || !family_id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"_.:-".contains(&b))
        {
            return Err("bounded family ID required".into());
        }
        let scene = manifest["scene"].clone();
        if scene["id"] != "metamaterial-antenna"
            || scene["boundary"]["type"] != "open"
            || scene["provenance"]["support"]["kind"] != "hollow"
        {
            return Err(
                "this family requires the actual hollow open-boundary Metamaterial scene".into(),
            );
        }
        let baseline = ids(&manifest["baseline_conductor_ids"])?;
        let maximum_changes = manifest["max_changed_tiles"]
            .as_u64()
            .filter(|&v| v > 0 && v <= 64)
            .ok_or("max_changed_tiles must be 1..64")? as usize;
        let mut settings = manifest["settings"].clone();
        let settings_object = settings.as_object_mut().ok_or("settings object required")?;
        if settings_object
            .get("harp_mode")
            .is_some_and(|v| v != "direct")
            || settings_object.contains_key("native_response")
        {
            return Err(
                "manifest must bind original Direct settings; family owns the local mode policy"
                    .into(),
            );
        }
        settings_object.insert("harp_mode".into(), json!("hybrid_response"));
        settings_object.insert("native_response".into(), json!({"schema":"metaclaw.harp-native-response/1", "interior_nodes":manifest["interior_nodes"], "trajectory_complex_s_limit":0.03}));
        let candidate = json!({"id":"family-baseline", "conductor_ids":baseline});
        let (plan, policy) = ScenePlan::from_mode_request(&scene, Some(&candidate), &settings)?;
        let support = plan.catalogue_support()?;
        let editable = support.elements().keys().cloned().collect::<BTreeSet<_>>();
        if !baseline.is_subset(&editable) {
            return Err("baseline contains undeclared design tiles".into());
        }
        support.candidate_mask(&baseline.iter().cloned().collect::<Vec<_>>())?;
        let nodes = policy
            .nodes()
            .ok_or("explicit local physical nodes required")?;
        let mut local_edges = BTreeSet::new();
        for &node in nodes {
            for axis in 0..3 {
                for shift in [-1isize, 0] {
                    let mut edge = [axis, node[0], node[1], node[2]];
                    edge[axis + 1] = node[axis]
                        .checked_add_signed(shift)
                        .ok_or("node outside mesh")?;
                    local_edges.insert(edge);
                }
            }
        }
        let mut protected_editable = Vec::new();
        for (id, edges) in support.conductor_edges() {
            if edges.iter().any(|e| local_edges.contains(e)) {
                if editable.contains(id) {
                    protected_editable.push(id.clone());
                } else {
                    return Err("local physical star intersects a fixed conductor".into());
                }
            }
        }
        if !protected_editable.is_empty() {
            return Err(format!(
                "local stars intersect editable tiles: {}",
                protected_editable.join(", ")
            ));
        }
        // The partition must be inside the physical hollow support, not a
        // detached exterior cell added solely to manufacture a smaller rank.
        let support_boxes: Vec<_> = plan
            .dielectrics
            .iter()
            .filter(|s| s.id != "dielectric-0")
            .collect();
        if support_boxes.is_empty() {
            return Err("hollow support solids required".into());
        }
        let mut bounds = [
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];
        for solid in support_boxes {
            for axis in 0..3 {
                bounds[2 * axis] = bounds[2 * axis].min(solid.bounds[2 * axis]);
                bounds[2 * axis + 1] = bounds[2 * axis + 1].max(solid.bounds[2 * axis + 1]);
            }
        }
        let mut physical_nodes = Vec::new();
        for &node in nodes {
            let mut p = [0.; 3];
            for axis in 0..3 {
                p[axis] = *plan.axes[axis].get(node[axis]).ok_or("node outside mesh")?;
            }
            if (0..3).any(|a| p[a] <= bounds[2 * a] || p[a] >= bounds[2 * a + 1]) {
                return Err(
                    "local nodes must be inside the actual antenna support envelope".into(),
                );
            }
            physical_nodes.push(p);
        }
        let description = json!({"schema":SCHEMA,"family_id":family_id,"scene_ref":{"id":scene["id"],"revision":scene["revision"]},
            "logical_mode":"reduced","actual_mode":"hybrid_response","reduction_implementation":"local_response",
            "domain":"bounded copper tile edits; exact fixed materials, source, feed, grid, boundaries, clock and outputs",
            "full_grid_propagation_retained":true,"whole_device_reduction":false,"saved_answer_reuse":false,
            "baseline_conductor_ids":baseline,"maximum_changed_tiles":maximum_changes,"editable_tile_count":editable.len(),
            "interior_nodes":nodes,"interior_node_coordinates_m":physical_nodes,"frequencies_hz":plan.frequencies(),
            "resources":plan.resource(),"native_trajectory_qualified":false,"physical_convergence_qualified":false});
        Ok(Self {
            manifest: manifest.clone(),
            scene,
            settings,
            baseline,
            editable,
            maximum_changes,
            policy,
            factors: vec![None; plan.forward_count()],
            description,
        })
    }
    pub fn manifest(&self) -> &Value {
        &self.manifest
    }
    pub fn description(&self) -> &Value {
        &self.description
    }
    pub fn request(&self, candidate: &Value) -> Result<Value> {
        let selected = ids(&candidate["conductor_ids"])?;
        if !selected.is_subset(&self.editable) {
            return Err("edit selects undeclared/fixed conductor IDs".into());
        }
        if selected.symmetric_difference(&self.baseline).count() > self.maximum_changes {
            return Err("edit exceeds frozen family tile-change domain".into());
        }
        // Recompile the exact scene incidence, including short and port checks.
        let (plan, _) = ScenePlan::from_mode_request(&self.scene, Some(candidate), &self.settings)?;
        plan.catalogue_support()?
            .candidate_mask(&selected.into_iter().collect::<Vec<_>>())?;
        Ok(
            json!({"scene":self.scene,"candidate":candidate,"settings":self.settings,"solver":"harp_v1"}),
        )
    }
    pub fn plan(&self, candidate: &Value) -> Result<ScenePlan> {
        let request = self.request(candidate)?;
        ScenePlan::from_mode_request(
            &request["scene"],
            Some(&request["candidate"]),
            &request["settings"],
        )
        .map(|(p, _)| p)
    }
    /// The caller owns exact physical preparation and the complete fresh solve.
    /// Only immutable locally compatible factors/basis survive across edits.
    /// Failure leaves prior reusable preparation intact.
    pub fn prepare_local<'a>(
        &mut self,
        plan: &ScenePlan,
        prepared: &'a PreparedScene,
    ) -> Result<PreparedModes<'a>> {
        if plan.scene != self.scene || plan.settings != self.settings {
            return Err("foreign family scene/settings".into());
        }
        self.request(&plan.candidate)?;
        let index = prepared.forward_index;
        let previous = self
            .factors
            .get(index)
            .ok_or("forward outside family")?
            .as_ref();
        let local = PreparedModes::prepare(prepared, &self.policy, previous)?;
        if !local.is_reduction() {
            return Err("family has no smaller executable local representation".into());
        }
        self.factors[index] = Some(local.reusable());
        Ok(local)
    }
}

/// Resolve explicitly chosen physical node coordinates without nearest-cell
/// rounding. The frozen manifest retains both the actual nodes and coordinates.
pub fn nodes_at(scene: &Value, coordinates: &[[f64; 3]]) -> Result<Vec<[usize; 3]>> {
    let mut axes = [Vec::new(), Vec::new(), Vec::new()];
    for (axis, name) in ["x", "y", "z"].iter().enumerate() {
        axes[axis] = scene["mesh"]["axes_m"][name]
            .as_array()
            .ok_or("mesh axes required")?
            .iter()
            .map(|v| v.as_f64().ok_or("finite coordinate required".into()))
            .collect::<Result<_>>()?;
    }
    coordinates
        .iter()
        .map(|p| {
            Ok([
                geometry::node(&axes[0], p[0])?,
                geometry::node(&axes[1], p[1])?,
                geometry::node(&axes[2], p[2])?,
            ])
        })
        .collect()
}
