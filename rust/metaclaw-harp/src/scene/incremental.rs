//! Opt-in fixed-grid preparation transactions. Global propagation is unchanged.
//! A staged candidate owns its arrays; committing cannot import transient fields.
use super::{ScenePlan, float64::PreparedScene64, geometry, mapped};
use crate::physical::{Material, PhysicalAssemblyPlan, Solid};
use serde_json::{Value, json};
use std::{collections::BTreeSet, sync::Arc, time::Instant};

/// Internal evidence, deliberately separate from a public request schema.
pub struct UpdateRecord {
    pub base_revision: u64,
    pub candidate_revision: u64,
    pub electric_coefficients: Vec<usize>,
    pub magnetic_coefficients: Vec<usize>,
    pub masks: Vec<usize>,
    pub port_weights: Vec<usize>,
    pub electric_action_rows: Vec<usize>,
    pub magnetic_action_rows: Vec<usize>,
    pub fallback_reason: Option<String>,
    pub preparation_s: f64,
    pub dependency_s: f64,
    pub assembly_s: f64,
    pub staged_array_bytes: Option<usize>,
    pub design_edit: Value,
}
impl UpdateRecord {
    pub fn to_json(&self) -> Value {
        json!({"schema":"metaclaw.harp-incremental-evidence/1",
            "design_edit":self.design_edit,
            "numerical_change":{"electric_coefficients":self.electric_coefficients,
                "magnetic_coefficients":self.magnetic_coefficients,"masks":self.masks,"port_weights":self.port_weights,
                "electric_action_rows":self.electric_action_rows,"magnetic_action_rows":self.magnetic_action_rows},
            "reuse_plan":{"supported":self.fallback_reason.is_none(),"fallback_reason":self.fallback_reason,
                "reused":if self.fallback_reason.is_none(){json!(["unchanged material coefficients","grid and ordering","CPML profiles"])}else{json!([])},
                "recomputed":if self.fallback_reason.is_none(){json!(["affected coefficients and masks","source port weights","fresh transient state"])}else{json!(["complete fresh preparation","fresh transient state"])},
                "operations":["validate revision and context","stage exact coefficient support","start fresh fields","run complete global evolution","commit only after acceptance"]},
            "execution_evidence":{"base_revision":self.base_revision,"candidate_revision":self.candidate_revision,
                "preparation_s":self.preparation_s,"dependency_s":self.dependency_s,"assembly_s":self.assembly_s,
                "staged_array_bytes":self.staged_array_bytes,"field_state_reused":false}})
    }
}

pub struct PreparedSession64 {
    owner: Arc<()>,
    revision: u64,
    plan: ScenePlan,
    prepared: PreparedScene64,
    epsilon: Vec<f64>,
    mu: Vec<f64>,
}
pub struct StagedScene64 {
    owner: Arc<()>,
    base_revision: u64,
    plan: ScenePlan,
    prepared: PreparedScene64,
    epsilon: Vec<f64>,
    mu: Vec<f64>,
    pub record: UpdateRecord,
}
impl StagedScene64 {
    pub fn prepared(&self) -> &PreparedScene64 {
        &self.prepared
    }
}

fn bits(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits())
}
fn material_eq(a: &Material, b: &Material) -> bool {
    a.id == b.id
        && bits(&a.epsilon_r, &b.epsilon_r)
        && bits(&a.mu_r, &b.mu_r)
        && a.sigma_s_m.to_bits() == b.sigma_s_m.to_bits()
}
fn solid_eq(a: &Solid, b: &Solid) -> bool {
    a.id == b.id && a.material == b.material && bits(&a.bounds, &b.bounds)
}
fn materials(plan: &ScenePlan, frequencies: &[f64]) -> Vec<Material> {
    let mut out = plan.materials.clone();
    for (m, l) in out.iter_mut().zip(&plan.losses) {
        m.sigma_s_m = match l.tangent {
            Some(t) => {
                core::f64::consts::TAU * frequencies[0] * crate::physical::EPS0 * m.epsilon_r[0] * t
            }
            None => l.sigma,
        };
    }
    out
}
fn compact(plan: &ScenePlan, m: &[Material]) -> Result<PhysicalAssemblyPlan, String> {
    PhysicalAssemblyPlan::new(
        plan.axes.clone(),
        m,
        &plan.dielectrics,
        &plan.finite,
        plan.allow_unaligned,
    )
    .map_err(mapped)
}
fn frequencies(plan: &ScenePlan) -> Vec<f64> {
    if plan.sampled_loss {
        vec![plan.frequencies[0]]
    } else {
        plan.frequencies.clone()
    }
}
fn admit_memory(old: crate::Layout, candidate: crate::Layout, limit: u64) -> Result<(), String> {
    let count = |l: crate::Layout| {
        l.count(true)
            .checked_add(l.count(false))
            .ok_or("incremental memory size overflow")
    };
    let bound = count(old)?
        .checked_add(count(candidate)?)
        .ok_or("incremental memory size overflow")?
        .checked_mul(128)
        .ok_or("incremental memory size overflow")?;
    if bound as u64 > limit {
        return Err("incremental transaction exceeds its host memory budget".into());
    }
    Ok(())
}
fn minima(plan: &ScenePlan, p: &PreparedScene64) -> Result<(Vec<f64>, Vec<f64>), String> {
    let compact = compact(plan, &materials(plan, &p.frequencies))?;
    Ok((
        (0..p.mesh.layout.count(true))
            .map(|i| compact.electric_at(i).unwrap().epsilon)
            .collect(),
        (0..p.mesh.layout.count(false))
            .map(|i| compact.magnetic_at(i).unwrap().1)
            .collect(),
    ))
}
fn masked_context(v: &Value, keys: &[&str]) -> Value {
    let mut out = v.clone();
    if let Some(obj) = out.as_object_mut() {
        for k in keys {
            obj.remove(*k);
        }
    }
    out
}
fn same_field(a: Option<&super::FieldRequest>, b: Option<&super::FieldRequest>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(a), Some(b)) => {
            a.components == b.components
                && bits(&a.frequencies, &b.frequencies)
                && a.points.len() == b.points.len()
                && a.points.iter().zip(&b.points).all(|(a, b)| bits(a, b))
        }
        _ => false,
    }
}
fn fallback(a: &ScenePlan, b: &ScenePlan) -> Option<String> {
    let reason = if a.thin_edges.is_some() || b.thin_edges.is_some() {
        Some("thin-edge metrics require fresh preparation")
    } else if a.copper_options.is_some() || b.copper_options.is_some() {
        Some("surface copper requires fresh preparation")
    } else if a.distributed || b.distributed || a.power || b.power {
        Some("extended port or power physics requires fresh preparation")
    } else if a.forward_count() != 1 || b.forward_count() != 1 {
        Some("frequency-specific loss forwards require fresh preparation")
    } else if !a.axes.iter().zip(&b.axes).all(|(a, b)| bits(a, b)) {
        Some("grid or ordering changed")
    } else if a.dt.to_bits() != b.dt.to_bits() {
        Some("time step changed")
    } else if a.steps != b.steps
        || !bits(&a.frequencies, &b.frequencies)
        || !same_field(a.field.as_ref(), b.field.as_ref())
    {
        Some("typed clock or observation context changed")
    } else if a.geometry.source != b.geometry.source
        || !bits(&a.geometry.weights, &b.geometry.weights)
        || !bits(&a.geometry.aperture, &b.geometry.aperture)
        || !a
            .geometry
            .line
            .iter()
            .zip(&b.geometry.line)
            .all(|(a, b)| bits(a, b))
    {
        Some("typed port geometry changed")
    } else if a.metals.len() != b.metals.len()
        || a.metals
            .iter()
            .zip(&b.metals)
            .any(|(a, b)| a.id != b.id || a.fixed != b.fixed || !bits(&a.bounds, &b.bounds))
        || a.finite.len() != b.finite.len()
        || a.finite.iter().zip(&b.finite).any(|(a, b)| !solid_eq(a, b))
    {
        Some("typed conductor catalogue changed")
    } else if a.layers != b.layers
        || !bits(
            &[
                a.cpml.reflection,
                a.cpml.kappa,
                a.cpml.alpha_rate,
                a.cpml.grading_order,
            ],
            &[
                b.cpml.reflection,
                b.cpml.kappa,
                b.cpml.alpha_rate,
                b.cpml.grading_order,
            ],
        )
    {
        Some("CPML changed")
    } else if masked_context(
        &a.settings,
        &[
            "source_amplitude",
            "source_phase_rad",
            "source_frequency_hz",
            "source_width_hz",
        ],
    ) != masked_context(
        &b.settings,
        &[
            "source_amplitude",
            "source_phase_rad",
            "source_frequency_hz",
            "source_width_hz",
        ],
    ) {
        Some("numerical or output settings changed")
    } else if masked_context(
        &a.scene,
        &[
            "id",
            "revision",
            "name",
            "provenance",
            "materials",
            "dielectrics",
            "initial_conductor_ids",
        ],
    ) != masked_context(
        &b.scene,
        &[
            "id",
            "revision",
            "name",
            "provenance",
            "materials",
            "dielectrics",
            "initial_conductor_ids",
        ],
    ) {
        Some("port, boundary, conductor catalogue or other scene context changed")
    } else if a.materials.len() != b.materials.len()
        || a.materials
            .iter()
            .zip(&b.materials)
            .any(|(a, b)| a.id != b.id)
        || a.dielectrics.len() != b.dielectrics.len()
        || a.dielectrics
            .iter()
            .zip(&b.dielectrics)
            .any(|(a, b)| a.id != b.id)
        || a.finite.len() != b.finite.len()
    {
        Some("material or solid ordering changed")
    } else {
        None
    };
    reason.map(str::to_owned)
}

/// Nonzero control-volume overlap, including staggered interfaces. This is the
/// same product support used by PhysicalAssemblyPlan, not a geometry bounding box.
fn box_support(
    p: &PhysicalAssemblyPlan,
    electric: bool,
    box_index: usize,
    out: &mut BTreeSet<usize>,
) {
    let (offsets, boxes) = if electric {
        (&p.electric_offsets, p.electric_boxes)
    } else {
        (&p.magnetic_offsets, p.magnetic_boxes)
    };
    for c in 0..3 {
        let dims = p.layout.dims(electric, c);
        let base = (c * (boxes + 1) + box_index + 1) * 3;
        let q: [Vec<usize>; 3] = core::array::from_fn(|a| {
            (0..dims[a])
                .filter(|&q| p.factors[offsets[base + a] as usize + q] != 0.)
                .collect()
        });
        for &x in &q[0] {
            for &y in &q[1] {
                for &z in &q[2] {
                    out.insert(p.layout.offset(electric, c) + (x * dims[1] + y) * dims[2] + z);
                }
            }
        }
    }
}
/// Actual read dependencies in the existing E/H stencils, including shared H.
fn action_support(
    l: crate::Layout,
    es: &BTreeSet<usize>,
    hs: &BTreeSet<usize>,
    masks: &[usize],
) -> (Vec<usize>, Vec<usize>) {
    let mut er = es.clone();
    er.extend(masks);
    let mut hr = hs.clone();
    for &i in &er {
        let (c, q) = l.decode(i, true);
        let mut g = q.map(|v| v as i32);
        for (a, g_a) in g.iter_mut().enumerate() {
            if a != c {
                *g_a += 1;
            }
        }
        for a in 0..3 {
            if a != c {
                let b = 3 - a - c;
                for shift in [0, -1] {
                    let mut gg = g;
                    gg[b] += shift;
                    if let Some(h) = l.magnetic_index(a, gg) {
                        hr.insert(h);
                    }
                }
            }
        }
    }
    // The E half-step reads H after its update. Include H rows changed by
    // electric metrics or masks, not only rows with changed H coefficients.
    for &i in &hr {
        let (a, q) = l.decode(i, false);
        let g = q.map(|v| v as i32);
        for term in 0..2 {
            let b = (a + 1 + term) % 3;
            let c = (a + 2 - term) % 3;
            for shift in [0, 1] {
                let mut gg = g;
                gg[b] += shift;
                if let Some(e) = l.electric_index(c, gg) {
                    er.insert(e);
                }
            }
        }
    }
    (er.into_iter().collect(), hr.into_iter().collect())
}

impl ScenePlan {
    /// Refuse physics whose state is outside the incremental preparation key.
    pub fn admit_incremental_reuse(&self) -> Result<(), String> {
        if self.plane_wave().is_some() || self.requires_multiport() {
            return Err("Incremental reuse does not support plane-wave or multiport excitation.".into());
        }
        if self.symmetry.is_some() || self.boundary_walls().pmc.contains(&true) {
            return Err("Incremental reuse does not support magnetic walls or symmetry planes.".into());
        }
        if self.dispersive_materials.iter().any(Option::is_some) {
            return Err("Incremental reuse does not support dispersive material poles.".into());
        }
        if !self.lumped_elements.is_empty() {
            return Err("Incremental reuse does not support lumped elements.".into());
        }
        if self.spectral.is_some() || self.settings["port_record"] == true {
            return Err("Incremental reuse does not support retained port recording or spectral exports.".into());
        }
        if self.settings.get("multi_device").is_some() {
            return Err("Incremental reuse does not support multi-device propagation.".into());
        }
        Ok(())
    }
}

impl PreparedSession64 {
    pub fn new(plan: ScenePlan) -> Result<Self, String> {
        plan.admit_incremental_reuse()?;
        let prepared = plan.prepare_forward_f64(0)?;
        let (epsilon, mu) = minima(&plan, &prepared)?;
        Ok(Self {
            owner: Arc::new(()),
            revision: 0,
            plan,
            prepared,
            epsilon,
            mu,
        })
    }
    pub fn revision(&self) -> u64 {
        self.revision
    }
    pub fn prepared(&self) -> &PreparedScene64 {
        &self.prepared
    }
    /// Forced-fresh uses the untouched independent full physical compiler.
    pub fn stage(
        &self,
        base_revision: u64,
        plan: ScenePlan,
        force_fresh: bool,
    ) -> Result<StagedScene64, String> {
        if base_revision != self.revision {
            return Err("edit base revision is stale".into());
        }
        plan.admit_incremental_reuse()?;
        // Conservative bound for accepted/staged numeric arrays plus worst-case
        // BTree support and action rows. Refuse before allocating the candidate.
        let candidate_layout =
            crate::Layout::new(plan.axes.each_ref().map(|a| a.len() - 1)).map_err(mapped)?;
        let limit = plan.effective_settings()["host_memory_bytes"]
            .as_u64()
            .ok_or("host memory budget is missing")?;
        admit_memory(self.prepared.mesh.layout, candidate_layout, limit)?;
        let started = Instant::now();
        let candidate_revision = self.revision.checked_add(1).ok_or("revision overflow")?;
        let why = if force_fresh {
            Some("forced fresh reference".into())
        } else {
            fallback(&self.plan, &plan)
        };
        let mut record = UpdateRecord {
            base_revision,
            candidate_revision,
            electric_coefficients: vec![],
            magnetic_coefficients: vec![],
            masks: vec![],
            port_weights: vec![],
            electric_action_rows: vec![],
            magnetic_action_rows: vec![],
            fallback_reason: why,
            preparation_s: 0.,
            dependency_s: 0.,
            assembly_s: 0.,
            staged_array_bytes: None,
            design_edit: json!({"base_scene":self.plan.scene["id"],"base_scene_revision":self.plan.scene["revision"],"candidate_scene":plan.scene["id"],"candidate_scene_revision":plan.scene["revision"],"base_candidate":self.plan.candidate,"candidate":plan.candidate,"units":"m","old_materials":self.plan.scene["materials"],"new_materials":plan.scene["materials"],"old_dielectrics":self.plan.scene["dielectrics"],"new_dielectrics":plan.scene["dielectrics"],"old_settings":self.plan.settings,"new_settings":plan.settings,"requested_frequencies_hz":plan.frequencies,"resolved_dt_s":plan.dt,"resolved_steps":plan.steps,"resolved_source":{"amplitude":plan.source.amplitude,"phase_rad":plan.source.phase,"frequency_hz":plan.source.frequency_hz,"width_hz":plan.source.width_hz}}),
        };
        if record.fallback_reason.is_some() {
            let prepared = plan.prepare_forward_f64(0)?;
            let (epsilon, mu) = minima(&plan, &prepared)?;
            record.preparation_s = started.elapsed().as_secs_f64();
            return Ok(StagedScene64 {
                owner: self.owner.clone(),
                base_revision,
                plan,
                prepared,
                epsilon,
                mu,
                record,
            });
        }
        let f = frequencies(&plan);
        let old_m = materials(&self.plan, &self.prepared.frequencies);
        let new_m = materials(&plan, &f);
        let mut es = BTreeSet::new();
        let mut hs = BTreeSet::new();
        let changed_boxes: Vec<_> = self
            .plan
            .dielectrics
            .iter()
            .chain(&self.plan.finite)
            .zip(plan.dielectrics.iter().chain(&plan.finite))
            .enumerate()
            .filter_map(|(b, (old, new))| {
                (!solid_eq(old, new) || !material_eq(&old_m[old.material], &new_m[new.material]))
                    .then_some(b)
            })
            .collect();
        let new_compact = if changed_boxes.is_empty() {
            None
        } else {
            Some(compact(&plan, &new_m)?)
        };
        if let Some(new_compact) = &new_compact {
            let old_compact = compact(&self.plan, &old_m)?;
            for b in changed_boxes {
                box_support(&old_compact, true, b, &mut es);
                box_support(new_compact, true, b, &mut es);
                if b < plan.dielectrics.len() {
                    box_support(&old_compact, false, b, &mut hs);
                    box_support(new_compact, false, b, &mut hs);
                }
            }
        }
        let masks: Vec<_> = self
            .plan
            .geometry
            .selected_edges
            .symmetric_difference(&plan.geometry.selected_edges)
            .map(|&e| geometry::index(&self.prepared.mesh.layout, e))
            .collect::<Result<_, _>>()?;
        record.dependency_s = started.elapsed().as_secs_f64();
        let assembly_started = Instant::now();
        let mut mesh = self.prepared.mesh.clone();
        let mut ca = self.prepared.ca.clone();
        let mut cb = self.prepared.cb.clone();
        let mut epsilon = self.epsilon.clone();
        let mut mu = self.mu.clone();
        for &i in &es {
            let v = new_compact
                .as_ref()
                .expect("changed material support")
                .electric_at(i)
                .ok_or("electric support outside grid")?;
            mesh.mass[i] = v.mass;
            mesh.ie[i] = v.ie;
            mesh.loss[i] = v.loss;
            mesh.copper_loss[i] = v.copper_loss;
            mesh.dielectric_loss[i] = v.dielectric_loss;
            epsilon[i] = v.epsilon;
            ca[i] = (1. - plan.dt * v.loss / 2.) / (1. + plan.dt * v.loss / 2.);
            cb[i] = plan.dt / (1. + plan.dt * v.loss / 2.);
        }
        for &i in &hs {
            let (sh, m) = new_compact
                .as_ref()
                .expect("changed material support")
                .magnetic_at(i)
                .ok_or("magnetic support outside grid")?;
            mesh.sh[i] = sh;
            mu[i] = m;
        }
        for &i in &masks {
            mesh.pec[i] = 1 - self.prepared.mesh.pec[i];
        }
        if !es.is_empty() {
            mesh.minimum_epsilon = epsilon.iter().copied().fold(f64::INFINITY, f64::min);
        }
        if !hs.is_empty() {
            mesh.minimum_mu = mu.iter().copied().fold(f64::INFINITY, f64::min);
        }
        if plan.dt >= mesh.cfl_limit() {
            return Err("requested clock exceeds material CFL".into());
        }
        let mut indices = Vec::new();
        let mut g = Vec::new();
        for (&e, &w) in plan.geometry.source.iter().zip(&plan.geometry.weights) {
            let i = geometry::index(&mesh.layout, e)?;
            if mesh.pec[i] != 0 {
                return Err("driven port overlaps PEC".into());
            }
            indices.push(i);
            g.push(w / mesh.mass[i].sqrt());
        }
        record.port_weights = indices
            .iter()
            .zip(g.iter().zip(&self.prepared.g))
            .filter_map(|(&i, (a, b))| (a.to_bits() != b.to_bits()).then_some(i))
            .collect();
        let mut action_e = es.clone();
        if !record.port_weights.is_empty() {
            // The rank-one terminal couples every source edge to every other
            // source edge. One changed weight invalidates all those rows.
            action_e.extend(&indices);
        }
        let (er, hr) = action_support(self.prepared.mesh.layout, &action_e, &hs, &masks);
        // A material edit may alter observer weights or invalidate its clearance.
        let observer = if es.is_empty() && hs.is_empty() {
            self.prepared.observer.clone()
        } else if let Some(field) = plan.field.as_ref() {
            let metals: Vec<_> = plan
                .metals
                .iter()
                .map(|m| Solid {
                    id: m.id.clone(),
                    material: 0,
                    bounds: m.bounds,
                })
                .chain(plan.finite.iter().cloned())
                .collect();
            Some(Arc::new(
                crate::physical::PhysicalObserver::compile(
                    &mesh,
                    &field.points,
                    &field.components,
                    &new_m,
                    &plan.dielectrics,
                    &metals,
                    &[plan.geometry.aperture],
                    &indices,
                    plan.layers,
                    &self.prepared.profiles,
                )
                .map_err(mapped)?,
            ))
        } else {
            None
        };
        let pulse = plan.pulse_samples()?;
        let prepared = PreparedScene64 {
            resistance: plan.port_resistance_ohm(),
            mesh,
            indices,
            g,
            source: plan.source,
            observer,
            observer_frequencies: plan
                .field
                .as_ref()
                .map_or_else(Vec::new, |v| v.frequencies.clone()),
            ca,
            cb,
            profiles: self.prepared.profiles.clone(),
            pulse,
            frequencies: f,
            dt: plan.dt,
            forward_index: 0,
            radiation: None,
            copper: None,
            distributed: None,
            dispersive: None,
            lumped_elements: Vec::new(),
            material_conductivities: json!(
                new_m
                    .iter()
                    .map(|m| (&m.id, m.sigma_s_m))
                    .collect::<std::collections::BTreeMap<_, _>>()
            ),
        };
        record.electric_coefficients = es.into_iter().collect();
        record.magnetic_coefficients = hs.into_iter().collect();
        record.masks = masks;
        record.electric_action_rows = er;
        record.magnetic_action_rows = hr;
        record.staged_array_bytes = Some(
            8 * (prepared.mesh.axes.iter().map(Vec::len).sum::<usize>()
                + prepared.mesh.mass.len() * 5
                + prepared.ca.len()
                + prepared.cb.len()
                + prepared.mesh.sh.len()
                + prepared.mesh.widths.len()
                + prepared.profiles.len()
                + prepared.pulse.len()
                + prepared.frequencies.len()
                + prepared.observer_frequencies.len()
                + prepared.g.len()
                + epsilon.len()
                + mu.len())
                + prepared.mesh.pec.len()
                + prepared.mesh.h_excluded.len()
                + prepared.indices.len() * std::mem::size_of::<usize>()
                + prepared.observer.as_ref().map_or(0, |o| {
                    (o.offsets.len() + o.indices.len()) * std::mem::size_of::<usize>()
                        + o.coefficients.len() * 8
                        + o.magnetic.len()
                }),
        );
        record.assembly_s = assembly_started.elapsed().as_secs_f64();
        record.preparation_s = started.elapsed().as_secs_f64();
        Ok(StagedScene64 {
            owner: self.owner.clone(),
            base_revision,
            plan,
            prepared,
            epsilon,
            mu,
            record,
        })
    }
    /// Caller supplies acceptance only after successful execution/validation.
    /// Foreign and stale stages cannot mutate the accepted snapshot.
    pub fn commit(&mut self, stage: StagedScene64) -> Result<(), String> {
        if !Arc::ptr_eq(&self.owner, &stage.owner) || stage.base_revision != self.revision {
            return Err("staged edit belongs to a different or stale session".into());
        }
        self.revision = self.revision.checked_add(1).ok_or("revision overflow")?;
        self.plan = stage.plan;
        self.prepared = stage.prepared;
        self.epsilon = stage.epsilon;
        self.mu = stage.mu;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn action_rows_include_the_composed_h_then_e_stencil() {
        let layout = crate::Layout::new([6; 3]).unwrap();
        let electric = layout.electric_index(0, [2, 2, 2]).unwrap();
        let electric_next_z = layout.electric_index(0, [2, 2, 3]).unwrap();
        let electric_z = layout.electric_index(2, [2, 2, 2]).unwrap();
        let electric_z_next_x = layout.electric_index(2, [3, 2, 2]).unwrap();
        let magnetic_y = layout.magnetic_index(1, [2, 2, 2]).unwrap();
        let empty = std::collections::BTreeSet::new();
        let (er, hr) = super::action_support(layout, &[electric].into(), &empty, &[]);
        assert!(hr.contains(&magnetic_y));
        assert!(er.contains(&electric));
        assert!(er.contains(&electric_next_z));
        assert!(er.len() > 1);
        let (er, hr) = super::action_support(layout, &empty, &[magnetic_y].into(), &[]);
        assert_eq!(hr, vec![magnetic_y]);
        assert_eq!(er.len(), 4);
        for expected in [electric, electric_next_z, electric_z, electric_z_next_x] {
            assert!(er.contains(&expected));
        }
        let (mask_er, mask_hr) = super::action_support(layout, &empty, &empty, &[electric]);
        assert!(mask_hr.contains(&magnetic_y));
        assert!(mask_er.contains(&electric_next_z));
    }

    #[test]
    fn memory_admission_counts_a_larger_fallback_grid_before_allocation() {
        let old = crate::Layout::new([10; 3]).unwrap();
        let candidate = crate::Layout::new([100; 3]).unwrap();
        assert!(super::admit_memory(old, old, 300_000_000).is_ok());
        assert!(super::admit_memory(old, candidate, 300_000_000).is_err());
        assert!(super::admit_memory(candidate, old, 300_000_000).is_err());
    }
}
