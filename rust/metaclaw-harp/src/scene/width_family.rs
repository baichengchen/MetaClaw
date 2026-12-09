//! Offline physical owner for the original single x-width material family.
//! Nothing here advances fields or turns an open exterior into a closed model.
use super::*;
use crate::whole_device::{
    native::{Descriptor, Limits as NativeLimits},
    width::WidthFamily,
};

pub struct PreparedDomain {
    reference: PreparedScene,
    background: PhysicalMesh,
    background_g: Vec<f64>,
    profiles: Vec<f64>,
    insert: Solid,
    material: Material,
    interval: [f64; 2],
}
impl ScenePlan {
    /// Moving x faces only, fixed center/y/z, one nondispersive insert. The
    /// swept material volume cannot overlap any other dielectric. The native
    /// descriptor subsequently requires the port-connected region to be free
    /// of CPML/copper; no domain truncation is introduced by this compiler.
    pub fn prepare_width_domain(
        &self,
        insert_id: &str,
        interval: [f64; 2],
        maximum_bytes: usize,
    ) -> Result<PreparedDomain> {
        if self.sampled_loss
            || self.dispersive_materials.iter().any(Option::is_some)
            || self.field.is_some()
            || interval.iter().any(|w| !w.is_finite() || *w <= 0.)
            || interval[0] >= interval[1]
        {
            return Err("width family requires nondispersive RF-only physical input and ordered positive bounds".into());
        }
        // This owner prepares two physical meshes and coefficient vectors, not
        // a CUDA context/full runtime. Keep the original scene admission and
        // add an owned-array estimate without multiplying its fixed CUDA margin.
        let layout =
            crate::Layout::new(self.axes.each_ref().map(|a| a.len() - 1)).map_err(mapped)?;
        let estimate = layout
            .count(true)
            .checked_add(layout.count(false))
            .and_then(|n| n.checked_mul(256))
            .and_then(|n| self.steps.checked_mul(8).and_then(|p| n.checked_add(p)))
            .and_then(|n| n.checked_add(16 << 20));
        if estimate.is_none_or(|n| n > maximum_bytes) {
            return Err("width family physical workspace budget".into());
        }
        let insert = self
            .dielectrics
            .iter()
            .find(|d| d.id == insert_id)
            .ok_or("unknown width insert")?
            .clone();
        let material = self.materials[insert.material].clone();
        if material.mu_r != [1.; 3] {
            return Err("width family requires unchanged unit permeability".into());
        }
        let center = (insert.bounds[0] + insert.bounds[1]) * 0.5;
        let baseline = (insert.bounds[1] - insert.bounds[0]) * 1000.;
        if baseline < interval[0] || baseline > interval[1] {
            return Err("reference insert width outside family".into());
        }
        let mut swept = insert.bounds;
        swept[0] = center - interval[1] * 0.0005;
        swept[1] = center + interval[1] * 0.0005;
        if (0..3).any(|a| {
            swept[2 * a] < self.axes[a][0] || swept[2 * a + 1] > *self.axes[a].last().unwrap()
        }) {
            return Err("width family leaves physical mesh".into());
        }
        if self
            .dielectrics
            .iter()
            .filter(|d| d.id != insert_id)
            .any(|d| {
                (0..3).all(|a| {
                    swept[2 * a + 1].min(d.bounds[2 * a + 1]) > swept[2 * a].max(d.bounds[2 * a])
                })
            })
        {
            return Err("swept width insert overlaps another dielectric".into());
        }
        let reference = self.prepare_forward(0)?;
        let solids: Vec<_> = self
            .dielectrics
            .iter()
            .filter(|d| d.id != insert_id)
            .cloned()
            .collect();
        let mut background =
            PhysicalMesh::compile(self.axes.clone(), &self.materials, &solids, &self.finite)
                .map_err(mapped)?;
        background.pec.clone_from(&reference.mesh.pec);
        let background_g = reference
            .indices
            .iter()
            .zip(&self.geometry.weights)
            .map(|(&i, &weight)| weight / background.mass[i].sqrt())
            .collect();
        let profiles =
            cpml_profiles(&reference.mesh, self.dt, self.layers, self.cpml).map_err(mapped)?;
        Ok(PreparedDomain {
            reference,
            background,
            background_g,
            profiles,
            insert,
            material,
            interval,
        })
    }
}
impl PreparedDomain {
    pub fn reference(&self) -> &PreparedScene {
        &self.reference
    }
    /// The callback may retain only owned reduced results. Its descriptor and
    /// width-family borrows cannot escape this complete offline admission.
    pub fn with_family<T, C: FnMut() -> bool>(
        &self,
        limits: NativeLimits,
        mut cancel: C,
        action: impl FnOnce(&WidthFamily<'_, '_>, &mut C) -> Result<T>,
    ) -> Result<T> {
        if cancel() {
            return Err("width family admission cancelled".into());
        }
        let d = Descriptor::prepare(
            self.reference.config(),
            &self.reference.mesh,
            &self.profiles,
            &self.reference.g_geometry,
            limits,
            &mut cancel,
        )
        .map_err(mapped)?;
        let width = WidthFamily::prepare(
            &d,
            &self.background,
            &self.background_g,
            &self.reference.indices,
            &self.insert,
            &self.material,
            self.interval,
        )
        .map_err(mapped)?;
        if cancel() {
            return Err("width family admission cancelled".into());
        }
        action(&width, &mut cancel)
    }
}
