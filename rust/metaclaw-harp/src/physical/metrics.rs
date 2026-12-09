//! Sparse views of the same prepared metrics for host-side support compilers.
use super::{PhysicalAssemblyPlan, PhysicalMesh, interval};
use crate::{Error, Layout, edge_hodge::EdgeCorrection};

pub(crate) struct ElectricSample {
    pub mass: f64,
    pub ie: f64,
    pub loss: f64,
    pub copper_loss: f64,
    pub dielectric_loss: f64,
    pub pec: bool,
}

/// The full CPU compiler and compact device metadata share their observer,
/// flux-monitor and loss arithmetic through this view. Compact samples apply
/// the exact sparse correction before any support compiler sees the metrics.
pub(crate) enum MetricSampler<'a> {
    Full(&'a PhysicalMesh),
    Compact {
        plan: &'a PhysicalAssemblyPlan,
        pec_indices: &'a [usize],
        correction: Option<&'a EdgeCorrection>,
    },
}

impl MetricSampler<'_> {
    pub(crate) fn axes(&self) -> &[Vec<f64>; 3] {
        match self {
            Self::Full(mesh) => &mesh.axes,
            Self::Compact { plan, .. } => &plan.axes,
        }
    }
    pub(crate) fn layout(&self) -> Layout {
        match self {
            Self::Full(mesh) => mesh.layout,
            Self::Compact { plan, .. } => plan.layout,
        }
    }
    pub(crate) fn electric(&self, index: usize) -> Option<ElectricSample> {
        match self {
            Self::Full(mesh) => Some(ElectricSample {
                mass: *mesh.mass.get(index)?,
                ie: *mesh.ie.get(index)?,
                loss: *mesh.loss.get(index)?,
                copper_loss: *mesh.copper_loss.get(index)?,
                dielectric_loss: *mesh.dielectric_loss.get(index)?,
                pec: *mesh.pec.get(index)? != 0,
            }),
            Self::Compact {
                plan,
                pec_indices,
                correction,
            } => {
                let value = plan.electric_at(index)?;
                let mut mass = value.mass;
                let mut ie = value.ie;
                if let Some(correction) = correction
                    && let Ok(slot) = correction.electric_index.binary_search(&index)
                {
                    mass *= correction.electric_gamma[slot];
                    ie = 1. / mass.sqrt();
                }
                Some(ElectricSample {
                    mass,
                    ie,
                    loss: value.loss,
                    copper_loss: value.copper_loss,
                    dielectric_loss: value.dielectric_loss,
                    pec: pec_indices.binary_search(&index).is_ok(),
                })
            }
        }
    }
    pub(crate) fn magnetic(&self, index: usize) -> Option<f64> {
        match self {
            Self::Full(mesh) => mesh.sh.get(index).copied(),
            Self::Compact {
                plan, correction, ..
            } => {
                let mut sh = plan.magnetic_at(index)?.0;
                if let Some(correction) = correction
                    && let Ok(slot) = correction.magnetic_index.binary_search(&index)
                {
                    sh *= correction.magnetic_gamma[slot].sqrt();
                }
                Some(sh)
            }
        }
    }
    pub(crate) fn control(&self, index: usize, magnetic: bool) -> [f64; 6] {
        if let Self::Full(mesh) = self {
            return mesh.control(index, magnetic);
        }
        let (component, q) = self.layout().decode(index, !magnetic);
        let mut bounds = [0.; 6];
        for a in 0..3 {
            let node = (a == component) == magnetic;
            let position = q[a] + usize::from(!magnetic && a != component);
            let (lo, hi) = interval(&self.axes()[a], node, position);
            bounds[2 * a] = lo;
            bounds[2 * a + 1] = hi;
        }
        bounds
    }
    pub(crate) fn loss_indices(&self) -> Result<Vec<usize>, Error> {
        match self {
            Self::Full(mesh) => Ok(mesh
                .loss
                .iter()
                .enumerate()
                .filter_map(|(i, &loss)| (loss != 0.).then_some(i))
                .collect()),
            Self::Compact { plan, .. } => plan.nonzero_loss_indices(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::edge_hodge;
    #[test]
    fn sparse_metric_samples_match_every_corrected_full_mesh_state() {
        let axis: Vec<_> = (0..=8).map(|i| f64::from(i) * 0.001).collect();
        let plan =
            PhysicalAssemblyPlan::new([axis.clone(), axis.clone(), axis], &[], &[], &[], false)
                .unwrap();
        let mut pec = Vec::new();
        for component in 0..2 {
            for x in 2..6 + usize::from(component != 0) {
                for y in 2..6 + usize::from(component != 1) {
                    pec.push(
                        plan.layout
                            .electric_index(component, [x as i32, y as i32, 4])
                            .unwrap(),
                    );
                }
            }
        }
        pec.sort_unstable();
        let correction = edge_hodge::correction_from_plan(&plan, &pec, 0.0018, &[]).unwrap();
        assert!(!correction.electric_index.is_empty());
        assert!(!correction.magnetic_index.is_empty());
        let mut full = plan.assemble().unwrap();
        for &i in &pec {
            full.pec[i] = 1;
        }
        let full = edge_hodge::apply_owned(full, 0.0018, &[], None)
            .unwrap()
            .mesh;
        let sampled = MetricSampler::Compact {
            plan: &plan,
            pec_indices: &pec,
            correction: Some(&correction),
        };
        for i in 0..plan.layout.count(true) {
            let value = sampled.electric(i).unwrap();
            assert_eq!(value.mass.to_bits(), full.mass[i].to_bits());
            assert_eq!(value.ie.to_bits(), full.ie[i].to_bits());
            assert_eq!(value.loss.to_bits(), full.loss[i].to_bits());
            assert_eq!(value.pec, full.pec[i] != 0);
            assert_eq!(
                sampled.control(i, false).map(f64::to_bits),
                full.control(i, false).map(f64::to_bits)
            );
        }
        for i in 0..plan.layout.count(false) {
            assert_eq!(sampled.magnetic(i).unwrap().to_bits(), full.sh[i].to_bits());
            assert_eq!(
                sampled.control(i, true).map(f64::to_bits),
                full.control(i, true).map(f64::to_bits)
            );
        }
    }
}
