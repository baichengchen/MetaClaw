//! Preparation shared by every excitation of one antenna-scene network.
//! Geometry, CPML, port support and the source clock are built once. A sampled
//! loss tangent updates only conduction coefficients between frequency groups.
use super::multiport::{MultiportResponse, SpectralColumn, extract_spectra};
use super::{Result, ScenePlan, float64::PreparedScene64, geometry};
use crate::{
    observe::Complex64,
    physical::{EPS0, PhysicalAssemblyPlan},
    two_port::{FieldCoefficients, MultiTerminalConfig, Terminal, TerminalSupport, spectra_n},
};

pub struct PreparedMultiportScene {
    pub base: PreparedScene64,
    pub ports: Vec<TerminalSupport>,
    pub reference_ohms: Vec<f64>,
    loss_assembly: Option<PhysicalAssemblyPlan>,
    material_schedule: Option<MaterialSchedule>,
    material_forward_count: usize,
}

/// Immutable conductivity law bound to the scene that created the preparation.
struct MaterialSchedule {
    frequencies: Vec<f64>,
    conductivities: Vec<Vec<f64>>,
    material_ids: Vec<String>,
    solid_materials: Vec<usize>,
}

impl ScenePlan {
    pub(super) fn validate_multiport_features(&self) -> Result<()> {
        for (requested, reason) in [
            (self.plane_wave().is_some(),
                "Driven multiport execution does not support plane-wave excitation."),
            (self.settings.get("multi_device").is_some(),
                "Driven multiport execution does not support multi-device propagation."),
            (self.symmetry().is_some() || self.boundary_walls().pmc.iter().any(|&v| v),
                "Multiport excitation with PMC or symmetry boundaries is not supported."),
            (!self.lumped_elements.is_empty(),
                "Multiport excitation with lumped elements is not supported."),
            (self.dispersive_materials.iter().any(Option::is_some),
                "Multiport excitation with dispersive materials is not supported."),
            (self.settings.get("port_record") == Some(&serde_json::Value::Bool(true)),
                "Multiport excitation with retained port recording is not supported."),
            (self.spectral_request().is_some(),
                "Multiport excitation with radiation or spectral exports is not supported."),
        ] {
            if requested {
                return Err(reason.into());
            }
        }
        Ok(())
    }

    /// This endpoint also permits a singleton for direct comparison, while the
    /// ordinary one-50-ohm worker continues to use its unmodified arithmetic.
    pub fn prepare_multiport(&self) -> Result<PreparedMultiportScene> {
        self.validate_multiport_features()?;
        if self.distributed
            || self.power
            || self.field.is_some()
            || self.automatic_duration.is_some()
            || self.thin_edges.is_some()
            || self.copper_options.is_some()
        {
            return Err("Scene multiport execution supports uniform lumped ports without observers, surface copper, thin-edge correction or automatic duration".into());
        }
        let base = self.prepare_forward_f64_material(0)?;
        let mut ports = Vec::with_capacity(self.port_count());
        let mut all = std::collections::BTreeSet::new();
        for (p, id) in self.port_ids().iter().enumerate() {
            let (source, weights) = self.port_geometry(p);
            let mut indices = Vec::with_capacity(source.len());
            let mut g = Vec::with_capacity(source.len());
            for (edge, weight) in source.iter().zip(weights) {
                let i = geometry::index(&base.mesh.layout, *edge)?;
                if base.mesh.pec[i] != 0 || !all.insert(i) {
                    return Err("Scene ports require disjoint non-PEC electric supports".into());
                }
                indices.push(i);
                g.push(weight / base.mesh.mass[i].sqrt());
            }
            ports.push(TerminalSupport {
                id: id.to_string(),
                indices,
                g,
                kind: crate::two_port::TerminalKind::Legacy,
            });
        }
        let loss_assembly = if self.sampled_loss {
            Some(
                PhysicalAssemblyPlan::new(
                    self.axes.clone(),
                    &self.materials,
                    &self.dielectrics,
                    &self.finite,
                    self.allow_unaligned,
                )
                .map_err(super::mapped)?,
            )
        } else {
            None
        };
        let material_schedule = self.sampled_loss.then(|| MaterialSchedule {
            frequencies: self.frequencies.clone(),
            conductivities: self
                .frequencies
                .iter()
                .map(|&frequency| {
                    self.materials
                        .iter()
                        .zip(&self.losses)
                        .map(|(material, loss)| match loss.tangent {
                            Some(t) => {
                                core::f64::consts::TAU
                                    * frequency
                                    * EPS0
                                    * material.epsilon_r[0]
                                    * t
                            }
                            None => loss.sigma,
                        })
                        .collect()
                })
                .collect(),
            material_ids: self
                .materials
                .iter()
                .map(|material| material.id.clone())
                .collect(),
            solid_materials: self
                .dielectrics
                .iter()
                .chain(&self.finite)
                .map(|solid| solid.material)
                .collect(),
        });
        Ok(PreparedMultiportScene {
            base,
            ports,
            reference_ohms: self.reference_ohms(),
            loss_assembly,
            material_schedule,
            material_forward_count: self.material_forward_count(),
        })
    }
}

impl PreparedMultiportScene {
    pub fn terminals(&self) -> Vec<Terminal<'_, f64>> {
        self.ports
            .iter()
            .map(|p| Terminal {
                indices: &p.indices,
                g: &p.g,
            })
            .collect()
    }
    pub fn config<'a>(
        &'a self,
        terminals: &'a [Terminal<'a, f64>],
        driven: usize,
    ) -> MultiTerminalConfig<'a, f64> {
        MultiTerminalConfig {
            layout: self.base.mesh.layout,
            coefficients: FieldCoefficients {
                widths: &self.base.mesh.widths,
                sh: &self.base.mesh.sh,
                ie: &self.base.mesh.ie,
                ca: &self.base.ca,
                cb: &self.base.cb,
                profiles: &self.base.profiles,
                pec: &self.base.mesh.pec,
            },
            dt: self.base.dt,
            pulse: &self.base.pulse,
            terminals,
            resistances: &self.reference_ohms,
            driven,
            threads: 1,
        }
    }
    /// One frequency's conductivity law; no grid, metric, CPML or device
    /// allocation is reconstructed. The scalar update and overlap arithmetic
    /// are those of the existing compact physical assembler.
    pub fn select_material(&mut self, index: usize) -> Result<()> {
        if index >= self.material_forward_count {
            return Err("Material forward index is outside the declared frequency roster".into());
        }
        let Some(assembly) = self.loss_assembly.as_mut() else {
            return Ok(());
        };
        let schedule = self
            .material_schedule
            .as_ref()
            .expect("bound material schedule");
        let frequency = schedule.frequencies[index];
        let conductivities = &schedule.conductivities[index];
        for component in 0..3 {
            for (b, &material) in schedule.solid_materials.iter().enumerate() {
                assembly.electric_scalars[2 * (component * assembly.electric_boxes + b) + 1] =
                    conductivities[material];
            }
        }
        for i in 0..self.base.ca.len() {
            let metric = assembly
                .electric_at(i)
                .ok_or("Invalid compact material coefficient")?;
            let denominator = 1. + self.base.dt * metric.loss / 2.;
            self.base.ca[i] = (1. - self.base.dt * metric.loss / 2.) / denominator;
            self.base.cb[i] = self.base.dt / denominator;
            self.base.mesh.loss[i] = metric.loss;
            self.base.mesh.copper_loss[i] = metric.copper_loss;
            self.base.mesh.dielectric_loss[i] = metric.dielectric_loss;
        }
        self.base.frequencies.clear();
        self.base.frequencies.push(frequency);
        self.base.forward_index = index;
        self.base.material_conductivities = serde_json::json!(
            schedule
                .material_ids
                .iter()
                .zip(conductivities)
                .collect::<std::collections::BTreeMap<_, _>>()
        );
        Ok(())
    }
    /// Peak host numerical storage bound including endpoint readback and one
    /// trajectory history in both port-major and step-major representation.
    pub fn estimated_host_bytes(&self, plan: &ScenePlan) -> Result<usize> {
        let e = self.base.mesh.layout.count(true);
        let h = self.base.mesh.layout.count(false);
        let extra = plan
            .steps
            .checked_mul(self.ports.len())
            .and_then(|v| v.checked_mul(64))
            .and_then(|v| {
                v.checked_add(plan.frequencies.len() * self.ports.len() * self.ports.len() * 128)
            })
            .ok_or("Scene multiport host storage overflow")?;
        (e + h)
            .checked_mul(160)
            .and_then(|v| v.checked_add(extra))
            .ok_or_else(|| "Scene multiport host storage overflow".into())
    }
}

/// Only spectra survive a completed column. Histories can then be overwritten
/// on the device without losing the network lane's future reweighting inputs.
pub struct ColumnCollector {
    columns: Vec<SpectralColumn>,
    written: Vec<Vec<bool>>,
}
impl ColumnCollector {
    pub fn new(plan: &ScenePlan) -> Self {
        let nf = plan.frequencies.len();
        Self {
            columns: plan
                .excitation_columns
                .iter()
                .map(|&driven_port| SpectralColumn {
                    driven_port,
                    voltage: vec![vec![Complex64::default(); plan.port_count()]; nf],
                    source_current: vec![Complex64::default(); nf],
                })
                .collect(),
            written: vec![vec![false; nf]; plan.excitation_columns.len()],
        }
    }
    pub fn collect(
        &mut self,
        plan: &ScenePlan,
        material: usize,
        column: usize,
        history: &[Vec<[f64; 3]>],
    ) -> Result<()> {
        if material >= plan.material_forward_count()
            || column >= self.columns.len()
            || history.len() != plan.steps
            || history
                .iter()
                .any(|r| r.len() != plan.port_count() || r.iter().flatten().any(|v| !v.is_finite()))
        {
            return Err("Incomplete or nonfinite scene multiport trajectory".into());
        }
        let driven = self.columns[column].driven_port;
        let frequencies = if plan.sampled_loss {
            &plan.frequencies[material..material + 1]
        } else {
            &plan.frequencies
        };
        let (voltage, source) = spectra_n(
            history,
            driven,
            frequencies,
            plan.dt,
            plan.ports[driven].reference_ohm,
        );
        for i in 0..frequencies.len() {
            let target = if plan.sampled_loss { material } else { i };
            if self.written[column][target] {
                return Err("Duplicate scene multiport spectrum".into());
            }
            self.columns[column].voltage[target].clone_from(&voltage[i]);
            self.columns[column].source_current[target] = source[i];
            self.written[column][target] = true;
        }
        Ok(())
    }
    pub fn finish(self, plan: &ScenePlan) -> Result<MultiportResponse> {
        if self.written.iter().flatten().any(|v| !v) {
            return Err("Missing scene multiport excitation columns".into());
        }
        extract_spectra(&self.columns, &plan.reference_ohms(), &plan.frequencies)
    }
}
