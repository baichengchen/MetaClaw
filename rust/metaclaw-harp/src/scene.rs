//! General PEC scene preparation, separate from the frozen finite-copper model.
//!
//! Loss tangent defaults to one causal Djordjevic-Sarkar broadband forward;
//! explicit per_frequency retains the legacy conductivity-defined forwards.
//! Explicit Debye/Djordjevic-Sarkar laws share the causal Direct path.
//! The original rank-one terminal and Direct arithmetic are reused unchanged.
pub mod comparison;
pub(crate) mod eigenmode;
mod duration;
pub(crate) mod edge_overrides;
pub mod float64;
pub mod incremental;
mod geometry;
mod incidence;
pub mod lumped;
pub mod metamaterial_family;
pub mod modes;
pub mod multiport;
pub mod multiport_execution;
pub mod multi_device;
mod parse;
mod port_record;
pub mod spectral;
pub mod symmetry;
pub mod symmetry_power;
mod plane_wave;
pub mod reuse;
pub mod width_family;
pub use incidence::{CatalogueSupport, YeeEdge, YeeNode};

use crate::{
    YeeCoefficients,
    automatic_duration::{Monitor, MonitorParams, Policy as DurationPolicy},
    compiled::GaussianSource,
    direct::{Config, Observer, Port},
    physical::{CpmlSettings, Material, PhysicalMesh, PhysicalObserver, Solid, cpml_profiles},
    prepare::{conduction_coefficients, gaussian_source},
};
use serde_json::{Value, json};
use std::sync::{Arc, OnceLock};

/// Opt-in stage telemetry with no clock calls when profiling is disabled.
pub(crate) struct SetupProfile {
    scope: &'static str,
    checkpoint: Option<std::time::Instant>,
}
impl SetupProfile {
    pub(crate) fn new(scope: &'static str) -> Self {
        Self {
            scope,
            checkpoint: std::env::var_os("METACLAW_HARP_SETUP_PROFILE")
                .map(|_| std::time::Instant::now()),
        }
    }
    pub(crate) fn stage(&mut self, stage: &'static str) {
        if let Some(started) = self.checkpoint.as_mut() {
            let now = std::time::Instant::now();
            eprintln!(
                "{}",
                json!({"event":"harp_setup_stage", "scope":self.scope, "stage":stage, "seconds":now.duration_since(*started).as_secs_f64()})
            );
            *started = now;
        }
    }
}

pub type Result<T> = core::result::Result<T, String>;
fn mapped(e: impl core::fmt::Debug) -> String {
    format!("scene preparation: {e:?}")
}

#[derive(Clone)]
struct Metal {
    id: String,
    bounds: [f64; 6],
    fixed: bool,
}
#[derive(Clone)]
struct Loss {
    tangent: Option<f64>,
    sigma: f64,
}
#[derive(Clone)]
struct FieldRequest {
    points: Vec<[f64; 3]>,
    components: Vec<usize>,
    frequencies: Vec<f64>,
}

/// One scene terminal; all terminals remain loaded during every excitation.
struct ScenePort {
    id: String,
    reference_ohm: f64,
    geometry: Option<ScenePortSupport>,
}
struct ScenePortSupport {
    source: Vec<geometry::Edge>,
    weights: Vec<f64>,
}

/// Immutable, admitted physical input and exact execution plan. No propagated
/// answer or installed-profile substitution is accepted by this compiler.
pub struct ScenePlan {
    pub scene: Value,
    pub candidate: Value,
    pub settings: Value,
    symmetry: Option<symmetry::Symmetry>,
    axes: [Vec<f64>; 3],
    materials: Vec<Material>,
    losses: Vec<Loss>,
    dispersive_materials: Vec<Option<crate::dispersive::DebyeMaterial>>,
    dielectrics: Vec<Solid>,
    height_fields: Vec<crate::physical::HeightField>,
    metals: Vec<Metal>,
    /// Fixed finite-conductivity solids (resolved volume conductivity).
    finite: Vec<Solid>,
    /// Opt-in thin-conductor edge correction radius (singular_hodge_v1).
    thin_edges: Option<f64>,
    thin_edge_exclude: Vec<[f64; 6]>,
    thin_edge_cylinders: Vec<crate::edge_hodge::Cylinder>,
    /// Opt-in physical power outputs with closed radiation monitors.
    power: bool,
    /// Opt-in split of the dielectric power output by material.
    loss_by_material: bool,
    /// Opt-in surface-admittance copper settings (`finite_conductor`).
    copper_options: Option<Value>,
    /// openEMS-compatible distributed_edges port representation.
    distributed: bool,
    /// Explicit offline admission of unaligned dielectric boxes.
    allow_unaligned: bool,
    geometry: geometry::Incidence,
    lumped_elements: Vec<lumped::ElementGeometry>,
    ports: Vec<ScenePort>,
    excitation_columns: Vec<usize>,
    excitation_sources: Vec<GaussianSource>,
    /// Explicit plane-wave excitation; absence preserves the driven-port path.
    plane_wave: Option<crate::plane_wave::Spec>,
    edge_overrides: Option<edge_overrides::Overrides>,
    frequencies: Vec<f64>,
    sampled_loss: bool,
    dt: f64,
    steps: usize,
    source: GaussianSource,
    /// Scene transport for Python Evaluator's explicit duration-policy argument.
    automatic_duration: Option<DurationPolicy>,
    layers: [[usize; 2]; 3],
    cpml: CpmlSettings,
    /// Python-compatible effective CPML record, including the HARP-027
    /// exterior admission verdict (report mode).
    cpml_effective: Value,
    field: Option<FieldRequest>,
    field_support: OnceLock<Arc<PhysicalObserver>>,
    spectral: Option<spectral::Request>,
    spectral_support: OnceLock<spectral::Support>,
    /// The source clock is immutable across material-loss forwards.
    pulse_support: OnceLock<Vec<f64>>,
    resource: Value,
}

impl ScenePlan {
    pub fn from_request(
        scene: &Value,
        candidate: Option<&Value>,
        settings: &Value,
    ) -> Result<Self> {
        parse::plan(scene, candidate, settings, false)
    }
    /// Explicit native binary height-map boundary. Scene JSON stays within its
    /// original transport limit; no path, URL or implicit file access is admitted.
    /// Budget covers raw uint8 payload plus decoded immutable f64 heights.
    pub fn from_request_with_height_payloads(
        scene: &Value,
        candidate: Option<&Value>,
        settings: &Value,
        payloads: &[crate::physical::height_field::IndexedHeightPayload<'_>],
        maximum_payload_bytes: usize,
        allow_unaligned_dielectrics: bool,
    ) -> Result<Self> {
        parse::plan_with_payloads(
            scene,
            candidate,
            settings,
            allow_unaligned_dielectrics,
            payloads,
            maximum_payload_bytes,
        )
    }

    /// Explicit offline preparation that admits unaligned dielectric boxes
    /// (Python `allow_unaligned_materials=True`); conductors stay aligned.
    pub fn from_request_unaligned(
        scene: &Value,
        candidate: Option<&Value>,
        settings: &Value,
    ) -> Result<Self> {
        parse::plan(scene, candidate, settings, true)
    }
    /// Local exact pixel bounds for interpolation admission. Propagation never expands pixels to boxes.
    fn observer_dielectrics(&self, points: &[[f64; 3]]) -> Result<Vec<Solid>> {
        let mut out = self.dielectrics.clone();
        let guard: [f64; 3] = core::array::from_fn(|a| {
            3. * self.axes[a]
                .windows(2)
                .map(|w| w[1] - w[0])
                .fold(0., f64::max)
        });
        for field in &self.height_fields {
            let mut pixels = std::collections::BTreeMap::new();
            for p in points {
                let bounds = core::array::from_fn(|i| {
                    p[i / 2]
                        + if i % 2 == 0 {
                            -guard[i / 2]
                        } else {
                            guard[i / 2]
                        }
                });
                field.for_each_box(&bounds, |index, b| {
                    pixels.insert(index, b);
                });
                if pixels.len() > 65536 {
                    return Err("height-field observer support exceeds65536 local pixels".into());
                }
            }
            out.extend(pixels.into_iter().map(|(index, bounds)| Solid {
                id: format!("{}:pixel:{index}", field.id),
                material: field.material,
                bounds,
            }));
        }
        Ok(out)
    }
    pub fn resource(&self) -> &Value {
        &self.resource
    }
    /// Effective CPML record with the exterior admission verdict.
    pub fn cpml_effective(&self) -> &Value {
        &self.cpml_effective
    }
    /// Exact CPU incidence for catalogue construction; no material assembly or
    /// propagation. Construct once and reuse candidate_mask for every edit.
    pub fn catalogue_support(&self) -> Result<CatalogueSupport> {
        if self.requires_multiport() {
            return Err("Multiport scenes do not yet support the single-port edit catalogue".into());
        }
        CatalogueSupport::new(self)
    }
    pub fn frequencies(&self) -> &[f64] {
        &self.frequencies
    }
    /// Physical reflection and full-structure port convention, when declared.
    pub fn symmetry(&self) -> Option<&symmetry::Symmetry> {
        self.symmetry.as_ref()
    }
    pub fn port_resistance_ohm(&self) -> f64 {
        self.symmetry.as_ref().map_or(50., |s| s.port_resistance_ohm())
    }
    pub fn impedance_scale(&self) -> f64 {
        self.symmetry.as_ref().map_or(1., |s| s.impedance_scale())
    }
    pub fn boundary_walls(&self) -> crate::boundary::BoundaryWalls {
        let mut walls = crate::boundary::BoundaryWalls::default();
        for (face, &name) in crate::cpml_admission::BOUNDARY_FACES.iter().enumerate() {
            walls.pmc[face] = self.scene["boundary"]["faces"][name] == "pmc";
        }
        walls
    }
    pub fn forward_count(&self) -> usize {
        if self.plane_wave.is_some() { 1 } else { self.material_forward_count() * self.excitation_columns.len() }
    }
    /// Independent material preparations; each is reused across selected ports.
    pub fn material_forward_count(&self) -> usize {
        if self.sampled_loss {
            self.frequencies.len()
        } else {
            1
        }
    }
    pub fn port_count(&self) -> usize {
        self.ports.len()
    }
    pub fn port_ids(&self) -> Vec<&str> {
        self.ports.iter().map(|p| p.id.as_str()).collect()
    }
    pub fn reference_ohms(&self) -> Vec<f64> {
        self.ports.iter().map(|p| p.reference_ohm).collect()
    }
    /// Native port indices, in the requested excitation order.
    pub fn excitation_columns(&self) -> &[usize] {
        &self.excitation_columns
    }
    /// The source assigned to each selected excitation column.
    pub fn excitation_sources(&self) -> &[GaussianSource] {
        &self.excitation_sources
    }
    pub fn requires_multiport(&self) -> bool {
        self.plane_wave.is_none() && (self.ports.len() != 1 || self.ports[0].reference_ohm != 50.)
    }
    fn port_geometry(&self, index: usize) -> (&[geometry::Edge], &[f64]) {
        if index == 0 {
            (&self.geometry.source, &self.geometry.weights)
        } else {
            let support = self.ports[index].geometry.as_ref().expect("admitted port geometry");
            (&support.source, &support.weights)
        }
    }
    pub fn steps_per_forward(&self) -> usize {
        self.steps
    }
    pub fn dt(&self) -> f64 {
        self.dt
    }
    pub fn is_frequency_specific_loss(&self) -> bool {
        self.sampled_loss
    }
    /// Actual common pulse and Thevenin source used in every forward.
    pub fn source(&self) -> GaussianSource {
        self.source
    }
    /// Opt-in policy; absence preserves the ordinary fixed-horizon route.
    /// Python's scene contract has no such setting: this object carries the
    /// `AutomaticDurationPolicy` argument to `Evaluator.evaluate_auto_duration`.
    pub fn automatic_duration(&self) -> Option<&DurationPolicy> {
        self.automatic_duration.as_ref()
    }
    /// One fresh monitor bound to this forward's actual frequency roster and
    /// source clock. Frequency-specific material forwards stop independently,
    /// as separate Python Evaluators do; no policy can extend the allocation.
    pub fn duration_monitor(&self, prepared: &PreparedScene) -> Result<Option<Monitor>> {
        self.duration_monitor_from_params(&MonitorParams {
            dt_s: prepared.dt,
            max_steps: prepared.pulse.len(),
            frequencies_hz: &prepared.frequencies,
            source_width_hz: prepared.source.width_hz,
            source_frequency_hz: prepared.source.frequency_hz,
            source_amplitude: prepared.source.amplitude,
        })
    }
    /// Bind the same monitor to compact device preparation without allocating
    /// the full CPU coefficient arrays.
    pub fn duration_monitor_device(
        &self,
        prepared: &SceneDeviceForward,
    ) -> Result<Option<Monitor>> {
        self.duration_monitor_from_params(&MonitorParams {
            dt_s: prepared.dt,
            max_steps: prepared.pulse.len(),
            frequencies_hz: &prepared.frequencies,
            source_width_hz: prepared.source.width_hz,
            source_frequency_hz: prepared.source.frequency_hz,
            source_amplitude: prepared.source.amplitude,
        })
    }
    fn duration_monitor_from_params(&self, params: &MonitorParams<'_>) -> Result<Option<Monitor>> {
        self.automatic_duration
            .as_ref()
            .map(|policy| Monitor::new(policy.clone(), params).map_err(|e| e.message))
            .transpose()
    }
    fn pulse_samples(&self) -> Result<Vec<f64>> {
        if self.pulse_support.get().is_none() {
            let pulse = gaussian_source(
                self.steps,
                self.dt,
                self.source.amplitude,
                self.source.frequency_hz,
                self.source.width_hz,
                self.source.phase,
            )
            .map_err(mapped)?;
            let _ = self.pulse_support.set(pulse);
        }
        Ok(self
            .pulse_support
            .get()
            .expect("initialized source clock")
            .clone())
    }
    /// Original observer contract, including point IDs, component/frequency
    /// ordering, source floors and available power. Never a preset replacement.
    pub fn field_request(&self) -> Option<&Value> {
        self.settings.get("field_observer")
    }
    pub fn effective_settings(&self) -> Value {
        let mut value = self.settings.clone();
        for (key, default) in [
            ("seconds", json!(600.)),
            ("host_memory_bytes", json!(32u64 * 1024 * 1024 * 1024)),
            ("device_memory_bytes", json!(16u64 * 1024 * 1024 * 1024)),
            ("storage_bytes", json!(64u64 * 1024 * 1024 * 1024)),
            ("time_steps", json!(500000)),
            ("duration_ns", json!(20.)),
            ("dt_scale", json!(1.)),
            ("use_graph", json!(true)),
            ("harp_mode", json!("direct")),
        ] {
            value
                .as_object_mut()
                .expect("admitted settings")
                .entry(key)
                .or_insert(default);
        }
        value["source_amplitude"] = json!(self.source.amplitude
            / self.symmetry.as_ref().map_or(1., |s| s.source_voltage_full_to_half()));
        value["source_phase_rad"] = json!(self.source.phase);
        value["source_frequency_hz"] = json!(self.source.frequency_hz);
        value["source_width_hz"] = json!(self.source.width_hz);
        value["pml_profile"] = json!({"grading_order":self.cpml.grading_order,"kappa_max":self.cpml.kappa,"alpha_max":0.,"reflection":self.cpml.reflection});
        if let Some(policy) = self.automatic_duration() {
            value["automatic_duration"] = policy.to_json();
        }
        value
    }

    /// Compact preparation for resident GPU assembly. Surface copper retains
    /// the CPU route, as in Python. No empty or
    /// partially initialized `PhysicalMesh` is exposed to existing consumers.
    pub fn prepare_device_forward(&self, index: usize) -> Result<Option<SceneDeviceForward>> {
        if self.plane_wave.is_some() {
            return Err("Plane-wave scenes require the explicit TFSF receiver runner".into());
        }
        if self.requires_multiport() {
            return Err("Multiport scenes require the multiport executor".into());
        }
        self.prepare_device_forward_material(index)
    }
    fn prepare_device_forward_material(&self, index: usize) -> Result<Option<SceneDeviceForward>> {
        let mut profile = SetupProfile::new("device_forward");
        if index >= self.material_forward_count() {
            return Err("forward index outside exact roster".into());
        }
        if !self.height_fields.is_empty() {
            return Err("compact height-field GPU assembly is not implemented; use explicit CPU Direct preparation".into());
        }
        if self.scene.get("conductor_edges").is_some() || self.edge_overrides.is_some() || self.copper_options.is_some() || self.dispersive_materials.iter().any(Option::is_some) {
            return Ok(None);
        }
        let frequencies = if self.sampled_loss {
            vec![self.frequencies[index]]
        } else {
            self.frequencies.clone()
        };
        let mut materials = self.materials.clone();
        for (material, loss) in materials.iter_mut().zip(&self.losses) {
            material.sigma_s_m = match loss.tangent {
                Some(t) => {
                    core::f64::consts::TAU
                        * frequencies[0]
                        * crate::physical::EPS0
                        * material.epsilon_r[0]
                        * t
                }
                None => loss.sigma,
            };
        }
        profile.stage("materials");
        let physical = crate::physical::PhysicalAssemblyPlan::new(
            self.axes.clone(),
            &materials,
            &self.dielectrics,
            &self.finite,
            self.allow_unaligned,
        )
        .map_err(mapped)?;
        profile.stage("compact_physical_plan");
        let mut pec_indices = self
            .geometry
            .selected_edges
            .iter()
            .map(|&edge| geometry::index(&physical.layout, edge))
            .collect::<Result<Vec<_>>>()?;
        let walls = self.boundary_walls();
        let magnetic_wall_indices = if walls.any() {
            pec_indices.extend((0..physical.layout.count(true)).filter(|&i| walls.excludes_e(&physical.layout, i)));
            (0..physical.layout.count(false)).filter(|&i| walls.excludes_h(&physical.layout, i)).collect()
        } else { Vec::new() };
        pec_indices.sort_unstable();
        pec_indices.dedup();
        let mut indices = Vec::with_capacity(self.geometry.source.len());
        let mut g = Vec::with_capacity(self.geometry.source.len());
        let mut g_geometry = Vec::with_capacity(self.geometry.source.len());
        for (edge, &weight) in self.geometry.source.iter().zip(&self.geometry.weights) {
            let i = geometry::index(&physical.layout, *edge)?;
            if pec_indices.binary_search(&i).is_ok() {
                return Err("driven port overlaps PEC".into());
            }
            let mass = physical
                .electric_at(i)
                .ok_or("port outside compact assembly plan")?
                .mass;
            let value = weight / mass.sqrt();
            indices.push(i);
            g.push(value as f32);
            g_geometry.push(value);
        }
        profile.stage("pec_and_port");
        let correction = self
            .thin_edges
            .map(|radius| {
                crate::edge_hodge::correction_from_plan(&physical, &pec_indices, radius, &indices)
                    .map_err(|e| e.to_string())
            })
            .transpose()?;
        profile.stage("thin_correction");
        let distributed = if self.distributed {
            use crate::port_models::distributed::{
                DistributedElectricSample, DistributedPort, DistributedPortSpec,
            };
            Some(
                DistributedPort::compile_sampled(
                    &DistributedPortSpec::from_port(&self.scene["ports"][0])
                        .map_err(|e| e.to_string())?,
                    physical.axes.each_ref().map(Vec::as_slice),
                    physical.layout,
                    &indices,
                    self.dt,
                    &[],
                    f64::from(f32::EPSILON),
                    |i| {
                        let value = physical.electric_at(i).expect("admitted source support");
                        let denominator = 1. + self.dt * value.loss / 2.;
                        DistributedElectricSample {
                            mass: value.mass,
                            copper_loss: value.copper_loss,
                            pec: pec_indices.binary_search(&i).is_ok(),
                            ca: f64::from(((1. - self.dt * value.loss / 2.) / denominator) as f32),
                            cb: f64::from((self.dt / denominator) as f32),
                        }
                    },
                    |h| {
                        let mut sh = physical
                            .magnetic_at(h)
                            .expect("admitted current loop support")
                            .0;
                        if let Some(correction) = &correction
                            && let Ok(slot) = correction.magnetic_index.binary_search(&h)
                        {
                            sh *= correction.magnetic_gamma[slot].sqrt();
                        }
                        sh
                    },
                )
                .map_err(|e| e.to_string())?,
            )
        } else {
            None
        };
        profile.stage("distributed_port");
        let profiles_f64 = crate::physical::cpml_profiles_for_axes(
            &physical.axes,
            physical.layout,
            self.dt,
            self.layers,
            self.cpml,
        )
        .map_err(mapped)?;
        profile.stage("cpml");
        let sampler = crate::physical::MetricSampler::Compact {
            plan: &physical,
            pec_indices: &pec_indices,
            correction: correction.as_ref(),
        };
        let lumped_elements = lumped::compile(&self.lumped_elements, &sampler, self.dt, &[], true)?;
        let radiation = if self.power {
            let case = json!({"scene":self.scene, "settings":self.settings});
            if let Some(symmetry) = &self.symmetry {
                Some(symmetry_power::prepare(&sampler, &case, symmetry, self.layers,
                    crate::near_to_far::MonitorTail::default(), frequencies.len())
                    .map_err(|e| e.to_string())?)
            } else {
            Some(
                crate::near_to_far::RadiationMonitors::from_case_sampled(
                    &sampler,
                    &case,
                    crate::near_to_far::MonitorTail {
                        skin: &[],
                        mode: &[],
                        zero: &[],
                    },
                    frequencies.len(),
                )
                .map_err(|e| e.to_string())?,
            )
            }
        } else {
            None
        };
        let (mut copper_loss_samples, mut dielectric_loss_samples) = (Vec::new(), Vec::new());
        if let Some(monitors) = &radiation {
            copper_loss_samples.reserve(monitors.loss_indices.len());
            dielectric_loss_samples.reserve(monitors.loss_indices.len());
            for &i in &monitors.loss_indices {
                let value = sampler
                    .electric(i)
                    .ok_or("power loss sample outside compact plan")?;
                copper_loss_samples.push(value.copper_loss);
                dielectric_loss_samples.push(value.dielectric_loss);
            }
        }
        let dielectric_material_rates = match &radiation {
            Some(monitors) => self.material_loss_rates(&physical, &monitors.loss_indices,
                &dielectric_loss_samples)?,
            None => None,
        };
        profile.stage("radiation_monitors");
        let field = self.field.as_ref();
        if let Some(f) = field
            && self.field_support.get().is_none()
        {
            let metals: Vec<_> = self
                .metals
                .iter()
                .map(|m| Solid {
                    id: m.id.clone(),
                    material: 0,
                    bounds: m.bounds,
                })
                .chain(self.finite.iter().cloned())
                .collect();
            let observer = PhysicalObserver::compile_sampled(
                &sampler,
                &f.points,
                &f.components,
                &materials,
                &self.dielectrics,
                &metals,
                &[self.geometry.aperture],
                &indices,
                self.layers,
                &profiles_f64,
            )
            .map_err(mapped)?;
            let _ = self.field_support.set(Arc::new(observer));
        }
        let observed =
            field.is_some_and(|f| !self.sampled_loss || f.frequencies.contains(&frequencies[0]));
        let observer = if observed {
            self.field_support.get().cloned()
        } else {
            None
        };
        let observer_frequencies = if observed {
            if self.sampled_loss { frequencies.clone() }
            else { field.expect("observed request").frequencies.clone() }
        } else {
            Vec::new()
        };
        let observer = self.attach_spectral_observer(&sampler, &materials, &indices,
            &profiles_f64, observer, &frequencies)?;
        let observer_frequencies = if self.spectral.is_some() {
            frequencies.clone()
        } else { observer_frequencies };
        profile.stage("field_observer");
        let pulse = self.pulse_samples()?;
        let forward = SceneDeviceForward {
            magnetic_wall_indices,
            resistance: self.port_resistance_ohm(),
            widths: physical.widths.iter().map(|&v| v as f32).collect(),
            profiles: profiles_f64.iter().map(|&v| v as f32).collect(),
            physical,
            pec_indices,
            indices,
            g,
            g_geometry,
            source: self.source,
            pulse,
            frequencies,
            dt: self.dt,
            forward_index: index,
            material_conductivities: json!(
                materials
                    .iter()
                    .map(|m| (&m.id, m.sigma_s_m))
                    .collect::<std::collections::BTreeMap<_, _>>()
            ),
            thin_edges: self.thin_edges,
            correction,
            distributed,
            lumped_elements,
            observer,
            observer_frequencies,
            radiation,
            copper_loss_samples,
            dielectric_loss_samples,
            dielectric_material_rates,
        };
        profile.stage("cpml_pulse_and_metadata");
        Ok(Some(forward))
    }
    /// Each call prepares fresh state-independent coefficients. Reuse of the
    /// immutable geometry is valid; reuse of a previously propagated answer is
    /// never part of this API. All preparation cost belongs to the caller.
    pub fn prepare_forward(&self, index: usize) -> Result<PreparedScene> {
        let (prepared, _) = self.prepare_forward_material(index, false, &[])?;
        Ok(prepared)
    }

    // The board executor verifies the shared operator once, at its actual clock.
    pub(crate) fn prepare_forward_for_two_port(
        &self, index: usize, port_edges: &[usize],
    ) -> Result<(PreparedScene, Option<crate::edge_hodge::CorrectionAudit>)> {
        self.prepare_forward_material(index, true, port_edges)
    }

    pub(crate) fn board_source_indices(&self) -> Result<Vec<usize>> {
        let layout = crate::Layout::new(self.axes.each_ref().map(|axis| axis.len() - 1))
            .map_err(mapped)?;
        self.geometry.source.iter().map(|&edge| geometry::index(&layout, edge)).collect()
    }

    fn prepare_forward_material(
        &self, index: usize, defer_certificate: bool, port_edges: &[usize],
    ) -> Result<(PreparedScene, Option<crate::edge_hodge::CorrectionAudit>)> {
        if self.plane_wave.is_some() {
            return Err("Plane-wave scenes require the explicit TFSF receiver runner".into());
        }
        if self.requires_multiport() {
            return Err("Multiport scenes require the multiport executor".into());
        }
        let mut profile = SetupProfile::new("scene");
        if index >= self.material_forward_count() {
            return Err("forward index outside exact roster".into());
        }
        let frequencies = if self.sampled_loss {
            vec![self.frequencies[index]]
        } else {
            self.frequencies.clone()
        };
        let mut materials = self.materials.clone();
        for (m, loss) in materials.iter_mut().zip(&self.losses) {
            m.sigma_s_m = match loss.tangent {
                Some(t) => {
                    core::f64::consts::TAU
                        * frequencies[0]
                        * crate::physical::EPS0
                        * m.epsilon_r[0]
                        * t
                }
                None => loss.sigma,
            };
        }
        profile.stage("materials");
        let mut mesh = PhysicalMesh::compile_with_height_fields(
            self.axes.clone(),
            &materials,
            &self.dielectrics,
            &self.finite,
            &self.height_fields,
            self.allow_unaligned,
        )
        .map_err(mapped)?;
        profile.stage("physical_mesh");
        self.boundary_walls().apply(&mut mesh).map_err(mapped)?;
        if self.dt >= mesh.cfl_limit() {
            return Err("requested clock exceeds material CFL".into());
        }
        for edge in &self.geometry.selected_edges {
            let i = geometry::index(&mesh.layout, *edge)?;
            mesh.pec[i] = 1;
        }
        if let Some(overrides) = &self.edge_overrides {
            overrides.apply(&mut mesh, &self.geometry.source, self.dt,
                defer_certificate || self.scene.get("conductor_edges").is_some())?;
        }
        let mut indices = Vec::with_capacity(self.geometry.source.len());
        let mut g = Vec::with_capacity(self.geometry.source.len());
        let mut g_geometry = Vec::with_capacity(self.geometry.source.len());
        for (edge, &weight) in self.geometry.source.iter().zip(&self.geometry.weights) {
            let i = geometry::index(&mesh.layout, *edge)?;
            if mesh.pec[i] != 0 {
                return Err("driven port overlaps PEC".into());
            }
            indices.push(i);
            let value = weight / mesh.mass[i].sqrt();
            g.push(value as f32);
            g_geometry.push(value);
        }
        profile.stage("pec_and_port");
        // Python applies the edge correction after PEC and port assembly; port
        // edges are excluded and loss is unchanged, so g and ca/cb are too.
        // Scale the complete dielectric Hodge equally: prepare its normalized
        // pole/instantaneous ratio before applying the thin-edge mass factor.
        let prepared_dispersion = if self.dispersive_materials.iter().any(Option::is_some) {
            Some(crate::dispersive_scene::PreparedDispersion::from_materials(
                &mesh, &self.dispersive_materials, &self.dielectrics, self.dt, self.layers)?)
        } else { None };
        let mut board_edge_audit = None;
        if let Some(radius) = self.thin_edges {
            if self.scene.get("conductor_edges").is_some() {
                let exclude = if port_edges.is_empty() { &indices } else { port_edges };
                let applied = self.apply_board_edges(mesh, radius, exclude, defer_certificate)?;
                mesh = applied.mesh;
                board_edge_audit = Some(applied.correction.audit);
            } else {
                mesh = crate::edge_hodge::apply_owned(mesh, radius, &indices, Some(self.dt))
                    .map_err(|e| e.to_string())?
                    .mesh;
            }
        }
        profile.stage("thin_edges");
        // Surface-admittance copper rewrites mass, metrics, loss and PEC after
        // the volume compile and edge correction, as Python's Evaluator does;
        // the port weights follow the installed masses.
        let copper = match &self.copper_options {
            Some(options) => {
                let surface = crate::surface_copper::install_surface_from_json(
                    &mut mesh,
                    &self.scene,
                    options,
                    &indices,
                )
                .map_err(|e| e.to_string())?;
                g_geometry = surface.rescale_port_g(&mesh, &indices, &g_geometry);
                g = g_geometry.iter().map(|&v| v as f32).collect();
                Some(surface)
            }
            None => None,
        };
        profile.stage("surface_copper");
        let (mut ca, mut cb) = conduction_coefficients(self.dt, &mesh.loss).map_err(mapped)?;
        let dispersive = if let Some(prepared) = prepared_dispersion {
            prepared.install_f32(&mut ca, &mut cb, self.dt, &mesh.loss);
            if prepared.indices.is_empty() { None } else { Some(prepared) }
        } else { None };
        let copper = match copper {
            Some(surface) => {
                let coefficients = surface
                    .coefficients(self.dt, &mesh.loss)
                    .map_err(|e| e.to_string())?;
                coefficients.install_f32(&surface.indices, &mut ca, &mut cb);
                Some(PreparedCopper {
                    surface,
                    coefficients,
                })
            }
            None => None,
        };
        profile.stage("time_coefficients");
        // Distributed port: local resistors from the installed FP32 ca/cb after
        // any copper-surface override, as Python's Evaluator compiles it.
        let distributed = if self.distributed {
            let port = &self.scene["ports"][0];
            Some(
                crate::port_models::distributed::DistributedPort::compile::<f32>(
                    &crate::port_models::distributed::DistributedPortSpec::from_port(port)
                        .map_err(|e| e.to_string())?,
                    &crate::port_models::PortMesh::from_physical(&mesh, &indices),
                    &cb,
                    &ca,
                    self.dt,
                    copper.as_ref().map_or(&[], |c| &c.surface.indices),
                )
                .map_err(|e| e.to_string())?,
            )
        } else {
            None
        };
        profile.stage("distributed_port");
        // Closed power monitors on the final (edge-corrected) metrics, as in
        // Python's _prepare_surface; no copper surface or modal port tail.
        let radiation = if self.power {
            let case = json!({"scene": self.scene, "settings": self.settings});
            if let Some(symmetry) = &self.symmetry {
                Some(symmetry_power::prepare(&crate::physical::MetricSampler::Full(&mesh),
                    &case, symmetry, self.layers, crate::near_to_far::MonitorTail {
                        skin: copper.as_ref().map_or(&[], |c| &c.surface.indices),
                        mode: &[], zero: &[],
                    }, frequencies.len()).map_err(|e| e.to_string())?)
            } else {
            Some(
                crate::near_to_far::RadiationMonitors::from_case(
                    &mesh,
                    &case,
                    crate::near_to_far::MonitorTail {
                        skin: copper.as_ref().map_or(&[], |c| &c.surface.indices),
                        mode: &[],
                        zero: &[],
                    },
                    frequencies.len(),
                )
                .map_err(|e| e.to_string())?,
            )
            }
        } else {
            None
        };
        let dielectric_material_rates = match &radiation {
            Some(monitors) if self.loss_by_material => {
                let compact = crate::physical::PhysicalAssemblyPlan::new(self.axes.clone(),
                    &materials, &self.dielectrics, &self.finite, self.allow_unaligned)
                    .map_err(mapped)?;
                let totals: Vec<f64> = monitors.loss_indices.iter()
                    .map(|&i| mesh.dielectric_loss[i]).collect();
                self.material_loss_rates(&compact, &monitors.loss_indices, &totals)?
            }
            _ => None,
        };
        profile.stage("radiation_monitors");
        let profiles_f64 = cpml_profiles(&mesh, self.dt, self.layers, self.cpml).map_err(mapped)?;
        let lumped_elements = lumped::compile(
            &self.lumped_elements, &crate::physical::MetricSampler::Full(&mesh), self.dt,
            copper.as_ref().map_or(&[], |c| c.surface.indices.as_slice()),
            true,
        )?;
        profile.stage("cpml");
        // Admit support before the first forward, including when that first
        // frequency is unobserved. Geometry/epsilon/mu/source incidence remain
        // immutable across this plan; only material conductivity changes. The
        // interpolation coefficients therefore remain exactly the same.
        let field = self.field.as_ref();
        if let Some(f) = field
            && self.field_support.get().is_none()
        {
            // Every possible design conductor is excluded, as in the original
            // observation contract; changing a candidate cannot move a stencil.
            let metals: Vec<_> = self
                .metals
                .iter()
                .map(|m| Solid {
                    id: m.id.clone(),
                    material: 0,
                    bounds: m.bounds,
                })
                .chain(self.finite.iter().cloned())
                .collect();
            let observer_dielectrics = self.observer_dielectrics(&f.points)?;
            let observer = PhysicalObserver::compile(
                &mesh,
                &f.points,
                &f.components,
                &materials,
                &observer_dielectrics,
                &metals,
                &[self.geometry.aperture],
                &indices,
                self.layers,
                &profiles_f64,
            )
            .map_err(mapped)?;
            let _ = self.field_support.set(Arc::new(observer));
        }
        let observed =
            field.is_some_and(|f| !self.sampled_loss || f.frequencies.contains(&frequencies[0]));
        let observer = if observed {
            self.field_support.get().cloned()
        } else {
            None
        };
        profile.stage("field_observer");
        let pulse = self.pulse_samples()?;
        profile.stage("pulse");
        let observer = self.attach_spectral_observer(&crate::physical::MetricSampler::Full(&mesh),
            &materials, &indices, &profiles_f64, observer, &frequencies)?;
        let cast = |a: &[f64]| a.iter().map(|&v| v as f32).collect::<Vec<_>>();
        let prepared = PreparedScene {
            resistance: self.port_resistance_ohm(),
            widths: cast(&mesh.widths),
            sh: cast(&mesh.sh),
            ie: cast(&mesh.ie),
            ca,
            cb,
            profiles: cast(&profiles_f64),
            mesh,
            indices,
            g,
            g_geometry,
            source: self.source,
            observer,
            observer_frequencies: if self.spectral.is_some() {
                frequencies.clone()
            } else if observed {
                if self.sampled_loss { frequencies.clone() }
                else { field.expect("observed request").frequencies.clone() }
            } else {
                Vec::new()
            },
            pulse,
            frequencies,
            dt: self.dt,
            forward_index: index,
            radiation,
            dielectric_material_rates,
            copper,
            distributed,
            dispersive,
            lumped_elements,
            material_conductivities: json!(
                materials
                    .iter()
                    .map(|m| (&m.id, m.sigma_s_m))
                    .collect::<std::collections::BTreeMap<_, _>>()
            ),
        };
        profile.stage("float32_casts_and_metadata");
        Ok((prepared, board_edge_audit))
    }

    /// `settings.dielectric_loss_by_material`: every material that owns a
    /// dielectric box, in material order, with its share of the dielectric
    /// loss rate at each loss probe. `None` unless the split was requested.
    fn material_loss_rates(
        &self,
        plan: &crate::physical::PhysicalAssemblyPlan,
        loss_indices: &[usize],
        dielectric_loss_samples: &[f64],
    ) -> Result<Option<crate::near_to_far::MaterialLossRates>> {
        if !self.loss_by_material {
            return Ok(None);
        }
        let used: Vec<usize> = (0..self.materials.len())
            .filter(|&m| self.dielectrics.iter().any(|d| d.material == m))
            .collect();
        let groups: Vec<Option<usize>> = self
            .dielectrics
            .iter()
            .map(|d| used.iter().position(|&m| m == d.material))
            .chain(self.finite.iter().map(|_| None))
            .collect();
        let sigma = plan
            .dielectric_sigma_by_group(loss_indices, &groups, used.len())
            .map_err(mapped)?;
        crate::near_to_far::MaterialLossRates::from_conductivities(
            used.iter().map(|&m| self.materials[m].id.clone()).collect(),
            sigma,
            dielectric_loss_samples,
        )
        .map(Some)
        .map_err(|e| e.to_string())
    }

    /// True when `settings.dielectric_loss_by_material` was requested.
    pub fn loss_by_material(&self) -> bool {
        self.loss_by_material
    }

    fn apply_board_edges(
        &self,
        mesh: PhysicalMesh,
        radius: f64,
        indices: &[usize],
        defer_certificate: bool,
    ) -> Result<crate::edge_hodge::Applied> {
        let (ov_e, ov_h) = self.edge_overrides.as_ref()
            .map(|overrides| overrides.entities(&mesh.layout)).transpose()?.unwrap_or_default();
        let applied = if self.thin_edge_cylinders.is_empty() {
            crate::edge_hodge::apply_owned_excluding(
                mesh, radius, indices, &self.thin_edge_exclude, &ov_e, &ov_h, None,
            )
        } else {
            crate::edge_hodge::apply_owned_excluding_cylinders(
                mesh, radius, indices, &self.thin_edge_cylinders, &ov_e, &ov_h, None,
            )
        }.map_err(|e| e.to_string())?;
        if !defer_certificate {
            edge_overrides::check_certified_clock(&applied.mesh, self.dt)?;
        }
        Ok(applied)
    }
}

/// Compact metadata and sparse supports for device-resident scene setup.
/// Full metrics and update coefficients are allocated by the device owner.
pub struct SceneDeviceForward {
    /// Sparse tangential H states constrained to zero by exterior PMC planes.
    pub magnetic_wall_indices: Vec<usize>,
    pub resistance: f64,
    pub physical: crate::physical::PhysicalAssemblyPlan,
    pub pec_indices: Vec<usize>,
    pub indices: Vec<usize>,
    pub g: Vec<f32>,
    pub g_geometry: Vec<f64>,
    pub source: GaussianSource,
    pub widths: Vec<f32>,
    pub profiles: Vec<f32>,
    pub pulse: Vec<f64>,
    pub frequencies: Vec<f64>,
    pub dt: f64,
    pub forward_index: usize,
    pub material_conductivities: Value,
    pub thin_edges: Option<f64>,
    pub correction: Option<crate::edge_hodge::EdgeCorrection>,
    pub distributed: Option<crate::port_models::distributed::DistributedPort>,
    pub lumped_elements: Vec<lumped::PreparedElement>,
    pub observer: Option<Arc<PhysicalObserver>>,
    pub observer_frequencies: Vec<f64>,
    pub radiation: Option<crate::near_to_far::RadiationMonitors>,
    /// Only the loss probes, in `radiation.loss_indices` order.
    pub copper_loss_samples: Vec<f64>,
    pub dielectric_loss_samples: Vec<f64>,
    /// Per-material dielectric rates at the loss probes, when requested.
    pub dielectric_material_rates: Option<crate::near_to_far::MaterialLossRates>,
}

/// Surface-admittance copper installed on one prepared forward.
pub struct PreparedCopper {
    pub surface: crate::surface_copper::SurfaceCopper,
    pub coefficients: crate::surface_copper::TrapezoidalCoefficients,
}
impl PreparedCopper {
    /// Copper surface power per frequency from the auxiliary completion, as
    /// Python's collect_observables computes it: 0.5 sum_m sum_k p_k |q|^2.
    pub fn surface_power(
        &self,
        electric_dft: &[crate::observe::Complex64],
        electric_endpoint: &[f64],
        auxiliary_endpoint: &[f64],
        frequencies: &[f64],
        dt: f64,
        steps: usize,
    ) -> Result<Vec<f64>> {
        let c = &self.coefficients;
        let electric_dft: Vec<_> = electric_dft
            .iter()
            .map(|v| crate::surface_copper::C64::new(v.re, v.im))
            .collect();
        let q = crate::surface_copper::auxiliary_spectra(
            &electric_dft,
            electric_endpoint,
            auxiliary_endpoint,
            &c.alpha,
            &c.beta,
            &c.coupling,
            frequencies,
            dt,
            steps,
        )
        .map_err(|e| e.to_string())?;
        let (nk, nf) = (c.alpha.len(), frequencies.len());
        let poles = self.surface.poles();
        let mut power = vec![0.; nf];
        for (slot, value) in q.completed.iter().enumerate() {
            let k = (slot / nf) % nk;
            power[slot % nf] += 0.5 * poles[k] * (value.re * value.re + value.im * value.im);
        }
        Ok(power)
    }
}

/// Owns coefficient/observation buffers; executors borrow Config without copies.
/// No finite-copper auxiliary or uniform-electric substitution is introduced.
pub struct PreparedScene {
    pub resistance: f64,
    pub mesh: PhysicalMesh,
    pub indices: Vec<usize>,
    pub g: Vec<f32>,
    /// Original FP64 port geometry, before the existing FP32 Direct cast.
    pub g_geometry: Vec<f64>,
    pub source: GaussianSource,
    pub observer: Option<Arc<PhysicalObserver>>,
    pub observer_frequencies: Vec<f64>,
    pub widths: Vec<f32>,
    pub sh: Vec<f32>,
    pub ie: Vec<f32>,
    pub ca: Vec<f32>,
    pub cb: Vec<f32>,
    pub profiles: Vec<f32>,
    pub pulse: Vec<f64>,
    pub frequencies: Vec<f64>,
    pub dt: f64,
    pub forward_index: usize,
    /// Closed radiation/power monitors when power outputs are requested.
    pub radiation: Option<crate::near_to_far::RadiationMonitors>,
    /// Per-material dielectric rates at the loss probes, when requested.
    pub dielectric_material_rates: Option<crate::near_to_far::MaterialLossRates>,
    /// Installed surface-admittance copper and its trapezoidal factors.
    pub copper: Option<PreparedCopper>,
    /// Compiled distributed_edges port, when that representation is declared.
    pub distributed: Option<crate::port_models::distributed::DistributedPort>,
    /// Compact causal dielectric coefficients, applied by Direct executors.
    pub dispersive: Option<crate::dispersive_scene::PreparedDispersion>,
    pub lumped_elements: Vec<lumped::PreparedElement>,
    pub material_conductivities: Value,
}
impl PreparedScene {
    /// CPU Direct with the complete prepared constitutive binding.
    pub fn direct(&self, threads: crate::direct::Threads) -> core::result::Result<crate::direct::Direct<'_>, crate::Error> {
        match self.dispersive.as_ref() {
            Some(d) => crate::direct::Direct::with_dispersion(self.config(), d, threads),
            None => crate::direct::Direct::with_threads(self.config(), threads),
        }
    }
    pub fn config(&self) -> Config<'_> {
        Config {
            layout: self.mesh.layout,
            coefficients: YeeCoefficients {
                widths: &self.widths,
                sh: &self.sh,
                ie: &self.ie,
                ca: &self.ca,
                cb: &self.cb,
                profiles: &self.profiles,
                pec: &self.mesh.pec,
            },
            dt: self.dt,
            pulse: &self.pulse,
            frequencies: &self.frequencies,
            resistance: self.resistance,
            port: match &self.distributed {
                Some(port) => Port::distributed(port),
                None => Port::RankOne {
                    indices: &self.indices,
                    g: &self.g,
                },
            },
            copper: self
                .copper
                .as_ref()
                .map(|c| c.coefficients.direct(&c.surface.indices)),
            observer: self.observer.as_ref().map(|o| Observer {
                offsets: &o.offsets,
                indices: &o.indices,
                coefficients: &o.coefficients,
                magnetic: &o.magnetic,
                frequencies: &self.observer_frequencies,
            }),
            surface: self.radiation.as_ref().map(|m| m.surface_monitor()),
            lumped_elements: &self.lumped_elements,
            packed_cpml: true,
        }
    }
}
