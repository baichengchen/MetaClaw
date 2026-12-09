//! Native FP64 physical preparation. Uses the same exact scene, source and
//! physical compiler; never widens already rounded FP32 propagation arrays.
//! Surface-admittance copper, the distributed-edge port and closed power
//! monitors are bound as in the FP32 `prepare_forward`, from FP64 `ca/cb`.
//! [`PreparedScene64::config`] carries only the original rank-one fields;
//! callers that cannot run the extended physics use
//! [`PreparedScene64::rank_one_config`], which refuses it.
use super::*;
use crate::float64::{
    Coefficients,
    executor::{Config as Config64, Direct as Direct64, Distributed, Physics, Terminal},
};
use crate::local_coupling::hybrid::integer_source;
pub mod candidates;
pub mod modes;
impl ScenePlan {
    pub fn prepare_forward_f64(&self, index: usize) -> Result<PreparedScene64> {
        if self.plane_wave.is_some() {
            return Err("Plane-wave scenes require the TFSF executor".into());
        }
        if self.requires_multiport() {
            return Err("Multiport scenes require the multiport executor".into());
        }
        self.prepare_forward_f64_material(index)
    }
    pub(super) fn prepare_forward_f64_material(&self, index: usize) -> Result<PreparedScene64> {
        if self.loss_by_material {
            return Err("dielectric_loss_by_material is not implemented for the FP64 route".into());
        }
        let board_edges = self.scene.get("conductor_edges").is_some();
        if !board_edges && self.edge_overrides.as_ref().is_some_and(|overrides| overrides.certified) {
            return Err("Certified face clocks require the board layout executor".into());
        }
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
        let mut mesh = PhysicalMesh::compile_with_height_fields(
            self.axes.clone(),
            &materials,
            &self.dielectrics,
            &self.finite,
            &self.height_fields,
            self.allow_unaligned,
        )
        .map_err(mapped)?;
        self.boundary_walls().apply(&mut mesh).map_err(mapped)?;
        if self.dt >= mesh.cfl_limit() {
            return Err("requested clock exceeds material CFL".into());
        }
        for edge in &self.geometry.selected_edges {
            let i = geometry::index(&mesh.layout, *edge)?;
            mesh.pec[i] = 1;
        }
        if board_edges
            && let Some(overrides) = &self.edge_overrides
        {
            overrides.apply(&mut mesh, &self.geometry.source, self.dt, true)?;
        }
        let mut indices = Vec::with_capacity(self.geometry.source.len());
        let mut g = Vec::with_capacity(self.geometry.source.len());
        for (edge, &weight) in self.geometry.source.iter().zip(&self.geometry.weights) {
            let i = geometry::index(&mesh.layout, *edge)?;
            if mesh.pec[i] != 0 {
                return Err("driven port overlaps PEC".into());
            }
            indices.push(i);
            let value = weight / mesh.mass[i].sqrt();
            g.push(value);
        }
        // Thin-edge Hodge scaling applies equally to instantaneous and pole
        // polarization mass; compile the dimensionless susceptibility first.
        let prepared_dispersion = if self.dispersive_materials.iter().any(Option::is_some) {
            Some(crate::dispersive_scene::PreparedDispersion::from_materials(
                &mesh, &self.dispersive_materials, &self.dielectrics, self.dt, self.layers)?)
        } else { None };
        if let Some(radius) = self.thin_edges {
            mesh = if board_edges {
                self.apply_board_edges(mesh, radius, &indices, false)?.mesh
            } else {
                crate::edge_hodge::apply(&mesh, radius, &indices, Some(self.dt))
                    .map_err(|e| e.to_string())?
                    .mesh
            };
        }
        // Surface-admittance copper rewrites mass, metrics, loss and PEC after
        // the volume compile and edge correction, as Python's Evaluator does;
        // the port weights follow the installed masses.
        let surface = match &self.copper_options {
            Some(options) => {
                let surface = crate::surface_copper::install_surface_from_json(
                    &mut mesh,
                    &self.scene,
                    options,
                    &indices,
                )
                .map_err(|e| e.to_string())?;
                g = surface.rescale_port_g(&mesh, &indices, &g);
                Some(surface)
            }
            None => None,
        };
        let mut ca: Vec<_> = mesh
            .loss
            .iter()
            .map(|loss| (1. - self.dt * loss / 2.) / (1. + self.dt * loss / 2.))
            .collect();
        let mut cb: Vec<_> = mesh
            .loss
            .iter()
            .map(|loss| self.dt / (1. + self.dt * loss / 2.))
            .collect();
        let dispersive = if let Some(prepared) = prepared_dispersion {
            prepared.install_f64(&mut ca, &mut cb, self.dt, &mesh.loss);
            if prepared.indices.is_empty() { None } else { Some(prepared) }
        } else { None };
        let copper = match surface {
            Some(surface) => {
                let coefficients = surface
                    .coefficients(self.dt, &mesh.loss)
                    .map_err(|e| e.to_string())?;
                coefficients.install_f64(&surface.indices, &mut ca, &mut cb);
                Some(PreparedCopper {
                    surface,
                    coefficients,
                })
            }
            None => None,
        };
        // Distributed port: local resistors from the installed FP64 ca/cb after
        // any copper-surface override, as Python's float64 Evaluator compiles it.
        let distributed = if self.distributed {
            let port = &self.scene["ports"][0];
            Some(
                crate::port_models::distributed::DistributedPort::compile::<f64>(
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
        // Closed power monitors on the final (edge-corrected) metrics, as in
        // Python's _prepare_surface; no modal port tail on this rank-one route.
        let radiation = if self.power {
            let case = json!({"scene": self.scene, "settings": self.settings});
            if let Some(symmetry) = &self.symmetry {
                Some(super::symmetry_power::prepare(&crate::physical::MetricSampler::Full(&mesh),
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
        let profiles_f64 = cpml_profiles(&mesh, self.dt, self.layers, self.cpml).map_err(mapped)?;
        let lumped_elements = lumped::compile(
            &self.lumped_elements, &crate::physical::MetricSampler::Full(&mesh), self.dt,
            copper.as_ref().map_or(&[], |c| c.surface.indices.as_slice()),
            false,
        )?;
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
        let observer = self.attach_spectral_observer(&crate::physical::MetricSampler::Full(&mesh),
            &materials, &indices, &profiles_f64, observer, &frequencies)?;
        let pulse = gaussian_source(
            self.steps,
            self.dt,
            self.source.amplitude,
            self.source.frequency_hz,
            self.source.width_hz,
            self.source.phase,
        )
        .map_err(mapped)?;
        Ok(PreparedScene64 {
            resistance: self.port_resistance_ohm(),
            ca,
            cb,
            profiles: profiles_f64,
            mesh,
            indices,
            g,
            source: self.source,
            observer,
            observer_frequencies: if self.spectral.is_some() {
                frequencies.clone()
            } else if observed {
                if self.sampled_loss {
                    frequencies.clone()
                } else {
                    field.expect("observed request").frequencies.clone()
                }
            } else {
                Vec::new()
            },
            pulse,
            frequencies,
            dt: self.dt,
            forward_index: index,
            radiation,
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
        })
    }
}
/// Own immutable FP64 coefficients; source mode decides only the original clock.
pub struct PreparedScene64 {
    pub resistance: f64,
    pub mesh: PhysicalMesh,
    pub indices: Vec<usize>,
    pub g: Vec<f64>,
    pub source: GaussianSource,
    pub observer: Option<Arc<PhysicalObserver>>,
    pub observer_frequencies: Vec<f64>,
    pub ca: Vec<f64>,
    pub cb: Vec<f64>,
    pub profiles: Vec<f64>,
    pub pulse: Vec<f64>,
    pub frequencies: Vec<f64>,
    pub dt: f64,
    pub forward_index: usize,
    /// Closed radiation/power monitors when power outputs are requested.
    pub radiation: Option<crate::near_to_far::RadiationMonitors>,
    /// Installed surface-admittance copper and its FP64 trapezoidal factors.
    pub copper: Option<PreparedCopper>,
    /// Compiled distributed_edges port (from FP64 ca/cb), when declared.
    pub distributed: Option<crate::port_models::distributed::DistributedPort>,
    pub dispersive: Option<crate::dispersive_scene::PreparedDispersion>,
    pub lumped_elements: Vec<lumped::PreparedElement>,
    pub material_conductivities: Value,
}
impl PreparedScene64 {
    /// True when copper, a distributed terminal, power monitors, dispersion
    /// or lumped elements are bound,
    /// none of which [`PreparedScene64::config`] can carry.
    pub fn has_extended_physics(&self) -> bool {
        self.copper.is_some() || self.distributed.is_some() || self.radiation.is_some() || self.dispersive.is_some() || !self.lumped_elements.is_empty()
    }
    /// The original rank-one configuration for callers that run only that
    /// contract. Refuses instead of silently dropping bound physics.
    pub fn rank_one_config(&self) -> Result<Config64<'_>> {
        if self.has_extended_physics() {
            return Err("FP64 rank-one caller cannot run bound extended physics; use PreparedScene64::direct".into());
        }
        Ok(self.config())
    }
    /// Complete FP64 Direct binding: the configuration (with `g` empty for the
    /// distributed terminal) and its terminal, copper and power monitor.
    /// Dispersive callers must additionally bind `self.dispersive`, as `direct`
    /// does; CUDA callers use `Mode::Dispersive` with this pair and the poles.
    pub fn direct_binding(&self) -> (Config64<'_>, Physics<'_>) {
        let mut config = self.config();
        let terminal = match &self.distributed {
            Some(port) => {
                config.g = &[];
                Terminal::Distributed(Distributed::from_port(port))
            }
            None => Terminal::RankOne,
        };
        let physics = Physics {
            terminal,
            copper: self
                .copper
                .as_ref()
                .map(|c| c.coefficients.direct(&c.surface.indices)),
            surface: self.radiation.as_ref().map(|m| m.surface_monitor()),
            lumped_elements: &self.lumped_elements,
        };
        (config, physics)
    }
    /// FP64 CPU Direct with every bound physical feature.
    pub fn direct(&self, maximum_owned_bytes: usize) -> Result<Direct64<'_>> {
        let (config, physics) = self.direct_binding();
        Direct64::with_physics_and_dispersion(config, physics, self.dispersive.as_ref(), maximum_owned_bytes).map_err(mapped)
    }
    /// Original rank-one fields only; see [`PreparedScene64::rank_one_config`]
    /// and [`PreparedScene64::direct_binding`] for the bound extended physics.
    pub fn config(&self) -> Config64<'_> {
        Config64 {
            layout: self.mesh.layout,
            coefficients: Coefficients {
                widths: &self.mesh.widths,
                sh: &self.mesh.sh,
                ie: &self.mesh.ie,
                ca: &self.ca,
                cb: &self.cb,
                profiles: &self.profiles,
                pec: &self.mesh.pec,
            },
            dt: self.dt,
            pulse: &self.pulse,
            frequencies: &self.frequencies,
            resistance: self.resistance,
            indices: &self.indices,
            g: &self.g,
            observer: self.observer.as_ref().map(|o| Observer {
                offsets: &o.offsets,
                indices: &o.indices,
                coefficients: &o.coefficients,
                magnetic: &o.magnetic,
                frequencies: &self.observer_frequencies,
            }),
        }
    }
    pub fn local_source(&self) -> core::result::Result<Vec<f64>, crate::Error> {
        integer_source(
            self.pulse.len(),
            self.dt,
            self.source.amplitude,
            self.source.frequency_hz,
            self.source.width_hz,
            self.source.phase,
        )
    }
}
