//! Complete outputs for general PEC antenna scenes. Separate from the frozen
//! copper benchmark: no fixed frequency, coordinate roster or power claims.
use crate::{
    artifact::{Npz, write_json},
    harp::Outputs,
};
pub use metaclaw_harp::scene::comparison;
use metaclaw_harp::{
    application_output,
    observe::Complex64 as C,
    physical::PhysicalObserver,
    scene::{PreparedCopper, PreparedScene, SceneDeviceForward, ScenePlan},
};
use serde_json::{Value, json};
use std::{path::Path, sync::Arc};
#[path = "scene_boundary_output.rs"]
mod boundary_output;
pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

/// Output extraction uses only this compact view. Device setup never needs
/// to download a full physical mesh merely to publish ports and scene axes.
struct ForwardOutput<'a> {
    axes: &'a [Vec<f64>; 3],
    forward_index: usize,
    frequencies: &'a [f64],
    observer_frequencies: &'a [f64],
    observer: Option<&'a Arc<PhysicalObserver>>,
    radiation: Option<&'a metaclaw_harp::near_to_far::RadiationMonitors>,
    copper: Option<&'a PreparedCopper>,
    copper_loss: &'a [f64],
    dielectric_loss: &'a [f64],
    /// Device metadata retains only rates at radiation.loss_indices.
    loss_samples: bool,
    /// Requested per-material split of the dielectric rates at the loss probes.
    material_rates: Option<&'a metaclaw_harp::near_to_far::MaterialLossRates>,
    material_conductivities: &'a Value,
    lumped_elements: &'a [metaclaw_harp::lumped_scene::PreparedElement],
}

fn pair(c: C) -> Value {
    json!([c.re, c.im])
}

fn finite(c: C) -> bool {
    c.re.is_finite() && c.im.is_finite()
}

fn divide(a: C, b: C) -> Result<C> {
    let scale = b.re.abs().max(b.im.abs());
    if !finite(a) || !finite(b) || scale == 0. {
        return Err("invalid complex normalization".into());
    }
    let br = b.re / scale;
    let bi = b.im / scale;
    let den = br * br + bi * bi;
    let c = C {
        re: (a.re / scale * br + a.im / scale * bi) / den,
        im: (a.im / scale * br - a.re / scale * bi) / den,
    };
    if !finite(c) {
        return Err("normalization overflow".into());
    }
    Ok(c)
}

pub struct SceneOutputs {
    ports: Vec<Option<[C; 3]>>,
    field: Vec<Option<C>>,
    pub forwards: Vec<Value>,
    observed: Vec<f64>,
    observed_steps: Vec<Option<usize>>,
    scalars: usize,
    axes: Option<[Vec<f64>; 3]>,
    support: Option<Arc<PhysicalObserver>>,
    port_records: Vec<metaclaw_harp::port_record::PortRecord>,
    spectral: crate::scene_spectral_output::SpectralOutputs,
}
impl SceneOutputs {
    pub fn new(plan: &ScenePlan) -> Result<Self> {
        let (observed, scalars) = if let Some(o) = plan.field_request() {
            (
                o["frequencies_hz"]
                    .as_array()
                    .ok_or("field frequencies")?
                    .iter()
                    .map(|x| x.as_f64().ok_or("frequency"))
                    .collect::<std::result::Result<Vec<_>, _>>()?,
                o["points"].as_array().ok_or("field points")?.len()
                    * o["components"].as_array().ok_or("field components")?.len(),
            )
        } else {
            (vec![], 0)
        };
        Ok(Self {
            ports: vec![None; plan.frequencies().len()],
            field: vec![None; scalars * observed.len()],
            forwards: vec![],
            observed_steps: vec![None; observed.len()],
            observed,
            scalars,
            axes: None,
            support: None,
            port_records: Vec::new(),
            spectral: Default::default(),
        })
    }
    pub fn collect(
        &mut self,
        plan: &ScenePlan,
        prepared: &PreparedScene,
        raw: &Outputs,
        run: &str,
        preparation_s: f64,
        allocated_bytes: usize,
    ) -> Result<()> {
        self.collect_with_duration(
            plan,
            prepared,
            raw,
            run,
            preparation_s,
            allocated_bytes,
            None,
        )
    }
    /// Preserve the exact terminal monitor report for this host forward.
    #[allow(clippy::too_many_arguments)]
    pub fn collect_with_duration(
        &mut self,
        plan: &ScenePlan,
        prepared: &PreparedScene,
        raw: &Outputs,
        run: &str,
        preparation_s: f64,
        allocated_bytes: usize,
        report: Option<&Value>,
    ) -> Result<()> {
        plan.validate_duration_report(prepared, report, raw.completed_steps)?;
        self.collect_forward(
            plan,
            ForwardOutput {
                axes: &prepared.mesh.axes,
                forward_index: prepared.forward_index,
                frequencies: &prepared.frequencies,
                observer_frequencies: &prepared.observer_frequencies,
                observer: prepared.observer.as_ref(),
                radiation: prepared.radiation.as_ref(),
                copper: prepared.copper.as_ref(),
                copper_loss: &prepared.mesh.copper_loss,
                dielectric_loss: &prepared.mesh.dielectric_loss,
                loss_samples: false,
                material_rates: prepared.dielectric_material_rates.as_ref(),
                material_conductivities: &prepared.material_conductivities,
                lumped_elements: &prepared.lumped_elements,
            },
            raw,
            run,
            preparation_s,
            allocated_bytes,
            report,
        )
    }

    pub fn collect_device(
        &mut self,
        plan: &ScenePlan,
        prepared: &SceneDeviceForward,
        raw: &Outputs,
        run: &str,
        preparation_s: f64,
        allocated_bytes: usize,
    ) -> Result<()> {
        self.collect_device_with_duration(
            plan,
            prepared,
            raw,
            run,
            preparation_s,
            allocated_bytes,
            None,
        )
    }
    /// Device preparation binds the same policy without downloading a mesh.
    #[allow(clippy::too_many_arguments)]
    pub fn collect_device_with_duration(
        &mut self,
        plan: &ScenePlan,
        prepared: &SceneDeviceForward,
        raw: &Outputs,
        run: &str,
        preparation_s: f64,
        allocated_bytes: usize,
        report: Option<&Value>,
    ) -> Result<()> {
        plan.validate_duration_report_device(prepared, report, raw.completed_steps)?;
        self.collect_forward(
            plan,
            ForwardOutput {
                axes: &prepared.physical.axes,
                forward_index: prepared.forward_index,
                frequencies: &prepared.frequencies,
                observer_frequencies: &prepared.observer_frequencies,
                observer: prepared.observer.as_ref(),
                radiation: prepared.radiation.as_ref(),
                copper: None,
                copper_loss: &prepared.copper_loss_samples,
                dielectric_loss: &prepared.dielectric_loss_samples,
                loss_samples: true,
                material_rates: prepared.dielectric_material_rates.as_ref(),
                material_conductivities: &prepared.material_conductivities,
                lumped_elements: &prepared.lumped_elements,
            },
            raw,
            run,
            preparation_s,
            allocated_bytes,
            report,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn collect_forward(
        &mut self,
        plan: &ScenePlan,
        prepared: ForwardOutput<'_>,
        raw: &Outputs,
        run: &str,
        preparation_s: f64,
        allocated_bytes: usize,
        report: Option<&Value>,
    ) -> Result<()> {
        let observer_scalars = if plan.spectral_request().is_some() {
            prepared.observer.map_or(0, |o| o.magnetic.len())
        } else {
            self.scalars
        };
        if prepared.forward_index != self.forwards.len()
            || raw.port[4] != raw.completed_steps as f64
            || raw.solve_counter != 1
            || raw.port_dft.len() != prepared.frequencies.len() * 3
            || raw.lumped_dft.len() != prepared.lumped_elements.len() * prepared.frequencies.len() * 4
            || raw.observer_dft.len() != observer_scalars * prepared.observer_frequencies.len()
            || raw.observer_samples.len()
                != if prepared.observer.is_some() {
                    prepared.observer.map_or(0, |o| o.magnetic.len())
                } else {
                    0
                }
            || raw
                .observer_samples
                .iter()
                .any(|&n| n != raw.completed_steps as u64)
            || raw
                .port_dft
                .iter()
                .chain(&raw.observer_dft)
                .chain(&raw.lumped_dft)
                .any(|&c| !finite(c))
        {
            return Err("incomplete, reordered or nonfinite native forward".into());
        }
        if self.axes.is_none() {
            self.axes = Some((*prepared.axes).clone());
        }
        if let Some(support) = prepared.observer
            && (plan.spectral_request().is_none() || self.scalars > 0)
        {
            let support = if plan.spectral_request().is_some() {
                let terms = support.offsets[self.scalars];
                Arc::new(PhysicalObserver {
                    offsets: support.offsets[..=self.scalars].to_vec(),
                    indices: support.indices[..terms].to_vec(),
                    coefficients: support.coefficients[..terms].to_vec(),
                    magnetic: support.magnetic[..self.scalars].to_vec(),
                })
            } else { Arc::clone(support) };
            if let Some(previous) = &self.support {
                if previous.offsets != support.offsets
                    || previous.indices != support.indices
                    || previous.coefficients != support.coefficients
                    || previous.magnetic != support.magnetic
                {
                    return Err("physical observation support changed between forwards".into());
                }
            } else {
                self.support = Some(Arc::clone(&support));
            }
        }
        for (q, &f) in prepared.frequencies.iter().enumerate() {
            let k = plan
                .frequencies()
                .iter()
                .position(|&v| v == f)
                .ok_or("foreign forward frequency")?;
            if self.ports[k].is_some() {
                return Err("duplicate forward output".into());
            }
            self.ports[k] = Some([
                raw.port_dft[3 * q],
                raw.port_dft[3 * q + 1],
                raw.port_dft[3 * q + 2],
            ]);
        }
        for (q, &f) in prepared.observer_frequencies.iter().enumerate() {
            if plan.spectral_request().is_some() && !self.observed.contains(&f) { continue; }
            let k = self
                .observed
                .iter()
                .position(|&v| v == f)
                .ok_or("unrequested field frequency")?;
            self.observed_steps[k] = Some(raw.completed_steps);
            for scalar in 0..self.scalars {
                let slot = scalar * self.observed.len() + k;
                if self.field[slot].is_some() {
                    return Err("duplicate field output".into());
                }
                self.field[slot] =
                    Some(raw.observer_dft[scalar * prepared.observer_frequencies.len() + q]);
            }
        }
        self.spectral.collect(plan, prepared.frequencies, raw,
            &format!("{run}-f{:04}", prepared.forward_index))?;
        let power_response = match prepared.radiation {
            Some(m) => {
                let full_ports;
                let power_ports = if plan.symmetry().is_some() {
                    full_ports = raw.port_dft.chunks_exact(3).flat_map(|p|
                        boundary_output::full_port(plan, [p[0], p[1], p[2]])).collect::<Vec<_>>();
                    &full_ports
                } else { &raw.port_dft };
                let copper_surface = match prepared.copper {
                    Some(c) => {
                        let nf = prepared.frequencies.len();
                        Some(
                            c.surface_power(
                                raw.surface_dft
                                    .get(m.skin_start * nf..m.mode_start * nf)
                                    .ok_or("copper surface monitor section")?,
                                &raw.copper_electric_endpoint,
                                &raw.copper_state,
                                prepared.frequencies,
                                plan.dt(),
                                raw.completed_steps,
                            )?,
                        )
                    }
                    None => None,
                };
                let spectra = if prepared.loss_samples {
                    m.power_spectra_sampled(
                        &raw.surface_dft,
                        power_ports,
                        prepared.copper_loss,
                        prepared.dielectric_loss,
                        copper_surface.as_deref(),
                    )
                } else {
                    m.power_spectra(
                        &raw.surface_dft,
                        power_ports,
                        prepared.copper_loss,
                        prepared.dielectric_loss,
                        copper_surface.as_deref(),
                    )
                };
                Some(
                    spectra
                        .and_then(|mut s| {
                            // Admission refuses the split with a symmetry plane, so
                            // `s` is the unmodified integral the split must sum to.
                            if plan.loss_by_material() && prepared.material_rates.is_none() {
                                return Err(metaclaw_harp::near_to_far::SurfaceError::Invalid(
                                    "dielectric_loss_by_material was requested but this preparation route did not supply the split".into()));
                            }
                            let by_material = prepared.material_rates
                                .map(|rates| m.dielectric_by_material(&raw.surface_dft, &s, rates))
                                .transpose()?;
                            if let Some(symmetry) = plan.symmetry() {
                                boundary_output::complete_spatial_power(&mut s, symmetry.full_structure_factor());
                            }
                            let mut response = s.power_response(prepared.frequencies)?;
                            if let Some(by_material) = by_material {
                                response["schema"] = json!(
                                    metaclaw_harp::near_to_far::flux::POWER_RESPONSE_BY_MATERIAL_SCHEMA);
                                response["dielectric_by_material"] = by_material;
                            }
                            Ok(response)
                        })
                        .map_err(|e| e.to_string())?,
                )
            }
            None => None,
        };
        self.forwards.push(json!({"index":prepared.forward_index,"native_run_id":format!("{run}-f{:04}",prepared.forward_index),"frequencies_hz":prepared.frequencies,"field_frequencies_hz":prepared.observer_frequencies,"material_conductivities_s_m":prepared.material_conductivities,"execution":"completed","actual_mode":"direct","fresh_solve_counter_before":0,"fresh_solve_counter":raw.solve_counter,"dynamic_state_reset":true,"completed_steps":raw.completed_steps,"dt_seconds":plan.dt(),"gpu_fence_verified":true,"preparation_s":preparation_s,"propagation_wall_s":raw.propagation_wall_s,"propagation_gpu_s":raw.propagation_gpu_s,"allocated_device_bytes":allocated_bytes,"port_voltage_dft":raw.port_dft.as_chunks::<3>().0.iter().map(|v|pair(v[0])).collect::<Vec<_>>(),"port_current_dft":raw.port_dft.as_chunks::<3>().0.iter().map(|v|pair(v[1])).collect::<Vec<_>>(),"source_voltage_dft":raw.port_dft.as_chunks::<3>().0.iter().map(|v|pair(v[2])).collect::<Vec<_>>()}));
        if let Some(models) = plan.resource().get("material_models") {
            self.forwards.last_mut().ok_or("forward receipt")?["material_models"] = models.clone();
        }
        if let Some(response) = power_response {
            self.forwards.last_mut().ok_or("forward receipt")?["power_response"] = response;
            if let Some(symmetry) = plan.symmetry() {
                self.forwards.last_mut().ok_or("forward receipt")?["power_response"]["image_completion"] =
                    metaclaw_harp::scene::symmetry_power::record(symmetry);
            }
        }
        if !prepared.lumped_elements.is_empty() {
            let source: Vec<_> = raw.port_dft.as_chunks::<3>().0.iter().map(|v| v[2]).collect();
            self.forwards.last_mut().ok_or("forward receipt")?["lumped_elements"] =
                metaclaw_harp::lumped_output::spectral_report(prepared.lumped_elements,
                    prepared.frequencies, &raw.lumped_dft, &source, 50., 1.)?;
        }
        if let Some(report) = report {
            self.forwards.last_mut().ok_or("forward receipt")?["automatic_duration"] =
                report.clone();
        }
        if let Some(symmetry) = plan.symmetry() {
            let row = self.forwards.last_mut().ok_or("forward receipt")?;
            row["symmetry"] = symmetry.record();
            row["full_structure_terminal_power"] = boundary_output::terminal_record(plan, &raw.port_dft);
            if row.get("power_response").is_some() {
                row["full_structure_terminal_power"]["radiated"] = row["power_response"]["raw_spectral"]["radiated"].clone();
                row["full_structure_terminal_power"]["radiated_status"] = json!("measured_reflected_open_surface");
            }
            if let Some(report) = report {
                row["full_structure_energy_report"] = boundary_output::full_energy_report(report, symmetry.full_structure_factor());
            }
        }
        if plan.settings.get("port_record") == Some(&Value::Bool(true)) {
            let samples = raw.history.get(..raw.completed_steps)
                .ok_or("port history does not cover the completed forward")?.to_vec();
            let mut header = plan.port_record_header(
                prepared.forward_index, raw.completed_steps,
                &format!("{run}-f{:04}", prepared.forward_index), report,
            )?;
            header["material_conductivities_s_m"] = prepared.material_conductivities.clone();
            self.port_records.push(metaclaw_harp::port_record::PortRecord::new(header, samples)?);
        }
        Ok(())
    }
    /// Additive execution attribution; raw arrays and extraction are unchanged.
    pub fn annotate_last_mode(&mut self, mode: &str, preparation: &Value) -> Result<()> {
        if !["direct", "hybrid", "hybrid_response"].contains(&mode) {
            return Err("invalid executed scene mode".into());
        }
        let row = self
            .forwards
            .last_mut()
            .ok_or("missing forward to annotate")?;
        row["actual_mode"] = json!(mode);
        row["local_preparation"] = preparation.clone();
        Ok(())
    }
    fn executed_mode(&self) -> &str {
        let first = self
            .forwards
            .first()
            .and_then(|r| r["actual_mode"].as_str())
            .unwrap_or("direct");
        if self.forwards.iter().all(|r| r["actual_mode"] == first) {
            first
        } else {
            "mixed"
        }
    }
    pub fn write(&self, plan: &ScenePlan, run: &str, directory: &Path) -> Result<Value> {
        self.write_with_mode_metadata(plan, run, directory, None)
    }
    /// Metadata enters the single create-new result publication. Timing that
    /// ends after this write belongs in a later distinct delivery receipt.
    pub fn write_with_mode_metadata(
        &self,
        plan: &ScenePlan,
        run: &str,
        directory: &Path,
        mode: Option<&Value>,
    ) -> Result<Value> {
        if self.forwards.len() != plan.forward_count() {
            return Err("incomplete native forward roster".into());
        }
        let ports = self
            .ports
            .iter()
            .copied()
            .collect::<Option<Vec<_>>>()
            .ok_or("missing RF frequency")?;
        let fields = self
            .field
            .iter()
            .copied()
            .collect::<Option<Vec<_>>>()
            .ok_or("missing observed field")?;
        let full_ports: Vec<_> = ports.iter().map(|v| boundary_output::full_port(plan, *v)).collect();
        let source: Vec<_> = full_ports.iter().map(|v| v[2]).collect();
        // Preserve native raw data before extraction; failed source floors leave
        // the evidence but never a successful application result.
        let mut native = Npz::create(&directory.join("native.npz"))?;
        native.f64("frequencies_hz", &[ports.len()], plan.frequencies())?;
        native.complex(
            "port_dft",
            &[ports.len(), 3],
            &ports
                .iter()
                .flat_map(|x| x.iter().copied())
                .collect::<Vec<_>>(),
        )?;
        native.complex(
            "field_raw_dft",
            &[self.scalars, self.observed.len()],
            &fields,
        )?;
        for (name, axis) in ["axis_x_m", "axis_y_m", "axis_z_m"]
            .iter()
            .zip(self.axes.as_ref().ok_or("missing native axes")?)
        {
            native.f64(name, &[axis.len()], axis)?;
        }
        if let Some(support) = &self.support {
            native.ids(
                "observer_offsets",
                &[support.offsets.len()],
                &support.offsets,
            )?;
            native.ids(
                "observer_indices",
                &[support.indices.len()],
                &support.indices,
            )?;
            native.f64(
                "observer_coefficients",
                &[support.coefficients.len()],
                &support.coefficients,
            )?;
            native.bools(
                "observer_magnetic",
                &[support.magnetic.len()],
                &support.magnetic,
            )?;
        }
        native.finish()?;
        let rf = full_ports
            .iter()
            .map(|v| {
                application_output::rf(v[0], v[1], v[2], 50.)
                    .map_err(|e| format!("RF extraction: {e}"))
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let mut payload = Npz::create(&directory.join("payload.npz"))?;
        payload.f64("frequencies_hz", &[ports.len()], plan.frequencies())?;
        payload.complex("source_voltage", &[ports.len()], &source)?;
        payload.complex(
            "s11",
            &[ports.len()],
            &rf.iter().map(|v| v.s11).collect::<Vec<_>>(),
        )?;
        payload.complex(
            "impedance_ohm",
            &[ports.len()],
            &rf.iter().map(|v| v.zin).collect::<Vec<_>>(),
        )?;
        let observations = if let Some(observer) = plan.field_request() {
            let source_reference = source
                .iter()
                .enumerate()
                .max_by(|(ia, a), (ib, b)| {
                    a.re.hypot(a.im)
                        .total_cmp(&b.re.hypot(b.im))
                        .then_with(|| ib.cmp(ia))
                })
                .ok_or("source roster")?;
            let reference = source_reference.1.re.hypot(source_reference.1.im);
            let ids = self
                .observed
                .iter()
                .map(|f| {
                    plan.frequencies()
                        .iter()
                        .position(|v| v == f)
                        .ok_or("field frequency")
                })
                .collect::<std::result::Result<Vec<_>, _>>()?;
            let subset: Vec<_> = ids.iter().map(|&i| source[i]).collect();
            let absolute = observer["source_floor_abs_v_s"]
                .as_f64()
                .ok_or("absolute source floor")?;
            let relative = observer["source_floor_relative"]
                .as_f64()
                .ok_or("relative source floor")?;
            let valid: Vec<_> = subset
                .iter()
                .map(|v| {
                    reference > 0.
                        && v.re.hypot(v.im) >= absolute
                        && v.re.hypot(v.im) >= relative * reference
                })
                .collect();
            if !valid.iter().all(|v| *v) {
                return Err(
                    "source spectrum below requested observer floors; raw data retained".into(),
                );
            }
            let power = observer["available_power_w"]
                .as_f64()
                .ok_or("normalization power")?;
            let scale = (8. * 50. * power).sqrt();
            let normalized = fields
                .iter()
                .enumerate()
                .map(|(i, &v)| {
                    let v = divide(v, subset[i % subset.len()])?;
                    let value = C {
                        re: v.re * scale,
                        im: v.im * scale,
                    };
                    if !finite(value) {
                        Err("normalized field overflow".into())
                    } else {
                        Ok(value)
                    }
                })
                .collect::<Result<Vec<_>>>()?;
            let points = observer["points"].as_array().ok_or("field points")?;
            let components = observer["components"]
                .as_array()
                .ok_or("field components")?;
            let shape = [points.len(), components.len(), self.observed.len()];
            payload.complex("field_raw_dft", &shape, &fields)?;
            payload.complex("field_peak", &shape, &normalized)?;
            payload.complex("field_source_voltage", &[subset.len()], &subset)?;
            payload.f64(
                "field_frequencies_hz",
                &[self.observed.len()],
                &self.observed,
            )?;
            let locations = points
                .iter()
                .flat_map(|p| p["position_m"].as_array().into_iter().flatten())
                .map(|v| v.as_f64().ok_or("point coordinate"))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            payload.f64("field_points_m", &[points.len(), 3], &locations)?;
            payload.bools("field_source_valid", &[valid.len()], &valid)?;
            let metadata = json!({"request":observer,"requested_mode":"direct","executed_mode":"direct","ordering":{"field_raw_dft":"[point, component, frequency]","point_ids":points.iter().map(|p|p["id"].clone()).collect::<Vec<_>>(),"components":components,"frequencies_hz":self.observed,"scene_frequency_indices":ids},"coverage":{"complete":true,"expected_samples_per_observation":plan.steps_per_forward(),"observed_min":plan.steps_per_forward(),"observed_max":plan.steps_per_forward()},"field_source_valid":valid,"extraction_valid":true,"source_reference_magnitude_v_s":reference,"source_reference_frequency_hz":plan.frequencies()[source_reference.0],"source_floors":{"absolute_v_s":absolute,"relative":relative},"normalization":{"source_resistance_ohm":50.,"available_power_w":power},"clock":{"electric":"(n+1)*dt","magnetic":"(n+1/2)*dt"},"native_forwards":self.forwards.iter().filter(|v|!v["field_frequencies_hz"].as_array().is_none_or(|a|a.is_empty())).map(|v|v["native_run_id"].clone()).collect::<Vec<_>>(),"accuracy_qualified":false});
            let mut metadata = metadata;
            metadata["requested_mode"] = plan.effective_settings()["harp_mode"].clone();
            metadata["executed_mode"] = json!(self.executed_mode());
            let sample_count = if plan.automatic_duration().is_some() {
                let counts = self
                    .observed_steps
                    .iter()
                    .copied()
                    .collect::<Option<Vec<_>>>()
                    .ok_or("missing actual automatic-duration field sample count")?;
                let minimum = *counts.iter().min().ok_or("field sample count roster")?;
                let maximum = *counts.iter().max().ok_or("field sample count roster")?;
                let count = if minimum == maximum {
                    json!(minimum)
                } else {
                    json!(counts)
                };
                metadata["coverage"] = json!({"complete":true,
                    "expected_samples_per_observation":count,"observed_min":minimum,"observed_max":maximum,
                    "samples_per_frequency":counts,"frequencies_hz":observer["frequencies_hz"],
                    "scope":"actual completed trajectory per observed frequency; unexecuted allocation excluded"});
                count
            } else {
                json!(plan.steps_per_forward())
            };
            let values: Vec<_> = normalized
                .chunks(components.len() * self.observed.len())
                .map(|p| {
                    p.chunks(self.observed.len())
                        .map(|c| c.iter().copied().map(pair).collect::<Vec<_>>())
                        .collect::<Vec<_>>()
                })
                .collect();
            Some(
                json!({"schema":"metaclaw.antenna-field-observations/1","observer":observer,"values":values,"source_voltage_dft":subset.into_iter().map(pair).collect::<Vec<_>>(),"source_valid":valid,"sample_count":sample_count,"native_run_id":run,"metadata":metadata}),
            )
        } else {
            None
        };
        payload.finish()?;
        let mut result = json!({"schema":"metaclaw.rust-scene-native-result/1","status":"completed","scene_ref":{"id":plan.scene["id"],"revision":plan.scene["revision"]},"candidate":plan.candidate,"solver":"harp_v1","frequencies_hz":plan.frequencies(),"reference_ohm":50.,"s11":rf.iter().map(|v|pair(v.s11)).collect::<Vec<_>>(),"impedance_ohm":rf.iter().map(|v|pair(v.zin)).collect::<Vec<_>>(),"numerical_settings":plan.settings,"resolved_settings":plan.effective_settings(),"resources":plan.resource(),"native_forwards":self.forwards,"native_run_id":run,"gpu_fence_verified":true,"fresh_solve_performed":true,"dynamic_state_reset":true,"evidence":{"execution":"completed","native_run_id":run,"fresh_solve_performed":true,"actual_mode":"direct","native_forward_count":plan.forward_count(),"implementation":"Rust PEC scene preparation and HARP-owned Rust CUDA Direct kernels","accuracy_qualified":false,"conductor_model":if plan.settings.get("finite_conductor").is_some(){"PEC plus passive rational copper surface on finite-conductivity solids"}else if plan.resource().get("finite_conductor_count").is_some(){"PEC plus resolved volume-conductivity solids"}else{"PEC from original application scene; separate from finite-copper benchmark"},"radiation_calculated":false},"power_outputs":if self.forwards.iter().any(|f|f.get("power_response").is_some()){json!({"status":"measured","scope":"closed-surface monitor power per native forward; no far-field transform","per_forward":self.forwards.iter().map(|f|f["power_response"].clone()).collect::<Vec<_>>()})}else{json!({"status":"not_requested_or_measured","closure":null})},"field_observations":observations,"effective_cpml":plan.cpml_effective()});
        if let Some(models) = plan.resource().get("material_models") {
            result["material_models"] = models.clone();
        }
        if let Some(notes) = plan.resource().get("notes") {
            result["notes"] = notes.clone();
        }
        if let Some(spectral) = self.spectral.write(plan, &ports, directory)? {
            result["evidence"]["radiation_calculated"] = json!(spectral.get("radiation").is_some());
            result["spectral_products"] = spectral;
        }
        result["evidence"]["actual_mode"] = json!(self.executed_mode());
        // Identifies the frozen Python reference used for matched-law comparison.
        // The run's execution mode and accuracy verdict are independent.
        result["evidence"]["reference_formulation"] =
            json!("harp_v1-owned-antenna-yee-cpml-midpoint/20");
        if let Some(symmetry) = plan.symmetry() {
            result["symmetry_reduction_used"] = json!(true);
            result["symmetry"] = symmetry.record();
            let image_power = self.forwards.iter().any(|f| f.get("power_response").is_some());
            result["evidence"]["symmetry_image_radiation_included"] = json!(image_power);
            result["evidence"]["radiation_calculated"] = json!(image_power);
        }
        if self.executed_mode() != "direct" {
            result["evidence"]["implementation"] = json!(
                "Rust PEC scene preparation and HARP-owned Rust CUDA local kernels; complete-trajectory mode gate separate from physical accuracy"
            );
        }
        result["source_law_relative_residual"] = json!(
            rf.iter()
                .map(|v| v.source_law_relative_residual)
                .collect::<Vec<_>>()
        );
        if let Some(mode) = mode {
            result["mode_plan"] = mode.clone();
        }
        if plan.automatic_duration().is_some() {
            let reports = self
                .forwards
                .iter()
                .map(|forward| {
                    forward
                        .get("automatic_duration")
                        .cloned()
                        .ok_or("missing automatic-duration forward report")
                })
                .collect::<std::result::Result<Vec<_>, _>>()?;
            result["automatic_duration"] = if reports.len() == 1 {
                reports
                    .into_iter()
                    .next()
                    .ok_or("missing automatic-duration report")?
            } else {
                json!({"per_forward":reports,"scope":"independent fresh automatic-duration trajectory per material-frequency forward"})
            };
        }
        if plan.settings.get("port_record") == Some(&Value::Bool(true)) {
            if self.port_records.len() != plan.forward_count() {
                return Err("missing port record for a completed forward".into());
            }
            let mut manifest = Vec::with_capacity(self.port_records.len());
            for (index, record) in self.port_records.iter().enumerate() {
                let name = format!("port-record-f{index:04}.json");
                record.save(&directory.join(&name))?;
                manifest.push(json!({"forward_index":index,"header_file":name}));
            }
            result["port_records"] = json!(manifest);
        }
        // HARP-045: HARP's check block enters the one durable result, so the
        // terminal event, DELIVERY.json and the runtime response all carry it.
        result["checks"] =
            metaclaw_harp::application_output::check_block(&result, plan.forward_count());
        write_json(&directory.join("RESULT.json"), &result)?;
        let reopened: Value =
            serde_json::from_slice(&std::fs::read(directory.join("RESULT.json"))?)?;
        if reopened != result {
            return Err("durable result readback differs".into());
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use metaclaw_harp::automatic_duration::{Observation, RECEIPT_COST_SCOPE};

    fn duration_plan(broadband: bool, automatic: bool) -> ScenePlan {
        let mut request: Value =
            serde_json::from_str(include_str!("../examples/support/scene_mode_fixture.json"))
                .unwrap();
        request["settings"]["harp_mode"] = json!("direct");
        request["settings"]
            .as_object_mut()
            .unwrap()
            .remove("native_response");
        request["settings"]["duration_ns"] = json!(0.3);
        request["settings"]["source_width_hz"] = json!(4e10);
        // JSON-authored requests commonly encode whole-Hz frequencies as
        // integers. Coverage retains that exact request representation.
        request["settings"]["field_observer"]["frequencies_hz"] = json!(
            request["scene"]["frequencies_hz"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as u64)
                .collect::<Vec<_>>()
        );
        if broadband {
            request["scene"]["materials"][0]["loss"] =
                json!({"kind":"conductivity","sigma_s_m":0.02});
        }
        if !broadband {
            request["scene"]["materials"][0]["loss"]["model"] = json!("per_frequency");
        }
        if automatic {
            request["settings"]["automatic_duration"] = json!({
                "min_ns":0.01,"initial_ns":0.02,"max_ns":0.2,
                "check_window_ns":0.002,"samples_per_window":4,
                "energy_decay_tolerance":0.02,"s11_tolerance":0.01,
                "minimum_cycles":0.001,"max_observations":512});
        }
        ScenePlan::from_request(
            &request["scene"],
            request.get("candidate"),
            &request["settings"],
        )
        .unwrap()
    }

    /// Synthetic observations exercise the pure terminal-report contract;
    /// native trajectory parity is covered separately by the worker fixtures.
    fn duration_report(plan: &ScenePlan, prepared: &PreparedScene, decay: bool) -> Value {
        let mut monitor = plan.duration_monitor(prepared).unwrap().unwrap();
        let targets = monitor.targets().to_vec();
        let s11 = vec![C { re: 0.1, im: 0.2 }; prepared.frequencies.len()];
        let source = vec![C { re: 1., im: 0. }; prepared.frequencies.len()];
        for (index, target) in targets.into_iter().enumerate() {
            let energy = if decay && index >= 4 { 1e-6 } else { 1. };
            let decision = monitor
                .observe(&Observation {
                    steps: target,
                    s11: &s11,
                    source_voltage: &source,
                    incident_wave: &source,
                    electric_energy: energy,
                    magnetic_energy: energy,
                })
                .unwrap();
            if decision.stop {
                break;
            }
        }
        let mut report = monitor.report();
        report["cost_scope"] = json!(RECEIPT_COST_SCOPE);
        report
    }

    fn duration_raw(prepared: &PreparedScene, steps: usize) -> Outputs {
        let scalars = prepared.observer.as_ref().map_or(0, |o| o.magnetic.len());
        Outputs {
            port: [0., 0., 0., 0., steps as f64],
            port_dft: (0..prepared.frequencies.len())
                .flat_map(|_| {
                    [
                        C { re: 0.5, im: 0. },
                        C { re: 0.01, im: 0. },
                        C { re: 1., im: 0. },
                    ]
                })
                .collect(),
            history: vec![],
            observer_dft: vec![
                C { re: 1e-5, im: 0. };
                scalars * prepared.observer_frequencies.len()
            ],
            observer_samples: vec![steps as u64; scalars],
            surface_dft: vec![],
            lumped_dft: vec![],
            copper_state: vec![],
            copper_electric_endpoint: vec![],
            port_electric_endpoint: vec![],
            zero_electric_endpoint: vec![],
            completed_steps: steps,
            solve_counter: 1,
            propagation_wall_s: 0.1,
            propagation_gpu_s: 0.1,
        }
    }

    fn duration_directory(label: &str) -> std::path::PathBuf {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tmp");
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join(format!(
            "c9-output-{label}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&path).unwrap();
        path
    }

    /// HARP-054: the per-material dielectric split is published only on
    /// request, sums to the total, and leaves every existing field unchanged.
    #[test]
    fn dielectric_loss_by_material_is_published_only_on_request() {
        let plan = |by_material: bool| {
            let a: Vec<_> = (-2..=16).map(|i| f64::from(i) * 0.001).collect();
            // Two lossy bodies that share a face, a lossless one and a port.
            let scene = json!({"schema":"metaclaw.antenna-scene/1","id":"material-loss","revision":0,"name":"Per-material dielectric loss fixture","units":"m","provenance":{"scope":"unqualified small algebra fixture"},
                "materials":[{"id":"substrate","epsilon_r":3.2,"mu_r":1.,"loss":{"kind":"conductivity","sigma_s_m":0.01}},
                             {"id":"head-tissue","epsilon_r":39.2,"mu_r":1.,"loss":{"kind":"conductivity","sigma_s_m":1.8}},
                             {"id":"lossless","epsilon_r":2.,"mu_r":1.,"loss":{"kind":"conductivity","sigma_s_m":0.}}],
                "dielectrics":[{"id":"board","material_id":"substrate","bounds_m":[0.004,0.008,0.004,0.008,0.005,0.006]},
                               {"id":"head-0","material_id":"head-tissue","bounds_m":[0.004,0.008,0.004,0.008,0.003,0.005]},
                               {"id":"spacer","material_id":"lossless","bounds_m":[0.008,0.010,0.004,0.008,0.005,0.006]}],
                "conductors":[
                    {"id":"negative","kind":"sheet","role":"fixed","bounds_m":[0.004,0.008,0.004,0.005,0.006,0.006]},
                    {"id":"positive","kind":"sheet","role":"fixed","bounds_m":[0.004,0.008,0.006,0.008,0.006,0.006]}],
                "initial_conductor_ids":[],"ports":[{"id":"P1","type":"lumped","reference_ohm":50,"positive_conductor_ids":["positive"],"negative_conductor_ids":["negative"],"sheet_bounds_m":[0.005,0.006,0.005,0.006,0.006,0.006],"integration_line_m":[[0.0055,0.006,0.006],[0.0055,0.005,0.006]],"deembed_m":0}],
                "frequencies_hz":[2.4e9,2.45e9,2.5e9],"targets":[{"id":"band","start_hz":2.4e9,"stop_hz":2.5e9,"max_s11_db":-10,"weight":1}],"mesh":{"axes_m":{"x":a,"y":a,"z":a},"pml_cells":1},"boundary":{"type":"open","padding_m":0.001}});
            let mut settings = json!({"duration_ns": 0.02, "power_outputs": true});
            if by_material {
                settings["dielectric_loss_by_material"] = json!(true);
            }
            ScenePlan::from_request(&scene, None, &settings).unwrap()
        };
        let raw = |frequencies: usize, probes: usize, steps: usize| Outputs {
            port: [0., 0., 0., 0., steps as f64],
            port_dft: (0..frequencies)
                .flat_map(|_| [C { re: 0.5, im: 0. }, C { re: 0.01, im: 0. }, C { re: 1., im: 0. }])
                .collect(),
            history: vec![],
            observer_dft: vec![],
            observer_samples: vec![],
            surface_dft: (0..probes * frequencies)
                .map(|i| C { re: 1e-3 * (1 + i % 7) as f64, im: -2e-4 * (i % 5) as f64 })
                .collect(),
            lumped_dft: vec![],
            copper_state: vec![],
            copper_electric_endpoint: vec![],
            port_electric_endpoint: vec![],
            zero_electric_endpoint: vec![],
            completed_steps: steps,
            solve_counter: 1,
            propagation_wall_s: 0.1,
            propagation_gpu_s: 0.1,
        };
        let host = |plan: &ScenePlan| {
            let prepared = plan.prepare_forward(0).unwrap();
            let probes = prepared.radiation.as_ref().unwrap().indices.len();
            let mut outputs = SceneOutputs::new(plan).unwrap();
            outputs.collect(plan, &prepared, &raw(prepared.frequencies.len(), probes, plan.steps_per_forward()),
                "material-loss", 0.01, 1024).unwrap();
            outputs.forwards[0]["power_response"].clone()
        };
        let device = |plan: &ScenePlan| {
            let prepared = plan.prepare_device_forward(0).unwrap().unwrap();
            let probes = prepared.radiation.as_ref().unwrap().indices.len();
            let mut outputs = SceneOutputs::new(plan).unwrap();
            outputs.collect_device(plan, &prepared, &raw(prepared.frequencies.len(), probes, plan.steps_per_forward()),
                "material-loss", 0.01, 1024).unwrap();
            outputs.forwards[0]["power_response"].clone()
        };

        let (plain, requested) = (plan(false), plan(true));
        let old = host(&plain);
        assert_eq!(old["schema"], "metaclaw.antenna-power-response/1");
        assert!(old.get("dielectric_by_material").is_none());
        assert_eq!(device(&plain), old);

        let new = host(&requested);
        assert_eq!(device(&requested), new);
        assert_eq!(new["schema"], "metaclaw.antenna-power-response/2");
        let split = &new["dielectric_by_material"];
        let ids: Vec<&str> = split["material_ids"].as_array().unwrap().iter()
            .map(|v| v.as_str().unwrap()).collect();
        assert_eq!(ids, ["substrate", "head-tissue", "lossless"]);
        for group in ["raw_spectral", "normalized_power_w"] {
            let total = new[group]["dielectric"].as_array().unwrap();
            assert!(total.iter().any(|v| v.as_f64().unwrap() > 0.));
            for (f, total) in total.iter().enumerate() {
                let total = total.as_f64().unwrap();
                let sum: f64 = ids.iter().map(|id| split[group][id][f].as_f64().unwrap()).sum();
                assert!((sum - total).abs() <= 1e-9 * total, "{group} {f}: {sum} vs {total}");
            }
        }
        // Apart from the schema name and the added block, the response is the old one.
        let mut stripped = new.clone();
        stripped.as_object_mut().unwrap().remove("dielectric_by_material");
        stripped["schema"] = old["schema"].clone();
        assert_eq!(serde_json::to_string(&stripped).unwrap(), serde_json::to_string(&old).unwrap());
    }

    #[test]
    fn port_record_is_opt_in_and_retains_only_completed_samples() {
        let mut plan = duration_plan(true, false);
        let prepared = plan.prepare_forward(0).unwrap();
        let mut raw = duration_raw(&prepared, plan.steps_per_forward());
        raw.history = vec![[0.5, 0.01, 1.]; raw.completed_steps + 3];
        let mut off = SceneOutputs::new(&plan).unwrap();
        off.collect(&plan, &prepared, &raw, "record-test", 0.01, 1024).unwrap();
        let off_path = duration_directory("record-off");
        let old = off.write(&plan, "record-test", &off_path).unwrap();
        assert!(old.get("port_records").is_none());
        assert!(!off_path.join("port-record-f0000.json").exists());

        plan.settings["port_record"] = json!(true);
        let mut on = SceneOutputs::new(&plan).unwrap();
        on.collect(&plan, &prepared, &raw, "record-test", 0.01, 1024).unwrap();
        let on_path = duration_directory("record-on");
        let result = on.write(&plan, "record-test", &on_path).unwrap();
        assert_eq!(result["s11"], old["s11"]);
        assert_eq!(result["impedance_ohm"], old["impedance_ohm"]);
        assert_eq!(result["native_forwards"], old["native_forwards"]);
        let record = metaclaw_harp::port_record::PortRecord::load(
            &on_path.join("port-record-f0000.json")).unwrap();
        assert_eq!(record.samples.len(), raw.completed_steps);
        assert_eq!(record.samples, raw.history[..raw.completed_steps]);
        assert_eq!(record.header["native_run_id"], "record-test-f0000");
        assert_eq!(std::fs::metadata(on_path.join("port-record-f0000.f64le")).unwrap().len(),
            raw.completed_steps as u64 * 24);
        std::fs::remove_dir_all(off_path).unwrap();
        std::fs::remove_dir_all(on_path).unwrap();
    }

    #[test]
    fn durable_result_carries_the_harp_check_block() {
        let plan = duration_plan(true, false);
        let prepared = plan.prepare_forward(0).unwrap();
        let raw = duration_raw(&prepared, plan.steps_per_forward());
        let mut outputs = SceneOutputs::new(&plan).unwrap();
        outputs.collect(&plan, &prepared, &raw, "checks-test", 0.01, 1024).unwrap();
        let path = duration_directory("checks");
        let result = outputs.write(&plan, "checks-test", &path).unwrap();
        let checks = &result["checks"];
        assert_eq!(checks["schema"], metaclaw_harp::application_output::CHECKS_SCHEMA);
        let mut without = result.clone();
        without.as_object_mut().unwrap().remove("checks");
        assert_eq!(*checks, metaclaw_harp::application_output::check_block(&without, plan.forward_count()));
        assert_eq!(*checks, metaclaw_harp::application_output::check_block(&result, plan.forward_count()));
        assert_eq!(checks["duration_convergence"], "not_monitored_fixed_horizon");
        assert_eq!(checks["mesh_convergence"], "not_evaluated");
        assert_eq!(checks["accuracy_qualified"], false);
        let names: Vec<_> = checks["items"].as_array().unwrap().iter().map(|i| i["name"].clone()).collect();
        assert!(names.contains(&json!("passivity_max_abs_s11")) && names.contains(&json!("time_horizon")));
        // The durable file, and therefore the terminal event and DELIVERY, carry it.
        let saved: Value = serde_json::from_slice(&std::fs::read(path.join("RESULT.json")).unwrap()).unwrap();
        assert_eq!(saved["checks"], *checks);
        std::fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn port_record_rejects_nonboolean_settings_and_local_modes() {
        let plan = duration_plan(true, false);
        let mut settings = plan.settings.clone();
        settings["port_record"] = json!("true");
        assert!(ScenePlan::from_request(&plan.scene, Some(&plan.candidate), &settings)
            .err().unwrap().contains("boolean"));
        settings["port_record"] = json!(true);
        settings["harp_mode"] = json!("hybrid");
        assert!(ScenePlan::from_mode_request(&plan.scene, Some(&plan.candidate), &settings)
            .err().unwrap().contains("port_record requires Direct"));
    }

    #[test]
    fn duration_output_requires_the_exact_successful_terminal_report() {
        let plan = duration_plan(true, true);
        let prepared = plan.prepare_forward(0).unwrap();
        let report = duration_report(&plan, &prepared, false);
        let steps = report["actual_steps"].as_u64().unwrap() as usize;
        assert_eq!(report["stop_reason"], "maximum_exhausted");
        assert!(steps < plan.steps_per_forward());
        plan.validate_duration_report(&prepared, Some(&report), steps)
            .unwrap();
        assert!(
            plan.validate_duration_report(&prepared, None, steps)
                .is_err()
        );
        let mut invalid = vec![];
        for key in [
            "failed",
            "actual_steps",
            "max_steps",
            "policy",
            "cost_scope",
        ] {
            let mut changed = report.clone();
            changed[key] = json!("foreign");
            invalid.push(changed);
        }
        let mut changed = report.clone();
        changed["decision_history"][0]["steps"] = json!(steps);
        invalid.push(changed);
        let mut changed = report.clone();
        changed["decision_history"]
            .as_array_mut()
            .unwrap()
            .last_mut()
            .unwrap()["stop"] = json!(false);
        invalid.push(changed);
        let mut changed = report.clone();
        changed["stop_reason"] = json!("sampling_window");
        invalid.push(changed);
        for changed in invalid {
            let mut output = SceneOutputs::new(&plan).unwrap();
            assert!(
                output
                    .collect_with_duration(
                        &plan,
                        &prepared,
                        &duration_raw(&prepared, steps),
                        "test",
                        0.01,
                        1024,
                        Some(&changed)
                    )
                    .is_err()
            );
            assert!(output.forwards.is_empty());
        }
        let fixed = duration_plan(true, false);
        let prepared_fixed = fixed.prepare_forward(0).unwrap();
        assert!(
            fixed
                .validate_duration_report(&prepared_fixed, Some(&report), steps)
                .is_err()
        );
        assert!(
            fixed
                .validate_duration_report(&prepared_fixed, None, steps)
                .is_err()
        );
        fixed
            .validate_duration_report(&prepared_fixed, None, fixed.steps_per_forward())
            .unwrap();
    }

    #[test]
    fn duration_output_publishes_early_stop_and_actual_field_coverage() {
        let plan = duration_plan(true, true);
        let prepared = plan.prepare_forward(0).unwrap();
        let report = duration_report(&plan, &prepared, true);
        let steps = report["actual_steps"].as_u64().unwrap() as usize;
        assert_eq!(report["stop_reason"], "indicators_converged");
        assert!(steps < report["max_steps"].as_u64().unwrap() as usize);
        let mut output = SceneOutputs::new(&plan).unwrap();
        output
            .collect_with_duration(
                &plan,
                &prepared,
                &duration_raw(&prepared, steps),
                "test",
                0.01,
                1024,
                Some(&report),
            )
            .unwrap();
        let path = duration_directory("single");
        let result = output.write(&plan, "test", &path).unwrap();
        assert_eq!(result["automatic_duration"], report);
        assert!(result.get("material_models").is_none());
        assert!(result["native_forwards"][0].get("material_models").is_none());
        assert_eq!(result["native_forwards"][0]["automatic_duration"], report);
        assert_eq!(result["field_observations"]["sample_count"], steps);
        assert_eq!(
            result["field_observations"]["metadata"]["coverage"]["observed_min"],
            steps
        );
        assert_eq!(
            result["field_observations"]["metadata"]["coverage"]["observed_max"],
            steps
        );
        std::fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn duration_output_keeps_independent_frequency_forward_horizons() {
        let plan = duration_plan(false, true);
        assert!(plan.forward_count() > 1);
        let mut output = SceneOutputs::new(&plan).unwrap();
        let mut reports = vec![];
        let mut observed = vec![0; output.observed.len()];
        for index in 0..plan.forward_count() {
            let prepared = plan.prepare_forward(index).unwrap();
            let report = duration_report(&plan, &prepared, index == 0);
            let steps = report["actual_steps"].as_u64().unwrap() as usize;
            for (slot, frequency) in observed.iter_mut().zip(&output.observed) {
                if prepared.observer_frequencies.contains(frequency) {
                    *slot = steps;
                }
            }
            output
                .collect_with_duration(
                    &plan,
                    &prepared,
                    &duration_raw(&prepared, steps),
                    "test",
                    0.01,
                    1024,
                    Some(&report),
                )
                .unwrap();
            reports.push(report);
        }
        assert!(observed.iter().min() != observed.iter().max());
        let path = duration_directory("multi");
        let result = output.write(&plan, "test", &path).unwrap();
        assert_eq!(result["automatic_duration"]["per_forward"], json!(reports));
        assert_eq!(
            result["field_observations"]["sample_count"],
            json!(observed)
        );
        assert_eq!(
            result["field_observations"]["metadata"]["coverage"]["samples_per_frequency"],
            json!(observed)
        );
        assert_eq!(
            result["field_observations"]["metadata"]["coverage"]["frequencies_hz"],
            plan.field_request().unwrap()["frequencies_hz"]
        );
        std::fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn default_loss_tangent_publishes_one_forward_and_material_model() {
        let mut request: Value =
            serde_json::from_str(include_str!("../examples/support/scene_mode_fixture.json"))
                .unwrap();
        request["settings"]["harp_mode"] = json!("direct");
        request["settings"].as_object_mut().unwrap().remove("native_response");
        let plan = ScenePlan::from_request(
            &request["scene"], request.get("candidate"), &request["settings"]
        ).unwrap();
        assert_eq!(plan.forward_count(), 1);
        let prepared = plan.prepare_forward(0).unwrap();
        let mut output = SceneOutputs::new(&plan).unwrap();
        output.collect(&plan, &prepared, &duration_raw(&prepared, plan.steps_per_forward()),
            "default-model", 0.01, 1024).unwrap();
        let path = duration_directory("default-model");
        let result = output.write(&plan, "default-model", &path).unwrap();
        assert_eq!(result["s11"].as_array().unwrap().len(), plan.frequencies().len());
        assert_eq!(result["native_forwards"].as_array().unwrap().len(), 1);
        assert_eq!(result["material_models"][0]["used_model"], "djordjevic_sarkar");
        assert!(result.get("notes").is_none());
        assert_eq!(result["native_forwards"][0]["material_models"], result["material_models"]);
        let saved: Value = serde_json::from_slice(&std::fs::read(path.join("RESULT.json")).unwrap()).unwrap();
        assert_eq!(saved["material_models"], result["material_models"]);
        std::fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn thin_edge_loss_tangent_publishes_the_fallback_note() {
        let mut request: Value =
            serde_json::from_str(include_str!("../examples/support/scene_mode_fixture.json"))
                .unwrap();
        request["settings"]["harp_mode"] = json!("direct");
        request["settings"].as_object_mut().unwrap().remove("native_response");
        request["settings"]["dt_scale"] = json!(0.1);
        request["settings"]["thin_conductor_edges"] =
            json!({"method":"singular_hodge_v1","radius_m":0.0015});
        let plan = ScenePlan::from_request(
            &request["scene"], request.get("candidate"), &request["settings"]
        ).unwrap();
        assert_eq!(plan.forward_count(), plan.frequencies().len());
        assert!(plan.forward_count() > 1);
        let mut output = SceneOutputs::new(&plan).unwrap();
        for index in 0..plan.forward_count() {
            let prepared = plan.prepare_forward(index).unwrap();
            output.collect(&plan, &prepared, &duration_raw(&prepared, plan.steps_per_forward()),
                "thin-default", 0.01, 1024).unwrap();
        }
        let path = duration_directory("thin-default");
        let result = output.write(&plan, "thin-default", &path).unwrap();
        let saved: Value = serde_json::from_slice(&std::fs::read(path.join("RESULT.json")).unwrap()).unwrap();
        assert_eq!(saved["notes"], json!(["Thin-edge correction uses one solve per frequency for loss-tangent materials."]));
        assert_eq!(result["notes"], saved["notes"]);
        assert_eq!(result["material_models"][0]["used_model"], "per_frequency");
        std::fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn scene_spectral_products_and_port_history_publish_independent_files() {
        let scene: Value = serde_json::from_str(include_str!(
            "../../metaclaw-harp/tests/fixtures/scene_spectral/dipole.json"
        )).unwrap();
        let settings = json!({"duration_ns":0.02,"harp_mode":"direct","port_record":true,
            "field_export":{"frequencies_hz":[0.9e9,1e9,1.1e9],"max_bytes":1048576,
                "bounds_m":[-0.006,-0.004,-0.008,-0.006,0.008,0.008],"components":["Ex","Hy"]}});
        let plan = ScenePlan::from_request(&scene, None, &settings).unwrap();
        let prepared = plan.prepare_forward(0).unwrap();
        let mut raw = duration_raw(&prepared, plan.steps_per_forward());
        raw.history = vec![[0.5, 0.01, 1.]; plan.steps_per_forward()];
        let mut output = SceneOutputs::new(&plan).unwrap();
        output.collect(&plan, &prepared, &raw, "spectral-and-record", 0.01, 1024).unwrap();
        let path = duration_directory("spectral-and-record");
        let result = output.write(&plan, "spectral-and-record", &path).unwrap();
        assert!(path.join(result["port_records"][0]["header_file"].as_str().unwrap()).is_file());
        let fields = &result["spectral_products"]["fields_and_currents"];
        assert!(path.join(fields["header_file"].as_str().unwrap()).is_file());
        assert!(path.join(fields["binary_file"].as_str().unwrap()).is_file());
        assert_eq!(result["s11"], json!([[0.,0.],[0.,0.],[0.,0.]]));
        std::fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn mode_metadata_is_present_in_first_exclusive_durable_write() {
        let request: Value =
            serde_json::from_str(include_str!("../examples/support/scene_mode_fixture.json"))
                .unwrap();
        let (plan, _) = ScenePlan::from_mode_request(
            &request["scene"],
            request.get("candidate"),
            &request["settings"],
        )
        .unwrap();
        let path = std::env::temp_dir().join(format!("metaclaw-mode-write-{}", std::process::id()));
        std::fs::create_dir(&path).unwrap();
        let mut output = SceneOutputs::new(&plan).unwrap();
        for index in 0..plan.forward_count() {
            let prepared = plan.prepare_forward(index).unwrap();
            let raw = Outputs {
                port: [0., 0., 0., 0., plan.steps_per_forward() as f64],
                port_dft: vec![
                    C { re: 0.5, im: 0. },
                    C { re: 0.01, im: 0. },
                    C { re: 1., im: 0. },
                ],
                history: vec![],
                observer_dft: vec![C { re: 1e-5, im: 0. }; 6 * prepared.observer_frequencies.len()],
                observer_samples: vec![
                    plan.steps_per_forward() as u64;
                    if prepared.observer.is_some() { 6 } else { 0 }
                ],
                surface_dft: vec![],
                lumped_dft: vec![],
                copper_state: vec![],
                copper_electric_endpoint: vec![],
                port_electric_endpoint: vec![],
                zero_electric_endpoint: vec![],
                completed_steps: plan.steps_per_forward(),
                solve_counter: 1,
                propagation_wall_s: 0.1,
                propagation_gpu_s: 0.1,
            };
            output
                .collect(&plan, &prepared, &raw, "test", 0.01, 1024)
                .unwrap();
            output
                .annotate_last_mode(
                    "hybrid_response",
                    &json!({"scope":"synthetic IO regression"}),
                )
                .unwrap();
        }
        let metadata = json!({"qualification_reused":false,"executed":"hybrid_response","fresh_production_state":true});
        let result = output
            .write_with_mode_metadata(&plan, "test", &path, Some(&metadata))
            .unwrap();
        assert_eq!(result["mode_plan"], metadata);
        assert_eq!(
            result["evidence"]["reference_formulation"],
            "harp_v1-owned-antenna-yee-cpml-midpoint/20"
        );
        assert_eq!(result["evidence"]["accuracy_qualified"], false);
        assert_eq!(result["material_models"], plan.resource()["material_models"]);
        assert!(result["native_forwards"].as_array().unwrap().iter().all(|forward|
            forward["material_models"] == plan.resource()["material_models"]));
        assert_eq!(result["evidence"]["actual_mode"], "hybrid_response");
        assert!(result.get("automatic_duration").is_none());
        assert!(
            result["native_forwards"]
                .as_array()
                .unwrap()
                .iter()
                .all(|f| f.get("automatic_duration").is_none())
        );
        assert_eq!(
            result["field_observations"]["sample_count"],
            plan.steps_per_forward()
        );
        assert!(
            result["field_observations"]["metadata"]["coverage"]
                .get("samples_per_frequency")
                .is_none()
        );
        let bytes = std::fs::read(path.join("RESULT.json")).unwrap();
        assert_eq!(serde_json::from_slice::<Value>(&bytes).unwrap(), result);
        assert!(
            output
                .write_with_mode_metadata(&plan, "test", &path, Some(&metadata))
                .is_err()
        );
        assert_eq!(std::fs::read(path.join("RESULT.json")).unwrap(), bytes);
        std::fs::remove_dir_all(path).unwrap();
    }
}
