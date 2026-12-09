//! Production Rust physical preparation, native propagation and complete output.
//! A resident evaluator owns its arrays/context; edits are absolute physical inputs.
use crate::{
    artifact::{Npz, write_json},
    harp::CudaDirect,
};
use metaclaw_harp::{
    compiled::PreparedPhysical,
    observe::Complex64 as C,
    output::{self, FluxTerm},
};
use serde_json::{Value, json};
use std::{
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};
pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

fn nums(v: &Value) -> Result<Vec<f64>> {
    v.as_array()
        .ok_or("array missing")?
        .iter()
        .map(|x| {
            x.as_f64()
                .filter(|v| v.is_finite())
                .ok_or_else(|| "finite number required".into())
        })
        .collect()
}
fn strings(v: &Value) -> Result<Vec<String>> {
    v.as_array()
        .ok_or("string array missing")?
        .iter()
        .map(|x| {
            x.as_str()
                .map(str::to_string)
                .ok_or_else(|| "string required".into())
        })
        .collect()
}
fn flat(v: &Value) -> Result<Vec<f64>> {
    let mut out = Vec::new();
    for row in v.as_array().ok_or("matrix missing")? {
        out.extend(nums(row)?);
    }
    Ok(out)
}
fn scalar(n: &mut Npz, k: &str, v: f64) -> Result<()> {
    n.f64(k, &[1], &[v])?;
    Ok(())
}

pub struct NativePatch {
    model: Value,
    prepared: PreparedPhysical,
    solver: CudaDirect,
    pub preparation_s: f64,
    pub evaluations: u64,
}
impl NativePatch {
    pub fn new(model: Value, ptx: &str, device: i32) -> Result<Self> {
        let start = Instant::now();
        if model["steps"] != 23766
            || model["scene"]["frequencies_hz"] != json!([60e9])
            || model["constitutive"]["order"] != 12
        {
            return Err("Frozen patch frequency/steps/poles required".into());
        }
        let prepared = PreparedPhysical::from_model_json(&model)
            .map_err(|e| format!("physical preparation: {e:?}"))?;
        if prepared.observer.magnetic.len() != 5038 * 6 || prepared.power.boxes.len() != 1 {
            return Err("Frozen output scope differs".into());
        }
        let solver = CudaDirect::new(prepared.config(), ptx, device)?;
        Ok(Self {
            model,
            prepared,
            solver,
            preparation_s: start.elapsed().as_secs_f64(),
            evaluations: 0,
        })
    }
    pub fn model(&self) -> &Value {
        &self.model
    }
    pub fn close(self) -> Result<()> {
        self.solver.close()?;
        Ok(())
    }
    pub fn evaluate(
        &mut self,
        out: &Path,
        run_id: &str,
        cancel: &AtomicBool,
        mut progress: impl FnMut(usize),
    ) -> Result<Value> {
        let request = Instant::now();
        if out.exists() {
            return Err("Output must be a new directory".into());
        }
        std::fs::create_dir(out)?;
        write_json(&out.join("case.json"), &self.model)?;
        self.solver.reset()?;
        let reset_s = request.elapsed().as_secs_f64();
        progress(0);
        let mut completed = 0;
        while completed < 23766 {
            if cancel.load(Ordering::Acquire) {
                // Each prior block returned only after its explicit CUDA fence.
                self.solver.reset()?;
                let r = json!({"status":"cancelled","native_run_id":run_id,"completed_steps_before_reset":completed,"gpu_fence_verified":true,"dynamic_state_reset":true,"fresh_solve_performed":completed>0});
                write_json(&out.join("CANCELLED.json"), &r)?;
                return Ok(r);
            }
            let block = (23766 - completed).min(256);
            self.solver.advance(block)?;
            completed += block;
            progress(completed);
        }
        let extraction = Instant::now();
        self.solver.verify_finite()?;
        let o = self.solver.outputs()?;
        if o.completed_steps != 23766
            || o.port[4] != 23766.
            || o.observer_samples.iter().any(|n| *n != 23766)
        {
            return Err("Native completion/sample counters differ".into());
        }
        let rf = output::rf(o.port_dft[0], o.port_dft[1], o.port_dft[2], 50.)
            .map_err(|e| format!("RF {e:?}"))?;
        let fields = output::normalize_fields(
            &o.observer_dft,
            &o.observer_samples,
            23766,
            rf.incident_spectrum,
        )
        .map_err(|e| format!("field {e:?}"))?;
        let p = &self.prepared;
        let power = &p.power;
        let terms: Vec<_> = power.boxes[0]
            .terms
            .iter()
            .map(|t| FluxTerm {
                e: t[0] as usize,
                h0: t[1] as usize,
                h1: t[2] as usize,
                w0: t[3],
                w1: t[4],
                area: t[5],
            })
            .collect();
        let prad =
            output::closed_flux(&o.surface_dft, &terms).map_err(|e| format!("radiation {e:?}"))?;
        let losses: Vec<_> = power
            .loss_indices
            .iter()
            .map(|i| p.mesh.dielectric_loss[*i])
            .collect();
        let pdiel =
            output::volume_loss(&o.surface_dft[power.loss_start..power.skin_start], &losses)
                .map_err(|e| format!("dielectric {e:?}"))?;
        let poles = nums(&self.model["constitutive"]["poles_per_s"])?;
        let residues = nums(&self.model["constitutive"]["residues_siemens_per_s"])?;
        let cu = output::copper_spectrum(
            &o.surface_dft[power.skin_start..power.mode_start],
            &o.copper_electric_endpoint,
            &o.copper_state,
            &p.copper.alpha,
            &p.copper.beta,
            &p.copper.coupling,
            &poles,
            60e9,
            p.dt,
            23766,
        )
        .map_err(|e| format!("copper {e:?}"))?;
        let powers = output::normalized_powers(&rf, prad, cu.completed_power, pdiel)
            .map_err(|e| format!("power {e:?}"))?;
        let contract = &self.model["output_contract"];
        let points = flat(&contract["points_m"])?;
        let weights = nums(&contract["weights_m2"])?;
        let regions = strings(&contract["region_ids"])?;
        let point_ids = strings(&contract["point_ids"])?;
        if points.len() != 5038 * 3
            || weights.len() != 5038
            || regions.len() != 5038
            || point_ids.len() != 5038
        {
            return Err("Output roster differs".into());
        }
        let mut payload = Npz::create(&out.join("payload.npz"))?;
        for key in [
            "physics_id",
            "design_id",
            "source_id",
            "output_contract_id",
            "normalization_id",
            "phasor",
            "field_amplitude",
            "component_order",
        ] {
            payload.strings(
                key,
                &[],
                &[contract[key]
                    .as_str()
                    .ok_or("identity missing")?
                    .to_string()],
            )?;
        }
        for k in [
            "frequencies_hz",
            "field_frequencies_hz",
            "power_frequencies_hz",
        ] {
            scalar(&mut payload, k, 60e9)?;
        }
        payload.complex("s11", &[1], &[rf.s11])?;
        payload.complex("zin", &[1], &[rf.zin])?;
        for (name, start) in [("E", 0), ("H", 3)] {
            let v: Vec<_> = fields
                .as_chunks::<6>()
                .0
                .iter()
                .flat_map(|p| p[start..start + 3].iter().copied())
                .collect();
            payload.complex(name, &[1, 5038, 3], &v)?;
        }
        payload.f64("points_m", &[5038, 3], &points)?;
        payload.f64("weights_m2", &[5038], &weights)?;
        payload.strings("region_ids", &[5038], &regions)?;
        payload.strings("point_ids", &[5038], &point_ids)?;
        for (k, v) in [
            ("pinc", powers.incident),
            ("pacc", powers.accepted),
            ("prad", powers.radiation),
            ("pcu", powers.copper),
            ("pdiel", powers.dielectric),
            (
                "source_law_relative_residual",
                rf.source_law_relative_residual,
            ),
        ] {
            scalar(&mut payload, k, v)?;
        }
        payload.complex("incident_spectrum", &[1], &[rf.incident_spectrum])?;
        payload.finish()?;
        // Preserve the raw field and independent power reconstruction outputs.
        let mut native = Npz::create(&out.join("native.npz"))?;
        for k in ["frequencies_hz", "field_frequencies_hz"] {
            scalar(&mut native, k, 60e9)?;
        }
        for (k, v) in [
            ("s11", rf.s11),
            ("impedance_ohm", rf.zin),
            ("voltage", o.port_dft[0]),
            ("current", o.port_dft[1]),
            ("source_voltage", o.port_dft[2]),
        ] {
            native.complex(k, &[1], &[v])?;
        }
        native.complex("field_raw_dft", &[5038, 6, 1], &o.observer_dft)?;
        native.f64("field_points_m", &[5038, 3], &points)?;
        native.ids(
            "field_sample_counts",
            &[5038, 6],
            &o.observer_samples
                .iter()
                .map(|x| *x as usize)
                .collect::<Vec<_>>(),
        )?;
        native.complex(
            "surface_field_dft",
            &[o.surface_dft.len(), 1],
            &o.surface_dft,
        )?;
        native.f64(
            "surface_bounds_m",
            &[3, 2],
            &power.boxes[0]
                .bounds
                .iter()
                .flatten()
                .copied()
                .collect::<Vec<_>>(),
        )?;
        let nc = p.surface.indices.len();
        native.complex("copper_auxiliary_state_dft", &[nc, 12, 1], &cu.truncated)?;
        native.complex(
            "copper_auxiliary_completed_dft",
            &[nc, 12, 1],
            &cu.completed,
        )?;
        native.f64("copper_auxiliary_endpoint", &[nc, 12], &o.copper_state)?;
        native.complex(
            "copper_surface_electric_dft",
            &[nc, 1],
            &o.surface_dft[power.skin_start..power.mode_start],
        )?;
        native.f32(
            "copper_surface_electric_endpoint",
            &[nc],
            &o.copper_electric_endpoint,
        )?;
        native.f64("copper_fit_poles_per_s", &[12], &poles)?;
        native.f64("copper_fit_residues_siemens_per_s", &[12], &residues)?;
        native.f64("copper_surface_area_m2", &[nc], &p.surface.areas)?;
        native.f64(
            "copper_surface_area_over_mass",
            &[nc],
            &p.surface.area_over_mass,
        )?;
        let midpoint_truncated: f64 = cu
            .midpoint_truncated
            .as_chunks::<12>()
            .0
            .iter()
            .map(|x| {
                x.iter()
                    .zip(&poles)
                    .map(|(q, p)| 0.5 * p * (q.re * q.re + q.im * q.im))
                    .sum::<f64>()
            })
            .sum();
        for (k, v) in [
            ("radiated_power_spectral", prad),
            ("accepted_power_spectral", rf.accepted_spectral),
            ("incident_power_spectral", rf.incident_spectral),
            ("copper_power_spectral", cu.completed_power),
            ("dielectric_power_spectral", pdiel),
            ("prad_over_pinc", powers.radiation),
            ("pcu_over_pinc", powers.copper),
            ("pdiel_over_pinc", powers.dielectric),
            ("power_balance_fraction_incident", powers.closure),
            ("copper_power_truncated_spectral", cu.truncated_power),
            (
                "copper_power_midpoint_truncated_spectral",
                midpoint_truncated,
            ),
            (
                "copper_power_midpoint_completed_spectral",
                cu.midpoint_completed_power,
            ),
            (
                "copper_auxiliary_tail_relative_indicator",
                cu.tail_relative_indicator,
            ),
            (
                "copper_physical_vs_midpoint_relative_indicator",
                1. - (std::f64::consts::PI * 60e9 * p.dt).cos().powi(2),
            ),
        ] {
            scalar(&mut native, k, v)?;
        }
        let angle = -std::f64::consts::TAU * 60e9 * (23766.5) * p.dt;
        let cosine = (std::f64::consts::PI * 60e9 * p.dt).cos();
        for (name, raw, endpoint, ids) in [
            (
                "mode",
                &o.surface_dft[power.mode_start..power.zero_start],
                &o.port_electric_endpoint,
                &p.port.indices,
            ),
            (
                "zero",
                &o.surface_dft[power.zero_start..],
                &o.zero_electric_endpoint,
                &p.port.zero_indices,
            ),
        ] {
            native.ids(&format!("port_{name}_indices"), &[ids.len()], ids)?;
            native.complex(&format!("port_{name}_electric_dft"), &[ids.len(), 1], raw)?;
            let mid: Vec<_> = raw
                .iter()
                .zip(endpoint)
                .map(|(x, e)| C {
                    re: cosine * x.re - 0.5 * p.dt * e * angle.cos(),
                    im: cosine * x.im - 0.5 * p.dt * e * angle.sin(),
                })
                .collect();
            native.complex(
                &format!("port_{name}_midpoint_energy_dft"),
                &[ids.len(), 1],
                &mid,
            )?;
            native.f32(
                &format!("port_{name}_electric_endpoint"),
                &[ids.len()],
                endpoint,
            )?;
        }
        native.f64("port_mode_u", &[p.port.u.len()], &p.port.u)?;
        let dot: f64 = p
            .port
            .u
            .iter()
            .zip(&o.port_electric_endpoint)
            .map(|(u, e)| u * e)
            .sum();
        let unorm: f64 = p.port.u.iter().map(|u| u * u).sum();
        let ortho: f64 = p
            .port
            .u
            .iter()
            .zip(&o.port_electric_endpoint)
            .map(|(u, e)| (e - u * dot / unorm).powi(2))
            .sum();
        let peak = o.history.iter().map(|h| h[0].abs()).fold(0., f64::max);
        scalar(
            &mut native,
            "port_mode_orthogonal_endpoint_energy_j",
            0.5 * ortho,
        )?;
        scalar(
            &mut native,
            "port_mode_orthogonal_endpoint_over_peak",
            ortho.sqrt() / (unorm.sqrt() * peak).max(1e-300),
        )?;
        native.finish()?;
        self.evaluations += 1;
        let result = json!({"schema":"metaclaw.rust-native-patch/1","status":"completed","native_run_id":run_id,"design_id":contract["design_id"],"native_steps":23766,"dt":p.dt,"field_points":5038,
            "solve_counter":o.solve_counter,"session_evaluation_count":self.evaluations,"dynamic_state_reset":true,"gpu_fence_verified":true,"full_dynamic_state_finite":true,
            "s11":[rf.s11.re,rf.s11.im],"zin":[rf.zin.re,rf.zin.im],"powers":{"pinc":1.,"pacc":powers.accepted,"prad":powers.radiation,"pcu":powers.copper,"pdiel":powers.dielectric,"closure":powers.closure},
            "reset_and_case_save_s":reset_s,"propagation_wall_s":o.propagation_wall_s,"cuda_event_s":o.propagation_gpu_s,"extraction_transfer_save_s":extraction.elapsed().as_secs_f64(),"evaluation_before_receipt_s":request.elapsed().as_secs_f64(),
            "fresh_solve_performed":true,"resident_preparation_retained":true,"per_request_resources_released":true,
            "implementation":"Rust physical preparation, Rust NVPTX kernels, Rust output extraction; no Python numerical imports",
            "artifacts":{"payload":"payload.npz","native":"native.npz","case":"case.json","receipt":"RESULT.json"},"independent_reference_qualification":"UNRESOLVED"});
        write_json(&out.join("RESULT.json"), &result)?;
        Ok(result)
    }
}
