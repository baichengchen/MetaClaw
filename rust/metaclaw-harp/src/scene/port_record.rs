//! Bind a stored port history to the admitted scene/operator and its clocks.
use super::{Result, ScenePlan};
use serde_json::{Value, json};

impl ScenePlan {
    pub fn port_record_header(
        &self,
        forward_index: usize,
        completed_steps: usize,
        native_run_id: &str,
        automatic_duration: Option<&Value>,
    ) -> Result<Value> {
        if forward_index >= self.forward_count()
            || completed_steps == 0
            || completed_steps > self.steps
            || native_run_id.is_empty()
        {
            return Err("port record does not identify a completed admitted forward".into());
        }
        let maximum_cell_m = self
            .axes
            .iter()
            .flat_map(|axis| axis.windows(2))
            .map(|pair| pair[1] - pair[0])
            .fold(0_f64, f64::max);
        let maximum_epsilon_r = self
            .materials
            .iter()
            .flat_map(|material| material.epsilon_r)
            .fold(1_f64, f64::max);
        let maximum_mu_r = self
            .materials
            .iter()
            .flat_map(|material| material.mu_r)
            .fold(1_f64, f64::max);
        let maximum_refractive_index = (maximum_epsilon_r * maximum_mu_r).sqrt();
        let maximum_frequency_hz = crate::cpml_admission::speed_of_light()
            / (16. * maximum_cell_m * maximum_refractive_index);
        if !maximum_frequency_hz.is_finite() || maximum_frequency_hz <= 0. {
            return Err("port record lacks a finite mesh frequency bound".into());
        }
        let source = self.source;
        let operator_band = self
            .copper_options
            .as_ref()
            .map(crate::surface_copper::SurfaceOptions::from_json)
            .transpose()
            .map_err(|e| e.to_string())?
            .map(|options| options.fit_band_hz);
        Ok(json!({
            "schema":crate::port_record::SCHEMA,
            "native_run_id":native_run_id,
            "forward_index":forward_index,
            "scene_ref":{"id":self.scene["id"],"revision":self.scene["revision"]},
            "candidate":self.candidate,
            "numerical_settings":self.settings,
            "resolved_settings":self.effective_settings(),
            "original_frequencies_hz":if self.sampled_loss {vec![self.frequencies[forward_index]]}else{self.frequencies.clone()},
            "valid_only_frequency_hz":if self.sampled_loss {Some(self.frequencies[forward_index])}else{None},
            "material_scope":if self.sampled_loss {"frequency-specific conductivity; not broadband transient loss tangent"}else{"nondispersive conductivity"},
            "operator_band_hz":operator_band,
            "dt_seconds":self.dt,"decimation":1,"completed_steps":completed_steps,"planned_steps":self.steps,
            "reference_ohm":50.,
            "voltage_phase":if self.distributed {"distributed_integer_step"}else{"half_step"},
            "sample_times":{
                "voltage_seconds":if self.distributed {"(n + 1) * dt_seconds"}else{"(n + 0.5) * dt_seconds"},
                "current_seconds":"(n + 0.5) * dt_seconds",
                "source_seconds":"(n + 0.5) * dt_seconds",
                "n":"zero-based recorded step; decimation is one",
                "distributed_voltage_dft_phase":"-TAU * f * ((n + 0.5) * dt_seconds) - PI * f * dt_seconds",
                "distributed_voltage_multiply_order":"(value * phase) * dt_seconds",
                "other_multiply_order":"value * (phase * dt_seconds)"
            },
            "source_pulse":{"kind":"gaussian_modulated_cosine","amplitude_v":source.amplitude,
                "phase_rad":source.phase,"frequency_hz":source.frequency_hz,"width_hz":source.width_hz,
                "sigma_seconds":1. / (core::f64::consts::TAU * source.width_hz),"center_sigma":6.},
            "mesh":{"minimum_cells_per_wavelength":16.,"maximum_cell_m":maximum_cell_m,
                "maximum_epsilon_r":maximum_epsilon_r,"maximum_mu_r":maximum_mu_r,
                "maximum_refractive_index":maximum_refractive_index,"maximum_frequency_hz":maximum_frequency_hz,
                "rule":"CPML exterior admission's 16-cell vacuum rule conservatively extended to the largest cell and largest material index in the entire scene"},
            "effective_cpml":self.cpml_effective,
            "automatic_duration":automatic_duration,
            "source_spectral_floor_db":crate::port_record::SOURCE_FLOOR_DB,
            "accuracy_qualified":false
        }))
    }
}
