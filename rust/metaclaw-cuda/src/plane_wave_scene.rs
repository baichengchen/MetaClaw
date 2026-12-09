//! Opt-in antenna scene execution for a broadband incident field.
//! The receiver remains terminated; an open-circuit voltage requires an
//! independently known antenna impedance and is not inferred here.
use crate::plane_wave::{CudaPlane, ReceivedOutput};
use metaclaw_harp::{
    physical::{EPS0, MU0},
    plane_wave::PreparedPulse,
    scene::ScenePlan,
};
use serde_json::{Value, json};
use std::{
    fmt,
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};

#[derive(Debug)]
pub struct PlaneSceneError {
    pub message: String,
    pub cleanup_verified: bool,
}
impl fmt::Display for PlaneSceneError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}
impl std::error::Error for PlaneSceneError {}
fn rejected(message: impl Into<String>) -> PlaneSceneError {
    PlaneSceneError {
        message: message.into(),
        cleanup_verified: true,
    }
}

/// Reference DFT at the declared phase origin, at the same midpoint clock
/// and over exactly the completed window as the passive terminal spectra.
/// A finite spectral packet is used as declared, with no infinite-Gaussian
/// or Fourier-bin orthogonality assumption.
pub fn incident_spectrum(
    pulse: &PreparedPulse,
    frequencies: &[f64],
    steps: usize,
) -> Vec<[[f64; 2]; 3]> {
    incident_spectrum_at(pulse, frequencies, steps, pulse.spec.phase_origin_m, 0.5)
}

pub fn incident_spectrum_at(
    pulse: &PreparedPulse,
    frequencies: &[f64],
    steps: usize,
    origin: [f64; 3],
    clock_offset: f64,
) -> Vec<[[f64; 2]; 3]> {
    let mut out = vec![[[0.; 2]; 3]; frequencies.len()];
    // Each real mode contains both frequency signs. Sum the exact finite
    // geometric series instead of reconstructing every time sample again.
    for (&frequency, spectrum) in frequencies.iter().zip(&mut out) {
        let omega = std::f64::consts::TAU * frequency;
        for mode in &pulse.modes {
            let plus = clock_sum(
                (omega + mode.omega_rad_s) * pulse.dt_s,
                pulse.dt_s,
                steps,
                clock_offset,
            );
            let minus = clock_sum(
                (omega - mode.omega_rad_s) * pulse.dt_s,
                pulse.dt_s,
                steps,
                clock_offset,
            );
            for q in 0..3 {
                let a = mode.electric[q] * mode.phase_at(origin, pulse.spec.phase_origin_m);
                spectrum[q][0] +=
                    0.5 * (a.re * plus[0] - a.im * plus[1] + a.re * minus[0] + a.im * minus[1]);
                spectrum[q][1] +=
                    0.5 * (a.re * plus[1] + a.im * plus[0] + a.re * minus[1] - a.im * minus[0]);
            }
        }
    }
    out
}

fn clock_sum(omega_dt: f64, dt: f64, count: usize, offset: f64) -> [f64; 2] {
    let theta =
        (omega_dt + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI;
    let sinc = |x: f64| {
        if x.abs() < 1e-4 {
            1. - x * x / 6. + x.powi(4) / 120.
        } else {
            x.sin() / x
        }
    };
    let amplitude = dt * count as f64 * sinc(count as f64 * theta / 2.) / sinc(theta / 2.);
    let phase = -offset * omega_dt - 0.5 * count.saturating_sub(1) as f64 * theta;
    [amplitude * phase.cos(), amplitude * phase.sin()]
}

fn norm2(z: [f64; 2]) -> f64 {
    z[0] * z[0] + z[1] * z[1]
}
fn received_spectra(
    received: Vec<ReceivedOutput>,
    incident: &[[[f64; 2]; 3]],
) -> Result<Vec<Value>, String> {
    let intensities: Vec<f64> = incident
        .iter()
        .map(|e| e.iter().map(|&z| norm2(z)).sum())
        .collect();
    let eta = (MU0 / EPS0).sqrt();
    received.into_iter().map(|port| {
        if port.voltage_dft.len() != incident.len() || port.current_into_load_dft.len() != incident.len()
            || !port.reference_ohms.is_finite() || port.reference_ohms <= 0. {
            return Err("Plane-wave receive spectrum does not match the admitted frequency roster".into());
        }
        let mut aperture = Vec::with_capacity(incident.len());
        let mut valid = Vec::with_capacity(incident.len());
        let mut energy = Vec::with_capacity(incident.len());
        for (i, &v) in port.voltage_dft.iter().enumerate() {
            let v2 = norm2(v);
            let value = 2. * v2 / port.reference_ohms;
            if !value.is_finite() || !intensities[i].is_finite()
                || port.current_into_load_dft[i].iter().any(|x| !x.is_finite()) {
                return Err("Plane-wave receive extraction is nonfinite".into());
            }
            energy.push(value);
            let is_valid = intensities[i] > 0.;
            valid.push(is_valid);
            let area = if is_valid { Some(eta * v2 / (port.reference_ohms * intensities[i])) } else { None };
            if area.is_some_and(|x| !x.is_finite()) { return Err("Plane-wave receive aperture is nonfinite".into()); }
            aperture.push(area);
        }
        Ok(json!({"port_id":port.id,"reference_load_ohm":port.reference_ohms,
            "voltage_dft_v_s":port.voltage_dft,"current_into_load_dft_a_s":port.current_into_load_dft,
            "load_energy_spectral_density_j_per_hz":energy,"receive_aperture_m2":aperture,
            "normalization_valid":valid,
            "aperture_scope":"finite-window terminated-load response divided by incident spectral irradiance at phase_origin_m; physical and window convergence not established"}))
    }).collect()
}

/// One explicitly owned CUDA run, with cleanup on successful, failed and
/// cancelled paths. The caller retains its aggregate deadline and publication
/// transaction. No CPU fallback and no existing terminal executor is selected.
pub fn run(
    plan: &ScenePlan,
    ptx: &str,
    device: i32,
    cap: usize,
    cancel: &AtomicBool,
    deadline: Instant,
) -> Result<Value, PlaneSceneError> {
    let start = Instant::now();
    let (prepared, scattering) = plan
        .prepare_plane_wave_with_scattering()
        .map_err(rejected)?;
    let steps = plan.steps_per_forward();
    if cancel.load(Ordering::Acquire) || Instant::now() >= deadline {
        return Ok(
            json!({"schema":"metaclaw.harp-plane-wave-result/1","status":"cancelled",
            "completed_steps_total":0,"fresh_solve_performed":false,"gpu_fence_verified":true,
            "owned_resources_released":true,"reason":"cancelled_before_cuda_preparation"}),
        );
    }
    let mut native = CudaPlane::new(&prepared, steps, ptx, device, cap).map_err(|e| {
        // CudaPlane::new explicitly closes a partially constructed arena; a
        // failed close has CleanupFailed instead of the original error.
        PlaneSceneError {
            cleanup_verified: e.code != metaclaw_contracts::ErrorCode::CleanupFailed,
            message: e.to_string(),
        }
    })?;
    let preparation_s = start.elapsed().as_secs_f64();
    let work = (|| -> Result<Value, String> {
        while native.completed_steps() < steps {
            let count = (steps - native.completed_steps()).min(4096);
            native
                .advance(count, || {
                    cancel.load(Ordering::Acquire) || Instant::now() >= deadline
                })
                .map_err(|e| e.to_string())?;
            if cancel.load(Ordering::Acquire) || Instant::now() >= deadline {
                break;
            }
        }
        let completed = native.completed_steps();
        let (wall_s, gpu_s) = native.timings_s();
        if completed != steps || cancel.load(Ordering::Acquire) || Instant::now() >= deadline {
            return Ok(
                json!({"schema":"metaclaw.harp-plane-wave-result/1","status":"cancelled",
                "completed_steps_total":completed,"fresh_solve_performed":completed>0,
                "gpu_fence_verified":true,"reason":if cancel.load(Ordering::Acquire){"owner_cancel"}else{"aggregate_deadline"},
                "timings_s":{"preparation":preparation_s,"propagation_wall":wall_s,"propagation_gpu":gpu_s}}),
            );
        }
        let incident = incident_spectrum(&prepared.pulse, &prepared.frequencies_hz, completed);
        let receive = received_spectra(native.received().map_err(|e| e.to_string())?, &incident)?;
        let timing = prepared.timing;
        let leakage = native
            .leakage_peak()
            .map_err(|e| e.to_string())?
            .map(|peak| 3f64.sqrt() * peak / prepared.pulse.spec.electric_peak_v_m);
        let mut result = json!({"schema":"metaclaw.harp-plane-wave-result/1","status":"completed",
            "excitation":plan.scene["excitation"],"actual_mode":"direct","actual_device":"cuda",
            "precision":"float64/complex128","frequencies_hz":prepared.frequencies_hz,
            "dt_seconds":prepared.dt_s,"completed_steps_total":completed,"fresh_solve_performed":true,
            "initial_state":"zero",
            "pulse_timing":{"sigma_t_s":timing.sigma_t_s,"delay_s":timing.delay_s,"period_s":timing.period_s,
                "modes":timing.modes,"box_projection_m":timing.box_projection_m,"duration_s":timing.duration_s},
            "incident_electric_dft_v_s_per_m":incident,"received":receive,
            "source_method":"discrete-dispersion-matched finite Fourier wavepacket TFSF",
            "field_regions":{"inside_tfsf":"total","outside_tfsf":"scattered"},
            "allocated_device_bytes":native.allocated_bytes(),"gpu_fence_verified":true,
            "physical_qualification":"not_established","convergence":"not_established",
            "timings_s":{"preparation":preparation_s,"propagation_wall":wall_s,"propagation_gpu":gpu_s}});
        if let Some(ratio) = leakage {
            result["leakage_peak_ratio"] = json!(ratio);
        }
        if let Some(monitor) = &scattering {
            let dft = native
                .surface_dft()
                .map_err(|e| e.to_string())?
                .ok_or("Missing plane-wave surface spectrum")?;
            let frequencies = &prepared.frequencies_hz;
            let incident =
                incident_spectrum_at(&prepared.pulse, frequencies, completed, [0.; 3], 1.);
            let mut theta = Vec::with_capacity(frequencies.len());
            let mut phi = Vec::with_capacity(frequencies.len());
            let mut rcs = Vec::with_capacity(frequencies.len());
            let mut incident_norm = Vec::with_capacity(frequencies.len());
            for (i, e) in incident.iter().enumerate() {
                let amplitude = e.iter().map(|&z| norm2(z)).sum::<f64>().sqrt();
                let far = monitor.transform(&dft, frequencies, i)?;
                rcs.push(metaclaw_harp::plane_wave_reference::scattered_rcs_m2(
                    &far,
                    amplitude * amplitude,
                )?);
                let normalized = |v: &[metaclaw_harp::observe::Complex64]| {
                    v.iter()
                        .map(|z| {
                            [
                                z.re * prepared.pulse.spec.electric_peak_v_m / amplitude,
                                z.im * prepared.pulse.spec.electric_peak_v_m / amplitude,
                            ]
                        })
                        .collect::<Vec<_>>()
                };
                theta.push(normalized(far.e_theta()));
                phi.push(normalized(far.e_phi()));
                incident_norm.push(amplitude);
            }
            result["scattered_far_field"] = json!({"frequencies_hz":frequencies,
                "directions_deg":monitor.directions_deg,"f_theta_v":theta,"f_phi_v":phi,
                "bistatic_rcs_m2":rcs,"incident_dft_norm_v_s_per_m":incident_norm,
                "far_field_normalization":"raw dt DFT divided by incident electric DFT magnitude at coordinate origin and multiplied by declared electric_peak_v_m"});
        }
        Ok(result)
    })();
    let cleanup = Instant::now();
    if let Err(error) = native.close() {
        return Err(PlaneSceneError {
            cleanup_verified: false,
            message: format!(
                "Plane-wave cleanup failed: {error}; operation: {}",
                work.as_ref().err().map_or("completed", String::as_str)
            ),
        });
    }
    let mut result = work.map_err(rejected)?;
    result["owned_resources_released"] = json!(true);
    result["timings_s"]["cleanup"] = json!(cleanup.elapsed().as_secs_f64());
    result["timings_s"]["complete_execution"] = json!(start.elapsed().as_secs_f64());
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn closed_form_midpoint_sums_match_time_samples() {
        for count in [0, 1, 19, 1000] {
            for omega_dt in [0., 1e-13, 0.32, 6.1, std::f64::consts::TAU] {
                let actual = clock_sum(omega_dt, 0.01, count, 0.5);
                let mut expected = [0.; 2];
                for n in 0..count {
                    let p = -omega_dt * (n as f64 + 0.5);
                    expected[0] += 0.01 * p.cos();
                    expected[1] += 0.01 * p.sin();
                }
                assert!(
                    (actual[0] - expected[0]).hypot(actual[1] - expected[1]) < 1e-10,
                    "{count} {omega_dt} {actual:?} {expected:?}"
                );
            }
        }
    }
    #[test]
    fn incident_dft_matches_real_staggered_wavepacket() {
        use metaclaw_harp::plane_wave::{Polarization, PulseSpec, Spec};
        for polarization in [
            Polarization::Linear { angle_deg: 23. },
            Polarization::Circular { right: true },
        ] {
            let pulse = PreparedPulse::new(
                Spec {
                    theta_deg: 47.,
                    phi_deg: 63.,
                    polarization,
                    electric_peak_v_m: 1.,
                    phase_origin_m: [0.; 3],
                    bounds_m: [[-0.01, 0.01]; 3],
                    pulse: PulseSpec {
                        center_frequency_hz: 1e9,
                        bandwidth_hz: 0.4e9,
                        delay_s: 0.8e-9,
                        modes: 9,
                        period_s: None,
                    },
                },
                [0.001; 3],
                1e-12,
            )
            .unwrap();
            let frequencies = [0.9e9, 1e9, 1.1e9];
            let steps = 1234;
            let actual = incident_spectrum(&pulse, &frequencies, steps);
            let mut expected = vec![[[0.; 2]; 3]; 3];
            for n in 0..steps {
                let time = (n as f64 + 0.5) * pulse.dt_s;
                let e = pulse.sample_e([0.; 3], time);
                for (i, &f) in frequencies.iter().enumerate() {
                    let phase = -std::f64::consts::TAU * f * time;
                    for q in 0..3 {
                        expected[i][q][0] += pulse.dt_s * e[q] * phase.cos();
                        expected[i][q][1] += pulse.dt_s * e[q] * phase.sin();
                    }
                }
            }
            for (a, b) in actual
                .iter()
                .flatten()
                .flatten()
                .zip(expected.iter().flatten().flatten())
            {
                assert!((a - b).abs() < 1e-20, "{a} {b}");
            }
        }
    }
    #[test]
    fn terminated_receive_units_and_zero_incident() {
        let port = ReceivedOutput {
            id: "P1".into(),
            reference_ohms: 50.,
            voltage_dft: vec![[2., 0.], [1., 0.]],
            current_into_load_dft: vec![[0.04, 0.], [0.02, 0.]],
            history_vi: vec![],
        };
        let result =
            received_spectra(vec![port], &[[[1., 0.], [0., 0.], [0., 0.]], [[0., 0.]; 3]]).unwrap();
        assert_eq!(result[0]["load_energy_spectral_density_j_per_hz"][0], 0.16);
        assert!(
            (result[0]["receive_aperture_m2"][0].as_f64().unwrap()
                - 4. * (MU0 / EPS0).sqrt() / 50.)
                .abs()
                < 1e-12
        );
        assert_eq!(result[0]["normalization_valid"], json!([true, false]));
        assert!(result[0]["receive_aperture_m2"][1].is_null());
    }
}
