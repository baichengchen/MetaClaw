//! Offline R6 on-chip planning. No fields or device buffers are allocated.
use metaclaw_harp::cpml_admission::admit_exterior;
use metaclaw_harp::two_port::prepare_legacy_port_views;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{error::Error, io};

#[derive(Deserialize)]
#[serde(tag = "operation", rename_all = "snake_case")]
enum Request {
    Exterior {
        scene: Value,
        settings: Value,
    },
    Resources {
        electric_states: u64,
        magnetic_states: u64,
        steps: u64,
        frequencies: u64,
    },
    ApertureViews {
        cases: Vec<Value>,
        dt_s: f64,
    },
}

/// Preserve the original dense FP64 CUDA planning inventory and its headroom.
/// This estimate describes a proposed run; it does not measure an allocator.
fn resources(ne: u64, nh: u64, steps: u64, frequencies: u64) -> Result<Value, &'static str> {
    if [ne, nh, steps, frequencies].contains(&0) {
        return Err("resource counts must be positive");
    }
    let add = |a: u64, b| a.checked_add(b).ok_or("resource byte inventory overflow");
    let mul = |a: u64, b| a.checked_mul(b).ok_or("resource byte inventory overflow");
    let states = add(ne, nh)?;
    let native_static = add(mul(25, ne)?, mul(8, nh)?)?;
    let native_dynamic = add(add(mul(24, states)?, mul(32, steps)?)?, 512)?;
    let spectral_bytes = mul(16, frequencies)?;
    let corrected_dft = mul(spectral_bytes, states)?;
    let diagnostic_history_and_phase = mul(add(48, spectral_bytes)?, steps)?;
    let profiles_and_small_buffers = 1 << 20;
    let total = [
        native_static,
        native_dynamic,
        corrected_dft,
        diagnostic_history_and_phase,
        profiles_and_small_buffers,
    ]
    .into_iter()
    .try_fold(0, add)?;
    Ok(json!({
        "inventory_bytes": {
            "native_static": native_static, "native_dynamic": native_dynamic,
            "corrected_dft": corrected_dft, "diagnostic_history_and_phase": diagnostic_history_and_phase,
            "profiles_and_small_buffers": profiles_and_small_buffers
        },
        "inventory_total_bytes": total,
        "estimated_device_bytes": add(mul(2, total)?, 1 << 30)?,
        "headroom_policy": "2x explicit buffer inventory plus 1 GiB; 512 MiB free-device reserve"
    }))
}

fn main() -> Result<(), Box<dyn Error>> {
    let request: Request = serde_json::from_reader(io::stdin().lock())?;
    let reply = match request {
        Request::Exterior { scene, settings } => admit_exterior(&scene, &settings).as_dict(),
        Request::Resources {
            electric_states,
            magnetic_states,
            steps,
            frequencies,
        } => resources(electric_states, magnetic_states, steps, frequencies)?,
        Request::ApertureViews { cases, dt_s } => match prepare_legacy_port_views(&cases, dt_s) {
            Ok(problem) => json!({
                "admitted": true,
                "shape": problem.shape,
                "electric_states": problem.electric_states,
                "magnetic_states": problem.magnetic_states,
                "ports": problem.ports.into_iter().map(|port| {
                    json!({"id": port.id, "indices": port.indices, "g": port.g})
                }).collect::<Vec<_>>()
            }),
            Err(error) => json!({"admitted": false, "reason": error.to_string()}),
        },
    };
    serde_json::to_writer(io::stdout().lock(), &reply)?;
    Ok(())
}
