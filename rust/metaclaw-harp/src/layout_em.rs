//! Drawn, planar PEC layout to the existing Rust Maxwell two-terminal solver.
//!
//! This is an explicit current-profile FDTD experiment, not Momentum or a calibrated
//! microstrip model. Both mesh and observation-window checks are reported;
//! execution alone never supplies physical qualification.
mod board;
mod board_mesh;
/// HARP-039 WP1 cut-entity geometry; not consumed by any schema yet.
pub mod conformal;
pub mod deembed;
mod deembed_request;
mod geometry;
#[path = "two_port/line_mode.rs"]
pub mod line_mode;
pub mod mode;
mod parallel;
mod resources;
mod solve;
mod stack;

pub use geometry::{Compiled, compile};
pub use parallel::{NativeRunPlacement, set_native_run_placement};
pub use solve::{BOARD_LIMITS, BOARD_LIMITS_V1, LIMITS, reevaluate_result, run};

use serde_json::Value;

pub const INPUT_SCHEMA: &str = "metahz.layout-em-input/1";
pub const BOARD_INPUT_SCHEMA: &str = "metahz.layout-em-input/2";
pub const STACK_INPUT_SCHEMA: &str = "metahz.layout-em-input/4";
pub const COMPILER: &str = "metaclaw-layout-em-planar-pec/2";
pub type Result<T> = std::result::Result<T, String>;

/// File transport shares the /2 host budget; /1 retains its 4 MiB contract.
pub fn admit_input_bytes(input: &Value, bytes: u64) -> Result<()> {
    let limit = if is_board_schema(input) {
        resources::resolve(&input["settings"])?.memory_bytes
    } else {
        4 * 1024 * 1024
    };
    if bytes > limit {
        return Err("Layout input exceeds transport memory budget".into());
    }
    Ok(())
}

fn is_board_schema(input: &Value) -> bool {
    input["schema"] == BOARD_INPUT_SCHEMA || input["schema"] == STACK_INPUT_SCHEMA
}

fn base_mesh_only(input: &Value) -> Result<bool> {
    let Some(value) = input["settings"].get("base_mesh_only") else {
        return Ok(false);
    };
    if input["schema"] != STACK_INPUT_SCHEMA {
        return Err("Base-only mesh execution requires board layout input /4.".into());
    }
    let enabled = value.as_bool().ok_or("base_mesh_only must be a boolean.")?;
    if enabled && input.get("field_capture").is_some() {
        return Err("Base-only mesh execution does not support field capture.".into());
    }
    if enabled && input["ports"].as_array().is_some_and(|ports|
        ports.iter().any(|port| port.get("line_mode").is_some()))
    {
        return Err("Base-only mesh execution does not support line-mode ports.".into());
    }
    Ok(enabled)
}

fn p1_column_only(input: &Value) -> Result<bool> {
    let Some(selected) = input["settings"].get("excitation_ports") else {
        return Ok(false);
    };
    if input["schema"] != STACK_INPUT_SCHEMA || !base_mesh_only(input)? {
        return Err("A P1-only board excitation requires layout input /4 and the base mesh only.".into());
    }
    if selected != &serde_json::json!(["P1"]) {
        return Err("Board excitation_ports must be [\"P1\"].".into());
    }
    let eligible = input["ports"].as_array().is_some_and(|ports| {
        ports.len() == 2 && ports.iter().all(|port| {
            port.get("reference_ohms").is_none_or(|value| value.as_f64() == Some(50.))
        })
    });
    if !eligible || has_loss(input) {
        return Err("A P1-only board excitation requires two 50-ohm ports and a lossless stack.".into());
    }
    Ok(true)
}

fn has_loss(input: &Value) -> bool {
    if input["schema"] == STACK_INPUT_SCHEMA {
        input["stackup"].as_array().is_some_and(|layers| {
            layers
                .iter()
                .any(|layer| layer["loss_tangent"].as_f64().unwrap_or(0.) > 0.)
        })
    } else {
        input["substrate"]["loss_tangent"].as_f64().unwrap_or(-1.) > 0.
    }
}

fn object(v: &Value, keys: &[&str]) -> Result<()> {
    let obj = v.as_object().ok_or("Expected an object")?;
    if obj.len() != keys.len() || obj.keys().any(|k| !keys.contains(&k.as_str())) {
        return Err("Unknown or missing layout EM input field".into());
    }
    Ok(())
}
fn number(v: &Value, lo: f64, hi: f64) -> Result<f64> {
    v.as_f64()
        .filter(|x| x.is_finite() && *x >= lo && *x <= hi)
        .ok_or_else(|| format!("Finite number in {lo}..{hi} required"))
}
fn integer(v: &Value, lo: u64, hi: u64) -> Result<u64> {
    v.as_u64()
        .filter(|x| *x >= lo && *x <= hi)
        .ok_or_else(|| format!("Integer in {lo}..{hi} required"))
}
fn identifier(v: &Value) -> Result<&str> {
    v.as_str()
        .filter(|s| {
            !s.is_empty()
                && s.len() <= 100
                && s.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"_.:-".contains(&b))
        })
        .ok_or_else(|| "Bounded layout identifier required".into())
}
fn numbers<const N: usize>(v: &Value) -> Result<[f64; N]> {
    let a = v
        .as_array()
        .filter(|a| a.len() == N)
        .ok_or("Wrong coordinate count")?;
    let mut values = [0.; N];
    for (out, value) in values.iter_mut().zip(a) {
        *out = number(value, -1000., 1000.)?;
    }
    Ok(values)
}
