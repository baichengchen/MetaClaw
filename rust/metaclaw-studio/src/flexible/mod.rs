//! Flexible preset physical contracts and retained numerical evidence.
//! Lowering a flat scene is not solver readiness or qualification.
pub mod arrays;
pub mod frame;
pub mod harp;
pub mod native;
pub mod samples;
pub mod scene;
pub mod sweep;
pub mod view;
pub mod workspace;
use crate::model::{Result, same_data};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
pub use workspace::Session;
pub const PRESET: &str = "flexible_antenna_24ghz_v1";
pub const STORAGE: &str = "flexible-antenna";
pub const MAX_DOCUMENT: usize = 128 * 1024 * 1024;
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Model {
    #[default]
    Printed,
    Wire,
}
impl Model {
    pub fn key(self) -> &'static str {
        match self {
            Self::Printed => "printed",
            Self::Wire => "wire",
        }
    }
    pub fn parse(v: &Value) -> Result<Self> {
        match v.as_str() {
            Some("printed") => Ok(Self::Printed),
            Some("wire") => Ok(Self::Wire),
            _ => Err("Choose Printed laminate or Wire in air".into()),
        }
    }
}
pub fn project(model: Model) -> Value {
    json!({"schema":"metaclaw.flexible-antenna/1","preset_id":PRESET,"model":model.key(),
    "model_id":if model==Model::Wire {"ideal_wire_v1"} else {"ideal_laminate_v1"},
    "backend_id":if model==Model::Wire {"flex_wire_mom_v1"} else {"flex_surface_mom_v1"},
    "frequency_hz":2400000000_u64,"phasor":"peak_exp_plus_jwt","incident_power_w":1,"incident_phase_rad":0,
    "reference_impedance_ohm":50,"wire_radius_m":0.00005,"wire_field_clearance_radii":5,"tip_to_tip_m":0.058,
    "gap_m":0.002,"rigid_half_length_m":0.002,"substrate_m":[0.064,0.012,0.00025],"epsilon_r":2.2,"strip_width_m":0.002,
    "observation":{"count":129,"x_m":[-0.045,0.045],"z_m":[-0.035,0.035],"y_m":0,"order":"z-major-x-fast"},"scope":"NUMERICAL_MODEL_DEMONSTRATION"})
}
pub fn validate_project(v: &Value) -> Result<Model> {
    let m = Model::parse(&v["model"])?;
    if !same_data(v, &project(m)) {
        return Err("This document differs from the fixed Flexible physical model".into());
    }
    Ok(m)
}
pub fn playback() -> Vec<usize> {
    (15..=30).chain((0..30).rev()).chain(1..=15).collect()
}
pub fn curvature(state: usize) -> Result<f64> {
    if state > 30 {
        return Err("Flexible state must be between 0 and 30".into());
    }
    Ok(40.0 * (state as f64 - 15.0) / 15.0)
}
/// Exact original material-coordinate bend with a rigid central island.
pub fn bent_point(u: f64, v: f64, offset: f64, q: f64) -> [f64; 3] {
    let d = (u.abs() - 0.002).max(0.0);
    let alpha = q * d;
    let sign = if u == 0.0 { 0.0 } else { u.signum() };
    let theta = sign * alpha;
    let x = if q == 0.0 || d == 0.0 {
        u
    } else {
        sign * (0.002 + alpha.sin() / q)
    };
    let z = if q == 0.0 {
        0.0
    } else {
        2.0 * (alpha / 2.0).sin().powi(2) / q
    };
    [x - offset * theta.sin(), v, z + offset * theta.cos()]
}
pub(crate) fn number(v: &Value) -> Result<f64> {
    v.as_f64()
        .filter(|v| v.is_finite())
        .ok_or_else(|| "Finite physical value required".into())
}
pub(crate) fn integer(v: &Value, max: usize) -> Result<usize> {
    v.as_u64()
        .filter(|v| *v <= max as u64)
        .map(|v| v as usize)
        .ok_or_else(|| "Bounded nonnegative integer required".into())
}
pub(crate) fn close(a: f64, b: f64) -> bool {
    a.is_finite() && b.is_finite() && (a - b).abs() <= 1e-10 * b.abs().max(1.0)
}
pub(crate) fn hex(v: &Value, n: usize) -> bool {
    v.as_str().is_some_and(|s| {
        s.len() == n
            && s.bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    })
}
pub(crate) fn require(condition: bool, message: &str) -> Result<()> {
    if condition {
        Ok(())
    } else {
        Err(message.into())
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Display {
    pub position: usize,
    pub phase: f64,
    pub field: String,
    pub instantaneous: bool,
    #[serde(rename = "showFields")]
    pub show_fields: bool,
    #[serde(rename = "showMesh")]
    pub show_mesh: bool,
    #[serde(default = "yes", rename = "showCurrents")]
    pub show_currents: bool,
    #[serde(default = "conductor", rename = "currentLayer")]
    pub current_layer: String,
}
fn yes() -> bool {
    true
}
fn conductor() -> String {
    "conductor".into()
}
impl Default for Display {
    fn default() -> Self {
        Self {
            position: 0,
            phase: 0.0,
            field: "e".into(),
            instantaneous: false,
            show_fields: true,
            show_mesh: false,
            show_currents: true,
            current_layer: conductor(),
        }
    }
}
impl Display {
    pub fn validate(&self, model: Model) -> Result<()> {
        require(
            self.position < 61
                && self.phase.is_finite()
                && (0.0..=360.0).contains(&self.phase)
                && ["e", "h"].contains(&self.field.as_str())
                && ["conductor", "electric", "magnetic"].contains(&self.current_layer.as_str())
                && (model == Model::Printed || self.current_layer == "conductor"),
            "Invalid Flexible display selection",
        )
    }
}
