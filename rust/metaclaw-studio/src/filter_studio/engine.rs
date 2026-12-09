//! The one entry from the desktop to `metaclaw_rfdesign::filter`, the actual Rust
//! Filter Studio engine (a quasi-static microstrip network of the drawn dimensions).
//!
//! Every call here is a bounded, explicit computation on one exact specification and
//! design: evaluation, the engine's own exports, CAD readback of pasted text and the
//! report-only analyses. A search never runs here: `filter::search::run_search`
//! belongs to the paired runtime's job owner. Nothing is approximated or cached.
use crate::model::Result;
use metaclaw_rfdesign::filter::{self, operations, search};
use serde_json::{Value, json};

pub const MODEL_ID: &str = filter::MODEL_ID;
pub const STUDIO_VERSION: &str = filter::STUDIO_VERSION;
pub const ENGINE_VERSION: &str = filter::ENGINE_VERSION;
pub const SPEC_SCHEMA: &str = filter::SPEC_SCHEMA;
pub const PRESETS_SCHEMA: &str = filter::PRESETS_SCHEMA;
pub const READBACK_SCHEMA: &str = operations::READBACK_SCHEMA;
pub const MONTE_CARLO_SEED: u64 = operations::MONTE_CARLO_SEED;
/// The engine's default board count, also the desktop's bound for one report.
pub const MONTE_CARLO_SAMPLES: i64 = operations::MONTE_CARLO_SAMPLES;
pub const MONTE_CARLO_LENGTH_ERRORS_MM: [f64; 2] = operations::MONTE_CARLO_LENGTH_ERRORS_MM;
pub const LOSS_CONDUCTOR_FACTORS: [f64; 3] = operations::LOSS_CONDUCTOR_FACTORS;
pub const LOSS_TAN_D_FACTOR: f64 = operations::LOSS_TAN_D_FACTOR;

pub fn identity() -> Value {
    json!({"model": MODEL_ID, "studio": STUDIO_VERSION, "engine": ENGINE_VERSION})
}
pub fn presets() -> Result<Value> {
    let doc = filter::presets()?;
    if doc["schema"] != PRESETS_SCHEMA || !doc["presets"].is_array() || !doc["substrates"].is_array() {
        return Err("Engine presets differ from metaclaw.filter-studio.presets/1".into());
    }
    Ok(doc)
}
/// `normalize_spec`, the validator of record for every committed specification.
pub fn normalize(spec: &Value) -> Result<Value> {
    filter::normalize_spec(spec)
}
/// Same-budget negative-control specifications of a parallel-paths spec.
pub fn controls(spec: &Value) -> Result<Vec<(String, Value)>> {
    filter::control_specs(spec)
}
/// The engine's tolerance box: six single-parameter corners, or fourteen with the vertices.
pub fn corners(combined: bool) -> Vec<Value> {
    filter::tolerance_corners(combined)
}
/// One bounded evaluation: the explicit design, or the engine's best seed design
/// (coupling-matrix prototypes and, with a `hydra6_three_path` hint, the Hydra rows).
pub fn evaluate(spec: &Value, design: Option<&Value>) -> Result<Value> {
    match design {
        Some(design) => filter::evaluate(spec, Some(design)),
        None => search::evaluate_seed(spec),
    }
}
/// `validate_search_inputs`: the whole proposed search, including each control's
/// realizability, without running it.
pub fn validate_search(spec: &Value, search_budget: &Value) -> Result<(Value, Value)> {
    search::validate_search_inputs(spec, search_budget)
}

pub struct Export {
    pub text: String,
    pub name: String,
    pub media: String,
}
/// `export_candidate`: S2P re-solved from the design, YAML record, SVG and DXF of the
/// returned geometry, exactly as the engine writes them.
pub fn export(spec: &Value, candidate: &Value, format: &str) -> Result<Export> {
    let (body, media, name) = operations::export_candidate(spec, candidate, format)?;
    let text = String::from_utf8(body).map_err(|_| "The engine export is not text".to_string())?;
    Ok(Export { text, name: name.replace(':', "-"), media })
}
/// `read_candidate_geometry` of pasted YAML or DXF text; DXF needs the spec.
pub fn readback(text: &str, format: &str, spec: Option<&Value>) -> Result<Value> {
    operations::read_candidate_geometry(text.as_bytes(), format, spec)
}
pub fn ablation(spec: &Value, design: &Value) -> Result<Value> {
    operations::cross_coupling_ablation(spec, design)
}
pub fn conditions(spec: &Value, design: &Value, conductor_factors: &[f64], tan_d_factor: f64) -> Result<Value> {
    operations::condition_diagnostics(spec, design, conductor_factors, tan_d_factor)
}
pub fn monte_carlo(spec: &Value, design: &Value, samples: i64, length_errors_mm: &[f64], seed: u64) -> Result<Value> {
    if !(1..=MONTE_CARLO_SAMPLES).contains(&samples) {
        return Err(format!("A Monte Carlo report draws 1 to {MONTE_CARLO_SAMPLES} boards"));
    }
    operations::tolerance_monte_carlo(spec, design, samples, length_errors_mm, seed)
}
