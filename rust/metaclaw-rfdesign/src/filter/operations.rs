//! Filter Studio candidate operations of `branched_studio`: `export_candidate`,
//! `read_candidate_geometry` / `import_candidate_geometry`, `cross_coupling_ablation`,
//! `condition_diagnostics` and `tolerance_monte_carlo`.
//!
//! The Touchstone export, the geometry readback and every report recompute from the drawn
//! dimensions with the same quasi-static circuit model as [`super::evaluate`]; none returns stored
//! or retained responses.  As in the source, the YAML export writes the candidate it is given and
//! the SVG/DXF exports draw that candidate's `geometry`.  The reports are report-only (never part
//! of a search objective) and carry the source's model limits verbatim.
//!
//! Known representational limits of the port: `serde_json` maps are sorted, so the YAML export
//! writes keys in the source's insertion order only for the normalized spec and for candidates
//! built by `_candidate` (plus `control_spec`/`budget_complete`); other keys follow sorted.
//! Integers beyond 64 bits read from YAML/JSON keep their nearest float value.
//!
//! Errors: the source's user-readable rejections (`StudioSpecError`, `NetworkModelError` and the
//! YAML reader's `YamlError`) are returned as their exact message.  Failures the source raises as
//! ordinary Python exceptions on malformed input (`KeyError`, `TypeError`, `ValueError` from
//! `float()`/`int()`, `UnicodeEncodeError`, ...) are returned as `"<ExceptionType>: <message>"`.
mod export;
mod py;
mod readback;
mod reports;
mod yaml;

use serde_json::Value;

/// Schema of the [`read_candidate_geometry`] report.
pub const READBACK_SCHEMA: &str = readback::READBACK_SCHEMA;
/// A read-back dimension may miss its design bound by at most this CAD rounding (mm).
pub const READBACK_SNAP_MM: f64 = readback::READBACK_SNAP_MM;
/// The redrawn copper must reproduce the read polygons within this tolerance (mm).
pub const READBACK_POLYGON_TOL_MM: f64 = readback::READBACK_POLYGON_TOL_MM;
/// `MONTE_CARLO_SEED`, the default seed of [`tolerance_monte_carlo`].
pub const MONTE_CARLO_SEED: u64 = reports::MONTE_CARLO_SEED;
/// Default board count of [`tolerance_monte_carlo`].
pub const MONTE_CARLO_SAMPLES: i64 = reports::MONTE_CARLO_SAMPLES;
/// `MONTE_CARLO_LENGTH_ERRORS_MM`, the default length-error amplitudes of [`tolerance_monte_carlo`].
pub const MONTE_CARLO_LENGTH_ERRORS_MM: [f64; 2] = reports::MONTE_CARLO_LENGTH_ERRORS_MM;
/// `LOSS_CONDUCTOR_FACTORS`, the default roughness factors K of [`condition_diagnostics`].
pub const LOSS_CONDUCTOR_FACTORS: [f64; 3] = reports::LOSS_CONDUCTOR_FACTORS;
/// `LOSS_TAN_D_FACTOR`, the default dielectric-loss factor of [`condition_diagnostics`].
pub const LOSS_TAN_D_FACTOR: f64 = reports::LOSS_TAN_D_FACTOR;

/// `export_candidate(spec, candidate, fmt)`: `(body, content_type, filename)`.
///
/// `s2p` recomputes the two-port S-parameters from `candidate["design"]` by the nodal solve;
/// `yaml` writes `{spec: normalized spec, candidate}` with the source's YAML writer; `svg` and
/// `dxf` draw `candidate["geometry"]` as given.
pub fn export_candidate(spec: &Value, candidate: &Value, fmt: &str) -> Result<(Vec<u8>, String, String), String> {
    export::export_candidate(spec, candidate, fmt)
}

/// `read_candidate_geometry(body, fmt, spec)`: the physical design reconstructed from an exported
/// candidate's copper polygons alone (YAML or DXF), redrawn and verified against the file.
pub fn read_candidate_geometry(body: &[u8], fmt: &str, spec: Option<&Value>) -> Result<Value, String> {
    readback::read_candidate_geometry(body, fmt, spec)
}

/// `import_candidate_geometry(body, fmt, spec)`: the `design` of [`read_candidate_geometry`].
pub fn import_candidate_geometry(body: &[u8], fmt: &str, spec: Option<&Value>) -> Result<Value, String> {
    let mut report = readback::read_candidate_geometry(body, fmt, spec)?;
    Ok(report["design"].take())
}

/// `cross_coupling_ablation(spec, design)`: the design with and without its drawn cross-coupling
/// lines (tap segments kept), nominal nodal solve plus the spec's corners.
pub fn cross_coupling_ablation(spec: &Value, design: &Value) -> Result<Value, String> {
    reports::cross_coupling_ablation(spec, design)
}

/// `condition_diagnostics(spec, design, conductor_factors=..., tan_d_factor=...)`: binding mask
/// row, weakest passband path share over every condition, and loss sensitivity.
pub fn condition_diagnostics(
    spec: &Value,
    design: &Value,
    conductor_factors: &[f64],
    tan_d_factor: f64,
) -> Result<Value, String> {
    reports::condition_diagnostics(spec, design, conductor_factors, tan_d_factor)
}

/// `tolerance_monte_carlo(spec, design, samples=..., length_errors_mm=..., seed=...)`: pass
/// fraction of random boards drawn independently and uniformly inside the substrate/etch box,
/// optionally with uniform errors on every drawn length (NumPy `default_rng(seed)` stream).
pub fn tolerance_monte_carlo(
    spec: &Value,
    design: &Value,
    samples: i64,
    length_errors_mm: &[f64],
    seed: u64,
) -> Result<Value, String> {
    reports::tolerance_monte_carlo(spec, design, samples, length_errors_mm, seed)
}
