//! Native antenna response policy constants, the probe error metric
//! (`antenna_response.py`) and the frozen coupled response fixture
//! (`response_fixture.py`).
//!
//! The node-star partition is [`super::partition::Partition`]; CPML, observer
//! and projected-map guards live in [`super::hybrid::Plan`] and
//! [`super::LocalOperator::project`]. The fixture is a declared synthetic
//! PEC/dielectric/finite-port scene, not a converged antenna reference.
use super::dense::{C64, LocalError, LocalResult};
use serde_json::{Value, json};

pub const SCHEMA: &str = "metaclaw.harp-native-response/1";
pub const MAX_LOCAL_STATES: usize = 512;
pub const PROBE_RELATIVE_LIMIT: f64 = 0.05;
pub const FIELD_OBSERVER_SCHEMA: &str = "metaclaw.harp-field-observer/1";
pub const FIELD_COMPONENTS: [&str; 6] = ["Ex", "Ey", "Ez", "Hx", "Hy", "Hz"];

/// Maximum relative vector error per E/H group and frequency; SI units are
/// never mixed. Arrays are `(point, component, frequency)` row-major.
pub fn probe_error(
    reference: &[C64],
    candidate: &[C64],
    shape: (usize, usize, usize),
    components: &[&str],
) -> LocalResult<f64> {
    let (points, ncomp, nf) = shape;
    let finite = |v: &[C64]| v.iter().all(|z| z.re.is_finite() && z.im.is_finite());
    if reference.len() != points * ncomp * nf
        || candidate.len() != reference.len()
        || components.len() != ncomp
        || !finite(reference)
        || !finite(candidate)
    {
        return Err(LocalError::Value(
            "Native response qualification requires finite matching source-valid probes",
        ));
    }
    let mut errors: Vec<f64> = Vec::new();
    for prefix in ["E", "H"] {
        let columns: Vec<usize> = (0..ncomp)
            .filter(|&c| components[c].starts_with(prefix))
            .collect();
        if columns.is_empty() {
            continue;
        }
        let mut baseline = vec![0f64; nf];
        let mut delta = vec![0f64; nf];
        for a in 0..points {
            for &c in &columns {
                for f in 0..nf {
                    let t = (a * ncomp + c) * nf + f;
                    baseline[f] += reference[t].norm_sqr();
                    delta[f] += (candidate[t] - reference[t]).norm_sqr();
                }
            }
        }
        let baseline: Vec<f64> = baseline.into_iter().map(f64::sqrt).collect();
        let floor = (baseline.iter().copied().fold(f64::NEG_INFINITY, f64::max) * 1e-12)
            .max(f64::MIN_POSITIVE);
        errors.push(
            delta
                .into_iter()
                .zip(&baseline)
                .map(|(d, b)| d.sqrt() / b.max(floor))
                .fold(f64::NEG_INFINITY, f64::max),
        );
    }
    Ok(errors.into_iter().fold(0., f64::max))
}

fn mm(values: &[f64]) -> Vec<f64> {
    values.iter().map(|v| v / 1000.).collect()
}

/// Frozen small coupled native fixture (`response_fixture.case`).
pub fn response_fixture_case(steps: u64, observer: bool) -> Value {
    let x = [
        -3.8, -3.35, -2.9, -2.45, -2., -1.6, -1.3, -1., -0.85, -0.6, -0.4, -0.2, -0.1, 0., 0.1,
        0.2, 0.45, 0.6, 0.8, 1., 1.25, 1.55, 1.9, 2.3, 2.75, 3.2, 3.65,
    ];
    let y = [
        -3.6, -3.15, -2.7, -2.25, -1.85, -1.5, -1.2, -1., -0.8, -0.7, -0.6, -0.4, -0.2, 0., 0.2,
        0.4, 0.6, 0.8, 1., 1.25, 1.6, 2., 2.45, 2.9, 3.35, 3.8,
    ];
    let z = [
        -2.2, -1.75, -1.3, -0.9, -0.55, -0.25, 0., 0.2, 0.4, 0.6, 0.85, 1.15, 1.5, 1.9, 2.35, 2.85,
        3.35, 3.85,
    ];
    let conductors: [(&str, &str, [f64; 6]); 5] = [
        ("ground", "fixed", [-1., 1., -1., 1., 0., 0.]),
        ("terminal", "fixed", [-0.2, 0.2, -0.8, -0.6, 0.4, 0.4]),
        ("strip", "design", [-0.2, 0.2, -0.6, -0.2, 0.4, 0.4]),
        ("patch", "design", [-0.6, 0.6, -0.2, 0.6, 0.4, 0.4]),
        ("stub", "design", [0.8, 1., -0.8, -0.4, 0.4, 0.4]),
    ];
    let scene = json!({
        "schema": "metaclaw.antenna-scene/1", "id": "native-response-fixture", "revision": 1,
        "name": "HARP coupled response implementation fixture", "units": "m",
        "provenance": {"origin": "synthetic nonuniform native response fixture; no continuum-accuracy claim"},
        "materials": [{"id": "substrate_material", "epsilon_r": 2.2, "mu_r": 1,
                       "loss": {"kind": "conductivity", "sigma_s_m": 0.}}],
        "dielectrics": [{"id": "substrate", "material_id": "substrate_material",
                         "bounds_m": mm(&[-1., 1., -1., 1., 0., 0.4])}],
        "conductors": conductors.iter().map(|(name, role, bounds)| json!({
            "id": name, "kind": "sheet", "role": role, "bounds_m": mm(bounds)})).collect::<Vec<_>>(),
        "initial_conductor_ids": ["strip", "patch"],
        "ports": [{"id": "feed", "type": "lumped", "reference_ohm": 50., "positive_conductor_ids": ["terminal"],
                   "negative_conductor_ids": ["ground"], "sheet_bounds_m": mm(&[-0.2, 0.2, -0.7, -0.7, 0., 0.4]),
                   "integration_line_m": [mm(&[0., -0.7, 0.4]), mm(&[0., -0.7, 0.])], "deembed_m": 0.}],
        "frequencies_hz": [50e9, 55e9, 60e9, 65e9, 70e9],
        "targets": [{"id": "band", "start_hz": 50e9, "stop_hz": 70e9, "max_s11_db": -10., "weight": 1.}],
        "mesh": {"axes_m": {"x": mm(&x), "y": mm(&y), "z": mm(&z)}, "pml_cells": 2},
        "boundary": {"type": "open", "padding_m": 0.0019}
    });
    let mut value = json!({
        "scene": scene, "candidate": {"id": "candidate", "conductor_ids": ["strip", "patch"]},
        "settings": {"source_amplitude": 1., "source_frequency_hz": 60e9, "source_width_hz": 100e9},
        "resource": {"dt_seconds": 5e-14, "required_time_steps_per_forward": steps},
        "numerical_boundary": {"pml_profile": {"grading_order": 3., "kappa_max": 1., "alpha_max": 0., "reflection": 1e-6}},
        "qualification_port_history": true,
        "native_response": {"schema": SCHEMA, "interior_nodes": [[18, 19, 10]], "trajectory_complex_s_limit": 0.03}
    });
    if observer {
        value["field_observer"] = json!({
            "schema": FIELD_OBSERVER_SCHEMA,
            "points": [{"id": "side", "position_m": mm(&[2., -0.3, 0.3])},
                       {"id": "below", "position_m": mm(&[-0.35, 0.45, -0.6])}],
            "components": FIELD_COMPONENTS, "frequencies_hz": [55e9, 60e9, 65e9],
            "source_floor_abs_v_s": 1e-30, "source_floor_relative": 1e-6, "available_power_w": 1.,
            "max_accumulator_bytes": 1u64 << 20
        });
    }
    value
}
