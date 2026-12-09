//! Operator contexts from scene requests through the Rust scene route
//! against Python `context_from_case` and `pec_toggle_bank` (HARP-033 port).
//!
//! Fixtures: tests/fixtures/copper_edit/scene_contexts.json and
//! family_coupon.json, written by tools/gen_copper_edit_fixtures.py
//! (`--only scene` / `--only coupon`).
//!
//! Tolerances (fixed before comparison):
//! * structure (layouts, PEC rosters, port edges, probe registers, observer
//!   stencil indices, tile unknowns, sampled sparse patterns): exact;
//! * compiled coefficients (masses, metrics, losses, profiles, port weights,
//!   quadrature weights, observer coefficients) and assembled operator
//!   entries: entrywise |a - p| <= 1e-12 max(|a|, |p|) with the cancellation
//!   floor 1e-15 of the compared array's largest entry;
//! * solve-derived values (port voltage, S11): relative <= 1e-9.
//!
//! Measured maxima are printed with --nocapture.
use std::collections::BTreeMap;
use std::path::PathBuf;

use metaclaw_harp::copper_edit::operator::{self, CompiledMesh, OperatorContext};
use metaclaw_harp::copper_edit::scene_context::{self, context_from_case};
use metaclaw_harp::copper_edit::sparse::{Csr, norm2};
use metaclaw_harp::copper_edit::toggle;
use metaclaw_harp::copper_edit::{C64, EditErrorKind};
use metaclaw_harp::metamaterial::py_eq;
use serde_json::{Value, json};

const ENTRY_RTOL: f64 = 1e-12;
const ENTRY_FLOOR: f64 = 1e-15;
const SOLVE_RTOL: f64 = 1e-9;

fn fixture(name: &str) -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/copper_edit")
        .join(name);
    let value: Value = serde_json::from_str(&std::fs::read_to_string(path).expect("fixture"))
        .expect("fixture JSON");
    assert_eq!(value["schema"], "metaclaw.harp-copper-edit-parity/1");
    value
}

fn fnum(v: &Value) -> f64 {
    match v {
        Value::String(s) if s == "inf" => f64::INFINITY,
        Value::String(s) if s == "-inf" => f64::NEG_INFINITY,
        Value::String(s) if s == "nan" => f64::NAN,
        _ => v.as_f64().expect("number"),
    }
}

fn farr(v: &Value) -> Vec<f64> {
    if let Some(table) = v.get("t") {
        let table: Vec<f64> = table.as_array().unwrap().iter().map(fnum).collect();
        return v["i"]
            .as_array()
            .unwrap()
            .iter()
            .map(|i| table[i.as_u64().unwrap() as usize])
            .collect();
    }
    v.as_array()
        .expect("float array")
        .iter()
        .map(fnum)
        .collect()
}

fn iarr(v: &Value) -> Vec<usize> {
    v.as_array()
        .expect("int array")
        .iter()
        .map(|x| x.as_u64().expect("int") as usize)
        .collect()
}

fn carr(v: &Value) -> Vec<C64> {
    farr(v).chunks(2).map(|c| C64::new(c[0], c[1])).collect()
}

fn csparse(v: &Value) -> Vec<C64> {
    let mut out = vec![C64::new(0., 0.); v["n"].as_u64().unwrap() as usize];
    for (i, x) in iarr(&v["i"]).into_iter().zip(carr(&v["v"])) {
        out[i] = x;
    }
    out
}

#[derive(Default)]
struct Report(BTreeMap<String, f64>);

impl Report {
    fn note(&mut self, key: &str, value: f64) {
        let slot = self.0.entry(key.to_string()).or_insert(0.);
        if value > *slot || value.is_nan() {
            *slot = value;
        }
    }
    fn entries(&mut self, key: &str, actual: &[C64], expected: &[C64]) {
        assert_eq!(actual.len(), expected.len(), "{key}: length");
        let scale = expected.iter().map(|v| v.norm()).fold(0f64, f64::max);
        let mut worst: f64 = 0.;
        for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
            let d = (a - e).norm();
            let rel = d / a
                .norm()
                .max(e.norm())
                .max(ENTRY_FLOOR / ENTRY_RTOL * scale)
                .max(f64::MIN_POSITIVE);
            assert!(
                rel <= ENTRY_RTOL || d == 0.,
                "{key}[{i}]: rust {a} python {e} relative {rel:e}"
            );
            worst = worst.max(if d == 0. {
                0.
            } else {
                d / a.norm().max(e.norm())
            });
        }
        self.note(key, worst);
    }
    fn real(&mut self, key: &str, actual: &[f64], expected: &[f64]) {
        let a: Vec<C64> = actual.iter().map(|v| C64::new(*v, 0.)).collect();
        let e: Vec<C64> = expected.iter().map(|v| C64::new(*v, 0.)).collect();
        self.entries(key, &a, &e);
    }
    fn solved(&mut self, key: &str, actual: &[C64], expected: &[C64]) {
        let diff: Vec<C64> = actual.iter().zip(expected).map(|(a, e)| a - e).collect();
        let rel = norm2(&diff) / norm2(expected).max(f64::MIN_POSITIVE);
        assert!(
            rel <= SOLVE_RTOL,
            "{key}: normwise relative difference {rel:e}"
        );
        self.note(key, rel);
    }
    fn print(&self, test: &str) {
        for (k, v) in &self.0 {
            eprintln!("[{test}] {k}: {v:.3e}");
        }
    }
}

fn check_mesh(report: &mut Report, key: &str, mesh: &CompiledMesh, expected: &Value) {
    let layout: Vec<i64> = expected["layout"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap())
        .collect();
    assert_eq!(
        mesh.layout
            .v
            .iter()
            .map(|&v| i64::from(v))
            .collect::<Vec<_>>(),
        layout,
        "{key}: layout"
    );
    for (a, axis) in expected["axes"].as_array().unwrap().iter().enumerate() {
        assert_eq!(mesh.axes[a], farr(axis), "{key}: axis {a}");
    }
    for (name, actual) in [
        ("widths", &mesh.widths),
        ("sh", &mesh.sh),
        ("ie", &mesh.ie),
        ("mass", &mesh.mass),
        ("loss", &mesh.loss),
        ("copper_loss", &mesh.copper_loss),
        ("dielectric_loss", &mesh.dielectric_loss),
        ("port_g", &mesh.port_g),
    ] {
        report.real(&format!("{key} {name}"), actual, &farr(&expected[name]));
    }
    let pec: Vec<usize> = (0..mesh.pec.len()).filter(|&i| mesh.pec[i] != 0).collect();
    assert_eq!(pec, iarr(&expected["pec"]), "{key}: PEC roster");
    assert_eq!(
        mesh.port_indices,
        iarr(&expected["port_indices"]),
        "{key}: port edges"
    );
}

fn check_rows(report: &mut Report, key: &str, matrix: &Csr<C64>, rows: &Value) {
    for row in rows.as_array().unwrap() {
        let r = row["row"].as_u64().unwrap() as usize;
        let span = matrix.indptr[r]..matrix.indptr[r + 1];
        assert_eq!(
            matrix.indices[span.clone()].to_vec(),
            iarr(&row["indices"]),
            "{key}: pattern of row {r}"
        );
        report.entries(
            &format!("{key} rows"),
            &matrix.data[span],
            &carr(&row["data"]),
        );
    }
}

fn check_operator(
    report: &mut Report,
    key: &str,
    op: &operator::DiscreteOperator,
    e: &Value,
    step: usize,
) {
    assert_eq!(op.n(), e["n"].as_u64().unwrap() as usize, "{key}: n");
    assert_eq!(
        op.matrix.nnz(),
        e["nnz"].as_u64().unwrap() as usize,
        "{key}: nnz"
    );
    for (name, actual) in [
        ("theta", op.theta),
        ("omega", op.omega),
        ("cosine", op.cosine),
    ] {
        report.real(&format!("{key} {name}"), &[actual], &[fnum(&e[name])]);
    }
    check_rows(report, key, &op.matrix, &e["rows"]);
    report.entries(&format!("{key} rhs"), &op.rhs, &csparse(&e["rhs"]));
    if let Some(sample) = e.get("reduced_index_sample") {
        let expected: Vec<i64> = sample
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap())
            .collect();
        let actual: Vec<i64> = op.reduced_index.iter().step_by(step).copied().collect();
        assert_eq!(actual, expected, "{key}: reduced index sample");
    }
    assert_eq!(
        op.modal_coordinate.map(|m| m as u64),
        e["modal_coordinate"].as_u64(),
        "{key}: modal coordinate"
    );
    match (&op.projected_g, e["projected_g"].is_null()) {
        (Some(pg), false) => report.real(
            &format!("{key} projected_g"),
            pg,
            &csparse(&e["projected_g"])
                .iter()
                .map(|z| z.re)
                .collect::<Vec<_>>(),
        ),
        (None, true) => {}
        _ => panic!("{key}: projected g presence differs"),
    }
    if let Some(v) = e.get("distributed_voltage") {
        let d = op.distributed.as_ref().expect("distributed functionals");
        report.real(
            &format!("{key} distributed voltage"),
            &d.voltage,
            &csparse(v).iter().map(|z| z.re).collect::<Vec<_>>(),
        );
        report.entries(
            &format!("{key} distributed current"),
            &d.current,
            &csparse(&e["distributed_current"]),
        );
    }
}

fn solve_and_compare(
    report: &mut Report,
    key: &str,
    op: &operator::DiscreteOperator,
    e: &Value,
    step: usize,
) {
    let (x, record) = operator::direct_sparse_solve(op, "AUTO").expect("direct solve");
    eprintln!("[{key}] {record}");
    let residual = record["relative_residual"].as_f64().unwrap();
    assert!(residual <= 1e-10, "{key}: Rust residual {residual:e}");
    report.note(&format!("{key} rust relative residual"), residual);
    report.solved(
        &format!("{key} port voltage"),
        &[op.port_voltage(&x)],
        &carr(&e["port_voltage"]),
    );
    report.solved(&format!("{key} s11"), &[op.s11(&x)], &carr(&e["s11"]));
    let sample: Vec<C64> = x.iter().step_by(step).copied().collect();
    if e["solution_sample"].as_array().unwrap().len() == 2 * sample.len() {
        report.solved(
            &format!("{key} solution sample"),
            &sample,
            &carr(&e["solution_sample"]),
        );
    }
}

fn coupon_case(requests: &Value, design: &str) -> Value {
    let r = &requests[design];
    json!({"scene": r["scene"], "candidate": r["candidate"], "settings": r["settings"],
           "resource": {"dt_seconds": r["resource_dt_seconds"]}})
}

#[test]
fn coupon_context_from_case_matches_python() {
    let scene = fixture("scene_contexts.json");
    let family = fixture("family_coupon.json");
    let coupon = &scene["coupon"];
    let requests = &coupon["requests"];
    let mut report = Report::default();
    let case = coupon_case(requests, "D0");
    let context = context_from_case(&case, 60e9, None, None, false).expect("context_from_case");
    let expected = &family["context"];
    check_mesh(&mut report, "D0 mesh", &context.mesh, &expected["mesh"]);
    assert_eq!(context.dt, fnum(&expected["dt"]), "dt");
    report.real(
        "D0 profiles",
        &context.profiles,
        &farr(&expected["profiles"]),
    );
    report.real("D0 g", &context.g, &farr(&expected["g"]));
    assert!(context.port_mode.is_none() && expected["port_mode"].is_null());
    assert!(
        py_eq(&context.material_law, &coupon["material_law"]),
        "material law"
    );
    for key in coupon["timing_keys"].as_array().unwrap() {
        assert!(
            context.timings.contains_key(key.as_str().unwrap()),
            "timing {key}"
        );
    }
    // Closed power monitor (power_outputs defaults with_surface on).
    let surface = context.surface.as_ref().expect("surface monitor");
    let es = &family["surface"];
    let probes = es["loss_start"].as_u64().unwrap() as usize;
    assert_eq!(surface.loss_start, probes, "surface probes");
    assert_eq!(
        surface.indices[..probes],
        iarr(&es["indices"])[..],
        "probe register"
    );
    assert_eq!(
        surface.magnetic[..probes]
            .iter()
            .map(|&m| usize::from(m))
            .collect::<Vec<_>>(),
        iarr(&es["magnetic"]),
        "probe kinds"
    );
    report.real(
        "D0 surface scales",
        &surface.scales[..probes],
        &farr(&es["scales"]),
    );
    let terms: Vec<f64> = surface.terms.iter().flatten().copied().collect();
    report.real("D0 surface terms", &terms, &farr(&es["terms"]));
    report.real(
        "D0 surface bounds",
        &surface.bounds_m,
        &farr(&es["bounds_m"]),
    );
    // The assembled operator and its fresh solve.
    let op = operator::assemble_operator(&context).expect("assemble");
    check_operator(&mut report, "D0 operator", &op, &coupon["operator"], 29);
    solve_and_compare(&mut report, "D0", &op, &coupon["operator"], 29);
    // Candidate copper compiles: the loss changes against D0 equal Python's.
    for design in ["C01", "C07", "C19"] {
        let other = context_from_case(
            &coupon_case(requests, design),
            60e9,
            None,
            Some(false),
            false,
        )
        .expect("candidate context");
        let diff = &family["candidates"][design];
        let changed: Vec<usize> = (0..other.mesh.loss.len())
            .filter(|&i| {
                other.mesh.loss[i] != context.mesh.loss[i]
                    || other.mesh.copper_loss[i] != context.mesh.copper_loss[i]
            })
            .collect();
        assert_eq!(changed, iarr(&diff["indices"]), "{design}: changed states");
        let loss: Vec<f64> = changed.iter().map(|&i| other.mesh.loss[i]).collect();
        let copper: Vec<f64> = changed.iter().map(|&i| other.mesh.copper_loss[i]).collect();
        report.real(&format!("{design} loss"), &loss, &farr(&diff["loss"]));
        report.real(
            &format!("{design} copper loss"),
            &copper,
            &farr(&diff["copper_loss"]),
        );
    }
    // Field observer plan of the admitted air point.
    let request = &coupon["observer_request"];
    let observed =
        context_from_case(&case, 60e9, Some(request), Some(false), false).expect("observer");
    let plan = observed.field_plan.as_ref().expect("field plan");
    let ep = &coupon["field_plan"];
    assert_eq!(
        plan.scalar_count,
        ep["scalar_count"].as_u64().unwrap() as usize
    );
    assert_eq!(plan.offsets, iarr(&ep["offsets"]), "observer offsets");
    assert_eq!(plan.indices, iarr(&ep["indices"]), "observer stencil");
    assert_eq!(
        plan.magnetic
            .iter()
            .map(|&m| usize::from(m))
            .collect::<Vec<_>>(),
        iarr(&ep["magnetic"])
    );
    report.real(
        "observer coefficients",
        &plan.coefficients,
        &farr(&ep["coefficients"]),
    );
    // The prepared-forward seam reads the same arrays.
    let plan_d0 = scene_context::plan_case(&case, None, false).unwrap();
    let prepared = plan_d0.prepare_forward_f64(0).unwrap();
    let seam = scene_context::context_from_prepared(&case, &plan_d0, &prepared, 60e9).unwrap();
    assert_eq!(seam.mesh, context.mesh);
    assert_eq!(seam.profiles, context.profiles);
    assert_eq!(seam.surface, context.surface);
    // Guards keep their Python order and family kind.
    for (mutate, needle) in [
        (json!({"frequency": 61e9}), "frozen at exactly 60 GHz"),
        (
            json!({"finite_conductor": {"method": "surface_admittance"}}),
            "finite_conductor",
        ),
    ] {
        let mut bad = case.clone();
        let frequency = mutate["frequency"].as_f64().unwrap_or(60e9);
        if let Some(fc) = mutate.get("finite_conductor") {
            bad["finite_conductor"] = fc.clone();
        }
        let error = context_from_case(&bad, frequency, None, None, false)
            .err()
            .unwrap();
        assert_eq!(error.kind, EditErrorKind::Family);
        assert!(error.message.contains(needle), "{}", error.message);
    }
    let mut stale = case.clone();
    stale["resource"]["dt_seconds"] = json!(fnum(&case["resource"]["dt_seconds"]) * 0.5);
    assert!(context_from_case(&stale, 60e9, None, None, false).is_err());
    report.print("coupon_context_from_case");
}

#[test]
fn coupon_distributed_operator_context_matches_python() {
    let scene = fixture("scene_contexts.json");
    let d = &scene["coupon"]["distributed"];
    let mut report = Report::default();
    let context: OperatorContext =
        toggle::operator_context(&d["request"], 60e9).expect("operator_context");
    let plan = context.distributed_port.as_ref().expect("distributed plan");
    let e = &d["distributed_port"];
    report.real("rate", &plan.port_edge_rate, &farr(&e["port_edge_rate"]));
    report.real("drive", &plan.port_edge_drive, &farr(&e["port_edge_drive"]));
    report.real(
        "voltage",
        &plan.port_edge_voltage,
        &farr(&e["port_edge_voltage"]),
    );
    assert_eq!(plan.port_loop_indices, iarr(&e["port_loop_indices"]));
    report.real(
        "loop weights",
        &plan.port_loop_weights,
        &farr(&e["port_loop_weights"]),
    );
    let op = operator::assemble_operator(&context).expect("assemble distributed");
    check_operator(&mut report, "distributed operator", &op, &d["operator"], 61);
    let (x, record) = operator::direct_sparse_solve(&op, "MD").unwrap();
    assert!(record["relative_residual"].as_f64().unwrap() <= 1e-10);
    report.solved(
        "distributed s11",
        &[op.s11(&x)],
        &carr(&d["operator"]["s11"]),
    );
    report.solved(
        "distributed port voltage",
        &[op.port_voltage(&x)],
        &carr(&d["operator"]["port_voltage"]),
    );
    report.print("coupon_distributed");
}

#[test]
fn metamaterial_toggle_scene_helpers_match_python() {
    let scene = fixture("scene_contexts.json");
    let m = &scene["metamaterial"];
    let mut report = Report::default();
    let loss = &m["loss_model"];
    let frequency = fnum(&m["frequency_hz"]);
    let baseline = toggle::compile_metamaterial(0, loss, &[], None, None).expect("compile");
    assert_eq!(
        baseline.lowered.design_edges().len(),
        m["design_edges"].as_u64().unwrap() as usize
    );
    assert!(py_eq(&baseline.case["candidate"], &m["candidate"]));
    let started = std::time::Instant::now();
    let context = toggle::operator_context(&baseline.case, frequency).expect("operator_context");
    let mesh = &context.mesh;
    assert_eq!(context.dt, fnum(&m["dt"]), "dt");
    assert_eq!(mesh.ne(), m["ne"].as_u64().unwrap() as usize);
    assert_eq!(mesh.nh(), m["nh"].as_u64().unwrap() as usize);
    assert_eq!(
        mesh.pec.iter().filter(|&&p| p != 0).count(),
        m["pec_count"].as_u64().unwrap() as usize,
        "fixed PEC count"
    );
    assert_eq!(mesh.port_indices, iarr(&m["port_indices"]));
    report.real("g", &context.g, &farr(&m["g"]));
    let every = |v: &[f64], step: usize| -> Vec<f64> { v.iter().step_by(step).copied().collect() };
    report.real(
        "mass sample",
        &every(&mesh.mass, 997),
        &farr(&m["mass_sample"]),
    );
    report.real(
        "loss sample",
        &every(&mesh.loss, 997),
        &farr(&m["loss_sample"]),
    );
    report.real(
        "profiles sample",
        &every(&context.profiles, 17),
        &farr(&m["profiles_sample"]),
    );
    assert!(
        py_eq(&context.material_law, &m["material_law"]),
        "material law"
    );
    let op = operator::assemble_operator(&context).expect("assemble");
    eprintln!(
        "[metamaterial] context + assembly of {} unknowns: {:.1} s",
        op.n(),
        started.elapsed().as_secs_f64()
    );
    check_operator(
        &mut report,
        "metamaterial operator",
        &op,
        &m["operator"],
        4999,
    );
    assert_eq!(
        op.free.len(),
        m["operator"]["free_count"].as_u64().unwrap() as usize
    );
    let tiles: Vec<String> = m["tile_unknowns"]
        .as_object()
        .unwrap()
        .keys()
        .cloned()
        .collect();
    let unknowns =
        toggle::tile_unknowns(&baseline.lowered, mesh, &op, &tiles).expect("tile unknowns");
    for (tile, expected) in m["tile_unknowns"].as_object().unwrap() {
        assert_eq!(unknowns[tile], iarr(expected), "tile {tile}");
    }
    assert!(toggle::tile_unknowns(&baseline.lowered, mesh, &op, &["front:4:1".into()]).is_err());
    for check in m["checks"].as_array().unwrap() {
        let tiles: Vec<String> = check["tiles"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        let admitted = toggle::check_candidate(&baseline.lowered, &tiles);
        assert_eq!(
            admitted.is_ok(),
            check["admitted"].as_bool().unwrap(),
            "{tiles:?}: {admitted:?}"
        );
    }
    // Support material replacement.
    let supported = toggle::with_support_material(&baseline.scene, &m["support"]).expect("support");
    let changes = &m["supported_changes"];
    assert!(
        py_eq(&supported["materials"], &changes["materials"]),
        "materials"
    );
    let ids: Vec<Value> = supported["dielectrics"]
        .as_array()
        .unwrap()
        .iter()
        .map(|d| d["material_id"].clone())
        .collect();
    assert!(py_eq(
        &Value::Array(ids),
        &changes["dielectric_material_ids"]
    ));
    assert!(py_eq(
        &supported["provenance"]["loss_model"],
        &changes["loss_model"]
    ));
    assert!(py_eq(
        &supported["provenance"]["support_material"],
        &changes["support_material"]
    ));
    for key in baseline.scene.as_object().unwrap().keys() {
        if !["materials", "dielectrics", "provenance"].contains(&key.as_str()) {
            assert_eq!(supported[key], baseline.scene[key], "{key} unchanged");
        }
    }
    for (bad, message) in [
        (
            json!({"name": "pla", "epsilon_r": 2.6, "tan_delta": 0.01}),
            &m["support_refusals"][0],
        ),
        (
            json!({"name": "x", "epsilon_r": 0.5, "tan_delta": 0.01}),
            &m["support_refusals"][1],
        ),
    ] {
        let error = toggle::with_support_material(&baseline.scene, &bad)
            .err()
            .unwrap();
        assert_eq!(error.kind, EditErrorKind::PecBank);
        assert_eq!(error.message, message.as_str().unwrap());
    }
    // The fresh candidate's own operator (PEC eliminated) before its solve.
    let fresh = &m["fresh"];
    let fresh_tiles: Vec<String> = fresh["tiles"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().into())
        .collect();
    let candidate = toggle::compile_metamaterial(0, loss, &fresh_tiles, None, None).unwrap();
    let fresh_op =
        operator::assemble_operator(&toggle::operator_context(&candidate.case, frequency).unwrap())
            .unwrap();
    check_operator(
        &mut report,
        "fresh candidate operator",
        &fresh_op,
        &fresh["operator"],
        4999,
    );
    assert_eq!(fresh_op.n(), fresh["unknowns"].as_u64().unwrap() as usize);
    report.print("metamaterial_toggle_scene_helpers");
}

/// Complete fresh solve of the 300,517-unknown candidate against the frozen
/// Python/PARDISO voltage. Runs by default in release builds; debug builds
/// retain an explicit opt-in because this is a full 3-D direct factorization.
#[test]
#[cfg_attr(debug_assertions, ignore = "full 3-D solve; run in release mode")]
fn metamaterial_fresh_port_voltage_matches_python() {
    let scene = fixture("scene_contexts.json");
    let m = &scene["metamaterial"];
    let fresh = &m["fresh"];
    let tiles: Vec<String> = fresh["tiles"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().into())
        .collect();
    let began = std::time::Instant::now();
    let (voltage, record) = toggle::fresh_port_voltage(
        0,
        &m["loss_model"],
        &tiles,
        fnum(&m["frequency_hz"]),
        None,
        None,
    )
    .expect("fresh solve");
    let expected = carr(&fresh["voltage"])[0];
    let rel = (voltage - expected).norm() / expected.norm();
    eprintln!(
        "[fresh] total_s={:.6} rust {voltage} python {expected} relative {rel:e} record {record}",
        began.elapsed().as_secs_f64()
    );
    assert!(rel <= SOLVE_RTOL);
}

/// Same assembled 4,220-unknown coupon under every fill-reducing strategy.
/// Timings are observations, not a scheduler-dependent performance assertion.
#[test]
fn coupon_ordering_timings_and_original_equation() {
    let scene = fixture("scene_contexts.json");
    let case = coupon_case(&scene["coupon"]["requests"], "D0");
    let context = context_from_case(&case, 60e9, None, None, false).unwrap();
    let op = operator::assemble_operator(&context).unwrap();
    let expected = carr(&scene["coupon"]["operator"]["port_voltage"])[0];
    assert_eq!(op.n(), 4220);
    for ordering in ["MD", "AMD", "ND", "AUTO"] {
        let began = std::time::Instant::now();
        let (x, record) = operator::direct_sparse_solve(&op, ordering).unwrap();
        let relative = (op.port_voltage(&x) - expected).norm() / expected.norm();
        eprintln!(
            "[coupon {ordering}] total_s={:.6} relative={relative:e} {record}",
            began.elapsed().as_secs_f64()
        );
        assert!(op.relative_residual(&x) <= 1e-10);
        assert!(relative <= SOLVE_RTOL);
    }
}

#[test]
fn coupon_panel_transpose_and_adjoint_solve_the_original_equations() {
    use metaclaw_harp::copper_edit::dense::Trans;
    use metaclaw_harp::copper_edit::factor::{Factor, SparseLu};
    let scene = fixture("scene_contexts.json");
    let case = coupon_case(&scene["coupon"]["requests"], "D0");
    let context = context_from_case(&case, 60e9, None, None, false).unwrap();
    let op = operator::assemble_operator(&context).unwrap();
    let factor = SparseLu::factorize(&op.matrix, "ND").unwrap();
    let truth: Vec<_> = (0..op.n())
        .map(|i| C64::new((i as f64 * 0.7).sin(), (i as f64 * 0.3).cos()))
        .collect();
    for trans in [Trans::N, Trans::T, Trans::H] {
        let a = match trans {
            Trans::N => op.matrix.clone(),
            Trans::T => op.matrix.transpose(),
            Trans::H => op.matrix.transpose().conj(),
        };
        let rhs = a.matvec_c(&truth);
        let solved = factor.solve(&rhs, trans).unwrap();
        let residual: Vec<_> = a
            .matvec_c(&solved)
            .iter()
            .zip(&rhs)
            .map(|(a, b)| a - b)
            .collect();
        let relative = norm2(&residual) / norm2(&rhs);
        assert!(
            relative <= 1e-10,
            "{trans:?}: original-equation residual {relative:e}"
        );
    }
}
