//! Rust/Python parity for the HARP adaptive tensor-mesh port (HARP-028).
//!
//! Fixtures: tests/fixtures/adaptive_mesh/*.json, written by
//! tools/gen_adaptive_mesh_fixtures.py from the retained Python module
//! `metaclaw_solvers.harp.adaptive_mesh`.
//!
//! Comparison contract:
//! - bitwise (`==` on every f64, NaN equal to NaN): axis specs, graded axes,
//!   repair reports, companions, neighbour ratios, `with_targets`,
//!   `refine_spec`, `mesh_work`, `mark` decisions and their regenerated axes,
//!   `native_layout`, `edge_positions`, slab aggregation, one-dimensional
//!   Lagrange matrices, nested prolongations, HARP specs and `case_for`;
//! - relative 1e-12: directional indicators. Scalars satisfy
//!   `|rust - python| <= 1e-12 |python|`; vectors satisfy
//!   `max_i |rust_i - python_i| <= 1e-12 max_i |python_i|`. numpy's dense dot
//!   products and norms run through BLAS with an unspecified summation order.
//!   The same bound covers the positive-control assembly (closed-PEC Yee
//!   operator, rhs, functional) and its closed form;
//! - adaptive driver end to end on the positive control: pass count, status,
//!   node counts, work, admission flags, rejection reasons and marks are
//!   exact, final axes and specs bitwise; S values, estimates and hindsight
//!   agree to a relative 1e-9, because the Rust run solves with its own
//!   banded LU where Python used SuperLU (conditioning-limited).
//!
//! The measured maxima are printed (run with `--nocapture`).
use std::path::PathBuf;

use metaclaw_harp::adaptive_mesh::{
    self as am, AxisRule, AxisSpec, C64, Csr, GradedAxisReport, Grading, MarkOptions, MeshFacts,
    System, WorkModel,
};
use serde_json::Value;

const SCHEMA: &str = "metaclaw.harp-adaptive-mesh-parity/1";
const INDICATOR_TOLERANCE: f64 = 1e-12;

fn rows(name: &str) -> Vec<Value> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/adaptive_mesh")
        .join(name);
    let text = std::fs::read_to_string(&path).expect("fixture written by the generator");
    let value: Value = serde_json::from_str(&text).expect("fixture JSON");
    assert_eq!(value["schema"], SCHEMA);
    value["rows"].as_array().expect("fixture rows").clone()
}

fn num(v: &Value) -> f64 {
    match v {
        Value::String(s) if s == "inf" => f64::INFINITY,
        Value::String(s) if s == "-inf" => f64::NEG_INFINITY,
        Value::String(s) if s == "nan" => f64::NAN,
        _ => v
            .as_f64()
            .unwrap_or_else(|| panic!("number expected, got {v}")),
    }
}

fn floats(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap_or_else(|| panic!("array expected, got {v}"))
        .iter()
        .map(num)
        .collect()
}

fn cplx(v: &Value) -> C64 {
    C64::new(num(&v[0]), num(&v[1]))
}

fn cplxs(v: &Value) -> Vec<C64> {
    v.as_array()
        .expect("complex array")
        .iter()
        .map(cplx)
        .collect()
}

fn usize_of(v: &Value) -> usize {
    v.as_u64().expect("unsigned integer") as usize
}

fn axes3(v: &Value) -> [Vec<f64>; 3] {
    core::array::from_fn(|a| floats(&v[a]))
}

fn rule(v: &Value) -> AxisRule {
    AxisRule::parse(v.as_str().expect("rule name")).expect("known rule")
}

fn rules(v: &Value) -> Option<Vec<AxisRule>> {
    v.as_array().map(|r| r.iter().map(rule).collect())
}

fn spec_from(v: &Value) -> AxisSpec {
    AxisSpec::new(
        floats(&v["anchors"]),
        rules(&v["rules"]).expect("rules"),
        floats(&v["breaks"]),
        floats(&v["sizes"]),
        Some(floats(&v["caps"])),
    )
    .expect("fixture spec is valid")
}

fn same(a: f64, b: f64) -> bool {
    a == b || (a.is_nan() && b.is_nan())
}

fn assert_bits(label: &str, actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len(), "{label}: length");
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(same(*a, *e), "{label}[{i}]: rust {a:e} != python {e:e}");
    }
}

fn assert_spec(label: &str, actual: &AxisSpec, expected: &Value) {
    assert_bits(
        &format!("{label}.anchors"),
        &actual.anchors,
        &floats(&expected["anchors"]),
    );
    assert_eq!(
        Some(actual.rules.clone()),
        rules(&expected["rules"]),
        "{label}.rules"
    );
    assert_bits(
        &format!("{label}.breaks"),
        &actual.breaks,
        &floats(&expected["breaks"]),
    );
    assert_bits(
        &format!("{label}.sizes"),
        &actual.sizes,
        &floats(&expected["sizes"]),
    );
    assert_bits(
        &format!("{label}.caps"),
        &actual.caps,
        &floats(&expected["caps"]),
    );
}

fn assert_report(label: &str, actual: &GradedAxisReport, expected: &Value) {
    assert_eq!(actual.nodes, usize_of(&expected["nodes"]), "{label}.nodes");
    assert_eq!(actual.cells, usize_of(&expected["cells"]), "{label}.cells");
    assert_eq!(
        actual.repairs,
        usize_of(&expected["repairs"]),
        "{label}.repairs"
    );
    assert_eq!(
        actual.converged,
        expected["converged"].as_bool().unwrap(),
        "{label}.converged"
    );
    assert_eq!(
        actual.raised_target_segments,
        usize_of(&expected["raised_target_segments"]),
        "{label}.raised"
    );
    for (key, value) in [
        ("max_ratio", actual.max_ratio),
        ("max_free_ratio", actual.max_free_ratio),
        ("min_cell_m", actual.min_cell_m),
        ("max_cell_m", actual.max_cell_m),
    ] {
        assert!(
            same(value, num(&expected[key])),
            "{label}.{key}: {value:e} vs {}",
            expected[key]
        );
    }
    let stuck = expected["unrepairable"].as_array().unwrap();
    assert_eq!(
        actual.unrepairable.len(),
        stuck.len(),
        "{label}.unrepairable"
    );
    for (a, e) in actual.unrepairable.iter().zip(stuck) {
        assert!(
            same(a.position_m, num(&e["position_m"])),
            "{label}.unrepairable.position"
        );
        assert!(
            same(a.ratio, num(&e["ratio"])),
            "{label}.unrepairable.ratio"
        );
    }
}

fn spans(v: &Value) -> Vec<(f64, f64, f64)> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|s| {
            let s = floats(s);
            (s[0], s[1], s[2])
        })
        .collect()
}

fn grading(row: &Value) -> Grading {
    Grading {
        ratio: num(&row["ratio"]),
        growth: num(&row["growth"]),
        max_repairs: usize_of(&row["max_repairs"]),
    }
}

#[test]
fn graded_axes_companions_and_targets_are_bitwise() {
    let mut graded = 0;
    for row in rows("axes.json") {
        match row["kind"].as_str().unwrap() {
            "graded" => {
                let name = row["name"].as_str().unwrap();
                let nodes = floats(&row["nodes"]);
                let anchors = floats(&row["anchors"]);
                let rule_list = rules(&row["rules"]);
                let mut spec = am::axis_spec(&nodes, &anchors, rule_list.as_deref()).unwrap();
                let soft = spans(&row["soft"]);
                if !soft.is_empty() {
                    spec = am::with_targets(&spec, &soft, false).unwrap();
                }
                let hard = spans(&row["hard"]);
                if !hard.is_empty() {
                    spec = am::with_targets(&spec, &hard, true).unwrap();
                }
                assert_spec(&format!("{name}.spec"), &spec, &row["spec"]);
                let grading = grading(&row);
                if let Some(refine) = row.get("refine") {
                    let (base, final_spec, _) = am::graded_axis(&spec, grading).unwrap();
                    assert_bits(&format!("{name}.base"), &base, &floats(&refine["base"]));
                    let intervals: Vec<usize> = refine["intervals"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(usize_of)
                        .collect();
                    spec = am::refine_spec(&final_spec, &base, &intervals, 0.5).unwrap();
                    assert_spec(&format!("{name}.refined"), &spec, &refine["spec"]);
                }
                let (out, final_spec, report) = am::graded_axis(&spec, grading).unwrap();
                assert_bits(&format!("{name}.out"), &out, &floats(&row["out"]));
                assert_spec(&format!("{name}.final"), &final_spec, &row["final"]);
                assert_report(&format!("{name}.report"), &report, &row["report"]);
                if let Some(companion) = row.get("companion") {
                    assert_bits(
                        &format!("{name}.companion"),
                        &am::companion_axis(&final_spec, &out),
                        &floats(companion),
                    );
                }
                if let Some(ratios) = row.get("neighbour_ratios") {
                    assert_bits(
                        &format!("{name}.ratios"),
                        &am::neighbour_ratios(&out),
                        &floats(ratios),
                    );
                }
                graded += 1;
            }
            "error" => {
                let inputs = &row["inputs"];
                let nodes = floats(&inputs["nodes"]);
                let anchors = floats(&inputs["anchors"]);
                let rule_list = rules(&inputs["rules"]);
                let message = match row["function"].as_str().unwrap() {
                    "axis_spec" => {
                        am::axis_spec(&nodes, &anchors, rule_list.as_deref())
                            .expect_err("Python raised")
                            .0
                    }
                    "with_targets" => {
                        let spec = am::axis_spec(&nodes, &anchors, rule_list.as_deref()).unwrap();
                        am::with_targets(&spec, &spans(&inputs["spans"]), false)
                            .expect_err("Python raised")
                            .0
                    }
                    other => panic!("unknown function {other}"),
                };
                assert_eq!(message, row["message"].as_str().unwrap());
            }
            other => panic!("unknown axes row {other}"),
        }
    }
    println!("graded-axis cases bitwise equal: {graded}");
}

fn opt_spec_list(v: &Value) -> [AxisSpec; 3] {
    core::array::from_fn(|a| spec_from(&v[a]))
}

#[test]
fn mesh_work_and_marking_decisions_are_bitwise() {
    let mut cases = 0;
    for row in rows("marking.json") {
        match row["kind"].as_str().unwrap() {
            "mesh_work" => {
                let axes = axes3(&row["axes"]);
                let options = &row["options"];
                let mut model = WorkModel::default();
                if let Some(v) = options.get("courant") {
                    model.courant = num(v);
                }
                if let Some(v) = options.get("speed_m_s") {
                    model.speed_m_s = num(v);
                }
                if let Some(v) = options.get("duration_s") {
                    model.duration_s = Some(num(v));
                }
                let work = am::mesh_work_with(&axes, model);
                let expected = &row["expected"];
                assert_eq!(work.cells, expected["cells"].as_u64().unwrap());
                assert!(same(
                    work.steps_per_second,
                    num(&expected["steps_per_second"])
                ));
                assert!(same(work.work, num(&expected["work"])));
                assert_eq!(
                    work.steps,
                    expected.get("steps").map(|s| s.as_u64().unwrap())
                );
            }
            "mark" => {
                let name = row["name"].as_str().unwrap();
                let eta: [Option<Vec<f64>>; 3] = core::array::from_fn(|a| {
                    (!row["eta"][a].is_null()).then(|| floats(&row["eta"][a]))
                });
                let specs = opt_spec_list(&row["specs"]);
                let axes = axes3(&row["axes"]);
                let options = &row["options"];
                let mut mark_options = MarkOptions::default();
                if let Some(v) = options.get("theta") {
                    mark_options.theta = num(v);
                }
                if let Some(v) = options.get("cell_budget") {
                    mark_options.cell_budget = Some(v.as_u64().unwrap());
                }
                if let Some(v) = options.get("work_budget") {
                    mark_options.work_budget = Some(num(v));
                }
                if let Some(v) = options.get("max_candidates") {
                    mark_options.max_candidates = usize_of(v);
                }
                if let Some(v) = options.get("ratio") {
                    mark_options.grading.ratio = num(v);
                }
                if let Some(v) = options.get("growth") {
                    mark_options.grading.growth = num(v);
                }
                let marked = am::mark(&eta, &specs, &axes, mark_options, &am::mesh_work).unwrap();
                let expected = &row["expected"];
                let marks: Vec<(usize, usize)> = expected["marks"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|m| (usize_of(&m[0]), usize_of(&m[1])))
                    .collect();
                assert_eq!(marked.marks, marks, "{name}.marks");
                for a in 0..3 {
                    assert_bits(
                        &format!("{name}.axes[{a}]"),
                        &marked.axes[a],
                        &floats(&expected["axes"][a]),
                    );
                    assert_spec(
                        &format!("{name}.specs[{a}]"),
                        &marked.specs[a],
                        &expected["specs"][a],
                    );
                    match (&marked.reports[a], &expected["reports"][a]) {
                        (None, Value::Null) => {}
                        (Some(report), e) if !e.is_null() => {
                            assert_report(&format!("{name}.reports[{a}]"), report, e)
                        }
                        (r, e) => panic!("{name}.reports[{a}]: {r:?} vs {e}"),
                    }
                }
                for (key, value) in [
                    ("eta_marked", marked.eta_marked),
                    ("eta_total", marked.eta_total),
                    ("work", marked.work),
                    ("predicted_work", marked.predicted_work),
                ] {
                    assert!(
                        same(value, num(&expected[key])),
                        "{name}.{key}: {value:e} vs {}",
                        expected[key]
                    );
                }
                assert_eq!(
                    marked.trimmed,
                    usize_of(&expected["trimmed"]),
                    "{name}.trimmed"
                );
                cases += 1;
            }
            other => panic!("unknown marking row {other}"),
        }
    }
    println!("marking decisions bitwise equal: {cases}");
}

#[test]
fn aggregation_and_stopping_rule_match() {
    for row in rows("misc.json") {
        match row["kind"].as_str().unwrap() {
            "aggregate" => {
                let values = cplxs(&row["values"]);
                let actual = am::aggregate_complex(
                    &floats(&row["positions"]),
                    &values,
                    &floats(&row["nodes"]),
                )
                .unwrap();
                let expected = cplxs(&row["expected"]);
                assert_eq!(actual, expected);
            }
            "aggregate_real" => {
                let actual = am::aggregate_to_intervals(
                    &floats(&row["positions"]),
                    &floats(&row["values"]),
                    &floats(&row["nodes"]),
                )
                .unwrap();
                assert_bits("aggregate_real", &actual, &floats(&row["expected"]));
            }
            "pass_converged" => {
                let entry = |s: f64, estimate: f64, admitted: bool| am::FrequencyRecord {
                    frequency: 1.,
                    s: C64::new(s, 0.),
                    axes: Vec::new(),
                    error_estimate: estimate,
                    hindsight: None,
                    estimate_admitted: admitted,
                    rejection_reasons: Vec::new(),
                };
                let record = [entry(
                    0.5,
                    num(&row["estimate"]),
                    row["admitted"].as_bool().unwrap(),
                )];
                let previous = [entry(num(&row["previous_s"]), 0.02, true)];
                assert_eq!(
                    am::pass_converged(&record, Some(&previous), 0.01),
                    row["expected"].as_bool().unwrap()
                );
                assert!(!am::pass_converged(&record, None, 0.01));
            }
            other => panic!("unknown misc row {other}"),
        }
    }
}

fn csr_real(v: &Value) -> Csr<f64> {
    let shape = v["shape"].as_array().unwrap();
    let m = Csr {
        rows: usize_of(&shape[0]),
        cols: usize_of(&shape[1]),
        indptr: v["indptr"]
            .as_array()
            .unwrap()
            .iter()
            .map(usize_of)
            .collect(),
        indices: v["indices"]
            .as_array()
            .unwrap()
            .iter()
            .map(usize_of)
            .collect(),
        data: floats(&v["data"]),
    };
    m.validate().expect("fixture CSR");
    m
}

fn csr_complex(v: &Value) -> Csr<C64> {
    let shape = v["shape"].as_array().unwrap();
    let m = Csr {
        rows: usize_of(&shape[0]),
        cols: usize_of(&shape[1]),
        indptr: v["indptr"]
            .as_array()
            .unwrap()
            .iter()
            .map(usize_of)
            .collect(),
        indices: v["indices"]
            .as_array()
            .unwrap()
            .iter()
            .map(usize_of)
            .collect(),
        data: cplxs(&v["data"]),
    };
    m.validate().expect("fixture CSR");
    m
}

fn assert_csr_bits(label: &str, actual: &Csr<f64>, expected: &Value) {
    let expected = csr_real(expected);
    assert_eq!(
        (actual.rows, actual.cols),
        (expected.rows, expected.cols),
        "{label}: shape"
    );
    assert_eq!(actual.indptr, expected.indptr, "{label}: indptr");
    assert_eq!(actual.indices, expected.indices, "{label}: indices");
    assert_bits(&format!("{label}.data"), &actual.data, &expected.data);
}

/// The generator's deterministic masses and PEC flags.
fn synthetic_mesh(v: &Value) -> MeshFacts {
    let axes = axes3(&v["axes"]);
    let salt = usize_of(&v["salt"]);
    let period = usize_of(&v["pec_period"]);
    let ne = am::edge_positions(&axes).len();
    let mass = (0..ne)
        .map(|i| (1. + ((7 * i + salt) % 13) as f64 / 13.) * 1e-12)
        .collect();
    let pec = (0..ne)
        .map(|i| u8::from(period > 0 && (5 * i + salt).is_multiple_of(period)))
        .collect();
    MeshFacts { axes, mass, pec }
}

fn breaks_of(v: &Value) -> Option<[Option<Vec<f64>>; 3]> {
    (!v.is_null()).then(|| core::array::from_fn(|a| Some(floats(&v[a]))))
}

#[test]
fn layouts_lagrange_and_nested_prolongations_are_bitwise() {
    let mut nested = 0;
    for row in rows("prolongation.json") {
        match row["kind"].as_str().unwrap() {
            "layout" => {
                let axes = axes3(&row["axes"]);
                let layout: Vec<i64> = row["layout"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_i64().unwrap())
                    .collect();
                assert_eq!(am::native_layout(&axes).to_vec(), layout);
                let positions = am::edge_positions(&axes);
                let expected = row["positions"].as_array().unwrap();
                assert_eq!(positions.len(), expected.len());
                for (p, e) in positions.iter().zip(expected) {
                    assert_bits("edge position", p, &floats(e));
                }
            }
            "lagrange" => {
                let walls = (!row["walls"].is_null()).then(|| {
                    let w = floats(&row["walls"]);
                    (w[0], w[1])
                });
                let breaks = (!row["breaks"].is_null()).then(|| floats(&row["breaks"]));
                let m = am::lagrange(
                    &floats(&row["source"]),
                    &floats(&row["target"]),
                    usize_of(&row["order"]),
                    walls,
                    breaks.as_deref(),
                )
                .unwrap();
                assert_csr_bits("lagrange", &m, &row["expected"]);
            }
            "nested" => {
                let name = row["name"].as_str().unwrap();
                let coarse = synthetic_mesh(&row["coarse"]);
                let fine = synthetic_mesh(&row["fine"]);
                let breaks = breaks_of(&row["breaks"]);
                let p = am::nested_prolongation(
                    &coarse,
                    &fine,
                    usize_of(&row["order"]),
                    breaks.as_ref(),
                )
                .unwrap();
                assert_csr_bits(name, &p, &row["expected"]);
                nested += 1;
            }
            "nested_error" => {
                let coarse = synthetic_mesh(&row["coarse"]);
                let fine = synthetic_mesh(&row["fine"]);
                let message =
                    am::nested_prolongation(&coarse, &fine, usize_of(&row["order"]), None)
                        .expect_err("Python raised")
                        .0;
                assert_eq!(message, row["message"].as_str().unwrap());
            }
            other => panic!("unknown prolongation row {other}"),
        }
    }
    println!("nested prolongations bitwise equal: {nested}");
}

fn system_from(v: &Value) -> System {
    let mesh = MeshFacts {
        axes: axes3(&v["axes"]),
        mass: floats(&v["mass"]),
        pec: v["pec"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| p.as_u64().unwrap() as u8)
            .collect(),
    };
    let mut system = System::new(
        csr_complex(&v["matrix"]),
        cplxs(&v["rhs"]),
        cplxs(&v["functional"]),
        csr_real(&v["lift"]),
        mesh,
    );
    system.s_scale = cplx(&v["s_scale"]);
    system.s_offset = cplx(&v["s_offset"]);
    system.goal_offset = cplx(&v["goal_offset"]);
    system.denominator = (!v["denominator"].is_null()).then(|| cplxs(&v["denominator"]));
    system.validate().expect("fixture system");
    system
}

/// Largest relative difference seen per quantity.
#[derive(Default)]
struct Worst(Vec<(String, f64)>);

impl Worst {
    fn record(&mut self, label: &str, relative: f64) {
        match self.0.iter_mut().find(|(l, _)| l == label) {
            Some(entry) => entry.1 = entry.1.max(relative),
            None => self.0.push((label.to_owned(), relative)),
        }
    }

    fn scalar(&mut self, label: &str, actual: C64, expected: C64) {
        let scale = expected.norm();
        let d = (actual - expected).norm();
        self.record(label, if scale > 0. { d / scale } else { d });
    }

    fn real(&mut self, label: &str, actual: f64, expected: f64) {
        if actual == expected {
            return self.record(label, 0.);
        }
        self.record(label, (actual - expected).abs() / expected.abs());
    }

    fn vector(&mut self, label: &str, actual: &[C64], expected: &[C64]) {
        assert_eq!(actual.len(), expected.len(), "{label}: length");
        let scale = expected.iter().map(|z| z.norm()).fold(0., f64::max);
        let d = actual
            .iter()
            .zip(expected)
            .map(|(a, e)| (a - e).norm())
            .fold(0., f64::max);
        self.record(label, if scale > 0. { d / scale } else { d });
    }

    fn reals(&mut self, label: &str, actual: &[f64], expected: &[f64]) {
        let a: Vec<C64> = actual.iter().map(|x| C64::new(*x, 0.)).collect();
        let e: Vec<C64> = expected.iter().map(|x| C64::new(*x, 0.)).collect();
        self.vector(label, &a, &e);
    }
}

#[test]
fn directional_indicators_match_to_1e12() {
    let all = rows("indicator.json");
    let named = |name: &str| -> &Value {
        all.iter()
            .find(|r| r["kind"] == "system" && r["name"] == name)
            .unwrap_or_else(|| panic!("system {name}"))
    };
    let mut worst = Worst::default();
    let mut cases = 0;
    for row in all.iter().filter(|r| r["kind"] == "indicator") {
        let name = row["name"].as_str().unwrap();
        let mut overall = core::mem::take(&mut worst);
        let current_row = named(row["current"].as_str().unwrap());
        let current = system_from(&current_row["system"]);
        let companion = system_from(&named(row["companion"].as_str().unwrap())["system"]);
        let state = cplxs(&current_row["state"]);
        let adjoint = cplxs(&current_row["adjoint"]);
        let breaks = breaks_of(&row["breaks"]);
        worst.scalar("goal", current.goal(&state).unwrap(), cplx(&row["goal"]));
        if let Some(point) = row.get("point") {
            let (ratio, scale) = current.linearization_point(&state).unwrap().unwrap();
            worst.scalar("linearization ratio", ratio, cplx(&point[0]));
            worst.scalar("linearization scale", scale, cplx(&point[1]));
            let linear = current.linearized(Some((ratio, scale))).unwrap();
            worst.vector(
                "linearized functional",
                &linear.functional,
                &cplxs(&row["linearized_functional"]),
            );
            let t = am::transfer(&current, &companion, 3, breaks.as_ref()).unwrap();
            assert_csr_bits(&format!("{name}.transfer"), &t, &row["transfer"]);
            assert_csr_bits(
                &format!("{name}.lift_weights"),
                &am::lift_weights(&companion.lift),
                &row["lift_weights"],
            );
        }
        let ind = am::directional_indicator(
            &current,
            &companion,
            &state,
            &adjoint,
            usize_of(&row["axis"]),
            usize_of(&row["order"]),
            breaks.as_ref(),
        )
        .unwrap();
        let e = &row["expected"];
        worst.scalar("goal_change", ind.goal_change, cplx(&e["goal_change"]));
        worst.scalar("correction", ind.correction, cplx(&e["correction"]));
        worst.scalar(
            "functional_change",
            ind.functional_change,
            cplx(&e["functional_change"]),
        );
        worst.scalar(
            "goal_prolonged",
            ind.goal_prolonged,
            cplx(&e["goal_prolonged"]),
        );
        worst.vector("slab_change", &ind.slab_change, &cplxs(&e["slab_change"]));
        worst.reals("eta", &ind.eta, &floats(&e["eta"]));
        worst.reals(
            "eta_absolute",
            &ind.eta_absolute,
            &floats(&e["eta_absolute"]),
        );
        worst.real(
            "relative_residual",
            ind.relative_residual,
            num(&e["relative_residual"]),
        );
        worst.real(
            "correction_ratio",
            ind.correction_ratio,
            num(&e["correction_ratio"]),
        );
        if let Some(v) = e.get("prolonged_state") {
            worst.vector("prolonged_state", &ind.prolonged_state, &cplxs(v));
            worst.vector("weight", &ind.weight, &cplxs(&e["weight"]));
            worst.vector("residual", &ind.residual, &cplxs(&e["residual"]));
        }
        let (label, value) = worst
            .0
            .iter()
            .fold(("(all bitwise equal)", 0.), |m, (l, v)| {
                if *v > m.1 { (l.as_str(), *v) } else { m }
            });
        println!("  case {name}: largest {label} {value:.3e}");
        for (label, value) in core::mem::take(&mut worst).0 {
            overall.record(&label, value);
        }
        worst = overall;
        cases += 1;
    }
    println!("directional indicator cases: {cases}; maximum relative differences:");
    for (label, value) in &worst.0 {
        println!("  {label}: {value:.3e}");
    }
    for (label, value) in &worst.0 {
        assert!(
            *value <= INDICATOR_TOLERANCE,
            "{label}: relative difference {value:e} > {INDICATOR_TOLERANCE:e}"
        );
    }
}

#[test]
fn harp_specs_and_case_regeneration_are_bitwise() {
    let all = rows("harp.json");
    let case_named = |name: &str| -> Value {
        all.iter()
            .find(|r| r["kind"] == "harp_case" && r["name"] == name)
            .unwrap_or_else(|| panic!("case {name}"))["case"]
            .clone()
    };
    for row in &all {
        match row["kind"].as_str().unwrap() {
            "harp_case" => {}
            "harp_specs" => {
                let name = row["name"].as_str().unwrap();
                let case = case_named(row["case"].as_str().unwrap());
                let extra: [Vec<f64>; 3] = axes3(&row["extra_anchors"]);
                let specs = am::harp_axis_specs(
                    &case,
                    rule(&row["port_gap_rule"]),
                    [&extra[0], &extra[1], &extra[2]],
                )
                .unwrap();
                for a in 0..3 {
                    assert_spec(&format!("{name}[{a}]"), &specs[a], &row["expected"][a]);
                }
                if let Some(gap) = row.get("hard_gap") {
                    let gap = floats(gap);
                    let mut specs = specs.clone();
                    specs[2] =
                        am::with_targets(&specs[2], &[(gap[0], gap[1], gap[2])], true).unwrap();
                    for a in 0..3 {
                        let (nodes, _, report) =
                            am::graded_axis(&specs[a], Grading::default()).unwrap();
                        assert_bits(
                            &format!("{name}.regenerated[{a}]"),
                            &nodes,
                            &floats(&row["regenerated"][a]),
                        );
                        assert_report(
                            &format!("{name}.regenerated_report[{a}]"),
                            &report,
                            &row["regenerated_reports"][a],
                        );
                    }
                }
            }
            "harp_specs_error" => {
                let mut case = case_named(row["case"].as_str().unwrap());
                let conductors = case["scene"]["conductors"].as_array_mut().unwrap();
                let last = conductors.len() - 1;
                conductors[last]["bounds_m"][0] = Value::from(num(&row["broken_conductor_x0"]));
                let message = am::harp_axis_specs(&case, AxisRule::UniformOdd, [&[], &[], &[]])
                    .expect_err("Python raised")
                    .0;
                assert_eq!(message, row["message"].as_str().unwrap());
            }
            "harp_case_for" => {
                struct Unused;
                impl am::HarmonicOperatorAssembler for Unused {
                    fn assemble(&self, _: &Value, _: f64) -> am::Result<am::HarmonicOperator> {
                        unreachable!("case_for does not assemble")
                    }
                }
                let case = case_named(row["case"].as_str().unwrap());
                let problem =
                    am::HarpHarmonicProblem::new(case, &[60e9], am::DtPolicy::Cfl, Unused).unwrap();
                assert!(same(problem.courant, num(&row["courant"])), "courant");
                let regenerated = problem.case_for(&axes3(&row["axes"])).unwrap();
                assert!(
                    same(
                        regenerated["resource"]["dt_seconds"].as_f64().unwrap(),
                        num(&row["dt_seconds"])
                    ),
                    "dt_seconds"
                );
                for key in ["x", "y", "z"] {
                    assert_bits(
                        &format!("case_for.axes_m.{key}"),
                        &floats(&regenerated["scene"]["mesh"]["axes_m"][key]),
                        &floats(&row["axes_m"][key]),
                    );
                }
            }
            other => panic!("unknown harp row {other}"),
        }
    }
}

fn control_from(layers: &Value, nz: usize) -> am::LayeredGuideControl {
    let layers = layers
        .as_array()
        .unwrap()
        .iter()
        .map(|l| {
            let l = floats(l);
            am::Layer {
                start: l[0],
                stop: l[1],
                epsilon_r: l[2],
                loss: l[3],
            }
        })
        .collect();
    am::LayeredGuideControl::new(0.03, 0.004, 0.01, nz, 20e9, 0.006, layers)
}

#[test]
fn control_assembly_and_closed_form_match() {
    let mut worst = Worst::default();
    for row in rows("control.json") {
        let control = control_from(&row["layers"], usize_of(&row["nz"]));
        worst.real("control scale", control.scale, num(&row["scale"]));
        worst.scalar("control exact", control.exact(), cplx(&row["exact"]));
    }
    // The nz = 2 default control systems of indicator.json.
    let control = control_from(
        &serde_json::json!([
            [0., 0.012, 1., 0.],
            [0.012, 0.018, 6., 0.6],
            [0.018, 0.03, 1., 0.]
        ]),
        2,
    );
    for row in rows("indicator.json") {
        if row["kind"] != "system" || !row["name"].as_str().unwrap().starts_with("control") {
            continue;
        }
        let expected = system_from(&row["system"]);
        let actual = am::AdaptiveProblem::assemble(&control, &expected.mesh.axes, 20e9).unwrap();
        assert_bits("control mass", &actual.mesh.mass, &expected.mesh.mass);
        assert_eq!(actual.mesh.pec, expected.mesh.pec);
        assert_eq!(actual.lift, expected.lift);
        worst.vector("control rhs", &actual.rhs, &expected.rhs);
        worst.vector(
            "control functional",
            &actual.functional,
            &expected.functional,
        );
        worst.scalar("control s_scale", actual.s_scale, expected.s_scale);
        assert_eq!(
            actual.matrix.indptr, expected.matrix.indptr,
            "control matrix pattern"
        );
        assert_eq!(
            actual.matrix.indices, expected.matrix.indices,
            "control matrix pattern"
        );
        worst.vector("control matrix", &actual.matrix.data, &expected.matrix.data);
    }
    println!("control assembly and closed form; maximum relative differences:");
    for (label, value) in &worst.0 {
        println!("  {label}: {value:.3e}");
        assert!(*value <= INDICATOR_TOLERANCE, "{label}: {value:e}");
    }
}

/// Tolerance of S values and estimates from an independent sparse direct
/// solver (banded LU here, SuperLU in Python): conditioning-limited.
const DRIVER_TOLERANCE: f64 = 1e-9;

fn marks_of(v: &Value) -> Vec<(usize, usize)> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|m| (usize_of(&m[0]), usize_of(&m[1])))
        .collect()
}

#[test]
fn adaptive_driver_matches_end_to_end_on_the_control() {
    for row in rows("control.json").iter().filter(|r| r["kind"] == "adapt") {
        let name = row["name"].as_str().unwrap();
        let mut control = control_from(&row["layers"], usize_of(&row["nz"]));
        // The closed form is compared separately; reuse the recorded scale so
        // that the driver comparison isolates the adaptive loop.
        control.scale = num(&row["scale"]);
        let x = floats(&row["x"]);
        let specs = control.specs(&x).unwrap();
        let o = &row["options"];
        let mut options = am::AdaptOptions::new(num(&o["tol"]));
        options.active_axes = o["active_axes"]
            .as_array()
            .unwrap()
            .iter()
            .map(usize_of)
            .collect();
        if let Some(v) = o.get("consecutive") {
            options.consecutive = usize_of(v);
        }
        if let Some(v) = o.get("assumed_order") {
            options.assumed_order = num(v);
        }
        if let Some(v) = o.get("max_passes") {
            options.max_passes = usize_of(v);
        }
        let solve = |system: &System| am::direct_solutions(system, &am::BandedLu);
        let run = am::adapt(&control, &specs, None, &options, &solve, None).unwrap();
        let mut worst = Worst::default();
        assert_eq!(
            run.status.as_str(),
            row["status"].as_str().unwrap(),
            "{name}: status"
        );
        let passes = row["passes"].as_array().unwrap();
        assert_eq!(run.passes.len(), passes.len(), "{name}: passes");
        for (actual, expected) in run.passes.iter().zip(passes) {
            let k = actual.index;
            assert_eq!(k, usize_of(&expected["index"]));
            let nodes: Vec<usize> = expected["nodes"]
                .as_array()
                .unwrap()
                .iter()
                .map(usize_of)
                .collect();
            assert_eq!(actual.nodes.to_vec(), nodes, "{name} pass {k}: nodes");
            assert_eq!(actual.mesh_work.cells, expected["cells"].as_u64().unwrap());
            assert!(
                same(actual.mesh_work.work, num(&expected["work"])),
                "{name} pass {k}: work"
            );
            assert_eq!(
                actual.converged_pass,
                expected["converged_pass"].as_bool().unwrap()
            );
            let fe = &expected["frequencies"][0];
            let fa = &actual.frequencies[0];
            worst.scalar("s", fa.s, cplx(&fe["s"]));
            worst.real(
                "error_estimate",
                fa.error_estimate,
                num(&fe["error_estimate"]),
            );
            assert_eq!(
                fa.estimate_admitted,
                fe["estimate_admitted"].as_bool().unwrap(),
                "{name} pass {k}: admitted"
            );
            let reasons: Vec<&str> = fe["rejection_reasons"]
                .as_array()
                .unwrap()
                .iter()
                .map(|r| r.as_str().unwrap())
                .collect();
            assert_eq!(fa.rejection_reasons, reasons, "{name} pass {k}: reasons");
            match (&fa.hindsight, &fe["hindsight"]) {
                (None, Value::Null) => {}
                (Some((observed, predicted)), e) if !e.is_null() => {
                    worst.real("hindsight observed", *observed, num(&e[0]));
                    worst.real("hindsight predicted", *predicted, num(&e[1]));
                }
                (a, e) => panic!("{name} pass {k}: hindsight {a:?} vs {e}"),
            }
            for (axis, e) in fa.axes.iter().zip(fe["axes"].as_array().unwrap()) {
                assert_eq!(axis.axis, usize_of(&e["axis"]));
                worst.scalar("delta_s", axis.delta_s, cplx(&e["delta_s"]));
                worst.real(
                    "correction_ratio",
                    axis.correction_ratio,
                    num(&e["correction_ratio"]),
                );
                worst.real(
                    "relative_residual",
                    axis.relative_residual,
                    num(&e["relative_residual"]),
                );
                worst.real("cancellation", axis.cancellation, num(&e["cancellation"]));
            }
            match (&actual.marking, &expected["marking"]) {
                (None, Value::Null) => {}
                (Some(m), e) if !e.is_null() => {
                    assert_eq!(m.marks, marks_of(&e["marks"]), "{name} pass {k}: marks");
                    assert_eq!(m.trimmed, usize_of(&e["trimmed"]));
                    assert!(
                        same(m.work, num(&e["work"])),
                        "{name} pass {k}: marking work"
                    );
                    assert!(
                        same(m.predicted_work, num(&e["predicted_work"])),
                        "{name} pass {k}: predicted work"
                    );
                    worst.real("eta_marked", m.eta_marked, num(&e["eta_marked"]));
                    worst.real("eta_total", m.eta_total, num(&e["eta_total"]));
                }
                (a, e) => panic!("{name} pass {k}: marking {a:?} vs {e}"),
            }
        }
        for a in 0..3 {
            assert_bits(
                &format!("{name}.axes[{a}]"),
                &run.axes[a],
                &floats(&row["axes"][a]),
            );
            assert_spec(
                &format!("{name}.specs[{a}]"),
                &run.specs[a],
                &row["specs"][a],
            );
        }
        let v = &row["verification"];
        let s_values: Vec<C64> = run
            .passes
            .last()
            .unwrap()
            .frequencies
            .iter()
            .map(|f| f.s)
            .collect();
        let check = am::verify_by_uniform_refinement(
            &control,
            &run.specs,
            &run.axes,
            &s_values,
            options.tol,
            num(&v["order"]),
            &options.active_axes,
            &solve,
        )
        .unwrap();
        let nodes: Vec<usize> = v["nodes"]
            .as_array()
            .unwrap()
            .iter()
            .map(usize_of)
            .collect();
        assert_eq!(check.nodes.to_vec(), nodes, "{name}: verification nodes");
        assert_eq!(
            check.verified,
            v["verified"].as_bool().unwrap(),
            "{name}: verified"
        );
        let fv = &v["frequencies"][0];
        worst.scalar(
            "verification s_fine",
            check.frequencies[0].s_fine,
            cplx(&fv["s_fine"]),
        );
        worst.real(
            "verification change",
            check.frequencies[0].change,
            num(&fv["change"]),
        );
        println!(
            "adaptive driver {name}: {} passes, status {}; maximum relative differences:",
            run.passes.len(),
            run.status.as_str()
        );
        for (label, value) in &worst.0 {
            println!("  {label}: {value:.3e}");
            assert!(*value <= DRIVER_TOLERANCE, "{name} {label}: {value:e}");
        }
    }
}
