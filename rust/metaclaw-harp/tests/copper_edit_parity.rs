//! Rust/Python parity for the copper edit family (HARP-020 edit bank, PEC toggle
//! bank, CPML equation scaling, harmonic executor; HARP-033 port).
//!
//! Fixtures: tests/fixtures/copper_edit/*.json, written by
//! tools/gen_copper_edit_fixtures.py from the retained Python modules.
//!
//! Tolerances (fixed before comparison, see the HARP-033 port report):
//! * indices, structure, statuses, counts and transitions: exact;
//! * assembled values (curls, operators, maps, symbols): entrywise
//!   |a - p| <= 1e-12 max(|a|, |p|), with an absolute floor of 1e-15 times the
//!   largest entry of the compared array for entries produced by cancellation
//!   (summation order differs from SciPy's linked-list SpGEMM);
//! * linear solves (factor solutions, bank arrays G/Q/R/g, reduced solutions,
//!   outputs): normwise relative difference <= 1e-9, justified by the measured
//!   Python/Rust relative residuals <= 1e-12 times the operator conditioning
//!   of these small fixtures (the two use different LU orderings and pivots);
//! * condition estimates (zgecon-style Hager/Higham): relative <= 1e-6;
//! * GMRES histories (presid/||b||): relative <= 1e-6 per entry.
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use metaclaw_harp::Layout;
use metaclaw_harp::copper_edit::bank::{
    self, BankConfig, BuildOptions, EditBank, ExactUnionWeights, LinearOutputMap, OutputValue,
    QuadraticOptions, QuadraticOutputMap, ResourceBudget,
};
use metaclaw_harp::copper_edit::dense::{DMat, Trans};
use metaclaw_harp::copper_edit::factor::{Factor, SparseLu};
use metaclaw_harp::copper_edit::harmonic::{
    HarmonicExecutor, HarmonicMode, Preconditioner, SolveOptions,
};
use metaclaw_harp::copper_edit::operator::{
    self, CandidateCase, CompiledMesh, CopperEditFamily, DistributedPort, MapSpec, OperatorContext,
    PhysicalOutputPolicy, PortMode, SurfaceMonitorPlan,
};
use metaclaw_harp::copper_edit::reference::{self, ReferenceAdmission, ReferenceConfig};
use metaclaw_harp::copper_edit::sparse::{Csr, norm2};
use metaclaw_harp::copper_edit::symmetry::{EquationScaledFactor, cpml_equation_scale};
use metaclaw_harp::copper_edit::toggle;
use metaclaw_harp::copper_edit::{C64, EditErrorKind};
use serde_json::{Value, json};

const ENTRY_RTOL: f64 = 1e-12;
const ENTRY_FLOOR: f64 = 1e-15;
const SOLVE_RTOL: f64 = 1e-9;
const CONDITION_RTOL: f64 = 1e-6;
const SAMPLE: usize = 13;
const HISTORY_FLOOR: f64 = 1e-10;

/// Residual-justified forward tolerance of a solve with 1-norm condition estimate `condition`.
fn solve_tolerance(condition: f64) -> f64 {
    SOLVE_RTOL.max(16. * f64::EPSILON * condition)
}

fn fixture(name: &str) -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/copper_edit")
        .join(name);
    let text = std::fs::read_to_string(&path)
        .expect("fixture written by tools/gen_copper_edit_fixtures.py");
    let value: Value = serde_json::from_str(&text).expect("fixture JSON");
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
        let table: Vec<f64> = table.as_array().expect("table").iter().map(fnum).collect();
        return v["i"]
            .as_array()
            .expect("index")
            .iter()
            .map(|i| table[i.as_u64().expect("index") as usize])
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
    let flat: Vec<f64> = v
        .as_array()
        .expect("complex array")
        .iter()
        .map(fnum)
        .collect();
    flat.chunks(2).map(|c| C64::new(c[0], c[1])).collect()
}

fn csparse(v: &Value) -> Vec<C64> {
    let mut out = vec![C64::new(0., 0.); v["n"].as_u64().expect("n") as usize];
    for (i, x) in iarr(&v["i"]).into_iter().zip(carr(&v["v"])) {
        out[i] = x;
    }
    out
}

fn csr_c(v: &Value) -> Csr<C64> {
    let shape = iarr(&v["shape"]);
    let data = if v["data"].is_array()
        && v["data"]
            .as_array()
            .is_some_and(|a| a.len() == 2 * iarr(&v["indices"]).len())
    {
        carr(&v["data"])
    } else {
        farr(&v["data"])
            .into_iter()
            .map(|x| C64::new(x, 0.))
            .collect()
    };
    Csr {
        nrows: shape[0],
        ncols: shape[1],
        indptr: iarr(&v["indptr"]),
        indices: iarr(&v["indices"]),
        data,
    }
}

fn csr_f(v: &Value) -> Csr<f64> {
    let shape = iarr(&v["shape"]);
    Csr {
        nrows: shape[0],
        ncols: shape[1],
        indptr: iarr(&v["indptr"]),
        indices: iarr(&v["indices"]),
        data: farr(&v["data"]),
    }
}

fn dense(v: &Value) -> DMat {
    let shape = iarr(&v["shape"]);
    DMat::from_rows(shape[0], shape[1], carr(&v["data"]))
}

fn probe(n: usize, seed: usize) -> Vec<C64> {
    (0..n)
        .map(|k| {
            let re = ((k * 7919 + seed) % 1009) as f64 / 1009. - 0.5;
            let im = ((k * 104729 + 3 * seed) % 997) as f64 / 997. - 0.5;
            C64::new(re, im)
        })
        .collect()
}

/// Running maxima of the comparisons, printed per test (run with --nocapture).
#[derive(Default)]
struct Report {
    entries: BTreeMap<String, f64>,
}

impl Report {
    fn note(&mut self, key: &str, value: f64) {
        let slot = self.entries.entry(key.to_string()).or_insert(0.);
        if value > *slot || value.is_nan() {
            *slot = value;
        }
    }

    /// Entrywise relative comparison with the cancellation floor.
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
        self.note(&format!("{key} (entry rel)"), worst);
    }

    fn real_entries(&mut self, key: &str, actual: &[f64], expected: &[f64]) {
        let a: Vec<C64> = actual.iter().map(|v| C64::new(*v, 0.)).collect();
        let e: Vec<C64> = expected.iter().map(|v| C64::new(*v, 0.)).collect();
        self.entries(key, &a, &e);
    }

    /// Normwise relative comparison for solve results.
    fn solved(&mut self, key: &str, actual: &[C64], expected: &[C64], tolerance: f64) {
        assert_eq!(actual.len(), expected.len(), "{key}: length");
        let diff: Vec<C64> = actual.iter().zip(expected).map(|(a, e)| a - e).collect();
        let rel = norm2(&diff) / norm2(expected).max(f64::MIN_POSITIVE);
        assert!(
            rel <= tolerance,
            "{key}: normwise relative difference {rel:e} > {tolerance:e}"
        );
        self.note(&format!("{key} (normwise rel)"), rel);
    }

    fn scalar(&mut self, key: &str, actual: f64, expected: f64, tolerance: f64) {
        let rel = if actual == expected {
            0.
        } else {
            (actual - expected).abs() / actual.abs().max(expected.abs())
        };
        assert!(
            rel <= tolerance,
            "{key}: rust {actual:e} python {expected:e} relative {rel:e}"
        );
        self.note(&format!("{key} (scalar rel)"), rel);
    }

    fn print(&self, test: &str) {
        for (k, v) in &self.entries {
            eprintln!("[{test}] {k}: {v:.3e}");
        }
    }
}

fn row_entries(report: &mut Report, key: &str, matrix: &Csr<C64>, rows: &Value) {
    for row in rows.as_array().expect("rows") {
        let r = row["row"].as_u64().expect("row") as usize;
        let (cols, vals) = matrix.row(r);
        assert_eq!(
            cols,
            iarr(&row["indices"]).as_slice(),
            "{key} row {r}: column indices"
        );
        report.entries(key, vals, &carr(&row["data"]));
    }
}

// ---------------------------------------------------------------------------
// Context construction from fixture arrays
// ---------------------------------------------------------------------------

fn mesh_from(v: &Value) -> CompiledMesh {
    let layout_v: Vec<i32> = v["layout"]
        .as_array()
        .expect("layout")
        .iter()
        .map(|x| x.as_i64().expect("int") as i32)
        .collect();
    let layout = Layout {
        v: layout_v.try_into().expect("31 layout ints"),
    };
    let ne = layout.count(true);
    let mut pec = vec![0u8; ne];
    for i in iarr(&v["pec"]) {
        pec[i] = 1;
    }
    let axes: Vec<Vec<f64>> = v["axes"]
        .as_array()
        .expect("axes")
        .iter()
        .map(farr)
        .collect();
    CompiledMesh {
        axes: [axes[0].clone(), axes[1].clone(), axes[2].clone()],
        layout,
        widths: farr(&v["widths"]),
        sh: farr(&v["sh"]),
        ie: farr(&v["ie"]),
        mass: farr(&v["mass"]),
        loss: farr(&v["loss"]),
        copper_loss: farr(&v["copper_loss"]),
        dielectric_loss: farr(&v["dielectric_loss"]),
        pec,
        port_indices: iarr(&v["port_indices"]),
        port_g: farr(&v["port_g"]),
        finite_conductor_model: None,
        dispersive: None,
    }
}

fn context_from(v: &Value, base: Option<&OperatorContext>) -> OperatorContext {
    let (mesh, profiles) = match base {
        Some(b) if v.get("mesh").is_none() => (b.mesh.clone(), b.profiles.clone()),
        _ => (mesh_from(&v["mesh"]), farr(&v["profiles"])),
    };
    let representation = v["representation"].clone();
    let port = if representation.is_null() {
        json!({})
    } else {
        json!({"representation": representation})
    };
    let port_mode = (!v["port_mode"].is_null()).then(|| PortMode {
        u: farr(&v["port_mode"]["u"]),
        zero_indices: iarr(&v["port_mode"]["zero_indices"]),
    });
    let distributed_port = (!v["distributed_port"].is_null()).then(|| {
        let d = &v["distributed_port"];
        DistributedPort {
            port_edge_rate: farr(&d["port_edge_rate"]),
            port_edge_drive: farr(&d["port_edge_drive"]),
            port_edge_voltage: farr(&d["port_edge_voltage"]),
            port_loop_indices: iarr(&d["port_loop_indices"]),
            port_loop_weights: farr(&d["port_loop_weights"]),
        }
    });
    OperatorContext {
        case: json!({"scene": {"ports": [port]}}),
        mesh,
        dt: fnum(&v["dt"]),
        frequency: fnum(&v["frequency"]),
        profiles,
        g: farr(&v["g"]),
        port_mode,
        copper_surface: None,
        distributed_port,
        cpml: Value::Null,
        source: "parity fixture arrays".into(),
        material_law: Value::Null,
        surface: None,
        field_plan: None,
        timings: Default::default(),
    }
}

fn check_operator(
    report: &mut Report,
    key: &str,
    op: &operator::DiscreteOperator,
    expected: &Value,
) {
    assert_eq!(
        op.n(),
        expected["n"].as_u64().unwrap() as usize,
        "{key}: dimension"
    );
    assert_eq!(
        op.matrix.nnz(),
        expected["nnz"].as_u64().unwrap() as usize,
        "{key}: nnz"
    );
    if !expected["indptr"].is_null() {
        assert_eq!(op.matrix.indptr, iarr(&expected["indptr"]), "{key}: indptr");
    }
    report.scalar(
        &format!("{key} theta"),
        op.theta,
        fnum(&expected["theta"]),
        0.,
    );
    report.scalar(
        &format!("{key} omega"),
        op.omega,
        fnum(&expected["omega"]),
        1e-15,
    );
    report.scalar(
        &format!("{key} cosine"),
        op.cosine,
        fnum(&expected["cosine"]),
        1e-15,
    );
    row_entries(
        report,
        &format!("{key} operator rows"),
        &op.matrix,
        &expected["rows"],
    );
    row_entries(
        report,
        &format!("{key} ch rows"),
        &op.ch,
        &expected["ch_rows"],
    );
    row_entries(
        report,
        &format!("{key} ce rows"),
        &op.ce,
        &expected["ce_rows"],
    );
    row_entries(
        report,
        &format!("{key} hh rows"),
        &op.hh,
        &expected["hh_rows"],
    );
    row_entries(
        report,
        &format!("{key} he rows"),
        &op.he,
        &expected["he_rows"],
    );
    report.entries(&format!("{key} rhs"), &op.rhs, &csparse(&expected["rhs"]));
    let stride = if expected["indptr"].is_null() {
        29
    } else {
        SAMPLE
    };
    let reduced: Vec<i64> = expected["reduced_index_sample"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap())
        .collect();
    let actual: Vec<i64> = op.reduced_index.iter().step_by(stride).copied().collect();
    assert_eq!(actual, reduced, "{key}: reduced index sample");
    assert_eq!(
        op.free.len(),
        expected["free_count"].as_u64().unwrap() as usize,
        "{key}: free count"
    );
    assert_eq!(
        op.modal_coordinate,
        expected["modal_coordinate"].as_u64().map(|v| v as usize),
        "{key}: modal coordinate"
    );
    if !expected["projected_g"].is_null() {
        let pg: Vec<C64> = op
            .projected_g
            .as_ref()
            .expect("legacy port")
            .iter()
            .map(|v| C64::new(*v, 0.))
            .collect();
        report.entries(
            &format!("{key} projected_g"),
            &pg,
            &csparse(&expected["projected_g"]),
        );
    }
    let lf = op.loss_factor();
    report.real_entries(
        &format!("{key} loss_factor"),
        &[lf.re, lf.im],
        &farr(&expected["loss_factor"]),
    );
    if let Some(d) = &op.distributed {
        let v: Vec<C64> = d.voltage.iter().map(|x| C64::new(*x, 0.)).collect();
        report.entries(
            &format!("{key} distributed voltage"),
            &v,
            &csparse(&expected["distributed_voltage"]),
        );
        report.entries(
            &format!("{key} distributed current"),
            &d.current,
            &csparse(&expected["distributed_current"]),
        );
    }
    let (x, record) = operator::direct_sparse_solve(op, "MD").expect("direct solve");
    let residual = record["relative_residual"].as_f64().unwrap();
    assert!(
        residual <= 1e-12,
        "{key}: Rust direct relative residual {residual:e}"
    );
    report.note(&format!("{key} rust direct relative residual"), residual);
    report.note(
        &format!("{key} python direct relative residual"),
        fnum(&expected["relative_residual"]),
    );
    let sample: Vec<C64> = x.iter().step_by(stride).copied().collect();
    report.solved(
        &format!("{key} solution sample"),
        &sample,
        &carr(&expected["solution_sample"]),
        SOLVE_RTOL,
    );
    report.solved(
        &format!("{key} port voltage"),
        &[op.port_voltage(&x)],
        &carr(&expected["port_voltage"]),
        SOLVE_RTOL,
    );
    report.solved(
        &format!("{key} port current"),
        &[op.port_current(&x)],
        &carr(&expected["port_current"]),
        SOLVE_RTOL,
    );
    report.solved(
        &format!("{key} s11"),
        &[op.s11(&x)],
        &carr(&expected["s11"]),
        SOLVE_RTOL,
    );
}

// ---------------------------------------------------------------------------
// Harmonic executor
// ---------------------------------------------------------------------------

#[test]
fn generic_harmonic_executor_matches_python() {
    let f = fixture("harmonic_generic.json");
    let mut report = Report::default();
    let curl = csr_f(&f["curl"]);
    let loss = farr(&f["loss_rate"]);
    let g = farr(&f["g"]);
    let ports = f["ports"].as_u64().unwrap() as usize;
    let resistances = farr(&f["resistances"]);
    let dt = fnum(&f["dt"]);
    for row in f["rows"].as_array().unwrap() {
        let mode = if row["mode"] == "continuous" {
            HarmonicMode::Continuous
        } else {
            HarmonicMode::Discrete
        };
        let executor = HarmonicExecutor::new(
            &curl,
            &loss,
            Some(dt),
            mode,
            Some((&g, ports)),
            &resistances,
        )
        .expect("executor");
        let omega = fnum(&row["omega"]);
        let key = row["mode"].as_str().unwrap();
        let (wd, cosine) = executor.symbols(omega).unwrap();
        report.scalar(&format!("{key} wd"), wd, fnum(&row["wd"]), 1e-15);
        report.scalar(
            &format!("{key} cosine"),
            cosine,
            fnum(&row["cosine"]),
            1e-15,
        );
        let x = probe(
            executor.dimension,
            row["probe_seed"].as_u64().unwrap() as usize,
        );
        report.entries(
            &format!("{key} apply"),
            &executor.apply(omega, &x).unwrap(),
            &carr(&row["apply"]),
        );
        report.entries(
            &format!("{key} diagonal"),
            &executor.diagonal(omega).unwrap(),
            &carr(&row["diagonal"]),
        );
        let assembled = executor.assemble(omega, 5000).unwrap();
        let expected = csr_c(&row["assembled"]);
        assert_eq!(assembled.indptr, expected.indptr, "{key}: assembled indptr");
        assert_eq!(
            assembled.indices, expected.indices,
            "{key}: assembled indices"
        );
        report.entries(&format!("{key} assembled"), &assembled.data, &expected.data);
        let source = executor
            .source(omega, Some(&[C64::new(1., 0.), C64::new(0., 0.5)]))
            .unwrap();
        report.entries(&format!("{key} source"), &source, &carr(&row["source"]));
        report.entries(
            &format!("{key} port voltage"),
            &executor.port_voltage(omega, &x).unwrap(),
            &carr(&row["port_voltage"]),
        );
        for (name, expected) in row["solves"].as_object().unwrap() {
            let (pre, rest) = name.split_once('_').unwrap();
            let options = if rest == "short" {
                SolveOptions {
                    rtol: 1e-10,
                    restart: 3,
                    max_cycles: 2,
                    ..Default::default()
                }
            } else {
                SolveOptions {
                    rtol: rest.parse().unwrap(),
                    restart: 24,
                    max_cycles: 12,
                    ..Default::default()
                }
            };
            let preconditioner = match pre {
                "none" => Preconditioner::None,
                "jacobi" => Preconditioner::Jacobi,
                _ => Preconditioner::Ideal,
            };
            let outcome = executor
                .solve(omega, &source, preconditioner, &options, None)
                .unwrap();
            let label = format!("{key} solve {name}");
            assert_eq!(
                outcome.status,
                expected["status"].as_str().unwrap(),
                "{label}: status"
            );
            assert_eq!(
                outcome.iterations,
                expected["iterations"].as_u64().unwrap() as usize,
                "{label}: iterations"
            );
            assert_eq!(
                outcome.info,
                expected["info"].as_u64().map(|v| v as usize),
                "{label}: info"
            );
            let history: Vec<f64> = farr(&expected["history"]);
            assert_eq!(
                outcome.preconditioned_residual_history.len(),
                history.len(),
                "{label}: history length"
            );
            for (a, e) in outcome.preconditioned_residual_history.iter().zip(&history) {
                // presid/||b|| is relative: below 1e-10 the Krylov space already holds the solution and the
                // values are rounding (true residuals ~1e-12 on both sides); only the floor is checked there.
                if a.max(*e) > HISTORY_FLOOR {
                    report.scalar(&format!("{label} history"), *a, *e, 1e-6);
                } else {
                    assert!(
                        a.max(*e) <= HISTORY_FLOOR,
                        "{label}: history {a:e} vs {e:e}"
                    );
                }
            }
            let produced = outcome
                .solution
                .as_ref()
                .or(outcome.candidate.as_ref())
                .unwrap();
            let reference = if expected["solution"].is_null() {
                carr(&expected["candidate"])
            } else {
                carr(&expected["solution"])
            };
            let tolerance = if rest == "short" { 1e-6 } else { SOLVE_RTOL };
            report.solved(&format!("{label} x"), produced, &reference, tolerance);
            let (a, e) = (
                outcome.true_relative_residual.unwrap(),
                fnum(&expected["true_relative_residual"]),
            );
            if a.max(e) > 1e-8 {
                report.scalar(&format!("{label} true residual"), a, e, 1e-4);
            } else {
                assert!(
                    a <= 1e-8 && e <= 1e-8,
                    "{label}: true residuals {a:e} / {e:e}"
                );
                report.note(
                    &format!("{label} true residual (both below 1e-8)"),
                    a.max(e),
                );
            }
        }
    }
    let discrete =
        HarmonicExecutor::new(&curl, &loss, Some(dt), HarmonicMode::Discrete, None, &[50.])
            .unwrap();
    let error = discrete
        .apply(
            core::f64::consts::PI / dt,
            &vec![C64::new(0., 0.); discrete.dimension],
        )
        .unwrap_err();
    assert_eq!(error.message, f["errors"]["nyquist"].as_str().unwrap());
    let continuous =
        HarmonicExecutor::new(&curl, &loss, None, HarmonicMode::Continuous, None, &[50.]).unwrap();
    let error = continuous
        .apply(0., &vec![C64::new(0., 0.); continuous.dimension])
        .unwrap_err();
    assert_eq!(error.message, f["errors"]["zero_omega"].as_str().unwrap());
    report.print("generic_harmonic_executor");
}

// ---------------------------------------------------------------------------
// Antenna operator, executor, symmetry and toggle bank
// ---------------------------------------------------------------------------

#[test]
fn antenna_operator_executor_symmetry_and_toggle_match_python() {
    let f = fixture("antenna_aux.json");
    let mut report = Report::default();
    let context = context_from(&f["legacy"]["context"], None);
    let op = operator::assemble_operator(&context).expect("assemble");
    check_operator(&mut report, "legacy", &op, &f["legacy"]["operator"]);

    let h = &f["harmonic"];
    let executor = HarmonicExecutor::from_context(&context).expect("antenna executor");
    let omega = fnum(&h["omega"]);
    assert_eq!(
        executor.dimension,
        h["dimension"].as_u64().unwrap() as usize
    );
    let rows = iarr(&h["rows"]);
    let p = probe(
        executor.dimension,
        h["probe_seed"].as_u64().unwrap() as usize,
    );
    let applied = executor.apply(omega, &p).unwrap();
    let diagonal = executor.diagonal(omega).unwrap();
    report.entries(
        "antenna executor apply",
        &rows.iter().map(|&r| applied[r]).collect::<Vec<_>>(),
        &carr(&h["apply"]),
    );
    report.entries(
        "antenna executor diagonal",
        &rows.iter().map(|&r| diagonal[r]).collect::<Vec<_>>(),
        &carr(&h["diagonal"]),
    );
    report.entries(
        "antenna executor source",
        &executor.source(omega, None).unwrap(),
        &csparse(&h["source"]),
    );
    report.entries(
        "antenna executor port voltage",
        &executor.port_voltage(omega, &p).unwrap(),
        &carr(&h["port_voltage"]),
    );
    // Executor against its explicit oracle (assemble_operator at omega / 2 pi), as the Python adapter documents.
    let mut oracle_context = context.clone();
    oracle_context.frequency = omega / (2. * core::f64::consts::PI);
    let oracle = operator::assemble_operator(&oracle_context)
        .unwrap()
        .matrix
        .matvec_c(&p);
    report.entries("antenna executor vs assembled oracle", &applied, &oracle);

    let s = &f["symmetry"];
    let (scale, scaled, receipt) =
        cpml_equation_scale(&op, &context).expect("symmetric CPML scaling admitted");
    let sample: Vec<C64> = scale.iter().step_by(SAMPLE).copied().collect();
    report.entries("cpml equation scale", &sample, &carr(&s["scale_sample"]));
    report.scalar(
        "cpml |scale| min",
        receipt["absolute_scale_min"].as_f64().unwrap(),
        fnum(&s["absolute_scale_min"]),
        1e-14,
    );
    report.scalar(
        "cpml |scale| max",
        receipt["absolute_scale_max"].as_f64().unwrap(),
        fnum(&s["absolute_scale_max"]),
        1e-14,
    );
    let defect = receipt["transpose_symmetry"]["off_diagonal_row_scaled_defect"]
        .as_f64()
        .unwrap();
    assert!(
        defect <= 128. * f64::EPSILON,
        "scaled operator symmetry defect {defect:e}"
    );
    report.note("cpml rust symmetry defect", defect);
    report.note(
        "cpml python symmetry defect",
        fnum(&s["proof"]["off_diagonal_row_scaled_defect"]),
    );
    report.scalar(
        "cpml max offdiag",
        receipt["transpose_symmetry"]["maximum_off_diagonal_coefficient"]
            .as_f64()
            .unwrap(),
        fnum(&s["proof"]["maximum_off_diagonal_coefficient"]),
        ENTRY_RTOL,
    );
    assert_eq!(scaled.nnz(), op.matrix.nnz());
    let scaled_factor = EquationScaledFactor::new(&op.matrix, &scale, "MD").expect("scaled factor");
    let plain = SparseLu::factorize(&op.matrix, "MD").expect("factor");
    let b = probe(op.n(), 11);
    let banded = SparseLu::factorize(&op.matrix, "RCM").expect("RCM factor");
    for trans in [Trans::N, Trans::T, Trans::H] {
        let reference = plain.solve(&b, trans).unwrap();
        report.solved(
            &format!("RCM vs MD factor {trans:?}"),
            &banded.solve(&b, trans).unwrap(),
            &reference,
            SOLVE_RTOL,
        );
    }
    report.note("MD factor nnz", plain.factor_nnz() as f64);
    report.note("RCM factor nnz", banded.factor_nnz() as f64);
    for trans in [Trans::N, Trans::T, Trans::H] {
        let a = scaled_factor
            .solve(&b, trans)
            .expect("scaled solve passes the original residual");
        let c = plain.solve(&b, trans).unwrap();
        report.solved(
            &format!("scaled vs plain factor {trans:?}"),
            &a,
            &c,
            SOLVE_RTOL,
        );
    }

    let t = &f["toggle"];
    let slots: BTreeMap<String, Vec<usize>> = t["slots"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| (k.clone(), iarr(v)))
        .collect();
    let mut bank = toggle::prepare(&op, &slots, &plain, 5, 1e-10, None).expect("toggle bank");
    assert_eq!(bank.union, iarr(&t["union"]));
    report.solved("toggle G", &bank.g.data, &dense(&t["G"]).data, SOLVE_RTOL);
    report.solved("toggle z0", &bank.z0, &carr(&t["z0"]), SOLVE_RTOL);
    report.solved("toggle h", &bank.h, &carr(&t["h"]), SOLVE_RTOL);
    report.solved("toggle v0", &[bank.v0], &carr(&t["v0"]), SOLVE_RTOL);
    for result in t["results"].as_array().unwrap() {
        let tiles: Vec<&str> = result["tiles"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        let outcome = bank.port_voltage(&tiles);
        if let Some(message) = result.get("error") {
            let error = outcome.expect_err("python refused this combination");
            assert_eq!(error.kind, EditErrorKind::PecBank, "{tiles:?}: {message}");
            continue;
        }
        let v = outcome.expect("python admitted this combination");
        report.solved(
            &format!("toggle voltage {tiles:?}"),
            &[v],
            &carr(&result["voltage"]),
            SOLVE_RTOL,
        );
        assert_eq!(
            bank.last_diagnostics["constraints"],
            result["diagnostics"]["constraints"]
        );
        assert!(
            bank.last_diagnostics["backward_error"].as_f64().unwrap() <= toggle::MAX_BACKWARD_ERROR
        );
        report.scalar(
            &format!("toggle cancellation {tiles:?}"),
            bank.last_diagnostics["cancellation"].as_f64().unwrap(),
            fnum(&result["diagnostics"]["cancellation"]),
            1e-6,
        );
        report.solved(
            &format!("toggle s11 {tiles:?}"),
            &[bank.s11(&tiles).unwrap()],
            &carr(&result["s11"]),
            SOLVE_RTOL,
        );
    }
    report.print("antenna_aux");
}

#[test]
fn antenna_port_variants_match_python() {
    let base = fixture("antenna_aux.json");
    let f = fixture("antenna_variants.json");
    let mut report = Report::default();
    let legacy = context_from(&base["legacy"]["context"], None);
    for (name, variant) in f["variants"].as_object().unwrap() {
        assert!(
            variant.get("error").is_none(),
            "{name}: python refused: {}",
            variant["error"]
        );
        let context = if variant.get("context_from").is_some() {
            let mut c = legacy.clone();
            c.frequency = fnum(&variant["frequency"]);
            c
        } else {
            context_from(&variant["context"], Some(&legacy))
        };
        let op = operator::assemble_operator(&context).expect("assemble variant");
        check_operator(&mut report, name, &op, &variant["operator"]);
    }
    report.print("antenna_variants");
}

// ---------------------------------------------------------------------------
// Bank algebra
// ---------------------------------------------------------------------------

fn quadratic_from(v: &Value) -> QuadraticOutputMap {
    QuadraticOutputMap::new(
        v["name"].as_str().unwrap(),
        csr_c(&v["factor"]),
        csr_c(&v["kernel"]),
        v["identity"].clone(),
        QuadraticOptions {
            variable_local_factor: fnum(&v["variable_local_factor"]),
            local_kind: Some(v["local_kind"].as_str().unwrap().into()),
            union_coordinates: (!v["union_coordinates"].is_null())
                .then(|| iarr(&v["union_coordinates"])),
            union_baseline_weight: (!v["union_baseline_weight"].is_null())
                .then(|| farr(&v["union_baseline_weight"])),
            weight_roundoff_tolerance: fnum(&v["weight_roundoff_tolerance"]),
            weight_source: Some(v["weight_source"].as_str().unwrap().into()),
            ..Default::default()
        },
    )
    .expect("quadratic map")
}

fn dense_to_csr(m: &DMat) -> Csr<C64> {
    let (mut r, mut c, mut v) = (vec![], vec![], vec![]);
    for i in 0..m.rows {
        for j in 0..m.cols {
            if m.at(i, j) != C64::new(0., 0.) {
                r.push(i);
                c.push(j);
                v.push(m.at(i, j));
            }
        }
    }
    Csr::from_triplets(m.rows, m.cols, &r, &c, &v)
}

fn check_arrays(report: &mut Report, key: &str, bank: &EditBank, expected: &Value) {
    report.solved(
        &format!("{key} G"),
        &bank.g.data,
        &dense(&expected["G"]).data,
        SOLVE_RTOL,
    );
    report.solved(
        &format!("{key} z0"),
        &bank.z0,
        &carr(&expected["z0"]),
        SOLVE_RTOL,
    );
    for entry in &bank.linear {
        let e = &expected["linear"][&entry.name];
        report.solved(
            &format!("{key} Q[{}]", entry.name),
            &entry.q.data,
            &dense(&e["Q"]).data,
            SOLVE_RTOL,
        );
        report.solved(
            &format!("{key} y0[{}]", entry.name),
            &entry.y0,
            &carr(&e["y0"]),
            SOLVE_RTOL,
        );
    }
    for entry in &bank.quadratic {
        let e = &expected["quadratic"][&entry.name];
        if e["R"].get("shape").is_some() {
            report.solved(
                &format!("{key} R[{}]", entry.name),
                &entry.r.data,
                &dense(&e["R"]).data,
                SOLVE_RTOL,
            );
        } else {
            report.solved(
                &format!("{key} diag R[{}]", entry.name),
                &entry.r.diagonal(),
                &carr(&e["R"]["diagonal"]),
                SOLVE_RTOL,
            );
            report.solved(
                &format!("{key} R0[{}]", entry.name),
                entry.r.row(0),
                &carr(&e["R"]["row0"]),
                SOLVE_RTOL,
            );
        }
        report.solved(
            &format!("{key} g[{}]", entry.name),
            &entry.g,
            &carr(&e["g"]),
            SOLVE_RTOL,
        );
        report.scalar(
            &format!("{key} p0[{}]", entry.name),
            entry.p0,
            fnum(&e["p0"]),
            SOLVE_RTOL,
        );
        if !e["p0_union"].is_null() {
            report.scalar(
                &format!("{key} p0_union[{}]", entry.name),
                entry.p0_union,
                fnum(&e["p0_union"]),
                SOLVE_RTOL,
            );
        }
        assert_eq!(
            entry.strategy.as_deref(),
            e["strategy"].as_str(),
            "{key}: strategy of {}",
            entry.name
        );
    }
}

fn check_candidate(report: &mut Report, key: &str, candidate: &bank::Candidate, expected: &Value) {
    assert_eq!(
        candidate.status,
        expected["status"].as_str().unwrap(),
        "{key}: status ({:?})",
        candidate.reason
    );
    assert_eq!(
        candidate.result_kind,
        expected["result_kind"].as_str().unwrap(),
        "{key}: result kind"
    );
    let solve = &expected["solve"];
    let condition = solve
        .get("condition_1norm_estimate")
        .filter(|c| !c.is_null())
        .map(fnum)
        .unwrap_or(1.);
    let tolerance = solve_tolerance(if condition.is_finite() { condition } else { 1. });
    if expected["j"].is_null() {
        assert!(
            candidate.j.is_none(),
            "{key}: Rust produced j where Python did not"
        );
    } else {
        report.solved(
            &format!("{key} j"),
            candidate.j.as_ref().unwrap(),
            &carr(&expected["j"]),
            tolerance,
        );
        report.solved(
            &format!("{key} z"),
            candidate.z.as_ref().unwrap(),
            &carr(&expected["z"]),
            tolerance,
        );
    }
    let outputs = expected["outputs"].as_object().unwrap();
    assert_eq!(
        candidate.outputs.names().len(),
        outputs.len(),
        "{key}: output roster"
    );
    for (name, value) in outputs {
        match candidate
            .outputs
            .get(name)
            .unwrap_or_else(|| panic!("{key}: missing output {name}"))
        {
            OutputValue::Linear(v) => {
                report.solved(&format!("{key} output {name}"), v, &carr(value), tolerance)
            }
            OutputValue::Quadratic(p) => {
                report.scalar(&format!("{key} output {name}"), *p, fnum(value), tolerance)
            }
        }
    }
    if let Some(c) = solve
        .get("condition_1norm_estimate")
        .filter(|c| !c.is_null())
    {
        let actual = fnum(&candidate.diagnostics["solve"]["condition_1norm_estimate"]);
        // A refused (numerically singular) system only has to be refused on both sides; its estimate is rounding noise.
        if fnum(c) <= 1e12 {
            report.scalar(&format!("{key} condition"), actual, fnum(c), CONDITION_RTOL);
        } else {
            assert!(
                actual > 1e12,
                "{key}: Rust condition {actual:e} admitted where Python refused {}",
                fnum(c)
            );
        }
    }
    for residual in [
        "relative_residual",
        "scaled_relative_residual",
        "original_relative_residual",
        "original_scaled_relative_residual",
    ] {
        if let Some(e) = solve.get(residual) {
            let a = fnum(&candidate.diagnostics["solve"][residual]);
            let threshold = 1e-10;
            assert_eq!(
                a <= threshold,
                fnum(e) <= threshold,
                "{key}: {residual} gate side (rust {a:e}, python {})",
                fnum(e)
            );
            report.note(&format!("{key} rust {residual}"), a);
        }
    }
    if let Some(e) = solve.get("precision_floor_exceeding_states") {
        assert_eq!(
            &candidate.diagnostics["solve"]["precision_floor_exceeding_states"], e,
            "{key}: precision floor count"
        );
    }
    if let Some(correction) = solve.get("correction") {
        let actual = &candidate.diagnostics["solve"]["original_residual_correction"];
        for k in ["triggered", "applied_steps", "accepted"] {
            assert_eq!(&actual[k], &correction[k], "{key}: correction {k}");
        }
    }
    if expected["transition"].get("available") == Some(&json!(true)) {
        for k in [
            "identical_to_accepted",
            "changed_bank_coordinates",
            "numerical_update_rank",
            "zero_relative_to_baseline",
        ] {
            assert_eq!(
                &candidate.transition[k], &expected["transition"][k],
                "{key}: transition {k}"
            );
        }
    }
}

#[test]
fn bank_algebra_matches_python() {
    let f = fixture("bank_algebra.json");
    let mut report = Report::default();
    let a = csr_c(&f["A"]);
    let b = carr(&f["b"]);
    let union = iarr(&f["union"]);
    let c = dense_to_csr(&dense(&f["C"]));
    for (label, run) in f["runs"].as_object().unwrap() {
        let maps: Vec<Arc<QuadraticOutputMap>> = run["quadratic_maps"]
            .as_array()
            .unwrap()
            .iter()
            .map(|q| Arc::new(quadratic_from(q)))
            .collect();
        for strategy in ["projected_scratch", "adjoint_solves", "disk_scratch"] {
            let scratch = std::env::temp_dir()
                .join(format!("copper-edit-parity-{}-{label}", std::process::id()));
            let budget = if strategy == "disk_scratch" {
                ResourceBudget::new(1 << 30, 1 << 30, Some(scratch.clone())).unwrap()
            } else {
                ResourceBudget::new(1 << 30, 0, None).unwrap()
            };
            let mut options = BuildOptions::new(
                json!({"fixture": "nonsymmetric-complex", "seed": 2026, "n": a.nrows}),
                budget,
            );
            options.config = BankConfig {
                batch_columns: 4,
                quadratic_strategy: strategy.into(),
                ..Default::default()
            };
            options.linear_maps = vec![Arc::new(
                LinearOutputMap::new("linear", c.clone(), json!({"kind": "test_linear"})).unwrap(),
            )];
            options.quadratic_maps = maps.clone();
            let mut bank = bank::build_bank(&a, &b, &union, options).expect("bank");
            let mut expected_arrays = run["arrays"].clone();
            for q in expected_arrays["quadratic"]
                .as_object_mut()
                .unwrap()
                .values_mut()
            {
                q["strategy"] = json!(strategy);
            }
            check_arrays(
                &mut report,
                &format!("{label}/{strategy}"),
                &bank,
                &expected_arrays,
            );
            if strategy == "disk_scratch" {
                let cleanup = &bank.ledger["scratch_cleanup"];
                assert!(
                    cleanup
                        .as_object()
                        .unwrap()
                        .values()
                        .all(|v| v["removed"] == json!(true) && v["disk_backed"] == json!(true))
                );
                let _ = std::fs::remove_dir(&scratch);
            }
            if strategy != "projected_scratch" {
                continue;
            }
            for expected in run["candidates"].as_array().unwrap() {
                let name = expected["design_id"].as_str().unwrap();
                let values = carr(&expected["values"]);
                let delta = if expected["kind"] == "general" {
                    let m = union.len();
                    bank::general_delta(
                        name,
                        DMat::from_rows(m, m, values),
                        &bank.token,
                        None,
                        None,
                        None,
                    )
                    .unwrap()
                } else {
                    bank::diagonal_delta(name, values, &bank.token, None, None, None, None).unwrap()
                };
                let candidate = bank.evaluate(name, &delta, None).expect("evaluate");
                check_candidate(
                    &mut report,
                    &format!("{label}/{name}"),
                    &candidate,
                    expected,
                );
                if let Some(x) = expected.get("materialized") {
                    let state = bank.materialize(&candidate).unwrap();
                    report.solved(
                        &format!("{label}/{name} materialized"),
                        &state,
                        &carr(x),
                        SOLVE_RTOL,
                    );
                    let residual = bank.full_order_residual(&candidate, &state).unwrap();
                    assert!(
                        residual <= bank.config.factor_residual_threshold,
                        "{label}/{name}: full-order residual {residual:e}"
                    );
                    let from_state = bank.outputs_from_state(&state, &delta).unwrap();
                    for (output, value) in &candidate.outputs.0 {
                        report.solved(
                            &format!("{label}/{name} state-route {output}"),
                            &from_state.get(output).unwrap().as_vec(),
                            &value.as_vec(),
                            SOLVE_RTOL,
                        );
                    }
                }
            }
            for key in [
                "evaluation_count",
                "prepared_update_count",
                "identical_control_count",
                "rejected_candidates",
                "materialization_count",
            ] {
                assert_eq!(
                    bank.counters.get(key),
                    run["counters"][key].as_f64().unwrap(),
                    "{label}: counter {key}"
                );
            }
            // Transactions: commit, stale commit, reject.
            let zero = bank::diagonal_delta(
                "again",
                vec![C64::new(0., 0.); union.len()],
                &bank.token,
                None,
                None,
                None,
                None,
            )
            .unwrap();
            let first = bank.evaluate("again", &zero, None).unwrap();
            let second = bank.evaluate("again2", &zero, None).unwrap();
            if bank.maintenance_due {
                // The singular delta raised the condition flag: the bank refuses candidates until reverification.
                assert_eq!(first.status, "maintenance_required");
                assert_eq!(bank.commit(&first)["committed"], json!(false));
            } else {
                assert_eq!(bank.commit(&first)["committed"], json!(true));
                let stale = bank.commit(&second);
                assert_eq!(stale["committed"], json!(false));
            }
            assert_eq!(bank.reject(&second)["accepted_state_changed"], json!(false));
            let foreign = bank::diagonal_delta(
                "foreign",
                vec![C64::new(0., 0.); union.len()],
                "other-bank",
                None,
                None,
                None,
                None,
            )
            .unwrap();
            assert_eq!(
                bank.evaluate("foreign", &foreign, None).unwrap().status,
                "rejected_binding"
            );
            bank.close();
        }
    }
    report.print("bank_algebra");
}

// ---------------------------------------------------------------------------
// Reference route
// ---------------------------------------------------------------------------

fn tiny_bank(problem: &Value, tolerance: f64) -> EditBank {
    let union = iarr(&problem["union"]);
    let w0 = farr(&problem["w0"]);
    let factor = fnum(&problem["factor"]);
    let l_di = dense(&problem["L_di"]);
    let l_cu = dense(&problem["L_cu"]);
    let linear = vec![Arc::new(
        LinearOutputMap::new(
            "y",
            dense_to_csr(&dense(&problem["C"])),
            json!({"kind": "tiny_linear"}),
        )
        .unwrap(),
    )];
    let quadratic = vec![
        Arc::new(
            QuadraticOutputMap::fixed(
                "rad",
                dense_to_csr(&dense(&problem["L_rad"])),
                dense_to_csr(&dense(&problem["J_rad"])),
                json!({"kind": "tiny_rad"}),
            )
            .unwrap(),
        ),
        Arc::new(
            QuadraticOutputMap::fixed(
                "di",
                dense_to_csr(&l_di),
                Csr::identity(l_di.rows),
                json!({"kind": "tiny_di"}),
            )
            .unwrap(),
        ),
        Arc::new(
            QuadraticOutputMap::new(
                "cu",
                dense_to_csr(&l_cu),
                Csr::identity(l_cu.rows),
                json!({"kind": "tiny_cu"}),
                QuadraticOptions {
                    variable_local_factor: factor,
                    local_kind: Some(bank::COMPACT_KIND.into()),
                    union_coordinates: Some(union.clone()),
                    union_baseline_weight: Some(w0.clone()),
                    weight_roundoff_tolerance: tolerance,
                    weight_source: Some(bank::EXACT_WEIGHTS.into()),
                    ..Default::default()
                },
            )
            .unwrap(),
        ),
    ];
    let mut options = BuildOptions::new(
        json!({"kind": "tiny_reference_fixture", "n": union.len()}),
        ResourceBudget::new(1 << 28, 0, None).unwrap(),
    );
    options.config = BankConfig {
        condition_flag_triggers_maintenance: false,
        ..Default::default()
    };
    options.linear_maps = linear;
    options.quadratic_maps = quadratic;
    bank::build_bank(
        &dense_to_csr(&dense(&problem["A0"])),
        &carr(&problem["b"]),
        &union,
        options,
    )
    .expect("tiny bank")
}

fn design_delta(
    bank: &EditBank,
    problem: &Value,
    design: &str,
    weights: &[f64],
) -> bank::EditDelta {
    let w0 = farr(&problem["w0"]);
    let factor = fnum(&problem["factor"]);
    let d: Vec<C64> = weights
        .iter()
        .zip(&w0)
        .map(|(w, b)| {
            metaclaw_harp::copper_edit::sparse::cdiv(C64::new(0., w - b), C64::new(factor, 0.))
        })
        .collect();
    let exact: BTreeMap<String, ExactUnionWeights> = [(
        "cu".to_string(),
        ExactUnionWeights::new("cu", weights, &bank.token, design, "test oracle weights").unwrap(),
    )]
    .into_iter()
    .collect();
    bank::diagonal_delta(
        design,
        d,
        &bank.token,
        None,
        Some(json!({"weights": weights})),
        None,
        Some(exact),
    )
    .unwrap()
}

#[test]
fn reference_route_matches_python() {
    let f = fixture("reference_tiny.json");
    let mut report = Report::default();
    for label in ["default", "strong"] {
        let fx = &f[label];
        let problem = &fx["problem"];
        let mut bank = tiny_bank(problem, fnum(&fx["tolerance"]));
        check_arrays(&mut report, label, &bank, &fx["arrays"]);
        let peak = fx["estimate"]["peak_bytes"].as_u64().unwrap();
        let estimate = reference::estimate_reference_bytes(bank.m, false, true).unwrap();
        assert_eq!(estimate, fx["estimate"], "{label}: estimate record");
        reference::prepare_reference(&mut bank, ReferenceAdmission::new(peak).unwrap(), None)
            .expect("prepare reference");
        {
            let view = bank.reference.as_ref().unwrap();
            let tolerance = solve_tolerance(fnum(&fx["background"]["condition_1norm_estimate"]));
            report.note(&format!("{label} background solve tolerance"), tolerance);
            report.solved(
                &format!("{label} Db"),
                view.db.as_ref().unwrap(),
                &carr(&fx["view"]["Db"]),
                0.,
            );
            report.solved(
                &format!("{label} jb"),
                view.jb.as_ref().unwrap(),
                &carr(&fx["view"]["jb"]),
                tolerance,
            );
            report.solved(
                &format!("{label} zb"),
                view.zb.as_ref().unwrap(),
                &carr(&fx["view"]["zb"]),
                tolerance,
            );
            report.solved(
                &format!("{label} Gb"),
                &view.gb.as_ref().unwrap().data,
                &dense(&fx["view"]["Gb"]).data,
                tolerance,
            );
            for key in [
                "removed_states",
                "zero_weight_states",
                "precision_limited_states",
            ] {
                assert_eq!(
                    view.background[key], fx["background"][key],
                    "{label}: background {key}"
                );
            }
            report.scalar(
                &format!("{label} background condition"),
                fnum(&view.background["condition_1norm_estimate"]),
                fnum(&fx["background"]["condition_1norm_estimate"]),
                CONDITION_RTOL,
            );
            report.scalar(
                &format!("{label} diagonal cancellation"),
                fnum(&view.background["diagonal_cancellation_max"]),
                fnum(&fx["background"]["diagonal_cancellation_max"]),
                SOLVE_RTOL,
            );
        }
        for row in fx["designs"].as_array().unwrap() {
            let design = row["design"].as_str().unwrap();
            let weights = farr(&row["weights"]);
            let default = bank
                .evaluate(
                    design,
                    &design_delta(&bank, problem, design, &weights),
                    None,
                )
                .unwrap();
            check_candidate(
                &mut report,
                &format!("{label}/{design} default"),
                &default,
                &row["default"],
            );
            let routed = bank
                .evaluate(
                    design,
                    &design_delta(&bank, problem, design, &weights),
                    Some(reference::ROUTE),
                )
                .unwrap();
            check_candidate(
                &mut report,
                &format!("{label}/{design} reference"),
                &routed,
                &row["reference"],
            );
            if let Some(e) = row["reference"]["solve"].get("precision_floor_max") {
                report.scalar(
                    &format!("{label}/{design} floor"),
                    fnum(&routed.diagnostics["solve"]["precision_floor_max"]),
                    fnum(e),
                    SOLVE_RTOL,
                );
            }
        }
        // Lifetime: close releases the arrays and detaches; later route use is refused explicitly.
        let record = reference::close_attached(&mut bank).unwrap();
        assert_eq!(record["detached_from_bank"], json!(true));
        let zero = vec![C64::new(0., 0.); bank.m];
        let delta = bank::diagonal_delta(
            "ZERO",
            zero,
            &bank.token,
            None,
            None,
            None,
            bank.baseline_exact_weights("ZERO").unwrap(),
        )
        .unwrap();
        assert_eq!(
            bank.evaluate("ZERO", &delta, Some(reference::ROUTE))
                .unwrap()
                .status,
            "reference_unavailable"
        );
        bank.close();
    }
    // Compact reconstruction maintenance on an accepted reference candidate.
    let fx = &f["default"];
    let problem = &fx["problem"];
    let mut bank = tiny_bank(problem, fnum(&fx["tolerance"]));
    reference::prepare_reference(
        &mut bank,
        ReferenceAdmission::new(1 << 24).unwrap(),
        Some(ReferenceConfig::default()),
    )
    .unwrap();
    let weights = farr(&fx["designs"][4]["weights"]);
    let design = fx["designs"][4]["design"].as_str().unwrap();
    let candidate = bank
        .evaluate(
            design,
            &design_delta(&bank, problem, design, &weights),
            Some(reference::ROUTE),
        )
        .unwrap();
    assert_eq!(bank.commit(&candidate)["committed"], json!(true));
    let record = bank
        .reconstruct_retained_accepted(&ReferenceAdmission::new(1 << 24).unwrap())
        .unwrap();
    assert_eq!(record["passed"], json!(true), "{record}");
    report.note(
        "compact reconstruction max relative difference",
        fnum(&record["max_relative_difference"]),
    );
    report.print("reference_route");
}

// ---------------------------------------------------------------------------
// Compiled coupon family and native bank
// ---------------------------------------------------------------------------

fn surface_from(v: &Value) -> SurfaceMonitorPlan {
    let terms = farr(&v["terms"]);
    SurfaceMonitorPlan {
        indices: iarr(&v["indices"]),
        magnetic: iarr(&v["magnetic"]).into_iter().map(|m| m != 0).collect(),
        scales: farr(&v["scales"]),
        terms: terms
            .chunks(6)
            .map(|c| [c[0], c[1], c[2], c[3], c[4], c[5]])
            .collect(),
        loss_start: v["loss_start"].as_u64().unwrap() as usize,
        bounds_m: farr(&v["bounds_m"]),
        monitors: 0,
    }
}

fn candidate_mesh(base: &CompiledMesh, diff: &Value) -> CompiledMesh {
    let mut mesh = base.clone();
    for ((i, loss), copper) in iarr(&diff["indices"])
        .into_iter()
        .zip(farr(&diff["loss"]))
        .zip(farr(&diff["copper_loss"]))
    {
        mesh.loss[i] = loss;
        mesh.copper_loss[i] = copper;
    }
    mesh
}

#[test]
fn coupon_family_and_native_bank_match_python() {
    let f = fixture("family_coupon.json");
    let mut report = Report::default();
    let mut context = context_from(&f["context"], None);
    context.surface = Some(surface_from(&f["surface"]));
    let base_mesh = context.mesh.clone();
    let candidate_meshes: BTreeMap<String, CompiledMesh> = f["candidates"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| (k.clone(), candidate_mesh(&base_mesh, v)))
        .collect();
    let mut family =
        CopperEditFamily::new(context.clone(), "coupon invariants".into(), "D0").expect("family");
    let candidates: Vec<(String, CandidateCase)> = candidate_meshes
        .iter()
        .map(|(k, mesh)| {
            (
                k.clone(),
                CandidateCase {
                    mesh: mesh.clone(),
                    invariant_view: "coupon invariants".into(),
                    finite_conductor: false,
                    payload: Some(json!({"design": k})),
                },
            )
        })
        .collect();
    family.prepare(&candidates).expect("prepare");
    assert_eq!(family.union_native, iarr(&f["union_native"]));
    assert_eq!(family.union_reduced, iarr(&f["union_reduced"]));
    assert_eq!(
        family.operator.n(),
        f["operator"]["n"].as_u64().unwrap() as usize
    );
    assert_eq!(
        family.operator.matrix.nnz(),
        f["operator"]["nnz"].as_u64().unwrap() as usize
    );
    for (design, expected) in f["designs"].as_object().unwrap() {
        let row = &family.designs[design];
        assert_eq!(
            row.support_count,
            expected["support_count"].as_u64().unwrap() as usize,
            "{design}"
        );
        assert_eq!(
            row.added_dof_count,
            expected["added_dof_count"].as_u64().unwrap() as usize,
            "{design}"
        );
        assert_eq!(
            row.removed_dof_count,
            expected["removed_dof_count"].as_u64().unwrap() as usize,
            "{design}"
        );
        assert_eq!(
            row.copper_delta_status,
            expected["copper_delta_status"].as_str().unwrap(),
            "{design}"
        );
        report.real_entries(
            &format!("{design} union copper weight"),
            &row.union_copper_weight,
            &farr(&expected["union_copper_weight"]),
        );
    }
    let policy = family.copper_map_policy();
    for (k, v) in f["copper_policy"].as_object().unwrap() {
        if v.is_f64() {
            report.scalar(
                &format!("copper policy {k}"),
                policy[k].as_f64().unwrap(),
                fnum(v),
                ENTRY_RTOL,
            );
        } else {
            assert_eq!(&policy[k], v, "copper policy {k}");
        }
    }
    let spec = MapSpec {
        fields: false,
        ..Default::default()
    };
    let compile_meshes = candidate_meshes.clone();
    let compile_context = context.clone();
    let compile =
        move |payload: &Value| -> Result<OperatorContext, metaclaw_harp::copper_edit::EditError> {
            let mut c = compile_context.clone();
            if let Some(design) = payload["design"].as_str() {
                c.mesh = compile_meshes[design].clone();
            }
            Ok(c)
        };
    // One bank serves both routes (debug-profile cost): the reference designs are evaluated first, then the
    // view is closed and the default route runs; evaluate() never commits, so each result equals a fresh bank's.
    // This test also exercises the non-default RCM order; the antenna test covers MD.
    let fallback = operator::make_fallback(spec, "RCM", compile);
    let budget = ResourceBudget::new(2 << 30, 0, None).unwrap();
    // The condition flag of the default C19 solve would put the bank into maintenance and block the
    // commit/reverification check below; it does not change any evaluated or fallback result.
    let config = BankConfig {
        ordering: "RCM".into(),
        condition_flag_triggers_maintenance: false,
        ..Default::default()
    };
    let mut bank = operator::build_native_bank(
        &family,
        budget,
        spec,
        config,
        &PhysicalOutputPolicy::default(),
        Some(fallback),
    )
    .expect("native bank");
    check_arrays(&mut report, "coupon", &bank, &f["arrays"]);
    reference::prepare_reference(&mut bank, ReferenceAdmission::new(1 << 28).unwrap(), None)
        .expect("reference");
    let expected = f["reference"].as_array().unwrap();
    for (k, design) in ["C01", "C07", "C19"].iter().enumerate() {
        let candidate = bank
            .evaluate(
                design,
                &family.delta(design).unwrap(),
                Some(reference::ROUTE),
            )
            .unwrap();
        check_candidate(
            &mut report,
            &format!("coupon reference {design}"),
            &candidate,
            &expected[k],
        );
    }
    {
        let view = bank.reference.as_ref().unwrap();
        let tolerance =
            solve_tolerance(fnum(&expected[3]["background"]["condition_1norm_estimate"]));
        report.solved(
            "coupon reference Db",
            view.db.as_ref().unwrap(),
            &carr(&expected[3]["Db"]),
            1e-15,
        );
        report.solved(
            "coupon reference zb",
            view.zb.as_ref().unwrap(),
            &carr(&expected[3]["zb"]),
            tolerance,
        );
    }
    reference::close_attached(&mut bank).expect("attached view");
    for row in f["evaluations"].as_array().unwrap() {
        let design = row["design"].as_str().unwrap();
        let delta = family.delta(design).unwrap();
        let imag: Vec<f64> = delta.diagonal().unwrap().iter().map(|v| v.im).collect();
        report.real_entries(
            &format!("{design} delta imag"),
            &imag,
            &farr(&row["delta_imag"]),
        );
        let (candidate, physical) =
            operator::evaluate_design(&mut bank, &family, design, None, None).expect("evaluate");
        check_candidate(
            &mut report,
            &format!("coupon {design}"),
            &candidate,
            &row["default"],
        );
        for (k, v) in row["physical"].as_object().unwrap() {
            report.scalar(
                &format!("coupon {design} {k}"),
                physical[k].as_f64().unwrap(),
                fnum(v),
                SOLVE_RTOL,
            );
        }
    }
    // Transaction plus scheduled reverification: commit C07, then one charged fresh full solve of the
    // accepted design through the fallback must reproduce every bank output (Python semantics).
    let delta = family.delta("C07").unwrap();
    let accepted = bank.evaluate("C07", &delta, None).unwrap();
    assert_eq!(bank.commit(&accepted)["committed"], json!(true));
    let record = bank.reverify_accepted().expect("reverification");
    assert_eq!(record["passed"], json!(true), "{record}");
    report.note(
        "coupon C07 reverification max relative difference",
        fnum(&record["max_relative_difference"]),
    );
    assert_eq!(bank.commits_since_reverification, 0);
    bank.close();
    report.print("coupon_family");
}
