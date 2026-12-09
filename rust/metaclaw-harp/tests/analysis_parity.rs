//! Rust/Python parity for the solver-analysis helpers (HARP-033): GCI,
//! resonance location, nested-grid prolongation, goal-oriented estimates,
//! geometry admissibility and reverse checks, native PEC mask attestation and
//! memory admission.
//!
//! Fixtures: tests/fixtures/analysis/*.json, written by
//! tools/gen_analysis_fixtures.py from the retained Python functions. Records
//! must have identical keys, JSON number kinds, strings and booleans. Numbers
//! must be equal or within 1e-12 relative difference; each section's maximum
//! difference is printed (`--nocapture`). Goal-estimate vectors are compared
//! normwise (max |difference| / max |expected|) because their sparse-product
//! and LU summation orders differ from SciPy's. Refusals must have the same
//! Python exception class and message. Non-finite floats are the strings
//! "inf", "-inf" and "nan"; complex numbers are [re, im].
use std::collections::BTreeMap;
use std::path::PathBuf;

use metaclaw_harp::analysis::discretization_error::{
    self as de, Csr, EdgeMesh, GciValues, GoalOperator, Scalar, TransposeSolve,
};
use metaclaw_harp::analysis::geometry_admissibility::{
    self as ga, CompiledMesh, ConductorExtent, PortLocation,
};
use metaclaw_harp::analysis::native_mask::{
    self as nm, DeclaredLowering, InstalledNative, LocalOwnership,
};
use metaclaw_harp::analysis::{AnalysisError, C64, ErrorKind, memory_admission as ma};
use nalgebra::{DMatrix, DVector};
use serde_json::{Map, Value, json};

const TOLERANCE: f64 = 1e-12;

fn load(name: &str) -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/analysis")
        .join(name);
    let text = std::fs::read_to_string(&path).expect("fixture written by the generator");
    let value: Value = serde_json::from_str(&text).expect("fixture JSON");
    assert_eq!(value["schema"], "metaclaw.harp-analysis-parity/1");
    value
}

fn num(v: &Value) -> f64 {
    match v {
        Value::String(s) => match s.as_str() {
            "inf" => f64::INFINITY,
            "-inf" => f64::NEG_INFINITY,
            "nan" => f64::NAN,
            other => panic!("unexpected float string {other}"),
        },
        other => other.as_f64().expect("number"),
    }
}

fn enc(x: f64) -> Value {
    if x.is_nan() {
        json!("nan")
    } else if x.is_infinite() {
        json!(if x > 0. { "inf" } else { "-inf" })
    } else {
        json!(x)
    }
}

fn cenc(z: C64) -> Value {
    json!([enc(z.re), enc(z.im)])
}

fn cdec(v: &Value) -> C64 {
    C64::new(num(&v[0]), num(&v[1]))
}

fn floats(v: &Value) -> Vec<f64> {
    v.as_array().expect("list").iter().map(num).collect()
}

fn complexes(v: &Value) -> Vec<C64> {
    v.as_array().expect("list").iter().map(cdec).collect()
}

fn usizes(v: &Value) -> Vec<usize> {
    v.as_array()
        .expect("list")
        .iter()
        .map(|x| x.as_u64().expect("index") as usize)
        .collect()
}

fn error_value(e: &AnalysisError) -> Value {
    let mut error = json!({"class": e.kind.python_class(), "message": e.message});
    if let Some(plan) = &e.memory_plan {
        error["memory_plan"] = (**plan).clone();
    }
    json!({"error": error})
}

/// Expected value of a fixture case: either `expected` or `{"error": ...}`.
fn expected_of(case: &Value, key: &str) -> Value {
    match case.get("error") {
        Some(e) => json!({"error": e}),
        None => case[key].clone(),
    }
}

#[derive(Default)]
struct Section {
    compared: usize,
    max_relative: f64,
    mismatches: Vec<String>,
}

impl Section {
    fn number(&mut self, path: &str, a: f64, e: f64) {
        self.compared += 1;
        if a == e || (a.is_nan() && e.is_nan()) {
            return;
        }
        let relative = (a - e).abs() / e.abs().max(a.abs());
        if relative > self.max_relative {
            self.max_relative = relative;
        }
        if relative.is_nan() || relative > TOLERANCE {
            self.mismatches
                .push(format!("{path}: {a:e} != {e:e} (relative {relative:e})"));
        }
    }

    fn compare(&mut self, path: &str, actual: &Value, expected: &Value) {
        match (actual, expected) {
            (Value::Object(a), Value::Object(e)) => {
                for (k, x) in a {
                    match e.get(k) {
                        Some(y) => self.compare(&format!("{path}.{k}"), x, y),
                        None => self.mismatches.push(format!("{path}.{k}: only in Rust")),
                    }
                }
                for k in e.keys().filter(|k| !a.contains_key(*k)) {
                    self.mismatches.push(format!("{path}.{k}: only in Python"));
                }
            }
            (Value::Array(a), Value::Array(e)) => {
                if a.len() != e.len() {
                    self.mismatches
                        .push(format!("{path}: length {} != {}", a.len(), e.len()));
                    return;
                }
                for (i, (x, y)) in a.iter().zip(e).enumerate() {
                    self.compare(&format!("{path}[{i}]"), x, y);
                }
            }
            (Value::Number(a), Value::Number(e)) => {
                if a.is_f64() != e.is_f64() {
                    self.mismatches
                        .push(format!("{path}: number kind {a} vs {e}"));
                } else if a.is_f64() {
                    self.number(path, a.as_f64().unwrap(), e.as_f64().unwrap());
                } else if a != e {
                    self.mismatches.push(format!("{path}: {a} != {e}"));
                } else {
                    self.compared += 1;
                }
            }
            _ => {
                if actual != expected {
                    self.mismatches
                        .push(format!("{path}: {actual} != {expected}"));
                } else {
                    self.compared += 1;
                }
            }
        }
    }

    /// Normwise vector comparison: max |a-e| / max |e|.
    fn vector(&mut self, path: &str, actual: &[C64], expected: &[C64]) {
        if actual.len() != expected.len() {
            self.mismatches.push(format!(
                "{path}: length {} != {}",
                actual.len(),
                expected.len()
            ));
            return;
        }
        let scale = expected.iter().map(|z| z.norm()).fold(0., f64::max);
        let worst = actual
            .iter()
            .zip(expected)
            .map(|(a, e)| (a - e).norm())
            .fold(0., f64::max);
        self.compared += actual.len();
        let relative = if scale > 0. { worst / scale } else { worst };
        if relative > self.max_relative {
            self.max_relative = relative;
        }
        if relative.is_nan() || relative > TOLERANCE {
            self.mismatches
                .push(format!("{path}: normwise relative difference {relative:e}"));
        }
    }

    fn finish(self, name: &str) {
        println!(
            "{name}: {} values compared, max relative difference {:e}",
            self.compared, self.max_relative
        );
        assert!(
            self.mismatches.is_empty(),
            "{name}: {} mismatches:\n{}",
            self.mismatches.len(),
            self.mismatches
                .iter()
                .take(40)
                .cloned()
                .collect::<Vec<_>>()
                .join("\n")
        );
    }
}

// ---------------------------------------------------------------- GCI

fn gci_value(r: &de::GridConvergence) -> Value {
    json!({
        "observed_order": enc(r.observed_order),
        "extrapolated": match r.extrapolated {
            Scalar::Real(x) => enc(x),
            Scalar::Complex(z) => cenc(z),
        },
        "gci_fine": enc(r.gci_fine),
        "asymptotic_ratio": enc(r.asymptotic_ratio),
        "status": r.status.as_str(),
    })
}

#[test]
fn grid_convergence_matches_python() {
    let fixture = load("discretization.json");
    let mut section = Section::default();
    for (i, case) in fixture["gci"].as_array().unwrap().iter().enumerate() {
        let spacings = floats(&case["spacings"]);
        let bounds = floats(&case["p_bounds"]);
        let safety = num(&case["safety"]);
        let result = if case["kind"] == "complex" {
            let values = complexes(&case["values"]);
            de::grid_convergence(GciValues::Complex(&values), &spacings, safety, &bounds)
        } else {
            let values = floats(&case["values"]);
            de::grid_convergence(GciValues::Real(&values), &spacings, safety, &bounds)
        };
        let actual = match result {
            Ok(r) => gci_value(&r),
            Err(e) => error_value(&e),
        };
        section.compare(
            &format!("gci[{i}]"),
            &actual,
            &expected_of(case, "expected"),
        );
    }
    section.finish("grid_convergence");
}

#[test]
fn resonance_frequency_matches_python() {
    let fixture = load("discretization.json");
    let mut section = Section::default();
    for (i, case) in fixture["resonance"].as_array().unwrap().iter().enumerate() {
        let result = de::resonance_frequency(
            &floats(&case["frequencies_hz"]),
            &complexes(&case["s11"]),
            num(&case["near_hz"]),
            num(&case["half_window_hz"]),
        );
        let actual = match result {
            Ok(r) => {
                json!({"frequency_hz": enc(r.frequency_hz), "db": enc(r.db), "flag": r.flag.as_str()})
            }
            Err(e) => error_value(&e),
        };
        section.compare(
            &format!("resonance[{i}]"),
            &actual,
            &expected_of(case, "expected"),
        );
    }
    section.finish("resonance_frequency");
}

// ---------------------------------------------------------------- prolongation

struct OwnedMesh {
    axes: [Vec<f64>; 3],
    layout: Vec<i32>,
    ne: usize,
    mass: Vec<f64>,
    pec: Vec<u8>,
}

impl OwnedMesh {
    fn from_record(record: &Value, mutation: &Value) -> Self {
        let mut axes = [0, 1, 2].map(|q| floats(&record["axes"][q]));
        let mut layout: Vec<i32> = record["layout"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap() as i32)
            .collect();
        let mut mass = floats(&record["mass"]);
        let mut pec = vec![0u8; mass.len()];
        for i in usizes(&record["pec"]) {
            pec[i] = 1;
        }
        if let Some(m) = mutation.get("axis_delta") {
            let (q, node) = (
                m[0].as_u64().unwrap() as usize,
                m[1].as_u64().unwrap() as usize,
            );
            axes[q][node] += num(&m[2]);
        }
        if let Some(m) = mutation.get("axis_shift") {
            let q = m[0].as_u64().unwrap() as usize;
            let delta = num(&m[1]);
            for x in &mut axes[q] {
                *x += delta;
            }
        }
        if let Some(m) = mutation.get("axis_set") {
            axes[m[0].as_u64().unwrap() as usize] = floats(&m[1]);
        }
        if let Some(m) = mutation.get("layout_delta") {
            layout[m[0].as_u64().unwrap() as usize] += m[1].as_i64().unwrap() as i32;
        }
        if let Some(m) = mutation.get("mass_set") {
            mass[m[0].as_u64().unwrap() as usize] = num(&m[1]);
        }
        Self {
            axes,
            layout,
            ne: record["ne"].as_u64().unwrap() as usize,
            mass,
            pec,
        }
    }

    fn view(&self) -> EdgeMesh<'_> {
        EdgeMesh {
            axes: [&self.axes[0], &self.axes[1], &self.axes[2]],
            layout: &self.layout,
            ne: self.ne,
            mass: &self.mass,
            pec: &self.pec,
        }
    }
}

fn csr_value(m: &Csr<f64>) -> Value {
    json!({"rows": m.rows, "cols": m.cols, "indptr": m.indptr, "indices": m.indices,
           "data": m.data.iter().map(|&x| enc(x)).collect::<Vec<_>>()})
}

#[test]
fn prolongation_matches_python() {
    let fixture = load("discretization.json");
    let meshes = &fixture["meshes"];
    let mut section = Section::default();
    for (i, case) in fixture["prolongation"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        let coarse = OwnedMesh::from_record(
            &meshes[case["coarse"].as_str().unwrap()],
            &case["coarse_mutation"],
        );
        let fine = OwnedMesh::from_record(
            &meshes[case["fine"].as_str().unwrap()],
            &case["fine_mutation"],
        );
        let actual = match de::prolongation(&coarse.view(), &fine.view()) {
            Ok((matrix, provenance)) => {
                json!({"matrix": csr_value(&matrix), "provenance": provenance.to_json()})
            }
            Err(e) => error_value(&e),
        };
        section.compare(
            &format!("prolongation[{i}]"),
            &actual,
            &expected_of(case, "expected"),
        );
    }
    section.finish("prolongation");
}

// ---------------------------------------------------------------- goal estimate

fn csr_real(record: &Value) -> Csr<f64> {
    Csr {
        rows: record["rows"].as_u64().unwrap() as usize,
        cols: record["cols"].as_u64().unwrap() as usize,
        indptr: usizes(&record["indptr"]),
        indices: usizes(&record["indices"]),
        data: floats(&record["data"]),
    }
}

fn csr_complex(record: &Value) -> Csr<C64> {
    Csr {
        rows: record["rows"].as_u64().unwrap() as usize,
        cols: record["cols"].as_u64().unwrap() as usize,
        indptr: usizes(&record["indptr"]),
        indices: usizes(&record["indices"]),
        data: complexes(&record["data"]),
    }
}

struct OwnedOperator {
    record: Value,
    lift: Csr<f64>,
    matrix: Csr<C64>,
    g: Vec<f64>,
    rhs: Vec<C64>,
}

impl OwnedOperator {
    fn new(systems: &Value, name: &str) -> Self {
        let record = match systems["bases"].get(name) {
            Some(r) => r.clone(),
            None => {
                let variant = &systems["variants"][name];
                let mut merged = systems["bases"][variant["base"].as_str().unwrap()].clone();
                for (k, v) in variant["set"].as_object().unwrap() {
                    merged[k] = v.clone();
                }
                merged
            }
        };
        Self {
            lift: csr_real(&record["lift"]),
            matrix: csr_complex(&record["matrix"]),
            g: floats(&record["projected_g"]),
            rhs: complexes(&record["rhs"]),
            record,
        }
    }

    fn view(&self) -> GoalOperator<'_> {
        let r = &self.record;
        GoalOperator {
            dt: num(&r["dt"]),
            frequency: num(&r["frequency"]),
            native_edges: r["native_edges"].as_u64().unwrap() as usize,
            theta: num(&r["theta"]),
            omega: num(&r["omega"]),
            cosine: num(&r["cosine"]),
            distributed: r["distributed"].as_bool().unwrap(),
            lift: &self.lift,
            projected_g: &self.g,
            matrix: &self.matrix,
            rhs: &self.rhs,
        }
    }
}

/// Dense LU stand-in for SuperLU/PARDISO in the bilinear transpose protocol.
struct DenseFactor {
    forward: nalgebra::LU<C64, nalgebra::Dyn, nalgebra::Dyn>,
    transpose: nalgebra::LU<C64, nalgebra::Dyn, nalgebra::Dyn>,
}

impl DenseFactor {
    fn new(m: &Csr<C64>) -> Self {
        let mut dense = DMatrix::from_element(m.rows, m.cols, C64::new(0., 0.));
        for r in 0..m.rows {
            for k in m.indptr[r]..m.indptr[r + 1] {
                dense[(r, m.indices[k])] += m.data[k];
            }
        }
        Self {
            transpose: dense.transpose().lu(),
            forward: dense.lu(),
        }
    }
}

impl TransposeSolve for DenseFactor {
    fn solve(&self, rhs: &[C64], transpose: bool) -> Result<Vec<C64>, AnalysisError> {
        let b = DVector::from_column_slice(rhs);
        let lu = if transpose {
            &self.transpose
        } else {
            &self.forward
        };
        let x = lu
            .solve(&b)
            .ok_or_else(|| AnalysisError::new(ErrorKind::Runtime, "singular test matrix"))?;
        Ok(x.iter().copied().collect())
    }
}

#[test]
fn goal_oriented_estimate_matches_python() {
    let fixture = load("discretization.json");
    let systems = &fixture["systems"];
    let mut section = Section::default();
    for case in fixture["goal"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let coarse_mesh = OwnedMesh::from_record(
            &fixture["meshes"][case["coarse_mesh"].as_str().unwrap()],
            &json!({}),
        );
        let fine_mesh = OwnedMesh::from_record(
            &fixture["meshes"][case["fine_mesh"].as_str().unwrap()],
            &json!({}),
        );
        let (mut p, _) =
            de::prolongation(&coarse_mesh.view(), &fine_mesh.view()).expect("goal prolongation");
        if case["drop_last_row"].as_bool().unwrap() {
            p.rows -= 1;
            p.indptr.pop();
            let end = p.indptr[p.rows];
            p.indices.truncate(end);
            p.data.truncate(end);
        }
        let coarse = OwnedOperator::new(systems, case["coarse"].as_str().unwrap());
        let fine = OwnedOperator::new(systems, case["fine"].as_str().unwrap());
        let coarse_factor = DenseFactor::new(&coarse.matrix);
        let fine_factor = DenseFactor::new(&fine.matrix);
        let result = if case["mode"] == "exact" {
            de::goal_oriented_estimate_exact(
                &coarse.view(),
                &fine.view(),
                &p,
                &coarse_factor,
                &fine_factor,
            )
        } else {
            let (residual, correction) = match case["limits"].as_array() {
                Some(l) => (num(&l[0]), num(&l[1])),
                None => (de::DEFAULT_RESIDUAL_LIMIT, de::DEFAULT_CORRECTION_LIMIT),
            };
            de::goal_oriented_estimate(
                &coarse.view(),
                &fine.view(),
                &p,
                &coarse_factor,
                None,
                residual,
                correction,
            )
        };
        let expected = expected_of(case, "expected");
        let r = match result {
            Ok(r) => r,
            Err(e) => {
                section.compare(&format!("goal.{name}"), &error_value(&e), &expected);
                continue;
            }
        };
        let actual = json!({
            "J_coarse": cenc(r.j_coarse), "J_prolongated": cenc(r.j_prolongated),
            "correction": cenc(r.correction), "J_est": cenc(r.j_est), "admitted": r.admitted,
            "rejection_reasons": r.rejection_reasons, "relative_residual": enc(r.relative_residual),
            "correction_ratio": enc(r.correction_ratio), "s11_coarse": cenc(r.s11_coarse),
            "s11_prolongated": cenc(r.s11_prolongated), "s11_est": cenc(r.s11_est),
            "exact_adjoint": r.exact_adjoint,
            "provenance": {"frequency_hz": enc(r.frequency_hz),
                           "dt_seconds": [enc(r.dt_seconds[0]), enc(r.dt_seconds[1])],
                           "temporal_discretization_change": r.temporal_discretization_change,
                           "adjoint": de::GoalEstimate::ADJOINT},
        });
        let mut scalars = expected.clone();
        for (key, vector) in [
            ("prolonged_state", &r.prolonged_state),
            ("fine_residual", &r.fine_residual),
            ("fine_adjoint", &r.fine_adjoint),
        ] {
            if let Some(e) = scalars.as_object_mut().unwrap().remove(key) {
                section.vector(&format!("goal.{name}.{key}"), vector, &complexes(&e));
            }
        }
        section.compare(&format!("goal.{name}"), &actual, &scalars);
    }
    section.finish("goal_oriented_estimate");
}

// ---------------------------------------------------------------- geometry

fn resolve(value: &Value, scenes: &Value) -> Value {
    match value {
        Value::Object(map) if map.len() == 1 && map.contains_key("$scene") => {
            scenes[map["$scene"].as_str().unwrap()].clone()
        }
        Value::Object(map) if map.len() == 1 && map.contains_key("$conductors") => {
            scenes[map["$conductors"].as_str().unwrap()]["conductors"].clone()
        }
        Value::Object(map) if map.len() == 1 && map.contains_key("$port_bounds") => {
            scenes[map["$port_bounds"].as_str().unwrap()]["ports"][0]["sheet_bounds_m"].clone()
        }
        Value::Object(map) => Value::Object(
            map.iter()
                .map(|(k, v)| (k.clone(), resolve(v, scenes)))
                .collect::<Map<_, _>>(),
        ),
        Value::Array(items) => Value::Array(items.iter().map(|v| resolve(v, scenes)).collect()),
        other => other.clone(),
    }
}

fn ok_or_error(result: Result<(), AnalysisError>) -> Value {
    match result {
        Ok(()) => json!({"ok": true}),
        Err(e) => error_value(&e),
    }
}

fn option(kwargs: &Value, key: &str) -> Option<f64> {
    kwargs.get(key).filter(|v| !v.is_null()).map(num)
}

#[test]
fn geometry_scene_checks_match_python() {
    let fixture = load("geometry.json");
    let scenes = &fixture["scenes"];
    let mut section = Section::default();
    let mut by_function: BTreeMap<String, usize> = BTreeMap::new();
    for (i, case) in fixture["scene"].as_array().unwrap().iter().enumerate() {
        let function = case["function"].as_str().unwrap();
        *by_function.entry(function.to_string()).or_default() += 1;
        let args = resolve(&case["args"], scenes);
        let kwargs = &case["kwargs"];
        let result = match function {
            "check_self_intersection" => {
                let rings: Vec<Vec<(f64, f64)>> = args[0]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|ring| {
                        ring.as_array()
                            .unwrap()
                            .iter()
                            .map(|p| (num(&p[0]), num(&p[1])))
                            .collect()
                    })
                    .collect();
                ga::check_self_intersection(&rings)
            }
            "check_zero_width_copper" => ga::check_zero_width_copper(&args[0]),
            "check_disconnected_feed" => ga::check_disconnected_feed(&args[0]),
            "check_short_circuit" => ga::check_short_circuit(&args[0]),
            "check_minimum_width_spacing" => ga::check_minimum_width_spacing(
                &args[0],
                option(kwargs, "min_width_m"),
                option(kwargs, "min_spacing_m"),
            ),
            "validate_admissibility" => ga::validate_admissibility(
                &args[0],
                option(kwargs, "min_width_m"),
                option(kwargs, "min_spacing_m"),
            ),
            other => panic!("unknown function {other}"),
        };
        section.compare(
            &format!("scene[{i}].{function}"),
            &ok_or_error(result),
            &expected_of(case, "expected"),
        );
    }
    println!("geometry scene cases per function: {by_function:?}");
    section.finish("geometry_scene_checks");
}

struct OwnedCompiled {
    axes: [Vec<f64>; 3],
    mass: Vec<f64>,
    pec: Vec<u8>,
    loss: Option<Vec<f64>>,
    ports: Vec<usize>,
}

impl OwnedCompiled {
    fn new(record: &Value, mutation: &Value) -> Self {
        let axes = [0, 1, 2].map(|q| floats(&record["axes"][q]));
        let mut mass = floats(&record["mass"]);
        let ne = mass.len();
        let pec_indices = usizes(&record["pec"]);
        let mut pec = vec![0u8; ne];
        for &i in &pec_indices {
            pec[i] = 1;
        }
        let mut loss = (!record["dielectric_loss"].is_null()).then(|| {
            let mut l = vec![0.; record["dielectric_loss_len"].as_u64().unwrap() as usize];
            for pair in record["dielectric_loss"].as_array().unwrap() {
                l[pair[0].as_u64().unwrap() as usize] = num(&pair[1]);
            }
            l
        });
        if let Some(scale) = mutation.get("mass_scale_at_pec") {
            let scale = num(scale);
            for i in 0..ne {
                if pec[i] == 1 {
                    mass[i] *= scale;
                }
            }
        }
        if mutation
            .get("pec_zero")
            .is_some_and(|v| v.as_bool() == Some(true))
        {
            pec.iter_mut().for_each(|b| *b = 0);
        }
        if let Some(i) = mutation.get("pec_value_two_at") {
            pec[i.as_u64().unwrap() as usize] = 2;
        }
        if mutation
            .get("loss_none")
            .is_some_and(|v| v.as_bool() == Some(true))
        {
            loss = None;
        }
        if let Some(v) = mutation.get("loss_at_first_pec") {
            let l = loss.get_or_insert_with(|| vec![0.; ne]);
            l[pec_indices[0]] = num(v);
        }
        let ports = if mutation
            .get("ports_empty")
            .is_some_and(|v| v.as_bool() == Some(true))
        {
            Vec::new()
        } else {
            usizes(&record["port_indices"])
        };
        Self {
            axes,
            mass,
            pec,
            loss,
            ports,
        }
    }

    fn view(&self) -> CompiledMesh<'_> {
        CompiledMesh {
            axes: [&self.axes[0], &self.axes[1], &self.axes[2]],
            mass: &self.mass,
            pec: &self.pec,
            dielectric_loss: self.loss.as_deref(),
            port_indices: &self.ports,
        }
    }
}

fn bounds6(b: &[f64; 6]) -> Value {
    Value::Array(b.iter().map(|&x| enc(x)).collect())
}

#[test]
fn geometry_mesh_checks_match_python() {
    let fixture = load("geometry.json");
    let scenes = &fixture["scenes"];
    let mut section = Section::default();
    for (i, case) in fixture["mesh"].as_array().unwrap().iter().enumerate() {
        let function = case["function"].as_str().unwrap();
        let mesh = OwnedCompiled::new(
            &fixture["meshes"][case["mesh"].as_str().unwrap()],
            &case["mutation"],
        );
        let view = mesh.view();
        let args = resolve(&case["args"], scenes);
        let kwargs = &case["kwargs"];
        let actual: Result<Value, AnalysisError> = match function {
            "build_coefficient_provenance_map" => {
                ga::build_coefficient_provenance_map(&args[0], &view).map(|(entries, unmapped)| {
                    json!({
                        "entries": entries.iter().map(|e| json!([e.kind.as_str(), e.edge, e.entity_id])).collect::<Vec<_>>(),
                        "unmapped": unmapped,
                    })
                })
            }
            "reverse_check_conductor_extents" => {
                ga::reverse_check_conductor_extents(&view, &args[0], option(kwargs, "tolerance_m")).map(|r| {
                    let rows: Vec<Value> = r
                        .conductors
                        .iter()
                        .map(|row| match row {
                            ConductorExtent::Missing { id } => {
                                json!({"id": id, "found": false, "discrepancy_m": "inf"})
                            }
                            ConductorExtent::Found {
                                id,
                                canonical_bounds,
                                reconstructed_bounds,
                                face_errors_m,
                                max_discrepancy_m,
                            } => json!({
                                "id": id, "found": true, "canonical_bounds": canonical_bounds,
                                "reconstructed_bounds": bounds6(reconstructed_bounds),
                                "face_errors_m": bounds6(face_errors_m),
                                "max_discrepancy_m": enc(*max_discrepancy_m),
                            }),
                        })
                        .collect();
                    json!({"conductors": rows, "max_discrepancy_m": enc(r.max_discrepancy_m),
                           "all_found": r.all_found})
                })
            }
            "reverse_check_dielectric_volume" => ga::reverse_check_dielectric_volume(
                &view,
                num(&args[0]),
                option(kwargs, "relative_permittivity").unwrap_or(2.56),
            )
            .map(|r| {
                json!({"compiled_volume_m3": enc(r.compiled_volume_m3),
                       "canonical_volume_m3": enc(r.canonical_volume_m3),
                       "absolute_error_m3": enc(r.absolute_error_m3),
                       "relative_error": enc(r.relative_error)})
            }),
            "reverse_check_port_location" => {
                ga::reverse_check_port_location(&view, &args[0], option(kwargs, "tolerance_m")).map(|r| match r {
                    PortLocation::Missing => json!({"found": false, "max_discrepancy_m": "inf"}),
                    PortLocation::Found {
                        canonical_bounds,
                        reconstructed_bounds,
                        face_errors_m,
                        max_discrepancy_m,
                        within_bound,
                        port_edge_count,
                    } => json!({
                        "canonical_bounds": canonical_bounds,
                        "reconstructed_bounds": bounds6(&reconstructed_bounds),
                        "face_errors_m": bounds6(&face_errors_m),
                        "max_discrepancy_m": enc(max_discrepancy_m),
                        "within_bound": within_bound, "port_edge_count": port_edge_count,
                    }),
                })
            }
            "verify_pec_constraints" => ga::verify_pec_constraints(&view).map(|r| {
                json!({"pec_edge_count": r.pec_edge_count, "is_binary_mask": r.is_binary_mask,
                       "max_dielectric_loss": enc(r.max_dielectric_loss),
                       "max_relative_permittivity": enc(r.max_relative_permittivity),
                       "pec_valid": r.pec_valid})
            }),
            other => panic!("unknown function {other}"),
        };
        let actual = actual.unwrap_or_else(|e| error_value(&e));
        section.compare(
            &format!("mesh[{i}].{function}"),
            &actual,
            &expected_of(case, "expected"),
        );
    }
    section.finish("geometry_mesh_checks");
}

// ---------------------------------------------------------------- native mask

fn edges(v: &Value) -> Vec<nm::YeeEdge> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|e| [0, 1, 2, 3].map(|k| e[k].as_i64().unwrap()))
        .collect()
}

fn dense(pairs: &Value, n: usize) -> Vec<u8> {
    let mut out = vec![0u8; n];
    for pair in pairs.as_array().unwrap() {
        out[pair[0].as_u64().unwrap() as usize] = pair[1].as_u64().unwrap() as u8;
    }
    out
}

fn ints(v: &Value) -> Vec<i32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_i64().unwrap() as i32)
        .collect()
}

#[test]
fn native_mask_attestation_matches_python() {
    let fixture = load("native_mask.json");
    let mut section = Section::default();
    for case in fixture["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let base = &fixture["bases"][case["base"].as_str().unwrap()];
        let ne = base["ne"].as_u64().unwrap() as usize;
        let get = |key: &str| case.get(key).unwrap_or(&base[key]);
        let axes = [0, 1, 2].map(|q| floats(&base["axes"][q]));
        let design = edges(&base["design_edges"]);
        let fixed = edges(&base["fixed_pec_edges"]);
        let source = usizes(&base["source_edges"]);
        let expected_bits: Vec<bool> = get("expected")
            .as_array()
            .unwrap()
            .iter()
            .map(|b| b.as_bool().unwrap())
            .collect();
        let candidate = case.get("candidate_id").cloned().unwrap_or(json!("trial"));
        let declared = DeclaredLowering {
            axes: [&axes[0], &axes[1], &axes[2]],
            design_edges: &design,
            fixed_pec_edges: &fixed,
            source_edges: &source,
            expected: &expected_bits,
            candidate_id: &candidate,
        };
        let mesh_axes: Vec<Vec<f64>> = get("axes").as_array().unwrap().iter().map(floats).collect();
        let mesh_axes = match case.get("mesh_axes") {
            Some(v) => v.as_array().unwrap().iter().map(floats).collect(),
            None => mesh_axes,
        };
        let axis_refs: Vec<&[f64]> = mesh_axes.iter().map(Vec::as_slice).collect();
        let mesh_layout = ints(case.get("mesh_layout").unwrap_or(&base["layout"]));
        let buffer = match case.get("layout_buffer") {
            Some(Value::Null) => None,
            Some(v) => Some(ints(v)),
            None => Some(ints(&base["layout"])),
        };
        let device = case.get("device").and_then(Value::as_str).unwrap_or("cpu");
        let launch = if device == "cuda" {
            match case.get("launch_layout") {
                Some(Value::Null) => None,
                Some(v) => Some(ints(v)),
                None => Some(ints(&base["layout"])),
            }
        } else {
            None
        };
        let pec_len = case
            .get("pec_len")
            .and_then(Value::as_u64)
            .map_or(ne, |n| n as usize);
        let pec = dense(case.get("pec").unwrap_or(&base["pec"]), pec_len);
        let local_kinds = case.get("local").map(|l| dense(&l["e_kind"], ne));
        let local_indices = case.get("local").map(|l| usizes(&l["local_indices"]));
        let exclusion = case.get("copper_exclusion").map(|p| dense(p, ne));
        let executed_mode = match case.get("executed_mode") {
            Some(Value::Null) => None,
            Some(v) => Some(v.as_str().unwrap()),
            None => Some("direct"),
        };
        let installed = InstalledNative {
            auxiliary_fixture: case
                .get("auxiliary_fixture")
                .is_some_and(|v| v.as_bool() == Some(true)),
            device,
            executed_mode,
            response_policy: case.get("response_policy").is_some_and(|v| !v.is_null()),
            mesh_axes: &axis_refs,
            mesh_layout: &mesh_layout,
            layout_buffer: buffer.as_deref(),
            launch_layout: launch.as_deref(),
            mesh_ne: case
                .get("mesh_ne")
                .and_then(Value::as_u64)
                .map_or(ne, |n| n as usize),
            evaluator_ne: case
                .get("evaluator_ne")
                .and_then(Value::as_u64)
                .map_or(ne, |n| n as usize),
            pec: (!case
                .get("pec_missing")
                .is_some_and(|v| v.as_bool() == Some(true)))
            .then_some(pec.as_slice()),
            local: match (&local_kinds, &local_indices) {
                (Some(k), Some(i)) => Some(LocalOwnership {
                    e_kind: k,
                    local_indices: i,
                }),
                _ => None,
            },
            copper_exclusion: exclusion.as_deref(),
        };
        let actual = match nm::attest_native_mask(&declared, &installed) {
            Ok(r) => {
                // The edge lists are the declared lowering, recorded once per base.
                assert_eq!(r.design_edges, design, "{name}");
                assert_eq!(r.fixed_pec_edges, fixed, "{name}");
                let record = r.to_json();
                assert_eq!(record["design_edges"], base["design_edges"], "{name}");
                assert_eq!(record["fixed_pec_edges"], base["fixed_pec_edges"], "{name}");
                json!({"schema": record["schema"], "selected": record["selected"]})
            }
            Err(e) => error_value(&e),
        };
        section.compare(
            &format!("native_mask.{name}"),
            &actual,
            &expected_of(case, "expected_result"),
        );
    }
    section.finish("native_mask");
}

#[test]
fn native_layout_and_edge_maps_round_trip() {
    let fixture = load("native_mask.json");
    for (name, base) in fixture["bases"].as_object().unwrap() {
        let axes = [0, 1, 2].map(|q| floats(&base["axes"][q]));
        let (layout, ne) = nm::declared_layout([&axes[0], &axes[1], &axes[2]]).unwrap();
        assert_eq!(layout.to_vec(), ints(&base["layout"]), "{name}");
        assert_eq!(ne as u64, base["ne"].as_u64().unwrap(), "{name}");
        // Every native E index decodes to an edge that maps back to itself.
        let all: Vec<nm::YeeEdge> = (0..ne).map(|t| nm::electric_edge(&layout, t)).collect();
        let back = nm::electric_dofs(&layout, &all).unwrap();
        assert!(
            back.iter().enumerate().all(|(t, &i)| i == t as i64),
            "{name}"
        );
        let n = [layout[0] as i64, layout[1] as i64, layout[2] as i64];
        for edge in [
            [0, 5, 0, 5],
            [0, 5, n[1], 5],
            [0, n[0], 5, 5],
            [1, 0, 5, 5],
            [2, 5, 5, n[2]],
            [2, 5, 5, -1],
            [3, 5, 5, 5],
        ] {
            assert!(
                nm::electric_dofs(&layout, &[edge]).is_err(),
                "{name} {edge:?}"
            );
        }
    }
}

// ---------------------------------------------------------------- memory

fn expand(value: &Value) -> Value {
    match value {
        Value::Object(map) if map.len() == 1 && map.contains_key("__range__") => Value::Array(
            (0..map["__range__"].as_u64().unwrap())
                .map(Value::from)
                .collect(),
        ),
        Value::Object(map) => {
            Value::Object(map.iter().map(|(k, v)| (k.clone(), expand(v))).collect())
        }
        Value::Array(items) => Value::Array(items.iter().map(expand).collect()),
        other => other.clone(),
    }
}

#[test]
fn memory_admission_matches_python() {
    let fixture = load("memory.json");
    let mut section = Section::default();
    for case in fixture["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let input = expand(&case["case"]);
        let actual = match ma::plan_case_memory(
            &input,
            case["mode"].as_str().unwrap(),
            case["cuda_route"].as_str().unwrap(),
        ) {
            Ok(plan) => plan,
            Err(e) => error_value(&e),
        };
        section.compare(
            &format!("memory.{name}"),
            &actual,
            &expected_of(case, "expected"),
        );
    }
    section.finish("memory_admission");
}
