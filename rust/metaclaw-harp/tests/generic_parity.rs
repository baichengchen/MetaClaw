//! Parity of the Rust generic closed-box/periodic HARP port (`generic`)
//! against the original Python route L.
//!
//! Fixtures come from tools/gen_generic_fixtures.py; this test never runs
//! Python. Indices are compared exactly. Field arithmetic that replays the
//! native C++ order (`/fp:strict`, no contraction) is compared bitwise; FP64
//! preparation algebra whose BLAS/LAPACK accumulation order differs uses the
//! residual-justified tolerances documented at each assertion.
use metaclaw_harp::generic::csr::Csr;
use metaclaw_harp::generic::mesh::{MeshSpec, YeeMesh, build_mesh};
use metaclaw_harp::local_coupling::scalar::Real;
use serde_json::Value;

const MESH: &str = include_str!("fixtures/generic/mesh.json");
const DIRECT: &str = include_str!("fixtures/generic/direct.json");

fn load(text: &str) -> Value {
    serde_json::from_str(text).expect("fixture JSON")
}
fn f64s(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap_or_else(|| panic!("array expected, got {v}"))
        .iter()
        .flat_map(|x| match x.as_array() {
            Some(row) => row.iter().flat_map(flat).collect::<Vec<f64>>(),
            None => vec![x.as_f64().expect("number")],
        })
        .collect()
}
fn flat(v: &Value) -> Vec<f64> {
    match v.as_array() {
        Some(a) => a.iter().flat_map(flat).collect(),
        None => vec![v.as_f64().expect("number")],
    }
}
fn usizes(v: &Value) -> Vec<usize> {
    flat(v).iter().map(|&x| x as usize).collect()
}
fn typed<T: Real>(v: &Value) -> Vec<T> {
    flat(v).iter().map(|&x| T::from_f64(x)).collect()
}
fn csr<T: Real>(v: &Value) -> Csr<T> {
    Csr {
        rows: v["rows"].as_u64().unwrap() as usize,
        cols: v["cols"].as_u64().unwrap() as usize,
        indptr: usizes(&v["indptr"]),
        indices: usizes(&v["indices"]),
        data: typed(&v["data"]),
    }
}
fn mesh_of(spec: &Value) -> YeeMesh {
    build_mesh(&MeshSpec::from_case(spec).expect("spec")).expect("mesh")
}
/// Bitwise equality of field values (as their exact FP64 widening).
fn assert_bits<T: Real>(label: &str, got: &[T], want: &[f64]) {
    assert_eq!(got.len(), want.len(), "{label}: length");
    let mut mismatches = 0;
    let mut worst = 0f64;
    for (g, w) in got.iter().zip(want) {
        if g.to_f64().to_bits() != T::from_f64(*w).to_f64().to_bits() {
            mismatches += 1;
            worst = worst.max((g.to_f64() - w).abs() / w.abs().max(f64::MIN_POSITIVE));
        }
    }
    assert_eq!(
        mismatches, 0,
        "{label}: {mismatches} values differ (max relative {worst:e})"
    );
}
/// Max relative difference against the largest reference magnitude.
fn max_relative(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let scale = want
        .iter()
        .fold(0f64, |m, v| m.max(v.abs()))
        .max(f64::MIN_POSITIVE);
    got.iter()
        .zip(want)
        .fold(0f64, |m, (g, w)| m.max((g - w).abs()))
        / scale
}
/// Max absolute difference over `max(max|want|, floor)`.
fn max_relative_floor(got: &[f64], want: &[f64], floor: f64) -> f64 {
    assert_eq!(got.len(), want.len());
    let scale = want
        .iter()
        .fold(floor, |m, v| m.max(v.abs()))
        .max(f64::MIN_POSITIVE);
    got.iter()
        .zip(want)
        .fold(0f64, |m, (g, w)| m.max((g - w).abs()))
        / scale
}
fn widen<T: Real>(v: &[T]) -> Vec<f64> {
    v.iter().map(|x| x.to_f64()).collect()
}

#[test]
fn mesh_topology_metrics_and_cfl_are_identical() {
    let fixture = load(MESH);
    for record in fixture["meshes"].as_array().unwrap() {
        let mesh = mesh_of(&record["spec"]);
        assert_eq!(mesh.ne(), record["ne"].as_u64().unwrap() as usize);
        assert_eq!(mesh.nh(), record["nh"].as_u64().unwrap() as usize);
        let curl: Csr<f64> = csr(&record["curl"]);
        assert_eq!(mesh.curl.indptr, curl.indptr, "curl indptr");
        assert_eq!(mesh.curl.indices, curl.indices, "curl indices");
        assert_bits("curl data", &mesh.curl.data, &curl.data);
        assert_bits(
            "electric mass",
            &mesh.electric_mass,
            &f64s(&record["electric_mass"]),
        );
        assert_bits(
            "magnetic mass",
            &mesh.magnetic_mass,
            &f64s(&record["magnetic_mass"]),
        );
        assert_bits("loss rate", &mesh.loss_rate, &f64s(&record["loss_rate"]));
        assert_bits(
            "electric volume",
            &mesh.electric_volume_m3,
            &f64s(&record["electric_volume_m3"]),
        );
        assert_bits(
            "magnetic volume",
            &mesh.magnetic_volume_m3,
            &f64s(&record["magnetic_volume_m3"]),
        );
        let exyz: Vec<f64> = mesh
            .electric_coordinates_m
            .iter()
            .flatten()
            .copied()
            .collect();
        let hxyz: Vec<f64> = mesh
            .magnetic_coordinates_m
            .iter()
            .flatten()
            .copied()
            .collect();
        assert_bits(
            "electric coordinates",
            &exyz,
            &f64s(&record["electric_coordinates_m"]),
        );
        assert_bits(
            "magnetic coordinates",
            &hxyz,
            &f64s(&record["magnetic_coordinates_m"]),
        );
        let ec: Vec<usize> = mesh
            .electric_components
            .iter()
            .map(|&c| c as usize)
            .collect();
        let hc: Vec<usize> = mesh
            .magnetic_components
            .iter()
            .map(|&c| c as usize)
            .collect();
        assert_eq!(ec, usizes(&record["electric_components"]));
        assert_eq!(hc, usizes(&record["magnetic_components"]));
        for a in 0..3 {
            assert_bits("axes", &mesh.axes_m[a], &f64s(&record["axes_m"][a]));
        }
        assert_eq!(
            mesh.cfl_dt_s.to_bits(),
            record["cfl_dt_s"].as_f64().unwrap().to_bits(),
            "certified CFL bound"
        );
        assert_eq!(mesh.metadata(), record["metadata"], "mesh metadata");
    }
}

fn direct_case<T: Real>(record: &Value) {
    use metaclaw_harp::generic::kernel::Pulse;
    use metaclaw_harp::generic::native::DirectStepper;
    use metaclaw_harp::generic::observations::ObservationState;
    use std::sync::Arc;
    let mesh = Arc::new(mesh_of(&record["spec"]));
    let dt = record["dt_s"].as_f64().unwrap();
    let lanes = record["lanes"].as_u64().unwrap() as usize;
    let stepper = DirectStepper::<T>::new(Arc::clone(&mesh), dt).unwrap();
    assert_bits("ca", &stepper.ca, &f64s(&record["ca"]));
    assert_bits("cb", &stepper.cb, &f64s(&record["cb"]));
    for (label, mine, key) in [
        ("csr_h", &stepper.curl, "csr_h"),
        ("csr_e", &stepper.curl_t, "csr_e"),
    ] {
        let theirs: Csr<T> = csr(&record[key]);
        assert_eq!(mine.indptr, theirs.indptr, "{label} indptr");
        assert_eq!(mine.indices, theirs.indices, "{label} indices");
        assert_bits(label, &mine.data, &widen(&theirs.data));
    }
    let mut state = stepper.zero_state(lanes).unwrap();
    state.e = typed(&record["initial_e"]);
    state.h = typed(&record["initial_h"]);
    let initial = state.clone();
    let patterns: Vec<T> = typed(&record["patterns"]);
    let pulse: Vec<T> = typed(&record["pulse"]);
    let shared: Vec<T> = typed(&record["shared_pulse"]);
    let monitors = usizes(&record["monitors"]);
    let frequencies = f64s(&record["frequencies_hz"]);
    let offsets = f64s(&record["offsets_steps"]);
    let total = pulse.len() / lanes + shared.len();
    let mut observer = ObservationState::<T>::create(
        &mesh,
        &monitors,
        &frequencies,
        lanes,
        total,
        Some(&offsets),
        None,
    )
    .unwrap();
    assert_bits("monitor scales", &observer.scales, &f64s(&record["scales"]));
    let first = Pulse {
        values: &pulse[..10 * lanes],
        stride: lanes,
    };
    let second = Pulse {
        values: &pulse[10 * lanes..],
        stride: lanes,
    };
    let third = Pulse {
        values: &shared,
        stride: 1,
    };
    for chunk in [first, second, third] {
        stepper
            .advance_observed(&mut state, &patterns, chunk, Some(&mut observer), None)
            .unwrap();
    }
    assert_eq!(state.step, record["steps"].as_u64().unwrap() as usize);
    assert_bits("final E", &state.e, &f64s(&record["final_e"]));
    assert_bits("final H", &state.h, &f64s(&record["final_h"]));
    let (re, im) = observer.dft_parts();
    assert_bits("DFT real", &re, &f64s(&record["dft"]["real"]));
    assert_bits("DFT imag", &im, &f64s(&record["dft"]["imag"]));
    assert_bits(
        "history",
        observer.history.as_ref().unwrap(),
        &f64s(&record["history"]),
    );
    let (pe, ph) = mesh.physical_fields(&state.e, &state.h, lanes);
    assert_bits("physical E", &pe, &f64s(&record["physical"]["e"]));
    assert_bits("physical H", &ph, &f64s(&record["physical"]["h"]));
    // Energies are FP64 diagnostics; NumPy reduces with pairwise sums.
    for (label, got, key) in [
        ("initial energy", stepper.energy(&initial), "energy_initial"),
        ("final energy", stepper.energy(&state), "energy_final"),
    ] {
        let err = max_relative(&got, &f64s(&record[key]));
        assert!(err <= 1e-13, "{label}: relative {err:e}");
    }
}

#[test]
fn direct_native_chunks_are_bitwise_in_fp32_and_fp64() {
    let fixture = load(DIRECT);
    for record in fixture["runs"].as_array().unwrap() {
        match record["precision"].as_str().unwrap() {
            "float32" => direct_case::<f32>(record),
            _ => direct_case::<f64>(record),
        }
    }
}

const HYBRID: &str = include_str!("fixtures/generic/hybrid.json");

struct HybridRun<T> {
    e: Vec<T>,
    h: Vec<T>,
    dft: Vec<T>,
    history: Vec<T>,
}

fn run_hybrid_chunks<T: Real>(
    record: &Value,
    mesh: &YeeMesh,
    execution: &mut metaclaw_harp::generic::interface::LocalExecution<T>,
) -> HybridRun<T> {
    use metaclaw_harp::generic::kernel::Pulse;
    use metaclaw_harp::generic::observations::ObservationState;
    let dt = record["dt_s"].as_f64().unwrap();
    let lanes = 3;
    let mut state = metaclaw_harp::generic::state::YeeState::<T>::zeros(mesh, lanes).unwrap();
    state.e = typed(&record["initial_e"]);
    state.h = typed(&record["initial_h"]);
    let patterns: Vec<T> = typed(&record["patterns"]);
    let pulse: Vec<T> = typed(&record["pulse"]);
    let local: Vec<T> = typed(&record["local_pulse"]);
    let offsets = f64s(&record["offsets_steps"]);
    let mut observer = ObservationState::<T>::create(
        mesh,
        &usizes(&record["monitors"]),
        &f64s(&record["frequencies_hz"]),
        lanes,
        pulse.len() / lanes,
        Some(&offsets),
        None,
    )
    .unwrap();
    for (a, b) in [(0, 8), (8, pulse.len() / lanes)] {
        let p = Pulse {
            values: &pulse[a * lanes..b * lanes],
            stride: lanes,
        };
        let q = Pulse {
            values: &local[a * lanes..b * lanes],
            stride: lanes,
        };
        execution
            .advance_observed(
                mesh,
                dt,
                &mut state,
                &patterns,
                p,
                Some(&mut observer),
                Some(q),
            )
            .unwrap();
    }
    HybridRun {
        e: state.e,
        h: state.h,
        dft: observer.dft,
        history: observer.history.unwrap(),
    }
}

fn hybrid_case<T: Real>(record: &Value) {
    use metaclaw_harp::generic::interface::{
        HybridOptions, HybridStepper, LocalAlgebra, LocalExecution, LocalSolve, SparseRows,
    };
    use metaclaw_harp::local_coupling::scalar::Precisioned;
    use metaclaw_harp::local_coupling::schur_cache::DenseFactor;
    use std::sync::Arc;
    let fprec = record["factor_precision"].as_str().unwrap();
    let sparse = record["algebra"] == "sparse";
    let label = format!("{} / {} / {}", T::NAME, fprec, record["algebra"]);
    let mesh = Arc::new(mesh_of(&record["spec"]));
    let dt = record["dt_s"].as_f64().unwrap();
    let indices = usizes(&record["indices"]);
    let options = HybridOptions {
        factor_precision: Some(if fprec == "float32" {
            "float32"
        } else {
            "float64"
        }),
        local_algebra: if sparse {
            LocalAlgebra::Sparse
        } else {
            LocalAlgebra::Dense
        },
        ..HybridOptions::default()
    };
    let stepper = HybridStepper::<T>::new(Arc::clone(&mesh), dt, &indices, options).unwrap();
    assert_eq!(
        stepper.admitted_dt_s.to_bits(),
        record["admitted_dt_s"].as_f64().unwrap().to_bits(),
        "{label}: admitted dt"
    );
    let ex = &stepper.execution;
    for (name, mine) in [
        ("csr_h", &ex.explicit),
        ("csr_e", &ex.explicit_t),
        ("csr_l", &ex.curl),
        ("csr_lt", &ex.curl_t),
    ] {
        let theirs: Csr<T> = csr(&record[name]);
        assert_eq!(mine.indptr, theirs.indptr, "{label}: {name} indptr");
        assert_eq!(mine.indices, theirs.indices, "{label}: {name} indices");
        assert_bits(name, &mine.data, &widen(&theirs.data));
    }
    assert_bits("ca", &ex.ca, &f64s(&record["ca"]));
    assert_bits("cb", &ex.cb, &f64s(&record["cb"]));
    // Sparse csc_matmat accumulation is replayed: old action and Schur matrix bitwise.
    assert_bits("old action", &ex.old_action, &f64s(&record["old_action"]));
    assert_bits(
        "factor matrix",
        &stepper.factor_matrix.to_f64(),
        &f64s(&record["factor_matrix"]),
    );
    assert_eq!(
        stepper.preparation["interface_magnetic_dimension"], record["interface_magnetic_dimension"],
        "{label}: interface dimension"
    );
    assert_eq!(
        stepper.factorization_count,
        record["factorization_count"].as_u64().unwrap() as usize,
        "{label}"
    );
    // (a) Python's factor through the Rust kernel: bitwise native replay.
    let python_solve = if sparse {
        let s = &record["sparse"];
        macro_rules! rows {
            ($f:ty) => {
                SparseRows::<T, $f> {
                    action: csr(&s["action"]),
                    lower: csr(&s["lower"]),
                    upper: csr(&s["upper"]),
                    diagonal: typed(&s["diagonal"]),
                    row_order: usizes(&s["row_order"]),
                    column_order: usizes(&s["column_order"]),
                }
            };
        }
        if fprec == "float32" {
            LocalSolve::SparseF32(Box::new(rows!(f32)))
        } else {
            LocalSolve::SparseF64(Box::new(rows!(f64)))
        }
    } else {
        let n = indices.len();
        let lower = f64s(&record["factor_lower"]);
        if fprec == "float32" {
            LocalSolve::DenseF32(Arc::new(DenseFactor {
                n,
                lower: Precisioned::F32(lower.iter().map(|&x| x as f32).collect()),
            }))
        } else {
            LocalSolve::DenseF64(Arc::new(DenseFactor {
                n,
                lower: Precisioned::F64(lower),
            }))
        }
    };
    let mut replay = LocalExecution::new(
        ex.indices.clone(),
        ex.curl.clone(),
        None,
        typed(&record["old_action"]),
        python_solve,
        ex.explicit.clone(),
        ex.ca.clone(),
        ex.cb.clone(),
    );
    let run = run_hybrid_chunks(record, &mesh, &mut replay);
    assert_bits(
        "hybrid E (Python factor)",
        &run.e,
        &f64s(&record["final_e"]),
    );
    assert_bits(
        "hybrid H (Python factor)",
        &run.h,
        &f64s(&record["final_h"]),
    );
    let dft: Vec<f64> = f64s(&record["dft"]["real"])
        .iter()
        .zip(f64s(&record["dft"]["imag"]))
        .flat_map(|(r, i)| [*r, i])
        .collect();
    assert_bits("hybrid DFT (Python factor)", &run.dft, &dft);
    assert_bits(
        "hybrid history (Python factor)",
        &run.history,
        &f64s(&record["history"]),
    );
    // (b) The Rust-owned factor: same equation, factor roundoff only. With the
    // Schur matrix condition ~1.5 here the factor-level difference is a few
    // eps_F; after 19 steps the FP64 field agrees to 1e-13 and any FP32 path
    // to 4e-6 (the Python dense-versus-sparse parity scale).
    let mut own = stepper.execution.clone();
    let mine = run_hybrid_chunks(record, &mesh, &mut own);
    let tolerance = if T::BYTES == 4 || fprec == "float32" {
        4e-6
    } else {
        1e-13
    };
    for (name, got, key) in [
        ("E", widen(&mine.e), "final_e"),
        ("H", widen(&mine.h), "final_h"),
        ("history", widen(&mine.history), "history"),
    ] {
        let err = max_relative(&got, &f64s(&record[key]));
        assert!(
            err <= tolerance,
            "{label}: Rust-factor {name} relative {err:e} > {tolerance:e}"
        );
        eprintln!("{label}: Rust-factor {name} max relative difference {err:e}");
    }
    let err = max_relative(&widen(&mine.dft), &dft);
    assert!(
        err <= tolerance,
        "{label}: Rust-factor DFT relative {err:e}"
    );
    let energy = stepper.energy(&{
        let mut s = stepper.zero_state(3).unwrap();
        s.e = typed(&record["initial_e"]);
        s.h = typed(&record["initial_h"]);
        s
    });
    assert!(
        max_relative(&energy, &f64s(&record["energy_initial"])) <= 1e-12,
        "{label}: energy"
    );
}

#[test]
fn hybrid_preparation_and_native_chunks_match_every_precision_pair() {
    let fixture = load(HYBRID);
    for record in fixture["runs"].as_array().unwrap() {
        match record["precision"].as_str().unwrap() {
            "float32" => hybrid_case::<f32>(record),
            _ => hybrid_case::<f64>(record),
        }
    }
}

const HYBRID_PLAN: &str = include_str!("fixtures/generic/hybrid_plan.json");

/// Every number of a JSON object equal bitwise, strings/bools exactly.
fn assert_json_bits(label: &str, got: &Value, want: &Value) {
    match (got, want) {
        (Value::Object(a), Value::Object(b)) => {
            for (k, w) in b {
                let g = a
                    .get(k)
                    .unwrap_or_else(|| panic!("{label}: missing key {k}"));
                assert_json_bits(&format!("{label}.{k}"), g, w);
            }
            assert_eq!(
                a.len(),
                b.len(),
                "{label}: key sets differ: {:?} vs {:?}",
                a.keys().collect::<Vec<_>>(),
                b.keys().collect::<Vec<_>>()
            );
        }
        (Value::Array(a), Value::Array(b)) => {
            assert_eq!(a.len(), b.len(), "{label}: length");
            for (i, (g, w)) in a.iter().zip(b).enumerate() {
                assert_json_bits(&format!("{label}[{i}]"), g, w);
            }
        }
        (Value::Number(_), Value::Number(_)) => {
            let (g, w) = (got.as_f64().unwrap(), want.as_f64().unwrap());
            assert_eq!(g.to_bits(), w.to_bits(), "{label}: {g:e} != {w:e}");
        }
        _ => assert_eq!(got, want, "{label}"),
    }
}

#[test]
fn closed_pec_plans_support_selection_and_local_descriptor_match() {
    use metaclaw_harp::generic::interface::{
        HybridOptions, HybridStepper, PlanOptions, geometry_local_descriptor, plan_hybrid_step,
        weighted_interface_adjoint,
    };
    use metaclaw_harp::generic::support::select_implicit_support;
    use metaclaw_harp::local_coupling::dense::Dense;
    use std::sync::Arc;
    let fixture = load(HYBRID_PLAN);
    let mesh = Arc::new(mesh_of(&fixture["spec"]));
    let local = usizes(&fixture["local"]);
    for row in fixture["plans"].as_array().unwrap() {
        let kw = &row["kwargs"];
        let options = PlanOptions {
            target_cfl_ratio: kw
                .get("target_cfl_ratio")
                .and_then(Value::as_f64)
                .unwrap_or(1.5),
            storage_safety: kw
                .get("storage_safety")
                .and_then(Value::as_f64)
                .unwrap_or(0.8),
            precision: if kw.get("precision").is_some() {
                "float32"
            } else {
                "float64"
            },
            ..PlanOptions::default()
        };
        let plan =
            plan_hybrid_step(&mesh, &local, row["horizon_s"].as_f64().unwrap(), &options).unwrap();
        assert_json_bits("plan", &plan, &row["plan"]);
    }
    let (solver, steps) = HybridStepper::<f64>::for_duration(
        Arc::clone(&mesh),
        120. * mesh.cfl_dt_s,
        &local,
        &PlanOptions::default(),
        None,
        HybridOptions::default(),
    )
    .unwrap();
    assert_eq!(
        steps,
        fixture["duration"]["steps"].as_u64().unwrap() as usize
    );
    assert_eq!(
        solver.dt_s.to_bits(),
        fixture["duration"]["dt_s"].as_f64().unwrap().to_bits()
    );
    assert_json_bits(
        "duration plan",
        &solver.preparation["time_step_plan"],
        &fixture["duration"]["plan"],
    );
    // Support selection on a permittivity-contrast closed box.
    let support = &fixture["support"];
    let smesh = Arc::new(mesh_of(&support["spec"]));
    let allowed = usizes(&support["allowed"]);
    let protected = usizes(&support["protected"]);
    let (selected, receipt) = select_implicit_support(
        &smesh,
        &allowed,
        support["target_dt_s"].as_f64().unwrap(),
        0.8,
        &protected,
    )
    .unwrap();
    assert_eq!(selected, usizes(&support["selected"]));
    assert_json_bits("support receipt", &receipt, &support["receipt"]);
    let plan_options = PlanOptions {
        target_cfl_ratio: 3.,
        ..PlanOptions::default()
    };
    let (duration, duration_steps) = HybridStepper::<f64>::for_duration(
        Arc::clone(&smesh),
        50. * smesh.cfl_dt_s,
        &allowed,
        &plan_options,
        Some(&protected),
        HybridOptions::default(),
    )
    .unwrap();
    assert_eq!(duration.indices, usizes(&support["duration_indices"]));
    assert_eq!(
        duration_steps,
        support["duration_steps"].as_u64().unwrap() as usize
    );
    assert_eq!(
        duration.dt_s.to_bits(),
        support["duration_dt_s"].as_f64().unwrap().to_bits()
    );
    assert_json_bits(
        "duration support",
        &duration.preparation["implicit_support_selection"],
        &support["duration_receipt"],
    );
    // Geometry local descriptor: exact curl block entries.
    let d = &fixture["descriptor"];
    let dmesh = build_mesh(&MeshSpec {
        conductivity_s_m: metaclaw_harp::generic::mesh::Coefficient::Scalar(0.05),
        ..MeshSpec::new([3, 3, 3], 1e-3, metaclaw_harp::generic::mesh::Boundary::Pec)
    })
    .unwrap();
    let sources_flat = f64s(&d["sources"]);
    let sources = Dense::new(sources_flat.len() / 2, 2, sources_flat).unwrap();
    let descriptor =
        geometry_local_descriptor(&dmesh, &usizes(&d["indices"]), Some(&sources)).unwrap();
    assert_bits("descriptor J", descriptor.j().data(), &f64s(&d["J"]));
    assert_bits("descriptor R", descriptor.r().data(), &f64s(&d["R"]));
    assert_bits("descriptor B", descriptor.b().data(), &f64s(&d["B"]));
    assert_bits("descriptor D_p", descriptor.d_p().data(), &f64s(&d["D_p"]));
    let default = geometry_local_descriptor(&dmesh, &usizes(&d["indices"]), None).unwrap();
    assert_bits(
        "default descriptor B",
        default.b().data(),
        &f64s(&d["default_B"]),
    );
    // Interface adjoint algebra.
    let a = &fixture["adjoint"];
    let transfer = Dense::new(5, 3, f64s(&a["transfer"])).unwrap();
    let adjoint =
        weighted_interface_adjoint(&transfer, &f64s(&a["coarse"]), &f64s(&a["fine"])).unwrap();
    assert_bits("interface adjoint", adjoint.data(), &f64s(&a["value"]));
}

const REDUCED: &str = include_str!("fixtures/generic/reduced.json");

#[test]
fn reduced_embedding_full_rank_sheet_and_calibrated_proof_match() {
    use metaclaw_harp::generic::embedding::{
        ReducedHybridStepper, ReductionOptions, prepare_reduced_hybrid,
    };
    use metaclaw_harp::generic::interface::{HybridOptions, HybridStepper};
    use metaclaw_harp::generic::kernel::Pulse;
    use std::sync::Arc;
    let fixture = load(REDUCED);
    let mesh = Arc::new(mesh_of(&fixture["spec"]));
    let indices = usizes(&fixture["indices"]);
    let n = indices.len();
    let dt = fixture["dt_s"].as_f64().unwrap();
    // Full-rank identity basis: the same operator as the unreduced hybrid.
    let mut eye = vec![0.; n * n];
    for i in 0..n {
        eye[i * n + i] = 1.;
    }
    let mut reduced =
        ReducedHybridStepper::<f64>::new(Arc::clone(&mesh), dt, &indices, &eye, n, None).unwrap();
    let theirs: Csr<f64> = csr(&fixture["eye_local_curl"]);
    assert_eq!(reduced.local_curl().indptr, theirs.indptr);
    assert_eq!(reduced.local_curl().indices, theirs.indices);
    assert_bits(
        "identity-basis local curl",
        &reduced.local_curl().data,
        &theirs.data,
    );
    assert_bits(
        "identity-basis old action",
        reduced.old_action(),
        &f64s(&fixture["eye_old_action"]),
    );
    let mut full =
        HybridStepper::<f64>::new(Arc::clone(&mesh), dt, &indices, HybridOptions::default())
            .unwrap();
    let mut states = [full.zero_state(2).unwrap(), reduced.zero_state(2).unwrap()];
    let drives = f64s(&fixture["drives"]);
    let per = mesh.ne() * 2;
    for k in 0..drives.len() / per {
        let drive = &drives[k * per..(k + 1) * per];
        full.step(&mut states[0], Some(drive)).unwrap();
        reduced.step(&mut states[1], Some(drive)).unwrap();
    }
    // Same scheme, dense Cholesky vs basis-congruence path: roundoff only.
    for (label, got, key) in [
        ("full E", &states[0].e, "full_e"),
        ("full H", &states[0].h, "full_h"),
        ("reduced E", &states[1].e, "reduced_e"),
        ("reduced H", &states[1].h, "reduced_h"),
    ] {
        let err = max_relative(got, &f64s(&fixture[key]));
        eprintln!("reduced fixture {label}: max relative difference {err:e}");
        assert!(err <= 1e-13, "{label}: {err:e}");
    }
    // One-column FP32 sheet basis through the native congruence path.
    let sheet = &fixture["sheet"];
    let basis: Vec<f64> = vec![1. / (n as f64).sqrt(); n];
    let mut stepper =
        ReducedHybridStepper::<f32>::new(Arc::clone(&mesh), dt, &indices, &basis, 1, None).unwrap();
    let theirs: Csr<f32> = csr(&sheet["local_curl"]);
    assert_eq!(stepper.local_curl().indices, theirs.indices);
    assert_bits(
        "sheet local curl",
        &stepper.local_curl().data,
        &widen(&theirs.data),
    );
    assert_bits(
        "sheet old action",
        stepper.old_action(),
        &f64s(&sheet["old_action"]),
    );
    let mut state = stepper.zero_state(2).unwrap();
    let drive: Vec<f32> = typed(&sheet["drive"]);
    let pulse: Vec<f32> = typed(&sheet["pulse"]);
    stepper
        .advance_observed(
            &mut state,
            &drive,
            Pulse {
                values: &pulse,
                stride: 1,
            },
            None,
            None,
        )
        .unwrap();
    // A 1x1 Cholesky is a correctly rounded sqrt in both owners: bitwise.
    assert_bits("sheet E", &state.e, &f64s(&sheet["final_e"]));
    assert_bits("sheet H", &state.h, &f64s(&sheet["final_h"]));
    // Calibrated reduction: same rank, same retained subspace, same verdict.
    let p = 2;
    let mut patterns = vec![0f64; mesh.ne() * p];
    for c in 0..p {
        let value = fixture["pattern_value"][c].as_f64().unwrap();
        for i in usizes(&fixture["patterns_columns"][c]) {
            patterns[i * p + c] = value;
        }
    }
    let (calibrated, proof) = prepare_reduced_hybrid::<f64>(
        Arc::clone(&mesh),
        dt,
        &indices,
        Some((&patterns, p)),
        ReductionOptions::default(),
    )
    .map_err(|e| e.0)
    .unwrap();
    let want = &fixture["proof"];
    assert_eq!(proof["qualified"], want["qualified"]);
    assert_eq!(
        proof["reduced_local_dimension"],
        want["reduced_local_dimension"]
    );
    assert_eq!(proof["full_local_dimension"], want["full_local_dimension"]);
    let r = calibrated.rank;
    let mut projector = vec![0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            projector[i * n + j] = (0..r)
                .map(|k| calibrated.basis[i * r + k] * calibrated.basis[j * r + k])
                .sum();
        }
    }
    let err = max_relative(&projector, &f64s(&fixture["calibrated_projector"]));
    eprintln!("calibrated projector max relative difference {err:e}");
    assert!(err <= 1e-12, "projector {err:e}");
    // The held-out errors are roundoff-level in both owners (Python < 1e-10);
    // compare as absolute differences below the 1e-12 absolute floor.
    for key in [
        "max_complex_S_absolute_error",
        "max_EH_state_relative_error",
        "max_output_relative_error",
    ] {
        let (g, w) = (proof[key].as_f64().unwrap(), want[key].as_f64().unwrap());
        eprintln!("proof {key}: rust {g:e} python {w:e}");
        assert!(
            (g - w).abs() <= 1e-12 && g <= 1e-10,
            "{key}: {g:e} vs {w:e}"
        );
    }
    let (g, w) = (
        proof["max_incident_condition"].as_f64().unwrap(),
        want["max_incident_condition"].as_f64().unwrap(),
    );
    assert!((g - w).abs() <= 1e-9 * w, "incident condition {g} vs {w}");
    assert_eq!(proof["reference_resistance"].as_array().unwrap().len(), 2);
    let err = max_relative(
        &f64s(&proof["reference_resistance"]),
        &f64s(&want["reference_resistance"]),
    );
    assert!(err <= 1e-15, "reference resistance {err:e}");
}

const CONTRACT: &str = include_str!("fixtures/generic/contract.json");
const PLANNER: &str = include_str!("fixtures/generic/planner.json");

#[test]
fn case_contract_normalization_refusals_and_memory_plans_match() {
    use metaclaw_harp::generic::contract::validate_case;
    use metaclaw_harp::generic::memory::plan_case_memory;
    let fixture = load(CONTRACT);
    for row in fixture["valid"].as_array().unwrap() {
        assert_eq!(
            validate_case(&row["case"]).unwrap(),
            row["normalized"],
            "normalized case"
        );
    }
    for row in fixture["refusals"].as_array().unwrap() {
        let error = validate_case(&row["case"]).expect_err(row["label"].as_str().unwrap());
        assert_eq!(
            error.message(),
            row["message"].as_str().unwrap(),
            "refusal {}",
            row["label"]
        );
        assert!(error.is_value());
    }
    for row in fixture["plans"].as_array().unwrap() {
        let plan = plan_case_memory(
            &row["case"],
            row["mode"].as_str().unwrap(),
            row["cuda_route"].as_str().unwrap(),
        )
        .unwrap();
        assert_eq!(
            plan, row["plan"],
            "memory plan {} {}",
            row["mode"], row["cuda_route"]
        );
    }
    let rejected = &fixture["memory_rejection"];
    let error = plan_case_memory(&rejected["case"], "direct", "csr").unwrap_err();
    assert_eq!(error.message(), rejected["message"].as_str().unwrap());
    assert!(matches!(
        error,
        metaclaw_harp::generic::GenericError::Memory(_)
    ));
}

#[test]
fn planner_frozen_selections_are_identical() {
    use metaclaw_harp::generic::planner::{
        MeasuredRepresentation, Selection, select_representation,
    };
    let fixture = load(PLANNER);
    let rows: Vec<MeasuredRepresentation> = fixture["measurements"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| {
            MeasuredRepresentation {
                mode: m["mode"].as_str().unwrap().into(),
                qualified: m["qualified"].as_bool().unwrap(),
                prepare_seconds: m["prepare_seconds"].as_f64().unwrap(),
                validate_seconds: m["validate_seconds"].as_f64().unwrap(),
                candidate_seconds: f64s(&m["candidate_seconds"]),
                calibration_seconds: m["calibration_seconds"].as_f64().unwrap(),
                invalidation_seconds: m["invalidation_seconds"].as_f64().unwrap(),
                reconstruction_seconds: m["reconstruction_seconds"].as_f64().unwrap(),
                memory_bytes: m["memory_bytes"].as_u64().unwrap(),
                state_count: m["state_count"].as_u64().unwrap() as usize,
                interface_count: m["interface_count"].as_u64().unwrap() as usize,
                rank: m["rank"].as_u64().map(|r| r as usize),
                calibration_case_ids: m["calibration_case_ids"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_str().unwrap().into())
                    .collect(),
                rejection_reason: None,
                error: m["error"].as_f64(),
            }
            .validated()
            .unwrap()
        })
        .collect();
    for case in fixture["cases"].as_array().unwrap() {
        let kw = &case["kwargs"];
        let selection = Selection {
            expected_reuses: kw["expected_reuses"].as_u64().unwrap(),
            memory_limit_bytes: kw["memory_limit_bytes"].as_u64().unwrap(),
            expected_invalidations: kw
                .get("expected_invalidations")
                .and_then(Value::as_f64)
                .unwrap_or(0.),
            reconstruction_count: kw
                .get("reconstruction_count")
                .and_then(Value::as_u64)
                .unwrap_or(0),
            unpaid_seconds: kw.get("unpaid_seconds").map(|u| {
                u.as_object()
                    .unwrap()
                    .iter()
                    .map(|(k, v)| (k.clone(), v.as_f64().unwrap()))
                    .collect()
            }),
            retained_memory_bytes: kw.get("retained_memory_bytes").and_then(Value::as_u64),
            ..Selection::default()
        };
        let frozen = select_representation("whole", &rows, &selection).unwrap();
        assert_json_bits("frozen plan", &frozen.to_dict(), &case["frozen"]);
    }
}

const QUALIFICATION: &str = include_str!("fixtures/generic/qualification.json");

/// Qualification metrics are FP64 reductions of trajectories that are
/// bitwise (direct) or factor-roundoff (hybrid) equal; NumPy's pairwise sums
/// are replayed, so the metrics agree to a few ulp of their own magnitude
/// (absolute floor 1e-15 for exact-zero direct FP64 errors).
fn close(label: &str, got: &Value, want: &Value, relative: f64) {
    let (g, w) = (got.as_f64().unwrap(), want.as_f64().unwrap());
    let err = (g - w).abs();
    eprintln!("{label}: rust {g:e} python {w:e} diff {err:e}");
    assert!(
        err <= relative * w.abs() + 1e-15,
        "{label}: rust {g:e} python {w:e}"
    );
}

fn qualification_case<T: Real>(row: &Value) {
    use metaclaw_harp::generic::compiler::compile_case;
    use metaclaw_harp::generic::interface::{HybridOptions, HybridStepper};
    use metaclaw_harp::generic::native::DirectStepper;
    use metaclaw_harp::generic::qualification::qualify_workload;
    use metaclaw_harp::generic::stepper::Stepper;
    use std::sync::Arc;
    let mode = row["mode"].as_str().unwrap();
    let compiled = compile_case::<T>(&row["case"], mode).unwrap();
    let dt = compiled.dt_s();
    let mut stepper = if mode == "direct" {
        Stepper::Direct(DirectStepper::<T>::new(Arc::clone(&compiled.mesh), dt).unwrap())
    } else {
        Stepper::Hybrid(Box::new(
            HybridStepper::<T>::new(
                Arc::clone(&compiled.mesh),
                dt,
                &usizes(&row["indices"]),
                HybridOptions::default(),
            )
            .unwrap(),
        ))
    };
    let want = &row["record"];
    let record = match qualify_workload(&compiled, &mut stepper, mode) {
        Ok(q) => {
            q.assert_covers(&compiled, &stepper, mode).unwrap();
            q.record
        }
        Err((error, record)) => {
            assert_eq!(error.message(), row["message"].as_str().unwrap());
            record.unwrap()
        }
    };
    let label = row["label"].as_str().unwrap();
    assert_eq!(record["qualified"], want["qualified"], "{label}");
    // Hybrid candidates carry dense-factor roundoff (Rust unblocked vs LAPACK).
    let tolerance = if mode == "direct" { 1e-12 } else { 1e-9 };
    for key in ["field_relative_error", "reference_refinement_error"] {
        close(
            &format!("{label} {key}"),
            &record[key],
            &want[key],
            tolerance,
        );
    }
    for spectrum in ["monitor_spectrum", "reference_spectrum_refinement"] {
        for key in ["normalized_complex_error", "phase_degrees"] {
            close(
                &format!("{label} {spectrum}.{key}"),
                &record[spectrum][key],
                &want[spectrum][key],
                tolerance,
            );
        }
        assert_eq!(
            record[spectrum]["phase_entries"],
            want[spectrum]["phase_entries"]
        );
    }
    for key in [
        "field_gate",
        "horizon_steps",
        "horizon_s",
        "reference_subdivisions",
        "source_lanes",
        "actual_reference_steps",
        "requested_band_hz",
        "requested_waveforms",
        "physical_clock_alignment",
        "scope",
    ] {
        assert_eq!(record[key], want[key], "{label} {key}");
    }
}

#[test]
fn workload_qualification_records_match() {
    let fixture = load(QUALIFICATION);
    for row in fixture["records"].as_array().unwrap() {
        match row["case"]["execution"]["precision"].as_str().unwrap() {
            "float32" => qualification_case::<f32>(row),
            _ => qualification_case::<f64>(row),
        }
    }
}

const EXECUTOR: &str = include_str!("fixtures/generic/executor.json");

fn ulp_relative<T: Real>(got: &[T], want: &[f64]) -> f64 {
    got.iter()
        .zip(want)
        .map(|(g, w)| (g.to_f64() - w).abs() / w.abs().max(f64::MIN_POSITIVE))
        .fold(0f64, f64::max)
}

fn executor_case<T: Real>(row: &Value) {
    use metaclaw_harp::generic::compiler::compile_case;
    use metaclaw_harp::generic::executor::{RunOptions, prepare, prepare_checkpoint, run_passive};
    let label = row["label"].as_str().unwrap();
    let mode = row["mode"].as_str().unwrap();
    let compiled = compile_case::<T>(&row["case"], mode).unwrap();
    assert_eq!(compiled.case, row["normalized"], "{label}: normalized case");
    assert_bits(
        "source patterns",
        &compiled.source_patterns,
        &f64s(&row["patterns"]),
    );
    // pec_tm110 uses libm sin in both owners: bitwise initial state.
    assert_bits("initial E", &compiled.state.e, &f64s(&row["initial_e"]));
    assert_bits("initial H", &compiled.state.h, &f64s(&row["initial_h"]));
    // NumPy SIMD exp and the CRT exp may differ by one FP64 ulp before the
    // cast to field precision; the field-precision pulse agrees to 1 ulp_T.
    let pulse_err = ulp_relative(&compiled.pulse.values, &f64s(&row["pulse"]));
    let pulse_bitwise = compiled
        .pulse
        .values
        .iter()
        .zip(f64s(&row["pulse"]))
        .all(|(g, w)| g.to_f64().to_bits() == T::from_f64(w).to_f64().to_bits());
    eprintln!("{label}: pulse max relative difference {pulse_err:e} (bitwise {pulse_bitwise})");
    assert!(pulse_err <= 2. * T::EPSILON.to_f64(), "{label}: pulse");
    let mut prepared = prepare(compiled.clone(), mode).unwrap();
    let result = run_passive(&mut prepared, RunOptions::default()).unwrap();
    let r = &result.record;
    assert_eq!(r["status"], row["status"], "{label}");
    assert_eq!(r["selected_mode"], row["selected_mode"], "{label}");
    assert_eq!(r["timestep_count"], row["timestep_count"], "{label}");
    assert_eq!(
        r["region_mode_map"], row["region_mode_map"],
        "{label}: region map"
    );
    assert_eq!(
        r["spectral_precision"], row["spectral_precision"],
        "{label}"
    );
    assert_eq!(r["memory_plan"], row["memory_plan"], "{label}: memory plan");
    assert_eq!(r["mesh"], row["mesh"], "{label}: mesh metadata");
    assert_eq!(
        r["observation_metadata"], row["observation_metadata"],
        "{label}: observation metadata"
    );
    assert_eq!(
        r["field_time_convention"], row["field_time_convention"],
        "{label}: clocks"
    );
    let fields = result.final_fields.as_ref().unwrap();
    let (re, im): (Vec<f64>, Vec<f64>) = (
        result
            .monitor_dft
            .iter()
            .step_by(2)
            .map(|x| x.to_f64())
            .collect(),
        result
            .monitor_dft
            .iter()
            .skip(1)
            .step_by(2)
            .map(|x| x.to_f64())
            .collect(),
    );
    let reduced = mode == "hybrid_response";
    let hybrid = mode != "direct";
    // Bitwise when the pulse is bitwise and the arithmetic is replayed
    // (direct; hybrid with a dense factor also differs only by the unblocked
    // Cholesky). Otherwise: FP64 1e-12; FP32 hybrid factor roundoff 4e-6; the
    // reduced basis comes from an FP64 SVD instead of the LAPACK FP32 gesdd:
    // basis entries differ by ~eps_32, and over 128 FP32 steps the observed
    // field difference is 2.2e-6 of the largest entry; 1e-5 bounds it while
    // staying far below the Python reduction gate (5e-3).
    let tolerance = if reduced {
        1e-5
    } else if T::BYTES == 4 {
        if hybrid {
            4e-6
        } else {
            4. * f64::from(f32::EPSILON)
        }
    } else {
        1e-12
    };
    // Monitor outputs are scaled by the physical field magnitude: a monitor
    // on a field-free component carries only roundoff noise (|DFT| ~ 1e-21
    // against |E| ~ 1e-2 in the reduced sheet case), so its comparison floor
    // is the DFT bound steps*dt*max|E| (history: max|E|).
    let e_max = f64s(&row["final_e"])
        .iter()
        .fold(0f64, |m, v| m.max(v.abs()));
    let horizon = row["case"]["steps"].as_f64().unwrap() * row["case"]["dt_s"].as_f64().unwrap();
    let mut worst = 0f64;
    for (name, got, key, floor) in [
        ("final E", widen(&fields.electric_v_m), "final_e", 0.),
        ("final H", widen(&fields.magnetic_a_m), "final_h", 0.),
        ("DFT real", re.clone(), "dft_real", horizon * e_max),
        ("DFT imag", im.clone(), "dft_imag", horizon * e_max),
    ] {
        let want = f64s(&row[key]);
        let err = max_relative_floor(&got, &want, floor);
        worst = worst.max(err);
        eprintln!("{label}: {name} max relative difference {err:e}");
        assert!(err <= tolerance, "{label}: {name} {err:e} > {tolerance:e}");
    }
    if let Some(history) = &result.monitor_history {
        let err = max_relative_floor(&widen(history), &f64s(&row["history"]), e_max);
        eprintln!("{label}: history max relative difference {err:e}");
        assert!(err <= tolerance, "{label}: history");
    }
    for (name, got, key) in [
        ("initial energy", &result.initial_energy_j, "initial_energy"),
        ("final energy", &result.final_energy_j, "final_energy"),
    ] {
        let err = max_relative(got, &f64s(&row[key]));
        eprintln!("{label}: {name} max relative difference {err:e}");
        assert!(err <= tolerance.max(1e-12), "{label}: {name}");
    }
    let q = &r["representation_qualification"];
    let want = &row["qualification"];
    assert_eq!(q["qualified"], want["qualified"], "{label}");
    assert_eq!(
        q["actual_reference_steps"], want["actual_reference_steps"],
        "{label}"
    );
    if reduced {
        assert_eq!(
            r["preparation"]["local_factor_dimension"], row["reduced_rank"],
            "{label}: rank"
        );
    }
    // Cancel after three chunks, checkpoint, resume: identical to a fresh run.
    if let Some(resumed) = row.get("resumed").filter(|v| !v.is_null()) {
        let scratch = std::env::temp_dir().join(format!(
            "metaclaw-generic-parity-{label}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&scratch);
        let mut calls = 0;
        let mut cancel = || {
            calls += 1;
            calls > 3
        };
        let mut again = prepare(compiled.clone(), mode).unwrap();
        let interrupted = run_passive(
            &mut again,
            RunOptions {
                cancel: Some(&mut cancel),
                checkpoint_dir: Some(scratch.clone()),
                resume_record: None,
            },
        )
        .unwrap();
        assert_eq!(interrupted.status(), "cancelled");
        assert_eq!(
            interrupted.timestep_count(),
            resumed["cancelled_steps"].as_u64().unwrap() as usize
        );
        let record = interrupted.checkpoint().unwrap();
        let mut restored = prepare_checkpoint(compiled.clone(), &record).unwrap();
        let finished = run_passive(
            &mut restored,
            RunOptions {
                resume_record: Some(record.clone()),
                ..RunOptions::default()
            },
        )
        .unwrap();
        let fresh = result.final_fields.as_ref().unwrap();
        assert_eq!(
            finished.final_fields.as_ref().unwrap(),
            fresh,
            "{label}: resumed fields equal fresh"
        );
        assert_eq!(
            finished.monitor_dft, result.monitor_dft,
            "{label}: resumed DFT equal fresh"
        );
        assert_eq!(finished.final_energy_j, result.final_energy_j);
        let err = max_relative(
            &widen(&finished.final_fields.unwrap().electric_v_m),
            &f64s(&resumed["final_e"]),
        );
        assert!(err <= tolerance, "{label}: resumed vs Python {err:e}");
        // A changed horizon cannot resume from this checkpoint.
        let mut changed = row["case"].clone();
        changed["steps"] = serde_json::json!(row["case"]["steps"].as_u64().unwrap() + 1);
        let other = compile_case::<T>(&changed, "direct").unwrap();
        let mut direct = prepare(other, "direct").unwrap();
        let refused = run_passive(
            &mut direct,
            RunOptions {
                resume_record: Some(record),
                ..RunOptions::default()
            },
        );
        assert!(refused.unwrap_err().message().contains("inputs"));
        std::fs::remove_dir_all(&scratch).unwrap();
    }
    eprintln!("{label}: worst field/DFT relative difference {worst:e}");
}

#[test]
fn executor_runs_match_python_results_and_resume_exactly() {
    let fixture = load(EXECUTOR);
    for row in fixture["runs"].as_array().unwrap() {
        match row["case"]["execution"]["precision"].as_str().unwrap() {
            "float32" => executor_case::<f32>(row),
            _ => executor_case::<f64>(row),
        }
    }
}

/// `benchmarks.cases.cavity_case` (PEC TM110 cavity fixture).
fn cavity(cells: [usize; 3], steps: usize) -> Value {
    let dl = 0.001;
    let dt = 0.2 * dl / (299792458. * 3f64.sqrt());
    let f = 299792458. / 2.
        * (1. / (cells[0] as f64 * dl).powi(2) + 1. / (cells[1] as f64 * dl).powi(2)).sqrt();
    serde_json::json!({
        "schema": "metahz.harp-case/1", "id": "C1-cavity", "family": "C1", "revision": "pec-tm110-v1",
        "mesh": {"shape": cells, "spacing_m": [dl, dl, dl], "epsilon_r": 1., "mu_r": 1.,
                 "conductivity_s_m": 0., "boundary": "pec"},
        "dt_s": dt, "steps": steps, "frequencies_hz": [f],
        "initialization": {"kind": "pec_tm110", "amplitude_v_m": 1., "magnetic": "staggered_zero"},
        "sources": [], "monitor_e_indices": [0, 1], "implicit_e_indices": [], "expected_reuses": 4,
        "execution": {"device": "cpu", "precision": "float32", "evidence_reuse": false}
    })
}

fn scratch(name: &str) -> std::path::PathBuf {
    let path = std::env::temp_dir().join(format!("metaclaw-generic-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&path);
    path
}

#[test]
fn adaptive_rejects_unqualified_alternatives_and_freezes_the_plan() {
    use metaclaw_harp::generic::compiler::compile_case;
    use metaclaw_harp::generic::executor::{
        ADAPTIVE_COST_MODEL_REVISION, RunOptions, prepare, run_passive,
    };
    // Unexcited cavity: hybrid fails "Unexcited stability", reduction lacks a
    // full-rank source span; only Direct is admitted (Python behaves the same).
    let case = cavity([4, 4, 3], 16);
    let mut prepared =
        prepare(compile_case::<f32>(&case, "adaptive").unwrap(), "adaptive").unwrap();
    assert_eq!(prepared.selected_mode, "direct");
    let decision = prepared.decision_log[0].clone();
    assert_eq!(
        decision["cost_model_revision"],
        ADAPTIVE_COST_MODEL_REVISION
    );
    assert_eq!(decision["rejected_modes"].as_array().unwrap().len(), 2);
    assert_eq!(decision["selection_context"], "remaining");
    assert_eq!(decision["calibration_steps_per_sample"], 16);
    let row = &decision["decision_log"][0];
    assert_eq!(row["selected"], true);
    assert_eq!(
        row["execution_calibration_samples"]
            .as_array()
            .unwrap()
            .len(),
        3
    );
    let result = run_passive(&mut prepared, RunOptions::default()).unwrap();
    assert_eq!(result.status(), "completed");
    assert_eq!(result.record["decision_log"][0], decision);
    // Driven case: every admitted candidate was measured and one is frozen.
    let mut driven = cavity([4, 4, 3], 16);
    driven["initialization"] = serde_json::json!({"kind": "zero"});
    driven["sources"] = serde_json::json!([{"electric_index": 0, "amplitude": 0.01}, {"electric_index": 1, "amplitude": 0.01}]);
    let dt = driven["dt_s"].as_f64().unwrap();
    driven["waveform"] =
        serde_json::json!({"kind": "gaussian", "center_s": 6. * dt, "width_s": 2. * dt});
    let prepared = prepare(
        compile_case::<f32>(&driven, "adaptive").unwrap(),
        "adaptive",
    )
    .unwrap();
    let decision = &prepared.decision_log[0];
    let selected: Vec<&Value> = decision["decision_log"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|r| r["selected"] == true)
        .collect();
    assert_eq!(selected.len(), 1);
    assert!(["direct", "hybrid", "hybrid_response"].contains(&prepared.selected_mode.as_str()));
}

#[test]
fn evidence_store_persists_then_reuses_exact_workload_evidence() {
    use metaclaw_harp::generic::compiler::compile_case;
    use metaclaw_harp::generic::executor::prepare;
    let root = scratch("evidence");
    let mut case = cavity([4, 3, 3], 12);
    case["execution"] = serde_json::json!({"device": "cpu", "precision": "float64",
                                           "evidence_store": root.to_string_lossy()});
    let first = prepare(compile_case::<f64>(&case, "direct").unwrap(), "direct").unwrap();
    let evidence = first.qualification_evidence.as_ref().unwrap();
    assert_eq!(evidence["source"], "executed");
    assert_eq!(evidence["persisted"], true, "{evidence}");
    let second = prepare(compile_case::<f64>(&case, "direct").unwrap(), "direct").unwrap();
    assert_eq!(
        second.qualification_evidence.as_ref().unwrap()["source"],
        "persisted"
    );
    assert_eq!(
        second.qualification.as_ref().unwrap().record,
        first.qualification.as_ref().unwrap().record
    );
    // A changed horizon is a miss: new evidence is executed, never reused.
    case["steps"] = serde_json::json!(13);
    let third = prepare(compile_case::<f64>(&case, "direct").unwrap(), "direct").unwrap();
    assert_eq!(
        third.qualification_evidence.as_ref().unwrap()["source"],
        "executed"
    );
    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn worker_run_cancel_resume_and_artifacts() {
    use metaclaw_harp::generic::npz;
    use metaclaw_harp::generic::worker;
    let root = scratch("worker");
    let mut case = cavity([5, 4, 3], 20);
    case["execution"]["chunk_size"] = serde_json::json!(6);
    case["execution"]["record_history"] = serde_json::json!(true);
    let fresh = worker::run(&case, &root.join("fresh"), "direct").unwrap();
    assert_eq!(fresh["status"], "completed");
    let fields = npz::load(&root.join("fresh").join("fields.npz")).unwrap();
    assert_eq!(fields["electric_v_m"].descr, "<f4");
    let observations = npz::load(&root.join("fresh").join("observations.npz")).unwrap();
    assert_eq!(observations["history"].shape, vec![20, 2, 1]);
    // A pre-requested cancellation stops at the first chunk boundary.
    let job = root.join("cancelled");
    std::fs::create_dir_all(&job).unwrap();
    std::fs::write(job.join("cancel.requested"), b"").unwrap();
    let cancelled = worker::run(&case, &job, "direct").unwrap();
    assert_eq!(cancelled["status"], "cancelled");
    assert_eq!(cancelled["timestep_count"], 0);
    let resumed = worker::resume(&job, &root.join("resumed")).unwrap();
    assert_eq!(resumed["status"], "completed");
    let again = npz::load(&root.join("resumed").join("fields.npz")).unwrap();
    assert_eq!(again["electric_v_m"], fields["electric_v_m"]);
    assert_eq!(
        npz::load(&root.join("resumed").join("observations.npz")).unwrap()["dft_real"],
        observations["dft_real"]
    );
    assert!(
        worker::run(&case, &root.join("fresh"), "direct").is_err(),
        "job evidence is immutable"
    );
    let plan = worker::plan(&case, &root.join("plan"), "direct").unwrap();
    assert_eq!(plan["selected_mode"], "direct");
    worker::cancel(&root.join("fresh")).unwrap();
    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn changed_design_requalifies_and_refuses_other_precisions() {
    use metaclaw_harp::generic::compiler::compile_case;
    use metaclaw_harp::generic::executor::{RunOptions, prepare, prepare_changed, run_passive};
    let case = cavity([4, 4, 3], 10);
    let prepared = prepare(compile_case::<f32>(&case, "direct").unwrap(), "direct").unwrap();
    let mut changed = case.clone();
    changed["mesh"]["epsilon_r"] = serde_json::json!(2.);
    let mut next =
        prepare_changed(&prepared, compile_case::<f32>(&changed, "direct").unwrap()).unwrap();
    assert_eq!(
        next.changed_design.as_ref().unwrap()["accuracy_evidence_reused"],
        false
    );
    assert_eq!(
        run_passive(&mut next, RunOptions::default())
            .unwrap()
            .status(),
        "completed"
    );
    // The old evidence never covers the edited operator.
    let old = prepared.qualification.as_ref().unwrap();
    assert!(
        old.assert_covers(&next.compiled, &next.stepper, "direct")
            .is_err()
    );
}

#[test]
fn geometry_descriptor_midpoint_step_matches_local_step() {
    use metaclaw_harp::generic::interface::geometry_local_descriptor;
    use metaclaw_harp::local_coupling::dense::Dense;
    use metaclaw_harp::local_coupling::descriptor::PreparedLocalStep;
    let fixture = load(HYBRID_PLAN);
    let d = &fixture["descriptor"];
    let mesh = build_mesh(&MeshSpec {
        conductivity_s_m: metaclaw_harp::generic::mesh::Coefficient::Scalar(0.05),
        ..MeshSpec::new([3, 3, 3], 1e-3, metaclaw_harp::generic::mesh::Boundary::Pec)
    })
    .unwrap();
    let sources = f64s(&d["sources"]);
    let sources = Dense::new(sources.len() / 2, 2, sources).unwrap();
    let descriptor =
        geometry_local_descriptor(&mesh, &usizes(&d["indices"]), Some(&sources)).unwrap();
    let step = PreparedLocalStep::new(descriptor, d["step_dt"].as_f64().unwrap()).unwrap();
    let result = step
        .step(&f64s(&d["step_state"]), &f64s(&d["step_input"]))
        .unwrap();
    // LU with LAPACK pivot selection; dgetrs vs sequential substitutions:
    // roundoff relative to the condition (~1) times eps.
    let err = max_relative(&result.state, &f64s(&d["step_next"]));
    assert!(err <= 1e-14, "midpoint state {err:e}");
    let err = max_relative(&result.output, &f64s(&d["step_output"]));
    assert!(err <= 1e-14, "midpoint output {err:e}");
    let (g, w) = (
        result.energy_change,
        d["step_energy_change"].as_f64().unwrap(),
    );
    assert!(
        (g - w).abs() <= 1e-13 * w.abs().max(1.),
        "energy change {g:e} vs {w:e}"
    );
    assert!(
        result.energy_residual.abs() <= 1e-13
            && d["step_energy_residual"].as_f64().unwrap().abs() <= 1e-13
    );
    let (g, w) = (step.condition(), d["step_condition"].as_f64().unwrap());
    assert!((g - w).abs() <= 1e-12 * w, "condition {g} vs {w}");
}

#[test]
fn schur_cache_reuse_and_lazy_sparse_diagnostic_factor_stay_separate() {
    use metaclaw_harp::generic::interface::{HybridOptions, HybridStepper, LocalAlgebra};
    use metaclaw_harp::local_coupling::schur_cache::BoundedSchurCache;
    use std::sync::Arc;
    // Python: test_sparse_lazy_diagnostic_and_explicit_dense_cache_remain_separate.
    let mesh = Arc::new(
        build_mesh(&MeshSpec::new(
            [5, 5, 5],
            1e-3,
            metaclaw_harp::generic::mesh::Boundary::Pec,
        ))
        .unwrap(),
    );
    let dt = 0.3 * mesh.cfl_dt_s;
    let indices: Vec<usize> = (0..130).collect();
    let mut fast =
        HybridStepper::<f64>::new(Arc::clone(&mesh), dt, &indices, HybridOptions::default())
            .unwrap();
    assert!(
        fast.preparation.contains_key("sparse_abi"),
        "auto algebra selects sparse above 128 states"
    );
    assert_eq!(fast.factorization_count, 1);
    let f = fast.diagnostic_factor().unwrap();
    assert!(Arc::ptr_eq(&f, &fast.diagnostic_factor().unwrap()));
    assert_eq!(fast.factorization_count, 2);
    assert!(
        fast.preparation["diagnostic_cholesky_seconds"]
            .as_f64()
            .unwrap()
            >= 0.
    );
    let mut cache = BoundedSchurCache::default();
    let first = HybridStepper::<f64>::new(
        Arc::clone(&mesh),
        dt,
        &indices,
        HybridOptions {
            factor_cache: Some(&mut cache),
            local_algebra: LocalAlgebra::Auto,
            ..HybridOptions::default()
        },
    )
    .unwrap();
    let second = HybridStepper::<f64>::new(
        Arc::clone(&mesh),
        dt,
        &indices,
        HybridOptions {
            factor_cache: Some(&mut cache),
            ..HybridOptions::default()
        },
    )
    .unwrap();
    assert_eq!(first.factorization_count, 1);
    assert_eq!(second.factorization_count, 0);
    assert_eq!(second.preparation["factor_cache"]["action"], "reuse");
    assert!(!first.preparation.contains_key("sparse_abi"));
    assert!(
        HybridStepper::<f64>::new(
            Arc::clone(&mesh),
            dt,
            &indices,
            HybridOptions {
                factor_cache: Some(&mut cache),
                local_algebra: LocalAlgebra::Sparse,
                ..HybridOptions::default()
            },
        )
        .is_err()
    );
    // Sparse and dense steppers propagate the same equation.
    let mut dense = HybridStepper::<f64>::new(
        Arc::clone(&mesh),
        dt,
        &indices,
        HybridOptions {
            local_algebra: LocalAlgebra::Dense,
            ..HybridOptions::default()
        },
    )
    .unwrap();
    let mut a = fast.zero_state(2).unwrap();
    for (k, v) in a.e.iter_mut().enumerate() {
        *v = ((k * 7919) % 101) as f64 * 1e-3 - 0.05;
    }
    let mut b = a.clone();
    for _ in 0..9 {
        fast.step(&mut a, None).unwrap();
        dense.step(&mut b, None).unwrap();
    }
    let err = max_relative(&a.e, &b.e);
    assert!(err <= 1e-13, "sparse vs dense {err:e}");
}
