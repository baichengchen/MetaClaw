//! Parity of the closed-PEC local-coupling/reduction port against the retained
//! Python modules (fixtures: tools/gen_local_coupling_gap_fixtures.py).
//!
//! Metric: max |rust - python| / max(max |python|, tiny) over each array
//! ("array-relative"). Bitwise checks are stated as such. Factorizations
//! (LU/Cholesky/SVD/LDL^T) use different accumulation orders than LAPACK or
//! SuperLU, so values derived from them are held to residual-justified bounds
//! of 1e-12 (FP64) or 2e-5 (FP32 fields/factors), each stated at the check.
use metaclaw_harp::local_coupling::{
    antenna_policy::{probe_error, response_fixture_case},
    closed_pec::{
        Csr, HybridOptions, HybridStepper, KernelOperators, LocalAlgebra, LocalSolve, PlanOptions,
        Pulse, YeeOperator, YeeState, advance_kernel, geometry_local_descriptor, plan_hybrid_step,
        select_implicit_support, weighted_interface_adjoint,
    },
    dense::{C64, CDense, Dense, LocalError},
    descriptor::{LocalDescriptor, PreparedLocalStep},
    interface_1d::refinement_study,
    reduced_hybrid::{ReducedHybridStepper, long_memory_diagnostic, prepare_reduced_hybrid},
    reduction::{congruence_reduce, qualify_reduction, sample_local_states, snapshot_basis},
    response::{DiscreteResponse, ResponseRecurrence, short_convolution},
    reuse::{
        LAYERS, ProjectionRom, ResponseEntry, ResponseIdentity, ResponseValues, RomDomain,
        invalidated_layers, validated_or_fresh,
    },
    scalar::Real,
    schur_cache::{BoundedSchurCache, SchurCompatibility},
    sparse_factor::SparseLocalFactor,
};
use serde_json::Value;

fn load(name: &str) -> Value {
    let path = format!(
        "{}/tests/fixtures/local_coupling_gap/{name}",
        env!("CARGO_MANIFEST_DIR")
    );
    serde_json::from_str(&std::fs::read_to_string(path).expect("fixture")).expect("json")
}
fn floats(v: &Value) -> Vec<f64> {
    v.as_array()
        .expect("array")
        .iter()
        .map(|x| x.as_f64().expect("number"))
        .collect()
}
fn usizes(v: &Value) -> Vec<usize> {
    v.as_array()
        .expect("array")
        .iter()
        .map(|x| x.as_u64().expect("index") as usize)
        .collect()
}
fn dense(v: &Value) -> Dense {
    let shape = usizes(&v["shape"]);
    let (rows, cols) = match shape.len() {
        1 => (shape[0], 1),
        2 => (shape[0], shape[1]),
        _ => panic!("matrix shape"),
    };
    Dense::new(rows, cols, floats(&v["data"])).unwrap()
}
fn cdense(v: &Value) -> CDense {
    let shape = usizes(&v["shape"]);
    let (rows, cols) = if shape.len() == 1 {
        (shape[0], 1)
    } else {
        (shape[0], shape[1])
    };
    let data = floats(&v["re"])
        .into_iter()
        .zip(floats(&v["im"]))
        .map(|(r, i)| C64::new(r, i))
        .collect();
    CDense { rows, cols, data }
}
fn csr(v: &Value) -> Csr<f64> {
    let shape = usizes(&v["shape"]);
    Csr::new(
        shape[0],
        shape[1],
        usizes(&v["indptr"]),
        usizes(&v["indices"]),
        floats(&v["data"]),
    )
    .unwrap()
}
fn descriptor(v: &Value) -> LocalDescriptor {
    LocalDescriptor::new(
        dense(&v["M"]),
        dense(&v["J"]),
        dense(&v["R"]),
        dense(&v["B"]),
        dense(&v["D_p"]),
        v["region_id"].as_str().unwrap(),
        v["revision"].as_str().unwrap(),
        v["provenance"].as_str().unwrap(),
    )
    .unwrap()
}

/// Array-relative difference.
fn rel(actual: &[f64], expected: &[f64]) -> f64 {
    assert_eq!(actual.len(), expected.len(), "length");
    let scale = expected
        .iter()
        .fold(0f64, |m, v| m.max(v.abs()))
        .max(f64::MIN_POSITIVE);
    actual
        .iter()
        .zip(expected)
        .fold(0f64, |m, (a, b)| m.max((a - b).abs()))
        / scale
}
fn check(label: &str, actual: &[f64], expected: &[f64], tol: f64) -> f64 {
    let d = rel(actual, expected);
    println!("{label}: array-relative max difference {d:.3e} (limit {tol:.0e})");
    assert!(d <= tol, "{label}: {d:e} > {tol:e}");
    d
}
fn check_scalar(label: &str, actual: f64, expected: f64, tol: f64) {
    let d = (actual - expected).abs() / expected.abs().max(f64::MIN_POSITIVE);
    println!("{label}: relative difference {d:.3e} (limit {tol:.0e})");
    assert!(d <= tol, "{label}: {actual:e} vs {expected:e}");
}
fn bitwise(label: &str, actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len(), "{label} length");
    let mismatches = actual
        .iter()
        .zip(expected)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    println!(
        "{label}: bitwise mismatches {mismatches}/{}",
        expected.len()
    );
    assert_eq!(mismatches, 0, "{label}");
}
fn complex_rel(actual: &CDense, expected: &CDense) -> f64 {
    assert_eq!((actual.rows, actual.cols), (expected.rows, expected.cols));
    let scale = expected
        .data
        .iter()
        .fold(0f64, |m, z| m.max(z.norm()))
        .max(f64::MIN_POSITIVE);
    actual
        .data
        .iter()
        .zip(&expected.data)
        .fold(0f64, |m, (a, b)| m.max((a - b).norm()))
        / scale
}
fn refused(v: &Value) -> bool {
    v["refused"].as_bool().unwrap()
}

struct Mesh {
    curl: Csr<f64>,
    loss: Vec<f64>,
    electric: Vec<f64>,
    magnetic: Vec<f64>,
    boundary: String,
    axes: Vec<Vec<f64>>,
    cfl: f64,
}
impl Mesh {
    fn parse(v: &Value) -> Self {
        Self {
            curl: csr(&v["curl"]),
            loss: floats(&v["loss_rate"]),
            electric: floats(&v["electric_mass"]),
            magnetic: floats(&v["magnetic_mass"]),
            boundary: v["boundary"].as_str().unwrap().into(),
            axes: v["axes_m"].as_array().unwrap().iter().map(floats).collect(),
            cfl: v["cfl_dt_s"].as_f64().unwrap(),
        }
    }
    fn op(&self) -> YeeOperator<'_> {
        YeeOperator {
            curl: &self.curl,
            loss_rate: &self.loss,
            electric_mass: &self.electric,
            magnetic_mass: &self.magnetic,
            boundary: &self.boundary,
            axes_m: &self.axes,
        }
    }
}

#[test]
fn descriptor_step_and_response_match_python() {
    let fx = load("descriptor_response.json");
    let d = descriptor(&fx["descriptor"]);
    let v = &fx["validation"];
    let val = d.validation();
    check_scalar(
        "M minimum eigenvalue",
        val.m_minimum_eigenvalue,
        v["M_minimum_eigenvalue"].as_f64().unwrap(),
        1e-14,
    );
    check_scalar(
        "M condition",
        val.m_condition,
        v["M_condition"].as_f64().unwrap(),
        1e-14,
    );
    check_scalar(
        "sym(D_p) minimum eigenvalue",
        val.sym_d_p_minimum_eigenvalue,
        v["sym_D_p_minimum_eigenvalue"].as_f64().unwrap(),
        1e-13,
    );
    let prepared = PreparedLocalStep::new(d.clone(), 0.03).unwrap();
    bitwise(
        "midpoint N",
        prepared.n_matrix().data(),
        dense(&fx["N"]).data(),
    );
    // dgecon on an LU computed with a different accumulation order.
    check_scalar(
        "dgecon 1-norm condition",
        prepared.condition(),
        fx["condition"].as_f64().unwrap(),
        1e-12,
    );
    let response = DiscreteResponse::from_step(&prepared).unwrap();
    for (name, m) in [
        ("A", response.a()),
        ("B_d", response.b_d()),
        ("C", response.c()),
        ("D", response.d()),
    ] {
        check(
            &format!("response {name}"),
            m.data(),
            dense(&fx["response"][name]).data(),
            1e-14,
        );
    }
    assert_eq!(
        response.storage_bytes() as u64,
        fx["storage_bytes"].as_u64().unwrap()
    );
    let meta = prepared.metadata();
    let m = &fx["metadata"];
    assert_eq!(
        meta.factor_nonzeros as u64,
        m["factor_nonzeros"].as_u64().unwrap()
    );
    assert_eq!(
        meta.factor_storage_bytes as u64,
        m["factor_storage_bytes"].as_u64().unwrap()
    );
    assert_eq!(
        meta.operator_storage_bytes as u64,
        m["operator_storage_bytes"].as_u64().unwrap()
    );
    assert_eq!(
        meta.workspace_bound_bytes as u64,
        m["workspace_bound_bytes"].as_u64().unwrap()
    );
    let omega = floats(&fx["omega"]);
    for (k, y) in response
        .frequency_response(&omega)
        .unwrap()
        .iter()
        .enumerate()
    {
        let d = complex_rel(y, &cdense(&fx["frequency_response"][k]));
        println!("frequency response {k}: array-relative {d:.3e}");
        assert!(d <= 1e-13);
    }
    let inputs = dense(&fx["inputs"]);
    let initial = floats(&fx["initial"]);
    let mut recurrence = ResponseRecurrence::new(&response, Some(&initial)).unwrap();
    let outputs: Vec<f64> = (0..inputs.rows())
        .flat_map(|t| recurrence.step(inputs.row(t)).unwrap())
        .collect();
    check(
        "recurrence outputs (160 steps)",
        &outputs,
        dense(&fx["recurrence_outputs"]).data(),
        1e-13,
    );
    let conv = short_convolution(&response, &inputs, Some(&initial), 512).unwrap();
    check(
        "short convolution",
        conv.data(),
        dense(&fx["convolution_outputs"]).data(),
        1e-13,
    );
    let mut state = initial.clone();
    let mut steps = Vec::new();
    for t in 0..inputs.rows() {
        let s = prepared.step(&state, inputs.row(t)).unwrap();
        steps.extend(s.output.iter().copied());
        steps.extend([
            s.energy_change,
            s.supplied_energy,
            s.dissipated_energy,
            s.energy_residual,
        ]);
        state = s.state;
    }
    let expected = dense(&fx["factor_steps"]);
    let width = expected.cols();
    for col in 0..width - 1 {
        let a: Vec<f64> = steps.iter().skip(col).step_by(width).copied().collect();
        check(
            &format!("factor step column {col}"),
            &a,
            &expected.column(col),
            1e-12,
        );
    }
    // The energy residual is a roundoff-level cancellation (~1e-17 of O(0.1)
    // energies): compare it absolutely against the stored energy scale.
    let residual: Vec<f64> = steps
        .iter()
        .skip(width - 1)
        .step_by(width)
        .copied()
        .collect();
    let worst = residual
        .iter()
        .zip(expected.column(width - 1))
        .fold(0f64, |m, (a, b)| m.max((a - b).abs()));
    println!("energy residual: max absolute difference {worst:.3e} (limit 1e-15)");
    assert!(worst <= 1e-15);
    // Resume from the Python checkpoint itself and from the Rust one.
    let checkpoint = &fx["checkpoint"];
    let mut prefix = ResponseRecurrence::new(&response, Some(&initial)).unwrap();
    for t in 0..61 {
        prefix.step(inputs.row(t)).unwrap();
    }
    let own = prefix.checkpoint();
    for key in [
        "schema",
        "region_id",
        "revision",
        "dt",
        "state_count",
        "input_count",
        "next_sample",
    ] {
        assert_eq!(own[key], checkpoint[key], "checkpoint {key}");
    }
    check(
        "checkpoint state",
        &floats(&own["state"]),
        &floats(&checkpoint["state"]),
        1e-13,
    );
    let mut restored = ResponseRecurrence::resume(&response, checkpoint).unwrap();
    let restarted: Vec<f64> = (61..inputs.rows())
        .flat_map(|t| restored.step(inputs.row(t)).unwrap())
        .collect();
    check(
        "restart from Python checkpoint",
        &restarted,
        dense(&fx["restarted_outputs"]).data(),
        1e-13,
    );
    let lossless = LocalDescriptor::with_defaults(
        Dense::identity(3),
        Dense::new(3, 3, vec![0., 1., 0., -1., 0., 0., 0., 0., 0.]).unwrap(),
        Dense::zeros(3, 3),
        Dense::new(3, 1, vec![1.; 3]).unwrap(),
        Dense::zeros(1, 1),
    )
    .unwrap();
    let stepper = PreparedLocalStep::new(lossless, 0.7).unwrap();
    let mut x = vec![1., 0.2, 0.3];
    for _ in 0..100 {
        x = stepper.step(&x, &[0.]).unwrap().state;
    }
    check(
        "lossless DC-mode trajectory",
        &x,
        &floats(&fx["lossless_final"]),
        1e-12,
    );
    // Refusals.
    let r = &fx["refusals"];
    for part in ["M", "J", "R", "D_p"] {
        assert!(refused(&r[format!("structure_{part}")]));
        let mut mats: Vec<Dense> = [d.m(), d.j(), d.r(), d.b(), d.d_p()]
            .map(Dense::clone)
            .to_vec();
        let index = ["M", "J", "R", "B", "D_p"]
            .iter()
            .position(|n| *n == part)
            .unwrap();
        mats[index].set(0, 0, if part == "J" { 0.1 } else { -1. });
        let [m0, j0, r0, b0, d0] = <[Dense; 5]>::try_from(mats).unwrap();
        assert!(
            LocalDescriptor::with_defaults(m0, j0, r0, b0, d0).is_err(),
            "structure {part}"
        );
    }
    assert!(PreparedLocalStep::bounded(d.clone(), 0.03, 2048, 1).is_err());
    assert!(PreparedLocalStep::bounded(d.clone(), 0.03, 2, 1 << 26).is_err());
    let new =
        DiscreteResponse::from_step(&PreparedLocalStep::new(d.clone(), 0.04).unwrap()).unwrap();
    let fresh = ResponseRecurrence::new(&response, None)
        .unwrap()
        .checkpoint();
    assert!(ResponseRecurrence::resume(&new, &fresh).is_err());
    assert!(short_convolution(&response, &Dense::zeros(513, 2), None, 512).is_err());
    assert!(
        response
            .frequency_response(&[core::f64::consts::PI / 0.03])
            .is_err()
    );
    for key in [
        "factor_memory",
        "factor_dimension",
        "checkpoint_dt",
        "convolution_513",
        "nyquist",
    ] {
        assert!(refused(&r[key]));
    }
}

#[test]
fn congruence_reduction_and_qualification_match_python() {
    let fx = load("reduction.json");
    let full = descriptor(&fx["descriptor"]);
    let dt = fx["dt"].as_f64().unwrap();
    let prepared = PreparedLocalStep::new(full.clone(), dt).unwrap();
    let training = dense(&fx["training"]);
    let snapshots = sample_local_states(&prepared, &training, None).unwrap();
    check(
        "sampled local states",
        snapshots.data(),
        dense(&fx["snapshots"]).data(),
        1e-12,
    );
    let rank = fx["rank"].as_u64().unwrap() as usize;
    let python_basis = dense(&fx["basis"]);
    let basis = snapshot_basis(&full, &dense(&fx["snapshots"]), rank).unwrap();
    // SVD column signs are conventions: align each column's sign first.
    let mut aligned = basis.clone();
    for j in 0..rank {
        let dot: f64 = (0..basis.rows())
            .map(|i| basis.get(i, j) * python_basis.get(i, j))
            .sum();
        if dot < 0. {
            for i in 0..basis.rows() {
                aligned.set(i, j, -basis.get(i, j));
            }
        }
    }
    // The energy-weighted POD columns are separated singular vectors; the
    // trailing ones (singular-value gap ~1e-6 of the leading) carry a larger
    // but still residual-level SVD perturbation.
    check(
        "energy-weighted POD basis (sign-aligned)",
        aligned.data(),
        python_basis.data(),
        1e-8,
    );
    let reduced = congruence_reduce(&full, &python_basis).unwrap();
    let expected = descriptor(&fx["reduced"]);
    assert_eq!(reduced.descriptor().revision(), expected.revision());
    for (name, a, b) in [
        ("M_r", reduced.descriptor().m(), expected.m()),
        ("J_r", reduced.descriptor().j(), expected.j()),
        ("R_r", reduced.descriptor().r(), expected.r()),
        ("B_r", reduced.descriptor().b(), expected.b()),
    ] {
        check(&format!("congruence {name}"), a.data(), b.data(), 1e-13);
    }
    let heldout: Vec<(String, Dense)> = fx["heldout"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| (p[0].as_str().unwrap().into(), dense(&p[1])))
        .collect();
    let loads: Vec<Dense> = fx["loads"].as_array().unwrap().iter().map(dense).collect();
    let omega = floats(&fx["omega"]);
    for (key, basis) in [
        ("report", python_basis.clone()),
        ("exact_report", dense(&fx["full_rank_basis"])),
    ] {
        let reduced = congruence_reduce(&full, &basis).unwrap();
        let q = qualify_reduction(
            &full,
            &reduced,
            dt,
            &heldout,
            &omega,
            &["training"],
            Some(&loads),
            None,
            50.,
        )
        .unwrap();
        let p = &fx[key];
        assert_eq!(q.qualified, p["qualified"].as_bool().unwrap());
        assert_eq!(
            q.reduced_dimension as u64,
            p["reduced_dimension"].as_u64().unwrap()
        );
        assert_eq!(q.basis_bytes as u64, p["basis_bytes"].as_u64().unwrap());
        // Roundoff-level errors of an exact reduction: absolute agreement.
        for (label, a, b) in [
            (
                "complex S",
                q.max_complex_s_absolute_error,
                p["max_complex_S_absolute_error"].as_f64().unwrap(),
            ),
            (
                "time output",
                q.max_output_relative_error,
                p["max_output_relative_error"].as_f64().unwrap(),
            ),
            (
                "state",
                q.max_reconstructed_state_relative_error,
                p["max_reconstructed_state_relative_error"]
                    .as_f64()
                    .unwrap(),
            ),
        ] {
            println!("{key} {label}: rust {a:.3e} python {b:.3e}");
            assert!((a - b).abs() <= 1e-12 && a <= 1e-12);
        }
        assert_eq!(q.heldout.len(), p["heldout"].as_array().unwrap().len());
    }
    let r = &fx["refusals"];
    assert!(
        refused(&r["overlap"])
            && refused(&r["rank_deficient"])
            && refused(&r["snapshot_rank"])
            && refused(&r["active_load"])
    );
    let reduced = congruence_reduce(&full, &python_basis).unwrap();
    let training_case = vec![("training".to_string(), training.clone())];
    assert!(
        qualify_reduction(
            &full,
            &reduced,
            dt,
            &training_case,
            &omega,
            &["training"],
            None,
            None,
            1.
        )
        .is_err()
    );
    assert!(
        congruence_reduce(
            &full,
            &Dense::new(full.state_count(), 2, vec![1.; 2 * full.state_count()]).unwrap()
        )
        .is_err()
    );
    assert!(
        snapshot_basis(
            &full,
            &Dense::new(full.state_count(), 3, vec![1.; 3 * full.state_count()]).unwrap(),
            2
        )
        .is_err()
    );
    let active = [Dense::identity(2).scale(-1.)];
    assert!(
        qualify_reduction(
            &full,
            &reduced,
            dt,
            &heldout,
            &omega,
            &[],
            Some(&active),
            None,
            1.
        )
        .is_err()
    );
}

fn identity() -> ResponseIdentity {
    ResponseIdentity::new(
        "geometry-1",
        "mesh-1",
        "cpml-1",
        "law-1",
        &[1., 2.],
        "complex128",
        "ports-1",
        "plane-1",
        "implementation-1",
        "",
    )
    .unwrap()
}

#[test]
fn response_reuse_contracts_match_python() {
    let fx = load("reuse.json");
    let base = identity();
    for layer in LAYERS {
        assert_eq!(
            base.key(layer).unwrap(),
            fx["identity_keys"][layer].as_str().unwrap(),
            "key {layer}"
        );
    }
    println!("response reuse: 4 layer keys byte-identical");
    for case in fx["invalidation"].as_array().unwrap() {
        let mut changed = base.clone();
        let value = &case["value"];
        match case["field"].as_str().unwrap() {
            "geometry" => changed.geometry = value.as_str().unwrap().into(),
            "mesh" => changed.mesh = value.as_str().unwrap().into(),
            "boundary_pml" => changed.boundary_pml = value.as_str().unwrap().into(),
            "material_frequency_law" => {
                changed.material_frequency_law = value.as_str().unwrap().into()
            }
            "frequency_set" => changed.frequency_set = floats(value),
            "precision" => changed.precision = value.as_str().unwrap().into(),
            "implementation" => changed.implementation = value.as_str().unwrap().into(),
            "source_basis" => changed.source_basis = value.as_str().unwrap().into(),
            "port_reference_plane" => changed.port_reference_plane = value.as_str().unwrap().into(),
            _ => changed.label = value.as_str().unwrap().into(),
        }
        let changed = changed.validated().unwrap();
        let expected: Vec<&str> = case["layers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_str().unwrap())
            .collect();
        assert_eq!(
            invalidated_layers(&base, &changed),
            expected,
            "{}",
            case["field"]
        );
        assert_eq!(invalidated_layers(&changed, &base), expected);
        for layer in LAYERS {
            assert_eq!(
                changed.key(layer).unwrap(),
                case["keys"][layer].as_str().unwrap()
            );
        }
    }
    for (k, changes) in [
        ("geometry", ""),
        ("frequency_set", "empty"),
        ("frequency_set", "descending"),
        ("frequency_set", "repeated"),
        ("frequency_set", "zero"),
        ("frequency_set", "nan"),
        ("precision", "float64"),
    ]
    .iter()
    .enumerate()
    .map(|(i, c)| (i, *c))
    {
        assert!(refused(&fx["refused_identities"][k]));
        let mut bad = base.clone();
        match changes {
            ("geometry", _) => bad.geometry.clear(),
            ("precision", p) => bad.precision = p.into(),
            (_, "empty") => bad.frequency_set.clear(),
            (_, "descending") => bad.frequency_set = vec![2., 1.],
            (_, "repeated") => bad.frequency_set = vec![1., 1.],
            (_, "zero") => bad.frequency_set = vec![0., 1.],
            _ => bad.frequency_set = vec![1., f64::NAN],
        }
        assert!(bad.validated().is_err());
    }
    let e = &fx["entry"];
    let values = cdense(&e["values"]);
    let entry = ResponseEntry::create(
        &base,
        "response",
        ResponseValues::Complex128(values.data.clone()),
        &[1, 2],
        &e["provenance_value"],
    )
    .unwrap();
    assert_eq!(entry.key, e["key"].as_str().unwrap());
    assert_eq!(entry.provenance, e["provenance"].as_str().unwrap());
    assert_eq!(entry.dtype, e["dtype"].as_str().unwrap());
    let hex: String = entry
        .payload_bytes
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(hex, e["payload_hex"].as_str().unwrap());
    assert!(
        entry
            .retrieve(&base, "response", &e["provenance_value"])
            .is_ok()
    );
    let mut corrupt = entry.clone();
    corrupt.payload_bytes[0] ^= 1;
    assert!(
        corrupt
            .retrieve(&base, "response", &e["provenance_value"])
            .is_err()
    );
    assert!(
        entry
            .retrieve(&base, "basis", &e["provenance_value"])
            .is_err()
    );
    println!("response reuse: entry key, provenance token and payload bytes identical");
    let domain = RomDomain::new(base.clone(), (1., 2.), (-0.2, 0.2)).unwrap();
    let rom = ProjectionRom::new(&cdense(&fx["snapshots"]), 4, domain).unwrap();
    let rhs = cdense(&fx["rhs"]);
    let output = cdense(&fx["output_map"]);
    for ev in fx["evaluations"].as_array().unwrap() {
        let a = cdense(&ev["matrix"]);
        let (fr, ed) = (
            ev["frequency"].as_f64().unwrap(),
            ev["edit"].as_f64().unwrap(),
        );
        let r = rom.evaluate(&a, &rhs, &output, &base, fr, ed).unwrap();
        let ds = complex_rel(&r.state, &cdense(&ev["state"]));
        let dout = complex_rel(&r.output, &cdense(&ev["output"]));
        println!("ROM f={fr} e={ed}: state {ds:.3e}, output {dout:.3e}");
        assert!(ds <= 1e-12 && dout <= 1e-12);
        check_scalar(
            "ROM estimated output error",
            r.estimated_output_error,
            ev["estimated_output_error"].as_f64().unwrap(),
            1e-10,
        );
        check_scalar(
            "ROM relative residual",
            r.relative_residual,
            ev["relative_residual"].as_f64().unwrap(),
            1e-9,
        );
        check_scalar(
            "ROM stability lower",
            r.stability_lower,
            ev["stability_lower"].as_f64().unwrap(),
            1e-12,
        );
        let fresh = cdense(&ev["fresh"]);
        let actual: f64 = output
            .matmul(&{
                let mut d = r.state.clone();
                for (x, y) in d.data.iter_mut().zip(&fresh.data) {
                    *x -= y;
                }
                d
            })
            .frobenius();
        assert!(r.estimated_output_error >= actual);
        assert!(rom.evaluate(&a, &rhs, &output, &base, 2.01, 0.).is_err());
    }
    let (value, receipt) = validated_or_fresh(|| Ok(2.), || Ok(1.), |x| *x == 1.).unwrap();
    assert_eq!((value, receipt.route), (1., "fresh"));
    assert!(
        validated_or_fresh(
            || Err(metaclaw_harp::local_coupling::reuse::ReuseError::Refused(
                "domain"
            )),
            || Ok(1.),
            |_| true
        )
        .is_err()
    );
}

#[test]
fn schur_cache_matches_python() {
    let fx = load("schur_cache.json");
    let axes: Vec<Vec<f64>> = fx["axes_m"]
        .as_array()
        .unwrap()
        .iter()
        .map(floats)
        .collect();
    let dt = fx["dt_s"].as_f64().unwrap();
    let key = SchurCompatibility::new("local", &[0, 1], &axes, dt, "float64").unwrap();
    let mut dt2 = key.clone();
    dt2.dt_s = 2. * dt;
    let dt2 = dt2.validated().unwrap();
    let a = dense(&fx["a"]);
    let b = dense(&fx["b"]);
    // Two-entry byte cap in each implementation's own key accounting.
    let entry = 2 * 32 + BoundedSchurCache::compatibility_bytes(&key);
    let mut cache = BoundedSchurCache::new(2 * entry + 8, 16).unwrap();
    for event in fx["events"].as_array().unwrap() {
        let k = if event["key"] == "key" { &key } else { &dt2 };
        let m = if event["matrix"] == "a" { &a } else { &b };
        let (_, receipt) = cache.prepare(k, m.data(), 2).unwrap();
        assert_eq!(receipt.action, event["action"].as_str().unwrap());
        assert_eq!(cache.reuses as u64, event["reuses"].as_u64().unwrap());
        assert_eq!(cache.rebuilds as u64, event["rebuilds"].as_u64().unwrap());
        assert_eq!(cache.evictions as u64, event["evictions"].as_u64().unwrap());
        assert_eq!(cache.len() as u64, event["entries"].as_u64().unwrap());
    }
    let mut small = BoundedSchurCache::new(128 << 20, 1).unwrap();
    for event in fx["count_events"].as_array().unwrap() {
        let k = if event["key"] == "key" { &key } else { &dt2 };
        let (_, receipt) = small.prepare(k, a.data(), 2).unwrap();
        assert_eq!(receipt.action, event["action"].as_str().unwrap());
        assert_eq!(small.evictions as u64, event["evictions"].as_u64().unwrap());
    }
    println!(
        "schur cache: reuse/rebuild/eviction sequence identical ({} events)",
        10
    );
    let (factor, _) = BoundedSchurCache::default()
        .prepare(&key, a.data(), 2)
        .unwrap();
    check(
        "Cholesky 2x2",
        factor.view::<f64>().unwrap(),
        dense(&fx["factor_a"]).data(),
        1e-15,
    );
    let spd = dense(&fx["spd12"]);
    let indices: Vec<usize> = (0..12).collect();
    let key12 = SchurCompatibility::new("local", &indices, &axes, dt, "float64").unwrap();
    let (factor, _) = BoundedSchurCache::default()
        .prepare(&key12, spd.data(), 12)
        .unwrap();
    // Cholesky vs LAPACK dpotrf: |dL| <= c n eps |L|-scale for an SPD matrix of condition ~5.
    check(
        "Cholesky 12x12",
        factor.view::<f64>().unwrap(),
        dense(&fx["factor_12"]).data(),
        1e-14,
    );
    let r = &fx["refusals"];
    for k in [
        "nonsymmetric",
        "precision",
        "dimension",
        "nan_clock",
        "unsorted",
        "not_pd",
    ] {
        assert!(refused(&r[k]), "{k}");
    }
    let mut c = BoundedSchurCache::default();
    assert!(c.prepare(&key, &[1., 0.1, 0., 1.], 2).is_err());
    assert!(c.prepare(&key, &[1f32, 0., 0., 1.], 2).is_err());
    assert!(c.prepare(&key, Dense::identity(3).data(), 3).is_err());
    let mut nan = key.clone();
    nan.dt_s = f64::NAN;
    assert!(nan.validated().is_err());
    let mut unsorted = key.clone();
    unsorted.indices = vec![1, 0];
    assert!(unsorted.validated().is_err());
    assert!(matches!(
        c.prepare(&key, &[1., 2., 2., 1.], 2),
        Err(LocalError::Arithmetic(_))
    ));
    assert!(matches!(
        BoundedSchurCache::new(64, 1)
            .unwrap()
            .prepare(&key, a.data(), 2),
        Err(LocalError::Memory(_))
    ));
}

fn sparse_case<T: Real>(case: &Value, tol: f64) {
    let a = csr(&case["a"]);
    let old = csr(&case["old"]);
    let n = a.rows;
    let to_dense = |m: &Csr<f64>| {
        let mut d = vec![0.; n * n];
        for r in 0..n {
            for k in m.indptr[r]..m.indptr[r + 1] {
                d[r * n + m.indices[k]] = m.data[k];
            }
        }
        d
    };
    let factor = SparseLocalFactor::<T, T>::new(&to_dense(&a), &to_dense(&old), n).unwrap();
    let ev = factor.evidence();
    let p = &case["evidence"];
    assert_eq!(
        ev.factorizations as u64,
        p["factorizations"].as_u64().unwrap()
    );
    assert_eq!(
        ev.conditioning_factorizations as u64,
        p["conditioning_factorizations"].as_u64().unwrap()
    );
    assert_eq!(ev.action_nnz as u64, p["action_nnz"].as_u64().unwrap());
    assert_eq!(
        ev.matrix_cast_max_relative_error,
        p["matrix_cast_max_relative_error"].as_f64().unwrap()
    );
    assert_eq!(factor.row_order(), factor.column_order());
    println!(
        "sparse {}: factor nnz rust {} python {}; relative residual rust {:.3e} python {:.3e}; 1-norm condition rust {:.6} python(onenormest) {:.6} exact {:.6}",
        T::NAME,
        ev.factor_nnz,
        p["factor_nnz"],
        ev.factor_relative_residual,
        p["factor_relative_residual"].as_f64().unwrap(),
        ev.condition_one_norm_estimate,
        p["condition_one_norm_estimate"].as_f64().unwrap(),
        case["exact_condition_one_norm"].as_f64().unwrap()
    );
    assert!(ev.factor_relative_residual <= 256. * T::EPSILON.to_f64());
    assert!(
        ev.condition_one_norm_estimate
            <= case["exact_condition_one_norm"].as_f64().unwrap() * (1. + 1e-12)
    );
    assert!(
        ev.condition_one_norm_estimate >= 0.5 * case["exact_condition_one_norm"].as_f64().unwrap()
    );
    if let Some(c2) = ev.condition_two_norm_estimate {
        // Dense eigensolver vs ARPACK (tol 1e-10).
        check_scalar(
            "FP32 spectral condition",
            c2,
            p["condition_two_norm_estimate"].as_f64().unwrap(),
            1e-9,
        );
    }
    let rhs = dense(&case["rhs"]);
    let lanes = rhs.cols();
    let mut attachment = factor.attach(lanes).unwrap();
    let rhs_t: Vec<T> = rhs.data().iter().map(|&x| T::from_f64(x)).collect();
    let mut x = vec![T::ZERO; n * lanes];
    attachment_solve(&mut attachment, &rhs_t, &mut x);
    let solution: Vec<f64> = x.iter().map(|v| v.to_f64()).collect();
    check(
        &format!("sparse {} solve vs SuperLU FP64", T::NAME),
        &solution,
        dense(&case["solution_fp64"]).data(),
        tol,
    );
}

fn attachment_solve<T: Real>(
    attachment: &mut metaclaw_harp::local_coupling::sparse_factor::SparseAttachment<'_, T, T>,
    rhs: &[T],
    out: &mut [T],
) {
    // Exercise the execution-owned solve through a one-step kernel identity:
    // the public kernel path is checked in closed_pec_hybrid_matches_python.
    attachment.solve(rhs, out).unwrap();
}

#[test]
fn sparse_local_factor_matches_python() {
    let fx = load("sparse.json");
    let cases = fx["cases"].as_array().unwrap();
    // FP64: condition ~36, residual-justified 1e-12; FP32: 4e-6 screen budget.
    sparse_case::<f64>(&cases[0], 1e-12);
    sparse_case::<f32>(&cases[1], 4e-6);
    for s in fx["scaled"].as_array().unwrap() {
        let scale = s["scale"].as_f64().unwrap();
        let f =
            SparseLocalFactor::<f32, f32>::new(&[scale, 0., 0., 32. * scale], &[1., 0., 0., 1.], 2)
                .unwrap();
        assert_eq!(
            f.evidence().condition_one_norm_estimate,
            s["condition_one_norm_estimate"].as_f64().unwrap()
        );
        assert_eq!(
            f.evidence().condition_two_norm_estimate,
            s["condition_two_norm_estimate"].as_f64()
        );
        assert_eq!(
            f.evidence()
                .estimated_spectral_condition_times_factor_epsilon,
            s["estimated_spectral"].as_f64()
        );
        assert!(refused(&s["reject_64"]));
        assert!(
            SparseLocalFactor::<f32, f32>::new(&[scale, 0., 0., 64. * scale], &[1., 0., 0., 1.], 2)
                .is_err()
        );
    }
    let r = &fx["refusals"];
    for (key, a, old) in [
        ("nonpositive", [1., 0., 0., -1.], [1., 0., 0., 1.]),
        ("nonsymmetric", [1., 2., 0., 1.], [1., 0., 0., 1.]),
        ("nonfinite", [1., 0., 0., 1.], [f64::NAN; 4]),
    ] {
        assert!(refused(&r[key]));
        assert!(
            SparseLocalFactor::<f64, f64>::new(&a, &old, 2).is_err(),
            "{key}"
        );
    }
    for target in ["matrix", "action"] {
        for coefficient in [1e-50, 1e-40] {
            assert!(refused(&r[format!("fp32_{target}_{coefficient:e}")]));
            let mut a = [1., 0., 0., 1.];
            let mut old = [1., 0., 0., 1.];
            let selected = if target == "matrix" { &mut a } else { &mut old };
            selected[1] = coefficient;
            selected[2] = coefficient;
            assert!(
                SparseLocalFactor::<f32, f32>::new(&a, &old, 2).is_err(),
                "{target} {coefficient}"
            );
        }
    }
    assert!(refused(&r["fp32_subnormal_pivot"]));
    let tiny = floats(&fx["tiny_pivot_matrix"]);
    assert!(SparseLocalFactor::<f32, f32>::new(&tiny, &[1., 0., 0., 1.], 2).is_err());
    let f = SparseLocalFactor::<f64, f64>::new(&[1., 0., 0., 1.], &[1., 0., 0., 1.], 2).unwrap();
    assert!(f.attach(0).is_err() && f.attach(33).is_err() && f.attach(32).is_ok());
}

fn run_case<T: Real, F: Real>(mesh: &Mesh, dt: f64, run: &Value, tol: f64) {
    let label = format!("{}/{}", T::NAME, F::NAME);
    let cast = |v: &Value| -> Vec<T> { dense(v).data().iter().map(|&x| T::from_f64(x)).collect() };
    let widen = |v: &[T]| -> Vec<f64> { v.iter().map(|x| x.to_f64()).collect() };
    let indices: Vec<usize> = (0..8).collect();
    let options = HybridOptions {
        local_algebra: LocalAlgebra::Dense,
        ..HybridOptions::default()
    };
    let mut stepper = HybridStepper::<T, F>::new(&mesh.op(), dt, &indices, options).unwrap();
    let native = &run["native"];
    let typed = |v: &Value| -> Csr<T> { csr(v).cast::<T>() };
    let (explicit, explicit_t, local, local_t) = (
        typed(&native["explicit"]),
        typed(&native["explicit_t"]),
        typed(&native["local"]),
        typed(&native["local_t"]),
    );
    for (name, a, b) in [
        ("explicit curl", stepper.explicit_curl(), &explicit),
        ("local curl", stepper.local_curl(), &local),
    ] {
        assert_eq!(a.indptr, b.indptr, "{label} {name} indptr");
        assert_eq!(a.indices, b.indices, "{label} {name} stored order");
        bitwise(
            &format!("{label} {name} values"),
            &widen(&a.data),
            &widen(&b.data),
        );
    }
    bitwise(
        &format!("{label} ca"),
        &widen(stepper.ca()),
        &floats(&native["ca"]),
    );
    bitwise(
        &format!("{label} cb"),
        &widen(stepper.cb()),
        &floats(&native["cb"]),
    );
    bitwise(
        &format!("{label} old_action"),
        &widen(stepper.old_action()),
        dense(&run["old_action"]).data(),
    );
    bitwise(
        &format!("{label} factor matrix"),
        &stepper
            .factor_matrix()
            .iter()
            .map(|x| x.to_f64())
            .collect::<Vec<_>>(),
        dense(&run["factor_matrix"]).data(),
    );
    assert_eq!(
        stepper.admitted_dt_s().to_bits(),
        run["admitted_dt_s"].as_f64().unwrap().to_bits()
    );
    let python_factor: Vec<F> = dense(&run["factor"])
        .data()
        .iter()
        .map(|&x| F::from_f64(x))
        .collect();
    let rust_factor = stepper.factor().unwrap();
    let factor_tol = if F::BYTES == 4 { 1e-6 } else { 1e-15 };
    check(
        &format!("{label} dense Cholesky factor vs LAPACK"),
        &rust_factor
            .view::<F>()
            .unwrap()
            .iter()
            .map(|x| x.to_f64())
            .collect::<Vec<_>>(),
        &python_factor.iter().map(|x| x.to_f64()).collect::<Vec<_>>(),
        factor_tol,
    );
    let prep = &run["preparation"];
    assert_eq!(
        stepper.preparation().factor_bytes as u64,
        prep["factor_bytes"].as_u64().unwrap()
    );
    assert_eq!(
        stepper.preparation().local_workspace_bytes as u64,
        prep["local_workspace_bytes"].as_u64().unwrap()
    );
    assert_eq!(
        stepper.preparation().local_dense_preparation_bound_bytes as u64,
        prep["local_dense_preparation_bound_bytes"]
            .as_u64()
            .unwrap()
    );
    assert_eq!(
        stepper.preparation().interface_magnetic_dimension as u64,
        prep["interface_magnetic_dimension"].as_u64().unwrap()
    );
    let initial = YeeState {
        e: cast(&run["initial_e"]),
        h: cast(&run["initial_h"]),
        lanes: 3,
        step: 0,
        failed: false,
    };
    let patterns = cast(&run["patterns"]);
    let pulse = cast(&run["pulse"]);
    let local_pulse = cast(&run["local_pulse"]);
    // 1. Bitwise kernel: Python's own factor and operators.
    let mut state = initial.clone();
    let ops = KernelOperators {
        explicit: &explicit,
        explicit_t: &explicit_t,
        local: &local,
        local_t: &local_t,
        indices: &indices,
        basis: None,
        ca: stepper.ca(),
        cb: stepper.cb(),
        dt_s: dt,
    };
    let action = cast(&run["old_action"]);
    advance_kernel::<T, F>(
        &ops,
        LocalSolve::Dense {
            action: &action,
            factor: &python_factor,
        },
        &mut state,
        &patterns,
        Pulse {
            values: &pulse,
            stride: 3,
        },
        Pulse {
            values: &local_pulse,
            stride: 3,
        },
    )
    .unwrap();
    bitwise(
        &format!("{label} kernel E (19 steps, 3 lanes, Python factor)"),
        &widen(&state.e),
        dense(&run["dense_e"]).data(),
    );
    bitwise(
        &format!("{label} kernel H (19 steps, 3 lanes, Python factor)"),
        &widen(&state.h),
        dense(&run["dense_h"]).data(),
    );
    // 2. Complete Rust preparation including its own Cholesky factor.
    let mut own = initial.clone();
    stepper
        .advance(
            &mut own,
            &patterns,
            Pulse {
                values: &pulse,
                stride: 3,
            },
            Some(Pulse {
                values: &local_pulse,
                stride: 3,
            }),
        )
        .unwrap();
    assert_eq!((own.step, stepper.solve_count()), (19, 19));
    check(
        &format!("{label} dense hybrid E"),
        &widen(&own.e),
        dense(&run["dense_e"]).data(),
        tol,
    );
    check(
        &format!("{label} dense hybrid H"),
        &widen(&own.h),
        dense(&run["dense_h"]).data(),
        tol,
    );
    let energy = stepper.energy(&own);
    check(
        &format!("{label} modified-storage energy"),
        &energy,
        &floats(&run["energy"]),
        tol,
    );
    // 3. Complete sparse factor path.
    let options = HybridOptions {
        local_algebra: LocalAlgebra::Sparse,
        ..HybridOptions::default()
    };
    let mut fast = HybridStepper::<T, F>::new(&mesh.op(), dt, &indices, options).unwrap();
    assert_eq!(
        fast.factorization_count() as u64,
        run["sparse_factorization_count"].as_u64().unwrap()
    );
    let mut sparse_state = initial.clone();
    fast.advance(
        &mut sparse_state,
        &patterns,
        Pulse {
            values: &pulse,
            stride: 3,
        },
        Some(Pulse {
            values: &local_pulse,
            stride: 3,
        }),
    )
    .unwrap();
    check(
        &format!("{label} sparse hybrid E"),
        &widen(&sparse_state.e),
        dense(&run["sparse_e"]).data(),
        tol,
    );
    check(
        &format!("{label} sparse hybrid H"),
        &widen(&sparse_state.h),
        dense(&run["sparse_h"]).data(),
        tol,
    );
    println!(
        "{label} sparse factor nnz rust {} python {}",
        fast.sparse_factor().unwrap().evidence().factor_nnz,
        run["sparse_factor_nnz"]
    );
}

#[test]
fn closed_pec_hybrid_matches_python() {
    let fx = load("closed_pec.json");
    let mesh = Mesh::parse(&fx["mesh"]);
    let dt = fx["dt"].as_f64().unwrap();
    let runs = fx["runs"].as_array().unwrap();
    // FP64 fields: factor roundoff ~1e-16 propagated 19 steps -> 1e-12.
    // FP32 fields or factor: 2e-5 (Python's own dense/sparse gate is 4e-6 rtol
    // with an absolute floor; the array-relative metric here is stricter).
    run_case::<f64, f64>(&mesh, dt, &runs[0], 1e-12);
    run_case::<f32, f64>(&mesh, dt, &runs[1], 2e-5);
    run_case::<f32, f32>(&mesh, dt, &runs[2], 2e-5);
    run_case::<f64, f32>(&mesh, dt, &runs[3], 2e-5);

    // Exact factor cache with fresh fields.
    let c = &fx["cache"];
    let base = Mesh::parse(&c["mesh"]);
    let cdt = c["dt"].as_f64().unwrap();
    let indices: Vec<usize> = (0..8).collect();
    let mut cache = BoundedSchurCache::default();
    let with_cache = |cache: &mut BoundedSchurCache, mesh: &Mesh| {
        HybridStepper::<f64, f64>::new(
            &mesh.op(),
            cdt,
            &indices,
            HybridOptions {
                factor_cache: Some(cache),
                ..HybridOptions::default()
            },
        )
        .unwrap()
    };
    let _first = with_cache(&mut cache, &base);
    let mut changed = Mesh::parse(&c["mesh"]);
    let last = changed.loss.len() - 1;
    changed.loss[last] = 1e9;
    let mut reused = with_cache(&mut cache, &changed);
    let mut fresh =
        HybridStepper::<f64, f64>::new(&changed.op(), cdt, &indices, HybridOptions::default())
            .unwrap();
    assert_eq!(reused.factorization_count(), 0);
    let force = dense(&c["force"]);
    let (mut sa, mut sb) = (reused.zero_state(2).unwrap(), fresh.zero_state(2).unwrap());
    for _ in 0..20 {
        reused.step(&mut sa, Some(force.data())).unwrap();
        fresh.step(&mut sb, Some(force.data())).unwrap();
    }
    bitwise("cached vs uncached E", &sa.e, &sb.e);
    bitwise("cached vs uncached H", &sa.h, &sb.h);
    check(
        "cached hybrid E vs Python",
        &sa.e,
        dense(&c["reused_e"]).data(),
        1e-12,
    );
    check(
        "cached hybrid H vs Python",
        &sa.h,
        dense(&c["reused_h"]).data(),
        1e-12,
    );
    changed.loss[0] = 1e9;
    let third = with_cache(&mut cache, &changed);
    assert_eq!(
        third.factorization_count() as u64,
        c["third_factorization_count"].as_u64().unwrap()
    );
    assert_eq!(
        (cache.reuses as u64, cache.rebuilds as u64),
        (
            c["reuses"].as_u64().unwrap(),
            c["rebuilds"].as_u64().unwrap()
        )
    );

    // Larger-step plan, duration constructor, support selection.
    let p = &fx["plan"];
    let pm = Mesh::parse(&p["mesh"]);
    let ball = usizes(&p["ball"]);
    let horizon = p["horizon"].as_f64().unwrap();
    for (key, idx) in [
        ("plan", ball.clone()),
        ("partial", ball[..ball.len() / 2].to_vec()),
    ] {
        let plan =
            plan_hybrid_step::<f64, f64>(&pm.op(), &idx, horizon, PlanOptions::default()).unwrap();
        let e = &p[key];
        for (name, value) in [
            ("dt_s", plan.dt_s),
            ("full_explicit_dt_bound_s", plan.full_explicit_dt_bound_s),
            (
                "explicit_complement_dt_bound_s",
                plan.explicit_complement_dt_bound_s,
            ),
            (
                "explicit_complement_norm_bound",
                plan.explicit_complement_norm_bound,
            ),
            ("dt_to_full_explicit_bound", plan.dt_to_full_explicit_bound),
            ("storage_bound_fraction", plan.storage_bound_fraction),
            ("simulated_duration_s", plan.simulated_duration_s),
        ] {
            assert_eq!(
                value.to_bits(),
                e[name].as_f64().unwrap().to_bits(),
                "{key} {name}"
            );
        }
        assert_eq!(plan.steps as u64, e["steps"].as_u64().unwrap());
        assert_eq!(
            plan.larger_step_admitted,
            e["larger_step_admitted"].as_bool().unwrap()
        );
        assert_eq!(
            plan.refusal_reason.is_some(),
            !e["refusal_reason"].is_null()
        );
        println!("plan {key}: all bounds, dt and step count bitwise equal");
    }
    let (mut duration, steps) = HybridStepper::<f64, f64>::for_duration(
        &pm.op(),
        horizon,
        &ball,
        PlanOptions::default(),
        false,
        &[],
        HybridOptions::default(),
    )
    .unwrap();
    assert_eq!(steps as u64, p["steps"].as_u64().unwrap());
    assert_eq!(
        duration.dt_s().to_bits(),
        p["duration_dt"].as_f64().unwrap().to_bits()
    );
    let mut ds = YeeState {
        e: floats(&p["duration_initial_e"]),
        h: floats(&p["duration_initial_h"]),
        lanes: 1,
        step: 0,
        failed: false,
    };
    check(
        "duration initial energy",
        &duration.energy(&ds),
        &floats(&p["duration_energy0"]),
        1e-14,
    );
    let zeros = vec![0.; ds.e.len()];
    let pulse = vec![0.; steps];
    duration
        .advance(&mut ds, &zeros, Pulse::shared(&pulse), None)
        .unwrap();
    check(
        "duration final E (larger step)",
        &ds.e,
        &floats(&p["duration_final_e"]),
        1e-12,
    );
    check(
        "duration final energy",
        &duration.energy(&ds),
        &floats(&p["duration_energy"]),
        1e-12,
    );
    let allowed = usizes(&p["allowed"]);
    let protected = usizes(&p["protected"]);
    let plan_dt = p["plan"]["dt_s"].as_f64().unwrap();
    let (selected, support) =
        select_implicit_support(&pm.op(), &allowed, plan_dt, 0.8, &protected).unwrap();
    assert_eq!(selected, usizes(&p["selected"]));
    let s = &p["support"];
    assert_eq!(
        support.explicit_complement_norm_bound.to_bits(),
        s["explicit_complement_norm_bound"]
            .as_f64()
            .unwrap()
            .to_bits()
    );
    assert_eq!(
        support.bound_evaluations as u64,
        s["bound_evaluations"].as_u64().unwrap()
    );
    assert_eq!(
        support.allowed_count as u64,
        s["allowed_count"].as_u64().unwrap()
    );
    assert_eq!(
        support.protected_count as u64,
        s["protected_count"].as_u64().unwrap()
    );
    let optimized = HybridStepper::<f64, f64>::for_duration(
        &pm.op(),
        horizon,
        &allowed,
        PlanOptions::default(),
        true,
        &protected,
        HybridOptions::default(),
    );
    let o = &p["optimized"];
    assert_eq!(optimized.is_err(), o["refused"].as_bool().unwrap());
    if let Ok((stepper, _)) = optimized {
        assert_eq!(stepper.indices(), usizes(&o["indices"]).as_slice());
    }
    println!("support selection: selected set, bound and evaluation count identical");
    let r = &p["refusals"];
    let mut periodic = Mesh::parse(&p["mesh"]);
    periodic.boundary = "periodic".into();
    let mut negative = Mesh::parse(&p["mesh"]);
    negative.loss.fill(-1.);
    let all: Vec<usize> = (0..pm.curl.cols).collect();
    let refusals: [(&str, bool); 8] = [
        (
            "periodic",
            plan_hybrid_step::<f64, f64>(&periodic.op(), &ball, 1e-9, PlanOptions::default())
                .is_err(),
        ),
        (
            "duplicate",
            plan_hybrid_step::<f64, f64>(&pm.op(), &[0, 0], 1e-9, PlanOptions::default()).is_err(),
        ),
        (
            "complete",
            plan_hybrid_step::<f64, f64>(&pm.op(), &all, 1e-9, PlanOptions::default()).is_err(),
        ),
        (
            "safety",
            plan_hybrid_step::<f64, f64>(
                &pm.op(),
                &ball,
                1e-9,
                PlanOptions {
                    storage_safety: 1.,
                    ..PlanOptions::default()
                },
            )
            .is_err(),
        ),
        (
            "memory",
            matches!(
                plan_hybrid_step::<f64, f64>(
                    &pm.op(),
                    &ball,
                    1e-9,
                    PlanOptions {
                        max_local_states: 2,
                        ..PlanOptions::default()
                    }
                ),
                Err(LocalError::Memory(_))
            ),
        ),
        (
            "loss",
            plan_hybrid_step::<f64, f64>(&negative.op(), &ball, 1e-9, PlanOptions::default())
                .is_err(),
        ),
        (
            "dt",
            HybridStepper::<f64, f64>::new(
                &pm.op(),
                10. * pm.cfl,
                &ball[..2],
                HybridOptions::default(),
            )
            .is_err(),
        ),
        (
            "no_eligible",
            select_implicit_support(&pm.op(), &ball, plan_dt, 0.8, &ball).is_err(),
        ),
    ];
    for (key, rust) in refusals {
        assert!(refused(&r[key]) && rust, "{key}");
    }
    // Geometry descriptor and interface adjoint.
    let g = &fx["geometry"];
    let gm = Mesh::parse(&g["mesh"]);
    let expected = descriptor(&g["descriptor"]);
    let gd = geometry_local_descriptor(
        &gm.curl,
        &gm.loss,
        &usizes(&g["indices"]),
        Some(expected.b()),
    )
    .unwrap();
    for (name, a, b) in [
        ("J", gd.j(), expected.j()),
        ("R", gd.r(), expected.r()),
        ("M", gd.m(), expected.m()),
    ] {
        bitwise(&format!("geometry descriptor {name}"), a.data(), b.data());
    }
    let adj = &fx["adjoint"];
    let result = weighted_interface_adjoint(
        &dense(&adj["transfer"]),
        &floats(&adj["coarse"]),
        &floats(&adj["fine"]),
    )
    .unwrap();
    bitwise(
        "weighted interface adjoint",
        result.data(),
        dense(&adj["result"]).data(),
    );
}

#[test]
fn reduced_hybrid_embedding_matches_python() {
    let fx = load("reduced_hybrid.json");
    let mesh = Mesh::parse(&fx["mesh"]);
    let dt = fx["dt"].as_f64().unwrap();
    let indices = usizes(&fx["indices"]);
    let patterns = dense(&fx["patterns"]);
    let (reduced, report) = prepare_reduced_hybrid::<f64>(
        &mesh.op(),
        dt,
        &indices,
        Some(patterns.data()),
        2,
        None,
        96,
        192,
    )
    .unwrap();
    let reduced = reduced.expect("qualified");
    let p = &fx["report"];
    assert_eq!(report.qualified, p["qualified"].as_bool().unwrap());
    assert_eq!(
        report.reduced_local_dimension as u64,
        p["reduced_local_dimension"].as_u64().unwrap()
    );
    assert_eq!(
        report.full_local_dimension as u64,
        p["full_local_dimension"].as_u64().unwrap()
    );
    bitwise(
        "reference resistance",
        &report.reference_resistance,
        &floats(&p["reference_resistance"]),
    );
    check_scalar(
        "max incident condition",
        report.max_incident_condition,
        p["max_incident_condition"].as_f64().unwrap(),
        1e-10,
    );
    for (label, a, b) in [
        (
            "complex S",
            report.max_complex_s_absolute_error,
            p["max_complex_S_absolute_error"].as_f64().unwrap(),
        ),
        (
            "EH state",
            report.max_eh_state_relative_error,
            p["max_EH_state_relative_error"].as_f64().unwrap(),
        ),
        (
            "output",
            report.max_output_relative_error,
            p["max_output_relative_error"].as_f64().unwrap(),
        ),
    ] {
        println!("reduced qualification {label}: rust {a:.3e} python {b:.3e}");
        assert!((a - b).abs() <= 1e-12 && a <= 1e-10);
    }
    let abs: Vec<f64> = reduced.basis().iter().map(|x| x.abs()).collect();
    check(
        "calibration basis |V|",
        &abs,
        &floats(&fx["basis_abs"]),
        1e-12,
    );
    check(
        "reduced old action",
        reduced.old_action(),
        dense(&fx["reduced_old_action"]).data(),
        1e-12,
    );
    check(
        "reduced Cholesky factor",
        reduced.factor(),
        dense(&fx["reduced_factor"]).data(),
        1e-12,
    );
    // Full-rank identity embedding reproduces the unreduced operator.
    let mut full =
        HybridStepper::<f64, f64>::new(&mesh.op(), dt, &indices, HybridOptions::default()).unwrap();
    let n = indices.len();
    let eye: Vec<f64> = (0..n * n).map(|t| f64::from(t / n == t % n)).collect();
    let mut identity =
        ReducedHybridStepper::<f64>::new(&mesh.op(), dt, &indices, &eye, n, 2048, 64 << 20)
            .unwrap();
    let (mut a, mut b) = (full.zero_state(2).unwrap(), identity.zero_state(2).unwrap());
    for d in fx["drives"].as_array().unwrap() {
        let drive = dense(d);
        full.step(&mut a, Some(drive.data())).unwrap();
        identity.step(&mut b, Some(drive.data())).unwrap();
    }
    check(
        "full hybrid E (15 random drives)",
        &a.e,
        dense(&fx["full_e"]).data(),
        1e-12,
    );
    check(
        "identity-basis reduced E vs Python",
        &b.e,
        dense(&fx["identity_e"]).data(),
        1e-12,
    );
    let gap =
        a.e.iter()
            .zip(&b.e)
            .chain(a.h.iter().zip(&b.h))
            .fold(0f64, |m, (x, y)| m.max((x - y).abs()));
    println!("identity basis vs unreduced: max |dE|,|dH| {gap:.3e} (Python gate 1e-22)");
    assert!(gap < 1e-22);
    // Modified-storage energy conservation under feedback.
    let c = &fx["conserved"];
    let plain = Mesh::parse(&c["mesh"]);
    let ones = vec![1. / (n as f64).sqrt(); n];
    let mut stepper = ReducedHybridStepper::<f64>::new(
        &plain.op(),
        0.6 * plain.cfl,
        &indices,
        &ones,
        1,
        2048,
        64 << 20,
    )
    .unwrap();
    let mut s = YeeState {
        e: floats(&c["initial_e"]),
        h: floats(&c["initial_h"]),
        lanes: 1,
        step: 0,
        failed: false,
    };
    check(
        "conserved initial energy",
        &stepper.energy(&s),
        &floats(&c["energy0"]),
        1e-14,
    );
    for _ in 0..100 {
        stepper.step(&mut s, None).unwrap();
    }
    check("conserved final E", &s.e, &floats(&c["final_e"]), 1e-12);
    check(
        "conserved final energy",
        &stepper.energy(&s),
        &floats(&c["energy"]),
        1e-12,
    );
    let e0 = floats(&c["energy0"])[0];
    assert!((stepper.energy(&s)[0] - e0).abs() / e0 < 1e-12);
    // Qualified runtime source span and horizon are enforced.
    let mut qualified = reduced;
    let mut state = qualified.zero_state(1).unwrap();
    let mut outside = vec![0.; state.e.len()];
    outside[0] = 1.;
    assert!(qualified.step(&mut state, Some(&outside)).is_err());
    state.step = 192;
    assert!(qualified.step(&mut state, None).is_err());
    // Long-memory numerical core.
    let lm = &fx["long_memory"];
    let memory = long_memory_diagnostic(&mesh.op(), dt, &indices, patterns.data(), 2).unwrap();
    assert_eq!(memory.passed, lm["status"] == "passed");
    check(
        "long-memory full E after 1024 steps",
        &memory.full_final_e,
        &floats(&lm["full_e"]),
        1e-11,
    );
    let field = memory.field_relative_error;
    println!(
        "long memory field error rust {field:.3e} python {:.3e}",
        lm["field_relative_error"].as_f64().unwrap()
    );
    assert!((field - lm["field_relative_error"].as_f64().unwrap()).abs() <= 1e-12);
    check_scalar(
        "long-memory retained energy fraction",
        memory.final_to_source_off_energy_fraction,
        lm["final_to_source_off_energy_fraction"].as_f64().unwrap(),
        1e-10,
    );
    assert!(memory.max_source_off_energy_growth_relative <= 1e-10);
}

#[test]
fn manufactured_1d_interface_matches_python() {
    let fx = load("interface_1d.json");
    let correct = refinement_study(&[32, 64, 128], 0.25, 0.25, 1.).unwrap();
    let wrong = refinement_study(&[32, 64, 128], 0.25, 0.25, -1.).unwrap();
    let c = &fx["correct"];
    assert_eq!(
        correct
            .runs
            .iter()
            .map(|r| r.steps as u64)
            .collect::<Vec<_>>(),
        c["steps"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap())
            .collect::<Vec<_>>()
    );
    bitwise(
        "1D dt",
        &correct.runs.iter().map(|r| r.dt).collect::<Vec<_>>(),
        &floats(&c["dt"]),
    );
    check(
        "1D electric (32 cells)",
        &correct.runs[0].electric,
        &floats(&c["electric_32"]),
        1e-12,
    );
    check(
        "1D magnetic (32 cells)",
        &correct.runs[0].magnetic,
        &floats(&c["magnetic_32"]),
        1e-12,
    );
    check(
        "1D relative L2 errors",
        &correct.errors,
        &floats(&c["errors"]),
        1e-9,
    );
    check(
        "1D observed orders",
        &correct.orders,
        &floats(&c["orders"]),
        1e-8,
    );
    check(
        "1D wrong-sign errors",
        &wrong.errors,
        &floats(&fx["wrong"]["errors"]),
        1e-9,
    );
    assert!(correct.orders.iter().all(|o| *o > 1.8));
}

#[test]
fn antenna_policy_and_fixture_match_python() {
    let fx = load("antenna_policy.json");
    assert_eq!(response_fixture_case(600, true), fx["case_600"]);
    assert_eq!(response_fixture_case(17, false), fx["case_17_no_observer"]);
    println!("response fixture: JSON values identical (600 steps with observer; 17 without)");
    let reference = cdense(&fx["reference"]);
    let candidate = cdense(&fx["candidate"]);
    let components: Vec<&str> = fx["components"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_str().unwrap())
        .collect();
    let value = probe_error(&reference.data, &candidate.data, (2, 6, 3), &components).unwrap();
    check_scalar(
        "probe error",
        value,
        fx["probe_error"].as_f64().unwrap(),
        1e-14,
    );
    let e_only = ["Ex", "Ey", "Ez", "Ex", "Ey", "Ez"];
    let value = probe_error(&reference.data, &candidate.data, (2, 6, 3), &e_only).unwrap();
    check_scalar(
        "probe error (E only)",
        value,
        fx["probe_error_e_only"].as_f64().unwrap(),
        1e-14,
    );
}

#[test]
fn geometry_edit_factor_reuse_matches_python() {
    use metaclaw_harp::local_coupling::geometry_reuse::{
        CouponBase, GeometryFactorReuse, RegionMesh, compile_coupon, frozen_geometry_sequence,
        region_energy_diagnostic,
    };
    let fx = load("geometry_reuse.json");
    let curl = csr(&fx["curl"]);
    let coordinates = floats(&fx["electric_coordinates_m"]);
    let components: Vec<u8> = usizes(&fx["electric_components"])
        .into_iter()
        .map(|c| c as u8)
        .collect();
    let electric = floats(&fx["electric_mass"]);
    let magnetic = floats(&fx["magnetic_mass"]);
    let base = CouponBase {
        electric_coordinates_m: &coordinates,
        electric_components: &components,
    };
    let sequence = frozen_geometry_sequence();
    let candidates = fx["candidates"].as_array().unwrap();
    assert_eq!(sequence.len(), candidates.len());
    let mut reuse = GeometryFactorReuse::default();
    let (mut worst_energy, mut worst_norm) = (0f64, 0f64);
    for (candidate, expected) in sequence.iter().zip(candidates) {
        assert_eq!(candidate.record(), expected["record"]);
        let coupon = compile_coupon(&base, candidate).unwrap();
        let nonzero: Vec<usize> = (0..coupon.loss_rate.len())
            .filter(|&i| coupon.loss_rate[i] != 0.)
            .collect();
        assert_eq!(nonzero, usizes(&expected["loss_index"]));
        let values: Vec<f64> = nonzero.iter().map(|&i| coupon.loss_rate[i]).collect();
        bitwise(
            &format!("{} conductor loss", candidate.identity),
            &values,
            &floats(&expected["loss_value"]),
        );
        let sources: Vec<usize> = (0..coupon.sources.len())
            .filter(|&i| coupon.sources[i] != 0.)
            .collect();
        assert_eq!(sources, usizes(&expected["sources"]));
        let dt = expected["dt"].as_f64().unwrap();
        let mesh = RegionMesh {
            curl: &curl,
            loss_rate: &coupon.loss_rate,
            electric_mass: &electric,
            magnetic_mass: &magnetic,
        };
        for (item, indices) in expected["items"]
            .as_array()
            .unwrap()
            .iter()
            .zip([&coupon.input, &coupon.output])
        {
            assert_eq!(indices, &usizes(&item["indices"]));
            let region = item["region"].as_str().unwrap();
            let (key, record) = reuse.prepare(region, &mesh, indices, dt).unwrap();
            assert_eq!(
                record.action,
                item["action"].as_str().unwrap(),
                "{} {region}",
                candidate.identity
            );
            let names = |v: &Value| {
                v.as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_str().unwrap().to_string())
                    .collect::<Vec<_>>()
            };
            assert_eq!(
                record.changed_since_previous_candidate,
                names(&item["changed_since_previous_candidate"])
            );
            assert_eq!(record.invalidated_by, names(&item["invalidated_by"]));
            assert_eq!(
                record.effective_operator_revision,
                item["effective_operator_revision"].as_str().unwrap()
            );
            assert_eq!(
                record.local_state_dimension as u64,
                item["local_state_dimension"].as_u64().unwrap()
            );
            assert_eq!(
                record.interface_magnetic_dimension as u64,
                item["interface_magnetic_dimension"].as_u64().unwrap()
            );
            let factor = reuse.factors.prepare(&key, {
                let n = record.local_state_dimension;
                geometry_local_descriptor(
                    &curl,
                    &coupon.loss_rate,
                    indices,
                    Some(&Dense::eye(n, 2)),
                )
                .unwrap()
                .with_region(region)
                .unwrap()
            });
            let (energy, norm) = region_energy_diagnostic(factor.unwrap()).unwrap();
            worst_energy =
                worst_energy.max((energy - item["energy_relative_error"].as_f64().unwrap()).abs());
            let expected_norm = item["final_state_norm"].as_f64().unwrap();
            worst_norm = worst_norm.max((norm - expected_norm).abs() / expected_norm);
            assert!(energy <= 1e-10);
        }
    }
    println!(
        "geometry reuse: 13 candidates x 2 regions actions/invalidations identical; energy-error abs diff {worst_energy:.3e}, final-norm rel diff {worst_norm:.3e}"
    );
    assert!(worst_energy <= 1e-12 && worst_norm <= 1e-12);
    // The diagnostic factor requests above re-use exact keys: count them out.
    assert_eq!(
        reuse.factors.rebuild_count as u64,
        fx["rebuild_count"].as_u64().unwrap()
    );
    assert_eq!(
        (reuse.factors.reuse_count - 26) as u64,
        fx["reuse_count"].as_u64().unwrap()
    );
}
