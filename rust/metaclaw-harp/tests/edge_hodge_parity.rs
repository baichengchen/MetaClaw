//! Parity of `metaclaw_harp::edge_hodge` with the retained Python owner
//! `metaclaw_solvers.harp.edge_singular_hodge` on fixtures written by
//! `tools/gen_edge_hodge_fixtures.py`.
//!
//! Tolerance policy: every compared array is required to match BITWISE,
//! because the port evaluates each floating-point operation in the owner's
//! order (NumPy's FreeBSD csqrt on the same C runtime `hypot`, the same
//! left-to-right products/quotients, and the same `nextafter(+inf)`
//! accumulation order of the certificate). Indices and counts are exact.
//! The observed maximum relative difference of each float array is printed
//! (run with `--nocapture`); a nonzero value fails the test.
//! Structural parity only: not convergence or scientific validation.
use metaclaw_harp::{
    Layout,
    edge_hodge::{self, Candidate, EdgeGrid, EdgeHodgeError, FreeSegment},
    physical::PhysicalMesh,
};
use serde_json::Value;
use std::path::PathBuf;

fn fixture(name: &str) -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/edge_hodge")
        .join(format!("{name}.json"));
    serde_json::from_str(&std::fs::read_to_string(&path).expect("fixture")).expect("json")
}

fn f64s(v: &Value) -> Vec<f64> {
    v.as_array()
        .expect("array")
        .iter()
        .map(|x| x.as_f64().expect("f64"))
        .collect()
}

fn usizes(v: &Value) -> Vec<usize> {
    v.as_array()
        .expect("array")
        .iter()
        .map(|x| x.as_u64().expect("u64") as usize)
        .collect()
}

/// Bitwise comparison; returns the maximum relative difference (0 when equal).
fn bitwise(label: &str, actual: &[f64], expected: &[f64]) -> f64 {
    assert_eq!(actual.len(), expected.len(), "{label}: length");
    let mut worst = 0f64;
    let mut mismatches = 0usize;
    for (a, e) in actual.iter().zip(expected) {
        if a.to_bits() != e.to_bits() {
            mismatches += 1;
            let scale = e.abs().max(f64::MIN_POSITIVE);
            worst = worst.max(((a - e) / scale).abs());
        }
    }
    println!(
        "{label}: n={} max_rel_diff={worst:e} bit_mismatches={mismatches}",
        actual.len()
    );
    assert_eq!(mismatches, 0, "{label}: not bitwise (max rel {worst:e})");
    worst
}

fn pec_mask(indices: &Value, ne: usize) -> Vec<u8> {
    let mut pec = vec![0u8; ne];
    for i in usizes(indices) {
        pec[i] = 1;
    }
    pec
}

fn layout_of(v: &Value) -> Layout {
    let raw = usizes(v);
    let layout = Layout::new([raw[0], raw[1], raw[2]]).expect("layout");
    assert_eq!(
        layout.v.iter().map(|&x| x as usize).collect::<Vec<_>>(),
        raw,
        "Python and Rust layouts agree on E/H ordering and offsets"
    );
    layout
}

fn mesh_from(m: &Value) -> PhysicalMesh {
    let layout = layout_of(&m["layout"]);
    let axes: Vec<Vec<f64>> = m["axes"].as_array().unwrap().iter().map(f64s).collect();
    let mass = f64s(&m["mass"]);
    let ne = m["ne"].as_u64().unwrap() as usize;
    let nh = m["nh"].as_u64().unwrap() as usize;
    assert_eq!((layout.count(true), layout.count(false)), (ne, nh));
    PhysicalMesh {
        axes: [axes[0].clone(), axes[1].clone(), axes[2].clone()],
        layout,
        widths: f64s(&m["widths"]),
        sh: f64s(&m["sh"]),
        // The generator asserts the owner's ie is exactly 1/sqrt(mass).
        ie: mass.iter().map(|x| 1. / x.sqrt()).collect(),
        loss: vec![0.; ne],
        copper_loss: vec![0.; ne],
        dielectric_loss: vec![0.; ne],
        pec: pec_mask(&m["pec"], ne),
        h_excluded: vec![0; nh],
        minimum_epsilon: 1.,
        minimum_mu: 1.,
        mass,
    }
}

fn segment_rows(segments: &[FreeSegment]) -> Vec<Vec<i64>> {
    segments
        .iter()
        .map(|s| {
            vec![
                s.s as i64,
                s.cell_s as i64,
                s.node_u as i64,
                s.node_v as i64,
                s.t as i64,
                s.n as i64,
                i64::from(s.sigma),
            ]
        })
        .collect()
}

fn check_candidates(label: &str, actual: &[Candidate], expected: &Value) -> f64 {
    let rows = expected.as_array().unwrap();
    assert_eq!(actual.len(), rows.len(), "{label}: candidate count");
    let index: Vec<usize> = rows
        .iter()
        .map(|r| r[0].as_u64().unwrap() as usize)
        .collect();
    assert_eq!(
        actual.iter().map(|c| c.index).collect::<Vec<_>>(),
        index,
        "{label}: candidate entity order"
    );
    let distance: Vec<f64> = rows.iter().map(|r| r[1].as_f64().unwrap()).collect();
    let gamma: Vec<f64> = rows.iter().map(|r| r[2].as_f64().unwrap()).collect();
    // hypot(.,.) and the closed-form footprints: bitwise.
    let d = bitwise(
        &format!("{label} distance"),
        &actual.iter().map(|c| c.distance).collect::<Vec<_>>(),
        &distance,
    );
    let g = bitwise(
        &format!("{label} gamma"),
        &actual.iter().map(|c| c.gamma).collect::<Vec<_>>(),
        &gamma,
    );
    d.max(g)
}

fn correction_case(name: &str) {
    let data = fixture(name);
    let expected = &data["expected"];
    let mesh = mesh_from(&data["mesh"]);
    let radius = data["radius_m"].as_f64().unwrap();
    let exclude = match &data["exclude_e"] {
        Value::Null => usizes(&data["port_indices"]),
        other => usizes(other),
    };
    let axes = [&mesh.axes[0][..], &mesh.axes[1][..], &mesh.axes[2][..]];
    let grid = EdgeGrid::new(axes, mesh.layout).unwrap();

    // Free segments (exact, in the owner's order) and planarity sample indices
    // (raw, including the NumPy-wrapped s index -1).
    let segments = edge_hodge::free_edges(&grid, &mesh.pec);
    let sparse_pec: Vec<_> = mesh
        .pec
        .iter()
        .enumerate()
        .filter_map(|(i, &value)| (value != 0).then_some(i))
        .collect();
    assert_eq!(
        edge_hodge::free_edges_sparse(&grid, &sparse_pec).unwrap(),
        segments,
        "{name}: sparse free segments"
    );
    let want: Vec<Vec<i64>> = expected["segments"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            r.as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_i64().unwrap())
                .collect()
        })
        .collect();
    assert_eq!(segment_rows(&segments), want, "{name}: free segments");
    for (segment, points) in segments
        .iter()
        .zip(expected["planarity_points"].as_array().unwrap())
    {
        let actual = edge_hodge::planarity_points(&grid, segment);
        match points {
            Value::Null => assert!(actual.is_none(), "{name}: planarity {segment:?}"),
            p => {
                let p: Vec<[i64; 3]> = p
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|q| core::array::from_fn(|a| q[a].as_i64().unwrap()))
                    .collect();
                assert_eq!(actual.unwrap().to_vec(), p, "{name}: planarity {segment:?}");
            }
        }
    }

    // Candidate rows: entity order exact, distance/gamma bitwise.
    let factors = edge_hodge::segment_factors(
        &grid,
        &segments,
        |t, g| Ok(grid.eps_relative(&mesh.mass, t, g).expect("eps index")),
        radius,
        edge_hodge::PLANAR_TOLERANCE,
    )
    .unwrap();
    assert_eq!(
        factors.nonplanar,
        expected["nonplanar_segments_skipped"].as_u64().unwrap() as usize,
        "{name}: nonplanar"
    );
    if let Some(c) = expected.get("candidates") {
        check_candidates(
            &format!("{name} electric"),
            &factors.electric,
            &c["electric"],
        );
        check_candidates(
            &format!("{name} magnetic"),
            &factors.magnetic,
            &c["magnetic"],
        );
    }

    // Nearest factors: indices exact, gammas bitwise (stable lexsort ties).
    let correction =
        edge_hodge::correction(&mesh, radius, &exclude, edge_hodge::PLANAR_TOLERANCE).unwrap();
    assert_eq!(
        correction.electric_index,
        usizes(&expected["electric_index"]),
        "{name}: electric index"
    );
    assert_eq!(
        correction.magnetic_index,
        usizes(&expected["magnetic_index"]),
        "{name}: magnetic index"
    );
    bitwise(
        &format!("{name} electric_gamma"),
        &correction.electric_gamma,
        &f64s(&expected["electric_gamma"]),
    );
    bitwise(
        &format!("{name} magnetic_gamma"),
        &correction.magnetic_gamma,
        &f64s(&expected["magnetic_gamma"]),
    );

    // apply with dt: corrected coefficients bitwise; untouched entries identical.
    let dt = data["dt"].as_f64();
    let applied = edge_hodge::apply(&mesh, radius, &exclude, dt).unwrap();
    let e_idx = &applied.correction.electric_index;
    let h_idx = &applied.correction.magnetic_index;
    let pick = |values: &[f64], idx: &[usize]| idx.iter().map(|&i| values[i]).collect::<Vec<_>>();
    bitwise(
        &format!("{name} corrected_mass"),
        &pick(&applied.mesh.mass, e_idx),
        &f64s(&expected["corrected_mass"]),
    );
    bitwise(
        &format!("{name} corrected_ie"),
        &pick(&applied.mesh.ie, e_idx),
        &f64s(&expected["corrected_ie"]),
    );
    bitwise(
        &format!("{name} corrected_sh"),
        &pick(&applied.mesh.sh, h_idx),
        &f64s(&expected["corrected_sh"]),
    );
    let mut changed_e = vec![false; mesh.mass.len()];
    for &e in e_idx {
        changed_e[e] = true;
    }
    let mut changed_h = vec![false; mesh.sh.len()];
    for &h in h_idx {
        changed_h[h] = true;
    }
    for e in (0..mesh.mass.len()).filter(|&e| !changed_e[e]) {
        assert_eq!(applied.mesh.mass[e].to_bits(), mesh.mass[e].to_bits());
        assert_eq!(applied.mesh.ie[e].to_bits(), mesh.ie[e].to_bits());
    }
    for h in (0..mesh.sh.len()).filter(|&h| !changed_h[h]) {
        assert_eq!(applied.mesh.sh[h].to_bits(), mesh.sh[h].to_bits());
    }
    assert_eq!(applied.mesh.pec, mesh.pec);
    assert_eq!(applied.mesh.widths, mesh.widths);
    assert_eq!(applied.mesh.loss, mesh.loss);
    assert!(
        exclude.iter().all(|e| !changed_e[*e]),
        "{name}: excluded edge corrected"
    );

    // Audit record: exact JSON equality (floats compared by value, all finite).
    assert_eq!(
        applied.correction.audit.to_json(),
        expected["audit"],
        "{name}: audit"
    );
    println!("{name} audit: {}", applied.correction.audit.to_json());

    // Certified bound on the plain and corrected operators: bitwise.
    bitwise(
        &format!("{name} omega_max_plain"),
        &[edge_hodge::omega_max(&mesh).unwrap()],
        &[expected["omega_max_plain"].as_f64().unwrap()],
    );
    bitwise(
        &format!("{name} omega_max_corrected"),
        &[edge_hodge::omega_max(&applied.mesh).unwrap()],
        &[expected["omega_max_corrected"].as_f64().unwrap()],
    );

    // Fail-closed refusal with the owner's message.
    if let Some(refusal) = data.get("refusal") {
        let error = edge_hodge::apply(&mesh, radius, &exclude, refusal["dt"].as_f64()).unwrap_err();
        assert!(matches!(error, EdgeHodgeError::Unstable { .. }));
        assert_eq!(error.to_string(), refusal["message"].as_str().unwrap());
    }
}

#[test]
fn sheet_vacuum_matches_python() {
    correction_case("sheet_vacuum");
}

#[test]
fn antenna_auxiliary_matches_python() {
    correction_case("antenna_auxiliary");
}

#[test]
fn mixed_sheets_matches_python() {
    correction_case("mixed_sheets");
}

#[test]
fn potentials_match_numpy_bitwise() {
    let data = fixture("bound_random");
    let p = &data["potentials"];
    let (n, t) = (f64s(&p["n"]), f64s(&p["t"]));
    let (phi, psi): (Vec<f64>, Vec<f64>) = n
        .iter()
        .zip(&t)
        .map(|(&n, &t)| edge_hodge::potentials(n, t))
        .unzip();
    bitwise("potentials phi", &phi, &f64s(&p["phi"]));
    bitwise("potentials psi", &psi, &f64s(&p["psi"]));
}

#[test]
fn perturbed_curl_bounds_match_python_bitwise() {
    let data = fixture("bound_random");
    for variant in data["variants"].as_array().unwrap() {
        let layout = layout_of(&variant["layout"]);
        let ie = f64s(&variant["ie"]);
        let sh = f64s(&variant["sh"]);
        let widths = f64s(&variant["widths"]);
        let pec = pec_mask(&variant["pec"], ie.len());
        let bound = edge_hodge::curl_norm_bound(&layout, &ie, &sh, &widths, &pec).unwrap();
        let seed = variant["seed"].as_u64().unwrap();
        bitwise(
            &format!("bound seed {seed}"),
            &[bound],
            &[variant["bound"].as_f64().unwrap()],
        );
        // The diagnostic columns reproduce the same certificate.
        let mut columns = vec![f64::NAN; ie.len()];
        let again = edge_hodge::curl_norm_bound_with_columns(
            &layout,
            &ie,
            &sh,
            &widths,
            &pec,
            &mut columns,
        )
        .unwrap();
        assert_eq!(again.to_bits(), bound.to_bits());
        let largest = columns.iter().copied().fold(0f64, f64::max);
        assert_eq!(largest.sqrt().next_up().to_bits(), bound.to_bits());
    }
}

#[test]
fn admission_failures_match_the_owner() {
    let data = fixture("sheet_vacuum");
    let mesh = mesh_from(&data["mesh"]);
    for radius in [0., -1e-3, f64::NAN, f64::INFINITY] {
        let error = edge_hodge::apply(&mesh, radius, &[], None).unwrap_err();
        assert_eq!(error, EdgeHodgeError::InvalidRadius);
        assert_eq!(
            error.to_string(),
            "radius_m must be a positive finite length"
        );
    }
    for dt in [0., -1., f64::NAN, f64::INFINITY] {
        let error = edge_hodge::apply(&mesh, 1.2e-3, &[], Some(dt)).unwrap_err();
        assert_eq!(
            error.to_string(),
            "thin_conductor_edges: dt must be finite and positive"
        );
    }
    assert_eq!(
        edge_hodge::apply(&mesh, 1.2e-3, &[mesh.mass.len()], None).unwrap_err(),
        EdgeHodgeError::InvalidIndex(mesh.mass.len())
    );
    for (name, value) in [
        ("ie", 0.),
        ("ie", -1.),
        ("ie", f64::NAN),
        ("sh", 0.),
        ("sh", -1.),
        ("sh", f64::INFINITY),
        ("widths", 0.),
        ("widths", -1.),
        ("widths", f64::NAN),
    ] {
        let mut changed = mesh.clone();
        match name {
            "ie" => changed.ie[0] = value,
            "sh" => changed.sh[0] = value,
            _ => changed.widths[0] = value,
        }
        let error = edge_hodge::omega_max(&changed).unwrap_err();
        assert_eq!(error, EdgeHodgeError::InvalidMetric(name));
        assert_eq!(
            error.to_string(),
            format!("thin_conductor_edges: {name} requires finite positive float64 metrics")
        );
    }
    let mut constrained = mesh.clone();
    constrained.pec.fill(1);
    assert_eq!(edge_hodge::omega_max(&constrained).unwrap(), 0.);
}
