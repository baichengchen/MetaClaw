//! Exact physical topology and transactional export acceptance.
use metaclaw_lens::{
    planar_contract::presets,
    planar_mesh::{binary_stl, indexed_mesh, indexed_mesh_with_cells, mesh_topology, pixel_outlines},
    planar_outputs::{save, verify},
    planar_result::{EvaluationIdentity, evaluate},
};
use serde_json::{Value, json};
use std::{
    fs,
    path::PathBuf,
    time::{SystemTime, UNIX_EPOCH},
};
fn root() -> PathBuf {
    let parent = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tmp");
    fs::create_dir_all(&parent).unwrap();
    let path = parent.join(format!(
        "planar-output-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&path).unwrap();
    path.canonicalize().unwrap()
}
fn cleanup(path: PathBuf) {
    let parent = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tmp")
        .canonicalize()
        .unwrap();
    assert!(path.starts_with(parent));
    fs::remove_dir_all(path).unwrap();
}
fn result() -> Value {
    let mut scene = presets().unwrap()["default"].clone();
    scene["frequencies_Hz"] = json!([scene["reference_frequency_Hz"]]);
    scene["observation"]["points_m"] = json!([[0.001, 0.002, 0.23]]);
    evaluate(
        &scene,
        None,
        EvaluationIdentity {
            run_id: "owned-run",
            new_candidate_id: "owned-candidate",
            created_at: "2026-10-13T00:00:00.000Z",
        },
        &mut || Ok(()),
        &mut |_| {},
    )
    .unwrap()
}
#[test]
fn unequal_columns_form_one_oriented_closed_union_and_reflection_preserves_winding() {
    let mut lens = json!({"grid_shape":[2,2],"size_m":[0.02,0.02],"thickness_m":[0.001,0.004,0.002,0.003],"shape":"rectangle","transform":{"position_m":[0,0,0],"rotation_deg":[0,0,0]},"interaction":"transmissive"});
    let mesh = indexed_mesh(&lens, 1000).unwrap();
    let (colored, cells) = indexed_mesh_with_cells(&lens, 1000).unwrap();
    assert_eq!(mesh.vertices, colored.vertices);
    assert_eq!(mesh.faces, colored.faces);
    assert_eq!(cells.len(), mesh.faces.len());
    let heights = [0.001,0.004,0.002,0.003];
    for (face, &cell) in mesh.faces.iter().zip(&cells) {
        assert!(cell < 4);
        let x = (cell % 2) as f64 * 0.01 - 0.01;
        let y = (cell / 2) as f64 * 0.01 - 0.01;
        for &vertex in face {
            let p = mesh.vertices[vertex as usize];
            assert!(p[0] >= x - 1e-15 && p[0] <= x + 0.01 + 1e-15);
            assert!(p[1] >= y - 1e-15 && p[1] <= y + 0.01 + 1e-15);
            assert!(p[2] >= 0. && p[2] <= heights[cell as usize]);
        }
    }
    let topology = mesh_topology(&mesh.faces);
    assert_eq!(topology["boundary_edge_count"], 0);
    assert_eq!(topology["closed_two_manifold_edges"], true);
    assert_eq!(topology["oriented_boundary_balanced"], true);
    assert!(indexed_mesh(&lens, 1).is_err());
    let volume = |vertices: &[[f64; 3]], faces: &[[u32; 3]]| {
        faces
            .iter()
            .map(|f| {
                let [a, b, c] = f.map(|i| vertices[i as usize]);
                (a[0] * (b[1] * c[2] - b[2] * c[1])
                    + a[1] * (b[2] * c[0] - b[0] * c[2])
                    + a[2] * (b[0] * c[1] - b[1] * c[0]))
                    / 6.
            })
            .sum::<f64>()
    };
    let expected = 0.0001 * (0.001 + 0.004 + 0.002 + 0.003);
    assert!((volume(&mesh.vertices, &mesh.faces) - expected).abs() < 1e-18);
    lens["interaction"] = json!("reflective");
    let reflected = indexed_mesh(&lens, 1000).unwrap();
    assert!((volume(&reflected.vertices, &reflected.faces) - expected).abs() < 1e-18);
    assert!(reflected.vertices.iter().all(|v| v[2] <= 0.));
    let (stl, rounding) = binary_stl(&reflected.vertices, &reflected.faces).unwrap();
    assert_eq!(stl.len(), 84 + 50 * reflected.faces.len());
    assert!(rounding < 1e-8);
    let outlines = pixel_outlines(&[true, false, false, true], 2, 2).unwrap();
    assert_eq!(outlines.len(), 2);
    // Original loops have implicit last-to-first closure, without a duplicate vertex.
    assert!(outlines.iter().all(|p| p.len() == 4
        && (0..p.len()).all(|i| {
            let a = p[i];
            let b = p[(i + 1) % p.len()];
            (a[0] - b[0]).abs() + (a[1] - b[1]).abs() == 1
        })));
}
#[test]
fn export_is_complete_reopen_is_read_only_and_corruption_is_refused() {
    let root = root();
    let output = root.join("outputs");
    let mut result = result();
    save(&output, &mut result).unwrap();
    assert_eq!(verify(&output).unwrap(), result);
    let before = fs::read(output.join("result.yaml")).unwrap();
    assert!(save(&output, &mut result.clone()).is_err());
    assert_eq!(fs::read(output.join("result.yaml")).unwrap(), before);
    let field = output.join("fields.csv");
    let bytes = fs::read(&field).unwrap();
    let mut corrupt = bytes.clone();
    corrupt.extend(b"corrupt,row\n");
    fs::write(&field, corrupt).unwrap();
    assert!(verify(&output).is_err());
    fs::write(field, bytes).unwrap();
    assert_eq!(verify(&output).unwrap(), result);
    cleanup(root);
}
#[test]
fn unsupported_or_malformed_evidence_never_creates_an_output_directory() {
    let root = root();
    let good = result();
    for (index, mut bad) in [good.clone(), good.clone(), good].into_iter().enumerate() {
        match index {
            0 => bad["search"] = json!({"trace":[1]}),
            1 => bad["_distant_focus_arrays"] = json!({}),
            _ => bad["records"][0]["fields"]["tx_lens"]["imag"] = json!([]),
        }
        let path = root.join(index.to_string());
        assert!(save(&path, &mut bad).is_err());
        assert!(!path.exists());
    }
    cleanup(root);
}
