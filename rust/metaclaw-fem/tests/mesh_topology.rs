use metaclaw_fem::mesh::io::{
    MESH_SCHEMA, npy, read_tet_mesh_npz, read_tri_mesh_npz, write_tet_mesh_npz, write_tri_mesh_npz,
};
use metaclaw_fem::mesh::quality::{
    TetQualityReport, dihedral_angles, radius_edge_ratio, tet_quality, tri_quality,
};
use metaclaw_fem::mesh::topology::{
    build_topology, build_topology2, edge_tets, reorient, reorient2, tet_neighbors,
};
use metaclaw_fem::mesh::{TET_FACES, TetMesh, TriMesh2};
use metaclaw_fem::{FemError, NONE, par};
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
use zip::{CompressionMethod, ZipWriter, write::SimpleFileOptions};

fn two_tets() -> TetMesh {
    TetMesh {
        points: vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ],
        tets: vec![[0, 1, 2, 3], [0, 2, 1, 4]],
        tet_region: vec![0; 2],
        region_names: vec!["body".into()],
        boundary_tris: vec![
            [3, 2, 1],
            [3, 2, 0],
            [3, 1, 0],
            [4, 2, 1],
            [4, 1, 0],
            [4, 2, 0],
        ],
        boundary_label: vec![0; 6],
        boundary_names: vec!["outer".into()],
    }
}

fn square() -> TriMesh2 {
    TriMesh2 {
        points: vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.5, 0.5]],
        tris: vec![[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]],
        tri_region: vec![0; 4],
        region_names: vec!["body".into()],
        boundary_edges: vec![[1, 0], [2, 1], [3, 2], [0, 3]],
        boundary_label: vec![0; 4],
        boundary_names: vec!["outer".into()],
    }
}

fn kuhn_grid(n: u32) -> TetMesh {
    let side = n + 1;
    let mut mesh = TetMesh {
        region_names: vec!["body".into()],
        boundary_names: vec!["outer".into()],
        ..TetMesh::default()
    };
    mesh.points.reserve(side.pow(3) as usize);
    for z in 0..=n {
        for y in 0..=n {
            for x in 0..=n {
                mesh.points
                    .push([x, y, z].map(|v| f64::from(v) / f64::from(n)));
            }
        }
    }
    let vertex = |x, y, z| x + side * (y + side * z);
    let [ex, ey, ez] = [1, side, side * side];
    let permutations = [
        [ex, ey, ez],
        [ex, ez, ey],
        [ey, ex, ez],
        [ey, ez, ex],
        [ez, ex, ey],
        [ez, ey, ex],
    ];
    mesh.tets.reserve(6 * n.pow(3) as usize);
    for z in 0..n {
        for y in 0..n {
            for x in 0..n {
                let low = vertex(x, y, z);
                let high = vertex(x + 1, y + 1, z + 1);
                for [a, b, _] in permutations {
                    mesh.tets.push([low, low + a, low + a + b, high]);
                }
            }
        }
    }
    mesh.tet_region.resize(mesh.tets.len(), 0);
    reorient(&mut mesh).unwrap();

    let on_exterior = |face: [u32; 3]| {
        [1, side, side * side].iter().any(|axis| {
            let plane = (face[0] / axis) % side;
            (plane == 0 || plane == n) && face[1..].iter().all(|v| (v / axis) % side == plane)
        })
    };
    for tet in &mesh.tets {
        for local in TET_FACES {
            let face = local.map(|i| tet[i]);
            if on_exterior(face) {
                mesh.boundary_tris.push(face);
            }
        }
    }
    mesh.boundary_label.resize(mesh.boundary_tris.len(), 0);
    mesh
}

#[test]
fn two_tets_counts() {
    let mut mesh = two_tets();
    let topology = build_topology(&mesh).unwrap();
    assert_eq!(topology.edges.len(), 9);
    assert_eq!(topology.faces.len(), 7);
    let interior: Vec<_> = topology
        .face_tets
        .iter()
        .enumerate()
        .filter(|(_, owners)| owners[1] != NONE)
        .collect();
    assert_eq!(interior.len(), 1);
    let (index, owners) = interior[0];
    assert_eq!(owners, &[0, 1]);
    assert_eq!(topology.faces[index], [0, 1, 2]);

    mesh.boundary_tris.push([2, 0, 1]);
    mesh.boundary_label.push(0);
    let labelled = build_topology(&mesh).unwrap();
    assert_eq!(labelled.boundary_tri_face.last(), Some(&(index as u32)));
    mesh.boundary_tris.push([0, 1, 2]);
    mesh.boundary_label.push(0);
    assert!(matches!(build_topology(&mesh), Err(FemError::Invalid(_))));
}

#[test]
fn kuhn_grid_euler_characteristic() {
    let mesh = kuhn_grid(3);
    let topology = build_topology(&mesh).unwrap();
    let euler = mesh.points.len() as isize - topology.edges.len() as isize
        + topology.faces.len() as isize
        - mesh.tets.len() as isize;
    assert_eq!(euler, 1);
}

#[test]
fn numbering_is_lexicographic() {
    let topology = build_topology(&kuhn_grid(3)).unwrap();
    assert!(topology.edges.iter().all(|[a, b]| a < b));
    assert!(topology.faces.iter().all(|[a, b, c]| a < b && b < c));
    assert!(topology.edges.windows(2).all(|w| w[0] < w[1]));
    assert!(topology.faces.windows(2).all(|w| w[0] < w[1]));
}

#[test]
fn refuses_negative_tet() {
    let mut mesh = two_tets();
    mesh.tets[0].swap(2, 3);
    assert!(matches!(build_topology(&mesh), Err(FemError::Geometry(_))));
}

#[test]
fn refuses_unlabelled_exterior_face() {
    let mut mesh = two_tets();
    mesh.boundary_tris.pop();
    mesh.boundary_label.pop();
    assert!(matches!(
        build_topology(&mesh),
        Err(FemError::Invalid(message)) if message.contains("unlabelled exterior face")
    ));
}

#[test]
fn refuses_nonmanifold_face() {
    let mut mesh = two_tets();
    mesh.points.push([0.0, 0.0, 2.0]);
    mesh.tets.push([0, 1, 2, 5]);
    mesh.tet_region.push(0);
    assert!(matches!(
        build_topology(&mesh),
        Err(FemError::Geometry(message)) if message.contains("non-manifold face")
    ));
}

#[test]
fn refuses_overlapping_tets() {
    let mut mesh = two_tets();
    mesh.tets[1].swap(1, 2);
    for height in [2.0, 3.0] {
        mesh.points[4][2] = height;
        assert!(matches!(
            build_topology(&mesh),
            Err(FemError::Geometry(message)) if message.contains("overlapping tetrahedra")
        ));
    }
}

#[test]
fn refuses_boundary_tri_that_is_not_a_face() {
    let mut mesh = two_tets();
    mesh.boundary_tris.push([0, 3, 4]);
    mesh.boundary_label.push(0);
    assert!(matches!(build_topology(&mesh), Err(FemError::Invalid(_))));
}

#[test]
fn reorient_fixes_negative_and_refuses_flat() {
    let expected = two_tets();
    let mut mesh = expected.clone();
    mesh.tets[0].swap(2, 3);
    assert_eq!(reorient(&mut mesh).unwrap(), 1);
    assert_eq!(mesh, expected);
    assert_eq!(reorient(&mut mesh).unwrap(), 0);
    mesh.points[4] = [0.5, 0.5, 0.0];
    assert!(matches!(reorient(&mut mesh), Err(FemError::Geometry(_))));
}

#[test]
fn neighbors_and_edge_tets_consistent() {
    let mesh = kuhn_grid(3);
    let topology = build_topology(&mesh).unwrap();
    let neighbors = tet_neighbors(&mesh, &topology);
    assert_eq!(neighbors.len(), mesh.tets.len());
    for (t, row) in neighbors.iter().enumerate() {
        for (local, &neighbor) in row.iter().enumerate() {
            let face = topology.tet_faces[t][local] as usize;
            let [a, b] = topology.face_tets[face];
            assert_eq!(neighbor, if a as usize == t { b } else { a });
            if neighbor != NONE {
                let neighbor = neighbor as usize;
                let opposite = topology.tet_faces[neighbor]
                    .iter()
                    .position(|&f| f as usize == face)
                    .unwrap();
                assert_eq!(neighbors[neighbor][opposite] as usize, t);
            }
        }
    }
    let (ptr, tets) = edge_tets(&topology, mesh.tets.len());
    assert_eq!(ptr.len(), topology.edges.len() + 1);
    assert_eq!(ptr[0], 0);
    assert_eq!(ptr.last(), Some(&tets.len()));
    assert_eq!(tets.len(), 6 * mesh.tets.len());
    for (edge, pair) in topology.edges.iter().zip(ptr.windows(2)) {
        let incident = &tets[pair[0]..pair[1]];
        assert!(!incident.is_empty());
        assert!(incident.windows(2).all(|w| w[0] < w[1]));
        for &tet in incident {
            assert!(edge.iter().all(|v| mesh.tets[tet as usize].contains(v)));
        }
    }
}

#[test]
fn topology2_counts_and_refusals() {
    let mut mesh = square();
    let topology = build_topology2(&mesh).unwrap();
    let quality = tri_quality(&mesh).unwrap();
    assert_eq!(quality.tris, 4);
    assert_eq!(quality.region_areas, vec![1.0]);
    assert_eq!(quality.min_area, 0.25);
    assert!((quality.min_angle_deg - 45.0).abs() < 1e-12);
    assert!((quality.max_angle_deg - 90.0).abs() < 1e-12);
    assert_eq!(topology.edges.len(), 8);
    assert_eq!(
        topology
            .edge_tris
            .iter()
            .filter(|row| row[1] != NONE)
            .count(),
        4
    );
    for (boundary, &edge) in mesh
        .boundary_edges
        .iter()
        .zip(&topology.boundary_edge_index)
    {
        let mut sorted = *boundary;
        sorted.sort_unstable();
        assert_eq!(topology.edges[edge as usize], sorted);
        assert_eq!(topology.edge_tris[edge as usize][1], NONE);
    }

    mesh.tris[0].swap(1, 2);
    assert!(matches!(build_topology2(&mesh), Err(FemError::Geometry(_))));
    assert_eq!(reorient2(&mut mesh).unwrap(), 1);
    mesh.boundary_edges.pop();
    mesh.boundary_label.pop();
    assert!(matches!(
        build_topology2(&mesh),
        Err(FemError::Invalid(message)) if message.contains("unlabelled exterior edge")
    ));

    let mut mesh = square();
    mesh.points[4] = [0.5, 0.0];
    assert!(matches!(reorient2(&mut mesh), Err(FemError::Geometry(_))));

    let mut mesh = square();
    mesh.points.push([0.5, 0.25]);
    mesh.tris.push([0, 1, 5]);
    mesh.tri_region.push(0);
    assert!(matches!(
        build_topology2(&mesh),
        Err(FemError::Geometry(message)) if message.contains("overlapping triangles")
    ));
    mesh.tris.push([0, 1, 3]);
    mesh.tri_region.push(0);
    assert!(matches!(
        build_topology2(&mesh),
        Err(FemError::Geometry(message)) if message.contains("non-manifold edge")
    ));
}

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        loop {
            let serial = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "metaclaw-fem-mesh-topology-{}-{serial}",
                std::process::id()
            ));
            match fs::create_dir(&path) {
                Ok(()) => return Self(path),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => panic!("create {}: {e}", path.display()),
            }
        }
    }

    fn mesh_path(&self) -> PathBuf {
        self.0.join("mesh.npz")
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

#[test]
fn npz_roundtrip_tet() {
    let temp = TempDir::new();
    let path = temp.mesh_path();
    let mut mesh = two_tets();
    write_tet_mesh_npz(&path, &mesh).unwrap();
    assert_eq!(read_tet_mesh_npz(&path).unwrap(), mesh);

    mesh.boundary_tris.clear();
    mesh.boundary_label.clear();
    write_tet_mesh_npz(&path, &mesh).unwrap();
    assert_eq!(read_tet_mesh_npz(&path).unwrap(), mesh);
}

#[test]
fn npz_roundtrip_tri() {
    let temp = TempDir::new();
    let path = temp.mesh_path();
    let mut mesh = square();
    write_tri_mesh_npz(&path, &mesh).unwrap();
    assert_eq!(read_tri_mesh_npz(&path).unwrap(), mesh);

    mesh.boundary_edges.clear();
    mesh.boundary_label.clear();
    write_tri_mesh_npz(&path, &mesh).unwrap();
    assert_eq!(read_tri_mesh_npz(&path).unwrap(), mesh);
}

fn write_i64_npy(writer: &mut impl Write, shape: &str, values: &[u32]) {
    let header = format!("{{'descr': '<i8', 'fortran_order': False, 'shape': {shape}, }}");
    let length = (12 + header.len() + 1).next_multiple_of(64) - 12;
    writer.write_all(b"\x93NUMPY\x02\x00").unwrap();
    writer.write_all(&(length as u32).to_le_bytes()).unwrap();
    writeln!(writer, "{header:<width$}", width = length - 1).unwrap();
    for &value in values {
        writer.write_all(&i64::from(value).to_le_bytes()).unwrap();
    }
}

fn write_deflated_tet(path: &Path, schema: &str, point_shape: &[usize]) {
    write_deflated_tet_with_format(path, schema, point_shape, "m", false);
}

fn write_deflated_tet_with_format(
    path: &Path,
    schema: &str,
    point_shape: &[usize],
    length_unit: &str,
    big_endian: bool,
) {
    let mesh = two_tets();
    let mut zip = ZipWriter::new(File::create(path).unwrap());
    let options = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
    zip.start_file("points.npy", options).unwrap();
    let mut points = Vec::new();
    npy::write_f64(&mut points, point_shape, mesh.points.as_flattened()).unwrap();
    if big_endian {
        let header_len = usize::from(u16::from_le_bytes([points[8], points[9]]));
        let (header, payload) = points.split_at_mut(10 + header_len);
        let endian = header.windows(3).position(|word| word == b"<f8").unwrap();
        header[endian] = b'>';
        for value in payload.as_chunks_mut::<8>().0 {
            value.reverse();
        }
    }
    zip.write_all(&points).unwrap();
    for (name, shape, values) in [
        ("tets.npy", "(2, 4)", mesh.tets.as_flattened()),
        ("tet_region.npy", "(2,)", mesh.tet_region.as_slice()),
        (
            "boundary_tris.npy",
            "(6, 3)",
            mesh.boundary_tris.as_flattened(),
        ),
        ("boundary_label.npy", "(6,)", mesh.boundary_label.as_slice()),
    ] {
        zip.start_file(name, options).unwrap();
        write_i64_npy(&mut zip, shape, values);
    }
    zip.start_file("meta.json", options).unwrap();
    serde_json::to_writer(
        &mut zip,
        &serde_json::json!({
            "schema": schema,
            "kind": "tet",
            "length_unit": length_unit,
            "region_names": mesh.region_names,
            "boundary_names": mesh.boundary_names,
        }),
    )
    .unwrap();
    zip.finish().unwrap();
}

#[test]
fn npz_reads_int64_and_deflated_entries() {
    let temp = TempDir::new();
    let path = temp.mesh_path();
    write_deflated_tet(&path, MESH_SCHEMA, &[5, 3]);
    assert_eq!(read_tet_mesh_npz(&path).unwrap(), two_tets());
}

#[test]
fn npz_refuses_wrong_schema_and_shapes() {
    let temp = TempDir::new();
    let path = temp.mesh_path();
    write_deflated_tet(&path, "unexpected/2", &[5, 3]);
    assert!(matches!(
        read_tet_mesh_npz(&path),
        Err(FemError::Invalid(_))
    ));

    write_deflated_tet(&path, MESH_SCHEMA, &[3, 5]);
    assert!(matches!(
        read_tet_mesh_npz(&path),
        Err(FemError::Invalid(_))
    ));
}

#[test]
fn npz_refuses_wrong_kind() {
    let temp = TempDir::new();
    let path = temp.mesh_path();
    write_tri_mesh_npz(&path, &square()).unwrap();
    assert!(matches!(
        read_tet_mesh_npz(&path),
        Err(FemError::Invalid(message))
            if message == "NPZ metadata kind must be \"tet\", got \"tri\""
    ));
    write_tet_mesh_npz(&path, &two_tets()).unwrap();
    assert!(matches!(
        read_tri_mesh_npz(&path),
        Err(FemError::Invalid(message))
            if message == "NPZ metadata kind must be \"tri\", got \"tet\""
    ));
}

#[test]
fn npz_refuses_wrong_length_unit() {
    let temp = TempDir::new();
    let path = temp.mesh_path();
    write_deflated_tet_with_format(&path, MESH_SCHEMA, &[5, 3], "mm", false);
    assert!(matches!(
        read_tet_mesh_npz(&path),
        Err(FemError::Invalid(message))
            if message == "NPZ metadata length_unit must be \"m\", got \"mm\""
    ));
}

#[test]
fn npz_refuses_big_endian() {
    let temp = TempDir::new();
    let path = temp.mesh_path();
    write_deflated_tet_with_format(&path, MESH_SCHEMA, &[5, 3], "m", true);
    assert!(matches!(
        read_tet_mesh_npz(&path),
        Err(FemError::Invalid(message))
            if message == "NPZ entry points.npy: NPY expected dtype <f8, got >f8"
    ));
}

#[test]
fn regular_tet_quality() {
    let p = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.5, 3.0_f64.sqrt() / 2.0, 0.0],
        [0.5, 3.0_f64.sqrt() / 6.0, (2.0_f64 / 3.0).sqrt()],
    ];
    let expected_deg = (1.0_f64 / 3.0).acos().to_degrees();
    for angle in dihedral_angles(p) {
        assert!((angle.to_degrees() - expected_deg).abs() < 1e-12);
    }
    let expected_ratio = 6.0_f64.sqrt() / 4.0;
    assert!((radius_edge_ratio(p) - expected_ratio).abs() < 1e-12);

    let mesh = TetMesh {
        points: p.to_vec(),
        tets: vec![[0, 1, 2, 3]],
        tet_region: vec![0],
        region_names: vec!["regular".into()],
        boundary_tris: TET_FACES.map(|face| face.map(|v| v as u32)).to_vec(),
        boundary_label: vec![0; 4],
        boundary_names: vec!["outer".into()],
    };
    let report = tet_quality(&mesh).unwrap();
    assert_eq!(report.tets, 1);
    assert!((report.min_dihedral_deg - expected_deg).abs() < 1e-12);
    assert!((report.max_dihedral_deg - expected_deg).abs() < 1e-12);
    assert!((report.max_radius_edge - expected_ratio).abs() < 1e-12);
    assert!((report.min_volume - 2.0_f64.sqrt() / 12.0).abs() < 1e-12);
    assert_eq!(report.max_volume, report.min_volume);
    assert_eq!(report.region_volumes, vec![report.min_volume]);
    assert_eq!(report.dihedral_histogram[7], 6);
    assert_eq!(report.dihedral_histogram.iter().sum::<usize>(), 6);
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

fn kuhn_grid_with_unused_points(count: u32) -> TetMesh {
    let mut mesh = kuhn_grid(10);
    mesh.points
        .extend((0..count).map(|i| [100.0 + f64::from(i), 0.0, 0.0]));
    mesh
}

// With 6,000 tets, even the edge incidence cutoff is only 4 * 6 * 6,000 points.
const SPARSE_UNUSED_POINTS: u32 = 150_000;

fn tet_inside_owner(mesh: &mut TetMesh, face: [u32; 3], owner: u32) -> [u32; 4] {
    let mut tet = mesh.tets[owner as usize];
    let opposite = tet.iter().position(|v| !face.contains(v)).unwrap();
    let apex = mesh.points[tet[opposite] as usize];
    let on_face = mesh.points[face[0] as usize];
    // Moving the apex halfway towards the face preserves positive orientation.
    tet[opposite] = mesh.points.len() as u32;
    mesh.points
        .push(std::array::from_fn(|i| f64::midpoint(apex[i], on_face[i])));
    tet
}

fn reference_refusals(cdt: &TriMesh2) -> String {
    fn record<T>(out: &mut String, result: metaclaw_fem::Result<T>) {
        use std::fmt::Write as _;
        let error = result.err().expect("reference input must be refused");
        writeln!(out, "{error:?}").unwrap();
    }

    let mut out = String::new();
    let mut mesh = two_tets();
    mesh.boundary_tris.extend([[2, 0, 1], [0, 1, 2]]);
    mesh.boundary_label.extend([0, 0]);
    record(&mut out, build_topology(&mesh));
    mesh = two_tets();
    mesh.tets[0].swap(2, 3);
    record(&mut out, build_topology(&mesh));
    mesh = two_tets();
    mesh.boundary_tris.pop();
    mesh.boundary_label.pop();
    record(&mut out, build_topology(&mesh));
    mesh = two_tets();
    mesh.points.push([0.0, 0.0, 2.0]);
    mesh.tets.push([0, 1, 2, 5]);
    mesh.tet_region.push(0);
    record(&mut out, build_topology(&mesh));
    mesh = two_tets();
    mesh.tets[1].swap(1, 2);
    for height in [2.0, 3.0] {
        mesh.points[4][2] = height;
        record(&mut out, build_topology(&mesh));
    }
    mesh = two_tets();
    mesh.boundary_tris.push([0, 3, 4]);
    mesh.boundary_label.push(0);
    record(&mut out, build_topology(&mesh));
    mesh = two_tets();
    mesh.points[4] = [0.5, 0.5, 0.0];
    record(&mut out, reorient(&mut mesh));

    let mut tri = square();
    tri.tris[0].swap(1, 2);
    record(&mut out, build_topology2(&tri));
    reorient2(&mut tri).unwrap();
    tri.boundary_edges.pop();
    tri.boundary_label.pop();
    record(&mut out, build_topology2(&tri));
    tri = square();
    tri.points[4] = [0.5, 0.0];
    record(&mut out, reorient2(&mut tri));
    tri = square();
    tri.points.push([0.5, 0.25]);
    tri.tris.push([0, 1, 5]);
    tri.tri_region.push(0);
    record(&mut out, build_topology2(&tri));
    tri.tris.push([0, 1, 3]);
    tri.tri_region.push(0);
    record(&mut out, build_topology2(&tri));

    let temp = TempDir::new();
    let path = temp.mesh_path();
    write_deflated_tet(&path, "unexpected/2", &[5, 3]);
    record(&mut out, read_tet_mesh_npz(&path));
    write_deflated_tet(&path, MESH_SCHEMA, &[3, 5]);
    record(&mut out, read_tet_mesh_npz(&path));

    let mut mesh = kuhn_grid(40);
    let topo = build_topology(&mesh).unwrap();
    let f = topo
        .face_tets
        .iter()
        .rposition(|owners| owners[1] != NONE)
        .unwrap();
    let face = topo.faces[f];
    let [a, b] = topo.face_tets[f];
    assert!(*mesh.tets[a as usize].iter().min().unwrap() > 30_000);
    let extra = tet_inside_owner(&mut mesh, face, a);
    mesh.tets.push(extra);
    mesh.tet_region.push(0);
    record(&mut out, build_topology(&mesh));
    mesh.tets.pop();
    mesh.tet_region.pop();
    mesh.points.pop();

    let (boundary, &face_index) = topo
        .boundary_tri_face
        .iter()
        .enumerate()
        .max_by_key(|&(_, face_index)| face_index)
        .unwrap();
    assert!(topo.faces[face_index as usize][0] > 30_000);
    let removed = mesh.boundary_tris.remove(boundary);
    let label = mesh.boundary_label.remove(boundary);
    record(&mut out, build_topology(&mesh));
    mesh.boundary_tris.insert(boundary, removed);
    mesh.boundary_label.insert(boundary, label);

    // Replace the other owner so this face still has two incident tets.
    mesh.tets[b as usize] = tet_inside_owner(&mut mesh, face, a);
    record(&mut out, build_topology(&mesh));

    let mut tri = cdt.clone();
    let topo = build_topology2(&tri).unwrap();
    let e = topo
        .edge_tris
        .iter()
        .rposition(|owners| owners[1] != NONE)
        .unwrap();
    let edge = topo.edges[e];
    assert!(e > topo.edges.len() * 9 / 10);
    let mut extra = tri.tris[topo.edge_tris[e][0] as usize];
    let opposite = extra.iter().position(|v| !edge.contains(v)).unwrap();
    let apex = tri.points[extra[opposite] as usize];
    let on_edge = tri.points[edge[0] as usize];
    extra[opposite] = tri.points.len() as u32;
    tri.points
        .push(std::array::from_fn(|i| f64::midpoint(apex[i], on_edge[i])));
    tri.tris.push(extra);
    tri.tri_region.push(0);
    record(&mut out, build_topology2(&tri));

    // The CDT's six boundary vertices are numbered first. Move them to the
    // end of the numbering so a missing boundary label is found late.
    let mut tri = cdt.clone();
    let point_count = tri.points.len() as u32;
    tri.points.rotate_left(6);
    for v in tri
        .tris
        .as_flattened_mut()
        .iter_mut()
        .chain(tri.boundary_edges.as_flattened_mut())
    {
        *v = (*v + point_count - 6) % point_count;
    }
    let topo = build_topology2(&tri).unwrap();
    let (boundary, &edge_index) = topo
        .boundary_edge_index
        .iter()
        .enumerate()
        .max_by_key(|&(_, edge_index)| edge_index)
        .unwrap();
    assert!(edge_index as usize > topo.edges.len() * 9 / 10);
    tri.boundary_edges.remove(boundary);
    tri.boundary_label.remove(boundary);
    record(&mut out, build_topology2(&tri));

    let mut mesh = kuhn_grid_with_unused_points(SPARSE_UNUSED_POINTS);
    let topo = build_topology(&mesh).unwrap();
    let f = topo
        .face_tets
        .iter()
        .rposition(|owners| owners[1] != NONE)
        .unwrap();
    let extra = tet_inside_owner(&mut mesh, topo.faces[f], topo.face_tets[f][0]);
    mesh.tets.push(extra);
    mesh.tet_region.push(0);
    record(&mut out, build_topology(&mesh));
    out
}

fn relabelled_grid() -> TetMesh {
    let mut mesh = kuhn_grid(10);
    let mut ids: Vec<_> = (0..mesh.points.len() as u32).collect();
    let mut state = 42;
    for i in (1..ids.len()).rev() {
        ids.swap(i, (splitmix64(&mut state) % (i as u64 + 1)) as usize);
    }
    let points = mesh.points.clone();
    for (&new, point) in ids.iter().zip(points) {
        mesh.points[new as usize] = point;
    }
    for id in mesh
        .tets
        .as_flattened_mut()
        .iter_mut()
        .chain(mesh.boundary_tris.as_flattened_mut())
    {
        *id = ids[*id as usize];
    }
    mesh
}

fn reference_outputs(mut output: impl FnMut(&str, &[u8])) {
    use metaclaw_fem::mesh::extrude::{ExtrudeSpec, Layer, LayerRegion, extrude};
    use metaclaw_fem::mesh::structured::{BoxRegion, StructuredSpec, structured_tet_mesh};

    let axis = vec![0.0, 1.0, 2.0, 3.0];
    let structured = structured_tet_mesh(&StructuredSpec {
        x: axis.clone(),
        y: axis.clone(),
        z: axis,
        background_region: 0,
        boxes: vec![
            BoxRegion {
                min: [1.0, 0.0, 0.0],
                max: [3.0; 3],
                region: 1,
            },
            BoxRegion {
                min: [1.0; 3],
                max: [2.0; 3],
                region: 2,
            },
        ],
        region_names: vec!["background".into(), "insert".into(), "void".into()],
        void_regions: vec![2],
        outer_names: ["xmin", "xmax", "ymin", "ymax", "zmin", "zmax"].map(str::to_owned),
    })
    .unwrap();
    let extruded = extrude(&ExtrudeSpec {
        base: square(),
        layers: vec![Layer {
            z0: 0.0,
            z1: 1.0,
            divisions: 3,
            regions: vec![LayerRegion::Solid(0)],
        }],
        region_names: vec!["body".into()],
        void_names: vec![],
        bottom_name: "bottom".into(),
        top_name: "top".into(),
    })
    .unwrap();
    for (name, mesh) in [
        ("kuhn-10", kuhn_grid(10)),
        ("kuhn-40", kuhn_grid(40)),
        ("structured-void", structured),
        ("relabelled-kuhn-10", relabelled_grid()),
        ("extruded", extruded),
        (
            "kuhn-10-unused-points",
            kuhn_grid_with_unused_points(50_000),
        ),
        (
            "kuhn-10-sparse-unused-points",
            kuhn_grid_with_unused_points(SPARSE_UNUSED_POINTS),
        ),
    ] {
        let topo = build_topology(&mesh).unwrap();
        let neighbors = tet_neighbors(&mesh, &topo);
        let (ptr, owners) = edge_tets(&topo, mesh.tets.len());
        for (field, words) in [
            ("edges", topo.edges.as_flattened()),
            ("faces", topo.faces.as_flattened()),
            ("tet-edges", topo.tet_edges.as_flattened()),
            ("tet-faces", topo.tet_faces.as_flattened()),
            ("face-tets", topo.face_tets.as_flattened()),
            ("boundary-tri-face", &topo.boundary_tri_face),
            ("neighbors", neighbors.as_flattened()),
            (
                "edge-tets-ptr",
                &ptr.into_iter()
                    .map(|n| u32::try_from(n).unwrap())
                    .collect::<Vec<_>>(),
            ),
            ("edge-tets-owners", &owners),
        ] {
            let bytes: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
            output(&format!("{name}-{field}.u32"), &bytes);
        }
    }

    let tri = reference_cdt();
    let topo = build_topology2(&tri).unwrap();
    for (name, words) in [
        ("edges", topo.edges.as_flattened()),
        ("tri-edges", topo.tri_edges.as_flattened()),
        ("edge-tris", topo.edge_tris.as_flattened()),
        ("boundary-edge-index", topo.boundary_edge_index.as_slice()),
    ] {
        let bytes: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        output(&format!("cdt-{name}.u32"), &bytes);
    }
    output("refusals.txt", reference_refusals(&tri).as_bytes());
}

fn reference_cdt() -> TriMesh2 {
    use metaclaw_fem::mesh::cdt2d::{Cdt2dOptions, Pslg, triangulate};

    let base = square();
    let mut points = base.points[..4].to_vec();
    let mut state = 42;
    let mut unit = || (splitmix64(&mut state) >> 11) as f64 / (1_u64 << 53) as f64;
    // Put two of the 10,000 random points on the square boundary so the
    // triangulation has exactly 20,000 triangles.
    points.extend([[unit(), 0.0], [unit(), 1.0]]);
    points.extend((0..9_998).map(|_| [unit(), unit()]));
    let segments = vec![[1, 4], [4, 0], [2, 1], [3, 5], [5, 2], [0, 3]];
    let tri = triangulate(
        &Pslg {
            points,
            segment_label: vec![0; segments.len()],
            segments,
            label_names: base.boundary_names,
            holes: vec![],
            region_seeds: vec![([0.5, 0.5], 0)],
            region_names: base.region_names,
        },
        &Cdt2dOptions {
            min_angle_deg: 0.0,
            ..Cdt2dOptions::default()
        },
    )
    .unwrap();
    assert_eq!(tri.tris.len(), 20_000);
    tri
}

fn reference_directory() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scratch/ref-out")
}

#[test]
#[ignore]
fn record_reference_outputs() {
    let directory = reference_directory();
    fs::create_dir_all(&directory).unwrap();
    par::with_threads(4, || {
        reference_outputs(|name, bytes| fs::write(directory.join(name), bytes).unwrap());
    })
    .unwrap();
}

#[test]
#[ignore]
fn compare_reference_outputs() {
    let directory = reference_directory();
    for threads in [1, 2, 4] {
        par::with_threads(threads, || {
            reference_outputs(|name, bytes| {
                let expected = fs::read(directory.join(name)).unwrap();
                assert!(bytes == expected, "{name} differs with {threads} threads");
            });
        })
        .unwrap();
    }
}

fn assert_quality_bits(one: &TetQualityReport, four: &TetQualityReport) {
    assert_eq!(one.tets, four.tets);
    assert_eq!(one.dihedral_histogram, four.dihedral_histogram);
    let bits = |r: &TetQualityReport| {
        [
            r.min_dihedral_deg,
            r.max_dihedral_deg,
            r.max_radius_edge,
            r.min_volume,
            r.max_volume,
        ]
        .into_iter()
        .chain(r.region_volumes.iter().copied())
        .map(f64::to_bits)
        .collect::<Vec<_>>()
    };
    assert_eq!(bits(one), bits(four));
}

#[test]
fn quality_bitwise_identical_across_threads() {
    let mut mesh = kuhn_grid(6);
    let mut state = 42;
    for p in &mut mesh.points {
        if p.iter().all(|&x| 0.0 < x && x < 1.0) {
            for x in p {
                let u = (splitmix64(&mut state) >> 11) as f64 / ((1_u64 << 53) as f64);
                *x += 0.02 * (u - 0.5);
            }
        }
    }
    let run = |mesh: &TetMesh| {
        let one = par::with_threads(1, || tet_quality(mesh)).unwrap().unwrap();
        let four = par::with_threads(4, || tet_quality(mesh)).unwrap().unwrap();
        assert_quality_bits(&one, &four);
    };
    run(&mesh);

    // Four disjoint copies exercise more than one 4096-element chunk.
    let mut copies = mesh.clone();
    for copy in 1..4 {
        let offset = copies.points.len() as u32;
        copies.points.extend(
            mesh.points
                .iter()
                .map(|&[x, y, z]| [x + 2.0 * f64::from(copy), y, z]),
        );
        copies
            .tets
            .extend(mesh.tets.iter().map(|tet| tet.map(|v| v + offset)));
        copies.tet_region.extend_from_slice(&mesh.tet_region);
        copies
            .boundary_tris
            .extend(mesh.boundary_tris.iter().map(|tri| tri.map(|v| v + offset)));
        copies
            .boundary_label
            .extend_from_slice(&mesh.boundary_label);
    }
    run(&copies);
}

#[test]
#[ignore]
fn bench_topology_kuhn_1m() {
    par::with_threads(4, || {
        let mesh = kuhn_grid(55);
        let start = Instant::now();
        let topology = build_topology(&mesh).unwrap();
        let topology_seconds = start.elapsed().as_secs_f64();
        assert_eq!(topology.tet_faces.len(), mesh.tets.len());
        drop(topology);

        let start = Instant::now();
        let report = tet_quality(&mesh).unwrap();
        let quality_seconds = start.elapsed().as_secs_f64();
        assert_eq!(report.tets, mesh.tets.len());
        println!(
            "{} tets: build_topology {topology_seconds:.3} s, tet_quality {quality_seconds:.3} s",
            mesh.tets.len()
        );
    })
    .unwrap();
}
