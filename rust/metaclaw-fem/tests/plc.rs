use metaclaw_fem::mesh::io::npy;
use metaclaw_fem::mesh::plc::{
    BoxSpec, Plc, box_stack_plc, cylinder_plc, polygon_prism_plc, read_plc_npz, surface_distance,
    validate_plc, write_plc_npz,
};
use metaclaw_fem::mesh::{TET_FACES, TRI_EDGES};
use metaclaw_fem::{FemError, NONE, Point3};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use zip::{CompressionMethod, ZipArchive, ZipWriter, write::SimpleFileOptions};

fn unit_box() -> BoxSpec {
    BoxSpec {
        min: [0.0; 3],
        max: [1.0; 3],
        region: 0,
    }
}

fn inner_box(region: u32) -> BoxSpec {
    BoxSpec {
        min: [0.25; 3],
        max: [0.75; 3],
        region,
    }
}

fn outer_names() -> [String; 6] {
    ["xmin", "xmax", "ymin", "ymax", "zmin", "zmax"].map(String::from)
}

fn region_names() -> [String; 2] {
    ["air", "insert"].map(String::from)
}

fn plain_box() -> Plc {
    box_stack_plc(&[unit_box()], &region_names()[..1], &outer_names()).unwrap()
}

fn interior_stack() -> Plc {
    box_stack_plc(&[unit_box(), inner_box(1)], &region_names(), &outer_names()).unwrap()
}

fn touching_insert() -> BoxSpec {
    let mut insert = inner_box(1);
    insert.min[2] = 0.0;
    insert
}

fn subtract(a: Point3, b: Point3) -> Point3 {
    std::array::from_fn(|axis| a[axis] - b[axis])
}

fn cross(a: Point3, b: Point3) -> Point3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot(a: Point3, b: Point3) -> f64 {
    a.into_iter().zip(b).map(|(x, y)| x * y).sum()
}

fn triangle(plc: &Plc, tri: [u32; 3]) -> [Point3; 3] {
    tri.map(|index| plc.points[index as usize])
}

fn area([a, b, c]: [Point3; 3]) -> f64 {
    let normal = cross(subtract(b, a), subtract(c, a));
    0.5 * dot(normal, normal).sqrt()
}

fn edge_counts(plc: &Plc) -> BTreeMap<[u32; 2], usize> {
    let mut counts = BTreeMap::new();
    for tri in &plc.facet_tris {
        for [i, j] in TRI_EDGES {
            let a = tri[i];
            let b = tri[j];
            *counts.entry([a.min(b), a.max(b)]).or_default() += 1;
        }
    }
    counts
}

fn assert_close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{actual} differs from {expected} by more than {tolerance}"
    );
}

#[test]
fn box_stack_two_regions_conforming() {
    let insert = touching_insert();
    let plc = box_stack_plc(&[unit_box(), insert], &region_names(), &outer_names()).unwrap();
    let report = validate_plc(&plc).unwrap();
    assert_eq!(report.bbox, [[0.0; 3], [1.0; 3]]);
    assert_eq!(report.shells, 1);
    let on_footprint = |p: Point3| {
        p[2] == insert.min[2] && (0..2).all(|i| (insert.min[i]..=insert.max[i]).contains(&p[i]))
    };
    let mut perimeter_edges = 0;
    for (edge, count) in edge_counts(&plc) {
        let [a, b] = edge.map(|v| plc.points[v as usize]);
        let on_perimeter = on_footprint(a)
            && on_footprint(b)
            && (0..2).any(|i| a[i] == b[i] && (a[i] == insert.min[i] || a[i] == insert.max[i]));
        assert!(count >= 2);
        if on_perimeter {
            assert_eq!(count, 3);
            perimeter_edges += 1;
        }
    }
    assert_eq!(perimeter_edges, 4);

    let mut exterior = 0.0;
    let mut footprint = 0.0;
    let mut interface = 0.0;
    for (&tri, &label) in plc.facet_tris.iter().zip(&plc.facet_label) {
        let points = triangle(&plc, tri);
        let measure = area(points);
        let on_insert = points
            .iter()
            .all(|p| (0..3).all(|i| (insert.min[i]..=insert.max[i]).contains(&p[i])));
        if points.into_iter().all(on_footprint) {
            assert_eq!(plc.boundary_names[label as usize], "zmin");
            footprint += measure;
        } else if on_insert {
            assert_eq!(plc.boundary_names[label as usize], "iface:0-1");
        }
        if label < 6 {
            exterior += measure;
        } else {
            assert_eq!(plc.boundary_names[label as usize], "iface:0-1");
            interface += measure;
        }
    }
    let [dx, dy, dz] = subtract(insert.max, insert.min);
    let shared = dx * dy + 2.0 * dz * (dx + dy);
    assert_close(exterior, 6.0, 1e-14);
    assert_close(footprint, dx * dy, 1e-14);
    assert_close(interface, shared, 1e-14);
    // A shared triangle contributes to the surface area of both regions.
    assert_close(exterior + 2.0 * interface, 6.0 + 2.0 * shared, 1e-14);

    let nested = interior_stack();
    assert_eq!(validate_plc(&nested).unwrap().shells, 2);
    assert!(edge_counts(&nested).values().all(|&count| count == 2));

    let edge_contact = box_stack_plc(
        &[
            unit_box(),
            BoxSpec {
                min: [0.125, 0.125, 0.25],
                max: [0.5, 0.5, 0.75],
                region: 1,
            },
            BoxSpec {
                min: [0.5, 0.5, 0.25],
                max: [0.875, 0.875, 0.75],
                region: 2,
            },
        ],
        &["air", "insert", "second"].map(String::from),
        &outer_names(),
    )
    .unwrap();
    assert_eq!(validate_plc(&edge_contact).unwrap().shells, 2);
    let counts = edge_counts(&edge_contact);
    assert!(counts.values().any(|&count| count == 4));
    assert!(counts.values().all(|&count| count == 2 || count == 4));
}

#[test]
fn nested_box_with_hole() {
    let hole = inner_box(NONE);
    let plc = box_stack_plc(
        &[unit_box(), inner_box(NONE)],
        &region_names()[..1],
        &outer_names(),
    )
    .unwrap();
    assert_eq!(validate_plc(&plc).unwrap().shells, 2);
    assert_eq!(plc.region_seeds.len(), 1);
    assert_eq!(plc.holes.len(), 1);
    let (seed, region) = plc.region_seeds[0];
    assert_eq!(region, 0);
    assert!(seed.iter().all(|&x| x > 0.0 && x < 1.0));
    assert!((0..3).any(|axis| seed[axis] < hole.min[axis] || seed[axis] > hole.max[axis]));
    assert!(
        (0..3)
            .all(|axis| plc.holes[0][axis] > hole.min[axis] && plc.holes[0][axis] < hole.max[axis])
    );
    assert_eq!(plc.boundary_names[6], "wall:0");
    assert!(plc.facet_label.contains(&6));
}

fn inner_convex_volume(plc: &Plc, polygon: &[[f64; 2]]) -> f64 {
    let seed = plc
        .region_seeds
        .iter()
        .find(|(_, region)| *region == 1)
        .unwrap()
        .0;
    plc.facet_tris
        .iter()
        .zip(&plc.facet_label)
        .filter_map(|(&tri, &label)| {
            let points = triangle(plc, tri);
            // On a flush plane, cap triangles use only footprint vertices.
            let flush_cap =
                matches!(label, 4 | 5) && points.iter().all(|&[x, y, _]| polygon.contains(&[x, y]));
            if label < 6 && !flush_cap {
                return None;
            }
            // Orient each inner shell triangle away from its convex region's seed,
            // then integrate the normal flux of (x - seed) / 3.
            let [a, b, c] = points.map(|point| subtract(point, seed));
            Some(dot(a, cross(b, c)).abs() / 6.0)
        })
        .sum()
}

#[test]
fn prism_and_cylinder() {
    let polygon = [[0.25, 0.25], [0.75, 0.25], [0.625, 0.75], [0.25, 0.625]];
    let prism = polygon_prism_plc(
        &polygon,
        0.25,
        0.75,
        1,
        Some((unit_box(), outer_names())),
        &region_names(),
        "prism-side",
    )
    .unwrap();
    let polygon_area = 0.5
        * (0..polygon.len())
            .map(|i| {
                let [a, b] = polygon[i];
                let [c, d] = polygon[(i + 1) % polygon.len()];
                a * d - b * c
            })
            .sum::<f64>();
    let cylinder = cylinder_plc(
        [0.5; 2],
        0.25,
        32,
        0.25,
        0.75,
        1,
        Some((unit_box(), outer_names())),
        &region_names(),
        "cylinder-side",
    )
    .unwrap();
    let ngon_area = 16.0 * 0.25_f64.powi(2) * (std::f64::consts::TAU / 32.0).sin();
    let ngon: [[f64; 2]; 32] = std::array::from_fn(|i| {
        let angle = std::f64::consts::TAU * i as f64 / 32.0;
        let (sin, cos) = angle.sin_cos();
        [0.5 + 0.25 * cos, 0.5 + 0.25 * sin]
    });
    for (plc, footprint, expected, side_name) in [
        (prism, &polygon[..], polygon_area * 0.5, "prism-side"),
        (cylinder, &ngon[..], ngon_area * 0.5, "cylinder-side"),
    ] {
        assert_eq!(validate_plc(&plc).unwrap().shells, 2);
        assert!(plc.boundary_names.iter().any(|name| name == side_name));
        assert!(plc.boundary_names.iter().any(|name| name == "iface:0-1"));
        assert_close(
            inner_convex_volume(&plc, footprint),
            expected,
            1e-13 * expected,
        );
    }

    let flush_prism = polygon_prism_plc(
        &polygon,
        0.0,
        0.75,
        1,
        Some((unit_box(), outer_names())),
        &region_names(),
        "prism-side",
    )
    .unwrap();
    let flush_cylinder = cylinder_plc(
        [0.5; 2],
        0.25,
        32,
        0.0,
        1.0,
        1,
        Some((unit_box(), outer_names())),
        &region_names(),
        "cylinder-side",
    )
    .unwrap();
    for (plc, footprint, expected, flush_labels) in [
        (flush_prism, &polygon[..], polygon_area * 0.75, &[4][..]),
        (flush_cylinder, &ngon[..], ngon_area, &[4, 5][..]),
    ] {
        assert_eq!(validate_plc(&plc).unwrap().shells, 1);
        for &label in flush_labels {
            let z = f64::from(label - 4);
            for (i, &a) in footprint.iter().enumerate() {
                let b = footprint[(i + 1) % footprint.len()];
                let ids = [a, b]
                    .map(|[x, y]| plc.points.iter().position(|&p| p == [x, y, z]).unwrap() as u32);
                let adjacent: Vec<_> = plc
                    .facet_tris
                    .iter()
                    .zip(&plc.facet_label)
                    .filter(|(tri, _)| ids.iter().all(|id| tri.contains(id)))
                    .map(|(_, &label)| label)
                    .collect();
                assert_eq!(adjacent.len(), 3);
                assert_eq!(adjacent.iter().filter(|&&id| id == label).count(), 2);
            }
        }
        assert_close(
            inner_convex_volume(&plc, footprint),
            expected,
            1e-13 * expected,
        );
    }

    let concave = [
        [0.0, 0.0],
        [1.0, 0.0],
        [1.0, 0.5],
        [0.5, 0.5],
        [0.5, 1.0],
        [0.0, 1.0],
    ];
    let standalone = polygon_prism_plc(
        &concave,
        0.0,
        1.0,
        0,
        None,
        &region_names()[..1],
        "prism-side",
    )
    .unwrap();
    assert_eq!(validate_plc(&standalone).unwrap().shells, 1);
    for name in ["zmin", "zmax"] {
        let cap_area = standalone
            .facet_tris
            .iter()
            .zip(&standalone.facet_label)
            .filter(|&(_, &label)| standalone.boundary_names[label as usize] == name)
            .map(|(&tri, _)| area(triangle(&standalone, tri)))
            .sum();
        assert_close(cap_area, 0.75, 1e-14);
    }
}

struct TempDir(PathBuf, bool);

impl TempDir {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        loop {
            let serial = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("metaclaw-fem-plc-{}-{serial}", std::process::id()));
            match fs::create_dir(&path) {
                Ok(()) => return Self(path, false),
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(err) => panic!("create {}: {err}", path.display()),
            }
        }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        if !self.1 {
            fs::remove_dir_all(&self.0).unwrap();
        }
    }
}

fn real_fields(plc: &Plc) -> impl Iterator<Item = f64> + '_ {
    plc.points
        .iter()
        .chain(plc.region_seeds.iter().map(|(point, _)| point))
        .chain(&plc.holes)
        .flatten()
        .copied()
        .chain(plc.region_maxh.iter().flatten().copied())
        .chain([plc.chordal_tolerance_m])
}

#[test]
fn npz_roundtrip_bitwise() {
    let dir = TempDir::new();
    let path = dir.0.join("roundtrip.npz");
    let cavity = BoxSpec {
        min: [0.8125, 0.25, 0.25],
        max: [0.9375, 0.75, 0.75],
        region: NONE,
    };
    let mut plc = box_stack_plc(
        &[unit_box(), inner_box(1), cavity],
        &region_names(),
        &outer_names(),
    )
    .unwrap();
    *plc.points
        .iter_mut()
        .flatten()
        .find(|x| **x == 0.0)
        .unwrap() = -0.0;
    plc.region_maxh = Some(vec![0.1, 0.025]);
    plc.chordal_tolerance_m = 1.23e-5;
    plc.source = "PLC test fixture µm".into();
    write_plc_npz(&path, &plc).unwrap();
    let roundtrip = read_plc_npz(&path).unwrap();
    assert_eq!(roundtrip, plc);
    for (actual, expected) in real_fields(&roundtrip).zip(real_fields(&plc)) {
        assert_eq!(actual.to_bits(), expected.to_bits());
    }
}

fn rewrite_archive(source: &Path, destination: &Path, mut edit: impl FnMut(&str, &mut Vec<u8>)) {
    let mut archive = ZipArchive::new(File::open(source).unwrap()).unwrap();
    let mut writer = ZipWriter::new(File::create(destination).unwrap());
    let options = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
    for index in 0..archive.len() {
        let mut entry = archive.by_index(index).unwrap();
        let mut bytes = Vec::new();
        entry.read_to_end(&mut bytes).unwrap();
        let name = entry.name().unwrap();
        edit(name.as_ref(), &mut bytes);
        writer.start_file(name.as_ref(), options).unwrap();
        writer.write_all(&bytes).unwrap();
    }
    writer.finish().unwrap();
}

fn replace_dtype(bytes: &mut [u8], old: &[u8], new: &[u8]) {
    let offset = bytes
        .windows(old.len())
        .position(|token| token == old)
        .unwrap();
    bytes[offset..offset + old.len()].copy_from_slice(new);
}

#[test]
fn npz_refusals() {
    let plc = plain_box();
    let dir = TempDir::new();
    let valid = dir.0.join("valid.npz");
    let edited = dir.0.join("edited.npz");
    write_plc_npz(&valid, &plc).unwrap();

    for (field, wrong) in [
        ("schema", "metaclaw-fem-plc/2"),
        ("kind", "tet"),
        ("length_unit", "mm"),
    ] {
        rewrite_archive(&valid, &edited, |name, bytes| {
            if name == "meta.json" {
                let mut metadata: serde_json::Value = serde_json::from_slice(bytes).unwrap();
                metadata[field] = wrong.into();
                *bytes = serde_json::to_vec(&metadata).unwrap();
            }
        });
        let error = read_plc_npz(&edited).unwrap_err();
        assert!(
            matches!(error, FemError::Invalid(_) | FemError::Io(_)),
            "unexpected refusal for {field}: {error}"
        );
    }

    rewrite_archive(&valid, &edited, |name, bytes| {
        if name == "points.npy" {
            replace_dtype(bytes, b"<f8", b">f8");
            let payload_start = 10 + usize::from(u16::from_le_bytes([bytes[8], bytes[9]]));
            for value in bytes[payload_start..].as_chunks_mut::<8>().0 {
                value.reverse();
            }
        }
    });
    assert!(matches!(
        read_plc_npz(&edited),
        Err(FemError::Invalid(_) | FemError::Io(_))
    ));

    rewrite_archive(&valid, &edited, |name, bytes| {
        if name == "points.npy" {
            bytes.clear();
            npy::write_f64(bytes, &[3, plc.points.len()], plc.points.as_flattened()).unwrap();
        }
    });
    assert!(matches!(
        read_plc_npz(&edited),
        Err(FemError::Invalid(_) | FemError::Io(_))
    ));

    rewrite_archive(&valid, &edited, |name, bytes| match name {
        "facet_tris.npy" => replace_dtype(bytes, b"<u4", b"<i4"),
        "facet_label.npy" => {
            replace_dtype(bytes, b"<u4", b"<i8");
            let payload_start = 10 + usize::from(u16::from_le_bytes([bytes[8], bytes[9]]));
            bytes.truncate(payload_start);
            for &label in &plc.facet_label {
                bytes.extend(i64::from(label).to_le_bytes());
            }
        }
        _ => {}
    });
    assert_eq!(read_plc_npz(&edited).unwrap(), plc);
}

#[test]
fn refuses_open_shell() {
    let mut plc = plain_box();
    plc.facet_tris.pop();
    plc.facet_label.pop();
    plc.facet_polygon.pop();
    let counts = edge_counts(&plc);
    let (first, edge) = plc
        .facet_tris
        .iter()
        .enumerate()
        .find_map(|(i, tri)| {
            TRI_EDGES
                .into_iter()
                .map(|[a, b]| {
                    let mut edge = [tri[a], tri[b]];
                    edge.sort_unstable();
                    edge
                })
                .filter(|edge| counts[edge] == 1)
                .min()
                .map(|edge| (i, edge))
        })
        .unwrap();
    assert!(matches!(
        validate_plc(&plc),
        Err(FemError::Geometry(message)) if message.contains(&format!("edge {edge:?} of facet {first}"))
    ));
}

fn append_shell(plc: &mut Plc, shell: &Plc) {
    let vertex_offset = plc.points.len() as u32;
    let polygon_offset = plc.facet_polygon.iter().max().map_or(0, |id| id + 1);
    plc.points.extend_from_slice(&shell.points);
    plc.facet_tris.extend(
        shell
            .facet_tris
            .iter()
            .map(|tri| tri.map(|index| index + vertex_offset)),
    );
    plc.facet_label.extend_from_slice(&shell.facet_label);
    plc.facet_polygon
        .extend(shell.facet_polygon.iter().map(|id| id + polygon_offset));
}

fn tetrahedron(points: [Point3; 4]) -> Plc {
    Plc {
        points: points.to_vec(),
        facet_tris: TET_FACES.map(|face| face.map(|i| i as u32)).into(),
        facet_label: vec![0; 4],
        facet_polygon: (0..4).collect(),
        boundary_names: vec!["shell".into()],
        ..Plc::default()
    }
}

#[test]
fn refuses_intersecting_facets() {
    let mut crossing = plain_box();
    let second = box_stack_plc(
        &[BoxSpec {
            min: [0.5, 0.25, 0.25],
            max: [1.5, 0.75, 0.75],
            region: 0,
        }],
        &region_names()[..1],
        &outer_names(),
    )
    .unwrap();
    crossing.region_seeds = vec![([0.25, 0.5, 0.5], 0)];
    append_shell(&mut crossing, &second);

    let mut point_contact = plain_box();
    append_shell(
        &mut point_contact,
        &tetrahedron([
            [1.0, 0.25, 0.375],
            [2.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
            [2.0, 0.0, 1.0],
        ]),
    );

    // The two closed shells are on opposite sides of z=0 and their bases
    // overlap in that plane, with separate vertices.
    let mut coplanar = tetrahedron([
        [0.0, 0.0, 0.0],
        [4.0, 0.0, 0.0],
        [0.0, 4.0, 0.0],
        [0.0, 0.0, -1.0],
    ]);
    append_shell(
        &mut coplanar,
        &tetrahedron([
            [1.0, 1.0, 0.0],
            [5.0, 1.0, 0.0],
            [1.0, 5.0, 0.0],
            [1.0, 1.0, 1.0],
        ]),
    );
    for (description, plc) in [
        ("crossing boxes", crossing),
        ("point contact", point_contact),
        ("coplanar overlap", coplanar),
    ] {
        assert!(edge_counts(&plc).values().all(|&count| count == 2));
        assert!(
            matches!(
                validate_plc(&plc),
                Err(FemError::Geometry(message)) if message.contains("intersect")
            ),
            "{description} should be a geometry error"
        );
    }

    let mut duplicate = plain_box();
    let [a, b, c] = duplicate.facet_tris[0];
    duplicate.facet_tris.push([c, b, a]);
    duplicate.facet_label.push(duplicate.facet_label[0]);
    duplicate.facet_polygon.push(duplicate.facet_polygon[0]);
    assert!(matches!(
        validate_plc(&duplicate),
        Err(FemError::Geometry(message)) if message.contains("are duplicates")
    ));

    // The first two facets of this folded shell share the edge from point 2 to 3.
    let folded = tetrahedron([
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
    ]);
    assert!(matches!(
        validate_plc(&folded),
        Err(FemError::Geometry(message)) if message.contains("facets 0 and 1 overlap")
    ));

    let mut piercing = plain_box();
    let shared = piercing.facet_tris[0][0];
    let vertex = piercing.points[shared as usize];
    let [a, b, c] = triangle(&piercing, piercing.facet_tris[0]);
    let [x, y, z] = std::array::from_fn(|i| (a[i] + b[i] + c[i]) / 3.0);
    let first_added = piercing.facet_tris.len();
    append_shell(
        &mut piercing,
        &tetrahedron([
            [x + 0.25, vertex[1], 0.5],
            [x - 0.25, y, z],
            [x + 0.25, y, z],
            vertex,
        ]),
    );
    let duplicate_vertex = (piercing.points.len() - 1) as u32;
    piercing.points.pop();
    for index in piercing.facet_tris[first_added..].iter_mut().flatten() {
        if *index == duplicate_vertex {
            *index = shared;
        }
    }
    assert!(edge_counts(&piercing).values().all(|&count| count == 2));
    assert!(matches!(
        validate_plc(&piercing),
        Err(FemError::Geometry(message))
            if message.contains(&format!("facets 0 and {first_added} intersect"))
    ));
}

#[test]
fn refuses_noncoplanar_polygon_group() {
    let mut plc = plain_box();
    let x = plc
        .facet_label
        .iter()
        .position(|&label| label == 0)
        .unwrap();
    let y = plc
        .facet_label
        .iter()
        .position(|&label| label == 2)
        .unwrap();
    plc.facet_label[y] = plc.facet_label[x];
    plc.facet_polygon[y] = plc.facet_polygon[x];
    assert!(matches!(validate_plc(&plc), Err(FemError::Geometry(_))));
}

#[test]
fn refuses_seed_on_facet() {
    let mut plc = plain_box();
    let seed = [0.0, 0.25, 0.375];
    plc.region_seeds[0].0 = seed;
    assert!(matches!(validate_plc(&plc), Err(FemError::Geometry(_))));
    let mut plc = plain_box();
    plc.holes.push(seed);
    assert!(matches!(validate_plc(&plc), Err(FemError::Geometry(_))));
}

#[test]
fn writes_fixture_for_python() {
    let mut dir = TempDir::new();
    let path = dir.0.join("rust-box-stack.npz");
    let plc = box_stack_plc(
        &[unit_box(), touching_insert()],
        &region_names(),
        &outer_names(),
    )
    .unwrap();
    write_plc_npz(&path, &plc).unwrap();
    println!("{}", path.display());
    assert_eq!(read_plc_npz(&path).unwrap(), plc);
    dir.1 = std::env::var_os("METACLAW_FEM_PLC_KEEP_FIXTURE").is_some();
}

#[test]
fn surface_distance_box() {
    let plc = plain_box();
    for axis in 0..3 {
        for (position, distance) in [
            (-0.25, 0.25),
            (0.0, 0.0),
            (0.125, 0.125),
            (1.0, 0.0),
            (1.25, 0.25),
        ] {
            let mut point = [0.5; 3];
            point[axis] = position;
            assert_eq!(surface_distance(&plc, point), distance, "{point:?}");
        }
    }
    assert_eq!(surface_distance(&plc, [0.5; 3]), 0.5);
    assert_eq!(surface_distance(&plc, [-3.0, -4.0, 0.0]), 5.0);
}
