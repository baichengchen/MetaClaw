use super::*;
use edge_hodge::{Cylinder, FreeSegment, inside_cylinder};
use std::{collections::BTreeMap, sync::OnceLock};

fn candidate05() -> Value {
    request(include_str!("../fixtures/viahfss/candidate05.json"))
}

fn v2(input: &mut Value) {
    input["settings"]["edge_correction"] = json!("singular_hodge_v2");
}

fn declaration(compiled: &Compiled) -> &Value {
    &compiled.native["cases"][0]["scene"]["conductor_edges"]
}

fn candidate05_v2() -> &'static Compiled {
    static COMPILED: OnceLock<Compiled> = OnceLock::new();
    COMPILED.get_or_init(|| {
        let mut input = candidate05();
        v2(&mut input);
        compile(&input, 1.)
    })
}

fn candidate05_uncorrected() -> &'static two_port::Problem {
    static PREPARED: OnceLock<two_port::Problem> = OnceLock::new();
    PREPARED.get_or_init(|| construct(&compile(&candidate05(), 1.)))
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() <= 1e-12, "{a} != {b}");
}

#[test]
fn t1_candidate05_cylinder_layers() {
    let compiled = candidate05_v2();
    let edges = declaration(compiled);
    assert_eq!(edges["schema"], "metaclaw.board-conductor-edges/2");
    assert_eq!(edges["method"], edge_hodge::METHOD);
    close(edges["radius_m"].as_f64().unwrap(), 0.0005);
    assert_eq!(
        compiled.native["compiler_version"],
        "metaclaw-layout-em-planar-pec/4"
    );
    assert_eq!(compiled.mesh["metric_rule"], "singular-hodge-board/2");
    assert_eq!(
        compiled.mesh["conductor_edges"]["radius_rule"],
        "thinnest-dielectric/1"
    );
    assert_eq!(compiled.mesh["conductor_edges"]["exclusion"], "cylinders/1");
    let cylinders = edges["exclude_cylinders_m"].as_array().unwrap();
    assert_eq!(cylinders.len(), 2);
    let core = std::f64::consts::SQRT_2 * 0.125 / 0.590_170_299_508_048_1 / 2.;
    for (row, (id, middle)) in cylinders
        .iter()
        .zip([("SignalVia", 0.625), ("GroundVia", core)])
    {
        assert_eq!(row["barrel_id"], id);
        assert_eq!(row["z_m"], json!([0., 0.002]));
        close(row["margin_m"].as_f64().unwrap(), 0.0000625);
        let layers = row["layers"].as_array().unwrap();
        assert_eq!(layers.len(), 5);
        for (i, layer) in layers.iter().enumerate() {
            let rim = if i == 0 || i == 4 { 0.375 } else { middle };
            close(layer["radius_m"].as_f64().unwrap(), (rim + 0.0625) * 1e-3);
            close(layer["z_m"].as_f64().unwrap(), i as f64 * 0.0005);
        }
    }
}

#[test]
fn t2_cylinders_and_radius_match_across_steps_and_levels() {
    let expected = serde_json::to_vec(declaration(candidate05_v2())).unwrap();
    let mut input = candidate05();
    v2(&mut input);
    for factor in [1., 0.5] {
        for step in [0.125, 0.0625] {
            if factor == 1. && step == 0.125 {
                continue;
            }
            input["settings"]["max_cell_mm"] = json!(step);
            let compiled = compile(&input, factor);
            for case in compiled.native["cases"].as_array().unwrap() {
                assert_eq!(
                    serde_json::to_vec(&case["scene"]["conductor_edges"]).unwrap(),
                    expected
                );
            }
        }
    }
}

fn cylinders(compiled: &Compiled) -> Vec<Cylinder> {
    declaration(compiled)["exclude_cylinders_m"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| Cylinder {
            center: serde_json::from_value(row["center_m"].clone()).unwrap(),
            z: serde_json::from_value(row["z_m"].clone()).unwrap(),
            layers: row["layers"]
                .as_array()
                .unwrap()
                .iter()
                .map(|layer| {
                    (
                        layer["z_m"].as_f64().unwrap(),
                        layer["radius_m"].as_f64().unwrap(),
                    )
                })
                .collect(),
        })
        .collect()
}

fn overridden(
    problem: &two_port::Problem,
    compiled: &Compiled,
) -> (BTreeSet<usize>, BTreeSet<usize>) {
    let layout = problem.mesh.layout;
    let overrides = &compiled.native["cases"][0]["scene"]["edge_overrides"];
    let read = |key: &str, electric: bool| {
        overrides[key]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| {
                let [c, x, y, z] = serde_json::from_value::<[i32; 4]>(row.clone()).unwrap();
                if electric {
                    layout.electric_index(c as usize, [x, y, z]).unwrap()
                } else {
                    layout.magnetic_index(c as usize, [x, y, z]).unwrap()
                }
            })
            .collect::<BTreeSet<_>>()
    };
    let mut electric = read("pec_edges", true);
    electric.extend(read("mass_scale_edges", true));
    (electric, read("sh_scale_faces", false))
}

fn segment_endpoints(axes: [&[f64]; 3], s: &FreeSegment) -> [[f64; 3]; 2] {
    let mut nodes = [s.node_u, s.node_v, 0];
    nodes[s.s..].rotate_right(1);
    nodes[s.s] = s.cell_s;
    let low = core::array::from_fn(|a| axes[a][nodes[a]]);
    nodes[s.s] += 1;
    [low, core::array::from_fn(|a| axes[a][nodes[a]])]
}

fn inside_ring(ring: &Value, [x, y]: [f64; 2]) -> bool {
    let ring: Vec<[f64; 2]> = serde_json::from_value(ring.clone()).unwrap();
    ring.iter()
        .zip(ring.iter().cycle().skip(1))
        .fold(false, |inside, (&[x0, y0], &[x1, y1])| {
            inside ^ ((y0 > y) != (y1 > y) && x < (x1 - x0) * (y - y0) / (y1 - y0) + x0)
        })
}

fn polygon_counts(
    reference: &two_port::Problem,
    input: &Value,
    windows: &[Cylinder],
    compiled: &Compiled,
) {
    let mesh = &reference.mesh;
    let axes = mesh.axes.each_ref().map(Vec::as_slice);
    let grid = EdgeGrid::new(axes, mesh.layout).unwrap();
    let mut counts = BTreeMap::new();
    let mut admitted = 0;
    let parallel_edges = [(0., 0.325), (0., -0.325), (2., 0.475), (2., -0.475)];
    let mut traces: [Vec<[f64; 2]>; 4] = Default::default();
    let polygons = input["polygons"].as_array().unwrap();
    for poly in polygons {
        counts.insert(poly["id"].as_str().unwrap(), 0);
    }
    for segment in edge_hodge::free_edges(&grid, &mesh.pec) {
        let [lo, hi] = segment_endpoints(axes, &segment);
        let midpoint = core::array::from_fn(|a| (lo[a] + hi[a]) / 2.);
        if windows.iter().any(|c| inside_cylinder(midpoint, c)) {
            continue;
        }
        let factors = edge_hodge::segment_factors(
            &grid,
            std::slice::from_ref(&segment),
            |t, g| Ok(grid.eps_relative(&mesh.mass, t, g).unwrap()),
            declaration(compiled)["radius_m"].as_f64().unwrap(),
            edge_hodge::PLANAR_TOLERANCE,
        )
        .unwrap();
        if factors.nonplanar != 0 {
            continue;
        }
        admitted += 1;
        let mut mm = midpoint.map(|m| m * 1e3);
        if segment.s == 0 && segment.t == 2 {
            for ((z, y), intervals) in parallel_edges.iter().zip(&mut traces) {
                if (mm[2] - z).abs() < 1e-9 && (mm[1] - y).abs() < 1e-9 {
                    intervals.push([lo[0] * 1e3, hi[0] * 1e3]);
                }
            }
        }
        // Sample just inside the metal side of the edge to assign its artwork.
        mm[segment.n] -= f64::from(segment.sigma) * 1e-7;
        let owner = polygons
            .iter()
            .find(|poly| {
                let index: usize = poly["layer_id"].as_str().unwrap()[1..].parse().unwrap();
                let xy = [mm[0], mm[1]];
                segment.t == 2
                    && (mm[2] - index as f64 * 0.5).abs() < 1e-9
                    && inside_ring(&poly["points_mm"], xy)
                    && !poly["holes_mm"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .any(|hole| inside_ring(hole, xy))
            })
            .map_or("via or override perimeter", |poly| {
                poly["id"].as_str().unwrap()
            });
        *counts.entry(owner).or_default() += 1;
    }
    println!("T4 polygon counts {counts:?}");
    assert_eq!(
        compiled.mesh["conductor_edges"]["admitted_segments"],
        json!(admitted)
    );
    for (index, intervals) in traces.iter_mut().enumerate() {
        intervals.sort_by(|a, b| a[0].total_cmp(&b[0]));
        let mut merged: Vec<[f64; 2]> = Vec::new();
        for &[lo, hi] in intervals.iter() {
            if let Some(last) = merged.last_mut().filter(|last| lo <= last[1] + 1e-9) {
                last[1] = last[1].max(hi);
            } else {
                merged.push([lo, hi]);
            }
        }
        println!(
            "T4 edge {index} intervals in mm {merged:?}, segments={}",
            intervals.len()
        );
        if index < 2 {
            assert!(
                merged
                    .iter()
                    .any(|range| range[0] <= 0.45 && (range[1] - 2.25).abs() < 1e-9)
            );
        } else {
            assert!(
                merged
                    .iter()
                    .any(|range| (range[0] + 2.25).abs() < 1e-9 && range[1] >= -0.45)
            );
        }
    }
}

#[test]
fn t3_candidate05_preserves_protected_entities() {
    let compiled = candidate05_v2();
    let reference = candidate05_uncorrected();
    let fixed = construct(compiled);
    let windows = cylinders(compiled);
    let (protected_e, protected_h) = overridden(reference, compiled);
    let ports: Vec<_> = reference
        .ports
        .iter()
        .flat_map(|port| port.indices.iter().copied())
        .collect();
    let radius = declaration(compiled)["radius_m"].as_f64().unwrap();
    let factors = edge_hodge::correction_excluding_cylinders(
        &reference.mesh,
        radius,
        &ports,
        &windows,
        &protected_e,
        &protected_h,
    )
    .unwrap();
    assert!(factors.audit.excluded_segments > 0);
    assert!(factors.audit.excluded_entities > 0);
    assert_eq!(reference.mesh.axes, fixed.mesh.axes);
    for (electric, mut expected, actual, indices, gamma, protected) in [
        (
            true,
            reference.mesh.mass.clone(),
            &fixed.mesh.mass,
            &factors.electric_index,
            &factors.electric_gamma,
            protected_e,
        ),
        (
            false,
            reference.mesh.sh.clone(),
            &fixed.mesh.sh,
            &factors.magnetic_index,
            &factors.magnetic_gamma,
            protected_h,
        ),
    ] {
        assert!(!indices.is_empty());
        for (&index, &g) in indices.iter().zip(gamma) {
            let (component, p) = reference.mesh.layout.decode(index, electric);
            let midpoint = core::array::from_fn(|a| {
                let axis = &reference.mesh.axes[a];
                if (component == a) == electric {
                    (axis[p[a]] + axis[p[a] + 1]) / 2.
                } else {
                    axis[p[a] + usize::from(electric)]
                }
            });
            assert!(!protected.contains(&index));
            assert!(!windows.iter().any(|c| inside_cylinder(midpoint, c)));
            assert!(!electric || !ports.contains(&index));
            expected[index] *= if electric { g } else { g.sqrt() };
        }
        assert!(
            expected
                .iter()
                .zip(actual)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }
}

#[test]
fn t4_candidate05_admits_trace_edges_and_reports_polygons() {
    let compiled = candidate05_v2();
    polygon_counts(
        candidate05_uncorrected(),
        &candidate05(),
        &cylinders(compiled),
        compiled,
    );
}

#[test]
#[ignore = "requires phase 1 byte records produced before updating the worker"]
fn t5_phase1_lowering_bytes() {
    let root = std::env::var_os("VIAHFSS_PHASE1_BASELINE").unwrap();
    for (name, request) in [("line05", line05()), ("candidate05", candidate05())] {
        for mode in ["absent", "v1"] {
            let mut input = request.clone();
            if mode == "v1" {
                enable(&mut input);
            }
            let compiled = compile(&input, 1.);
            let path = std::path::Path::new(&root).join(format!("{name}-{mode}.json"));
            let expected = std::fs::read(path).unwrap();
            let actual =
                serde_json::to_vec(&json!({"native":compiled.native,"mesh":compiled.mesh}))
                    .unwrap();
            assert!(
                actual == expected,
                "{name} {mode} differs from the phase 1 records"
            );
        }
    }
}

#[test]
fn t6_line05_v2_factors_equal_v1() {
    let mut input = line05();
    enable(&mut input);
    let old = compile(&input, 1.);
    v2(&mut input);
    let new = compile(&input, 1.);
    assert_eq!(declaration(&new)["exclude_cylinders_m"], json!([]));
    let old_problem = construct(&old);
    let new_problem = construct(&new);
    for (a, b) in [
        (&old_problem.mesh.mass, &new_problem.mesh.mass),
        (&old_problem.mesh.ie, &new_problem.mesh.ie),
        (&old_problem.mesh.sh, &new_problem.mesh.sh),
    ] {
        assert_eq!(a.len(), b.len());
        assert!(a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits()));
    }
    let reference = construct(&compile(&line05(), 1.));
    let ports: Vec<_> = reference
        .ports
        .iter()
        .flat_map(|port| port.indices.iter().copied())
        .collect();
    let boxes = BTreeSet::new();
    let old_factors =
        edge_hodge::correction_excluding(&reference.mesh, 0.0005, &ports, &[], &boxes, &boxes)
            .unwrap();
    let new_factors = edge_hodge::correction_excluding_cylinders(
        &reference.mesh,
        0.0005,
        &ports,
        &[],
        &boxes,
        &boxes,
    )
    .unwrap();
    assert_eq!(old_factors, new_factors);
}

#[test]
fn t7_nearest_layer_radius_and_span_tolerance() {
    let cylinder = Cylinder {
        center: [1., 2.],
        z: [0., 2.],
        layers: vec![(0., 0.125), (2., 0.25)],
    };
    assert!(inside_cylinder([1.125, 2., 0.], &cylinder));
    assert!(inside_cylinder([1.125 + 0.5e-12, 2., 0.], &cylinder));
    assert!(!inside_cylinder([1.125 + 2e-12, 2., 0.], &cylinder));
    assert!(!inside_cylinder([1.2, 2., 0.9], &cylinder));
    assert!(!inside_cylinder([1.2, 2., 1.], &cylinder));
    assert!(inside_cylinder([1.2, 2., 1.1], &cylinder));
    assert!(inside_cylinder([1., 2., -0.5e-12], &cylinder));
    assert!(!inside_cylinder([1., 2., -2e-12], &cylinder));
    assert!(!inside_cylinder([1., 2., 2. + 2e-12], &cylinder));
}

#[test]
fn candidate_audits_and_copper_quarter_z_grading() {
    for (name, mut input) in [
        ("candidate05", candidate05()),
        (
            "candidate08",
            request(include_str!("../fixtures/viahfss/candidate08.json")),
        ),
    ] {
        v2(&mut input);
        input["settings"]["max_cell_mm"] = json!(0.125);
        let plain = if name == "candidate05" {
            candidate05_v2()
        } else {
            &compile(&input, 1.)
        };
        input["settings"]["z_layer_grading"] = json!("copper_quarter_v1");
        let graded = compile(&input, 1.);
        for (variant, compiled) in [("plain", plain), ("graded", &graded)] {
            println!(
                "P2_AUDIT {name} {variant} {}",
                json!({
                    "cells":compiled.mesh["cells"],"cells_xyz":compiled.mesh["cells_xyz"],
                    "correction":compiled.mesh["conductor_edges"],"geometry":declaration(compiled),
                    "mesh_rule":compiled.mesh["mesh_rule"],
                    "neighbor_ratio":compiled.mesh["largest_interior_neighbor_ratio"],
                })
            );
        }
        assert_eq!(plain.mesh["mesh_rule"], "per-interval-graded/1");
        assert_eq!(
            graded.mesh["mesh_rule"],
            "per-interval-graded/1+z-copper-quarter/1"
        );
        assert_eq!(declaration(plain), declaration(&graded));
        assert!(graded.mesh["cells"].as_u64().unwrap() > plain.mesh["cells"].as_u64().unwrap());
        let axis = &graded.native["cases"][0]["scene"]["mesh"]["axes_m"]["z"];
        let nodes: Vec<f64> = serde_json::from_value(axis.clone()).unwrap();
        assert_eq!(graded.mesh["cells_xyz"][2], json!(nodes.len() - 1));
        let widths: Vec<_> = nodes.windows(2).map(|p| p[1] - p[0]).collect();
        assert!(
            widths
                .windows(2)
                .all(|w| w[0].max(w[1]) / w[0].min(w[1]) <= 1.5 + 1e-12)
        );
        if name == "candidate05" {
            for layer in [0., 0.5, 1., 1.5, 2.] {
                for offset in [-0.078125, -0.03125, 0.03125, 0.078125] {
                    let expected = (layer + offset) * 1e-3;
                    assert!(nodes.iter().any(|x| (x - expected).abs() < 1e-12));
                }
            }
        }
    }
}
