//! Closed-form invariants of metaclaw_lens::planar_geometry.
//!
//! Midpoint ordering, cell mapping and area; parent-cell circle membership;
//! named-frame goals and region weights; observation planes and explicit
//! points; the conjugate-phase seed against its closed form, mirror symmetry,
//! tangent fallback, null illumination and reflective wrong-side refusals;
//! bound and reference refusals. Differential comparison against the Python
//! reference is run separately by the coordinator through
//! examples/geometry_oracle.rs.
use metaclaw_lens::planar_geometry::{
    goal_direction, goal_points, lens_grid, observation_points, phase_seed,
};
use metaclaw_lens::planar_weights::C0;
use serde_json::{Value, json};
use std::f64::consts::PI;

/// 63 GHz reference frequency of the default scene.
const F: f64 = 63e9;

fn pose(rotation: [f64; 3], position: [f64; 3]) -> Value {
    json!({"position_m": position, "rotation_deg": rotation})
}

fn lens(id: &str, shape: &str, grid: [i64; 2], size: [f64; 2], transform: Value) -> Value {
    json!({
        "id": id, "applies_to": "tx", "interaction": "transmissive", "shape": shape,
        "transform": transform, "size_m": size, "grid_shape": grid, "phase_offset_rad": 0.0
    })
}

/// One physical element at the world origin facing +z.
fn source(model: &str, polarization: [f64; 3]) -> Value {
    json!({
        "kind": "single", "counts": [1, 1], "pitch_m": [0.0025, 0.0025],
        "transform": pose([0.0; 3], [0.0; 3]), "polarization": polarization,
        "element_model": model, "elements": [], "response": [1, 0], "frequency_response": []
    })
}

fn excitation() -> Value {
    json!({
        "kind": "broadside", "direction": [0, 0, 1], "focus_m": [0, 0, 0.23], "weights": [],
        "phase_model": "fixed_phase", "phase_bits": 0, "taper": "uniform", "coherence": "coherent"
    })
}

fn goal(kind: &str, points: &[[f64; 3]], weights: &[f64]) -> Value {
    json!({
        "kind": kind, "reference": "world", "points_m": points, "weights": weights,
        "direction": [0, 0, 1], "radius_m": 0.01
    })
}

fn beam(goal: Value) -> Value {
    json!({"id": "beam-1", "weight": 1.0, "tx": excitation(), "rx": excitation(), "goal": goal})
}

fn observation(plane: &str, grid: [i64; 2], offset: f64) -> Value {
    json!({
        "origin_m": [0.01, 0.02, 0.03], "range_m": [0.02, 0.5], "lateral_m": [-0.08, 0.08],
        "plane": plane, "offset_m": offset, "grid_shape": grid, "points_m": []
    })
}

fn scene(aperture: &Value, lenses: Vec<Value>, beams: Vec<Value>) -> Value {
    json!({
        "reference_frequency_Hz": F, "tx": aperture, "rx": aperture, "lenses": lenses,
        "beams": beams, "observation": observation("xz", [41, 61], 0.0)
    })
}

fn vclose(a: [f64; 3], b: [f64; 3], tol: f64) -> bool {
    a.iter().zip(b).all(|(&x, y)| (x - y).abs() <= tol)
}

fn norm(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| a[i] - b[i])
}

/// Principal value of an angle in (-pi, pi].
fn wrap(x: f64) -> f64 {
    let y = x.rem_euclid(2.0 * PI);
    if y > PI { y - 2.0 * PI } else { y }
}

fn message<T: std::fmt::Debug>(result: Result<T, metaclaw_contracts::ApiError>) -> String {
    match result {
        Ok(value) => panic!("expected a refusal, got {value:?}"),
        Err(error) => error.message,
    }
}

// ------------------------------------------------------------------ lens grid

#[test]
fn rectangle_midpoints_enumerate_y_major_with_exact_cells_and_area() {
    let flat = lens(
        "L",
        "rectangle",
        [2, 3],
        [0.04, 0.06],
        pose([0.0; 3], [0.0; 3]),
    );
    let grid = lens_grid(&flat, 1).unwrap();
    let xs = [-0.01, 0.01];
    let ys = [-0.02, 0.0, 0.02];
    assert_eq!(grid.points.len(), 6);
    for (n, &point) in grid.points.iter().enumerate() {
        let expected = [xs[n % 2], ys[n / 2], 0.0];
        assert!(
            vclose(point, expected, 1e-15),
            "sample {n}: {point:?} vs {expected:?}"
        );
    }
    assert_eq!(grid.cells, vec![0, 1, 2, 3, 4, 5]);
    assert_eq!(grid.active, vec![true; 6]);
    assert!((grid.area - 0.04 * 0.06 / 6.0).abs() <= 1e-18);

    // Order 2 keeps every sub-sample at its own midpoint and maps it to the parent cell.
    let strip = lens(
        "L",
        "rectangle",
        [2, 1],
        [0.04, 0.01],
        pose([0.0; 3], [0.0; 3]),
    );
    let fine = lens_grid(&strip, 2).unwrap();
    assert_eq!(fine.cells, vec![0, 0, 1, 1, 0, 0, 1, 1]);
    assert_eq!(fine.active.len(), 8);
    assert!(vclose(fine.points[2], [0.005, -0.0025, 0.0], 1e-15));
    assert!(vclose(fine.points[5], [-0.005, 0.0025, 0.0], 1e-15));
    assert!((fine.area - 0.04 * 0.01 / 8.0).abs() <= 1e-18);

    // The pose maps local (x, y, 0) through Rz(90 deg) then the translation.
    let posed = lens(
        "L",
        "rectangle",
        [2, 3],
        [0.04, 0.06],
        pose([0.0, 0.0, 90.0], [0.1, 0.2, 0.3]),
    );
    let placed = lens_grid(&posed, 1).unwrap();
    assert!(
        vclose(placed.points[0], [0.02 + 0.1, -0.01 + 0.2, 0.3], 1e-12),
        "{:?}",
        placed.points[0]
    );
    assert!(
        vclose(placed.points[5], [-0.02 + 0.1, 0.01 + 0.2, 0.3], 1e-12),
        "{:?}",
        placed.points[5]
    );
}

#[test]
fn circle_membership_follows_parent_cell_centres_for_every_subsample() {
    let disk = lens(
        "L",
        "circle",
        [4, 4],
        [0.04, 0.04],
        pose([0.0; 3], [0.0; 3]),
    );
    let coarse = lens_grid(&disk, 1).unwrap();
    let corner = |i: usize, j: usize| (i == 0 || i == 3) && (j == 0 || j == 3);
    assert_eq!(coarse.active.len(), 16);
    for j in 0..4 {
        for i in 0..4 {
            assert_eq!(coarse.active[j * 4 + i], !corner(i, j), "cell ({i}, {j})");
        }
    }
    assert_eq!(coarse.points.len(), 12);
    assert_eq!(
        coarse.cells,
        (0..16)
            .filter(|n| !corner(n % 4, n / 4))
            .collect::<Vec<_>>()
    );

    let fine = lens_grid(&disk, 3).unwrap();
    assert_eq!(fine.active.len(), 144);
    assert_eq!(fine.points.len(), 108);
    for j in 0..12 {
        for i in 0..12 {
            assert_eq!(
                fine.active[j * 12 + i],
                coarse.active[(j / 3) * 4 + i / 3],
                "sample ({i}, {j})"
            );
        }
    }
    // Sub-sample (2, 2) lies geometrically inside the disk but its parent corner cell does not.
    assert!(!fine.active[2 * 12 + 2]);
    for cell in coarse.cells.iter() {
        assert_eq!(fine.cells.iter().filter(|&&c| c == *cell).count(), 9);
    }
    assert!((fine.area - 0.04 * 0.04 / 144.0).abs() <= 1e-19);
}

// ---------------------------------------------------------------------- goals

#[test]
fn region_goals_expand_nine_offsets_and_named_frames_rotate_points_and_directions() {
    let frame = lens(
        "L",
        "rectangle",
        [4, 4],
        [0.04, 0.04],
        pose([0.0, 0.0, 90.0], [0.1, 0.0, 0.03]),
    );
    let aperture = source("isotropic_scalar", [1.0, 0.0, 0.0]);
    let spec = scene(&aperture, vec![frame], vec![]);
    let mut region = goal("region", &[[0.02, 0.0, 0.2]], &[2.0]);
    region["reference"] = json!("L");
    region["radius_m"] = json!(0.03);
    let goals = goal_points(&spec, &beam(region)).unwrap();
    assert_eq!(goals.points.len(), 9);
    assert_eq!(goals.weights.len(), 9);
    // Local offsets {-0.02, 0, 0.02}^2 with y outer, x inner; Rz(90) maps (x, y, z) to (-y, x, z).
    let local = |n: usize| {
        let steps = [-0.02, 0.0, 0.02];
        [0.02 + steps[n % 3], steps[n / 3], 0.2]
    };
    for n in 0..9 {
        let [x, y, z] = local(n);
        let expected = [-y + 0.1, x, z + 0.03];
        assert!(
            vclose(goals.points[n], expected, 1e-12),
            "sample {n}: {:?} vs {expected:?}",
            goals.points[n]
        );
        assert!((goals.weights[n] - 1.0 / 9.0).abs() <= 1e-15);
    }

    let two = goal_points(
        &spec,
        &beam(goal(
            "region",
            &[[0.0, 0.0, 0.2], [0.01, 0.0, 0.2]],
            &[1.0, 3.0],
        )),
    )
    .unwrap();
    assert_eq!(two.points.len(), 18);
    assert!(
        two.weights[..9]
            .iter()
            .all(|&w| (w - 1.0 / 36.0).abs() <= 1e-15)
    );
    assert!(
        two.weights[9..]
            .iter()
            .all(|&w| (w - 3.0 / 36.0).abs() <= 1e-15)
    );
    assert!((two.weights.iter().sum::<f64>() - 1.0).abs() <= 1e-15);

    let focus = goal_points(
        &spec,
        &beam(goal(
            "multi_focus",
            &[[0.0, 0.0, 0.2], [0.01, 0.0, 0.2]],
            &[1.0, 3.0],
        )),
    )
    .unwrap();
    assert_eq!(focus.weights, vec![0.25, 0.75]);
    assert_eq!(focus.points, vec![[0.0, 0.0, 0.2], [0.01, 0.0, 0.2]]);

    // Directional goals: one probe at origin + direction * range_max with unit weight.
    let mut collimation = goal("collimation", &[[0.0, 0.0, 0.25]], &[1.0]);
    collimation["direction"] = json!([1, 0, 0]);
    let world = goal_points(&spec, &beam(collimation.clone())).unwrap();
    assert_eq!(world.weights, vec![1.0]);
    assert!(vclose(world.points[0], [0.01 + 0.5, 0.02, 0.03], 1e-15));
    assert!(vclose(
        goal_direction(&spec, &beam(collimation.clone())).unwrap(),
        [1.0, 0.0, 0.0],
        0.0
    ));
    collimation["reference"] = json!("L");
    assert!(vclose(
        goal_direction(&spec, &beam(collimation.clone())).unwrap(),
        [0.0, 1.0, 0.0],
        1e-12
    ));
    let framed = goal_points(&spec, &beam(collimation)).unwrap();
    assert!(
        vclose(framed.points[0], [0.1, 0.5, 0.03], 1e-12),
        "{:?}",
        framed.points[0]
    );
}

// ---------------------------------------------------------------- observation

#[test]
fn observation_grids_span_each_plane_and_explicit_points_pass_through() {
    let mut spec = json!({"observation": observation("xz", [3, 2], 0.005)});
    let xz = observation_points(&spec).unwrap();
    assert_eq!(xz.shape, [3, 2]);
    assert_eq!(xz.points.len(), 6);
    let lateral = [-0.08 + 0.01, 0.01, 0.08 + 0.01];
    let range = [0.02 + 0.03, 0.5 + 0.03];
    for (n, &point) in xz.points.iter().enumerate() {
        let expected = [lateral[n % 3], 0.005 + 0.02, range[n / 3]];
        assert!(
            vclose(point, expected, 1e-15),
            "xz {n}: {point:?} vs {expected:?}"
        );
    }

    spec["observation"]["plane"] = json!("xy");
    let xy = observation_points(&spec).unwrap();
    let vertical = [-0.08 + 0.02, 0.08 + 0.02];
    for (n, &point) in xy.points.iter().enumerate() {
        let expected = [lateral[n % 3], vertical[n / 3], 0.005 + 0.03];
        assert!(
            vclose(point, expected, 1e-15),
            "xy {n}: {point:?} vs {expected:?}"
        );
    }

    spec["observation"]["plane"] = json!("yz");
    let yz = observation_points(&spec).unwrap();
    let lateral_y = [-0.08 + 0.02, 0.02, 0.08 + 0.02];
    for (n, &point) in yz.points.iter().enumerate() {
        let expected = [0.005 + 0.01, lateral_y[n % 3], range[n / 3]];
        assert!(
            vclose(point, expected, 1e-15),
            "yz {n}: {point:?} vs {expected:?}"
        );
    }

    // Interior linspace samples are i * step + start; endpoints are exact.
    spec["observation"]["plane"] = json!("xz");
    spec["observation"]["origin_m"] = json!([0, 0, 0]);
    spec["observation"]["grid_shape"] = json!([5, 2]);
    let fine = observation_points(&spec).unwrap();
    assert_eq!(fine.shape, [5, 2]);
    let xs: Vec<f64> = fine.points[..5].iter().map(|p| p[0]).collect();
    assert_eq!(xs[0], -0.08);
    assert_eq!(xs[4], 0.08);
    assert!(
        xs.windows(2).all(|w| (w[1] - w[0] - 0.04).abs() <= 1e-15),
        "{xs:?}"
    );

    // Explicit points are returned as declared, without the origin, as [n, 1].
    spec["observation"]["points_m"] = json!([[1, 2, 3], [4, 5, 6]]);
    let explicit = observation_points(&spec).unwrap();
    assert_eq!(explicit.shape, [2, 1]);
    assert_eq!(explicit.points, vec![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]);
}

// ----------------------------------------------------------------- phase seed

#[test]
fn phase_seed_matches_the_conjugate_closed_form_and_is_mirror_symmetric() {
    let focus = [0.0, 0.0, 0.23];
    let sheet = lens(
        "L",
        "rectangle",
        [8, 8],
        [0.04, 0.04],
        pose([0.0; 3], [0.0, 0.0, 0.03]),
    );
    let x_pol = source("isotropic_scalar", [1.0, 0.0, 0.0]);
    let spec = scene(
        &x_pol,
        vec![sheet.clone()],
        vec![beam(goal("finite_focus", &[focus], &[1.0]))],
    );
    let phase = phase_seed(&spec, &sheet).unwrap();
    assert_eq!(phase.len(), 64);
    let grid = lens_grid(&sheet, 1).unwrap();
    let k = 2.0 * PI * F / C0;
    // A point source at the origin gives E_x = exp(-j k r) / r, so the conjugate
    // target exp(j (k R_focus - angle(E_x))) has phase k (R_focus + r) modulo 2 pi.
    for (&cell, &point) in grid.cells.iter().zip(&grid.points) {
        let expected = wrap(k * (norm(sub(focus, point)) + norm(point)));
        let error = wrap(phase[cell] - expected).abs();
        assert!(
            error <= 1e-8,
            "cell {cell}: {} vs {expected} (error {error})",
            phase[cell]
        );
    }
    for j in 0..8 {
        for i in 0..8 {
            let here = phase[j * 8 + i];
            assert!(
                wrap(here - phase[j * 8 + (7 - i)]).abs() <= 1e-9,
                "x mirror ({i}, {j})"
            );
            assert!(
                wrap(here - phase[(7 - j) * 8 + i]).abs() <= 1e-9,
                "y mirror ({i}, {j})"
            );
        }
    }

    // A y-polarized source has an exactly null local-x component; the local-y
    // tangent carries the same phase, so the seed is unchanged.
    let y_pol = source("isotropic_scalar", [0.0, 1.0, 0.0]);
    let fallback = phase_seed(
        &scene(
            &y_pol,
            vec![sheet.clone()],
            vec![beam(goal("finite_focus", &[focus], &[1.0]))],
        ),
        &sheet,
    )
    .unwrap();
    assert!(
        phase
            .iter()
            .zip(&fallback)
            .all(|(&a, &b)| (a - b).abs() <= 1e-12)
    );

    // Two identical beams double every phasor without moving its angle; the
    // phase offset is added after the angle, without wrapping.
    let pair = scene(
        &x_pol,
        vec![sheet.clone()],
        vec![beam(goal("finite_focus", &[focus], &[1.0])); 2],
    );
    let doubled = phase_seed(&pair, &sheet).unwrap();
    assert!(
        phase
            .iter()
            .zip(&doubled)
            .all(|(&a, &b)| (a - b).abs() <= 1e-12)
    );
    let mut shifted = sheet.clone();
    shifted["phase_offset_rad"] = json!(0.3);
    let offset = phase_seed(&spec, &shifted).unwrap();
    assert!(phase.iter().zip(&offset).all(|(&a, &b)| b == a + 0.3));

    // Multi-goal targets are sqrt-weighted sums of the per-goal spherical targets.
    let second = [0.01, 0.0, 0.23];
    let multi = scene(
        &x_pol,
        vec![sheet.clone()],
        vec![beam(goal("multi_focus", &[focus, second], &[1.0, 3.0]))],
    );
    let seeded = phase_seed(&multi, &sheet).unwrap();
    for (&cell, &point) in grid.cells.iter().zip(&grid.points) {
        let r = norm(point);
        let term = |g: [f64; 3], w: f64| {
            let theta = k * (norm(sub(g, point)) + r);
            (w.sqrt() * theta.cos(), w.sqrt() * theta.sin())
        };
        let (a, b) = (term(focus, 0.25), term(second, 0.75));
        let expected = (a.1 + b.1).atan2(a.0 + b.0);
        assert!(
            wrap(seeded[cell] - expected).abs() <= 1e-8,
            "cell {cell}: {} vs {expected}",
            seeded[cell]
        );
    }
}

#[test]
fn null_illumination_leaves_only_the_phase_offset() {
    // A cosine element facing +z radiates nothing into z < 0: every tangential
    // scalar is exactly zero, no cell is active and the seed is the offset alone.
    let mut behind = lens(
        "L",
        "rectangle",
        [4, 4],
        [0.04, 0.04],
        pose([0.0; 3], [0.0, 0.0, -0.03]),
    );
    behind["phase_offset_rad"] = json!(0.5);
    let aperture = source("cosine", [1.0, 0.0, 0.0]);
    let spec = scene(
        &aperture,
        vec![behind.clone()],
        vec![beam(goal("finite_focus", &[[0.0, 0.0, -0.23]], &[1.0]))],
    );
    let phase = phase_seed(&spec, &behind).unwrap();
    assert_eq!(phase, vec![0.5; 16]);
}

#[test]
fn reflective_lens_refuses_transmission_side_goals_and_directions() {
    let mut mirror = lens(
        "M",
        "rectangle",
        [4, 4],
        [0.04, 0.04],
        pose([0.0; 3], [0.0, 0.0, 0.1]),
    );
    mirror["interaction"] = json!("reflective");
    mirror["applies_to"] = json!("both");
    let aperture = source("isotropic_scalar", [1.0, 0.0, 0.0]);
    let seed = |g: Value| {
        phase_seed(
            &scene(&aperture, vec![mirror.clone()], vec![beam(g)]),
            &mirror,
        )
    };

    let wrong = message(seed(goal("finite_focus", &[[0.0, 0.0, 0.23]], &[1.0])));
    assert!(wrong.contains("source side"), "{wrong}");
    let on_plane = message(seed(goal("finite_focus", &[[0.05, 0.0, 0.1]], &[1.0])));
    assert!(on_plane.contains("source side"), "{on_plane}");
    let mixed = message(seed(goal(
        "multi_focus",
        &[[0.05, 0.0, 0.05], [0.0, 0.0, 0.2]],
        &[1.0, 1.0],
    )));
    assert!(mixed.contains("source side"), "{mixed}");
    assert_eq!(
        seed(goal("finite_focus", &[[0.05, 0.0, 0.05]], &[1.0]))
            .unwrap()
            .len(),
        16
    );

    let mut forward = goal("collimation", &[[0.0, 0.0, 0.25]], &[1.0]);
    forward["direction"] = json!([0, 0, 1]);
    let refused = message(seed(forward.clone()));
    assert!(refused.contains("collimate back"), "{refused}");
    forward["direction"] = json!([0, 0, -1]);
    assert_eq!(seed(forward).unwrap().len(), 16);
}

// ------------------------------------------------------------------- refusals

#[test]
fn bounds_orders_and_unknown_references_are_refused_without_panicking() {
    let flat = |grid: [i64; 2], size: Value| {
        let mut l = lens(
            "L",
            "rectangle",
            grid,
            [0.04, 0.04],
            pose([0.0; 3], [0.0; 3]),
        );
        l["size_m"] = size;
        l
    };
    assert!(lens_grid(&flat([65, 1], json!([0.04, 0.04])), 1).is_err());
    assert!(lens_grid(&flat([0, 4], json!([0.04, 0.04])), 1).is_err());
    assert!(lens_grid(&flat([4, 4], json!([0.04, 0.04])), 0).is_err());
    assert!(lens_grid(&flat([4, 4], json!([0.04, 0.04])), 9).is_err());
    assert!(lens_grid(&flat([4, 4], json!([0.0, 0.04])), 1).is_err());
    assert!(lens_grid(&flat([4, 4], json!([f64::NAN, 0.04])), 1).is_err());
    let mut odd = flat([4, 4], json!([0.04, 0.04]));
    odd["shape"] = json!("hexagon");
    assert!(lens_grid(&odd, 1).is_err());
    let largest = lens_grid(&flat([64, 64], json!([0.4, 0.4])), 8).unwrap();
    assert_eq!(largest.points.len(), 262_144);
    assert_eq!(largest.active.len(), 262_144);
    assert!((largest.area - 0.4 * 0.4 / 262_144.0).abs() <= 1e-21);

    let obs = |grid: [i64; 2]| json!({"observation": observation("xz", grid, 0.0)});
    assert!(observation_points(&obs([401, 401])).is_err());
    assert!(observation_points(&obs([224, 224])).is_err());
    assert_eq!(
        observation_points(&obs([223, 224])).unwrap().shape,
        [223, 224]
    );
    assert!(observation_points(&obs([1, 10])).is_err());
    let mut plane = obs([3, 3]);
    plane["observation"]["plane"] = json!("zz");
    assert!(observation_points(&plane).is_err());
    let mut explicit = obs([3, 3]);
    explicit["observation"]["points_m"] = json!(vec![[0.0, 0.0, 1.0]; 50_001]);
    assert!(observation_points(&explicit).is_err());
    explicit["observation"]["points_m"] = json!(vec![[0.0, 0.0, 1.0]; 50_000]);
    assert_eq!(observation_points(&explicit).unwrap().shape, [50_000, 1]);

    let sheet = lens(
        "L",
        "rectangle",
        [4, 4],
        [0.04, 0.04],
        pose([0.0; 3], [0.0, 0.0, 0.03]),
    );
    let aperture = source("isotropic_scalar", [1.0, 0.0, 0.0]);
    let spec = scene(
        &aperture,
        vec![sheet.clone()],
        vec![beam(goal("finite_focus", &[[0.0, 0.0, 0.23]], &[1.0]))],
    );
    let mut ghost = goal("finite_focus", &[[0.0, 0.0, 0.23]], &[1.0]);
    ghost["reference"] = json!("ghost");
    assert!(message(goal_points(&spec, &beam(ghost.clone()))).contains("ghost"));
    assert!(goal_direction(&spec, &beam(ghost.clone())).is_err());
    assert!(
        phase_seed(
            &scene(&aperture, vec![sheet.clone()], vec![beam(ghost)]),
            &sheet
        )
        .is_err()
    );
    assert!(
        goal_points(
            &spec,
            &beam(goal("finite_focus", &[[0.0, 0.0, 0.23]; 33], &[1.0; 33]))
        )
        .is_err()
    );
    assert!(
        goal_points(
            &spec,
            &beam(goal("finite_focus", &[[0.0, 0.0, 0.23]], &[0.0]))
        )
        .is_err()
    );
    assert!(goal_points(&spec, &beam(goal("unknown", &[[0.0, 0.0, 0.23]], &[1.0]))).is_err());

    let many = scene(
        &aperture,
        vec![sheet.clone()],
        vec![beam(goal("finite_focus", &[[0.0, 0.0, 0.23]], &[1.0])); 17],
    );
    assert!(phase_seed(&many, &sheet).is_err());
    let mut everywhere = sheet.clone();
    everywhere["applies_to"] = json!("all");
    assert!(phase_seed(&spec, &everywhere).is_err());
    let single = lens(
        "L",
        "rectangle",
        [1, 1],
        [0.01, 0.01],
        pose([0.0; 3], [0.0, 0.0, 0.03]),
    );
    let coincident = scene(
        &aperture,
        vec![single.clone()],
        vec![beam(goal("finite_focus", &[[0.0, 0.0, 0.03]], &[1.0]))],
    );
    assert!(message(phase_seed(&coincident, &single)).contains("synthesis sample"));
}
