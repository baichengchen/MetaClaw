//! Analytical invariants of metaclaw_lens::planar_weights.
//!
//! These tests check closed-form expectations only (rotation algebra,
//! progressive steering phase, frequency squint versus true time delay,
//! receive conjugation, taper and quantization formulas, refusal of malformed,
//! nonfinite or oversize input). Differential comparison against the Python
//! reference is run separately by the coordinator.
use metaclaw_lens::planar_weights::{
    C0, aperture_elements, excitation_weights, local_elements, rotation_matrix, transform_points,
};
use num_complex::Complex64;
use serde_json::{Value, json};
use std::f64::consts::PI;

const TOL: f64 = 1e-12;

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol
}

fn cclose(a: Complex64, b: Complex64, tol: f64) -> bool {
    (a - b).norm() <= tol
}

fn apply(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2])
}

fn matmul(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    std::array::from_fn(|i| {
        std::array::from_fn(|j| a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j])
    })
}

fn pose(rotation: [f64; 3], position: [f64; 3]) -> Value {
    json!({"position_m": position, "rotation_deg": rotation})
}

fn lattice(
    kind: &str,
    counts: [i64; 2],
    pitch: [f64; 2],
    rotation: [f64; 3],
    position: [f64; 3],
) -> Value {
    json!({"kind": kind, "counts": counts, "pitch_m": pitch, "transform": pose(rotation, position)})
}

fn custom(points: &[[f64; 3]]) -> Value {
    let elements: Vec<Value> = points.iter().map(|p| json!({"position_m": p})).collect();
    json!({"kind": "custom", "elements": elements, "transform": pose([0.0; 3], [0.0; 3])})
}

fn state(kind: &str, phase_model: &str) -> Value {
    json!({
        "kind": kind,
        "direction": [0.0, 0.0, 1.0],
        "focus_m": [0.0, 0.0, 0.23],
        "phase_model": phase_model,
        "phase_bits": 0,
        "taper": "uniform"
    })
}

fn steer(direction: [f64; 3], phase_model: &str) -> Value {
    let mut s = state("steer", phase_model);
    s["direction"] = json!(direction);
    s
}

fn wavenumber(frequency: f64) -> f64 {
    2.0 * PI * frequency / C0
}

// ---------------------------------------------------------------- rotation

#[test]
fn rotation_matrix_is_identity_for_zero_angles() {
    let r = rotation_matrix([0.0; 3]).unwrap();
    for (i, row) in r.iter().enumerate() {
        for (j, value) in row.iter().enumerate() {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!(close(*value, expected, 0.0), "r[{i}][{j}] = {value}");
        }
    }
}

#[test]
fn rotation_matrix_is_orthonormal_with_unit_determinant() {
    let r = rotation_matrix([30.0, -45.0, 120.0]).unwrap();
    for i in 0..3 {
        for j in 0..3 {
            let rrt: f64 = (0..3).map(|k| r[i][k] * r[j][k]).sum();
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!(close(rrt, expected, TOL), "R R^T[{i}][{j}] = {rrt}");
        }
    }
    let det = r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
        - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
        + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]);
    assert!(close(det, 1.0, TOL), "det = {det}");
}

#[test]
fn rotation_matrix_applies_rx_then_ry_then_rz() {
    // Rz(90) Ry(0) Rx(90) e_y = Rz(90) e_z = e_z; the reversed order would give -e_x.
    let r = rotation_matrix([90.0, 0.0, 90.0]).unwrap();
    let v = apply(r, [0.0, 1.0, 0.0]);
    assert!(
        close(v[0], 0.0, TOL) && close(v[1], 0.0, TOL) && close(v[2], 1.0, TOL),
        "{v:?}"
    );

    // Single-axis factors are unambiguous; the general matrix must be their product in RzRyRx order.
    let angles = [30.0, 40.0, 50.0];
    let full = rotation_matrix(angles).unwrap();
    let rz = rotation_matrix([0.0, 0.0, angles[2]]).unwrap();
    let ry = rotation_matrix([0.0, angles[1], 0.0]).unwrap();
    let rx = rotation_matrix([angles[0], 0.0, 0.0]).unwrap();
    let product = matmul(matmul(rz, ry), rx);
    for i in 0..3 {
        for j in 0..3 {
            assert!(close(full[i][j], product[i][j], TOL), "[{i}][{j}]");
        }
    }

    // Column 2 is the rotated local normal.
    let normal = apply(full, [0.0, 0.0, 1.0]);
    for i in 0..3 {
        assert!(close(normal[i], full[i][2], 0.0));
    }
}

#[test]
fn rotation_matrix_refuses_nonfinite_or_unbounded_angles() {
    assert!(rotation_matrix([f64::NAN, 0.0, 0.0]).is_err());
    assert!(rotation_matrix([0.0, f64::INFINITY, 0.0]).is_err());
    assert!(rotation_matrix([0.0, 0.0, 1e7]).is_err());
    assert!(rotation_matrix([0.0, 0.0, 1e6]).is_ok());
}

// ---------------------------------------------------------- transform points

#[test]
fn transform_points_rotates_then_translates() {
    let out =
        transform_points(&[[1.0, 0.0, 0.0]], &pose([0.0, 0.0, 90.0], [1.0, 2.0, 3.0])).unwrap();
    assert_eq!(out.len(), 1);
    let p = out[0];
    assert!(
        close(p[0], 1.0, TOL) && close(p[1], 3.0, TOL) && close(p[2], 3.0, TOL),
        "{p:?}"
    );

    let empty = transform_points(&[], &pose([0.0; 3], [0.0; 3])).unwrap();
    assert!(empty.is_empty());
}

#[test]
fn transform_points_refuses_bad_points_or_pose() {
    let good = pose([0.0; 3], [0.0; 3]);
    assert!(transform_points(&[[f64::NAN, 0.0, 0.0]], &good).is_err());
    assert!(transform_points(&[[1e7, 0.0, 0.0]], &good).is_err());
    assert!(transform_points(&[[0.0; 3]], &json!({"rotation_deg": [0, 0, 0]})).is_err());
    assert!(
        transform_points(
            &[[0.0; 3]],
            &json!({"position_m": [0, 0], "rotation_deg": [0, 0, 0]})
        )
        .is_err()
    );
    assert!(
        transform_points(
            &[[0.0; 3]],
            &json!({"position_m": [0, 0, 0], "rotation_deg": [0, 0, "a"]})
        )
        .is_err()
    );
    assert!(
        transform_points(
            &[[0.0; 3]],
            &json!({"position_m": [0, 0, 1e300], "rotation_deg": [0, 0, 0]})
        )
        .is_err()
    );
    assert!(transform_points(&[[0.0; 3]], &json!([1, 2, 3])).is_err());
}

// ------------------------------------------------------------ local elements

#[test]
fn single_ula_and_planar_lattices_are_centred_and_y_major() {
    let d = [0.002, 0.003];
    let single = local_elements(&lattice("single", [8, 8], d, [0.0; 3], [0.0; 3])).unwrap();
    assert_eq!(single, vec![[0.0, 0.0, 0.0]]);

    let ula = local_elements(&lattice("ula", [4, 3], d, [0.0; 3], [0.0; 3])).unwrap();
    assert_eq!(ula.len(), 4, "ula ignores counts[1]");
    for (i, p) in ula.iter().enumerate() {
        let x = (i as f64 - 1.5) * d[0];
        assert!(close(p[0], x, 0.0) && p[1] == 0.0 && p[2] == 0.0, "{p:?}");
    }

    let planar = local_elements(&lattice("planar", [3, 2], d, [0.0; 3], [0.0; 3])).unwrap();
    assert_eq!(planar.len(), 6);
    let mut index = 0;
    for j in 0..2 {
        for i in 0..3 {
            let expected = [(i as f64 - 1.0) * d[0], (j as f64 - 0.5) * d[1], 0.0];
            assert_eq!(
                planar[index], expected,
                "element {index} must be y-major / x-minor"
            );
            index += 1;
        }
    }
}

#[test]
fn custom_elements_are_returned_exactly_in_order() {
    let points = [[0.1, -0.2, 0.3], [1.0, 2.0, 3.0], [-4.5, 0.0, 6.25]];
    assert_eq!(local_elements(&custom(&points)).unwrap(), points.to_vec());
}

#[test]
fn local_elements_refuse_oversize_or_malformed_apertures() {
    let d = [0.002, 0.002];
    let ok = |v: Value| local_elements(&v).is_ok();
    let err = |v: Value| local_elements(&v).is_err();
    assert!(ok(lattice("planar", [16, 16], d, [0.0; 3], [0.0; 3])));
    assert!(
        err(lattice("planar", [64, 64], d, [0.0; 3], [0.0; 3])),
        "product above 256"
    );
    assert!(
        err(lattice("planar", [17, 16], d, [0.0; 3], [0.0; 3])),
        "product above 256"
    );
    assert!(
        err(lattice("planar", [65, 1], d, [0.0; 3], [0.0; 3])),
        "axis above 64"
    );
    assert!(
        err(lattice("ula", [8, 64], d, [0.0; 3], [0.0; 3])),
        "declared product bounds ula too"
    );
    assert!(err(lattice("planar", [0, 4], d, [0.0; 3], [0.0; 3])));
    assert!(err(lattice("planar", [-2, 4], d, [0.0; 3], [0.0; 3])));
    assert!(
        err(
            json!({"kind": "planar", "counts": [8.0, 8], "pitch_m": d, "transform": pose([0.0; 3], [0.0; 3])})
        ),
        "float count"
    );
    assert!(err(
        json!({"kind": "planar", "counts": [8], "pitch_m": d, "transform": pose([0.0; 3], [0.0; 3])})
    ));
    assert!(
        err(json!({"kind": "planar", "counts": [8, 8], "transform": pose([0.0; 3], [0.0; 3])})),
        "missing pitch"
    );
    assert!(
        err(lattice("planar", [8, 8], [0.0, 0.002], [0.0; 3], [0.0; 3])),
        "zero pitch"
    );
    assert!(
        err(lattice(
            "planar",
            [8, 8],
            [1e300, 0.002],
            [0.0; 3],
            [0.0; 3]
        )),
        "pitch above bound"
    );
    assert!(err(lattice(
        "planar",
        [8, 8],
        [0.002, -0.002],
        [0.0; 3],
        [0.0; 3]
    )));
    assert!(
        err(lattice("hex", [8, 8], d, [0.0; 3], [0.0; 3])),
        "unknown kind"
    );
    assert!(err(json!({"counts": [8, 8], "pitch_m": d})), "missing kind");
    assert!(err(json!([1, 2])), "not an object");

    let too_many: Vec<[f64; 3]> = (0..257).map(|i| [i as f64 * 1e-3, 0.0, 0.0]).collect();
    assert!(err(custom(&too_many)));
    assert!(ok(custom(&too_many[..256])));
    assert!(err(custom(&[])));
    assert!(err(
        json!({"kind": "custom", "elements": [{"position_m": [0, 0]}], "transform": pose([0.0; 3], [0.0; 3])})
    ));
    assert!(err(
        json!({"kind": "custom", "elements": [{"position_m": [0, 0, null]}], "transform": pose([0.0; 3], [0.0; 3])})
    ));
    assert!(err(
        json!({"kind": "custom", "elements": [{"position_m": [0, 0, 1e300]}], "transform": pose([0.0; 3], [0.0; 3])})
    ));
    assert!(err(
        json!({"kind": "custom", "elements": [[0, 0, 0]], "transform": pose([0.0; 3], [0.0; 3])})
    ));
}

#[test]
fn aperture_elements_apply_the_pose() {
    let d = 0.004;
    let world = aperture_elements(&lattice(
        "planar",
        [2, 1],
        [d, d],
        [0.0, 0.0, 90.0],
        [0.0, 0.0, 1.0],
    ))
    .unwrap();
    assert_eq!(world.len(), 2);
    assert!(
        close(world[0][0], 0.0, TOL)
            && close(world[0][1], -d / 2.0, TOL)
            && close(world[0][2], 1.0, TOL),
        "{:?}",
        world[0]
    );
    assert!(
        close(world[1][0], 0.0, TOL)
            && close(world[1][1], d / 2.0, TOL)
            && close(world[1][2], 1.0, TOL),
        "{:?}",
        world[1]
    );

    let mut missing = lattice("planar", [2, 1], [d, d], [0.0; 3], [0.0; 3]);
    missing.as_object_mut().unwrap().remove("transform");
    assert!(aperture_elements(&missing).is_err());
}

// --------------------------------------------------------- excitation weights

#[test]
fn broadside_weights_are_uniform_for_any_pose() {
    let aperture = lattice(
        "planar",
        [4, 4],
        [0.0025, 0.0025],
        [30.0, 40.0, 50.0],
        [0.1, -0.2, 0.3],
    );
    let w = excitation_weights(
        &aperture,
        &state("broadside", "fixed_phase"),
        60e9,
        None,
        false,
    )
    .unwrap();
    assert_eq!(w.len(), 16);
    for x in &w {
        assert!(cclose(*x, Complex64::new(0.25, 0.0), 1e-9), "{x}");
    }
}

#[test]
fn steering_phase_is_progressive_along_the_array() {
    let (n, d, f, theta) = (8, 0.0025, 60e9, 20f64.to_radians());
    let aperture = lattice("ula", [n, 1], [d, d], [0.0; 3], [0.0; 3]);
    let direction = [theta.sin(), 0.0, theta.cos()];
    let w =
        excitation_weights(&aperture, &steer(direction, "fixed_phase"), f, None, false).unwrap();
    let k = wavenumber(f);
    let scale = 1.0 / (n as f64).sqrt();
    for (i, x) in w.iter().enumerate() {
        let expected = Complex64::from_polar(scale, -k * i as f64 * d * theta.sin());
        assert!(cclose(*x, expected, TOL), "element {i}: {x} vs {expected}");
    }
    let power: f64 = w.iter().map(|x| x.norm_sqr()).sum();
    assert!(close(power, 1.0, TOL));

    // Receive does not conjugate derived (non-explicit) weights.
    let rx =
        excitation_weights(&aperture, &steer(direction, "fixed_phase"), f, None, true).unwrap();
    assert_eq!(rx, w);
}

#[test]
fn steering_is_invariant_under_a_common_rotation() {
    let (n, d, f, theta) = (6, 0.0025, 60e9, 35f64.to_radians());
    let reference = excitation_weights(
        &lattice("ula", [n, 1], [d, d], [0.0; 3], [0.0; 3]),
        &steer([theta.sin(), 0.0, theta.cos()], "fixed_phase"),
        f,
        None,
        false,
    )
    .unwrap();
    // Rotating the array by +90 deg about z moves it onto the y axis; steering [0, sin, cos] must match.
    let rotated = excitation_weights(
        &lattice("ula", [n, 1], [d, d], [0.0, 0.0, 90.0], [0.3, 0.2, 0.1]),
        &steer([0.0, theta.sin(), theta.cos()], "fixed_phase"),
        f,
        None,
        false,
    )
    .unwrap();
    for (a, b) in reference.iter().zip(&rotated) {
        assert!(cclose(*a, *b, 1e-9), "{a} vs {b}");
    }
}

#[test]
fn focus_weights_follow_the_path_difference() {
    let (f, p1, focus) = (60e9, [0.01, 0.0, 0.0], [0.0, 0.0, 0.1]);
    let aperture = custom(&[[0.0; 3], p1]);
    let mut s = state("focus", "fixed_phase");
    s["focus_m"] = json!(focus);
    let w = excitation_weights(&aperture, &s, f, None, false).unwrap();
    let d0 = 0.1;
    let d1 = (p1[0] * p1[0] + focus[2] * focus[2]).sqrt();
    let expected = Complex64::from_polar(1.0, wavenumber(f) * (d1 - d0));
    assert!(
        cclose(w[1] / w[0], expected, TOL),
        "{} vs {expected}",
        w[1] / w[0]
    );
    assert!(cclose(w[0], Complex64::new(1.0 / 2f64.sqrt(), 0.0), TOL));
}

#[test]
fn fixed_phase_weights_are_frequency_flat_while_true_time_delay_weights_change() {
    let (n, d, f0, f1, theta) = (8, 0.0025, 60e9, 66e9, 25f64.to_radians());
    let aperture = lattice("ula", [n, 1], [d, d], [0.0; 3], [0.0; 3]);
    let direction = [theta.sin(), 0.0, theta.cos()];

    let fixed_ref = excitation_weights(
        &aperture,
        &steer(direction, "fixed_phase"),
        f0,
        Some(f0),
        false,
    )
    .unwrap();
    let fixed_off = excitation_weights(
        &aperture,
        &steer(direction, "fixed_phase"),
        f1,
        Some(f0),
        false,
    )
    .unwrap();
    assert_eq!(
        fixed_ref, fixed_off,
        "fixed phase shifters do not move with frequency"
    );

    let ttd_ref = excitation_weights(
        &aperture,
        &steer(direction, "true_time_delay"),
        f0,
        Some(f0),
        false,
    )
    .unwrap();
    assert_eq!(
        ttd_ref, fixed_ref,
        "at the reference frequency both models coincide"
    );

    let ttd_off = excitation_weights(
        &aperture,
        &steer(direction, "true_time_delay"),
        f1,
        Some(f0),
        false,
    )
    .unwrap();
    assert_ne!(ttd_off, fixed_off);
    let scale = 1.0 / (n as f64).sqrt();
    for (i, x) in ttd_off.iter().enumerate() {
        let expected = Complex64::from_polar(scale, -wavenumber(f1) * i as f64 * d * theta.sin());
        assert!(cclose(*x, expected, TOL), "element {i}: {x} vs {expected}");
    }

    // Without a reference the fixed-phase wavenumber is the evaluation frequency itself.
    let fixed_none =
        excitation_weights(&aperture, &steer(direction, "fixed_phase"), f1, None, false).unwrap();
    assert_eq!(fixed_none, ttd_off);
}

#[test]
fn explicit_weights_normalize_and_conjugate_on_receive() {
    let aperture = custom(&[[0.0; 3], [0.01, 0.0, 0.0]]);
    let mut s = state("explicit", "fixed_phase");
    s["weights"] = json!([[1.0, 1.0], [1.0, -1.0]]);
    let tx = excitation_weights(&aperture, &s, 60e9, None, false).unwrap();
    let rx = excitation_weights(&aperture, &s, 60e9, None, true).unwrap();
    assert!(cclose(tx[0], Complex64::new(0.5, 0.5), TOL));
    assert!(cclose(tx[1], Complex64::new(0.5, -0.5), TOL));
    assert!(cclose(rx[0], Complex64::new(0.5, -0.5), TOL));
    assert!(cclose(rx[1], Complex64::new(0.5, 0.5), TOL));
    for (a, b) in tx.iter().zip(&rx) {
        assert_eq!(a.conj(), *b);
    }
}

#[test]
fn explicit_weights_refuse_ttd_shape_mismatch_and_zero_power() {
    let aperture = custom(&[[0.0; 3], [0.01, 0.0, 0.0]]);
    let mut s = state("explicit", "true_time_delay");
    s["weights"] = json!([[1.0, 0.0], [1.0, 0.0]]);
    assert!(
        excitation_weights(&aperture, &s, 60e9, None, false).is_err(),
        "explicit phasors have no delays"
    );

    let mut s = state("explicit", "fixed_phase");
    s["weights"] = json!([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]);
    assert!(
        excitation_weights(&aperture, &s, 60e9, None, false).is_err(),
        "three pairs for two elements"
    );
    s["weights"] = json!([[1.0, 0.0]]);
    assert!(
        excitation_weights(&aperture, &s, 60e9, None, false).is_err(),
        "one pair for two elements"
    );
    s["weights"] = json!([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]);
    assert!(
        excitation_weights(&aperture, &s, 60e9, None, false).is_err(),
        "triples are not complex pairs"
    );
    s["weights"] = json!([[1.0, "0"], [1.0, 0.0]]);
    assert!(excitation_weights(&aperture, &s, 60e9, None, false).is_err());
    s["weights"] = json!([[1e300, 0.0], [1.0, 0.0]]);
    assert!(
        excitation_weights(&aperture, &s, 60e9, None, false).is_err(),
        "unbounded weight"
    );
    s["weights"] = json!([[0.0, 0.0], [0.0, 0.0]]);
    assert!(
        excitation_weights(&aperture, &s, 60e9, None, false).is_err(),
        "zero power"
    );
    s.as_object_mut().unwrap().remove("weights");
    assert!(excitation_weights(&aperture, &s, 60e9, None, false).is_err());
}

#[test]
fn hann_taper_uses_the_original_window_period() {
    let (n, d) = (4usize, 0.002);
    let aperture = lattice("ula", [n as i64, 1], [d, d], [0.0; 3], [0.0; 3]);
    let mut s = state("broadside", "fixed_phase");
    s["taper"] = json!("hann");
    let w = excitation_weights(&aperture, &s, 60e9, None, false).unwrap();
    // x = (-1.5, -0.5, 0.5, 1.5) d, extent 3 d, period extent + 2 d = 5 d (edge elements stay nonzero).
    let taper: Vec<f64> = (0..n)
        .map(|i| 0.5 * (1.0 + (2.0 * PI * (i as f64 - 1.5) * d / (5.0 * d)).cos()))
        .collect();
    let norm = taper.iter().map(|t| t * t).sum::<f64>().sqrt();
    for (x, t) in w.iter().zip(&taper) {
        assert!(
            cclose(*x, Complex64::new(t / norm, 0.0), TOL),
            "{x} vs {}",
            t / norm
        );
    }
    assert!(
        w[0].re > 0.05,
        "the original window does not null the edge elements"
    );
    assert!(w[1].re > w[0].re);

    // Two elements or fewer are never tapered.
    let pair = lattice("ula", [2, 1], [d, d], [0.0; 3], [0.0; 3]);
    let w2 = excitation_weights(&pair, &s, 60e9, None, false).unwrap();
    for x in &w2 {
        assert!(cclose(*x, Complex64::new(1.0 / 2f64.sqrt(), 0.0), TOL));
    }

    // A custom aperture needs pitch_m for the window period; a zero-extent axis is skipped.
    let line = custom(&[[0.0, -0.01, 0.0], [0.0, 0.0, 0.0], [0.0, 0.01, 0.0]]);
    assert!(
        excitation_weights(&line, &s, 60e9, None, false).is_err(),
        "missing pitch_m"
    );
    let mut with_pitch = line.clone();
    with_pitch["pitch_m"] = json!([0.01, 0.01]);
    let w3 = excitation_weights(&with_pitch, &s, 60e9, None, false).unwrap();
    assert!(cclose(w3[0], w3[2], TOL));
    assert!(w3[1].re > w3[0].re);
    let edge = 0.5 * (1.0 + (2.0 * PI * (-0.01) / (0.02 + 0.02)).cos());
    let norm3 = (2.0 * edge * edge + 1.0f64).sqrt();
    assert!(cclose(w3[1], Complex64::new(1.0 / norm3, 0.0), TOL));
}

#[test]
fn phase_quantization_rounds_ties_to_even_and_keeps_magnitude() {
    let aperture = custom(&[[0.0; 3], [0.01, 0.0, 0.0]]);
    let mut s = state("explicit", "fixed_phase");
    s["phase_bits"] = json!(1); // step = pi
    s["weights"] = json!([[0.0, 1.0], [1.0, 0.0]]); // angles pi/2 and 0 -> ratios 0.5 and 0 -> both 0
    let w = excitation_weights(&aperture, &s, 60e9, None, false).unwrap();
    let half = 1.0 / 2f64.sqrt();
    assert!(
        cclose(w[0], Complex64::new(half, 0.0), TOL),
        "0.5 must round to even (0), got {}",
        w[0]
    );
    assert!(cclose(w[1], Complex64::new(half, 0.0), TOL));
    s["weights"] = json!([[0.0, -1.0], [1.0, 0.0]]); // ratio -0.5 -> -0 under ties-even, -1 under ties-away
    let w = excitation_weights(&aperture, &s, 60e9, None, false).unwrap();
    assert!(
        cclose(w[0], Complex64::new(half, 0.0), TOL),
        "-0.5 must round to even (0), got {}",
        w[0]
    );

    // Steering with 3 bits: every phase lands on the 2 pi / 8 grid, magnitudes stay uniform.
    let ula = lattice("ula", [8, 1], [0.0025, 0.0025], [0.0; 3], [0.0; 3]);
    let theta = 17f64.to_radians();
    let mut q = steer([theta.sin(), 0.0, theta.cos()], "fixed_phase");
    q["phase_bits"] = json!(3);
    let w = excitation_weights(&ula, &q, 60e9, None, false).unwrap();
    let step = 2.0 * PI / 8.0;
    for x in &w {
        let ratio = x.arg() / step;
        assert!(
            close(ratio, ratio.round(), 1e-9),
            "{x} is off the quantizer grid"
        );
        assert!(close(x.norm(), 1.0 / 8f64.sqrt(), TOL));
    }
    let unquantized = excitation_weights(
        &ula,
        &steer([theta.sin(), 0.0, theta.cos()], "fixed_phase"),
        60e9,
        None,
        false,
    )
    .unwrap();
    assert_ne!(w, unquantized);
}

#[test]
fn frequency_and_state_bounds_are_refused() {
    let aperture = lattice("planar", [4, 4], [0.0025, 0.0025], [0.0; 3], [0.0; 3]);
    let ok = state("broadside", "fixed_phase");
    assert!(excitation_weights(&aperture, &ok, 60e9, None, false).is_ok());
    assert!(excitation_weights(&aperture, &ok, 0.0, None, false).is_err());
    assert!(excitation_weights(&aperture, &ok, -60e9, None, false).is_err());
    assert!(excitation_weights(&aperture, &ok, f64::NAN, None, false).is_err());
    assert!(excitation_weights(&aperture, &ok, f64::INFINITY, None, false).is_err());
    assert!(excitation_weights(&aperture, &ok, 1e13, None, false).is_err());
    assert!(excitation_weights(&aperture, &ok, 60e9, Some(f64::NAN), false).is_err());
    assert!(excitation_weights(&aperture, &ok, 60e9, Some(0.0), false).is_err());

    let mut s = ok.clone();
    s["phase_bits"] = json!(17);
    assert!(excitation_weights(&aperture, &s, 60e9, None, false).is_err());
    s["phase_bits"] = json!(2.5);
    assert!(excitation_weights(&aperture, &s, 60e9, None, false).is_err());
    s["phase_bits"] = json!(-1);
    assert!(excitation_weights(&aperture, &s, 60e9, None, false).is_err());
    s["phase_bits"] = json!(16);
    assert!(excitation_weights(&aperture, &s, 60e9, None, false).is_ok());

    let mut s = ok.clone();
    s["kind"] = json!("random");
    assert!(excitation_weights(&aperture, &s, 60e9, None, false).is_err());
    let mut s = ok.clone();
    s["taper"] = json!("taylor");
    assert!(excitation_weights(&aperture, &s, 60e9, None, false).is_err());
    let mut s = ok.clone();
    s["phase_model"] = json!("hybrid");
    assert!(excitation_weights(&aperture, &s, 60e9, None, false).is_err());
    let mut s = ok.clone();
    s.as_object_mut().unwrap().remove("taper");
    assert!(excitation_weights(&aperture, &s, 60e9, None, false).is_err());

    assert!(
        excitation_weights(
            &aperture,
            &steer([0.5, 0.0, 0.5], "fixed_phase"),
            60e9,
            None,
            false
        )
        .is_err(),
        "non-unit direction"
    );
    let mut s = state("focus", "fixed_phase");
    s["focus_m"] = json!([0.0, 0.0, 1e7]);
    assert!(
        excitation_weights(&aperture, &s, 60e9, None, false).is_err(),
        "focus beyond bound"
    );
    s["focus_m"] = json!([0.0, 0.0]);
    assert!(excitation_weights(&aperture, &s, 60e9, None, false).is_err());

    assert!(excitation_weights(&aperture, &json!(null), 60e9, None, false).is_err());
    let oversize = lattice("planar", [64, 64], [0.0025, 0.0025], [0.0; 3], [0.0; 3]);
    assert!(excitation_weights(&oversize, &ok, 60e9, None, false).is_err());
}
