use metaclaw_harp::{
    physical::{
        HeightField, Material, PhysicalMesh,
        height_derivative::{HeightDerivativeError, HeightDerivativePlan},
    },
    tiled_grid::{Field, GlobalYee64},
};
fn fixture() -> ([Vec<f64>; 3], [Material; 1], [HeightField; 1]) {
    (
        core::array::from_fn(|_| (0..=9).map(|i| i as f64 * 0.001).collect()),
        [Material {
            id: "PLA-test".into(),
            epsilon_r: [2.57, 2.8, 3.1],
            mu_r: [1.1, 1.2, 1.3],
            sigma_s_m: 0.1287,
        }],
        [HeightField {
            id: "steps".into(),
            material: 0,
            origin_m: [0.002; 3],
            pitch_m: [0.0013, 0.0011],
            shape: [2, 2],
            heights_m: vec![0.00121, 0.00173, 0.00227, 0.00281],
        }],
    )
}
fn check(a: f64, fd: f64) {
    let scale = a.abs().max(fd.abs());
    assert!(
        (a - fd).abs() <= 2e-7 * scale.max(1e-20),
        "analytic {a}, FD {fd}, relative {}",
        (a - fd).abs() / scale
    );
}
#[test]
fn simultaneous_height_direction_matches_full_native_compilation_including_loss() {
    let (axes, m, h) = fixture();
    let plan = HeightDerivativePlan::new(&axes, &m, &[], &h).unwrap();
    let direction = [1., -0.3, 0.5, -0.8];
    let delta = 1e-8;
    let mut plus = h.clone();
    let mut minus = h.clone();
    for (i, &value) in direction.iter().enumerate() {
        plus[0].heights_m[i] += delta * value;
        minus[0].heights_m[i] -= delta * value;
    }
    let p =
        PhysicalMesh::compile_with_height_fields(axes.clone(), &m, &[], &[], &plus, true).unwrap();
    let n =
        PhysicalMesh::compile_with_height_fields(axes.clone(), &m, &[], &[], &minus, true).unwrap();
    let layout = GlobalYee64::new([9; 3]).unwrap();
    let mut nonzero_e = 0;
    let mut nonzero_h = 0;
    for t in 0..layout.count(Field::Electric) {
        let (c, q) = layout.decode(Field::Electric, t).unwrap();
        let mut d = [0.; 4];
        for (i, &w) in direction.iter().enumerate() {
            let a = plan.electric(0, i, c, q).unwrap();
            assert!(delta * w.abs() < a.valid_radius_m);
            for (j, v) in [a.mass, a.ie, a.loss, a.dielectric_loss].iter().enumerate() {
                d[j] += w * v;
            }
        }
        for (j, (pv, nv)) in [
            (p.mass[t as usize], n.mass[t as usize]),
            (p.ie[t as usize], n.ie[t as usize]),
            (p.loss[t as usize], n.loss[t as usize]),
            (p.dielectric_loss[t as usize], n.dielectric_loss[t as usize]),
        ]
        .iter()
        .enumerate()
        {
            check(d[j], (pv - nv) / (2. * delta));
        }
        nonzero_e += usize::from(d[0] != 0.);
    }
    for t in 0..layout.count(Field::Magnetic) {
        let (c, q) = layout.decode(Field::Magnetic, t).unwrap();
        let mut d = 0.;
        for (i, &w) in direction.iter().enumerate() {
            let a = plan.magnetic(0, i, c, q).unwrap();
            assert!(delta * w.abs() < a.valid_radius_m);
            d += w * a.sh;
        }
        check(d, (p.sh[t as usize] - n.sh[t as usize]) / (2. * delta));
        nonzero_h += usize::from(d != 0.);
    }
    assert!(nonzero_e > 0 && nonzero_h > 0);
}
#[test]
fn zero_height_and_control_face_breakpoints_fail_closed() {
    let (axes, m, mut h) = fixture();
    h[0].origin_m = [0.002; 3];
    h[0].pitch_m = [0.001; 2];
    h[0].heights_m[0] = 0.001;
    let plan = HeightDerivativePlan::new(&axes, &m, &[], &h).unwrap();
    // Ez uses primary z interval [0.003,0.004]; top exactly its lower face.
    assert!(matches!(
        plan.electric(0, 0, 2, [2, 2, 3]),
        Err(HeightDerivativeError::Nondifferentiable)
    ));
    h[0].heights_m[0] = 0.;
    let plan = HeightDerivativePlan::new(&axes, &m, &[], &h).unwrap();
    assert!(matches!(
        plan.electric(0, 0, 2, [2, 2, 3]),
        Err(HeightDerivativeError::Nondifferentiable)
    ));
    assert!(plan.electric(0, 99, 2, [2, 2, 3]).is_err());
    assert!(plan.electric(99, 0, 2, [2, 2, 3]).is_err());
}
#[test]
fn conductivity_update_derivatives_match_native_loss_formula() {
    use metaclaw_harp::physical::sampler64::PhysicalSampler64;
    let (axes, m, h) = fixture();
    let plan = HeightDerivativePlan::new(&axes, &m, &[], &h).unwrap();
    let dt = 1e-13;
    let delta = 1e-8;
    let q = [2, 2, 3];
    let c = 2;
    let a = plan.electric_step(0, 0, c, q, dt).unwrap();
    let mut p = h.clone();
    let mut n = h.clone();
    p[0].heights_m[0] += delta;
    n[0].heights_m[0] -= delta;
    let lp = PhysicalSampler64::new(&axes, &m, &[], &p, true)
        .unwrap()
        .electric(c, q)
        .unwrap()
        .loss;
    let ln = PhysicalSampler64::new(&axes, &m, &[], &n, true)
        .unwrap()
        .electric(c, q)
        .unwrap()
        .loss;
    let ca = |l: f64| (1. - dt * l / 2.) / (1. + dt * l / 2.);
    let cb = |l: f64| dt / (1. + dt * l / 2.);
    assert!(a.ca != 0. && a.cb != 0.);
    check(a.ca, (ca(lp) - ca(ln)) / (2. * delta));
    check(a.cb, (cb(lp) - cb(ln)) / (2. * delta));
    assert!(plan.electric_step(0, 0, c, q, 0.).is_err());
}
