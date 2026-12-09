use metaclaw_rfdesign::flexible_surface::{C, basis, compile, geometry, operator, quadrature};
use std::cell::Cell;

#[test]
fn malformed_topology_pose_and_offset_are_refused_before_numerics() {
    let vertices = [[0., 0., 0.], [0.01, 0., 0.], [0., 0.01, 0.], [0., 0., 0.01]];
    assert!(basis::build(&vertices, &[[0, 1, 2]], true).is_err());
    assert!(basis::build(&vertices, &[[0, 1, 2], [0, 1, 3]], false).is_err());
    assert!(basis::build(&vertices, &[[0, 1, 4]], false).is_err());
    let mut config = compile::Config::default();
    config.rotation[0][0] = -1.;
    assert!(compile::compile(&config).is_err());
    let bend = geometry::Bend {
        curvature_m_inv: 40.,
        rigid_half_width_m: 0.002,
    };
    assert!(bend.coordinates([0., 0.], 0.025).is_err());
    assert!(bend.coordinates([f64::NAN, 0.], 0.).is_err());
}

#[test]
fn ideal_edge_passivity_limits_and_cancellation_stay_explicit() {
    let triangle = [[0., 0., 0.], [0.01, 0., 0.], [0., 0.01, 0.]];
    assert!(quadrature::static_triangle_integrals(&[[0.005, 0., 0.]], &[triangle]).is_err());
    assert!(
        quadrature::radiation_integrals(&[[0., 0., 0.01]], &[triangle], C(50., 0.1), 4).is_err()
    );
    assert!(quadrature::triangle_rule(33).is_err());
    let source = triangle.map(|p| [p[0], p[1], p[2] + 0.02]);
    let calls = Cell::new(0);
    let error =
        quadrature::adaptive_scalar_pair(triangle, source, C(50., 0.), 4, 1e-8, 1e-18, 8, &|| {
            calls.set(calls.get() + 1);
            calls.get() == 3
        })
        .err()
        .expect("cooperative cancellation during refinement");
    assert_eq!(error.code, "cancelled");
    assert_eq!(calls.get(), 3);
}

#[test]
fn bounded_region_refuses_budget_and_cancels_after_first_owned_block() {
    let d = compile::compile(&compile::Config {
        max_step_m: 0.02,
        ..Default::default()
    })
    .unwrap();
    assert!(operator::region(&d.basis, 2.4e9, C(1., 0.), 2, 1, &|| false).is_err());
    let calls = Cell::new(0);
    let error = operator::region(&d.basis, 2.4e9, C(1., 0.), 2, 64 * 1024 * 1024, &|| {
        calls.set(calls.get() + 1);
        calls.get() == 2
    })
    .err()
    .expect("cooperative assembly cancellation");
    assert_eq!(error.code, "cancelled");
    assert_eq!(calls.get(), 2);
}
