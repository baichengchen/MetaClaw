use metaclaw_hfss::native::saved_outputs::{
    Request, face_points, parse_scalar, parse_touchstone, validate_source,
};
use serde_json::json;
#[test]
fn scalar_reader_requires_exact_roster_and_finite_values() {
    let points = [[0., 1e-3, 2e-3]];
    assert_eq!(
        parse_scalar("Scalar data x\n0 0.001 0.002 4.5\n", &points).unwrap(),
        [4.5]
    );
    for text in [
        "0 0.001 0.002 4.5",
        "Scalar data x\n0 0.001 0.003 4.5",
        "Scalar data x\n0 0.001 0.002 NaN",
        "Scalar data x\n",
        "Scalar data x\n0 0.001 0.002 4.5\n0 0.001 0.002 4.5",
    ] {
        assert!(parse_scalar(text, &points).is_err());
    }
}
#[test]
fn touchstone_requires_native_complex_single_frequency() {
    assert_eq!(
        parse_touchstone("!native\n# GHz S RI R 50.000000\n60 0.2 -0.5").unwrap(),
        [0.2, -0.5]
    );
    for text in [
        "# GHz S MA R 50\n60 0.2 -0.5",
        "# GHz S RI R 50\n59 0.2 -0.5",
        "# GHz S RI R 50\n60 0.2 -0.5\n61 0.3 -0.4",
        "60 0.2 -0.5",
    ] {
        assert!(parse_touchstone(text).is_err());
    }
}
#[test]
fn source_magnitude_phase_and_postprocessing_are_independent() {
    let good = json!({"magnitudes":["1W"],"phases":["0deg"],"port_post_processing":false,"sources":["P1"],"modes":["1"]});
    validate_source(&good).unwrap();
    let mut numeric = good.clone();
    numeric["port_post_processing"] = json!(0.);
    validate_source(&numeric).unwrap();
    for (key, value) in [
        ("magnitudes", json!(["2W"])),
        ("phases", json!(["90deg"])),
        ("port_post_processing", json!(true)),
    ] {
        let mut bad = good.clone();
        bad[key] = value;
        assert!(validate_source(&bad).is_err());
    }
}
#[test]
fn midpoint_face_has_declared_area_and_plane() {
    let (points, weight) = face_points([-1., 1., -2., 2., -3., 3.], 0, 1, 4);
    assert_eq!(points.len(), 16);
    assert_eq!(weight * points.len() as f64, 24.);
    assert!(
        points
            .iter()
            .all(|p| p[0] == 1. && p[1].abs() < 2. && p[2].abs() < 3.)
    );
}
#[test]
fn saved_output_request_refuses_scope_changes() {
    let r = Request {
        scope: Default::default(),
        original_run_id: "retained-C03".into(),
        solution: "study_design : DesignSweep".into(),
        frequency_hz: 60e9,
        points_m: vec![[0.; 3]; 5038],
        flux_bounds_m: [-0.01, 0.01, -0.01, 0.01, -0.01, 0.01],
        flux_samples_per_axis: vec![64, 128],
        copper_objects: vec!["conductor_0".into()],
        dielectric_objects: vec!["dielectric_0".into()],
    };
    r.validate().unwrap();
    let mut bad = r.clone();
    bad.frequency_hz = 2.4e9;
    assert!(bad.validate().is_err());
    let mut bad = r.clone();
    bad.points_m.pop();
    assert!(bad.validate().is_err());
    let mut bad = r;
    bad.flux_samples_per_axis = vec![32, 64];
    assert!(bad.validate().is_err());
}
