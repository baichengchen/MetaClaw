use metaclaw_circuit::{
    DaeModel,
    job::{Request, execute},
    microstrip_corner::{Corner, MODEL, minimum_width_height_ratio},
};
use num_complex::Complex64;
use serde_json::json;

fn request(frequency_hz: f64) -> Request {
    serde_json::from_value(json!({
        "schema":"metaclaw.circuit-request/1",
        "network":{"node_count":2,"elements":[{"kind":"microstrip_corner","model":MODEL,
            "positive_a":0,"negative_a":null,"positive_b":1,"negative_b":null,
            "width_m":0.003,"height_m":0.001,"relative_permittivity":10.4}]},
        "state_scales":[1.,1.,1e-3,1e-3],"equation_scales":[1e-3,1e-3,1.,1e-3],"em":null,
        "analysis":{"kind":"scattering","ports":[
            {"id":"P1","positive":0,"negative":null,"reference_ohms":35.},
            {"id":"P2","positive":1,"negative":null,"reference_ohms":75.}],
            "dc_source":[0,0,0,0],"initial":[0,0,0,0],"frequencies_hz":[frequency_hz]}
    }))
    .unwrap()
}

#[test]
fn unequal_reference_scattering_at_geometry_ceiling() {
    // Frozen before any worker run at 2026-11-30T11:14:31.000Z. Independent
    // five-equation midpoint KCL/KVL with 35 and 75 ohm Thevenin terminations.
    let expected = [
        [
            (-0.856800772347138, -0.26139741213825013),
            (0.09308930579079983, -0.434624217664134),
        ],
        [
            (0.09308930579079983, -0.43462421766413406),
            (-0.888700681731059, -0.11246007672937915),
        ],
    ];
    let output = execute(request(12e9)).unwrap();
    let result = &output["result"];
    let s = &result["scattering"]["responses"][0]["s"];
    for (i, row) in expected.into_iter().enumerate() {
        for (j, (re, im)) in row.into_iter().enumerate() {
            let observed = |key| s[i][j][key].as_f64().unwrap();
            let error =
                (Complex64::new(observed("re"), observed("im")) - Complex64::new(re, im)).norm();
            assert!(error < 1e-10);
        }
    }
    let model = &result["distributed_models"][0];
    assert_eq!(model["model"], MODEL);
    assert_eq!(model["reference_planes"], "unmitered_corner_arm_edges");
    assert_eq!(model["physical_qualified"], false);
    assert!(
        execute(request(12e9 + 1.))
            .unwrap_err()
            .to_string()
            .contains("MCORN requires |f|")
    );
}

#[test]
fn model_and_geometry_refuse_beyond_the_positive_fitted_domain() {
    assert!(Corner::new(MODEL, minimum_width_height_ratio(), 1., 4.2).is_err());
    assert!(Corner::new(MODEL, 0.001444483, 0.001, 4.2).is_ok());
    assert!(Corner::new(MODEL, 0.003, 0.0005, 2.36).is_ok());
    assert!(Corner::new(MODEL, 0.003005, 0.0005, 2.36).is_err());
    assert!(Corner::new(MODEL, 0.003, 0.0005, 2.3599).is_err());
    assert!(Corner::new(MODEL, 0.003, f64::NAN, 4.2).is_err());
    assert!(Corner::new("microstrip_line", 0.003, 0.0005, 4.2).is_err());
    let network = request(1e9).network;
    assert!(network.admit_time_domain().is_err());
    assert!(network.admit_harmonic_balance().is_err());
}
