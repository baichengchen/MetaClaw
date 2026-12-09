use metaclaw_circuit::{
    job::{Request, execute},
    microstrip_step::{MODEL, Step},
};
use num_complex::Complex64;
use serde_json::{Value, json};

fn request(widths: [f64; 2], references: [f64; 2], frequency_hz: f64) -> Request {
    serde_json::from_value(json!({
        "schema":"metaclaw.circuit-request/1",
        "network":{"node_count":2,"elements":[{"kind":"microstrip_step","model":MODEL,
            "positive_a":0,"negative_a":null,"positive_b":1,"negative_b":null,
            "width_a_m":widths[0],"width_b_m":widths[1],"height_m":0.0008,"relative_permittivity":4.2}]},
        "state_scales":[1.,1.,1e-3,1e-3],"equation_scales":[1e-3,1e-3,1.,1e-3],"em":null,
        "analysis":{"kind":"scattering","ports":[
            {"id":"P1","positive":0,"negative":null,"reference_ohms":references[0]},
            {"id":"P2","positive":1,"negative":null,"reference_ohms":references[1]}],
            "dc_source":[0,0,0,0],"initial":[0,0,0,0],"frequencies_hz":[frequency_hz]}
    }))
    .unwrap()
}

fn complex(value: &Value) -> Complex64 {
    Complex64::new(value["re"].as_f64().unwrap(), value["im"].as_f64().unwrap())
}

#[test]
fn unequal_widths_and_references_reverse_by_physical_port() {
    // Frozen before any worker run at 2026-11-30T11:34:14.791Z.
    // The independent reference solves midpoint and port KCL/KVL directly.
    let expected = [
        [
            (0.3636363623605676, -2.740159802669559e-5),
            (0.9315409773300414, -5.2662300099724074e-5),
        ],
        [
            (0.9315409773300413, -5.266230009972406e-5),
            (-0.3636363631344225, 1.3712915941477293e-5),
        ],
    ];
    let a = execute(request([0.0016, 0.0008], [35., 75.], 30e6)).unwrap();
    let b = execute(request([0.0008, 0.0016], [75., 35.], 30e6)).unwrap();
    let s_a = &a["result"]["scattering"]["responses"][0]["s"];
    let s_b = &b["result"]["scattering"]["responses"][0]["s"];
    for (i, row) in expected.into_iter().enumerate() {
        for (j, (re, im)) in row.into_iter().enumerate() {
            let value = complex(&s_a[i][j]);
            assert!((value - Complex64::new(re, im)).norm() < 1e-10);
            assert!((value - complex(&s_b[1 - i][1 - j])).norm() < 1e-10);
        }
    }
    let derived = &a["result"]["distributed_models"][0];
    assert_eq!(derived["reference_planes"], "coincident_width_step_plane");
    assert_eq!(derived["ads_equivalent"], false);
    assert_eq!(derived["physical_qualified"], false);
}

#[test]
fn fit_boundaries_require_exact_narrow_height_and_quasistatic_frequency() {
    let height = 0.0008;
    for ratio in [1.5, 3.5] {
        let model = Step::new(MODEL, ratio * height, height, height, 4.2).unwrap();
        assert!(
            execute(request(
                [ratio * height, height],
                [35., 75.],
                model.maximum_frequency_hz
            ))
            .is_ok()
        );
        assert!(
            execute(request(
                [ratio * height, height],
                [35., 75.],
                model.maximum_frequency_hz + 1.
            ))
            .unwrap_err()
            .to_string()
            .contains("MSTEP requires |f|")
        );
    }
    assert!(Step::new(MODEL, 0.0016, 0.000799, height, 4.2).is_err());
    assert!(Step::new(MODEL, 0.0016, height, height, 10.001).is_err());
}
