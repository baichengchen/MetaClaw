use super::*;

fn scalar_error(a: Complex64, b: Complex64, scales: &[f64], floor: f64) -> Result<f64> {
    matrix_error(&[vec![a]], &[vec![b]], scales, floor, true)
}

#[test]
fn covariance_refinement_preserves_extreme_finite_scales_complex_values_and_floors() {
    for (amplitude, scale, floor) in [
        (1., 1., 1e-30),
        (1e-300, 1e-200, 1e-30),
        (1e300, 1e200, 1e-100),
        (f64::from_bits(2), 1e-200, 1e-30),
    ] {
        // Rotating the same magnitude by 90 degrees gives sqrt(2), regardless
        // of units; even subnormal components must retain this discrepancy.
        let actual = scalar_error(
            Complex64::new(amplitude, 0.),
            Complex64::new(0., amplitude),
            &[scale],
            floor,
        )
        .unwrap();
        assert!((actual - 2f64.sqrt()).abs() < 1e-14, "{actual}");
    }
    // Opposite near-maximum components cannot overflow the difference/norm.
    let actual = scalar_error(
        Complex64::new(1e308, 1e308),
        Complex64::new(-1e308, -1e308),
        &[1.],
        1.,
    )
    .unwrap();
    assert!((actual - 2.).abs() < 1e-14);
    for floor in [0.99, 1., 1.01, 2.] {
        let actual = scalar_error(
            Complex64::new(1., 0.),
            Complex64::new(0., 1.),
            &[2.],
            floor / 4.,
        )
        .unwrap();
        assert!((actual - 2f64.sqrt() / floor.max(1.)).abs() < 1e-14);
    }
    // A physically large absolute floor dominates without constructing it.
    let actual = scalar_error(
        Complex64::new(1., 0.),
        Complex64::new(0., 1.),
        &[1e200],
        1e-300,
    )
    .unwrap();
    assert!((actual / (2f64.sqrt() * 1e-100) - 1.).abs() < 1e-14);
    // Cross-covariance uses both coordinate scales, including a representable
    // physical product whose individual factors have opposite extreme units.
    let a = vec![vec![Complex64::default(), Complex64::new(1., 0.)]; 2];
    let b = vec![vec![Complex64::default(), Complex64::new(0.9, 0.)]; 2];
    let mut a = a;
    let mut b = b;
    a[1].fill(Complex64::default());
    b[1].fill(Complex64::default());
    let error = matrix_error(&a, &b, &[1e-300, 1e300], 0.01, true).unwrap();
    assert!((error - 0.1).abs() < 1e-14);
    // PAC uses one physical coordinate scale rather than a covariance product.
    let error = matrix_error(
        &[vec![Complex64::new(1., 0.)]],
        &[vec![Complex64::new(0.9, 0.)]],
        &[1e-320],
        0.01,
        false,
    )
    .unwrap();
    assert!((error - 0.1).abs() < 1e-14);
}

#[test]
fn refinement_zeros_nonfinite_inputs_and_unrepresentable_indicators_fail_closed() {
    for scale in [f64::from_bits(1), 1., 1e300] {
        assert_eq!(
            scalar_error(Complex64::default(), Complex64::default(), &[scale], 1.).unwrap(),
            0.
        );
    }
    for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(
            scalar_error(Complex64::new(invalid, 0.), Complex64::default(), &[1.], 1.).is_err()
        );
        assert!(
            scalar_error(Complex64::default(), Complex64::new(0., invalid), &[1.], 1.).is_err()
        );
        assert!(scalar_error(Complex64::default(), Complex64::default(), &[invalid], 1.).is_err());
        assert!(scalar_error(Complex64::default(), Complex64::default(), &[1.], invalid).is_err());
    }
    for invalid in [0., -1.] {
        assert!(scalar_error(Complex64::default(), Complex64::default(), &[invalid], 1.).is_err());
    }
    assert!(
        scalar_error(
            Complex64::new(1., 0.),
            Complex64::default(),
            &[1e300],
            1e300
        )
        .is_err()
    );
}

fn rc_request(scale: f64, steps: usize) -> Value {
    let mut options = periodic::ShootingOptions::with_scales(vec![scale]);
    options.time.method = periodic::IntegrationMethod::TrBdf2;
    options.time.equation_scales = vec![1.];
    json!({"schema":"metaclaw.circuit-request/1","network":{"node_count":1,"elements":[
        {"kind":"resistor","positive":0,"negative":null,"ohms":1.},
        {"kind":"capacitor","positive":0,"negative":null,"farads":0.1}]},
        "state_scales":[scale],"equation_scales":[1.],"em":null,
        "analysis":{"kind":"periodic_rf","request":{
            "source":{"dc":[0.],"cosines":[]},"initial":[0.],"period_s":1.,
            "steps_per_period":steps,"options":options,"probes":[],
            "noise":{"passive_temperature_k":300.,"em_temperature_k":300.,
                "offsets_hz":[2.],"input_orders":[0],"refined_input_orders":[-1,0,1],
                "output_orders":[0],"absolute_scaled_psd_floor":1e-30},
            "state_refinement_tolerance":0.01,"response_refinement_tolerance":0.01,
            "noise_refinement_tolerance":0.001,"absolute_scaled_response_floor":1e-7}}})
}

#[test]
fn actual_rc_covariance_cannot_admit_bad_time_refinement_by_underflowing_scale_product() {
    for scale in [1., 1e-200] {
        let error = super::super::execute(serde_json::from_value(rc_request(scale, 8)).unwrap())
            .unwrap_err();
        let Error::AnalysisFailure { receipt, .. } = error else {
            panic!("missing actual failed numerical evidence");
        };
        let errors = &receipt["failure"]["grid_and_sideband_indicators"];
        assert!((errors[0].as_f64().unwrap() - 0.11772810571582279).abs() < 1e-12);
        assert!((errors[1].as_f64().unwrap() - 0.025243115341960165).abs() < 1e-12);
    }
}

#[test]
fn actual_refined_rc_noise_keeps_physical_psd_and_indicators_under_unit_changes() {
    let mut previous: Option<Vec<f64>> = None;
    for scale in [1., 0.1, 1e-200] {
        let value =
            super::super::execute(serde_json::from_value(rc_request(scale, 128)).unwrap()).unwrap();
        let noise = &value["result"]["noise"];
        let psd = noise["records"][2]["covariance"][0][0]["re"]
            .as_f64()
            .unwrap();
        let exact = 2. * 1.380649e-23 * 300. / (1. + (std::f64::consts::TAU * 2. * 0.1).powi(2));
        assert!((psd / exact - 1.).abs() < 0.00004);
        let indicators = noise["grid_and_sideband_indicators"].as_array().unwrap();
        let indicators = indicators
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect::<Vec<_>>();
        if let Some(old) = &previous {
            for (a, b) in indicators.iter().zip(old) {
                assert!((a - b).abs() < 1e-14);
            }
        }
        previous = Some(indicators);
    }
}
