use metaclaw_circuit::coupling::coax::UniformCoax;
use num_complex::Complex64;

fn coupon() -> UniformCoax {
    UniformCoax {
        inner_radius_m: 0.0002,
        outer_bore_radius_m: 0.0006980685914923684,
        outer_radius_m: 0.0008980685914923685,
        length_m: 0.001,
        conductivity_s_m: 58e6,
        dielectric_relative_permittivity: 2.25,
        reference_ohms: 50.,
    }
}

#[test]
fn exact_dc_and_converged_finite_skin_tem_reference() {
    let model = coupon();
    let dc = model.response(0., 128).unwrap();
    let r = model.dc_series_resistance_ohm().unwrap();
    for (a, b) in dc
        .admittance_s
        .iter()
        .zip([1. / r, -1. / r, -1. / r, 1. / r])
    {
        assert!((a.re / b - 1.).abs() < 1e-12);
        assert_eq!(a.im, 0.);
    }
    let mut maximum_refinement: f64 = 0.;
    for f in [1e6, 1e8, 2e9, 4e9, 6e9, 8e9, 10e9, 12e9, 14e9] {
        let coarse = model.response(f, 128).unwrap();
        let fine = model.response(f, 256).unwrap();
        for (a, b) in [
            (coarse.inner_impedance_ohm_m, fine.inner_impedance_ohm_m),
            (coarse.outer_impedance_ohm_m, fine.outer_impedance_ohm_m),
        ] {
            let a = Complex64::from(a);
            let b = Complex64::from(b);
            maximum_refinement = maximum_refinement.max((a - b).norm() / b.norm());
        }
        let s11 = Complex64::from(fine.scattering[0]);
        let s21 = Complex64::from(fine.scattering[2]);
        let absorbed = 1. - s11.norm_sqr() - s21.norm_sqr();
        assert!(absorbed > 0. && absorbed < 0.1);
        // Exact telegrapher power identity, independent Simpson loss integral.
        let loss_per_m = Complex64::from(fine.inner_impedance_ohm_m).re
            + Complex64::from(fine.outer_impedance_ohm_m).re;
        let count = 256;
        let mut integral = 0.;
        for i in 0..=count {
            let (_, current) = model
                .rms_voltage_current(&fine, model.length_m * i as f64 / count as f64)
                .unwrap();
            let weight = if i == 0 || i == count {
                1.
            } else if i % 2 == 0 {
                2.
            } else {
                4.
            };
            integral += weight * current.norm_sqr();
        }
        integral *= model.length_m / (3. * count as f64) * loss_per_m;
        assert!((integral / absorbed - 1.).abs() < 1e-9);
        let (e, h) = model.rms_fields(&fine, [0.0004, 0., 0.0005]).unwrap();
        assert_eq!(e[1], Complex64::new(0., 0.));
        assert_eq!(h[0], Complex64::new(0., 0.));
        assert!((e[0] / h[1]).re > 0.);
    }
    assert!(
        maximum_refinement <= 0.001,
        "frozen radial-reference refinement: {maximum_refinement}"
    );
}

#[test]
fn coax_reference_refuses_invalid_geometry_frequency_and_points() {
    let mut model = coupon();
    assert!(model.response(f64::NAN, 128).is_err());
    assert!(model.response(-1., 128).is_err());
    assert!(model.response(1e9, 1).is_err());
    let result = model.response(1e9, 128).unwrap();
    assert!(model.rms_fields(&result, [0., 0., 0.]).is_err());
    assert!(
        model
            .rms_voltage_current(&result, 2. * model.length_m)
            .is_err()
    );
    model.outer_radius_m = model.inner_radius_m;
    assert!(model.response(1e9, 128).is_err());
}

#[test]
fn native_scalar_points_preserve_si_roster_and_refuse_underflow() {
    use metaclaw_circuit::coupling::extraction::parse_native_scalar_points;
    let points = [[0.0002, 0., 0.0005], [0.0003, 0., 0.0005]];
    let native = "X Y Z scalar\n2e-4 0.0 5e-4 1.25e2\n.00030 0 .00050 -4\n";
    assert_eq!(
        parse_native_scalar_points(native, &points, 1e-12).unwrap(),
        [125., -4.]
    );
    assert!(
        parse_native_scalar_points(&native.replace("1.25e2", "1e-999"), &points, 1e-12).is_err()
    );
    assert!(parse_native_scalar_points(&native.replace("1.25e2", "nan"), &points, 1e-12).is_err());
    assert!(parse_native_scalar_points(&native.replace("2e-4", ".2"), &points, 1e-12).is_err());
    assert!(
        parse_native_scalar_points(&(native.to_owned() + "unexpected footer"), &points, 1e-12)
            .is_err()
    );
}

#[test]
fn diffusion_projection_preserves_positive_series_skin_loss_and_independent_rf_power() {
    use metaclaw_circuit::coupling::coax::{
        CoaxReductionControls, CoaxReductionMethod, reduce_uniform_coax,
    };
    use nalgebra::{DMatrix, DVector};
    let g = coupon();
    let controls = CoaxReductionControls {
        method: CoaxReductionMethod::DiffusionKrylov,
        sections: 2,
        skin_poles_per_conductor: 12,
        training_frequencies_hz: (0..48)
            .map(|i| 1e6 * (14_010_f64).powf(i as f64 / 47.))
            .collect(),
        minimum_pole_rad_s: 1e6,
        maximum_pole_rad_s: std::f64::consts::TAU * 14.01e9,
        maximum_iterations: 4096,
        kkt_tolerance: 1e-12,
        low_frequency_moment_weight: 100.,
        maximum_hz: 14.01e9,
        radial_cells: 256,
        plan_identity: "frozen-positive-diffusion-series-impedance-regression".into(),
    };
    let reduced = reduce_uniform_coax(&g, &controls).unwrap();
    assert!(!reduced.physical_qualified);
    assert_eq!(reduced.model.states, 51);
    for skin in [&reduced.inner, &reduced.outer] {
        assert!(skin.dc_ohm_m > 0.);
        assert!(
            skin.terms
                .iter()
                .all(|t| t.resistance_ohm_m >= 0. && t.pole_rad_s > 0.)
        );
    }
    let prepared = reduced.model.prepare_admittance().unwrap();
    for f in [0., 1e6, 1e8, 2e9, 4e9, 6e9, 8e9, 10e9, 12e9, 14.01e9] {
        let expected = g.response(f, 256).unwrap();
        let y = prepared.admittance(f).unwrap();
        for (actual, reference) in y.iter().zip(&expected.admittance_s) {
            assert!((*actual - Complex64::from(*reference)).norm() <= 0.001);
        }
        let mut terminated = DMatrix::from_row_slice(2, 2, &y);
        terminated[(0, 0)] += 1. / 50.;
        terminated[(1, 1)] += 1. / 50.;
        let voltage = terminated
            .lu()
            .solve(&DVector::from_vec(vec![
                Complex64::new(2. / 50_f64.sqrt(), 0.),
                Complex64::default(),
            ]))
            .unwrap();
        let power = reduced
            .model
            .port_power(f, voltage.as_slice())
            .unwrap()
            .entering_w;
        let reference = 1.
            - Complex64::from(expected.scattering[0]).norm_sqr()
            - Complex64::from(expected.scattering[1]).norm_sqr();
        assert!(reference > 0.);
        assert!(
            (power / reference - 1.).abs() <= 0.03,
            "independent matched-port finite-conductor loss at {f}Hz"
        );
    }
    assert!(prepared.admittance(14.02e9).is_err());
    let mut invalid = controls;
    invalid.sections = 8;
    assert!(reduce_uniform_coax(&g, &invalid).is_err());
}
