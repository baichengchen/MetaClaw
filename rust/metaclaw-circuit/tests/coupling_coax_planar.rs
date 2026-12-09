//! Source-law independence, exact bulk resistance and explicit RF/DC admission.
use metaclaw_circuit::coupling::coax::{PlanarCoaxControls, UniformCoax, reduce_planar_coax};
use num_complex::Complex64 as C;
fn geometry() -> UniformCoax {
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
fn source_completed_planar_operator_preserves_dc_and_refuses_unqualified_lowband() {
    let g = geometry();
    let c = PlanarCoaxControls {
        spectral_terms: 16384,
        projection_shifts_hz: vec![1e8, 2.7e8, 7.3e8, 1.98e9, 5.27e9, 14.01e9],
        sections: 2,
        minimum_hz: 1e8,
        maximum_hz: 14.01e9,
        plan_identity: "source-law-unit-not-native".into(),
    };
    let r = reduce_planar_coax(&g, &c).unwrap();
    assert!(!r.native_coefficients_fitted && !r.physical_qualified);
    assert_eq!(r.model.states, 51);
    r.model.validate().unwrap();
    let dc = (r.inner.dc_ohm_m + r.outer.dc_ohm_m) * g.length_m;
    assert!((dc / g.dc_series_resistance_ohm().unwrap() - 1.).abs() < 1e-12);
    assert!(
        r.model
            .admit_frequencies(&[0., 1e8, 2e9, 14.01e9, -2e9])
            .is_ok()
    );
    assert!(r.model.admit_frequencies(&[1e6]).is_err());
    assert!(r.model.admit_frequencies(&[14.02e9]).is_err());
    for f in [1e8, 137.13e6, 1e9, 3.17e9, 9.13e9, 14.01e9] {
        let exact = g.planar_completion_response(f).unwrap();
        let half = g.half_space_response(f).unwrap();
        for (model, expected) in [
            (&r.inner, exact.inner_impedance_ohm_m),
            (&r.outer, exact.outer_impedance_ohm_m),
        ] {
            let expected = C::from(expected);
            assert!((model.value(f) - expected).norm() / expected.norm() < 0.001);
        }
        assert!(
            (C::from(exact.inner_impedance_ohm_m) - C::from(half.inner_impedance_ohm_m)).norm()
                < 1e-8
        );
        assert!(
            r.model
                .admittance(f)
                .unwrap()
                .iter()
                .all(|v| v.re.is_finite() && v.im.is_finite())
        );
    }
    let cylinder = g.response(1e8, 256).unwrap();
    let half = g.half_space_response(1e8).unwrap();
    assert!((C::from(cylinder.admittance_s[0]) - C::from(half.admittance_s[0])).norm() > 0.001);
    assert!(g.half_space_response(0.).is_err());
    let mut bad = c;
    bad.projection_shifts_hz[0] = f64::NAN;
    assert!(reduce_planar_coax(&g, &bad).is_err());
}
