//! Manufactured TEM-shaped terminal fields with an independent passive-RC oracle.
use metaclaw_circuit::{
    coupling::coax::{
        CoherentLossDrive, CoherentPortPlaneFields, UniformCoax, balanced_loss_sources,
        calibrate_coherent_port_planes, coherent_port_plane_roster,
    },
    hb::Fourier,
};
use num_complex::Complex64 as C;
use serde_json::Value;

fn number(v: &Value) -> f64 {
    v.as_str().unwrap().parse().unwrap()
}
fn matrix(v: &Value) -> Vec<C> {
    v.as_array()
        .unwrap()
        .iter()
        .flat_map(|row| row.as_array().unwrap())
        .map(|z| C::new(number(&z["re"]), number(&z["im"])))
        .collect()
}
fn fixture() -> (UniformCoax, Value) {
    let modal: Value = serde_json::from_str(include_str!(
        "fixtures/coax-planar-modal/golden-subset.json"
    ))
    .unwrap();
    let g = serde_json::from_value(modal["geometry"].clone()).unwrap();
    let f =
        serde_json::from_str(include_str!("fixtures/balanced-field-loss/reference.json")).unwrap();
    (g, f)
}
fn fields(g: &UniformCoax, f: &Value, source: CoherentLossDrive) -> CoherentPortPlaneFields {
    let a = source.incident_wave_sqrt_w.map(C::from);
    // The 80-digit fixture independently gives V=A*a and I=Y*V.
    let av = matrix(&f["A_RMS_V_per_sqrt_W"]);
    let y = matrix(&f["known_Y_Siemens"]);
    let v = [av[0] * a[0] + av[1] * a[1], av[2] * a[0] + av[3] * a[1]];
    let i = [y[0] * v[0] + y[1] * v[1], y[2] * v[0] + y[3] * v[1]];
    let roster = coherent_port_plane_roster(g).unwrap();
    let mut electric = Vec::new();
    let mut magnetic = Vec::new();
    for p in &roster.points_m {
        let port = usize::from(p[2] == g.length_m);
        let r = p[0].hypot(p[1]);
        let er = 2_f64.sqrt() * v[port] / (r * (g.outer_bore_radius_m / g.inner_radius_m).ln());
        let sign = if port == 0 { 1. } else { -1. };
        let h = sign * 2_f64.sqrt() * i[port] / (std::f64::consts::TAU * r);
        electric.push([er * p[0] / r, er * p[1] / r, C::default()].map(Fourier::from));
        magnetic.push([-h * p[1] / r, h * p[0] / r, C::default()].map(Fourier::from));
    }
    CoherentPortPlaneFields {
        frequency_hz: 2e9,
        source,
        points_m: roster.points_m,
        groups: roster.groups,
        electric_peak: electric,
        magnetic_peak: magnetic,
        field_convention: "HFSS-FieldsCalculator-peak:+jwt".into(),
    }
}
fn scattering(f: &Value) -> Vec<Fourier> {
    matrix(&f["S_at_real_50ohm_references"])
        .into_iter()
        .map(Fourier::from)
        .collect()
}
fn phase_source() -> CoherentLossDrive {
    CoherentLossDrive {
        role: "quadrature_phase".into(),
        incident_wave_sqrt_w: [C::new(0.5_f64.sqrt(), 0.), C::new(0., 0.5_f64.sqrt())]
            .map(Fourier::from),
        port_powers_w: [0.5, 0.5],
        port_phases_deg: [0., 90.],
    }
}
#[test]
fn independent_rc_coherent_fields_calibrate_both_actual_planes_and_balanced_drives() {
    let (g, f) = fixture();
    let s = scattering(&f);
    let plan = balanced_loss_sources(2.00433101305e-9, 0.1812579300258, 1e-20).unwrap();
    for source in plan.drives.into_iter().chain([phase_source()]) {
        let data = fields(&g, &f, source);
        let audit = calibrate_coherent_port_planes(&g, &s, &data).unwrap();
        assert!(audit.numerical_calibration_accepted && !audit.physical_qualified);
        assert!(audit.voltage_normalized_error < 0.001);
        assert!(audit.current_normalized_error < 1e-11);
        assert!(audit.voltage_quadrature_indicator < 0.003);
        assert!(audit.incident_normalized_power_residual < 0.001);
        assert_eq!(data.points_m.len(), 384);
        assert!(
            data.points_m
                .iter()
                .all(|p| p[2] == 0. || p[2] == g.length_m)
        );
    }
}
#[test]
fn port_two_sign_peak_rms_and_complex_source_mutations_fail_calibration() {
    let (g, f) = fixture();
    let s = scattering(&f);
    let original = fields(&g, &f, phase_source());
    let mut wrong = original.clone();
    for (p, h) in wrong.points_m.iter().zip(&mut wrong.magnetic_peak) {
        if p[2] == g.length_m {
            for z in h {
                z.re = -z.re;
                z.im = -z.im;
            }
        }
    }
    let result = calibrate_coherent_port_planes(&g, &s, &wrong).unwrap();
    assert!(!result.numerical_calibration_accepted && result.current_normalized_error > 1.);
    let mut wrong = original.clone();
    for v in wrong
        .electric_peak
        .iter_mut()
        .chain(&mut wrong.magnetic_peak)
        .flatten()
    {
        v.re *= 2_f64.sqrt();
        v.im *= 2_f64.sqrt();
    }
    assert!(
        !calibrate_coherent_port_planes(&g, &s, &wrong)
            .unwrap()
            .numerical_calibration_accepted
    );
    let mut wrong = original.clone();
    wrong.source.port_phases_deg[1] = -90.;
    wrong.source.incident_wave_sqrt_w[1].im *= -1.;
    assert!(
        !calibrate_coherent_port_planes(&g, &s, &wrong)
            .unwrap()
            .numerical_calibration_accepted
    );
    let mut wrong = original;
    wrong.source.port_powers_w = [0.25, 0.25];
    assert!(calibrate_coherent_port_planes(&g, &s, &wrong).is_err());
}
#[test]
fn interior_planes_foreign_groups_missing_or_nonfinite_fields_are_not_port_calibration() {
    let (g, f) = fixture();
    let s = scattering(&f);
    let original = fields(&g, &f, phase_source());
    let mut wrong = original.clone();
    wrong.points_m[0][2] = g.length_m / 4.;
    assert!(calibrate_coherent_port_planes(&g, &s, &wrong).is_err());
    let mut wrong = original.clone();
    wrong.groups.swap(0, 1);
    assert!(calibrate_coherent_port_planes(&g, &s, &wrong).is_err());
    let mut wrong = original.clone();
    wrong.electric_peak.pop();
    assert!(calibrate_coherent_port_planes(&g, &s, &wrong).is_err());
    let mut wrong = original.clone();
    wrong.magnetic_peak[0][0].re = f64::NAN;
    assert!(calibrate_coherent_port_planes(&g, &s, &wrong).is_err());
    let mut wrong = original;
    wrong.field_convention = "RMS".into();
    assert!(calibrate_coherent_port_planes(&g, &s, &wrong).is_err());
    let mut wrong = fields(&g, &f, phase_source());
    wrong.source.incident_wave_sqrt_w[0] = Fourier { re: 1e-200, im: 0. };
    wrong.source.port_powers_w[0] = 0.;
    assert!(calibrate_coherent_port_planes(&g, &s, &wrong).is_err());
    let mut wrong_geometry = g.clone();
    wrong_geometry.inner_radius_m = 0.;
    assert!(coherent_port_plane_roster(&wrong_geometry).is_err());
    let mut wrong_geometry = g.clone();
    wrong_geometry.reference_ohms = 75.;
    assert!(
        calibrate_coherent_port_planes(&wrong_geometry, &s, &fields(&g, &f, phase_source()))
            .is_err()
    );
}
