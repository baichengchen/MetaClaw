use metaclaw_circuit::{
    DaeModel,
    hb::Fourier,
    linear,
    microstrip::*,
    network::{Element, Network, ScaledModel},
    numerics::NewtonOptions,
    scattering::{self, Port},
};
use num_complex::Complex64 as Z;
fn parameters() -> MicrostripParameters {
    serde_json::from_value(serde_json::json!({"model":MODEL,"width_m":0.001,"height_m":0.0005,"length_m":0.05,"relative_permittivity":4.4,"thickness_m":0.000035,"conductivity_s_m":58e6,"loss_tangent":0.02})).unwrap()
}
fn network(p: MicrostripParameters) -> Network {
    Network {
        node_count: 2,
        elements: vec![Element::MicrostripDispersive {
            positive_a: Some(0),
            negative_a: None,
            positive_b: Some(1),
            negative_b: None,
            parameters: Box::new(p),
        }],
    }
}
fn ports(refs: [f64; 2]) -> Vec<Port> {
    (0..2)
        .map(|i| Port {
            id: format!("P{i}"),
            positive: Some(i),
            negative: None,
            reference_ohms: refs[i],
        })
        .collect()
}
fn near(a: Z, b: Z, t: f64) {
    assert!((a - b).norm() <= t, "{a} != {b}; tolerance {t}");
}
fn rz(v: &Fourier) -> Z {
    Z::new(v.re, v.im)
}
fn abcd_s(q: &MicrostripPoint, r: [f64; 2]) -> [[Z; 2]; 2] {
    let [a, b, c, d] = [q.a, q.b, q.c, q.d];
    let [x, y] = r;
    let den = a * y + b + c * x * y + d * x;
    let cross = 2. * (x * y).sqrt() / den;
    [
        [
            (a * y + b - c * x * y - d * x) / den,
            cross * (a * d - b * c),
        ],
        [cross, (-a * y + b - c * x * y + d * x) / den],
    ]
}
#[test]
fn dielectric_reference_and_relaxation_limits() {
    let p = parameters();
    near(p.dielectric(1e9).unwrap(), Z::new(4.4, -0.088), 1e-13);
    let low = p.dielectric(0.).unwrap();
    assert_eq!(low.im, 0.);
    assert!(low.re > 4.4);
    let high = p.dielectric(1e18).unwrap();
    assert!(high.re < 4.4);
    assert!(high.im.abs() < 1e-6);
}
#[test]
fn geometry_boundaries_and_dispersive_material_domain_fail_closed() {
    for er in [1., 2., 16., 18.] {
        for u in [0.1, 1., 10.] {
            let mut p = parameters();
            p.relative_permittivity = er;
            p.width_m = p.height_m * u;
            p.thickness_m = 0.;
            p.loss_tangent = 0.;
            for f in [0., 1e-3, 1e9, 20e9] {
                let q = p.at_frequency(f).unwrap();
                assert!(q.impedance_ohms.re > 0.);
                let s = abcd_s(&q, [50., 75.]);
                for j in 0..2 {
                    assert!((s[0][j].norm_sqr() + s[1][j].norm_sqr() - 1.).abs() < 1e-10);
                }
            }
        }
    }
    let mut p = parameters();
    p.relative_permittivity = 18.;
    p.loss_tangent = 0.1;
    assert!(p.at_frequency(1.).is_err());
    p.relative_permittivity = 16.;
    p.dispersion = Dispersion::Yamashita;
    assert!(p.at_frequency(1.).is_err());
    p.dispersion = Dispersion::KirschningJansen;
    assert!(
        p.at_frequency(50e9)
            .unwrap_err()
            .to_string()
            .contains("attenuation")
    );
    for kind in [Dispersion::KirschningJansen, Dispersion::Kobayashi] {
        let mut foam = parameters();
        foam.relative_permittivity = 1.03;
        foam.width_m = foam.height_m;
        foam.thickness_m = 0.;
        foam.loss_tangent = 0.;
        foam.dispersion = kind;
        assert!(
            foam.at_frequency(1e6)
                .unwrap_err()
                .to_string()
                .contains("positive real branch")
        );
        foam.relative_permittivity = 1.;
        assert!(foam.at_frequency(20e9).is_ok());
    }
}
#[test]
fn zero_thickness_pec_recovers_frozen_hj_and_exact_dc() {
    let mut p = parameters();
    p.thickness_m = 0.;
    p.loss_tangent = 0.;
    p.conductivity_s_m = 1e50;
    let hj = metaclaw_circuit::transmission_line::quasistatic_microstrip(
        "hj_quasistatic_pec_v1",
        p.width_m,
        p.height_m,
        p.length_m,
        p.relative_permittivity,
    )
    .unwrap();
    let q = p.at_frequency(0.).unwrap();
    near(q.impedance_ohms, Z::new(hj.impedance_ohms, 0.), 1e-12);
    near(
        q.effective_permittivity,
        Z::new(hj.effective_relative_permittivity, 0.),
        1e-12,
    );
    assert_eq!(q.a, Z::new(1., 0.));
    assert_eq!(q.b, Z::new(0., 0.));
    assert_eq!(q.c, Z::new(0., 0.));
    let mut zero = p.clone();
    zero.length_m = 0.;
    let q = zero.at_frequency(20e9).unwrap();
    assert_eq!(q.a, Z::new(1., 0.));
    assert_eq!(q.b, Z::new(0., 0.));
}
#[test]
fn finite_conductor_dc_and_low_frequency_limits() {
    let p = parameters();
    let expected = p.length_m / p.width_m / p.thickness_m / p.conductivity_s_m;
    let dc = p.at_frequency(0.).unwrap();
    near(dc.b, Z::new(expected, 0.), 1e-15);
    for f in [1e-9, 1e-6, 1e-3] {
        let q = p.at_frequency(f).unwrap();
        near(q.b, dc.b, 1e-9);
        near(q.a, dc.a, 1e-8);
        near(q.c, dc.c, 1e-8);
    }
    // Analytic DC divider, including direction of both entering currents.
    let mut n = network(p);
    n.elements.push(Element::VoltageSource {
        positive: Some(0),
        negative: None,
    });
    n.elements.push(Element::Resistor {
        positive: Some(1),
        negative: None,
        ohms: 50.,
    });
    let mut source = vec![0.; n.dimension()];
    source[n.branch_equation(1).unwrap()] = 1.;
    let op = linear::operating_point(
        &n,
        &source,
        &vec![0.; n.dimension()],
        &NewtonOptions::default(),
    )
    .unwrap();
    assert!((op.state[1] - 50. / (50. + expected)).abs() < 1e-10);
    assert!((op.state[2] - 1. / (50. + expected)).abs() < 1e-10);
    assert!((op.state[3] + 1. / (50. + expected)).abs() < 1e-10);
}
#[test]
fn conductivity_thickness_and_roughness_controls_change_the_real_operator() {
    let mut p = parameters();
    let smooth = p.at_frequency(10e9).unwrap();
    p.roughness_model = RoughnessModel::Hammerstad;
    p.roughness_m = 1e-6;
    assert!(p.at_frequency(10e9).unwrap().propagation_per_m.re > smooth.propagation_per_m.re);
    p.roughness_m = 0.;
    p.thickness_m = 1e-6;
    assert!(p.dc_resistance_ohms().unwrap() > 0.8);
    p.thickness_m = 1e-9;
    assert_eq!(p.dc_resistance_ohms().unwrap(), 0.);
    p.thickness_m = 35e-6;
    p.conductivity_s_m = 4.1e17;
    assert_eq!(p.dc_resistance_ohms().unwrap(), 0.);
    p.loss_tangent = 0.;
    assert_eq!(p.at_frequency(10e9).unwrap().propagation_per_m.re, 0.);
}
#[test]
fn all_dispersion_choices_are_reciprocal_passive_and_conjugate() {
    for d in [
        Dispersion::KirschningJansen,
        Dispersion::Kobayashi,
        Dispersion::Yamashita,
    ] {
        for loss in [
            DielectricLossModel::DjordjevicSvensson,
            DielectricLossModel::FrequencyIndependent,
        ] {
            let mut p = parameters();
            p.dispersion = d;
            p.dielectric_loss_model = loss;
            for f in [1e3, 1e6, 1e8, 1e9, 5e9, 10e9, 20e9] {
                let q = p.at_frequency(f).unwrap();
                let nq = p.at_frequency(-f).unwrap();
                near(q.a.conj(), nq.a, 1e-12);
                near(q.b.conj(), nq.b, 1e-12);
                near(q.c.conj(), nq.c, 1e-12);
                near(q.a * q.d - q.b * q.c, Z::new(1., 0.), 1e-10);
                for refs in [[50., 50.], [25., 100.]] {
                    let s = abcd_s(&q, refs);
                    near(s[0][1], s[1][0], 1e-10);
                    let h00 = 1. - s[0][0].norm_sqr() - s[1][0].norm_sqr();
                    let h11 = 1. - s[0][1].norm_sqr() - s[1][1].norm_sqr();
                    let h01 = -(s[0][0].conj() * s[0][1] + s[1][0].conj() * s[1][1]);
                    assert!(
                        h00 >= -1e-10 && h11 >= -1e-10 && h00 * h11 - h01.norm_sqr() >= -1e-10,
                        "nonpassive {d:?} {loss:?} {f}: {s:?}"
                    );
                }
            }
        }
    }
}
#[test]
fn mna_matches_abcd_with_unequal_references_and_scaled_coordinates() {
    let p = parameters();
    let n = network(p.clone());
    let size = n.dimension();
    let state_scales = vec![0.3, 2.7, 0.01, 0.2];
    let row_scales = vec![0.004, 0.02, 0.4, 3.];
    for scaled in [false, true] {
        let model = ScaledModel {
            model: n.clone(),
            state_scales: if scaled {
                state_scales.clone()
            } else {
                vec![1.; size]
            },
            equation_scales: if scaled {
                row_scales.clone()
            } else {
                vec![1.; size]
            },
        };
        let op = linear::operating_point(
            &model,
            &vec![0.; size],
            &vec![0.; size],
            &NewtonOptions::default(),
        )
        .unwrap();
        let fs = [1e-3, 1e6, 1e9, 5e9, 20e9];
        let refs = [50., 75.];
        let report = scattering::analyze(
            &model,
            &op,
            &NewtonOptions::default(),
            2,
            &model.state_scales,
            &model.equation_scales,
            &ports(refs),
            &fs,
        )
        .unwrap();
        for (r, f) in report.responses.iter().zip(fs) {
            let want = abcd_s(&p.at_frequency(f).unwrap(), refs);
            for i in 0..2 {
                for j in 0..2 {
                    near(rz(&r.s[i][j]), want[i][j], 1e-10);
                }
            }
        }
    }
}
#[test]
fn rejects_unimplemented_options_and_invalid_geometry_without_legacy_fallback() {
    let p = parameters();
    let mut json = serde_json::to_value(&p).unwrap();
    json["cover_height_m"] = serde_json::json!(0.001);
    assert!(serde_json::from_value::<MicrostripParameters>(json).is_err());
    let mut json = serde_json::to_value(&p).unwrap();
    json["roughness_model"] = serde_json::json!("multilevel_hemispherical");
    assert!(serde_json::from_value::<MicrostripParameters>(json).is_err());
    for f in [f64::NAN, f64::INFINITY, 100.1e9] {
        assert!(p.at_frequency(f).is_err());
    }
    for change in 0..8 {
        let mut q = p.clone();
        match change {
            0 => q.width_m = 0.,
            1 => q.height_m = f64::NAN,
            2 => q.length_m = -1.,
            3 => q.relative_permittivity = 19.,
            4 => q.thickness_m = 0.001,
            5 => q.loss_tangent = -0.01,
            6 => q.model = "hj_quasistatic_pec_v1".into(),
            _ => q.conductivity_s_m = 0.,
        };
        assert!(q.validate().is_err());
    }
    let n = network(p);
    assert!(n.admit_time_domain().is_err());
    assert!(n.admit_harmonic_balance().is_err());
}
#[test]
fn wheeler_model_has_explicit_skin_domain_and_passive_microwave_response() {
    let mut p = parameters();
    p.conductor_model = ConductorModel::WheelerIncremental;
    assert!(p.at_frequency(1e6).is_err());
    assert!(p.at_frequency(0.).is_ok());
    for f in [1e8, 1e9, 5e9, 20e9] {
        let q = p.at_frequency(f).unwrap();
        let s = abcd_s(&q, [50., 75.]);
        for j in 0..2 {
            assert!(s[0][j].norm_sqr() + s[1][j].norm_sqr() <= 1. + 1e-10);
        }
        assert!(q.propagation_per_m.re > 0.);
        near(q.a, p.at_frequency(-f).unwrap().a.conj(), 1e-12);
    }
    p.thickness_m = 1e-6;
    assert!(p.at_frequency(20e9).is_err());
    p.conductor_model = ConductorModel::LeeItohInternalImpedance;
    assert!(p.at_frequency(20e9).is_ok());
}
#[test]
fn lossy_line_jacobian_and_sampled_em_composition_are_consistent() {
    let p = parameters();
    let n = network(p.clone());
    let x = [0.7, -0.2, 0.004, -0.003];
    let jac = n.analytic_jacobian(&x).unwrap().unwrap();
    let mut analytic = vec![vec![0.; 4]; 4];
    for (i, j, v) in jac.current {
        analytic[i][j] += v;
    }
    for j in 0..4 {
        let mut xp = x;
        let mut xm = x;
        xp[j] += 1e-5;
        xm[j] -= 1e-5;
        let mut fp = [0.; 4];
        let mut fm = [0.; 4];
        n.current(&xp, &mut fp).unwrap();
        n.current(&xm, &mut fm).unwrap();
        for i in 0..4 {
            assert!(
                (analytic[i][j] - (fp[i] - fm[i]) / 2e-5).abs()
                    <= 1e-10 + 1e-8 * analytic[i][j].abs()
            );
        }
    }
    let fs = [1e9, 5e9, 20e9];
    let samples = fs
        .iter()
        .map(|f| serde_json::json!({"frequency_hz":f,"s":[{"re":-1./3.,"im":0.}]}))
        .collect::<Vec<_>>();
    let value = serde_json::json!({"schema":"metaclaw.circuit-request/1","network":n,"state_scales":[1.,1.,1.,1.],"equation_scales":[1.,1.,1.,1.],"em":null,"analysis":{"kind":"sampled_scattering","ports":[{"id":"input","positive":0,"negative":null,"reference_ohms":50.}],"frequencies_hz":fs,"sampled_networks":[{"id":"load","source":{"kind":"em_simulation","job_id":"test","native_run_id":"not_native","candidate_id":"test","scene_id":"test","scene_revision":1,"solver":"analytic","geometry_artifact":"fixture","network_artifact":"fixture","limitations":["Analytic test fixture"]},"port_names":["load"],"terminals":[{"positive":1,"negative":null}],"reference_ohms":[50.],"wave_convention":"power-rms:+jwt","samples":samples}],"options":NewtonOptions::default()}});
    let output = metaclaw_circuit::job::execute(serde_json::from_value(value).unwrap()).unwrap();
    for (r, f) in output["result"]["scattering"]["responses"]
        .as_array()
        .unwrap()
        .iter()
        .zip(fs)
    {
        let q = p.at_frequency(f).unwrap();
        let zin = (q.a * 25. + q.b) / (q.c * 25. + q.d);
        let want = (zin - 50.) / (zin + 50.);
        let v = &r["s"][0][0];
        near(
            Z::new(v["re"].as_f64().unwrap(), v["im"].as_f64().unwrap()),
            want,
            1e-10,
        );
    }
    assert_eq!(output["result"]["distributed_models"][0]["model"], MODEL);
}

// Native datasets are private retained evidence, supplied only by the reference
// owner. This opt-in harness compares the real MNA output and exports derived
// line quantities to the same retained run. It never launches native software.
#[test]
#[ignore = "requires METACLAW_MLIN_REFERENCE_CASES and METACLAW_MLIN_COMPARISON_OUTPUT"]
fn retained_native_case_export() {
    let input = std::env::var("METACLAW_MLIN_REFERENCE_CASES").unwrap();
    let out = std::env::var("METACLAW_MLIN_COMPARISON_OUTPUT").unwrap();
    let cases: serde_json::Value = serde_json::from_slice(&std::fs::read(input).unwrap()).unwrap();
    let mut result = vec![];
    for case in cases.as_array().unwrap() {
        let p: MicrostripParameters = serde_json::from_value(case["parameters"].clone()).unwrap();
        let refs: [f64; 2] = serde_json::from_value(case["port_refs_ohms"].clone()).unwrap();
        let fs: Vec<f64> = serde_json::from_value(case["frequencies_hz"].clone()).unwrap();
        if fs.is_empty() {
            result.push(serde_json::json!({"name":case["name"],"rows":[]}));
            continue;
        }
        let n = network(p.clone());
        let op = linear::operating_point(&n, &vec![0.; 4], &vec![0.; 4], &NewtonOptions::default())
            .unwrap();
        let report = scattering::analyze(
            &n,
            &op,
            &NewtonOptions::default(),
            2,
            &vec![1.; 4],
            &vec![1.; 4],
            &ports(refs),
            &fs,
        )
        .unwrap();
        let rows=report.responses.iter().zip(fs).map(|(r,f)|{let q=p.at_frequency(f).unwrap();let expected=abcd_s(&q,refs);for i in 0..2 {for j in 0..2 {near(rz(&r.s[i][j]),expected[i][j],1e-10);}}serde_json::json!({"frequency_hz":f,"s":r.s.iter().map(|row|row.iter().map(|z|[z.re,z.im]).collect::<Vec<_>>()).collect::<Vec<_>>(),"gamma":[q.propagation_per_m.re,q.propagation_per_m.im],"zc":[q.impedance_ohms.re,q.impedance_ohms.im]})}).collect::<Vec<_>>();
        result.push(serde_json::json!({"name":case["name"],"rows":rows}));
    }
    std::fs::write(out, serde_json::to_vec_pretty(&result).unwrap()).unwrap();
}
