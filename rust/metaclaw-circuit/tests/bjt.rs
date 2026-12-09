use metaclaw_circuit::Error;
use metaclaw_circuit::devices::bjt::{
    BOLTZMANN_J_PER_K, BjtParameters, BjtPolarity, BjtThermalConvention, ELEMENTARY_CHARGE_C,
    JunctionChargeParameters,
};

fn parameters() -> BjtParameters {
    BjtParameters {
        forward_beta: 120.,
        reverse_beta: 3.,
        base_emitter: JunctionChargeParameters {
            zero_bias_capacitance_f: 2e-12,
            transit_time_s: 2e-10,
            ..JunctionChargeParameters::default()
        },
        base_collector: JunctionChargeParameters {
            zero_bias_capacitance_f: 1e-12,
            transit_time_s: 5e-10,
            ..JunctionChargeParameters::default()
        },
        ..BjtParameters::default()
    }
}
fn relative(a: f64, b: f64) -> f64 {
    (a - b).abs() / a.abs().max(b.abs()).max(1e-300)
}

#[test]
fn forward_reverse_and_saturation_match_independent_ebers_moll_currents() {
    let p = parameters();
    let t = p.reference_temperature_k;
    let vt = BOLTZMANN_J_PER_K * t / ELEMENTARY_CHARGE_C;
    let forward = p.evaluate([0.7, 0.7, 0.], t).unwrap();
    assert!(
        relative(
            forward.currents_a[0] / forward.currents_a[1],
            p.forward_beta
        ) < 1e-10
    );
    let reverse = p.evaluate([0., 0.7, 0.7], t).unwrap();
    assert!(
        relative(
            reverse.currents_a[2] / reverse.currents_a[1],
            p.reverse_beta
        ) < 1e-10
    );
    for (vbe, vbc) in [(0.7, -0.5), (0.65, 0.6), (-0.2, 0.65), (-1., -2.)] {
        let r = p.evaluate([vbe - vbc, vbe, 0.], t).unwrap();
        let af = p.forward_beta / (1. + p.forward_beta);
        let ar = p.reverse_beta / (1. + p.reverse_beta);
        let diode_f = p.saturation_current_a / af * ((vbe / vt).exp() - 1.);
        let diode_r = p.saturation_current_a / ar * ((vbc / vt).exp() - 1.);
        let expected_ic = af * diode_f - diode_r;
        let expected_ie = -diode_f + ar * diode_r;
        assert!(relative(r.currents_a[0], expected_ic) < 1e-10);
        assert!(relative(r.currents_a[2], expected_ie) < 1e-10);
        assert_eq!((r.currents_a[0] + r.currents_a[1]) + r.currents_a[2], 0.);
        assert_eq!((r.charges_c[0] + r.charges_c[1]) + r.charges_c[2], 0.);
    }
}

#[test]
fn collector_and_base_signs_incremental_gm_and_gauge_invariance() {
    let p = parameters();
    let t = p.reference_temperature_k;
    let bias = [1.2, 0.7, 0.];
    let r = p.evaluate(bias, t).unwrap();
    assert!(r.currents_a[0] > 0. && r.currents_a[1] > 0. && r.currents_a[2] < 0.);
    let h = 1e-6;
    let plus = p.evaluate([bias[0], bias[1] + h, bias[2]], t).unwrap();
    let minus = p.evaluate([bias[0], bias[1] - h, bias[2]], t).unwrap();
    let gm = (plus.currents_a[0] - minus.currents_a[0]) / (2. * h);
    let analytic = r.forward_transport_conductance_s
        - r.reverse_transport_conductance_s * (1. + 1. / p.reverse_beta);
    assert!(
        relative(gm, analytic) < 1e-7,
        "gm relative error {}",
        relative(gm, analytic)
    );
    let shifted = p.evaluate([4.2, 3.7, 3.], t).unwrap();
    for (a, b) in r.currents_a.iter().zip(shifted.currents_a) {
        assert!(relative(*a, b) < 1e-12);
    }
    eprintln!(
        "BJT forward gm={gm:.12e} S; finite-difference/analytic relative error={:.12e}",
        relative(gm, analytic)
    );
}

#[test]
fn terminal_charge_jacobian_and_diffusion_charge_match_independent_derivatives() {
    let p = parameters();
    let t = p.reference_temperature_k;
    let bias = [1.2, 0.7, 0.];
    let r = p.evaluate(bias, t).unwrap();
    assert!(
        relative(
            r.diffusion_charges_c[0],
            p.base_emitter.transit_time_s * r.transport_currents_a[0]
        ) < 1e-12
    );
    assert!(
        relative(
            r.diffusion_charges_c[1],
            p.base_collector.transit_time_s * r.transport_currents_a[1]
        ) < 1e-12
    );
    let [cbe, cbc] = r.junction_capacitances_f;
    let expected = [[cbc, -cbc, 0.], [-cbc, cbe + cbc, -cbe], [0., -cbe, cbe]];
    let h = 1e-6;
    let mut max_error = 0_f64;
    for col in 0..3 {
        let mut plus = bias;
        plus[col] += h;
        let mut minus = bias;
        minus[col] -= h;
        let a = p.evaluate(plus, t).unwrap();
        let b = p.evaluate(minus, t).unwrap();
        for (row, expected_row) in expected.iter().enumerate() {
            let measured = (a.charges_c[row] - b.charges_c[row]) / (2. * h);
            if expected_row[col] != 0. {
                max_error = max_error.max(relative(measured, expected_row[col]));
                assert!(relative(measured, expected_row[col]) < 1e-7);
            } else {
                assert!(measured.abs() < 1e-18);
            }
        }
    }
    eprintln!("BJT full terminal-charge Jacobian maximum relative error={max_error:.12e}");
}

#[test]
fn depletion_charge_capacitance_and_slope_are_continuous_at_fc() {
    let p = parameters();
    for grading in [0., 0.33, 0.5, 1.] {
        let j = JunctionChargeParameters {
            grading_coefficient: grading,
            ..p.base_emitter.clone()
        };
        let boundary = j.forward_coefficient * j.built_in_potential_v;
        let h = 1e-9;
        let a = j.depletion(boundary - h).unwrap();
        let b = j.depletion(boundary).unwrap();
        let c = j.depletion(boundary + h).unwrap();
        assert!((c[0] - a[0]).abs() / (j.zero_bias_capacitance_f * j.built_in_potential_v) < 1e-7);
        assert!(relative(a[1], c[1]) < 1e-7);
        let derivative = (c[0] - a[0]) / (2. * h);
        assert!(relative(derivative, b[1]) < 1e-7);
        if grading != 0. {
            assert!(relative(a[2], c[2]) < 1e-7);
        }
    }
    // log1p/expm1 retain charge when V/phi is below machine epsilon.
    let tiny = p.base_emitter.depletion(1e-18).unwrap();
    assert!(relative(tiny[0], p.base_emitter.zero_bias_capacitance_f * 1e-18) < 1e-12);
}

#[test]
fn npn_pnp_mirror_and_terminal_charge_are_exactly_conservative() {
    let npn = parameters();
    let pnp = BjtParameters {
        polarity: BjtPolarity::Pnp,
        ..npn.clone()
    };
    for v in [
        [1.2, 0.7, 0.],
        [0.1, 0.7, 0.],
        [-0.1, -0.7, 0.],
        [0., 0., 0.],
    ] {
        let a = npn.evaluate(v, 300.15).unwrap();
        let b = pnp.evaluate(v.map(|v| -v), 300.15).unwrap();
        for i in 0..3 {
            assert_eq!(a.currents_a[i], -b.currents_a[i]);
            assert_eq!(a.charges_c[i], -b.charges_c[i]);
        }
        assert_eq!(a.currents_a.into_iter().sum::<f64>(), 0.);
        assert_eq!(a.charges_c.into_iter().sum::<f64>(), 0.);
    }
}

#[test]
fn explicit_temperature_law_is_finite_and_unadmitted_domains_refuse() {
    let p = parameters();
    let nominal = p.evaluate([1.2, 0.7, 0.], 300.15).unwrap();
    let warm = p.evaluate([1.2, 0.7, 0.], 350.).unwrap();
    assert!(warm.effective_saturation_current_a > nominal.effective_saturation_current_a);
    assert!(matches!(
        p.evaluate([f64::NAN, 0., 0.], 300.15),
        Err(Error::NonFinite)
    ));
    assert!(p.evaluate([1.2, 0.7, 0.], 450.).is_err());
    assert!(p.evaluate([1.2, 1.2, 0.], 300.15).is_err());
    let parasitic = BjtParameters {
        internal_series_resistance_ohms: [1., 0., 0.],
        ..p.clone()
    };
    assert!(matches!(parasitic.validate(), Err(Error::Unsupported(_))));
    let tiny_n = BjtParameters {
        forward_ideality: 1e-4,
        ..p.clone()
    };
    assert!(matches!(
        tiny_n.evaluate([1.2, 0.7, 0.], 300.15),
        Err(Error::Unsupported(_))
    ));
    let bounded = BjtParameters {
        maximum_terminal_current_a: 1e-9,
        ..p.clone()
    };
    assert!(bounded.evaluate([1.2, 0.7, 0.], 300.15).is_err());
    let invalid = BjtParameters {
        forward_beta: 0.,
        ..p
    };
    assert!(invalid.validate().is_err());
}

#[test]
fn mna_stamps_bind_terminal_order_ground_and_refuse_without_partial_updates() {
    let r = parameters().evaluate([1.2, 0.7, 0.], 300.15).unwrap();
    let mut current = [0.; 3];
    let mut charge = [0.; 3];
    r.stamp_currents([Some(0), Some(1), Some(2)], &mut current)
        .unwrap();
    r.stamp_charges([Some(0), Some(1), Some(2)], &mut charge)
        .unwrap();
    assert_eq!(current, r.currents_a);
    assert_eq!(charge, r.charges_c);
    let mut grounded = [0.; 2];
    r.stamp_currents([Some(0), Some(1), None], &mut grounded)
        .unwrap();
    assert_eq!(grounded, [r.currents_a[0], r.currents_a[1]]);
    let mut shorted = [0.];
    r.stamp_currents([Some(0), Some(0), None], &mut shorted)
        .unwrap();
    assert_eq!(shorted[0], -r.currents_a[2]);
    let original = [3., 4.];
    let mut refused = original;
    assert!(
        r.stamp_currents([Some(0), Some(2), None], &mut refused)
            .is_err()
    );
    assert_eq!(refused, original);
}

#[test]
#[ignore = "explicit owned benchmark export; no external simulator launch"]
fn export_generic_level1_benchmarks() {
    export_benchmarks(BjtThermalConvention::Si2019, &[]);
}

#[test]
#[ignore = "explicit new unseen legacy-profile benchmarks; no external simulator launch"]
fn export_legacy_generic_level1_unseen_benchmarks() {
    export_benchmarks(
        BjtThermalConvention::Xyce710Legacy,
        &["equilibrium", "forward055", "forward065", "be_fc_below"],
    );
}

fn export_benchmarks(thermal_convention: BjtThermalConvention, selected: &[&str]) {
    use serde_json::json;
    use std::{fs, path::PathBuf};
    let root = PathBuf::from(
        std::env::var_os("METACLAW_BJT_BENCHMARK_ROOT").expect("explicit new benchmark directory"),
    );
    assert!(
        root.is_absolute() && !root.exists(),
        "new absolute owned benchmark directory required"
    );
    fs::create_dir_all(&root).unwrap();
    let base = BjtParameters {
        thermal_convention,
        saturation_temperature_exponent: 0.,
        bandgap_ev: 0.,
        ..parameters()
    };
    let biases = [
        ("equilibrium", [0., 0., 0.]),
        ("cutoff", [1.2, 0., 0.]),
        ("forward055", [1.2, 0.55, 0.]),
        ("forward065", [1.2, 0.65, 0.]),
        ("forward070", [1.2, 0.70, 0.]),
        ("saturation", [0.1, 0.65, 0.]),
        ("reverse", [0., 0.65, 1.2]),
        ("be_fc_below", [1.2, 0.375 - 1e-8, 0.]),
        ("be_fc_above", [1.2, 0.375 + 1e-8, 0.]),
    ];
    let frequency_hz = 1e6;
    let mut cases = Vec::new();
    for (polarity, sign) in [(BjtPolarity::Npn, 1.), (BjtPolarity::Pnp, -1.)] {
        let kind = if sign > 0. { "NPN" } else { "PNP" };
        let p = BjtParameters {
            polarity,
            ..base.clone()
        };
        for (name, voltage) in biases {
            if !selected.is_empty() && !selected.contains(&name) {
                continue;
            }
            let name = format!("{}_{}", kind.to_lowercase(), name);
            let voltage = voltage.map(|v| v * sign);
            let r = p.evaluate(voltage, 300.15).unwrap();
            let gf = r.forward_transport_conductance_s;
            let gr = r.reverse_transport_conductance_s;
            let g = [
                [
                    gr * (1. + 1. / p.reverse_beta),
                    gf - gr * (1. + 1. / p.reverse_beta),
                    -gf,
                ],
                [
                    -gr / p.reverse_beta,
                    gf / p.forward_beta + gr / p.reverse_beta,
                    -gf / p.forward_beta,
                ],
                [
                    -gr,
                    -gf * (1. + 1. / p.forward_beta) + gr,
                    gf * (1. + 1. / p.forward_beta),
                ],
            ];
            let [cbe, cbc] = r.junction_capacitances_f;
            let c = [[cbc, -cbc, 0.], [-cbc, cbe + cbc, -cbe], [0., -cbe, cbe]];
            let y: Vec<Vec<[f64; 2]>> = (0..3)
                .map(|i| {
                    (0..3)
                        .map(|j| [g[i][j], std::f64::consts::TAU * frequency_hz * c[i][j]])
                        .collect()
                })
                .collect();
            let card = format!(
                ".model EM {kind} level=1 IS={} BF={} BR={} NF=1 NR=1 CJE=2e-12 VJE=0.75 MJE=0.33 TF=2e-10 CJC=1e-12 VJC=0.75 MJC=0.33 TR=5e-10 FC=0.5 RB=0 RC=0 RE=0 VAF=0 VAR=0 IKF=0 IKR=0 ISE=0 ISC=0 XTF=0 PTF=0 CJS=0 XCJC=1 XTI=0 EG=0 XTB=0 TNOM=27",
                p.saturation_current_a, p.forward_beta, p.reverse_beta
            );
            let dc = format!(
                "* Rust independent elementary Ebers-Moll benchmark {name}\nVC C 0 DC {:.17e}\nVB B 0 DC {:.17e}\nVE E 0 DC {:.17e}\nQ1 C B E EM\n{card}\n.options device TEMP=27 GMIN=0\n.options nonlin reltol=1e-10 abstol=1e-15\n.op\n.print dc FORMAT=STD PRECISION=17 I(VC) I(VB) I(VE)\n.end\n",
                voltage[0], voltage[1], voltage[2]
            );
            fs::write(root.join(format!("{name}_dc.cir")), dc).unwrap();
            let mut ac_decks = Vec::new();
            for column in 0..3 {
                let ac = format!(
                    "* AC C/B/E column {column}; voltage-source currents have opposite device sign\nVC C 0 DC {:.17e} AC {}\nVB B 0 DC {:.17e} AC {}\nVE E 0 DC {:.17e} AC {}\nQ1 C B E EM\n{card}\n.options device TEMP=27 GMIN=0\n.options nonlin reltol=1e-10 abstol=1e-15\n.ac lin 1 {frequency_hz} {frequency_hz}\n.print ac FORMAT=STD PRECISION=17 IR(VC) II(VC) IR(VB) II(VB) IR(VE) II(VE)\n.end\n",
                    voltage[0],
                    usize::from(column == 0),
                    voltage[1],
                    usize::from(column == 1),
                    voltage[2],
                    usize::from(column == 2)
                );
                let path = format!("{name}_ac{column}.cir");
                fs::write(root.join(&path), ac).unwrap();
                ac_decks.push(path);
            }
            cases.push(
                json!({"name":name,"parameters":p,"terminal_order":["collector","base","emitter"],
                "terminal_voltages_v":voltage,"temperature_k":300.15,"rust_evaluation":r,
                "expected_device_admittance_si_re_im":y,"ac_frequency_hz":frequency_hz,
                "source_current_sign":"I(Vterminal) = -I_device_into_terminal",
                "dc_deck":format!("{name}_dc.cir"),"ac_decks":ac_decks}),
            );
        }
    }
    let count = cases.len();
    let plan = match thermal_convention {
        BjtThermalConvention::Si2019 => "../bjt-plan.json",
        BjtThermalConvention::Xyce710Legacy => "../bjt-legacy-plan.json",
    };
    let manifest = json!({"schema":"metaclaw.elementary-bjt-native-benchmarks/1",
        "description":"Unexecuted native comparison inputs; Rust expected values computed by current source",
        "native_execution":false,"native_qualification":false,"comparison_plan":plan,
        "thermal_convention":thermal_convention,"thermal_constants_k_q":thermal_convention.constants(),
        "model_scope":"Ebers-Moll limit of generic level1, no high injection/Early/recombination/breakdown/internal resistance/substrate/noise",
        "temperature_law":"IS fixed at 300.15K; XTI=EG=XTB=0; charges fixed with temperature",
        "primary_sources":["https://www2.eecs.berkeley.edu/Pubs/TechRpts/1973/ERL-382.pdf","https://xyce.sandia.gov/files/xyce/Xyce_Reference_Guide_7.7.pdf#page=243"],
        "cases":cases});
    fs::write(
        root.join("benchmark.json"),
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();
    eprintln!(
        "Exported {} generic BJT cases, {} native decks, zero external launches, to {}",
        count,
        count * 4,
        root.display()
    );
}

#[test]
fn thermal_conventions_are_explicit_versioned_and_preserve_si2019_default() {
    let si = parameters();
    assert_eq!(si.thermal_convention, BjtThermalConvention::Si2019);
    assert_eq!(
        si.thermal_convention.constants(),
        [BOLTZMANN_J_PER_K, ELEMENTARY_CHARGE_C]
    );
    let legacy = BjtParameters {
        thermal_convention: BjtThermalConvention::Xyce710Legacy,
        ..si.clone()
    };
    let a = si.evaluate([0.65, 0.65, 0.], 300.15).unwrap();
    let b = legacy.evaluate([0.65, 0.65, 0.], 300.15).unwrap();
    let expected = 1.3806226e-23 * 300.15 / 1.6021918e-19;
    assert_eq!(b.thermal_voltage_v, expected);
    let expected_current = legacy.saturation_current_a * (0.65 / expected).exp_m1();
    assert!(relative(b.currents_a[0], expected_current) < 1e-12);
    assert!(
        (b.currents_a[0] / a.currents_a[0] - 1.).abs() > 1e-4,
        "the explicit legacy profile must not silently use modern constants"
    );
    assert_eq!(b.thermal_convention, BjtThermalConvention::Xyce710Legacy);
    let serialized = serde_json::to_value(&legacy).unwrap();
    assert_eq!(serialized["thermal_convention"], "xyce_7_10_legacy_v1");
    let mut old = serde_json::to_value(&si).unwrap();
    old.as_object_mut().unwrap().remove("thermal_convention");
    let restored: BjtParameters = serde_json::from_value(old).unwrap();
    assert_eq!(restored.thermal_convention, BjtThermalConvention::Si2019);
    let unchanged = restored.evaluate([0.65, 0.65, 0.], 300.15).unwrap();
    assert_eq!(unchanged.currents_a, a.currents_a);
    // The derivative remains physical in far reverse bias, even in legacy
    // constant mode; a simulator-specific artificial slope is not introduced.
    let reverse = legacy.evaluate([1.2, 0., 0.], 300.15).unwrap();
    let exact_reverse = legacy.saturation_current_a * (-1.2 / expected).exp() / expected;
    assert!(relative(reverse.reverse_transport_conductance_s, exact_reverse) < 1e-12);
    eprintln!(
        "BJT legacy thermal voltage={expected:.17e}; modern/legacy forward current relative difference={:.12e}",
        (b.currents_a[0] / a.currents_a[0] - 1.).abs()
    );
}
