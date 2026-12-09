use super::*;
#[test]
#[ignore = "explicit immutable retained assessment manifest; readback only, no solver"]
fn prepared_spectral_views_reproduce_saved_assessment_bytes() {
    let manifest = std::env::var("BFQ_PREPARED_SPECTRAL_CASES").unwrap();
    let output = std::env::var("BFQ_PREPARED_ASSESSMENT_OUTPUT").unwrap();
    let cases: Vec<Value> = serde_json::from_slice(&fs::read(&manifest).unwrap()).unwrap();
    assert_eq!(cases.len(), 4);
    let root = Path::new(&output);
    assert!(!root.exists());
    fs::create_dir(root).unwrap();
    let mut checks = Vec::new();
    for (index, case) in cases.iter().enumerate() {
        let expected_path = Path::new(case["expected"].as_str().unwrap());
        let mut expected = role_json::read(expected_path, role_json::Role::Result).unwrap();
        let directory = root.join(format!("case-{index}"));
        fs::create_dir(&directory).unwrap();
        let started = std::time::Instant::now();
        let mut actual = readback_files(
            Path::new(case["spec"].as_str().unwrap()),
            Path::new(case["result"].as_str().unwrap()),
            &directory,
        )
        .unwrap();
        let seconds = started.elapsed().as_secs_f64();
        actual.as_object_mut().unwrap().remove("source_paths");
        expected.as_object_mut().unwrap().remove("source_paths");
        let equal = serde_json::to_vec(&actual).unwrap() == serde_json::to_vec(&expected).unwrap();
        let assessment = json!({"case":case["name"],"all_assessment_bytes_equal_except_source_paths":equal,"elapsed_s":seconds,"no_solver_executed":actual["no_solver_executed"],"spectral_refinement":actual["significant_spectral_refinement"]});
        fs::write(
            root.join(format!("assessment-{index}.json")),
            serde_json::to_vec_pretty(&assessment).unwrap(),
        )
        .unwrap();
        assert!(
            equal,
            "case{index}: immutable saved assessment bytes changed; compactproof retained"
        );
        checks.push(assessment);
        fs::remove_dir(&directory).unwrap();
    }
    fs::write(root.join("ASSESSMENT_PARITY.json"),serde_json::to_vec_pretty(&json!({"cases":checks,"new_solver_calls":0,"qualified":false,"scope":"exact saved-assessment implementation parity only"})).unwrap()).unwrap();
}
#[test]
fn stable_probe_audit_wrapper_forwards_actual_network_current_and_jacobian() {
    for profile in [
        Bfq790CompatibilityProfile::LiteralCommittee12,
        Bfq790CompatibilityProfile::Ngspice44EffectiveV1,
    ] {
        for thermal in [
            ThermalProfile::Isothermal,
            ThermalProfile::SelfHeatingCard2015,
        ] {
            let spec = super::tests::spec(profile, thermal);
            let base = spec.recipe.build().unwrap();
            let model = audit::Audited::new(base, 0.001).unwrap();
            let x = &model.circuit.initial_state;
            let probes = model.linear_state_probes().unwrap();
            assert_eq!(probes.len(), 1);
            let values: Vec<_> = probes.iter().map(|p| p.evaluate(x).unwrap()).collect();
            let mut a = vec![0.; x.len()];
            let mut b = a.clone();
            model.current_with_probes(x, &values, &mut a).unwrap();
            model
                .circuit
                .network
                .current_with_probes(x, &values, &mut b)
                .unwrap();
            assert_eq!(a, b);
            let a = model
                .analytic_jacobian_with_probes(x, &values)
                .unwrap()
                .unwrap();
            let b = model
                .circuit
                .network
                .analytic_jacobian_with_probes(x, &values)
                .unwrap()
                .unwrap();
            assert_eq!(a.current, b.current);
            assert_eq!(a.charge, b.charge);
        }
    }
}
#[test]
fn explicit_krylov_capacity_changes_only_two_work_limits_and_preserves_default_json() {
    let mut spec = super::tests::spec(
        Bfq790CompatibilityProfile::Ngspice44EffectiveV1,
        ThermalProfile::SelfHeatingCard2015,
    );
    assert!(
        serde_json::to_value(&spec)
            .unwrap()
            .get("krylov_budget")
            .is_none()
    );
    spec.refinement_policy = RefinementPolicy::Adaptive255To1023;
    for stage in [Stage::HbScreen, Stage::PublicSmoke] {
        spec.stage = stage;
        let (legacy, _, _) = prepare(&spec).unwrap();
        spec.krylov_budget = Some(KrylovBudget {
            restart: 60,
            maximum_iterations: 960,
        });
        let (actual, _, _) = prepare(&spec).unwrap();
        let mut actual = serde_json::to_value(actual).unwrap();
        let path = if stage == Stage::HbScreen {
            &mut actual["analysis"]["options"]["krylov"]
        } else {
            &mut actual["analysis"]["request"]["controls"]["harmonic_balance"]["krylov"]
        };
        assert_eq!(path["restart"], 60);
        assert_eq!(path["maximum_iterations"], 960);
        assert_eq!(path["relative_tolerance"], 1e-7);
        assert_eq!(path["absolute_tolerance"], 1e-13);
        assert_eq!(path["maximum_workspace_bytes"], 128 * 1024 * 1024);
        path["restart"] = json!(30);
        path["maximum_iterations"] = json!(240);
        assert_eq!(actual, serde_json::to_value(legacy).unwrap());
        spec.krylov_budget = None;
    }
    assert_eq!(
        metaclaw_circuit::krylov::workspace_bytes(67551, 60).unwrap(),
        69_205_376
    );
}
#[test]
fn typed_krylov_budget_refuses_unknown_invalid_overflow_and_excess_memory() {
    let mut spec = super::tests::spec(
        Bfq790CompatibilityProfile::Ngspice44EffectiveV1,
        ThermalProfile::SelfHeatingCard2015,
    );
    spec.refinement_policy = RefinementPolicy::Adaptive255To1023;
    for (restart, maximum_iterations) in [
        (0, 960),
        (60, 0),
        (513, 960),
        (60, 8193),
        (128, 960),
        (usize::MAX, 960),
    ] {
        spec.krylov_budget = Some(KrylovBudget {
            restart,
            maximum_iterations,
        });
        assert!(options_for_spec(&spec, 33).is_err());
    }
    spec.krylov_budget = Some(KrylovBudget {
        restart: 60,
        maximum_iterations: 960,
    });
    assert!(options_for_spec(&spec, usize::MAX).is_err());
    let mut bad = serde_json::to_value(&spec).unwrap();
    bad["krylov_budget"]["relative_tolerance"] = json!(0.1);
    assert!(serde_json::from_value::<Spec>(bad).is_err());
    let mut bad = serde_json::to_value(&spec).unwrap();
    bad["krylov_budget"]["restart"] = json!(true);
    assert!(serde_json::from_value::<Spec>(bad).is_err());
}
#[test]
fn explicit_resolution_defaults_and_high_policy_bind_the_actual_hb_lattices() {
    let mut old = super::tests::spec(
        Bfq790CompatibilityProfile::Ngspice44EffectiveV1,
        ThermalProfile::SelfHeatingCard2015,
    );
    old.stage = Stage::HbScreen;
    old.drive_peaks_v = vec![0.08];
    let json = serde_json::to_value(&old).unwrap();
    assert!(json.get("refinement_policy").is_none());
    assert!(json.get("initial_fourier_guess").is_none());
    let legacy: Spec = serde_json::from_value(json.clone()).unwrap();
    assert_eq!(serde_json::to_value(&legacy).unwrap(), json);
    let (request, _, _) = prepare(&legacy).unwrap();
    let job::Analysis::HbRefined {
        lattice,
        higher_orders,
        initial_fourier_guess,
        ..
    } = request.analysis
    else {
        panic!()
    };
    assert_eq!(lattice.orders, [79]);
    assert_eq!(higher_orders, Some(vec![159]));
    assert!(initial_fourier_guess.is_none());
    old.refinement_policy = RefinementPolicy::Higher127To255;
    let (request, _, base) = prepare(&old).unwrap();
    let job::Analysis::HbRefined {
        lattice,
        higher_orders,
        source,
        options,
        ..
    } = request.analysis
    else {
        panic!()
    };
    assert_eq!(lattice.orders, [127]);
    assert_eq!(higher_orders, Some(vec![255]));
    assert_eq!(lattice.oversample, 4);
    assert_eq!(base.network.dimension(), 33);
    assert_eq!(base.voltage_form().unwrap().network.dimension(), 35);
    assert_eq!(
        source.iter().find(|c| c.mode == [1]).unwrap().re,
        0.08 / 100.
    );
    let high = hb::Lattice::new_accelerated(vec![2e6], vec![255], 8, &options.limits).unwrap();
    assert_eq!(high.modes_accelerated(&options.limits).unwrap().len(), 511);
    assert_eq!(
        high.frequencies_accelerated(&options.limits)
            .unwrap()
            .iter()
            .map(|f| f.abs())
            .fold(0., f64::max),
        510e6
    );
    assert!(2 * high.orders[0] < 512);
    assert_eq!(options.limits.maximum_order_per_axis, 255);
}
#[test]
fn policy_refuses_stale_base_high_aft_and_nonfinite_metadata() {
    let low = hb::Lattice::new_accelerated(vec![2e6], vec![127], 4, &options().limits).unwrap();
    let high = hb::Lattice::new_accelerated(vec![2e6], vec![255], 8, &options().limits).unwrap();
    let solved = ch::refinement::RefinedSolution {
        continuation_history: Vec::new(),
        base_lattice: Some(low),
        lattice: high.clone(),
        spectrum: hb::Spectrum::zeros_accelerated(33, &high, &options().limits).unwrap(),
        low_order_aft_indicator: 0.,
        high_order_aft_indicator: 0.,
        harmonic_indicator: 0.,
        reports: vec![],
    };
    assert!(RefinementPolicy::Higher127To255.check(&solved).is_ok());
    assert!(RefinementPolicy::Legacy79To159.check(&solved).is_err());
    for which in 0..4 {
        let mut bad = solved.clone();
        match which {
            0 => bad.base_lattice.as_mut().unwrap().fundamentals_hz[0] = 1e6,
            1 => bad.lattice.orders[0] = 159,
            2 => bad.lattice.oversample = 4,
            3 => bad.harmonic_indicator = f64::NAN,
            _ => unreachable!(),
        };
        assert!(RefinementPolicy::Higher127To255.check(&bad).is_err());
    }
}
#[test]
fn optin_profile_observes_same_math_without_caching_or_new_qualification() {
    let s = super::tests::spec(
        Bfq790CompatibilityProfile::Ngspice44EffectiveV1,
        ThermalProfile::SelfHeatingCard2015,
    );
    let base = s.recipe.build().unwrap();
    let x = base.initial_state.clone();
    let model = audit::Audited::new(base.clone(), 0.001).unwrap();
    *model.profile.borrow_mut() = Some(profile::OperationProfile::default());
    let mut a = vec![0.; 33];
    let mut b = vec![0.; 33];
    model.charge(&x, &mut a).unwrap();
    base.network.charge(&x, &mut b).unwrap();
    assert_eq!(a, b);
    model.current(&x, &mut a).unwrap();
    base.network.current(&x, &mut b).unwrap();
    assert_eq!(a, b);
    let observed = model.analytic_jacobian(&x).unwrap();
    let direct = base.network.analytic_jacobian(&x).unwrap();
    let observed = observed.unwrap();
    let direct = direct.unwrap();
    assert_eq!(observed.dimension, direct.dimension);
    assert_eq!(observed.charge, direct.charge);
    assert_eq!(observed.current, direct.current);
    let value = serde_json::to_value(model.profile.borrow().as_ref().unwrap()).unwrap();
    assert!(value["exact_state_mixed_hook_repeats"].as_u64().unwrap() >= 2);
    assert!(value["exact_state_repeated_qf_j_queries"].as_u64().unwrap() >= 2);
}
#[test]
fn higher_pair_and_ladder_preparation_preserve_physical_recipe_and_default_json() {
    let mut s = super::tests::spec(
        Bfq790CompatibilityProfile::Ngspice44EffectiveV1,
        ThermalProfile::SelfHeatingCard2015,
    );
    s.stage = Stage::HbScreen;
    s.drive_peaks_v = vec![0.08];
    let original = s.recipe.clone();
    for policy in [
        RefinementPolicy::Higher255To511,
        RefinementPolicy::Higher511To1023,
        RefinementPolicy::Adaptive255To1023,
    ] {
        s.refinement_policy = policy;
        let (r, _, base) = prepare(&s).unwrap();
        assert_eq!(
            serde_json::to_value(&base.recipe).unwrap(),
            serde_json::to_value(&original).unwrap()
        );
        let job::Analysis::HbRefined {
            lattice,
            options,
            higher_orders,
            refinement_ladder,
            ..
        } = r.analysis
        else {
            panic!()
        };
        assert_eq!(lattice.orders, [policy.orders()[0]]);
        assert_eq!(options.limits.maximum_order_per_axis, 1023);
        assert_eq!(options.limits.maximum_unknowns, 131072);
        assert_eq!(options.limits.maximum_modes, 2047);
        if policy == RefinementPolicy::Adaptive255To1023 {
            assert_eq!(refinement_ladder, Some(vec![vec![511], vec![1023]]));
            assert!(higher_orders.is_none());
        } else {
            assert!(refinement_ladder.is_none());
            assert_eq!(higher_orders, Some(vec![policy.orders()[1]]));
        }
    }
    s.stage = Stage::PublicSmoke;
    s.drive_peaks_v = vec![0.001];
    s.finite_spectral_reference = Some(
        metaclaw_circuit::periodic_spectral::FiniteSpectralControls {
            reported_modes: (1..=19).map(|h| vec![h]).collect(),
            maximum_audit_samples: 65536,
            maximum_audit_workspace_bytes: 512 * 1024 * 1024,
        },
    );
    let (r, _, _) = prepare(&s).unwrap();
    let job::Analysis::PowerCharacterization { request } = r.analysis else {
        panic!()
    };
    assert_eq!(request.controls.orbit.base_steps, 512);
    assert!(request.controls.orbit.finite_spectral_reference.is_some());
    assert_eq!(
        request
            .controls
            .harmonic_balance
            .limits
            .maximum_order_per_axis,
        1023
    );
}
#[test]
fn completed_255_511_spectral_readback_uses_actual_policy_limits_and_keeps_legacy_controls() {
    struct AnalyticRc;
    impl DaeModel for AnalyticRc {
        fn dimension(&self) -> usize {
            1
        }
        fn charge(&self, x: &[f64], q: &mut [f64]) -> Result<()> {
            q[0] = 1e-12 * x[0];
            Ok(())
        }
        fn current(&self, x: &[f64], f: &mut [f64]) -> Result<()> {
            f[0] = 0.02 * x[0];
            Ok(())
        }
        fn analytic_jacobian(
            &self,
            _: &[f64],
        ) -> Result<Option<metaclaw_circuit::JacobianEntries>> {
            Ok(Some(metaclaw_circuit::JacobianEntries {
                dimension: 1,
                charge: vec![(0, 0, 1e-12)],
                current: vec![(0, 0, 0.02)],
            }))
        }
    }
    let spec = super::tests::spec(
        Bfq790CompatibilityProfile::Ngspice44EffectiveV1,
        ThermalProfile::SelfHeatingCard2015,
    );
    let base = spec.recipe.build().unwrap();
    let legacy = controls(&base, false).unwrap();
    let legacy_forwarded =
        spectral_readback_controls(&base, RefinementPolicy::Legacy79To159).unwrap();
    assert_eq!(
        serde_json::to_value(&legacy).unwrap(),
        serde_json::to_value(&legacy_forwarded).unwrap()
    );
    let policy = RefinementPolicy::Higher255To511;
    let opts = options_for(policy);
    let lattice = hb::Lattice::new_accelerated(vec![2e6], vec![255], 4, &opts.limits).unwrap();
    let mut source = hb::Spectrum::zeros_accelerated(1, &lattice, &opts.limits).unwrap();
    for k in [-1, 1] {
        source
            .set_accelerated(
                &lattice,
                &opts.limits,
                0,
                &[k],
                hb::Fourier { re: 1e-4, im: 0. },
            )
            .unwrap();
    }
    let solved = ch::refinement::refine_to(
        &AnalyticRc,
        &lattice,
        &source,
        &opts,
        None,
        &[511],
        [1e-6, 1e-6],
    )
    .unwrap();
    assert_eq!(solved.reports.len(), 4);
    assert_eq!(solved.base_lattice.as_ref().unwrap().orders, [255]);
    assert_eq!(solved.lattice.orders, [511]);
    for report in &solved.reports {
        assert!(report.failure.is_none());
        assert!(report.solution.as_ref().unwrap().residual_norm <= 1e-11);
    }
    let port = ch::Port {
        positive: 0,
        negative: None,
    };
    assert!(
        ch::readback::check_spectral_refinement(&solved, &port, &[1.], &legacy).is_err(),
        "the original max255 caller refuses actual511 data"
    );
    let forwarded = spectral_readback_controls(&base, policy).unwrap();
    let evidence =
        ch::readback::check_spectral_refinement(&solved, &port, &[1.], &forwarded).unwrap();
    assert!(evidence.compared_modes.iter().all(|n| *n > 0));
    let expected = num_complex::Complex64::new(1e-4, 0.)
        / num_complex::Complex64::new(0.02, std::f64::consts::TAU * 2e6 * 1e-12);
    let actual = num_complex::Complex64::from(
        solved
            .spectrum
            .get_accelerated(&solved.lattice, &opts.limits, 0, &[1])
            .unwrap(),
    );
    assert!((actual - expected).norm() / expected.norm() < 1e-10);
}
