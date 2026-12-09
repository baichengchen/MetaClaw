use metaclaw_harp::{
    Error, Layout,
    local_coupling::{LocalOperator, partition::Partition},
};
use serde_json::Value;
fn floats(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}
fn ids(v: &Value) -> Vec<usize> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as usize)
        .collect()
}
fn fixture() -> Value {
    serde_json::from_str(include_str!("fixtures/local-mode-preparation-01.json")).unwrap()
}

#[test]
fn physical_rank_one_preparation_keeps_independent_powers_and_distinct_source_clocks() {
    use metaclaw_harp::{
        compiled::{GaussianSource, PhysicalInput},
        direct::Port,
        local_coupling::{hybrid::HybridError, physical::PreparedRankOne},
        physical::{CpmlSettings, Material, Solid},
    };
    let materials = [Material {
        id: "Cu".into(),
        epsilon_r: [1.; 3],
        mu_r: [1.; 3],
        sigma_s_m: 58e6,
    }];
    let copper = [Solid {
        id: "copper".into(),
        material: 0,
        bounds: [0.005, 0.006, 0.005, 0.006, 0.005, 0.006],
    }];
    let points = [[0.0105, 0.0105, 0.0105]];
    let input = || PhysicalInput {
        axes: core::array::from_fn(|_| (0..=16).map(|i| i as f64 * 0.001).collect()),
        materials: &materials,
        dielectrics: &[],
        conductors: &copper,
        dt: 1e-12,
        steps: 128,
        source: GaussianSource {
            amplitude: 20.,
            phase: 0.,
            frequency_hz: 60e9,
            width_hz: 20e9,
        },
        frequencies: &[60e9],
        layers: [[1, 1]; 3],
        cpml: CpmlSettings {
            reflection: 1e-8,
            kappa: 5.,
            alpha_rate: 0.05,
            grading_order: 3.,
        },
        poles: &[1e10, 1e11],
        residues: &[1e12, 1e13],
        fit_band_hz: [40e9, 80e9],
        conductor_sigma_s_m: 58e6,
        port_bounds: [0.007, 0.008, 0.007, 0.008, 0.007, 0.007],
        port_line: [[0.007, 0.0075, 0.007], [0.008, 0.0075, 0.007]],
        single_trace: false,
        field_points: &points,
        field_components: &[0, 1, 2, 3, 4, 5],
        flux_boxes: &[[0.003, 0.012, 0.003, 0.012, 0.003, 0.012]],
    };
    let mut trace = input();
    trace.single_trace = true;
    assert!(matches!(
        PreparedRankOne::compile(trace, None),
        Err(HybridError::UnsupportedPort)
    ));
    let prepared = PreparedRankOne::compile(input(), None).unwrap();
    let repeated = PreparedRankOne::compile_reusing(input(), None, &prepared).unwrap();
    assert!(
        prepared
            .local_preparation()
            .shares_factor_storage(repeated.local_preparation())
    );
    assert!(prepared.plan().unwrap().reused_factors());
    assert!(
        prepared
            .plan_with(true)
            .unwrap()
            .local_preparation()
            .shares_factor_storage(prepared.local_preparation())
    );
    let mut changed_clock = input();
    changed_clock.dt *= 0.5;
    assert!(matches!(
        PreparedRankOne::compile_reusing(changed_clock, None, &prepared),
        Err(HybridError::FactorBinding)
    ));
    // A changed exterior material is independently compiled. Only unchanged
    // local factors are shared; no reference proof or dynamic fields transfer.
    let updated_materials = [
        materials[0].clone(),
        Material {
            id: "exterior".into(),
            epsilon_r: [2.57; 3],
            mu_r: [1.; 3],
            sigma_s_m: 0.001,
        },
    ];
    let mut dielectric = [Solid {
        id: "new-dielectric".into(),
        material: 1,
        bounds: [0.011, 0.012, 0.011, 0.012, 0.011, 0.012],
    }];
    let mut updated_input = input();
    updated_input.materials = &updated_materials;
    updated_input.dielectrics = &dielectric;
    // The first candidate touches the independent flux surface and must refuse.
    assert!(matches!(
        PreparedRankOne::compile_reusing(updated_input, None, &prepared),
        Err(HybridError::Input(Error::Overlap))
    ));
    dielectric[0].bounds = [0.009, 0.010, 0.009, 0.010, 0.009, 0.010];
    let mut updated_input = input();
    updated_input.materials = &updated_materials;
    updated_input.dielectrics = &dielectric;
    // This candidate intersects the observer's reconstruction support; retain
    // that refusal before using a material box disjoint from all probes.
    assert!(matches!(
        PreparedRankOne::compile_reusing(updated_input, None, &prepared),
        Err(HybridError::Input(Error::Overlap))
    ));
    dielectric[0].bounds = [0.009, 0.010, 0.004, 0.005, 0.004, 0.005];
    let mut updated_input = input();
    updated_input.materials = &updated_materials;
    updated_input.dielectrics = &dielectric;
    let updated = PreparedRankOne::compile_reusing(updated_input, None, &prepared).unwrap();
    assert!(
        updated
            .local_preparation()
            .shares_factor_storage(prepared.local_preparation())
    );
    assert_ne!(updated.physical().ie, prepared.physical().ie);
    let mut cold_input = input();
    cold_input.materials = &updated_materials;
    cold_input.dielectrics = &dielectric;
    let cold = PreparedRankOne::compile(cold_input, None).unwrap();
    assert!(
        !cold
            .local_preparation()
            .shares_factor_storage(prepared.local_preparation())
    );
    let warm_plan = updated.plan().unwrap();
    let cold_plan = cold.plan().unwrap();
    let mut warm = metaclaw_harp::local_coupling::hybrid::Hybrid::new(&warm_plan, None).unwrap();
    let mut fresh = metaclaw_harp::local_coupling::hybrid::Hybrid::new(&cold_plan, None).unwrap();
    assert_eq!(warm.state().completed_steps, 0);
    warm.advance(12).unwrap();
    fresh.advance(12).unwrap();
    assert_eq!(warm.state().e, fresh.state().e);
    assert_eq!(warm.state().h, fresh.state().h);
    assert_eq!(warm.state().copper, fresh.state().copper);
    assert_eq!(warm.state().surface_dft, fresh.state().surface_dft);
    prepared.validate_power_roster().unwrap();
    assert!(matches!(
        prepared.direct_config().port,
        Port::RankOne { .. }
    ));
    assert!(matches!(
        prepared.hybrid_config().port,
        Port::RankOne { .. }
    ));
    assert_ne!(
        prepared.direct_config().pulse,
        prepared.hybrid_config().pulse
    );
    let plan = prepared.plan().unwrap();
    assert_eq!(
        plan.electric_indices(),
        prepared.partition().electric_indices()
    );
    assert!(prepared.physical().power.skin_start < prepared.physical().power.mode_start);
    assert_eq!(
        prepared.physical().power.zero_start,
        prepared.physical().power.mode_start
    );
    use metaclaw_harp::local_coupling::qualification::{CpuSelection, Mode, SourceFloors};
    let selection = CpuSelection::qualify(
        &prepared,
        Mode::Hybrid,
        SourceFloors {
            absolute_v_s: 1e-30,
            relative: 1e-8,
        },
    )
    .unwrap();
    assert!(selection.qualification_steps() >= 256);
    println!(
        "physical rank-one CPU: selected {:?}, reference steps {}, trials {:?}",
        selection.selected(),
        selection.qualification_steps(),
        selection.trials()
    );
    let reduced = CpuSelection::qualify(
        &prepared,
        Mode::Reduced,
        SourceFloors {
            absolute_v_s: 1e-30,
            relative: 1e-8,
        },
    )
    .unwrap();
    assert_eq!(reduced.selected(), Mode::Direct);
    assert_eq!(reduced.qualification_steps(), 0);
    let fresh = selection.evaluate_fresh().unwrap();
    assert_eq!(fresh.completed_steps, 128);
    assert_eq!(fresh.port[4], 128.);
    assert_eq!(
        fresh.surface_dft.len(),
        prepared.physical().power.indices.len()
    );
    assert!(fresh.observer_samples.iter().all(|x| *x == 128));
    use metaclaw_harp::local_coupling::{outputs, qualification::OutputView};
    let endpoint: Vec<_> = prepared
        .physical()
        .surface
        .indices
        .iter()
        .map(|&i| f64::from(fresh.e[i]))
        .collect();
    let view = OutputView {
        port: &fresh.port,
        port_dft: &fresh.port_dft,
        history: &fresh.history,
        copper: &fresh.copper,
        observer_dft: &fresh.observer_dft,
        observer_samples: &fresh.observer_samples,
        surface_dft: &fresh.surface_dft,
        completed_steps: fresh.completed_steps,
    };
    let floors = SourceFloors {
        absolute_v_s: 1e-30,
        relative: 1e-8,
    };
    let extracted = outputs::extract(&prepared, view, &endpoint, floors).unwrap();
    assert_eq!(extracted.len(), 1);
    assert_eq!(extracted[0].fields_incident_1w.len(), 6);
    assert_eq!(extracted[0].powers.len(), 1);
    assert!(extracted[0].powers[0].radiation.is_finite());
    println!(
        "physical raw power closure (unqualified): {}",
        extracted[0].powers[0].closure
    );
    let zeros = vec![metaclaw_harp::observe::Complex64::default(); fresh.surface_dft.len()];
    let altered = outputs::extract(
        &prepared,
        OutputView {
            surface_dft: &zeros,
            ..view
        },
        &endpoint,
        floors,
    )
    .unwrap();
    assert_eq!(altered[0].rf.s11, extracted[0].rf.s11);
    assert_eq!(altered[0].powers[0].radiation, 0.);
    assert_eq!(altered[0].powers[0].copper, 0.);
    assert_eq!(altered[0].powers[0].dielectric, 0.);
    assert_eq!(altered[0].powers[0].closure, altered[0].powers[0].accepted);
    assert!(
        outputs::extract(
            &prepared,
            OutputView {
                surface_dft: &[],
                ..view
            },
            &endpoint,
            floors
        )
        .is_err()
    );
    assert!(outputs::extract(&prepared, view, &[], floors).is_err());
    // Same physical scene/source/window, independently declared temporal
    // refinement. Keep the coarse failed admission above as a regression.
    let mut fine_input = input();
    fine_input.dt = 0.5e-12;
    fine_input.steps = 256;
    let fine = PreparedRankOne::compile(fine_input, None).unwrap();
    let fine_selection = CpuSelection::qualify(
        &fine,
        Mode::Hybrid,
        SourceFloors {
            absolute_v_s: 1e-30,
            relative: 1e-8,
        },
    )
    .unwrap();
    println!(
        "physical finer-clock CPU: selected {:?}, reference steps {}, trials {:?}",
        fine_selection.selected(),
        fine_selection.qualification_steps(),
        fine_selection.trials()
    );
    assert_eq!(fine_selection.selected(), Mode::Hybrid);
}

#[test]
fn original_physical_node_star_union_and_feed_source_are_exact() {
    let v = fixture();
    let cells = ids(&v["cells"]);
    let l = Layout::new([cells[0], cells[1], cells[2]]).unwrap();
    let pec: Vec<_> = ids(&v["pec"]).into_iter().map(|x| x as u8).collect();
    let port = ids(&v["port_indices"]);
    let g = floats(&v["port_geometry"]);
    for case in v["partitions"].as_array().unwrap() {
        let nodes: Option<Vec<[usize; 3]>> = case["nodes"].as_array().map(|a| {
            a.iter()
                .map(|p| {
                    let p = ids(p);
                    [p[0], p[1], p[2]]
                })
                .collect()
        });
        let partition = Partition::prepare(l, &pec, &port, &g, nodes.as_deref()).unwrap();
        assert_eq!(partition.electric_indices(), ids(&case["electric"]));
        assert_eq!(partition.source_geometry(), floats(&case["source"]));
    }
    for nodes in [
        &[][..],
        &[[2, 2, 2], [2, 2, 2]][..],
        &[[1, 2, 2]][..],
        &[[4, 2, 2]][..],
    ] {
        assert!(Partition::prepare(l, &pec, &port, &g, Some(nodes)).is_err());
    }
    let mut constrained = pec.clone();
    constrained[l.electric_index(1, [2, 1, 2]).unwrap()] = 1;
    assert_eq!(
        Partition::prepare(l, &constrained, &port, &g, Some(&[[2, 2, 2]])).err(),
        Some(Error::Overlap)
    );
    let mut bad = g.clone();
    bad[0] = f64::NAN;
    assert!(Partition::prepare(l, &pec, &port, &bad, None).is_err());
}

#[test]
fn fp64_svd_selects_original_complete_interface_subspace_and_refuses_false_reduction() {
    let v = fixture();
    for case in v["bases"].as_array().unwrap() {
        let n = case["n"].as_u64().unwrap() as usize;
        let op = LocalOperator::prepare(
            n,
            case["nh"].as_u64().unwrap() as usize,
            case["dt"].as_f64().unwrap(),
            &floats(&case["curl"]),
            &floats(&case["source"]),
            &floats(&case["loss"]),
        )
        .unwrap();
        let result = op.select_basis(true).unwrap();
        assert_eq!(
            result.rank(),
            case["selected_rank"].as_u64().unwrap() as usize
        );
        assert_eq!(
            result.numerical_rank(),
            case["numerical_rank"].as_u64().unwrap() as usize
        );
        for (&a, b) in result
            .singular_values()
            .iter()
            .zip(floats(&case["singular_values"]))
        {
            assert!(
                (a - b).abs() <= 1e-12,
                "{} singular {a:.17e} != {b:.17e}; actual {:?}",
                case["name"],
                result.singular_values()
            );
        }
        let expected = floats(&case["selected_projector"]);
        for i in 0..n {
            for j in 0..n {
                let value: f64 = (0..result.rank())
                    .map(|q| {
                        result.basis()[i * result.rank() + q]
                            * result.basis()[j * result.rank() + q]
                    })
                    .sum();
                assert!(
                    (value - expected[i * n + j]).abs() < 1e-10,
                    "{} projector {i},{j}",
                    case["name"]
                );
            }
        }
        let trials = case["trials"].as_array().unwrap();
        assert_eq!(result.trials().len(), trials.len());
        for (actual, expected) in result.trials().iter().zip(trials) {
            assert_eq!(actual.rank, expected["rank"].as_u64().unwrap() as usize);
            assert_eq!(actual.accepted, expected["accepted"].as_bool().unwrap());
            assert!(actual.minimum_schur_eigenvalue > 0.);
        }
        assert_eq!(result.maps().unwrap().rank(), result.rank());
        let mut false_basis = vec![0.; n];
        false_basis[0] = 1.;
        assert!(!op.qualify_basis(&false_basis, 1).unwrap().accepted);
    }
}
