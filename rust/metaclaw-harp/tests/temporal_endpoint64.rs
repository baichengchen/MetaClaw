use metaclaw_harp::{
    float64::{Coefficients, update_e_cell, update_h_cell},
    incident_direct::{Budget, TfsfDirect},
    incident_field::Dipole,
    physical::{
        CpmlSettings, HeightField, Material, PhysicalMesh, boundary64::exterior_cpml,
        cpml_profiles_for_axes, sampler64::PhysicalSampler64,
    },
    source_transport64::{DipoleTfsf64, SourceBudget64},
    temporal_endpoint64::{
        TemporalBudget64, TemporalEndpoint64, dependency_covers, evaluate_two_steps,
    },
    tiled_grid::{Field, TilePlan64},
    yee_transport64::DielectricYee64,
};
fn budget(external: u64) -> TemporalBudget64 {
    TemporalBudget64 {
        total_bytes: 512 * 1024 * 1024,
        tile_bytes: 16 * 1024 * 1024,
        dependency_bytes: 1024 * 1024,
        max_updates: 5_000_000,
        max_dependency_visits: 10_000_000,
        external_bytes: external,
    }
}
fn material() -> Vec<Material> {
    vec![Material {
        id: "PLA parity assumption".into(),
        epsilon_r: [2.75; 3],
        mu_r: [1.; 3],
        sigma_s_m: 0.10097,
    }]
}
fn settings() -> CpmlSettings {
    CpmlSettings {
        reflection: 1e-8,
        kappa: 3.,
        alpha_rate: 0.,
        grading_order: 3.,
    }
}
fn record(tag: &str, out: &TemporalEndpoint64, reference_s: f64, compared: u64) {
    let r = &out.receipt;
    println!(
        "TEMPORAL_K2 {}",
        serde_json::json!({"case":tag,"start_step":out.start_step,"end_step":out.end_step,"tiles":r.tiles,"padding":r.padding,"compared_values":compared,"endpoint_bitwise":true,"initial_state_bytes":r.initial_state_bytes,"endpoint_state_bytes":r.endpoint_state_bytes,"tile_bound_bytes":r.tile_bound_bytes,"dependency_bytes":r.dependency_bytes,"backend_extra_bytes":r.backend_extra_bytes,"source_preparation_seconds":r.source_preparation_seconds,"source_bytes":r.source_bytes,"external_comparison_geometry_budget_bytes":r.external_bytes,"admitted_peak_bytes":r.admitted_peak_bytes,"native_updates":r.native_updates,"dependency_seconds":r.dependency_seconds,"gather_seconds":r.gather_seconds,"evolution_seconds":r.evolution_seconds,"scatter_seconds":r.scatter_seconds,"total_seconds":r.total_seconds,"reference_two_steps_seconds":reference_s,"observers_executed":false,"source_certificate_created":false,"scope":"bounded raw endpoint parity; no production trajectory or full-array qualification"})
    );
}
#[cfg_attr(test, test)]
#[allow(dead_code)]
fn partial_nonuniform_pla_cpml_endpoint_matches_monolithic() {
    partial_case(evaluate_two_steps);
}
fn partial_case(
    mut evaluate: impl FnMut(
        &DielectricYee64<'_>,
        Option<&DipoleTfsf64<'_>>,
        [u64; 3],
        TemporalBudget64,
    ) -> Result<TemporalEndpoint64, metaclaw_harp::Error>,
) {
    let cells = [8usize, 7, 6];
    let axes: [Vec<f64>; 3] = core::array::from_fn(|a| {
        (0..=cells[a])
            .map(|i| i as f64 * 0.00025 + 0.000002 * (i as f64 * (a + 1) as f64).sin())
            .collect()
    });
    let materials = material();
    let heights = vec![HeightField {
        id: "partial steps".into(),
        material: 0,
        origin_m: [0.0005; 3],
        pitch_m: [0.00025; 2],
        shape: [2, 2],
        heights_m: vec![0.00025, 0.0005, 0.0005, 0.00025],
    }];
    let dt = 0.25e-12;
    let cpml = exterior_cpml(&axes, dt, [[2, 2]; 3], settings()).unwrap();
    let mesh = PhysicalMesh::compile_with_height_fields(
        axes.clone(),
        &materials,
        &[],
        &[],
        &heights,
        true,
    )
    .unwrap();
    let l = mesh.layout;
    let ne = l.count(true);
    let nh = l.count(false);
    let profiles = cpml_profiles_for_axes(&axes, l, dt, [[2, 2]; 3], settings()).unwrap();
    let ca: Vec<_> = mesh
        .loss
        .iter()
        .map(|v| (1. - dt * v / 2.) / (1. + dt * v / 2.))
        .collect();
    let cb: Vec<_> = mesh.loss.iter().map(|v| dt / (1. + dt * v / 2.)).collect();
    let c = Coefficients {
        widths: &mesh.widths,
        sh: &mesh.sh,
        ie: &mesh.ie,
        ca: &ca,
        cb: &cb,
        profiles: &profiles,
        pec: &mesh.pec,
    };
    let sampler = PhysicalSampler64::new(&axes, &materials, &[], &heights, true).unwrap();
    let mut run = DielectricYee64::new(
        sampler,
        &axes,
        &cpml,
        dt,
        [3, 3, 2],
        101,
        10_000_000,
        1_000_000,
    )
    .unwrap();
    let mut e: Vec<_> = (0..ne)
        .map(|i| ((i * 13 % 43) as f64 - 21.) * 1e-8)
        .collect();
    let mut h: Vec<_> = (0..nh)
        .map(|i| ((i * 7 % 31) as f64 - 15.) * 1e-8)
        .collect();
    let mut he = vec![0.; 2 * ne];
    let mut hh = vec![0.; 2 * nh];
    for (f, v) in [(Field::Electric, &e), (Field::Magnetic, &h)] {
        for (i, &v) in v.iter().enumerate() {
            run.transport.initialize(f, i as u64, v).unwrap();
        }
    }
    let advance = |e: &mut [f64], h: &mut [f64], he: &mut [f64], hh: &mut [f64]| {
        for i in 0..nh {
            let u = update_h_cell(i, &l, dt, &c, e, h[i], [hh[i], hh[nh + i]]);
            h[i] = u.value;
            hh[i] = u.history[0];
            hh[nh + i] = u.history[1];
        }
        for i in 0..ne {
            let u = update_e_cell(i, &l, &c, h, e[i], [he[i], he[ne + i]]);
            e[i] = u.value;
            he[i] = u.history[0];
            he[ne + i] = u.history[1];
        }
    };
    advance(&mut e, &mut h, &mut he, &mut hh);
    run.half_step(Field::Magnetic).unwrap();
    run.half_step(Field::Electric).unwrap();
    let before = (
        run.transport.completed_steps(),
        run.transport
            .field(Field::Electric)
            .get(0)
            .unwrap()
            .to_bits(),
    );
    let mut refused = budget(10_000_000);
    refused.total_bytes = 0;
    assert!(evaluate(&run, None, [3, 3, 2], refused).is_err());
    let plan = TilePlan64::new(run.sampler().layout(), [3, 3, 2]).unwrap();
    assert!(!dependency_covers(run.sampler().layout(), plan, 0, 1, 1_000_000).unwrap());
    let clock = std::time::Instant::now();
    for _ in 0..2 {
        advance(&mut e, &mut h, &mut he, &mut hh);
    }
    let reference_s = clock.elapsed().as_secs_f64();
    for extent in [[3, 3, 2], [5, 4, 3]] {
        let out = evaluate(&run, None, extent, budget(10_000_000)).unwrap();
        let mut compared = 0;
        for (f, v, hist) in [(Field::Electric, &e, &he), (Field::Magnetic, &h, &hh)] {
            for (i, &v) in v.iter().enumerate() {
                assert_eq!(
                    out.field(f).get(i as u64).unwrap().to_bits(),
                    v.to_bits(),
                    "field {f:?} {i}"
                );
                compared += 1;
            }
            for (i, &v) in hist.iter().enumerate() {
                assert_eq!(
                    out.history(f).get(i as u64).unwrap().to_bits(),
                    v.to_bits(),
                    "history {f:?} {i}"
                );
                compared += 1;
            }
        }
        assert_eq!(
            before,
            (
                run.transport.completed_steps(),
                run.transport
                    .field(Field::Electric)
                    .get(0)
                    .unwrap()
                    .to_bits()
            )
        );
        record(
            &format!("nonuniform8x7x6-{extent:?}"),
            &out,
            reference_s,
            compared,
        );
    }
}
#[cfg_attr(test, test)]
#[allow(dead_code)]
fn dipole24_endpoint_matches_native_source_and_preserves_input_clock() {
    source_case(evaluate_two_steps);
}
fn source_case(
    mut evaluate: impl FnMut(
        &DielectricYee64<'_>,
        Option<&DipoleTfsf64<'_>>,
        [u64; 3],
        TemporalBudget64,
    ) -> Result<TemporalEndpoint64, metaclaw_harp::Error>,
) {
    let dx = 0.00025;
    let dt = 0.25e-12;
    let axes: [Vec<f64>; 3] = core::array::from_fn(|_| (0..=24).map(|i| i as f64 * dx).collect());
    let materials = material();
    let heights = vec![HeightField {
        id: "source steps".into(),
        material: 0,
        origin_m: [11. * dx; 3],
        pitch_m: [dx; 2],
        shape: [2, 2],
        heights_m: vec![dx, 2. * dx, 2. * dx, dx],
    }];
    let mesh = PhysicalMesh::compile_with_height_fields(
        axes.clone(),
        &materials,
        &[],
        &[],
        &heights,
        false,
    )
    .unwrap();
    let cpml = exterior_cpml(&axes, dt, [[2, 2]; 3], settings()).unwrap();
    let sampler = PhysicalSampler64::new(&axes, &materials, &[], &heights, false).unwrap();
    let dipole = Dipole::new(
        [0.003, 0.003, -5.],
        60e9,
        [1e-12.into(), 0.0.into(), 0.0.into()],
        "ideal diagnostic moment; not measured radar",
    )
    .unwrap();
    let bounds = [[5. * dx, 19. * dx]; 3];
    let mut source = DipoleTfsf64::prepare(
        &axes,
        &sampler,
        &cpml,
        dt,
        dipole.clone(),
        bounds,
        SourceBudget64 {
            max_candidates: 1_000_000,
            max_bytes: 100_000_000,
            max_steps: 6,
        },
    )
    .unwrap();
    let mut run = DielectricYee64::new(
        sampler,
        &axes,
        &cpml,
        dt,
        [12; 3],
        101,
        64 * 1024 * 1024,
        4 * 1024 * 1024,
    )
    .unwrap();
    source.initialize(&mut run).unwrap();
    let mut native = TfsfDirect::new_ideal_dipole(
        &mesh,
        dt,
        2,
        &dipole,
        bounds,
        Budget {
            max_cells: 100_000,
            max_steps: 6,
            max_bytes: 200_000_000,
        },
    )
    .unwrap();
    source.advance(&mut run).unwrap();
    native.advance(1).unwrap();
    let before = run
        .transport
        .field(Field::Electric)
        .get(0)
        .unwrap()
        .to_bits();
    let out = evaluate(&run, Some(&source), [12; 3], budget(201_000_000)).unwrap();
    assert_eq!(run.transport.completed_steps(), 1);
    assert_eq!(
        run.transport
            .field(Field::Electric)
            .get(0)
            .unwrap()
            .to_bits(),
        before
    );
    let clock = std::time::Instant::now();
    native.advance(1).unwrap();
    native.advance(1).unwrap();
    let reference_s = clock.elapsed().as_secs_f64();
    let mut compared = 0;
    for (f, v, hist) in [
        (
            Field::Electric,
            native.electric(),
            native.electric_history(),
        ),
        (
            Field::Magnetic,
            native.magnetic(),
            native.magnetic_history(),
        ),
    ] {
        for (i, &v) in v.iter().enumerate() {
            assert_eq!(
                out.field(f).get(i as u64).unwrap().to_bits(),
                v.to_bits(),
                "source field {f:?} {i}"
            );
            compared += 1;
        }
        for (i, terms) in hist.iter().enumerate() {
            for (term, &v) in terms.iter().enumerate() {
                assert_eq!(
                    out.history(f)
                        .get((term * v_len(f, &out) + i) as u64)
                        .unwrap()
                        .to_bits(),
                    v.to_bits(),
                    "source history {f:?} {i}/{term}"
                );
                compared += 1;
            }
        }
    }
    source.advance(&mut run).unwrap();
    source.advance(&mut run).unwrap();
    assert_eq!(run.transport.completed_steps(), 3);
    record("dipole24", &out, reference_s, compared);
}
fn v_len(f: Field, out: &TemporalEndpoint64) -> usize {
    out.field(f).len() as usize
}
