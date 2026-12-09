use metaclaw_cuda_driver::{driver::resource_probe, temporal::TemporalTileKernel64};
use metaclaw_harp::{
    incident_direct::{Budget, TfsfDirect},
    incident_field::Dipole,
    physical::{
        CpmlSettings, HeightField, Material, PhysicalMesh, boundary64::exterior_cpml,
        sampler64::PhysicalSampler64,
    },
    source_transport64::{DipoleTfsf64, SourceBudget64},
    surface_capture_exec64::{CaptureBudget64, SurfaceCapture64},
    target_stream64::TargetStream64,
    temporal_endpoint64::{TemporalBudget64, TemporalTopology64},
    tiled_grid::Field,
    yee_transport64::DielectricYee64,
};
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
fn check(run: &DielectricYee64<'_>, native: &TfsfDirect) -> u64 {
    let mut n = 0;
    for (f, v, h) in [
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
        for (i, &x) in v.iter().enumerate() {
            assert_eq!(
                run.transport.field(f).get(i as u64).unwrap().to_bits(),
                x.to_bits()
            );
            n += 1;
        }
        for (i, terms) in h.iter().enumerate() {
            for (t, &x) in terms.iter().enumerate() {
                assert_eq!(
                    run.history(f)
                        .get((t * v.len() + i) as u64)
                        .unwrap()
                        .to_bits(),
                    x.to_bits()
                );
                n += 1;
            }
        }
    }
    n
}
fn control(kernel: &mut TemporalTileKernel64) {
    let setup_clock = std::time::Instant::now();
    let dx = 0.00025;
    let dt = 0.25e-12;
    let axes: [Vec<f64>; 3] = core::array::from_fn(|_| (0..=48).map(|i| i as f64 * dx).collect());
    let materials = material();
    let heights = vec![HeightField {
        id: "source steps".into(),
        material: 0,
        origin_m: [23. * dx; 3],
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
        [0.006, 0.006, -5.],
        60e9,
        [1e-12.into(), 0.0.into(), 0.0.into()],
        "ideal diagnostic moment; not measured radar",
    )
    .unwrap();
    let bounds = [[5. * dx, 43. * dx]; 3];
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
            max_steps: 24,
        },
    )
    .unwrap();
    let mut run = DielectricYee64::new(
        sampler,
        &axes,
        &cpml,
        dt,
        [24; 3],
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
            max_cells: 200_000,
            max_steps: 24,
            max_bytes: 200_000_000,
        },
    )
    .unwrap();
    source.advance(&mut run).unwrap();
    native.advance(1).unwrap();

    let ref_sampler = PhysicalSampler64::new(&axes, &materials, &[], &heights, false).unwrap();
    let mut ref_source = DipoleTfsf64::prepare(
        &axes,
        &ref_sampler,
        &cpml,
        dt,
        dipole.clone(),
        bounds,
        SourceBudget64 {
            max_candidates: 1_000_000,
            max_bytes: 100_000_000,
            max_steps: 24,
        },
    )
    .unwrap();
    let mut reference = DielectricYee64::new(
        ref_sampler,
        &axes,
        &cpml,
        dt,
        [24; 3],
        101,
        64 * 1024 * 1024,
        4 * 1024 * 1024,
    )
    .unwrap();
    ref_source.initialize(&mut reference).unwrap();
    ref_source.advance(&mut reference).unwrap();
    let capture_bounds = [[20. * dx, 28. * dx]; 3];
    let target = [0.006, 0.006, 3000.];
    let mut old =
        TargetStream64::new(&axes, &run, &source, capture_bounds, target, 0, 1000, 24).unwrap();
    old.push(&run).unwrap();
    let cb = CaptureBudget64 {
        max_traces: 10000,
        max_samples: 24,
        segment: 101,
        max_bytes: 10_000_000,
    };
    let mut old_capture = SurfaceCapture64::new(&run, &source, [[20, 28]; 3], cb).unwrap();
    old_capture.push(&run).unwrap();
    let proof =
        TemporalTopology64::new(run.sampler().layout(), [24; 3], 1_000_000, 32_000_000).unwrap();
    let mesh_bytes = core::mem::size_of::<PhysicalMesh>()
        + mesh.axes.iter().map(|v| v.capacity() * 8).sum::<usize>()
        + [
            &mesh.widths,
            &mesh.sh,
            &mesh.ie,
            &mesh.mass,
            &mesh.loss,
            &mesh.copper_loss,
            &mesh.dielectric_loss,
        ]
        .iter()
        .map(|v| v.capacity() * 8)
        .sum::<usize>()
        + mesh.pec.capacity()
        + mesh.h_excluded.capacity();
    let reference_bytes = [Field::Electric, Field::Magnetic]
        .iter()
        .map(|&f| {
            reference.transport.field(f).allocated_bytes() + reference.history(f).allocated_bytes()
        })
        .sum::<u64>()
        + reference.transport.halo_bytes()
        + ref_source.allocated_preparation_bytes();
    let external = native.memory_receipt().unwrap().owned_state_payload_bytes as u64
        + mesh_bytes as u64
        + reference_bytes
        + 64 * 1024 * 1024
        + 262144;
    assert!(external < 200_000_000);
    let budget = TemporalBudget64 {
        total_bytes: 256 * 1024 * 1024,
        tile_bytes: 96 * 1024 * 1024,
        dependency_bytes: 1_000_000,
        max_updates: 5_000_000,
        max_dependency_visits: 32_000_000,
        external_bytes: external,
    };
    println!(
        "{}",
        serde_json::json!({"kind":"preparation","setup_seconds":setup_clock.elapsed().as_secs_f64(),"proof_seconds":proof.construction_seconds(),"external_bytes":external,"observer_reserve_bytes":64*1024*1024,"reference_state_source_halo_bytes":reference_bytes,"native":native.memory_receipt().unwrap().to_json(),"mesh_capacity_bytes":mesh_bytes})
    );
    println!(
        "{}",
        serde_json::json!({"kind":"plan","grid":[48,48,48],"tile_extent":[24,24,24],"tile_count":8,"fully_interior_tiles":0,"padding":5,"actual_padded_tile_extent":[29,29,29],"blocks":3,"launch_limit":192,"tile_backend_budget_bytes":96*1024*1024,"numeric_budget_bytes":256*1024*1024,"rss_cap_bytes":512*1024*1024,"device_cap_bytes":128*1024*1024,"hfss_concurrent_cpu_cap_reported":3.9984,"not_isolated_benchmark":true})
    );
    let mut compared = 0u64;
    for block in 0..3 {
        let clock = std::time::Instant::now();
        let r = source
            .advance_two_steps_canonical_cuda(&mut run, [24; 3], budget, kernel, &proof)
            .unwrap();
        let wall = clock.elapsed().as_secs_f64();
        native.advance(2).unwrap();
        for _ in 0..2 {
            ref_source.advance(&mut reference).unwrap();
        }
        compared += check(&run, &native);
        compared += check(&reference, &native);
        assert_eq!(run.transport.completed_steps(), 3 + 2 * block);
        assert!(old.push(&run).is_err());
        assert!(old_capture.push(&run).is_err());
        assert!(old_capture.begin_next_window(&run).is_err());
        let mut fresh =
            TargetStream64::new(&axes, &run, &source, capture_bounds, target, 0, 1000, 24).unwrap();
        assert!(fresh.push(&run).is_err());
        let mut fresh_capture = SurfaceCapture64::new(&run, &source, [[20, 28]; 3], cb).unwrap();
        assert!(fresh_capture.push(&run).is_err());
        println!(
            "{}",
            serde_json::json!({"kind":"contiguous_block","block":block,"end_step":run.transport.completed_steps(),"seconds":wall,"preflight_seconds":r.preflight_seconds,"commit_seconds":r.commit_seconds,"gather_seconds":r.gather_seconds,"evolution_seconds":r.evolution_seconds,"scatter_seconds":r.scatter_seconds,"admitted_peak_bytes":r.admitted_peak_bytes,"initial_bytes":r.initial_state_bytes,"endpoint_bytes":r.endpoint_state_bytes,"source_bytes":r.source_bytes,"source_preparation_seconds":r.source_preparation_seconds,"uploaded_bytes_cumulative":kernel.stats().uploaded_bytes,"downloaded_bytes_cumulative":kernel.stats().downloaded_bytes,"staging_io_cumulative":kernel.stats().staging_io,"backend_extra_bytes":r.backend_extra_bytes,"tile_bound_bytes":r.tile_bound_bytes,"every_step_observers_refused":true})
        );
    }
    let before = run.transport.completed_steps();
    let launches = kernel.stats().launches;
    assert_eq!(launches, 192);
    let value = run
        .transport
        .field(Field::Electric)
        .get(0)
        .unwrap()
        .to_bits();
    assert!(
        source
            .advance_two_steps_canonical_cuda(&mut run, [24; 3], budget, kernel, &proof)
            .is_err()
    );
    let mut zero = budget;
    zero.total_bytes = 0;
    assert!(
        source
            .advance_two_steps_canonical_cuda(&mut run, [24; 3], zero, kernel, &proof)
            .is_err()
    );
    assert!(
        ref_source
            .advance_two_steps_canonical_cuda(&mut run, [24; 3], budget, kernel, &proof)
            .is_err()
    );
    let wrong =
        TemporalTopology64::new(run.sampler().layout(), [48; 3], 1_000_000, 32_000_000).unwrap();
    assert!(
        source
            .advance_two_steps_canonical_cuda(&mut run, [24; 3], budget, kernel, &wrong)
            .is_err()
    );
    assert_eq!(run.transport.completed_steps(), before);
    assert_eq!(kernel.stats().launches, launches);
    assert!(!run.transport.is_poisoned());
    assert_eq!(
        run.transport
            .field(Field::Electric)
            .get(0)
            .unwrap()
            .to_bits(),
        value
    );
    source.advance(&mut run).unwrap();
    ref_source.advance(&mut reference).unwrap();
    native.advance(1).unwrap();
    compared += check(&run, &native);
    assert!(old.push(&run).is_err());
    let mut observed =
        TargetStream64::new(&axes, &run, &source, capture_bounds, target, 0, 1000, 24).unwrap();
    let mut expected = TargetStream64::new(
        &axes,
        &reference,
        &ref_source,
        capture_bounds,
        target,
        0,
        1000,
        24,
    )
    .unwrap();
    let mut cap = SurfaceCapture64::new(&run, &source, [[20, 28]; 3], cb).unwrap();
    let mut ref_cap = SurfaceCapture64::new(&reference, &ref_source, [[20, 28]; 3], cb).unwrap();
    for sample in 0..6 {
        if sample != 0 {
            source.advance(&mut run).unwrap();
            ref_source.advance(&mut reference).unwrap();
            native.advance(1).unwrap();
        }
        compared += check(&run, &native);
        observed.push(&run).unwrap();
        expected.push(&reference).unwrap();
        cap.push(&run).unwrap();
        ref_cap.push(&reference).unwrap();
    }
    let a = observed.reading().unwrap();
    let b = expected.reading().unwrap();
    assert_eq!(a.samples, 6);
    assert_eq!(a.total_e.re.to_bits(), b.total_e.re.to_bits());
    assert_eq!(a.total_e.im.to_bits(), b.total_e.im.to_bits());
    cap.finish_window(&run).unwrap();
    ref_cap.finish_window(&reference).unwrap();
    let traces = cap.plan().traces();
    for i in 0..traces {
        let (a, z) = cap.trace(i).unwrap();
        let (b, w) = ref_cap.trace(i).unwrap();
        assert_eq!(a.to_bits(), b.to_bits());
        assert_eq!(z.re.to_bits(), w.re.to_bits());
        assert_eq!(z.im.to_bits(), w.im.to_bits());
    }
    cap.begin_next_window(&run).unwrap();
    println!(
        "{}",
        serde_json::json!({"kind":"qualification_control","field_history_bitwise_comparisons":compared,"capture_trace_triples_bitwise":traces,"target_window_bitwise":true,"window_steps":[8,13],"zero_remaining_launch_and_budget_and_foreign_and_proof_refusals":true,"cpu_input_advance_between_blocks":false,"full_array_admitted":false,"physical_convergence_claim":false})
    );
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    if !cfg!(windows)
        || std::env::var("METACLAW_STREAMED_TILE_LOCAL_5090")
            .ok()
            .as_deref()
            != Some("1")
    {
        return Err("explicit local5090 opt-in required".into());
    }
    let resource = resource_probe(0)?;
    if resource.device_name != "NVIDIA GeForce RTX 5090" {
        return Err("device mismatch".into());
    }
    resource.admit_allocation(128 * 1024 * 1024, 128 * 1024 * 1024, 1024 * 1024 * 1024)?;
    let mut kernel = TemporalTileKernel64::new(0, 128 * 1024 * 1024, 1024 * 1024 * 1024, 192, 25.)?;
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| control(&mut kernel)));
    let s = kernel.stats();
    let stats = serde_json::json!({"launches":s.launches,"kernel_seconds":s.kernel_seconds,"context_module_seconds":s.context_module_seconds,"peak_payload_bytes":s.peak_payload_bytes,"peak_host_staging_bytes":s.peak_host_staging_bytes,"upload_seconds":s.upload_seconds,"readback_seconds":s.readback_scatter_pack_seconds,"backend_error":kernel.last_error(),"staging_io":s.staging_io,"uploaded_bytes":s.uploaded_bytes,"downloaded_bytes":s.downloaded_bytes});
    let close = kernel.close();
    println!(
        "{}",
        serde_json::json!({"kind":"summary","operation_ok":result.is_ok(),"explicit_close":format!("{close:?}"),"stats":stats})
    );
    if result.is_err() || close.is_err() {
        return Err("contiguous control failed".into());
    }
    Ok(())
}
