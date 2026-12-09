use metaclaw_cuda_driver::{driver::resource_probe, fixed_image::CanonicalArchitecture};
use metaclaw_harp::{
    incident_direct::{Budget, TfsfDirect},
    incident_field::Dipole,
    physical::{
        CpmlSettings, HeightField, Material, PhysicalMesh, boundary64::exterior_cpml,
        sampler64::PhysicalSampler64,
    },
    resident_warmup64::ResidentBudget64,
    source_transport64::{DipoleTfsf64, SourceBudget64},
    surface_capture_exec64::{CaptureBudget64, SurfaceCapture64},
    target_stream64::TargetStream64,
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
pub(crate) fn control(preflight_only: bool) {
    let setup_clock = std::time::Instant::now();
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
            max_steps: 24,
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
        [12; 3],
        101,
        64 * 1024 * 1024,
        4 * 1024 * 1024,
    )
    .unwrap();
    ref_source.initialize(&mut reference).unwrap();
    ref_source.advance(&mut reference).unwrap();
    let capture_bounds = [[8. * dx, 16. * dx]; 3];
    let target = [0.003, 0.003, 3000.];
    let mut old =
        TargetStream64::new(&axes, &run, &source, capture_bounds, target, 0, 1000, 24).unwrap();
    old.push(&run).unwrap();
    let cb = CaptureBudget64 {
        max_traces: 10000,
        max_samples: 24,
        segment: 101,
        max_bytes: 10_000_000,
    };
    let mut old_capture = SurfaceCapture64::new(&run, &source, [[8, 16]; 3], cb).unwrap();
    old_capture.push(&run).unwrap();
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
    let budget = ResidentBudget64 {
        total_bytes: 256 * 1024 * 1024,
        packet_bytes: 64 * 1024 * 1024,
        external_bytes: external,
    };
    println!(
        "{}",
        serde_json::json!({"kind":"preparation","setup_seconds":setup_clock.elapsed().as_secs_f64(),"external_bytes":external,"mesh_capacity_bytes":mesh_bytes,"native":native.memory_receipt().unwrap().to_json(),"reference_state_source_halo_bytes":reference_bytes,"observer_reserve_bytes":64*1024*1024})
    );
    let plan = metaclaw_harp::resident_warmup64::plan(&run, &source, 8, budget).unwrap();
    println!(
        "{}",
        serde_json::json!({"kind":"host_plan","gpu_accessed":false,"prepared_state_ledger":plan.to_json(),"constructor_peak_requires_process_watchdog":true})
    );
    if preflight_only {
        return;
    }
    let mut compared = 0u64;
    let receipt = match source.advance_resident_warmup(
        &mut run,
        8,
        budget,
        0,
        CanonicalArchitecture::Sm89,
    ) {
        Ok(r) => r,
        Err(e) => {
            println!(
                "{}",
                serde_json::json!({"kind":"resident_failure","error":format!("{e:?}"),"receipt":e.receipt.as_ref().map(|r|r.to_json())})
            );
            panic!("resident execution failed");
        }
    };
    println!(
        "{}",
        serde_json::json!({"kind":"resident_warmup","receipt":receipt.to_json()})
    );
    assert_eq!(receipt.launches, 32);
    assert!(receipt.explicit_close_ok);
    native.advance(8).unwrap();
    for _ in 0..8 {
        ref_source.advance(&mut reference).unwrap();
    }
    compared += check(&run, &native);
    compared += check(&reference, &native);
    assert_eq!(run.transport.completed_steps(), 9);
    assert!(old.push(&run).is_err());
    assert!(old_capture.push(&run).is_err());
    assert!(old_capture.begin_next_window(&run).is_err());
    let mut fresh =
        TargetStream64::new(&axes, &run, &source, capture_bounds, target, 0, 1000, 24).unwrap();
    assert!(fresh.push(&run).is_err());
    let mut fresh_capture = SurfaceCapture64::new(&run, &source, [[8, 16]; 3], cb).unwrap();
    assert!(fresh_capture.push(&run).is_err());
    let before = run.transport.completed_steps();
    let value = run
        .transport
        .field(Field::Electric)
        .get(0)
        .unwrap()
        .to_bits();
    assert!(
        source
            .advance_resident_warmup(
                &mut run,
                8,
                ResidentBudget64 {
                    total_bytes: 0,
                    ..budget
                },
                0,
                CanonicalArchitecture::Sm89
            )
            .is_err()
    );
    assert!(
        ref_source
            .advance_resident_warmup(&mut run, 2, budget, 0, CanonicalArchitecture::Sm89)
            .is_err()
    );
    assert!(
        source
            .advance_resident_warmup(&mut run, 9, budget, 0, CanonicalArchitecture::Sm89)
            .is_err()
    );
    assert_eq!(run.transport.completed_steps(), before);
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
    let mut cap = SurfaceCapture64::new(&run, &source, [[8, 16]; 3], cb).unwrap();
    let mut ref_cap = SurfaceCapture64::new(&reference, &ref_source, [[8, 16]; 3], cb).unwrap();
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
        serde_json::json!({"kind":"qualification_control","field_history_bitwise_comparisons":compared,"capture_trace_triples_bitwise":traces,"target_window_bitwise":true,"window_steps":[10,15],"budget_foreign_and_span_refusals":true,"cpu_input_advance_during_residency":false,"full_array_admitted":false,"physical_convergence_claim":false})
    );
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args == ["--preflight"] {
        control(true);
        return Ok(());
    }
    if !args.is_empty() {
        return Err("only --preflight is supported".into());
    }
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
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| control(false)));
    println!(
        "{}",
        serde_json::json!({"kind":"summary","operation_ok":result.is_ok(),"explicit_context_close_is_in_resident_receipt":true,"full_array_admitted":false})
    );
    if result.is_err() {
        return Err("resident qualification failed".into());
    }
    Ok(())
}
