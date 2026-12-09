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
fn main() {
    let extent: u64 = std::env::args()
        .nth(1)
        .expect("extent16 or24")
        .parse()
        .expect("integer extent");
    assert!(matches!(extent, 16 | 24));
    let grid = metaclaw_harp::tiled_grid::GlobalYee64::new([48; 3]).unwrap();
    let tiles = 48u64.div_ceil(extent).pow(3);
    let count = grid.count(Field::Electric) + grid.count(Field::Magnetic);
    let padded = extent + 10;
    let ne = 3 * padded * (padded - 1).pow(2);
    let nh = 3 * (padded + 1) * padded.pow(2);
    let visits = 4 * count * tiles;
    let updates = 2 * (ne + nh) * tiles;
    println!(
        "{}",
        serde_json::json!({"kind":"topology_preflight","grid":[48,48,48],"extent":extent,"tiles":tiles,"dependency_visits":visits,"visit_cap":32000000,"native_updates_bound":updates,"update_cap":5000000,"gpu_accessed":false})
    );
    if visits > 32_000_000 || updates > 5_000_000 {
        println!(
            "{}",
            serde_json::json!({"kind":"refusal","reason":"unchanged dependency/update work gate","native_launches":0})
        );
        return;
    }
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
        [extent; 3],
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
        [extent; 3],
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
    let proof = TemporalTopology64::new(run.sampler().layout(), [extent; 3], 1_000_000, 32_000_000)
        .unwrap();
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
        tile_bytes: 64 * 1024 * 1024,
        dependency_bytes: 1_000_000,
        max_updates: 5_000_000,
        max_dependency_visits: 32_000_000,
        external_bytes: external,
    };
    // Diagnostic decomposition only; actual admission below remains unchanged.
    let source_count = source.correction_counts().into_iter().sum::<usize>() as u64;
    let profile_rows = 2 * 3 * padded + 3;
    let axis_payload = (3 * padded + 3 * profile_rows) * 8;
    let packet = 97 * ne
        + 32 * nh
        + axis_payload
        + core::mem::size_of::<metaclaw_harp::streamed_tile64::StreamedTile64>() as u64;
    let backend = 5 * packet + 72 * source_count + 65536 + 192;
    let device = 49 * ne + 32 * nh + axis_payload + 124 + 104 + 24 * source_count + 192;
    let initial = [Field::Electric, Field::Magnetic]
        .into_iter()
        .map(|f| run.transport.field(f).allocated_bytes() + run.history(f).allocated_bytes())
        .sum::<u64>()
        + run.transport.halo_bytes()
        + core::mem::size_of::<DielectricYee64<'_>>() as u64;
    let output = DielectricYee64::required_state_bytes(grid, &cpml, 101).unwrap();
    let source_bytes = source.allocated_preparation_bytes();
    let peak = initial
        + output
        + source_bytes
        + packet
        + backend
        + count
        + external
        + proof.retained_bytes()
        + 65536;
    println!(
        "{}",
        serde_json::json!({"kind":"refusal_decomposition","initial_generation_bytes":initial,"output_generation_bytes":output,"source_bytes":source_bytes,"correction_counts":source.correction_counts(),"packet_bytes":packet,"backend_bound_bytes":backend,"combined_packet_backend_bytes":packet+backend,"caller_tile_budget_bytes":budget.tile_bytes,"device_bound_bytes":device,"dependency_bytes":count,"proof_retained_bytes":proof.retained_bytes(),"prepared_numerical_peak_bound_bytes":peak,"caller_total_budget_bytes":budget.total_bytes,"typed_readback_outputs_bound_bytes":24*(ne+nh),"upload_encoded_copies_retained":true,"worker_count":1,"admission_unchanged":true})
    );
    let result = metaclaw_harp::temporal_endpoint64::planned_cuda_resource_report(
        &run,
        &source,
        [extent; 3],
        budget,
        &proof,
    );
    println!(
        "{}",
        serde_json::json!({"kind":"prepared_accounting","setup_seconds":setup_clock.elapsed().as_secs_f64(),"external_bytes":external,"oracle":native.memory_receipt().unwrap().to_json(),"mesh_bytes":mesh_bytes,"reference_source_state_halo_bytes":reference_bytes,"observer_reserve_bytes":64*1024*1024,"metadata_geometry_reserve_bytes":262144,"result":result.as_ref().ok(),"error":result.as_ref().err().map(|e|format!("{e:?}")),"rss_cap_bytes":512*1024*1024,"device_cap_bytes":128*1024*1024,"gpu_accessed":false})
    );
}
