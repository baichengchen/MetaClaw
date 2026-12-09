use metaclaw_cuda_driver::{
    canonical::CanonicalTileKernel, driver::resource_probe, temporal::TemporalTileKernel64,
};
use metaclaw_harp::{
    incident_direct::{Budget, TfsfDirect},
    incident_field::Dipole,
    physical::{
        CpmlSettings, HeightField, Material, PhysicalMesh, boundary64::exterior_cpml,
        sampler64::PhysicalSampler64,
    },
    source_transport64::{DipoleTfsf64, SourceBudget64},
    temporal_endpoint64::{TemporalBudget64, TemporalTopology64, evaluate_two_steps_cuda_planned},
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
fn run(mut raw: Option<&mut TemporalTileKernel64>, mut single: Option<&mut CanonicalTileKernel>) {
    let setup_clock = std::time::Instant::now();
    let dx = 0.000125;
    let dt = 0.125e-12;
    let axes: [Vec<f64>; 3] = core::array::from_fn(|_| (0..=48).map(|i| i as f64 * dx).collect());
    let materials = material();
    let heights = vec![HeightField {
        id: "source steps".into(),
        material: 0,
        origin_m: [22. * dx; 3],
        pitch_m: [2. * dx; 2],
        shape: [2, 2],
        heights_m: vec![2. * dx, 4. * dx, 4. * dx, 2. * dx],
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
    let cpml = exterior_cpml(&axes, dt, [[4, 4]; 3], settings()).unwrap();
    let sampler = PhysicalSampler64::new(&axes, &materials, &[], &heights, false).unwrap();
    let dipole = Dipole::new(
        [0.003, 0.003, -5.],
        60e9,
        [1e-12.into(), 0.0.into(), 0.0.into()],
        "ideal diagnostic moment; not measured radar",
    )
    .unwrap();
    let bounds = [[10. * dx, 38. * dx]; 3];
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
            max_steps: 10,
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
        4,
        &dipole,
        bounds,
        Budget {
            max_cells: 200_000,
            max_steps: 10,
            max_bytes: 200_000_000,
        },
    )
    .unwrap();
    source.advance(&mut run).unwrap();
    native.advance(1).unwrap();

    let native_memory = native.memory_receipt().unwrap();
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
    let geometry_bytes = axes.iter().map(|v| v.capacity() * 8).sum::<usize>()
        + materials.capacity() * core::mem::size_of::<Material>()
        + materials.iter().map(|m| m.id.capacity()).sum::<usize>()
        + heights.capacity() * core::mem::size_of::<HeightField>()
        + heights
            .iter()
            .map(|h| h.id.capacity() + h.heights_m.capacity() * 8)
            .sum::<usize>();
    let external_bytes =
        (native_memory.owned_state_payload_bytes + mesh_bytes + geometry_bytes + 262144) as u64;
    assert!(external_bytes <= 240_000_000);
    println!(
        "{}",
        serde_json::json!({"kind":"resident_memory","native":native_memory.to_json(),"physical_mesh_capacity_bytes":mesh_bytes,"caller_geometry_capacity_bytes":geometry_bytes,"small_profile_and_metadata_reserve_bytes":262144,"external_bytes_charged":external_bytes,"preparation_note":"native preparation estimate is not RSS; process watchdog independently bounds actual resident use"})
    );
    let proof = raw.as_ref().map(|_| {
        TemporalTopology64::new(run.sampler().layout(), [24; 3], 1024 * 1024, 32_000_000).unwrap()
    });
    println!(
        "{}",
        serde_json::json!({"kind":"preparation","mode":if raw.is_some(){"raw"}else{"single"},"grid":[48,48,48],"interior":[24,24,24],"padding":5,"tiles":8,"setup_seconds":setup_clock.elapsed().as_secs_f64(),"proof_seconds":proof.as_ref().map_or(0.,|p|p.construction_seconds()),"proof_peak_bytes":proof.as_ref().map_or(0,|p|p.construction_peak_bytes()),"proof_retained_bytes":proof.as_ref().map_or(0,|p|p.retained_bytes())})
    );
    for block in 0..3 {
        let start = run.transport.completed_steps();
        let b = TemporalBudget64 {
            total_bytes: 512 * 1024 * 1024,
            tile_bytes: 128 * 1024 * 1024,
            dependency_bytes: 1024 * 1024,
            max_updates: 5_000_000,
            max_dependency_visits: 32_000_000,
            external_bytes,
        };
        let clock = std::time::Instant::now();
        let out = if let Some(kernel) = raw.as_deref_mut() {
            let out = evaluate_two_steps_cuda_planned(
                &run,
                Some(&source),
                [24; 3],
                b,
                kernel,
                proof.as_ref().unwrap(),
            )
            .unwrap();
            assert_eq!(run.transport.completed_steps(), start);
            Some(out)
        } else {
            for _ in 0..2 {
                source
                    .advance_canonical_cuda(
                        &mut run,
                        [24; 3],
                        128 * 1024 * 1024,
                        single.as_deref_mut().unwrap(),
                    )
                    .unwrap();
            }
            None
        };
        let backend_s = clock.elapsed().as_secs_f64();
        let clock = std::time::Instant::now();
        native.advance(2).unwrap();
        let cpu_s = clock.elapsed().as_secs_f64();
        let mut compared = 0u64;
        for (f, values, hist) in [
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
            for (i, &v) in values.iter().enumerate() {
                let actual = if let Some(out) = &out {
                    out.field(f).get(i as u64).unwrap()
                } else {
                    run.transport.field(f).get(i as u64).unwrap()
                };
                assert_eq!(actual.to_bits(), v.to_bits());
                compared += 1;
            }
            for (i, terms) in hist.iter().enumerate() {
                for (term, &v) in terms.iter().enumerate() {
                    let j = (term * values.len() + i) as u64;
                    let actual = if let Some(out) = &out {
                        out.history(f).get(j).unwrap()
                    } else {
                        run.history(f).get(j).unwrap()
                    };
                    assert_eq!(actual.to_bits(), v.to_bits());
                    compared += 1;
                }
            }
        }
        let receipt=out.as_ref().map(|out|{let r=&out.receipt;serde_json::json!({"total_seconds":r.total_seconds,"dependency_seconds":r.dependency_seconds,"gather_seconds":r.gather_seconds,"evolution_seconds":r.evolution_seconds,"source_preparation_seconds":r.source_preparation_seconds,"scatter_seconds":r.scatter_seconds,"admitted_peak_bytes":r.admitted_peak_bytes,"tile_bound_bytes":r.tile_bound_bytes,"backend_extra_bytes":r.backend_extra_bytes,"native_updates":r.native_updates})});
        println!(
            "{}",
            serde_json::json!({"kind":"repeated_block","mode":if raw.is_some(){"raw"}else{"single"},"block":block,"start_step":start,"end_step":start+2,"compared_values":compared,"bitwise":true,"backend_two_steps_seconds":backend_s,"cpu_two_steps_seconds":cpu_s,"raw_receipt":receipt,"raw_production_certified":false})
        );
        drop(out);
        if raw.is_some() && block < 2 {
            let clock = std::time::Instant::now();
            source.advance(&mut run).unwrap();
            source.advance(&mut run).unwrap();
            println!(
                "{}",
                serde_json::json!({"kind":"fresh_input_advance","seconds":clock.elapsed().as_secs_f64(),"step":run.transport.completed_steps(),"note":"CPU advancement for the next independent raw endpoint, not hidden in acceleration claims"})
            );
        }
    }
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    if !cfg!(windows)
        || std::env::var("METACLAW_STREAMED_TILE_LOCAL_5090")
            .ok()
            .as_deref()
            != Some("1")
    {
        return Err("explicit5090 opt-in required".into());
    }
    let resources = resource_probe(0)?;
    if resources.device_name != "NVIDIA GeForce RTX 5090" {
        return Err("device mismatch".into());
    }
    resources.admit_allocation(128 * 1024 * 1024, 128 * 1024 * 1024, 1024 * 1024 * 1024)?;
    let mode = std::env::args().nth(1).ok_or("expected raw or single")?;
    let (result, close, stats) = match mode.as_str() {
        "raw" => {
            let mut kernel =
                TemporalTileKernel64::new(0, 128 * 1024 * 1024, 1024 * 1024 * 1024, 192, 25.)?;
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                run(Some(&mut kernel), None)
            }));
            let mut stats = metrics(kernel.stats());
            stats["backend_error"] = serde_json::json!(kernel.last_error());
            let close = kernel.close();
            (result, close, stats)
        }
        "single" => {
            let mut kernel =
                CanonicalTileKernel::new(0, 128 * 1024 * 1024, 1024 * 1024 * 1024, 96, 25.)?;
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                run(None, Some(&mut kernel))
            }));
            let mut stats = metrics(kernel.stats());
            stats["backend_error"] = serde_json::json!(kernel.last_error());
            let close = kernel.close();
            (result, close, stats)
        }
        _ => return Err("expected raw or single".into()),
    };
    println!(
        "{}",
        serde_json::json!({"kind":"summary","mode":mode,"operation_ok":result.is_ok(),"explicit_close":format!("{close:?}"),"stats":stats,"full_array_admitted":false})
    );
    if result.is_err() || close.is_err() {
        return Err("bounded repeated endpoint control failed".into());
    }
    Ok(())
}
fn metrics(s: &metaclaw_cuda_driver::canonical::TileGpuStats64) -> serde_json::Value {
    serde_json::json!({"launches":s.launches,"kernel_seconds":s.kernel_seconds,"context_module_seconds":s.context_module_seconds,"peak_payload_bytes":s.peak_payload_bytes,"peak_host_staging_bytes":s.peak_host_staging_bytes,"upload_seconds":s.upload_seconds,"readback_seconds":s.readback_scatter_pack_seconds,"uploaded_bytes":s.uploaded_bytes,"downloaded_bytes":s.downloaded_bytes})
}
