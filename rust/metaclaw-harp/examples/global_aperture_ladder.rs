//! Growing electrical aperture at fixed lambda/8 spacing; separate from mesh refinement. No CSR; no full-array/accuracy claim.
use metaclaw_harp::{
    copper_edit::C64,
    incident_direct::{Budget, PlaneSource, TfsfDirect},
    physical::{
        CpmlSettings, EPS0, HeightField, Material, PhysicalMesh, PhysicalObserver,
        boundary64::exterior_cpml,
        global_coarse64::NodalCoarse64,
        global_cocg64::{solve_cocg64_auxiliary, solve_cocg64_block_preconditioned},
        global_harmonic64::{ComplexField64, GlobalHarmonic64},
        sampler64::PhysicalSampler64,
    },
    tiled_grid::{Field, TilePlan64},
};
use serde_json::json;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if !(1..=2).contains(&args.len()) {
        return Err("usage: global_aperture_ladder CELLS_PER_SIDE (1..4)".into());
    }
    let block = args.get(1).is_some_and(|s| s == "block");
    let richer = args.get(1).is_some_and(|s| s == "coarse_vector");
    let auxiliary = richer || args.get(1).is_some_and(|s| s == "coarse");
    if args.len() == 2 && !block && !auxiliary {
        return Err("unknown preconditioner".into());
    }
    let units: usize = args[0].parse()?;
    if !(1..=4).contains(&units) {
        return Err("aperture admission".into());
    }
    let jacobi = true;
    let source = true;
    let n = 12 + 2 * units;
    let dims = [n, n, 16];
    let dx = 299792458. / 60e9 / 8.;
    // Fixed lambda/8 spacing and exactly six primary cells of transverse exterior clearance.
    let axes = core::array::from_fn(|a| {
        (0..=dims[a])
            .map(|i| (i as f64 - dims[a] as f64 / 2.) * dx + if a == 2 { 0.00125 } else { 0. })
            .collect::<Vec<_>>()
    });
    // Conservative process plan, before mesh/source allocations. Not an OS RSS limit.
    // Sum simultaneous caps rather than assuming their peaks cannot overlap.
    let process_plan = 64usize * 1024 * 1024
        + 16 * 1024 * 1024
        + 16 * 1024 * 1024
        + 8 * 1024 * 1024
        + 64 * 1024 * 1024;
    if process_plan > 256 * 1024 * 1024 {
        return Err("aggregate process plan admission".into());
    }
    let materials = [Material {
        id: "assumed-PLA".into(),
        epsilon_r: [2.57; 3],
        mu_r: [1.; 3],
        sigma_s_m: std::f64::consts::TAU * 60e9 * EPS0 * 2.57 * 0.015,
    }];
    let pitch = 299792458. / 60e9 / 4.;
    let heights = vec![HeightField {
        id: "growing-finite-quarter-wave-aperture".into(),
        material: 0,
        origin_m: [-0.5 * units as f64 * pitch, -0.5 * units as f64 * pitch, 0.],
        pitch_m: [pitch; 2],
        shape: [units, units],
        heights_m: (0..units * units)
            .map(|i| [0.001, 0.0015, 0.002, 0.0025][2 * ((i / units) % 2) + (i % units) % 2])
            .collect(),
    }];
    let mesh = PhysicalMesh::compile_with_height_fields(
        axes.clone(),
        &materials,
        &[],
        &[],
        &heights,
        true,
    )
    .map_err(|e| format!("{e:?}"))?;
    let dt = 0.7 * mesh.cfl_limit();
    let settings = CpmlSettings {
        reflection: 1e-8,
        kappa: 3.,
        alpha_rate: 0.,
        grading_order: 3.,
    };
    let profiles = exterior_cpml(&axes, dt, [[1; 2]; 3], settings).map_err(|e| format!("{e:?}"))?;
    let sampler = PhysicalSampler64::new(&axes, &materials, &[], &heights, true)
        .map_err(|e| format!("{e:?}"))?;
    let grid = sampler.layout();
    let ne = grid.count(Field::Electric);
    if ne > 20000 {
        return Err("prototype20k admission".into());
    }
    let op = GlobalHarmonic64::new(sampler, &profiles, dt, 60e9, 1 << 20)
        .map_err(|e| format!("{e:?}"))?;
    let tiles = TilePlan64::new(grid, [4; 3]).map_err(|e| format!("{e:?}"))?;
    let mut rhs = ComplexField64::zeroed(ne, 257, 8 << 20).map_err(|e| format!("{e:?}"))?;
    let mut x = ComplexField64::zeroed(ne, 257, 8 << 20).map_err(|e| format!("{e:?}"))?;
    let mut native = None;
    if source {
        let bounds = core::array::from_fn(|a| [axes[a][3], axes[a][dims[a] - 3]]);
        let run = TfsfDirect::new(
            &mesh,
            dt,
            1,
            PlaneSource {
                frequency_hz: 60e9,
                electric_peak_v_m: 1.,
                phase_origin_z_m: 0.,
                bounds,
            },
            Budget {
                max_cells: dims.iter().product(),
                max_steps: 12000,
                max_bytes: 64 << 20,
            },
        )?;
        let flat: Vec<f64> = (0..3)
            .flat_map(|a| {
                profiles.electric[a]
                    .iter()
                    .chain(&profiles.magnetic[a])
                    .flat_map(|v| *v)
            })
            .collect();
        if flat != run.physical_coefficients().profiles {
            return Err("native CPML profile mismatch".into());
        }
        let fe: Vec<_> = run
            .electric_source_corrections()
            .iter()
            .map(|(i, v)| (*i as u64, v.conj() / dt))
            .collect();
        let fh: Vec<_> = run
            .magnetic_source_corrections()
            .iter()
            .map(|(i, v)| (*i as u64, v.conj() / dt))
            .collect();
        op.rhs_from_sparse(&fe, &fh, &mut rhs, 16 << 20, ne)
            .map_err(|e| format!("{e:?}"))?;
        native = Some(run);
    } else {
        let mut expected =
            ComplexField64::zeroed(ne, 257, 8 << 20).map_err(|e| format!("{e:?}"))?;
        for i in 0..ne {
            expected
                .set(
                    i,
                    C64::new((i as f64 * 0.31).sin(), (i as f64 * 0.17).cos()),
                )
                .map_err(|e| format!("{e:?}"))?;
        }
        op.apply(&tiles, &expected, &mut rhs, 16 << 20, ne)
            .map_err(|e| format!("{e:?}"))?;
    }
    let start = std::time::Instant::now();
    let coarse = if auxiliary {
        Some(
            NodalCoarse64::new_with_vectors(&op, &tiles, 16 << 20, richer)
                .map_err(|e| format!("{e:?}"))?,
        )
    } else {
        None
    };
    let receipt = if let Some(c) = &coarse {
        solve_cocg64_auxiliary(
            &op,
            &tiles,
            &rhs,
            &mut x,
            257,
            16 << 20,
            2000,
            1e-8,
            120.,
            c,
        )
    } else {
        solve_cocg64_block_preconditioned(
            &op,
            &tiles,
            &rhs,
            &mut x,
            257,
            16 << 20,
            2000,
            1e-8,
            120.,
            jacobi,
            block,
        )
    }
    .map_err(|e| format!("{e:?}"))?;
    let mut result = json!({"case":"growing_aperture","grid_n":n,"electric_unknowns":ne,"method":if richer {"complex-symmetric Jacobi plus fixed rank32 gradient/vector correction"} else if auxiliary {"complex-symmetric Jacobi plus fixed rank8 gradient correction"} else if block {"complex-symmetric 2x2 block Jacobi COCG, exact stencil blocks"} else if jacobi {"complex-symmetric Jacobi COCG, exact stencil diagonal"} else {"unpreconditioned COCG on exact row-scaled matrix-free operator"},"converged":receipt.converged,"reason":receipt.reason,"iterations":receipt.iterations,"true_residual":receipt.true_relative_residual,"solver_workspace_bytes":receipt.admitted_workspace_bytes,"solver_wall_seconds":receipt.wall_seconds,"scope":"bounded algebraic/source solver control; thin PML and coarse grid not accuracy-qualified"});
    if let Some(c) = coarse {
        result["coarse"] = json!({"rank":c.rank(),"maximum_vector_curl":c.maximum_vector_curl,"allocated_bytes":c.allocated_bytes(),"condition_estimate":c.condition_estimate,"inverse_residual":c.inverse_residual,"maximum_relative_curl":c.maximum_relative_curl,"complete_preconditioner_symmetry_error":c.preconditioner_symmetry_error});
    }
    result["block_preconditioner"] = json!(block);
    result["array_cells_per_side"] = json!(units);
    result["dimensions"] = json!(dims);
    result["aperture_wavelengths"] = json!(units as f64 / 4.);
    result["grid_spacing_m"] = json!(dx);
    result["aggregate_process_plan_bytes"] = json!(process_plan);
    result["aggregate_plan_breakdown"] = json!({"native_preparation_and_state_allowance":64<<20,"solver_workspace_cap":16<<20,"diagnostic_cap":16<<20,"caller_mesh_geometry_profiles_and_source_copies_allowance":8<<20,"allocator_runtime_and_headroom_allowance":64<<20,"os_rss_limit_enforced":false,"status":"conservative small-case plan; observed process peak recorded separately, not a universal bound"});
    result["workspace_excludes"] = json!([
        "borrowed axes, materials and height geometry",
        "native transient/source state",
        "allocator and process overhead"
    ]);
    if receipt.converged && !source {
        let (mut error, mut norm) = (0., 0.);
        for i in 0..ne {
            let known = C64::new((i as f64 * 0.31).sin(), (i as f64 * 0.17).cos());
            error += (x.get(i).map_err(|e| format!("{e:?}"))? - known).norm_sqr();
            norm += known.norm_sqr();
        }
        result["known_solution_error"] = json!((error / norm).sqrt());
    }
    if receipt.converged
        && let Some(mut run) = native
    {
        let nh = grid.count(Field::Magnetic) as usize;
        let count = ne as usize + nh;
        let diagnostic_budget = count.checked_mul(256).ok_or("diagnostic overflow")?;
        if diagnostic_budget > 16 << 20 {
            return Err("diagnostic workspace admission".into());
        }
        let observer = PhysicalObserver {
            offsets: (0..=count).collect(),
            indices: (0..ne as usize).chain(0..nh).collect(),
            coefficients: vec![1.; count],
            magnetic: (0..count).map(|i| i >= ne as usize).collect(),
        };
        let mut expected = Vec::with_capacity(count);
        for i in 0..ne {
            expected.push(x.get(i).map_err(|e| format!("{e:?}"))?);
        }
        let corrections = run.magnetic_source_corrections();
        for i in 0..nh {
            let forcing = corrections
                .binary_search_by_key(&i, |v| v.0)
                .ok()
                .map_or(C64::new(0., 0.), |j| corrections[j].1.conj() / dt);
            expected.push(
                op.magnetic_phasor(&x, i as u64, forcing)
                    .map_err(|e| format!("{e:?}"))?,
            );
        }
        let relative = |a: &[C64], b: &[C64]| {
            let mut numerator: f64 = 0.;
            let mut denominator: f64 = 0.;
            for (a, b) in a.iter().zip(b) {
                let d = a - b;
                numerator = numerator.hypot(d.re).hypot(d.im);
                denominator = denominator.hypot(b.re).hypot(b.im);
            }
            numerator / denominator
        };
        let window = (10. / (60e9 * dt)).ceil() as usize;
        let mut records = Vec::new();
        for start in [1200, 2400, 4800, 9600] {
            run.advance(start - run.completed_steps())?;
            let mut previous: Option<Vec<C64>> = None;
            for consecutive in 0..2 {
                let observed = run.observe_harmonic(&observer, window)?;
                let actual: Vec<_> = observed
                    .phasors
                    .iter()
                    .map(|v| C64::new(v.re, v.im))
                    .collect();
                let errors = [
                    relative(&actual[..ne as usize], &expected[..ne as usize]),
                    relative(&actual[ne as usize..], &expected[ne as usize..]),
                ];
                let drift = previous.as_ref().map(|p| {
                    [
                        relative(&actual[..ne as usize], &p[..ne as usize]),
                        relative(&actual[ne as usize..], &p[ne as usize..]),
                    ]
                });
                let record = json!({"settle_start":start,"consecutive_window":consecutive,"window_samples":window,"completed_steps":run.completed_steps(),"separate_E_H_complex_relative_error":errors,"separate_E_H_window_drift":drift,"agreement_passed":errors.iter().all(|v|v.is_finite()&&*v<1e-4),"max_component_fit_residual":observed.relative_fit_residual.iter().copied().fold(0.,f64::max)});
                eprintln!("harmonic_window {record}");
                records.push(record);
                previous = Some(actual);
            }
        }
        let passed = records
            .iter()
            .rev()
            .take(2)
            .all(|r| r["agreement_passed"] == true)
            && records.last().unwrap()["separate_E_H_window_drift"]
                .as_array()
                .unwrap()
                .iter()
                .all(|v| v.as_f64().is_some_and(|v| v.is_finite() && v < 1e-4));
        result["native_harmonic_windows"] = json!(records);
        result["diagnostic_workspace_bound_bytes"] = json!(diagnostic_budget);
        result["native_agreement_passed"] = json!(passed);
    }
    result["total_case_seconds"] = json!(start.elapsed().as_secs_f64());
    println!("{}", serde_json::to_string_pretty(&result)?);
    Ok(())
}
