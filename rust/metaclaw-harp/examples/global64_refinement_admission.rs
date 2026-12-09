#![recursion_limit = "256"]
//! No volume allocation or propagation. Not a complete solve admission.
use metaclaw_harp::{
    cpml_storage64::CpmlHistory64,
    field_storage64::FieldStorage64,
    incident_field::ReciprocalElectricTarget,
    physical::{CpmlSettings, boundary64::exterior_cpml},
    source_transport64::SourceMemory64,
    surface_capture64::SurfaceCapturePlan64,
    target_stream64::TargetStream64,
    tiled_grid::{Field, GlobalYee64},
    yee_transport64::DielectricYee64,
};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    run().map_err(|e| format!("{e:?}").into())
}
fn run() -> Result<(), metaclaw_harp::Error> {
    for (pitch, coarse) in [
        ("quarter", [8577u64, 8577, 145]),
        ("eighth", [4332, 4332, 145]),
    ] {
        for ratio in [1.0_f64, 1.5, 2.0] {
            let base_dx = 0.00015065;
            let axes: [Vec<f64>; 3] = core::array::from_fn(|a| {
                let n = coarse[a];
                let anchors = [0, 10, 13, 16, n - 16, n - 13, n - 10, n];
                let mut axis = vec![0.0];
                for pair in anchors.windows(2) {
                    let count = ((pair[1] - pair[0]) as f64 * ratio).ceil() as u64;
                    for i in 1..=count {
                        axis.push(
                            (pair[0] as f64 + (pair[1] - pair[0]) as f64 * i as f64 / count as f64)
                                * base_dx,
                        );
                    }
                }
                axis
            });
            let cells = axes.each_ref().map(|x| x.len() as u64 - 1);
            let find = |a: usize, node: u64| -> u64 {
                axes[a]
                    .iter()
                    .position(|v| (*v - node as f64 * base_dx).abs() < 1e-12)
                    .unwrap() as u64
            };
            let source_limits = core::array::from_fn(|a| [find(a, 13), find(a, coarse[a] - 13)]);
            let capture_limits = core::array::from_fn(|a| [find(a, 16), find(a, coarse[a] - 16)]);
            let pml_layers = core::array::from_fn(|a| {
                [
                    find(a, 10) as usize,
                    (cells[a] - find(a, coarse[a] - 10)) as usize,
                ]
            });
            let dx = axes
                .iter()
                .flat_map(|a| a.windows(2).map(|w| w[1] - w[0]))
                .fold(f64::INFINITY, f64::min);
            let frequency_hz = 60e9;
            let epsilon_r: f64 = 2.75;
            let lambda0 = 299_792_458. / frequency_hz;
            let aperture_side_m = lambda0 * 1024. / if pitch == "quarter" { 4. } else { 8. };
            let maximum_height_m = 0.008785;
            let physical_lengths_m = coarse.map(|n| n as f64 * base_dx);
            let total_padding_per_side_m = [
                (physical_lengths_m[0] - aperture_side_m) / 2.,
                (physical_lengths_m[1] - aperture_side_m) / 2.,
                (physical_lengths_m[2] - maximum_height_m) / 2.,
            ];
            let cpml_thickness_m = 10. * base_dx;

            let dt = 0.95 * dx / (299_792_458. * 3f64.sqrt());

            let g = GlobalYee64::new(cells)?;
            let p = exterior_cpml(
                &axes,
                dt,
                pml_layers,
                CpmlSettings {
                    reflection: 1e-8,
                    kappa: 5.,
                    alpha_rate: 1e10,
                    grading_order: 3.,
                },
            )?;
            let segment = 1 << 20;
            let mut field_bytes = 0;
            let mut history_bytes = 0;
            for f in [Field::Electric, Field::Magnetic] {
                field_bytes += FieldStorage64::required_bytes(g.count(f), segment)?;
                history_bytes += CpmlHistory64::required_bytes(g, f, &p, segment)?;
            }
            let state = DielectricYee64::required_state_bytes(g, &p, segment)?;
            assert_eq!(state, field_bytes + history_bytes);
            let axes_bytes: u64 = axes.iter().map(|a| a.capacity() as u64 * 8).sum();
            let profiles_bytes: u64 = p
                .electric
                .iter()
                .chain(&p.magnetic)
                .map(|a| a.capacity() as u64 * 24)
                .sum();
            let heightmap_bytes = 1024u64 * 1024 * 8;
            let halo_upper = 3u64 * 66 * 66 * 34 * 16; // 64x64x32 primary tile, all components
            let base = state + axes_bytes + profiles_bytes + heightmap_bytes + halo_upper;
            let ebytes = FieldStorage64::required_bytes(g.count(Field::Electric), segment)?;
            let hbytes = FieldStorage64::required_bytes(g.count(Field::Magnetic), segment)?;
            let hebytes = CpmlHistory64::required_bytes(g, Field::Electric, &p, segment)?;
            let hhbytes = CpmlHistory64::required_bytes(g, Field::Magnetic, &p, segment)?;

            let source = SourceMemory64::for_node_bounds(g, source_limits)?;
            let target_kernel = ReciprocalElectricTarget::new(frequency_hz, [0., 0., 3000.], 0)
                .map_err(|_| metaclaw_harp::Error::InvalidCoefficient)?;
            let objective_bytes =
                (TargetStream64::storage_bytes() + target_kernel.heap_bytes()) as u64;
            let runtime_headroom_bytes = 64u64 * 1024 * 1024;
            let encoded_input_reserve_bytes = 1024u64 * 1024;
            let reference_forward_budget = base
                + source.preparation_peak_bytes
                + objective_bytes
                + runtime_headroom_bytes
                + encoded_input_reserve_bytes;
            let surface_extents = capture_limits.map(|p| p[1] - p[0]);
            let capture = SurfaceCapturePlan64::new(g, capture_limits)?.storage(segment)?;
            let quadrature_points = 2
                * (surface_extents[0] * surface_extents[1]
                    + surface_extents[1] * surface_extents[2]
                    + surface_extents[0] * surface_extents[2]);

            let entry =
                |bytes: u64| serde_json::json!({"bytes":bytes,"gib":bytes as f64/1073741824.});
            println!(
                "{}",
                serde_json::json!({
                    "refinement_ratio":ratio,"nominal_material_samples":20.0*ratio,"source_uniform_cubic_gate":ratio!=1.5,"fixed_physical_anchor_note":"same physical aperture, height, outer bounds, PML thickness and source/capture faces; 30-sample mesh has short nonuniform anchor bands and is not admitted by current cubic source","pitch":pitch,"cells":cells,"dx_m":dx,"dt_s":dt,"precision":"FP64",
                "illustrative_material_basis":{"epsilon_r":epsilon_r,"mu_r":1.,"frequency_hz":frequency_hz,"points_per_material_wavelength":lambda0/(epsilon_r.sqrt()*dx),"basis_note":"sizing assumption epsilon_r2.75, distinct from frozen coupon epsilon_r2.57; not user-measured filament"},
                "illustrative_geometry":{"array_unit_cells":[1024,1024],"aperture_side_m":aperture_side_m,"maximum_height_m":maximum_height_m,"height_note":"illustrative maximum only, not optimized or finalized fabricated lens","physical_lengths_m":physical_lengths_m,"proposed_bounds_m":[[-physical_lengths_m[0]/2.,physical_lengths_m[0]/2.],[-physical_lengths_m[1]/2.,physical_lengths_m[1]/2.],[-total_padding_per_side_m[2],maximum_height_m+total_padding_per_side_m[2]]],"total_padding_per_side_m":total_padding_per_side_m,"cpml_cells_each_face":pml_layers,"cpml_thickness_m":cpml_thickness_m,"vacuum_padding_before_cpml_m":total_padding_per_side_m.map(|x|x-cpml_thickness_m)},

                    "resolution_status":"illustrative approximately20 points/material-wavelength; not selected or convergence-qualified; refinement needs separate admission",
                    "electric_fields":entry(ebytes),"magnetic_fields":entry(hbytes),
                    "electric_active_cpml":entry(hebytes),"magnetic_active_cpml":entry(hhbytes),
                    "axes":entry(axes_bytes),"profiles":entry(profiles_bytes),"heightmap":entry(heightmap_bytes),"halo_upper":entry(halo_upper),"base":entry(base),
                    "field_and_history_accounting":"includes requested segment/rank metadata; no volume allocation performed",
                "source_tfsf_node_limits":source_limits,
                "source_storage":{"candidate_capacity":source.candidate_capacity,"temporary_candidates":entry(source.candidate_bytes),"electric_corrections":entry(source.electric_correction_bytes),"magnetic_corrections":entry(source.magnetic_correction_bytes),"real_injection_scratch":entry(source.real_injection_scratch_bytes),"coordinate_prefix":entry(source.coordinate_bytes),"temporary_slabs":entry(source.slab_bytes),"resident":entry(source.resident_bytes),"preparation_peak":entry(source.preparation_peak_bytes),"note":"conservative reserved capacities of implemented six-face candidate assembler, not sampled fullmap currents"},
                "forward_field_source_steady":entry(base+source.resident_bytes),
                "forward_field_source_prepare_peak":entry(base+source.preparation_peak_bytes),
                "objective":{"kind":"one fixed target Ex component, closed-surface streaming harmonic fit","target_m":[0.,0.,3000.],"surface_node_limits":capture_limits,"quadrature_points_each_step":quadrature_points,"owned_state":entry(objective_bytes),"fullvolume_dft_bytes":0,"stored_surface_weights_bytes":0,"performance_note":"recomputes exact Green weights and SI interpolation per surfacepoint/sample; reference route not scalable throughput claim","qualification":"bounded execution and separate Green tests only; fullarray mesh/surface/time convergence unresolved"},
                "runtime_headroom_reservation":entry(runtime_headroom_bytes),"encoded_height_input_reservation":entry(encoded_input_reserve_bytes),
                "reference_forward_requested_budget":entry(reference_forward_budget),
                "retained_surface_capture_plan":{"executor_implemented":false,"raw_staggered_face_local_traces":capture.traces,"edge_duplicates_retained":true,"live_dc_cos_sin_accumulators":entry(capture.live_fit_bytes),"final_complex_payload":entry(capture.complex_payload_bytes),"previous_window_resident":entry(capture.previous_window_bytes),"two_window_peak":entry(capture.two_window_peak_bytes),"sampling":"native tangential E on each face, tangential H on both normal-adjacent planes; permits same linear SI interpolation and changed finite-distance projection offline","precision":"FP64 samples, complexFP64 output","production_required":true},
                "planned_forward_capture_peak_source_prepared_first":entry((base+source.resident_bytes+capture.live_fit_bytes).max(base+source.preparation_peak_bytes)+objective_bytes+runtime_headroom_bytes+encoded_input_reserve_bytes),
                "planned_forward_two_window_capture_peak":entry((base+source.resident_bytes+capture.two_window_peak_bytes).max(base+source.preparation_peak_bytes)+objective_bytes+runtime_headroom_bytes+encoded_input_reserve_bytes),
                "forward_budget_scope":"implemented singleCPU reference arrays and source-preparation overlap plus constant output state,1MiB encoded input and64MiB runtime/allocator headroom reservation; not observed fullarray RSS or production worker admission",
                "admitted":false,
                "remaining_forward_admission":["final actual geometry/source/support contract","independent mesh/exterior/surfacequadrature/temporal convergence","measured fullarray runtime/allocator overhead and execution route","unchanged production ScenePlan gates"],
                "optimization_memory":{"adjoint_implemented":false,"checkpoint_replay_implemented":false,"forward_plus_adjoint_peak_bytes":null,"checkpoint_disk_bytes":null},
                "temporal_admission":"No fullarray settling horizon established; multi-ns lateral propagation cannot use coupon step counts. Throughput alone is not runtime-to-convergence.",
                    "status":"reference forward storage and source preparation estimated; fullarray execution, convergence, runtime overhead and optimization remain unadmitted"
                })
            );
        }
    }
    Ok(())
}
