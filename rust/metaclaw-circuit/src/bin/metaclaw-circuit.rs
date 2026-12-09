//! Bounded source-local JSON worker. Output directories are create-new only.
use metaclaw_circuit::microstrip_corner as mcorn;
use metaclaw_circuit::devices::mosfet;
use metaclaw_circuit::microstrip_step as mstep;
use metaclaw_circuit::microstrip_tee as mtee;
use std::{fs, io::Write, path::PathBuf};
#[path = "metaclaw-circuit/progress_file.rs"]
mod progress_file;
fn capabilities() -> serde_json::Value {
    let time_methods = [
        metaclaw_circuit::periodic::IntegrationMethod::Trapezoidal,
        metaclaw_circuit::periodic::IntegrationMethod::BackwardEuler,
        metaclaw_circuit::periodic::IntegrationMethod::ConstrainedTrapezoidal,
        metaclaw_circuit::periodic::IntegrationMethod::ConstrainedTrBdf2,
        metaclaw_circuit::periodic::IntegrationMethod::TrBdf2,
    ];
    serde_json::json!({
        "schema":"metaclaw.circuit-worker-capabilities/1",
        "request_schema":"metaclaw.circuit-request/1",
        "protocol_version":2,
        "analysis_kinds":["dc","ac","scattering","sampled_scattering","hb","hb_accelerated","hb_refined","hb_sweep","envelope","envelope_accelerated","bandlimited_envelope","transient","transient_sparse","adaptive_transient","driven_pss","periodic_rf","autonomous_rf","power_characterization"],
        "features":{"guarded_operating_limits_v1":true,"guarded_advanced_analyses_v1":true,"hb_accelerated_dc_seed_v1":true,"ported_scattering_v1":true,"extended_linear_states_v1":true,"passive_em_coupling_v1":true,"sampled_scattering_v1":true,"linear_sources_v1":true,"external_sampled_network_v1":true,"current_controlled_sources_v1":true,"ideal_transmission_lines_v1":true,"quasistatic_microstrip_v1":true,"dispersive_microstrip_v1":true,"distortionless_transmission_lines_v1":true,"touchstone_n_port_v1":true,(mcorn::FEATURE):true,(mstep::FEATURE):true,(mtee::FEATURE):true,(mosfet::FEATURE):true},
        "generic_mosfet_scope":{"element_kind":"mosfet","model":mosfet::MODEL,
            "analysis_kinds":["dc","ac"],"terminal_order":["drain","gate","source","bulk"],
            "polarities":["nmos","pmos"],"terminal_currents":"into_device",
            "junction_bias":"reverse_or_zero","nominal_temperature_k":mosfet::TEMPERATURE_K,
            "charge_pairs":["gate_source","gate_drain","gate_bulk","bulk_source","bulk_drain"],
            "charge_model":"specified_linear_terminal_pairs","physical_qualified":false},
        "linear_source_scope":{"element_kinds":["current_source","vccs","vcvs"],"analysis_kinds":["dc","ac","scattering"],"current_positive":"positive_to_negative","control_voltage":"control_positive_minus_control_negative","vcvs_branch_current":"positive_to_negative","vccs_gain_unit":"siemens","vcvs_gain_unit":"dimensionless","physical_qualified":false},
        "current_controlled_source_scope":{"element_kinds":["cccs","ccvs"],"analysis_kinds":["dc","ac","scattering"],"sense":"explicit_one_branch_element_current_positive_to_negative","cccs_gain_unit":"dimensionless","ccvs_gain_unit":"ohms","self_reference":false,"physical_qualified":false},
        "ideal_transmission_line_scope":{"element_kind":"transmission_line","analysis_kinds":["dc","ac","scattering","sampled_scattering"],"model":"lossless_constant_real_impedance_and_nonnegative_delay","branch_currents":"enter_each_positive_terminal","maximum_absolute_phase_radians":1e5,"time_domain_realization":false,"physical_qualified":false},
        "lossy_transmission_line_scope":{"element_kind":"lossy_transmission_line","analysis_kinds":["dc","ac","scattering","sampled_scattering"],"model":"distortionless_constant_attenuation_v1","propagation":"gamma_l=attenuation_np+j*2*pi*f*delay_s","impedance":"constant_real","attenuation_np":[0.0,20.0],"dc_exact":true,"branch_currents":"enter_each_positive_terminal","maximum_absolute_phase_radians":1e5,"time_domain_realization":false,"physical_qualified":false},
        "quasistatic_microstrip_scope":{"element_kind":"microstrip_line","model":"hj_quasistatic_pec_v1","analysis_kinds":["dc","ac","scattering","sampled_scattering"],"width_height_ratio":[0.1,10.0],"maximum_length_height_ratio":100.0,"relative_permittivity":[1.0,20.0],"maximum_absolute_frequency_height_over_c":1e-4,"conductor":"PEC","thickness_m":0.0,"dielectric_loss_tangent":0.0,"dispersion":false,"physical_qualified":false},
        "dispersive_microstrip_scope":{"element_kind":"microstrip_dispersive","model":"mlin_hj_dispersion_loss_v1","analysis_kinds":["dc","ac","scattering","sampled_scattering"],"width_height_ratio":[0.1,10.0],"maximum_length_height_ratio":100.0,"maximum_thickness_height_ratio":0.1,"relative_permittivity":[1.0,18.0],"maximum_absolute_frequency_height_over_c":0.1,"maximum_frequency_hz":1e11,"maximum_loss_tangent":0.1,"maximum_attenuation_nepers":5.0,"maximum_absolute_phase_radians":1e5,"dispersion":["kirschning_jansen","kobayashi","yamashita"],"dielectric_loss_model":["djordjevic_svensson","frequency_independent"],"roughness_model":["smooth","hammerstad"],"conductor_models":["lee_itoh_internal_impedance","wheeler_incremental"],"wheeler_minimum_thickness_skin_depths":3,"cover":false,"physical_qualified":false,"ads_equivalent":false},
        "quasistatic_microstrip_corner_scope":{"element_kind":"microstrip_corner","model":mcorn::MODEL,"analysis_kinds":["dc","ac","scattering","sampled_scattering"],"minimum_width_height_ratio_exclusive":mcorn::minimum_width_height_ratio(),"maximum_width_height_ratio_inclusive":mcorn::MAXIMUM_WIDTH_HEIGHT_RATIO,"relative_permittivity":[mcorn::MINIMUM_RELATIVE_PERMITTIVITY,mcorn::MAXIMUM_RELATIVE_PERMITTIVITY],"maximum_frequency_hz":mcorn::MAXIMUM_FREQUENCY_HZ,"maximum_frequency_height_hz_m":mcorn::MAXIMUM_FREQUENCY_HEIGHT_HZ_M,"bend_degrees":90,"mitered":false,"conductor":"PEC","thickness_m":0.0,"dielectric_loss_tangent":0.0,"relative_permeability":1.0,"cover":false,"reference_planes":"unmitered_corner_arm_edges","branch_currents":"into_each_positive_terminal","time_domain_realization":false,"physical_qualified":false,"ads_equivalent":false},
        "quasistatic_microstrip_step_scope":{"element_kind":"microstrip_step","model":mstep::MODEL,"analysis_kinds":["dc","ac","scattering","sampled_scattering"],"wide_narrow_ratio":mstep::WIDTH_RATIO,"narrow_width_equal_to_height":true,"relative_permittivity":mstep::RELATIVE_PERMITTIVITY,"maximum_absolute_frequency_height_over_c":metaclaw_circuit::transmission_line::MAXIMUM_NORMALIZED_FREQUENCY,"centered":true,"conductor":"PEC","thickness_m":0.0,"dielectric_loss_tangent":0.0,"relative_permeability":1.0,"cover":false,"dispersion":false,"reference_planes":"coincident_width_step_plane","branch_currents":"into_each_positive_terminal","time_domain_realization":false,"physical_qualified":false,"ads_equivalent":false},
        "sampled_scattering_scope":{"core_elements":["resistor","capacitor","inductor","transmission_line","lossy_transmission_line","microstrip_line","microstrip_dispersive","microstrip_corner","microstrip_step"],"maximum_sampled_ports":8,"maximum_touchstone_file_ports":8,"maximum_blocks":8,"maximum_frequencies":256,"exact_source_frequencies_only":true,"dc_inferred":false,"causality_qualified":false,"physical_qualified":false},
        "frequency_microstrip_tee_scope": {
            "element_kind":"microstrip_tee","model":mtee::MODEL,"analysis_kinds":["dc","ac","scattering"],
            "width_height_ratio":mtee::WIDTH_HEIGHT_RATIO,"relative_permittivity":mtee::RELATIVE_PERMITTIVITY,
            "maximum_absolute_frequency_height_over_c":mtee::MAX_NORMALIZED_FREQUENCY,
            "below_lowest_higher_mode_cutoff":true,"positive_transformer_squares":true,
            "reference_planes":"tee_arm_edges","signed_reference_plane_shifts":true,
            "port_order":["main_a","main_b","side"],"branch_currents":"into_each_positive_terminal",
            "common_ground":true,"centered":true,"conductor":"PEC","thickness_m":0.0,
            "dielectric_loss_tangent":0.0,"relative_permeability":1.0,"cover":false,"dispersion":false,
            "time_domain_realization":false,"physical_qualified":false,"ads_equivalent":false
        },
        "em_analysis_kinds":["dc","ac","scattering","hb_accelerated"],
        "operating_limit_analyses":["dc","ac","scattering","hb","hb_accelerated","hb_refined","hb_sweep","envelope","envelope_accelerated","bandlimited_envelope","transient","transient_sparse","adaptive_transient","driven_pss","periodic_rf","autonomous_rf","power_characterization"],
        "advanced_operating_limit_scope":{"schema":"metaclaw.guarded-advanced-analysis/1","certificate":"metaclaw.circuit-operating-limits/1","member_schema":"metaclaw.circuit-operating-limit-member/1","model_contracts_reference":"result.operating_limits.model_contracts","maximum_evidence_bytes":67108864,"scope":"all_actual_analysis_members","member_evidence":"evidence.members","continuous_time_bound":false,"physical_qualified":false,"trajectory_derivatives":"method-specific actual endpoint/stage finite-grid estimates","envelope_derivatives":"carrier Fourier plus backward slow spectral difference"},
        "guarded_time_integrators":{
            "transient":time_methods,
            "transient_sparse":[metaclaw_circuit::periodic::IntegrationMethod::BackwardEuler],
            "adaptive_transient":time_methods,
            "driven_pss":time_methods,
            "periodic_rf":time_methods,
            "autonomous_rf":time_methods,
            "power_characterization":time_methods,
            "method_fields":{
                "transient":"analysis.options.method",
                "transient_sparse":"analysis.options.method",
                "adaptive_transient":"analysis.options.time.method",
                "driven_pss":"analysis.options.time.method",
                "periodic_rf":"analysis.request.options.time.method",
                "autonomous_rf":"analysis.request.options.time.method",
                "power_characterization":"analysis.request.controls.orbit.time.method"
            },
            "requires_explicit_charge_rank_for_constrained":true,
            "subject_to_unchanged_model_rank_stage_and_analysis_admission":true,
            "power_characterization_when_nested_require_model_limits_true":[metaclaw_circuit::periodic::IntegrationMethod::ConstrainedTrBdf2,metaclaw_circuit::periodic::IntegrationMethod::TrBdf2]
        },
        "initialization_contracts":{
            "dc":{"field":"analysis.initial","optional":false,"purpose":"physical_operating_point_guess"},
            "ac":{"field":"analysis.initial","optional":false,"purpose":"physical_operating_point_guess"},
            "scattering":{"field":"analysis.initial","optional":false,"purpose":"physical_operating_point_guess"},
            "hb":{"field":"analysis.initial_physical_state","optional":true,"purpose":"existing_dc_to_fourier_guess"},
            "hb_accelerated":{"field":"analysis.initial_physical_state","optional":true,"purpose":"existing_dc_to_fourier_guess"},
            "hb_refined":{"field":"analysis.initial_physical_state","optional":false,"override":"analysis.initial_fourier_guess","purpose":"existing_dc_or_explicit_fourier_guess"},
            "hb_sweep":{"field":"analysis.initial_physical_state","optional":true,"purpose":"existing_dc_to_fourier_guess"},
            "envelope":{"field":"analysis.initial_physical_state","optional":true,"purpose":"existing_dc_to_fourier_guess"},
            "envelope_accelerated":{"field":"analysis.initial_physical_state","optional":true,"purpose":"existing_dc_to_fourier_guess"},
            "bandlimited_envelope":{"field":"analysis.options.initial_state","optional":true,"purpose":"fresh_dc_guess_per_actual_member"},
            "transient":{"field":"analysis.initial","optional":false,"purpose":"physical_time_initial_guess"},
            "transient_sparse":{"field":"analysis.initial","optional":false,"purpose":"physical_time_initial_guess"},
            "adaptive_transient":{"field":"analysis.initial","optional":false,"purpose":"physical_time_initial_guess"},
            "driven_pss":{"field":"analysis.initial","optional":false,"purpose":"physical_shooting_initial_guess"},
            "periodic_rf":{"field":"analysis.request.initial","optional":false,"purpose":"physical_shooting_initial_guess"},
            "autonomous_rf":{"field":"analysis.request.initial","optional":false,"purpose":"physical_autonomous_initial_guess"},
            "power_characterization":{"field":"analysis.request.initial_state","optional":false,"purpose":"fresh_dc_guess_per_termination"}
        },
        "maximum_explicit_linear_states":256,
        "model_families":["lumped_mna","vbic_1_3_et_xf","passive_state_space"],
        "time_integrators":[
            metaclaw_circuit::periodic::IntegrationMethod::Trapezoidal,
            metaclaw_circuit::periodic::IntegrationMethod::BackwardEuler,
            metaclaw_circuit::periodic::IntegrationMethod::ConstrainedTrapezoidal,
            metaclaw_circuit::periodic::IntegrationMethod::ConstrainedTrBdf2,
            metaclaw_circuit::periodic::IntegrationMethod::TrBdf2
        ],
        "sampled_periodic_model_limits":true,
        "em_resource_admission":{
            "legacy":metaclaw_circuit::coupling::CouplingResourceLimits::default(),
            "maximum_explicit_passive_states":256,
            "maximum_explicit_noise_channels":256,
            "maximum_coupled_states":256,
            "requires_explicit_limits":true
        },
        "vbic_noise_semantics":metaclaw_circuit::devices::vbic::NOISE_SEMANTICS_ID,
        "leaf_worker":true,"external_engines":false,"gpu":false,"physical_qualified":false
    })
}
fn atomic_json(
    path: &std::path::Path,
    value: &serde_json::Value,
) -> Result<(), Box<dyn std::error::Error>> {
    let bytes = serde_json::to_vec_pretty(value)?;
    if bytes.len() > 128 * 1024 * 1024 {
        return Err("result exceeds 128 MiB".into());
    }
    let temporary = path.with_extension("json.partial");
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)?;
    file.write_all(&bytes)?;
    file.sync_all()?;
    drop(file);
    if path.exists() {
        return Err("output file already exists".into());
    }
    fs::rename(temporary, path)?;
    Ok(())
}
fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.first().is_some_and(|arg| arg == "--capabilities") {
        if args.len() == 1 {
            println!("{}", serde_json::to_string(&capabilities())?);
            return Ok(());
        }
        if args.len() == 2 {
            atomic_json(&PathBuf::from(&args[1]), &capabilities())?;
            return Ok(());
        }
        return Err("usage: metaclaw-circuit --capabilities [NEW_OUTPUT.json]".into());
    }
    let progress_enabled = args.len() == 3 && args[2] == "--hb-progress";
    if args.len() != 2 && !progress_enabled {
        return Err("usage: metaclaw-circuit REQUEST.json NEW_OUTPUT_DIRECTORY".into());
    }
    let input = PathBuf::from(&args[0]);
    let output = PathBuf::from(&args[1]);
    if fs::metadata(&input)?.len() > 4 * 1024 * 1024 {
        return Err("request exceeds 4 MiB".into());
    }
    let bytes = fs::read(&input)?;
    fs::create_dir(&output)?;
    fs::write(output.join("input.json"), &bytes)?;
    let execution = (|| -> Result<serde_json::Value, Box<dyn std::error::Error>> {
        let request: metaclaw_circuit::job::Request = serde_json::from_slice(&bytes)?;
        let result = if progress_enabled {
            if !matches!(
                &request.analysis,
                metaclaw_circuit::job::Analysis::HbRefined { .. }
            ) {
                return Err("HB progress requires hb_refined".into());
            }
            let mut file = progress_file::ProgressFile::create(&output.join("hb-progress.jsonl"))?;
            let mut callback =
                |record: &metaclaw_circuit::hb::ProgressRecord<'_>| file.write_record(record);
            let mut session = metaclaw_circuit::hb::ProgressSession::new(
                &mut callback,
                metaclaw_circuit::hb::MAX_PROGRESS_RECORDS,
            )?;
            metaclaw_circuit::job::execute_with_hb_progress(request, &mut session)?
        } else {
            metaclaw_circuit::job::execute(request)?
        };
        atomic_json(&output.join("result.json"), &result)?;
        Ok(result)
    })();
    match execution {
        Ok(result) => result,
        Err(error) => {
            let mut failure = serde_json::json!({"schema":"metaclaw.circuit-result/1","status":"failed","physical_qualified":false,"installed_runtime_admitted":false,"error":error.to_string()});
            if let Some(metaclaw_circuit::Error::AnalysisFailure { receipt, .. }) =
                error.downcast_ref::<metaclaw_circuit::Error>()
            {
                failure["numerical_receipt"] = receipt.clone();
            }
            fs::write(
                output.join("failure.json"),
                serde_json::to_vec_pretty(&failure)?,
            )?;
            return Err(error);
        }
    };
    println!("{}", output.join("result.json").display());
    Ok(())
}
fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}
