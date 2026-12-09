//! Original two-configuration finite-screen collimation campaign, executed in Rust.
//! Keeps the realized lens fixed during electronic steering and records each field.
use crate::{
    distant_measurement::{half_power, power},
    distant_model::{self, Screen},
    distant_result::*,
    planar_contract, planar_fields,
    planar_result::EvaluationIdentity,
    planar_weights::C0,
};
use serde_json::{Value, json};
use std::time::Instant;

/// Pre-dispatch resource admission. No fields or synthesized answers are created.
pub fn estimate(input: &Value) -> Result<Value> {
    let scene = planar_contract::validate_scene(input)?;
    let settings = &scene["distant_focus"];
    require(
        settings["operation"] == "collimation",
        "Only migrated collimation is admitted on this route",
    )?;
    distant_model::collimation_direction(&scene)?;
    require(
        settings["robustness_cases"] == 0
            && settings["array_control"] == "reset"
            && number(&scene["optimization"]["max_evaluations"])? >= 2.,
        "Collimation requires two configurations, reset drive and zero robustness cases",
    )?;
    require(
        scene["frequencies_Hz"]
            .as_array()
            .is_some_and(|v| v.len() == 1),
        "Collimation requires one frequency",
    )?;
    let lens = &scene["lenses"][0];
    let cells = distant_model::surface(lens)?.cells[0];
    require(
        vector::<3>(&lens["transform"]["position_m"])? == [0.; 3]
            && lens["applies_to"] == "both"
            && scene["shared_aperture"] == true
            && scene["tx"] == scene["rx"]
            && scene["beams"][0]["tx"] == scene["beams"][0]["rx"],
        "Collimation requires the declared reciprocal shared aperture and origin lens",
    )?;
    let n = cells * ((number(&settings["surface_samples"])? as usize).max(256)).div_ceil(cells);
    let refined = cells
        * ((number(&settings["reference_surface_samples"])? as usize).max(2 * n)).div_ceil(cells);
    require(
        refined <= 640,
        "Collimation refinement exceeds supported bound",
    )?;
    let range = number(&settings["observation_plane_z_m"])?;
    let limits = vector::<2>(&scene["observation"]["range_m"])?;
    let size = vector::<2>(&lens["size_m"])?;
    require(
        range
            >= 250f64.max(
                2. * (size[0] * size[0] + size[1] * size[1])
                    / (C0 / number(&scene["reference_frequency_Hz"])?),
            )
            && 2. * range <= limits[1],
        "Far-field range/spreading controls lie outside the declared domain",
    )?;
    let bytes = 2 * refined * refined * 160 + (64 << 20);
    require(
        bytes as f64 <= number(&scene["optimization"]["max_memory_mb"])? * 1048576.,
        "Collimation workspace exceeds declared memory budget",
    )?;
    Ok(
        json!({"workspace_bytes":bytes,"surface_samples":n,"reference_surface_samples":refined,"fresh_configurations":2,"memory_is_estimate":true}),
    )
}

pub fn run(
    input: &Value,
    identity: EvaluationIdentity<'_>,
    max_bytes: usize,
    check: &mut dyn FnMut() -> Result<()>,
    progress: &mut dyn FnMut(Value) -> Result<()>,
) -> Result<Complete> {
    let spec = planar_contract::validate_scene(input)?;
    estimate(&spec)?;
    let settings = &spec["distant_focus"];
    require(
        settings["operation"] == "collimation"
            && spec["frequencies_Hz"]
                .as_array()
                .is_some_and(|v| v.len() == 1),
        "Select the separate single-frequency collimation configuration",
    )?;
    let direction = distant_model::collimation_direction(&spec)?;
    require(
        settings["robustness_cases"] == 0 && settings["array_control"] == "reset",
        "The two-configuration collimation protocol requires zero robustness cases and reset array control",
    )?;
    let declared = &spec["lenses"][0];
    require(
        vector::<3>(&declared["transform"]["position_m"])? == [0.; 3],
        "This collimation protocol uses the lens reference plane at the world origin",
    )?;
    require(
        declared["applies_to"] == "both",
        "Shared reciprocal collimation requires the declared lens on both propagation legs",
    )?;
    require(
        spec["shared_aperture"] == true
            && spec["tx"] == spec["rx"]
            && spec["beams"][0]["tx"] == spec["beams"][0]["rx"],
        "This collimation protocol currently requires the declared shared reciprocal aperture",
    )?;
    require(
        number(&spec["optimization"]["max_evaluations"])? >= 2.,
        "Collimation and fixed-lens steering require two evaluated configurations",
    )?;
    let started = Instant::now();
    let seconds = number(&spec["optimization"]["max_seconds"])?;
    let mut checked = || {
        check()?;
        require(
            started.elapsed().as_secs_f64() < seconds,
            "Collimation campaign exhausted its explicit time allowance",
        )
    };
    checked()?;
    let candidate =
        distant_model::synthesize(&spec, identity.new_candidate_id, true, &mut checked)?;
    let lens = &candidate["lenses"][0];
    let frequency = number(&spec["reference_frequency_Hz"])?;
    let beam = &spec["beams"][0];
    let range = number(&settings["observation_plane_z_m"])?;
    let size = vector::<2>(&lens["size_m"])?;
    let fraunhofer = 2. * (size[0] * size[0] + size[1] * size[1]) / (C0 / frequency);
    require(
        range >= 250f64.max(fraunhofer),
        "The far-field demonstration plane must be at least250m and beyond the declared diagonal Fraunhofer distance",
    )?;
    let range_limits = vector::<2>(&spec["observation"]["range_m"])?;
    require(
        2. * range <= range_limits[1],
        "Collimation spreading probes at twice the plane range exceed the user-defined observation maximum",
    )?;
    let heights: Vec<f64> = serde_json::from_value(lens["thickness_m"].clone())
        .map_err(|e| metaclaw_contracts::ApiError::invalid(e.to_string()))?;
    require(
        range_limits[0] > heights.iter().copied().fold(0., f64::max),
        "The complete collimation range must be beyond the realized dielectric",
    )?;
    let cells = distant_model::surface(lens)?.cells[0];
    let count = cells * ((number(&settings["surface_samples"])? as usize).max(256)).div_ceil(cells);
    let refined_count = cells
        * ((number(&settings["reference_surface_samples"])? as usize).max(2 * count))
            .div_ceil(cells);
    require(
        refined_count <= 640,
        "Collimation refinement exceeds the supported surface bound",
    )?;
    // Two resident screens plus the original bounded detailed output set. The
    // host also applies an OS process memory limit; this is pre-allocation admission.
    require(
        2 * refined_count * refined_count * 160 + (64 << 20) <= max_bytes,
        "Collimation aggregate screen/output admission exceeds memory budget",
    )?;
    let weights = weights(&spec, false)?;
    let screen = Screen::new(
        &spec["tx"],
        &weights,
        lens,
        frequency,
        count,
        None,
        false,
        max_bytes,
        &mut checked,
    )?;
    let requested_angle = direction[0].atan2(direction[2]);
    let steering_angle = requested_angle + 0.5f64.to_radians();
    let steering_target = [range * steering_angle.tan(), 0., range];
    let (steered, transfer) = screen.matched_weights(
        &weights.iter().map(|v| v.norm()).collect::<Vec<_>>(),
        steering_target,
        &mut checked,
    )?;
    let angles = linspace(requested_angle - 0.025, requested_angle + 0.025, 301);
    let lateral = angles.iter().map(|a| range * a.tan()).collect::<Vec<_>>();
    let y_lateral = linspace(-0.025, 0.025, 301)
        .iter()
        .map(|a| range * a.tan())
        .collect::<Vec<_>>();
    let x_points = lateral.iter().map(|x| [*x, 0., range]).collect::<Vec<_>>();
    let mut distances = linspace(range_limits[0], range_limits[1], 61);
    distances.push(range);
    distances.sort_by(f64::total_cmp);
    distances.dedup();
    let mut arrays = Arrays::default();
    arrays.real("angular_coordinate_rad", angles)?;
    arrays.real("transverse_coordinate_m", lateral.clone())?;
    arrays.real("transverse_y_coordinate_m", y_lateral.clone())?;
    arrays.real("range_coordinate_m", distances.clone())?;
    arrays.complex("steering_port_transfer", transfer)?;
    arrays.real("physical_thickness_m", heights)?;
    let mut rows = Vec::new();
    let mut ledger = Vec::new();
    let mut nominal = None;
    for (index, (case_id, label, excitation)) in [
        (
            "collimated_nominal",
            "New physical lens, collimated output",
            &weights,
        ),
        (
            "collimated_steered",
            "Fixed lens, electronic request +0.5 degrees",
            &steered,
        ),
    ]
    .into_iter()
    .enumerate()
    {
        checked()?;
        let then = Instant::now();
        progress(
            json!({"phase":"far_field_collimation","completed":index,"total":2,"case":case_id}),
        )?;
        let other = if index == 1 {
            Some(Screen::new(
                &spec["tx"],
                excitation,
                lens,
                frequency,
                count,
                None,
                false,
                max_bytes,
                &mut checked,
            )?)
        } else {
            None
        };
        let current = other.as_ref().unwrap_or(&screen);
        let field_x = current.field(&x_points, &mut checked)?;
        let mut peak = 0;
        for i in 1..field_x.len() {
            if power(&field_x[i]) > power(&field_x[peak]) {
                peak = i;
            }
        }
        let measured_x = lateral[peak];
        let y_points = y_lateral
            .iter()
            .map(|y| [measured_x, *y, range])
            .collect::<Vec<_>>();
        let angle = if index == 0 {
            requested_angle
        } else {
            steering_angle
        };
        let axial_points = distances
            .iter()
            .map(|z| [*z * angle.tan(), 0., *z])
            .collect::<Vec<_>>();
        let field_y = current.field(&y_points, &mut checked)?;
        let field_range = current.field(&axial_points, &mut checked)?;
        let power_x = field_x.iter().map(power).collect::<Vec<_>>();
        let power_y = field_y.iter().map(power).collect::<Vec<_>>();
        let power_range = field_range.iter().map(power).collect::<Vec<_>>();
        let peak = half_power(&distances, &power_range)?;
        let width_x = half_power(&lateral, &power_x)?;
        let width_y = half_power(&y_lateral, &power_y)?;
        let target = if index == 0 {
            [range * requested_angle.tan(), 0., range]
        } else {
            steering_target
        };
        let target_field = current.field(&[target], &mut checked)?;
        let bare_field = planar_fields::weighted_source_fields_with(
            &spec["tx"],
            &[target],
            frequency,
            excitation,
            &mut checked,
        )?;
        let target_power = power(&target_field[0]);
        let bare_power = power(&bare_field[0]);
        rows.push(json!({"id":case_id,"label":label,"run_id":identity.run_id,"candidate_id":candidate["id"],"source_state_id":format!("{}:{case_id}",identity.run_id),"frequency_Hz":frequency,"beam_id":beam["id"],"evidence":"realized_analytical","normalization_id":"unit-l2-aperture-drive-v1","requested_target_m":target,
            "axial":{"coordinate_m":distances,"power":power_range},"transverse_x":{"coordinate_m":lateral,"power":power_x},"transverse_y":{"coordinate_m":y_lateral,"power":power_y},
            "metrics":{"axial_peak_m":peak["peak"],"axial_peak_kind":peak["kind"],"axial_half_power_m":peak["crossings"],"axial_fwhm_m":peak["width"],"transverse_peak_m":[width_x["peak"],width_y["peak"]],"transverse_fwhm_m":[width_x["width"],width_y["width"]],"target_power":target_power,"identical_drive_improvement_dB":10.*(target_power.max(1e-30)/bare_power.max(1e-30)).log10()},
            "weights":complex(excitation),"requested_direction_deg":angle.to_degrees(),"measured_peak_direction_deg":number(&width_x["peak"])?.atan2(range).to_degrees(),
            "measurement":{"x_cut_y_m":0.,"y_cut_x_m":measured_x,"range_direction_deg":angle.to_degrees(),"cut_reference":"X cut at Y=0; Y cut through the measured X-cut maximum"},"interpretation":"Finite-range angular beam cut; an axial boundary maximum is spreading, not a depth focus."}));
        for (suffix, field) in [
            ("x_E", &field_x),
            ("y_E", &field_y),
            ("range_E", &field_range),
            ("target_E", &target_field),
        ] {
            arrays.fields(&format!("{case_id}_{suffix}"), field)?;
        }
        arrays.points(&format!("{case_id}_y_points_m"), &y_points)?;
        arrays.points(&format!("{case_id}_range_points_m"), &axial_points)?;
        ledger.push(json!({"evaluation":index+1,"case_id":case_id,"candidate_id":candidate["id"],"elapsed_seconds":then.elapsed().as_secs_f64(),"geometry_resynthesized":index==0&&spec.get("initial_candidate").is_none_or(Value::is_null)}));
        if index == 0 {
            nominal = Some((
                field_x,
                field_y,
                field_range,
                target_field,
                bare_field,
                y_points,
                axial_points,
            ));
        }
    }
    checked()?;
    let (field_x, field_y, field_range, target_tx, target_bare, y_points, axial_points) =
        nominal.expect("Exactly two admitted cases");
    let probes = [x_points[130], x_points[150], x_points[170]];
    let coarse = [field_x[130], field_x[150], field_x[170]];
    let refined = Screen::new(
        &spec["tx"],
        &weights,
        lens,
        frequency,
        refined_count,
        None,
        false,
        max_bytes,
        &mut checked,
    )?;
    let reference = refined.field(&probes, &mut checked)?;
    drop(refined);
    let error = relative_error(&coarse, &reference);
    let spread_distances = [range, 2. * range];
    let spread_points = spread_distances.map(|z| [z * requested_angle.tan(), 0., z]);
    let spread_fields = screen.field(&spread_points, &mut checked)?;
    let spread_power = spread_fields.iter().map(power).collect::<Vec<_>>();
    require(
        spread_power.iter().all(|p| p.is_finite() && *p > 0.),
        "Far-field spreading requires positive finite measured power at both declared probes",
    )?;
    let exponent = -(spread_power[1] / spread_power[0]).ln() / 2f64.ln();
    arrays.real("spreading_ranges_m", spread_distances.to_vec())?;
    arrays.fields("spreading_E", &spread_fields)?;
    arrays.points("convergence_points_m", &probes)?;
    arrays.fields("coarse_probe_E", &coarse)?;
    arrays.fields("refined_probe_E", &reference)?;
    let numerical_passed = error < 0.02;
    let verified = json!({"passed":numerical_passed,"physical_quadrature":[count,refined_count],"frozen_physical_complex_L2":error,"scope":"Frozen quantized physical lens, nominal-excitation unscaled complex field probes; scalar analytical model"});
    let collimation = json!({"kind":"far_field_collimation","plane_range_m":range,"fraunhofer_diagonal_m":fraunhofer,"power_range_exponent":exponent,"spreading_ranges_m":spread_distances,"spreading_powers":spread_power,"requested_steering_deg":steering_angle.to_degrees(),"actual_steering_deg":rows[1]["measured_peak_direction_deg"],"same_frozen_lens":true,"aperture_for_20mm_fwhm_at_250m_estimate_m":0.886*(C0/frequency)*250./0.02,"feasibility":"Diffraction spreads this40cm aperture into a metre-scale beam at250m. The0.886lambdaR/D estimate is a uniform-aperture far-field approximation, not an arbitrary-depth-focus promise."});
    let points = x_points
        .into_iter()
        .chain(y_points)
        .chain(axial_points)
        .collect::<Vec<_>>();
    let tx = field_x
        .into_iter()
        .chain(field_y)
        .chain(field_range)
        .collect::<Vec<_>>();
    let bare = planar_fields::weighted_source_fields_with(
        &spec["tx"],
        &points,
        frequency,
        &weights,
        &mut checked,
    )?;
    let receive_weights = crate::distant_result::weights(&spec, true)?;
    let (rx, bare_rx, target_rx, target_bare_rx) = if receive_weights == weights {
        (
            tx.clone(),
            bare.clone(),
            target_tx.clone(),
            target_bare.clone(),
        )
    } else {
        let receive = Screen::new(
            &spec["rx"],
            &receive_weights,
            lens,
            frequency,
            count,
            None,
            false,
            max_bytes,
            &mut checked,
        )?;
        let target = [range * requested_angle.tan(), 0., range];
        (
            receive.field(&points, &mut checked)?,
            planar_fields::weighted_source_fields_with(
                &spec["rx"],
                &points,
                frequency,
                &receive_weights,
                &mut checked,
            )?,
            receive.field(&[target], &mut checked)?,
            planar_fields::weighted_source_fields_with(
                &spec["rx"],
                &[target],
                frequency,
                &receive_weights,
                &mut checked,
            )?,
        )
    };
    arrays.fields("nominal_rx_E", &rx)?;
    arrays.fields("nominal_bare_rx_E", &bare_rx)?;
    arrays.fields("nominal_target_rx_E", &target_rx)?;
    arrays.fields("nominal_target_bare_rx_E", &target_bare_rx)?;
    let surface = cell_surface(
        &spec,
        lens,
        &weights,
        &receive_weights,
        &mut arrays,
        "Physical cell-center incident samples and local slab; not a far-field power or efficiency measurement",
        &mut checked,
    )?;
    let metrics = json!({"target_intensity":rows[0]["metrics"]["target_power"],"target_enhancement_dB":rows[0]["metrics"]["identical_drive_improvement_dB"],"receive_sensitivity":power(&target_rx[0]),"two_way_sensitivity":radar(&target_tx,&target_rx)[0]});
    let record = json!({"beam_id":beam["id"],"frequency_Hz":frequency,"candidate_id":candidate["id"],"points_m":points,"grid_shape":[points.len(),1],"observation":{"points_m":points,"shape":[points.len(),1]},"fields":{"tx_bare":complex_vectors(&bare),"tx_lens":complex_vectors(&tx),"rx_bare":complex_vectors(&bare_rx),"rx_lens":complex_vectors(&rx)},"relative_radar":{"bare":radar(&bare,&bare_rx),"lens":radar(&tx,&rx)},"weights":{"tx":complex(&weights),"rx":complex(&receive_weights)},"metrics":metrics,"target_fields":{"tx":complex_vectors(&target_tx),"rx":complex_vectors(&target_rx),"bare_tx":complex_vectors(&target_bare),"bare_rx":complex_vectors(&target_bare_rx)},"evidence":{"candidate_id":candidate["id"],"model":"Direct finite-screen RS1 with lossy local dielectric and bypass","receive_convention":"c^H v: reciprocal excitation conjugates the declared receive combining coefficients"}});
    let extension = json!({"run_id":identity.run_id,"candidate_id":candidate["id"],"experiment_kind":"collimation","reference_plane":{"name":"Lens entrance / phase-equivalent plane","origin_m":lens["transform"]["position_m"],"convention":"Quantized height extends+Z; local slab phase is relative to equal air thickness. Plane-wave phase synthesis; no3m spherical design."},"requested_target_m":settings["requested_target_m"],"phase_design_target_m":null,"normalization":{"id":"unit-l2-aperture-drive-v1","description":"Same unit source drive, relative squared field; no range-loss compensation","power_reference":power(&target_bare[0])},"numerical_status":if numerical_passed{"verified"}else{"failed"},"cases":rows,"numerical_verification":verified,"collimation":collimation,"acceptance":{"kind":"far_field_collimation","passed":numerical_passed&&1.8<exponent&&exponent<2.2,"checks":{"numerical_complex_probes":numerical_passed,"inverse_square_spreading":1.8<exponent&&exponent<2.2},"finite_focus_criteria_apply":false},"campaign":{"evaluations":2,"maximum_evaluations":spec["optimization"]["max_evaluations"],"elapsed_seconds":started.elapsed().as_secs_f64(),"maximum_seconds":seconds,"ledger":ledger}});
    let result = json!({"schema":planar_contract::RESULT_SCHEMA,"run_id":identity.run_id,"candidate_id":candidate["id"],"created_at":identity.created_at,"scene":spec,"candidate":candidate,"fidelity":"analytical","records":[record],"surfaces":[surface],"metrics":metrics,"normalization":extension["normalization"],"constraints":{"feasible":true,"violations":[]},"convergence":verified,"provenance":{"evaluator":"metaclaw-lens Rust distant_collimation","scientific_validation":false,"calibrated":false},"limitations":["Local dielectric/scalar diffraction approximation; no native or measured hardware validation.","Array steering is limited by the actual lens-inclusive port response; requested and measured angles are separate.","Metre-scale diffraction and range spreading preclude a20mm far-distance focus with this aperture."],"distant_focus":extension});
    checked()?;
    Ok(Complete { result, arrays })
}
