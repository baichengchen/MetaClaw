//! Original finite-distance focus campaign (qualification, observation and
//! fixed-lens electronic control), executed in Rust. Every listed configuration
//! is a fresh analytical evaluation of the frozen realized lens; nothing is replayed.
use crate::{
    distant_focus_cases,
    distant_focus_verify::{self, Verification},
    distant_measurement::{Measured, half_power, measured_case, power},
    distant_model::{self, Screen},
    distant_result::*,
    distant_screen::Precision,
    numpy_rng::NumpyRng,
    planar_contract, planar_fields,
    planar_result::EvaluationIdentity,
    planar_weights::C0,
};
use metaclaw_contracts::{ApiError, ErrorCode};
use num_complex::Complex64 as C;
use serde_json::{Value, json};
use std::time::Instant;

const NORMALIZATION_ID: &str = "unit-l2-aperture-drive-v1";
const NORMALIZATION: &str =
    "Unit sum|w|^2 source-drive normalization; relative squared E, not calibrated gain or watts";
const SURFACE_MODEL: &str = "Physical cell-center incident samples and local-slab auxiliary; dense quadrature fields are retained in binary evidence";
/// Original recorded z planes, kept only inside the declared observation range.
const RECORDED_PLANES_M: [f64; 11] = [1.5, 2., 2.5, 2.75, 3., 3.25, 3.5, 4., 5., 6., 10.];

/// Original target probes are single vectors: shape [3], not [1,3].
fn target_array(arrays: &mut Arrays, name: &str, field: [C; 3]) -> Result<()> {
    arrays.insert(name, vec![3], Values::Complex(field.to_vec()))
}
fn plane_array(
    arrays: &mut Arrays,
    name: &str,
    x: &[f64],
    y: &[f64],
    fields: &[[C; 3]],
) -> Result<()> {
    arrays.insert(
        name,
        vec![y.len(), x.len(), 3],
        Values::Complex(fields.iter().flatten().copied().collect()),
    )
}
/// Original per-case roster and order: axial, cuts, target, then dense x/y/plane.
fn case_arrays(arrays: &mut Arrays, id: &str, m: &Measured) -> Result<()> {
    for key in ["axial_E", "transverse_x_E", "transverse_y_E"] {
        arrays.fields(&format!("{id}_{key}"), &m.fields[key])?;
    }
    target_array(arrays, &format!("{id}_target_E"), m.fields["target_E"][0])?;
    if m.dense_shape.is_some() {
        let (x, y) = (&m.coordinates["x_m"], &m.coordinates["y_m"]);
        arrays.real(&format!("{id}_x_m"), x.clone())?;
        arrays.real(&format!("{id}_y_m"), y.clone())?;
        plane_array(arrays, &format!("{id}_plane_E"), x, y, &m.fields["plane_E"])?;
    }
    Ok(())
}
/// `values[::stride, ::stride]` of a row-major grid with `nx` columns.
fn strided(values: &[f64], nx: usize, stride: usize) -> Vec<Vec<f64>> {
    values
        .chunks(nx)
        .step_by(stride)
        .map(|row| row.iter().step_by(stride).copied().collect())
        .collect()
}
/// First maximum, as NumPy argmax over a flattened grid.
fn argmax(values: &[f64]) -> usize {
    let mut best = 0;
    for (i, v) in values.iter().enumerate().skip(1) {
        if *v > values[best] {
            best = i;
        }
    }
    best
}
/// NumPy median: the middle sample, or the mean of the two middle samples.
fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    let n = values.len();
    if n.is_multiple_of(2) {
        (values[n / 2 - 1] + values[n / 2]) / 2.
    } else {
        values[n / 2]
    }
}
fn decibels(ratio: f64) -> f64 {
    10. * ratio.log10()
}

/// Requested entry: memory admission from the declared scene budget and no
/// progress receipts. Runtime dispatch with a job memory limit uses [`run`].
pub fn evaluate(
    input: &Value,
    identity: EvaluationIdentity<'_>,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<Complete> {
    let started = Instant::now();
    let scene = planar_contract::validate_scene(input)?;
    let bytes = number(&scene["optimization"]["max_memory_mb"])? * 1048576.;
    campaign(input, identity, bytes as usize, started, check, &mut |_| Ok(()))
}

/// Same contract as `distant_collimation::run`; `max_seconds` is charged from entry.
pub fn run(
    input: &Value,
    identity: EvaluationIdentity<'_>,
    max_bytes: usize,
    check: &mut dyn FnMut() -> Result<()>,
    progress: &mut dyn FnMut(Value) -> Result<()>,
) -> Result<Complete> {
    campaign(input, identity, max_bytes, Instant::now(), check, progress)
}

fn campaign(
    input: &Value,
    identity: EvaluationIdentity<'_>,
    max_bytes: usize,
    started: Instant,
    check: &mut dyn FnMut() -> Result<()>,
    progress: &mut dyn FnMut(Value) -> Result<()>,
) -> Result<Complete> {
    let spec = planar_contract::validate_scene(input)?;
    // Admission precedes any synthesis, RNG draw or field evaluation.
    let admitted = distant_focus_cases::estimate(&spec)?;
    let size = |key: &str| {
        admitted[key]
            .as_u64()
            .map(|v| v as usize)
            .ok_or_else(|| ApiError::invalid("Finite-focus admission is incomplete"))
    };
    let physical_count = size("surface_samples")?;
    let refined_count = size("reference_surface_samples")?;
    require(
        size("workspace_bytes")? <= max_bytes,
        "Finite-focus workspace exceeds the job memory budget",
    )?;
    let settings = &spec["distant_focus"];
    let qualification = settings["operation"] == "qualification";
    let seconds = number(&spec["optimization"]["max_seconds"])?;
    let mut checked = || -> Result<()> {
        check()?;
        if started.elapsed().as_secs_f64() >= seconds {
            return Err(ApiError::new(
                ErrorCode::Cancelled,
                "Distant-focus aggregate wall-time budget exhausted",
            ));
        }
        Ok(())
    };
    checked()?;
    let candidate =
        distant_model::synthesize(&spec, identity.new_candidate_id, false, &mut checked)?;
    let candidate_id = candidate["id"]
        .as_str()
        .ok_or_else(|| ApiError::invalid("Candidate identity absent"))?
        .to_owned();
    let lens = &candidate["lenses"][0];
    let frequency = number(&spec["reference_frequency_Hz"])?;
    let beam = &spec["beams"][0];
    let base = weights(&spec, false)?;
    let target = vector::<3>(&settings["requested_target_m"])?;
    let range = vector::<2>(&spec["observation"]["range_m"])?;
    let axial = distant_focus_verify::axis(range[0], range[1], number(&settings["axial_step_m"])?)?;
    let extent = number(&settings["xy_extent_m"])?;
    let step = number(&settings["xy_step_m"])?;
    let mut arrays = Arrays::default();
    // This pre-campaign screen only defines matched/electronic controls; every
    // listed configuration below is evaluated with its own fresh screen.
    let cases = {
        let prepared = Screen::new(
            &spec["tx"],
            &base,
            lens,
            frequency,
            physical_count,
            None,
            false,
            max_bytes,
            &mut checked,
        )?;
        let mut normals = |seed: u64, count: usize| {
            let mut rng = NumpyRng::new(seed);
            (0..count).map(|_| rng.standard_normal()).collect::<Vec<_>>()
        };
        distant_focus_cases::build(
            &spec,
            lens,
            &base,
            &prepared,
            &mut arrays,
            &mut normals,
            &mut checked,
        )?
    };
    let mut rows: Vec<Value> = Vec::with_capacity(cases.len());
    let mut ledger = Vec::with_capacity(cases.len());
    let mut nominal: Option<(Screen, Measured, usize)> = None;
    let mut ideal: Option<(Screen, usize)> = None;
    for case in &cases {
        checked()?;
        progress(
            json!({"phase":"distant_focus","completed":ledger.len(),"total":cases.len(),"case":case.id}),
        )?;
        let then = Instant::now();
        let (count, phase_target) = if case.ideal {
            (
                number(&settings["surface_samples"])? as usize,
                Some(vector::<3>(&settings["phase_design_target_m"])?),
            )
        } else {
            (physical_count, None)
        };
        let screen = Screen::new(
            &case.aperture,
            &case.weights,
            &case.lens,
            case.frequency,
            count,
            phase_target,
            case.bare,
            max_bytes,
            &mut checked,
        )?;
        let dense = case.id == "realized_lens" || case.id == "ideal_phase";
        let mut measured =
            measured_case(&screen, case.target, &axial, extent, step, dense, &mut checked)?;
        let own_bare = power(
            &planar_fields::weighted_source_fields_with(
                &case.aperture,
                &[case.target],
                case.frequency,
                &case.weights,
                &mut checked,
            )?[0],
        );
        let metrics = &mut measured.data["metrics"];
        let target_power = number(&metrics["target_power"])?;
        metrics["identical_drive_improvement_dB"] =
            json!(decibels(target_power.max(1e-30) / own_bare.max(1e-30)));
        metrics["own_identical_drive_bare_target_power"] = json!(own_bare);
        let physical_id = if case.physical_unchanged && !case.bare && !case.ideal {
            candidate_id.clone()
        } else {
            format!("{candidate_id}-{}", case.id)
        };
        let state = format!("{}:{}", identity.run_id, case.id);
        let mut row = json!({"id":case.id,"label":case.label,"run_id":identity.run_id,"candidate_id":physical_id,"source_state_id":state,"frequency_Hz":case.frequency,"beam_id":beam["id"],"evidence":if case.ideal||case.bare{"ideal_reference"}else{"realized_analytical"},"normalization_id":NORMALIZATION_ID,"requested_target_m":case.target,"weights":complex(&case.weights),"aperture":case.aperture,"physical_pose":case.lens["transform"],"experiment":case.metadata});
        if let (Value::Object(row), Value::Object(data)) =
            (&mut row, std::mem::take(&mut measured.data))
        {
            row.extend(data);
        }
        case_arrays(&mut arrays, &case.id, &measured)?;
        let evaluation = ledger.len() + 1;
        ledger.push(json!({"evaluation":evaluation,"case_id":case.id,"candidate_id":physical_id,"source_state_id":state,"elapsed_seconds":then.elapsed().as_secs_f64(),"geometry_resynthesized":false,"status":"evaluated"}));
        rows.push(row);
        if case.id == "realized_lens" {
            nominal = Some((screen, measured, rows.len() - 1));
        } else if case.ideal {
            ideal = Some((screen, rows.len() - 1));
        }
    }
    drop(cases);
    let (mut nominal, nominal_measured, nominal_index) =
        nominal.ok_or_else(|| ApiError::invalid("Realized lens configuration was not evaluated"))?;
    let bare_power = match rows.iter().find(|r| r["id"] == "bare_same_drive") {
        Some(row) => number(&row["metrics"]["target_power"])?,
        None => power(
            &planar_fields::weighted_source_fields_with(
                &spec["tx"],
                &[target],
                frequency,
                &nominal.weights,
                &mut checked,
            )?[0],
        ),
    };
    for row in &mut rows {
        let p = number(&row["metrics"]["target_power"])?;
        row["metrics"]["relative_to_nominal_bare_reference_dB"] =
            json!(decibels(p.max(1e-30) / bare_power.max(1e-30)));
    }
    let nominal_power = number(&rows[nominal_index]["metrics"]["target_power"])?;
    let nominal_peak = number(&rows[nominal_index]["metrics"]["axial_peak_m"])?;
    let mut robustness = Vec::new();
    for row in &rows {
        if row["experiment"]["robustness"] == true {
            let degradation =
                decibels(nominal_power / number(&row["metrics"]["target_power"])?.max(1e-30));
            let shift = (number(&row["metrics"]["axial_peak_m"])? - nominal_peak).abs();
            robustness.push(json!({"case_id":row["id"],"degradation_dB":degradation,"axial_peak_displacement_m":shift,"transverse_peak_m":row["metrics"]["transverse_peak_m"],"passed":degradation<=3.&&shift<=0.3}));
        }
    }
    checked()?;
    // Qualification weights are the base drive; observation/control weights are
    // the retained electronic state of the realized lens.
    let mut verification = distant_focus_verify::run(
        Verification {
            scene: &spec,
            nominal: &nominal,
            nominal_measurement: &nominal_measured,
            nominal_row: &rows[nominal_index],
            ideal: ideal.as_ref().map(|(screen, index)| (screen, &rows[*index])),
            base_weights: &nominal.weights,
            axial: &axial,
            refined_count,
            max_bytes,
        },
        &mut arrays,
        &mut checked,
    )?;
    drop(ideal);
    // Internal operation-level status; the published schema is the original one.
    let passed = verification
        .as_object_mut()
        .and_then(|v| v.remove("operation_checks_passed"))
        .and_then(|v| v.as_bool())
        .ok_or_else(|| ApiError::invalid("Numerical verification status absent"))?;
    let qualified = passed && qualification;
    let acceptance =
        distant_focus_verify::acceptance(&rows[nominal_index]["metrics"], target, qualified)?;
    checked()?;
    // Display LOD is separate from the dense plane metrics and binary data.
    let preview_x = linspace(-0.15, 0.15, 41);
    let preview_z = linspace(range[0], range[1], 81);
    let preview = preview_z
        .iter()
        .flat_map(|z| preview_x.iter().map(move |x| [*x, 0., *z]))
        .collect::<Vec<_>>();
    let tx = nominal.field(&preview, &mut checked)?;
    let bare_tx = planar_fields::weighted_source_fields_with(
        &spec["tx"],
        &preview,
        frequency,
        &nominal.weights,
        &mut checked,
    )?;
    // Sequential receive: its own screen and receive-convention weights.
    let rx_weights = weights(&spec, true)?;
    let receive = Screen::new(
        &spec["rx"],
        &rx_weights,
        lens,
        frequency,
        physical_count,
        None,
        false,
        max_bytes,
        &mut checked,
    )?;
    let rx = receive.field(&preview, &mut checked)?;
    let bare_rx = planar_fields::weighted_source_fields_with(
        &spec["rx"],
        &preview,
        frequency,
        &rx_weights,
        &mut checked,
    )?;
    let yz = preview.iter().map(|p| [0., p[0], p[2]]).collect::<Vec<_>>();
    let yz_tx = nominal.field(&yz, &mut checked)?;
    arrays.points("overview_yz_points_m", &yz)?;
    arrays.fields("overview_yz_tx_E", &yz_tx)?;
    let target_tx = nominal.field(&[target], &mut checked)?;
    let target_rx = receive.field(&[target], &mut checked)?;
    drop(receive);
    let target_bare_tx = planar_fields::weighted_source_fields_with(
        &spec["tx"],
        &[target],
        frequency,
        &nominal.weights,
        &mut checked,
    )?;
    let target_bare_rx = planar_fields::weighted_source_fields_with(
        &spec["rx"],
        &[target],
        frequency,
        &rx_weights,
        &mut checked,
    )?;
    let transmission_fraction = nominal.transmission.iter().map(C::norm_sqr).sum::<f64>()
        / nominal.transmission.len() as f64;
    let metrics = json!({"target_intensity":power(&target_tx[0]),"bare_target_intensity":power(&target_bare_tx[0]),"target_enhancement_dB":rows[nominal_index]["metrics"]["identical_drive_improvement_dB"],"receive_sensitivity":power(&target_rx[0]),"two_way_sensitivity":radar(&target_tx,&target_rx)[0],"focus_position_error_m":(nominal_peak-target[2]).abs(),"local_slab_transmission_fraction":transmission_fraction});
    let intensity = |f: &[[C; 3]]| f.iter().map(power).collect::<Vec<_>>();
    let record = json!({"beam_id":beam["id"],"frequency_Hz":frequency,"candidate_id":candidate_id,"points_m":preview,"grid_shape":[41,81],"observation":{"points_m":preview,"shape":[41,81]},
        "fields":{"tx_bare":complex_vectors(&bare_tx),"tx_lens":complex_vectors(&tx),"rx_bare":complex_vectors(&bare_rx),"rx_lens":complex_vectors(&rx)},
        "intensity":{"tx_bare":intensity(&bare_tx),"tx_lens":intensity(&tx),"rx_bare":intensity(&bare_rx),"rx_lens":intensity(&rx)},
        "relative_radar":{"bare":radar(&bare_tx,&bare_rx),"lens":radar(&tx,&rx)},
        "weights":{"tx":complex(&nominal.weights),"rx":complex(&rx_weights)},"metrics":metrics,
        "target_fields":{"tx":complex_vectors(&target_tx),"rx":complex_vectors(&target_rx),"bare_tx":complex_vectors(&target_bare_tx),"bare_rx":complex_vectors(&target_bare_rx)},
        "evidence":{"model":"Planar local slab plus RS1 diffraction with bypass","physical_geometry_evaluated":true,"preview_is_renderer_LOD":true,"metrics_use_full_dense_plane_and_axial_samples":true}});
    drop((tx, bare_tx, rx, bare_rx));
    let illumination = nominal.incident.iter().map(power).collect::<Vec<_>>();
    let total = illumination.iter().sum::<f64>();
    let effective = total.powi(2) / illumination.iter().map(|v| v * v).sum::<f64>().max(1e-30)
        * nominal.area;
    let display_z = number(&settings["observation_plane_z_m"])?;
    let display = if display_z == target[2] {
        None
    } else {
        Some(nominal.plane(
            display_z,
            [target[0], target[1]],
            extent,
            step,
            1.,
            Precision::Complex128,
            &mut checked,
        )?)
    };
    let (display_x, display_y, display_e) = match &display {
        Some(p) => (p.x.as_slice(), p.y.as_slice(), p.fields.as_slice()),
        None => (
            nominal_measured.coordinates["x_m"].as_slice(),
            nominal_measured.coordinates["y_m"].as_slice(),
            nominal_measured.fields["plane_E"].as_slice(),
        ),
    };
    plane_array(&mut arrays, "observation_plane_E", display_x, display_y, display_e)?;
    arrays.real("observation_plane_x_m", display_x.to_vec())?;
    arrays.real("observation_plane_y_m", display_y.to_vec())?;
    // Original np.asarray(scalar): a zero-dimensional array.
    arrays.insert("observation_plane_z_m", vec![], Values::Real(vec![display_z]))?;
    let grid = display_e.iter().map(power).collect::<Vec<_>>();
    let stride = display_y.len().div_ceil(61).max(1);
    let power_grid = json!({"plane":"xy","z_m":display_z,"x_m":display_x.iter().step_by(stride).copied().collect::<Vec<_>>(),"y_m":display_y.iter().step_by(stride).copied().collect::<Vec<_>>(),"power":strided(&grid,display_x.len(),stride),"display_stride":stride,"full_shape":[display_y.len(),display_x.len()],"binary_array":"observation_plane_E"});
    drop(display);
    let mut library = Vec::new();
    let mut sampled_waist = Value::Null;
    if qualification {
        let mut planes = vec![target[2]];
        planes.extend(
            RECORDED_PLANES_M
                .into_iter()
                .filter(|z| range[0] <= *z && *z <= range[1]),
        );
        planes.sort_by(f64::total_cmp);
        planes.dedup();
        for (index, &z) in planes.iter().enumerate() {
            checked()?;
            let computed;
            let (px, py, values) = if z == target[2] {
                (
                    &nominal_measured.coordinates["x_m"],
                    &nominal_measured.coordinates["y_m"],
                    &nominal_measured.fields["plane_E"],
                )
            } else {
                computed = nominal.plane(
                    z,
                    [target[0], target[1]],
                    extent,
                    step,
                    1.,
                    Precision::Complex128,
                    &mut checked,
                )?;
                (&computed.x, &computed.y, &computed.fields)
            };
            let nx = px.len();
            let powers = values.iter().map(power).collect::<Vec<_>>();
            let peak = argmax(&powers);
            let (iy, ix) = (peak / nx, peak % nx);
            let column = powers.iter().skip(ix).step_by(nx).copied().collect::<Vec<_>>();
            let widths = [
                half_power(px, &powers[iy * nx..(iy + 1) * nx])?["width"].clone(),
                half_power(py, &column)?["width"].clone(),
            ];
            let name = format!("recorded_plane_{index:02}_E");
            plane_array(&mut arrays, &name, px, py, values)?;
            let plane_stride = py.len().div_ceil(61).max(1);
            library.push(json!({"plane":"xy","z_m":z,"x_m":px.iter().step_by(plane_stride).copied().collect::<Vec<_>>(),"y_m":py.iter().step_by(plane_stride).copied().collect::<Vec<_>>(),
                "power":strided(&powers,nx,plane_stride),"display_stride":plane_stride,"full_shape":[py.len(),nx],"binary_array":name,"transverse_fwhm_m":widths,
                "transverse_peak_m":[px[ix],py[iy]],"full_coordinate_arrays":["realized_lens_x_m","realized_lens_y_m"]}));
        }
        // First minimum of the width product over planes with both widths defined.
        let mut waist: Option<(&Value, f64)> = None;
        for plane in &library {
            let widths = &plane["transverse_fwhm_m"];
            if let (Some(a), Some(b)) = (widths[0].as_f64(), widths[1].as_f64())
                && waist.is_none_or(|(_, best)| a * b < best)
            {
                waist = Some((plane, a * b));
            }
        }
        if let Some((plane, _)) = waist {
            sampled_waist = json!({"z_m":plane["z_m"],"transverse_fwhm_m":plane["transverse_fwhm_m"],
                "criterion":"Minimum geometric mean of valid X/Y half-power principal-cut widths around each measured plane maximum",
                "plane_spacing_scope":"Discrete retained z planes; maxima can be off-center or secondary lobes. Not a continuous or Gaussian-waist estimate.",
                "sampled_z_m":planes});
        }
    }
    let degradations = robustness
        .iter()
        .map(|r| number(&r["degradation_dB"]))
        .collect::<Result<Vec<_>>>()?;
    let robustness = json!({"cases":robustness,
        "observed_pass_fraction":(!robustness.is_empty()).then(|| robustness.iter().filter(|r| r["passed"] == true).count() as f64 / robustness.len() as f64),
        "median_degradation_dB":(!degradations.is_empty()).then(|| median(degradations.clone())),
        "worst_degradation_dB":degradations.iter().copied().reduce(|a, b| if b > a { b } else { a }),
        "population_reliability_claim":false});
    let size = vector::<2>(&lens["size_m"])?;
    let span = (size[0] * size[0] + size[1] * size[1]).sqrt();
    let yz_power = yz_tx.iter().map(power).collect::<Vec<_>>();
    let yz_grid = yz_power.chunks(41).map(<[f64]>::to_vec).collect::<Vec<_>>();
    let mut extension = json!({"run_id":identity.run_id,"candidate_id":candidate_id,
        "reference_plane":{"name":"Lens entrance / phase-equivalent reference plane","origin_m":lens["transform"]["position_m"],
            "convention":"Heights extrude in+Z. Local slab transmission is relative to the same air thickness; the homogeneous phase-equivalent mask is at the entrance. Observations lie beyond all columns; oblique/nonlocal internal propagation is not modeled."},
        "requested_target_m":target,"phase_design_target_m":settings["phase_design_target_m"],
        "normalization":{"id":NORMALIZATION_ID,"description":NORMALIZATION,"power_reference":bare_power.max(1e-30)},
        "numerical_status":if !qualification {"unverified"} else if passed {"verified"} else {"failed"},
        "acceptance":acceptance,"robustness":robustness,
        "aperture":{"span_m":lens["size_m"],"maximum_transverse_span_m":span,"fraunhofer_2D2_over_lambda_m":2.*span.powi(2)/(C0/frequency),"effective_illumination_area_m2":effective},
        "power_grid":power_grid,
        "yz_power_grid":{"plane":"yz","x_m":0.,"y_m":preview_x,"z_m":preview_z,"power":yz_grid,"display_is_LOD":true,"binary_array":"overview_yz_tx_E"},
        "observation_planes":library,"sampled_waist":sampled_waist,
        "campaign":{"evaluations":ledger.len(),"maximum_evaluations":spec["optimization"]["max_evaluations"],"maximum_seconds":spec["optimization"]["max_seconds"],
            "elapsed_seconds":started.elapsed().as_secs_f64(),"ledger":ledger,"quadrature_refinement_is_same_frozen_configuration":true,
            "scope":"This job's ledger; caller must also debit earlier campaign jobs against the separately authorized aggregate"}});
    extension["cases"] = Value::Array(rows);
    extension["numerical_verification"] = verification.clone();
    arrays.real("axial_coordinate_m", axial)?;
    let thickness: Vec<f64> = serde_json::from_value(lens["thickness_m"].clone())
        .map_err(|e| ApiError::invalid(e.to_string()))?;
    arrays.real("physical_thickness_m", thickness)?;
    let phase: Vec<f64> = serde_json::from_value(lens["phase_rad"].clone())
        .map_err(|e| ApiError::invalid(e.to_string()))?;
    arrays.real("physical_phase_rad", phase)?;
    arrays.points("incident_surface_points_m", &nominal.surface)?;
    arrays.fields("incident_surface_E", &nominal.incident)?;
    arrays.complex(
        "physical_transmission",
        std::mem::take(&mut nominal.transmission),
    )?;
    // The shared cell helper also emits collimation's auxiliary cell arrays,
    // which are not in the original focus roster; only its surface is kept.
    let surface = cell_surface(
        &spec,
        lens,
        &nominal.weights,
        &rx_weights,
        &mut Arrays::default(),
        SURFACE_MODEL,
        &mut checked,
    )?;
    let mut result = json!({"schema":planar_contract::RESULT_SCHEMA,"run_id":identity.run_id,"created_at":identity.created_at,"candidate_id":candidate_id,
        "fidelity":"analytical","constraints":{"feasible":true,"violations":[]},"normalization":NORMALIZATION,
        "metric_fidelity":{"focus_metrics":"sampled scalar/vector RS1 analytical","absolute_gain_SNR":"unavailable"},
        "provenance":{"evaluator":"metaclaw-lens Rust distant_focus","scientific_validation":false,"calibrated":false,
            "elapsed_seconds":started.elapsed().as_secs_f64(),"geometry_binding":"Exact stored realized heights and excitation at every evaluated state"},
        "limitations":["Scalar thin-screen numerical verification does not validate the physical dielectric approximation or hardware.",
            "Local normal-incidence slab omits oblique internal diffraction, step coupling, reactive array fields and mutual coupling.",
            "No calibrated gain, accepted/radiated power, radar SNR, native PNGF or manufacturing reliability claim.",
            "A separate far-field collimation design is not yet evaluated by this finite-focus campaign."]});
    result["records"] = Value::Array(vec![record]);
    result["surfaces"] = Value::Array(vec![surface]);
    result["metrics"] = metrics;
    result["convergence"] = verification;
    result["distant_focus"] = extension;
    result["scene"] = spec.clone();
    result["source_scene"] = spec;
    result["candidate"] = candidate;
    Ok(Complete { result, arrays })
}
