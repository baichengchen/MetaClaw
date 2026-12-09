//! Read-only ownership, shape and cross-output admission for distant protocols.
//! Never synthesizes geometry, propagates a field or upgrades physical fidelity.
use crate::{distant_model, distant_result::*, planar_candidate, planar_contract, planar_weights};
use num_complex::Complex64 as C;
use serde_json::{Value, json};
pub fn validate_result(result: &Value, run_id: Option<&str>, scene: Option<&Value>) -> Result<()> {
    planar_contract::validate_finite_tree(result)?;
    let spec = &result["scene"];
    planar_contract::validate_scene(spec)?;
    require(
        result["schema"] == planar_contract::RESULT_SCHEMA && result["fidelity"] == "analytical",
        "Distant result schema/fidelity differs",
    )?;
    require(
        result["run_id"].as_str().is_some_and(|v| !v.is_empty())
            && run_id.is_none_or(|v| result["run_id"] == v),
        "Distant result run differs",
    )?;
    require(
        scene.is_none_or(|s| metaclaw_contracts::hemisphere::same_json(s, spec)),
        "Distant recorded scene differs from accepted request",
    )?;
    planar_candidate::validate_candidate(spec, &result["candidate"])?;
    require(
        result["candidate_id"] == result["candidate"]["id"],
        "Distant candidate binding differs",
    )?;
    if spec["distant_focus"]["operation"] != "collimation" {
        require(
            result["provenance"]["scientific_validation"] == false
                && result["provenance"]["calibrated"] == false,
            "Analytical evidence cannot claim physical qualification",
        )?;
        return crate::distant_focus_validation::validate_result(result);
    }
    require(
        spec["distant_focus"]["operation"] == "collimation"
            && result["distant_focus"]["experiment_kind"] == "collimation",
        "This migrated result owner currently admits collimation only",
    )?;
    require(
        result["provenance"]["scientific_validation"] == false
            && result["provenance"]["calibrated"] == false,
        "Distant analytical evidence cannot claim physical qualification",
    )?;
    let ext = &result["distant_focus"];
    require(
        ext["run_id"] == result["run_id"]
            && ext["candidate_id"] == result["candidate_id"]
            && ext["campaign"]["evaluations"] == 2,
        "Distant campaign owner/count differs",
    )?;
    require(
        ext["campaign"]["ledger"]
            .as_array()
            .is_some_and(|v| v.len() == 2)
            && ext["cases"].as_array().is_some_and(|v| v.len() == 2),
        "Both fresh collimation cases are required",
    )?;
    require(
        result["records"].as_array().is_some_and(|v| v.len() == 1)
            && result["surfaces"].as_array().is_some_and(|v| v.len() == 1),
        "One nominal record and physical surface required",
    )?;
    let record = &result["records"][0];
    let f = number(&spec["reference_frequency_Hz"])?;
    require(
        number(&record["frequency_Hz"])? == f
            && record["beam_id"] == spec["beams"][0]["id"]
            && record["candidate_id"] == result["candidate_id"],
        "Nominal field frequency/owner differs",
    )?;
    let range = number(&spec["distant_focus"]["observation_plane_z_m"])?;
    let direction = distant_model::collimation_direction(spec)?;
    let angle = direction[0].atan2(direction[2]);
    let lateral = linspace(angle - 0.025, angle + 0.025, 301)
        .iter()
        .map(|a| range * a.tan())
        .collect::<Vec<_>>();
    let y = linspace(-0.025, 0.025, 301)
        .iter()
        .map(|a| range * a.tan())
        .collect::<Vec<_>>();
    let limits = vector::<2>(&spec["observation"]["range_m"])?;
    let mut z = linspace(limits[0], limits[1], 61);
    z.push(range);
    z.sort_by(f64::total_cmp);
    z.dedup();
    let same = metaclaw_contracts::hemisphere::same_json;
    for (index, id) in ["collimated_nominal", "collimated_steered"]
        .into_iter()
        .enumerate()
    {
        let row = &ext["cases"][index];
        let ledger = &ext["campaign"]["ledger"][index];
        require(
            row["id"] == id
                && row["run_id"] == result["run_id"]
                && row["candidate_id"] == result["candidate_id"]
                && row["source_state_id"] == format!("{}:{id}", result["run_id"].as_str().unwrap()),
            "Collimation case identity differs",
        )?;
        require(
            ledger["case_id"] == id
                && ledger["evaluation"] == index + 1
                && ledger["candidate_id"] == result["candidate_id"]
                && number(&ledger["elapsed_seconds"])? >= 0.,
            "Fresh case ledger differs",
        )?;
        require(
            same(&row["transverse_x"]["coordinate_m"], &json!(lateral))
                && same(&row["transverse_y"]["coordinate_m"], &json!(y))
                && same(&row["axial"]["coordinate_m"], &json!(z)),
            "Collimation cut coordinates differ",
        )?;
        for (key, n) in [
            ("transverse_x", 301),
            ("transverse_y", 301),
            ("axial", z.len()),
        ] {
            let powers: Vec<f64> = serde_json::from_value(row[key]["power"].clone())
                .map_err(|e| metaclaw_contracts::ApiError::invalid(e.to_string()))?;
            require(
                powers.len() == n && powers.iter().all(|v| v.is_finite() && *v >= 0.),
                "Field-cut power roster differs",
            )?;
        }
    }
    let nominal = &ext["cases"][0];
    let measured_x = number(&nominal["measurement"]["y_cut_x_m"])?;
    let points = lateral
        .iter()
        .map(|x| [*x, 0., range])
        .chain(y.iter().map(|y| [measured_x, *y, range]))
        .chain(z.iter().map(|z| [*z * angle.tan(), 0., *z]))
        .collect::<Vec<_>>();
    require(
        same(&record["points_m"], &json!(points))
            && record["observation"]["points_m"] == record["points_m"]
            && record["grid_shape"] == json!([points.len(), 1])
            && record["observation"]["shape"] == record["grid_shape"],
        "Nominal collimation observations differ",
    )?;
    for key in ["tx_bare", "tx_lens", "rx_bare", "rx_lens"] {
        fields(&record["fields"][key], points.len())?;
    }
    for key in ["tx", "rx", "bare_tx", "bare_rx"] {
        fields(&record["target_fields"][key], 1)?;
    }
    let tx = fields(&record["fields"]["tx_lens"], points.len())?;
    let rx = fields(&record["fields"]["rx_lens"], points.len())?;
    require(
        record["relative_radar"]["lens"] == json!(radar(&tx, &rx)),
        "Recorded two-way field product differs",
    )?;
    let source_count = planar_weights::aperture_elements(&spec["tx"])?.len();
    for side in ["tx", "rx"] {
        complex(&record["weights"][side], source_count)?;
    }
    let surface = &result["surfaces"][0];
    let lens = &result["candidate"]["lenses"][0];
    let grid = distant_model::surface(lens)?;
    let (locations, cells, _) = grid.grid(grid.cells[0])?;
    require(
        same(&surface["points_m"], &json!(locations))
            && surface["cell_indices"] == json!(cells)
            && surface["lens_id"] == lens["id"]
            && surface["beam_id"] == record["beam_id"]
            && number(&surface["frequency_Hz"])? == f,
        "Physical cell surface binding differs",
    )?;
    fields(&surface["incident_tx"], locations.len())?;
    fields(&surface["incident_rx"], locations.len())?;
    complex(&surface["transmission"], locations.len())?;
    Ok(())
}
pub(crate) fn complex(v: &Value, n: usize) -> Result<Vec<C>> {
    let re: Vec<f64> = serde_json::from_value(v["real"].clone())
        .map_err(|e| metaclaw_contracts::ApiError::invalid(e.to_string()))?;
    let im: Vec<f64> = serde_json::from_value(v["imag"].clone())
        .map_err(|e| metaclaw_contracts::ApiError::invalid(e.to_string()))?;
    require(
        re.len() == n && im.len() == n,
        "Complex source array length differs",
    )?;
    Ok(re.into_iter().zip(im).map(|(r, i)| C::new(r, i)).collect())
}
pub(crate) fn fields(v: &Value, n: usize) -> Result<Vec<[C; 3]>> {
    let re: Vec<[f64; 3]> = serde_json::from_value(v["real"].clone())
        .map_err(|e| metaclaw_contracts::ApiError::invalid(e.to_string()))?;
    let im: Vec<[f64; 3]> = serde_json::from_value(v["imag"].clone())
        .map_err(|e| metaclaw_contracts::ApiError::invalid(e.to_string()))?;
    require(
        re.len() == n && im.len() == n,
        "Complex field shape differs",
    )?;
    Ok(re
        .into_iter()
        .zip(im)
        .map(|(r, i)| std::array::from_fn(|k| C::new(r[k], i[k])))
        .collect())
}
pub fn validate_arrays(result: &Value, arrays: &Arrays) -> Result<()> {
    validate_result(result, None, None)?;
    if result["scene"]["distant_focus"]["operation"] != "collimation" {
        return crate::distant_focus_validation::validate_arrays(result, arrays);
    }
    require(
        arrays.arrays.len() == 32,
        "Complete collimation array roster required",
    )?;
    let real = |name: &str, shape: Vec<usize>| -> Result<&[f64]> {
        let a = arrays
            .arrays
            .iter()
            .find(|v| v.name == name)
            .ok_or_else(|| {
                metaclaw_contracts::ApiError::invalid(format!("Required array {name} absent"))
            })?;
        require(a.shape == shape, "Required real array shape differs")?;
        match &a.values {
            Values::Real(v) => Ok(v),
            _ => Err(metaclaw_contracts::ApiError::invalid(
                "Real array dtype differs",
            )),
        }
    };
    let field = |name: &str, shape: Vec<usize>| -> Result<&[C]> {
        let a = arrays
            .arrays
            .iter()
            .find(|v| v.name == name)
            .ok_or_else(|| {
                metaclaw_contracts::ApiError::invalid(format!("Required array {name} absent"))
            })?;
        require(a.shape == shape, "Required complex array shape differs")?;
        match &a.values {
            Values::Complex(v) => Ok(v),
            _ => Err(metaclaw_contracts::ApiError::invalid(
                "Complex array dtype differs",
            )),
        }
    };
    let cases = &result["distant_focus"]["cases"];
    let n = cases[0]["axial"]["coordinate_m"].as_array().unwrap().len();
    let total = 602 + n;
    let lens = &result["candidate"]["lenses"][0];
    let cells = lens["thickness_m"].as_array().unwrap().len();
    let ports = planar_weights::aperture_elements(&result["scene"]["tx"])?.len();
    for name in [
        "angular_coordinate_rad",
        "transverse_coordinate_m",
        "transverse_y_coordinate_m",
    ] {
        real(name, vec![301])?;
    }
    real("range_coordinate_m", vec![n])?;
    field("steering_port_transfer", vec![ports])?;
    for name in ["physical_thickness_m", "physical_phase_rad"] {
        let key = if name == "physical_thickness_m" {
            "thickness_m"
        } else {
            "phase_rad"
        };
        require(
            json!(real(name, vec![cells])?) == lens[key],
            "Detailed physical lens differs",
        )?;
    }
    for case in ["collimated_nominal", "collimated_steered"] {
        for (tag, m) in [("x_E", 301), ("y_E", 301), ("range_E", n), ("target_E", 1)] {
            field(&format!("{case}_{tag}"), vec![m, 3])?;
        }
        real(&format!("{case}_y_points_m"), vec![301, 3])?;
        real(&format!("{case}_range_points_m"), vec![n, 3])?;
    }
    real("spreading_ranges_m", vec![2])?;
    field("spreading_E", vec![2, 3])?;
    real("convergence_points_m", vec![3, 3])?;
    for name in ["coarse_probe_E", "refined_probe_E"] {
        field(name, vec![3, 3])?;
    }
    for (name, m) in [
        ("nominal_rx_E", total),
        ("nominal_bare_rx_E", total),
        ("nominal_target_rx_E", 1),
        ("nominal_target_bare_rx_E", 1),
    ] {
        field(name, vec![m, 3])?;
    }
    real("incident_cell_points_m", vec![cells, 3])?;
    field("incident_cell_tx_E", vec![cells, 3])?;
    field("incident_cell_rx_E", vec![cells, 3])?;
    field("physical_cell_transmission", vec![cells])?;
    let recorded = fields(&result["records"][0]["fields"]["tx_lens"], total)?;
    let detailed = field("collimated_nominal_x_E", vec![301, 3])?
        .iter()
        .chain(field("collimated_nominal_y_E", vec![301, 3])?)
        .chain(field("collimated_nominal_range_E", vec![n, 3])?);
    require(
        recorded.iter().flatten().eq(detailed),
        "Detailed nominal fields differ from recorded result",
    )?;
    Ok(())
}
