//! Finite-focus saved-output admission; no synthesis or field propagation.
use crate::{
    distant_result::*,
    distant_validation::{complex, fields},
    planar_weights,
};
use num_complex::Complex64 as C;
use serde_json::{Value, json};
use std::collections::BTreeSet;

fn same(a: &Value, b: &Value) -> bool {
    metaclaw_contracts::hemisphere::same_json(a, b)
}
// Original NumPy abs(z)**2 and Rust re*re+im*im differ by a few ULP.
// This check covers only values recomputed from retained fields, never input
// geometry/coordinates or the scientific acceptance thresholds.
fn derived(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(_), Value::Number(_)) => a.as_f64().zip(b.as_f64()).is_some_and(|(x, y)| {
            x.is_finite()
                && y.is_finite()
                && (x - y).abs() <= 16. * f64::EPSILON * x.abs().max(y.abs()).max(f64::MIN_POSITIVE)
        }),
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(x, y)| derived(x, y))
        }
        _ => same(a, b),
    }
}
fn list(v: &Value) -> Result<&Vec<Value>> {
    v.as_array()
        .ok_or_else(|| metaclaw_contracts::ApiError::invalid("Required list absent"))
}
pub fn roster(scene: &Value) -> Vec<String> {
    if scene["distant_focus"]["operation"] != "qualification" {
        return vec!["realized_lens".into()];
    }
    let mut names = vec![
        "bare_same_drive",
        "bare_target_matched",
        "uniform_material",
        "ideal_phase",
        "realized_lens",
        "uniform_excitation",
        "phase_perturbation",
        "matched_lens",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect::<Vec<_>>();
    names.extend((0..4).map(|i| format!("electronic_target_{i}")));
    names.extend(
        [
            "frequency_62500000000",
            "frequency_63500000000",
            "phase_quantization_6bit",
            "configured_cosine",
            "reciprocal_receive",
            "bistatic_receive",
            "lens_displacement_z_minus_5mm",
            "lens_displacement_z_plus_5mm",
            "lens_displacement_x_minus_2mm",
            "lens_displacement_x_plus_2mm",
        ]
        .map(str::to_owned),
    );
    names.extend(
        (0..scene["distant_focus"]["robustness_cases"]
            .as_u64()
            .unwrap_or(0))
            .map(|i| format!("perturbation_{i}")),
    );
    names
}
pub fn validate_result(r: &Value) -> Result<()> {
    let spec = &r["scene"];
    let settings = &spec["distant_focus"];
    crate::distant_focus_cases::estimate(spec)?;
    require(
        same(&r["source_scene"], spec),
        "Finite-focus source scene differs",
    )?;
    let ext = &r["distant_focus"];
    let names = roster(spec);
    let rows = list(&ext["cases"])?;
    let ledger = list(&ext["campaign"]["ledger"])?;
    require(
        rows.len() == names.len()
            && ledger.len() == names.len()
            && ext["campaign"]["evaluations"] == names.len(),
        "Finite-focus complete case ledger differs",
    )?;
    require(
        ext["run_id"] == r["run_id"] && ext["candidate_id"] == r["candidate_id"],
        "Finite-focus extension owner differs",
    )?;
    require(
        ext["requested_target_m"] == settings["requested_target_m"]
            && ext["phase_design_target_m"] == settings["phase_design_target_m"],
        "Finite-focus target differs",
    )?;
    require(
        r["normalization"] == ext["normalization"]["description"]
            && ext["normalization"]["id"] == "unit-l2-aperture-drive-v1",
        "Finite-focus normalization differs",
    )?;
    require(
        r["convergence"] == ext["numerical_verification"],
        "Finite-focus convergence evidence differs",
    )?;
    let qualified = settings["operation"] == "qualification";
    require(
        ext["numerical_verification"]["convergence_performed"] == qualified,
        "Finite-focus convergence scope differs",
    )?;
    if !qualified {
        require(
            ext["numerical_status"] == "unverified"
                && ext["numerical_verification"]["passed"] == false
                && ext["acceptance"]["passed"] == false,
            "Observation cannot claim qualification",
        )?;
    }
    let range = vector::<2>(&spec["observation"]["range_m"])?;
    let axial =
        crate::distant_focus_verify::axis(range[0], range[1], number(&settings["axial_step_m"])?)?;
    for (index, (row, id)) in rows.iter().zip(&names).enumerate() {
        let physical = if id.starts_with("bare_")
            || id == "ideal_phase"
            || id == "uniform_material"
            || id.starts_with("lens_displacement_")
        {
            format!("{}-{id}", r["candidate_id"].as_str().unwrap())
        } else {
            r["candidate_id"].as_str().unwrap().into()
        };
        require(
            row["id"] == *id
                && row["run_id"] == r["run_id"]
                && row["candidate_id"] == physical
                && row["source_state_id"] == format!("{}:{id}", r["run_id"].as_str().unwrap()),
            "Finite-focus case owner differs",
        )?;
        let log = &ledger[index];
        require(
            log["evaluation"] == index + 1
                && log["case_id"] == *id
                && log["candidate_id"] == row["candidate_id"]
                && log["source_state_id"] == row["source_state_id"]
                && log["geometry_resynthesized"] == false
                && log["status"] == "evaluated"
                && number(&log["elapsed_seconds"])? >= 0.,
            "Finite-focus fresh evaluation ledger differs",
        )?;
        require(
            row["normalization_id"] == "unit-l2-aperture-drive-v1"
                && row["beam_id"] == spec["beams"][0]["id"],
            "Case normalization/beam differs",
        )?;
        require(
            same(&row["axial"]["coordinate_m"], &json!(axial)),
            "Axial coordinates differ",
        )?;
        for cut in ["axial", "transverse_x", "transverse_y"] {
            let coords: Vec<f64> = serde_json::from_value(row[cut]["coordinate_m"].clone())
                .map_err(|e| metaclaw_contracts::ApiError::invalid(e.to_string()))?;
            let powers: Vec<f64> = serde_json::from_value(row[cut]["power"].clone())
                .map_err(|e| metaclaw_contracts::ApiError::invalid(e.to_string()))?;
            require(
                coords.len() >= 2
                    && coords.len() == powers.len()
                    && coords.windows(2).all(|p| p[0] < p[1])
                    && powers.iter().all(|p| p.is_finite() && *p >= 0.),
                "Case cut coordinates/powers invalid",
            )?;
        }
        let ports = planar_weights::aperture_elements(&row["aperture"])?.len();
        complex(&row["weights"], ports)?;
        require(number(&row["frequency_Hz"])? > 0., "Case frequency invalid")?;
    }
    require(
        list(&r["records"])?.len() == 1 && list(&r["surfaces"])?.len() == 1,
        "Nominal field/surface required",
    )?;
    let rec = &r["records"][0];
    let x = linspace(-0.15, 0.15, 41);
    let z = linspace(range[0], range[1], 81);
    let points = z
        .iter()
        .flat_map(|z| x.iter().map(move |x| [*x, 0., *z]))
        .collect::<Vec<_>>();
    require(
        same(&rec["points_m"], &json!(points))
            && rec["observation"]["points_m"] == rec["points_m"]
            && rec["grid_shape"] == json!([41, 81])
            && rec["observation"]["shape"] == rec["grid_shape"],
        "Nominal preview coordinates differ",
    )?;
    require(
        rec["candidate_id"] == r["candidate_id"]
            && rec["beam_id"] == spec["beams"][0]["id"]
            && number(&rec["frequency_Hz"])? == number(&spec["reference_frequency_Hz"])?
            && rec["metrics"] == r["metrics"],
        "Nominal field owner/metrics differ",
    )?;
    for tag in ["tx_bare", "tx_lens", "rx_bare", "rx_lens"] {
        let values = fields(&rec["fields"][tag], points.len())?;
        require(
            derived(
                &rec["intensity"][tag],
                &json!(
                    values
                        .iter()
                        .map(crate::distant_measurement::power)
                        .collect::<Vec<_>>()
                ),
            ),
            "Recorded intensity differs from complex fields",
        )?;
    }
    for (label, a, b) in [
        ("bare", "tx_bare", "rx_bare"),
        ("lens", "tx_lens", "rx_lens"),
    ] {
        require(
            derived(
                &rec["relative_radar"][label],
                &json!(radar(
                    &fields(&rec["fields"][a], points.len())?,
                    &fields(&rec["fields"][b], points.len())?
                )),
            ),
            "Recorded radar product differs",
        )?;
    }
    for tag in ["tx", "rx", "bare_tx", "bare_rx"] {
        fields(&rec["target_fields"][tag], 1)?;
    }
    let lens = &r["candidate"]["lenses"][0];
    let grid = crate::distant_model::surface(lens)?;
    let (locations, cells, _) = grid.grid(grid.cells[0])?;
    let surface = &r["surfaces"][0];
    require(
        same(&surface["points_m"], &json!(locations))
            && surface["cell_indices"] == json!(cells)
            && surface["lens_id"] == lens["id"]
            && surface["beam_id"] == rec["beam_id"]
            && number(&surface["frequency_Hz"])? == number(&rec["frequency_Hz"])?,
        "Physical surface owner/coordinates differ",
    )?;
    for side in ["tx", "rx"] {
        fields(&surface[format!("incident_{side}")], locations.len())?;
        complex(
            &rec["weights"][side],
            planar_weights::aperture_elements(&spec[side])?.len(),
        )?;
    }
    complex(&surface["transmission"], locations.len())?;
    Ok(())
}

struct Reader<'a> {
    arrays: &'a Arrays,
    used: BTreeSet<String>,
}
impl<'a> Reader<'a> {
    fn array(&mut self, name: &str, shape: Vec<usize>) -> Result<&'a Array> {
        let a = self
            .arrays
            .arrays
            .iter()
            .find(|v| v.name == name)
            .ok_or_else(|| {
                metaclaw_contracts::ApiError::invalid(format!("Missing finite-focus array {name}"))
            })?;
        require(a.shape == shape, "Finite-focus array shape differs")?;
        self.used.insert(name.into());
        Ok(a)
    }
    fn real(&mut self, name: &str, shape: Vec<usize>) -> Result<&'a [f64]> {
        match &self.array(name, shape)?.values {
            Values::Real(v) => Ok(v),
            _ => Err(metaclaw_contracts::ApiError::invalid("Real dtype required")),
        }
    }
    fn complex(&mut self, name: &str, shape: Vec<usize>) -> Result<&'a [C]> {
        match &self.array(name, shape)?.values {
            Values::Complex(v) => Ok(v),
            _ => Err(metaclaw_contracts::ApiError::invalid(
                "Complex dtype required",
            )),
        }
    }
}
pub fn validate_arrays(r: &Value, arrays: &Arrays) -> Result<()> {
    validate_result(r)?;
    let spec = &r["scene"];
    let ext = &r["distant_focus"];
    let settings = &spec["distant_focus"];
    let qual = settings["operation"] == "qualification";
    let rows = list(&ext["cases"])?;
    let nominal = rows.iter().find(|r| r["id"] == "realized_lens").unwrap();
    let n = list(&nominal["axial"]["coordinate_m"])?.len();
    let mut a = Reader {
        arrays,
        used: BTreeSet::new(),
    };
    if qual {
        a.complex(
            "nominal_port_transfer",
            vec![planar_weights::aperture_elements(&spec["tx"])?.len()],
        )?;
    }
    for row in rows {
        let id = row["id"].as_str().unwrap();
        for cut in ["axial", "transverse_x", "transverse_y"] {
            let m = list(&row[cut]["coordinate_m"])?.len();
            let fields = a.complex(&format!("{id}_{cut}_E"), vec![m, 3])?;
            let powers = fields
                .as_chunks::<3>()
                .0
                .iter()
                .map(|v| v.iter().map(C::norm_sqr).sum::<f64>())
                .collect::<Vec<_>>();
            require(
                derived(&json!(powers), &row[cut]["power"]),
                "Detailed field and cut powers differ",
            )?;
        }
        let target = a.complex(&format!("{id}_target_E"), vec![3])?;
        require(
            derived(
                &json!(target.iter().map(C::norm_sqr).sum::<f64>()),
                &row["metrics"]["target_power"],
            ),
            "Target field power differs",
        )?;
        if ["realized_lens", "ideal_phase"].contains(&id) {
            let nx = list(&row["transverse_x"]["coordinate_m"])?.len();
            let ny = list(&row["transverse_y"]["coordinate_m"])?.len();
            for (tag, m, cut) in [("x_m", nx, "transverse_x"), ("y_m", ny, "transverse_y")] {
                require(
                    same(
                        &json!(a.real(&format!("{id}_{tag}"), vec![m])?),
                        &row[cut]["coordinate_m"],
                    ),
                    "Dense plane coordinates differ",
                )?;
            }
            a.complex(&format!("{id}_plane_E"), vec![ny, nx, 3])?;
        }
    }
    for (name, m) in [
        ("fft_direct_verification_points_m", 3),
        ("range_invariance_fresh_points_m", 5),
    ] {
        a.real(name, vec![m, 3])?;
    }
    for name in [
        "fft_direct_verification_fft_correction_E",
        "fft_direct_verification_direct_correction_E",
    ] {
        a.complex(name, vec![3, 3])?;
    }
    for name in [
        "range_invariance_fresh_original_E",
        "range_invariance_fresh_extended_E",
    ] {
        a.complex(name, vec![5, 3])?;
    }
    if qual {
        let range = &ext["numerical_verification"]["range_extension"];
        let m = range["original_sample_count"].as_u64().unwrap_or(0)
            + range["appended_sample_count"].as_u64().unwrap_or(0);
        a.real("range_extension_coordinate_m", vec![m as usize])?;
        a.complex("range_extension_E", vec![m as usize, 3])?;
        for name in ["refined_axial_E", "ideal_refined_axial_E"] {
            a.complex(name, vec![n, 3])?;
        }
        a.real("surface_convergence_points_m", vec![5, 3])?;
        for name in [
            "physical_coarse_probe_E",
            "physical_refined_probe_E",
            "ideal_coarse_probe_E",
            "ideal_refined_probe_E",
        ] {
            a.complex(name, vec![5, 3])?;
        }
        let range = vector::<2>(&spec["observation"]["range_m"])?;
        let fine = crate::distant_focus_verify::axis(
            range[0],
            range[1],
            number(&settings["axial_step_m"])? / 2.,
        )?;
        require(
            same(
                &json!(a.real("observation_refined_axial_coordinate_m", vec![fine.len()])?),
                &json!(fine),
            ),
            "Refined observation coordinates differ",
        )?;
        a.complex("observation_refined_axial_E", vec![fine.len(), 3])?;
    }
    a.real("overview_yz_points_m", vec![3321, 3])?;
    a.complex("overview_yz_tx_E", vec![3321, 3])?;
    let nx = list(&nominal["transverse_x"]["coordinate_m"])?.len();
    let ny = list(&nominal["transverse_y"]["coordinate_m"])?.len();
    a.complex("observation_plane_E", vec![ny, nx, 3])?;
    a.real("observation_plane_x_m", vec![nx])?;
    a.real("observation_plane_y_m", vec![ny])?;
    require(
        a.real("observation_plane_z_m", vec![])? == [number(&settings["observation_plane_z_m"])?],
        "Observation plane differs",
    )?;
    for row in list(&ext["observation_planes"])? {
        let name = row["binary_array"]
            .as_str()
            .ok_or_else(|| metaclaw_contracts::ApiError::invalid("Plane array name absent"))?;
        a.complex(name, vec![ny, nx, 3])?;
    }
    require(
        same(
            &json!(a.real("axial_coordinate_m", vec![n])?),
            &nominal["axial"]["coordinate_m"],
        ),
        "Detailed axial coordinates differ",
    )?;
    let lens = &r["candidate"]["lenses"][0];
    let cells = list(&lens["thickness_m"])?.len();
    for (key, name) in [
        ("thickness_m", "physical_thickness_m"),
        ("phase_rad", "physical_phase_rad"),
    ] {
        require(
            same(&json!(a.real(name, vec![cells])?), &lens[key]),
            "Detailed physical cells differ",
        )?;
    }
    let count = crate::distant_focus_cases::estimate(spec)?["surface_samples"]
        .as_u64()
        .unwrap() as usize;
    let grid = crate::distant_model::surface(lens)?;
    let (points, _, _) = grid.grid(count)?;
    let actual = a.real("incident_surface_points_m", vec![count * count, 3])?;
    require(
        actual.iter().copied().eq(points.iter().flatten().copied()),
        "Incident quadrature differs",
    )?;
    a.complex("incident_surface_E", vec![count * count, 3])?;
    a.complex("physical_transmission", vec![count * count])?;
    require(
        a.used.len() == arrays.arrays.len(),
        "Unexpected/duplicate finite-focus numerical arrays",
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_derived_rounding_is_tolerated() {
        assert!(derived(&json!(1.), &json!(1. + 2. * f64::EPSILON)));
        assert!(!derived(&json!(1.), &json!(1. + 1e-10)));
        assert!(!same(&json!([1.]), &json!([1. + f64::EPSILON])));
    }
}
