//! Original finite-focus numerical checks, kept separate from physical claims.
use crate::{
    distant_measurement::{Measured, measured_case, power},
    distant_model::{self, Screen},
    distant_result::*,
    distant_screen::{self as rs, Precision},
};
use num_complex::Complex64 as C;
use serde_json::{Value, json};
pub struct Verification<'a> {
    pub scene: &'a Value,
    pub nominal: &'a Screen,
    pub nominal_measurement: &'a Measured,
    pub nominal_row: &'a Value,
    pub ideal: Option<(&'a Screen, &'a Value)>,
    pub base_weights: &'a [C],
    pub axial: &'a [f64],
    pub refined_count: usize,
    pub max_bytes: usize,
}
/// NumPy arange uses its representable first increment, not the ideal step.
pub fn axis(low: f64, high: f64, step: f64) -> Result<Vec<f64>> {
    require(
        low.is_finite() && high.is_finite() && step.is_finite() && step > 0. && high > low,
        "Invalid axial range",
    )?;
    let n = ((high + step * 0.25 - low) / step).ceil() as usize;
    require(
        (2..=100000).contains(&n),
        "Axial sample count exceeds100000",
    )?;
    let increment = (low + step) - low;
    Ok((0..n).map(|i| low + i as f64 * increment).collect())
}
fn relative_width(a: &Value, b: &Value) -> Value {
    let a = a.as_array().cloned().unwrap_or_else(|| vec![a.clone()]);
    let b = b.as_array().cloned().unwrap_or_else(|| vec![b.clone()]);
    if a.len() != b.len()
        || a.iter()
            .zip(&b)
            .any(|(a, b)| a.as_f64().is_none() || b.as_f64().is_none_or(|v| v == 0.))
    {
        return Value::Null;
    }
    json!(
        a.iter()
            .zip(b)
            .map(|(a, b)| (a.as_f64().unwrap() / b.as_f64().unwrap() - 1.).abs())
            .fold(0., f64::max)
    )
}
fn compare_metrics(checks: &mut Value, prefix: &str, a: &Value, b: &Value) -> Result<()> {
    checks[format!("{prefix}_axial_peak_shift_m")] =
        json!((number(&a["axial_peak_m"])? - number(&b["axial_peak_m"])?).abs());
    for name in ["axial_fwhm_m", "transverse_fwhm_m"] {
        checks[format!("{prefix}_{name}_relative_change")] = relative_width(&a[name], &b[name]);
    }
    Ok(())
}
pub fn run(
    c: Verification<'_>,
    arrays: &mut Arrays,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<Value> {
    let spec = c.scene;
    let settings = &spec["distant_focus"];
    let qualification = settings["operation"] == "qualification";
    let lens = &c.nominal.lens;
    let target = vector::<3>(&settings["requested_target_m"])?;
    let frequency = c.nominal.frequency;
    let count = c.nominal.count;
    let extent = number(&settings["xy_extent_m"])?;
    let probes = [
        [0., 0., 2.5],
        [0.01, 0., 3.],
        [0.03, 0.02, 3.25],
        [0., 0., 4.],
        [0.07, -0.04, 6.],
    ];
    let mut v = json!({"criteria":{"complex_L2":0.02,"fwhm_relative_change":0.02,"peak_shift_m":0.02,"padding_power_dB":0.1},"scope":"Same frozen physical geometry and weights; scalar numerical verification only","checks":{}});
    let grid = distant_model::surface(lens)?;
    let fft = rs::plane(
        &c.nominal.correction,
        grid,
        count,
        target[2],
        frequency,
        [target[0], target[1]],
        1.,
        Precision::Complex128,
        c.max_bytes,
        check,
    )?;
    let indices = [
        [count / 2, count / 2],
        [count / 2 + 5, count / 2 - 4],
        [
            ((count / 2) as isize - 11).rem_euclid(count as isize) as usize,
            count / 2 + 7,
        ],
    ];
    let selected = indices.map(|[iy, ix]| [fft.x[ix], fft.y[iy], target[2]]);
    let direct = rs::direct(
        &selected,
        &c.nominal.surface,
        &c.nominal.correction,
        c.nominal.area,
        frequency,
        check,
    )?;
    let sampled = indices.map(|[iy, ix]| fft.fields[iy * count + ix]);
    arrays.points("fft_direct_verification_points_m", &selected)?;
    arrays.fields("fft_direct_verification_fft_correction_E", &sampled)?;
    arrays.fields("fft_direct_verification_direct_correction_E", &direct)?;
    v["checks"]["fft_vs_independent_direct_complex_L2"] = json!(relative_error(&sampled, &direct));
    let bigger = rs::plane(
        &c.nominal.correction,
        grid,
        count,
        target[2],
        frequency,
        [target[0], target[1]],
        1.5,
        Precision::Complex128,
        c.max_bytes,
        check,
    )?;
    v["checks"]["enlarged_padding_complex_L2"] = json!(relative_error(&bigger.fields, &fft.fields));
    let middle = (count / 2) * count + count / 2;
    v["checks"]["enlarged_padding_target_power_change_dB"] = json!(
        10. * (power(&bigger.fields[middle]).max(1e-30) / power(&fft.fields[middle]).max(1e-30))
            .log10()
    );
    drop(bigger);
    let single = rs::plane(
        &c.nominal.correction,
        grid,
        count,
        target[2],
        frequency,
        [target[0], target[1]],
        1.,
        Precision::Complex64,
        c.max_bytes,
        check,
    )?;
    v["checks"]["complex64_vs_complex128_L2"] = json!(relative_error(&single.fields, &fft.fields));
    drop(single);
    drop(fft);
    let original = c.nominal.field(&probes, check)?;
    let mut extended = probes.to_vec();
    extended.push([0., 0., 20.]);
    let extended = c.nominal.field(&extended, check)?;
    v["checks"]["range20_existing_probe_complex_L2"] =
        json!(relative_error(&original, &extended[..probes.len()]));
    arrays.points("range_invariance_fresh_points_m", &probes)?;
    arrays.fields("range_invariance_fresh_original_E", &original)?;
    arrays.fields(
        "range_invariance_fresh_extended_E",
        &extended[..probes.len()],
    )?;
    if qualification {
        let step = number(&settings["axial_step_m"])?;
        let end =
            ((20f64.max(*c.axial.last().unwrap()) - c.axial[0]) / step + 1e-8).floor() as usize;
        let appended: Vec<_> = (c.axial.len()..=end)
            .map(|i| c.axial[0] + i as f64 * step)
            .collect();
        let points: Vec<_> = appended
            .iter()
            .map(|z| [target[0], target[1], *z])
            .collect();
        let fields = if points.is_empty() {
            vec![]
        } else {
            c.nominal.field(&points, check)?
        };
        let mut all_axis = c.axial.to_vec();
        all_axis.extend(&appended);
        let mut all_fields = c.nominal_measurement.fields["axial_E"].clone();
        all_fields.extend(fields);
        arrays.real("range_extension_coordinate_m", all_axis.clone())?;
        arrays.fields("range_extension_E", &all_fields)?;
        v["range_extension"] = json!({"original_sample_count":c.axial.len(),"appended_sample_count":appended.len(),"maximum_m":all_axis.last(),"same_step_m":step,"prefix_source":"Exact retained nominal axial complex array; no prefix reevaluation or regridding","prefix_reuse_is_solver_test":false,"fresh_solver_test":"range20_existing_probe_complex_L2","physical_geometry_unchanged":true,"physical_surface_samples":count});
        let refined = Screen::new(
            &spec["tx"],
            c.base_weights,
            lens,
            frequency,
            c.refined_count,
            None,
            false,
            c.max_bytes,
            check,
        )?;
        let data = measured_case(
            &refined,
            target,
            c.axial,
            extent,
            number(&settings["xy_step_m"])?,
            false,
            check,
        )?;
        arrays.fields("refined_axial_E", &data.fields["axial_E"])?;
        let probes_fine = refined.field(&probes, check)?;
        arrays.points("surface_convergence_points_m", &probes)?;
        arrays.fields("physical_coarse_probe_E", &original)?;
        arrays.fields("physical_refined_probe_E", &probes_fine)?;
        v["checks"]["frozen_physical_surface_complex_L2"] =
            json!(relative_error(&original, &probes_fine));
        compare_metrics(
            &mut v["checks"],
            "frozen_physical",
            &c.nominal_row["metrics"],
            &data.data["metrics"],
        )?;
        drop(refined);
        let mut ideal_metrics = Value::Null;
        if let Some((ideal, row)) = c.ideal {
            let refined = Screen::new(
                &spec["tx"],
                c.base_weights,
                lens,
                frequency,
                number(&settings["reference_surface_samples"])? as usize,
                Some(vector(&settings["phase_design_target_m"])?),
                false,
                c.max_bytes,
                check,
            )?;
            let a = ideal.field(&probes, check)?;
            let b = refined.field(&probes, check)?;
            arrays.fields("ideal_coarse_probe_E", &a)?;
            arrays.fields("ideal_refined_probe_E", &b)?;
            v["checks"]["frozen_ideal_surface_complex_L2"] = json!(relative_error(&a, &b));
            let data = measured_case(
                &refined,
                target,
                c.axial,
                extent,
                number(&settings["xy_step_m"])?,
                false,
                check,
            )?;
            arrays.fields("ideal_refined_axial_E", &data.fields["axial_E"])?;
            compare_metrics(
                &mut v["checks"],
                "frozen_ideal",
                &row["metrics"],
                &data.data["metrics"],
            )?;
            ideal_metrics = data.data["metrics"].clone();
        }
        let limits = vector::<2>(&spec["observation"]["range_m"])?;
        let fine_axis = axis(limits[0], limits[1], step / 2.)?;
        let fine = measured_case(
            c.nominal,
            target,
            &fine_axis,
            extent,
            number(&settings["xy_step_m"])? / 2.,
            false,
            check,
        )?;
        arrays.fields("observation_refined_axial_E", &fine.fields["axial_E"])?;
        arrays.real("observation_refined_axial_coordinate_m", fine_axis)?;
        compare_metrics(
            &mut v["checks"],
            "observation_refinement",
            &c.nominal_row["metrics"],
            &fine.data["metrics"],
        )?;
        v["refined_measurements"] = json!({"physical_surface":data.data["metrics"],"observation_samples":fine.data["metrics"],"ideal_surface":ideal_metrics});
        v["physical_quadrature"] = json!([count, c.refined_count]);
        v["ideal_quadrature"] = json!([
            settings["surface_samples"],
            settings["reference_surface_samples"]
        ]);
    }
    let numeric = &v["checks"];
    let small = |key: &str, limit: f64| numeric[key].as_f64().is_some_and(|n| n < limit);
    let mut passed = small("fft_vs_independent_direct_complex_L2", 0.02)
        && number(&numeric["enlarged_padding_target_power_change_dB"])?.abs() < 0.1
        && small("range20_existing_probe_complex_L2", 1e-12);
    if qualification {
        for prefix in ["frozen_physical", "observation_refinement"]
            .into_iter()
            .chain(c.ideal.map(|_| "frozen_ideal"))
        {
            if prefix != "observation_refinement" {
                passed &= small(&format!("{prefix}_surface_complex_L2"), 0.02);
            }
            passed &= small(&format!("{prefix}_axial_peak_shift_m"), 0.02);
            for key in ["axial_fwhm_m", "transverse_fwhm_m"] {
                passed &= small(&format!("{prefix}_{key}_relative_change"), 0.02);
            }
        }
    }
    v["passed"] = json!(passed && qualification);
    v["convergence_performed"] = json!(qualification);
    // Original operation-level indicator is separate from qualification.
    v["operation_checks_passed"] = json!(passed);
    Ok(v)
}

pub fn acceptance(metrics: &Value, target: [f64; 3], qualified: bool) -> Result<Value> {
    let peak = vector::<2>(&metrics["transverse_peak_m"])?;
    let checks = json!({"interior_axial_peak":metrics["axial_peak_kind"]=="interior_local_peak","axial_peak_error":(number(&metrics["axial_peak_m"])?-target[2]).abs()<=0.15,"transverse_peak_error":((peak[0]-target[0]).powi(2)+(peak[1]-target[1]).powi(2)).sqrt()<=0.01,"transverse_fwhm":metrics["transverse_fwhm_m"].as_array().is_some_and(|a|a.iter().all(|v|v.as_f64().is_some_and(|x|x<=0.06))),"axial_half_power_width":metrics["axial_fwhm_m"].as_f64().is_some_and(|x|x<=2.),"same_drive_improvement":metrics["identical_drive_improvement_dB"].as_f64().is_some_and(|x|x>=6.)});
    Ok(
        json!({"passed":qualified&&checks.as_object().unwrap().values().all(|v|v==true),"checks":checks,"criteria_origin":"Explicit provisional engineering demonstration thresholds; not manufactured-lens guarantees","numerical_convergence_passed":qualified}),
    )
}
