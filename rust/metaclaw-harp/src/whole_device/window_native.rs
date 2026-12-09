//! Physical FP64 native preparation for the original finite-window family.
//! The retained full-grid case is recompiled, never replaced by the reduced
//! model's fields. No propagation or device allocation occurs in preparation.
use super::{
    original::OriginalFamily,
    window_evidence::{WindowEvidence, validate_query},
};
use crate::scene::{ScenePlan, float64::PreparedScene64};
use serde_json::{Value, json};
use std::time::Instant;
pub struct Prepared {
    pub physical: PreparedScene64,
    pub case: Value,
    pub receipt: Value,
}
impl Prepared {
    pub fn new(
        model: &OriginalFamily,
        evidence: &WindowEvidence,
        query: &Value,
        maximum_host_bytes: usize,
    ) -> Result<Self, String> {
        validate_query(query)?;
        let start = Instant::now();
        let width = query["width_mm"].as_f64().ok_or("width")?;
        let c = model.coefficients();
        let knots = c.knots();
        if query["family_id"] != c.family_id()
            || evidence.bundle()["model_id"] != model.model_id()
            || query["frequencies_hz"] != evidence.bundle()["contract"]["frequencies_hz"]
            || width < knots[0]
            || width > knots[knots.len() - 1]
        {
            return Err("native physical family/query binding".into());
        }
        let mut case = evidence.bundle()["canonical_case"].clone();
        let insert = case["scene"]["dielectrics"]
            .as_array_mut()
            .ok_or("dielectrics")?
            .iter_mut()
            .find(|d| d["id"] == "insert")
            .ok_or("insert")?;
        let center = 0.5
            * (insert["bounds_m"][0].as_f64().ok_or("x low")?
                + insert["bounds_m"][1].as_f64().ok_or("x high")?);
        insert["bounds_m"][0] = json!(center - width * 0.0005);
        insert["bounds_m"][1] = json!(center + width * 0.0005);
        // Original case_at label f'prepared-width-{float(width):g}'.
        case["candidate"]["id"] = json!(super::window_bundle::prepared_width_id(width));
        case["qualification_port_history"] = json!(false);
        let plan = compile_case(&case, maximum_host_bytes)?;
        let physical = plan.prepare_forward_f64(0)?;
        // Finite-window native trials run rank-one Direct only.
        physical.rank_one_config()?;
        if physical.dt.to_bits() != evidence.dt().to_bits()
            || physical.pulse.len() != evidence.source().len()
            || physical.frequencies != evidence.frequencies()
        {
            return Err("native compiler changed frozen finite-window clock/roster".into());
        }
        // The original native caller regenerates its declared waveform. Check
        // the same bounded libm allowance as the retained source contract;
        // preserve the native sequence rather than assigning a reference value.
        let allowance = 4. * f64::EPSILON * physical.source.amplitude.abs();
        if physical
            .pulse
            .iter()
            .zip(evidence.source())
            .any(|(a, b)| (a - b).abs() > allowance)
        {
            return Err("native source differs from bound midpoint waveform".into());
        }
        let receipt = json!({"model_id":model.model_id(),"family_id":c.family_id(),"width_mm":width,
            "grid_cells":plan.resource()["grid_cells"],"electric_unknowns":physical.mesh.layout.count(true),"magnetic_unknowns":physical.mesh.layout.count(false),
            "dt_s":physical.dt,"sample_count":physical.pulse.len(),"frequency_count":physical.frequencies.len(),
            "coefficient_precision":"float64","state_precision":"float64","port":"rank-one 50 ohm",
            "native_mask_recompiled":true,"source_samples_reconstructed":true,"source_maximum_libm_allowance_v":allowance,
            "preparation_wall_s":start.elapsed().as_secs_f64(),"full_grid_steps":0,"gpu_context_created":false,
            "prepared_reduced_accuracy_admitted":false,"physical_convergence":"not_established"});
        Ok(Self {
            physical,
            case,
            receipt,
        })
    }
}

/// Narrow original-case adapter. Every removed setting has an explicit role:
/// device is selected by this CPU caller; frequency-domain PML is not used by
/// the original time-domain solver; the material rule and radiation scope are
/// checked. Unknown fields still go through strict ScenePlan admission.
pub fn compile_case(case: &Value, maximum_host_bytes: usize) -> Result<ScenePlan, String> {
    if case["precision"] != "float64" {
        return Err("native finite-window requires explicit FP64".into());
    }
    let mut settings = case["settings"].clone();
    let s = settings.as_object_mut().ok_or("native settings")?;
    // Original compiled cases retain both the declared scene excitation and
    // the compiler's effective source settings. They must agree exactly before
    // passing one authoritative declaration to the generic scene reader.
    if let Some(excitations) = case["scene"].get("excitations") {
        let e = excitations
            .as_array()
            .filter(|v| v.len() == 1)
            .ok_or("one native source required")?;
        let excitation = &e[0];
        let amplitude = match excitation["kind"].as_str() {
            Some("lumped_voltage") => excitation["amplitude_v"].as_f64(),
            Some("lumped_current") => excitation["amplitude_a"].as_f64().map(|v| v * 50.),
            _ => None,
        }
        .filter(|v| v.is_finite())
        .ok_or("native source kind/amplitude")?;
        if s.get("source_amplitude").and_then(Value::as_f64) != Some(amplitude)
            || s.get("source_phase_rad") != Some(&excitation["phase_rad"])
        {
            return Err("retained effective source differs from declared excitation".into());
        }
        s.remove("source_amplitude");
        s.remove("source_phase_rad");
    }
    if let Some(v) = s.remove("device")
        && !matches!(v.as_str(), Some("cpu" | "cuda" | "cuda:0"))
    {
        return Err("unknown original native device".into());
    }
    if let Some(v) = s.remove("material_rule")
        && v != "exact_box_dual_volume"
    {
        return Err("unsupported native material rule".into());
    }
    if let Some(v) = s.remove("radiation_qualification")
        && v != false
    {
        return Err("native finite-window independent radiation output unsupported".into());
    }
    let frequency_pml = s.remove("frequency_domain_pml");
    if !case["numerical_boundary"].is_null() {
        let b = &case["numerical_boundary"];
        if b["pml_cells"] != case["scene"]["mesh"]["pml_cells"]
            || b["pml_profile"] != settings["pml_profile"]
            || ["x_low", "x_high", "y_low", "y_high", "z_low", "z_high"]
                .iter()
                .any(|k| b["faces"][k] != "pml")
            || frequency_pml
                .as_ref()
                .is_some_and(|v| *v != b["frequency_domain_pml"])
        {
            return Err("native boundary/profile differs from declared scene".into());
        }
    } else if frequency_pml.is_some() {
        return Err("unbound frequency-domain auxiliary setting".into());
    }
    let plan = ScenePlan::from_request(&case["scene"], case.get("candidate"), &settings)?;
    if plan.forward_count() != 1 || plan.field_request().is_some() {
        return Err(
            "finite-window native candidate requires nondispersive RF-only physical input".into(),
        );
    }
    if plan.resource()["estimated_host_bytes"]
        .as_u64()
        .is_none_or(|n| n > maximum_host_bytes as u64)
    {
        return Err("native physical preparation exceeds owned host cap".into());
    }
    if plan.dt().to_bits()
        != case["resource"]["dt_seconds"]
            .as_f64()
            .ok_or("frozen native dt")?
            .to_bits()
        || plan.steps_per_forward() as u64
            != case["resource"]["required_time_steps_per_forward"]
                .as_u64()
                .ok_or("frozen sample count")?
    {
        return Err("recompiled native clock differs from canonical resource".into());
    }
    if !case["native_mask"].is_null() {
        let support = plan.catalogue_support()?;
        let ids = plan.candidate["conductor_ids"]
            .as_array()
            .ok_or("candidate conductor roster")?
            .iter()
            .map(|v| v.as_str().map(str::to_owned).ok_or("conductor id".into()))
            .collect::<Result<Vec<_>, String>>()?;
        let mask = support.candidate_mask(&ids)?;
        if case["native_mask"]["schema"] != "metaclaw.antenna-native-mask/1"
            || case["native_mask"]["design_edges"] != json!(support.design_edges())
            || case["native_mask"]["fixed_pec_edges"] != json!(support.fixed_pec_edges())
            || case["native_mask"]["selected"] != json!(mask)
        {
            return Err("recompiled PEC/source candidate mask differs".into());
        }
    }
    Ok(plan)
}
