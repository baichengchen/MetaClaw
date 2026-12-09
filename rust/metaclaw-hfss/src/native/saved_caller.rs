//! Complete retained-output admission for the explicit native API caller.
//! This binds files to their owned extraction; it does not qualify the old solve.
use super::{retained::Inspection, saved_outputs::Scope};
use metaclaw_contracts::ApiError;
use serde_json::{Value, json};
use std::{io::Read, path::Path};

pub fn require_complete(input: &Inspection) -> Result<(), ApiError> {
    input.validate().map_err(ApiError::invalid)?;
    if input
        .saved_outputs
        .as_ref()
        .is_none_or(|r| r.scope != Scope::Complete)
    {
        return Err(ApiError::invalid(
            "extract_saved requires the complete saved-output contract",
        ));
    }
    Ok(())
}

fn bytes(path: &Path) -> Result<Vec<u8>, ApiError> {
    super::reject_links(path).map_err(ApiError::invalid)?;
    let mut bytes = Vec::new();
    std::fs::File::open(path)?
        .take(16 * 1024 * 1024 + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() > 16 * 1024 * 1024 {
        return Err(ApiError::invalid("Saved extraction file exceeds 16 MiB"));
    }
    Ok(bytes)
}
fn read(path: &Path) -> Result<Value, ApiError> {
    Ok(serde_json::from_slice(&bytes(path)?)?)
}

/// Read only exact owned filenames. No scan for an alternative successful run.
pub fn admit(input: &Inspection, native: &Value) -> Result<Value, ApiError> {
    require_complete(input)?;
    let request = input
        .saved_outputs
        .as_ref()
        .expect("complete contract checked");
    let readback = &native["readback"];
    let result = &readback["saved_outputs"];
    let export = input.run_root.join("exports");
    let result_file = export.join("SAVED_OUTPUTS.json");
    let fields_file = export.join("field-samples.json");
    if native["success"] != true
        || native["analyze_calls"] != 0
        || readback["source_project"] != json!(input.source_project)
        || readback["source_byte_identical_after_readback"] != true
        || readback["saved_solution_fields_extracted"] != true
        || result["schema"] != "metaclaw.hfss.rust-saved-output/1"
        || result["output_scope"] != "complete"
        || result["original_run_id"] != request.original_run_id
        || result["solution"] != request.solution
        || result["frequency_hz"] != json!(request.frequency_hz)
        || result["point_count"] != json!(request.points_m.len())
        || result["E_H_path"] != json!(fields_file)
        || result["fresh_solve"] != false
        || result["analyze_calls"] != 0
        || result["native_z_consistency_verified"] != true
        || result["source_unchanged"] != true
        || result["independent_reference_qualification"] != false
        || *result != read(&result_file)?
    {
        return Err(ApiError::invalid(
            "Complete extraction result differs from its requested owner/output contract",
        ));
    }
    super::saved_outputs::validate_source(&result["source"]).map_err(ApiError::invalid)?;
    for key in ["s11", "zin_ohm", "native_zin_ohm"] {
        if result[key].as_array().is_none_or(|a| {
            a.len() != 2 || a.iter().any(|n| n.as_f64().is_none_or(|v| !v.is_finite()))
        }) {
            return Err(ApiError::invalid(
                "Saved extraction has malformed complex network values",
            ));
        }
    }
    for key in [
        "copper_loss_w",
        "dielectric_loss_w",
        "radiated_power_w",
        "closure_over_incident",
    ] {
        if result[key].as_f64().is_none_or(|n| !n.is_finite()) {
            return Err(ApiError::invalid(
                "Saved extraction is missing a finite independent power channel",
            ));
        }
    }
    let fields = read(&fields_file)?;
    if fields["points_m"] != json!(request.points_m)
        || fields["frequency_hz"] != json!(request.frequency_hz)
        || fields["original_run_id"] != request.original_run_id
        || fields["fresh_solve"] != false
    {
        return Err(ApiError::invalid(
            "Extracted field coordinates differ from the requested physical samples",
        ));
    }
    for quantity in ["E", "H"] {
        let vectors = fields["fields"][quantity]
            .as_array()
            .ok_or_else(|| ApiError::invalid("Required E/H field absent"))?;
        if vectors.len() != request.points_m.len()
            || vectors.iter().any(|v| {
                v.as_array().is_none_or(|a| {
                    a.len() != 3
                        || a.iter().any(|c| {
                            c.as_array().is_none_or(|a| {
                                a.len() != 2
                                    || a.iter().any(|n| n.as_f64().is_none_or(|n| !n.is_finite()))
                            })
                        })
                })
            })
        {
            return Err(ApiError::invalid(
                "Required E/H complex-vector layout is invalid",
            ));
        }
    }
    let s_file = export.join("network.s1p");
    let z_file = export.join("native-impedance.tab");
    let text =
        |path: &Path| String::from_utf8(bytes(path)?).map_err(|e| ApiError::invalid(e.to_string()));
    let s = super::saved_outputs::parse_touchstone(&text(&s_file)?).map_err(ApiError::invalid)?;
    let z = super::network::parse_z_tab(&text(&z_file)?).map_err(ApiError::invalid)?;
    if result["s11"] != json!(s)
        || result["native_zin_ohm"] != json!(z)
        || result["zin_ohm"] != json!(super::network::from_s(s).map_err(ApiError::invalid)?)
    {
        return Err(ApiError::invalid(
            "Native network exports disagree with the saved output record",
        ));
    }
    Ok(
        json!({"schema":"metaclaw.hfss.native-saved-extraction-admission/1",
        "operation":"extract_saved","execution_scope":"saved_result_extraction_only",
        "wire_operation":"inspect","original_run_id":request.original_run_id,
        "source_project":input.source_project,"owned_output_root":input.run_root,
        "solution":request.solution,"frequency_hz":request.frequency_hz,
        "files":{"required_outputs":result_file,"complex_fields":fields_file,"native_s":s_file,"native_z":z_file},
        "point_count":request.points_m.len(),"required_outputs_verified":true,
        "fresh_solve":false,"analyze_calls":0,"independent_reference_qualification":false}),
    )
}
