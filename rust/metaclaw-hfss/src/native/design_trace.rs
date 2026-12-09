//! Original sampled-S11 projection after shared replay has revalidated every
//! physical input, native export and lifecycle receipt. No saved answer is
//! counted as a fresh solve and no caller path selects an output.
use super::session::SavedOutcome;
use metaclaw_contracts::ApiError;
use serde_json::{json, Value};
pub fn from_verified(outcome: &SavedOutcome) -> Result<Value, ApiError> {
    if !outcome.replayed
        || !outcome.receipt.succeeded
        || !outcome.receipt.native_cleanup_verified
        || outcome.receipt.reply.operation != crate::Operation::SolveFresh
        || outcome.receipt.reply.native_status != crate::NativeStatus::Completed
    {
        return Err(ApiError::invalid(
            "Sampled trace requires a completed native fresh-solve replay",
        ));
    }
    let payload = outcome
        .receipt
        .reply
        .payload
        .as_ref()
        .ok_or_else(|| ApiError::invalid("Verified native result absent"))?;
    let native = &payload["native_worker_result"];
    let values = &native["readback"]["fresh_outputs"];
    let request: super::fresh::Request = serde_json::from_value(values["request"].clone())?;
    super::fresh::verify_saved(&request, values).map_err(ApiError::invalid)?;
    if request.output_scope != "all_declared_canonical_network_outputs" {
        return Err(ApiError::invalid(
            "Original design trace requires canonical network and named CSV outputs",
        ));
    }
    let outputs = values["outputs"]
        .as_array()
        .filter(|a| a.len() == 1)
        .ok_or_else(|| ApiError::invalid("Canonical output coverage differs"))?;
    let result = &outputs[0]["result"];
    let artifact = outcome
        .receipt
        .reply
        .artifacts
        .iter()
        .filter(|a| {
            std::path::Path::new(&a.path)
                .file_name()
                .is_some_and(|n| n == "Design_S11.csv")
        })
        .collect::<Vec<_>>();
    if artifact.len() != 1 {
        return Err(ApiError::invalid(
            "Exactly one owned Design_S11 export required",
        ));
    }
    let command: crate::Command = serde_json::from_value(native["command"].clone())?;
    let input_identity = command
        .expected_model_sha256
        .ok_or_else(|| ApiError::invalid("Native physical input binding absent"))?;
    let selected: super::canonical_outputs::Request =
        serde_json::from_value(result["request"].clone())?;
    saved_canonical_trace(
        &request.root().join("required-output-000"),
        &selected,
        result,
        artifact[0],
        &input_identity,
    )
}
/// Standalone retained caller. Reopens complete original CSV/network/source
/// artifacts; accepting a fabricated in-memory curve is insufficient.
pub fn saved_canonical_trace(
    root: &std::path::Path,
    request: &super::canonical_outputs::Request,
    result: &Value,
    artifact: &crate::ArtifactRecord,
    input_identity: &str,
) -> Result<Value, ApiError> {
    artifact.validate()?;
    super::canonical_outputs::verify_saved(root, request, result).map_err(ApiError::invalid)?;
    let plan = request.plan().map_err(ApiError::invalid)?;
    if std::path::Path::new(&artifact.path) != root.join("exports").join(&plan.csv_file)
        || !crate::protocol::is_sha256(input_identity)
        || artifact.size_bytes == 0
    {
        return Err(ApiError::invalid(
            "Sampled trace artifact/physical input owner differs",
        ));
    }
    let frequencies = result["plan"]["frequencies_hz"]
        .as_array()
        .ok_or_else(|| ApiError::invalid("Native frequencies absent"))?;
    let s11 = result["s11_db"]
        .as_array()
        .filter(|a| a.len() == frequencies.len())
        .ok_or_else(|| ApiError::invalid("Native S11 count differs"))?;
    let samples = frequencies
        .iter()
        .zip(s11)
        .map(|(f, s)| json!({"frequencyHz":f,"s11Db":s}))
        .collect::<Vec<_>>();
    Ok(
        json!({"schema":"metaclaw.native-design-s11/1","success":true,"samples":samples,"provenance":{"artifact":artifact,"input":{"sha256":input_identity,"identity_kind":"native-command physical model binding","file_hash":false},"solve_id":request.original_solve_id},"nativeSweepObserved":true,"convergenceVerified":false,"solverExecutionVerified":true,"scientificSpecificationValidated":false,"fresh_solve_count":0,"reopened_saved_result":true,"label":"Native HFSS sampled sweep; original outputs reverified, independent convergence not established"}),
    )
}
