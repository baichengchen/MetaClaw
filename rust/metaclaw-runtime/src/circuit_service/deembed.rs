//! Host binding of the optional layout `deembed` block (CIR-004).
//!
//! The block travels inside `request.input` and reaches the worker unchanged,
//! as every other input field does. The host adds two checks around it and
//! nothing else: a request that carries the block is refused before a process
//! starts when the worker cannot honour it, and a completed job must return
//! the `dataset.deembed` block exactly when the request asked for one. Port
//! order, plane geometry, feed metal and passivity stay the worker's refusal.
use super::Result;
use serde_json::{Value, json};

const KEY: &str = "deembed";
/// `metaclaw_harp::layout_em::deembed::SCHEMA`.
const SCHEMA: &str = "metaclaw.layout-em-deembed/1";
const STATUSES: [&str; 2] = ["applied", "refused"];

fn requested(request: &Value) -> Option<&Value> {
    request["input"].get(KEY)
}

/// Refusal before any process starts. `capabilities` is the worker's own
/// capability reply.
pub(super) fn admit(request: &Value, capabilities: Option<&Value>) -> Result<()> {
    let Some(block) = requested(request) else {
        return Ok(());
    };
    let input = &request["input"];
    if !block.is_object() || block["schema"] != SCHEMA {
        return Err(format!(
            "Layout deembed must be an object with schema {SCHEMA}"
        ));
    }
    let advertised = capabilities.map_or(&Value::Null, |c| &c[KEY]);
    if advertised["schema"] != SCHEMA
        || advertised["input_field"] != KEY
        || !advertised["input_schemas"]
            .as_array()
            .is_some_and(|schemas| schemas.contains(&input["schema"]))
    {
        return Err(
            "This layout worker does not advertise de-embedding for the input schema; the request was not started"
                .into(),
        );
    }
    let ports = input["ports"].as_array();
    if !block["ports"]
        .as_array()
        .is_some_and(|rows| !rows.is_empty() && ports.is_none_or(|p| p.len() == rows.len()))
    {
        return Err("Layout deembed lists every layout port exactly once, in port order".into());
    }
    let settings = &input["settings"];
    if settings["base_mesh_only"] == true || settings.get("excitation_ports").is_some() {
        return Err(
            "Layout deembed is not available with base_mesh_only or excitation_ports".into(),
        );
    }
    if ports.is_some_and(|ports| ports.iter().any(|port| port.get("line_mode").is_some())) {
        return Err("Layout deembed does not support line-mode ports".into());
    }
    Ok(())
}

/// Completed-result check: the dataset carries a well-formed `deembed` block
/// if and only if the request asked for one.
pub(super) fn readback(request: &Value, result: Option<&Value>) -> Result<()> {
    let block = result.and_then(|r| r["dataset"].get(KEY));
    match (requested(request).is_some(), block) {
        (false, None) => Ok(()),
        (false, Some(_)) => {
            Err("Layout result carries a deembed block the request did not ask for".into())
        }
        (true, None) => Err("Layout result omits the requested deembed block".into()),
        (true, Some(block)) => {
            let applied = block["status"] == "applied"
                && block["s"].is_array()
                && block.get("error").is_none();
            let refused = block["status"] == "refused"
                && block["error"].as_str().is_some_and(|e| !e.is_empty())
                && block.get("s").is_none();
            if !block.is_object() || !(applied || refused) {
                return Err(format!(
                    "Layout result deembed block must be {} with its matrix, or {} with its error and no matrix",
                    STATUSES[0], STATUSES[1]
                ));
            }
            Ok(())
        }
    }
}

/// Compact job-status view. Null when the request carried no block. The
/// matrices stay in the result; `s` there is always at the drawn gap ports.
pub(super) fn status(request: &Value, result: Option<&Value>) -> Value {
    if requested(request).is_none() {
        return Value::Null;
    }
    let block = result.map_or(&Value::Null, |r| &r["dataset"][KEY]);
    json!({"requested":true,"schema":SCHEMA,
        "status":block["status"].as_str().filter(|s| STATUSES.contains(s)),
        "error":block["error"].as_str(),
        "result_field":"dataset.deembed","raw_s":"dataset.s"})
}
