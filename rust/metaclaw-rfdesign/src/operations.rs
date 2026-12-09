use crate::{design::*, records::*, units::validate_quantity};
use serde_json::{Value, json};
pub const DESIGN_OPS: [&str; 11] = [
    "set_parameter",
    "clear_instance_override",
    "rename_entity",
    "set_requirement_target",
    "set_band",
    "bind_component_model",
    "bind_process_geometry",
    "create_development_material",
    "update_development_material",
    "assign_layer_material",
    "set_layer_thickness",
];
pub const STATE_OPS: [&str; 3] = ["set_phase_bits", "set_phase_word", "toggle_phase_bit"];
pub fn validate_bits(v: &Value, path: &str) -> Result<Vec<u64>> {
    if !v.is_array()
        || rows(v).len() != 16
        || rows(v).iter().any(|v| !matches!(v.as_u64(), Some(0 | 1)))
    {
        return Err(Error::new(
            "INVALID_PHASE_WORD",
            "sixteen integer bits 0 or 1 required",
            path,
        ));
    }
    Ok(rows(v).iter().map(|v| v.as_u64().unwrap()).collect())
}
pub fn word(bits: &[u64]) -> u64 {
    bits.iter().enumerate().map(|(i, b)| b << i).sum()
}
pub fn state(doc: &mut Value, op: &Value, path: &str) -> Result<Vec<String>> {
    let mut bits = validate_bits(
        &doc["operating_state"]["phase_bits"],
        "operating_state.phase_bits",
    )?;
    match s(&op["op"]) {
        "set_phase_bits" => {
            closed(op, path, &["op", "bits"], &[])?;
            bits = validate_bits(&op["bits"], &format!("{path}.bits"))?;
        }
        "set_phase_word" => {
            closed(op, path, &["op", "word"], &[])?;
            let w = op["word"].as_u64().filter(|w| *w <= 65535).ok_or_else(|| {
                Error::new(
                    "INVALID_PHASE_WORD",
                    "word must be an integer in 0..65535",
                    format!("{path}.word"),
                )
            })?;
            bits = (0..16).map(|i| (w >> i) & 1).collect();
        }
        _ => {
            closed(op, path, &["op", "channel_id"], &[])?;
            let index = channel_ids()
                .iter()
                .position(|c| op["channel_id"] == *c)
                .ok_or_else(|| {
                    Error::new(
                        "UNKNOWN_CHANNEL",
                        "unknown stable channel ID",
                        format!("{path}.channel_id"),
                    )
                })?;
            bits[index] ^= 1;
        }
    }
    let changed = channel_ids()
        .into_iter()
        .enumerate()
        .filter(|(i, _)| doc["operating_state"]["phase_bits"][*i] != bits[*i])
        .map(|(_, c)| c)
        .collect();
    doc["operating_state"]["phase_bits"] = json!(bits);
    doc["operating_state"]["register_word"] = json!(word(&bits));
    Ok(changed)
}
pub fn apply(doc: &mut Value, op: &Value, path: &str) -> Result<Option<(String, Vec<String>)>> {
    let kind = s(&op["op"]);
    if crate::technology::OPERATIONS.contains(&kind) {
        return crate::technology::apply_technology_operation(doc, op, path);
    }
    if kind == "bind_component_model" {
        return bind_component_model(doc, op, path);
    }
    if kind == "bind_process_geometry" {
        return Err(Error::new(
            "PROCESS_BINDING_UNAVAILABLE",
            "Rust process-geometry binding transaction is not yet admitted; retain the existing project",
            path,
        ));
    }
    if kind == "set_parameter" {
        return set_parameter(doc, op, path);
    }
    match kind {
        "clear_instance_override" => {
            closed(op, path, &["op", "entity_id", "parameter"], &[])?;
            let i = instance_index(&doc["design"], s(&op["entity_id"]))?;
            let v = &mut doc["design"]["instances"][i];
            if v["overrides"]
                .as_object_mut()
                .unwrap()
                .remove(s(&op["parameter"]))
                .is_none()
            {
                return Err(Error::new(
                    "NO_INSTANCE_OVERRIDE",
                    "this instance has no override for the parameter",
                    format!("{path}.parameter"),
                ));
            }
            Ok(Some((s(&v["id"]).into(), vec![s(&v["channel_id"]).into()])))
        }
        "rename_entity" => {
            closed(op, path, &["op", "entity_id", "name"], &[])?;
            let name = s(&op["name"]);
            if name.trim() != name || name.is_empty() || name.chars().count() > 120 {
                return Err(Error::new(
                    "INVALID_TYPE",
                    "name is a trimmed non-empty string of at most 120 characters",
                    format!("{path}.name"),
                ));
            }
            let id = s(&op["entity_id"]);
            let is_master = doc["design"]["masters"].get(id).is_some();
            let index = if is_master {
                0
            } else {
                instance_index(&doc["design"], id)?
            };
            let v = if is_master {
                &mut doc["design"]["masters"][id]
            } else {
                &mut doc["design"]["instances"][index]
            };
            if v["name"] == name {
                return Ok(None);
            }
            v["name"] = json!(name);
            Ok(Some((
                id.into(),
                if is_master {
                    vec![]
                } else {
                    vec![s(&v["channel_id"]).into()]
                },
            )))
        }
        "set_requirement_target" => {
            closed(
                op,
                path,
                &["op", "requirement_id", "target", "rationale"],
                &[],
            )?;
            let index = rows(&doc["system_spec"]["requirements"])
                .iter()
                .position(|r| r["id"] == op["requirement_id"])
                .ok_or_else(|| {
                    Error::new(
                        "UNKNOWN_ENTITY",
                        "no such requirement",
                        format!("{path}.requirement_id"),
                    )
                })?;
            let r = &mut doc["system_spec"]["requirements"][index];
            let related = vec![s(&r["id"]).into()];
            if r["origin"] == "user" {
                return Err(Error::new(
                    "USER_REQUIREMENT_FIXED",
                    "a user-fixed requirement cannot be changed by a design transaction",
                    format!("{path}.requirement_id"),
                )
                .related(related));
            }
            if r["target"].is_null() || r["comparator"] == "between" {
                return Err(Error::new(
                    "REQUIREMENT_TARGET_KIND",
                    "this requirement has no single threshold to edit",
                    format!("{path}.requirement_id"),
                )
                .related(related));
            }
            if s(&op["rationale"]).trim().is_empty() {
                return Err(Error::new(
                    "MISSING_FIELD",
                    "a threshold change records its rationale",
                    format!("{path}.rationale"),
                ));
            }
            let target = validate_quantity(
                &op["target"],
                &format!("{path}.target"),
                Some(s(&r["target"]["quantity_kind"])),
            )?;
            if target == r["target"] {
                return Ok(None);
            }
            r["target"] = target;
            r["rationale"] = json!(s(&op["rationale"]).trim());
            Ok(Some((s(&r["id"]).into(), vec![])))
        }
        "set_band" => {
            closed(op, path, &["op", "interval_hz"], &["samples_hz"])?;
            let v = &op["interval_hz"];
            if !v.is_array() || rows(v).len() != 2 {
                return Err(Error::new(
                    "INVALID_TYPE",
                    "interval_hz is [low, high]",
                    format!("{path}.interval_hz"),
                ));
            }
            let low = number(&v[0], &format!("{path}.interval_hz"))?;
            let high = number(&v[1], &format!("{path}.interval_hz"))?;
            if !(0. < low && low < high) {
                return Err(Error::new(
                    "OUT_OF_DOMAIN",
                    "band endpoints must be positive and ordered",
                    format!("{path}.interval_hz"),
                ));
            }
            let samples = match op.get("samples_hz").filter(|v| !v.is_null()) {
                None => vec![
                    low,
                    low + (high - low) / 4.,
                    low + (high - low) * 2. / 4.,
                    low + (high - low) * 3. / 4.,
                    high,
                ],
                Some(v) => {
                    if !v.is_array() {
                        return Err(Error::new(
                            "INVALID_TYPE",
                            "samples_hz is a list",
                            format!("{path}.samples_hz"),
                        ));
                    }
                    rows(v)
                        .iter()
                        .map(|n| number(n, &format!("{path}.samples_hz")))
                        .collect::<Result<Vec<_>>>()?
                }
            };
            let f = &mut doc["system_spec"]["frequency"];
            let old = f["intervals_hz"].clone();
            if old == json!([[low, high]]) && f["initial_samples_hz"] == json!(samples) {
                return Ok(None);
            }
            f["intervals_hz"] = json!([[low, high]]);
            f["initial_samples_hz"] = json!(samples);
            for r in doc["system_spec"]["requirements"].as_array_mut().unwrap() {
                if rows(&old).contains(&r["scope"]["frequency_band_hz"]) {
                    r["scope"]["frequency_band_hz"] = json!([low, high]);
                }
            }
            Ok(Some(("system_spec.frequency".into(), vec![])))
        }
        _ => Err(Error::new(
            "UNKNOWN_OPERATION",
            "unknown design operation",
            path,
        )),
    }
}
fn set_parameter(doc: &mut Value, op: &Value, path: &str) -> Result<Option<(String, Vec<String>)>> {
    closed(
        op,
        path,
        &["op", "scope", "entity_id", "parameter", "value"],
        &[],
    )?;
    let scope = s(&op["scope"]);
    let id = s(&op["entity_id"]);
    let parameter = s(&op["parameter"]);
    if !["master", "instance"].contains(&scope) {
        return Err(Error::new(
            "UNKNOWN_ENUM",
            "scope is master or instance",
            format!("{path}.scope"),
        ));
    }
    if !op["entity_id"].is_string() || !op["parameter"].is_string() {
        return Err(Error::new(
            "INVALID_TYPE",
            "entity_id and parameter are strings",
            path,
        ));
    }
    if scope == "master" {
        if doc["design"]["masters"].get(id).is_none() {
            return Err(Error::new(
                "UNKNOWN_ENTITY",
                format!("no master {id:?}"),
                format!("{path}.entity_id"),
            ));
        }
        let q = check_value(
            variable_for(&doc["design"], id, parameter)?,
            &op["value"],
            &format!("{path}.value"),
        )?;
        if doc["design"]["masters"][id]["parameters"][parameter] == q {
            return Ok(None);
        }
        doc["design"]["masters"][id]["parameters"][parameter] = q;
        let affected = if INSTANCE_PREFIX.iter().any(|(m, _)| *m == id) {
            rows(&doc["design"]["instances"])
                .iter()
                .filter(|i| i["master_id"] == id && i["overrides"].get(parameter).is_none())
                .map(|i| s(&i["channel_id"]).into())
                .collect()
        } else {
            channel_ids()
        };
        if id == "master_array" {
            let p = &doc["design"]["masters"][id]["parameters"];
            doc["system_spec"]["array"]["spacing_m"] = json!([p["dx"]["value"], p["dy"]["value"]]);
        }
        Ok(Some((id.into(), affected)))
    } else {
        if doc["design"]["masters"].get(id).is_some() {
            return Err(Error::new(
                "UNKNOWN_ENTITY",
                format!(
                    "{id:?} is a master: use scope master; an instance edit never becomes a master edit"
                ),
                format!("{path}.entity_id"),
            ));
        }
        let index = instance_index(&doc["design"], id)?;
        let instance = &doc["design"]["instances"][index];
        let variable = variable_for(&doc["design"], s(&instance["master_id"]), parameter)?;
        if variable["instance_override_allowed"] != true {
            return Err(Error::new(
                "INSTANCE_OVERRIDE_NOT_ALLOWED",
                format!(
                    "{} is a shared design parameter; edit the master",
                    s(&variable["id"])
                ),
                format!("{path}.parameter"),
            )
            .related(vec![s(&variable["id"]).into()]));
        }
        let q = check_value(variable, &op["value"], &format!("{path}.value"))?;
        if instance["overrides"].get(parameter) == Some(&q) {
            return Ok(None);
        }
        let channel = s(&instance["channel_id"]).to_string();
        doc["design"]["instances"][index]["overrides"][parameter] = q;
        Ok(Some((id.into(), vec![channel])))
    }
}
pub fn entities(operations: &[Value]) -> Vec<String> {
    let mut out = vec![];
    for op in operations {
        let kind = s(&op["op"]);
        let mut e = s(&op["entity_id"]);
        if e.is_empty() {
            e = s(&op["requirement_id"]);
        }
        if e.is_empty() && kind == "set_band" {
            e = "system_spec.frequency";
        }
        let entity = if crate::technology::OPERATIONS.contains(&kind) {
            format!(
                "{}.{}",
                if crate::technology::OPERATIONS[..2].contains(&kind) {
                    "material"
                } else {
                    "layer"
                },
                s(&op[if crate::technology::OPERATIONS[..2].contains(&kind) {
                    "material_id"
                } else {
                    "layer_id"
                }])
            )
        } else {
            e.into()
        };
        if !entity.is_empty() && !out.contains(&entity) {
            out.push(entity);
        }
    }
    out
}
