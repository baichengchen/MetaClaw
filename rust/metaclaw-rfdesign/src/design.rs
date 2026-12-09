use crate::{records::*, units::validate_quantity};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::OnceLock,
};
pub const INSTANCE_PREFIX: [(&str, &str); 4] = [
    ("master_radiator", "ant_"),
    ("master_feed", "feed_"),
    ("master_amplifier_placeholder", "pa_"),
    ("master_phase_cell_placeholder", "pc_"),
];
pub fn channel_ids() -> Vec<String> {
    (0..16).map(|i| format!("ch_{i:02}")).collect()
}
pub fn variable_for<'a>(d: &'a Value, master: &str, param: &str) -> Result<&'a Value> {
    rows(&d["variables"])
        .iter()
        .find(|v| v["id"] == format!("{master}.{param}"))
        .ok_or_else(|| {
            Error::new(
                "UNKNOWN_PARAMETER",
                format!("{master} has no parameter {param:?}"),
                "parameter",
            )
            .related(vec![master.into()])
        })
}
pub fn instance_index(d: &Value, id: &str) -> Result<usize> {
    rows(&d["instances"])
        .iter()
        .position(|v| v["id"] == id)
        .ok_or_else(|| Error::new("UNKNOWN_ENTITY", format!("no instance {id:?}"), "entity_id"))
}
pub fn effective_parameters(
    d: &Value,
    master: &str,
    instance: Option<&str>,
) -> Result<BTreeMap<String, f64>> {
    let parameters = d["masters"][master]["parameters"]
        .as_object()
        .ok_or_else(|| Error::new("UNKNOWN_ENTITY", "unknown master", "entity_id"))?;
    let mut out: BTreeMap<_, _> = parameters
        .iter()
        .map(|(k, q)| Ok((k.clone(), number(&q["value"], "parameter.value")?)))
        .collect::<Result<_>>()?;
    if let Some(id) = instance {
        let v = &d["instances"][instance_index(d, id)?];
        if v["master_id"] != master {
            return Err(Error::new(
                "UNKNOWN_ENTITY",
                "instance does not belong to this master",
                "entity_id",
            ));
        }
        for (k, q) in v["overrides"]
            .as_object()
            .ok_or_else(|| Error::new("INVALID_TYPE", "overrides must be an object", "overrides"))?
        {
            out.insert(k.clone(), number(&q["value"], "override.value")?);
        }
    }
    Ok(out)
}
pub fn check_value(variable: &Value, value: &Value, path: &str) -> Result<Value> {
    let canonical = validate_quantity(value, path, Some(s(&variable["quantity_kind"])))?;
    let n = number(&canonical["value"], path)?;
    if variable["kind"] == "integer" && n != n.round_ties_even() {
        return Err(Error::new(
            "NONINTEGER_PARAMETER",
            "this parameter requires an integer",
            path,
        ));
    }
    if n < number(&variable["lower"], path)? || n > number(&variable["upper"], path)? {
        return Err(Error::new(
            "OUT_OF_BOUNDS",
            format!(
                "{} must lie in [{}, {}] {} (inclusive)",
                s(&variable["id"]),
                variable["lower"],
                variable["upper"],
                s(&variable["canonical_unit_id"])
            ),
            path,
        )
        .related(vec![s(&variable["id"]).into()]));
    }
    Ok(canonical)
}
pub fn catalog(kind: &str) -> Result<&'static Value> {
    static C: OnceLock<Value> = OnceLock::new();
    C.get_or_init(|| serde_json::from_str(include_str!("assets/component_models.json")).unwrap())
        .get(kind)
        .ok_or_else(|| {
            Error::new(
                "UNSUPPORTED_COMPONENT_MODEL",
                "unknown compact fixture model",
                kind,
            )
        })
}
fn model_binding(model: &Value) -> Value {
    let mut out = json!({});
    for key in [
        "component_kind",
        "model_variant",
        "physical_qualified",
        "fixed_conditions",
        "note",
    ] {
        out[key] = model[key].clone();
    }
    out["geometry_scope"] = json!("reserved footprint; process polygons are separate artifacts");
    out
}
pub fn bind_component_model(
    doc: &mut Value,
    op: &Value,
    path: &str,
) -> Result<Option<(String, Vec<String>)>> {
    closed(op, path, &["op", "entity_id", "model_variant"], &[])?;
    let id = s(&op["entity_id"]);
    let kind = match id {
        "master_amplifier_placeholder" => "amplifier",
        "master_phase_cell_placeholder" => "phase_cell",
        _ => "",
    };
    if kind.is_empty() || op["model_variant"] != "ihp_sg13g2_compact_fixture" {
        return Err(Error::new(
            "UNSUPPORTED_COMPONENT_MODEL",
            "only the declared IHP compact-fixture catalog is available for these component masters",
            path,
        ));
    }
    if doc["design"]["masters"][id]["model_binding"]["model_variant"] == op["model_variant"] {
        return Ok(None);
    }
    let model = catalog(kind)?;
    doc["design"]["masters"][id]["model_binding"] = model_binding(model);
    for row in rows(&model["parameters"]) {
        let name = s(&row["parameter"]);
        let kind = s(&row["quantity_kind"]);
        doc["design"]["masters"][id]["parameters"][name] = row["default"].clone();
        doc["design"]["variables"].as_array_mut().unwrap().push(json!({"id":format!("{id}.{name}"),"kind":if row["integer"]==true{"integer"}else{"continuous"},"dimension_id":crate::units::registry()["kinds"][kind][0],"quantity_kind":kind,"canonical_unit_id":row["unit"],"lower":row["minimum"],"upper":row["maximum"],"binding":{"component_id":id,"parameter_path":name},"scope":"per_instance_design","instance_override_allowed":true,"source":"declared_native_compact_fixture_catalog","editable":true,"display":{"label":name.replace('_'," "),"unit":row["unit"],"group":id}}));
    }
    Ok(Some((id.into(), channel_ids())))
}
pub fn validate_design(d: &Value, architecture: &str, path: &str) -> Result<()> {
    closed(
        d,
        path,
        &[
            "formulation_id",
            "formulation_version",
            "architecture_kind",
            "variables",
            "masters",
            "instances",
        ],
        &[],
    )?;
    if d["architecture_kind"] != architecture {
        return Err(Error::new(
            "ARCHITECTURE_MISMATCH",
            format!(
                "design formulation belongs to {}",
                s(&d["architecture_kind"])
            ),
            format!("{path}.architecture_kind"),
        ));
    }
    let mut vars = BTreeMap::new();
    let mut bound = BTreeSet::new();
    let variables = d["variables"].as_array().ok_or_else(|| {
        Error::new(
            "INVALID_TYPE",
            "variables must be a list",
            format!("{path}.variables"),
        )
    })?;
    if variables.len() > 1024 {
        return Err(Error::new(
            "DESIGN_LIMIT",
            "at most 1024 variables",
            format!("{path}.variables"),
        ));
    }
    for (i, v) in variables.iter().enumerate() {
        let p = format!("{path}.variables[{i}]");
        closed(
            v,
            &p,
            &[
                "id",
                "kind",
                "dimension_id",
                "quantity_kind",
                "canonical_unit_id",
                "lower",
                "upper",
                "binding",
                "scope",
                "instance_override_allowed",
                "source",
                "editable",
                "display",
            ],
            &["initializer"],
        )?;
        let id = s(&v["id"]);
        if vars.insert(id, v).is_some() {
            return Err(Error::new(
                "DUPLICATE_ID",
                "variable IDs are unique",
                format!("{p}.id"),
            ));
        }
        if ![
            "shared_design",
            "per_instance_design",
            "per_instance_control",
            "environment",
        ]
        .contains(&s(&v["scope"]))
        {
            return Err(Error::new(
                "UNKNOWN_ENUM",
                "unknown parameter scope",
                format!("{p}.scope"),
            ));
        }
        if number(&v["lower"], &p)? > number(&v["upper"], &p)? {
            return Err(Error::new("OUT_OF_DOMAIN", "bounds must be ordered", &p));
        }
    }
    let masters = d["masters"].as_object().ok_or_else(|| {
        Error::new(
            "INVALID_TYPE",
            "masters must be an object",
            format!("{path}.masters"),
        )
    })?;
    for (id, m) in masters {
        let p = format!("{path}.masters.{id}");
        closed(
            m,
            &p,
            &[
                "id",
                "family_id",
                "formulation_version",
                "name",
                "realization",
                "parameters",
            ],
            &["device_status", "model_binding"],
        )?;
        if identifier(&m["id"], &format!("{p}.id"))? != id {
            return Err(Error::new(
                "INVALID_IDENTIFIER",
                "master key and id differ",
                format!("{p}.id"),
            ));
        }
        if let Some(binding) = m.get("model_binding") {
            let kind = match id.as_str() {
                "master_amplifier_placeholder" => "amplifier",
                "master_phase_cell_placeholder" => "phase_cell",
                _ => {
                    return Err(Error::new(
                        "UNSUPPORTED_COMPONENT_MODEL",
                        "this master has no native model catalog",
                        &p,
                    ));
                }
            };
            let model = catalog(kind)?;
            if *binding != model_binding(model) {
                return Err(Error::new(
                    "UNSUPPORTED_COMPONENT_MODEL",
                    "model binding must match the declared compact-fixture catalog",
                    &p,
                ));
            }
            for row in rows(&model["parameters"]) {
                let key = format!("{id}.{}", s(&row["parameter"]));
                let v = vars.get(key.as_str()).copied().unwrap_or(&Value::Null);
                if m["parameters"].get(s(&row["parameter"])).is_none()
                    || v["lower"] != row["minimum"]
                    || v["upper"] != row["maximum"]
                    || v["canonical_unit_id"] != row["unit"]
                    || v["quantity_kind"] != row["quantity_kind"]
                    || v["kind"]
                        != if row["integer"] == true {
                            "integer"
                        } else {
                            "continuous"
                        }
                {
                    return Err(Error::new(
                        "UNSUPPORTED_COMPONENT_MODEL",
                        "model parameters and bounds must retain the catalog contract",
                        &p,
                    ));
                }
            }
        }
        if m["realization"] == "device_placeholder"
            && m["device_status"]["is_actual_device"] != false
        {
            return Err(Error::new(
                "PLACEHOLDER_MISLABELLED",
                "a placeholder must state that it is not an actual device",
                format!("{p}.device_status"),
            ));
        }
        for (param, q) in m["parameters"].as_object().ok_or_else(|| {
            Error::new(
                "INVALID_TYPE",
                "parameters must be an object",
                format!("{p}.parameters"),
            )
        })? {
            let key = format!("{id}.{param}");
            let v = vars.get(key.as_str()).ok_or_else(|| {
                Error::new(
                    "UNBOUND_PARAMETER",
                    "parameter has no variable definition",
                    format!("{p}.parameters.{param}"),
                )
            })?;
            check_value(v, q, &format!("{p}.parameters.{param}"))?;
            bound.insert(key);
        }
    }
    let unbound: Vec<_> = vars
        .keys()
        .filter(|k| !bound.contains(**k))
        .copied()
        .collect();
    if !unbound.is_empty() {
        return Err(Error::new(
            "UNBOUND_PARAMETER",
            format!("variables without a master value: {}", unbound.join(", ")),
            format!("{path}.variables"),
        ));
    }
    let expected: Vec<_> = channel_ids()
        .iter()
        .flat_map(|c| INSTANCE_PREFIX.iter().map(move |(_, p)| format!("{p}{c}")))
        .collect();
    let actual: Vec<_> = rows(&d["instances"]).iter().map(|i| s(&i["id"])).collect();
    if actual != expected {
        return Err(Error::new(
            "CHANNEL_MAP_INVALID",
            "instances are the sixteen channels in stable order",
            format!("{path}.instances"),
        ));
    }
    for (i, v) in rows(&d["instances"]).iter().enumerate() {
        let p = format!("{path}.instances[{i}]");
        closed(
            v,
            &p,
            &["id", "master_id", "channel_id", "name", "overrides"],
            &[],
        )?;
        let master = s(&v["master_id"]);
        let channel = s(&v["channel_id"]);
        let prefix = INSTANCE_PREFIX
            .iter()
            .find(|(m, _)| *m == master)
            .map(|(_, p)| *p)
            .unwrap_or("");
        if prefix.is_empty()
            || v["id"] != format!("{prefix}{channel}")
            || !channel_ids().contains(&channel.into())
        {
            return Err(Error::new(
                "CHANNEL_MAP_INVALID",
                "instance, master and channel disagree",
                &p,
            ));
        }
        if s(&v["name"]).trim().is_empty() {
            return Err(Error::new(
                "INVALID_TYPE",
                "name is a non-empty string",
                format!("{p}.name"),
            ));
        }
        for (param, q) in v["overrides"].as_object().ok_or_else(|| {
            Error::new(
                "INVALID_TYPE",
                "overrides must be an object",
                format!("{p}.overrides"),
            )
        })? {
            let key = format!("{master}.{param}");
            let variable = vars.get(key.as_str()).ok_or_else(|| {
                Error::new(
                    "UNKNOWN_PARAMETER",
                    "override names an unknown parameter",
                    format!("{p}.overrides.{param}"),
                )
            })?;
            if variable["instance_override_allowed"] != true {
                return Err(Error::new(
                    "INSTANCE_OVERRIDE_NOT_ALLOWED",
                    format!("{key} is a shared design parameter"),
                    format!("{p}.overrides.{param}"),
                ));
            }
            check_value(variable, q, &format!("{p}.overrides.{param}"))?;
        }
    }
    Ok(())
}
