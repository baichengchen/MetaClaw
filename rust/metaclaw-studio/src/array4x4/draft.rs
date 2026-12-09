use super::{Work, rows, technology, text};
use crate::model::{Result, same_data};
use serde_json::{Value, json};
#[derive(Clone, Debug)]
pub struct Parameter {
    pub name: String,
    pub label: String,
    pub value: Value,
    pub master: Value,
    pub editable: bool,
    pub overridden: bool,
    pub minimum: Option<f64>,
    pub maximum: Option<f64>,
    pub factor: f64,
    pub unit: String,
}
pub fn parameters(w: &Work, scope: &str, entity: &str) -> Result<Vec<Parameter>> {
    if scope == "requirement" {
        let r = rows(&w.project()["system_spec"], "requirements")
            .iter()
            .find(|r| r["id"] == entity)
            .ok_or("Unknown requirement")?;
        if !r["target"].is_object() || r["comparator"] == "between" {
            return Ok(vec![]);
        }
        super::admission::quantity(&r["target"])?;
        let (factor, unit) = if r["target"]["unit"] == "rad" {
            (std::f64::consts::PI / 180., "°")
        } else {
            (1., text(&r["target"]["unit"]))
        };
        return Ok(vec![Parameter {
            name: "target".into(),
            label: text(&r["metric"]).into(),
            value: r["target"].clone(),
            master: Value::Null,
            editable: r["origin"] != "user",
            overridden: false,
            minimum: None,
            maximum: None,
            factor,
            unit: unit.into(),
        }]);
    }
    if scope == "system" {
        if entity != "system_spec.frequency" {
            return Err("Unknown system setting".into());
        }
        let f = &w.project()["system_spec"]["frequency"];
        return ["band_low", "band_high"]
            .into_iter()
            .enumerate()
            .map(|(i, name)| {
                let value = f["intervals_hz"][0][i]
                    .as_f64()
                    .filter(|n| n.is_finite())
                    .ok_or("Missing canonical frequency interval")?;
                Ok(Parameter {
                    name: name.into(),
                    label: if i == 0 {
                        "Band lower endpoint"
                    } else {
                        "Band upper endpoint"
                    }
                    .into(),
                    value: json!({"value":value,"unit":"Hz","quantity_kind":"frequency"}),
                    master: Value::Null,
                    editable: f["band_origin"] != "user",
                    overridden: false,
                    minimum: None,
                    maximum: None,
                    factor: 1e9,
                    unit: "GHz".into(),
                })
            })
            .collect();
    }
    let d = &w.project()["design"];
    let (master, instance) = if scope == "master" {
        (entity, None)
    } else if scope == "instance" {
        let i = rows(d, "instances")
            .iter()
            .find(|i| i["id"] == entity)
            .ok_or("Select a canonical component instance")?;
        (text(&i["master_id"]), Some(i))
    } else {
        return Err("Parameter scope must be master or instance".into());
    };
    let m = d["masters"].get(master).ok_or("Unknown parameter master")?;
    let values = m["parameters"]
        .as_object()
        .ok_or("Master parameters missing")?;
    Ok(values
        .iter()
        .map(|(name, master_value)| {
            let v = rows(d, "variables")
                .iter()
                .find(|v| v["id"] == format!("{master}.{name}"))
                .unwrap_or(&Value::Null);
            let over = instance.and_then(|i| i["overrides"].get(name));
            let unit = text(&v["display"]["unit"]);
            let (unit, factor) = match unit {
                "mm" => ("mm", 1e-3),
                "um" | "µm" => ("µm", 1e-6),
                _ => (text(&master_value["unit"]), 1.),
            };
            Parameter {
                name: name.clone(),
                label: v["display"]["label"].as_str().unwrap_or(name).into(),
                value: over.unwrap_or(master_value).clone(),
                master: master_value.clone(),
                editable: v["editable"] == true
                    && (scope == "master" || v["instance_override_allowed"] == true),
                overridden: over.is_some(),
                minimum: v["lower"].as_f64(),
                maximum: v["upper"].as_f64(),
                factor,
                unit: unit.into(),
            }
        })
        .collect())
}
fn current(w: &Work) -> Result<()> {
    if w.draft
        .as_ref()
        .is_some_and(|d| d["base_revision_id"] != w.revision())
    {
        Err("Draft belongs to another revision; retained unchanged".into())
    } else {
        Ok(())
    }
}
pub fn stage_parameter(
    w: &Work,
    scope: &str,
    entity: &str,
    name: &str,
    raw: &str,
    clear: bool,
) -> Result<Option<Value>> {
    stage_value(w, scope, entity, name, raw, clear, None)
}
pub fn stage_requirement(
    w: &Work,
    entity: &str,
    raw: &str,
    rationale: &str,
) -> Result<Option<Value>> {
    stage_value(
        w,
        "requirement",
        entity,
        "target",
        raw,
        false,
        Some(rationale),
    )
}
fn stage_value(
    w: &Work,
    scope: &str,
    entity: &str,
    name: &str,
    raw: &str,
    clear: bool,
    rationale: Option<&str>,
) -> Result<Option<Value>> {
    current(w)?;
    let rationale = if scope == "requirement" {
        let r = rationale
            .map(str::trim)
            .filter(|r| !r.is_empty() && r.len() <= 4000)
            .ok_or("A requirement change needs a nonempty rationale of at most 4000 characters")?;
        Some(r)
    } else {
        None
    };
    let p = parameters(w, scope, entity)?
        .into_iter()
        .find(|p| p.name == name)
        .ok_or("Unknown parameter")?;
    if !p.editable {
        return Err("This parameter is read-only at the selected scope".into());
    }
    let value = if clear {
        if scope != "instance" || !p.overridden {
            return Err("No existing instance override to clear".into());
        }
        Value::Null
    } else {
        let n = raw
            .trim()
            .parse::<f64>()
            .ok()
            .filter(|n| n.is_finite())
            .ok_or("Enter a finite numeric value; text draft retained")?
            * p.factor;
        let n = format!("{n:.11e}")
            .parse::<f64>()
            .map_err(|_| "Invalid dimensional value")?;
        if !n.is_finite() || p.minimum.is_some_and(|v| n < v) || p.maximum.is_some_and(|v| n > v) {
            return Err(format!(
                "{} is outside the recorded dimensional domain",
                p.label
            ));
        }
        let mut v = p.value.clone();
        v["value"] = json!(n);
        v
    };
    let mut d = w
        .draft
        .clone()
        .unwrap_or(json!({"base_revision_id":w.revision(),"edits":[]}));
    let e = d["edits"].as_array_mut().unwrap();
    e.retain(|e| !(e["scope"] == scope && e["entity_id"] == entity && e["parameter"] == name));
    if !same_data(&value, &p.value) {
        let mut edit = json!({"entity_id":entity,"scope":scope,"parameter":name,"value":value,"committed_value":p.value});
        if let Some(rationale) = rationale {
            edit["rationale"] = json!(rationale);
            edit["committed_rationale"] = rows(&w.project()["system_spec"], "requirements")
                .iter()
                .find(|r| r["id"] == entity)
                .unwrap()["rationale"]
                .clone();
        }
        e.push(edit);
    }
    let empty = e.is_empty();
    let band = e.iter().any(|e| e["scope"] == "system");
    if band {
        if d.get("band_context").is_none() {
            d["band_context"] = band_context(w);
        }
    } else {
        d.as_object_mut().unwrap().remove("band_context");
    }
    if empty { Ok(None) } else { Ok(Some(d)) }
}
fn band_context(w: &Work) -> Value {
    let f = &w.project()["system_spec"]["frequency"];
    json!({"interval_hz":f["intervals_hz"][0],"samples_hz":f["initial_samples_hz"]})
}
pub fn stage_technology(w: &Work, op: Value) -> Result<Value> {
    current(w)?;
    technology::validate_operation(&op)?;
    let entity = op.get("layer_id").unwrap_or(&op["material_id"]);
    let mut d = w
        .draft
        .clone()
        .unwrap_or(json!({"base_revision_id":w.revision(),"edits":[]}));
    if d.get("technology_context").is_none() {
        d["technology_context"] = technology::projection(&w.project()["technology"])?;
    }
    let edits = d["edits"].as_array_mut().unwrap();
    edits.retain(|e| {
        !(e["scope"] == "technology" && e["entity_id"] == *entity && e["parameter"] == op["op"])
    });
    edits.push(json!({"scope":"technology","entity_id":entity,"parameter":op["op"],"value":technology::summary(&op),"committed_value":if op["op"]=="create_development_material"{"not created"}else{"current revision"},"technology_operation":op}));
    technology::preview(&d["technology_context"], &technology_operations(&d))?;
    Ok(d)
}
fn technology_operations(d: &Value) -> Vec<Value> {
    rows(d, "edits")
        .iter()
        .filter(|e| e["scope"] == "technology")
        .map(|e| e["technology_operation"].clone())
        .collect()
}
pub fn validate(w: &Work, d: Option<&Value>) -> Result<()> {
    let Some(d) = d else { return Ok(()) };
    if d["base_revision_id"] != w.revision()
        || rows(d, "edits").is_empty()
        || rows(d, "edits").len() > 512
    {
        return Err("Array draft needs 1–512 edits bound to the exact recorded revision".into());
    }
    let mut keys = std::collections::BTreeSet::new();
    for e in rows(d, "edits") {
        let scope = text(&e["scope"]);
        if !keys.insert((scope, text(&e["entity_id"]), text(&e["parameter"]))) {
            return Err("Repeated draft operation".into());
        }
        if scope == "technology" {
            technology::validate_operation(&e["technology_operation"])?;
            if e["parameter"] != e["technology_operation"]["op"]
                || e["entity_id"]
                    != *e["technology_operation"]
                        .get("layer_id")
                        .unwrap_or(&e["technology_operation"]["material_id"])
            {
                return Err("Technology draft owner differs".into());
            }
            continue;
        }
        let p = parameters(w, scope, text(&e["entity_id"]))?
            .into_iter()
            .find(|p| p.name == text(&e["parameter"]))
            .ok_or("Draft parameter missing")?;
        if !p.editable || !same_data(&p.value, &e["committed_value"]) {
            return Err("Draft committed parameter differs from its source revision".into());
        }
        if scope == "requirement" {
            let r = rows(&w.project()["system_spec"], "requirements")
                .iter()
                .find(|r| r["id"] == e["entity_id"])
                .unwrap();
            if text(&e["rationale"]).trim().is_empty()
                || text(&e["rationale"]).len() > 4000
                || e["committed_rationale"] != r["rationale"]
            {
                return Err("Requirement draft needs its original rationale and a bounded explanation of the change".into());
            }
        }
        if e["value"].is_null() {
            if scope != "instance" || !p.overridden {
                return Err("Invalid override clearing draft".into());
            }
        } else {
            let n = super::admission::quantity(&e["value"])?;
            if e["value"]["unit"] != p.value["unit"]
                || e["value"]["quantity_kind"] != p.value["quantity_kind"]
                || p.minimum.is_some_and(|v| n < v)
                || p.maximum.is_some_and(|v| n > v)
            {
                return Err("Draft quantity unit or domain differs".into());
            }
        }
    }
    if rows(d, "edits").iter().any(|e| e["scope"] == "system")
        && !same_data(&d["band_context"], &band_context(w))
    {
        return Err("Band draft has a different original interval or sample binding".into());
    }
    let ops = technology_operations(d);
    if !ops.is_empty() {
        if !same_data(
            &d["technology_context"],
            &technology::projection(&w.project()["technology"])?,
        ) {
            return Err("Technology draft has a different original revision binding".into());
        }
        technology::preview(&d["technology_context"], &ops)?;
    }
    Ok(())
}
pub fn transaction(w: &Work, key: &str) -> Result<Value> {
    validate(w, w.draft.as_ref())?;
    let d = w.draft.as_ref().ok_or("No staged array edits to export")?;
    if key.is_empty() || key.len() > 200 {
        return Err("A bounded stable transaction identity is required".into());
    }
    let mut ops:Vec<Value>=rows(d,"edits").iter().filter(|e|e["scope"]!="system").map(|e|match text(&e["scope"]) {"requirement"=>json!({"op":"set_requirement_target","requirement_id":e["entity_id"],"target":e["value"],"rationale":text(&e["rationale"]).trim()}),"technology"=>e["technology_operation"].clone(),_ if e["value"].is_null()=>json!({"op":"clear_instance_override","entity_id":e["entity_id"],"parameter":e["parameter"]}),_=>json!({"op":"set_parameter","scope":e["scope"],"entity_id":e["entity_id"],"parameter":e["parameter"],"value":{"value":e["value"]["value"],"unit":e["value"]["unit"]}})}).collect();
    if rows(d, "edits").iter().any(|e| e["scope"] == "system") {
        let mut interval = [
            d["band_context"]["interval_hz"][0]
                .as_f64()
                .ok_or("Missing band lower endpoint")?,
            d["band_context"]["interval_hz"][1]
                .as_f64()
                .ok_or("Missing band upper endpoint")?,
        ];
        for e in rows(d, "edits").iter().filter(|e| e["scope"] == "system") {
            interval[if e["parameter"] == "band_low" { 0 } else { 1 }] =
                super::admission::quantity(&e["value"])?;
        }
        if !(0. < interval[0] && interval[0] < interval[1]) {
            return Err("Band endpoints must be positive and strictly ordered".into());
        }
        let samples: Vec<_> = (0..4)
            .map(|n| interval[0] + (interval[1] - interval[0]) * n as f64 / 4.)
            .chain([interval[1]])
            .collect();
        ops.push(json!({"op":"set_band","interval_hz":interval,"samples_hz":samples}));
    }
    Ok(json!({"expected_revision_id":w.revision(),"idempotency_key":key,"operations":ops}))
}
