use super::{admission::id, rows, text};
use crate::model::Result;
use serde_json::{Value, json};
fn finite(v: &Value) -> bool {
    v.as_f64().is_some_and(f64::is_finite)
}
fn fields(v: &Value, keys: &[&str]) -> Result<()> {
    let m = v.as_object().ok_or("Expected an object")?;
    if m.keys().any(|k| !keys.contains(&k.as_str())) {
        return Err("Unsupported technology fields".into());
    }
    Ok(())
}
pub fn material(v: &Value) -> Result<()> {
    fields(
        v,
        &[
            "kind",
            "model",
            "label",
            "provenance",
            "validity",
            "relative_permittivity",
            "conductivity_s_per_m",
            "loss_tangent",
        ],
    )?;
    for k in ["label", "provenance", "validity"] {
        let s = text(&v[k]);
        if s.is_empty() || s.len() > 200 || s.trim() != s {
            return Err(
                "Material labels/provenance must be trimmed text of 1–200 characters".into(),
            );
        }
    }
    match (text(&v["kind"]), text(&v["model"])) {
        ("conductor", "finite_conductivity") => {
            if !finite(&v["conductivity_s_per_m"])
                || v["conductivity_s_per_m"].as_f64().unwrap() <= 0.
                || v.get("relative_permittivity").is_some()
                || v.get("loss_tangent").is_some()
            {
                return Err("Finite conductor needs positive conductivity only".into());
            }
        }
        ("dielectric", "constant_complex") => {
            if !finite(&v["relative_permittivity"])
                || v["relative_permittivity"].as_f64().unwrap() < 1.
            {
                return Err("Dielectric relative permittivity must be at least one".into());
            }
            for k in ["conductivity_s_per_m", "loss_tangent"] {
                if v.get(k).is_some() && (!finite(&v[k]) || v[k].as_f64().unwrap() < 0.) {
                    return Err("Dielectric loss must be finite and nonnegative".into());
                }
            }
        }
        _ => return Err("Unsupported material model".into()),
    }
    Ok(())
}
pub fn projection(v: &Value) -> Result<Value> {
    let materials = v["materials"]
        .as_object()
        .filter(|m| !m.is_empty() && m.len() <= 64)
        .ok_or("Technology needs 1–64 materials")?;
    for (k, m) in materials {
        if !id(k) {
            return Err("Invalid material identity".into());
        }
        material(m)?;
    }
    let grid = v["fabrication_grid_m"]
        .as_f64()
        .filter(|n| *n > 0. && n.is_finite())
        .ok_or("Invalid fabrication grid")?;
    let layers = v["layers"]
        .as_array()
        .filter(|a| !a.is_empty() && a.len() <= 64)
        .ok_or("Technology needs 1–64 layers")?;
    let mut seen = std::collections::BTreeSet::new();
    let mut projected = vec![];
    for l in layers {
        let key = text(&l["layer_id"]);
        let m = materials
            .get(text(&l["material_ref"]))
            .ok_or("Unknown layer material")?;
        if !id(key)
            || !seen.insert(key)
            || m["kind"] != l["kind"]
            || !finite(&l["thickness_m"])
            || l["thickness_m"].as_f64().unwrap() <= 0.
            || !finite(&l["z_bottom_m"])
            || !l["provenance"].is_string()
        {
            return Err("Layer thickness, kind or ownership is invalid".into());
        }
        projected.push(json!({"layer_id":l["layer_id"],"kind":l["kind"],"material_ref":l["material_ref"],"thickness_m":l["thickness_m"],"z_bottom_m":l["z_bottom_m"],"provenance":l["provenance"]}));
    }
    let editable = v["editable"].as_bool().unwrap_or(
        v["development_label"]["technology_kind"] == "development_fixture"
            && v["development_label"]["process_qualified"] == false
            && v["development_label"]["fabrication_claim_allowed"] == false,
    );
    Ok(
        json!({"materials":materials,"layers":projected,"fabrication_grid_m":grid,"editable":editable}),
    )
}
pub fn validate_operation(v: &Value) -> Result<()> {
    let op = text(&v["op"]);
    let keys = match op {
        "create_development_material" | "update_development_material" => {
            vec!["op", "material_id", "material"]
        }
        "assign_layer_material" => vec!["op", "layer_id", "material_id"],
        "set_layer_thickness" => vec!["op", "layer_id", "thickness_m"],
        _ => return Err("Unsupported technology operation".into()),
    };
    fields(v, &keys)?;
    if v.as_object().unwrap().len() != keys.len() {
        return Err("Incomplete technology operation".into());
    }
    if let Some(m) = v.get("material") {
        if !id(text(&v["material_id"])) {
            return Err("Invalid material ID".into());
        }
        material(m)?;
        if m["provenance"] != "user_defined_development"
            || m["validity"] != "user_defined_unqualified_constant_model"
        {
            return Err("Edited materials require user-defined unqualified provenance".into());
        }
    } else {
        if !id(text(&v["layer_id"])) {
            return Err("Invalid layer ID".into());
        }
        if op == "assign_layer_material" && !id(text(&v["material_id"])) {
            return Err("Invalid assigned material ID".into());
        }
        if op == "set_layer_thickness"
            && (!finite(&v["thickness_m"]) || v["thickness_m"].as_f64().unwrap() <= 0.)
        {
            return Err("Layer thickness must be positive and finite".into());
        }
    }
    Ok(())
}
pub fn preview(source: &Value, operations: &[Value]) -> Result<Value> {
    let mut out = projection(source)?;
    if out["editable"] != true && !operations.is_empty() {
        return Err("Only unqualified development technology may be edited".into());
    }
    for op in operations {
        validate_operation(op)?;
        if let Some(m) = op.get("material") {
            let key = text(&op["material_id"]);
            let old = out["materials"].get(key);
            if op["op"] == "create_development_material" {
                if old.is_some() || out["materials"].as_object().unwrap().len() >= 64 {
                    return Err(
                        "Create needs a new material identity within the 64-material limit".into(),
                    );
                }
            } else {
                let old = old.ok_or("Update needs an existing material")?;
                if old["kind"] != m["kind"]
                    || old["model"] != m["model"]
                    || !["development_assumption", "user_defined_development"]
                        .contains(&text(&old["provenance"]))
                {
                    return Err("Preserve material kind/model and process authority".into());
                }
            }
            out["materials"][key] = m.clone();
        } else {
            let index = rows(&out, "layers")
                .iter()
                .position(|l| l["layer_id"] == op["layer_id"])
                .ok_or("Unknown technology layer")?;
            if !["development_assumption", "user_defined_development"]
                .contains(&text(&out["layers"][index]["provenance"]))
            {
                return Err("Process-owned layers are read-only".into());
            }
            if op["op"] == "assign_layer_material" {
                let material = &out["materials"][text(&op["material_id"])];
                if material["kind"].is_null() || material["kind"] != out["layers"][index]["kind"] {
                    return Err("Assign an existing material of the same layer kind".into());
                }
                out["layers"][index]["material_ref"] = op["material_id"].clone();
            } else {
                let grid = out["fabrication_grid_m"].as_f64().unwrap();
                let units = op["thickness_m"].as_f64().unwrap() / grid;
                if units.round() < 1.
                    || units.round() > 9_007_199_254_740_991.
                    || (units - units.round()).abs() > 1e-6
                {
                    return Err(
                        "Thickness must align to the fabrication grid and span at least one cell"
                            .into(),
                    );
                }
                out["layers"][index]["thickness_m"] = json!(units.round() * grid);
                let mut z = (out["layers"][0]["z_bottom_m"].as_f64().unwrap() / grid).round();
                for l in out["layers"].as_array_mut().unwrap() {
                    l["z_bottom_m"] = json!(z * grid);
                    z += (l["thickness_m"].as_f64().unwrap() / grid).round();
                    if z.abs() > 9_007_199_254_740_991. {
                        return Err("Stack exceeds exact grid range".into());
                    }
                }
            }
            out["layers"][index]["provenance"] = json!("user_defined_development");
        }
    }
    Ok(out)
}
pub fn summary(op: &Value) -> String {
    if let Some(m) = op.get("material") {
        if m["kind"] == "conductor" {
            format!("conductivity {} S/m", m["conductivity_s_per_m"])
        } else {
            format!(
                "relative permittivity {}; loss tangent {}; conductivity {} S/m",
                m["relative_permittivity"],
                m.get("loss_tangent").unwrap_or(&json!(0)),
                m.get("conductivity_s_per_m").unwrap_or(&json!(0))
            )
        }
    } else if op["op"] == "assign_layer_material" {
        text(&op["material_id"]).into()
    } else {
        format!("{} m", op["thickness_m"])
    }
}
