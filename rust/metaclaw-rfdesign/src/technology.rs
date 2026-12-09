//! Development stack edits preserve integer fabrication coordinates and provenance.
use crate::records::*;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
pub const OPERATIONS: [&str; 4] = [
    "create_development_material",
    "update_development_material",
    "assign_layer_material",
    "set_layer_thickness",
];
pub const USER_PROVENANCE: &str = "user_defined_development";
pub fn to_grid(value_m: f64, grid_m: f64) -> i64 {
    (value_m / grid_m).round() as i64
}
pub fn grid_units(v: &Value, grid: f64, path: &str) -> Result<i64> {
    let n = number(v, path)? / grid;
    if !n.is_finite() || n.abs() > 9_007_199_254_740_991. || (n - n.round_ties_even()).abs() > 1e-6
    {
        return Err(Error::new(
            "STACK_INVALID",
            "layer dimensions must align to the fabrication grid within exact integer range",
            path,
        ));
    }
    Ok(n.round_ties_even() as i64)
}
pub fn layer_z_grid(t: &Value) -> Result<BTreeMap<String, [i64; 2]>> {
    let g = number(&t["fabrication_grid_m"], "technology.fabrication_grid_m")?;
    rows(&t["layers"])
        .iter()
        .map(|l| {
            Ok((
                s(&l["layer_id"]).into(),
                [
                    to_grid(number(&l["z_bottom_m"], "layer.z_bottom_m")?, g),
                    to_grid(
                        number(&l["z_bottom_m"], "layer.z_bottom_m")?
                            + number(&l["thickness_m"], "layer.thickness_m")?,
                        g,
                    ),
                ],
            ))
        })
        .collect()
}
pub fn validate_material(v: &Value, path: &str) -> Result<()> {
    closed(
        v,
        path,
        &["kind", "model", "label", "provenance", "validity"],
        &[
            "relative_permittivity",
            "conductivity_s_per_m",
            "loss_tangent",
        ],
    )?;
    for field in ["label", "provenance", "validity"] {
        let text = s(&v[field]);
        if text.is_empty() || text.trim() != text || text.chars().count() > 200 {
            return Err(Error::new(
                "INVALID_MATERIAL",
                format!("{field} must be a trimmed string of 1..200 characters"),
                format!("{path}.{field}"),
            ));
        }
    }
    match (s(&v["kind"]), s(&v["model"])) {
        ("conductor", "finite_conductivity") => {
            if v.get("relative_permittivity").is_some()
                || v.get("loss_tangent").is_some()
                || v.get("conductivity_s_per_m").is_none()
            {
                return Err(Error::new(
                    "INVALID_MATERIAL",
                    "finite conductor requires conductivity only",
                    path,
                ));
            }
            if number(
                &v["conductivity_s_per_m"],
                &format!("{path}.conductivity_s_per_m"),
            )? <= 0.
            {
                return Err(Error::new(
                    "INVALID_MATERIAL",
                    "conductor conductivity must be positive",
                    format!("{path}.conductivity_s_per_m"),
                ));
            }
        }
        ("dielectric", "constant_complex") => {
            if v.get("relative_permittivity").is_none()
                || number(
                    &v["relative_permittivity"],
                    &format!("{path}.relative_permittivity"),
                )? < 1.
            {
                return Err(Error::new(
                    "INVALID_MATERIAL",
                    "constant dielectric requires relative permittivity >= 1",
                    path,
                ));
            }
            for field in ["conductivity_s_per_m", "loss_tangent"] {
                if let Some(n) = v.get(field)
                    && number(n, &format!("{path}.{field}"))? < 0.
                {
                    return Err(Error::new(
                        "INVALID_MATERIAL",
                        "passive dielectric loss must be nonnegative",
                        format!("{path}.{field}"),
                    ));
                }
            }
        }
        _ => {
            return Err(Error::new(
                "UNSUPPORTED_MATERIAL",
                "only finite-conductivity conductors and constant-complex dielectrics are supported",
                path,
            ));
        }
    }
    Ok(())
}
pub fn validate_technology(v: &Value, architecture: &str, path: &str) -> Result<()> {
    closed(
        v,
        path,
        &[
            "schema",
            "technology_id",
            "technology_version",
            "architecture",
            "integration_kind",
            "development_label",
            "fabrication_grid_m",
            "fabrication_grid_note",
            "bodies",
            "layers",
            "materials",
            "radiator_layer_id",
            "vertical_connections",
            "omitted_physical_features",
            "device_masters",
            "device_master_status",
            "rule_decks",
            "rule_deck_status",
            "corners",
            "model_resolver_status",
        ],
        &[],
    )?;
    if v["schema"] != "metahz.rfdesign-technology-manifest/v1" {
        return Err(Error::new(
            "UNSUPPORTED_SCHEMA",
            "unsupported technology schema",
            format!("{path}.schema"),
        ));
    }
    if v["architecture"] != architecture {
        return Err(Error::new(
            "ARCHITECTURE_MISMATCH",
            format!(
                "technology manifest belongs to {}, design is {architecture}",
                s(&v["architecture"])
            ),
            format!("{path}.architecture"),
        ));
    }
    let grid = number(
        &v["fabrication_grid_m"],
        &format!("{path}.fabrication_grid_m"),
    )?;
    if grid <= 0. {
        return Err(Error::new(
            "OUT_OF_DOMAIN",
            "grid quantum must be positive",
            format!("{path}.fabrication_grid_m"),
        ));
    }
    let materials = v["materials"]
        .as_object()
        .filter(|m| !m.is_empty() && m.len() <= 64)
        .ok_or_else(|| {
            Error::new(
                "INVALID_MATERIAL",
                "technology requires 1..64 named materials",
                format!("{path}.materials"),
            )
        })?;
    for (id, m) in materials {
        identifier(&json!(id), &format!("{path}.materials"))?;
        validate_material(m, &format!("{path}.materials.{id}"))?;
    }
    let bodies: BTreeSet<_> = rows(&v["bodies"])
        .iter()
        .map(|r| s(&r["body_id"]))
        .collect();
    let mut seen = BTreeSet::new();
    let mut top: Option<f64> = None;
    let layers = v["layers"].as_array().ok_or_else(|| {
        Error::new(
            "INVALID_TYPE",
            "layers must be a list",
            format!("{path}.layers"),
        )
    })?;
    if layers.len() > 64 {
        return Err(Error::new(
            "STACK_INVALID",
            "at most 64 layers are supported",
            format!("{path}.layers"),
        ));
    }
    for (i, l) in layers.iter().enumerate() {
        let p = format!("{path}.layers[{i}]");
        closed(
            l,
            &p,
            &[
                "layer_id",
                "body_id",
                "kind",
                "z_bottom_m",
                "thickness_m",
                "material_ref",
                "mask_mapping",
                "allowed_geometry_kinds",
                "provenance",
            ],
            &[],
        )?;
        let id = identifier(&l["layer_id"], &format!("{p}.layer_id"))?;
        if !seen.insert(id) {
            return Err(Error::new(
                "DUPLICATE_ID",
                "layer IDs are unique",
                format!("{p}.layer_id"),
            ));
        }
        if !bodies.contains(s(&l["body_id"])) {
            return Err(Error::new(
                "UNKNOWN_REFERENCE",
                "layer body is not declared",
                format!("{p}.body_id"),
            ));
        }
        let thickness = number(&l["thickness_m"], &format!("{p}.thickness_m"))?;
        if thickness <= 0. {
            return Err(Error::new(
                "STACK_INVALID",
                "layer thickness must be positive",
                format!("{p}.thickness_m"),
            ));
        }
        grid_units(&l["thickness_m"], grid, &format!("{p}.thickness_m"))?;
        grid_units(&l["z_bottom_m"], grid, &format!("{p}.z_bottom_m"))?;
        let material = materials.get(s(&l["material_ref"])).ok_or_else(|| {
            Error::new(
                "MATERIAL_MISSING",
                "layer material is not assigned",
                format!("{p}.material_ref"),
            )
        })?;
        if material["kind"] != l["kind"] {
            return Err(Error::new(
                "STACK_INVALID",
                "layer kind and material kind disagree",
                &p,
            ));
        }
        let z = number(&l["z_bottom_m"], &format!("{p}.z_bottom_m"))?;
        if top.is_some_and(|t| (z - t).abs() > grid / 2.) {
            return Err(Error::new(
                "STACK_INVALID",
                "layers must stack without gaps or overlap",
                &p,
            ));
        }
        top = Some(z + thickness);
    }
    let radiator = layers
        .iter()
        .find(|l| l["layer_id"] == v["radiator_layer_id"] && l["kind"] == "conductor")
        .ok_or_else(|| {
            Error::new(
                "UNKNOWN_REFERENCE",
                "radiator layer must be a declared conductor layer",
                format!("{path}.radiator_layer_id"),
            )
        })?;
    let body = if architecture == "monolithic_on_die" {
        "die"
    } else {
        "package"
    };
    if radiator["body_id"] != body {
        return Err(Error::new(
            "ARCHITECTURE_MISMATCH",
            format!(
                "{architecture} places radiators on the {body}, not on {} layers",
                s(&radiator["body_id"])
            ),
            format!("{path}.radiator_layer_id"),
        ));
    }
    if rows(&v["bodies"])
        .iter()
        .filter(|b| b["active"] == true)
        .count()
        != 1
    {
        return Err(Error::new(
            "ARCHITECTURE_MISMATCH",
            "exactly one active die is allowed",
            format!("{path}.bodies"),
        ));
    }
    Ok(())
}
pub fn apply_technology_operation(
    doc: &mut Value,
    op: &Value,
    path: &str,
) -> Result<Option<(String, Vec<String>)>> {
    let t = &mut doc["technology"];
    let label = &t["development_label"];
    if label["technology_kind"] != "development_fixture"
        || label["process_qualified"] != false
        || label["fabrication_claim_allowed"] != false
    {
        return Err(Error::new(
            "TECHNOLOGY_READ_ONLY",
            "only unqualified development stacks can be edited",
            path,
        ));
    }
    let kind = s(&op["op"]);
    if OPERATIONS[..2].contains(&kind) {
        closed(op, path, &["op", "material_id", "material"], &[])?;
        let id = identifier(&op["material_id"], &format!("{path}.material_id"))?;
        let m = &op["material"];
        validate_material(m, &format!("{path}.material"))?;
        if m["provenance"] != USER_PROVENANCE
            || m["validity"] != "user_defined_unqualified_constant_model"
        {
            return Err(Error::new(
                "INVALID_MATERIAL",
                "edits must retain explicit user-defined unqualified provenance",
                format!("{path}.material"),
            ));
        }
        let old = t["materials"].get(id);
        if kind == OPERATIONS[0] {
            if old.is_some() || t["materials"].as_object().unwrap().len() >= 64 {
                return Err(Error::new(
                    if old.is_some() {
                        "DUPLICATE_ID"
                    } else {
                        "MATERIAL_LIMIT"
                    },
                    "new material ID must be unique; at most 64 materials are supported",
                    format!("{path}.material_id"),
                ));
            }
        } else {
            let old = old.ok_or_else(|| {
                Error::new(
                    "UNKNOWN_REFERENCE",
                    "material does not exist",
                    format!("{path}.material_id"),
                )
            })?;
            if old["kind"] != m["kind"] || old["model"] != m["model"] {
                return Err(Error::new(
                    "INVALID_MATERIAL",
                    "editing a material cannot change its kind or constitutive model",
                    format!("{path}.material"),
                ));
            }
            if !["development_assumption", USER_PROVENANCE].contains(&s(&old["provenance"])) {
                return Err(Error::new(
                    "TECHNOLOGY_READ_ONLY",
                    "process-owned material provenance cannot be overwritten",
                    path,
                ));
            }
            if old == m {
                return Ok(None);
            }
        }
        t["materials"][id] = m.clone();
        return Ok(Some((
            format!("material.{id}"),
            crate::design::channel_ids(),
        )));
    }
    closed(
        op,
        path,
        if kind == OPERATIONS[2] {
            &["op", "layer_id", "material_id"]
        } else {
            &["op", "layer_id", "thickness_m"]
        },
        &[],
    )?;
    let i = rows(&t["layers"])
        .iter()
        .position(|l| l["layer_id"] == op["layer_id"])
        .ok_or_else(|| {
            Error::new(
                "UNKNOWN_REFERENCE",
                "layer does not exist",
                format!("{path}.layer_id"),
            )
        })?;
    if !["development_assumption", USER_PROVENANCE].contains(&s(&t["layers"][i]["provenance"])) {
        return Err(Error::new(
            "TECHNOLOGY_READ_ONLY",
            "process-owned layers cannot be overwritten",
            path,
        ));
    }
    if kind == OPERATIONS[2] {
        let m = &t["materials"][s(&op["material_id"])];
        if m.is_null() || m["kind"] != t["layers"][i]["kind"] {
            return Err(Error::new(
                "INVALID_MATERIAL",
                "layer requires an existing material of the same kind",
                format!("{path}.material_id"),
            ));
        }
        if t["layers"][i]["material_ref"] == op["material_id"] {
            return Ok(None);
        }
        t["layers"][i]["material_ref"] = op["material_id"].clone();
    } else {
        let grid = number(&t["fabrication_grid_m"], "technology.fabrication_grid_m")?;
        let units = grid_units(&op["thickness_m"], grid, &format!("{path}.thickness_m"))?;
        if units <= 0 {
            return Err(Error::new(
                "STACK_INVALID",
                "thickness must span at least one fabrication cell",
                format!("{path}.thickness_m"),
            ));
        }
        if grid_units(&t["layers"][i]["thickness_m"], grid, path)? == units {
            return Ok(None);
        }
        t["layers"][i]["thickness_m"] = json!(units as f64 * grid);
        let mut z = grid_units(&t["layers"][0]["z_bottom_m"], grid, path)?;
        for l in t["layers"].as_array_mut().unwrap() {
            l["z_bottom_m"] = json!(z as f64 * grid);
            z += grid_units(&l["thickness_m"], grid, path)?;
            if z.abs() > 9_007_199_254_740_991 {
                return Err(Error::new(
                    "STACK_INVALID",
                    "stack exceeds exact integer grid range",
                    path,
                ));
            }
        }
    }
    t["layers"][i]["provenance"] = json!(USER_PROVENANCE);
    Ok(Some((
        format!("layer.{}", s(&t["layers"][i]["layer_id"])),
        crate::design::channel_ids(),
    )))
}
