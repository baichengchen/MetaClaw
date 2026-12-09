//! Bounded structural admission of the canonical record, with whole ownership
//! checks. This is not history replay, geometry regeneration or RF validation.
use super::{MAX_BUNDLE, rows, text};
use crate::model::{Result, same_data};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
pub fn id(v: &str) -> bool {
    !v.is_empty()
        && v.len() <= 120
        && v.as_bytes()[0].is_ascii_alphabetic()
        && v.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_.:-".contains(&b))
}
fn required_id(v: &Value, what: &str) -> Result<String> {
    let s = text(v);
    if !id(s) {
        Err(format!("{what}: invalid identifier"))
    } else {
        Ok(s.into())
    }
}
fn array<'a>(v: &'a Value, max: usize, what: &str) -> Result<&'a Vec<Value>> {
    v.as_array()
        .filter(|a| a.len() <= max)
        .ok_or_else(|| format!("{what}: expected a list of at most {max} records"))
}
fn unique<'a>(
    v: &'a Value,
    key: &str,
    max: usize,
    what: &str,
) -> Result<BTreeMap<String, &'a Value>> {
    let mut out = BTreeMap::new();
    for r in array(v, max, what)? {
        let id = required_id(&r[key], what)?;
        if out.insert(id, r).is_some() {
            return Err(format!("{what}: repeated identifier"));
        }
    }
    Ok(out)
}
fn point(v: &Value, n: usize, what: &str) -> Result<Vec<f64>> {
    let a = array(v, n, what)?;
    if a.len() != n {
        return Err(format!("{what}: expected {n} coordinates"));
    }
    a.iter()
        .map(|x| {
            x.as_f64()
                .filter(|n| n.is_finite())
                .ok_or_else(|| format!("{what}: finite coordinates required"))
        })
        .collect()
}
pub fn quantity(v: &Value) -> Result<f64> {
    if !v.is_object() || text(&v["unit"]).is_empty() || text(&v["unit"]).len() > 24 {
        return Err("A parameter needs a canonical unit".into());
    }
    v["value"]
        .as_f64()
        .filter(|n| n.is_finite())
        .ok_or_else(|| "A parameter needs a finite value".into())
}
fn refs(v: &Value, known: &BTreeMap<String, &Value>, what: &str) -> Result<()> {
    let mut seen = BTreeSet::new();
    for k in array(v, 16384, what)? {
        let s = required_id(k, what)?;
        if !known.contains_key(&s) || !seen.insert(s) {
            return Err(format!("{what}: unknown or repeated reference"));
        }
    }
    Ok(())
}
pub fn bundle(raw: &str) -> Result<Value> {
    let b = crate::document::decode(raw, MAX_BUNDLE, 1_000_000)?;
    if b["schema"] != "metahz.rfdesign-bundle/v1" {
        return Err("Open a plain canonical rfdesign-bundle/v1 JSON or YAML export; compressed bundle transport is not yet supported".into());
    }
    let p = &b["project"];
    let f = &b["physical_model"];
    if p["schema"] != "metahz.rfdesign-project/v1"
        || f["schema"] != "metahz.rfdesign-physical-model/v1"
    {
        return Err("Bundle needs its canonical project and physical model".into());
    }
    for key in ["project_id", "design_id"] {
        required_id(&p[key], key)?;
    }
    required_id(&p["revision"]["design_revision_id"], "Revision")?;
    if p["revision"]["number"]
        .as_u64()
        .filter(|n| *n > 0)
        .is_none()
    {
        return Err("Project revision number must be positive".into());
    }
    if !["monolithic_on_die", "single_die_aip"].contains(&text(&p["architecture"]))
        || p["architecture"] != f["architecture"]
    {
        return Err("Project and physical architecture differ".into());
    }
    let provenance = &f["provenance"]["revision"];
    if provenance["design_id"] != p["design_id"]
        || provenance["design_revision_id"] != p["revision"]["design_revision_id"]
        || f["design_id"] != p["design_id"]
        || f["design_revision_id"] != p["revision"]["design_revision_id"]
    {
        return Err("Physical geometry belongs to another design revision".into());
    }
    if p["system_spec"]["array"]["rows"] != 4
        || p["system_spec"]["array"]["columns"] != 4
        || p["system_spec"]["control"]["bits_per_channel"] != 1
    {
        return Err("Array requires 4 × 4 channels with one phase bit each".into());
    }
    let bits = array(&p["operating_state"]["phase_bits"], 16, "Phase word")?;
    if bits.len() != 16 || bits.iter().any(|v| !matches!(v.as_u64(), Some(0 | 1))) {
        return Err("Invalid sixteen-bit operating state".into());
    }
    let word = bits
        .iter()
        .enumerate()
        .fold(0, |a, (i, v)| a | (v.as_u64().unwrap() << i));
    if p["operating_state"]["register_word"].as_u64() != Some(word) {
        return Err("Register word differs from channel bit order".into());
    }
    for k in ["process_qualified", "fabrication_claim_allowed"] {
        if !p["development_label"][k].is_boolean() {
            return Err("Missing recorded development qualification".into());
        }
    }
    super::technology::projection(&p["technology"])?;
    if !same_data(&p["technology"]["layers"], &f["stackup"]["layers"])
        || !same_data(&p["technology"]["materials"], &f["stackup"]["materials"])
    {
        return Err("Physical stack differs from project technology".into());
    }
    let layers = unique(&f["stackup"]["layers"], "layer_id", 64, "Layers")?;
    let components = unique(&f["components"], "id", 2048, "Components")?;
    let instances = unique(&p["design"]["instances"], "id", 256, "Instances")?;
    let masters = p["design"]["masters"]
        .as_object()
        .filter(|m| !m.is_empty() && m.len() <= 128)
        .ok_or("Missing component masters")?;
    unique(&p["design"]["variables"], "id", 512, "Variables")?;
    for (k, m) in masters {
        if !id(k) || m["id"] != *k {
            return Err("Master identity differs".into());
        }
        let parameters = m["parameters"]
            .as_object()
            .ok_or("Missing master parameters")?;
        for (name, v) in parameters {
            if !id(name) {
                return Err("Invalid parameter name".into());
            }
            quantity(v)?;
        }
    }
    for (k, c) in &components {
        if !c["parent_id"].is_null() && !components.contains_key(text(&c["parent_id"])) {
            return Err(format!("{k}: unknown parent"));
        }
        refs(&c["child_instance_ids"], &components, "Component children")?;
        if !c["master_id"].is_null() {
            let m = masters
                .get(text(&c["master_id"]))
                .ok_or("Unknown component master")?;
            for (name, master) in m["parameters"].as_object().unwrap() {
                let effective = &c["parameter_values"][name];
                quantity(effective)?;
                if effective["unit"] != master["unit"] {
                    return Err("Generated parameter unit differs from master".into());
                }
                let expected = instances
                    .get(k)
                    .and_then(|i| i["overrides"].get(name))
                    .unwrap_or(master);
                if !same_data(effective, expected) {
                    return Err(format!(
                        "{k}.{name}: generated values do not match the canonical master/override"
                    ));
                }
            }
        }
    }
    for (k, i) in &instances {
        if !components.contains_key(k) || components[k]["master_id"] != i["master_id"] {
            return Err("Instance has no matching generated component".into());
        }
    }
    let shapes = unique(&f["shapes"], "id", 40000, "Shapes")?;
    let grid = f["fabrication_grid_m"]
        .as_f64()
        .filter(|v| *v > 0. && v.is_finite())
        .ok_or("Invalid fabrication grid")?;
    for (k, s) in &shapes {
        if !components.contains_key(text(&s["component_id"]))
            || !layers.contains_key(text(&s["layer_id"]))
        {
            return Err(format!("{k}: unknown shape owner/layer"));
        }
        let bounds = point(&s["bbox_m"], 6, k)?;
        let units = point(&s["bbox_grid"], 6, k)?;
        if bounds[3] < bounds[0]
            || bounds[4] < bounds[1]
            || bounds[5] <= bounds[2]
            || units
                .iter()
                .any(|n| n.fract() != 0. || n.abs() > 9_007_199_254_740_991.)
            || bounds
                .iter()
                .zip(units)
                .any(|(m, g)| (*m - g * grid).abs() > 1e-11)
        {
            return Err(format!("{k}: physical bounds differ from fabrication grid"));
        }
        match text(&s["realization"]) {
            "future_device_insertion"
                if s["material_ref"].is_null() && s["analysis_included"] == false => {}
            "analysis_object" if s["material_ref"].is_null() => {}
            "generated_geometry"
                if p["technology"]["materials"]
                    .get(text(&s["material_ref"]))
                    .is_some() => {}
            _ => return Err(format!("{k}: invalid geometry realization/material claim")),
        }
    }
    let terminals = unique(&f["terminals"], "id", 16384, "Terminals")?;
    for (k, t) in &terminals {
        if !components.contains_key(text(&t["component_id"]))
            || !shapes.contains_key(text(&t["shape_id"]))
        {
            return Err(format!("{k}: unknown terminal owner/shape"));
        }
        point(&t["position_m"], 3, k)?;
    }
    for c in components.values() {
        refs(&c["shape_ids"], &shapes, "Component shapes")?;
        refs(&c["terminal_ids"], &terminals, "Component terminals")?;
    }
    let ports = unique(&f["port_map"]["ports"], "id", 1024, "Ports")?;
    for (k, p) in &ports {
        if !components.contains_key(text(&p["owner_component_id"]))
            || p["reference_impedance_ohm"]
                .as_f64()
                .is_none_or(|v| !v.is_finite() || v <= 0.)
        {
            return Err(format!("{k}: invalid port owner/reference impedance"));
        }
        for key in ["signal_terminal_ids", "return_terminal_ids"] {
            refs(&p[key], &terminals, k)?;
            if rows(p, key).is_empty() {
                return Err(format!(
                    "{k}: complete signal and return terminal sets required"
                ));
            }
        }
        if rows(p, "return_terminal_ids")
            .iter()
            .any(|t| terminals[text(t)]["role"] != "return")
        {
            return Err(format!("{k}: return reference is not a return terminal"));
        }
        if !p["geometric_surface_id"].is_null()
            && shapes
                .get(text(&p["geometric_surface_id"]))
                .is_none_or(|s| s["realization"] != "analysis_object")
        {
            return Err(format!("{k}: invalid port surface"));
        }
        point(&p["reference_plane"]["origin_m"], 3, k)?;
        point(&p["reference_plane"]["normal"], 3, k)?;
        point(&p["positive_voltage_direction"], 3, k)?;
        let path = array(&p["integration_path"]["points_m"], 16, k)?;
        if path.len() < 2 {
            return Err(format!("{k}: missing voltage integration path"));
        }
        for v in path {
            point(v, 3, k)?;
        }
        for key in [
            "mode_id",
            "wave_definition",
            "current_direction",
            "physical_kind",
            "extraction_role",
        ] {
            if text(&p[key]).is_empty() {
                return Err(format!("{k}: incomplete {key}"));
            }
        }
    }
    for c in unique(&f["connections"], "id", 8192, "Connections")?.values() {
        refs(&c["terminal_ids"], &terminals, "Connection terminals")?;
        refs(&c["physical_route_ids"], &shapes, "Connection routes")?;
    }
    let channels = unique(&f["channel_map"], "channel_id", 16, "Channels")?;
    if channels.len() != 16 {
        return Err("Sixteen independent channels required".into());
    }
    let mut owned = BTreeSet::new();
    for i in 0..16 {
        let key = format!("ch_{i:02}");
        let c = channels.get(&key).ok_or("Channel identity missing")?;
        if c["index"] != i || c["register_bit"] != i || c["row"] != i / 4 || c["column"] != i % 4 {
            return Err("Channel order must satisfy i = 4r + c".into());
        }
        point(&c["position_m"], 3, &key)?;
        for name in ["radiator_id", "feed_id", "amplifier_id", "phase_cell_id"] {
            let owner = text(&c[name]);
            if !owned.insert(owner) || components.get(owner).is_none_or(|v| v["channel_id"] != key)
            {
                return Err("Array channels share or mismatch component ownership".into());
            }
        }
        if ports
            .get(text(&c["antenna_port_id"]))
            .is_none_or(|v| v["channel_id"] != key)
        {
            return Err("Array channel feed port ownership differs".into());
        }
    }
    // Attachments are kept byte-for-byte in Work::source, but their native and
    // scientific claims are intentionally not projected by this authoring slice.
    Ok(b)
}
