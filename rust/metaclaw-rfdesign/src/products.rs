//! Exact input projections, so a renamed label never stales physical evidence.
use crate::records::*;
use serde_json::{Value, json};
pub const PRODUCTS: [(&str, &[&str], bool, &str); 13] = [
    ("system_binding", &[], false, "available"),
    ("register_map", &[], false, "available"),
    ("physical_model", &[], false, "available"),
    ("port_map", &["physical_model"], false, "available"),
    (
        "connectivity_report",
        &["physical_model"],
        false,
        "available",
    ),
    ("ownership_ledger", &["physical_model"], false, "available"),
    (
        "aperture_extraction",
        &[],
        false,
        "not_produced_requires_em_solver",
    ),
    (
        "distribution_extraction",
        &["physical_model"],
        false,
        "not_produced_requires_em_solver",
    ),
    (
        "channel_state_models",
        &[],
        false,
        "not_produced_requires_device_models",
    ),
    (
        "loaded_state_solution",
        &[
            "aperture_extraction",
            "distribution_extraction",
            "channel_state_models",
        ],
        true,
        "not_produced_requires_models",
    ),
    (
        "beam_codebook",
        &[
            "aperture_extraction",
            "distribution_extraction",
            "channel_state_models",
        ],
        false,
        "not_produced_requires_models",
    ),
    (
        "analytical_beam_preview",
        &[],
        true,
        "available_on_request_analytical_only",
    ),
    (
        "requirements_evaluation",
        &["loaded_state_solution", "beam_codebook"],
        true,
        "not_produced_requires_evidence",
    ),
];
fn subset(p: &Value, masters: Option<&[&str]>, prefixes: Option<&[&str]>) -> Value {
    let d = &p["design"];
    let mut m = json!({});
    let mut o = json!({});
    if let Some(entries) = d["masters"].as_object() {
        for (key, v) in entries {
            if masters.is_none_or(|ms| ms.contains(&key.as_str())) {
                m[key] = v["parameters"].clone();
            }
        }
    }
    for i in rows(&d["instances"]) {
        if i["overrides"].as_object().is_some_and(|v| !v.is_empty())
            && prefixes.is_none_or(|ps| ps.iter().any(|prefix| s(&i["id"]).starts_with(prefix)))
        {
            o[s(&i["id"])] = i["overrides"].clone();
        }
    }
    json!({"architecture":p["architecture"],"technology":p["technology"],"process_geometry_binding":p["process_geometry_binding"],"masters":m,"overrides":o})
}
fn band(p: &Value) -> Value {
    json!({"intervals_hz":p["system_spec"]["frequency"]["intervals_hz"],"samples_hz":p["system_spec"]["frequency"]["initial_samples_hz"]})
}
fn projection(p: &Value, name: &str) -> Value {
    match name {
        "system_binding" => p["system_spec"].clone(),
        "register_map" => p["system_spec"]["control"].clone(),
        "physical_model" => subset(p, None, None),
        "port_map" => p["system_spec"]["ports"].clone(),
        "aperture_extraction" => json!([
            subset(
                p,
                Some(&[
                    "master_array",
                    "master_radiator",
                    "master_feed",
                    "master_die",
                    "master_package"
                ]),
                Some(&["ant_", "feed_"])
            ),
            p["system_spec"]["ports"],
            band(p)
        ]),
        "distribution_extraction" => band(p),
        "channel_state_models" => json!([
            subset(
                p,
                Some(&[
                    "master_amplifier_placeholder",
                    "master_phase_cell_placeholder",
                    "master_distribution"
                ]),
                Some(&["pa_", "pc_"])
            ),
            band(p)
        ]),
        "loaded_state_solution" => p["operating_state"]["phase_bits"].clone(),
        "beam_codebook" => p["system_spec"]["beam_requests"].clone(),
        "analytical_beam_preview" => json!([
            p["design"]["masters"]["master_array"]["parameters"],
            p["operating_state"]["phase_bits"]
        ]),
        "requirements_evaluation" => p["system_spec"]["requirements"].clone(),
        _ => Value::Null,
    }
}
pub fn changed(before: &Value, after: &Value) -> Vec<String> {
    let mut pending: Vec<_> = PRODUCTS.iter().collect();
    let mut order = vec![];
    while !pending.is_empty() {
        let ready: Vec<_> = pending
            .iter()
            .filter(|(_, parents, _, _)| parents.iter().all(|p| order.contains(p)))
            .map(|(n, _, _, _)| *n)
            .collect();
        assert!(!ready.is_empty());
        order.extend(ready);
        pending.retain(|(n, _, _, _)| !order.contains(n));
    }
    let mut changed: Vec<String> = vec![];
    for name in order {
        let (_, parents, _, _) = PRODUCTS.iter().find(|(n, _, _, _)| *n == name).unwrap();
        if parents.iter().any(|n| changed.iter().any(|v| v == n))
            || projection(before, name) != projection(after, name)
        {
            changed.push(name.into());
        }
    }
    changed
}
pub fn product_states(p: &Value) -> Value {
    json!(PRODUCTS.iter().map(|(name,upstream,phase,status)|json!({"product":name,"status":status,"upstream":upstream,"depends_on_phase_word":phase,"inputs":p["product_inputs"][*name]})).collect::<Vec<_>>())
}
pub fn provenance_for(p: &Value, names: &[&str]) -> Result<Value> {
    if names.is_empty() {
        return Err(Error::new(
            "MISSING_DEPENDENCY",
            "at least one consumed product is required",
            "products",
        ));
    }
    let mut stack = names.to_vec();
    let mut closure = std::collections::BTreeSet::new();
    while let Some(n) = stack.pop() {
        let (_, parents, _, _) = PRODUCTS
            .iter()
            .find(|(name, _, _, _)| *name == n)
            .ok_or_else(|| {
                Error::new(
                    "UNKNOWN_REFERENCE",
                    format!("unknown product {n:?}"),
                    "products",
                )
            })?;
        if closure.insert(n) {
            stack.extend_from_slice(parents);
        }
    }
    let mut inputs = json!({});
    for n in closure {
        inputs[n] = p["product_inputs"][n].clone();
    }
    Ok(
        json!({"revision":{"design_id":p["design_id"],"design_revision_id":p["revision"]["design_revision_id"],"design_hash":null,"hash_binding":"not_computed"},"project_id":p["project_id"],"state_revision":p["operating_state"]["state_revision"],"architecture":p["architecture"],"technology_id":p["technology"]["technology_id"],"analysis_plan_hash":null,"model_bundle_hash":null,"port_map_hash":null,"product_inputs":inputs}),
    )
}
