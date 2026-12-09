//! Canonical IHP source and exact reviewed access-width regeneration.
use crate::{Result, same_data};
use serde_json::{Value, json};
use std::sync::OnceLock;
pub fn reference() -> &'static Value {
    static V: OnceLock<Value> = OnceLock::new();
    V.get_or_init(|| {
        serde_json::from_str(include_str!("assets/reference.json")).expect("canonical IHP source")
    })
}
pub fn core() -> &'static Value {
    static V: OnceLock<Value> = OnceLock::new();
    V.get_or_init(|| {
        serde_json::from_str(include_str!("assets/core.json")).expect("canonical core polygons")
    })
}
pub fn candidate() -> &'static Value {
    static V: OnceLock<Value> = OnceLock::new();
    V.get_or_init(|| {
        serde_json::from_str(include_str!("assets/candidate.json"))
            .expect("canonical routed polygons")
    })
}
/// The one die the retained coupled-circuit field overlay is admitted on.
pub const ROUTED_FIELD_DIE: &str = "ihp-sg13g2-routed-candidate-20261130-grounded-substrate";
const OVERLAY_SCHEMA: &str = "metahz.rfic-amplifier-field-overlay/v1";
const OVERLAY_SETTINGS: [(&str, &str); 5] = [
    ("analysis", "frequency_Hz"),
    ("analysis", "temperature_C"),
    ("source", "available_power_dBm"),
    ("parameters", "collector_supply_V"),
    ("parameters", "base_bias_supply_V"),
];
/// Retained `metahz.rfic-amplifier-field-overlay/v1` record: the Python worker's
/// reconstruction for the routed die at its one coupled operating point. It is
/// recorded evidence, never recomputed or rescaled here. A record that is not
/// internally complete is refused whole.
pub fn field_overlay() -> Result<&'static Value> {
    static V: OnceLock<Result<Value>> = OnceLock::new();
    V.get_or_init(|| {
        let v: Value = serde_json::from_str(include_str!("assets/field-overlay.json"))
            .map_err(|e| format!("Retained field overlay is unreadable: {e}"))?;
        let count = v["sample_count"].as_u64().unwrap_or(0) as usize;
        let samples = |x: &Value| {
            x.as_array()
                .is_some_and(|a| a.len() == count && a.iter().all(|n| n.as_f64().is_some()))
        };
        let binding = &v["binding"];
        let complete = v["schema"] == OVERLAY_SCHEMA
            && v["harmonic_scope"] == "fundamental_only"
            && (1..=20000).contains(&count)
            && ["x_um", "y_um", "z_um"].iter().all(|k| samples(&v[*k]))
            && ["E_rms_V_m", "H_rms_A_m"].iter().all(|field| {
                ["x", "y", "z"].iter().all(|axis| {
                    samples(&v[*field][*axis]["re"]) && samples(&v[*field][*axis]["im"])
                })
            })
            && binding["geometry_revision"] == ROUTED_FIELD_DIE
            && binding["phasor_convention"] == "RMS exp(+j omega t)"
            && !text(&binding["field_basis_run_id"]).is_empty()
            && !text(&binding["coupled_run_id"]).is_empty()
            && !rows(binding, "port_order").is_empty()
            && rows(binding, "port_order")
                .iter()
                .all(|p| !text(p).is_empty())
            && binding["physical_parameters"].is_object()
            && binding["circuit_settings"]
                .as_object()
                .is_some_and(|o| o.len() == OVERLAY_SETTINGS.len())
            && OVERLAY_SETTINGS
                .iter()
                .all(|(_, key)| binding["circuit_settings"][*key].as_f64().is_some())
            && same_data(
                &binding["frequency_Hz"],
                &binding["circuit_settings"]["frequency_Hz"],
            );
        if complete {
            Ok(v)
        } else {
            Err("Retained field overlay is incomplete or names another die".into())
        }
    })
    .as_ref()
    .map_err(Clone::clone)
}
/// True when the project names the routed die (the embedded candidate layout).
pub fn routed_die(project: &Value) -> bool {
    !text(&candidate()["source"]["revision_id"]).is_empty()
        && project["layout_revision"] == candidate()["source"]["revision_id"]
}
/// The retained overlay for exactly this project, or the reason none is drawn.
/// Only the routed die at the coupled run's own bias, drive, temperature and
/// frequency is admitted; nothing is interpolated or extrapolated.
pub fn field_overlay_for(project: &Value) -> Result<&'static Value> {
    validate_project(project)?;
    if !routed_die(project) || candidate()["variant"]["geometry_revision"] != ROUTED_FIELD_DIE {
        return Err(format!(
            "The coupled field basis belongs to routed die {ROUTED_FIELD_DIE}. This model shows {}, so no field is drawn on it.",
            text(&project["layout_revision"])
        ));
    }
    let overlay = field_overlay()?;
    let binding = &overlay["binding"];
    if !same_data(
        &binding["physical_parameters"],
        &project["physical_parameters"],
    ) {
        return Err("The coupled field basis was solved for different physical parameters".into());
    }
    let bound = &binding["circuit_settings"];
    if project["source"]["enabled"] != true
        || OVERLAY_SETTINGS
            .iter()
            .any(|(section, key)| !same_data(&bound[*key], &project[*section][*key]))
    {
        return Err(format!(
            "Circuit-driven field overlay refused: The coupled circuit run used different bias, drive, temperature or frequency settings. It is bound to {} V collector, {} V base bias, {} dBm drive, {} C and {} GHz with RF excitation on.",
            bound["collector_supply_V"],
            bound["base_bias_supply_V"],
            bound["available_power_dBm"],
            bound["temperature_C"],
            bound["frequency_Hz"].as_f64().unwrap_or(f64::NAN) / 1e9
        ));
    }
    Ok(overlay)
}
pub fn rows<'a>(v: &'a Value, key: &str) -> &'a [Value] {
    v[key].as_array().map(Vec::as_slice).unwrap_or(&[])
}
pub fn text(v: &Value) -> &str {
    v.as_str().unwrap_or("")
}
pub fn setting<'a>(v: &'a Value, path: &str) -> Option<&'a Value> {
    let (section, key) = path.split_once('.')?;
    v.get(section)?.get(key)
}
pub fn validate_project(project: &Value) -> Result<()> {
    let preset = &reference()["project"];
    let Some(object) = project.as_object() else {
        return Err("Open a complete amplifier project".into());
    };
    if object.keys().ne(preset.as_object().unwrap().keys())
        || project["revision"]
            .as_u64()
            .is_none_or(|n| !(1..=2147483647).contains(&n))
    {
        return Err("Amplifier project fields or revision are invalid".into());
    }
    let mut expected = preset.clone();
    expected["revision"] = project["revision"].clone();
    // The routed die is one fixed geometry: the same circuit, no physical edit.
    let routed = routed_die(project);
    if routed {
        expected["layout_revision"] = project["layout_revision"].clone();
    }
    for section in ["parameters", "physical_parameters", "analysis", "source"] {
        let Some(values) = project[section].as_object() else {
            return Err(format!("Missing amplifier {section}"));
        };
        if values
            .keys()
            .ne(preset[section].as_object().unwrap().keys())
        {
            return Err(format!("Unsupported amplifier {section} fields"));
        }
        for (key, value) in values {
            if section == "analysis" && key == "kind" {
                if !["dc_ac", "nonlinear"].contains(&text(value)) {
                    return Err("Choose DC/small signal or nonlinear analysis".into());
                }
            } else if let Some(bound) = reference()["admitted_settings"]
                .get(format!("{section}.{key}"))
                .filter(|_| !(routed && section == "physical_parameters"))
            {
                if bound["type"] == "boolean" {
                    if !value.is_boolean() {
                        return Err(format!("{key} must be a boolean"));
                    }
                } else if value.as_f64().is_none_or(|n| {
                    !n.is_finite()
                        || n < bound["min"].as_f64().unwrap()
                        || n > bound["max"].as_f64().unwrap()
                }) {
                    return Err(format!(
                        "{} must be {}–{} {}",
                        text(&bound["label"]),
                        bound["min"],
                        bound["max"],
                        text(&bound["unit"])
                    ));
                }
            } else if !same_data(value, &preset[section][key]) {
                return Err(format!(
                    "{section}.{key} is fixed by the admitted source model"
                ));
            }
            expected[section][key] = value.clone();
        }
    }
    if !same_data(&expected, project) {
        return Err("Amplifier source/model/layout/technology identity differs".into());
    }
    Ok(())
}
/// Exact source `layout.resolve_layout` operation. The source hierarchy, holes,
/// markers and endpoints are preserved; only the two reviewed rectangles widen.
pub fn resolve_layout(project: &Value) -> Result<Value> {
    validate_project(project)?;
    if routed_die(project) {
        let mut result = candidate().clone();
        result["parameters"] = project["physical_parameters"].clone();
        return Ok(result);
    }
    let delta = project["physical_parameters"]["access_widening_um"]
        .as_f64()
        .unwrap();
    let mut result = core().clone();
    result["parameters"] = project["physical_parameters"].clone();
    if delta == 0. {
        return Ok(result);
    }
    let ids = [
        "50_ghz_mpa_core/polygon:1494",
        "50_ghz_mpa_core/polygon:1495",
    ];
    fn widen(items: &mut [Value], ids: &[&str], delta: f64) -> Result<usize> {
        let mut changed = 0;
        for shape in items {
            if !ids.contains(&text(&shape["source_object_id"])) {
                continue;
            }
            let points = shape["outer_um"]
                .as_array()
                .ok_or("Source rectangle points absent")?;
            if shape["layer_id"] != "gds:134:0"
                || points.len() != 4
                || !rows(shape, "holes_um").is_empty()
            {
                return Err("Admitted source access rectangle no longer matches".into());
            }
            let ymin = points
                .iter()
                .map(|p| p[1].as_f64().unwrap())
                .fold(f64::INFINITY, f64::min);
            let ymax = points
                .iter()
                .map(|p| p[1].as_f64().unwrap())
                .fold(f64::NEG_INFINITY, f64::max);
            if (ymax - ymin - 3.).abs() > 3e-9 {
                return Err("Admitted source access width changed".into());
            }
            for point in shape["outer_um"].as_array_mut().unwrap() {
                let y = point[1].as_f64().unwrap();
                point[1] = json!(
                    y + if y < (ymin + ymax) / 2. {
                        -delta / 2.
                    } else {
                        delta / 2.
                    }
                );
            }
            shape["physical_representation"] = json!("new_pdk_layout");
            shape["mapping"] = json!("missing");
            shape["net_id"] = Value::Null;
            shape["passive_em"] = json!("not_extracted");
            changed += 1;
        }
        Ok(changed)
    }
    let flattened = widen(
        result["flattened_shapes"].as_array_mut().unwrap(),
        &ids,
        delta,
    )?;
    let mut hierarchy = 0;
    for cell in result["cells"].as_array_mut().unwrap() {
        hierarchy += widen(cell["polygons"].as_array_mut().unwrap(), &ids, delta)?;
    }
    if flattened != 2 || hierarchy != 2 {
        return Err(
            "Source widening requires exactly two flattened and two hierarchy rectangles".into(),
        );
    }
    result["variant"]["kind"] = json!("new_pdk_layout");
    result["variant"]["changed_source_object_ids"] = json!(ids);
    Ok(result)
}
