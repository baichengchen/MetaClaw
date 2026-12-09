//! Atomic changes to the single lumped port in the canonical antenna contract.
use crate::model::{Result, Workspace, identifier, validate_scene};
use serde_json::{Value, json};

/// Replacing the only port requires an explicit decision about its source.
#[derive(Clone, Copy)]
pub enum SourceDisposition {
    Reassign,
    Remove,
}

pub const DRAFT_KEY: &str = "__port__";

fn commit(w: &mut Workspace, mut scene: Value, selected: &str) -> Result<()> {
    w.editable()?;
    scene["revision"] = json!(
        w.scene["revision"]
            .as_u64()
            .ok_or("Revision absent")?
            .checked_add(1)
            .ok_or("Revision exhausted")?
    );
    validate_scene(&scene)?;
    let mut candidate = w.clone();
    candidate.scene = scene;
    candidate.selected = Some(selected.into());
    candidate.request()?;
    *w = candidate;
    Ok(())
}

/// Replace the complete port and update explicit source references in one commit.
/// This does not infer a voltage path, reverse phase or change source amplitude.
pub fn replace(w: &mut Workspace, old_id: &str, port: Value) -> Result<()> {
    replace_with_source(w, old_id, port, SourceDisposition::Reassign)
}

pub fn replace_with_source(
    w: &mut Workspace,
    old_id: &str,
    port: Value,
    source: SourceDisposition,
) -> Result<()> {
    w.editable()?;
    w.scene["ports"]
        .as_array()
        .filter(|p| p.len() == 1)
        .and_then(|p| p.first())
        .filter(|p| p["id"] == old_id)
        .ok_or("Select the existing lumped port")?;
    let new_id = port["id"]
        .as_str()
        .filter(|id| identifier(id))
        .ok_or("Valid port name required")?
        .to_owned();
    if new_id != old_id
        && (["source", "exterior", "cartesian", "setup", "sweep"].contains(&new_id.as_str())
            || ["conductors", "dielectrics", "materials", "excitations"]
                .iter()
                .any(|key| {
                    w.scene[*key]
                        .as_array()
                        .is_some_and(|a| a.iter().any(|v| v["id"] == new_id))
                }))
    {
        return Err("Port name is already used or reserved".into());
    }
    let mut scene = w.scene.clone();
    scene["ports"] = json!([port]);
    if matches!(source, SourceDisposition::Remove) {
        scene
            .as_object_mut()
            .ok_or("Scene object required")?
            .remove("excitations");
    } else if let Some(sources) = scene.get_mut("excitations").and_then(Value::as_array_mut) {
        for source in sources {
            if source["port_id"] == old_id {
                source["port_id"] = json!(new_id);
            }
        }
    }
    commit(w, scene, &new_id)
}

/// Assign or remove the optional explicit drive. Omission is the backend's
/// default source contract, not a disabled excitation or a solver capability.
pub fn assign_source(w: &mut Workspace, source: Option<Value>) -> Result<()> {
    w.editable()?;
    let mut scene = w.scene.clone();
    if let Some(source) = source {
        if source["port_id"] != scene["ports"][0]["id"] {
            return Err(format!(
                "Assign the source to the current port: {}",
                scene["ports"][0]["id"].as_str().unwrap_or("unknown")
            ));
        }
        let id = source["id"]
            .as_str()
            .filter(|id| identifier(id))
            .ok_or("Valid source name required")?;
        if scene["excitations"][0]["id"] != id
            && (["source", "exterior", "cartesian", "setup", "sweep"].contains(&id)
                || ["materials", "conductors", "dielectrics", "ports"]
                    .iter()
                    .any(|key| {
                        scene[*key]
                            .as_array()
                            .is_some_and(|a| a.iter().any(|v| v["id"] == id))
                    }))
        {
            return Err("Source name is already used or reserved".into());
        }
        scene["excitations"] = json!([source]);
    } else if scene
        .as_object_mut()
        .ok_or("Scene object required")?
        .remove("excitations")
        .is_none()
    {
        return Err("No explicit source is assigned".into());
    }
    commit(w, scene, "source")
}

/// Empty authoring fields deliberately do not inherit the existing geometry.
pub fn replacement_fields(w: &Workspace) -> Result<Vec<crate::properties::Field>> {
    let id = w.scene["ports"][0]["id"]
        .as_str()
        .ok_or("Current port absent")?;
    let mut fields = crate::properties::fields(w, "ports", id)?;
    for field in &mut fields {
        if !matches!(field.kind, crate::properties::Kind::ReadOnly) {
            field.value = if field.path == "/representation" {
                "backend_default".into()
            } else {
                String::new()
            };
        }
    }
    Ok(fields)
}

/// Delete the old port and insert a fully specified new port in one validated
/// scene commit. Zero or multiple committed ports are never admitted.
pub fn replace_draft(w: &mut Workspace, draft: &crate::properties::Draft) -> Result<()> {
    w.editable()?;
    let definitions = replacement_fields(w)?;
    if draft
        .keys()
        .any(|p| p != "__source" && !definitions.iter().any(|f| &f.path == p))
    {
        return Err("Unknown replacement port property".into());
    }
    let source = match draft.get("__source").map(String::as_str) {
        Some("reassign") => SourceDisposition::Reassign,
        Some("remove") => SourceDisposition::Remove,
        None if w.scene.get("excitations").is_none() => SourceDisposition::Reassign,
        _ => return Err("Choose whether to reassign or remove the explicit source".into()),
    };
    let old_id = w.scene["ports"][0]["id"]
        .as_str()
        .ok_or("Current port absent")?
        .to_owned();
    let mut port = w.scene["ports"][0].clone();
    for field in definitions {
        if matches!(field.kind, crate::properties::Kind::ReadOnly) {
            if draft.contains_key(&field.path) {
                return Err(format!("{} is fixed by the one-port contract", field.label));
            }
            continue;
        }
        let text = draft
            .get(&field.path)
            .map(String::as_str)
            .unwrap_or(&field.value);
        if text.trim().is_empty() {
            return Err(format!(
                "{} is required for the replacement port",
                field.label
            ));
        }
        let value = crate::properties::parse(text, &field.kind)
            .map_err(|e| format!("{}: {e}", field.label))?;
        if field.path == "/representation" {
            if value == "backend_default" {
                port.as_object_mut().unwrap().remove("representation");
            } else {
                port["representation"] = value;
            }
        } else {
            *port
                .pointer_mut(&field.path)
                .ok_or("Port property absent")? = value;
        }
    }
    if port["id"] == old_id {
        return Err(
            "Use a new port name for replacement; edit the current port in Properties".into(),
        );
    }
    replace_with_source(w, &old_id, port, source)
}

pub fn controls(
    w: &Workspace,
    drafts: Option<&crate::properties::Drafts>,
    blocked: bool,
) -> String {
    use crate::{properties::Kind, view::escape};
    use std::fmt::Write;
    let Ok(fields) = replacement_fields(w) else {
        return String::new();
    };
    let draft = drafts.and_then(|d| d.get(DRAFT_KEY));
    let disabled = if blocked { "disabled" } else { "" };
    let current = escape(w.scene["ports"][0]["id"].as_str().unwrap_or(""));
    let mut html = format!(
        "<details class=\"advanced-properties\" id=\"replacement-port\"><summary>Replace port</summary><p>The model requires exactly one lumped port. Specify the replacement completely; Apply removes {current} and inserts the new port together. All dimensions are metres.</p><fieldset class=\"property-fields\" {disabled}><legend>Replacement port</legend>"
    );
    for field in fields {
        let value = draft
            .and_then(|d| d.get(&field.path))
            .unwrap_or(&field.value);
        let label = escape(&format!("Replacement {}", field.label));
        let path = escape(&field.path);
        let _ = write!(html, "<label>{label}");
        if let Kind::Choice(choices) = field.kind {
            let _ = write!(
                html,
                "<select aria-label=\"{label}\" data-port-field=\"{path}\">"
            );
            for choice in choices {
                let _ = write!(
                    html,
                    "<option value=\"{choice}\" {}>{choice}</option>",
                    if value == choice { "selected" } else { "" }
                );
            }
            html.push_str("</select>");
        } else {
            let _ = write!(
                html,
                "<input aria-label=\"{label}\" data-port-field=\"{path}\" type=\"{}\" step=\"any\" value=\"{}\" {}>",
                if matches!(field.kind, Kind::Number) {
                    "number"
                } else {
                    "text"
                },
                escape(value),
                if matches!(field.kind, Kind::ReadOnly) {
                    "readonly"
                } else {
                    ""
                }
            );
        }
        html.push_str("</label>");
    }
    if w.scene.get("excitations").is_some() {
        html.push_str("<label>Source after replacement<select aria-label=\"Source after replacement\" data-port-field=\"__source\">");
        let policy = draft
            .and_then(|d| d.get("__source"))
            .map(String::as_str)
            .unwrap_or("");
        for (value, label) in [
            ("", "Choose source action"),
            ("reassign", "Reassign existing source to replacement"),
            ("remove", "Remove explicit source; use backend default"),
        ] {
            let _ = write!(
                html,
                "<option value=\"{value}\" {}>{label}</option>",
                if value == policy { "selected" } else { "" }
            );
        }
        html.push_str("</select></label>");
    } else {
        html.push_str("<p>No explicit source is assigned. The replacement keeps the backend's default source contract.</p>");
    }
    html.push_str("<button data-action=\"validate-port-replacement\">Validate replacement</button><button data-action=\"replace-port\">Replace port</button><button data-action=\"cancel-port-draft\">Discard replacement draft</button></fieldset><p>Terminal contacts, source binding, mesh and the complete scene are checked before applying. A change requires new readiness; the runtime still admits only its frozen scenes. Undo last object change restores the previous port and source with a new revision.</p></details>");
    html
}

/// Explicitly reverse terminal orientation and its voltage integration path.
/// Retained excitation amplitude/phase is unchanged; this is a new physical input.
pub fn reverse(w: &mut Workspace, id: &str) -> Result<()> {
    let mut port = w.scene["ports"]
        .as_array()
        .and_then(|p| p.iter().find(|p| p["id"] == id))
        .cloned()
        .ok_or("Select the existing lumped port")?;
    let positive = port["positive_conductor_ids"].clone();
    port["positive_conductor_ids"] = port["negative_conductor_ids"].clone();
    port["negative_conductor_ids"] = positive;
    let line = port["integration_line_m"]
        .as_array_mut()
        .filter(|p| p.len() == 2)
        .ok_or("Two integration endpoints required")?;
    line.swap(0, 1);
    replace(w, id, port)
}
