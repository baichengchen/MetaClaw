//! Atomic topology edits. Every operation validates the complete scene before commit.
use crate::model::{Result, Workspace, identifier, validate_scene};
use serde_json::{Value, json};

fn collection(section: &str) -> Result<()> {
    if ["conductors", "dielectrics", "materials"].contains(&section) {
        Ok(())
    } else {
        Err("Object creation supports conductors, dielectrics and materials".into())
    }
}

fn commit(w: &mut Workspace, mut scene: Value, selected: Option<String>) -> Result<()> {
    w.editable()?;
    let revision = w.scene["revision"].as_u64().ok_or("Revision absent")?;
    scene["revision"] = json!(revision.checked_add(1).ok_or("Revision exhausted")?);
    validate_scene(&scene)?;
    w.scene = scene;
    w.selected = selected;
    w.pane = "model".into();
    Ok(())
}

pub fn add(w: &mut Workspace, section: &str, object: Value) -> Result<()> {
    collection(section)?;
    w.editable()?;
    let id = object["id"]
        .as_str()
        .filter(|id| identifier(id))
        .ok_or("Valid object name required")?
        .to_string();
    // Globally unique IDs keep the tree selection unambiguous across categories.
    if ["conductors", "dielectrics", "materials", "ports"]
        .iter()
        .any(|key| {
            w.scene[key]
                .as_array()
                .is_some_and(|a| a.iter().any(|v| v["id"] == id))
        })
        || ["source", "exterior", "cartesian", "setup", "sweep"].contains(&id.as_str())
    {
        return Err("Object name is already used or reserved".into());
    }
    let mut scene = w.scene.clone();
    if section == "conductors" && object["role"] == "design" {
        scene["initial_conductor_ids"]
            .as_array_mut()
            .ok_or("Candidate list absent")?
            .push(json!(id));
    }
    scene[section]
        .as_array_mut()
        .ok_or("Collection absent")?
        .push(object);
    commit(w, scene, Some(id))
}

pub fn remove(w: &mut Workspace, section: &str, id: &str) -> Result<()> {
    collection(section)?;
    w.editable()?;
    if section == "materials"
        && ["conductors", "dielectrics"].iter().any(|key| {
            w.scene[key]
                .as_array()
                .is_some_and(|a| a.iter().any(|v| v["material_id"] == id))
        })
    {
        return Err(
            "Material is assigned to geometry; reassign those objects before deleting it".into(),
        );
    }
    if section == "conductors"
        && w.scene["ports"].as_array().is_some_and(|ports| {
            ports.iter().any(|p| {
                ["positive_conductor_ids", "negative_conductor_ids"]
                    .iter()
                    .any(|key| p[key].as_array().is_some_and(|a| a.iter().any(|v| v == id)))
            })
        })
    {
        return Err("Conductor is a port terminal; reassign the port before deleting it".into());
    }
    let mut scene = w.scene.clone();
    let objects = scene[section].as_array_mut().ok_or("Collection absent")?;
    let index = objects
        .iter()
        .position(|v| v["id"] == id)
        .ok_or("Object absent")?;
    objects.remove(index);
    if section == "conductors" {
        scene["initial_conductor_ids"]
            .as_array_mut()
            .ok_or("Candidate list absent")?
            .retain(|v| v != id);
    }
    commit(w, scene, None)
}

pub fn duplicate(
    w: &mut Workspace,
    section: &str,
    id: &str,
    new_id: &str,
    offset: [f64; 3],
) -> Result<()> {
    collection(section)?;
    if offset.iter().any(|n| !n.is_finite()) {
        return Err("Finite translation required".into());
    }
    let mut object = w.scene[section]
        .as_array()
        .and_then(|a| a.iter().find(|v| v["id"] == id))
        .cloned()
        .ok_or("Object absent")?;
    object["id"] = json!(new_id);
    if section == "materials" {
        if offset != [0.; 3] {
            return Err("Materials have no spatial translation".into());
        }
    } else {
        let bounds = object["bounds_m"]
            .as_array_mut()
            .ok_or("Object bounds absent")?;
        if bounds.len() != 6 {
            return Err("Six object bounds required".into());
        }
        for (i, v) in bounds.iter_mut().enumerate() {
            let n = v.as_f64().ok_or("Invalid coordinate")? + offset[i / 2];
            if !n.is_finite() {
                return Err("Translation overflow".into());
            }
            *v = json!(n);
        }
    }
    add(w, section, object)
}

/// Build explicit finite-metal/solid-dielectric input. No placement is inferred.
pub fn solid(id: &str, material: &str, bounds: [f64; 6], metal: bool) -> Value {
    if metal {
        json!({"id":id,"kind":"solid","role":"fixed","bounds_m":bounds,
            "material_id":material,"constitutive_model":"finite_conductivity"})
    } else {
        json!({"id":id,"material_id":material,"bounds_m":bounds})
    }
}

pub fn controls(drafts: Option<&crate::properties::Drafts>, blocked: bool) -> String {
    use std::fmt::Write;
    let mut html = String::from(
        "<details class=\"advanced-properties\"><summary>Create / manage objects</summary><p>All dimensions are metres. Each change validates the complete model and requires a new runtime readiness check.</p>",
    );
    let draft = drafts.and_then(|d| d.get("__objects__"));
    let disabled = if blocked { "disabled" } else { "" };
    let input = |id: &str, label: &str, default: &str, number: bool| {
        let value = draft
            .and_then(|d| d.get(id))
            .map(String::as_str)
            .unwrap_or(default);
        format!(
            "<label>{}<input id=\"{}\" data-object-field=\"{}\" aria-label=\"{}\" type=\"{}\" step=\"any\" value=\"{}\"></label>",
            crate::view::escape(label),
            id,
            id,
            crate::view::escape(label),
            if number { "number" } else { "text" },
            crate::view::escape(value)
        )
    };
    let _ = write!(
        html,
        "<fieldset class=\"property-fields\" {disabled}><legend>New material</legend>"
    );
    for (id, label, default, number) in [
        ("new-material-name", "New material name", "", false),
        ("new-material-er", "New relative permittivity", "1", true),
        ("new-material-mur", "New relative permeability", "1", true),
        ("new-material-loss", "New loss value", "0", true),
    ] {
        html.push_str(&input(id, label, default, number));
    }
    html.push_str("<label>New loss model<select id=\"new-material-law\" data-object-field=\"new-material-law\" aria-label=\"New loss model\">");
    for (value, label) in [
        ("conductivity", "Conductivity (S/m)"),
        ("loss_tangent", "Loss tangent"),
    ] {
        let selected = draft
            .and_then(|d| d.get("new-material-law"))
            .map(String::as_str)
            .unwrap_or("conductivity")
            == value;
        let _ = write!(
            html,
            "<option value=\"{value}\" {}>{label}</option>",
            if selected { "selected" } else { "" }
        );
    }
    html.push_str("</select></label><button data-action=\"create-material\">Create material</button></fieldset>");
    let _ = write!(
        html,
        "<fieldset class=\"property-fields\" {disabled}><legend>New solid</legend>"
    );
    html.push_str(&input("new-solid-name", "New solid name", "", false));
    html.push_str(&input(
        "new-solid-material",
        "Assigned material name",
        "",
        false,
    ));
    for (i, label) in [
        "New X minimum (m)",
        "New X maximum (m)",
        "New Y minimum (m)",
        "New Y maximum (m)",
        "New Z minimum (m)",
        "New Z maximum (m)",
    ]
    .iter()
    .enumerate()
    {
        html.push_str(&input(&format!("new-solid-b{i}"), label, "", true));
    }
    html.push_str("<button data-action=\"create-metal\">Create finite conductor</button><button data-action=\"create-dielectric\">Create dielectric solid</button></fieldset>");
    let _ = write!(
        html,
        "<fieldset class=\"property-fields\" {disabled}><legend>Selected object</legend>"
    );
    html.push_str(&input("duplicate-name", "Duplicate object name", "", false));
    for (i, label) in [
        "Copy X offset (m)",
        "Copy Y offset (m)",
        "Copy Z offset (m)",
    ]
    .iter()
    .enumerate()
    {
        html.push_str(&input(&format!("duplicate-offset{i}"), label, "0", true));
    }
    html.push_str("<button data-action=\"duplicate-object\">Duplicate selected object</button><button data-action=\"delete-object\">Delete selected object</button><button data-action=\"undo-object\">Undo last object change</button><button data-action=\"cancel-object-draft\">Cancel creation draft</button></fieldset><p>Referenced materials and port terminals cannot be deleted. Undo is available until another model change. No solver runs from these controls.</p></details>");
    html
}
