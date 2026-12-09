//! Transactional desktop property forms. No runtime capability is inferred here.
use crate::model::{Result, Workspace, validate_scene};
use serde_json::{Value, json};
use std::collections::BTreeMap;

pub type Draft = BTreeMap<String, String>;
pub type Drafts = BTreeMap<String, Draft>;
pub fn key(section: &str, id: &str) -> String {
    format!("{section}:{id}")
}
pub fn selected_section(w: &Workspace) -> &'static str {
    let id = w.selected.as_deref().unwrap_or("");
    for section in ["conductors", "dielectrics", "materials", "ports"] {
        if w.scene[section]
            .as_array()
            .is_some_and(|a| a.iter().any(|v| v["id"] == id))
        {
            return section;
        }
    }
    match id {
        "source" => "excitations",
        "exterior" => "boundary",
        "cartesian" => "mesh",
        "setup" => "setup",
        "sweep" => "frequencies",
        _ => "conductors",
    }
}
#[derive(Clone)]
pub enum Kind {
    Number,
    Integer,
    Numbers,
    Names,
    Text,
    Choice(Vec<&'static str>),
    ReadOnly,
}
pub struct Field {
    pub path: String,
    pub label: String,
    pub value: String,
    pub kind: Kind,
}
fn field(path: &str, label: &str, v: &Value, kind: Kind) -> Field {
    let value = match &kind {
        Kind::Numbers | Kind::Names => v
            .as_array()
            .into_iter()
            .flatten()
            .map(|n| {
                n.as_str()
                    .map(str::to_owned)
                    .unwrap_or_else(|| n.to_string())
            })
            .collect::<Vec<_>>()
            .join(", "),
        _ => v.as_str().map(str::to_owned).unwrap_or_else(|| {
            if v.is_null() {
                String::new()
            } else {
                v.to_string()
            }
        }),
    };
    Field {
        path: path.into(),
        label: label.into(),
        value,
        kind,
    }
}
fn root(w: &Workspace, section: &str, id: &str) -> Result<Value> {
    Ok(match section {
        "boundary"=>w.scene["boundary"].clone(),"mesh"=>w.scene["mesh"].clone(),
        "setup"=>{let mut s=w.settings.clone();s["solver"]=json!(w.solver);s},
        "frequencies"=>json!({"frequencies_hz":w.scene["frequencies_hz"]}),
        "excitations"=>w.scene["excitations"].get(0).cloned().unwrap_or_else(||json!({"id":"source1","kind":"lumped_voltage","port_id":w.scene["ports"][0]["id"],"amplitude_v":1.,"phase_rad":0.})),
        _=>w.scene[section].as_array().and_then(|a|a.iter().find(|v|v["id"]==id)).cloned().ok_or("Select a property item")?,
    })
}
pub fn fields(w: &Workspace, section: &str, id: &str) -> Result<Vec<Field>> {
    let r = root(w, section, id)?;
    let mut f = vec![];
    let mut add = |p: &str, label: &str, kind: Kind| {
        f.push(field(p, label, r.pointer(p).unwrap_or(&Value::Null), kind))
    };
    match section {
        "materials" => {
            add("/id", "Material name", Kind::ReadOnly);
            for (p, label) in [
                ("epsilon_r", "Relative permittivity"),
                ("mu_r", "Relative permeability"),
            ] {
                if r.get(format!("{p}_diagonal")).is_some() {
                    for (i, axis) in ["X", "Y", "Z"].iter().enumerate() {
                        add(
                            &format!("/{p}_diagonal/{i}"),
                            &format!("{label} · {axis}"),
                            Kind::Number,
                        );
                    }
                } else {
                    add(&format!("/{p}"), label, Kind::Number);
                }
            }
            add(
                "/loss/kind",
                "Loss model",
                Kind::Choice(vec!["conductivity", "loss_tangent"]),
            );
            let p = if r["loss"]["kind"] == "conductivity" {
                "sigma_s_m"
            } else {
                "tan_delta"
            };
            f.push(field(
                "/loss_value",
                "Loss value (S/m for conductivity; dimensionless tangent)",
                &r["loss"][p],
                Kind::Number,
            ));
        }
        "conductors" | "dielectrics" => {
            add("/id", "Object name", Kind::ReadOnly);
            if r.get("material_id").is_some() {
                add("/material_id", "Material assignment", Kind::Text);
            }
            for (i, label) in [
                "X minimum",
                "X maximum",
                "Y minimum",
                "Y maximum",
                "Z minimum",
                "Z maximum",
            ]
            .iter()
            .enumerate()
            {
                add(
                    &format!("/bounds_m/{i}"),
                    &format!("{label} (m)"),
                    Kind::Number,
                );
            }
        }
        "ports" => {
            add("/id", "Port name", Kind::Text);
            add("/type", "Port type", Kind::ReadOnly);
            add("/reference_ohm", "Reference impedance (Ω)", Kind::ReadOnly);
            add("/deembed_m", "Deembedding (m)", Kind::ReadOnly);
            add(
                "/positive_conductor_ids",
                "Positive terminal IDs (comma separated)",
                Kind::Names,
            );
            add(
                "/negative_conductor_ids",
                "Return terminal IDs (comma separated)",
                Kind::Names,
            );
            for (i, label) in [
                "X minimum",
                "X maximum",
                "Y minimum",
                "Y maximum",
                "Z minimum",
                "Z maximum",
            ]
            .iter()
            .enumerate()
            {
                add(
                    &format!("/sheet_bounds_m/{i}"),
                    &format!("Port sheet {label} (m)"),
                    Kind::Number,
                );
            }
            for (i, end) in ["Start", "End"].iter().enumerate() {
                for (j, axis) in ["X", "Y", "Z"].iter().enumerate() {
                    add(
                        &format!("/integration_line_m/{i}/{j}"),
                        &format!("Voltage path {end} {axis} (m)"),
                        Kind::Number,
                    );
                }
            }
            f.push(field(
                "/representation",
                "Port field representation",
                &r.get("representation")
                    .cloned()
                    .unwrap_or_else(|| json!("backend_default")),
                Kind::Choice(vec![
                    "backend_default",
                    "uniform_current_profile_v1",
                    "uniform_tangential_electric_mode_v1",
                    "single_mode_tangential_trace_v1",
                ]),
            ));
        }
        "excitations" => {
            add("/id", "Source name", Kind::Text);
            add("/port_id", "Assigned port", Kind::Text);
            add(
                "/kind",
                "Source kind",
                Kind::Choice(vec!["lumped_voltage", "lumped_current"]),
            );
            add("/phase_rad", "Phase (rad)", Kind::Number);
            let p = if r["kind"] == "lumped_current" {
                "amplitude_a"
            } else {
                "amplitude_v"
            };
            f.push(field(
                "/amplitude",
                "Amplitude (V for voltage; A for current)",
                &r[p],
                Kind::Number,
            ));
        }
        "boundary" => {
            add(
                "/type",
                "Exterior boundary",
                Kind::Choice(vec!["open", "faces"]),
            );
            add("/padding_m", "Air padding (m)", Kind::Number);
            for face in ["x_low", "x_high", "y_low", "y_high", "z_low", "z_high"] {
                let value = r["faces"][face].as_str().unwrap_or("pml");
                f.push(field(
                    &format!("/faces/{face}"),
                    &format!("{face} (used for six-face boundaries)"),
                    &json!(value),
                    Kind::Choice(vec!["pml", "pec", "pmc", "mur", "periodic"]),
                ));
            }
        }
        "mesh" => {
            add("/pml_cells", "PML layers (cells)", Kind::Integer);
            for axis in ["x", "y", "z"] {
                add(
                    &format!("/axes_m/{axis}"),
                    &format!("{axis} grid nodes (m, comma separated)"),
                    Kind::Numbers,
                );
            }
        }
        "frequencies" => add(
            "/frequencies_hz",
            "Frequency samples (Hz, comma separated)",
            Kind::Numbers,
        ),
        "setup" => {
            add(
                "/solver",
                "Solver route",
                Kind::Choice(vec!["harp_v1", "witwin_maxwell", "pngf", "ansys_pyaedt"]),
            );
            for (p, label, kind) in [
                ("seconds", "Wall-time budget (s)", Kind::Number),
                ("duration_ns", "Physical duration (ns)", Kind::Number),
                ("time_steps", "Step limit", Kind::Integer),
                ("host_memory_bytes", "Host RAM limit (bytes)", Kind::Integer),
                ("device_memory_bytes", "VRAM limit (bytes)", Kind::Integer),
                ("storage_bytes", "Storage limit (bytes)", Kind::Integer),
            ] {
                add(&format!("/{p}"), label, kind);
            }
            if r.get("harp_mode").is_some() {
                add(
                    "/harp_mode",
                    "HARP mode request",
                    Kind::Choice(vec!["direct", "hybrid", "hybrid_response", "adaptive"]),
                );
            }
            if r.get("numerical_profile_id").is_some() {
                add(
                    "/numerical_profile_id",
                    "Frozen runtime profile",
                    Kind::ReadOnly,
                );
            }
        }
        _ => return Err("Unsupported property category".into()),
    }
    Ok(f)
}

pub(crate) fn parse(text: &str, kind: &Kind) -> Result<Value> {
    let number = |s: &str| {
        s.trim()
            .parse::<f64>()
            .ok()
            .filter(|n| n.is_finite())
            .map(|n| json!(n))
            .ok_or_else(|| "Finite numeric value required".to_owned())
    };
    match kind {
        Kind::Number => number(text),
        Kind::Integer => text
            .trim()
            .parse::<u64>()
            .map(|v| json!(v))
            .map_err(|_| "Nonnegative whole number required".into()),
        Kind::Numbers => text
            .split([',', '\n', ';'])
            .filter(|s| !s.trim().is_empty())
            .map(number)
            .collect::<Result<Vec<_>>>()
            .map(Value::Array),
        Kind::Names => Ok(Value::Array(
            text.split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|s| json!(s))
                .collect(),
        )),
        Kind::Text => Ok(json!(text.trim())),
        Kind::Choice(options) if options.contains(&text) => Ok(json!(text)),
        _ => Err("Property is read-only or choice is invalid".into()),
    }
}

/// All edits are checked on a clone. Validation failure leaves workspace untouched.
pub fn apply(w: &mut Workspace, section: &str, id: &str, draft: &Draft) -> Result<()> {
    w.editable()?;
    let definitions = fields(w, section, id)?;
    let mut r = root(w, section, id)?;
    let mut parsed = BTreeMap::new();
    for (path, text) in draft {
        let field = definitions
            .iter()
            .find(|f| f.path == *path)
            .ok_or("Unknown property")?;
        parsed.insert(
            path.clone(),
            parse(text, &field.kind).map_err(|e| format!("{}: {e}", field.label))?,
        );
    }
    if section == "materials" {
        let kind = parsed
            .remove("/loss/kind")
            .unwrap_or_else(|| r["loss"]["kind"].clone());
        let value = parsed.remove("/loss_value").unwrap_or_else(|| {
            if kind != r["loss"]["kind"] {
                json!(0.)
            } else {
                r["loss"][if kind == "conductivity" {
                    "sigma_s_m"
                } else {
                    "tan_delta"
                }]
                .clone()
            }
        });
        r["loss"] = if kind == "conductivity" {
            json!({"kind":kind,"sigma_s_m":value})
        } else {
            json!({"kind":kind,"tan_delta":value})
        };
    }
    if section == "excitations" {
        let kind = parsed.remove("/kind").unwrap_or_else(|| r["kind"].clone());
        if kind != r["kind"] && !parsed.contains_key("/amplitude") {
            return Err(
                "Enter an amplitude in the new source units when changing source kind".into(),
            );
        }
        let value = parsed.remove("/amplitude").unwrap_or_else(|| {
            r[if r["kind"] == "lumped_current" {
                "amplitude_a"
            } else {
                "amplitude_v"
            }]
            .clone()
        });
        r.as_object_mut().unwrap().remove("amplitude_a");
        r.as_object_mut().unwrap().remove("amplitude_v");
        r["kind"] = kind.clone();
        r[if kind == "lumped_current" {
            "amplitude_a"
        } else {
            "amplitude_v"
        }] = value;
    }
    if section == "ports"
        && let Some(representation) = parsed.remove("/representation")
    {
        if representation == "backend_default" {
            r.as_object_mut()
                .ok_or("Port object required")?
                .remove("representation");
        } else {
            r["representation"] = representation;
        }
    }
    if section == "boundary" {
        let kind = parsed.remove("/type").unwrap_or_else(|| r["type"].clone());
        r["type"] = kind.clone();
        if kind == "faces" && r.get("faces").is_none() {
            r["faces"] = json!({"x_low":"pml","x_high":"pml","y_low":"pml","y_high":"pml","z_low":"pml","z_high":"pml"});
        }
        if kind == "open" {
            r.as_object_mut().unwrap().remove("faces");
            parsed.retain(|p, _| !p.starts_with("/faces/"));
        }
    }
    for (path, value) in parsed {
        *r.pointer_mut(&path).ok_or("Property path absent")? = value;
    }
    let mut candidate = w.clone();
    match section {
        "ports" => {
            crate::ports::replace(&mut candidate, id, r)?;
            *w = candidate;
            return Ok(());
        }
        "setup" => {
            candidate.solver = r["solver"].as_str().ok_or("Solver required")?.into();
            r.as_object_mut().unwrap().remove("solver");
            candidate.settings = r;
        }
        "frequencies" => candidate.scene["frequencies_hz"] = r["frequencies_hz"].clone(),
        "boundary" | "mesh" => candidate.scene[section] = r,
        "excitations" => {
            crate::ports::assign_source(&mut candidate, Some(r))?;
            *w = candidate;
            return Ok(());
        }
        _ => {
            candidate.edit_object(section, id, r)?;
            candidate.request()?;
            *w = candidate;
            return Ok(());
        }
    }
    if section != "setup" {
        candidate.scene["revision"] = json!(
            candidate.scene["revision"]
                .as_u64()
                .ok_or("Revision absent")?
                .checked_add(1)
                .ok_or("Revision overflow")?
        );
        validate_scene(&candidate.scene)?;
    }
    candidate.request()?;
    *w = candidate;
    Ok(())
}
