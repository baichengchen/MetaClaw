//! Explicit browser-local preset selection and scoped reset. No legacy browser
//! records or native artifact directories are enumerated or removed.
use super::*;
use crate::antenna_presets::{self as presets, Slot};

fn snapshot(a: &App) -> Slot {
    Slot {
        workspace: a.workspace.clone(),
        drafts: a.property_drafts.clone(),
        document: presets::portable::editor_document(&a.document).unwrap_or_else(|| a.document.clone()),
        section: a.section.clone(),
        generation: a
            .presets
            .slots
            .get(&a.presets.selected)
            .map_or(0, |s| s.generation),
        discovery: a.discovery_run.clone(),
    }
}
pub(super) fn persist(a: &App) -> Result<()> {
    let mut session = a.presets.clone();
    if presets::named(&session.selected) {
        session.slots.insert(session.selected.clone(), snapshot(a));
    }
    store(a, &session)
}
fn store(a: &App, session: &presets::Session) -> Result<()> {
    preset_storage::enqueue(a, session.persist()?)
}
pub(super) fn save_input(a: &mut App) {
    if presets::named(&a.presets.selected)
        && let Err(e) = persist(a)
    {
        a.error = true;
        a.message = e;
        if let Ok(Some(status)) = a.root.query_selector("[role=status]") {
            status.set_text_content(Some(&a.message));
            let _ = status.set_attribute("class", "notice error");
        }
    }
}
fn inspector_insert(sidebar: &Element, html: &str) -> std::result::Result<(), JsValue> {
    if let Some(heading)=sidebar.query_selector(":scope > h2")? {
        heading.insert_adjacent_html("afterend",html)
    } else {
        sidebar.insert_adjacent_html("beforeend",html)
    }
}
pub(super) fn render(a: &App) {
    let blocked = a.busy || a.restore_blocked || preset_storage::require_loaded(a).is_err() || discovery_browser::locked(a);
    if a.preset_restore_blocked
        && let Ok(Some(button)) = a.root.query_selector("[data-action=discard-invalid]")
    {
        let _ = button.set_attribute("disabled", "");
    }
    let mut html = String::from("<nav class=\"pane-tabs\" aria-label=\"Antenna presets\">");
    for id in [presets::CUSTOM, presets::METAMATERIAL, presets::METARAYBAN] {
        html.push_str(&format!("<button data-action=\"preset-select\" data-preset=\"{id}\" aria-pressed=\"{}\" {}>{}</button>",a.presets.selected==id,if a.busy||a.restore_blocked||preset_storage::require_loaded(a).is_err(){"disabled"}else{""},presets::label(id)));
    }
    html.push_str(
        "<span aria-label=\"Search mode\"><strong>Agentic Discovery (ADO)</strong></span></nav>",
    );
    html.push_str(&format!("<div class=\"preset-utilities\"><p class=\"notice\" data-preset-save-status>{}</p>",view::escape(&preset_storage::status(a))));
    if presets::named(&a.presets.selected) {
        if let Ok(Some(sidebar)) = a.root.query_selector("aside.properties") {
            let _=inspector_insert(&sidebar,&format!("<section><h3>Field output sampling</h3><p>Optional 7 × 7 x–y slice in an air cell above the geometry, with the complete z interpolation support clear of materials and PML. All E/H components at the first, middle and last RF frequency; all RF frequencies remain requested. This changes output sampling only. Runtime readiness checks every point's full support.</p><button data-action=\"preset-observer\" {}>Use above-geometry E/H slice</button><button data-action=\"preset-observer-remove\" {}>Remove field observer</button><p>{}</p></section>",if blocked||a.workspace.editable().is_err(){"disabled"}else{""},if blocked||a.workspace.editable().is_err()||a.workspace.settings.get("field_observer").is_none(){"disabled"}else{""},if a.workspace.settings.get("field_observer").is_some(){"Explicit point observer is included in the next exact request."}else{"No field observer is requested."}));
        }
        if let Some(id) = a.workspace.selected.as_deref()
            && let Some(conductor) = a.workspace.scene["conductors"]
                .as_array()
                .and_then(|cs| cs.iter().find(|c| c["id"] == id && c["role"] == "design"))
            && let Ok(Some(sidebar)) = a.root.query_selector("aside.properties")
        {
            let included = a.workspace.scene["initial_conductor_ids"]
                .as_array()
                .is_some_and(|ids| ids.contains(&conductor["id"]));
            let _=inspector_insert(&sidebar,&format!("<section><h3>Candidate copper</h3><p>{}: {} in the current candidate.</p><button data-action=\"preset-copper\" {}>{} selected copper</button></section>",view::escape(id),if included{"included"}else{"not included"},if blocked||a.workspace.editable().is_err(){"disabled"}else{""},if included{"Remove"}else{"Include"}));
        }
        html.push_str(&format!("<details class=\"notice\"><summary>Preset ownership · {}</summary><p>This browser retains each preset's edited model, pending properties and recorded job separately. No bundled result is imported. Reset discards only this preset's saved content in this browser. Other presets, custom work and runtime scientific files remain available.</p><button data-action=\"preset-reset\" {}>Reset selected preset</button><button data-action=\"preset-request\">Export exact solver input</button></details>",presets::label(&a.presets.selected),if blocked||a.workspace.editable().is_err(){"disabled"}else{""}));
    }
    if presets::named(&a.presets.selected) {
        html.push_str("<details class=\"notice\"><summary>Portable named workspace</summary><p>Export the complete current draft and recorded discovery/RF/E/H. To open a package from another origin, paste it in Advanced document, select the same preset and exact observer/settings, then import. Import preserves the current editable draft and performs no runtime request.</p><button data-action=\"preset-package-export\">Export complete named workspace</button><button data-action=\"preset-package-import\">Import matching recorded workspace</button></details>");
    }
    html.push_str("</div>");
    if let Ok(Some(header)) = a.root.query_selector("header.titlebar") {
        let _ = header.insert_adjacent_html("afterend", &html);
    }
    if presets::named(&a.presets.selected) {
        if let Ok(Some(load)) = a.root.query_selector("[data-action=load-profile]") {
            let _ = load.set_attribute("disabled", "");
        }
        if let Ok(Some(evaluate)) = a.root.query_selector("[data-action=evaluate]") {
            if a.presets.selected == presets::METAMATERIAL {
                evaluate.set_text_content(Some("Start discovery"));
                let _ = evaluate.set_attribute("data-action", "discovery-start");
                if discovery_browser::can_start(a).is_ok() {
                    let _ = evaluate.remove_attribute("disabled");
                } else {
                    let _ = evaluate.set_attribute("disabled", "");
                }
            } else {
                evaluate.set_text_content(Some("Evaluate current design"));
                if a.workspace.solver != "harp_v1" {
                    let _ = evaluate.set_attribute("disabled", "");
                }
            }
        }
    }
    if presets::named(&a.presets.selected) {
        if let Ok(Some(solver)) = a.root.query_selector("select#solver") {
            let _ = solver.insert_adjacent_html("beforebegin", "<input type=\"hidden\" id=\"solver\" value=\"harp_v1\"><p>HARP owns this preset's new evaluations.</p>");
            solver.remove();
        }
        if let Ok(Some(properties)) = a.root.query_selector("aside.properties") {
            let _ = inspector_insert(&properties, &format!("<label>Design name<input data-preset-field=\"name\" aria-label=\"Design name\" value=\"{}\"><span data-draft-revision>Revision {}</span></label><button data-action=\"preset-name\" {}>Apply design name</button>",view::escape(a.property_drafts.get("__preset__").and_then(|d|d.get("name")).map(String::as_str).unwrap_or(a.workspace.scene["name"].as_str().unwrap_or(""))),a.workspace.scene["revision"],if blocked {"disabled"}else{""}));
        }
        if a.presets.selected == presets::METAMATERIAL {
            if let Ok(Some(properties)) = a.root.query_selector("aside.properties") {
                let _=inspector_insert(&properties,&format!("<section><h3>Target-frequency point samples</h3><p>Explicit 49-point E/H slice at 2.45, 5.5 and 6.5 GHz. Complete 121-sample RF scan is retained. Earlier first/middle/last field samples remain distinct.</p><button data-action=\"preset-observer-targets\" {}>Use target-frequency E/H slice</button></section>",if blocked||a.workspace.editable().is_err(){"disabled"}else{""}));
            }
        }
    }
    if a.presets.selected == presets::METAMATERIAL
        && let Ok(Some(sidebar)) = a.root.query_selector("aside.properties")
    {
        let _ = sidebar.insert_adjacent_html(
            "beforeend",
            &crate::discovery::render(
                a.property_drafts.get("__preset__"),
                blocked || a.workspace.editable().is_err(),
            ),
        );
        let support = &a.workspace.scene["provenance"]["support"];
        let current = if support["kind"] == "solid" {
            "solid".into()
        } else {
            support["wall_thickness_mm"].to_string()
        };
        let selected = a
            .property_drafts
            .get("__preset__")
            .and_then(|d| d.get("support"))
            .unwrap_or(&current);
        let mut controls = String::from(
            "<section><h3>PLA support</h3><label>Support and wall thickness<select data-preset-field=\"support\">",
        );
        for (value, label) in [
            ("solid", "Solid PLA"),
            ("0.5", "Hollow · 0.5 mm"),
            ("1", "Hollow · 1 mm"),
            ("1.5", "Hollow · 1.5 mm"),
            ("2", "Hollow · 2 mm"),
        ] {
            controls.push_str(&format!(
                "<option value=\"{value}\" {}>{label}</option>",
                if selected == value { "selected" } else { "" }
            ));
        }
        controls.push_str(&format!("</select></label><button data-action=\"preset-support\" {}>Apply support</button><p>The finite strip, constant loss tangent, source and all 121 frequencies retain their declared values. Readiness is checked for the resulting complete scene.</p></section>",if blocked||a.workspace.editable().is_err(){"disabled"}else{""}));
        let _ = inspector_insert(&sidebar, &controls);
    }
    let _ = a
        .root
        .set_attribute("data-antenna-preset", &a.presets.selected);
    discovery_browser::render(a);
}
pub(super) fn handle(app: Shared, action: &str, target: &Element) -> Result<()> {
    let mut a = app.borrow_mut();
    preset_storage::require_loaded(&a)?;
    if a.busy || (a.restore_blocked && action != "preset-package-export") {
        return Err(
            "Resolve the pending request or refused saved state before changing presets".into(),
        );
    }
    a.document = value("document");
    a.error = false;
    match action {
        "preset-package-export" => {
            let slot = snapshot(&a);
            let text = presets::portable::export(&a.presets.selected, &slot)?;
            a.prepare_download(&text, "named-antenna-workspace.json")?;
            a.document = text;
            a.message = "Complete named workspace exported with its draft, recorded discovery and native RF/E/H. No storage write or runtime request was made.".into();
        }
        "preset-package-import" => {
            let id = a.presets.selected.clone();
            let current = snapshot(&a);
            let next = presets::portable::import(&id, &current, &a.document)?;
            let mut session = a.presets.clone();
            session.slots.insert(id, next.clone());
            store(&a, &session)?;
            a.presets = session;
            activate(&mut a, next);
            a.message = "Portable recorded result opened for the exact current input. Drafts and native identities are retained; no runtime was contacted. Wait for the complete save before closing.".into();
        }
        "preset-select" => {
            let id = target.get_attribute("data-preset").ok_or("Preset absent")?;
            let mut session = a.presets.clone();
            if presets::named(&session.selected) {
                session.slots.insert(session.selected.clone(), snapshot(&a));
            }
            let mut custom = a.custom_slot.clone();
            if session.selected == presets::CUSTOM {
                a.persist()?;
                custom = snapshot(&a);
            }
            session.select(&id)?;
            let mut next = if id == presets::CUSTOM {
                custom.clone()
            } else {
                session.slots[&id].clone()
            };
            next.workspace.pane = a.workspace.pane.clone();
            if presets::named(&id) {
                session.slots.insert(id.clone(), next.clone());
            }
            store(&a, &session)?;
            a.custom_slot = custom;
            a.presets = session;
            a.restore_blocked = id == presets::CUSTOM && a.custom_restore_blocked;
            activate(&mut a, next);
            a.message = format!(
                "{} selected. Its own draft and recorded owner are retained; pane selection is unchanged. No solve requested.",
                presets::label(&id)
            );
        }
        "preset-reset" => {
            let mut session = a.presets.clone();
            let id = session.selected.clone();
            if presets::named(&id) {
                session.slots.insert(id.clone(), snapshot(&a));
            }
            session.reset(&id)?;
            store(&a, &session)?;
            let next = session.slots[&id].clone();
            a.presets = session;
            activate(&mut a, next);
            a.message="Selected named demo reset. No prior result is attached. Other browser work and raw runtime evidence were preserved.".into();
        }
        "preset-name" => {
            a.workspace.editable()?;
            let name = a
                .property_drafts
                .get("__preset__")
                .and_then(|d| d.get("name"))
                .cloned()
                .ok_or("Enter a design name")?;
            let mut scene = a.workspace.scene.clone();
            scene["name"] = json!(name);
            scene["revision"] = json!(
                scene["revision"]
                    .as_u64()
                    .ok_or("Revision absent")?
                    .checked_add(1)
                    .ok_or("Revision exhausted")?
            );
            a.workspace.replace_scene(scene)?;
            a.changed();
            a.document = view::pretty(&a.workspace.scene);
            a.persist()?;
            a.message =
                "Preset name committed; earlier result remains with its exact recorded scene."
                    .into();
        }
        "preset-support" => {
            let choice = a
                .property_drafts
                .get("__preset__")
                .and_then(|d| d.get("support"))
                .cloned()
                .ok_or("Choose a PLA support first")?;
            let mut next = a.workspace.clone();
            presets::support(&mut next, &choice)?;
            a.workspace = next;
            a.changed();
            a.document = view::pretty(&a.workspace.scene);
            a.persist()?;
            a.message="PLA material partition applied atomically. Exact port/source and frequency roster retained; readiness cleared.".into();
        }
        "preset-copper" => {
            a.workspace.editable()?;
            let id = a
                .workspace
                .selected
                .clone()
                .ok_or("Select a design conductor")?;
            if !a.workspace.scene["conductors"]
                .as_array()
                .is_some_and(|cs| cs.iter().any(|c| c["id"] == id && c["role"] == "design"))
            {
                return Err(
                    "Only design conductors can be selected; fixed port conductors remain present"
                        .into(),
                );
            }
            let mut next = a.workspace.scene.clone();
            let ids = next["initial_conductor_ids"]
                .as_array_mut()
                .ok_or("Candidate selection absent")?;
            if ids.contains(&json!(id)) {
                ids.retain(|v| v != &id);
            } else {
                ids.push(json!(id));
                ids.sort_by(|a, b| a.as_str().cmp(&b.as_str()));
            }
            next["revision"] = json!(
                next["revision"]
                    .as_u64()
                    .ok_or("Revision absent")?
                    .checked_add(1)
                    .ok_or("Revision exhausted")?
            );
            a.workspace.replace_scene(next)?;
            a.workspace.selected = Some(id);
            a.changed();
            a.document = view::pretty(&a.workspace.scene);
            a.persist()?;
            a.message="Candidate copper selection committed after complete scene validation. Native mesh/source admission remains required.".into();
        }
        "preset-observer" | "preset-observer-targets" | "preset-observer-remove" => {
            a.workspace.editable()?;
            let mut next = a.workspace.clone();
            if action == "preset-observer-targets" {
                next.settings["field_observer"] =
                    crate::antenna_fields::target_observer(&next.scene)?;
            } else if action == "preset-observer" {
                next.settings["field_observer"] =
                    crate::antenna_fields::demo_observer(&next.scene)?;
            } else {
                next.settings
                    .as_object_mut()
                    .ok_or("Settings absent")?
                    .remove("field_observer");
            }
            next.request()?;
            a.workspace = next;
            a.changed();
            a.persist()?;
            a.message="Output sampling updated. Scene, candidate, source, full RF roster and duration remain unchanged; previous results are hidden until their exact settings match.".into();
        }
        "preset-request" => {
            let text = metaclaw_contracts::yaml_output::encode(
                &a.workspace.request()?,
                model::MAX_DOCUMENT,
            )
            .map_err(|e| e.to_string())?;
            a.document = text.clone();
            a.prepare_download(&text, "antenna-input.yaml")?;
            a.persist()?;
            a.message =
                "Exact scene, candidate and execution settings exported. No solver requested."
                    .into();
        }
        "preset-discovery-export" => {
            if a.presets.selected != presets::METAMATERIAL {
                return Err("Discovery review belongs to Metamaterial's sole owner".into());
            }
            let command =
                crate::discovery::command(&a.workspace, a.property_drafts.get("__preset__"))?;
            let text = metaclaw_contracts::yaml_output::encode(
                &serde_json::to_value(command).map_err(|e| e.to_string())?,
                model::MAX_DOCUMENT,
            )
            .map_err(|e| e.to_string())?;
            a.document = text.clone();
            a.prepare_download(&text, "discovery-command.yaml")?;
            a.persist()?;
            a.message="Structurally valid discovery command exported with the exact scene, candidate and settings. Runtime physical catalogue, model identity and campaign admission remain required; no work started.".into();
        }
        _ => return Err("Unknown preset action".into()),
    }
    a.render();
    Ok(())
}
pub(super) fn activate(a: &mut App, slot: Slot) {
    a.workspace = slot.workspace;
    a.property_drafts = slot.drafts;
    a.document = slot.document;
    a.section = slot.section;
    a.discovery_run = slot.discovery;
    a.object_undo = None;
    a.readiness = None;
    a.ready_request = None;
    a.field_view = None;
}
