//! Browser storage and authoring actions; canonical transactions live in array_remote.
use super::*;
use crate::array4x4::{Work, draft, text};
pub(super) fn load(app: Shared) {
    spawn_local(async move {
        let saved = crate::browser_storage::read_for("rfic-array4x4").await;
        let mut a = app.borrow_mut();
        match saved {
            Ok(Some(raw)) => {
                a.array_store.saved = Some(raw.clone());
                match crate::array4x4::Session::restore(&raw) {
                    Ok(s) => a.array = s,
                    Err(e) => {
                        a.array_document = raw;
                        a.array_store.blocked = true;
                        a.array_store.error = Some(format!(
                            "Saved array workspace refused: {e}. Original bytes retained."
                        ));
                    }
                }
            }
            Ok(None) => {}
            Err(e) => {
                a.array_store.blocked = true;
                a.array_store.error = Some(format!(
                    "Array storage unavailable: {e}. Original bytes retained."
                ));
            }
        }
        a.array_store.loaded = true;
        let _ = a.root.set_attribute("data-array-loaded", "true");
        if a.page == "array" {
            a.render();
        }
    });
}
fn input(w: &Work, key: &str, default: &str) -> String {
    let key = if key.starts_with("new-") {
        key.into()
    } else {
        format!("entity:{}:{key}", w.selected)
    };
    w.pending
        .get(&key)
        .cloned()
        .unwrap_or_else(|| default.into())
}
fn number(w: &Work, key: &str, default: f64) -> Result<f64> {
    input(w, key, &default.to_string())
        .trim()
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
        .ok_or_else(|| format!("{key}: enter a finite value; draft retained"))
}
fn material(w: &Work, create: bool) -> Result<Value> {
    let original = if create {
        Value::Null
    } else {
        w.project()["technology"]["materials"]
            .get(&w.selected)
            .cloned()
            .ok_or("Select an existing material")?
    };
    let kind = if create {
        input(w, "new-material-kind", "dielectric")
    } else {
        text(&original["kind"]).into()
    };
    let label = input(
        w,
        if create {
            "new-material-label"
        } else {
            "material-label"
        },
        if create {
            "Custom development material"
        } else {
            text(&original["label"])
        },
    );
    let mut m = json!({"kind":kind,"model":if kind=="conductor"{"finite_conductivity"}else{"constant_complex"},"label":label,"provenance":"user_defined_development","validity":"user_defined_unqualified_constant_model"});
    m["conductivity_s_per_m"] = json!(number(
        w,
        if create {
            "new-sigma"
        } else {
            "conductivity_s_per_m"
        },
        original["conductivity_s_per_m"].as_f64().unwrap_or(0.)
    )?);
    if kind == "dielectric" {
        m["relative_permittivity"] = json!(number(
            w,
            if create {
                "new-er"
            } else {
                "relative_permittivity"
            },
            original["relative_permittivity"].as_f64().unwrap_or(3.1)
        )?);
        m["loss_tangent"] = json!(number(
            w,
            if create { "new-loss" } else { "loss_tangent" },
            original["loss_tangent"]
                .as_f64()
                .unwrap_or(if create { 0.002 } else { 0. })
        )?);
    }
    Ok(
        json!({"op":if create{"create_development_material"}else{"update_development_material"},"material_id":if create{input(w,"new-material-id","user_dielectric")}else{w.selected.clone()},"material":m}),
    )
}
pub(super) fn handle(app: Shared, action: &str, target: &Element) -> Result<()> {
    let mut a = app.borrow_mut();
    if a.array_busy {
        return Err("Wait for the owned array source request".into());
    }
    if !a.array_store.loaded {
        return Err("Wait for saved array workspace loading".into());
    }
    if a.array_store.blocked && action != "array-open" {
        return Err("Saved array session refused; copy retained text before explicitly opening a valid bundle".into());
    }
    a.error = false;
    if ["array-bit", "array-discard", "array-undo"].contains(&action) {
        a.array.work().editable()?;
    }
    let mut export: Option<(String, &str)> = None;
    let object = || {
        target
            .get_attribute("data-object")
            .ok_or("Missing array selection identity")
    };
    match action {
        "array-select" => a.array.work_mut().select(&object()?)?,
        "array-design" => {
            let id = object()?;
            if !a.array.designs.contains_key(&id) {
                return Err("Unknown retained design".into());
            }
            a.array.selected_design = id;
        }
        "array-layer" => a.array.work_mut().toggle_layer(&object()?)?,
        "array-copper" | "array-circuit" | "array-stack" => {
            a.array.pane = action.trim_start_matches("array-").into()
        }
        "array-left" => a.array.yaw_deg = (a.array.yaw_deg - 15. + 180.).rem_euclid(360.) - 180.,
        "array-right" => a.array.yaw_deg = (a.array.yaw_deg + 15. + 180.).rem_euclid(360.) - 180.,
        "array-raise" => a.array.pitch_deg = (a.array.pitch_deg + 10.).min(85.),
        "array-lower" => a.array.pitch_deg = (a.array.pitch_deg - 10.).max(5.),
        "array-zoom" => {
            a.array.zoom = if a.array.zoom >= 2. {
                1.
            } else {
                a.array.zoom + 0.5
            }
        }
        "array-fit" => {
            a.array.yaw_deg = 30.;
            a.array.pitch_deg = 40.;
            a.array.zoom = 1.;
        }
        "array-bit" => {
            let i = object()?
                .parse::<usize>()
                .ok()
                .filter(|i| *i < 16)
                .ok_or("Invalid channel bit")?;
            a.array.work_mut().bits[i] ^= 1;
        }
        "array-stage-parameter" | "array-clear-override" => {
            let scope = target
                .get_attribute("data-scope")
                .ok_or("Missing parameter scope")?;
            let owner = target
                .get_attribute("data-entity")
                .ok_or("Missing parameter owner")?;
            let name = target
                .get_attribute("data-parameter")
                .ok_or("Missing parameter name")?;
            let key = format!("param:{scope}:{owner}:{name}");
            let raw = value(&format!("array-{key}"));
            a.array.work_mut().stage_parameter(
                &scope,
                &owner,
                &name,
                &raw,
                action == "array-clear-override",
            )?;
            a.array.work_mut().pending.remove(&key);
            a.message="Parameter staged against the recorded revision. Displayed geometry and complete ports remain bound to the original bundle.".into();
        }
        "array-stage-requirement" => {
            let owner = target
                .get_attribute("data-entity")
                .ok_or("Missing requirement owner")?;
            let key = format!("param:requirement:{owner}:target");
            let raw = value(&format!("array-{key}"));
            let rationale = value(&format!("array-entity:{owner}:rationale"));
            a.array
                .work_mut()
                .stage_requirement(&owner, &raw, &rationale)?;
            a.array.work_mut().pending.remove(&key);
            a.array
                .work_mut()
                .pending
                .remove(&format!("entity:{owner}:rationale"));
            a.message = "Provisional requirement target and rationale staged. User requirements remain fixed; Apply validates the complete ordered transaction.".into();
        }
        "array-stage-material-create" | "array-stage-material-update" => {
            let op = material(a.array.work(), action == "array-stage-material-create")?;
            a.array.work_mut().stage_technology(op)?;
            a.message="Material operation added to the shared ordered draft. No technology or geometry revision committed.".into();
        }
        "array-stage-layer-thickness" | "array-stage-layer-material" => {
            let w = a.array.work();
            let id = w.selected.clone();
            let layer = crate::array4x4::rows(&w.project()["technology"], "layers")
                .iter()
                .find(|l| l["layer_id"] == id)
                .ok_or("Select a technology layer")?;
            let op = if action == "array-stage-layer-thickness" {
                json!({"op":"set_layer_thickness","layer_id":id,"thickness_m":number(w,"layer-thickness",layer["thickness_m"].as_f64().unwrap()*1e6)?*1e-6})
            } else {
                json!({"op":"assign_layer_material","layer_id":id,"material_id":input(w,"layer-material",text(&layer["material_ref"]))})
            };
            a.array.work_mut().stage_technology(op)?;
            a.message="Layer operation staged in order with geometry and materials. Canonical runtime Apply must regenerate the physical stack and ports.".into();
        }
        "array-validate" => {
            draft::validate(a.array.work(), a.array.work().draft.as_ref())?;
            if a.array.work().draft.is_some() {
                a.array.work().transaction("validate-only")?;
            }
            a.message="Ordered draft validates against its exact recorded inputs. Pending text is retained separately; no geometry committed or solve requested.".into();
        }
        "array-undo" => {
            a.array.work_mut().undo();
            a.message = "Last staged operation removed; pending text retained.".into();
        }
        "array-discard" => {
            let w = a.array.work_mut();
            w.draft = None;
            w.request_key = None;
            w.pending.clear();
            a.message =
                "Array drafts explicitly discarded. Original recorded bundle retained.".into();
        }
        "array-open" => {
            let raw = a.array_document.clone();
            a.array.open(&raw)?;
            a.array_store.blocked = false;
            a.array_store.error = None;
            a.array_document.clear();
            a.message="Canonical array bundle admitted for structural inspection. Exact original bytes retained; native/scientific evidence and history replay are not inferred.".into();
        }
        "array-open-drafts" => {
            let raw = a.array_document.clone();
            a.array.import_drafts(&raw)?;
            a.message="Original array draft/session format admitted against the loaded design revision; no geometry changed.".into();
        }
        "array-save" => {
            a.message =
                "Saving array workspace, original bundles and uncommitted drafts to IndexedDB."
                    .into()
        }
        "array-export-bundle" => {
            export = Some((
                a.array.work().source.clone(),
                "rfic-array-original-bundle.json",
            ))
        }
        "array-export-drafts" => {
            export = Some((a.array.export_drafts()?, "rfic-array-drafts.json"))
        }
        "array-export-transaction" => {
            if a.array.work().request_key.is_none() {
                let mut bytes = [0u8; 16];
                window()
                    .crypto()
                    .map_err(|_| "Browser random generator unavailable")?
                    .get_random_values_with_u8_array(&mut bytes)
                    .map_err(|_| "Browser random generator failed")?;
                a.array.work_mut().request_key = Some(format!(
                    "rust-array-{}",
                    bytes.iter().map(|b| format!("{b:02x}")).collect::<String>()
                ));
            }
            let w = a.array.work();
            export = Some((
                serde_json::to_string_pretty(&w.transaction(w.request_key.as_deref().unwrap())?)
                    .map_err(|_| "Transaction serialization failed")?,
                "rfic-array-transaction.json",
            ));
        }
        _ => return Err("Unknown array authoring action".into()),
    }
    if let Some((raw, name)) = export {
        a.prepare_download(&raw, name)?;
        a.message="Portable download prepared. Original bundle, drafts and canonical transaction are separate artifacts; no backend request made.".into();
    }
    a.render();
    if action.starts_with("array-export-")
        && let Ok(Some(details)) = a.root.query_selector("details.document")
    {
        let _ = details.set_attribute("open", "");
    }
    drop(a);
    if action != "array-validate" {
        save(app);
    }
    Ok(())
}
pub(super) fn save(app: Shared) {
    {
        let mut a = app.borrow_mut();
        if !a.array_store.loaded || a.array_store.blocked {
            return;
        }
        a.array_store.requested = true;
        if a.array_store.active {
            return;
        }
        a.array_store.active = true;
        let _ = a.root.set_attribute("data-array-saving", "true");
    }
    spawn_local(async move {
        loop {
            let snapshot = {
                let mut a = app.borrow_mut();
                a.array_store.requested = false;
                a.array
                    .persist()
                    .map(|raw| (a.array_store.saved.clone(), raw))
            };
            let result = match snapshot {
                Ok((expected, raw)) => {
                    crate::browser_storage::write_for("rfic-array4x4", expected, raw.clone())
                        .await
                        .map(|()| raw)
                }
                Err(e) => Err(e),
            };
            let mut a = app.borrow_mut();
            match result {
                Ok(raw) => {
                    a.array_store.saved = Some(raw);
                    a.array_store.error = None;
                }
                Err(e) => {
                    a.array_store.error = Some(format!(
                        "Array changes were not saved: {e}. Export this tab's draft and original bundle to retain work."
                    ));
                    a.array_store.requested = false;
                }
            }
            if a.array_store.requested {
                continue;
            }
            a.array_store.active = false;
            let _ = a.root.set_attribute("data-array-saving", "false");
            if a.page == "array"
                && let Ok(Some(status)) = a.root.query_selector("[role=status]")
            {
                if let Some(e) = &a.array_store.error {
                    status.set_text_content(Some(e));
                    let _ = status.set_attribute("class", "notice error");
                } else if a.message.starts_with("Saving array workspace") {
                    a.message="Array workspace saved to IndexedDB with exact original bundles, retained drafts and independent view state. No job requested.".into();
                    status.set_text_content(Some(&a.message));
                }
            }
            break;
        }
    });
}
