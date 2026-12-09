//! Local source authoring and portable effects. Runtime IO lives in amplifier_remote.
use super::*;
pub(super) fn load(app: Shared) {
    spawn_local(async move {
        let saved = crate::browser_storage::read_for("rfic-amplifier").await;
        let mut a = app.borrow_mut();
        match saved {
            Ok(Some(raw)) => {
                a.amplifier_store.saved = Some(raw.clone());
                match crate::amplifier::Session::restore(&raw) {
                    Ok(s) => a.amplifier = s,
                    Err(e) => {
                        a.amplifier_document = raw;
                        a.amplifier_store.blocked = true;
                        a.amplifier_store.error = Some(format!(
                            "Saved amplifier workspace refused: {e}. Original bytes retained."
                        ));
                    }
                }
            }
            Ok(None) => {}
            Err(e) => {
                a.amplifier_store.blocked = true;
                a.amplifier_store.error = Some(format!(
                    "Amplifier storage unavailable: {e}. Original bytes retained."
                ));
            }
        }
        a.amplifier_store.loaded = true;
        let _ = a.root.set_attribute("data-amplifier-loaded", "true");
        if a.page == "amplifier" {
            a.render();
        }
    });
}
pub(super) fn handle(app: Shared, action: &str, target: &Element) -> Result<()> {
    let mut a = app.borrow_mut();
    if a.amplifier_busy {
        return Err("Wait for the amplifier request and durable save".into());
    }
    if !a.amplifier_store.loaded {
        return Err("Wait for saved amplifier workspace loading".into());
    }
    if a.amplifier_store.blocked && !["amplifier-open", "amplifier-copy-retained"].contains(&action)
    {
        return Err("Saved amplifier workspace refused. Export retained text before explicitly opening a valid workspace".into());
    }
    a.error = false;
    let object = || {
        target
            .get_attribute("data-object")
            .ok_or("Missing amplifier source identity")
    };
    let mut export: Option<(String, &str)> = None;
    match action {
        "amplifier-draft" => a.amplifier.remote.displaying_result = false,
        "amplifier-result" => {
            if a.amplifier.remote.result.is_none() {
                return Err(
                    "Read an admitted recorded job first; saved references alone are not results"
                        .into(),
                );
            }
            a.amplifier.remote.displaying_result = true;
            if a.amplifier.pane == "candidate" {
                a.amplifier.pane = "core".into();
            }
        }
        "amplifier-core" | "amplifier-circuit" | "amplifier-stack" | "amplifier-candidate" => {
            a.amplifier.pane = action.trim_start_matches("amplifier-").into()
        }
        "amplifier-select" => a.amplifier.select(&object()?)?,
        "amplifier-layer" => a.amplifier.toggle_layer(&object()?)?,
        "amplifier-isolate" => a.amplifier.toggle_isolation()?,
        "amplifier-left" => {
            a.amplifier.yaw_deg = (a.amplifier.yaw_deg - 15. + 180.).rem_euclid(360.) - 180.
        }
        "amplifier-right" => {
            a.amplifier.yaw_deg = (a.amplifier.yaw_deg + 15. + 180.).rem_euclid(360.) - 180.
        }
        "amplifier-raise" => a.amplifier.pitch_deg = (a.amplifier.pitch_deg + 10.).min(85.),
        "amplifier-lower" => a.amplifier.pitch_deg = (a.amplifier.pitch_deg - 10.).max(5.),
        "amplifier-zoom" => {
            a.amplifier.zoom = if a.amplifier.zoom >= 4. {
                1.
            } else {
                a.amplifier.zoom * 2.
            }
        }
        "amplifier-fit" => {
            a.amplifier.yaw_deg = 30.;
            a.amplifier.pitch_deg = 45.;
            a.amplifier.zoom = 1.;
        }
        "amplifier-validate" | "amplifier-apply" => {
            if a.amplifier.remote.displaying_result {
                return Err("Return to Model draft to edit".into());
            }
            let mut next = a.amplifier.clone();
            let changed = next.apply()?;
            if action == "amplifier-apply" {
                next.pending.clear();
                a.amplifier = next;
                a.message=if changed{"Amplifier source project committed atomically. Copper geometry regenerated; no circuit response or extraction inferred."}else{"Amplifier draft matches committed input; revision unchanged."}.into();
            } else {
                a.message="Complete source draft validates. Project revision and displayed geometry remain unchanged until Apply.".into();
            }
        }
        "amplifier-discard" => {
            a.amplifier.pending.clear();
            a.message = "Pending amplifier text discarded; source project retained.".into();
        }
        "amplifier-open" => {
            let raw = a.amplifier_document.clone();
            a.amplifier.open(&raw)?;
            a.amplifier_store.blocked = false;
            a.amplifier_store.error = None;
            a.message="Canonical amplifier workspace admitted and geometry regenerated. Recorded run references retained without fetching or solving.".into();
        }
        "amplifier-save" => {
            a.message = "Saving amplifier workspace and pending text to IndexedDB.".into()
        }
        "amplifier-export" => {
            export = Some((a.amplifier.work.export()?, "rfic-amplifier-work.json"))
        }
        "amplifier-export-result" | "amplifier-export-recorded-input" => {
            let r = a
                .amplifier
                .remote
                .result
                .as_ref()
                .ok_or("No admitted recorded result")?;
            let (v, name) = if action == "amplifier-export-result" {
                (r, "rfic-amplifier-recorded-result.json")
            } else {
                (&r["project"], "rfic-amplifier-recorded-input.json")
            };
            export = Some((
                serde_json::to_string_pretty(v).map_err(|_| "Result export failed")?,
                name,
            ));
        }
        "amplifier-export-layout" => {
            export = Some((
                serde_json::to_string(a.amplifier.layout()).map_err(|_| "Layout export failed")?,
                if a.amplifier.pane == "candidate" {
                    "rfic-amplifier-routed-candidate.json"
                } else {
                    "rfic-amplifier-source-layout.json"
                },
            ))
        }
        "amplifier-copy-retained" => {
            export = Some((a.amplifier_document.clone(), "rfic-amplifier-retained.txt"))
        }
        _ => return Err("Unknown amplifier action".into()),
    }
    if let Some((raw, name)) = export {
        a.prepare_download(&raw, name)?;
        a.message = "Exact portable download prepared. No runtime request made.".into();
    }
    a.render();
    if (action.starts_with("amplifier-export") || action == "amplifier-copy-retained")
        && let Ok(Some(details)) = a.root.query_selector("details.document")
    {
        let _ = details.set_attribute("open", "");
    }
    drop(a);
    if action != "amplifier-validate" {
        save(app);
    }
    Ok(())
}
pub(super) fn save(app: Shared) {
    {
        let mut a = app.borrow_mut();
        if !a.amplifier_store.loaded || a.amplifier_store.blocked {
            return;
        }
        a.amplifier_store.requested = true;
        if a.amplifier_store.active {
            return;
        }
        a.amplifier_store.active = true;
        let _ = a.root.set_attribute("data-amplifier-saving", "true");
    }
    spawn_local(async move {
        loop {
            let snapshot = {
                let mut a = app.borrow_mut();
                a.amplifier_store.requested = false;
                a.amplifier
                    .persist()
                    .map(|raw| (a.amplifier_store.saved.clone(), raw))
            };
            let result = match snapshot {
                Ok((expected, raw)) => {
                    crate::browser_storage::write_for("rfic-amplifier", expected, raw.clone())
                        .await
                        .map(|()| raw)
                }
                Err(e) => Err(e),
            };
            let mut a = app.borrow_mut();
            match result {
                Ok(raw) => {
                    a.amplifier_store.saved = Some(raw);
                    a.amplifier_store.error = None;
                }
                Err(e) => {
                    a.amplifier_store.error = Some(format!(
                        "Amplifier changes were not saved: {e}. Export this tab's work to retain it."
                    ));
                    a.amplifier_store.requested = false;
                }
            }
            if a.amplifier_store.requested {
                continue;
            }
            a.amplifier_store.active = false;
            let _ = a.root.set_attribute("data-amplifier-saving", "false");
            if a.page == "amplifier"
                && let Ok(Some(status)) = a.root.query_selector("[role=status]")
            {
                if let Some(e) = &a.amplifier_store.error {
                    status.set_text_content(Some(e));
                    let _ = status.set_attribute("class", "notice error");
                } else if a.message.starts_with("Saving amplifier workspace") {
                    a.message="Amplifier workspace saved to IndexedDB with pending text and independent source/candidate views. No job requested.".into();
                    status.set_text_content(Some(&a.message));
                }
            }
            break;
        }
    });
}
