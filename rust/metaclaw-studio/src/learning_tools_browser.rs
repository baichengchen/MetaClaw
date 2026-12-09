//! Explicit paired-runtime effects and transaction-complete independent drafts.
//! Page loading reads only IndexedDB. No polling, pairing or model request occurs.
use super::*;
use crate::learning_tools::{self as tools, STORAGE_KEY};

pub(super) fn load(app: Shared) {
    spawn_local(async move {
        let saved = crate::browser_storage::read_for(STORAGE_KEY).await;
        let mut a = app.borrow_mut();
        let result = match saved {
            Ok(raw) => {
                a.tools_store.saved = raw.clone();
                a.tools.restore(raw.as_deref())
            }
            Err(e) => {
                a.tools.restored = true;
                a.tools.storage_blocked = true;
                Err(format!(
                    "Learning draft storage unavailable: {e}. Nothing was overwritten."
                ))
            }
        };
        a.tools_store.loaded = true;
        a.tools_store.blocked = a.tools.storage_blocked;
        a.tools.storage_error = result.err();
        a.tools_store.error = a.tools.storage_error.clone();
        let _ = a.root.set_attribute("data-tools-loaded", "true");
        if a.page.starts_with("tools-") {
            a.render();
        }
        drop(a);
        // Edits made while the read was pending were merged over the saved
        // document. Persist those edits with the exact read as the CAS owner.
        save(app);
    });
}

fn capture(a: &mut App) -> Result<()> {
    let mut next = a.tools.clone();
    for key in tools::field_keys(&a.tools, &a.page) {
        let id = tools::field_id(&key);
        if doc().get_element_by_id(&id).is_some() {
            next.set_field(&key, value(&id))?;
        }
    }
    a.tools = next;
    Ok(())
}

pub(super) fn edit(app: &Shared, target: &Element, event: &str) -> bool {
    let Some(key) = target.get_attribute("data-tools-field") else {
        return false;
    };
    let mut a = app.borrow_mut();
    match a.tools.set_field(&key, value(&target.id())) {
        Ok(()) => a.tools.notice = None,
        Err(e) => a.tools.notice = Some(e),
    }
    // Keep the focused input and caret while typing. Structural choices take
    // effect on change; every input event has already saved its exact draft.
    let structural = key == "calc.selected"
        || key.ends_with(".__input")
        || key.ends_with(".solve_for")
        || key.ends_with(".filter_type")
        || key == "translate.mode"
        || key.starts_with("gallery.");
    if event == "change" && (structural || a.tools.notice.is_some()) {
        a.render();
    } else {
        for (id, stale) in a.tools.live(&a.page) {
            if let Some(e) = doc().get_element_by_id(&id) {
                if stale {
                    let _ = e.remove_attribute("hidden");
                } else {
                    let _ = e.set_attribute("hidden", "");
                }
            }
        }
    }
    drop(a);
    save(app.clone());
    true
}

pub(super) fn handle(app: Shared, action: &str, target: &Element) -> Result<()> {
    let mut a = app.borrow_mut();
    if !a.tools_store.loaded {
        return Err("Wait for saved Learning drafts to open".into());
    }
    capture(&mut a)?;
    a.tools.notice = None;
    if let Some(page) = action.strip_prefix("tools-page-") {
        let page = format!("tools-{page}");
        tools::path_for_page(&page).ok_or("Unknown Learning page")?;
        a.page = page;
        a.render();
        drop(a);
        save(app);
        return Ok(());
    }
    if action == "tools-storage-discard" {
        if a.tools_store.active {
            return Err("Wait for the current draft save".into());
        }
        if a.tools_store.saved.is_none() {
            return Err("Storage could not be read. Reload after restoring storage access; an unknown draft cannot be overwritten.".into());
        }
        // The ensuing write still compares with the exact raw bytes opened by
        // this tab. A conflicting tab is never silently discarded.
        a.tools.storage_blocked = false;
        a.tools.storage_error = None;
        a.tools_store.blocked = false;
        a.tools_store.error = None;
        a.render();
        drop(a);
        save(app);
        return Ok(());
    }
    if action == "tools-touchstone-csv" {
        let response = a
            .tools
            .data
            .get("touchstone")
            .ok_or("Parse a network first")?;
        let csv = tools::touchstone_csv(&tools::network(response)?);
        a.prepare_download(&csv, "touchstone-parsed.csv")?;
        a.render();
        return Ok(());
    }
    let arg = target.get_attribute("data-tools-arg").unwrap_or_default();
    if a.tools.local(action, &arg)? {
        a.render();
        drop(a);
        save(app);
        return Ok(());
    }
    let op = tools::remote_action(action).ok_or("Unknown Learning action")?;
    let request = a.tools.request(op)?;
    if a.tools.busy(&request.op) {
        return Err("Wait for this Learning request to finish".into());
    }
    let sequence = a.tools.begin(&request);
    a.render();
    drop(a);
    save(app.clone());
    spawn_local(async move {
        let result = api(&request.path, request.body.as_ref())
            .await
            .map_err(|e| e.message);
        let mut a = app.borrow_mut();
        let changed = a.tools.complete(&request.op, sequence, result);
        if a.page.starts_with("tools-") {
            a.render();
        }
        drop(a);
        if changed {
            save(app);
        }
    });
    Ok(())
}

fn save(app: Shared) {
    {
        let mut a = app.borrow_mut();
        if !a.tools_store.loaded || a.tools_store.blocked {
            return;
        }
        a.tools_store.requested = true;
        if a.tools_store.active {
            return;
        }
        a.tools_store.active = true;
        let _ = a.root.set_attribute("data-tools-saving", "true");
    }
    spawn_local(async move {
        loop {
            let snapshot = {
                let mut a = app.borrow_mut();
                a.tools_store.requested = false;
                a.tools
                    .saved()
                    .map(|raw| (a.tools_store.saved.clone(), raw))
            };
            let result = match snapshot {
                Ok((Some(expected), raw)) if expected == raw => Ok(raw),
                Ok((expected, raw)) => {
                    crate::browser_storage::write_for(STORAGE_KEY, expected, raw.clone())
                        .await
                        .map(|()| raw)
                }
                Err(e) => Err(e),
            };
            let mut a = app.borrow_mut();
            match result {
                Ok(raw) => {
                    a.tools_store.saved = Some(raw);
                    a.tools_store.error = None;
                    a.tools.storage_error = None;
                }
                Err(e) => {
                    a.tools_store.error = Some(e.clone());
                    a.tools.storage_error = Some(e);
                    a.tools_store.blocked = true;
                    a.tools.storage_blocked = true;
                    a.tools_store.requested = false;
                    if a.page.starts_with("tools-") {
                        a.render();
                    }
                }
            }
            if !a.tools_store.requested {
                a.tools_store.active = false;
                let _ = a.root.set_attribute("data-tools-saving", "false");
                break;
            }
        }
    });
}
