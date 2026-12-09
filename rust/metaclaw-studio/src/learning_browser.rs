//! Explicit analytical actions and transaction-complete per-method draft saves.
//! Loading reads browser storage only; no model, network or native solver calls.
use super::*;
use crate::learning::workspace::{self as work, STORAGE_KEY};

pub(super) fn render(a: &App) -> String {
    format!(
        "<div data-learning-loaded=\"{}\"><p data-learning-storage-status>{}</p>{}</div>",
        a.learning_store.loaded,
        storage_text(a),
        work::render(&a.learning, &a.learning_document)
    )
}
fn storage_text(a: &App) -> &'static str {
    if !a.learning_store.loaded {
        "Opening saved method drafts…"
    } else if a.learning_store.blocked {
        "Draft save blocked. Export work before reloading."
    } else if a.learning_store.active {
        "Saving method drafts…"
    } else {
        "Method draft storage is current."
    }
}
fn clear_export(a: &mut App) {
    if a.lens_export_page == "learning"
        && let Some(url) = a.lens_export_url.take()
    {
        let _ = web_sys::Url::revoke_object_url(&url);
    }
}
pub(super) fn load(app: Shared) {
    spawn_local(async move {
        let raw = crate::browser_storage::read_for(STORAGE_KEY).await;
        let mut a = app.borrow_mut();
        let result = match raw {
            Ok(raw) => {
                a.learning_store.saved = raw.clone();
                a.learning.restore(raw.as_deref())
            }
            Err(e) => {
                a.learning.restored = true;
                Err(e)
            }
        };
        a.learning_store.loaded = true;
        if let Err(e) = result {
            a.learning_store.blocked = true;
            a.learning_store.error = Some(e.clone());
            a.learning.storage_error = Some(e);
        }
        if a.page == "learning" {
            a.render();
        }
        drop(a);
        save(app);
    });
}
fn text(target: &Element) -> String {
    if let Some(t) = target.dyn_ref::<HtmlInputElement>() {
        t.value()
    } else if let Some(t) = target.dyn_ref::<HtmlSelectElement>() {
        t.value()
    } else if let Some(t) = target.dyn_ref::<HtmlTextAreaElement>() {
        t.value()
    } else {
        String::new()
    }
}
pub(super) fn edit(app: &Shared, target: &Element, event: &str) -> bool {
    if target.has_attribute("data-learning-document") {
        app.borrow_mut().learning_document = text(target);
        return true;
    }
    if target.id() == "learning-method" {
        if event == "change" {
            let mut a = app.borrow_mut();
            let result = a.learning.select(&text(target));
            clear_export(&mut a);
            a.learning.notice = result.err();
            a.render();
            drop(a);
            save(app.clone());
        }
        return true;
    }
    let mut a = app.borrow_mut();
    let result = if let Some(key) = target.get_attribute("data-learning-parameter") {
        a.learning.edit_input(&key, &text(target))
    } else if let Some(key) = target.get_attribute("data-learning-component-value") {
        a.learning.edit_component(&key, &text(target))
    } else if let Some(key) = target.get_attribute("data-learning-sweep") {
        a.learning.edit_sweep(&key, &text(target))
    } else {
        return false;
    };
    a.learning.notice = result.err();
    clear_export(&mut a);
    if let Ok(Some(link)) = a.root.query_selector("#lens-download") {
        link.remove();
    }
    // Preserve input/caret while typing; remove stale results immediately.
    if let Ok(Some(result)) = a.root.query_selector("[data-learning-result]") {
        if a.learning.current().calculation.is_none() {
            result.set_inner_html("<p>Inputs changed. Calculate to show the current result.</p>");
        } else if a.learning.current().sweep_rows.is_none()
            && let Ok(Some(sweep)) = result.query_selector("[data-learning-sweep-result]")
        {
            sweep.set_inner_html(
                "<p>Sweep settings changed. Calculate sweep to show current samples.</p>",
            );
        }
    }
    drop(a);
    save(app.clone());
    true
}
pub(super) fn handle(app: Shared, action: &str, _target: &Element) -> Result<()> {
    let mut a = app.borrow_mut();
    if !a.learning_store.loaded {
        return Err("Wait for saved method drafts to open".into());
    }
    if let Some(e) = doc().get_element_by_id("learning-document") {
        a.learning_document = text(&e);
    }
    let result = (|| -> Result<()> {
        match action {
            "learning-calculate" => {
                clear_export(&mut a);
                a.learning.calculate()?;
            }
            "learning-sweep" => {
                clear_export(&mut a);
                a.learning.calculate_sweep()?;
            }
            "learning-reset-components" => {
                clear_export(&mut a);
                a.learning.clear_components();
            }
            "learning-save" => {
                if a.learning_store.blocked {
                    return Err("Saved method storage is blocked; export the draft and reload before saving".into());
                }
            }
            "learning-import" => {
                let mut next = work::State::default();
                next.restore(Some(&a.learning_document))?;
                next.storage_error = a.learning_store.error.clone();
                a.learning = next;
                clear_export(&mut a);
            }
            "learning-csv" => {
                let csv = a.learning.csv()?;
                a.learning_document = csv.clone();
                a.prepare_download(&csv, "rf-method-sweep.csv")?;
            }
            other => {
                let kind = other
                    .strip_prefix("learning-export-")
                    .ok_or("Unknown Learning action")?;
                let data = a.learning.export(kind)?;
                a.learning_document = data.clone();
                a.prepare_download(
                    &data,
                    &format!(
                        "rf-method-{kind}.{}",
                        if kind == "workspace" { "json" } else { "yaml" }
                    ),
                )?;
            }
        }
        Ok(())
    })();
    a.learning.notice = Some(match &result {
        Ok(()) if action == "learning-save" => {
            "Saving drafts; the IndexedDB transaction must complete before success is shown.".into()
        }
        Ok(()) => {
            "Analytical action completed. No native solver or model inference requested.".into()
        }
        Err(e) => e.clone(),
    });
    a.render();
    drop(a);
    save(app);
    result
}
fn save(app: Shared) {
    {
        let mut a = app.borrow_mut();
        if !a.learning_store.loaded || a.learning_store.blocked {
            return;
        }
        a.learning_store.requested = true;
        if a.learning_store.active {
            return;
        }
        a.learning_store.active = true;
        if let Ok(Some(status)) = a.root.query_selector("[data-learning-storage-status]") {
            status.set_text_content(Some(storage_text(&a)));
        }
    }
    spawn_local(async move {
        loop {
            let snapshot = {
                let mut a = app.borrow_mut();
                a.learning_store.requested = false;
                a.learning
                    .saved()
                    .map(|raw| (a.learning_store.saved.clone(), raw))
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
                    a.learning_store.saved = Some(raw);
                    a.learning_store.error = None;
                    a.learning.storage_error = None;
                }
                Err(e) => {
                    a.learning_store.blocked = true;
                    a.learning_store.requested = false;
                    a.learning_store.error = Some(e.clone());
                    a.learning.storage_error = Some(e);
                    if a.page == "learning" {
                        a.render();
                    }
                }
            }
            if !a.learning_store.requested || a.learning_store.blocked {
                a.learning_store.active = false;
                if let Ok(Some(status)) = a.root.query_selector("[data-learning-storage-status]") {
                    status.set_text_content(Some(storage_text(&a)));
                }
                break;
            }
        }
    });
}
