//! Browser adapter for the named presets' complete, bounded IndexedDB record.
use super::*;
use crate::antenna_presets::{self as presets, storage::State};
use std::{
    rc::Weak,
    task::{Poll, Waker},
};

#[derive(Default)]
pub(super) struct Store {
    pub state: State,
    warning: Option<String>,
    owner: Weak<RefCell<App>>,
    running: bool,
    waiters: Vec<Waker>,
}
pub(super) fn require_loaded(a: &App) -> Result<()> {
    let store = a.preset_store.borrow();
    if !store.state.loaded {
        return Err("Named preset storage is opening; no edit or request was submitted".into());
    }
    Ok(())
}
pub(super) fn status(a: &App) -> String {
    let store = a.preset_store.borrow();
    if let Some(error) = &store.state.error {
        return format!(
            "Not saved: {error}. Complete state remains in this tab; export before closing."
        );
    }
    if !store.state.loaded {
        "Opening named preset storage…".into()
    } else if store.state.dirty() {
        "Saving complete named preset state… Keep this tab open until saved.".into()
    } else {
        // WEB-046: a clean save is silent; `data-preset-storage="saved"` carries the state.
        store.warning.clone().unwrap_or_default()
    }
}
fn update_status(store: &Rc<RefCell<Store>>) {
    let owner = store.borrow().owner.upgrade();
    if let Some(app) = owner
        && let Ok(mut a) = app.try_borrow_mut()
    {
        let state = status(&a);
        let _ = a.root.set_attribute(
            "data-preset-storage",
            if store.borrow().state.error.is_some() {
                "failed"
            } else if !store.borrow().state.loaded {
                "opening"
            } else if store.borrow().state.dirty() {
                "saving"
            } else {
                "saved"
            },
        );
        if let Ok(Some(node)) = a.root.query_selector("[data-preset-save-status]") {
            node.set_text_content(Some(&state));
        }
        if store.borrow().state.error.is_some() && a.page == "antenna" {
            a.error = true;
            a.message = state;
            if let Ok(Some(node)) = a.root.query_selector("[role=status]") {
                node.set_text_content(Some(&a.message));
                let _ = node.set_attribute("class", "notice error");
            }
        }
    }
}
pub(super) fn enqueue(a: &App, serialized: String) -> Result<()> {
    let store = a.preset_store.clone();
    let start = {
        let mut owner = store.borrow_mut();
        owner.state.enqueue(serialized)?;
        let start = !owner.running && owner.state.dirty();
        if start {
            owner.running = true;
        }
        start
    };
    let _ = a.root.set_attribute(
        "data-preset-storage",
        if store.borrow().state.dirty() {
            "saving"
        } else {
            "saved"
        },
    );
    if let Ok(Some(node)) = a.root.query_selector("[data-preset-save-status]") {
        node.set_text_content(Some(&status(a)));
    }
    if start {
        spawn_local(async move {
            loop {
                let next = store.borrow_mut().state.begin();
                let Some(next) = next else {
                    break;
                };
                let result = crate::browser_storage::write_for(
                    presets::STORAGE_KEY,
                    next.expected,
                    next.serialized,
                )
                .await;
                let mut owner = store.borrow_mut();
                owner.state.complete(result);
                for waker in owner.waiters.drain(..) {
                    waker.wake();
                }
                drop(owner);
                update_status(&store);
            }
            store.borrow_mut().running = false;
            update_status(&store);
        });
    }
    Ok(())
}
/// Used before a native POST. Waiting for request success is insufficient: the
/// storage adapter wakes this barrier only after the whole transaction commits.
pub(super) async fn flush(app: &Shared) -> Result<()> {
    let store = app.borrow().preset_store.clone();
    std::future::poll_fn(move |cx| {
        let mut store = store.borrow_mut();
        match store.state.settled() {
            Ok(true) => Poll::Ready(Ok(())),
            Err(error) => Poll::Ready(Err(format!(
                "Named preset was not saved: {error}; no new native request was submitted"
            ))),
            Ok(false) => {
                if !store.waiters.iter().any(|w| w.will_wake(cx.waker())) {
                    store.waiters.push(cx.waker().clone());
                }
                Poll::Pending
            }
        }
    })
    .await
}
pub(super) fn legacy_value(key: &str) -> Result<Option<String>> {
    window()
        .local_storage()
        .map_err(crate::browser_storage::error)?
        .ok_or("Browser legacy storage unavailable")?
        .get_item(key)
        .map_err(crate::browser_storage::error)
}
fn legacy() -> Result<(web_sys::Storage, Option<String>)> {
    let storage = window()
        .local_storage()
        .map_err(crate::browser_storage::error)?
        .ok_or("Legacy named preset storage is unavailable; existing data was not replaced")?;
    let raw = storage
        .get_item(presets::STORAGE_KEY)
        .map_err(crate::browser_storage::error)?;
    Ok((storage, raw))
}
async fn restore() -> Result<(Option<String>, presets::Session, Option<String>)> {
    let durable = crate::browser_storage::read_for(presets::STORAGE_KEY).await?;
    let (storage, old) = match legacy() {
        Ok(legacy) => legacy,
        Err(error) if durable.is_some() => {
            let raw = durable.as_deref().expect("checked durable record");
            let session = presets::Session::restore(raw)?;
            return Ok((
                durable,
                session,
                Some(format!(
                    "Complete named preset state is saved in IndexedDB. Legacy storage could not be inspected ({error}); its data was left untouched."
                )),
            ));
        }
        Err(error) => return Err(error),
    };
    let raw = presets::storage::migration(durable.as_deref(), old.as_deref())?;
    let session = raw
        .as_deref()
        .map(presets::Session::restore)
        .transpose()?
        .unwrap_or_default();
    if durable.is_none()
        && let Some(raw) = &raw
    {
        crate::browser_storage::write_for(presets::STORAGE_KEY, None, raw.clone()).await?;
    }
    if let Some(old) = old {
        // Remove this single owned legacy key only after the complete record is
        // durable and only if an old tab has not changed it during the await.
        if storage
            .get_item(presets::STORAGE_KEY)
            .map_err(crate::browser_storage::error)?
            != Some(old)
        {
            return Err("An older tab changed named presets during migration. Both copies are retained; close the old tab and export its changes before reloading".into());
        }
        storage
            .remove_item(presets::STORAGE_KEY)
            .map_err(crate::browser_storage::error)?;
    }
    Ok((raw, session, None))
}
pub(super) fn load(app: Shared) -> std::result::Result<(), JsValue> {
    app.borrow().preset_store.borrow_mut().owner = Rc::downgrade(&app);
    let store = app.borrow().preset_store.clone();
    update_status(&store);
    let before_unload = Closure::<dyn FnMut(web_sys::BeforeUnloadEvent)>::new({
        let app = Rc::downgrade(&app);
        move |event: web_sys::BeforeUnloadEvent| {
            if let Some(app) = app.upgrade()
                && app.borrow().preset_store.borrow().state.dirty()
            {
                event.prevent_default();
                event.set_return_value("");
            }
        }
    });
    window()
        .add_event_listener_with_callback("beforeunload", before_unload.as_ref().unchecked_ref())?;
    before_unload.forget();
    spawn_local(async move {
        let result = restore().await;
        {
            let mut a = app.borrow_mut();
            match result {
                Ok((raw, session, warning)) => {
                    a.preset_store.borrow_mut().state = State::loaded(raw);
                    a.preset_store.borrow_mut().warning = warning;
                    if let Some(slot) = session.slots.get(&session.selected).cloned() {
                        preset_browser::activate(&mut a, slot);
                        a.restore_blocked = false;
                        if a.page == "antenna" {
                            a.message = String::new();
                        }
                    }
                    a.presets = session;
                }
                Err(error) => {
                    let message =
                        format!("Named preset storage refused: {error}. Existing data retained.");
                    let mut store = a.preset_store.borrow_mut();
                    store.state.loaded = true;
                    store.state.error = Some(message.clone());
                    drop(store);
                    a.preset_restore_blocked = true;
                    if a.page == "antenna" {
                        a.restore_blocked = true;
                        a.error = true;
                        a.message = message;
                    }
                }
            }
            for waker in a.preset_store.borrow_mut().waiters.drain(..) {
                waker.wake();
            }
            let _ = a.root.set_attribute("data-preset-loaded", "true");
            if a.page == "antenna" {
                a.render();
            }
        }
        let store = app.borrow().preset_store.clone();
        update_status(&store);
        if window()
            .location()
            .pathname()
            .is_ok_and(|p| p.trim_end_matches('/') == "/antenna/demos/metarayban")
            && app.borrow().presets.selected != presets::METARAYBAN
        {
            let result = (|| -> Result<()> {
                let selector = doc()
                    .create_element("button")
                    .map_err(crate::browser_storage::error)?;
                selector
                    .set_attribute("data-preset", presets::METARAYBAN)
                    .map_err(crate::browser_storage::error)?;
                preset_browser::handle(app.clone(), "preset-select", &selector)
            })();
            if let Err(error) = result {
                let mut a = app.borrow_mut();
                a.error = true;
                a.message = error;
                a.render();
            }
        }
    });
    Ok(())
}
