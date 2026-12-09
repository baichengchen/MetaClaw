//! MetaHz Unit Cell Designer browser effects. The exact native request and its runtime owner
//! are saved by IndexedDB compare-and-write before the only POST; an unresolved outcome is kept
//! and blocks new numerical dispatch until it is read from that exact owner. Job reads are GETs.
use super::*;
use crate::unit_cell::{self as unit, Session, remote, view as unit_view};
use std::cell::Cell;

/// The page id the root routes to this editor.
pub(super) const PAGE: &str = "unit-cell";
thread_local! {
    static POLL_SCHEDULED: Cell<bool> = const { Cell::new(false) };
    static POLL_ACTIVE: Cell<bool> = const { Cell::new(false) };
}
const REMOTE: [&str; 11] = [
    "unit-cell-build",
    "unit-cell-example",
    "unit-cell-run",
    "unit-cell-retry",
    "unit-cell-recover",
    "unit-cell-refresh",
    "unit-cell-cancel",
    "unit-cell-trace",
    "unit-cell-campaign-list",
    "unit-cell-campaign-load",
    "unit-cell-import",
];

fn locked(a: &App) -> bool {
    a.unit_busy || a.unit_store.active || !a.unit_store.loaded || a.unit_store.blocked
}
pub(super) fn render(a: &App) -> String {
    let flag = |b: bool| if b { "true" } else { "false" };
    let _ = a.root.set_attribute("data-unit-busy", flag(a.unit_busy));
    let _ = a
        .root
        .set_attribute("data-unit-loaded", flag(a.unit_store.loaded));
    let _ = a
        .root
        .set_attribute("data-unit-saving", flag(a.unit_store.active));
    let pairing = match connection() {
        Ok(c) => {
            let foreign = a
                .unit
                .lock()
                .filter(|r| r.owner != c.base)
                .map(|r| {
                    format!(
                        " The saved native request belongs to <code>{}</code>; its controls refuse this pairing.",
                        view::escape(&r.owner)
                    )
                })
                .unwrap_or_default();
            format!(
                "Paired runtime <code>{}</code>.{foreign}",
                view::escape(&c.base)
            )
        }
        Err(e) => format!("Not paired: {}", view::escape(&e)),
    };
    let idle = !a.unit_busy && !a.unit_store.active && a.unit_store.loaded;
    let enabled = |b: bool| if b { "" } else { " disabled" };
    let retained = if a.unit_store.blocked && a.unit_store.saved.is_some() {
        "<button data-action=\"unit-cell-copy-retained\">Download retained bytes</button>"
    } else {
        ""
    };
    format!(
        "<p role=\"status\" class=\"notice{}\">{}</p><p class=\"mh-unit-cell-pairing\">{pairing}</p>{}<section class=\"document\"><h3>Portable workspace</h3><div><textarea id=\"unit-cell-document\" data-unit-document=\"true\" rows=\"8\" aria-label=\"Portable unit-cell workspace text\">{}</textarea><button data-action=\"unit-cell-export\"{}>Export workspace</button><button data-action=\"unit-cell-export-kind\"{}>Export kind draft</button><button data-action=\"unit-cell-import\"{}>Open pasted workspace</button>{retained}</div></section>",
        if a.error || a.unit_store.error.is_some() {
            " error"
        } else {
            ""
        },
        view::escape(a.unit_store.error.as_deref().unwrap_or(&a.message)),
        unit_view::render(&a.unit, locked(a)),
        view::escape(&a.unit_document),
        enabled(idle && !a.unit_store.blocked),
        enabled(idle && !a.unit_store.blocked && unit::kinds::kind(&a.unit.editor).is_some()),
        enabled(idle)
    )
}
/// Updates the live parts in place (status, Build/Run state, ownership panel, preview, result).
fn refresh_dom(a: &App) {
    if a.page != PAGE {
        return;
    }
    let s = &a.unit;
    let busy = locked(a);
    if let Some(e) = doc().get_element_by_id("unitCellStatus") {
        e.set_text_content(Some(&s.status.text));
        let _ = e.set_attribute("role", if s.status.alert { "alert" } else { "status" });
    }
    for (id, enabled) in [
        ("buildUnitCell", s.build_block().is_none()),
        ("runUnitCell", s.run_block().is_none()),
    ] {
        if let Some(e) = doc().get_element_by_id(id) {
            let _ = if enabled && !busy {
                e.remove_attribute("disabled")
            } else {
                e.set_attribute("disabled", "")
            };
        }
    }
    if let Ok(Some(e)) = a.root.query_selector(".mh-unit-cell-dynamic") {
        e.set_inner_html(&unit_view::dynamic(s, busy));
    }
    if let Ok(Some(e)) = a.root.query_selector(".mh-unit-cell-kind-outcome") {
        e.set_inner_html(&unit::kinds::outcome(&s.drafts, &s.editor));
    }
    if let Some(e) = doc().get_element_by_id("ucCampaignStatus") {
        e.set_text_content(Some(&s.campaign.status));
    }
}
pub(super) fn load(app: Shared) {
    spawn_local(async move {
        let saved = crate::browser_storage::read_for(unit::STORAGE_KEY).await;
        let list = {
            let mut a = app.borrow_mut();
            match saved {
                Ok(Some(raw)) => {
                    a.unit_store.saved = Some(raw.clone());
                    match Session::restore(&raw) {
                        Ok(s) => a.unit = s,
                        Err(e) => {
                            a.unit_document = raw;
                            a.unit_store.blocked = true;
                            a.unit_store.error = Some(format!(
                                "Saved unit-cell workspace refused: {e}. Original bytes retained; download them or open a valid pasted workspace."
                            ));
                        }
                    }
                }
                Ok(None) => {}
                Err(e) => {
                    a.unit_store.blocked = true;
                    a.unit_store.error = Some(format!(
                        "Unit-cell storage unavailable: {e}. Nothing was overwritten."
                    ));
                }
            }
            a.unit_store.loaded = true;
            let _ = a.root.set_attribute("data-unit-loaded", "true");
            let page = a.page == PAGE;
            if page {
                a.render();
            }
            // The original page lists retained runs when it opens (read-only GET).
            page && !a.unit_store.blocked && !a.unit.campaign.listed
        };
        if list {
            let _ = start(app, "unit-cell-campaign-list".into());
        }
    });
}
/// One `input`/`change` event on `data-unit-property` or the portable document.
pub(super) fn input(app: Shared, target: &Element, text: String) -> Result<()> {
    let full = {
        let mut a = app.borrow_mut();
        if target.has_attribute("data-unit-document") {
            a.unit_document = text;
            return Ok(());
        }
        let property = target
            .get_attribute("data-unit-property")
            .ok_or("Unit-cell input identity missing")?;
        if !a.unit_store.loaded || a.unit_store.blocked {
            return Err("Resolve the retained unit-cell workspace before editing".into());
        }
        if a.unit_busy {
            return Err("Wait for the unit-cell request to finish before editing".into());
        }
        a.unit.edit(&property, &text)?;
        let _ = target.remove_attribute("aria-invalid");
        property == "editor"
    };
    if full {
        app.borrow().render();
    } else {
        refresh_dom(&app.borrow());
    }
    save(app);
    Ok(())
}
pub(super) fn handle(app: Shared, action: &str, target: &Element) -> Result<()> {
    if REMOTE.contains(&action) {
        return start(app, action.to_owned());
    }
    let list = {
        let mut a = app.borrow_mut();
        if !a.unit_store.loaded {
            return Err("Wait for the saved unit-cell workspace to load".into());
        }
        if a.unit_busy {
            return Err("Wait for the unit-cell request to finish".into());
        }
        let value = target.get_attribute("data-value").unwrap_or_default();
        let export = match action {
            "unit-cell-export" => Some((
                a.unit.export()?,
                "metahz-unit-cell-workspace.json".to_string(),
            )),
            "unit-cell-export-kind" => {
                let id = a.unit.editor.clone();
                let draft = a.unit.drafts.export(&id)?;
                let raw =
                    serde_json::to_string_pretty(&draft).map_err(|_| "Draft export failed")?;
                Some((
                    raw,
                    format!("metahz-unit-cell-{}.json", id.replace('@', "-v")),
                ))
            }
            "unit-cell-copy-retained" => {
                let raw = a
                    .unit_store
                    .saved
                    .clone()
                    .ok_or("No retained unit-cell storage bytes")?;
                Some((raw, "metahz-unit-cell-retained.txt".to_string()))
            }
            _ => {
                if a.unit_store.blocked {
                    return Err("Saved unit-cell workspace refused. Download its retained bytes or open a valid pasted workspace first".into());
                }
                a.unit.act(action, &value)?;
                None
            }
        };
        let exported = export.is_some();
        if let Some((raw, name)) = export {
            a.prepare_download(&raw, &name)?;
            a.message = "Exact portable download prepared. No runtime request made.".into();
            a.error = false;
        }
        a.render();
        if exported {
            return Ok(());
        }
        action == "unit-cell-tab" && value == "campaign" && !a.unit.campaign.listed
    };
    if list {
        // The listing is a read-only GET; its result is saved together with the tab.
        return start(app, "unit-cell-campaign-list".into());
    }
    save(app);
    Ok(())
}
/// Local edits: a single compare-and-write loop that never overlaps a request's own save.
fn save(app: Shared) {
    {
        let mut a = app.borrow_mut();
        if !a.unit_store.loaded || a.unit_store.blocked || a.unit_busy {
            return;
        }
        a.unit_store.requested = true;
        if a.unit_store.active {
            return;
        }
        a.unit_store.active = true;
        let _ = a.root.set_attribute("data-unit-saving", "true");
    }
    spawn_local(async move {
        loop {
            let snapshot = {
                let mut a = app.borrow_mut();
                a.unit_store.requested = false;
                a.unit
                    .persist()
                    .map(|raw| (a.unit_store.saved.clone(), raw))
            };
            let result = match snapshot {
                Ok((expected, raw)) => {
                    crate::browser_storage::write_for(unit::STORAGE_KEY, expected, raw.clone())
                        .await
                        .map(|()| raw)
                }
                Err(e) => Err(e),
            };
            let mut a = app.borrow_mut();
            match result {
                Ok(raw) => {
                    a.unit_store.saved = Some(raw);
                    a.unit_store.error = None;
                }
                Err(e) => {
                    a.unit_store.error = Some(format!(
                        "Unit-cell changes were not saved: {e}. Export this tab's workspace to retain it."
                    ));
                    a.unit_store.requested = false;
                }
            }
            if a.unit_store.requested {
                continue;
            }
            a.unit_store.active = false;
            let _ = a.root.set_attribute("data-unit-saving", "false");
            refresh_dom(&a);
            break;
        }
    });
}
/// Compare-and-write of `next`; memory changes only after the durable write succeeds.
async fn persist(app: &Shared, next: Session) -> std::result::Result<(), Failure> {
    let (expected, raw) = {
        let a = app.borrow();
        (a.unit_store.saved.clone(), next.persist()?)
    };
    if let Err(e) =
        crate::browser_storage::write_for(unit::STORAGE_KEY, expected, raw.clone()).await
    {
        app.borrow_mut().unit_store.error = Some(format!(
            "Unit-cell state was not saved: {e}. The prior durable request state is retained."
        ));
        return Err(e.into());
    }
    let mut a = app.borrow_mut();
    a.unit = next;
    a.unit_store.saved = Some(raw);
    a.unit_store.error = None;
    Ok(())
}
/// A reply is applied even when its save fails: storage then holds the earlier, safer state
/// (a saved `submitting` request reopens as `unknown`, never as released).
async fn record(app: &Shared, next: Session) -> std::result::Result<(), Failure> {
    app.borrow_mut().unit = next.clone();
    persist(app, next).await
}
fn owner_connection(a: &App) -> std::result::Result<Connection, Failure> {
    let c = connection()?;
    let run = a.unit.run.as_ref().ok_or("No saved native request")?;
    if run.owner != c.base {
        return Err(Failure::from(format!(
            "This native request belongs to {}; pair this tab with that exact runtime (no fallback is used)",
            run.owner
        )));
    }
    Ok(c)
}
fn secure_id() -> Result<String> {
    let mut bytes = [0u8; 16];
    window()
        .crypto()
        .map_err(|_| "Secure request identity unavailable")?
        .get_random_values_with_u8_array(&mut bytes)
        .map_err(|_| "Request identity generation failed")?;
    Ok(bytes.iter().map(|b| format!("{b:02x}")).collect())
}
async fn trace_into(next: &mut Session, id: &str) {
    match api(&remote::trace_request(id).path, None).await {
        Ok(evidence) => {
            let _ = next.admit_trace(&evidence);
        }
        Err(f) => next.trace_failed(&f.message),
    }
}
fn start(app: Shared, action: String) -> Result<()> {
    {
        let mut a = app.borrow_mut();
        let import = action == "unit-cell-import";
        if a.unit_busy
            || a.unit_store.active
            || !a.unit_store.loaded
            || (a.unit_store.blocked && !import)
        {
            return Err("Wait for the unit-cell request or durable save, or resolve the retained workspace first".into());
        }
        if POLL_ACTIVE.get() {
            return Err(
                "An automatic native job read is in progress; try again in a moment".into(),
            );
        }
        a.unit_busy = true;
        a.error = false;
        a.message = "Waiting for the unit-cell request".into();
    }
    app.borrow().render();
    spawn_local(async move {
        let result = execute(&app, &action).await;
        let poll = {
            let mut a = app.borrow_mut();
            a.unit_busy = false;
            match result {
                Ok(message) => {
                    a.message = message;
                    a.error = false;
                }
                Err(e) => {
                    a.message = e.message;
                    a.error = true;
                }
            }
            a.render();
            a.unit.polling()
        };
        if poll {
            schedule_poll(app);
        }
    });
    Ok(())
}
fn schedule_poll(app: Shared) {
    if POLL_SCHEDULED.replace(true) {
        return;
    }
    let callback = Closure::once_into_js(move || {
        POLL_SCHEDULED.set(false);
        let (polling, waiting) = {
            let a = app.borrow();
            (
                a.unit.polling() && a.unit_store.loaded && !a.unit_store.blocked,
                a.unit_busy || POLL_ACTIVE.get(),
            )
        };
        if !polling {
            return;
        }
        if waiting {
            schedule_poll(app);
        } else {
            poll(app);
        }
    });
    if window()
        .set_timeout_with_callback_and_timeout_and_arguments_0(
            callback.unchecked_ref(),
            remote::POLL_DELAY_MS as i32,
        )
        .is_err()
    {
        POLL_SCHEDULED.set(false);
    }
}
/// One automatic read of the bound job (and its trace when terminal) from its exact owner.
/// It is applied through the session's own generation guards, so edits stay possible.
fn poll(app: Shared) {
    POLL_ACTIVE.set(true);
    spawn_local(async move {
        let outcome = async {
            let c = owner_connection(&app.borrow())?;
            let id = app.borrow().unit.owned_job(&c.base)?;
            let job = api(&remote::job_request(&id).path, None).await?;
            let trace = {
                let mut a = app.borrow_mut();
                a.unit.admit_job(&job)?
            };
            if trace {
                let evidence = api(&remote::trace_request(&id).path, None).await;
                let mut a = app.borrow_mut();
                match evidence {
                    Ok(e) => {
                        let _ = a.unit.admit_trace(&e);
                    }
                    Err(f) => a.unit.trace_failed(&f.message),
                }
            }
            Ok::<(), Failure>(())
        }
        .await;
        POLL_ACTIVE.set(false);
        let again = {
            let mut a = app.borrow_mut();
            // The original loop stops reading on an error; the owned request is kept.
            if let Err(f) = &outcome {
                a.unit.status.text = f.message.clone();
            }
            refresh_dom(&a);
            outcome.is_ok() && a.unit.polling()
        };
        save(app.clone());
        if again {
            schedule_poll(app);
        }
    });
}
async fn execute(app: &Shared, action: &str) -> std::result::Result<String, Failure> {
    match action {
        "unit-cell-import" => {
            let (text, mut next) = {
                let a = app.borrow();
                (a.unit_document.clone(), a.unit.clone())
            };
            next.import(&text)?;
            persist(app, next).await?;
            let mut a = app.borrow_mut();
            a.unit_store.blocked = false;
            a.unit_store.error = None;
            Ok("Pasted unit-cell workspace validated and opened; every stored reply was re-admitted. No request was sent.".into())
        }
        "unit-cell-build" | "unit-cell-example" => {
            let mut next = app.borrow().unit.clone();
            if action == "unit-cell-example" {
                next.example()?;
            }
            let body = next.begin_build();
            let generation = next.generation;
            let body = match body {
                Ok(body) => {
                    app.borrow_mut().unit = next;
                    body
                }
                Err(e) => {
                    record(app, next).await?;
                    return Err(e.into());
                }
            };
            let reply = api(remote::BUILD_PATH, Some(&body)).await;
            let mut next = app.borrow().unit.clone();
            let outcome = match reply {
                Ok(r) => next.admit_build(generation, &body, &r),
                Err(f) => {
                    next.build_failed(generation, &f.message);
                    Err(f.message)
                }
            };
            record(app, next).await?;
            outcome.map_err(Failure::from)?;
            Ok("Canonical unit cell prepared by the no-launch build route; native execution has not run.".into())
        }
        "unit-cell-run" | "unit-cell-retry" => {
            let c = connection()?;
            let mut next = app.borrow().unit.clone();
            let body = if action == "unit-cell-run" {
                next.begin_run(&secure_id()?, &c.base)?
            } else {
                next.begin_retry(&c.base)?
            };
            // The exact request and its owner are durable before the only POST.
            persist(app, next).await?;
            if connection().ok().as_ref() != Some(&c) {
                let mut next = app.borrow().unit.clone();
                next.run_refused(
                    "Runtime pairing changed after the request was saved; it was not sent.",
                );
                record(app, next).await?;
                return Err(
                    "Runtime pairing changed after the request was saved; nothing was sent".into(),
                );
            }
            let reply = api(remote::RUN_PATH, Some(&body)).await;
            let mut next = app.borrow().unit.clone();
            let outcome = match reply {
                Ok(r) => next.admit_queued(&r).map_err(Failure::from),
                Err(f) => {
                    if f.definitive {
                        next.run_refused(&f.message);
                    } else {
                        next.run_uncertain(&f.message);
                    }
                    Err(f)
                }
            };
            record(app, next).await?;
            let id = outcome?;
            Ok(format!(
                "HFSS job {id} queued from the saved request; its status is read every 3 s from its exact runtime."
            ))
        }
        "unit-cell-recover" => {
            let c = owner_connection(&app.borrow())?;
            let id = app.borrow().unit.owned_request(&c.base)?;
            // The exact keyed 200 response alone establishes absence. A 404 may
            // mean an older runtime has no request-recovery route.
            api("/api/hello", None).await?;
            let reply = api(&remote::recovery_request(&id).path, None).await;
            let mut next = app.borrow().unit.clone();
            match reply {
                Ok(r) => next.admit_recovery(&r)?,
                Err(f) => return Err(f),
            }
            let text = next.status.text.clone();
            record(app, next).await?;
            Ok(text)
        }
        "unit-cell-refresh" | "unit-cell-cancel" | "unit-cell-trace" => {
            let c = owner_connection(&app.borrow())?;
            let id = app.borrow().unit.owned_job(&c.base)?;
            let mut next = app.borrow().unit.clone();
            if action == "unit-cell-cancel" {
                if next
                    .run
                    .as_ref()
                    .is_none_or(|r| r.state != remote::RunState::Accepted)
                {
                    return Err("Only a bound, non-terminal HFSS job is cancelled".into());
                }
                let request = remote::cancel_request(&id);
                let reply = api(&request.path, request.body.as_ref()).await?;
                if let Some(e) = remote::refused(&reply) {
                    return Err(e.into());
                }
                if !reply["job_id"].is_null() && reply["job_id"] != id.as_str() {
                    return Err("Cancellation reply names a different HFSS job".into());
                }
            }
            let trace = if action == "unit-cell-trace" {
                if next.trace_job().as_deref() != Some(id.as_str()) {
                    return Err(
                        "No terminal native job belongs to the current prepared design".into(),
                    );
                }
                true
            } else {
                let job = api(&remote::job_request(&id).path, None).await?;
                next.admit_job(&job)?
            };
            if trace {
                trace_into(&mut next, &id).await;
            }
            let text = next.status.text.clone();
            record(app, next).await?;
            Ok(if action == "unit-cell-cancel" {
                format!(
                    "Cancellation requested for HFSS job {id}; its status was read again. Cancellation alone is not completion. {text}"
                )
            } else {
                text
            })
        }
        "unit-cell-campaign-list" => {
            let mut next = app.borrow().unit.clone();
            next.campaign.status = remote::Campaign::default().status;
            let outcome = match api(remote::RETAINED_RUNS_PATH, None).await {
                Ok(d) => next.admit_listing(&d),
                Err(f) => {
                    next.campaign_failed(&f.message);
                    Err(f.message)
                }
            };
            let text = next.campaign.status.clone();
            record(app, next).await?;
            outcome.map(|()| text).map_err(Failure::from)
        }
        "unit-cell-campaign-load" => {
            let mut next = app.borrow().unit.clone();
            let (run, floor) = next.begin_campaign_view()?;
            let request = remote::view_request(&run, &floor);
            let outcome = match api(&request.path, None).await {
                Ok(d) => next.admit_campaign_view(&run, &floor, &d),
                Err(f) => {
                    next.campaign_failed(&f.message);
                    Err(f.message)
                }
            };
            let text = next.campaign.status.clone();
            record(app, next).await?;
            outcome.map(|()| text).map_err(Failure::from)
        }
        _ => Err("Unknown unit-cell action".into()),
    }
}
