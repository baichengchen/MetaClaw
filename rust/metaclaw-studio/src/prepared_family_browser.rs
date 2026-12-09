//! Paired prepared-family requests, durable ownership and explicit read-only recovery.
use super::*;
use crate::prepared_family::{self as pf, Pending, Session};
const PREFIX: &str = "/api/antenna/live/workspace/reduced/";

fn available(a: &App) -> Result<()> {
    if a.busy || a.prepared_busy || a.prepared_store.blocked || !a.prepared_store.loaded {
        return Err("Wait for the saved workspace or current request to complete".into());
    }
    Ok(())
}
pub(super) fn render(a: &App) -> String {
    let _ = a.root.set_attribute(
        "data-prepared-loaded",
        if a.prepared_store.loaded {
            "true"
        } else {
            "false"
        },
    );
    pf::render(
        &a.prepared,
        available(a).is_err(),
        a.prepared_store.error.as_deref().unwrap_or(&a.message),
        a.error || a.prepared_store.error.is_some(),
    )
}
pub(super) fn load(app: Shared) {
    spawn_local(async move {
        let saved = crate::browser_storage::read_for(pf::STORAGE).await;
        let mut a = app.borrow_mut();
        let result = match saved {
            Ok(Some(raw)) => {
                a.prepared_store.saved = Some(raw.clone());
                Session::restore(&raw).map(|s| a.prepared = s)
            }
            Ok(None) => Ok(()),
            Err(e) => Err(e),
        };
        if let Err(e) = result {
            a.prepared_store.blocked = true;
            a.prepared_store.error = Some(format!(
                "Saved prepared-family workspace refused: {e}. Original data retained."
            ));
        }
        a.prepared_store.loaded = true;
        if a.page == "prepared-family" {
            a.render();
        }
    });
}
async fn save(app: &Shared, state: Session) -> Result<()> {
    let expected = app.borrow().prepared_store.saved.clone();
    let raw = state.persist()?;
    crate::browser_storage::write_for(pf::STORAGE, expected, raw.clone()).await?;
    let mut a = app.borrow_mut();
    a.prepared = state;
    a.prepared_store.saved = Some(raw);
    Ok(())
}
pub(super) fn input(app: Shared, key: &str, value: String) -> Result<()> {
    let mut next = {
        let a = app.borrow();
        available(&a)?;
        a.prepared.clone()
    };
    next.edit(key, value)?;
    app.borrow_mut().prepared_busy = true;
    spawn_local(async move {
        let result = save(&app, next).await;
        let mut a = app.borrow_mut();
        a.prepared_busy = false;
        a.error = result.is_err();
        a.message = result.err().unwrap_or(
            "Prepared-family input saved. Recorded answers remain bound to their original inputs."
                .into(),
        );
        a.render();
    });
    Ok(())
}
async fn request(c: &Connection, tail: &str, body: Option<&Value>) -> Result<Value> {
    current(c)?;
    let v = api(&format!("{PREFIX}{tail}"), body)
        .await
        .map_err(|e| e.message)?;
    current(c)?;
    Ok(v)
}
fn same_owner(state: &Session, c: &Connection) -> Result<()> {
    if state.owner_base.as_deref() != Some(c.base.as_str()) {
        return Err("Reconnect the original prepared-family runtime".into());
    }
    Ok(())
}
fn namespace(state: &Session, v: &Value) -> Result<()> {
    if !state.families["namespace_id"]
        .as_str()
        .is_some_and(|n| !n.is_empty())
        || state.families["namespace_id"] != v["namespace_id"]
    {
        return Err(
            "Prepared-family runtime namespace changed; retained ownership was preserved".into(),
        );
    }
    Ok(())
}
pub(super) fn handle(app: Shared, action: &str, target: &Element) -> Result<()> {
    {
        let a = app.borrow();
        available(&a)?;
    }
    let owner = target.get_attribute("data-family-job");
    if action == "family-open" && owner.as_deref().is_none_or(|s| !pf::id(s)) {
        return Err("Saved response identity invalid".into());
    }
    let c = connection()?;
    if action == "family-start" {
        let a = app.borrow();
        if a.workspace.active()
            || a.workspace.unknown_submission
            || discovery_browser::locked(&a)
            || a.flexible.native_busy()
        {
            return Err("Resolve the active or uncertain antenna request first".into());
        }
    }
    let action = action.to_owned();
    {
        let mut a = app.borrow_mut();
        a.prepared_busy = true;
        a.render();
    }
    spawn_local(async move {
        let result = run(&app, &c, &action, owner.as_deref()).await;
        let again = result.is_ok();
        let mut a = app.borrow_mut();
        a.prepared_busy = false;
        a.error = result.is_err();
        a.message = result.err().unwrap_or(
            "Prepared-family response saved. Exact inputs and execution evidence are retained."
                .into(),
        );
        a.render();
        let follow = again && a.prepared.pending.is_none() && a.prepared.locked();
        let id = a
            .prepared
            .job
            .as_ref()
            .and_then(|j| j["id"].as_str())
            .map(str::to_owned);
        drop(a);
        if follow && let Some(id) = id {
            schedule(app, id);
        }
    });
    Ok(())
}
async fn run(app: &Shared, c: &Connection, action: &str, owner: Option<&str>) -> Result<()> {
    let mut next = app.borrow().prepared.clone();
    match action {
        "family-load" => {
            let v = request(c, "families", None).await?;
            next.admit_catalog_for(v, &c.base)?;
        }
        "family-history" => {
            same_owner(&next, c)?;
            let v = request(c, "jobs", None).await?;
            next.admit_history(v, &c.base)?;
        }
        "family-start" => {
            same_owner(&next, c)?;
            if next.locked() {
                return Err("Resolve the existing request before another solve".into());
            }
            let caps = request(c, "families", None).await?;
            namespace(&next, &caps)?;
            if caps["request_identity"] != "client_request_id/1" {
                return Err(
                    "Installed runtime lacks durable prepared-family request ownership".into(),
                );
            }
            next.admit_catalog_for(caps, &c.base)?;
            let mut command = next.request()?;
            let mut bytes = [0u8; 16];
            window()
                .crypto()
                .map_err(|_| "Secure request identity unavailable")?
                .get_random_values_with_u8_array(&mut bytes)
                .map_err(|_| "Secure request identity failed")?;
            let id = bytes.iter().map(|b| format!("{b:02x}")).collect::<String>();
            command["client_request_id"] = json!(id);
            next.pending = Some(Pending {
                id,
                base: c.base.clone(),
                namespace: next.families["namespace_id"]
                    .as_str()
                    .ok_or("Runtime namespace absent")?
                    .into(),
                request: command.clone(),
                missing: false,
            });
            next.job = None;
            next.reopened = false;
            // The sole POST is after transaction completion. An interrupted reply
            // leaves this pending record for GET recovery; it is never replayed.
            save(app, next.clone()).await?;
            let v = request(c, "evaluations", Some(&command)).await?;
            next.admit_job(v, &c.base, false)?;
        }
        "family-recover" => {
            let p = next.pending.clone().ok_or("No pending request")?;
            if p.base != c.base {
                return Err("Reconnect the original pending runtime".into());
            }
            let v = request(c, &format!("requests/{}", p.id), None).await?;
            if v["namespace_id"] != p.namespace
                || v["client_request_id"] != p.id
                || !v["found"].is_boolean()
            {
                return Err("Recovery owner differs from saved request".into());
            }
            if v["found"] == false {
                next.pending.as_mut().unwrap().missing = true;
            } else {
                let mut original = p.request;
                original
                    .as_object_mut()
                    .ok_or("Pending request malformed")?
                    .remove("client_request_id");
                if !model::same_data(&original, &v["request"]) {
                    return Err("Recovered request changed input".into());
                }
                next.admit_job(v["job"].clone(), &c.base, false)?;
            }
        }
        "family-clear" => {
            same_owner(&next, c)?;
            let p = next
                .pending
                .as_ref()
                .filter(|p| p.missing)
                .ok_or("Read a confirmed missing request before clearing it")?;
            let v = request(c, &format!("requests/{}", p.id), None).await?;
            if v["found"] != false
                || v["client_request_id"] != p.id
                || v["namespace_id"] != p.namespace
            {
                return Err("Missing-request confirmation changed".into());
            }
            next.pending = None;
        }
        "family-refresh" | "family-cancel" | "family-open" => {
            same_owner(&next, c)?;
            if next.pending.is_some() {
                return Err("Recover the pending request first".into());
            }
            if action == "family-open" && next.locked() {
                return Err(
                    "Resolve the active evaluation before opening a different response".into(),
                );
            }
            let id = if action == "family-open" {
                owner.ok_or("Recorded response owner absent")?
            } else {
                next.job
                    .as_ref()
                    .and_then(|v| v["id"].as_str())
                    .ok_or("Recorded response absent")?
            };
            let tail = format!(
                "jobs/{id}{}",
                if action == "family-cancel" {
                    "/cancel"
                } else {
                    ""
                }
            );
            let v = request(c, &tail, (action == "family-cancel").then_some(&json!({}))).await?;
            namespace(&next, &v)?;
            if v["id"] != id {
                return Err("Recorded response identity differs".into());
            }
            next.admit_job(v, &c.base, action == "family-open")?;
        }
        _ => return Err("Unknown prepared-family action".into()),
    }
    save(app, next).await
}
fn schedule(app: Shared, id: String) {
    let callback = Closure::once_into_js(move || {
        let allowed = {
            let a = app.borrow();
            a.page == "prepared-family"
                && available(&a).is_ok()
                && a.prepared.pending.is_none()
                && a.prepared.locked()
                && a.prepared.job.as_ref().is_some_and(|j| j["id"] == id)
        };
        if !allowed {
            return;
        }
        if let Some(target) = doc().get_element_by_id("studio-root")
            && let Err(e) = handle(app.clone(), "family-refresh", &target)
        {
            let mut a = app.borrow_mut();
            a.error = true;
            a.message = e;
            a.render();
        }
    });
    if window()
        .set_timeout_with_callback_and_timeout_and_arguments_0(callback.unchecked_ref(), 1000)
        .is_err()
    {
        let _ = doc()
            .get_element_by_id("studio-root")
            .map(|e| e.set_attribute("data-prepared-poll-error", "true"));
    }
}
