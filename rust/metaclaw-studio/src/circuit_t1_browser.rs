//! Circuit T1 browser effects. Exact requests are saved before the sole POST.
use super::*;
use crate::circuit_t1::{self as t1, Session, contract, text};
pub(super) fn render(a: &App) -> String {
    let _ = a
        .root
        .set_attribute("data-t1-busy", if a.t1_busy { "true" } else { "false" });
    let connected = connection().is_ok_and(|c| {
        a.t1_capability.as_ref().is_some_and(|(prior, cap)| {
            *prior == c
                && a.t1
                    .owner
                    .as_ref()
                    .is_some_and(|o| o.base == c.base && cap["namespace_id"] == o.namespace)
        })
    });
    t1::view::render(
        &a.t1,
        &a.t1_document,
        a.t1_store.error.as_deref().unwrap_or(&a.message),
        a.error || a.t1_store.error.is_some(),
        a.t1_busy || a.t1_store.active || a.t1_store.blocked || !a.t1_store.loaded,
        connected,
        a.t1_store.blocked && a.t1_store.loaded && !a.t1_busy && !a.t1_store.active,
    )
}
pub(super) fn load(app: Shared) {
    spawn_local(async move {
        let saved = crate::browser_storage::read_for(t1::STORAGE).await;
        let mut a = app.borrow_mut();
        match saved {
            Ok(Some(raw)) => {
                a.t1_store.saved = Some(raw.clone());
                match Session::restore(&raw) {
                    Ok(s) => a.t1 = s,
                    Err(e) => {
                        a.t1_document = raw;
                        a.t1_store.blocked = true;
                        a.t1_store.error = Some(format!(
                            "Saved circuit workspace refused: {e}. Original bytes retained."
                        ));
                    }
                }
            }
            Ok(None) => {}
            Err(e) => {
                a.t1_store.blocked = true;
                a.t1_store.error = Some(format!("Circuit storage unavailable: {e}"));
            }
        }
        a.t1_store.loaded = true;
        let _ = a.root.set_attribute("data-t1-loaded", "true");
        if a.page == "circuit-t1" {
            a.render();
        }
    });
}
pub(super) fn input(app: Shared, target: &Element, value: String) -> Result<()> {
    let field = target
        .get_attribute("data-t1-input")
        .ok_or("Circuit input identity missing")?;
    {
        let mut a = app.borrow_mut();
        if field == "document" {
            a.t1_document = value;
            return Ok(());
        }
        if a.t1_busy || a.t1_store.blocked || !a.t1_store.loaded || a.t1.locked() {
            return Err("Retain the owned circuit request before editing this draft".into());
        }
        match field.as_str() {
            "model" => a.t1.model_draft = value,
            "arm" => {
                if !["ado", "control"].contains(&value.as_str()) {
                    return Err("Invalid circuit arm".into());
                }
                a.t1.reconcile_arm = value
            }
            "reason" => a.t1.reconcile_reason = value,
            _ => return Err("Unknown circuit input".into()),
        };
    }
    save_draft(app);
    Ok(())
}
fn save_draft(app: Shared) {
    {
        let mut a = app.borrow_mut();
        a.t1_store.requested = true;
        if a.t1_store.active {
            return;
        }
        a.t1_store.active = true;
        let _ = a.root.set_attribute("data-t1-saving", "true");
    }
    spawn_local(async move {
        loop {
            let snapshot = {
                let mut a = app.borrow_mut();
                a.t1_store.requested = false;
                a.t1.persist().map(|raw| (a.t1_store.saved.clone(), raw))
            };
            let result = match snapshot {
                Ok((expected, raw)) => {
                    crate::browser_storage::write_for(t1::STORAGE, expected, raw.clone())
                        .await
                        .map(|()| raw)
                }
                Err(e) => Err(e),
            };
            let mut a = app.borrow_mut();
            match result {
                Ok(raw) => {
                    a.t1_store.saved = Some(raw);
                    a.t1_store.error = None;
                }
                Err(e) => {
                    a.t1_store.error = Some(format!(
                        "Circuit draft was not saved: {e}. Export this tab's workspace to retain it."
                    ));
                    a.t1_store.requested = false;
                }
            }
            if a.t1_store.requested {
                continue;
            }
            a.t1_store.active = false;
            let _ = a.root.set_attribute("data-t1-saving", "false");
            break;
        }
    });
}
async fn persist(app: &Shared, next: Session) -> std::result::Result<(), Failure> {
    let (expected, raw) = {
        let a = app.borrow();
        (a.t1_store.saved.clone(), next.persist()?)
    };
    if let Err(e) = crate::browser_storage::write_for(t1::STORAGE, expected, raw.clone()).await {
        app.borrow_mut().t1_store.error = Some(format!(
            "Circuit operation was not saved: {e}. Prior durable request remains retained."
        ));
        return Err(e.into());
    }
    let mut a = app.borrow_mut();
    a.t1 = next;
    a.t1_store.saved = Some(raw);
    a.t1_store.error = None;
    Ok(())
}
async fn data(
    c: &Connection,
    tail: &str,
    body: Option<&Value>,
) -> std::result::Result<Value, Failure> {
    fetch(c, &format!("{}{tail}", t1::API), body).await
}
async fn read_owned(
    c: &Connection,
    mut next: Session,
    id: &str,
) -> std::result::Result<Session, Failure> {
    if !t1::hex(id, 12) {
        return Err("Select an exact circuit run ID".into());
    }
    let j = data(c, &format!("/jobs/{id}"), None).await?;
    contract::job(&j)?;
    if j["run_id"] != id {
        return Err("Circuit runtime returned a different job".into());
    }
    let input = data(c, &format!("/jobs/{id}/input"), None).await?;
    let pair = data(c, &format!("/campaigns/{}", text(&j["pair_id"])), None).await?;
    if j["operation"] == "init" && pair["model"] != input["model"] {
        return Err("Frozen pair differs from submitted model".into());
    }
    next.admit_pair(pair)?;
    next.admit_job(j.clone(), input)?;
    // Failures retain their original job reason. Only a returned complete
    // report can populate the recorded-results pane.
    if ["completed", "partial"].contains(&text(&j["status"])) {
        next.admit_record(data(c, &format!("/jobs/{id}/result"), None).await?)?;
    }
    Ok(next)
}
async fn history(c: &Connection, next: &mut Session) -> std::result::Result<(), Failure> {
    let pairs = data(c, "/campaigns", None).await?;
    let mut ps = vec![];
    for p in contract::array(&pairs["pairs"], 100)? {
        contract::pair(p)?;
        ps.push(p.clone())
    }
    let jobs = data(c, "/jobs", None).await?;
    let mut js = vec![];
    for j in contract::array(&jobs["jobs"], 100)? {
        contract::job(j)?;
        js.push(j.clone())
    }
    next.pairs = ps;
    next.jobs = js;
    Ok(())
}
fn secure_id() -> Result<String> {
    let mut bytes = [0; 16];
    window()
        .crypto()
        .map_err(|_| "Secure circuit identity unavailable")?
        .get_random_values_with_u8_array(&mut bytes)
        .map_err(|_| "Circuit request identity failed")?;
    Ok(bytes.iter().map(|b| format!("{b:02x}")).collect())
}
pub(super) fn handle(app: Shared, action: &str, target: &Element) -> Result<()> {
    {
        let a = app.borrow();
        if a.t1_busy || a.t1_store.active || !a.t1_store.loaded {
            return Err("Wait for circuit workspace storage or its pending request".into());
        }
        if a.t1_store.blocked && action != "t1-copy-retained" && action != "t1-import" {
            return Err("Retained circuit workspace needs explicit valid import; saved bytes remain available".into());
        }
    }
    let id = target.get_attribute("data-id").unwrap_or_default();
    let action = action.to_owned();
    {
        let mut a = app.borrow_mut();
        a.t1_busy = true;
        a.error = false;
        a.message = "Waiting for the selected circuit operation".into();
        a.render();
    }
    spawn_local(async move {
        let result = execute(&app, &action, &id).await;
        let mut a = app.borrow_mut();
        a.t1_busy = false;
        match result {
            Ok(message) => {
                a.error = false;
                a.message = message
            }
            Err(e) => {
                a.error = true;
                a.message = e.message
            }
        }
        a.render();
    });
    Ok(())
}
async fn execute(app: &Shared, action: &str, id: &str) -> std::result::Result<String, Failure> {
    let mut next = app.borrow().t1.clone();
    match action {
        "t1-export" => {
            let raw = next.work.portable()?;
            app.borrow_mut()
                .prepare_download(&raw, "circuit-t1-work.yaml")?;
            return Ok("Portable circuit workspace prepared with its original schema and saved references.".into());
        }
        "t1-export-result" => {
            let r = next.record.as_ref().ok_or("No recorded circuit result")?;
            contract::record(r)?;
            let raw =
                metaclaw_contracts::yaml_output::encode(r, 8 << 20).map_err(|e| e.to_string())?;
            app.borrow_mut()
                .prepare_download(&raw, "circuit-t1-record.yaml")?;
            return Ok("Recorded circuit result prepared; no calculation requested.".into());
        }
        "t1-copy-retained" => {
            let raw = app
                .borrow()
                .t1_store
                .saved
                .clone()
                .ok_or("No retained circuit storage bytes")?;
            app.borrow_mut()
                .prepare_download(&raw, "circuit-t1-retained.json")?;
            return Ok("Original stored bytes prepared without modifying them.".into());
        }
        "t1-import" => {
            next.import(&app.borrow().t1_document)?;
            persist(app, next).await?;
            app.borrow_mut().t1_store.blocked = false;
            app.borrow_mut().t1_capability = None;
            return Ok("Original circuit workspace opened. Reconnect its owner and explicitly reopen saved records.".into());
        }
        "t1-apply-model" => {
            next.apply_model()?;
            persist(app, next).await?;
            return Ok(
                "Next paired-study model draft saved; recorded campaigns retain their inputs."
                    .into(),
            );
        }
        "t1-draft" | "t1-result" => {
            if action == "t1-result" && next.record.is_none() {
                return Err("Open an admitted circuit result first".into());
            }
            next.pane = action.trim_start_matches("t1-").into();
            persist(app, next).await?;
            return Ok("Circuit pane saved.".into());
        }
        _ => {}
    }
    if action == "t1-check" {
        let local = connection().map_or(true, |c| {
            window().location().origin().is_ok_and(|o| o == c.base)
        });
        if local {
            runtime_http::pair_local().await?;
        }
    }
    let c = connection()?;
    runtime_http::identity(&c).await?;
    let caps = data(&c, "/capabilities", None).await?;
    next.bind(&c.base, &caps)?;
    if action != "t1-check"
        && app
            .borrow()
            .t1_capability
            .as_ref()
            .is_none_or(|(old, v)| *old != c || v["namespace_id"] != caps["namespace_id"])
    {
        return Err("Check this exact circuit runtime again after reconnecting".into());
    }
    if ["t1-check", "t1-history"].contains(&action) {
        let r = data(&c, "/readiness", None).await?;
        contract::readiness(&r)?;
        next.readiness = Some(r);
        history(&c, &mut next).await?;
        persist(app, next).await?;
        current(&c)?;
        app.borrow_mut().t1_capability = Some((c, caps));
        return Ok(
            "Circuit readiness and retained study history read; no circuit calculation requested."
                .into(),
        );
    }
    if action == "t1-pair" {
        if !t1::pair_id(id) {
            return Err("Select an exact circuit pair identity".into());
        }
        next.admit_pair(data(&c, &format!("/campaigns/{id}"), None).await?)?;
        persist(app, next).await?;
        return Ok("Selected paired study read from its own namespace.".into());
    }
    if action == "t1-recover" {
        let p = next
            .pending
            .as_ref()
            .ok_or("No durable pending circuit request")?;
        let binding = data(
            &c,
            &format!("/requests/{}", text(&p.body["client_request_id"])),
            None,
        )
        .await?;
        if binding["namespace_id"] != p.owner.namespace
            || binding["body"] != p.body
            || binding["create"] != p.create
        {
            return Err("Saved request mapping differs from this exact browser owner".into());
        }
        next = read_owned(&c, next, text(&binding["run_id"])).await?;
        persist(app, next).await?;
        return Ok("Exact circuit request recovered with no submission.".into());
    }
    if ["t1-open", "t1-refresh", "t1-cancel"].contains(&action) {
        let id = if action == "t1-open" {
            id.to_owned()
        } else {
            next.job
                .as_ref()
                .map(|j| text(&j["run_id"]).to_owned())
                .ok_or("No owned circuit job")?
        };
        if action == "t1-cancel" {
            let j = data(&c, &format!("/jobs/{id}/cancel"), Some(&json!({}))).await?;
            contract::job(&j)?;
            if j["run_id"] != id {
                return Err("Circuit cancellation owner differs".into());
            }
        }
        next = read_owned(&c, next, &id).await?;
        history(&c, &mut next).await?;
        persist(app, next).await?;
        return Ok("Owned circuit job and available recorded result read. Cancellation never removes charged work.".into());
    }
    let operation = match action {
        "t1-create" => Some(("init", None)),
        "t1-run-control" => Some(("run", Some("control"))),
        "t1-run-ado" => Some(("run", Some("ado"))),
        "t1-status-control" => Some(("status", Some("control"))),
        "t1-status-ado" => Some(("status", Some("ado"))),
        "t1-smoke" => Some(("smoke", None)),
        "t1-compare" => Some(("compare", None)),
        "t1-reconcile" => Some(("reconcile", Some(next.reconcile_arm.as_str()))),
        _ => None,
    };
    if let Some((op, arm)) = operation {
        if caps["unknown_completion"] == true {
            return Err("Runtime has unresolved compute ownership; no request submitted".into());
        }
        let r = data(&c, "/readiness", None).await?;
        contract::readiness(&r)?;
        next.readiness = Some(r);
        let arm = arm.map(str::to_owned);
        next.begin(op, arm.as_deref(), &secure_id()?)?;
        persist(app, next.clone()).await?;
        current(&c)?;
    } else if action != "t1-retry" {
        return Err("Unknown circuit action".into());
    }
    let pending = next
        .pending
        .as_ref()
        .ok_or("No durable circuit request to submit")?;
    if pending.owner.base != c.base || caps["namespace_id"] != pending.owner.namespace {
        return Err("Pending circuit request belongs to another runtime".into());
    }
    let reply = data(
        &c,
        if pending.create {
            "/campaigns"
        } else {
            "/jobs"
        },
        Some(&pending.body),
    )
    .await?;
    let job = if pending.create {
        &reply["job"]
    } else {
        &reply
    };
    contract::job(job)?;
    next = read_owned(&c, next, text(&job["run_id"])).await?;
    history(&c, &mut next).await?;
    persist(app, next).await?;
    Ok("Exact circuit request submitted once and bound to its saved input. Refresh the owned job to read completion.".into())
}
