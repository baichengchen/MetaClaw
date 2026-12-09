// Port sweeps share normal pairing and the existing Flexible IndexedDB CAS.
use super::*;
use flex::sweep::State;

async fn save(app: &Shared, model: Model, state: State) -> Result<()> {
    state.validate(model)?;
    let (expected, raw) = {
        let a = app.borrow();
        let mut v: Value =
            serde_json::from_str(&a.flexible.metadata()?).map_err(|e| e.to_string())?;
        v[model.key()]["sweep"] = serde_json::to_value(&state).map_err(|e| e.to_string())?;
        (
            a.flexible_store.saved.clone(),
            serde_json::to_string(&v).map_err(|e| e.to_string())?,
        )
    };
    crate::browser_storage::write_for(flex::STORAGE, expected, raw.clone()).await?;
    let mut a = app.borrow_mut();
    if model == Model::Printed {
        a.flexible.printed.sweep = state;
    } else {
        a.flexible.wire.sweep = state;
    }
    a.flexible_store.saved = Some(raw);
    Ok(())
}
pub(super) async fn load_legacy(app: &Shared) -> Result<()> {
    let Some(storage) = window()
        .local_storage()
        .map_err(|_| "Original sweep storage unavailable")?
    else {
        return Ok(());
    };
    for model in [Model::Printed, Model::Wire] {
        let state = {
            let a = app.borrow();
            if model == Model::Printed {
                a.flexible.printed.sweep.clone()
            } else {
                a.flexible.wire.sweep.clone()
            }
        };
        if !state.by_state.is_empty() || state.owner.is_some() {
            continue;
        }
        let Some(raw) = storage
            .get_item(&format!("metahz.flexible-sweeps.{}.v1", model.key()))
            .map_err(|_| "Original sweep storage read failed")?
        else {
            continue;
        };
        if raw.len() > 2 << 20 {
            return Err("Original saved sweeps exceed2MiB; source retained".into());
        }
        let mut next = state;
        let v: Value = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
        next.import_legacy(&v, model)?;
        save(app, model, next).await?;
    }
    Ok(())
}
fn available(app: &Shared) -> Result<()> {
    let a = app.borrow();
    if a.busy
        || a.flexible_busy
        || a.flexible_store.active
        || a.flexible_store.blocked
        || !a.flexible_store.loaded
    {
        return Err("Wait for the owned browser/storage operation".into());
    }
    Ok(())
}
pub(super) fn input(app: Shared, key: String, value: String) -> Result<()> {
    {
        let mut a = app.borrow_mut();
        if a.busy || a.flexible_busy || a.flexible_store.blocked || !a.flexible_store.loaded {
            return Err("Wait for the owned browser operation".into());
        }
        let state = &mut a.flexible.work_mut().sweep;
        if state.busy() {
            return Err("Resolve the active or uncertain sweep before editing its draft".into());
        }
        state.edit(&key, value)?;
    }
    // Existing CAS loop coalesces rapid input. It must not replace the focused
    // input node after every character; the parent uses editing_input below.
    save_display(app);
    Ok(())
}
pub(super) fn editing_input() -> bool {
    window()
        .document()
        .and_then(|d| d.active_element())
        .and_then(|e| e.get_attribute("data-flexible-input"))
        .is_some_and(|k| k.starts_with("sweep-"))
}
pub(super) fn start(app: Shared, action: String) -> Result<()> {
    available(&app)?;
    if action == "flexible-sweep-export" || action == "flexible-sweep-csv" {
        let mut a = app.borrow_mut();
        let state = &a.flexible.work().sweep;
        let (raw, name) = if action.ends_with("-csv") {
            (state.csv()?, "flexible-sweep.csv")
        } else {
            (
                serde_json::to_string_pretty(state.selected().ok_or("No saved sweep")?)
                    .map_err(|e| e.to_string())?,
                "flexible-sweep.json",
            )
        };
        a.prepare_download(&raw, name)?;
        a.message =
            "Actual saved port samples prepared for download; no calculation started.".into();
        a.error = false;
        a.render();
        return Ok(());
    }
    if let Some(key) = action.strip_prefix("flexible-sweep-local-") {
        let (model, mut state) = {
            let a = app.borrow();
            (a.flexible.model, a.flexible.work().sweep.clone())
        };
        if state.busy() {
            return Err("Resolve current sweep ownership before selecting another curve".into());
        }
        let j = state
            .by_state
            .get(key)
            .ok_or("Saved local sweep absent")?
            .clone();
        state.select_saved(&j, model)?;
        app.borrow_mut().flexible_busy = true;
        spawn_local(async move {
            let r = save(&app, model, state).await;
            let mut a = app.borrow_mut();
            a.flexible_busy = false;
            a.error = r.is_err();
            a.message = r
                .err()
                .unwrap_or("Saved curve reopened offline; no request sent.".into());
            a.render();
        });
        return Ok(());
    }
    let c = connection()?;
    {
        let a = app.borrow();
        if a.flexible
            .work()
            .sweep
            .owner
            .as_ref()
            .is_some_and(|o| o.base != c.base)
        {
            return Err("Reconnect the original sweep runtime".into());
        }
        if ["flexible-sweep-start", "flexible-sweep-resume"].contains(&action.as_str())
            && (a.flexible.native_busy()
                || a.workspace.active()
                || a.workspace.unknown_submission
                || a.flexible
                    .harp
                    .as_ref()
                    .is_some_and(|w| w.active() || w.unknown_submission))
        {
            return Err("Resolve active or uncertain calculation before another sweep".into());
        }
    }
    {
        let mut a = app.borrow_mut();
        a.flexible_busy = true;
        let sweep = &mut a.flexible.work_mut().sweep;
        sweep.poll_epoch = sweep.poll_epoch.wrapping_add(1);
        a.flexible.play_mode.clear();
        a.flexible.play_epoch = a.flexible.play_epoch.wrapping_add(1);
        a.render();
    }
    spawn_local(async move {
        let result = run(&app, &c, &action).await;
        let success = result.is_ok();
        let mut a = app.borrow_mut();
        a.flexible_busy = false;
        match result {
            Ok(m) => {
                a.message = m;
                a.error = false;
            }
            Err(e) => {
                a.message = e;
                a.error = true;
            }
        }
        a.render();
        let follow = if success {
            a.flexible.work().sweep.owner.as_ref().and_then(|o| {
                o.job
                    .as_ref()
                    .filter(|j| !o.unknown && flex::native::active(j))
                    .map(|j| {
                        (
                            a.flexible.model,
                            a.flexible.work().sweep.poll_epoch,
                            j["run_id"].as_str().unwrap().to_owned(),
                        )
                    })
            })
        } else {
            None
        };
        drop(a);
        if let Some((model, epoch, run)) = follow
            && let Err(error) = schedule(app.clone(), model, epoch, run)
        {
            let mut a = app.borrow_mut();
            a.message = error;
            a.error = true;
            a.render();
        }
    });
    Ok(())
}

// Only GET refreshes are scheduled. A timer is bound to its current model, run
// and generation, and cannot replay a POST after an uncertain response.
fn schedule(app: Shared, model: Model, epoch: u64, run: String) -> Result<()> {
    let callback = Closure::once_into_js(move || {
        let (same, occupied) = {
            let a = app.borrow();
            let s = &a.flexible.work().sweep;
            (
                a.page == "flexible"
                    && a.flexible.model == model
                    && s.poll_epoch == epoch
                    && s.owner.as_ref().is_some_and(|o| {
                        !o.unknown
                            && o.job
                                .as_ref()
                                .is_some_and(|j| j["run_id"] == run && flex::native::active(j))
                    }),
                a.busy || a.flexible_busy || a.flexible_store.active,
            )
        };
        if !same {
            return;
        }
        let result = if occupied {
            schedule(app.clone(), model, epoch, run)
        } else {
            start(app.clone(), "flexible-sweep-refresh".into())
        };
        if let Err(e) = result {
            let mut a = app.borrow_mut();
            a.message = e;
            a.error = true;
            a.render();
        }
    });
    window()
        .set_timeout_with_callback_and_timeout_and_arguments_0(callback.unchecked_ref(), 1000)
        .map_err(|_| "Sweep refresh timer unavailable".to_string())?;
    Ok(())
}
async fn run(app: &Shared, c: &Connection, action: &str) -> Result<String> {
    let (model, mut state) = {
        let a = app.borrow();
        (a.flexible.model, a.flexible.work().sweep.clone())
    };
    if action == "flexible-sweep-history" {
        let (base, cap) = app
            .borrow()
            .flexible
            .native_catalog
            .clone()
            .ok_or("Check native runtime first")?;
        if base != c.base {
            return Err("Catalogue belongs to another runtime".into());
        }
        state.connect(&c.base, &cap, model)?;
        let v = fetch(c, &format!("{}/sweeps", flex::native::API), None)
            .await
            .map_err(|e| e.message)?;
        if v["namespace_id"] != state.owner.as_ref().unwrap().namespace_id {
            return Err("Sweep list belongs to another namespace".into());
        }
        let jobs = v["sweeps"]
            .as_array()
            .filter(|a| a.len() <= 10000)
            .ok_or("Sweep inventory malformed")?
            .clone();
        for j in &jobs {
            flex::validate_project(&j["project"])?;
            if !flex::hex(&j["run_id"], 12)
                || j["namespace_id"] != v["namespace_id"]
                || !flex::hex(&j["client_request_id"], 32)
                || !["queued", "running", "success", "error", "cancelled"]
                    .contains(&j["status"].as_str().unwrap_or(""))
            {
                return Err("Sweep history identity malformed".into());
            }
        }
        state.history = jobs;
        save(app, model, state).await?;
        return Ok("Saved sweep inventory loaded without numerical work.".into());
    }
    let mut pending = false;
    let mut expected = None;
    let (tail, body) = match action {
        "flexible-sweep-start" | "flexible-sweep-resume" => {
            let (base, cap) = app
                .borrow()
                .flexible
                .native_catalog
                .clone()
                .ok_or("Check native runtime first")?;
            if base != c.base {
                return Err("Catalogue belongs to another runtime".into());
            }
            let mut bytes = [0u8; 16];
            window()
                .crypto()
                .map_err(|_| "Secure request ID unavailable")?
                .get_random_values_with_u8_array(&mut bytes)
                .map_err(|_| "Secure request ID unavailable")?;
            let id = bytes.iter().map(|b| format!("{b:02x}")).collect();
            let (tail, body) =
                state.begin(&c.base, &cap, model, id, action.ends_with("-resume"))?;
            save(app, model, state.clone()).await?;
            pending = true;
            (tail, Some(body))
        }
        "flexible-sweep-recover" => {
            let p = state
                .owner
                .as_ref()
                .and_then(|o| o.pending.as_ref())
                .ok_or("Saved pending request absent")?;
            (format!("requests/{}", p.id), None)
        }
        "flexible-sweep-refresh" | "flexible-sweep-cancel" => {
            let j = state
                .owner
                .as_ref()
                .and_then(|o| o.job.as_ref())
                .ok_or("Owned sweep absent")?;
            let run = j["run_id"].as_str().ok_or("Run absent")?;
            expected = Some(run.to_owned());
            if action.ends_with("-cancel") {
                (format!("sweeps/{run}/cancel"), Some(json!({})))
            } else {
                (format!("sweeps/{run}"), None)
            }
        }
        a if a.starts_with("flexible-sweep-open-") => {
            if state.busy() {
                return Err("Resolve active sweep before opening another".into());
            }
            let id = a.strip_prefix("flexible-sweep-open-").unwrap();
            if !flex::hex(&json!(id), 12) {
                return Err("Malformed sweep run".into());
            }
            expected = Some(id.into());
            (format!("sweeps/{id}"), None)
        }
        _ => return Err("Unknown sweep action".into()),
    };
    // Every uncertain POST retains the persisted ID and exact input. A failed
    // response cannot trigger another submission or erase the pending owner.
    let response = fetch(c, &format!("{}/{tail}", flex::native::API), body.as_ref())
        .await
        .map_err(|e| e.message)?;
    let message = if action == "flexible-sweep-recover" {
        state.recover(response, model)?
    } else {
        state.accept(response, model, expected.as_deref(), pending)?;
        "Exact sweep and saved sample lineage read back.".into()
    };
    save(app, model, state).await?;
    Ok(message)
}
