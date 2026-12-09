// Uses the existing single HARP numerical owner; no secondary worker or retry.
use super::*;
async fn commit(app: &Shared, w: crate::model::Workspace, base: &str) -> Result<()> {
    flex::harp::validate(&w)?;
    let (expected, raw) = {
        let a = app.borrow();
        let mut meta: Value =
            serde_json::from_str(&a.flexible.metadata()?).map_err(|e| e.to_string())?;
        meta["harp"] = serde_json::to_value(&w).map_err(|e| e.to_string())?;
        meta["harp_base"] = json!(base);
        (
            a.flexible_store.saved.clone(),
            serde_json::to_string(&meta).map_err(|e| e.to_string())?,
        )
    };
    crate::browser_storage::write_for(flex::STORAGE, expected, raw.clone()).await?;
    let mut a = app.borrow_mut();
    a.flexible.harp = Some(w);
    a.flexible.harp_base = Some(base.into());
    a.flexible_store.saved = Some(raw);
    Ok(())
}
pub(super) fn start(app: Shared, action: String) -> Result<()> {
    if action == "flexible-harp-export" {
        let mut a = app.borrow_mut();
        if a.flexible_busy
            || a.flexible_store.active
            || a.flexible_store.blocked
            || !a.flexible_store.loaded
        {
            return Err("Wait for the saved operation before exporting".into());
        }
        let w = a.flexible.harp.as_ref().ok_or("No saved HARP record")?;
        flex::harp::validate(w)?;
        let raw = metaclaw_contracts::yaml_output::encode_with_nodes(
            &serde_json::to_value(w).map_err(|e| e.to_string())?,
            model::MAX_DOCUMENT,
            100000,
        )
        .map_err(|e| e.to_string())?;
        a.prepare_download(&raw, "flexible-harp-record.yaml")?;
        a.message = "Exact HARP scene, settings and recorded result prepared for download.".into();
        a.error = false;
        a.render();
        return Ok(());
    }
    let recovery = value("flexible-recovery");
    let connection = connection()?;
    {
        let a = app.borrow();
        if a.busy
            || a.flexible_busy
            || a.flexible_store.active
            || a.flexible_store.blocked
            || !a.flexible_store.loaded
        {
            return Err("Wait for the owned runtime or saved operation".into());
        }
        if a.flexible
            .harp_base
            .as_ref()
            .is_some_and(|base| base != &connection.base)
        {
            return Err("Reconnect the runtime that owns this Flexible HARP record".into());
        }
        if ["flexible-harp-readiness", "flexible-harp-evaluate"].contains(&action.as_str()) {
            if a.flexible.native_busy() {
                return Err(
                    "Resolve the active or uncertain native Flexible calculation first".into(),
                );
            }
            flex::scene::harp_scene(&flex::project(a.flexible.model), a.flexible.state())?;
            if a.workspace.active() || a.workspace.unknown_submission {
                return Err("Resolve the other active or uncertain antenna request before starting Flexible".into());
            }
        }
    }
    app.borrow_mut().flexible_busy = true;
    spawn_local(async move {
        let result = run(&app, &connection, &action, &recovery).await;
        let mut a = app.borrow_mut();
        a.flexible_busy = false;
        match result {
            Ok(message) => {
                a.message = message;
                a.error = false;
            }
            Err(e) => {
                a.message = e;
                a.error = true;
            }
        }
        a.render();
    });
    Ok(())
}
async fn run(app: &Shared, c: &Connection, action: &str, recovery: &str) -> Result<String> {
    let mut w = match &app.borrow().flexible.harp {
        Some(w) => w.clone(),
        None => flex::harp::seed()?,
    };
    let request = w.request()?;
    let current_id = w
        .job
        .as_ref()
        .and_then(|j| j["id"].as_str())
        .map(str::to_string);
    let (tail, body, expected) = match action {
        "flexible-harp-readiness" => {
            w.editable()?;
            (
                format!("{}/readiness", model::API),
                Some(
                    json!({"scene":request["scene"],"solver":request["solver"],"settings":request["settings"]}),
                ),
                None,
            )
        }
        "flexible-harp-evaluate" => {
            w.editable()?;
            if !app
                .borrow()
                .flexible
                .harp_readiness
                .as_ref()
                .is_some_and(|(base, prior, r)| {
                    base == &c.base
                        && model::same_data(prior, &request)
                        && r["ready"] == true
                        && r["supports_client_request_id"] == true
                })
            {
                return Err("Readiness must admit this exact flat printed request".into());
            }
            let mut bytes = [0_u8; 16];
            window()
                .crypto()
                .map_err(|_| "Secure request identity unavailable")?
                .get_random_values_with_u8_array(&mut bytes)
                .map_err(|_| "Secure request identity unavailable")?;
            let id = bytes.iter().map(|v| format!("{v:02x}")).collect();
            let readiness = app
                .borrow()
                .flexible
                .harp_readiness
                .as_ref()
                .unwrap()
                .2
                .clone();
            let body = w.begin_keyed_evaluation(id, &readiness)?;
            commit(app, w.clone(), &c.base).await?;
            (format!("{}/evaluations", model::API), Some(body), None)
        }
        "flexible-harp-refresh" => (
            format!(
                "{}/jobs/{}",
                model::API,
                current_id.as_ref().ok_or("No owned HARP job")?
            ),
            None,
            current_id.clone(),
        ),
        "flexible-harp-cancel" => {
            if !w.active() {
                return Err("No active owned HARP job".into());
            }
            (
                format!(
                    "{}/jobs/{}/cancel",
                    model::API,
                    current_id.as_ref().ok_or("Owned job missing")?
                ),
                Some(json!({})),
                current_id.clone(),
            )
        }
        "flexible-harp-recover" => {
            if w.unknown_submission
                && let Some(id) = &w.pending_evaluation_request_id
            {
                (
                    format!("{}/evaluation-requests/{id}", model::API),
                    None,
                    None,
                )
            } else {
                if !w.unknown_submission
                    || recovery.len() != 32
                    || !recovery
                        .bytes()
                        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
                {
                    return Err(
                        "Uncertain request and exact 32-character runtime job ID required".into(),
                    );
                }
                (
                    format!("{}/jobs/{recovery}", model::API),
                    None,
                    Some(recovery.into()),
                )
            }
        }
        _ => return Err("Unknown Flexible HARP operation".into()),
    };
    let response = match fetch(c, &tail, body.as_ref()).await {
        Ok(v) => v,
        Err(e) => {
            // A response error can follow durable reservation or dispatch.
            // Only the explicit request lookup may resolve this uncertainty.
            return Err(e.message);
        }
    };
    if action == "flexible-harp-readiness" {
        let ready = model::validate_readiness(&response, &request)?;
        commit(app, w, &c.base).await?;
        app.borrow_mut().flexible.harp_readiness = Some((c.base.clone(), request, response));
        return Ok(if ready{"Runtime admitted the exact flat printed input. Evaluation remains explicit."}else{"Runtime refused this exact physical scene. Its reasons are retained; no substitution or solve occurred."}.into());
    }
    if action == "flexible-harp-recover" && w.pending_evaluation_request_id.is_some() {
        let message = w.reconcile_evaluation_request(&response)?;
        commit(app, w, &c.base).await?;
        return Ok(message);
    }
    if action == "flexible-harp-evaluate"
        && response["client_request_id"].as_str() != w.pending_evaluation_request_id.as_deref()
    {
        return Err("Evaluation acknowledgment differs from the saved request identity. Completion remains unknown; recover the saved request.".into());
    }
    w.accept_job(response, &request, expected.as_deref())?;
    commit(app, w, &c.base).await?;
    Ok("Exact HARP job readback retained. Refresh for progress; cancellation requires a terminal runtime state. No MoM field evidence was reused.".into())
}
