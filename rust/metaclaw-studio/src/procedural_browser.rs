//! Explicit square-cap browser effects; every request has a durable owner.
use super::runtime_http::{Payload, data, identity, pair_local, request};
use super::*;
use crate::procedural::{Session, Workspace, capability};

/// Complete one compare-and-write transaction before crossing a dispatch boundary.
async fn save(app: &Shared) -> std::result::Result<(), Failure> {
    let (expected, raw) = {
        let a = app.borrow();
        (a.lens_saved.clone(), a.lens.persist()?)
    };
    crate::browser_storage::write(expected, raw.clone())
        .await
        .map_err(|error| {
            app.borrow_mut().lens_storage_error =
                Some(format!("Square-cap owner was not saved: {error}"));
            Failure::from(error)
        })?;
    let mut a = app.borrow_mut();
    a.lens_saved = Some(raw);
    a.lens_storage_error = None;
    Ok(())
}

pub(super) fn start(app: Shared, action: &str, target: &Element) -> Result<()> {
    {
        let mut a = app.borrow_mut();
        if a.busy || a.procedural_busy || a.hemisphere_busy || a.lens_save_active {
            return Err("Wait for the pending request or save".into());
        }
        if !a.lens_loaded || a.lens_restore_blocked {
            return Err("Resolve saved lens storage first".into());
        }
        a.procedural_busy = true;
        a.error = false;
    }
    let section = target.get_attribute("data-section").unwrap_or_default();
    let run = value("cap-run-id");
    let artifact = value("cap-artifact");
    let preset = value("cap-preset");
    let name = value("cap-preset-name");
    let action = action.to_string();
    app.borrow().render();
    spawn_local(async move {
        let outcome = execute(&app, &action, &section, &run, &artifact, &preset, &name).await;
        let mut a = app.borrow_mut();
        a.procedural_busy = false;
        match outcome {
            Ok(text) => {
                a.message = text;
                a.error = false;
            }
            Err(e) => {
                a.message = e.message;
                a.error = true;
            }
        }
        a.render();
    });
    Ok(())
}
async fn persist_local(app: &Shared, prior: Session) -> std::result::Result<(), Failure> {
    if let Err(e) = save(app).await {
        app.borrow_mut().lens.procedural = prior;
        return Err(e);
    }
    Ok(())
}
async fn read_owned(
    c: &Connection,
    session: &Session,
    id: &str,
) -> std::result::Result<Session, Failure> {
    if !crate::metasurface::run_id(id) {
        return Err("Enter an exact saved cap run ID".into());
    }
    let job = data(c, &format!("/api/lens/jobs/{id}"), None).await?;
    crate::procedural::job(&job, Some(id))?;
    let input = data(c, &format!("/api/lens/jobs/{id}/input"), None).await?;
    let mut next = session.clone();
    next.accept(&c.base, job, &input)?;
    if next
        .workspace
        .job
        .as_ref()
        .is_some_and(|j| j["status"] == "succeeded")
    {
        next.admit_result(data(c, &format!("/api/lens/jobs/{id}/result"), None).await?)?;
    }
    Ok(next)
}
async fn execute(
    app: &Shared,
    action: &str,
    section: &str,
    run: &str,
    artifact: &str,
    preset: &str,
    name: &str,
) -> std::result::Result<String, Failure> {
    if [
        "cap-section",
        "cap-draft",
        "cap-result",
        "cap-apply",
        "cap-discard",
        "cap-preset",
        "cap-save-preset",
        "cap-open",
        "cap-export",
        "cap-export-scene",
    ]
    .contains(&action)
    {
        let prior = app.borrow().lens.procedural.clone();
        {
            let mut a = app.borrow_mut();
            match action {
                "cap-section" => a.lens.procedural.section = section.into(),
                "cap-draft" => a.lens.procedural.workspace.view = "draft".into(),
                "cap-result" => a.lens.procedural.workspace.view = "result".into(),
                "cap-apply" => a.lens.procedural.apply()?,
                "cap-discard" => {
                    a.lens.procedural.editable()?;
                    a.lens.procedural.pending.clear();
                }
                "cap-preset" => a.lens.procedural.select_preset(preset)?,
                "cap-save-preset" => a.lens.procedural.save_preset(name)?,
                "cap-open" => {
                    a.lens.procedural.editable()?;
                    let incoming = Workspace::import(&a.procedural_document)?;
                    a.lens.procedural.open_workspace(incoming)?;
                }
                "cap-export" => {
                    let raw = a.lens.procedural.workspace.export()?;
                    a.prepare_download(&raw, "procedural-cap-workspace.json")?;
                    return Ok("Portable cap workspace ready. No evaluation requested.".into());
                }
                "cap-export-scene" => {
                    let raw = serde_json::to_string_pretty(&a.lens.procedural.workspace.draft)
                        .map_err(|e| e.to_string())?;
                    a.prepare_download(&raw, "procedural-cap-scene.json")?;
                    return Ok("Exact compact cap scene ready. No evaluation requested.".into());
                }
                _ => unreachable!(),
            }
            if let Err(e) = a.lens.procedural.validate() {
                a.lens.procedural = prior;
                return Err(e.into());
            }
        }
        persist_local(app, prior).await?;
        return Ok("Square-cap workspace saved. Recorded results and the other lens workspaces retain their own sources; no solve requested.".into());
    }
    if action == "cap-connect" {
        pair_local().await?;
    }
    let c = connection()?;
    identity(&c).await?;
    if action == "cap-connect" {
        let caps = data(&c, "/api/lens/capabilities", None).await?;
        let admitted = capability(&caps);
        app.borrow_mut().procedural_capability = Some((c, caps));
        admitted?;
        return Ok("Connected to the procedural scalar evaluator. No evaluation requested.".into());
    }
    if ["cap-evaluate", "cap-optimize", "cap-reconcile"].contains(&action) {
        {
            let a = app.borrow();
            let (_, caps) = a
                .procedural_capability
                .as_ref()
                .filter(|(owner, _)| *owner == c)
                .ok_or("Connect and check this runtime first")?;
            capability(caps)?;
            a.lens.hemisphere.editable()?;
        }
        let current_caps = data(&c, "/api/lens/capabilities", None).await?;
        capability(&current_caps)?;
        let prior = app.borrow().lens.procedural.clone();
        let input = if action == "cap-reconcile" {
            prior.pending_request(&c.base)?
        } else {
            let mut bytes = [0u8; 16];
            window()
                .crypto()
                .map_err(|_| "Browser random generator unavailable")?
                .get_random_values_with_u8_array(&mut bytes)
                .map_err(|_| "Request identity generation failed")?;
            let key = bytes.iter().map(|b| format!("{b:02x}")).collect::<String>();
            if action == "cap-optimize" {
                crate::procedural::search_capability(&current_caps)?;
            }
            app.borrow_mut().lens.procedural.begin_action(&c.base, &key, if action == "cap-optimize" {"optimize"} else {"evaluate"})?
        };
        persist_local(app, prior.clone()).await?;
        let accepted = match data(&c, "/api/lens/jobs", Some(&input)).await {
            Ok(v) => v,
            Err(e) => {
                if e.definitive {
                    app.borrow_mut().lens.procedural = prior;
                    save(app).await?;
                }
                return Err(e);
            }
        };
        crate::procedural::job(&accepted, None).map_err(Failure::uncertain)?;
        {
            let mut a = app.borrow_mut();
            let owner = a
                .lens
                .procedural
                .owner
                .as_mut()
                .ok_or("Saved request owner missing")?;
            owner.run_id = accepted["run_id"].as_str().map(str::to_owned);
            owner.source_binding = Some(accepted["source_binding"].clone());
            a.lens.procedural.workspace.job = Some(accepted.clone());
        }
        save(app).await?;
        let saved_session = app.borrow().lens.procedural.clone();
        let next = read_owned(&c, &saved_session, accepted["run_id"].as_str().unwrap()).await?;
        app.borrow_mut().lens.procedural = next;
        save(app).await?;
        return Ok("Cap evaluation accepted with exact input ownership. Refresh explicitly for progress or completion.".into());
    }
    if !["cap-refresh", "cap-cancel", "cap-reopen", "cap-artifact"].contains(&action) {
        return Err("Unsupported cap action".into());
    }
    let mut session = app.borrow().lens.procedural.clone();
    let id = if action == "cap-reopen" {
        if session.editable().is_ok() {
            session.owner = None;
        }
        run.trim().to_string()
    } else {
        session
            .workspace
            .job
            .as_ref()
            .and_then(|j| j["run_id"].as_str())
            .ok_or("No owned cap evaluation")?
            .into()
    };
    let mut next = read_owned(&c, &session, &id).await?;
    if action == "cap-cancel" {
        if next
            .workspace
            .job
            .as_ref()
            .is_some_and(crate::hemisphere_jobs::terminal)
        {
            return Err("The owned job has already finished".into());
        }
        data(&c, &format!("/api/lens/jobs/{id}/cancel"), Some(&json!({}))).await?;
        next = read_owned(&c, &next, &id).await?;
    }
    if action == "cap-artifact" {
        let j = next.workspace.job.as_ref().ok_or("Owned cap job absent")?;
        let checkpoint = artifact == "radome-checkpoint.yaml" && j["checkpoint_artifacts"].as_array().is_some_and(|a| a.iter().any(|v| v == artifact));
        let final_artifact = j["status"] == "succeeded" && metaclaw_lens::radome_result::artifacts(next.owner.as_ref().map(|o| o.action.as_str()).unwrap_or("evaluate")).contains(&artifact);
        if !checkpoint && !final_artifact {
            return Err("Verified artifact requires a successful owned cap job".into());
        }
        let Payload::Artifact(blob) = request(
            &c,
            &format!("/api/lens/jobs/{id}/artifacts/{artifact}"),
            None,
            true,
        )
        .await?
        else {
            unreachable!()
        };
        let url = web_sys::Url::create_object_url_with_blob(&blob)
            .map_err(|_| "Artifact download unavailable")?;
        let mut a = app.borrow_mut();
        if let Some(prior) = a.lens_export_url.replace(url) {
            let _ = web_sys::Url::revoke_object_url(&prior);
        }
        a.lens_export_name = artifact.into();
        a.lens_export_page = "procedural".into();
    }
    let status = next
        .workspace
        .job
        .as_ref()
        .map(|j| j["status"].to_string())
        .unwrap_or_default();
    app.borrow_mut().lens.procedural = next;
    save(app).await?;
    Ok(format!(
        "Cap job {id}: {status}. Exact recorded input verified; no new solve requested."
    ))
}
