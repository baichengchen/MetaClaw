//! Explicit hemisphere HTTP effects. No polling, submission retry or numerical work.
use super::*;
use crate::hemisphere_jobs as jobs;

enum Payload {
    Data(Value),
    Artifact(web_sys::Blob),
}
async fn request(
    c: &Connection,
    path: &str,
    body: Option<&Value>,
    artifact: bool,
) -> std::result::Result<Payload, Failure> {
    current(c)?;
    let init = RequestInit::new();
    init.set_method(if body.is_some() { "POST" } else { "GET" });
    init.set_mode(web_sys::RequestMode::Cors);
    init.set_credentials(web_sys::RequestCredentials::Omit);
    init.set_redirect(web_sys::RequestRedirect::Error);
    init.set_cache(web_sys::RequestCache::NoStore);
    if let Some(body) = body {
        let raw = serde_json::to_string(body).map_err(|_| "Cannot serialize hemisphere request")?;
        if raw.len() > 2 * 1024 * 1024 {
            return Err("Hemisphere request exceeds 2 MiB".into());
        }
        init.set_body(&JsValue::from_str(&raw));
    }
    let controller = web_sys::AbortController::new().map_err(|_| "Abort controller unavailable")?;
    init.set_signal(Some(&controller.signal()));
    let request = Request::new_with_str_and_init(&format!("{}{path}", c.base), &init)
        .map_err(|_| "Cannot create hemisphere request")?;
    request
        .headers()
        .set(
            "Accept",
            if artifact {
                "application/octet-stream"
            } else {
                "application/yaml"
            },
        )
        .map_err(|_| "Header refused")?;
    request
        .headers()
        .set("X-MetaClaw-Control-Token", &c.token)
        .map_err(|_| "Header refused")?;
    if body.is_some() {
        request
            .headers()
            .set("Content-Type", "application/yaml")
            .map_err(|_| "Header refused")?;
    }
    let abort = Closure::<dyn FnMut()>::new(move || controller.abort());
    let timer = window()
        .set_timeout_with_callback_and_timeout_and_arguments_0(
            abort.as_ref().unchecked_ref(),
            20_000,
        )
        .map_err(|_| "Cannot set request deadline")?;
    let result=async {
        let response=JsFuture::from(window().fetch_with_request(&request)).await.map_err(|_|Failure::uncertain("Hemisphere request interrupted or timed out. Submission may have been accepted; recover its exact job before resubmitting."))?.dyn_into::<Response>().map_err(|_|Failure::uncertain("Invalid hemisphere response"))?;
        current(c).map_err(Failure::uncertain)?;
        if !response.ok() {return Err(Failure {message:format!("Hemisphere runtime refused the request (HTTP {}). Prior input and results retained.",response.status()),definitive:(400..500).contains(&response.status())});}
        if artifact {
            let blob=JsFuture::from(response.blob().map_err(|_|Failure::uncertain("Artifact response absent"))?).await.map_err(|_|Failure::uncertain("Artifact response interrupted"))?.dyn_into::<web_sys::Blob>().map_err(|_|Failure::uncertain("Artifact response is not binary"))?;
            current(c).map_err(Failure::uncertain)?;
            if blob.size()>64.*1024.*1024. {return Err(Failure::uncertain("Runtime artifact exceeds 64 MiB"));}
            return Ok(Payload::Artifact(blob));
        }
        let media=response.headers().get("Content-Type").map_err(|_|Failure::uncertain("Response content type unavailable"))?.unwrap_or_default();
        if !media.starts_with("application/yaml") {return Err(Failure::uncertain("Hemisphere runtime did not return the canonical YAML transport"));}
        let raw=JsFuture::from(response.text().map_err(|_|Failure::uncertain("Hemisphere response absent"))?).await.map_err(|_|Failure::uncertain("Hemisphere response interrupted"))?.as_string().ok_or_else(||Failure::uncertain("Non-text hemisphere response"))?;
        current(c).map_err(Failure::uncertain)?;
        crate::document::decode(&raw,4*1024*1024,500_000).map(Payload::Data).map_err(Failure::uncertain)
    }.await;
    window().clear_timeout_with_handle(timer);
    result
}
async fn data(
    c: &Connection,
    path: &str,
    body: Option<&Value>,
) -> std::result::Result<Value, Failure> {
    match request(c, path, body, false).await? {
        Payload::Data(value) => Ok(value),
        _ => unreachable!(),
    }
}
async fn identity(c: &Connection) -> std::result::Result<(), Failure> {
    let hello = data(c, "/api/hello", None).await?;
    let cfg = &hello["configurator"];
    if hello["success"] != true
        || hello["product"] != "metaclaw"
        || hello["protocol"] != "metaclaw.configurator/1"
        || hello["contract"] != "metaclaw.webui-runtime/1"
        || cfg["paired"] != true
        || cfg["pairing_required"] != false
        || cfg["origin_allowed"] != true
        || cfg["multi_principal"] != false
    {
        return Err("Runtime identity or pairing refused".into());
    }
    Ok(())
}
async fn pair_local() -> std::result::Result<(), Failure> {
    let origin = window()
        .location()
        .origin()
        .map_err(|_| "Local origin unavailable")?;
    let address = web_sys::Url::new(&origin).map_err(|_| "Invalid local origin")?;
    if !["http:", "https:"].contains(&address.protocol().as_str())
        || !["localhost", "127.0.0.1", "[::1]"].contains(&address.hostname().as_str())
    {
        return Err("Pair this tab with its loopback runtime".into());
    }
    if connection().is_ok_and(|c| c.base != origin) {
        return Ok(());
    }
    let init = RequestInit::new();
    init.set_method("POST");
    init.set_body(&JsValue::from_str("{}"));
    init.set_redirect(web_sys::RequestRedirect::Error);
    init.set_credentials(web_sys::RequestCredentials::Omit);
    let request = Request::new_with_str_and_init(&format!("{origin}/api/pair"), &init)
        .map_err(|_| "Pair request unavailable")?;
    request
        .headers()
        .set("Content-Type", "application/yaml")
        .map_err(|_| "Pair header refused")?;
    let response = JsFuture::from(window().fetch_with_request(&request))
        .await
        .map_err(|_| "Private runtime unavailable")?
        .dyn_into::<Response>()
        .map_err(|_| "Pair response invalid")?;
    if !response.ok() {
        return Err("Local runtime pairing refused".into());
    }
    let raw = JsFuture::from(response.text().map_err(|_| "Pair response absent")?)
        .await
        .map_err(|_| "Pair response interrupted")?
        .as_string()
        .ok_or("Pair response invalid")?;
    let value = crate::document::decode(&raw, 64 * 1024, 1000)?;
    let token = value["token"]
        .as_str()
        .filter(|token| {
            token.len() >= 64
                && token.len() <= 256
                && token.bytes().all(|c| c.is_ascii_alphanumeric())
        })
        .ok_or("Pair token invalid")?;
    if value["origin"] != origin {
        return Err("Pair origin differs".into());
    }
    let storage = window()
        .session_storage()
        .map_err(|_| "Pair storage unavailable")?
        .ok_or("Pair storage unavailable")?;
    storage
        .set_item("metaclaw.configurator.active-base", &origin)
        .map_err(|_| "Pair storage failed")?;
    storage
        .set_item(&format!("metaclaw.configurator.token:{origin}"), token)
        .map_err(|_| "Pair storage failed")?;
    Ok(())
}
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
                Some(format!("Hemisphere owner was not saved: {error}"));
            Failure::from(error)
        })?;
    let mut a = app.borrow_mut();
    a.lens_saved = Some(raw);
    a.lens_storage_error = None;
    Ok(())
}
pub(super) fn start(app: Shared, action: &str) -> Result<()> {
    {
        let mut a = app.borrow_mut();
        if a.hemisphere_busy || a.procedural_busy || a.busy || a.lens_save_active {
            return Err("Wait for the pending request or browser save to finish".into());
        }
        if !a.lens_loaded || a.lens_restore_blocked {
            return Err("Resolve saved lens storage before runtime actions".into());
        }
        a.hemisphere_busy = true;
        a.error = false;
        a.message = "Awaiting the explicit hemisphere runtime request.".into();
    }
    let id = value("hemisphere-run-id").trim().to_string();
    let artifact = value("hemisphere-artifact");
    app.borrow().render();
    let action = action.to_string();
    spawn_local(async move {
        let result = execute(&app, &action, &id, &artifact).await;
        let mut a = app.borrow_mut();
        a.hemisphere_busy = false;
        match result {
            Ok(message) => {
                a.message = message;
                a.error = false;
            }
            Err(error) => {
                a.message = error.message;
                a.error = true;
            }
        }
        a.render();
    });
    Ok(())
}
async fn read_owned(
    c: &Connection,
    session: &crate::hemisphere::Session,
    id: &str,
) -> std::result::Result<crate::hemisphere::Session, Failure> {
    if !crate::metasurface::run_id(id) {
        return Err("Enter a valid saved hemisphere run ID".into());
    }
    let job = data(c, &format!("/api/lens/jobs/{id}"), None).await?;
    jobs::job(&job, Some(id))?;
    let input = data(c, &format!("/api/lens/jobs/{id}/input"), None).await?;
    let mut next = session.clone();
    next.accept(&c.base, job, &input)?;
    if next
        .workspace
        .job
        .as_ref()
        .is_some_and(|job| job["status"] == "succeeded")
    {
        let result = data(c, &format!("/api/lens/jobs/{id}/result"), None).await?;
        next.admit_result(result)?;
    }
    Ok(next)
}
async fn execute(
    app: &Shared,
    action: &str,
    id: &str,
    artifact: &str,
) -> std::result::Result<String, Failure> {
    if action == "hemisphere-connect" {
        pair_local().await?;
    }
    let c = connection()?;
    identity(&c).await?;
    if action == "hemisphere-connect" {
        let caps = data(&c, "/api/lens/capabilities", None).await?;
        let admitted = jobs::submission_capability(&caps);
        app.borrow_mut().hemisphere_capability = Some((c, caps));
        admitted?;
        return Ok("Connected to the canonical hemisphere analytical evaluator. No evaluation requested. Whole-dome Maxwell qualification remains separate.".into());
    }
    if action == "hemisphere-list" {
        let list = data(&c, "/api/lens/jobs", None).await?;
        let items = list["jobs"]
            .as_array()
            .filter(|jobs| jobs.len() <= 4096)
            .ok_or("Invalid or oversized hemisphere job inventory")?;
        for item in items {
            jobs::job(item, None)?;
        }
        app.borrow_mut().hemisphere_jobs = items.clone();
        return Ok(format!(
            "Read {} saved hemisphere jobs. Select an exact run ID to inspect or recover; no evaluation requested.",
            items.len()
        ));
    }
    if ["hemisphere-evaluate", "hemisphere-reconcile"].contains(&action) {
        let caps = {
            let a = app.borrow();
            a.hemisphere_capability
                .as_ref()
                .filter(|(owner, _)| *owner == c)
                .map(|(_, caps)| caps.clone())
                .ok_or("Connect and check this runtime's hemisphere capability first")?
        };
        jobs::submission_capability(&caps)?;
        // Recheck readiness immediately before the durable submission marker.
        jobs::submission_capability(&data(&c, "/api/lens/capabilities", None).await?)?;
        let prior = app.borrow().lens.hemisphere.clone();
        let request = if action == "hemisphere-reconcile" {
            app.borrow().lens.hemisphere.pending_request(&c.base)?
        } else {
            let mut bytes = [0u8; 16];
            window()
                .crypto()
                .map_err(|_| "Browser random generator unavailable")?
                .get_random_values_with_u8_array(&mut bytes)
                .map_err(|_| "Browser random generator failed")?;
            let client_request_id = bytes
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>();
            app.borrow_mut()
                .lens
                .hemisphere
                .begin(&c.base, &client_request_id)?
        };
        if let Err(error) = save(app).await {
            app.borrow_mut().lens.hemisphere = prior;
            return Err(error);
        }
        let accepted = match data(&c, "/api/lens/jobs", Some(&request)).await {
            Ok(value) => value,
            Err(error) => {
                if error.definitive {
                    app.borrow_mut().lens.hemisphere = prior;
                    save(app).await?;
                }
                return Err(error);
            }
        };
        jobs::job(&accepted, None).map_err(Failure::uncertain)?;
        // Preserve the returned ID before any further read; incomplete input readback stays locked.
        {
            let mut a = app.borrow_mut();
            let owner = a
                .lens
                .hemisphere
                .owner
                .as_mut()
                .expect("saved submission owner");
            owner.run_id = accepted["run_id"].as_str().map(str::to_string);
            owner.source_binding = Some(accepted["source_binding"].clone());
            a.lens.hemisphere.workspace.job = Some(accepted.clone());
        }
        save(app).await?;
        let session = app.borrow().lens.hemisphere.clone();
        let next = read_owned(&c, &session, accepted["run_id"].as_str().unwrap()).await?;
        app.borrow_mut().lens.hemisphere = next;
        save(app).await?;
        return Ok("Hemisphere evaluation accepted with its exact saved input. Refresh explicitly for progress or completion; no automatic retry or background polling is running.".into());
    }
    let mut session = app.borrow().lens.hemisphere.clone();
    let selected = if action == "hemisphere-reopen" {
        if session.editable().is_ok() {
            session.owner = None;
        }
        id.to_string()
    } else {
        session
            .workspace
            .job
            .as_ref()
            .and_then(|job| job["run_id"].as_str())
            .ok_or("No owned hemisphere job; select an exact saved run")?
            .into()
    };
    // Read and bind input before cancellation or artifact requests as well.
    let mut next = read_owned(&c, &session, &selected).await?;
    if action == "hemisphere-cancel" {
        if next.workspace.job.as_ref().is_some_and(jobs::terminal) {
            return Err("The owned hemisphere job is already terminal".into());
        }
        data(
            &c,
            &format!("/api/lens/jobs/{selected}/cancel"),
            Some(&json!({})),
        )
        .await?;
        next = read_owned(&c, &next, &selected).await?;
    }
    if action == "hemisphere-artifact" {
        if !metaclaw_contracts::hemisphere::ARTIFACTS.contains(&artifact) {
            return Err("Unknown hemisphere artifact".into());
        }
        if next
            .workspace
            .job
            .as_ref()
            .is_none_or(|job| job["status"] != "succeeded")
        {
            return Err("Verified artifacts require a succeeded owned job".into());
        }
        let Payload::Artifact(blob) = request(
            &c,
            &format!("/api/lens/jobs/{selected}/artifacts/{artifact}"),
            None,
            true,
        )
        .await?
        else {
            unreachable!()
        };
        let url = web_sys::Url::create_object_url_with_blob(&blob)
            .map_err(|_| "Artifact download URL unavailable")?;
        let mut a = app.borrow_mut();
        if let Some(prior) = a.lens_export_url.replace(url) {
            let _ = web_sys::Url::revoke_object_url(&prior);
        }
        a.lens_export_page = "hemisphere".into();
        a.lens_export_name = artifact.into();
    }
    let status = next
        .workspace
        .job
        .as_ref()
        .and_then(|job| job["status"].as_str())
        .unwrap_or("unknown")
        .to_string();
    app.borrow_mut().lens.hemisphere = next;
    save(app).await?;
    Ok(format!(
        "Hemisphere run {selected}: {status}. Exact runtime input verified; any recorded result retains its source scene. No new evaluation requested."
    ))
}
