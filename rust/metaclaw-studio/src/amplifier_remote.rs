//! Paired amplifier effects. Exact inputs are durable before the only submit.
use super::*;
use crate::amplifier::{Session, remote, text};
const ROOT: &str = "/api/rfic/amplifier";
enum Payload {
    Data(Value),
    Artifact(web_sys::Blob),
}
async fn data(
    c: &Connection,
    path: &str,
    body: Option<&Value>,
) -> std::result::Result<Value, Failure> {
    match request(c, path, body, false).await? {
        Payload::Data(v) => Ok(v),
        _ => unreachable!(),
    }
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
    if let Some(b) = body {
        let raw = serde_json::to_string(b).map_err(|_| "Amplifier request serialization failed")?;
        if raw.len() > 256 * 1024 {
            return Err("Amplifier request exceeds 256 KiB".into());
        }
        init.set_body(&JsValue::from_str(&raw));
    }
    let controller = web_sys::AbortController::new().map_err(|_| "Abort controller unavailable")?;
    init.set_signal(Some(&controller.signal()));
    let req = Request::new_with_str_and_init(&format!("{}{path}", c.base), &init)
        .map_err(|_| "Amplifier request unavailable")?;
    for (k, v) in [
        (
            "Accept",
            if artifact {
                "application/octet-stream"
            } else {
                "application/yaml, application/json"
            },
        ),
        ("X-MetaClaw-Control-Token", &c.token),
        ("Content-Type", "application/yaml"),
    ] {
        req.headers()
            .set(k, v)
            .map_err(|_| "Amplifier request header refused")?;
    }
    let abort = Closure::<dyn FnMut()>::new(move || controller.abort());
    let timer = window()
        .set_timeout_with_callback_and_timeout_and_arguments_0(
            abort.as_ref().unchecked_ref(),
            20_000,
        )
        .map_err(|_| "Request deadline unavailable")?;
    let result=async{
        let r=JsFuture::from(window().fetch_with_request(&req)).await.map_err(|_|Failure::uncertain("Amplifier transport interrupted or timed out. The exact pending request is retained; read it before an explicit retry."))?.dyn_into::<Response>().map_err(|_|Failure::uncertain("Invalid amplifier HTTP reply"))?;
        current(c).map_err(Failure::uncertain)?;
        if !r.ok(){let raw=JsFuture::from(r.text().map_err(|_|Failure::uncertain("Refusal text absent"))?).await.map_err(|_|Failure::uncertain("Refusal reply interrupted"))?.as_string().unwrap_or_default();let reason=crate::document::decode(&raw,128*1024,10_000).ok().map(|v|v["error"].as_str().unwrap_or("Runtime refused request").to_owned()).unwrap_or("Runtime refused request".into());return Err(Failure{message:format!("Amplifier HTTP {}: {reason}. Original input retained.",r.status()),definitive:(400..500).contains(&r.status())});}
        let media=r.headers().get("Content-Type").map_err(|_|Failure::uncertain("Missing amplifier content type"))?.unwrap_or_default();if !artifact && !["application/yaml","application/json"].iter().any(|s|media.starts_with(s)){return Err(Failure::uncertain("Unsupported amplifier response media"));}
        if artifact {
            let blob=JsFuture::from(r.blob().map_err(|_|Failure::uncertain("Artifact body absent"))?).await.map_err(|_|Failure::uncertain("Artifact download interrupted"))?.dyn_into::<web_sys::Blob>().map_err(|_|"Artifact body is not binary")?;
            current(c).map_err(Failure::uncertain)?;if blob.size()>128.*1024.*1024.{return Err(Failure::uncertain("Artifact exceeds 128 MiB"));}return Ok(Payload::Artifact(blob));
        }
        let raw=JsFuture::from(r.text().map_err(|_|Failure::uncertain("Amplifier reply absent"))?).await.map_err(|_|Failure::uncertain("Amplifier body interrupted; exact pending input retained"))?.as_string().ok_or("Amplifier response is not text")?;
        current(c).map_err(Failure::uncertain)?;crate::document::decode(&raw,16*1024*1024,2_000_000).map(Payload::Data).map_err(Failure::uncertain)
    }.await;
    window().clear_timeout_with_handle(timer);
    result
}
fn ready(a: &App, c: &Connection) -> Result<()> {
    let (bound, caps, _) = a
        .amplifier_capability
        .as_ref()
        .ok_or("Check amplifier service first")?;
    if bound != c
        || a.amplifier.remote.owner.as_ref().is_none_or(|o| {
            o.base != c.base || Some(o.namespace.as_str()) != caps["namespace_id"].as_str()
        })
    {
        return Err("Check this exact amplifier runtime owner after reconnecting".into());
    }
    remote::capabilities(caps)?;
    Ok(())
}
async fn persist(app: &Shared, c: &Connection, next: Session) -> std::result::Result<(), Failure> {
    current(c)?;
    let (expected, raw) = {
        let a = app.borrow();
        (a.amplifier_store.saved.clone(), next.persist()?)
    };
    if let Err(e) = crate::browser_storage::write_for("rfic-amplifier", expected, raw.clone()).await
    {
        app.borrow_mut().amplifier_store.error = Some(format!(
            "Amplifier request/result was not saved: {e}. Original durable state retained."
        ));
        return Err(e.into());
    }
    let mut a = app.borrow_mut();
    a.amplifier = next;
    a.amplifier_store.saved = Some(raw);
    a.amplifier_store.error = None;
    current(c).map_err(Failure::uncertain)
}
async fn read_owned(
    c: &Connection,
    s: &Session,
    id: &str,
) -> std::result::Result<Session, Failure> {
    if !metaclaw_amplifier::contract::run_id(id) {
        return Err("Enter an exact 12-character amplifier run ID".into());
    }
    let j = data(c, &format!("{ROOT}/jobs/{id}"), None).await?;
    let input = data(c, &format!("{ROOT}/jobs/{id}/input"), None).await?;
    if j["run_id"] != id {
        return Err("Amplifier reply run differs".into());
    }
    let mut next = s.clone();
    next.accept_job(j, &input)?;
    if next
        .remote
        .job
        .as_ref()
        .is_some_and(|j| j["status"] == "succeeded")
    {
        next.admit_result(data(c, &format!("{ROOT}/jobs/{id}/result"), None).await?)?;
    }
    Ok(next)
}
pub(super) fn render(a: &App) {
    if a.page != "amplifier" {
        return;
    }
    let s = &a.amplifier;
    let blocked = a.amplifier_busy
        || a.amplifier_store.active
        || !a.amplifier_store.loaded
        || a.amplifier_store.blocked;
    let connected = connection().is_ok_and(|c| ready(a, &c).is_ok());
    let button = |action: &str, label: &str, disabled: bool| {
        format!(
            "<button data-action=\"amplifier-remote-{action}\" {}>{}</button>",
            if disabled { "disabled" } else { "" },
            view::escape(label)
        )
    };
    let mut h = String::from(
        "<section class=\"notice\" data-amplifier-remote=\"true\"><h3>Owned circuit runtime</h3>",
    );
    h.push_str(&button("check", "Check amplifier service", blocked));
    let admitted = a.amplifier_capability.as_ref().is_some_and(|(_, caps, r)| {
        r["capabilities"][text(&s.work.project["analysis"]["kind"])]["ready"] == true
            && caps["busy"] == false
            && caps["closed"] == false
            && caps["blocked"].is_null()
    });
    h.push_str(&button(
        "run",
        "Run circuit analysis",
        blocked || !connected || !admitted || s.runtime_locked() || !s.pending.is_empty(),
    ));
    h.push_str(&button(
        "refresh",
        "Refresh recorded job",
        blocked || !connected,
    ));
    h.push_str(&button(
        "cancel",
        "Cancel circuit analysis",
        blocked || !connected || !s.runtime_locked(),
    ));
    h.push_str(&button("history", "Refresh history", blocked || !connected));
    if let Some(r) = &s.remote.submission {
        h.push_str(&format!("<p>Durable pending request <code>{}</code>. Original project retained. Readback starts no work.</p>",view::escape(&r.client_request_id)));
        h.push_str(&button(
            "recover",
            "Read pending request",
            blocked || !connected,
        ));
        h.push_str(&button(
            "retry",
            "Retry original request",
            blocked || !connected,
        ));
    }
    if let Some((_, _, r)) = &a.amplifier_capability {
        h.push_str(&format!(
            "<p>External solver {} · DC/AC: {} · nonlinear: {}. {}</p>",
            view::escape(text(&r["engine_versions"]["version"])),
            r["capabilities"]["dc_ac"]["ready"],
            r["capabilities"]["nonlinear"]["ready"],
            view::escape(text(&r["error"]))
        ));
    }
    if let Some(j) = &s.remote.job {
        h.push_str(&format!(
            "<p data-amplifier-job=\"{}\">Run {} · {} · cleanup {}</p>",
            view::escape(text(&j["run_id"])),
            view::escape(text(&j["run_id"])),
            view::escape(text(&j["status"])),
            j["cleanup_verified"]
        ));
    }
    h.push_str("<label for=\"amplifier-run-id\">Saved run ID</label><input id=\"amplifier-run-id\" maxlength=\"12\">");
    h.push_str(&button(
        "open",
        "Open recorded run",
        blocked || !connected || s.runtime_locked(),
    ));
    if !a.amplifier_jobs.is_empty() {
        h.push_str("<details><summary>Runtime history</summary>");
        for j in &a.amplifier_jobs {
            h.push_str(&format!("<button data-action=\"amplifier-remote-open\" data-run=\"{}\" {}>{} · {} · revision {}</button>",view::escape(text(&j["run_id"])),if blocked||s.runtime_locked(){"disabled"}else{""},view::escape(text(&j["run_id"])),view::escape(text(&j["status"])),j["project_revision"]));
        }
        h.push_str("</details>");
    }
    if let Some(r) = &s.remote.result {
        h.push_str("<label for=\"amplifier-artifact\">Exact recorded artifact</label><select id=\"amplifier-artifact\"><option>result.yaml</option>");
        for name in r["artifacts"].as_object().unwrap().keys() {
            h.push_str(&format!("<option>{}</option>", view::escape(name)));
        }
        h.push_str("</select>");
        h.push_str(&button(
            "artifact",
            "Download recorded artifact",
            blocked || !connected,
        ));
    }
    h.push_str("<p>External ngspice uses the declared circuit/model allocation. Recorded results retain their solver identity; physical extraction and E/H have separate admission.</p></section>");
    if let Ok(Some(header)) = a.root.query_selector("header.titlebar") {
        let _ = header.insert_adjacent_html("afterend", &h);
    }
    let _ = a.root.set_attribute(
        "data-amplifier-busy",
        if a.amplifier_busy { "true" } else { "false" },
    );
}
pub(super) fn start(app: Shared, action: &str, target: &Element) -> Result<()> {
    let run = target
        .get_attribute("data-run")
        .unwrap_or_else(|| value("amplifier-run-id"));
    let artifact = value("amplifier-artifact");
    start_owned(app, action.to_owned(), run, artifact)
}
fn start_owned(app: Shared, action: String, run: String, artifact: String) -> Result<()> {
    {
        let mut a = app.borrow_mut();
        if a.amplifier_busy
            || a.amplifier_store.active
            || !a.amplifier_store.loaded
            || a.amplifier_store.blocked
        {
            return Err("Wait for the amplifier request/save or resolve retained storage".into());
        }
        a.amplifier_busy = true;
        a.error = false;
    }
    app.borrow().render();
    spawn_local(async move {
        let result = execute(&app, &action, &run, &artifact).await;
        let accepted = result.is_ok();
        let mut a = app.borrow_mut();
        a.amplifier_busy = false;
        match result {
            Ok(s) => {
                a.message = s;
                a.error = false;
            }
            Err(e) => {
                a.message = e.message;
                a.error = true;
            }
        }
        a.render();
        let poll = accepted && a.amplifier.remote.job.as_ref().is_some_and(remote::active);
        drop(a);
        if poll {
            schedule_refresh(app);
        }
    });
    Ok(())
}
fn schedule_refresh(app: Shared) {
    let callback = Closure::once_into_js(move || {
        let a = app.borrow();
        if !a.amplifier.remote.job.as_ref().is_some_and(remote::active) {
            return;
        }
        let busy = a.amplifier_busy || a.amplifier_store.active;
        drop(a);
        if busy {
            schedule_refresh(app);
        } else {
            let _ = start_owned(
                app,
                "amplifier-remote-refresh".into(),
                String::new(),
                String::new(),
            );
        }
    });
    let _ = window()
        .set_timeout_with_callback_and_timeout_and_arguments_0(callback.unchecked_ref(), 750);
}
async fn execute(
    app: &Shared,
    action: &str,
    run: &str,
    artifact: &str,
) -> std::result::Result<String, Failure> {
    if action == "amplifier-remote-check" {
        super::runtime_http::pair_local().await?;
    }
    let c = connection()?;
    super::runtime_http::identity(&c).await?;
    let caps = data(&c, &format!("{ROOT}/capabilities"), None).await?;
    remote::capabilities(&caps)?;
    let mut next = app.borrow().amplifier.clone();
    next.bind_runtime(&c.base, &caps)?;
    if action == "amplifier-remote-check" {
        let r = data(&c, &format!("{ROOT}/readiness"), None).await?;
        if r["capability"] != "rfic.amplifier.sg13g2"
            || r["namespace_id"] != caps["namespace_id"]
            || !model::same_data(&r["preset"], &crate::amplifier::reference()["project"])
            || !model::same_data(
                &r["admitted_settings"],
                &crate::amplifier::reference()["admitted_settings"],
            )
        {
            return Err("Amplifier readiness/source contract differs".into());
        }
        persist(app, &c, next).await?;
        app.borrow_mut().amplifier_capability = Some((c.clone(), caps.clone(), r));
    } else {
        ready(&app.borrow(), &c)?;
    }
    next = app.borrow().amplifier.clone();
    if [
        "amplifier-remote-check",
        "amplifier-remote-history",
        "amplifier-remote-recover",
    ]
    .contains(&action)
    {
        let list = data(&c, &format!("{ROOT}/jobs"), None).await?;
        if list["namespace_id"] != caps["namespace_id"] {
            return Err("Amplifier history namespace differs".into());
        }
        let jobs = list["jobs"]
            .as_array()
            .filter(|a| a.len() <= 8192)
            .ok_or("Invalid amplifier history")?;
        for j in jobs {
            remote::job(j)?;
        }
        app.borrow_mut().amplifier_jobs = jobs.clone();
        if action == "amplifier-remote-recover" {
            let s = next
                .remote
                .submission
                .as_ref()
                .ok_or("No saved pending request")?;
            let found = jobs
                .iter()
                .filter(|j| j["client_request_id"] == s.client_request_id)
                .collect::<Vec<_>>();
            if found.len() != 1 {
                return Err("Exact pending request is not uniquely recorded. No work submitted; original request remains available for explicit retry.".into());
            }
            next = read_owned(&c, &next, text(&found[0]["run_id"])).await?;
            persist(app, &c, next).await?;
            return Ok(
                "Recovered exact amplifier request and input without submitting work.".into(),
            );
        }
        return Ok(
            "Amplifier source owner and current readiness read. No circuit calculation requested."
                .into(),
        );
    }
    if ["amplifier-remote-run", "amplifier-remote-retry"].contains(&action) {
        if action == "amplifier-remote-run" {
            let r = data(&c, &format!("{ROOT}/readiness"), None).await?;
            if r["namespace_id"] != caps["namespace_id"]
                || r["capabilities"][text(&next.work.project["analysis"]["kind"])]["ready"] != true
            {
                return Err("Requested circuit analysis is unavailable; no job submitted".into());
            }
            let mut bytes = [0; 16];
            window()
                .crypto()
                .map_err(|_| "Secure request identity unavailable")?
                .get_random_values_with_u8_array(&mut bytes)
                .map_err(|_| "Request identity generation failed")?;
            let id = bytes.iter().map(|b| format!("{b:02x}")).collect::<String>();
            next.begin_run(&id)?;
            persist(app, &c, next.clone()).await?;
        }
        let j = data(&c, &format!("{ROOT}/jobs"), Some(&next.request()?)).await?;
        remote::job(&j)?;
        next = read_owned(&c, &next, text(&j["run_id"])).await?;
        persist(app, &c, next).await?;
        return Ok("Circuit request is bound to its original durable input. Refresh its recorded job for completion.".into());
    }
    if action == "amplifier-remote-artifact" {
        if !remote::artifact(artifact) {
            return Err("Select a listed recorded artifact".into());
        }
        let r = next
            .remote
            .result
            .as_ref()
            .ok_or("Read recorded result first")?;
        if artifact != "result.yaml" && r["artifacts"].get(artifact).is_none() {
            return Err("Artifact is not listed by recorded result".into());
        }
        let Payload::Artifact(blob) = request(
            &c,
            &format!("{ROOT}/jobs/{}/artifacts/{artifact}", text(&r["run_id"])),
            None,
            true,
        )
        .await?
        else {
            unreachable!()
        };
        current(&c)?;
        if blob.size() > 128. * 1024. * 1024.
            || (artifact != "result.yaml"
                && Some(blob.size() as u64) != r["artifacts"][artifact]["bytes"].as_u64())
        {
            return Err("Recorded artifact byte count differs".into());
        }
        let url = web_sys::Url::create_object_url_with_blob(&blob)
            .map_err(|_| "Artifact download URL unavailable")?;
        let mut a = app.borrow_mut();
        if let Some(old) = a.lens_export_url.replace(url) {
            let _ = web_sys::Url::revoke_object_url(&old);
        }
        a.lens_export_name = artifact.into();
        a.lens_export_page = "amplifier".into();
        return Ok("Exact recorded artifact download prepared; no new calculation.".into());
    }
    let id = if action == "amplifier-remote-open" {
        run.to_owned()
    } else {
        next.remote
            .job
            .as_ref()
            .map(|j| text(&j["run_id"]).to_owned())
            .or_else(|| next.work.job_reference.as_ref().map(|r| r.run_id.clone()))
            .or_else(|| {
                next.work
                    .result_reference
                    .as_ref()
                    .map(|r| r.run_id.clone())
            })
            .ok_or("No saved amplifier run; recover a pending request or open a run from history")?
    };
    if action == "amplifier-remote-cancel" {
        if !metaclaw_amplifier::contract::run_id(&id) {
            return Err("Invalid saved run ID".into());
        }
        data(&c, &format!("{ROOT}/jobs/{id}/cancel"), Some(&json!({}))).await?;
    }
    if ![
        "amplifier-remote-cancel",
        "amplifier-remote-open",
        "amplifier-remote-refresh",
    ]
    .contains(&action)
    {
        return Err("Unknown amplifier remote action".into());
    }
    next = read_owned(&c, &next, &id).await?;
    let status = text(&next.remote.job.as_ref().unwrap()["status"]).to_owned();
    persist(app, &c, next).await?;
    Ok(format!(
        "Recorded amplifier job {id}: {status}. Exact input and editable source retained."
    ))
}
