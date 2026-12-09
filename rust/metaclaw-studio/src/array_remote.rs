//! Paired source transactions. Each POST has a durable exact browser owner.
use super::*;
use crate::array4x4::{MAX_BUNDLE, remote, text};
const ROOT: &str = "/api/rfic/array4x4";
mod analytical {
    include!("array_beam_browser.rs");
}

fn ready(a: &App, c: &Connection) -> Result<()> {
    let (bound, caps) = a
        .array_capability
        .as_ref()
        .ok_or("Check array service first")?;
    if bound != c {
        return Err("Check array service after reconnecting".into());
    }
    remote::capability(caps)?;
    if a.array.work().remote_namespace.as_deref() != caps["namespace_id"].as_str() {
        return Err("Check the current source namespace against this recorded bundle".into());
    }
    Ok(())
}
pub(super) fn render(a: &App) {
    analytical::render(a);
    let blocked =
        a.array_busy || !a.array_store.loaded || a.array_store.blocked || a.array_store.active;
    let w = a.array.work();
    let button = |action: &str, label: &str, disabled: bool| {
        format!(
            "<button data-action=\"array-remote-{action}\" {}>{}</button>",
            if disabled { "disabled" } else { "" },
            view::escape(label)
        )
    };
    let mut h = String::from(
        "<section class=\"notice\" data-array-remote=\"true\"><div class=\"service-toolbar\"><h3>Canonical source service</h3>",
    );
    h.push_str(&button("check", "Check array service", blocked));
    h.push_str(&button(
        "load",
        "Load current runtime revision",
        blocked || w.submission.is_some() || w.draft.is_some() || !w.pending.is_empty(),
    ));
    h.push_str("<details class=\"service-details\"><summary>Service scope</summary><p>Apply regenerates the canonical source geometry, complete ports and stack. Analytical array jobs have a separate recorded-result owner below. Circuit and EM extraction require their admitted services.</p></details></div>");
    if let Some(s) = &w.submission {
        h.push_str(&format!("<p>Pending request <code>{}</code>. Original draft, expected revision and runtime owner are saved. Readback does not submit work.</p>",view::escape(text(&s.request["idempotency_key"]))));
        h.push_str(&button("read", "Read transaction", blocked));
        h.push_str(&button("retry", "Retry original request", blocked));
        if s.request.get("expected_state_revision").is_some() && w.draft.is_some() {
            h.push_str("<p>If a later runtime design revision conflicts with this draft, export the draft first. The explicit recovery below discards its staged edits and text only after the exact stored word is verified.</p>");
            h.push_str(&button(
                "read-discard",
                "Read stored word and discard design draft",
                blocked,
            ));
        }
    }
    h.push_str("</section>");
    if let Ok(Some(header)) = a.root.query_selector("header.titlebar") {
        let _ = header.insert_adjacent_html("afterend", &h);
    }
    let connected = connection()
        .is_ok_and(|c| ready(a, &c).is_ok() && w.remote_base.as_deref() == Some(c.base.as_str()))
        && w.submission.is_none()
        && !blocked;
    let allowed = connected && w.draft.is_some();
    if let Ok(Some(button)) = a.root.query_selector("[data-action=array-remote-apply]")
        && allowed
    {
        let _ = button.remove_attribute("disabled");
        button.set_text_content(Some("Apply to runtime"));
    }
    if let Ok(Some(button)) = a.root.query_selector("[data-action=array-remote-word]")
        && connected
        && w.word_request("check-only").is_ok()
    {
        let _ = button.remove_attribute("disabled");
    }
    let _ = a.root.set_attribute(
        "data-array-busy",
        if a.array_busy { "true" } else { "false" },
    );
}
fn guard(a: &App, c: &Connection, id: &str, source: &str) -> Result<()> {
    current(c)?;
    let w = a
        .array
        .designs
        .get(id)
        .ok_or("Array response owner was removed")?;
    if w.source != source {
        return Err("Array response belongs to a replaced recorded revision".into());
    }
    Ok(())
}
async fn save_owned(app: &Shared, c: &Connection, id: &str, source: &str) -> Result<()> {
    let (expected, raw) = {
        let a = app.borrow();
        guard(&a, c, id, source)?;
        (a.array_store.saved.clone(), a.array.persist()?)
    };
    let result = crate::browser_storage::write_for("rfic-array4x4", expected, raw.clone()).await;
    let mut a = app.borrow_mut();
    guard(&a, c, id, source)?;
    match result {
        Ok(()) => {
            a.array_store.saved = Some(raw);
            a.array_store.error = None;
            Ok(())
        }
        Err(e) => {
            a.array_store.error = Some(format!(
                "Array transaction was not saved: {e}. Export this tab's work."
            ));
            Err(e)
        }
    }
}
async fn retain_change(
    app: &Shared,
    c: &Connection,
    id: &str,
    previous: crate::array4x4::Work,
) -> Result<()> {
    let next_source = app.borrow().array.designs[id].source.clone();
    if let Err(e) = save_owned(app, c, id, &next_source).await {
        // Keep the already-durable pending record in memory too. Otherwise a
        // failed final save would unlock a new POST while reload still recovers
        // the previous transaction.
        app.borrow_mut().array.designs.insert(id.into(), previous);
        return Err(e);
    }
    Ok(())
}
// Unlike the general solver transport, the original array API uses typed
// transaction replies at 409/422. Preserve those issue details and ownership.
async fn request(c: &Connection, path: &str, body: Option<&Value>) -> Result<Value> {
    current(c)?;
    let init = RequestInit::new();
    init.set_method(if body.is_some() { "POST" } else { "GET" });
    init.set_mode(web_sys::RequestMode::Cors);
    init.set_credentials(web_sys::RequestCredentials::Omit);
    init.set_redirect(web_sys::RequestRedirect::Error);
    init.set_cache(web_sys::RequestCache::NoStore);
    if let Some(body) = body {
        let raw = serde_json::to_string(body).map_err(|e| e.to_string())?;
        if raw.len() > 2 * 1024 * 1024 {
            return Err("Array request exceeds runtime body limit".into());
        }
        init.set_body(&JsValue::from_str(&raw));
    }
    let controller = web_sys::AbortController::new().map_err(|_| "Abort controller unavailable")?;
    init.set_signal(Some(&controller.signal()));
    let request = Request::new_with_str_and_init(&format!("{}{path}", c.base), &init)
        .map_err(|_| "Cannot create array request")?;
    for (k, v) in [
        ("Accept", "application/yaml"),
        ("Content-Type", "application/yaml"),
        ("x-antenna-client-version", "2"),
        ("X-MetaClaw-Control-Token", c.token.as_str()),
    ] {
        request
            .headers()
            .set(k, v)
            .map_err(|_| "Array request header refused")?;
    }
    let abort = Closure::<dyn FnMut()>::new(move || controller.abort());
    let timer = window()
        .set_timeout_with_callback_and_timeout_and_arguments_0(
            abort.as_ref().unchecked_ref(),
            20_000,
        )
        .map_err(|_| "Array request deadline unavailable")?;
    let result=async{
        let response=JsFuture::from(window().fetch_with_request(&request)).await.map_err(|_|"Array request failed or timed out. Any saved transaction remains unresolved; no automatic retry.")?.dyn_into::<Response>().map_err(|_|"Invalid array response")?;
        current(c)?;
        let status=response.status();let media=response.headers().get("Content-Type").map_err(|_|"Missing array content type")?.unwrap_or_default();
        if ![200,409,422].contains(&status)||!media.starts_with("application/yaml"){return Err(format!("Array request refused (HTTP {status}); pending request and draft retained"));}
        let raw=JsFuture::from(response.text().map_err(|_|"Cannot read array response")?).await.map_err(|_|"Interrupted array response")?.as_string().ok_or("Non-text array response")?;
        current(c)?;
        let reply=crate::document::decode(&raw,MAX_BUNDLE,1_000_000)?;
        if status!=200 && (reply["schema"]!="metahz.rfdesign-transaction-result/v1" || !["rejected","conflict"].contains(&text(&reply["status"]))) {return Err("Runtime error did not carry a canonical transaction refusal".into());}
        Ok(reply)
    }.await;
    window().clear_timeout_with_handle(timer);
    drop(abort);
    result
}
pub(super) fn start(app: Shared, action: &str) -> Result<()> {
    if action.starts_with("array-remote-beam-") {
        return analytical::start(app, action);
    }
    let action = action.to_string();
    let (c, id, source, origin, previous) = {
        let mut a = app.borrow_mut();
        if a.array_busy || a.array_store.active || !a.array_store.loaded || a.array_store.blocked {
            return Err("Resolve saved array storage or the pending source request first".into());
        }
        let c = connection()?;
        let origin = window()
            .location()
            .origin()
            .map_err(|_| "Browser origin unavailable")?;
        let id = a.array.selected_design.clone();
        let source = a.array.work().source.clone();
        let previous = a.array.work().clone();
        if ["array-remote-apply", "array-remote-word"].contains(&action.as_str()) {
            ready(&a, &c)?;
            let mut bytes = [0u8; 16];
            window()
                .crypto()
                .map_err(|_| "Browser random generator unavailable")?
                .get_random_values_with_u8_array(&mut bytes)
                .map_err(|_| "Browser random generator failed")?;
            let retained = if action == "array-remote-word" {
                None
            } else {
                a.array.work().request_key.clone()
            };
            let key = retained.unwrap_or_else(|| {
                format!(
                    "rust-array-{}",
                    bytes.iter().map(|b| format!("{b:02x}")).collect::<String>()
                )
            });
            if action == "array-remote-word" {
                a.array.work_mut().begin_word(&c.base, &origin, &key)?;
            } else {
                a.array.work_mut().begin(&c.base, &origin, &key)?;
            }
        }
        if [
            "array-remote-retry",
            "array-remote-read",
            "array-remote-read-discard",
        ]
        .contains(&action.as_str())
        {
            let s = a
                .array
                .work()
                .submission
                .as_ref()
                .ok_or("No saved array transaction")?;
            if s.base != c.base || s.origin != origin {
                return Err("Reconnect the original browser and runtime owners".into());
            }
        }
        if action == "array-remote-load" {
            a.array.work().editable()?;
        }
        a.array_busy = true;
        a.error = false;
        a.message = "Reading canonical array ownership. No simulation is requested.".into();
        a.render();
        (c, id, source, origin, previous)
    };
    spawn_local(async move {
        let result=async {
            if ["array-remote-apply","array-remote-word"].contains(&action.as_str()) && let Err(e)=save_owned(&app,&c,&id,&source).await {
                let mut a=app.borrow_mut();guard(&a,&c,&id,&source)?;a.array.designs.insert(id.clone(),previous);return Err(format!("Apply was not sent: {e}"));
            }
            let caps=api(&format!("{ROOT}/capabilities"),None).await.map_err(|e|e.message)?;remote::capability(&caps)?;
            let namespace_id=text(&caps["namespace_id"]).to_string();
            if app.borrow().array.designs[&id].submission.as_ref().is_some_and(|s|s.namespace_id!=namespace_id) {return Err("Runtime source namespace changed. Original pending request retained; no POST sent".into());}
            {let mut a=app.borrow_mut();guard(&a,&c,&id,&source)?;a.array_capability=Some((c.clone(),caps));}
            let path=format!("{ROOT}/designs/{id}");
            if ["array-remote-apply","array-remote-word","array-remote-retry"].contains(&action.as_str()) {
                let body={let a=app.borrow();guard(&a,&c,&id,&source)?;a.array.designs[&id].submission.as_ref().ok_or("No saved transaction")?.request.clone()};
                // A retry also checks the durable browser owner before POST.
                if action=="array-remote-retry" {save_owned(&app,&c,&id,&source).await?;}
                let reply=request(&c,&format!("{path}/transactions"),Some(&body)).await?;
                if ["conflict","rejected"].contains(&text(&reply["status"])) {
                    let (before,message)={let mut a=app.borrow_mut();guard(&a,&c,&id,&source)?;let w=a.array.designs.get_mut(&id).unwrap();let before=w.clone();(before,w.refusal(&reply)?)};
                    retain_change(&app,&c,&id,before).await?;return Err(message);
                }
                if reply["schema"]!="metahz.rfdesign-transaction-result/v1" || !["applied","replayed"].contains(&text(&reply["status"])) || reply["expected_revision_id"]!=body["expected_revision_id"] {return Err("Unbound transaction reply; read the saved request before any retry".into());}
            }
            let bundle=request(&c,&format!("{path}/bundle"),None).await?;
            let raw=serde_json::to_string(&bundle).map_err(|e|e.to_string())?;
            let before={let mut a=app.borrow_mut();guard(&a,&c,&id,&source)?;let w=a.array.designs.get_mut(&id).unwrap();let before=w.clone();match action.as_str(){"array-remote-read-discard"=>w.reconcile_word_discard_draft(&c.base,&origin,&namespace_id,&raw)?,"array-remote-check"=>w.bind(&c.base,&namespace_id,&raw)?,"array-remote-load"=>w.adopt_current(&c.base,&namespace_id,&raw)?,"array-remote-apply"|"array-remote-word"|"array-remote-retry"|"array-remote-read"=>w.reconcile(&c.base,&origin,&namespace_id,&raw)?,_=>return Err("Unknown array source action".into())};before};
            retain_change(&app,&c,&id,before).await?;
            Ok(if action=="array-remote-check" {"Canonical service confirmed this exact bundle. Ordered edits can be applied."}else{"Canonical project, whole geometry and ports saved from the runtime journal. No simulation was requested."}.to_string())
        }.await;
        let mut a = app.borrow_mut();
        a.array_busy = false;
        match result {
            Ok(message) => a.message = message,
            Err(e) => {
                a.error = true;
                a.message = e;
            }
        }
        a.render();
    });
    Ok(())
}
