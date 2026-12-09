//! Filter Studio browser effects. Bounded local evaluation is deferred one task so its
//! status paints first; searches belong to the paired runtime, and their exact request
//! is saved durably before the sole POST. Following a search reads its job about once
//! a second and refreshes only the run regions; nothing polls on page load.
use super::*;
use crate::filter_studio::{self as fs, ExportPlan, Session, contract};

/// Runtime actions; each holds `filter_busy` and commits through IndexedDB CAS.
const REMOTE: [&str; 9] = [
    "filter-check",
    "filter-start",
    "filter-recover",
    "filter-retry",
    "filter-refresh",
    "filter-stop",
    "filter-runs",
    "filter-open-run",
    "filter-export-runtime",
];

fn identity(c: &Connection) -> String {
    // Compared in memory only; never persisted or rendered.
    fs::fingerprint(&format!("{}\u{0}{}", c.base, c.token))
}
fn connected(a: &App) -> bool {
    connection().is_ok_and(|c| {
        a.filter.identity.as_deref() == Some(identity(&c).as_str()) && a.filter.owner.as_ref().is_some_and(|o| o.base == c.base)
    })
}
fn blocked(a: &App) -> bool {
    a.filter_busy || a.filter_store.active || a.filter_store.blocked || !a.filter_store.loaded
}
pub(super) fn render(a: &App) -> String {
    let _ = a.root.set_attribute("data-filter-busy", if a.filter_busy { "true" } else { "false" });
    fs::view::render(
        &a.filter,
        &a.filter_document,
        a.filter_store.error.as_deref().unwrap_or(&a.message),
        a.error || a.filter_store.error.is_some(),
        blocked(a),
        connected(a),
        a.filter_store.blocked && a.filter_store.loaded && !a.filter_busy && !a.filter_store.active,
    )
}
fn refresh_regions(a: &App) {
    let (off, on) = (blocked(a), connected(a));
    for (id, html) in fs::view::regions(&a.filter, off, on) {
        if let Some(e) = doc().get_element_by_id(id) {
            e.set_outer_html(&html);
        }
    }
    if let Ok(Some(status)) = a.root.query_selector("[role=status]") {
        status.set_text_content(Some(a.filter_store.error.as_deref().unwrap_or(&a.message)));
        let _ = status.set_attribute("class", if a.error || a.filter_store.error.is_some() { "notice error" } else { "notice" });
    }
}

pub(super) fn load(app: Shared) {
    spawn_local(async move {
        let saved = crate::browser_storage::read_for(fs::STORAGE).await;
        let mut a = app.borrow_mut();
        match saved {
            Ok(Some(raw)) => {
                a.filter_store.saved = Some(raw.clone());
                match Session::restore(&raw) {
                    Ok(s) => a.filter = s,
                    Err(e) => {
                        a.filter_document = raw;
                        a.filter_store.blocked = true;
                        a.filter_store.error = Some(format!("Saved Filter Studio workspace refused: {e}. Original bytes retained."));
                    }
                }
            }
            Ok(None) => {}
            Err(e) => {
                a.filter_store.blocked = true;
                a.filter_store.error = Some(format!("Filter Studio storage unavailable: {e}"));
            }
        }
        a.filter_store.loaded = true;
        let _ = a.root.set_attribute("data-filter-loaded", "true");
        if a.page == "filter" {
            a.render();
        }
    });
}

pub(super) fn input(app: Shared, target: &Element, value: String) -> Result<()> {
    let field = target.get_attribute("data-filter-input").ok_or("Filter input identity missing")?;
    {
        let mut a = app.borrow_mut();
        if field == "document" {
            a.filter_document = value;
            return Ok(());
        }
        if !a.filter_store.loaded || a.filter_store.blocked || a.filter_busy {
            return Err("Wait for the saved Filter Studio workspace or its pending request before editing".into());
        }
        match field.as_str() {
            "phasor" => {
                let index = value.parse::<u32>().map_err(|_| "Invalid inspection sample")?;
                a.filter.view.index = Some(index);
                let off = blocked(&a);
                if let Some(region) = doc().get_element_by_id("filter-views") {
                    region.set_outer_html(&fs::view::views(&a.filter, off));
                }
                if let Some(label) = doc().get_element_by_id("filter-inspect-label")
                    && let Some(shown) = a.filter.shown()
                {
                    let f = fs::analysis::floats(&shown.candidate["frequencies_hz"]);
                    let i = a.filter.inspected(shown.candidate);
                    label.set_text_content(Some(&format!("{} GHz", fs::analysis::ghz(f.get(i).copied().unwrap_or(f64::NAN), 4))));
                }
            }
            "run" => {
                if !value.is_empty() && !contract::job_id(&value) {
                    return Err("Choose a listed saved run".into());
                }
                a.filter.run_choice = value;
            }
            "name" => {
                if value.chars().count() > 80 {
                    return Err("Model names have at most 80 characters".into());
                }
                a.filter.name_draft = value;
            }
            _ => {
                if let Some(key) = field.strip_prefix("spec:") {
                    let checkbox = target.dyn_ref::<HtmlInputElement>().filter(|i| i.type_() == "checkbox");
                    let text = match checkbox {
                        Some(i) => i.checked().to_string(),
                        None => value,
                    };
                    a.filter.set_pending(key, text)?;
                } else if let Some(name) = field.strip_prefix("design:") {
                    a.filter.set_design_pending(name, value)?;
                } else if let Some(key) = field.strip_prefix("report:") {
                    a.filter.set_report_input(key, value)?;
                } else {
                    return Err("Unknown Filter Studio input".into());
                }
            }
        }
        refresh_input_controls(&a)?;
    }
    save(app);
    Ok(())
}

/// Editing keeps the focused input in place, but immediately updates commands
/// whose admission depends on that input. Replacing the whole form on each
/// keystroke would lose focus/caret and can swallow the following button click.
fn refresh_input_controls(a: &App) -> Result<()> {
    let blocked = blocked(a);
    let edit_off = blocked || a.filter.editable().is_err();
    let pending = !a.filter.pending.is_empty();
    let local_off = blocked || a.filter.local_allowed().is_err() || pending;
    let states = [
        ("validate", edit_off || !pending),
        ("apply", edit_off || !pending),
        ("discard", blocked || !pending),
        ("evaluate-seed", local_off),
        ("evaluate-design", local_off || edit_off || a.filter.work.draft.design.is_none()),
        ("discard-design", blocked || a.filter.design_pending.is_empty()),
        ("clear-design", edit_off || pending || !a.filter.design_pending.is_empty()),
        ("save-model", edit_off || a.filter.name_draft.trim().is_empty()),
        ("open-run", blocked || !connected(a) || a.filter.run_choice.is_empty() || a.filter.locked()),
    ];
    for (action, disabled) in states {
        let matches = a.root.query_selector_all(&format!("[data-action=\"filter-{action}\"]"))
            .map_err(|_| "Filter control lookup failed")?;
        for index in 0..matches.length() {
            if let Some(element) = matches.item(index).and_then(|n| n.dyn_into::<Element>().ok()) {
                if disabled { element.set_attribute("disabled", "").map_err(|_| "Filter control update failed")?; }
                else { element.remove_attribute("disabled").map_err(|_| "Filter control update failed")?; }
            }
        }
    }
    Ok(())
}

/// One drain owns writes; newer edits replace the next queued snapshot. The write
/// compares the exact previously saved bytes, so another tab is never overwritten.
fn save(app: Shared) {
    {
        let mut a = app.borrow_mut();
        if !a.filter_store.loaded || a.filter_store.blocked {
            return;
        }
        a.filter_store.requested = true;
        if a.filter_store.active {
            return;
        }
        a.filter_store.active = true;
        let _ = a.root.set_attribute("data-filter-saving", "true");
    }
    spawn_local(async move {
        loop {
            let snapshot = {
                let mut a = app.borrow_mut();
                a.filter_store.requested = false;
                a.filter.persist().map(|raw| (a.filter_store.saved.clone(), raw))
            };
            let result = match snapshot {
                Ok((expected, raw)) if expected.as_deref() == Some(raw.as_str()) => Ok(raw),
                Ok((expected, raw)) => crate::browser_storage::write_for(fs::STORAGE, expected, raw.clone()).await.map(|()| raw),
                Err(e) => Err(e),
            };
            let mut a = app.borrow_mut();
            match result {
                Ok(raw) => {
                    a.filter_store.saved = Some(raw);
                    a.filter_store.error = None;
                }
                Err(e) => {
                    a.filter_store.error = Some(format!("Filter Studio changes were not saved: {e}. Export this tab's workspace to retain them."));
                    a.filter_store.requested = false;
                }
            }
            if a.filter_store.requested {
                continue;
            }
            a.filter_store.active = false;
            let _ = a.root.set_attribute("data-filter-saving", "false");
            if let Err(error) = refresh_input_controls(&a) {
                a.error = true;
                a.message = error;
                a.render();
            }
            break;
        }
    });
}
/// Persist-then-install for runtime operations (a request is durable before its POST).
async fn commit(app: &Shared, next: Session) -> std::result::Result<(), Failure> {
    let (expected, raw) = {
        let a = app.borrow();
        (a.filter_store.saved.clone(), next.persist()?)
    };
    if expected.as_deref() != Some(raw.as_str())
        && let Err(e) = crate::browser_storage::write_for(fs::STORAGE, expected, raw.clone()).await
    {
        app.borrow_mut().filter_store.error = Some(format!("Filter Studio operation was not saved: {e}. The prior durable workspace remains."));
        return Err(e.into());
    }
    let mut a = app.borrow_mut();
    a.filter = next;
    a.filter_store.saved = Some(raw);
    a.filter_store.error = None;
    Ok(())
}

/// Bounded engine work on this page, deferred one task so its status paints first.
const BOUNDED: [&str; 8] = [
    "filter-evaluate-seed",
    "filter-evaluate-design",
    "filter-verify",
    "filter-report-ablation",
    "filter-report-conditions",
    "filter-report-monte-carlo",
    "filter-readback-yaml",
    "filter-readback-dxf",
];
pub(super) fn handle(app: Shared, action: &str, target: &Element) -> Result<()> {
    let remote = REMOTE.contains(&action) || BOUNDED.contains(&action) || action == "filter-export";
    {
        let a = app.borrow();
        if !a.filter_store.loaded {
            return Err("Opening saved Filter Studio work; wait for browser storage".into());
        }
        if a.filter_busy || (remote && a.filter_store.active) {
            return Err("Wait for the pending Filter Studio request or save".into());
        }
        if a.filter_store.blocked && !["filter-copy-retained", "filter-import"].contains(&action) {
            return Err("The saved Filter Studio workspace was refused. Export its retained bytes or open a valid workspace document".into());
        }
    }
    let id = target.get_attribute("data-id").unwrap_or_default();
    match action {
        name if BOUNDED.contains(&name) => evaluate(app, name),
        "filter-export" => {
            let plan = app.borrow().filter.export_plan(&id)?;
            match plan {
                ExportPlan::Local(export) => {
                    let mut a = app.borrow_mut();
                    a.prepare_download(&export.text, &export.name)?;
                    a.error = false;
                    a.message = format!("{} ({}) prepared from this page's exact evaluation; download below.", export.name, export.media);
                    a.render();
                    Ok(())
                }
                ExportPlan::Runtime { .. } => start(app, "filter-export-runtime", id),
            }
        }
        "filter-follow" => {
            let follow = {
                let mut a = app.borrow_mut();
                a.filter.follow = !a.filter.follow && a.filter.running();
                a.filter.failures = 0;
                a.error = false;
                a.message = if a.filter.follow {
                    "Following the owned search: its job is read about once a second until it ends.".into()
                } else {
                    "Stopped following; refresh the run explicitly.".into()
                };
                a.render();
                a.filter.follow
            };
            if follow {
                schedule(app, 300);
            }
            Ok(())
        }
        name if REMOTE.contains(&name) => start(app, name, id),
        _ => local(app, action, &id),
    }
}

fn local(app: Shared, action: &str, id: &str) -> Result<()> {
    {
        let mut a = app.borrow_mut();
        let index = || id.parse::<usize>().map_err(|_| "Invalid Filter Studio item".to_string());
        let message: String = match action {
            "filter-validate" => a.filter.validate_pending()?,
            "filter-apply" => a.filter.apply_pending()?,
            "filter-discard" => a.filter.discard_pending(),
            "filter-preset" => a.filter.open_preset(id)?,
            "filter-save-model" => a.filter.save_model()?,
            "filter-open-model" => a.filter.open_model(index()?)?,
            "filter-delete-model" => a.filter.delete_model(index()?)?,
            "filter-previous" => a.filter.swap_previous()?,
            "filter-add-pass" | "filter-add-stop" | "filter-remove-pass" | "filter-remove-stop" | "filter-add-cross"
            | "filter-remove-cross" | "filter-corners-single" | "filter-corners-combined" | "filter-corners-default"
            | "filter-add-corner" | "filter-remove-corner" | "filter-remove-seed" => {
                a.filter.structure(action.trim_start_matches("filter-"), id.parse::<usize>().ok())?
            }
            "filter-adopt" => a.filter.adopt(id)?,
            "filter-adopt-readback" => a.filter.adopt_readback()?,
            "filter-clear-design" => a.filter.clear_design()?,
            "filter-discard-design" => a.filter.discard_design(),
            "filter-select" => {
                a.filter.select(id)?;
                "Candidate selected; every view shows its own exact design.".into()
            }
            "filter-follow-best" => {
                a.filter.view.follow_best = !a.filter.view.follow_best;
                let text = if a.filter.view.follow_best { "Following the best candidate so far." } else { "Selection held on the chosen candidate." };
                text.into()
            }
            "filter-quantity" => {
                if !matches!(id, "s" | "delay") {
                    return Err("Unknown response quantity".into());
                }
                a.filter.view.quantity = id.into();
                "Response quantity changed; the same candidate's recorded samples are shown.".into()
            }
            "filter-step" => {
                if !fs::analysis::STEPS.iter().any(|(step, _)| *step == id) {
                    return Err("Unknown flow stage".into());
                }
                a.filter.view.step = if a.filter.view.step.as_deref() == Some(id) { None } else { Some(id.into()) };
                "Flow stage selected.".into()
            }
            "filter-restore-run-spec" => a.filter.restore_run_spec()?,
            "filter-restore-local-spec" => a.filter.restore_local_spec()?,
            "filter-release-request" => {
                let body = a.filter.release_request()?;
                a.filter_document = view::pretty(&body);
                "Saved request released without reconciliation; its exact body is in the document panel. If the runtime accepted it, the run appears under Saved runs.".into()
            }
            "filter-release-run" => a.filter.release_run()?,
            "filter-export-work" => {
                let raw = a.filter.work.portable()?;
                a.prepare_download(&raw, "filter-studio-workspace.yaml")?;
                a.filter_document = raw;
                "Portable workspace (draft, previous draft and named models) prepared; no results or runtime ownership are included.".into()
            }
            "filter-export-csv" => {
                let (csv, name) = a.filter.response_csv()?;
                a.prepare_download(&csv, &name)?;
                format!("{name} prepared with every recorded sample of the shown candidate.")
            }
            "filter-import" => {
                let document = a.filter_document.clone();
                let message = a.filter.import(&document)?;
                a.filter_store.blocked = false;
                a.filter_store.error = None;
                message
            }
            "filter-copy-retained" => {
                let raw = a.filter_store.saved.clone().ok_or("No retained Filter Studio storage bytes")?;
                a.prepare_download(&raw, "filter-studio-retained.json")?;
                "Original stored bytes prepared without modifying them.".into()
            }
            "filter-save" => "Saving the Filter Studio workspace to IndexedDB, including pending fields and named models.".into(),
            _ => return Err("Unknown Filter Studio action".into()),
        };
        a.error = false;
        a.message = message;
        a.render();
    }
    save(app);
    Ok(())
}

fn evaluate(app: Shared, action: &str) -> Result<()> {
    {
        let mut a = app.borrow_mut();
        a.filter.local_allowed()?;
        a.filter_busy = true;
        a.error = false;
        a.message = "Evaluating the exact design (bounded quasi-static network solve)…".into();
        a.render();
    }
    let action = action.to_string();
    let task = app.clone();
    let callback = Closure::once_into_js(move || {
        {
            let mut a = task.borrow_mut();
            let result = match action.as_str() {
                "filter-evaluate-seed" => a.filter.evaluate_seed(),
                "filter-evaluate-design" => a.filter.evaluate_design(),
                "filter-verify" => a.filter.verify(),
                "filter-readback-yaml" | "filter-readback-dxf" => {
                    let pasted = a.filter_document.clone();
                    a.filter.readback(action.trim_start_matches("filter-readback-"), &pasted)
                }
                report => a.filter.run_report(match report {
                    "filter-report-ablation" => "ablation",
                    "filter-report-conditions" => "conditions",
                    _ => "monte_carlo",
                }),
            };
            a.filter_busy = false;
            match result {
                Ok(m) => {
                    a.error = false;
                    a.message = m;
                }
                Err(e) => {
                    a.error = true;
                    a.message = e;
                }
            }
            a.render();
        }
        save(task);
    });
    if window().set_timeout_with_callback_and_timeout_and_arguments_0(callback.unchecked_ref(), 30).is_err() {
        app.borrow_mut().filter_busy = false;
        return Err("Cannot schedule the bounded evaluation".into());
    }
    Ok(())
}

fn start(app: Shared, action: &str, id: String) -> Result<()> {
    {
        let mut a = app.borrow_mut();
        a.filter_busy = true;
        a.error = false;
        a.message = "Waiting for the paired runtime's Filter Studio owner…".into();
        a.render();
    }
    let action = action.to_string();
    spawn_local(async move {
        let result = execute(&app, &action, &id).await;
        let follow = {
            let mut a = app.borrow_mut();
            a.filter_busy = false;
            match result {
                Ok(m) => {
                    a.error = false;
                    a.message = m;
                }
                Err(e) => {
                    a.error = true;
                    a.message = e.message;
                }
            }
            a.render();
            a.filter.follow && a.filter.running()
        };
        if follow {
            schedule(app, 1000);
        }
    });
    Ok(())
}
fn schedule(app: Shared, delay: i32) {
    let callback = Closure::once_into_js(move || {
        let (follow, busy) = {
            let a = app.borrow();
            (a.filter.follow && a.filter.running(), a.filter_busy || a.filter_store.active)
        };
        if !follow {
            return;
        }
        if busy {
            schedule(app, 500);
        } else {
            poll(app);
        }
    });
    let _ = window().set_timeout_with_callback_and_timeout_and_arguments_0(callback.unchecked_ref(), delay);
}
/// Background read of the followed job; only the run regions are re-rendered.
fn poll(app: Shared) {
    app.borrow_mut().filter_busy = true;
    spawn_local(async move {
        let result = execute(&app, "filter-poll", "").await;
        let (again, delay) = {
            let mut a = app.borrow_mut();
            a.filter_busy = false;
            if let Err(e) = result {
                a.filter.failures += 1;
                let paused = a.filter.failures >= 5;
                if paused {
                    a.filter.follow = false;
                }
                a.error = true;
                a.message = format!(
                    "Progress update failed: {}{}",
                    e.message,
                    if paused { " Following paused; reconnect, then choose Follow progress." } else { "" }
                );
            }
            let running = a.filter.running();
            if a.page == "filter" {
                if running && a.filter.follow {
                    refresh_regions(&a);
                } else {
                    a.render();
                }
            }
            (a.filter.follow && running, if a.filter.failures == 0 { 1000 } else { 2000 })
        };
        if again {
            schedule(app, delay);
        }
    });
}

fn secure_id() -> Result<String> {
    let mut bytes = [0u8; 16];
    window()
        .crypto()
        .map_err(|_| "Secure request identity unavailable")?
        .get_random_values_with_u8_array(&mut bytes)
        .map_err(|_| "Request identity failed")?;
    Ok(bytes.iter().map(|b| format!("{b:02x}")).collect())
}
fn refusal(status: u16, body: &Value) -> Failure {
    let detail: String = body["error"].as_str().unwrap_or("").chars().take(400).collect();
    Failure {
        message: format!(
            "Filter Studio runtime refused the request (HTTP {status}){}{detail}. The workspace is unchanged.",
            if detail.is_empty() { "" } else { ": " }
        ),
        definitive: (400..500).contains(&status),
    }
}

enum Reply {
    Data(Value),
    Refused { status: u16, body: Value },
    File { text: String, name: String },
}
/// Paired, bounded transport for `/api/filter/studio`; refusals keep their YAML body
/// (a 409 names the caller's running job). No retry and no fallback.
async fn call(c: &Connection, tail: &str, body: Option<&Value>, export: Option<(&str, &str)>) -> std::result::Result<Reply, Failure> {
    current(c)?;
    let init = RequestInit::new();
    init.set_method(if body.is_some() { "POST" } else { "GET" });
    init.set_mode(web_sys::RequestMode::Cors);
    init.set_credentials(web_sys::RequestCredentials::Omit);
    init.set_redirect(web_sys::RequestRedirect::Error);
    init.set_cache(web_sys::RequestCache::NoStore);
    if let Some(body) = body {
        let raw = serde_json::to_string(body).map_err(|_| "Cannot serialize the Filter Studio request")?;
        if raw.len() > contract::MAX_REQUEST {
            return Err("Filter Studio request exceeds the runtime's 512 KiB body limit".into());
        }
        init.set_body(&JsValue::from_str(&raw));
    }
    let controller = web_sys::AbortController::new().map_err(|_| "Abort controller unavailable")?;
    init.set_signal(Some(&controller.signal()));
    let request = Request::new_with_str_and_init(&format!("{}{}{tail}", c.base, contract::API), &init)
        .map_err(|_| "Cannot create the Filter Studio request")?;
    let headers = request.headers();
    headers.set("Accept", if export.is_some() { "*/*" } else { "application/yaml" }).map_err(|_| "Request header refused")?;
    headers.set("X-MetaClaw-Control-Token", &c.token).map_err(|_| "Request header refused")?;
    if body.is_some() {
        headers.set("Content-Type", "application/yaml").map_err(|_| "Request header refused")?;
    }
    let abort = Closure::<dyn FnMut()>::new(move || controller.abort());
    let timer = window()
        .set_timeout_with_callback_and_timeout_and_arguments_0(abort.as_ref().unchecked_ref(), if export.is_some() { 60_000 } else { 20_000 })
        .map_err(|_| "Cannot set the request deadline")?;
    let result = async {
        let response = JsFuture::from(window().fetch_with_request(&request))
            .await
            .map_err(|_| Failure::uncertain("Filter Studio request interrupted or timed out. A submitted search may have been accepted; find its saved request before retrying."))?
            .dyn_into::<Response>()
            .map_err(|_| Failure::uncertain("Invalid Filter Studio response"))?;
        current(c).map_err(Failure::uncertain)?;
        let status = response.status();
        let media = response.headers().get("Content-Type").ok().flatten().unwrap_or_default();
        let disposition = response.headers().get("Content-Disposition").ok().flatten();
        let text = JsFuture::from(response.text().map_err(|_| Failure::uncertain("Filter Studio response absent"))?)
            .await
            .map_err(|_| Failure::uncertain("Filter Studio response interrupted"))?
            .as_string()
            .ok_or_else(|| Failure::uncertain("Non-text Filter Studio response"))?;
        current(c).map_err(Failure::uncertain)?;
        if text.len() > contract::MAX_RESPONSE {
            return Err(Failure::uncertain("Filter Studio response exceeds 16 MiB"));
        }
        if !response.ok() {
            let body = if media.starts_with("application/yaml") {
                crate::document::decode(&text, 64 << 10, 10_000).unwrap_or(Value::Null)
            } else {
                Value::Null
            };
            return Ok(Reply::Refused { status, body });
        }
        if let Some((candidate, format)) = export {
            return Ok(Reply::File { name: contract::export_name(disposition.as_deref(), candidate, format), text });
        }
        if !media.starts_with("application/yaml") {
            return Err(Failure::uncertain("The runtime did not return the Filter Studio YAML contract"));
        }
        crate::document::decode(&text, contract::MAX_RESPONSE, 4_000_000).map(Reply::Data).map_err(Failure::uncertain)
    }
    .await;
    window().clear_timeout_with_handle(timer);
    drop(abort);
    result
}
fn unexpected() -> Failure {
    Failure::uncertain("Unexpected Filter Studio runtime reply")
}
async fn runs(c: &Connection, next: &mut Session) -> std::result::Result<(), Failure> {
    match call(c, "/jobs", None, None).await? {
        Reply::Data(list) => Ok(next.admit_runs(&list)?),
        Reply::Refused { status, body } => Err(refusal(status, &body)),
        Reply::File { .. } => Err(unexpected()),
    }
}
/// Reads the open run; `Ok(Some(message))` when the runtime no longer holds it.
async fn read_run(c: &Connection, next: &mut Session) -> std::result::Result<Option<String>, Failure> {
    let id = next.run.as_ref().map(|r| r.job_id.clone()).ok_or("No run is open")?;
    match call(c, &format!("/jobs/{id}"), None, None).await? {
        Reply::Data(job) => {
            next.admit_job(job)?;
            Ok(None)
        }
        Reply::Refused { status: 404, .. } => Ok(Some(next.mark_gone())),
        Reply::Refused { status, body } => Err(refusal(status, &body)),
        Reply::File { .. } => Err(unexpected()),
    }
}
/// The sole submission of the saved request (or its explicit exact retry).
async fn submit(app: &Shared, c: &Connection, mut next: Session, body: Value) -> std::result::Result<String, Failure> {
    match call(c, "/jobs", Some(&body), None).await? {
        Reply::Data(ack) => {
            next.accept_start(&ack)?;
            next.follow = true;
            let note = match read_run(c, &mut next).await {
                Ok(Some(gone)) => format!(" {gone}"),
                Ok(None) => String::new(),
                Err(e) => format!(" The first status read failed: {}", e.message),
            };
            let id = next.run.as_ref().map_or(String::new(), |r| r.job_id.clone());
            commit(app, next).await?;
            Ok(format!("Exact search request submitted once and accepted as run {id}; following its progress.{note}"))
        }
        Reply::Refused { status: 409, body: reply } => {
            next.refuse_start();
            let owned = contract::conflict(&reply);
            if let Some(id) = &owned {
                next.run_choice = id.clone();
            }
            commit(app, next).await?;
            Err(Failure::from(match owned {
                Some(id) => format!("A search you started earlier is still running on this runtime (run {id}); this request was not accepted. Open it from Saved runs to follow or stop it."),
                None => "Another session's Filter Studio search is running on this runtime; this request was not accepted. Wait for it to finish.".to_string(),
            }))
        }
        Reply::Refused { status, body: reply } if (400..500).contains(&status) => {
            next.refuse_start();
            commit(app, next).await?;
            Err(refusal(status, &reply))
        }
        Reply::Refused { status, .. } => Err(Failure::uncertain(format!(
            "The runtime answered HTTP {status}; acceptance is unknown. The exact request stays saved: find it or explicitly retry it."
        ))),
        Reply::File { .. } => Err(Failure::uncertain("Unexpected file reply; acceptance is unknown")),
    }
}

async fn execute(app: &Shared, action: &str, id: &str) -> std::result::Result<String, Failure> {
    if action == "filter-check" {
        let local = connection().map_or(true, |c| window().location().origin().is_ok_and(|o| o == c.base));
        if local {
            runtime_http::pair_local().await?;
        }
    }
    let c = connection()?;
    let mut next = app.borrow().filter.clone();
    if ["filter-check", "filter-start"].contains(&action) {
        runtime_http::identity(&c).await?;
        let caps = match call(&c, "/capabilities", None, None).await? {
            Reply::Data(v) => v,
            Reply::Refused { status: 404, .. } => {
                return Err("This runtime does not serve the Filter Studio desktop contract (GET /api/filter/studio/capabilities); no search can be requested from here. This page's engine still evaluates designs.".into());
            }
            Reply::Refused { status, body } => return Err(refusal(status, &body)),
            Reply::File { .. } => return Err(unexpected()),
        };
        let ready = next.bind(&c.base, &caps)?;
        next.identity = Some(identity(&c));
        if action == "filter-check" {
            if caps["available"] == true && caps["history"] == true {
                runs(&c, &mut next).await?;
            }
            commit(app, next).await?;
            current(&c)?;
            return Ok(if caps["available"] != true {
                format!(
                    "The runtime reports Filter Studio unavailable: {}. No search can be submitted; this page's engine still evaluates designs.",
                    fs::text(&caps["reason"])
                )
            } else if ready {
                "Runtime Filter Studio owner checked: searches run as its jobs with durable request identities. Nothing was started.".into()
            } else {
                format!("Runtime Filter Studio owner checked, but its search is unavailable: {}.", fs::text(&caps["search"]["reason"]))
            });
        }
    } else if next.identity.as_deref() != Some(identity(&c).as_str()) {
        return Err("The runtime pairing changed; check this exact runtime again".into());
    }
    match action {
        "filter-start" => {
            let body = next.begin_search(&secure_id()?)?;
            commit(app, next.clone()).await?;
            current(&c)?;
            submit(app, &c, next, body).await
        }
        "filter-retry" => {
            let body = next.request.as_ref().map(|p| p.body.clone()).ok_or("No saved search request")?;
            submit(app, &c, next, body).await
        }
        "filter-recover" => {
            let request = next.request.as_ref().map(|p| fs::text(&p.body["client_request_id"]).to_string()).ok_or("No saved search request")?;
            let not_accepted = "The runtime has no record of this exact request, so it was never accepted. Explicitly retry it or release it.";
            let reply = match call(&c, &format!("/requests/{request}"), None, None).await? {
                Reply::Data(v) => v,
                Reply::Refused { status: 404, .. } => return Err("Request lookup is unavailable; acceptance remains unknown. The saved request was retained.".into()),
                Reply::Refused { status, body } => return Err(refusal(status, &body)),
                Reply::File { .. } => return Err(unexpected()),
            };
            let Some(run) = next.lookup(&reply)? else {
                return Err(not_accepted.into());
            };
            let gone = read_run(&c, &mut next).await?;
            commit(app, next).await?;
            Ok(gone.unwrap_or_else(|| format!("Saved request {request} found as run {run}; no submission was made.")))
        }
        "filter-refresh" | "filter-poll" => {
            let gone = read_run(&c, &mut next).await?;
            commit(app, next).await?;
            match gone {
                Some(message) => Err(message.into()),
                None => Ok("Run read from its runtime owner; every value shown is what it reported.".into()),
            }
        }
        "filter-stop" => {
            let run = next.run.as_ref().filter(|r| r.status == "running").map(|r| r.job_id.clone()).ok_or("No running search to stop")?;
            match call(&c, &format!("/jobs/{run}/stop"), Some(&json!({})), None).await? {
                Reply::Data(reply) => next.admit_stop(&reply)?,
                Reply::Refused { status: 404, .. } => {
                    let message = next.mark_gone();
                    commit(app, next).await?;
                    return Err(message.into());
                }
                Reply::Refused { status, body } => return Err(refusal(status, &body)),
                Reply::File { .. } => return Err(unexpected()),
            }
            let gone = read_run(&c, &mut next).await?;
            commit(app, next).await?;
            match gone {
                Some(message) => Err(message.into()),
                None => Ok("Stop requested. The runtime ends the search at its next checkpoint and keeps the best design found; follow or refresh for the final status.".into()),
            }
        }
        "filter-runs" => {
            runs(&c, &mut next).await?;
            let count = next.runs.len();
            commit(app, next).await?;
            Ok(format!("{count} saved run(s) listed for this runtime connection; nothing was opened."))
        }
        "filter-open-run" => {
            let run = next.run_choice.clone();
            if !contract::job_id(&run) {
                return Err("Choose a saved run first".into());
            }
            let job = match call(&c, &format!("/jobs/{run}"), None, None).await? {
                Reply::Data(v) => v,
                Reply::Refused { status: 404, .. } => {
                    return Err(format!("Saved run {run} is no longer available to this connection. Choose another saved run or start a new search.").into());
                }
                Reply::Refused { status, body } => return Err(refusal(status, &body)),
                Reply::File { .. } => return Err(unexpected()),
            };
            let message = next.open_run(job)?;
            commit(app, next).await?;
            Ok(message)
        }
        "filter-export-runtime" => {
            let ExportPlan::Runtime { job, candidate, format } = next.export_plan(id)? else {
                return Err("This candidate exports locally".into());
            };
            let path = contract::export_path(&job, &candidate, &format)?;
            match call(&c, &path, None, Some((candidate.as_str(), format.as_str()))).await? {
                Reply::File { text, name } => {
                    app.borrow_mut().prepare_download(&text, &name)?;
                    Ok(format!("{name} prepared by run {job}'s runtime owner; download below."))
                }
                Reply::Refused { status, body } => Err(refusal(status, &body)),
                Reply::Data(_) => Err(unexpected()),
            }
        }
        _ => Err("Unknown Filter Studio runtime action".into()),
    }
}
