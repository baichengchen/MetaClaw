//! Explicit live discovery controls. The named preset record is the sole local
//! owner; runtime prompts and numerical work stay behind the authenticated API.
use super::*;
use crate::{antenna_presets::METAMATERIAL, discovery_state::Saved};

pub(super) fn locked(a: &App) -> bool {
    a.discovery_run.as_ref().is_some_and(Saved::active)
}
pub(super) fn can_start(a: &App) -> Result<()> {
    if a.presets.selected != METAMATERIAL || a.busy || a.restore_blocked || locked(a) || a.flexible.native_busy() {
        return Err("Resolve the saved discovery or pending request first".into());
    }
    a.workspace.editable()?;
    let (c, caps) = a
        .discovery_capability
        .as_ref()
        .ok_or("Check discovery service first")?;
    current(c)?;
    if caps["schema"] != "metaclaw.rust-ado-capabilities/1"
        || caps["available"] != true
        || caps["client_request_id_supported"] != true
        || caps["search_modes"] != json!(["ado"])
        || caps["preset_ids"] != json!([METAMATERIAL])
    {
        return Err("Paired runtime has not admitted this discovery service".into());
    }
    let command = crate::discovery::command(&a.workspace, a.property_drafts.get("__preset__"))?;
    if caps["model_name"] != command.model.name {
        return Err("Typed model name differs from configured runtime model".into());
    }
    if a.ready_request.as_ref() != Some(&command.input)
        || a.readiness.as_ref().is_none_or(|r| r["ready"] != true)
    {
        return Err("Check readiness for this exact physical request before discovery".into());
    }
    Ok(())
}
pub(super) fn render(a: &App) {
    use crate::antenna_presets::{METAMATERIAL, METARAYBAN};
    if ![METAMATERIAL, METARAYBAN].contains(&a.presets.selected.as_str()) {
        return;
    }
    let _ = a.root.set_attribute("data-antenna-ui", "suite/1");
    let _ = a.root.set_attribute("data-pane", &a.workspace.pane);
    let _ = a.root.set_attribute("data-draft-contract", &serde_json::to_string(&json!({"scene":a.workspace.scene,"settings":a.workspace.settings,"properties":a.property_drafts})).unwrap_or_default());
    let _ = a.root.set_attribute("data-discovery-mode", "agentic");
    let _ = a.root.set_attribute(
        "data-draft-name",
        a.workspace.scene["name"].as_str().unwrap_or(""),
    );
    let _ = a.root.set_attribute(
        "data-draft-revision",
        &a.workspace.scene["revision"].to_string(),
    );
    let Ok(Some(center)) = a.root.query_selector(".center") else {
        return;
    };
    let hidden = if a.workspace.pane == "results" {
        ""
    } else {
        "hidden"
    };
    if a.presets.selected == METARAYBAN {
        if let Ok(Some(shared)) = a.root.query_selector("[data-simulation-controls]") {
            for (k, v) in [
                ("data-testid", "shared-solver-execution"),
                ("data-controls-layout", "shared-evaluation/1"),
                ("data-launch", "evaluate-only"),
                ("data-next-solver", "harp_v1"),
            ] {
                let _ = shared.set_attribute(k, v);
            }
            let _=shared.insert_adjacent_html("afterbegin",&format!("<fieldset><legend>Exact evaluation setup</legend><p>HARP · {} RF frequencies · duration {} ns</p></fieldset><fieldset><legend>Point monitors</legend><p>{}</p></fieldset>",a.workspace.scene["frequencies_hz"].as_array().map_or(0,Vec::len),view::escape(&a.workspace.settings["duration_ns"].to_string()),if a.workspace.settings.get("field_observer").is_some(){"The explicit requested points and frequencies are included in the exact readiness request."}else{"No field observer requested. Add one explicitly in Model & placement."}));
            if let Ok(Some(e)) = shared.query_selector("[data-action=evaluate]") {
                let _ = e.set_attribute("data-testid", "shared-evaluate-current-design");
            }
            if let Ok(Some(e)) = shared.query_selector(".readiness") {
                let _ = e.set_attribute("class", "readiness as-solver-readiness");
            }
        }
        let _=center.insert_adjacent_html("afterbegin",&format!("<section data-testid=\"harp-discovery-panel\" data-capability=\"pending_adapter\" data-evaluation-route=\"shared-harp-direct\" {hidden}><h3>MetaRayBan</h3><p>Agentic Discovery (ADO) adapter pending. Evaluate this exact design using the shared HARP evaluation owner below.</p></section>"));
        return;
    }
    let button = |action: &str, label: &str, disabled: bool| {
        format!(
            "<button data-action=\"{action}\" {}>{}</button>",
            if disabled { "disabled" } else { "" },
            view::escape(label)
        )
    };
    let mut h = format!(
        "<section class=\"notice\" data-discovery-owner=\"true\" data-testid=\"harp-discovery-panel\" data-view-mode=\"live\" {hidden}><h3>Agentic Discovery (ADO)</h3>"
    );
    h.push_str(&button(
        "discovery-capabilities",
        "Check discovery service",
        a.busy || a.restore_blocked,
    ));
    let history_disabled = a.busy || a.restore_blocked || locked(a);
    h.push_str(&format!("<label>Saved discovery run ID<input type=\"text\" data-discovery-existing-id aria-label=\"Saved discovery run ID\" maxlength=\"32\" value=\"{}\" {}></label>",view::escape(a.discovery_run.as_ref().map_or("",|s|s.id.as_str())),if history_disabled {"disabled"}else{""}));
    h.push_str(&button("discovery-history-open", "Open saved discovery", history_disabled));
    h.push_str("<p>Reads this runtime's history only. The saved scene and settings must match this Metamaterial draft; opening does not start a discovery or solve.</p>");
    if let Some((_, caps)) = &a.discovery_capability {
        h.push_str(&format!(
            "<p>Configured model: {}. Provider available: {}.</p>",
            view::escape(caps["model_name"].as_str().unwrap_or("unavailable")),
            caps["available"] == true
        ));
    }
    if let Some(saved) = &a.discovery_run {
        let status = saved.summary.as_ref();
        h.push_str(&format!(
            "<p>Run <code>{}</code> · {} · {}.</p>",
            view::escape(&saved.id),
            view::escape(
                status
                    .and_then(|v| v["status"].as_str())
                    .unwrap_or("acceptance unknown")
            ),
            if saved.unknown {
                "Exact input reconciliation required; no automatic retry"
            } else {
                "Exact runtime input confirmed"
            }
        ));
        if let Some(v) = status {
            h.push_str(&format!("<p>Designs charged: {}; frequency forwards: {}; model calls: {}. Model selections: {}; deterministic fallbacks: {}.</p>",v["budget"]["design_evaluations"],v["budget"]["native_forwards"],v["budget"]["model_calls"],v["model_selections"],v["fallbacks"]));
            h.push_str(&button(
                "discovery-follow",
                "Follow incumbent",
                a.busy || saved.selected_native().is_err(),
            ));
            h.push_str(&format!("<label>Recorded discovery candidate<select data-discovery-candidate aria-label=\"Recorded discovery candidate\" {}>",if a.busy||saved.unknown{"disabled"}else{""}));
            let chosen = saved
                .selected_native()
                .ok()
                .map(|(_, r)| r["candidate"]["id"].clone());
            for c in v["candidates"]
                .as_array()
                .into_iter()
                .flatten()
                .filter(|c| c["status"] == "evaluated" && !c["score"].is_null())
            {
                h.push_str(&format!(
                    "<option value=\"{}\" {}>{}</option>",
                    view::escape(c["id"].as_str().unwrap()),
                    if chosen.as_ref() == Some(&c["id"]) {
                        "selected"
                    } else {
                        ""
                    },
                    view::escape(c["id"].as_str().unwrap())
                ));
            }
            h.push_str("</select></label>");
            h.push_str(if saved.selected_candidate.is_some(){"<p>Pinned exact candidate. Updates do not replace this selection.</p>"}else{"<p>Following the measured incumbent. Refresh reads its exact saved native result.</p>"});
        }
        for (action, label, disabled) in [
            ("discovery-refresh", "Read saved discovery", a.busy),
            (
                "discovery-stop",
                "Stop owned discovery",
                a.busy || !saved.active(),
            ),
            (
                "discovery-recover",
                "Recover interrupted controller",
                a.busy || status.is_none_or(|v| v["status"] != "interrupted"),
            ),
            (
                "discovery-open",
                "Open selected native result",
                a.busy || saved.selected_native().is_err(),
            ),
            ("discovery-export", "Export saved discovery command", a.busy),
        ] {
            h.push_str(&button(action, label, disabled));
        }
    } else if let Err(reason) = can_start(a) {
        h.push_str(&format!("<p>{}</p>", view::escape(&reason)));
    }
    h.push_str("<p>Sampled RF guides search. E/H is physical point sampling, not regional influence. Physical qualification has not been performed.</p></section>");
    let _ = center.insert_adjacent_html("afterbegin", &h);
    let Ok(Some(panel)) = center.query_selector("[data-discovery-owner]") else {
        return;
    };
    if let Ok(Some(controls)) = a.root.query_selector("[data-simulation-controls]") {
        let _ = panel.append_child(&controls);
    }
    if let Ok(Some(start)) = panel.query_selector("[data-action=discovery-start]") {
        let _ = start.set_attribute("data-testid", "harp-discovery-start");
    }
    let _=center.insert_adjacent_html("afterbegin",&format!("<section data-testid=\"shared-solver-execution\" data-controls-layout=\"shared-records/1\" data-launch=\"records-only\" {hidden}><p>Read-only saved candidate outputs. New work has one discovery owner.</p></section>"));
    let Some(saved) = a.discovery_run.as_ref() else {
        return;
    };
    let Some(job) = a.workspace.current_job() else {
        return;
    };
    let Ok((owner, request)) = saved.selected_native() else {
        return;
    };
    if job["id"] != owner
        || model::validate_job(job, Some(&request), Some(&owner)).is_err()
        || job["status"] != "succeeded"
    {
        return;
    }
    let candidate = request["candidate"]["id"].as_str().unwrap();
    let Some(entry) = job["candidates"]
        .as_array()
        .and_then(|cs| cs.iter().find(|c| c["candidate"]["id"] == candidate))
    else {
        return;
    };
    let native = entry["result"]["evidence"]["native_run_id"]
        .as_str()
        .unwrap();
    for (key, val) in [
        ("data-run-id", saved.id.as_str()),
        ("data-selected-candidate-id", candidate),
        ("data-native-run-id", native),
        (
            "data-run-status",
            saved
                .summary
                .as_ref()
                .and_then(|v| v["status"].as_str())
                .unwrap_or("unknown"),
        ),
    ] {
        let _ = panel.set_attribute(key, val);
    }
    for selector in [
        ".results",
        "[data-action=fields]",
        ".field-results",
        "[data-testid=harp-discovery-fields]",
    ] {
        if let Ok(Some(node)) = center.query_selector(selector) {
            let _ = panel.append_child(&node);
        }
    }
    if let Ok(Some(record)) = panel.query_selector(".results") {
        let _ = record.set_attribute("data-testid", "harp-discovery-record");
        let _ = record.set_attribute("data-evidence-mode", "live");
        let _ = record.set_attribute("data-label", "provisional_search_observation");
    }
    for (selector, testid) in [
        (".recorded-geometry", "harp-discovery-geometry"),
        (".recorded-rf", "harp-discovery-rf"),
    ] {
        if let Ok(Some(node)) = panel.query_selector(selector) {
            let _ = node.set_attribute("data-testid", testid);
        }
    }
    for selector in [
        ".results",
        ".recorded-geometry",
        ".recorded-rf",
        "[data-testid=harp-discovery-fields]",
    ] {
        if let Ok(Some(node)) = panel.query_selector(selector) {
            for (key, val) in [
                ("data-run-id", saved.id.as_str()),
                ("data-candidate-id", candidate),
                ("data-native-run-id", native),
            ] {
                let _ = node.set_attribute(key, val);
            }
        }
    }
}

fn check(a: &App, c: &Connection, owner: &(String, u64), saved: Option<&Saved>) -> Result<()> {
    current(c)?;
    a.presets.check_owner(owner)?;
    if let Some(saved) = saved {
        let current = a
            .discovery_run
            .as_ref()
            .ok_or("Saved discovery owner was replaced")?;
        if current.id != saved.id || current.command != saved.command || current.base != c.base {
            return Err("Discovery response belongs to another command or runtime".into());
        }
    }
    Ok(())
}
/// Read and bind an existing candidate. Selection is committed only after exact
/// input/status/job validation; a failure leaves the prior display and pin intact.
pub(super) fn select(app: Shared, candidate: Option<&str>) -> Result<()> {
    let (c, owner, saved, mut selected) = {
        let a = app.borrow();
        if a.busy || a.restore_blocked || a.presets.selected != METAMATERIAL {
            return Err("Resolve the pending request and select Metamaterial first".into());
        }
        let c = connection()?;
        let saved = a.discovery_run.clone().ok_or("Read a discovery first")?;
        if saved.base != c.base {
            return Err("Reconnect the exact discovery runtime".into());
        }
        let mut selected = saved.clone();
        selected.select(candidate)?;
        (c, a.presets.owner()?, saved, selected)
    };
    {
        let mut a = app.borrow_mut();
        a.busy = true;
        a.error = false;
        a.render();
    }
    spawn_local(async move {
        let result = async {
            let path = format!("{}/discoveries/{}", model::API, saved.id);
            let input = api(&format!("{path}/input"), None).await?;
            let status = api(&path, None).await?;
            selected.accept(&input, &status)?;
            let (id, _) = selected.selected_native()?;
            let job = api(&format!("{}/jobs/{id}", model::API), None).await?;
            Ok::<_, Failure>(job)
        }
        .await;
        let mut a = app.borrow_mut();
        a.busy = false;
        let applied = (|| -> Result<()> {
            check(&a, &c, &owner, Some(&saved))?;
            let mut workspace = a.workspace.clone();
            selected.attach(&mut workspace, result.map_err(|e| e.message)?)?;
            workspace.pane = "results".into();
            let old_workspace = a.workspace.clone();
            let old_saved = a.discovery_run.clone();
            a.workspace = workspace;
            a.discovery_run = Some(selected);
            if let Err(e) = a.persist() {
                a.workspace = old_workspace;
                a.discovery_run = old_saved;
                return Err(e);
            }
            a.field_view = None;
            a.message = "Exact recorded candidate opened. No new evaluation requested.".into();
            Ok(())
        })();
        if let Err(e) = applied {
            a.error = true;
            a.message = e;
        }
        a.render();
    });
    Ok(())
}
fn open_existing(app: Shared) -> Result<()> {
    let (c, owner, previous, workspace, run) = {
        let a = app.borrow();
        if a.busy || a.restore_blocked || locked(&a) || a.presets.selected != METAMATERIAL {
            return Err("Resolve the saved discovery or pending request and select Metamaterial first".into());
        }
        a.workspace.editable()?;
        let run = a.root.query_selector("[data-discovery-existing-id]")
            .map_err(|_| "Saved discovery input unavailable")?
            .ok_or("Saved discovery input unavailable")?
            .dyn_into::<HtmlInputElement>()
            .map_err(|_| "Saved discovery input unavailable")?.value().trim().to_string();
        crate::discovery_state::validate_run_id(&run)?;
        (connection()?, a.presets.owner()?, a.discovery_run.clone(), a.workspace.clone(), run)
    };
    {
        let mut a = app.borrow_mut();
        a.busy = true;
        a.error = false;
        a.message = "Reading the selected discovery; no work is submitted.".into();
        a.render();
    }
    spawn_local(async move {
        let result = async {
            let root = format!("{}/discoveries", model::API);
            let history = api(&root, None).await?;
            let input = api(&format!("{root}/{run}/input"), None).await?;
            let status = api(&format!("{root}/{run}"), None).await?;
            Saved::from_history(&run, c.base.clone(), owner.1, &workspace, &history, &input, &status)
                .map_err(Failure::from)
        }.await;
        let mut a = app.borrow_mut();
        a.busy = false;
        let applied = (|| -> Result<()> {
            check(&a, &c, &owner, previous.as_ref())?;
            if previous.is_none() && a.discovery_run.is_some() {
                return Err("Saved discovery owner changed during history read".into());
            }
            let next = result.map_err(|e| e.message)?;
            if !model::same_data(&a.workspace.request()?, &next.command.input) {
                return Err("Physical draft changed during discovery read; current owner retained".into());
            }
            let old_workspace = a.workspace.clone();
            let old_saved = a.discovery_run.clone();
            a.workspace.job = None;
            a.workspace.submitted = None;
            a.workspace.unknown_submission = false;
            a.workspace.pane = "results".into();
            a.discovery_run = Some(next);
            if let Err(error) = a.persist() {
                a.workspace = old_workspace;
                a.discovery_run = old_saved;
                return Err(error);
            }
            a.field_view = None;
            a.message = "Saved discovery opened. Choose a recorded candidate or Open selected native result; no evaluation was requested.".into();
            Ok(())
        })();
        if let Err(error) = applied { a.error = true; a.message = error; }
        a.render();
    });
    Ok(())
}
pub(super) fn start(app: Shared, action: &str) -> Result<()> {
    if action == "discovery-history-open" { return open_existing(app); }
    let action = action.to_string();
    let (c, owner, saved) = {
        let mut a = app.borrow_mut();
        if a.busy || a.restore_blocked || a.presets.selected != METAMATERIAL {
            return Err("Resolve the pending request and select Metamaterial first".into());
        }
        if action == "discovery-export" {
            let saved = a.discovery_run.as_ref().ok_or("No saved discovery")?;
            let text = metaclaw_contracts::yaml_output::encode(
                &serde_json::to_value(&saved.command).map_err(|e| e.to_string())?,
                model::MAX_DOCUMENT,
            )
            .map_err(|e| e.to_string())?;
            a.document = text.clone();
            a.prepare_download(&text, "owned-discovery-command.yaml")?;
            a.persist()?;
            a.render();
            return Ok(());
        }
        let c = connection()?;
        let owner = a.presets.owner()?;
        if action == "discovery-start" {
            can_start(&a)?;
            let command =
                crate::discovery::command(&a.workspace, a.property_drafts.get("__preset__"))?;
            let mut bytes = [0u8; 16];
            window()
                .crypto()
                .map_err(|_| "Browser random identity unavailable")?
                .get_random_values_with_u8_array(&mut bytes)
                .map_err(|_| "Browser random identity unavailable")?;
            let id = bytes.iter().map(|b| format!("{b:02x}")).collect();
            let old = a.discovery_run.clone();
            a.discovery_run = Some(Saved::new(id, c.base.clone(), owner.1, command)?);
            if let Err(error) = a.persist() {
                a.discovery_run = old;
                return Err(format!("Discovery was not submitted: {error}"));
            }
        }
        let saved = if action == "discovery-capabilities" {
            None
        } else {
            let saved = a
                .discovery_run
                .clone()
                .ok_or("No saved discovery request")?;
            if saved.base != c.base {
                return Err("Reconnect the exact runtime that owns this saved discovery".into());
            }
            Some(saved)
        };
        a.busy = true;
        a.error = false;
        a.message = "Reading the paired discovery owner; no automatic retry runs.".into();
        a.render();
        (c, owner, saved)
    };
    spawn_local(async move {
        let result = async {
            let root = format!("{}/discoveries", model::API);
            if action == "discovery-capabilities" {
                return api(&format!("{}/discovery/capabilities", model::API), None)
                    .await
                    .map(|caps| (Some(caps), None, None));
            }
            let saved = saved.as_ref().ok_or("Saved discovery absent")?;
            let path = format!("{root}/{}", saved.id);
            if action == "discovery-start" {
                preset_storage::flush(&app).await.map_err(Failure::from)?;
                { let a = app.borrow(); check(&a, &c, &owner, Some(saved))?; }
                api(
                    &root,
                    Some(&json!({"client_request_id":saved.id,"command":saved.command})),
                )
                .await?;
            }
            let input = api(&format!("{path}/input"), None).await?;
            saved.exact_input(&input)?;
            if ["discovery-stop", "discovery-recover"].contains(&action.as_str()) {
                api(
                    &format!(
                        "{path}/{}",
                        if action == "discovery-stop" {
                            "stop"
                        } else {
                            "recover"
                        }
                    ),
                    Some(&json!({})),
                )
                .await?;
            }
            let status = api(&path, None).await?;
            let mut next = saved.clone();
            next.accept(&input, &status)?;
            let job = if ["discovery-open", "discovery-refresh"].contains(&action.as_str())
                && next.selected_native().is_ok()
            {
                let (id, _) = next.selected_native()?;
                Some(api(&format!("{}/jobs/{id}", model::API), None).await?)
            } else {
                None
            };
            Ok::<_, Failure>((None, Some(next), job))
        }
        .await;
        let mut a = app.borrow_mut();
        a.busy = false;
        let applied = (|| -> Result<()> {
            check(&a, &c, &owner, saved.as_ref())?;
            let (caps, next, job) = result.map_err(|e| e.message)?;
            if let Some(caps) = caps {
                if caps["schema"] != "metaclaw.rust-ado-capabilities/1" {
                    return Err("Unsupported discovery capability contract".into());
                }
                a.discovery_capability = Some((c.clone(), caps));
                a.message="Discovery capability read. Confirm the exact model name and bounded command; scene readiness is checked separately.".into();
            }
            if let Some(next) = next {
                if let Some(job) = job {
                    let mut workspace = a.workspace.clone();
                    next.attach(&mut workspace, job)?;
                    a.workspace = workspace;
                    a.workspace.pane = "results".into();
                    a.field_view = None;
                }
                a.discovery_run = Some(next);
                a.persist()?;
                a.message="Saved discovery read with its exact command and native owner. No additional evaluation was requested by this read.".into();
                if action == "discovery-start" {
                    a.message="Discovery command accepted under the saved request ID. Refresh explicitly to read progress.".into();
                }
                if action == "discovery-stop" {
                    a.message="Stop requested. Read the owner again to verify terminal state and cleanup; cancellation alone is not completion.".into();
                }
                if action == "discovery-recover" {
                    a.message="Explicit controller recovery requested for the original command. Native uncertainty remains subject to runtime reconciliation.".into();
                }
            }
            Ok(())
        })();
        if let Err(e) = applied {
            a.error = true;
            a.message = e;
        }
        a.render();
    });
    Ok(())
}
