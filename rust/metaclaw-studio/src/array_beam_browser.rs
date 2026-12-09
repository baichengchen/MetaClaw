// Browser actions for actual paired analytical array jobs and retained output.
use super::*;
use crate::array4x4::beam::{self, Pending, Record};
fn button(action: &str, label: &str, disabled: bool) -> String {
    format!(
        "<button data-action=\"array-remote-beam-{action}\" {}>{}</button>",
        if disabled { "disabled" } else { "" },
        view::escape(label)
    )
}
fn draft(w: &crate::array4x4::Work, key: &str, default: f64) -> String {
    w.beam
        .draft
        .get(key)
        .cloned()
        .unwrap_or_else(|| default.to_string())
}
fn number(w: &crate::array4x4::Work, key: &str, default: f64) -> Result<f64> {
    draft(w, key, default)
        .trim()
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
        .ok_or_else(|| format!("{key}: enter a finite value; draft retained"))
}
pub(super) fn render(a: &App) {
    let w = a.array.work();
    let blocked =
        a.array_busy || a.array_store.active || !a.array_store.loaded || a.array_store.blocked;
    let admitted = connection().is_ok_and(|c| {
        ready(a, &c).is_ok()
            && a.array_capability.as_ref().is_some_and(|(_, v)| {
                v["analytical_array_factor"] == true && v["analytical_request_recovery"] == true
            })
    });
    let mut h = String::from(
        "<section class=\"notice\" data-array-beam=\"true\"><h2>Analytical beam and evaluated words</h2><p>Sixteen identical isotropic elements at this recorded geometry's snapped centres, with ideal +1/−1 weights. Device response, coupling, material loss and absolute fields are excluded.</p>",
    );
    for (key, label, default) in [
        ("theta_deg", "Requested θ (degrees)", 0.0),
        ("phi_deg", "Requested φ (degrees)", 0.0),
        (
            "frequency_ghz",
            "Frequency (GHz)",
            w.project()["system_spec"]["frequency"]["center_hz"]
                .as_f64()
                .unwrap_or(60e9)
                / 1e9,
        ),
    ] {
        h.push_str(&format!("<label for=\"array-beam-{key}\">{label}</label><input id=\"array-beam-{key}\" data-array-property=\"beam:{key}\" value=\"{}\" {}>",view::escape(&draft(w,key,default)),if blocked{"disabled"}else{""}));
    }
    let start_blocked = blocked || !admitted || w.submission.is_some() || w.beam.pending.is_some();
    h.push_str(&button(
        "evaluate",
        "Evaluate requested word",
        start_blocked,
    ));
    h.push_str(&button("find", "Find ideal binary word", start_blocked));
    h.push_str("<p>Evaluation captures the recorded revision and the sixteen requested bits. Search evaluates all 65,536 words and does not change the design or program hardware.</p>");
    if let Some(p) = &w.beam.pending {
        h.push_str(&format!(
            "<p>Saved request <code>{}</code> · revision {} · {}</p>",
            view::escape(text(&p.request["idempotency_key"])),
            view::escape(text(&p.request["revision_id"])),
            view::escape(
                p.job
                    .as_ref()
                    .map(|j| text(&j["state"]))
                    .unwrap_or("acceptance unknown")
            )
        ));
        h.push_str(&button("refresh", "Read saved request", blocked));
        if p.job.is_none() {
            h.push_str(&button("retry", "Retry original request", blocked));
        }
        if p.job
            .as_ref()
            .is_some_and(|j| ["queued", "running", "cancelling"].contains(&text(&j["state"])))
        {
            h.push_str(&button("cancel", "Cancel analytical job", blocked));
        }
        if p.job
            .as_ref()
            .is_some_and(|j| ["failed", "cancelled", "blocked"].contains(&text(&j["state"])))
        {
            h.push_str(&button("finish", "Dismiss completed request", blocked));
            h.push_str(&format!(
                "<p>{}</p>",
                view::escape(text(&p.job.as_ref().unwrap()["error"]))
            ));
        }
    }
    h.push_str(&button(
        "codebook",
        "Export evaluated words",
        blocked || w.beam.records.is_empty(),
    ));
    for (i, r) in w.beam.records.iter().enumerate() {
        h.push_str(&button(
            &format!("select-{i}"),
            &format!(
                "{} · {}",
                text(&r.result["result_id"]),
                text(&r.project["revision"]["design_revision_id"])
            ),
            blocked,
        ));
    }
    if let Some(r) = w.beam.selected() {
        let b = beam::body(&r.result);
        h.push_str(&format!("<article data-array-beam-result=\"{}\"><h3>{} · {}</h3><p>Recorded revision {} · {} Hz · θ {} rad · φ {} rad. {}</p>",view::escape(text(&r.result["result_id"])),view::escape(text(&r.result["result_id"])),view::escape(text(&b["register_word_hex"])),view::escape(text(&r.project["revision"]["design_revision_id"])),b["frequency_hz"],b["requested"]["theta_rad"],b["requested"]["phi_rad"],if r.project["revision"]["design_revision_id"]==w.project()["revision"]["design_revision_id"]{"Matches the displayed source revision."}else{"Historical result; the source editor now shows another revision."}));
        h.push_str(&button("result", "Export exact result", blocked));
        h.push_str(&button(
            "use-word",
            "Use selected word as draft",
            blocked || w.submission.is_some(),
        ));
        h.push_str("<table><thead><tr><th>Metric</th><th>Recorded value</th></tr></thead><tbody>");
        for key in [
            "requested_direction",
            "mirrored_direction",
            "requested_sector_peak",
            "mirrored_sector_peak",
            "global_peak",
        ] {
            let v = &b["metrics"][key]["response"];
            h.push_str(&format!(
                "<tr><td>{}</td><td>{}</td></tr>",
                view::escape(key),
                if v["validity"] == "valid" {
                    format!(
                        "{} {}",
                        v["value"]["value"],
                        view::escape(text(&v["value"]["unit"]))
                    )
                } else {
                    view::escape(text(&v["reason_code"]))
                }
            ));
        }
        h.push_str("</tbody></table><p>Mirrored lobes are an architecture property of real signed weights and are always retained. Plots show linear |AF|²/N².</p>");
        for cut in b["cuts"].as_array().unwrap() {
            let samples = cut["response"].as_array().unwrap();
            let path = samples
                .iter()
                .enumerate()
                .map(|(i, v)| {
                    format!(
                        "{}{},{}",
                        if i == 0 { "M" } else { "L" },
                        30.0 + i as f64 / 180.0 * 500.0,
                        190.0 - v.as_f64().unwrap() * 160.0
                    )
                })
                .collect::<String>();
            h.push_str(&format!("<figure><figcaption>{}</figcaption><svg viewBox=\"0 0 560 220\" role=\"img\" aria-label=\"Recorded signed angle pattern cut\"><path d=\"M30,30V190H530\" fill=\"none\" stroke=\"#718096\"/><path d=\"{path}\" fill=\"none\" stroke=\"#00a6a6\" stroke-width=\"2\"/><text x=\"30\" y=\"210\">−90°</text><text x=\"275\" y=\"210\">0°</text><text x=\"500\" y=\"210\">90°</text></svg>{}</figure>",view::escape(text(&cut["id"])),button(&format!("cut-{}",text(&cut["id"])),"Export this cut CSV",blocked)));
        }
        h.push_str("</article>");
    }
    h.push_str("</section>");
    if let Ok(Some(center)) = a.root.query_selector(".center") {
        let _ = center.insert_adjacent_html("beforeend", &h);
    }
}
pub(super) fn start(app: Shared, action: &str) -> Result<()> {
    let action = action
        .strip_prefix("array-remote-beam-")
        .ok_or("Unknown beam action")?
        .to_owned();
    {
        let mut a = app.borrow_mut();
        if a.array_busy || a.array_store.active || !a.array_store.loaded || a.array_store.blocked {
            return Err("Wait for saved array ownership before this action".into());
        }
        if let Some(index) = action.strip_prefix("select-") {
            let i = index
                .parse::<usize>()
                .map_err(|_| "Invalid result selection")?;
            let w = a.array.work_mut();
            let id =
                text(&w.beam.records.get(i).ok_or("Unknown saved result")?.result["result_id"])
                    .to_owned();
            w.beam.selected = Some(id);
            a.render();
            drop(a);
            array_browser::save(app);
            return Ok(());
        }
        if ["codebook", "result", "use-word", "finish"].contains(&action.as_str())
            || action.starts_with("cut-")
        {
            let w = a.array.work_mut();
            let mut export: Option<(String, String)> = None;
            match action.as_str() {
                "codebook" => {
                    export = Some((
                        serde_json::to_string_pretty(&beam::codebook(w.project(), &w.beam)?)
                            .map_err(|e| e.to_string())?,
                        "array-evaluated-words.json".into(),
                    ))
                }
                "result" => {
                    export = Some((
                        serde_json::to_string_pretty(
                            &w.beam.selected().ok_or("Select a result")?.result,
                        )
                        .map_err(|e| e.to_string())?,
                        "array-beam-result.json".into(),
                    ))
                }
                "use-word" => {
                    w.editable()?;
                    w.bits=serde_json::from_value(beam::body(&w.beam.selected().ok_or("Select a result")?.result)["phase_bits"].clone()).map_err(|_|"Invalid selected word")?;
                }
                "finish" => {
                    if w.beam
                        .pending
                        .as_ref()
                        .and_then(|p| p.job.as_ref())
                        .is_none_or(|j| {
                            !["failed", "cancelled", "blocked"].contains(&text(&j["state"]))
                        })
                    {
                        return Err(
                            "Read an explicit terminal job state before dismissing the request"
                                .into(),
                        );
                    }
                    w.beam.pending = None;
                }
                action => {
                    export = Some((
                        beam::pattern_csv(
                            w.beam.selected().ok_or("Select a result")?,
                            action.strip_prefix("cut-").unwrap(),
                        )?,
                        "array-pattern-cut.csv".into(),
                    ))
                }
            }
            if let Some((raw, name)) = export {
                a.prepare_download(&raw, &name)?;
                a.message = "Download prepared from the exact saved analytical record.".into();
                a.render();
                return Ok(());
            }
            a.message=if action=="use-word"{"Selected word copied to the editable draft. Store word remains an explicit source transaction."}else{"Completed request dismissed. Its runtime history remains retained."}.into();
            a.render();
            drop(a);
            array_browser::save(app);
            return Ok(());
        }
    }
    let (c, id, source, previous) = {
        let mut a = app.borrow_mut();
        let c = connection()?;
        ready(&a, &c)?;
        let caps = &a.array_capability.as_ref().unwrap().1;
        if caps["analytical_array_factor"] != true || caps["analytical_request_recovery"] != true {
            return Err(
                "This runtime has not admitted analytical array jobs and durable recovery".into(),
            );
        }
        let namespace = text(&caps["namespace_id"]).to_owned();
        let previous = a.array.work().clone();
        let w = a.array.work_mut();
        if ["evaluate", "find"].contains(&action.as_str()) {
            if w.submission.is_some() || w.beam.pending.is_some() {
                return Err("Resolve the saved array request first".into());
            }
            let mut random = [0; 16];
            window()
                .crypto()
                .map_err(|_| "Browser randomness unavailable")?
                .get_random_values_with_u8_array(&mut random)
                .map_err(|_| "Browser randomness failed")?;
            let key = format!(
                "beam-{}",
                random
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect::<String>()
            );
            let request = beam::make_request(
                w,
                &key,
                if action == "find" {
                    "find_word"
                } else {
                    "evaluate_word"
                },
                number(w, "theta_deg", 0.0)?,
                number(w, "phi_deg", 0.0)?,
                number(
                    w,
                    "frequency_ghz",
                    w.project()["system_spec"]["frequency"]["center_hz"]
                        .as_f64()
                        .unwrap()
                        / 1e9,
                )?,
            )?;
            w.beam.pending = Some(Pending {
                runtime_base: c.base.clone(),
                namespace_id: namespace.clone(),
                design_id: w.id().into(),
                request,
                job: None,
            });
        }
        let pending = w.beam.pending.as_ref().ok_or("No saved beam request")?;
        if pending.runtime_base != c.base || pending.namespace_id != namespace {
            return Err(
                "Reconnect the exact runtime namespace that owns this analytical request".into(),
            );
        }
        let id = w.id().to_owned();
        let source = w.source.clone();
        a.array_busy = true;
        a.error = false;
        a.message = "Reading the owned analytical array request.".into();
        a.render();
        (c, id, source, previous)
    };
    spawn_local(async move {
        let result:Result<String>=async {
            if ["evaluate","find","retry"].contains(&action.as_str())&&let Err(e)=save_owned(&app,&c,&id,&source).await{app.borrow_mut().array.designs.insert(id.clone(),previous);return Err(format!("Analytical job was not sent: {e}"))}
            let caps=request(&c,&format!("{ROOT}/capabilities"),None).await?;
            let mut pending=app.borrow().array.designs[&id].beam.pending.clone().ok_or("Pending analytical owner disappeared")?;
            if caps["namespace_id"]!=pending.namespace_id{return Err("Runtime namespace changed; saved request retained and no POST sent".into())}
            if ["evaluate","find","retry"].contains(&action.as_str()) {
                let reply=request(&c,&format!("{ROOT}/designs/{id}/beam-evaluations"),Some(&pending.request)).await?;beam::job(&reply,&pending)?;pending.job=Some(reply);
            } else {
                let recovered=request(&c,&format!("{ROOT}/requests/{}",text(&pending.request["idempotency_key"])),None).await?;
                if recovered["input"]["namespace_id"]!=pending.namespace_id||!crate::model::same_data(&recovered["input"]["submission"],&pending.request){return Err("Recovered request differs from this tab's exact saved input".into())}
                beam::job(&recovered["job"],&pending)?;pending.job=Some(recovered["job"].clone());
                if action=="cancel" {let run=text(&pending.job.as_ref().unwrap()["job_id"]);let reply=request(&c,&format!("{ROOT}/jobs/{run}/cancel"),Some(&json!({}))).await?;beam::job(&reply,&pending)?;pending.job=Some(reply);}
            }
            let before={let mut a=app.borrow_mut();guard(&a,&c,&id,&source)?;let w=a.array.designs.get_mut(&id).unwrap();let before=w.clone();w.beam.pending=Some(pending.clone());before};retain_change(&app,&c,&id,before).await?;
            let job=pending.job.as_ref().unwrap();let state=text(&job["state"]);
            if state=="succeeded" {
                let run=text(&job["job_id"]);let input=request(&c,&format!("{ROOT}/jobs/{run}/input"),None).await?;
                if input["namespace_id"]!=pending.namespace_id||!crate::model::same_data(&input["submission"],&pending.request){return Err("Completed beam input differs from the saved request".into())}
                let result=request(&c,&format!("{ROOT}/jobs/{run}/result"),None).await?;
                let record=Record{project:input["project"].clone(),result};record.request_matches(&pending)?;
                let before={let mut a=app.borrow_mut();guard(&a,&c,&id,&source)?;let w=a.array.designs.get_mut(&id).unwrap();let before=w.clone();w.beam.accept(record)?;before};retain_change(&app,&c,&id,before).await?;
                Ok("Exact analytical result saved with its recorded geometry revision. The editable word remains separate.".into())
            }else {Ok(format!("Analytical job {state}. Read saved request to refresh; no calculation is automatically repeated."))}
        }.await;
        let mut a = app.borrow_mut();
        a.array_busy = false;
        match result {
            Ok(message) => a.message = message,
            Err(e) => {
                a.error = true;
                a.message = e
            }
        }
        a.render();
    });
    Ok(())
}

