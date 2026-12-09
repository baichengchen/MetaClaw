//! Recorded circuit screens and their frozen inputs. No local circuit scores.
use super::{Session, text};
use crate::view::{escape, pretty};
use serde_json::Value;
use std::fmt::Write;
fn rows(v: &Value) -> &[Value] {
    v.as_array().map(Vec::as_slice).unwrap_or(&[])
}
fn number(v: &Value) -> String {
    v.as_f64()
        .map(|n| format!("{n:.6}"))
        .unwrap_or_else(|| "unavailable".into())
}
fn label(s: &str) -> String {
    escape(&s.replace('_', " "))
}
fn button(action: &str, title: &str, disabled: bool) -> String {
    format!(
        "<button data-action=\"t1-{action}\" {}>{}</button>",
        if disabled { "disabled" } else { "" },
        escape(title)
    )
}
fn named(action: &str, id: &str, title: &str, disabled: bool) -> String {
    format!(
        "<button data-action=\"t1-{action}\" data-id=\"{}\" {}>{}</button>",
        escape(id),
        if disabled { "disabled" } else { "" },
        escape(title)
    )
}
fn usage(v: &Value) -> String {
    if v.is_null() {
        "No recorded charges".into()
    } else {
        format!(
            "{} / {} native attempts · {} / {} model requests · {} live model rounds",
            v["charged_native_attempts"],
            v["native_attempt_limit"],
            v["model_requests"],
            v["model_request_limit"],
            v["live_model_rounds"]
        )
    }
}
fn fixture(v: &Value) -> String {
    if v.is_null() {
        return "<p>Check the paired runtime to load the frozen study.</p>".into();
    }
    let mut s = String::from(
        "<table><caption>Frozen electrical controls</caption><thead><tr><th>Control</th><th>Range</th><th>Step</th><th>Baseline</th></tr></thead><tbody>",
    );
    for c in rows(&v["controls"]) {
        let _ = write!(
            s,
            "<tr><th>{}</th><td>{}–{} {}</td><td>{}</td><td>{}</td></tr>",
            label(text(&c["name"])),
            number(&c["minimum"]),
            number(&c["maximum"]),
            escape(text(&c["unit"])),
            number(&c["step"]),
            number(&c["baseline"])
        );
    }
    s.push_str("</tbody></table><table><caption>Frozen targets</caption><tbody>");
    if let Some(o) = v["targets"].as_object() {
        for (k, n) in o {
            let _ = write!(s, "<tr><th>{}</th><td>{}</td></tr>", label(k), number(n));
        }
    }
    let _ = write!(
        s,
        "</tbody></table><p>Device {} · Nx {} · {} °C · Q {} at {} GHz. {}</p><p>Band {} GHz; guard {} GHz.</p>",
        escape(text(&v["device"]["model"])),
        v["device"]["Nx"],
        number(&v["device"]["temperature_C"]),
        number(&v["passive_q"]["value"]),
        v["passive_q"]["reference_frequency_Hz"]
            .as_f64()
            .unwrap_or(0.)
            / 1e9,
        escape(text(&v["stability_scope"])),
        rows(&v["band_Hz"])
            .iter()
            .map(|f| format!("{}", f.as_f64().unwrap_or(0.) / 1e9))
            .collect::<Vec<_>>()
            .join(", "),
        rows(&v["guard_Hz"])
            .iter()
            .map(|f| format!("{}", f.as_f64().unwrap_or(0.) / 1e9))
            .collect::<Vec<_>>()
            .join(", ")
    );
    s
}
fn trials(v: &Value, best: &Value) -> String {
    let mut s = String::from(
        "<table><caption>Recorded circuit attempts</caption><thead><tr><th>Trial / charge</th><th>Point: CQ fF · LQ pH · VCC V · VBIAS V</th><th>Outcome</th><th>Gain dB</th><th>S11 / S22 dB</th><th>μ / μ′ band</th><th>DC W</th></tr></thead><tbody>",
    );
    for t in rows(v) {
        let m = &t["metrics"];
        let _ = write!(
            s,
            "<tr data-t1-trial=\"{}\" data-best=\"{}\"><th>{}<small>{}</small></th><td>{} · {} · {} · {}</td><td>{}{}<small>{}</small></td><td>{}</td><td>{} / {}</td><td>{} / {}</td><td>{}</td></tr>",
            escape(text(&t["id"])),
            t["id"] == *best,
            escape(text(&t["id"])),
            if t["charged"] == true {
                format!("charged {}", t["charged_index"])
            } else {
                "not charged".into()
            },
            number(&t["point"]["cq_ff"]),
            number(&t["point"]["lq_ph"]),
            number(&t["point"]["vcc_v"]),
            number(&t["point"]["vbias_v"]),
            label(text(&t["status"])),
            if t["feasible"] == true {
                " · feasible"
            } else {
                ""
            },
            escape(text(&t["error"])),
            number(&m["min_band_gain_dB"]),
            number(&m["worst_s11_dB"]),
            number(&m["worst_s22_dB"]),
            number(&m["min_mu_band"]),
            number(&m["min_mu_prime_band"]),
            number(&m["Pdc_W"])
        );
    }
    s.push_str("</tbody></table>");
    s
}
fn report(v: &Value) -> String {
    let r = &v["report"];
    let mut s = format!(
        "<h2>Recorded {} · {}</h2><p>Pair {} · job {} · {}. {}</p>",
        label(text(&v["job"]["operation"])),
        label(text(&v["outcome"])),
        escape(text(&v["job"]["pair_id"])),
        escape(text(&v["job"]["run_id"])),
        escape(text(&v["reported_at"])),
        usage(&v["job"]["usage"])
    );
    match text(&v["job"]["operation"]) {
        "status" | "run" => {
            s.push_str(&format!(
                "<h3>{} arm · {}</h3><p>{}</p><h3>Recorded inputs</h3>{}",
                label(text(&r["arm"])),
                label(text(&r["status"])),
                escape(text(&r["status_detail"])),
                fixture(&r["inputs"])
            ));
            s.push_str(&trials(&r["trials"], &r["best_trial_id"]));
            s.push_str("<h3>Feedback rounds</h3>");
            for round in rows(&r["rounds"]) {
                let _ = write!(
                    s,
                    "<section><h4>Round {}</h4><p>{} → {}</p>",
                    round["index"],
                    escape(text(&round["started_at"])),
                    escape(text(&round["completed_at"]))
                );
                for p in rows(&round["proposals"]) {
                    let _ = write!(
                        s,
                        "<p>{}: {} · controls {} · start {} · step {}<br>{}</p>",
                        label(text(&p["source"])),
                        escape(text(&p["hypothesis"])),
                        rows(&p["controls"])
                            .iter()
                            .map(|v| label(text(v)))
                            .collect::<Vec<_>>()
                            .join(", "),
                        escape(text(&p["start_trial_id"])),
                        p["initial_step"],
                        escape(text(&p["rejection"]))
                    );
                }
                s.push_str("</section>");
            }
            s.push_str("<table><caption>Incumbent by charged attempt</caption><tbody>");
            for p in rows(&r["curve"]) {
                let _ = write!(
                    s,
                    "<tr><th>{}</th><td>{}</td></tr>",
                    p["attempt"],
                    escape(text(&p["incumbent_trial_id"]))
                );
            }
            s.push_str("</tbody></table>");
        }
        "compare" => {
            let e = &r["primary_endpoint"];
            let _ = write!(
                s,
                "<h3>{}</h3><p>{}</p><table><caption>Original comparison gates</caption><tbody>",
                label(text(&e["verdict"])),
                escape(text(&e["detail"]))
            );
            for g in rows(&e["gates"]) {
                let _ = write!(
                    s,
                    "<tr><th>{}</th><td>{}</td></tr>",
                    escape(text(&g["label"])),
                    if g["passed"] == true {
                        "passed"
                    } else {
                        "not passed"
                    }
                );
            }
            s.push_str("</tbody></table>");
            for a in ["control", "ado"] {
                let x = &r["arms"][a];
                let _ = write!(s, "<h3>{a} arm</h3><p>{}</p>", usage(&x["usage"]));
                if !x["best"].is_null() {
                    s.push_str(&trials(&serde_json::json!([x["best"]]), &x["best"]["id"]));
                }
            }
            s.push_str("<h3>Independent verification</h3>");
            for c in rows(&r["verification"]["checks"]) {
                let _ = write!(
                    s,
                    "<p><strong>{}</strong> · {} · {}</p>",
                    escape(text(&c["label"])),
                    if c["passed"] == true {
                        "passed"
                    } else if c["passed"] == false {
                        "failed"
                    } else {
                        "unavailable"
                    },
                    escape(text(&c["detail"]))
                );
            }
            s.push_str("<table><caption>Matched incumbents by charged attempt</caption><thead><tr><th>Attempt</th><th>Control</th><th>ADO</th></tr></thead><tbody>");
            for c in rows(&r["curve"]) {
                let _ = write!(
                    s,
                    "<tr><th>{}</th><td>{}</td><td>{}</td></tr>",
                    c["attempt"],
                    escape(text(&c["control_trial_id"])),
                    escape(text(&c["ado_trial_id"]))
                );
            }
            s.push_str("</tbody></table>");
        }
        "smoke" => {
            s.push_str(&format!("<p>{}</p>", escape(text(&r["detail"]))));
            s.push_str(&trials(&r["trials"], &Value::Null));
        }
        "init" => {
            for a in ["control", "ado"] {
                let _ = write!(
                    s,
                    "<h3>Frozen {a} campaign {}</h3>{}",
                    escape(text(&r["arms"][a]["campaign_id"])),
                    fixture(&r["arms"][a]["campaign"])
                );
            }
        }
        "reconcile" => {
            let _ = write!(
                s,
                "<p>{} · {}</p><p>Recorded reason: {}</p>",
                label(text(&r["arm_status"])),
                escape(text(&r["detail"])),
                escape(text(&r["reason"]))
            );
            for row in rows(&r["resolutions"]) {
                let _ = write!(
                    s,
                    "<p>{}: {}</p>",
                    escape(text(&row["trial_id"])),
                    label(text(&row["resolution"]))
                );
            }
        }
        _ => {}
    }
    for k in ["claims", "scope", "blockers"] {
        for line in rows(&r[k]) {
            let _ = write!(s, "<p>{}</p>", escape(text(line)));
        }
    }
    s
}
pub fn render(
    s: &Session,
    document: &str,
    message: &str,
    error: bool,
    blocked: bool,
    connected: bool,
    recovery_available: bool,
) -> String {
    let locked = blocked || s.locked();
    let mut h = format!(
        "<header class=\"titlebar\"><div class=\"brand\">MetaHz <span>RFIC Studio · Circuit design</span><small>Compact-circuit study · draft revision {}</small></div></header><div class=\"notice {}\" role=\"status\">{}</div><main class=\"t1-workspace\" data-t1-pair=\"{}\" data-t1-displayed-run=\"{}\"><p>Paired ADO and deterministic control · external ngspice and local Ollama · ideal fixtures, Q = 13 assumption. Recorded compact-circuit evidence does not establish physical RF performance.</p><div class=\"ribbon\">{}{}</div>",
        s.work.draft.revision,
        if error { "error" } else { "" },
        escape(message),
        escape(s.work.pair_id.as_deref().unwrap_or("")),
        escape(
            s.record
                .as_ref()
                .filter(|_| s.pane == "result")
                .map(|r| text(&r["job"]["run_id"]))
                .unwrap_or("")
        ),
        button("check", "Check circuit runtime", blocked),
        button("history", "Refresh saved studies", blocked || !connected)
    );
    if let Some(r) = &s.readiness {
        let _ = write!(
            h,
            "<p>Native: {} · model: {} · study: {}</p>",
            if r["native"]["ready"] == true {
                escape(text(&r["native"]["version"]))
            } else {
                "unavailable".into()
            },
            if r["model"]["ready"] == true {
                "ready"
            } else {
                "unavailable"
            },
            if r["ready"] == true {
                "ready"
            } else {
                "blocked"
            }
        );
        for b in rows(&r["blockers"]) {
            let _ = write!(h, "<p role=\"alert\">{}</p>", escape(text(b)));
        }
    }
    h.push_str(&format!(
        "<nav class=\"pane-tabs\">{}{}</nav>",
        crate::view::pane_button("t1-draft", "Study draft", s.pane == "draft", blocked),
        crate::view::pane_button(
            "t1-result",
            "Recorded result",
            s.pane == "result",
            blocked || s.record.is_none()
        )
    ));
    if s.pane == "draft" {
        let _ = write!(
            h,
            "<section><h2>Next paired study</h2><label>ADO model <input id=\"t1-model\" data-t1-input=\"model\" value=\"{}\" {}></label>{}{}<p>Applying this draft does not change either frozen campaign. ADO chooses experiments; the same compass search chooses actual circuit values in both arms.</p>{}<p>Each arm: 38 charged native attempts, six rounds. ADO: at most 18 model requests. Pilot: separate three attempts. Final verification: separate ten attempts. Failed/interrupted attempts stay charged.</p></section>",
            escape(&s.model_draft),
            if locked { "disabled" } else { "" },
            button("apply-model", "Apply model draft", locked),
            button("create", "Create paired study", locked || !connected),
            fixture(
                s.readiness
                    .as_ref()
                    .map(|r| &r["study"])
                    .unwrap_or(&Value::Null)
            )
        );
    }
    if let Some(p) = &s.pending {
        let _ = write!(
            h,
            "<section class=\"notice\"><h3>Saved request awaiting exact reconciliation</h3><p>Request {} · namespace {}. Original input is durable. No automatic resubmission.</p>{}{}<details><summary>Exact saved input</summary><pre>{}</pre></details></section>",
            escape(text(&p.body["client_request_id"])),
            escape(&p.owner.namespace),
            button("recover", "Find saved request", blocked || !connected),
            button(
                "retry",
                "Explicitly retry exact request",
                blocked || !connected
            ),
            escape(&pretty(&p.body))
        );
    }
    h.push_str("<section><h2>Paired studies</h2>");
    for p in &s.pairs {
        h.push_str(&named(
            "pair",
            text(&p["pair_id"]),
            &format!(
                "{} · {} · {}",
                text(&p["pair_id"]),
                text(&p["model"]),
                text(&p["state"])
            ),
            locked || !connected,
        ));
    }
    if let Some(p) = &s.pair {
        let frozen = !p["comparison_run_id"].is_null();
        let _ = write!(
            h,
            "<h3>{}</h3><p>{} · model {} · {}</p>",
            escape(text(&p["pair_id"])),
            label(text(&p["state"])),
            escape(text(&p["model"])),
            if frozen {
                "Completed comparison freezes the arm searches"
            } else {
                "Independent arm journals and budgets"
            }
        );
        for (a, title) in [
            ("run-control", "Run control arm"),
            ("run-ado", "Run ADO arm"),
            ("smoke", "Run pilot (3 attempts)"),
            ("compare", "Run final verification"),
            ("status-control", "Inspect control arm"),
            ("status-ado", "Inspect ADO arm"),
        ] {
            h.push_str(&button(
                a,
                title,
                locked || !connected || (frozen && a.starts_with("run-")),
            ));
        }
        let _ = write!(
            h,
            "<div><label>Arm to reconcile <select id=\"t1-reconcile-arm\" data-t1-input=\"arm\"><option value=\"ado\" {}>ADO</option><option value=\"control\" {}>Control</option></select></label><label>Recorded reason <input id=\"t1-reconcile-reason\" data-t1-input=\"reason\" maxlength=\"500\" value=\"{}\"></label>{}<p>Reconcile reads retained journals and receipts. An unclosed attempt stays blocked; it is never rerun automatically.</p></div>",
            if s.reconcile_arm == "ado" {
                "selected"
            } else {
                ""
            },
            if s.reconcile_arm == "control" {
                "selected"
            } else {
                ""
            },
            escape(&s.reconcile_reason),
            button(
                "reconcile",
                "Reconcile interrupted arm",
                locked || !connected || frozen || s.reconcile_reason.trim().is_empty()
            )
        );
        if let Some(id) = p["comparison_run_id"].as_str() {
            h.push_str(&named(
                "open",
                id,
                "Open completed matched comparison",
                blocked || !connected,
            ));
        }
    }
    h.push_str("</section><section><h2>Recorded jobs</h2>");
    for j in &s.jobs {
        h.push_str(&named(
            "open",
            text(&j["run_id"]),
            &format!(
                "{} · {} {} · {}",
                text(&j["run_id"]),
                text(&j["operation"]),
                text(&j["arm"]),
                text(&j["status"])
            ),
            blocked || !connected || s.pending.is_some(),
        ));
    }
    if let Some(j) = &s.job {
        let _ = write!(
            h,
            "<p data-t1-job=\"{}\">{} · {} · {}</p>{}{}",
            escape(text(&j["run_id"])),
            label(text(&j["status"])),
            usage(&j["usage"]),
            escape(text(&j["error"])),
            button("refresh", "Refresh owned job", blocked || !connected),
            button(
                "cancel",
                "Stop owned job",
                blocked || !connected || !super::active(j)
            )
        );
    }
    h.push_str("</section>");
    if s.pane == "result"
        && let Some(r) = &s.record
    {
        h.push_str(&report(r));
        h.push_str(&button("export-result", "Export recorded result", blocked));
    }
    let _ = write!(
        h,
        "<details><summary>Portable study workspace</summary><textarea id=\"t1-document\" data-t1-input=\"document\" aria-label=\"Circuit study workspace\">{}</textarea>{}{}{}</details></main>",
        escape(document),
        button("export", "Export workspace", blocked),
        button("import", "Open workspace", locked && !recovery_available),
        button(
            "copy-retained",
            "Export retained saved bytes",
            blocked && !recovery_available
        )
    );
    h
}
