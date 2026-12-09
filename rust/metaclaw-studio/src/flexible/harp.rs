//! Same canonical workspace and numerical owner as other admitted HARP scenes.
use super::*;
pub fn seed() -> Result<crate::model::Workspace> {
    Ok(crate::model::Workspace {
        scene: scene::harp_scene(&project(Model::Printed), 15)?,
        selected: Some("distributed-feed".into()),
        ..Default::default()
    })
}
pub fn validate(w: &crate::model::Workspace) -> Result<()> {
    require(
        same_data(&w.scene, &scene::harp_scene(&project(Model::Printed), 15)?)
            && w.solver == "harp_v1",
        "Flexible HARP scene differs from exact flat physical adapter",
    )?;
    crate::model::Workspace::restore(&w.persist()?)?;
    Ok(())
}
pub fn render(s: &Session, blocked: bool) -> String {
    use crate::view::escape;
    use std::fmt::Write;
    let mut h = String::from(
        "<section aria-label=\"Flexible HARP evaluation\"><h2>HARP · exact flat printed scene</h2><p>This adapter returns complex S11 and input impedance. Existing integral-equation E/H and currents are separate recorded evidence.</p>",
    );
    let supported = s.model == Model::Printed && s.state() == 15;
    if s.state() != 15 {
        h.push_str("<button data-action=\"flexible-flat\">Return to flat explicitly</button>");
    }
    let w = s.harp.as_ref();
    let locked = w.is_some_and(|w| w.active() || w.unknown_submission);
    let ready = s
        .harp_readiness
        .as_ref()
        .is_some_and(|(_, _, v)| v["ready"] == true && v["supports_client_request_id"] == true);
    for (action, label, disabled) in [
        (
            "readiness",
            "Check HARP readiness",
            blocked || !supported || locked,
        ),
        (
            "evaluate",
            "Evaluate with HARP",
            blocked || !supported || locked || !ready,
        ),
        (
            "refresh",
            "Refresh owned HARP job",
            blocked || w.is_none_or(|w| w.job.is_none()),
        ),
        (
            "cancel",
            "Cancel owned HARP job",
            blocked || w.is_none_or(|w| !w.active()),
        ),
    ] {
        let _ = write!(
            h,
            "<button data-action=\"flexible-harp-{action}\" {}>{label}</button>",
            if disabled { "disabled" } else { "" }
        );
    }
    if let Some((_, _, ready)) = &s.harp_readiness {
        if ready["ready"] == true && ready["supports_client_request_id"] != true {
            h.push_str("<p>Connected runtime does not support durable evaluation recovery. Update the runtime before evaluating.</p>");
        }
        let _ = write!(
            h,
            "<pre>{}</pre>",
            escape(&serde_json::to_string_pretty(ready).unwrap_or_default())
        );
    }
    if let Some(w) = w {
        let _ = write!(
            h,
            "<p>Duration {} ns · at most {} time steps · wall budget {} seconds</p>",
            w.settings["duration_ns"], w.settings["time_steps"], w.settings["seconds"]
        );
        if w.unknown_submission {
            if let Some(id) = &w.pending_evaluation_request_id {
                let _ = write!(
                    h,
                    "<p class=\"error\">Submission completion is unknown. Saved request {} will be read without submitting again.</p><button data-action=\"flexible-harp-recover\" {}>Recover saved request</button>",
                    escape(id),
                    if blocked { "disabled" } else { "" }
                );
            } else {
                h.push_str("<p class=\"error\">Submission completion is unknown. Read the exact accepted job ID from the original runtime.</p><input id=\"flexible-recovery\" aria-label=\"Exact Flexible HARP job ID\" maxlength=\"32\"><button data-action=\"flexible-harp-recover\">Recover exact owned input</button>");
            }
        }
        if let Some(job) = w.current_job() {
            let _ = write!(
                h,
                "<p data-flexible-harp-job=\"{}\">Run {} · {}</p>",
                escape(job["id"].as_str().unwrap_or("")),
                escape(job["id"].as_str().unwrap_or("")),
                escape(job["status"].as_str().unwrap_or(""))
            );
            if let Ok(geometry) = crate::view::recorded_geometry(job) {
                h += &geometry;
            }
            if let Some(entries) = job["candidates"].as_array() {
                for entry in entries {
                    h += &crate::view::rf_chart(
                        &entry["result"],
                        &job["scene"],
                        entry["candidate"]["id"].as_str().unwrap_or("initial"),
                    );
                }
            }
        }
        h.push_str("<button data-action=\"flexible-harp-export\">Export exact saved HARP workspace</button>");
    }
    h.push_str("</section>");
    h
}
