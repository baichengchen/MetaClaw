//! Hemisphere job ownership, separate from authoring and retained result selection.
use crate::{
    hemisphere::Session,
    model::{Result, same_data},
    view::escape,
};
use metaclaw_contracts::hemisphere as contract;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Owner {
    pub base: String,
    pub scene: Value,
    pub awaiting_acceptance: bool,
    pub run_id: Option<String>,
    pub source_binding: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub client_request_id: Option<String>,
}
impl Owner {
    pub fn validate(&self) -> Result<()> {
        if self.base.len() > 256
            || !self.base.starts_with("http")
            || self.base.contains(['\n', '\r'])
        {
            return Err("Saved hemisphere runtime origin is invalid".into());
        }
        contract::validate_scene(&self.scene).map_err(|e| e.to_string())?;
        if self
            .client_request_id
            .as_deref()
            .is_some_and(|id| !request_id(id))
        {
            return Err("Saved hemisphere client request identity is invalid".into());
        }
        if self
            .run_id
            .as_deref()
            .is_some_and(|id| !crate::metasurface::run_id(id))
            || (!self.awaiting_acceptance
                && (self.run_id.is_none() || self.source_binding.is_none()))
        {
            return Err("Saved hemisphere request owner is incomplete".into());
        }
        Ok(())
    }
}
pub fn capability(value: &Value) -> Result<()> {
    let family = &value["hemisphere_radome"];
    if value["schema"] != "metahz.lens-capabilities/v1"
        || value["ready"] != true
        || family["supported"] != true
        || family["scene_schema"] != contract::SCHEMA
        || family["result_schema"] != contract::RESULT_SCHEMA
        || family["full_wave"] != false
        || value["solvers"]["analytical"]["supported"] != true
    {
        return Err(value["reason"]
            .as_str()
            .unwrap_or(
                "This runtime does not admit the canonical hemisphere v2 analytical evaluator",
            )
            .into());
    }
    Ok(())
}
fn request_id(id: &str) -> bool {
    (32..=128).contains(&id.len()) && id.bytes().all(|c| c.is_ascii_hexdigit())
}
pub fn cleanup_confirmed(job: &Value) -> bool {
    job["process_reaped"] == true || job["thread_joined"] == true
}
pub fn submission_capability(value: &Value) -> Result<()> {
    capability(value)?;
    if value["supports_client_request_id"] != true {
        return Err("This runtime lacks durable request deduplication; new hemisphere evaluation is unavailable. Saved jobs remain readable.".into());
    }
    Ok(())
}
pub fn terminal(job: &Value) -> bool {
    matches!(
        job["status"].as_str(),
        Some("succeeded" | "completed" | "failed" | "cancelled" | "canceled" | "stopped")
    )
}
pub fn job(value: &Value, id: Option<&str>) -> Result<()> {
    analytical_job(value, id, &["evaluate"])
}
pub(crate) fn analytical_job(value: &Value, id: Option<&str>, actions: &[&str]) -> Result<()> {
    if !value["run_id"].as_str().is_some_and(crate::metasurface::run_id)
        || id.is_some_and(|id| value["run_id"] != id)
        || !matches!(
            value["status"].as_str(),
            Some(
                "queued"
                    | "running"
                    | "cancelling"
                    | "succeeded"
                    | "failed"
                    | "cancelled"
                    | "interrupted"
            )
        )
        || !value["action"].as_str().is_some_and(|s| actions.contains(&s))
        || value["solver"] != "analytical"
        || value["search_mode"] != "ado"
        || value["scene_revision"].as_u64().is_none()
        || value["created_at"].as_str().is_none()
        || !value["source_binding"]
            .as_object()
            .is_some_and(|v| !v.is_empty())
    {
        return Err("Lens job identity, status or analytical action is invalid".into());
    }
    Ok(())
}
impl Session {
    pub fn pending_request(&self, base: &str) -> Result<Value> {
        let owner = self
            .owner
            .as_ref()
            .filter(|owner| owner.awaiting_acceptance && owner.base == base)
            .ok_or("No uncertain submission belongs to this runtime")?;
        owner.validate()?;
        let id=owner.client_request_id.as_deref().ok_or("This historical pending request has no deduplication identity; recover by exact saved run ID")?;
        Ok(
            json!({"scene":owner.scene,"action":"evaluate","solver":"analytical","search_mode":"ado","client_request_id":id}),
        )
    }
    pub fn editable(&self) -> Result<()> {
        if self
            .owner
            .as_ref()
            .is_some_and(|owner| owner.awaiting_acceptance)
        {
            return Err("Hemisphere submission acceptance is unknown. Select its exact runtime job and recover the saved input before editing or resubmitting.".into());
        }
        if self.owner.is_some()
            && self
                .workspace
                .job
                .as_ref()
                .is_some_and(|job| terminal(job) && !cleanup_confirmed(job))
        {
            return Err("Runtime terminal status has no confirmed evaluator cleanup; refresh its owner before editing or resubmitting".into());
        }
        self.workspace.editable()
    }
    pub fn begin(&mut self, base: &str, client_request_id: &str) -> Result<Value> {
        self.editable()?;
        if !self.pending.is_empty() {
            return Err("Apply or discard pending hemisphere properties before evaluation".into());
        }
        self.workspace.validate()?;
        if !request_id(client_request_id) {
            return Err("Invalid hemisphere client request identity".into());
        }
        let scene = self.workspace.draft.clone();
        self.owner = Some(Owner {
            base: base.into(),
            scene: scene.clone(),
            awaiting_acceptance: true,
            run_id: None,
            source_binding: None,
            client_request_id: Some(client_request_id.into()),
        });
        Ok(
            json!({"scene":scene,"action":"evaluate","solver":"analytical","search_mode":"ado","client_request_id":client_request_id}),
        )
    }
    pub fn accept(&mut self, base: &str, value: Value, input: &Value) -> Result<()> {
        let id = value["run_id"].as_str().ok_or("Missing hemisphere run")?;
        job(&value, None)?;
        if input["run_id"] != id
            || input["action"] != "evaluate"
            || input["solver"] != "analytical"
            || input["search_mode"] != "ado"
            || !same_data(&input["source_binding"], &value["source_binding"])
            || input["dispatch_counter"] != value["dispatch_counter"]
            || input["scene"]["revision"] != value["scene_revision"]
        {
            return Err("Runtime job and saved input belong to different owners".into());
        }
        contract::validate_scene(&input["scene"]).map_err(|e| e.to_string())?;
        if let Some(owner) = &self.owner {
            if owner.base != base
                || owner
                    .client_request_id
                    .as_ref()
                    .is_some_and(|id| input["client_request_id"] != *id)
                || !same_data(&owner.scene, &input["scene"])
                || owner.run_id.as_ref().is_some_and(|run| run != id)
                || owner
                    .source_binding
                    .as_ref()
                    .is_some_and(|binding| !same_data(binding, &input["source_binding"]))
            {
                return Err(
                    "Runtime readback does not match the saved hemisphere request owner".into(),
                );
            }
        } else if self.workspace.editable().is_err()
            && (!same_data(&self.workspace.draft, &input["scene"])
                || self
                    .workspace
                    .job
                    .as_ref()
                    .is_none_or(|job| job["run_id"] != id))
        {
            return Err(
                "Retained active hemisphere job does not match this input scene and run".into(),
            );
        }
        let owner = Owner {
            base: base.into(),
            scene: input["scene"].clone(),
            awaiting_acceptance: false,
            run_id: Some(id.into()),
            source_binding: Some(input["source_binding"].clone()),
            client_request_id: input["client_request_id"].as_str().map(str::to_string),
        };
        owner.validate()?;
        self.owner = Some(owner);
        self.workspace.job = Some(value);
        Ok(())
    }
    pub fn admit_result(&mut self, value: Value) -> Result<()> {
        let owner = self
            .owner
            .as_ref()
            .ok_or("No verified hemisphere runtime owner")?;
        let job = self
            .workspace
            .job
            .as_ref()
            .ok_or("Missing hemisphere job readback")?;
        if job["status"] != "succeeded"
            || !cleanup_confirmed(job)
            || job["outputs_verified"] != true
        {
            return Err("Hemisphere outputs are not verified and the evaluator has not confirmed completion".into());
        }
        contract::validate_result(&value, owner.run_id.as_deref(), Some(&owner.scene))
            .map_err(|e| e.to_string())?;
        self.workspace.selected_run_id = owner.run_id.clone();
        self.workspace.selected_result = Some(value);
        self.pane = "results".into();
        Ok(())
    }
}
pub fn controls(session: &Session, ready: bool, busy: bool, jobs: &[Value]) -> String {
    let mut html = String::from(
        "<h2>Analytical runtime</h2><p>Single-design scalar evaluation. ADO search and whole-dome Maxwell qualification remain unavailable.</p>",
    );
    let button = |action: &str, label: &str, disabled: bool| {
        format!(
            "<button data-action=\"hemisphere-{action}\" {}>{label}</button>",
            if disabled { "disabled" } else { "" }
        )
    };
    html.push_str(&button("connect", "Connect / check evaluator", busy));
    html.push_str(&button(
        "evaluate",
        "Evaluate analytical design",
        busy || !ready || session.editable().is_err() || !session.pending.is_empty(),
    ));
    if let Some(owner) = &session.owner
        && owner.awaiting_acceptance
    {
        html.push_str("<p>Submission acceptance is unknown. Refresh saved jobs and recover the exact accepted input. Reconcile sends only the original saved request ID and scene: it reopens that job or starts the original request once if the runtime never accepted it.</p>");
        if owner.client_request_id.is_some() {
            html.push_str(&button(
                "reconcile",
                "Reconcile original request",
                busy || !ready,
            ));
        }
    }
    if let Some(job) = &session.workspace.job {
        html.push_str(&format!("<p>Owned job <code>{}</code>: {}. Completion and verified outputs are reported by the runtime.</p>",escape(job["run_id"].as_str().unwrap_or("")),escape(job["status"].as_str().unwrap_or("unknown"))));
        html.push_str(&button("refresh", "Refresh owned job", busy));
        html.push_str(&button(
            "cancel",
            "Cancel owned evaluation",
            busy || !matches!(
                job["status"].as_str(),
                Some("queued" | "running" | "cancelling")
            ),
        ));
        if job["status"] == "interrupted" {
            html.push_str("<p>Interrupted ownership is unresolved; it does not establish cleanup or a completed result.</p>");
        }
    }
    html.push_str(&button("list", "Refresh saved jobs", busy));
    html.push_str("<label for=\"hemisphere-run-id\">Saved run ID</label><input id=\"hemisphere-run-id\"><button data-action=\"hemisphere-reopen\">Open / recover exact run</button>");
    for job in jobs.iter().take(100) {
        html.push_str(&format!(
            "<p><code>{}</code> · {} · revision {}</p>",
            escape(job["run_id"].as_str().unwrap_or("")),
            escape(job["status"].as_str().unwrap_or("")),
            job["scene_revision"]
        ));
    }
    if session
        .workspace
        .job
        .as_ref()
        .is_some_and(|j| j["status"] == "succeeded")
    {
        html.push_str("<label for=\"hemisphere-artifact\">Verified runtime artifact</label><select id=\"hemisphere-artifact\">");
        for name in contract::ARTIFACTS {
            html.push_str(&format!("<option>{name}</option>"));
        }
        html.push_str("</select>");
        html.push_str(&button("artifact", "Download exact artifact", busy));
    }
    html
}
