//! Durable browser ownership for the original integral-equation service.
use super::*;
pub const API: &str = "/api/antenna/live/flexible";
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pending {
    pub client_request_id: String,
    pub project: Value,
    pub operation: String,
    pub resumed_from_run_id: Option<String>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Owner {
    pub base: String,
    pub namespace_id: String,
    pub job: Option<Value>,
    pub pending: Option<Pending>,
    pub unknown: bool,
}
fn identity(s: &str, n: usize) -> bool {
    s.len() == n
        && s.bytes()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}
pub fn catalog(v: &Value, model: Model) -> Result<&str> {
    require(
        v["schema"] == "metaclaw.flexible-antenna/1"
            && v["supports_client_request_id"] == true
            && same_data(
                &v["model_availability"][model.key()]["project"],
                &project(model),
            ),
        "Runtime does not expose the exact physical model and durable request recovery",
    )?;
    v["namespace_id"]
        .as_str()
        .filter(|v| identity(v, 32))
        .ok_or("Flexible namespace identity missing".into())
}
pub fn active(job: &Value) -> bool {
    job["worker_active"] == true
        || ["queued", "running"].contains(&job["status"].as_str().unwrap_or(""))
}
impl Owner {
    pub fn new(base: &str, cap: &Value, model: Model) -> Result<Self> {
        let v = Self {
            base: base.into(),
            namespace_id: catalog(cap, model)?.into(),
            job: None,
            pending: None,
            unknown: false,
        };
        v.validate(model)?;
        Ok(v)
    }
    pub fn validate(&self, model: Model) -> Result<()> {
        require(
            self.base.len() <= 2048
                && (self.base.starts_with("http://") || self.base.starts_with("https://"))
                && identity(&self.namespace_id, 32),
            "Flexible runtime identity is malformed",
        )?;
        if let Some(j) = &self.job {
            self.validate_job(j, model, None)?;
        }
        if let Some(p) = &self.pending {
            require(
                identity(&p.client_request_id, 32)
                    && same_data(&p.project, &project(model))
                    && ["flat", "bends"].contains(&p.operation.as_str())
                    && p.resumed_from_run_id
                        .as_ref()
                        .is_none_or(|id| identity(id, 12))
                    && (p.resumed_from_run_id.is_none() || p.operation == "bends"),
                "Saved native pending request is malformed",
            )?;
        }
        require(
            !self.unknown
                || self.pending.is_some()
                || self
                    .job
                    .as_ref()
                    .is_some_and(|j| j["completion_unknown"] == true),
            "Unknown native ownership lacks saved input",
        )
    }
    pub fn busy(&self) -> bool {
        self.unknown || self.job.as_ref().is_some_and(active)
    }
    pub fn check_connection(&self, base: &str, cap: &Value, model: Model) -> Result<()> {
        require(
            self.base == base && self.namespace_id == catalog(cap, model)?,
            "Reconnect the original Flexible runtime namespace; saved ownership remains retained",
        )
    }
    pub fn begin(
        &mut self,
        base: &str,
        cap: &Value,
        model: Model,
        id: String,
        operation: &str,
        resume: bool,
    ) -> Result<(String, Value)> {
        self.validate(model)?;
        self.check_connection(base, cap, model)?;
        require(
            !self.busy(),
            "Resolve the active or uncertain native job first",
        )?;
        require(
            identity(&id, 32)
                && self
                    .pending
                    .as_ref()
                    .is_none_or(|p| p.client_request_id != id),
            "A fresh explicit request identity is required",
        )?;
        let availability = &cap["model_availability"][model.key()];
        require(
            cap["ready"] == true
                && availability["ready"] == true
                && availability["operations"]
                    .as_array()
                    .is_some_and(|v| v.contains(&json!(operation))),
            "Runtime has not admitted this physical model and operation",
        )?;
        let run = if resume {
            require(operation == "bends", "Resume requires the bend sequence")?;
            let j = self.job.as_ref().ok_or("No runtime run to resume")?;
            require(
                ["success", "cancelled", "error"].contains(&j["status"].as_str().unwrap_or(""))
                    && j["completion_unknown"] != true,
                "Only a closed known run can be resumed",
            )?;
            Some(
                j["run_id"]
                    .as_str()
                    .ok_or("Run identity missing")?
                    .to_string(),
            )
        } else {
            None
        };
        let body = json!({"client_request_id":id,"project":project(model),"operation":operation});
        let tail = run
            .as_ref()
            .map_or_else(|| "jobs".into(), |run| format!("jobs/{run}/resume"));
        self.pending = Some(Pending {
            client_request_id: id,
            project: project(model),
            operation: operation.into(),
            resumed_from_run_id: run,
        });
        self.unknown = true;
        Ok((tail, body))
    }
    fn validate_job(&self, j: &Value, model: Model, expected: Option<&str>) -> Result<()> {
        workspace::job(j, model)?;
        require(
            j["namespace_id"] == self.namespace_id
                && j["client_request_id"]
                    .as_str()
                    .is_some_and(|id| identity(id, 32))
                && expected.is_none_or(|id| j["run_id"] == id),
            "Native job owner or runtime namespace changed",
        )?;
        if let Some(v) = j.get("completion_unknown") {
            require(v.is_boolean(), "Invalid native completion state")?;
        }
        Ok(())
    }
    pub fn accept(
        &mut self,
        j: Value,
        model: Model,
        expected: Option<&str>,
        pending: bool,
    ) -> Result<()> {
        self.validate_job(&j, model, expected)?;
        if pending || self.unknown && self.pending.is_some() {
            let p = self
                .pending
                .as_ref()
                .ok_or("No saved native pending request")?;
            require(
                j["client_request_id"] == p.client_request_id
                    && same_data(&j["project"], &p.project)
                    && j["operation"] == p.operation
                    && j["resumed_from_run_id"] == json!(p.resumed_from_run_id),
                "Native acknowledgment differs from the saved exact request",
            )?;
        }
        self.unknown = j["completion_unknown"] == true;
        self.job = Some(j);
        Ok(())
    }
    pub fn recover(&mut self, j: Value, model: Model) -> Result<String> {
        let p = self.pending.as_ref().ok_or("No pending native request")?;
        require(
            j["namespace_id"] == self.namespace_id && j["client_request_id"] == p.client_request_id,
            "Native request lookup owner changed",
        )?;
        match j["found"].as_bool() {
            Some(false) => {
                require(
                    j.get("run_id").is_none() && j.get("project").is_none(),
                    "Contradictory absent native request",
                )?;
                self.unknown = false;
                Ok("Runtime confirmed this request was not reserved. Any new evaluation requires another explicit action.".into())
            }
            Some(true) => {
                self.accept(j, model, None, true)?;
                Ok("Exact saved request read back without another submission.".into())
            }
            _ => Err("Native request lookup omitted conclusive presence".into()),
        }
    }
}
pub fn render(s: &Session, blocked: bool) -> String {
    use crate::view::escape;
    use std::fmt::Write;
    let owner = s.work().native.as_ref();
    let busy = owner.is_some_and(Owner::busy);
    let ready = s.native_catalog.as_ref().is_some_and(|(_, v)| {
        v["ready"] == true && v["model_availability"][s.model.key()]["ready"] == true
    });
    let mut h="<section aria-label=\"Flexible native runtime\"><h2>Integral-equation calculation</h2><p>Runtime admission and each recorded state's numerical qualification are reported separately.</p>".to_string();
    for (id, label, disabled) in [
        ("catalog", "Check native runtime", blocked),
        (
            "history",
            "List saved runtime sequences",
            blocked || owner.is_none(),
        ),
        ("flat", "Calculate flat", blocked || busy || !ready),
        ("bends", "Calculate all 31 bends", blocked || busy || !ready),
        (
            "resume",
            "Resume saved bend sequence",
            blocked || busy || !ready || owner.is_none_or(|o| o.job.is_none()),
        ),
        (
            "refresh",
            "Refresh owned native run",
            blocked || owner.is_none_or(|o| o.job.is_none()),
        ),
        (
            "cancel",
            "Cancel owned native run",
            blocked || owner.is_none_or(|o| o.job.as_ref().is_none_or(|j| !active(j))),
        ),
    ] {
        let _ = write!(
            h,
            "<button data-action=\"flexible-native-{id}\" {}>{label}</button>",
            if disabled { "disabled" } else { "" }
        );
    }
    if let Some((_, v)) = &s.native_catalog {
        let _ = write!(
            h,
            "<pre>{}</pre>",
            escape(&serde_json::to_string_pretty(v).unwrap_or_default())
        );
    }
    if let Some(o) = owner {
        if o.unknown {
            h.push_str("<p class=\"error\">Native completion is unknown. Read the original saved request; no automatic resubmission occurs.</p>");
        }
        if let Some(p) = &o.pending {
            let _ = write!(
                h,
                "<p>Saved request {}</p><button data-action=\"flexible-native-recover\" {}>Recover saved native request</button>",
                escape(&p.client_request_id),
                if blocked { "disabled" } else { "" }
            );
        }
        if let Some(j) = &o.job {
            let _ = write!(
                h,
                "<p data-flexible-native-job=\"{}\">Run {} · {} · {} states saved</p>",
                escape(j["run_id"].as_str().unwrap_or("")),
                escape(j["run_id"].as_str().unwrap_or("")),
                escape(j["status"].as_str().unwrap_or("")),
                j["completed_states"].as_array().map_or(0, Vec::len)
            );
        }
    }
    for j in &s.native_history {
        if j["project"]["model"] == s.model.key() {
            let id = j["run_id"].as_str().unwrap_or("");
            let _ = write!(
                h,
                "<button data-action=\"flexible-native-open-{id}\" {}>Open {} · {}</button>",
                if blocked || busy { "disabled" } else { "" },
                escape(id),
                escape(j["status"].as_str().unwrap_or(""))
            );
        }
    }
    h.push_str("</section>");
    h
}
