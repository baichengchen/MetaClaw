//! Pure immutable request/result ownership for the original amplifier API.
use super::{Session, ViewState, core, resolve_layout, text, validate_project};
use crate::model::{Result, same_data};
use metaclaw_amplifier::contract;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

pub fn request_id(s: &str) -> bool {
    s.len() == 32
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Owner {
    pub base: String,
    pub namespace: String,
}
impl Owner {
    pub fn validate(&self) -> Result<()> {
        let base = self
            .base
            .strip_prefix("http://")
            .or_else(|| self.base.strip_prefix("https://"))
            .ok_or("Amplifier owner must be an exact loopback origin")?;
        let host = base
            .strip_prefix("127.0.0.1")
            .or_else(|| base.strip_prefix("localhost"))
            .or_else(|| base.strip_prefix("[::1]"))
            .ok_or("Amplifier owner must be an exact loopback origin")?;
        if (!host.is_empty()
            && host
                .strip_prefix(':')
                .and_then(|p| p.parse::<u16>().ok())
                .is_none_or(|p| p == 0))
            || !request_id(&self.namespace)
        {
            return Err("Invalid amplifier runtime owner".into());
        }
        Ok(())
    }
}
pub fn capabilities(v: &Value) -> Result<&str> {
    if v["schema"] != "metaclaw.amplifier-capabilities/1"
        || v["supports_client_request_id"] != true
        || v["supports_exact_input"] != true
        || v["resource_execution"] != "owned_windows_job_process"
        || v["hard_process_memory_limit"] != true
        || v["external_solver"] != "ngspice"
        || !request_id(text(&v["namespace_id"]))
    {
        return Err("Runtime lacks the owned amplifier request/input contract".into());
    }
    Ok(text(&v["namespace_id"]))
}
pub fn job(v: &Value) -> Result<()> {
    if !contract::run_id(text(&v["run_id"]))
        || !contract::run_id(text(&v["input_id"]))
        || ![
            "queued",
            "running",
            "cancelling",
            "succeeded",
            "failed",
            "cancelled",
            "interrupted",
        ]
        .contains(&text(&v["status"]))
        || v["project_revision"].as_u64().is_none_or(|n| n == 0)
    {
        return Err("Invalid amplifier job identity or status".into());
    }
    Ok(())
}
pub fn active(v: &Value) -> bool {
    ["queued", "running", "cancelling"].contains(&text(&v["status"]))
}
pub fn artifact(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 128
        && !name.starts_with('.')
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Submission {
    pub client_request_id: String,
    pub project: Value,
}
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Remote {
    pub owner: Option<Owner>,
    pub submission: Option<Submission>,
    pub job: Option<Value>,
    pub input: Option<Value>,
    pub result: Option<Value>,
    pub result_view: ViewState,
    pub displaying_result: bool,
    #[serde(skip)]
    pub result_layout: Value,
}
impl Remote {
    pub fn validate(&self) -> Result<()> {
        if let Some(o) = &self.owner {
            o.validate()?;
        }
        if (self.submission.is_some() || self.job.is_some() || self.result.is_some())
            && self.owner.is_none()
        {
            return Err("Saved amplifier evidence has no runtime owner".into());
        }
        if let Some(s) = &self.submission {
            if !request_id(&s.client_request_id) {
                return Err("Invalid saved amplifier request ID".into());
            }
            validate_project(&s.project)?;
        }
        match (&self.job, &self.input) {
            (Some(j), Some(i)) => {
                job(j)?;
                validate_project(i)?;
                if j["project_revision"] != i["revision"] {
                    return Err("Saved amplifier job revision differs from input".into());
                }
            }
            (None, None) => {}
            _ => return Err("Saved amplifier job lacks exact input".into()),
        }
        if let Some(r) = &self.result {
            contract::validate_result(r, &r["project"], text(&r["run_id"]), text(&r["input_id"]))?;
            if r["artifacts"].as_object().unwrap().len() > 128
                || r["artifacts"].as_object().unwrap().iter().any(|(name, v)| {
                    !artifact(name)
                        || v["path"] != *name
                        || v["bytes"].as_u64().is_none_or(|n| n > 128 << 20)
                })
            {
                return Err("Invalid recorded amplifier artifact roster".into());
            }
        } else if self.displaying_result {
            return Err("Recorded amplifier pane has no admitted result".into());
        }
        self.result_view.validate(core())
    }
}
impl Session {
    pub fn runtime_locked(&self) -> bool {
        self.remote.submission.is_some() || self.work.job_reference.is_some()
    }
    pub fn bind_runtime(&mut self, base: &str, caps: &Value) -> Result<()> {
        let owner = Owner {
            base: base.into(),
            namespace: capabilities(caps)?.into(),
        };
        owner.validate()?;
        if self.remote.owner.as_ref().is_some_and(|o| *o != owner) {
            return Err("Runtime namespace differs from this saved amplifier workspace; original ownership retained".into());
        }
        self.remote.owner = Some(owner);
        Ok(())
    }
    pub fn begin_run(&mut self, id: &str) -> Result<Value> {
        if self.runtime_locked() || !self.pending.is_empty() {
            return Err(
                "Reconcile the saved job and apply or discard pending text before a fresh run"
                    .into(),
            );
        }
        self.remote
            .owner
            .as_ref()
            .ok_or("Check amplifier service first")?
            .validate()?;
        if !request_id(id) {
            return Err("Invalid fresh amplifier request ID".into());
        }
        validate_project(&self.work.project)?;
        self.remote.submission = Some(Submission {
            client_request_id: id.into(),
            project: self.work.project.clone(),
        });
        self.remote.job = None;
        self.remote.input = None;
        self.request()
    }
    pub fn request(&self) -> Result<Value> {
        let s = self
            .remote
            .submission
            .as_ref()
            .ok_or("No saved amplifier request")?;
        Ok(json!({"client_request_id":s.client_request_id,"project":s.project}))
    }
    pub fn accept_job(&mut self, j: Value, input: &Value) -> Result<()> {
        job(&j)?;
        let owner = self
            .remote
            .owner
            .as_ref()
            .ok_or("Missing amplifier runtime owner")?;
        if input["run_id"] != j["run_id"]
            || input["input_id"] != j["input_id"]
            || input["project"]["revision"] != j["project_revision"]
            || (!j["namespace_id"].is_null() && j["namespace_id"] != owner.namespace)
            || (!input["namespace_id"].is_null() && input["namespace_id"] != owner.namespace)
        {
            return Err("Amplifier status and exact input owner differ".into());
        }
        validate_project(&input["project"])?;
        if let Some(s) = &self.remote.submission
            && (j["client_request_id"] != s.client_request_id
                || input["client_request_id"] != s.client_request_id
                || j["namespace_id"] != owner.namespace
                || input["namespace_id"] != owner.namespace
                || !same_data(&s.project, &input["project"]))
        {
            return Err(
                "Amplifier reply differs from durable pending request; original retained".into(),
            );
        }
        if let Some(r) = &self.work.job_reference
            && (j["run_id"] != r.run_id || j["input_id"] != r.input_id)
        {
            return Err("Saved amplifier job reference differs from runtime input".into());
        }
        let unresolved = active(&j)
            || j["cleanup_verified"] == false
            || (j["client_request_id"].is_string() && j["cleanup_verified"] != true);
        self.work.job_reference = if unresolved {
            Some(super::RunReference {
                run_id: text(&j["run_id"]).into(),
                input_id: text(&j["input_id"]).into(),
            })
        } else {
            None
        };
        if !unresolved {
            self.remote.submission = None;
        }
        self.remote.input = Some(input["project"].clone());
        self.remote.job = Some(j);
        Ok(())
    }
    pub fn admit_result(&mut self, result: Value) -> Result<()> {
        let j = self
            .remote
            .job
            .as_ref()
            .ok_or("Read recorded amplifier job first")?;
        if j["status"] != "succeeded" || j["cleanup_verified"] == false {
            return Err("Amplifier job has no admitted completed result".into());
        }
        let input = self
            .remote
            .input
            .as_ref()
            .ok_or("Read exact amplifier input first")?;
        contract::validate_result(&result, input, text(&j["run_id"]), text(&j["input_id"]))?;
        let layout = resolve_layout(input)?;
        let mut next = self.remote.clone();
        next.result = Some(result.clone());
        next.result_layout = layout;
        next.displaying_result = true;
        if self.remote.result.is_none() {
            next.result_view = ViewState::initial(core());
        }
        next.validate()?;
        self.remote = next;
        self.work.result_reference = Some(super::RunReference {
            run_id: text(&result["run_id"]).into(),
            input_id: text(&result["input_id"]).into(),
        });
        Ok(())
    }
}
