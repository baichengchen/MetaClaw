//! Original array source API, bound to one explicit browser-owner namespace.
use super::{Result, State};
use serde::Deserialize;
use serde_json::{Value, json};
use std::path::PathBuf;

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub root: PathBuf,
    /// Omission binds this namespace to this runtime's local origin.
    #[serde(default)]
    pub browser_origin: Option<String>,
}

impl State {
    pub(super) fn rfic_api(&mut self, path: &str, post: bool, request: Value) -> Result<Value> {
        if post && path.ends_with("/beam-evaluations") && self.external_compute_busy("rfic") {
            return Err("another compute owner is active or unfenced".into());
        }
        let tail = path
            .strip_prefix("/api/rfic/array4x4/")
            .ok_or("unsupported RFIC route")?;
        if tail == "readiness" && !post && self.rfic.is_none() {
            return Ok(
                json!({"schema":"metahz.rfic-array-readiness/1","ready":false,"reason":"No RFIC owner namespace configured","physical_rf_qualified":false,"designs":[],"edit_operations":[]}),
            );
        }
        let service = self
            .rfic
            .as_mut()
            .ok_or("RFIC owner namespace is not configured")?;
        if tail == "readiness" && !post {
            return Ok(service.readiness());
        }
        if tail == "capabilities" && !post {
            return Ok(service.capabilities());
        }
        if tail == "jobs" && !post { return Ok(service.beam_history()?); }
        if let Some(key) = tail.strip_prefix("requests/") {
            if post || key.is_empty() || key.contains('/') { return Err("invalid RFIC request lookup".into()); }
            return Ok(service.beam_request(key)?);
        }
        if let Some(job) = tail.strip_prefix("jobs/") {
            let (id, action) = job.split_once('/').unwrap_or((job, ""));
            return match (post,action) {
                (false, "") => Ok(service.beam_job(id)?),
                (false, "input") => Ok(service.beam_input(id)?),
                (false, "result") => Ok(service.beam_result(id)?),
                (false, "artifacts") => Ok(service.beam_artifacts(id)?),
                (true, "cancel") => Ok(service.cancel_beam(id)?),
                _ => Err("unsupported RFIC analytical job route".into()),
            };
        }
        let tail = tail
            .strip_prefix("designs/")
            .ok_or("unsupported RFIC source route")?;
        let (design, action) = tail.split_once('/').unwrap_or((tail, ""));
        let project = crate::rfic_service::canonical_project_id(design)?;
        match (post, action) {
            (false, "") => Ok(service.design(project, None)?),
            (false, "bundle") => Ok(service.bundle(project)?),
            (true, "transactions") => Ok(service.transact(project, &request)?),
            (true, "beam-evaluations") => Ok(service.submit_beam(design, &request)?),
            (false, "results") => Ok(service.beam_results(design)?),
            (false, action) if action.starts_with("revisions/") => {
                let revision = action.strip_prefix("revisions/").unwrap_or_default();
                if revision.is_empty() || revision.contains('/') {
                    return Err("invalid RFIC revision owner".into());
                }
                Ok(service.design(project, Some(revision))?)
            }
            _ => Err("RFIC source route or method is not implemented".into()),
        }
    }
    pub(super) fn rfic_artifact(&self, path: &str) -> Result<Option<(String,Vec<u8>)>> {
        let Some(tail)=path.strip_prefix("/api/rfic/array4x4/jobs/") else { return Ok(None); };
        let Some((id,name))=tail.split_once("/artifacts/") else { return Ok(None); };
        let service=self.rfic.as_ref().ok_or("RFIC owner namespace is not configured")?;
        let (bytes,_)=service.beam_artifact(id,name)?;
        Ok(Some((name.into(),bytes)))
    }
    pub(super) fn close_rfic(&mut self) -> Result<Option<Value>> {
        self.rfic
            .as_mut()
            .map(|s| s.close_owned().map_err(Into::into))
            .transpose()
    }
}
