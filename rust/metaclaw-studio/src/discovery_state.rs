//! Browser-persisted campaign ownership. Exact input confirmation is required
//! before accepting a run after transport loss; no function here dispatches work.
use crate::model::{self, Result, Workspace, same_data};
use metaclaw_ado::command::Command;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Saved {
    pub schema: String,
    pub id: String,
    pub base: String,
    pub generation: u64,
    pub command: Command,
    pub unknown: bool,
    pub summary: Option<Value>,
    /// None follows the current incumbent; a pin names an exact evaluated
    /// candidate in this discovery, never another job or preset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected_candidate: Option<String>,
}
fn id(value: &str) -> bool {
    value.len() == 32
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}
pub fn validate_run_id(value: &str) -> Result<()> {
    if id(value) {
        Ok(())
    } else {
        Err("Discovery run ID requires 32 lowercase hexadecimal characters".into())
    }
}
fn state(v: &Value) -> Result<&str> {
    v["status"]
        .as_str()
        .filter(|s| {
            [
                "running",
                "interrupted",
                "completed",
                "stopped",
                "failed",
                "manual_reconciliation",
                "cleanup_failed",
                "durability_failed",
            ]
            .contains(s)
        })
        .ok_or("Unknown discovery state".into())
}
impl Saved {
    /// Read-only adoption of a user-selected runtime history entry. This never
    /// replaces the current physical draft with a saved command.
    pub fn from_history(
        run: &str,
        base: String,
        generation: u64,
        workspace: &Workspace,
        history: &Value,
        input: &Value,
        status: &Value,
    ) -> Result<Self> {
        validate_run_id(run)?;
        if history["schema"] != "metaclaw.rust-ado-history/1"
            || history["new_evaluations_started"] != 0
        {
            return Err("Unsupported read-only discovery history".into());
        }
        let rows = history["runs"]
            .as_array()
            .filter(|rows| rows.len() <= 4096)
            .ok_or("Discovery history is absent or oversized")?;
        let mut ids = std::collections::BTreeSet::new();
        for row in rows {
            let row_id = row["id"]
                .as_str()
                .ok_or("Discovery history run ID absent")?;
            validate_run_id(row_id)?;
            state(row)?;
            if !ids.insert(row_id) {
                return Err("Discovery history repeats a run ID".into());
            }
        }
        if !ids.contains(run) {
            return Err("Selected discovery is absent from this runtime's history".into());
        }
        let command: Command = serde_json::from_value(input["command"].clone())
            .map_err(|_| "Saved discovery command is invalid")?;
        if workspace.scene["id"] != crate::antenna_presets::METAMATERIAL
            || !same_data(&workspace.request()?, &command.input)
        {
            return Err("Saved discovery scene, candidate or settings differ from the current Metamaterial draft; draft and owner retained".into());
        }
        let mut saved = Self::new(run.into(), base, generation, command)?;
        saved.accept(input, status)?;
        Ok(saved)
    }
    pub fn new(id: String, base: String, generation: u64, command: Command) -> Result<Self> {
        let saved = Self {
            schema: "metaclaw.rust-ado-browser/1".into(),
            id,
            base,
            generation,
            command,
            unknown: true,
            summary: None,
            selected_candidate: None,
        };
        saved.validate(generation)?;
        Ok(saved)
    }
    pub fn validate(&self, generation: u64) -> Result<()> {
        if self.schema != "metaclaw.rust-ado-browser/1"
            || !id(&self.id)
            || self.generation != generation
            || self.base.len() > 256
            || ![
                "http://localhost:",
                "http://127.0.0.1:",
                "http://[::1]:",
                "https://localhost:",
                "https://127.0.0.1:",
                "https://[::1]:",
            ]
            .iter()
            .any(|p| {
                self.base
                    .strip_prefix(p)
                    .is_some_and(|port| port.parse::<u16>().is_ok_and(|p| p > 0))
            })
        {
            return Err(
                "Saved discovery identity, runtime origin or preset generation differs".into(),
            );
        }
        self.command.validate()?;
        if let Some(summary) = &self.summary {
            self.validate_status(summary)?;
            if self.selected_candidate.is_some() {
                self.selected_native()?;
            }
        } else if self.selected_candidate.is_some() {
            return Err("Candidate pin has no admitted discovery summary".into());
        }
        Ok(())
    }
    pub fn active(&self) -> bool {
        self.unknown
            || self.summary.as_ref().is_none_or(|v| {
                !["completed", "stopped", "failed"].contains(&v["status"].as_str().unwrap_or(""))
            })
    }
    pub fn exact_input(&self, input: &Value) -> Result<()> {
        if input.as_object().is_none_or(|m| m.len() != 2)
            || input["id"] != self.id
            || !same_data(
                &input["command"],
                &serde_json::to_value(&self.command).map_err(|e| e.to_string())?,
            )
        {
            return Err("Runtime discovery input differs from the saved command and request ID; ownership remains unresolved".into());
        }
        Ok(())
    }
    fn validate_status(&self, v: &Value) -> Result<()> {
        if v["schema"] != "metaclaw.rust-ado-run/1" || v["id"] != self.id {
            return Err("Discovery response belongs to another run".into());
        }
        state(v)?;
        if v["qualification"] != "not_performed"
            || v["field_selection"] != "no_parent_regional_field_evidence"
        {
            return Err("Unsupported discovery qualification or evidence contract".into());
        }
        let candidates = v["candidates"]
            .as_array()
            .filter(|a| a.len() <= 4097)
            .ok_or("Discovery candidates absent or oversized")?;
        let mut ids = std::collections::BTreeSet::new();
        for c in candidates {
            let candidate = c["id"]
                .as_str()
                .filter(|s| model::identifier(s))
                .ok_or("Discovery candidate identity absent")?;
            if !ids.insert(candidate)
                || c["conductor_ids"].as_array().is_none_or(|a| {
                    a.len() > 10000
                        || a.iter()
                            .any(|s| s.as_str().is_none_or(|s| !model::identifier(s)))
                })
            {
                return Err("Discovery candidate selection is invalid".into());
            }
            if !c["handle"].is_null() && c["handle"]["job_id"].as_str().is_none_or(|s| !id(s)) {
                return Err("Discovery native owner invalid".into());
            }
        }
        if v["beam"].as_array().is_none_or(|a| {
            a.len() > 256
                || a.iter()
                    .any(|s| s.as_str().is_none_or(|s| !ids.contains(s)))
        }) {
            return Err("Discovery selected candidate is absent".into());
        }
        Ok(())
    }
    pub fn accept(&mut self, input: &Value, status: &Value) -> Result<()> {
        self.exact_input(input)?;
        self.validate_status(status)?;
        let mut summary = serde_json::Map::new();
        for key in [
            "schema",
            "id",
            "status",
            "phase",
            "budget",
            "candidates",
            "beam",
            "reason",
            "round",
            "qualification",
            "field_selection",
            "cleanup",
        ] {
            summary.insert(key.into(), status[key].clone());
        }
        // Full model prompts and replies remain in the durable runtime journal.
        summary.insert(
            "model_selections".into(),
            json!(
                status["decisions"]
                    .as_array()
                    .map_or(0, |d| d.iter().filter(|d| d["accepted"] == true).count())
            ),
        );
        summary.insert(
            "fallbacks".into(),
            json!(status["decisions"].as_array().map_or(0, |d| {
                d.iter()
                    .filter(|d| d.get("deterministic_fallback").is_some())
                    .count()
            })),
        );
        let mut next = self.clone();
        next.summary = Some(Value::Object(summary));
        next.unknown = false;
        if next.selected_candidate.is_some() {
            next.selected_native()?;
        }
        *self = next;
        Ok(())
    }
    pub fn selected_native(&self) -> Result<(String, Value)> {
        if self.unknown {
            return Err("Read exact saved discovery input before opening a result".into());
        }
        let s = self
            .summary
            .as_ref()
            .ok_or("Refresh the saved discovery first")?;
        let selected = self
            .selected_candidate
            .as_deref()
            .or_else(|| {
                s["beam"]
                    .as_array()
                    .and_then(|a| a.first())
                    .and_then(Value::as_str)
            })
            .ok_or("No measured candidate selected yet")?;
        let c = s["candidates"]
            .as_array()
            .and_then(|a| a.iter().find(|c| c["id"] == selected))
            .ok_or("Selected candidate absent")?;
        if c["status"] != "evaluated" || c["score"].is_null() {
            return Err("Selected candidate has no measured result".into());
        }
        let owner = c["handle"]["job_id"]
            .as_str()
            .filter(|s| id(s))
            .ok_or("Selected candidate native owner absent")?;
        let mut request = self.command.input.clone();
        request["candidate"] = json!({"id":c["id"],"conductor_ids":c["conductor_ids"]});
        Ok((owner.into(), request))
    }
    pub fn select(&mut self, candidate: Option<&str>) -> Result<()> {
        let mut next = self.clone();
        next.selected_candidate = candidate.map(str::to_owned);
        next.selected_native()?;
        self.selected_candidate = next.selected_candidate;
        Ok(())
    }
    pub fn attach(&self, workspace: &mut Workspace, job: Value) -> Result<()> {
        if !same_data(&workspace.request()?, &self.command.input) {
            return Err("Current draft differs from this discovery's exact input; recorded result remains with its owner".into());
        }
        let (owner, request) = self.selected_native()?;
        model::validate_job(&job, Some(&request), Some(&owner))?;
        if job["status"] != "succeeded" {
            return Err("Discovery selected native job is not successful".into());
        }
        workspace.job = Some(job);
        workspace.submitted = Some(request);
        workspace.unknown_submission = false;
        Ok(())
    }
}
