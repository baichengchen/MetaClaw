//! New scene command keeps complete physical input; legacy loss-anchor commands
//! cannot represent these constant-loss scenes and are never silently converted.
use crate::{Result, budget::Budget, scoring::Objective};
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const SCHEMA: &str = "metaclaw.scene-discovery-command/1";
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Search {
    pub beam_width: u32,
    pub max_rounds: u32,
    pub max_experiments_per_parent: u32,
    pub max_prompt_experiments: u32,
    pub stagnant_rounds: u32,
    pub stop_when_targets_met: bool,
}
impl Default for Search {
    fn default() -> Self {
        Self {
            beam_width: 2,
            max_rounds: 64,
            max_experiments_per_parent: 4096,
            max_prompt_experiments: 24,
            stagnant_rounds: 8,
            stop_when_targets_met: true,
        }
    }
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Model {
    /// Exact configured runtime model; the runtime must report its admitted identity.
    pub name: String,
    pub master_seed: u32,
    pub repair_attempts: u32,
    pub unavailable_policy: String,
    #[serde(default = "default_invalid_reply_policy")]
    pub invalid_reply_policy: String,
}
fn default_invalid_reply_policy() -> String {
    "deterministic_fallback".into()
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Command {
    pub schema: String,
    pub preset_id: String,
    pub goal_text: String,
    pub input: Value,
    pub objective: Objective,
    pub budget: Budget,
    pub search: Search,
    pub model: Model,
}
impl Command {
    /// Structural review only. Physical catalogue, solver readiness and configured
    /// model identity must be admitted separately by the runtime before starting.
    pub fn validate(&self) -> Result<()> {
        if self.schema != SCHEMA
            || self.preset_id != "metamaterial-antenna"
            || self.goal_text.trim().is_empty()
            || self.goal_text.chars().count() > 4000
        {
            return Err(
                "A Metamaterial scene discovery command and 1..4000 character goal are required"
                    .into(),
            );
        }
        let input = self
            .input
            .as_object()
            .ok_or("Exact solver input must be an object")?;
        if input.len() != 4
            || input.get("solver").and_then(Value::as_str) != Some("harp_v1")
            || !["scene", "candidate", "settings"]
                .iter()
                .all(|k| input.get(*k).is_some_and(Value::is_object))
            || serde_json::to_vec(input).map_err(|e| e.to_string())?.len() > 4 * 1024 * 1024
        {
            return Err(
                "Exact scene/candidate/settings and HARP solver required, bounded at 4 MiB".into(),
            );
        }
        self.objective.validate()?;
        self.budget.validate()?;
        if self.budget.max_model_calls == 0
            || self.model.name.trim().is_empty()
            || self.model.name.chars().count() > 128
            || self.model.master_seed > 2_147_483_647
            || self.model.repair_attempts > 1
            || self.model.unavailable_policy != "stop"
            || !["stop", "deterministic_fallback"]
                .contains(&self.model.invalid_reply_policy.as_str())
        {
            return Err("Explicit configured model, bounded seed and stop-on-unavailable policy required; no silent fallback".into());
        }
        let s = &self.search;
        if !(1..=4).contains(&s.beam_width)
            || !(1..=4096).contains(&s.max_rounds)
            || !(1..=4096).contains(&s.max_experiments_per_parent)
            || !(8..=64).contains(&s.max_prompt_experiments)
            || !(1..=4096).contains(&s.stagnant_rounds)
        {
            return Err("Search bounds exceed the canonical bounded campaign contract".into());
        }
        Ok(())
    }
}
