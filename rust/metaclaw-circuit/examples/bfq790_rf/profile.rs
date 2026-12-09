//! Opt-in exact-call instrumentation. No memoization and no changed evaluation.
use super::*;
use std::collections::BTreeMap;
use std::time::Instant;
#[derive(Default, Serialize)]
pub struct Hook {
    calls: u64,
    wall_s: f64,
    failed_calls: u64,
}
#[derive(Default, Serialize)]
pub struct OperationProfile {
    hooks_by_last_admission: BTreeMap<String, BTreeMap<String, Hook>>,
    admission_contexts: BTreeMap<String, Value>,
    exact_state_repeated_qf_j_queries: u64,
    exact_state_mixed_hook_repeats: u64,
    #[serde(skip)]
    context: String,
    #[serde(skip)]
    last_states: Vec<(Vec<f64>, u8)>,
}
impl OperationProfile {
    pub(super) fn diagnostic_contexts(&self) -> impl Iterator<Item = (&str, &Value)> {
        self.admission_contexts
            .iter()
            .map(|(key, value)| (key.as_str(), value))
    }
    pub(super) fn diagnostic_hooks(&self) -> impl Iterator<Item = (&str, &BTreeMap<String, Hook>)> {
        self.hooks_by_last_admission
            .iter()
            .map(|(key, value)| (key.as_str(), value))
    }
    pub(super) fn diagnostic_repeats(&self) -> (u64, u64) {
        (
            self.exact_state_repeated_qf_j_queries,
            self.exact_state_mixed_hook_repeats,
        )
    }
    pub fn last_admission_context(&self) -> Option<&Value> {
        self.admission_contexts.get(&self.context)
    }
    pub fn context(&mut self, value: Value) {
        let key = value.to_string();
        self.admission_contexts.insert(key.clone(), value);
        self.context = key;
        self.last_states.clear();
    }
    pub fn record(&mut self, name: &str, state: Option<&[f64]>, start: Instant, failed: bool) {
        let h = self
            .hooks_by_last_admission
            .entry(self.context.clone())
            .or_default()
            .entry(name.into())
            .or_default();
        h.calls += 1;
        h.wall_s += start.elapsed().as_secs_f64();
        h.failed_calls += u64::from(failed);
        let bit = match name {
            "charge" => 1,
            "current" => 2,
            "analytic_jacobian" => 4,
            _ => 0,
        };
        if let Some(x) = state.filter(|_| bit != 0) {
            if let Some(i) = self.last_states.iter().position(|(old, _)| old == x) {
                let (v, mask) = self.last_states.remove(i);
                self.exact_state_repeated_qf_j_queries += 1;
                if mask & !bit != 0 {
                    self.exact_state_mixed_hook_repeats += 1;
                }
                self.last_states.push((v, mask | bit));
            } else {
                if self.last_states.len() == 4 {
                    self.last_states.remove(0);
                }
                self.last_states.push((x.to_vec(), bit));
            }
        }
    }
}
