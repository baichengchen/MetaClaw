//! Exact source-transaction ownership. No solver authority is granted here.
use super::{Work, text};
use crate::model::Result;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Submission {
    pub base: String,
    pub origin: String,
    pub namespace_id: String,
    pub request: Value,
}
fn namespace(id: &str) -> bool {
    id.len() == 32
        && id
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}
pub fn capability(caps: &Value) -> Result<()> {
    if caps["schema"] != "metaclaw.rust-rfic-source-capabilities/1"
        || caps["available"] != true
        || caps["idempotency_supported"] != true
        || caps["expected_revision_required"] != true
        || caps["solver_available"] != false
        || !namespace(text(&caps["namespace_id"]))
    {
        return Err(
            "The paired runtime has not admitted canonical array source transactions".into(),
        );
    }
    Ok(())
}
impl Work {
    pub fn editable(&self) -> Result<()> {
        if self.submission.is_some() {
            return Err("Read the pending transaction or retry its original saved request before changing this design".into());
        }
        Ok(())
    }
    pub fn begin(&mut self, base: &str, origin: &str, key: &str) -> Result<()> {
        self.begin_request(base, origin, key, false)
    }
    pub fn word_request(&self, key: &str) -> Result<Value> {
        if key.is_empty()
            || key.len() > 120
            || self.bits.len() != 16
            || self.bits.iter().any(|b| *b > 1)
        {
            return Err(
                "A stored word requires sixteen bits and a bounded request identity".into(),
            );
        }
        if json!(self.bits) == self.project()["operating_state"]["phase_bits"] {
            return Err("The requested word already equals the recorded operating state".into());
        }
        Ok(
            json!({"expected_revision_id":self.revision(),"expected_state_revision":self.project()["operating_state"]["state_revision"],"idempotency_key":key,"operations":[{"op":"set_phase_bits","bits":self.bits}]}),
        )
    }
    pub fn begin_word(&mut self, base: &str, origin: &str, key: &str) -> Result<()> {
        self.begin_request(base, origin, key, true)
    }
    fn begin_request(&mut self, base: &str, origin: &str, key: &str, word: bool) -> Result<()> {
        self.editable()?;
        if self.remote_base.as_deref() != Some(base) {
            return Err(
                "Check the canonical service against this exact recorded bundle first".into(),
            );
        }
        let request = if word {
            self.word_request(key)?
        } else {
            self.transaction(key)?
        };
        let namespace_id = self
            .remote_namespace
            .clone()
            .ok_or("Check the durable source namespace first")?;
        if !word {
            self.request_key = Some(key.into());
        }
        self.submission = Some(Submission {
            base: base.into(),
            origin: origin.into(),
            namespace_id,
            request,
        });
        Ok(())
    }
    pub fn validate_submission(&self) -> Result<()> {
        if self
            .remote_namespace
            .as_ref()
            .is_some_and(|id| !namespace(id))
        {
            return Err("Invalid retained array source namespace".into());
        }
        if let Some(base) = &self.remote_base
            && (base.is_empty() || base.len() > 512)
        {
            return Err("Invalid saved array runtime owner".into());
        }
        if let Some(s) = &self.submission {
            let expected = if s.request.get("expected_state_revision").is_some() {
                self.word_request(text(&s.request["idempotency_key"]))?
            } else {
                self.transaction(
                    self.request_key
                        .as_deref()
                        .ok_or("Missing array request identity")?,
                )?
            };
            if Some(s.base.as_str()) != self.remote_base.as_deref()
                || Some(s.namespace_id.as_str()) != self.remote_namespace.as_deref()
                || !namespace(&s.namespace_id)
                || s.origin.is_empty()
                || s.origin.len() > 512
                || s.request != expected
            {
                return Err(
                    "Saved array transaction differs from its original draft or owner".into(),
                );
            }
        }
        Ok(())
    }
    pub fn same_owner(&self, other: &Work) -> Result<()> {
        if self.id() != other.id()
            || self.project()["project_id"] != other.project()["project_id"]
            || self.project()["architecture"] != other.project()["architecture"]
        {
            return Err("Runtime bundle belongs to another array project".into());
        }
        Ok(())
    }
    pub fn bind(&mut self, base: &str, namespace_id: &str, raw: &str) -> Result<()> {
        if !namespace(namespace_id)
            || self
                .submission
                .as_ref()
                .is_some_and(|s| s.namespace_id != namespace_id)
        {
            return Err("Runtime source namespace differs from the saved transaction".into());
        }
        let remote = Work::open(raw)?;
        self.same_owner(&remote)?;
        if remote.bundle != self.bundle {
            return Err("Runtime revision or bundle differs. Keep/export your draft, then explicitly load the current runtime revision".into());
        }
        self.remote_base = Some(base.into());
        self.remote_namespace = Some(namespace_id.into());
        Ok(())
    }
    pub fn adopt_current(&mut self, base: &str, namespace_id: &str, raw: &str) -> Result<()> {
        self.editable()?;
        if !namespace(namespace_id) {
            return Err("Invalid runtime source namespace".into());
        }
        if self.draft.is_some() || !self.pending.is_empty() {
            return Err("Export or explicitly discard this design's drafts before loading a runtime revision".into());
        }
        let next = Work::open(raw)?;
        self.same_owner(&next)?;
        self.adopt_view(next, base, namespace_id);
        Ok(())
    }
    fn adopt_view(&mut self, mut next: Work, base: &str, namespace_id: &str) {
        if next.entity(&self.selected).is_some() {
            next.selected = self.selected.clone();
        }
        next.hidden_layers = self.hidden_layers.clone();
        next.bits = self.bits.clone();
        next.beam = self.beam.clone();
        next.pending = self.pending.clone();
        next.remote_base = Some(base.into());
        next.remote_namespace = Some(namespace_id.into());
        *self = next;
    }
    pub fn reconcile(
        &mut self,
        base: &str,
        origin: &str,
        namespace_id: &str,
        raw: &str,
    ) -> Result<()> {
        let saved = self
            .submission
            .as_ref()
            .ok_or("No saved array transaction")?;
        if saved.base != base || saved.origin != origin || saved.namespace_id != namespace_id {
            return Err(
                "Reconnect the exact browser and runtime owners of this transaction".into(),
            );
        }
        let next = Work::open(raw)?;
        self.same_owner(&next)?;
        let key = text(&saved.request["idempotency_key"]);
        let entry = next.project()["idempotency"].get(key).ok_or("This exact transaction is not in the runtime journal. Acceptance remains unknown; the saved request is retained")?;
        let word = saved.request.get("expected_state_revision").is_some();
        if entry["scope"] != if word { "operating_state" } else { "design" }
            || entry["operations"] != saved.request["operations"]
        {
            return Err(
                "Runtime request identity belongs to different operations; saved draft retained"
                    .into(),
            );
        }
        if word {
            let expected = saved.request["expected_state_revision"]
                .as_u64()
                .and_then(|v| v.checked_add(1))
                .ok_or("Invalid expected operating-state revision")?;
            if entry["result_revision_id"] != saved.request["expected_revision_id"]
                || entry["result_state_revision"] != expected
                || next.project()["operating_state"]["state_revision"]
                    .as_u64()
                    .is_none_or(|v| v < expected)
            {
                return Err(
                    "Stored word is not bound to its original design and operating-state revisions"
                        .into(),
                );
            }
            if self.draft.is_some() && next.revision() != self.revision() {
                return Err("The word committed, but another design revision now conflicts with the retained draft. Export the original draft; automatic rebasing is unavailable".into());
            }
            let draft = self.draft.clone();
            let request_key = self.request_key.clone();
            self.adopt_view(next, base, namespace_id);
            self.draft = draft;
            self.request_key = request_key;
            return Ok(());
        }
        let history = next.project()["history"]
            .as_array()
            .ok_or("Missing canonical history")?;
        if !history.iter().any(|h| {
            h["idempotency_key"] == key
                && h["parent_revision_id"] == saved.request["expected_revision_id"]
                && h["operations"] == saved.request["operations"]
                && h["design_revision_id"] == entry["result_revision_id"]
        }) {
            return Err(
                "Committed transaction is not bound to its original expected revision".into(),
            );
        }
        self.adopt_view(next, base, namespace_id);
        Ok(())
    }
    /// Explicit recovery choice for an acknowledged word whose later canonical
    /// geometry conflicts with the retained design draft. Readback still proves
    /// the exact word owner before any draft is discarded.
    pub fn reconcile_word_discard_draft(
        &mut self,
        base: &str,
        origin: &str,
        namespace_id: &str,
        raw: &str,
    ) -> Result<()> {
        if !self
            .submission
            .as_ref()
            .is_some_and(|s| s.request.get("expected_state_revision").is_some())
        {
            return Err("Only a saved operating-word request supports this recovery choice".into());
        }
        let mut next = self.clone();
        next.draft = None;
        next.request_key = None;
        next.pending.clear();
        next.reconcile(base, origin, namespace_id, raw)?;
        *self = next;
        Ok(())
    }
    pub fn refusal(&mut self, reply: &Value) -> Result<String> {
        let saved = self
            .submission
            .as_ref()
            .ok_or("No saved array transaction")?;
        if reply["schema"] != "metahz.rfdesign-transaction-result/v1"
            || !["conflict", "rejected"].contains(&text(&reply["status"]))
            || reply["expected_revision_id"] != saved.request["expected_revision_id"]
            || !reply["project"].is_null()
        {
            return Err("Unbound transaction reply; original pending request retained".into());
        }
        let details = reply["issues"]
            .as_array()
            .map(|items| {
                items
                    .iter()
                    .map(|v| format!("{}: {}", text(&v["field_path"]), text(&v["message"])))
                    .collect::<Vec<_>>()
                    .join("; ")
            })
            .unwrap_or_default();
        self.submission = None;
        self.remote_base = None;
        self.remote_namespace = None;
        Ok(format!(
            "Runtime {} the transaction. {details} Draft retained; check the current revision before applying again.",
            text(&reply["status"])
        ))
    }
}
