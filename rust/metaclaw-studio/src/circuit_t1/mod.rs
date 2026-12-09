//! Original paired circuit-study workspace and durable browser ownership.
//! Circuit values and scores come only from admitted runtime documents.
pub mod contract;
pub mod view;
use crate::model::Result;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeSet;
pub const API: &str = "/api/rfic/circuit-t1";
pub const STORAGE: &str = "rfic-circuit-t1";
pub const WORK_SCHEMA: &str = "metahz.rfic-circuit-t1-work/1";
pub const STUDY: &str = "rfic-circuit-t1-ado";
pub fn text(v: &Value) -> &str {
    v.as_str().unwrap_or("")
}
pub fn hex(s: &str, n: usize) -> bool {
    s.len() == n
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}
pub fn model(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 128
        && s.as_bytes()[0].is_ascii_alphanumeric()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._:/-".contains(&b))
}
pub fn pair_id(s: &str) -> bool {
    let Some(s) = s.strip_prefix("t1pair_") else {
        return false;
    };
    let b = s.as_bytes();
    b.len() == 25
        && b[8] == b't'
        && b[18] == b'_'
        && b[..8].iter().chain(&b[9..18]).all(u8::is_ascii_digit)
        && hex(&s[19..], 6)
}
pub const OPERATIONS: [&str; 6] = ["init", "smoke", "status", "run", "reconcile", "compare"];
pub fn active(job: &Value) -> bool {
    ["queued", "running", "cancelling"].contains(&text(&job["status"]))
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Draft {
    pub revision: u64,
    pub model: String,
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Reference {
    pub run_id: String,
    pub pair_id: String,
    pub operation: String,
    pub arm: Option<String>,
}
impl Reference {
    pub fn validate(&self) -> Result<()> {
        if !hex(&self.run_id, 12)
            || !pair_id(&self.pair_id)
            || !OPERATIONS.contains(&self.operation.as_str())
            || self
                .arm
                .as_deref()
                .is_some_and(|a| !["ado", "control"].contains(&a))
        {
            return Err("Invalid original circuit job reference".into());
        }
        Ok(())
    }
    pub fn from_job(v: &Value) -> Result<Self> {
        contract::job(v)?;
        Ok(Self {
            run_id: text(&v["run_id"]).into(),
            pair_id: text(&v["pair_id"]).into(),
            operation: text(&v["operation"]).into(),
            arm: v["arm"].as_str().map(str::to_owned),
        })
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Work {
    pub schema: String,
    pub study_id: String,
    pub draft: Draft,
    pub pair_id: Option<String>,
    pub job_references: Vec<Reference>,
    pub opened: Option<Value>,
}
impl Default for Work {
    fn default() -> Self {
        Self {
            schema: WORK_SCHEMA.into(),
            study_id: STUDY.into(),
            draft: Draft {
                revision: 1,
                model: "gemma4:e4b".into(),
            },
            pair_id: None,
            job_references: vec![],
            opened: None,
        }
    }
}
impl Work {
    pub fn validate(&self) -> Result<()> {
        if self.schema != WORK_SCHEMA
            || self.study_id != STUDY
            || self.draft.revision == 0
            || !model(&self.draft.model)
            || self.pair_id.as_deref().is_some_and(|p| !pair_id(p))
            || self.job_references.len() > 64
        {
            return Err("Unsupported circuit workspace".into());
        }
        let mut ids = BTreeSet::new();
        for r in &self.job_references {
            r.validate()?;
            if !ids.insert(&r.run_id) {
                return Err("Duplicate saved circuit job reference".into());
            }
        }
        if let Some(v) = &self.opened {
            let o = v
                .as_object()
                .filter(|o| o.len() == 1)
                .ok_or("Invalid saved circuit pane")?;
            if !(o.get("run_id").is_some_and(|v| hex(text(v), 12))
                || o.get("comparison_pair_id")
                    .is_some_and(|v| pair_id(text(v))))
            {
                return Err("Invalid saved circuit pane".into());
            }
        }
        Ok(())
    }
    pub fn parse(raw: &str) -> Result<Self> {
        let v = crate::document::decode(raw, 64 << 10, 10_000)?;
        let w: Self = serde_json::from_value(v).map_err(|e| e.to_string())?;
        w.validate()?;
        Ok(w)
    }
    pub fn portable(&self) -> Result<String> {
        self.validate()?;
        metaclaw_contracts::yaml_output::encode(&json!(self), 64 << 10).map_err(|e| e.to_string())
    }
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Owner {
    pub base: String,
    pub namespace: String,
}
impl Owner {
    pub fn validate(&self) -> Result<()> {
        // Reuse the existing exact loopback-origin parser; T1 namespace IDs retain
        // their original 12 characters rather than becoming amplifier IDs.
        crate::amplifier::remote::Owner {
            base: self.base.clone(),
            namespace: "0".repeat(32),
        }
        .validate()?;
        if !hex(&self.namespace, 12) {
            return Err("Invalid circuit namespace".into());
        }
        Ok(())
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pending {
    pub owner: Owner,
    pub body: Value,
    pub create: bool,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Session {
    pub schema: String,
    pub work: Work,
    pub owner: Option<Owner>,
    pub pending: Option<Pending>,
    pub job: Option<Value>,
    pub input: Option<Value>,
    pub record: Option<Value>,
    pub pair: Option<Value>,
    pub pane: String,
    pub model_draft: String,
    pub reconcile_arm: String,
    pub reconcile_reason: String,
    #[serde(skip)]
    pub readiness: Option<Value>,
    #[serde(skip)]
    pub pairs: Vec<Value>,
    #[serde(skip)]
    pub jobs: Vec<Value>,
}
impl Default for Session {
    fn default() -> Self {
        let work = Work::default();
        Self {
            schema: "metahz.circuit-t1-desktop/1".into(),
            model_draft: work.draft.model.clone(),
            work,
            owner: None,
            pending: None,
            job: None,
            input: None,
            record: None,
            pair: None,
            pane: "draft".into(),
            reconcile_arm: "ado".into(),
            reconcile_reason: String::new(),
            readiness: None,
            pairs: vec![],
            jobs: vec![],
        }
    }
}
impl Session {
    pub fn locked(&self) -> bool {
        self.pending.is_some() || self.job.as_ref().is_some_and(active)
    }
    pub fn validate(&self) -> Result<()> {
        self.work.validate()?;
        if self.schema != "metahz.circuit-t1-desktop/1"
            || !["draft", "result"].contains(&self.pane.as_str())
            || self.model_draft.len() > 256
            || self.reconcile_reason.chars().count() > 500
            || !["ado", "control"].contains(&self.reconcile_arm.as_str())
        {
            return Err("Invalid circuit desktop draft".into());
        }
        if let Some(o) = &self.owner {
            o.validate()?;
        }
        if let Some(p) = &self.pending {
            p.owner.validate()?;
            if self.owner.as_ref() != Some(&p.owner) {
                return Err("Pending circuit request belongs to another runtime".into());
            }
            contract::submission(&p.body, p.create)?;
        }
        if self.job.is_some() != self.input.is_some() {
            return Err("Circuit job lacks its exact input".into());
        }
        if let (Some(j), Some(i)) = (&self.job, &self.input) {
            contract::bind_input(j, i)?;
            if self.owner.is_none() {
                return Err("Circuit job lacks runtime namespace".into());
            }
        }
        if let Some(p) = &self.pair {
            contract::pair(p)?;
            if self.work.pair_id.as_deref() != p["pair_id"].as_str() {
                return Err("Selected circuit pair differs".into());
            }
        }
        if let Some(r) = &self.record {
            contract::record(r)?;
            if self.owner.is_none() {
                return Err("Recorded circuit result lacks runtime namespace".into());
            }
        }
        if self.pane == "result" && self.record.is_none() {
            return Err("No admitted recorded result".into());
        }
        Ok(())
    }
    pub fn persist(&self) -> Result<String> {
        self.validate()?;
        let raw = serde_json::to_string(self).map_err(|e| e.to_string())?;
        if raw.len() > 8 << 20 {
            return Err("Circuit workspace exceeds 8 MiB".into());
        }
        Ok(raw)
    }
    pub fn restore(raw: &str) -> Result<Self> {
        let v = crate::document::decode(raw, 8 << 20, 500_000)?;
        let s: Self = serde_json::from_value(v).map_err(|e| e.to_string())?;
        s.validate()?;
        Ok(s)
    }
    pub fn bind(&mut self, base: &str, caps: &Value) -> Result<()> {
        contract::capabilities(caps)?;
        let owner = Owner {
            base: base.into(),
            namespace: text(&caps["namespace_id"]).into(),
        };
        owner.validate()?;
        if self.owner.as_ref().is_some_and(|prior| *prior != owner) {
            return Err("Saved circuit workspace belongs to another runtime namespace; retain it before opening another workspace".into());
        }
        self.owner = Some(owner);
        Ok(())
    }
    pub fn apply_model(&mut self) -> Result<()> {
        if self.locked() {
            return Err("Reconcile the owned job before changing this draft".into());
        }
        if !model(&self.model_draft) {
            return Err("Choose an exact installed model name".into());
        }
        if self.work.draft.model != self.model_draft {
            self.work.draft.revision = self
                .work
                .draft
                .revision
                .checked_add(1)
                .ok_or("Draft revision overflow")?;
            self.work.draft.model = self.model_draft.clone()
        }
        self.pane = "draft".into();
        Ok(())
    }
    pub fn begin(&mut self, operation: &str, arm: Option<&str>, id: &str) -> Result<()> {
        if self.locked() {
            return Err("A saved circuit request or active job still owns execution".into());
        }
        if !hex(id, 32) {
            return Err("Secure circuit request identity required".into());
        }
        let owner = self
            .owner
            .clone()
            .ok_or("Check the paired circuit runtime first")?;
        let create = operation == "init";
        if ["init", "run", "smoke", "compare"].contains(&operation)
            && self.readiness.as_ref().is_none_or(|r| r["ready"] != true)
        {
            return Err(
                "Circuit simulator and model readiness are required before execution".into(),
            );
        }
        let mut body = if create {
            json!({"schema":"metahz.rfic-circuit-t1-create/1","model":self.work.draft.model,"client_request_id":id})
        } else {
            let pair = self.pair.as_ref().ok_or("Select a recorded paired study")?;
            if pair["state"] != "ready" {
                return Err("Paired study is not ready".into());
            }
            if ["run", "reconcile"].contains(&operation) && !pair["comparison_run_id"].is_null() {
                return Err("A completed comparison freezes the arm searches".into());
            }
            json!({"schema":"metahz.rfic-circuit-t1-submit/1","pair_id":pair["pair_id"],"operation":operation,"client_request_id":id})
        };
        if let Some(arm) = arm {
            body["arm"] = json!(arm)
        }
        if operation == "reconcile" {
            body["reason"] = json!(self.reconcile_reason.trim())
        }
        contract::submission(&body, create)?;
        self.pending = Some(Pending {
            owner,
            body,
            create,
        });
        Ok(())
    }
    pub fn admit_pair(&mut self, v: Value) -> Result<()> {
        contract::pair(&v)?;
        if self.locked()
            && !self.pending.as_ref().is_some_and(|p| p.create)
            && self
                .work
                .pair_id
                .as_deref()
                .is_some_and(|id| v["pair_id"] != id)
        {
            return Err("Active circuit owner prevents changing paired study".into());
        }
        self.work.pair_id = Some(text(&v["pair_id"]).into());
        self.pair = Some(v);
        Ok(())
    }
    pub fn admit_job(&mut self, j: Value, input: Value) -> Result<()> {
        contract::bind_input(&j, &input)?;
        if self
            .job
            .as_ref()
            .is_some_and(|old| active(old) && old["run_id"] != j["run_id"])
        {
            return Err("A different active circuit job still owns this workspace".into());
        }
        if let Some(p) = &self.pending
            && !crate::model::same_data(&p.body, &input)
        {
            return Err("Circuit job does not own the saved exact request".into());
        }
        if self.owner.is_none() {
            return Err("Circuit job has no checked namespace".into());
        }
        let reference = Reference::from_job(&j)?;
        self.work
            .job_references
            .retain(|r| r.run_id != reference.run_id);
        self.work.job_references.insert(0, reference);
        self.work.job_references.truncate(64);
        self.work.pair_id = Some(text(&j["pair_id"]).into());
        if self
            .pair
            .as_ref()
            .is_some_and(|p| p["pair_id"] != j["pair_id"])
        {
            self.pair = None
        }
        self.job = Some(j);
        self.input = Some(input);
        self.pending = None;
        Ok(())
    }
    pub fn admit_record(&mut self, v: Value) -> Result<()> {
        contract::record(&v)?;
        if self.job.as_ref() != Some(&v["job"]) {
            return Err("Circuit result differs from the explicitly read job".into());
        }
        self.work.opened = Some(json!({"run_id":v["job"]["run_id"]}));
        self.record = Some(v);
        self.pane = "result".into();
        Ok(())
    }
    pub fn import(&mut self, raw: &str) -> Result<()> {
        if self.locked() {
            return Err("Cannot replace a workspace with unresolved circuit ownership".into());
        }
        let work = Work::parse(raw)?;
        *self = Self {
            model_draft: work.draft.model.clone(),
            work,
            ..Self::default()
        };
        Ok(())
    }
}
