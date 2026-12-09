//! Original immutable terminal trials and exact ledger-bound crash decisions.
//! Resolving retained raw files is a worker operation; this module never launches.
use super::{Result, ledger, store::Store};
use metaclaw_amplifier::t1::{campaign, protocol::*, records};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

pub const TRIAL_KIND: &str = "rfic_t1_trial";
pub struct Journal<'a> {
    store: &'a mut Store,
    campaign: String,
    arm: String,
}
pub struct Outcome<'a> {
    pub status: &'a str,
    pub measurements: Option<&'a Value>,
    pub error: Option<&'a Value>,
    pub recovered: bool,
    pub at: &'a str,
}
fn prefix(arm: &str) -> Result<&'static str> {
    match arm {
        "ado" => Ok("t1ado_"),
        "control" => Ok("t1ctl_"),
        "smoke" => Ok("t1smk_"),
        _ => Err("Unknown T1 journal arm".into()),
    }
}
pub fn native_summary(receipt: &Value) -> Value {
    let mut output = serde_json::Map::new();
    for key in [
        "family",
        "case",
        "status",
        "engine",
        "engine_version",
        "timeout_seconds",
        "elapsed_seconds",
        "peak_rss_bytes",
        "artifact_bytes",
        "exit_code",
        "started_at",
        "finished_at",
        "error",
        "run_directory",
    ] {
        output.insert(key.into(), receipt[key].clone());
    }
    output.insert("execution_id".into(), receipt["id"].clone());
    Value::Object(output)
}
impl<'a> Journal<'a> {
    pub fn new(store: &'a mut Store, campaign: &str, arm: &str) -> Result<Self> {
        if !identifier(campaign) || !campaign.starts_with(prefix(arm)?) {
            return Err("Journal campaign and arm differ".into());
        }
        let usage = ledger::snapshot(store)?;
        if usage["campaign_id"] != campaign {
            return Err("Journal and ledger campaign differ".into());
        }
        Ok(Self {
            store,
            campaign: campaign.into(),
            arm: arm.into(),
        })
    }
    fn admit(&self, document: &Value) -> Result<()> {
        if document["campaign_id"] != self.campaign || document["arm"] != self.arm {
            return Err("Stored trial belongs to another journal".into());
        }
        records::checked_trial(document)
    }
    pub fn get(&self, id: &str) -> Result<Option<Value>> {
        if !identifier(id) || !id.starts_with(prefix(&self.arm)?) {
            return Err("Trial identity belongs to another arm".into());
        }
        let found = self.store.get(id, None)?;
        if let Some(v) = &found {
            self.admit(v)?;
        }
        Ok(found)
    }
    pub fn trials(&self) -> Result<Vec<Value>> {
        let mut values = self.store.inventory(TRIAL_KIND)?;
        let mut positions = BTreeSet::new();
        for value in &values {
            self.admit(value)?;
            if !positions.insert((
                text(&value["candidate_id"])?,
                positive(&value["sequence"], 99)?,
                positive(&value["attempt"], 99)?,
            )) {
                return Err("Duplicate deterministic trial position".into());
            }
        }
        values.sort_by(|a, b| {
            a["candidate_id"]
                .as_str()
                .cmp(&b["candidate_id"].as_str())
                .then(a["sequence"].as_u64().cmp(&b["sequence"].as_u64()))
                .then(a["attempt"].as_u64().cmp(&b["attempt"].as_u64()))
        });
        let mut prior: Option<(&str, u64, u64)> = None;
        for value in &values {
            let cid = text(&value["candidate_id"])?;
            let s = positive(&value["sequence"], 99)?;
            let a = positive(&value["attempt"], 99)?;
            let continuous = match prior {
                None => s == 1 && a == 1,
                Some((p, _, _)) if p != cid => s == 1 && a == 1,
                Some((_, ps, pa)) => s == ps && a == pa + 1 || s == ps + 1 && a == 1,
            };
            if !continuous {
                return Err("Gap in deterministic journal sequence".into());
            }
            prior = Some((cid, s, a));
        }
        Ok(values)
    }
    pub fn reserve(&mut self, document: &Value, at: &str) -> Result<Value> {
        campaign::timestamp(at)?;
        self.admit(document)?;
        if document["status"] != "reserved"
            || document["reserved_at"] != at
            || document.get("revision").is_some()
            || document.get("updated_at").is_some()
        {
            return Err("New exact unrevisioned trial reservation required".into());
        }
        let values = self.trials()?;
        if values.iter().any(|t| t["status"] == "reserved") {
            return Err("Unresolved trial blocks another reservation".into());
        }
        let cid = text(&document["candidate_id"])?;
        let prior = values.iter().rev().find(|t| t["candidate_id"] == cid);
        let sequence = positive(&document["sequence"], 99)?;
        let attempt = positive(&document["attempt"], 99)?;
        let valid = match prior {
            None => sequence == 1 && attempt == 1,
            Some(p) => {
                let s = positive(&p["sequence"], 99)?;
                let a = positive(&p["attempt"], 99)?;
                (sequence == s
                    && attempt == a + 1
                    && ["interrupted", "not_launched"].contains(&text(&p["status"])?))
                    || (sequence == s + 1 && attempt == 1)
            }
        };
        if !valid {
            return Err("Reservation must extend the original deterministic sequence".into());
        }
        let usage = ledger::snapshot(self.store)?;
        if !usage["unresolved_execution_ids"]
            .as_array()
            .ok_or("Invalid usage")?
            .is_empty()
        {
            return Err("Unclosed native/model execution blocks trial reservation".into());
        }
        if usage["executions"]
            .as_array()
            .ok_or("Invalid executions")?
            .iter()
            .any(|r| r["case"] == document["id"])
        {
            return Err("Existing charge cannot receive a new trial reservation".into());
        }
        self.store.save(
            TRIAL_KIND,
            document,
            None,
            "trial_reserved",
            at,
            &BTreeMap::new(),
        )
    }
    /// Read the authoritative same-store ledger. Absence means no dispatch was
    /// admitted only because the service always commits its charge before launch.
    pub fn resolution(&self, reservation: &Value, family: &str) -> Result<Value> {
        self.admit(reservation)?;
        if reservation["status"] != "reserved"
            || self.get(text(&reservation["id"])?)?.as_ref() != Some(reservation)
        {
            return Err("Resolve requires the exact current reserved revision".into());
        }
        let usage = ledger::snapshot(self.store)?;
        let matches = usage["executions"]
            .as_array()
            .ok_or("Invalid executions")?
            .iter()
            .filter(|r| r["case"] == reservation["id"])
            .collect::<Vec<_>>();
        if matches.len() > 1 || matches.iter().any(|r| r["family"] != family) {
            return Err("Ambiguous execution or unexpected family for reserved trial".into());
        }
        let Some(receipt) = matches.first() else {
            return Ok(json!({"kind":"not_launched","receipt":null}));
        };
        let kind = match text(&receipt["status"])? {
            "process_completed" => "replay",
            "failed_or_interrupted" => "inspect_failure",
            "running" | "completion_unknown" => "blocked",
            _ => return Err("Unsupported retained execution state".into()),
        };
        Ok(json!({"kind":kind,"receipt":receipt}))
    }
    /// Caller supplies a parsed outcome only after the actual worker has closed.
    /// The charge and native owner are reconstructed from the durable ledger.
    pub fn finish(
        &mut self,
        reservation: &Value,
        family: &str,
        outcome: Outcome<'_>,
    ) -> Result<Value> {
        campaign::timestamp(outcome.at)?;
        let resolution = self.resolution(reservation, family)?;
        let receipt = &resolution["receipt"];
        let charged = !receipt.is_null();
        let measured = records::MEASURED.contains(&outcome.status);
        if resolution["kind"] == "blocked"
            || !charged && !["not_launched", "fatal"].contains(&outcome.status)
            || charged && outcome.status == "not_launched"
            || measured && resolution["kind"] != "replay"
            || measured != outcome.measurements.is_some()
            || ["interrupted", "native_nonconvergence"].contains(&outcome.status)
                && resolution["kind"] != "inspect_failure"
        {
            return Err("Trial terminal outcome conflicts with its durable execution state".into());
        }
        if ![
            "not_launched",
            "completed",
            "model_limit_violation",
            "stability_undefined",
            "native_nonconvergence",
            "interrupted",
            "fatal",
        ]
        .contains(&outcome.status)
        {
            return Err("Unsupported terminal outcome".into());
        }
        let mut document = reservation.clone();
        let map = document.as_object_mut().ok_or("Invalid reservation")?;
        map.remove("revision");
        map.remove("updated_at");
        document["status"] = json!(outcome.status);
        document["finished_at"] = json!(outcome.at);
        document["charged"] = json!(charged);
        document["native"] = if charged {
            native_summary(receipt)
        } else {
            Value::Null
        };
        let measurements = outcome.measurements.unwrap_or(&Value::Null);
        for key in ["dc", "metrics", "S", "frequencies_Hz", "rank"] {
            document[key] = measurements[key].clone();
        }
        for key in ["eligible", "feasible"] {
            document[key] = json!(measurements[key] == true);
        }
        document["error"] = outcome.error.cloned().unwrap_or(Value::Null);
        document["recovered_from_retained"] = json!(outcome.recovered);
        self.admit(&document)?;
        self.store.save(
            TRIAL_KIND,
            &document,
            Some(positive(&reservation["revision"], u64::MAX)?),
            &format!("trial_{}", outcome.status),
            outcome.at,
            &BTreeMap::new(),
        )
    }
}
