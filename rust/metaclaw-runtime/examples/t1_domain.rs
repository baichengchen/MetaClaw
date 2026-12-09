//! Retained-data oracle only: this executable has no native/provider dispatch.
use metaclaw_amplifier::t1::protocol::*;
use metaclaw_runtime::t1_service::{
    Result,
    domain::{self, Boundary},
    journal::{Journal, Outcome},
    ledger,
    store::Store,
};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    io::{Read, Write},
    path::Path,
};
const AT: &str = "2026-10-13T00:00:00.000Z";
struct Replay {
    campaign: Value,
    trials: Vec<Value>,
    proposals: Vec<Value>,
    launches: usize,
    models: usize,
    replays: usize,
    fail: Option<usize>,
    ids: BTreeMap<String, String>,
}
fn remap(v: &mut Value, ids: &BTreeMap<String, String>) {
    match v {
        Value::String(s) => {
            if let Some(new) = ids.get(s) {
                *s = new.clone()
            }
        }
        Value::Object(m) => {
            for v in m.values_mut() {
                remap(v, ids)
            }
        }
        Value::Array(a) => {
            for v in a {
                remap(v, ids)
            }
        }
        _ => {}
    }
}
impl Boundary for Replay {
    fn now(&mut self) -> Result<String> {
        Ok(AT.into())
    }
    fn readiness(&mut self, _: &Store) -> Result<Value> {
        Ok(json!({"ready":true,"software_retained_replay":true}))
    }
    fn source_identity(&mut self) -> Result<()> {
        Ok(())
    }
    fn before_launch(&mut self) -> Result<()> {
        Ok(())
    }
    fn native(&mut self, store: &mut Store, trial: &Value) -> Result<()> {
        let mut expected = self
            .trials
            .get(self.launches)
            .ok_or("Unexpected replay dispatch")?
            .clone();
        remap(&mut expected, &self.ids);
        for key in [
            "id",
            "indices",
            "candidate_id",
            "search_incumbent_trial_id",
            "attribution",
        ] {
            if trial[key] != expected[key] {
                return Err(format!("Replay dispatch differs in {key}: {}", trial["id"]));
            }
        }
        let receipt = ledger::reserve(
            store,
            ledger::Request {
                family: "t1_trial",
                case: text(&trial["id"])?,
                engine: "inert retained replay",
                timeout: 120,
                heavy: false,
                resources: &json!({"software_fixture":true}),
                at: AT,
            },
        )?;
        self.launches += 1;
        if self.fail == Some(self.launches) {
            return Err("Injected uncertain native completion".into());
        }
        ledger::finish(
            store,
            &receipt,
            &json!({"software_fixture":true,"cleanup_verified":true}),
            "process_completed",
            0.1,
            AT,
        )?;
        Journal::new(
            store,
            text(&self.campaign["id"])?,
            text(&self.campaign["arm"])?,
        )?
        .finish(
            trial,
            "t1_trial",
            Outcome {
                status: text(&expected["status"])?,
                measurements: Some(&expected),
                error: None,
                recovered: false,
                at: AT,
            },
        )?;
        Ok(())
    }
    fn model(
        &mut self,
        store: &mut Store,
        state: &Value,
        _parent: &str,
        round: u64,
        _trials: &[Value],
        _repair: Option<&str>,
    ) -> Result<(Value, Value)> {
        if state["pending"]["round"] != round {
            return Err("Model reservation differs".into());
        }
        let original = self
            .proposals
            .get(self.models)
            .ok_or("Unexpected replay model request")?;
        let r = ledger::reserve(
            store,
            ledger::Request {
                family: "model",
                case: &format!("t1ado_r{round:02}_m1"),
                engine: "inert retained plan",
                timeout: 90,
                heavy: true,
                resources: &json!({"software_fixture":true}),
                at: AT,
            },
        )?;
        self.ids.insert(
            text(&original["receipt"]["execution_id"])?.into(),
            text(&r["id"])?.into(),
        );
        ledger::finish(
            store,
            &r,
            &json!({"software_fixture":true}),
            "process_completed",
            0.1,
            AT,
        )?;
        self.models += 1;
        let mut receipt = original["receipt"].clone();
        remap(&mut receipt, &self.ids);
        Ok((original["proposal"].clone(), receipt))
    }
    fn resolve(&mut self, _: &mut Store, _: &Value) -> Result<Value> {
        Err("Replay refuses implicit recovery".into())
    }
    fn replay(&mut self, trial: &Value) -> Result<()> {
        let original = self
            .trials
            .iter()
            .find(|t| t["id"] == trial["id"])
            .ok_or("Missing replay trial")?;
        for key in [
            "indices", "S", "dc", "metrics", "rank", "status", "eligible", "feasible",
        ] {
            if original[key] != trial[key] {
                return Err(format!("Stored replay differs in {key}"));
            }
        }
        self.replays += 1;
        Ok(())
    }
    fn cancelled(&mut self) -> Result<bool> {
        Ok(false)
    }
    fn terminal(&mut self, _: &str, _: &str, detail: &str) -> Result<()> {
        Err(detail.into())
    }
}
fn main() -> Result<()> {
    let mut bytes = vec![];
    std::io::stdin()
        .take(8 << 20)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    let v: Value = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
    if v["software_retained_replay"] != true {
        return Err("Explicit replay-only fixture required".into());
    }
    let campaign = &v["campaign"];
    let mut store = Store::open(Path::new(text(&v["root"])?), true, false)?;
    ledger::initialize(&mut store, &campaign["allocation"])?;
    let replay = Replay {
        campaign: campaign.clone(),
        trials: v["trials"].as_array().ok_or("Trials missing")?.clone(),
        proposals: v["proposals"]
            .as_array()
            .ok_or("Proposals missing")?
            .clone(),
        launches: 0,
        models: 0,
        replays: 0,
        fail: v["fail"].as_u64().map(|n| n as usize),
        ids: BTreeMap::new(),
    };
    let (store, replay, result) = domain::run(store, campaign, replay)?;
    let state = store.get(text(&campaign["id"])?, None)?;
    let history = store.events(text(&campaign["id"])?)?;
    let before = (replay.launches, replay.models, replay.replays);
    let (mut store, replay, reopen) = domain::run(store, campaign, replay)?;
    if before != (replay.launches, replay.models, replay.replays) {
        return Err("Reopening redispatched replay callbacks".into());
    }
    let usage = ledger::snapshot(&store)?;
    store.close()?;
    std::io::stdout().write_all(&serde_json::to_vec(&json!({"state":state,"history":history,"result":result,"reopen":reopen,"usage":usage,"fixture_native_callbacks":replay.launches,"fixture_model_callbacks":replay.models,"replayed_trials":replay.replays,"execution_id_map":replay.ids,"real_native_calls":0,"real_model_calls":0,"closed":true})).map_err(|e|e.to_string())?).map_err(|e|e.to_string())
}
