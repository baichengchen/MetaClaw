//! Replay-only feedback fixture. Saved evaluations/model replies are inputs;
//! this executable contains no numerical/model provider or network transport.
use metaclaw_ado::{
    Result,
    feedback::{Controller, Domain, Persistence},
};
use serde_json::{Value, json};
use std::io::{Read, Write};
const AT: &str = "2026-10-13T00:00:00.000Z";
#[derive(Default)]
struct Store {
    state: Option<Value>,
    history: Vec<Value>,
}
impl Persistence for Store {
    fn load(&mut self, _: &str) -> Result<Option<Value>> {
        Ok(self.state.clone())
    }
    fn save(&mut self, v: &Value, op: &str) -> Result<Value> {
        if self.state.as_ref().map(|s| &s["revision"]) != v.get("revision") {
            return Err("Fixture CAS revision differs".into());
        }
        let mut v = v.clone();
        v["revision"] = json!(
            self.state
                .as_ref()
                .and_then(|s| s["revision"].as_u64())
                .unwrap_or(0)
                + 1
        );
        v["updated_at"] = json!(AT);
        self.state = Some(v.clone());
        self.history.push(json!({"operation":op,"state":v}));
        Ok(v)
    }
}
struct Replay {
    reference: Value,
    mode: String,
    calls: Vec<Value>,
    proposals: u64,
    compiles: u64,
}
impl Domain for Replay {
    fn now(&mut self) -> Result<String> {
        Ok(AT.into())
    }
    fn readiness(&mut self) -> Result<Value> {
        self.calls.push(json!({"kind":"readiness"}));
        Ok(json!({"ready":self.mode!="blocked","blockers":["Software fixture unavailable"]}))
    }
    fn baseline(&mut self) -> Result<Value> {
        Ok(self.reference["candidates"][0].clone())
    }
    fn perturbation(&mut self, _: &Value) -> Result<Value> {
        Ok(self.reference["candidates"][1].clone())
    }
    fn propose(
        &mut self,
        parent: &Value,
        history: &[Value],
        round: u64,
        repair: Option<&str>,
    ) -> Result<(Value, Value)> {
        self.calls.push(json!({"kind":"propose","parent":parent["id"],"feedback":history.iter().map(|e|&e["id"]).collect::<Vec<_>>(),"round_index":round,"repair":repair}));
        self.proposals += 1;
        let p = &self.reference["rounds"][round as usize]["proposals"][0];
        Ok((p["proposal"].clone(), p["receipt"].clone()))
    }
    fn compile(&mut self, _: &Value, _: &Value) -> Result<Value> {
        self.compiles += 1;
        if self.mode == "reject_all" || self.mode == "reject_two" && self.compiles <= 2 {
            return Err("Retained software rejection".into());
        }
        let round = self
            .calls
            .iter()
            .rev()
            .find(|c| c["kind"] == "propose")
            .unwrap()["round_index"]
            .as_u64()
            .unwrap();
        let cid = &self.reference["rounds"][round as usize]["candidate_id"];
        self.reference["candidates"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["id"] == *cid)
            .cloned()
            .ok_or("Missing replay candidate".into())
    }
    fn evaluate(&mut self, c: &Value, fresh: bool) -> Result<Value> {
        self.calls
            .push(json!({"kind":"evaluate","candidate_id":c["id"],"fresh":fresh}));
        if self.mode == "interrupt_baseline" {
            return Err("Retained software external interruption".into());
        }
        let mut e = self.reference["evaluations"]
            .as_array()
            .unwrap()
            .iter()
            .find(|e| e["candidate_id"] == c["id"])
            .cloned()
            .ok_or("Missing replay evaluation")?;
        if self.mode == "ineligible" && c["round_index"].as_u64().unwrap_or(0) > 0 {
            e["eligible"] = json!(false);
            e["status"] = json!("no_eligible_trial");
        }
        Ok(e)
    }
    fn rank(&mut self, e: &Value) -> Result<Vec<f64>> {
        e["metrics"]["rank"]
            .as_array()
            .ok_or("Rank absent")?
            .iter()
            .map(|n| n.as_f64().ok_or_else(|| "Invalid rank".into()))
            .collect()
    }
    fn verification(&mut self, b: &Value, f: &[Value]) -> Result<Value> {
        self.calls.push(json!({"kind":"verification","baseline":b["id"],"finalists":f.iter().map(|c|&c["id"]).collect::<Vec<_>>()}));
        Ok(self.reference["verification"].clone())
    }
    fn cancelled(&mut self) -> Result<bool> {
        Ok(self.mode == "cancelled")
    }
    fn verify_perturbation(&mut self, _: &Value, _: &Value) -> Result<Option<Value>> {
        Ok(Some(self.reference["geometry_causality"].clone()))
    }
    fn exhausted(&mut self) -> Result<Option<Value>> {
        Ok(if self.mode == "exhausted" && self.proposals == 2 {
            Some(json!({"reason":"software_fixture_exhausted"}))
        } else {
            None
        })
    }
    fn feedback_failure_statuses(&self) -> Option<Vec<String>> {
        Some(vec!["no_eligible_trial".into()])
    }
}
fn main() -> Result<()> {
    let mut input = vec![];
    std::io::stdin()
        .take(16 * 1024 * 1024 + 1)
        .read_to_end(&mut input)
        .map_err(|e| e.to_string())?;
    if input.len() > 16 * 1024 * 1024 {
        return Err("Input exceeds fixture bound".into());
    }
    let input: Value = serde_json::from_slice(&input).map_err(|e| e.to_string())?;
    let mut out = vec![];
    for case in input
        .as_array()
        .filter(|a| a.len() <= 100)
        .ok_or("Bounded case list required")?
    {
        let mut store = Store::default();
        let mut domain = Replay {
            reference: case["reference"].clone(),
            mode: case["mode"].as_str().unwrap_or("normal").into(),
            calls: vec![],
            proposals: 0,
            compiles: 0,
        };
        let mut ctl = Controller::open(&mut store, &case["reference"]["campaign"], &domain)?;
        let error = ctl.run(&mut store, &mut domain).err();
        let resumed = if case["resume"] == true {
            let mut ctl = Controller::open(&mut store, &case["reference"]["campaign"], &domain)?;
            Some(ctl.run(&mut store, &mut domain)?)
        } else {
            None
        };
        out.push(json!({"state":store.state,"history":store.history,"calls":domain.calls,"error":error,"resumed":resumed}));
    }
    std::io::stdout()
        .write_all(&serde_json::to_vec(&out).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())
}
