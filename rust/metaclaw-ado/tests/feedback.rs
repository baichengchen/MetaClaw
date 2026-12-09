use metaclaw_ado::{
    Result,
    feedback::{Controller, Domain, Persistence},
};
use serde_json::{Value, json};
#[derive(Default)]
struct Store {
    state: Option<Value>,
    operations: Vec<String>,
    refuse: Option<&'static str>,
}
impl Persistence for Store {
    fn load(&mut self, _: &str) -> Result<Option<Value>> {
        Ok(self.state.clone())
    }
    fn save(&mut self, v: &Value, op: &str) -> Result<Value> {
        if self.refuse == Some(op) {
            return Err("Durable commit refused".into());
        }
        let mut v = v.clone();
        v["revision"] = json!(self.operations.len() + 1);
        self.operations.push(op.into());
        self.state = Some(v.clone());
        Ok(v)
    }
}
#[derive(Default)]
struct Unavailable {
    evaluations: u64,
}
impl Domain for Unavailable {
    fn now(&mut self) -> Result<String> {
        Ok("2026-10-13T00:00:00.000Z".into())
    }
    fn readiness(&mut self) -> Result<Value> {
        Ok(json!({"ready":true}))
    }
    fn baseline(&mut self) -> Result<Value> {
        Ok(json!({"id":"b","proposal_source":"physical_baseline","parameters":{}}))
    }
    fn perturbation(&mut self, _: &Value) -> Result<Value> {
        unreachable!()
    }
    fn propose(
        &mut self,
        _: &Value,
        _: &[Value],
        _: u64,
        _: Option<&str>,
    ) -> Result<(Value, Value)> {
        unreachable!()
    }
    fn compile(&mut self, _: &Value, _: &Value) -> Result<Value> {
        unreachable!()
    }
    fn evaluate(&mut self, _: &Value, _: bool) -> Result<Value> {
        self.evaluations += 1;
        Err("Owned external completion unknown".into())
    }
    fn rank(&mut self, _: &Value) -> Result<Vec<f64>> {
        unreachable!()
    }
    fn verification(&mut self, _: &Value, _: &[Value]) -> Result<Value> {
        unreachable!()
    }
    fn cancelled(&mut self) -> Result<bool> {
        Ok(false)
    }
}
fn campaign() -> Value {
    json!({"id":"fixture","search":{"maximum_rounds":6,"minimum_live_rounds":6,"stagnation_rounds":6,"maximum_finalists":1,"improvement_resolution":0.01}})
}
#[test]
fn failed_reservation_never_invokes_external_evaluation() {
    let mut store = Store {
        refuse: Some("evaluation_reserved"),
        ..Default::default()
    };
    let mut d = Unavailable::default();
    let mut c = Controller::open(&mut store, &campaign(), &d).unwrap();
    assert!(c.run(&mut store, &mut d).is_err());
    assert_eq!(d.evaluations, 0);
    assert!(!store.operations.iter().any(|s| s == "evaluation_reserved"));
}
#[test]
fn pending_resume_retains_exact_owner_and_never_repeats() {
    let mut store = Store::default();
    let mut d = Unavailable::default();
    let mut c = Controller::open(&mut store, &campaign(), &d).unwrap();
    assert!(c.run(&mut store, &mut d).is_err());
    let pending = c.state()["pending"].clone();
    assert_eq!(d.evaluations, 1);
    let mut reopened = Controller::open(&mut store, &campaign(), &d).unwrap();
    let state = reopened.run(&mut store, &mut d).unwrap();
    assert_eq!(state["status"], "interrupted");
    assert_eq!(state["pending"], pending);
    assert_eq!(d.evaluations, 1);
}
#[test]
fn invalid_settings_leave_no_persisted_campaign_and_resume_requires_original() {
    let mut store = Store::default();
    let d = Unavailable::default();
    let mut invalid = campaign();
    invalid["search"]["maximum_rounds"] = json!(0);
    assert!(Controller::open(&mut store, &invalid, &d).is_err());
    assert!(store.state.is_none());
    Controller::open(&mut store, &campaign(), &d).unwrap();
    let mut changed = campaign();
    changed["search"]["improvement_resolution"] = json!(0.1);
    assert!(Controller::open(&mut store, &changed, &d).is_err());
}
