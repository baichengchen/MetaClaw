//! Actual analytical evaluations with explicit scripted model proposals.
use metaclaw_contracts::ApiError;
use metaclaw_lens::planar_search::{self, Hooks};
use serde_json::{Value, json};
use std::{
    collections::VecDeque,
    io::{self, BufRead, Write},
    time::Instant,
};
struct Owner {
    start: Instant,
    proposals: VecDeque<Value>,
    requests: Vec<Value>,
    states: Vec<Value>,
    checkpoints: Vec<Value>,
}
impl Hooks for Owner {
    fn elapsed_seconds(&self) -> f64 {
        self.start.elapsed().as_secs_f64()
    }
    fn check(&mut self) -> Result<(), ApiError> {
        Ok(())
    }
    fn progress(&mut self, _: &Value) -> Result<(), ApiError> {
        Ok(())
    }
    fn retain(&mut self, v: &Value) -> Result<(), ApiError> {
        self.states.push(v.clone());
        Ok(())
    }
    fn checkpoint(&mut self, r: &Value, s: &Value) -> Result<(), ApiError> {
        self.checkpoints.push(json!({"result":r,"search":s}));
        Ok(())
    }
    fn propose(&mut self, v: &Value) -> Result<(Value, Value), ApiError> {
        self.requests.push(v.clone());
        Ok((
            self.proposals
                .pop_front()
                .ok_or_else(|| ApiError::invalid("No scripted proposal left"))?,
            json!({"scripted_fixture":true}),
        ))
    }
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut out = io::BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let line = line?;
        if line.len() > 4 * 1024 * 1024 {
            return Err("Bounded fixture required".into());
        }
        let v: Value = serde_json::from_str(&line)?;
        let proposals = v["proposals"]
            .as_array()
            .filter(|a| a.len() <= 256)
            .ok_or("Bounded scripted proposals required")?
            .clone()
            .into();
        let mut h = Owner {
            start: Instant::now(),
            proposals,
            requests: vec![],
            states: vec![],
            checkpoints: vec![],
        };
        let r = planar_search::optimize(
            &v["scene"],
            &json!({"model":"explicit-scripted-fixture","endpoint_origin":"http://127.0.0.1:1"}),
            "oracle-search",
            "2026-10-13T00:00:00.000Z",
            &mut h,
        );
        let (result, error) = match r {
            Ok(v) => (v, Value::Null),
            Err(e) => (Value::Null, json!(e)),
        };
        writeln!(
            out,
            "{}",
            json!({"result":result,"error":error,"requests":h.requests,"states":h.states,"checkpoints":h.checkpoints,"model_execution":false})
        )?;
        out.flush()?;
    }
    Ok(())
}
