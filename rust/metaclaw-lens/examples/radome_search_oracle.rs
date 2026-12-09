//! Explicit scripted-advisor differential fixture; never claims model execution.
use metaclaw_contracts::ApiError;
use metaclaw_lens::radome_search::{self, Hooks};
use serde_json::{Value, json};
use std::{
    collections::VecDeque,
    io::{self, BufRead, Write},
    time::Instant,
};
struct Fixture {
    start: Instant,
    proposals: VecDeque<Value>,
    requests: Vec<Value>,
    states: Vec<Value>,
    checkpoints: Vec<Value>,
}
impl Hooks for Fixture {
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
    fn checkpoint(&mut self, v: &Value, s: &Value) -> Result<(), ApiError> {
        self.checkpoints.push(json!({"result":v,"search":s}));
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
fn dispatch(v: Value) -> Value {
    let mut h = Fixture {
        start: Instant::now(),
        proposals: v["proposals"].as_array().unwrap().clone().into(),
        requests: vec![],
        states: vec![],
        checkpoints: vec![],
    };
    let r = radome_search::optimize(
        &v["scene"],
        "explicit-scripted-fixture",
        "oracle-search",
        &mut h,
    );
    let (result, error) = match r {
        Ok(r) => (r, Value::Null),
        Err(e) => (Value::Null, json!(e)),
    };
    json!({"result":result,"error":error,"requests":h.requests,"states":h.states,"checkpoints":h.checkpoints,"native_model":false})
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut output = io::BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let line = line?;
        if line.len() > 2 * 1024 * 1024 {
            return Err("Fixture input too large".into());
        }
        let value: Value = serde_json::from_str(&line)?;
        if value["proposals"].as_array().is_none_or(|v| v.len() > 64) {
            return Err("Bounded scripted proposals required".into());
        }
        writeln!(output, "{}", dispatch(value))?;
        output.flush()?;
    }
    Ok(())
}
