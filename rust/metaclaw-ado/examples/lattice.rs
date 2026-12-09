//! Bounded software-only original-oracle driver. No filesystem mutation or launch.
use metaclaw_ado::lattice::{self, Cache, Dimension, Point, Rank, Space, State};
use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use std::io::{self, Read};
fn field<T: DeserializeOwned>(v: &Value, k: &str) -> Result<T, String> {
    serde_json::from_value(v[k].clone()).map_err(|e| e.to_string())
}
fn run(v: &Value) -> Result<Value, String> {
    if v["operation"] == "improves" {
        return Ok(json!(lattice::improves(
            &field::<Rank>(v, "candidate")?,
            &field::<Rank>(v, "incumbent")?
        )?));
    }
    let space = Space::new(field::<Vec<Dimension>>(v, "dimensions")?)?;
    match v["operation"].as_str().unwrap_or("") {
        "initial" => Ok(serde_json::to_value(State::initial(
            &space,
            field(v, "controls")?,
            field(v, "incumbent")?,
            field(v, "rank")?,
            field(v, "step")?,
            field(v, "reference")?,
        )?)
        .unwrap()),
        "key" => {
            let p: Point = field(v, "point")?;
            Ok(json!({"key":space.key(&p)?,"units":space.units(&p)?}))
        }
        "indices" => Ok(json!(space.indices_from_units(&field(v, "units")?)?)),
        "next" => Ok(field::<State>(v, "state")?
            .next_action(&space, &field::<Cache>(v, "cache")?)?
            .unwrap_or(Value::Null)),
        "step" => Ok(json!(
            field::<State>(v, "state")?.step(&space, &v["event"])?
        )),
        "advance" => Ok(json!(lattice::advance(
            &space,
            &field(v, "state")?,
            &field(v, "cache")?,
            field(v, "restart_step")?,
            field(v, "restart_used")?,
            field(v, "limit")?
        )?)),
        "replay" => Ok(json!(lattice::replay(
            &space,
            &field::<Vec<Value>>(v, "events")?
        )?)),
        _ => Err("Unknown fixture operation".into()),
    }
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut bytes = vec![];
    io::stdin()
        .take(16 * 1024 * 1024 + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() > 16 * 1024 * 1024 {
        return Err("Fixture exceeds bound".into());
    }
    let input: Vec<Value> = serde_json::from_slice(&bytes)?;
    let outputs = input
        .iter()
        .map(|v| match run(v) {
            Ok(value) => json!({"ok":true,"value":value}),
            Err(error) => json!({"ok":false,"error":error}),
        })
        .collect::<Vec<_>>();
    println!("{}", serde_json::to_string(&outputs)?);
    Ok(())
}
