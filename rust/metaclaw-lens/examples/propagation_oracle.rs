//! Bounded JSONL differential test tool for the planar integral; no native solve.
use metaclaw_lens::planar_propagation::{Fields, propagate_correction};
use num_complex::Complex64;
use serde::Deserialize;
use serde_json::{Value, json};
use std::io::{self, BufRead, Read, Write};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    id: String,
    points: Vec<[f64; 3]>,
    surface: Vec<[f64; 3]>,
    channels: usize,
    delta: Vec<[f64; 2]>,
    normal: [f64; 3],
    area: f64,
    frequency: f64,
}
fn evaluate(line: &[u8]) -> Value {
    let input: Input = match serde_json::from_slice(line) {
        Ok(value) => value,
        Err(error) => return json!({"ok":false,"error":error.to_string()}),
    };
    let result = Fields::new(
        input.surface.len(),
        input.channels,
        input
            .delta
            .iter()
            .map(|v| Complex64::new(v[0], v[1]))
            .collect(),
    )
    .and_then(|fields| {
        propagate_correction(
            &input.points,
            &input.surface,
            &fields,
            input.normal,
            input.area,
            input.frequency,
            16 * 1024 * 1024,
            &mut || Ok(()),
        )
    });
    match result {
        Ok(output) => {
            json!({"id":input.id,"ok":true,"shape":output.shape(),"data":output.values().iter().map(|v|[v.re,v.im]).collect::<Vec<_>>()})
        }
        Err(error) => json!({"id":input.id,"ok":false,"error":error.message}),
    }
}
fn main() -> io::Result<()> {
    let mut reader = io::stdin().lock();
    let mut writer = io::stdout().lock();
    loop {
        let mut line = Vec::new();
        reader
            .by_ref()
            .take(8 * 1024 * 1024 + 1)
            .read_until(b'\n', &mut line)?;
        if line.is_empty() {
            break;
        }
        if line.len() > 8 * 1024 * 1024 || !line.ends_with(b"\n") {
            writeln!(
                writer,
                "{}",
                json!({"ok":false,"error":"bounded complete JSON line required"})
            )?;
            break;
        }
        writeln!(writer, "{}", evaluate(&line))?;
        writer.flush()?;
    }
    Ok(())
}
