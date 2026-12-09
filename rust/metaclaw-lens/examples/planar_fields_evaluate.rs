//! Differential fixture tool for already-realized planar lens candidates.
use metaclaw_lens::planar_basis::analytical_basis;
use metaclaw_lens::planar_evaluation::analytical_fields;
use num_complex::Complex64;
use serde::Deserialize;
use serde_json::{Value, json};
use std::io::{self, BufRead, Read, Write};
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    id: String,
    scene: Value,
    candidate: Value,
    points: Vec<[f64; 3]>,
    frequency: f64,
    beam: Value,
}
fn pairs(values: &[[Complex64; 3]]) -> Vec<[[f64; 2]; 3]> {
    values
        .iter()
        .map(|v| std::array::from_fn(|i| [v[i].re, v[i].im]))
        .collect()
}
fn evaluate(line: &[u8]) -> Value {
    let input: Input = match serde_json::from_slice(line) {
        Ok(v) => v,
        Err(e) => return json!({"ok":false,"error":e.to_string()}),
    };
    let start = std::time::Instant::now();
    let mut check = || {
        if start.elapsed().as_secs() > 30 {
            Err(metaclaw_contracts::ApiError::invalid(
                "test execution deadline",
            ))
        } else {
            Ok(())
        }
    };
    match analytical_fields(
        &input.scene,
        &input.candidate,
        &input.points,
        input.frequency,
        &input.beam,
        512 * 1024 * 1024,
        &mut check,
    ) {
        Ok(v) => {
            let basis = |side: &str,
                         check: &mut dyn FnMut() -> Result<(), metaclaw_contracts::ApiError>|
             -> Result<Value, metaclaw_contracts::ApiError> {
                let b = analytical_basis(
                    &input.scene,
                    &input.candidate,
                    side,
                    &input.points,
                    input.frequency,
                    512 * 1024 * 1024,
                    check,
                )?;
                Ok(
                    json!({"shape":[b.shape()[0],3,b.shape()[1]/3],"data":b.values().iter().map(|v|[v.re,v.im]).collect::<Vec<_>>()}),
                )
            };
            match (basis("tx", &mut check), basis("rx", &mut check)) {
                (Ok(tx), Ok(rx)) => {
                    json!({"id":input.id,"ok":true,"tx":pairs(&v.tx.with_lens),"rx":pairs(&v.rx.with_lens),"bare_tx":pairs(&v.tx.bare),"bare_rx":pairs(&v.rx.bare),"basis_tx":tx,"basis_rx":rx})
                }
                (Err(e), _) | (_, Err(e)) => json!({"id":input.id,"ok":false,"error":e.message}),
            }
        }
        Err(e) => json!({"id":input.id,"ok":false,"error":e.message}),
    }
}
fn main() -> io::Result<()> {
    let mut input = io::stdin().lock();
    let mut output = io::stdout().lock();
    loop {
        let mut line = Vec::new();
        input
            .by_ref()
            .take(16 * 1024 * 1024 + 1)
            .read_until(b'\n', &mut line)?;
        if line.is_empty() {
            break;
        }
        if line.len() > 16 * 1024 * 1024 || !line.ends_with(b"\n") {
            writeln!(
                output,
                "{}",
                json!({"ok":false,"error":"bounded complete JSON line required"})
            )?;
            break;
        }
        writeln!(output, "{}", evaluate(&line))?;
        output.flush()?;
    }
    Ok(())
}
