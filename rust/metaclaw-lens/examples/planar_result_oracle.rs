//! Bounded original-implementation comparison entrypoint; not a runtime service.
use metaclaw_lens::{
    planar_candidate::compile_candidate,
    planar_contract::validate_scene,
    planar_result::{EvaluationIdentity, evaluate},
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::io::{self, BufRead, Read, Write};
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    id: String,
    scene: Value,
    #[serde(default)]
    candidate: Option<Value>,
    operation: String,
}
fn run(line: &[u8]) -> Value {
    let input: Input = match serde_json::from_slice(line) {
        Ok(v) => v,
        Err(e) => return json!({"ok":false,"error":e.to_string()}),
    };
    let start = std::time::Instant::now();
    let mut check = || {
        if start.elapsed().as_secs() > 60 {
            Err(metaclaw_contracts::ApiError::invalid("Oracle deadline"))
        } else {
            Ok(())
        }
    };
    let result = match input.operation.as_str() {
        "validate" => validate_scene(&input.scene),
        "compile" => compile_candidate(
            &input.scene,
            input.candidate.as_ref(),
            &input.id,
            &mut check,
        ),
        "evaluate" => evaluate(
            &input.scene,
            input.candidate.as_ref(),
            EvaluationIdentity {
                run_id: &input.id,
                new_candidate_id: &input.id,
                created_at: "2026-10-13T00:00:00.000Z",
            },
            &mut check,
            &mut |_| {},
        ),
        "evaluate_pngf" | "evaluate_hybrid" => {
            let identity = EvaluationIdentity {
                run_id: &input.id,
                new_candidate_id: &input.id,
                created_at: "2026-10-13T00:00:00.000Z",
            };
            if input.operation == "evaluate_pngf" {
                metaclaw_lens::pngf_result::evaluate(
                    &input.scene,
                    input.candidate.as_ref(),
                    identity,
                    &mut check,
                    &mut |_| {},
                )
            } else {
                metaclaw_lens::pngf_result::evaluate_hybrid(
                    &input.scene,
                    input.candidate.as_ref(),
                    identity,
                    &mut check,
                    &mut |_| {},
                )
            }
        }
        _ => Err(metaclaw_contracts::ApiError::invalid(
            "Unknown oracle operation",
        )),
    };
    match result {
        Ok(value) => json!({"id":input.id,"ok":true,"value":value}),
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
                json!({"ok":false,"error":"Bounded complete JSON line required"})
            )?;
            break;
        }
        writeln!(output, "{}", run(&line))?;
        output.flush()?;
    }
    Ok(())
}
