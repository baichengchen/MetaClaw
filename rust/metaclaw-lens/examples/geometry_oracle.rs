//! Differential oracle for `metaclaw_lens::planar_geometry`.
//!
//! Reads one JSON request per line on stdin and writes one JSON response per
//! line on stdout, so the coordinator can run the independent Python reference
//! (`lens_grid`, `goal_points`, `_goal_direction`, `phase_seed`,
//! `observation_points`) on the same objects. No filesystem access.
//!
//! Request: `{"id": string, "scene": validated scene, "beam": beam object,
//! "lens": lens object, "order": integer}`.
//! Response: `{"id", "ok", "grid": {"points", "cells", "active", "area"},
//! "goals": {"points", "weights"}, "direction": [3], "phase": [...],
//! "observation": {"points", "shape"}}`. A section that fails carries
//! `{"error": {"code", "message"}}` instead of its data and `ok` is false.
//! A request line above 16 MiB, or one that is not a JSON object, is answered
//! with an error line and skipped.
use metaclaw_contracts::ApiError;
use metaclaw_lens::planar_geometry::{
    goal_direction, goal_points, lens_grid, observation_points, phase_seed,
};
use serde_json::{Map, Value, json};
use std::io::{self, BufRead, Read, Write};

const MAX_LINE_BYTES: usize = 16 << 20;

/// `{"error": {"code", "message"}}` for one failed section.
fn error_value(error: &ApiError) -> Value {
    json!({"error": {"code": error.code, "message": error.message}})
}

/// Whole-line failure without a request id.
fn failure(message: impl Into<String>) -> Value {
    let error = ApiError::invalid(message);
    json!({"id": Value::Null, "ok": false, "error": {"code": error.code, "message": error.message}})
}

fn section(result: Result<Value, ApiError>) -> Result<Value, Value> {
    result.map_err(|error| error_value(&error))
}

fn record(body: &mut Map<String, Value>, ok: &mut bool, name: &str, result: Result<Value, Value>) {
    let value = result.unwrap_or_else(|error| {
        *ok = false;
        error
    });
    body.insert(name.to_owned(), value);
}

fn member<'a>(request: &'a Value, name: &str) -> Result<&'a Value, Value> {
    request.get(name).filter(|v| v.is_object()).ok_or_else(|| {
        error_value(&ApiError::invalid(format!(
            "request.{name} must be an object"
        )))
    })
}

fn evaluate(request: &Value) -> Value {
    let id = request.get("id").cloned().unwrap_or(Value::Null);
    let scene = member(request, "scene");
    let beam = member(request, "beam");
    let lens = member(request, "lens");
    let order: Result<usize, Value> = request
        .get("order")
        .and_then(Value::as_u64)
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| {
            error_value(&ApiError::invalid(
                "request.order must be a nonnegative integer",
            ))
        });
    let mut body = Map::new();
    let mut ok = true;
    let grid = lens.clone().and_then(|lens| {
        section(lens_grid(lens, order?).map(|grid| {
            json!({"points": grid.points, "cells": grid.cells, "active": grid.active, "area": grid.area})
        }))
    });
    record(&mut body, &mut ok, "grid", grid);
    let goals = scene.clone().and_then(|scene| {
        section(
            goal_points(scene, beam.clone()?)
                .map(|goals| json!({"points": goals.points, "weights": goals.weights})),
        )
    });
    record(&mut body, &mut ok, "goals", goals);
    let direction = scene
        .clone()
        .and_then(|scene| section(goal_direction(scene, beam.clone()?).map(|d| json!(d))));
    record(&mut body, &mut ok, "direction", direction);
    let phase = scene
        .clone()
        .and_then(|scene| section(phase_seed(scene, lens.clone()?).map(|p| json!(p))));
    record(&mut body, &mut ok, "phase", phase);
    let observation =
        scene.and_then(|scene| {
            section(observation_points(scene).map(
                |observation| json!({"points": observation.points, "shape": observation.shape}),
            ))
        });
    record(&mut body, &mut ok, "observation", observation);
    body.insert("id".to_owned(), id);
    body.insert("ok".to_owned(), Value::Bool(ok));
    Value::Object(body)
}

/// Discard the remainder of an oversize line without buffering it.
fn skip_line(input: &mut impl BufRead) -> io::Result<()> {
    loop {
        let buffer = input.fill_buf()?;
        if buffer.is_empty() {
            return Ok(());
        }
        match buffer.iter().position(|&b| b == b'\n') {
            Some(index) => {
                input.consume(index + 1);
                return Ok(());
            }
            None => {
                let len = buffer.len();
                input.consume(len);
            }
        }
    }
}

fn main() {
    let stdin = io::stdin();
    let mut input = stdin.lock();
    let stdout = io::stdout();
    let mut output = io::BufWriter::new(stdout.lock());
    let mut line = String::new();
    loop {
        line.clear();
        let read = input
            .by_ref()
            .take((MAX_LINE_BYTES + 1) as u64)
            .read_line(&mut line);
        let response = match read {
            Ok(0) => break,
            Ok(n) if n > MAX_LINE_BYTES && !line.ends_with('\n') => {
                if skip_line(&mut input).is_err() {
                    break;
                }
                failure(format!(
                    "request line exceeds the {MAX_LINE_BYTES}-byte cap"
                ))
            }
            Ok(_) => {
                if line.trim().is_empty() {
                    continue;
                }
                match serde_json::from_str::<Value>(&line) {
                    Ok(request) if request.is_object() => evaluate(&request),
                    Ok(_) => failure("request must be a JSON object"),
                    Err(error) => failure(error.to_string()),
                }
            }
            Err(error) if error.kind() == io::ErrorKind::InvalidData => failure(error.to_string()),
            Err(_) => break,
        };
        if writeln!(output, "{response}")
            .and_then(|()| output.flush())
            .is_err()
        {
            break;
        }
    }
}
