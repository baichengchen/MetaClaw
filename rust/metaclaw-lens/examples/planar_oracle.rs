//! planar_oracle: newline-delimited JSON test oracle for the planar lens port.
//!
//! Reads one JSON request per line on stdin and writes one JSON response per
//! line on stdout, so the coordinator can compare `aperture_elements`,
//! `excitation_weights`, `element_response`, `source_basis` and `source_fields`
//! against python/metaclaw_solvers/lens/analytical.py on the same validated
//! scenes. Test tool only: no filesystem paths, no network, no state kept
//! between lines, relative analytical units, not a full-wave, H-field or power
//! qualification. Every library error is returned as an error object; the
//! process never panics on request content.
//!
//! Request (one object per line; all keys except `scene` optional):
//!
//! ```json
//! {"id": 7,
//!  "scene": {"tx": {...}, "rx": {...}, "reference_frequency_Hz": 2.8e10, "beams": [{...}]},
//!  "beam": 0,
//!  "frequency_Hz": 3.0e10,
//!  "points_m": [[0.0, 0.0, 0.2], [0.03, -0.02, 0.25]],
//!  "apertures": ["tx", "rx"],
//!  "outputs": ["elements", "response", "weights", "basis", "fields"]}
//! ```
//!
//! * `beam`: index into `scene.beams` (default 0) or an inline beam object
//!   with `tx` / `rx` excitation states.
//! * `frequency_Hz`: evaluation frequency, default `scene.reference_frequency_Hz`.
//! * `points_m`: observation points, default `[]` (basis and fields are then
//!   empty); at most 65 536 points per request.
//! * `apertures`: default whichever of `tx` / `rx` the scene declares.
//! * `outputs`: default all five.
//!
//! Single-aperture form: replace `scene` by `aperture` (an aperture object) and
//! optionally `state` (an excitation state). It is evaluated as `tx` with
//! `reference_frequency_Hz` taken from the request (default: `frequency_Hz`).
//!
//! Response (one object per request line, in order):
//!
//! ```json
//! {"id": 7, "ok": true, "frequency_Hz": 3.0e10, "reference_frequency_Hz": 2.8e10,
//!  "tx": {"receive": false,
//!         "elements_m": [[x, y, z], ...],
//!         "response": [re, im],
//!         "weights": [[re, im], ...],
//!         "basis": {"shape": [P, 3, N], "data": [[re, im], ...]},
//!         "fields": [[[re, im], [re, im], [re, im]], ...]},
//!  "rx": {...}}
//! ```
//!
//! Complex numbers are `[real, imag]`. `basis.data` is flattened in C order
//! `(point, component, element)`, i.e. entry `(p, c, n)` is at
//! `(p * 3 + c) * N + n`, the NumPy `[P, 3, N]` layout. `weights` are the
//! unit-L2 excitation of `beam[key]` with `receive = (key == "rx")`, so
//! explicit `rx` weights are conjugated exactly as the reference does.
//! Any output that fails is replaced by `{"error": {"code": ..., "message": ...}}`
//! and `ok` becomes false; a request that cannot be evaluated at all answers
//! `{"id": ..., "ok": false, "error": {"code": ..., "message": ...}}`. Lines
//! above 32 MiB, more than 65 536 points or a basis above 2^20 complex entries
//! are refused with such an error object. Blank lines are skipped.
use metaclaw_contracts::ApiError;
use metaclaw_lens::planar_fields::{element_response, source_basis, source_fields};
use metaclaw_lens::planar_weights::{aperture_elements, excitation_weights};
use num_complex::Complex64;
use serde_json::{Map, Value, json};
use std::io::{self, BufRead, Read, Write};

/// Largest accepted request line (bytes, newline included).
const MAX_LINE_BYTES: usize = 32 << 20;
/// Largest accepted `points_m` list.
const MAX_POINTS: usize = 65_536;
/// Largest basis (`points * 3 * elements` complex entries) serialized per aperture.
const MAX_BASIS_OUTPUT_ENTRIES: usize = 1 << 20;
const OUTPUTS: [&str; 5] = ["elements", "response", "weights", "basis", "fields"];

fn invalid(message: impl Into<String>) -> ApiError {
    ApiError::invalid(message)
}

fn pair(z: Complex64) -> Value {
    json!([z.re, z.im])
}

fn error_value(error: &ApiError) -> Value {
    json!({"error": {"code": error.code, "message": error.message}})
}

fn response_line(id: Value, body: Result<Value, ApiError>) -> Value {
    match body {
        Ok(mut body) => {
            body["id"] = id;
            body
        }
        Err(error) => {
            json!({"id": id, "ok": false, "error": {"code": error.code, "message": error.message}})
        }
    }
}

fn points(value: Option<&Value>) -> Result<Vec<[f64; 3]>, ApiError> {
    let items = match value {
        None | Some(Value::Null) => return Ok(Vec::new()),
        Some(Value::Array(items)) => items,
        Some(_) => return Err(invalid("points_m must be a list of [x, y, z] triples")),
    };
    if items.len() > MAX_POINTS {
        return Err(invalid(format!(
            "points_m exceeds the {MAX_POINTS}-point oracle cap"
        )));
    }
    items
        .iter()
        .map(|item| {
            let Some(xyz) = item.as_array() else {
                return Err(invalid("points_m entries must be [x, y, z]"));
            };
            if xyz.len() != 3 {
                return Err(invalid("points_m entries must be [x, y, z]"));
            }
            let mut out = [0.0; 3];
            for (slot, v) in out.iter_mut().zip(xyz) {
                *slot = v
                    .as_f64()
                    .ok_or_else(|| invalid("points_m entries must be numbers"))?;
            }
            Ok(out)
        })
        .collect()
}

fn outputs(value: Option<&Value>) -> Result<Vec<&'static str>, ApiError> {
    let items = match value {
        None | Some(Value::Null) => return Ok(OUTPUTS.to_vec()),
        Some(Value::Array(items)) => items,
        Some(_) => return Err(invalid("outputs must be a list of output names")),
    };
    let mut chosen = Vec::new();
    for item in items {
        let name = item
            .as_str()
            .ok_or_else(|| invalid("outputs must be strings"))?;
        let known = OUTPUTS
            .iter()
            .copied()
            .find(|&o| o == name)
            .ok_or_else(|| {
                invalid(format!(
                    "unknown output {name:?}; expected one of {OUTPUTS:?}"
                ))
            })?;
        if !chosen.contains(&known) {
            chosen.push(known);
        }
    }
    Ok(chosen)
}

fn apertures(value: Option<&Value>, scene: &Value) -> Result<Vec<&'static str>, ApiError> {
    match value {
        None | Some(Value::Null) => Ok(["tx", "rx"]
            .into_iter()
            .filter(|key| scene.get(key).is_some_and(Value::is_object))
            .collect()),
        Some(Value::Array(items)) => items
            .iter()
            .map(|item| match item.as_str() {
                Some("tx") => Ok("tx"),
                Some("rx") => Ok("rx"),
                _ => Err(invalid("apertures must contain only \"tx\" or \"rx\"")),
            })
            .collect(),
        Some(_) => Err(invalid("apertures must be a list")),
    }
}

fn beam_index(scene: &Value, index: usize) -> Result<Value, ApiError> {
    scene
        .get("beams")
        .and_then(Value::as_array)
        .and_then(|beams| beams.get(index))
        .filter(|beam| beam.is_object())
        .cloned()
        .ok_or_else(|| invalid(format!("scene.beams[{index}] is not a beam object")))
}

fn select_beam(scene: &Value, value: Option<&Value>) -> Result<Value, ApiError> {
    match value {
        None | Some(Value::Null) => beam_index(scene, 0),
        Some(Value::Number(n)) => {
            let index = n
                .as_u64()
                .and_then(|i| usize::try_from(i).ok())
                .ok_or_else(|| invalid("beam index must be a non-negative integer"))?;
            beam_index(scene, index)
        }
        Some(beam @ Value::Object(_)) => Ok(beam.clone()),
        Some(_) => Err(invalid(
            "beam must be an index into scene.beams or a beam object",
        )),
    }
}

/// `Err` when absent (the reference indexes `spec["reference_frequency_Hz"]`),
/// `Ok(None)` for JSON null (the reference's `None`: use the evaluation frequency).
fn reference_frequency(scene: &Value) -> Result<Option<f64>, ApiError> {
    match scene.get("reference_frequency_Hz") {
        None => Err(invalid("scene.reference_frequency_Hz is required")),
        Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_f64()
            .map(Some)
            .ok_or_else(|| invalid("scene.reference_frequency_Hz must be a number")),
    }
}

fn record(
    section: &mut Map<String, Value>,
    ok: &mut bool,
    name: &str,
    result: Result<Value, ApiError>,
) {
    match result {
        Ok(value) => {
            section.insert(name.to_string(), value);
        }
        Err(error) => {
            *ok = false;
            section.insert(name.to_string(), error_value(&error));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn aperture_section(
    scene: &Value,
    beam: &Value,
    key: &str,
    frequency: f64,
    reference: &Result<Option<f64>, ApiError>,
    points: &[[f64; 3]],
    wanted: &[&str],
    ok: &mut bool,
) -> Value {
    let mut section = Map::new();
    let receive = key == "rx";
    section.insert("receive".to_string(), json!(receive));
    let Some(aperture) = scene.get(key).filter(|a| a.is_object()) else {
        record(
            &mut section,
            ok,
            "aperture",
            Err(invalid(format!("scene.{key} is not an aperture object"))),
        );
        return Value::Object(section);
    };
    let elements = aperture_elements(aperture);
    if wanted.contains(&"elements") {
        let result = elements
            .as_ref()
            .map(|positions| json!(positions))
            .map_err(Clone::clone);
        record(&mut section, ok, "elements_m", result);
    }
    if wanted.contains(&"response") {
        record(
            &mut section,
            ok,
            "response",
            element_response(aperture, frequency).map(pair),
        );
    }
    if wanted.contains(&"weights") {
        let result = reference
            .clone()
            .and_then(|reference| {
                let state = beam.get(key).filter(|s| s.is_object()).ok_or_else(|| {
                    invalid(format!("beam.{key} is not an excitation state object"))
                })?;
                excitation_weights(aperture, state, frequency, reference, receive)
            })
            .map(|weights| Value::Array(weights.into_iter().map(pair).collect()));
        record(&mut section, ok, "weights", result);
    }
    if wanted.contains(&"basis") {
        let result = elements
            .as_ref()
            .map_err(Clone::clone)
            .and_then(|positions| {
                let entries = points
                    .len()
                    .checked_mul(3)
                    .and_then(|n| n.checked_mul(positions.len()))
                    .ok_or_else(|| invalid("basis entry count overflows"))?;
                if entries > MAX_BASIS_OUTPUT_ENTRIES {
                    return Err(invalid(format!(
                        "basis of {entries} complex entries exceeds the oracle output cap of {MAX_BASIS_OUTPUT_ENTRIES}; request fewer points"
                    )));
                }
                let basis = source_basis(aperture, points, frequency)?;
                let data: Vec<Value> = basis.data().iter().copied().map(pair).collect();
                Ok(json!({"shape": basis.shape(), "data": data}))
            });
        record(&mut section, ok, "basis", result);
    }
    if wanted.contains(&"fields") {
        let result = source_fields(scene, key, beam, points, frequency).map(|fields| {
            Value::Array(
                fields
                    .into_iter()
                    .map(|field| Value::Array(field.into_iter().map(pair).collect()))
                    .collect(),
            )
        });
        record(&mut section, ok, "fields", result);
    }
    Value::Object(section)
}

fn evaluate(request: &Value) -> Result<Value, ApiError> {
    let Some(object) = request.as_object() else {
        return Err(invalid("request must be a JSON object"));
    };
    let (scene, beam) = match (object.get("scene"), object.get("aperture")) {
        (Some(scene), _) => {
            if !scene.is_object() {
                return Err(invalid("scene must be an object"));
            }
            let beam = select_beam(scene, object.get("beam"))?;
            (scene.clone(), beam)
        }
        (None, Some(aperture)) => {
            let reference = object
                .get("reference_frequency_Hz")
                .or_else(|| object.get("frequency_Hz"))
                .cloned()
                .unwrap_or(Value::Null);
            let state = object.get("state").cloned().unwrap_or(Value::Null);
            (
                json!({"tx": aperture, "reference_frequency_Hz": reference}),
                json!({"tx": state}),
            )
        }
        (None, None) => {
            return Err(invalid(
                "request needs a scene (with beams) or an aperture (with state)",
            ));
        }
    };
    let frequency = match object
        .get("frequency_Hz")
        .or_else(|| scene.get("reference_frequency_Hz"))
    {
        Some(value) => value
            .as_f64()
            .ok_or_else(|| invalid("frequency_Hz must be a number"))?,
        None => {
            return Err(invalid(
                "frequency_Hz is required when the scene has no reference_frequency_Hz",
            ));
        }
    };
    let points = points(object.get("points_m"))?;
    let wanted = outputs(object.get("outputs"))?;
    let keys = apertures(object.get("apertures"), &scene)?;
    let reference = reference_frequency(&scene);
    let mut body = Map::new();
    body.insert("frequency_Hz".to_string(), json!(frequency));
    body.insert(
        "reference_frequency_Hz".to_string(),
        scene
            .get("reference_frequency_Hz")
            .cloned()
            .unwrap_or(Value::Null),
    );
    let mut ok = true;
    for key in keys {
        let section = aperture_section(
            &scene, &beam, key, frequency, &reference, &points, &wanted, &mut ok,
        );
        body.insert(key.to_string(), section);
    }
    body.insert("ok".to_string(), json!(ok));
    Ok(Value::Object(body))
}

/// Discard the remainder of an oversized line without buffering it.
fn skip_line(input: &mut impl BufRead) -> io::Result<()> {
    loop {
        let buffer = input.fill_buf()?;
        if buffer.is_empty() {
            return Ok(());
        }
        match buffer.iter().position(|&b| b == b'\n') {
            Some(position) => {
                input.consume(position + 1);
                return Ok(());
            }
            None => {
                let length = buffer.len();
                input.consume(length);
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
                response_line(
                    Value::Null,
                    Err(invalid(format!(
                        "request line exceeds the {MAX_LINE_BYTES}-byte cap"
                    ))),
                )
            }
            Ok(_) => {
                if line.trim().is_empty() {
                    continue;
                }
                match serde_json::from_str::<Value>(&line) {
                    Ok(request) => {
                        let id = request.get("id").cloned().unwrap_or(Value::Null);
                        response_line(id, evaluate(&request))
                    }
                    Err(error) => response_line(Value::Null, Err(ApiError::from(error))),
                }
            }
            Err(error) if error.kind() == io::ErrorKind::InvalidData => {
                response_line(Value::Null, Err(ApiError::from(error)))
            }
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
