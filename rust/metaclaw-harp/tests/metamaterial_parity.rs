//! Rust/Python parity for the HARP metamaterial cube package (HARP-033).
//!
//! Fixtures: tests/fixtures/metamaterial/*.json, written by
//! tools/gen_metamaterial_fixtures.py from the retained Python functions in
//! python/metaclaw_solvers/harp/metamaterial/. JSON records are compared
//! structurally: identical keys, identical JSON number kinds (integer versus
//! float), strings and booleans equal, and floats equal or within a relative
//! difference of 1e-12 (values that pass through `log10`, `hypot` or `sqrt`
//! may differ in the last ulp between numpy and the Rust/C runtime). Every
//! test prints the maximum relative float difference it accepted. Refusals
//! must refuse on both sides; messages are compared where noted. This is a
//! numerical port reference only, not solver execution or validation.
#![allow(clippy::neg_cmp_op_on_partial_ord, clippy::needless_range_loop)]
use metaclaw_harp::metamaterial::{
    catalogue, fields, observer, qualification as q, refinement, resources, scene,
};
use serde_json::{Map, Value, json};
use std::path::PathBuf;

const TOLERANCE: f64 = 1e-12;

fn fixture(name: &str) -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/metamaterial")
        .join(name);
    let text = std::fs::read_to_string(&path).expect("fixture written by the generator");
    let value: Value = serde_json::from_str(&text).expect("fixture JSON");
    assert_eq!(value["schema"], "metaclaw.harp-metamaterial-parity/1");
    value
}

#[derive(Default)]
struct Parity {
    compared: usize,
    inexact: usize,
    max_relative: f64,
    max_path: String,
    failures: Vec<String>,
}

impl Parity {
    fn diff(&mut self, path: &str, actual: &Value, expected: &Value) {
        match (actual, expected) {
            (Value::Object(a), Value::Object(e)) => {
                for (key, x) in a {
                    match e.get(key) {
                        Some(y) => self.diff(&format!("{path}.{key}"), x, y),
                        None => self.fail(format!("{path}.{key}: only in Rust")),
                    }
                }
                for key in e.keys().filter(|k| !a.contains_key(*k)) {
                    self.fail(format!("{path}.{key}: only in Python"));
                }
            }
            (Value::Array(a), Value::Array(e)) => {
                if a.len() != e.len() {
                    self.fail(format!("{path}: length {} != {}", a.len(), e.len()));
                    return;
                }
                for (i, (x, y)) in a.iter().zip(e).enumerate() {
                    self.diff(&format!("{path}[{i}]"), x, y);
                }
            }
            (Value::Number(x), Value::Number(y)) => {
                self.compared += 1;
                if x.is_f64() != y.is_f64() {
                    self.fail(format!("{path}: number kind {x} != {y}"));
                } else if !x.is_f64() {
                    if x != y {
                        self.fail(format!("{path}: {x} != {y}"));
                    }
                } else {
                    let (a, b) = (x.as_f64().unwrap(), y.as_f64().unwrap());
                    if a != b {
                        let relative = (a - b).abs() / a.abs().max(b.abs());
                        self.inexact += 1;
                        if relative > self.max_relative {
                            self.max_relative = relative;
                            self.max_path = path.to_owned();
                        }
                        if relative
                            .partial_cmp(&TOLERANCE)
                            .is_none_or(std::cmp::Ordering::is_gt)
                        {
                            self.fail(format!("{path}: {a:e} != {b:e} (relative {relative:e})"));
                        }
                    }
                }
            }
            _ => {
                if actual != expected {
                    self.fail(format!("{path}: {actual} != {expected}"));
                }
            }
        }
    }
    fn fail(&mut self, message: String) {
        if self.failures.len() < 60 {
            self.failures.push(message);
        }
    }
    /// Compare a Rust result with a Python `{ok}` / `{error}` outcome.
    fn outcome(
        &mut self,
        path: &str,
        actual: Result<Value, String>,
        expected: &Value,
        messages: bool,
    ) {
        match (actual, expected.get("ok"), expected.get("error")) {
            (Ok(a), Some(e), _) => self.diff(path, &a, e),
            (Err(a), _, Some(e)) => {
                let text = e.as_str().unwrap_or_default();
                let python = text.split_once(": ").map_or(text, |(_, m)| m);
                if messages && a != python {
                    self.fail(format!("{path}: message {a:?} != {python:?}"));
                }
            }
            (Ok(a), _, Some(e)) => self.fail(format!(
                "{path}: Rust accepted ({a}) but Python refused: {e}"
            )),
            (Err(a), Some(_), _) => {
                self.fail(format!("{path}: Rust refused ({a}) but Python accepted"))
            }
            _ => self.fail(format!("{path}: malformed expected outcome")),
        }
    }
    fn finish(self, label: &str) {
        println!(
            "{label}: {} numbers compared, {} not bitwise, max relative difference {:e} at {}",
            self.compared, self.inexact, self.max_relative, self.max_path
        );
        assert!(
            self.failures.is_empty(),
            "{label} parity failures:\n{}",
            self.failures.join("\n")
        );
    }
}

fn strings(value: &Value) -> Vec<String> {
    value
        .as_array()
        .expect("list")
        .iter()
        .map(|v| v.as_str().expect("text").to_owned())
        .collect()
}
fn floats(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .expect("list")
        .iter()
        .map(|v| v.as_f64().expect("number"))
        .collect()
}
fn anchor() -> Value {
    json!({"kind":"conductivity_anchor","anchor_hz":2.45e9})
}
fn level_scene(level: usize) -> Value {
    scene::build_scene(&anchor(), &[], level, 0, 0, None).expect("canonical scene")
}
/// Remove the Python-only constant `caveat` and wall-clock fields.
fn strip_times(value: &Value) -> Value {
    match value {
        Value::Object(o) => Value::Object(
            o.iter()
                .filter(|(k, _)| {
                    !["checked_at", "measured_at", "read_at", "caveat"].contains(&k.as_str())
                })
                .map(|(k, v)| (k.clone(), strip_times(v)))
                .collect(),
        ),
        Value::Array(a) => Value::Array(a.iter().map(strip_times).collect()),
        other => other.clone(),
    }
}

// --- scene -------------------------------------------------------------------

fn compact_scene(value: &Value) -> Value {
    let mut out = value.clone();
    let rows: Vec<Value> = value["conductors"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            assert_eq!(row["kind"], "sheet");
            assert_eq!(row.as_object().unwrap().len(), 4);
            json!([row["id"], row["role"], row["bounds_m"]])
        })
        .collect();
    out.as_object_mut().unwrap().remove("conductors");
    out["conductor_rows"] = json!(rows);
    out
}

#[test]
fn scene_matches_python() {
    let f = fixture("scene.json");
    let mut p = Parity::default();
    let ma = q::ma_tiles();
    let full = scene::build_scene(&anchor(), &ma, 0, 0, 0, None).unwrap();
    p.diff("full_scene", &compact_scene(&full), &f["full_scene"]);
    let independent = [
        "schema",
        "id",
        "units",
        "dielectrics",
        "conductors",
        "ports",
        "frequencies_hz",
        "targets",
        "boundary",
    ];
    for (i, case) in f["variants"].as_array().unwrap().iter().enumerate() {
        let args = &case["args"];
        let built = scene::build_scene(
            &args["loss_model"],
            &strings(&args["initial_tile_ids"]),
            args["mesh_level"].as_u64().unwrap() as usize,
            args["exterior_extra_cells"].as_u64().unwrap() as usize,
            args["revision"].as_u64().unwrap(),
            args["name"].as_str(),
        )
        .unwrap();
        for key in independent {
            assert_eq!(
                built[key], full[key],
                "variant {i}: {key} is level-independent"
            );
        }
        for key in [
            "revision",
            "name",
            "initial_conductor_ids",
            "materials",
            "mesh",
        ] {
            p.diff(&format!("variants[{i}].{key}"), &built[key], &case[key]);
        }
        let mut provenance = f["full_scene"]["provenance"].clone();
        for (k, v) in case["provenance_delta"].as_object().unwrap() {
            provenance[k] = v.clone();
        }
        for k in strings(&case["provenance_removed"]) {
            provenance.as_object_mut().unwrap().remove(&k);
        }
        p.diff(
            &format!("variants[{i}].provenance"),
            &built["provenance"],
            &provenance,
        );
    }
    for (i, case) in f["census"].as_array().unwrap().iter().enumerate() {
        let a = &case["args"];
        let census = scene::mesh_census(
            a[0].as_u64().unwrap() as usize,
            a[1].as_u64().unwrap() as usize,
            a[2].as_f64().unwrap(),
            a[3].as_f64().unwrap(),
        )
        .unwrap();
        p.diff(&format!("census[{i}]"), &census, &case["census"]);
    }
    for (i, case) in f["loss_models"].as_array().unwrap().iter().enumerate() {
        p.outcome(
            &format!("loss_models[{i}]"),
            scene::loss_model(&case["input"]),
            &case["output"],
            true,
        );
    }
    for (i, case) in f["build_refusals"].as_array().unwrap().iter().enumerate() {
        let a = &case["args"];
        let ids = a.get("initial_tile_ids").map(strings).unwrap_or_default();
        let result = scene::build_scene(
            &anchor(),
            &ids,
            a.get("mesh_level").and_then(Value::as_u64).unwrap_or(0) as usize,
            a.get("exterior_extra_cells")
                .and_then(Value::as_u64)
                .unwrap_or(0) as usize,
            0,
            a.get("name")
                .and_then(Value::as_str)
                .or(Some(scene::DEFAULT_NAME)),
        );
        p.outcome(
            &format!("build_refusals[{i}]"),
            result,
            &case["output"],
            false,
        );
    }
    assert_eq!(
        scene::tiles().len() as u64,
        f["tile_count"].as_u64().unwrap()
    );
    assert_eq!(
        scene::design_tile_ids().len() as u64,
        f["design_tile_count"].as_u64().unwrap()
    );
    let rows = &f["full_scene"]["conductor_rows"];
    for (tile, row) in scene::tiles().iter().zip(rows.as_array().unwrap()) {
        assert_eq!(
            json!([tile.id, tile.role(), tile.bounds_m]),
            *row,
            "tile roster order"
        );
    }
    for row in f["mirror"].as_array().unwrap() {
        let id = row[0].as_str().unwrap();
        p.diff(
            &format!("mirror.{id}"),
            &json!(scene::mirror_x_tile_id(id).unwrap()),
            &row[1],
        );
    }
    for case in f["exterior"].as_array().unwrap() {
        let k = case["extra"].as_u64().unwrap() as usize;
        p.diff(
            "exterior.widths",
            &json!(scene::exterior_widths_mm(k).unwrap()),
            &case["widths_mm"],
        );
        p.diff(
            "exterior.air",
            &json!(scene::exterior_air_mm(k).unwrap()),
            &case["air_mm"],
        );
    }
    for k in [0usize, 8] {
        p.diff(
            &format!("contract_axes_mm.{k}"),
            &json!(scene::contract_axes_mm(k).unwrap()),
            &f["contract_axes_mm"][k.to_string()],
        );
    }
    for level in scene::MESH_LEVELS {
        p.diff(
            &format!("mesh_recipe.{level}"),
            &json!(scene::mesh_recipe(level)),
            &f["mesh_recipe"][level.to_string()],
        );
        p.diff(
            &format!("level_mesh_revision.{level}"),
            &json!(scene::level_mesh_revision(level)),
            &f["level_mesh_revision"][level.to_string()],
        );
    }
    for row in f["conductivity"].as_array().unwrap() {
        let v = floats(row);
        p.diff(
            "conductivity",
            &json!(scene::conductivity_s_per_m(v[0], v[1], v[2])),
            &row[3],
        );
    }
    let ids: Vec<String> = ["top:1:1", "front:4:2", "top:1:1"]
        .map(str::to_owned)
        .to_vec();
    p.diff("candidate", &scene::candidate("c-1", &ids), &f["candidate"]);
    assert!(scene::mesh_axes_m(7, 0).is_err() && scene::exterior_widths_mm(9).is_err());
    // Census, recipes and correspondence are the per-level entries checked above.
    let mut configuration = scene::mesh_configuration().unwrap();
    for level in scene::MESH_LEVELS {
        let key = level.to_string();
        assert_eq!(f["census"][level]["args"], json!([level, 0, 20.0, 1.0]));
        p.diff(
            &format!("mesh_configuration.census.{level}"),
            &configuration["census"][&key],
            &f["census"][level]["census"],
        );
        assert_eq!(
            configuration["correspondence"][&key],
            json!(scene::MESH_CORRESPONDENCE[level])
        );
        if let Some(recipe) = scene::mesh_recipe(level) {
            assert_eq!(configuration["recipes"][&key], recipe);
        }
    }
    let object = configuration.as_object_mut().unwrap();
    for key in ["census", "recipes", "correspondence"] {
        object.remove(key);
    }
    p.diff(
        "mesh_configuration",
        &configuration,
        &f["mesh_configuration"],
    );
    p.finish("scene");
}

// --- observer ------------------------------------------------------------------

#[test]
fn observer_matches_python() {
    let f = fixture("observer.json");
    let mut p = Parity::default();
    p.diff(
        "region_ids",
        &json!(observer::region_ids()),
        &f["region_ids"],
    );
    p.diff(
        "protocol",
        &observer::protocol(None).unwrap(),
        &f["protocol"],
    );
    let placeholder = observer::request(Some(&observer::admission_placeholder_floors())).unwrap();
    p.diff(
        "placeholder_floors",
        &json!([
            placeholder["source_floor_abs_v_s"],
            placeholder["source_floor_relative"]
        ]),
        &f["placeholder_floors"],
    );
    p.outcome(
        "incomplete_request",
        observer::request(Some(&json!({"source_floor_abs_v_s":1e-12}))),
        &f["incomplete_request"],
        true,
    );
    p.diff(
        "field_declaration",
        &observer::field_declaration(),
        &f["field_declaration"],
    );
    for region in observer::regions() {
        let mut row = region.to_json();
        let object = row.as_object_mut().unwrap();
        assert_eq!(object.remove("region_id").unwrap(), json!(region.region_id));
        assert_eq!(region.region_id.split('_').next().unwrap(), region.face);
        object.remove("face");
        p.diff(
            &format!("regions.{}", region.region_id),
            &row,
            &f["protocol"]["regions"][&region.region_id],
        );
    }
    for row in f["region_of_tile"].as_array().unwrap() {
        let id = row[0].as_str().unwrap();
        let actual = observer::region_of_tile(id);
        if row[1].is_object() {
            p.outcome(
                &format!("region_of_tile.{id}"),
                actual.map(Value::from),
                &row[1],
                true,
            );
        } else {
            p.diff(
                &format!("region_of_tile.{id}"),
                &json!(actual.unwrap()),
                &row[1],
            );
        }
    }
    for row in f["regions_for_tiles"].as_array().unwrap() {
        p.diff(
            "regions_for_tiles",
            &json!(observer::regions_for_tiles(&strings(&row[0])).unwrap()),
            &row[1],
        );
    }
    for case in f["static_admission"].as_array().unwrap() {
        let level = case["level"].as_u64().unwrap() as usize;
        let extra = case["extra"].as_u64().unwrap() as usize;
        let built = scene::build_scene(&anchor(), &[], level, extra, 0, None).unwrap();
        let out = observer::static_admission(&built, &json!({"duration_ns":20.0}), None).unwrap();
        for (rust, python) in [
            ("cells", "cells"),
            ("point_count", "point_count"),
            ("admission", "admission"),
            ("scalar_observations", "scalar_observations"),
            ("invariant_across_candidates", "invariant_across_candidates"),
        ] {
            p.diff(
                &format!("static_admission[{level},{extra}].{python}"),
                &out[rust],
                &case[python],
            );
        }
    }
    p.finish("observer");
}

// --- fields --------------------------------------------------------------------

fn derived_sets(f: &Value) -> Vec<Value> {
    let base = f["field_sets"][0].clone();
    let derived = &f["derived"];
    let region = derived["child_region"].as_str().unwrap();
    let mut child = base.clone();
    for (p, point) in observer::points().iter().enumerate() {
        let factor = if observer::region_of_point(&point.id).unwrap() == region {
            10
        } else {
            1
        };
        for c in 0..6 {
            for fi in 0..3 {
                let pair = &base["peak"][p][c][fi];
                let (re, im) = (pair[0].as_i64().unwrap(), pair[1].as_i64().unwrap());
                let (pi, ci, f2) = (p as i64, c as i64, fi as i64);
                child["peak"][p][c][fi] = json!([
                    factor * (re + (pi + ci + f2) % 3 - 1),
                    factor * (im - ((pi + 2 * ci + f2) % 5 - 2))
                ]);
            }
        }
    }
    let mut invalid = base.clone();
    invalid["source_valid"] = derived["invalid_valid"].clone();
    for p in 0..68 {
        for c in 0..6 {
            invalid["peak"][p][c][1] = Value::Null;
        }
    }
    let order: Vec<usize> = derived["order"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect();
    let components = strings(&derived["components"]);
    let names = strings(&base["components"]);
    let mut permuted = base.clone();
    permuted["components"] = json!(components);
    permuted["point_ids"] = json!(
        order
            .iter()
            .map(|&i| base["point_ids"][i].clone())
            .collect::<Vec<_>>()
    );
    permuted["peak"] = json!(
        order
            .iter()
            .map(|&i| components
                .iter()
                .map(|n| base["peak"][i][names.iter().position(|m| m == n).unwrap()].clone())
                .collect::<Vec<_>>())
            .collect::<Vec<_>>()
    );
    vec![base, child, invalid, permuted]
}

fn sample_rows(evidence: &Value, sample: &[String]) -> Value {
    let mut out = evidence.clone();
    out["rows"] = json!(
        evidence["rows"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|r| sample.contains(&r["region_id"].as_str().unwrap().to_owned()))
            .cloned()
            .collect::<Vec<_>>()
    );
    out
}
fn sample_regions(regions: &Value, sample: &[String]) -> Value {
    Value::Object(
        regions
            .as_object()
            .unwrap()
            .iter()
            .filter(|(k, _)| sample.contains(k))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect::<Map<_, _>>(),
    )
}

#[test]
fn fields_match_python() {
    let f = fixture("fields.json");
    let mut p = Parity::default();
    let sets = derived_sets(&f);
    let sample = strings(&f["region_sample"]);
    for row in f["clamped_db"].as_array().unwrap() {
        let (v, r) = (row[0].as_f64().unwrap(), row[1].as_f64().unwrap());
        let (db, clamped) = fields::clamped_db(v, r);
        p.diff("clamped_db", &json!([db.to_json(), clamped]), &row[2]);
        let (level, clamped) = fields::level(v, r);
        p.diff("level", &json!([level, clamped]), &row[3]);
    }
    let arrays: Vec<fields::FieldArrays> = sets
        .iter()
        .map(|s| fields::FieldArrays::from_json(s).unwrap())
        .collect();
    let outputs: Vec<(Value, Value)> = (0..4)
        .map(|i| {
            fields::region_metrics(&arrays[i], &format!("cand-{i}"), &format!("run-{i}")).unwrap()
        })
        .collect();
    for case in f["region_metrics"].as_array().unwrap() {
        let i = case["set"].as_u64().unwrap() as usize;
        if !case["evidence"].is_null() {
            p.diff(
                &format!("region_metrics[{i}].evidence"),
                &sample_rows(&outputs[i].0, &sample),
                &case["evidence"],
            );
        }
        if !case["detail"].is_null() {
            let mut detail = outputs[i].1.clone();
            detail["regions"] = sample_regions(&detail["regions"], &sample);
            p.diff(
                &format!("region_metrics[{i}].detail"),
                &detail,
                &case["detail"],
            );
        }
    }
    let renamed = serde_json::to_string(&outputs[3].0)
        .unwrap()
        .replace("cand-3", "cand-0")
        .replace("run-3", "run-0");
    assert_eq!(
        serde_json::from_str::<Value>(&renamed).unwrap(),
        outputs[0].0,
        "permuted roster gives the base numbers"
    );
    for case in f["region_metric_errors"].as_array().unwrap() {
        let mut changed = sets[0].clone();
        match case["change"].as_str().unwrap() {
            "frequencies" => {
                changed["frequencies_hz"] = json!([2450000000u64, 5500000000u64, 6000000000u64])
            }
            "short_validity" => changed["source_valid"] = json!([true, true]),
            "nonfinite" => changed["peak"][5][1][0] = Value::Null,
            other => panic!("unknown change {other}"),
        }
        let result = fields::FieldArrays::from_json(&changed)
            .and_then(|a| fields::region_metrics(&a, "x", "y"))
            .map(|(e, _)| e);
        p.outcome(
            &format!("region_metric_errors.{}", case["change"]),
            result,
            &case["output"],
            true,
        );
    }
    for (i, case) in f["tail"].as_array().unwrap().iter().enumerate() {
        let history: Vec<Vec<f64>> = case["history"]
            .as_array()
            .unwrap()
            .iter()
            .map(floats)
            .collect();
        let times = (!case["times"].is_null()).then(|| floats(&case["times"]));
        let out = fields::tail_indicator(
            &history,
            times.as_deref(),
            case["fraction"].as_f64().unwrap(),
        )
        .unwrap();
        p.diff(&format!("tail[{i}]"), &out, &case["output"]);
    }
    let with_fields = |record: &Value, index: &Value| {
        let mut out = record.clone();
        out["fields"] = index
            .as_u64()
            .map_or(Value::Null, |i| sets[i as usize].clone());
        out
    };
    for (i, case) in f["measured_effect"].as_array().unwrap().iter().enumerate() {
        let parent = with_fields(&case["parent"], &case["parent_fields"]);
        let child = with_fields(&case["child"], &case["child_fields"]);
        let threshold =
            (!case["min_improvement_db"].is_null()).then_some(&case["min_improvement_db"]);
        let result =
            fields::measured_effect(&parent, &child, &strings(&case["region_ids"]), threshold).map(
                |mut out| {
                    if !out["fields"].is_null() {
                        out["fields"]["regions"] =
                            sample_regions(&out["fields"]["regions"], &sample);
                    }
                    out
                },
            );
        p.outcome(
            &format!("measured_effect[{i}]"),
            result,
            &case["output"],
            true,
        );
    }
    let items: Vec<Value> = f["items"].as_array().unwrap().clone();
    for (i, case) in f["heuristic_preference"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        let evidence = case["evidence_case"]
            .as_u64()
            .map_or(Value::Null, |c| outputs[c as usize].0.clone());
        let targets = case["targets"].as_array().unwrap().clone();
        let out = fields::heuristic_preference(
            &evidence,
            &targets,
            &items,
            case["parent_candidate_id"].as_str().unwrap(),
        )
        .unwrap();
        p.diff(&format!("heuristic_preference[{i}]"), &out, &case["output"]);
    }
    p.finish("fields");
}

// --- qualification -------------------------------------------------------------

fn apply_ops(value: &Value, ops: &Value) -> Value {
    let mut out = value.clone();
    for op in ops.as_array().unwrap() {
        let kind = op[0].as_str().unwrap();
        if kind == "replace" {
            out = op[2].clone();
            continue;
        }
        let path = op[1].as_array().unwrap();
        let mut target = &mut out;
        for key in &path[..path.len() - 1] {
            target = match key {
                Value::String(k) => &mut target[k.as_str()],
                n => &mut target[n.as_u64().unwrap() as usize],
            };
        }
        let last = &path[path.len() - 1];
        match (kind, last) {
            ("set", Value::String(k)) => target[k.as_str()] = op[2].clone(),
            ("set", n) => target[n.as_u64().unwrap() as usize] = op[2].clone(),
            ("remove", Value::String(k)) => {
                target.as_object_mut().unwrap().remove(k);
            }
            ("remove", n) => {
                target
                    .as_array_mut()
                    .unwrap()
                    .remove(n.as_u64().unwrap() as usize);
            }
            ("append", Value::String(k)) => target[k.as_str()]
                .as_array_mut()
                .unwrap()
                .push(op[2].clone()),
            _ => panic!("unknown op {op}"),
        }
    }
    out
}

fn spec_f64(spec: &Value, key: &str, default: f64) -> f64 {
    spec.get(key).and_then(Value::as_f64).unwrap_or(default)
}

/// Same exact binary-fraction arithmetic as the generator's `_build_fields`.
fn build_fields(spec: &Value) -> Value {
    let (scale, shift, raw_scale) = (
        spec_f64(spec, "scale", 1.),
        spec_f64(spec, "shift", 0.),
        spec_f64(spec, "raw_scale", 1.),
    );
    let zero_e = spec.get("zero_e").and_then(Value::as_bool).unwrap_or(false);
    let valid: Vec<bool> = spec
        .get("valid")
        .map(|v| {
            v.as_array()
                .unwrap()
                .iter()
                .map(|b| b.as_bool().unwrap())
                .collect()
        })
        .unwrap_or(vec![true, true, true]);
    let components = ["Ex", "Ez", "Hy"];
    let (mut peak, mut raw) = (Vec::new(), Vec::new());
    for p in 0..1 {
        let (mut prow, mut rrow) = (Vec::new(), Vec::new());
        for (c, name) in components.iter().enumerate() {
            let (mut pc, mut rc) = (Vec::new(), Vec::new());
            for (fi, &is_valid) in valid[..3].iter().enumerate() {
                let (cf, ff, pf) = (c as f64, fi as f64, p as f64);
                let mut value = [
                    scale * (((1. + 0.25 * cf) + 0.125 * ff) + pf) + shift * (c + 1) as f64,
                    scale * (0.5 - 0.125 * cf) - shift * ff,
                ];
                if zero_e && name.starts_with('E') {
                    value = [0., 0.];
                }
                pc.push(if is_valid { json!(value) } else { Value::Null });
                rc.push(json!([
                    raw_scale * value[0] / 4.,
                    raw_scale * value[1] / 4.
                ]));
            }
            prow.push(json!(pc));
            rrow.push(json!(rc));
        }
        peak.push(json!(prow));
        raw.push(json!(rrow));
    }
    json!({"point_ids":spec.get("point_ids").cloned().unwrap_or(json!(["p0"])),"components":components,
        "frequencies_hz":observer::FREQUENCIES_HZ,"peak":peak,"raw_dft":raw,"source_valid":valid})
}

/// Same exact arithmetic as the generator's `_build_record`.
fn build_record(spec: &Value) -> Option<Value> {
    if spec.is_null() {
        return None;
    }
    let r = &spec["record"];
    let delta = spec_f64(r, "delta", 0.);
    let ratio = r.get("ratio").cloned().unwrap_or(json!(1e-4));
    let met: Vec<bool> = r
        .get("met")
        .map(|v| {
            v.as_array()
                .unwrap()
                .iter()
                .map(|b| b.as_bool().unwrap())
                .collect()
        })
        .unwrap_or(vec![true, true, true]);
    let frequencies = [1e9, 2.45e9, 4e9, 5.5e9, 6.5e9, 7e9];
    let s11: Vec<Value> = (0..frequencies.len())
        .map(|i| {
            let x = i as f64;
            json!([0.5 - x / 16. + delta * (i % 3) as f64, x / 8. - delta])
        })
        .collect();
    let targets: Vec<Value> = scene::TARGETS_HZ
        .iter()
        .zip(&met)
        .map(|(f, m)| json!({"frequency_hz":f,"s11_db":if *m {-12.0} else {-5.0},"met":m}))
        .collect();
    let value = met.iter().fold(0.0, |s, m| s + if *m { 0. } else { 5. });
    let mut record = json!({"frequencies_hz":frequencies,"s11":s11,
        "fields":if spec["fields"].is_null() {Value::Null} else {build_fields(&spec["fields"])},
        "objective":{"value":value,"targets":targets},
        "reuse":{"kind":r.get("kind").cloned().unwrap_or(json!("warm"))},
        "binding":{"lowered_selected_count":r.get("selected").cloned().unwrap_or(json!(10))}});
    if r.get("tail").and_then(Value::as_bool).unwrap_or(true) {
        record["tail"] = json!({"ratio":ratio});
    }
    if let Some(frequencies) = r.get("frequencies_hz") {
        record["frequencies_hz"] = frequencies.clone();
    }
    Some(record)
}

struct ScriptedRunner {
    script: Value,
    events: Vec<Value>,
}
impl q::VariantRunner for ScriptedRunner {
    fn run(&mut self, request: q::RunRequest<'_>) -> (Option<Value>, Value) {
        let entry = &self.script[request.variant_id];
        let mut receipt = entry["receipt"].clone();
        receipt["request"] = json!({"request_id":request.request_id,
            "folder":request.output_dir.file_name().unwrap().to_str().unwrap(),"run_id":request.run_id,
            "cold":request.cold,"timeout_s":request.timeout_s,"candidate_id":request.candidate["id"],
            "tiles":request.candidate["conductor_ids"].as_array().unwrap().len()});
        self.events
            .push(json!({"event":"run","variant_id":request.variant_id}));
        (build_record(&entry["record"]), receipt)
    }
    fn events(&self) -> Vec<Value> {
        self.events.clone()
    }
}

fn summary(report: &Value) -> Value {
    let outcomes: Vec<Value> = report["steps"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            json!([
                r["id"],
                r["outcome"],
                r.get("reason").cloned().unwrap_or(Value::Null)
            ])
        })
        .collect();
    json!({"summary":true,"status":report["status"],"stopped_reason":report["stopped_reason"],"attempts":report["attempts"],
        "native_seconds":report["native_seconds"],"projection":report["projection"],"outcomes":outcomes})
}
fn without_comparisons(report: &Value) -> Value {
    let mut out = report.clone();
    for row in out["steps"].as_array_mut().unwrap() {
        row["comparison"] = json!(!row["comparison"].is_null());
        row["receipt"] = json!({"request":row["receipt"].get("request").cloned().unwrap_or(Value::Null),
            "charged":row["receipt"].get("charged").cloned().unwrap_or(Value::Null)});
    }
    out
}

#[test]
fn qualification_matches_python() {
    let f = fixture("qualification.json");
    let mut p = Parity::default();
    let template = q::policy_template();
    let graded = q::graded_mesh_screen_policy();
    p.diff("policy_template", &template, &f["policy_template"]);
    p.diff("graded_policy", &graded, &f["graded_policy"]);
    let masks =
        json!({"M0":q::m0_tiles(),"MA":q::ma_tiles(),"MB":q::mb_tiles(),"MC":q::mc_tiles()});
    p.diff("masks", &masks, &f["masks"]);
    for (i, case) in f["validate"].as_array().unwrap().iter().enumerate() {
        let source = if case["source"] == "template" {
            &template
        } else {
            &graded
        };
        let policy = apply_ops(source, &case["ops"]);
        let expected = if case["ok"] == true {
            json!({"ok":null})
        } else {
            json!({"error":case["error"]})
        };
        p.outcome(
            &format!("validate[{i}]"),
            q::validate_policy(&policy).map(|_| Value::Null),
            &expected,
            true,
        );
    }
    let placeholder = observer::admission_placeholder_floors();
    let configurations = [
        q::base_configuration(
            &anchor(),
            &["front:4:2".to_owned()],
            &json!({"duration_ns":20.0}),
            "cpu",
            "float32",
            0,
            0,
            true,
            None,
            false,
        ),
        q::base_configuration(
            &json!({"kind":"lossless"}),
            &[],
            &json!({}),
            "cuda:0",
            "float64",
            2,
            1,
            false,
            Some(&placeholder),
            false,
        ),
        q::base_configuration(
            &anchor(),
            &["top:1:1".to_owned()],
            &json!({"dt_scale":0.5}),
            "cpu",
            "float32",
            0,
            0,
            true,
            Some(&placeholder),
            true,
        ),
    ];
    for (i, configuration) in configurations.into_iter().enumerate() {
        let mut configuration = configuration.unwrap();
        if i == 2 {
            assert_eq!(
                configuration["settings"]["field_observer"],
                observer::request(Some(&placeholder)).unwrap()
            );
            configuration["settings"]["field_observer"] = json!("request(placeholder floors)");
        }
        p.diff(
            &format!("base_configuration[{i}]"),
            &configuration,
            &f["base_configuration"][i],
        );
    }
    for (i, case) in f["apply_variant"].as_array().unwrap().iter().enumerate() {
        p.outcome(
            &format!("apply_variant[{i}]"),
            q::apply_variant(&case["base"], &case["variant"]),
            &case["output"],
            true,
        );
    }
    let mut comparisons = Vec::new();
    for (i, case) in f["compare"].as_array().unwrap().iter().enumerate() {
        let a = build_record(&case["reference"]).unwrap();
        let b = build_record(&case["record"]).unwrap();
        let result = q::compare(&a, &b, case["raw_scale"].as_f64());
        comparisons.push(result.clone().ok());
        p.outcome(&format!("compare[{i}]"), result, &case["output"], true);
    }
    for (i, case) in f["judge"].as_array().unwrap().iter().enumerate() {
        let comparison = comparisons[case["comparison"].as_u64().unwrap() as usize]
            .clone()
            .unwrap();
        let result = q::judge(&comparison, &case["gate"]).map(|(o, d)| json!([o, d]));
        p.outcome(&format!("judge[{i}]"), result, &case["output"], true);
    }
    let rule_steps = f["aggregate_rule"]["steps"].as_array().unwrap().clone();
    for (i, case) in f["aggregate_rule"]["rules"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        p.diff(
            &format!("aggregate_rule[{i}]"),
            &q::aggregate_rule(&case["rule"], &rule_steps),
            &case["output"],
        );
    }
    for (i, case) in f["aggregate"].as_array().unwrap().iter().enumerate() {
        p.diff(
            &format!("aggregate[{i}]"),
            &q::aggregate(&case["policy"], &rule_steps),
            &case["aggregate"],
        );
    }
    for (i, case) in f["plan_steps"].as_array().unwrap().iter().enumerate() {
        let sections = strings(&case["sections"]);
        let sections: Vec<&str> = sections.iter().map(String::as_str).collect();
        let tiles = (!case["tiles"].is_null()).then(|| strings(&case["tiles"]));
        let result = q::plan_steps(
            &template,
            &sections,
            tiles.as_deref(),
            case["candidate_id"].as_str(),
        )
        .map(Value::from);
        p.outcome(&format!("plan_steps[{i}]"), result, &case["output"], true);
    }
    for case in f["execute"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let policy = &case["policy"];
        let sections = strings(&case["sections"]);
        let sections: Vec<&str> = sections.iter().map(String::as_str).collect();
        let candidate = &case["candidate"];
        let tiles = (!candidate.is_null()).then(|| strings(&candidate[0]));
        let steps =
            q::plan_steps(policy, &sections, tiles.as_deref(), candidate[1].as_str()).unwrap();
        assert_eq!(
            steps.len() as u64,
            case["step_count"].as_u64().unwrap(),
            "{name} steps"
        );
        let mut runner = ScriptedRunner {
            script: case["script"].clone(),
            events: Vec::new(),
        };
        let ids = |i: usize| format!("req-{i}");
        let options = q::ExecuteOptions {
            out_dir: std::path::Path::new("qualify-out"),
            run_id: "run-q",
            timeout_s: 600.,
            search_record: build_record(&case["search_record"]),
            max_steps: case["max_steps"].as_i64(),
            deadline: None,
            request_ids: if case["request_ids"].is_null() {
                None
            } else {
                Some(&ids)
            },
        };
        let report = q::execute(policy, &steps, &mut runner, options).unwrap();
        let expected = &case["report"];
        let actual = if expected.get("summary").is_some() {
            summary(&report)
        } else {
            without_comparisons(&report)
        };
        p.diff(&format!("execute.{name}"), &actual, expected);
        if let Some(verdict) = case.get("verdict") {
            p.diff(
                &format!("execute.{name}.verdict"),
                &q::final_verdict(policy, &report).unwrap(),
                verdict,
            );
        }
    }
    p.finish("qualification");
}

// --- refinement ----------------------------------------------------------------

fn shifted_scene(value: &Value) -> Value {
    let mut out = value.clone();
    let x = out["conductors"][3]["bounds_m"][0].as_f64().unwrap();
    out["conductors"][3]["bounds_m"][0] = json!(x + 1e-4);
    out["dielectrics"][1]["bounds_m"][5] = json!(0.00123);
    out
}
fn changed_scene(value: &Value) -> Value {
    let mut out = value.clone();
    out["conductors"][7]["role"] = json!("fixed");
    let moved: Vec<f64> = floats(&out["conductors"][9]["bounds_m"])
        .iter()
        .map(|v| v + 0.0001)
        .collect();
    out["conductors"][9]["bounds_m"] = json!(moved);
    out
}

#[test]
fn refinement_matches_python() {
    let f = fixture("refinement.json");
    let mut p = Parity::default();
    let pairs = [
        (0, 1, 0),
        (1, 2, 0),
        (2, 3, 0),
        (3, 4, 0),
        (2, 5, 0),
        (5, 6, 0),
        (0, 6, 0),
        (1, 0, 0),
        (5, 3, 0),
        (6, 3, 0),
        (0, 2, 3),
        (2, 0, 0),
    ];
    for (i, (a, b, extra)) in pairs.iter().enumerate() {
        p.diff(
            &format!("nesting[{i}]"),
            &refinement::nesting(*a, *b, *extra).unwrap(),
            &f["nesting"][i],
        );
    }
    let scenes: std::collections::BTreeMap<usize, Value> = [0, 1, 2, 3, 5, 6]
        .into_iter()
        .map(|l| (l, level_scene(l)))
        .collect();
    for case in f["physical_nodes"].as_array().unwrap() {
        let built = match case["level"].as_u64() {
            Some(level) => scenes[&(level as usize)].clone(),
            None => shifted_scene(&scenes[&0]),
        };
        p.diff(
            &format!("physical_nodes.{}", case["level"]),
            &refinement::physical_nodes(&built).unwrap(),
            &case["output"],
        );
    }
    for case in f["pec_correspondence"].as_array().unwrap() {
        let coarse = &scenes[&(case["coarse"].as_u64().unwrap() as usize)];
        let fine = match case["fine"].as_u64() {
            Some(level) => scenes[&(level as usize)].clone(),
            None => changed_scene(&scenes[&2]),
        };
        p.diff(
            &format!("pec_correspondence.{}-{}", case["coarse"], case["fine"]),
            &refinement::pec_correspondence(coarse, &fine).unwrap(),
            &case["output"],
        );
    }
    for case in f["lowering"].as_array().unwrap() {
        let level = case["level"].as_u64().unwrap() as usize;
        let tiles = match case["mask"].as_str().unwrap() {
            "M0" => q::m0_tiles(),
            "MB" => q::mb_tiles(),
            _ => q::mc_tiles(),
        };
        p.diff(
            &format!("lowering.{level}.{}", case["mask"]),
            &refinement::lowering(&scenes[&level], &tiles).unwrap(),
            &case["output"],
        );
    }
    p.finish("refinement");
}

/// Electrostatic records: structure and counts exact; capacitances within the
/// CG stopping rule (relative 1e-9; the energy is stationary at the solution);
/// the relative residual is the stopping residual of each side's CG (BLAS and
/// Rust dot products round differently), so only its admission is compared.
fn electrostatic_diff(p: &mut Parity, path: &str, actual: &Value, expected: &Value) {
    let mut a = actual.clone();
    let mut e = expected.clone();
    for key in [
        "capacitance_f",
        "capacitance_pf",
        "source_edge_self_capacitance_pf",
        "relative_residual",
    ] {
        let (x, y) = (a[key].as_f64().unwrap(), e[key].as_f64().unwrap());
        if key == "relative_residual" {
            println!("{path}.{key}: rust {x:e} python {y:e}");
            if !(x <= 1e-9 && y <= 1e-9) {
                p.fail(format!("{path}.{key}: rust {x:e} python {y:e}"));
            }
        } else {
            let relative = (x - y).abs() / x.abs().max(y.abs());
            println!("{path}.{key}: relative difference {relative:e}");
            if relative
                .partial_cmp(&1e-9)
                .is_none_or(std::cmp::Ordering::is_gt)
            {
                p.fail(format!(
                    "{path}.{key}: {x:e} != {y:e} (relative {relative:e})"
                ));
            }
        }
        a.as_object_mut().unwrap().remove(key);
        e.as_object_mut().unwrap().remove(key);
    }
    p.diff(path, &a, &e);
}

fn mask_tiles(name: &str) -> Vec<String> {
    match name {
        "M0" => q::m0_tiles(),
        "MB" => q::mb_tiles(),
        _ => q::mc_tiles(),
    }
}

#[test]
fn refinement_diagnostics_match_python() {
    let f = fixture("refinement_diagnostics.json");
    let mut p = Parity::default();
    for case in f["port"].as_array().unwrap() {
        let level = case["level"].as_u64().unwrap() as usize;
        let scene = level_scene(level);
        p.diff(
            &format!("port.{level}"),
            &refinement::port_description(&scene).unwrap(),
            &case["output"],
        );
        // The repeated column arithmetic agrees with the scene route's port weights
        // (g = weight / sqrt(mass) on the prepared FP64 mesh); coarse levels only.
        if level > 2 {
            continue;
        }
        let lowered = refinement::lowered_port(&scene).unwrap();
        let (_, prepared) = refinement::compiled(&scene, &[]).unwrap();
        for (k, &i) in prepared.indices.iter().enumerate() {
            let g = lowered.voltage_weights_m[k] / prepared.mesh.mass[i].sqrt();
            assert!(
                (g - prepared.g[k]).abs() <= 1e-15 * prepared.g[k].abs(),
                "level {level}: port weight {k} differs from the prepared g"
            );
        }
    }
    for case in f["material"].as_array().unwrap() {
        let level = case["level"].as_u64().unwrap() as usize;
        let scene = if case["loss"] == "lossless" {
            scene::build_scene(&json!({"kind": "lossless"}), &[], level, 0, 0, None).unwrap()
        } else {
            level_scene(level)
        };
        p.diff(
            &format!("material.{level}.{}", case["loss"]),
            &refinement::material_conservation(&scene).unwrap(),
            &case["output"],
        );
    }
    for case in f["electrostatic"].as_array().unwrap() {
        let mask = case["mask"].as_str().unwrap();
        let started = std::time::Instant::now();
        let actual =
            refinement::static_capacitance(&level_scene(0), &mask_tiles(mask), 1e-10, 20000)
                .unwrap();
        println!(
            "electrostatic.{mask}: rust {:.2} s (debug build), python {:.2} s",
            started.elapsed().as_secs_f64(),
            case["python_s"].as_f64().unwrap()
        );
        electrostatic_diff(
            &mut p,
            &format!("electrostatic.{mask}"),
            &actual,
            &case["output"],
        );
    }
    for case in f["level_report"].as_array().unwrap() {
        let level = case["level"].as_u64().unwrap() as usize;
        let mask = case["mask"].as_str().unwrap();
        let electrostatic = case["electrostatic"].as_bool().unwrap();
        let mut actual =
            refinement::level_report(level, &mask_tiles(mask), None, 0, electrostatic).unwrap();
        let mut expected = case["output"].clone();
        if electrostatic {
            let a = actual
                .as_object_mut()
                .unwrap()
                .remove("electrostatic")
                .unwrap();
            let e = expected
                .as_object_mut()
                .unwrap()
                .remove("electrostatic")
                .unwrap();
            electrostatic_diff(
                &mut p,
                &format!("level_report.{level}.electrostatic"),
                &a,
                &e,
            );
        }
        p.diff(&format!("level_report.{level}"), &actual, &expected);
    }
    p.finish("refinement_diagnostics");
}

// --- resources -----------------------------------------------------------------

#[test]
fn resources_match_python() {
    let f = fixture("resources.json");
    let mut p = Parity::default();
    assert_eq!(f["caveat"], resources::CAVEAT);
    for (i, case) in f["validate_limits"].as_array().unwrap().iter().enumerate() {
        p.outcome(
            &format!("validate_limits[{i}]"),
            resources::validate_limits(&case["host"], &case["device"]),
            &case["output"],
            true,
        );
    }
    for (i, case) in f["limits_from_mapping"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        p.outcome(
            &format!("limits_from_mapping[{i}]"),
            resources::limits_from_mapping(&case["value"], "config.resource_limits"),
            &case["output"],
            true,
        );
    }
    for row in f["device_index"].as_array().unwrap() {
        p.diff(
            &format!("device_index.{}", row[0]),
            &json!(resources::device_index(row[0].as_str().unwrap())),
            &row[1],
        );
    }
    for (i, case) in f["nvidia_smi"].as_array().unwrap().iter().enumerate() {
        let result = resources::interpret_nvidia_smi(
            case["device"].as_str().unwrap(),
            case["code"].as_i64().unwrap() as i32,
            case["output"].as_str().unwrap(),
            case["visible"].as_str(),
        )
        .map(|v| strip_times(&v))
        .map_err(|e| e.to_string());
        p.outcome(&format!("nvidia_smi[{i}]"), result, &case["result"], true);
    }
    let limits = &f["guard_limits"];
    for (i, case) in f["admit"].as_array().unwrap().iter().enumerate() {
        let read = case["read"].clone();
        let query: resources::MemoryQuery = Box::new(move |_device, _timeout| {
            if read.is_null() {
                return Err(resources::ResourceError::Invalid(
                    "CPU route must not read device memory".into(),
                ));
            }
            if let Some(message) = read.get("raises") {
                return Err(resources::ResourceError::Unavailable(
                    message.as_str().unwrap().into(),
                ));
            }
            Ok(read["returns"].clone())
        });
        let guard = resources::ResourceGuard::new(&limits[0], &limits[1], Some(query)).unwrap();
        let result = match guard.admit(
            case["device"].as_str().unwrap(),
            &case["estimate"],
            case["new_allocation"].as_bool().unwrap(),
            None,
        ) {
            Ok(receipt) => json!({"admitted":receipt}),
            Err(resources::ResourceError::Refused { message, receipt }) => {
                json!({"refused":{"message":message,"receipt":receipt}})
            }
            Err(other) => panic!("admit[{i}]: unexpected {other}"),
        };
        p.diff(
            &format!("admit[{i}]"),
            &strip_times(&result),
            &case["result"],
        );
    }
    let guard = resources::ResourceGuard::new(&limits[0], &limits[1], None).unwrap();
    for (i, case) in f["measure"].as_array().unwrap().iter().enumerate() {
        let out = guard.measure(
            case["device"].as_str().unwrap(),
            &case["peak"],
            &case["usage"],
        );
        p.diff(
            &format!("measure[{i}]"),
            &strip_times(&out),
            &case["result"],
        );
    }
    let stamp = resources::now_iso();
    assert!(
        stamp.len() == 29
            && stamp.ends_with("+00:00")
            && &stamp[10..11] == "T"
            && &stamp[19..20] == "."
    );
    p.finish("resources");
}

// --- catalogue -----------------------------------------------------------------

#[test]
fn catalogue_matches_python() {
    let f = fixture("catalogue.json");
    let mut p = Parity::default();
    let lowerings: std::collections::BTreeMap<usize, catalogue::CubeLowering> = [0, 2, 5]
        .into_iter()
        .map(|l| (l, catalogue::CubeLowering::new(&level_scene(l)).unwrap()))
        .collect();
    let zero = &lowerings[&0];
    let level0 = &f["level0"];
    let edges = zero.support.design_edges();
    p.diff(
        "design_edge_count",
        &json!(edges.len()),
        &level0["design_edge_count"],
    );
    p.diff(
        "design_edges_head",
        &json!(edges[..24]),
        &level0["design_edges_head"],
    );
    p.diff(
        "design_edges_tail",
        &json!(edges[edges.len() - 24..]),
        &level0["design_edges_tail"],
    );
    p.diff(
        "fixed_pec_edges",
        &json!(zero.support.fixed_pec_edges().len()),
        &level0["fixed_pec_edges"],
    );
    p.diff(
        "source_edges",
        &json!(zero.support.source_edges()),
        &level0["source_edges"],
    );
    for (id, members) in level0["elements"].as_object().unwrap() {
        let mut actual = zero.support.elements()[id].clone();
        actual.sort_unstable();
        p.diff(&format!("elements.{id}"), &json!(actual), members);
    }
    let sizes: Vec<usize> = zero.support.elements().values().map(Vec::len).collect();
    p.diff("element_sizes", &json!(sizes), &level0["element_sizes"]);
    assert_eq!(
        zero.design_ids,
        zero.support.elements().keys().cloned().collect::<Vec<_>>()
    );
    for (level, lowering) in &lowerings {
        p.diff(
            &format!("tiles_determine_mask.{level}"),
            &json!(lowering.tiles_determine_mask),
            &f["tiles_determine_mask"][level.to_string()],
        );
        p.diff(
            &format!("design_edge_counts.{level}"),
            &json!(lowering.support.design_edges().len()),
            &f["design_edge_counts"][level.to_string()],
        );
    }
    for case in f["keys"].as_array().unwrap() {
        let level = case["level"].as_u64().unwrap() as usize;
        let lowering = &lowerings[&level];
        let tiles = if case["tiles"].is_null() {
            zero.design_ids.clone()
        } else {
            strings(&case["tiles"])
        };
        let key = lowering.key_for_tiles(&tiles).unwrap();
        let label = format!("keys.{level}.{}", case["set"]);
        p.diff(&label, &json!(key), &case["key"]);
        let decoded = if key.starts_with("m2") {
            json!(lowering.tiles_for_key(&key).unwrap())
        } else {
            json!(catalogue::decode_mask_key(&key, lowering.support.design_edges().len()).unwrap())
        };
        p.diff(
            &format!("{label}.decoded_count"),
            &json!(decoded.as_array().unwrap().len()),
            &case["decoded_count"],
        );
        if !case["decoded"].is_null() {
            p.diff(&format!("{label}.decoded"), &decoded, &case["decoded"]);
        }
    }
    for (i, case) in f["mask_key"].as_array().unwrap().iter().enumerate() {
        let selected: Vec<usize> = case["selected"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect();
        let result = catalogue::mask_key(&selected, case["count"].as_u64().unwrap() as usize)
            .map(Value::from);
        p.outcome(&format!("mask_key[{i}]"), result, &case["output"], true);
    }
    for (i, case) in f["decode_mask_key"].as_array().unwrap().iter().enumerate() {
        let result = catalogue::decode_mask_key(
            case["key"].as_str().unwrap(),
            case["count"].as_u64().unwrap() as usize,
        )
        .map(|s| json!(s));
        p.outcome(
            &format!("decode_mask_key[{i}]"),
            result,
            &case["output"],
            false,
        );
    }
    for (i, case) in f["tiles_for_key"].as_array().unwrap().iter().enumerate() {
        let result = lowerings[&2]
            .tiles_for_key(case["key"].as_str().unwrap())
            .map(Value::from);
        p.outcome(
            &format!("tiles_for_key[{i}]"),
            result,
            &case["output"],
            true,
        );
    }
    for level in [0usize, 2] {
        p.diff(
            &format!("support_proof.{level}"),
            &lowerings[&level].support_proof(),
            &f["support_proof"][level.to_string()],
        );
    }
    p.finish("catalogue");
}
