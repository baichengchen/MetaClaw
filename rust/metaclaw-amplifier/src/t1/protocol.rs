//! Frozen T1 declarations, integer controls, model plans and charged arithmetic.
use crate::Result;
use metaclaw_ado::lattice::{Dimension, Point, Space};
use serde_json::{Value, json};
use std::collections::BTreeSet;
pub const REVISION: &str = "rfic-circuit-t1-v1";
pub const MODEL_REVISION: &str = "ihp-vbic-academy-part2-20260921-v1";
pub const PLAN_SCHEMA: &str = "metahz.rfic-circuit-t1-plan/1";
pub const STABILITY_SCOPE: &str = "Sampled mu and mu-prime at 14 fixture-conditional frequencies. Every sample uses fixed series resistance from Q=13 at 60 GHz, ideal bias tees and numerical return/substrate fixtures. Not all-frequency, internal-mode, large-signal or physical stability evidence.";
pub const NAMES: [&str; 4] = ["cq_ff", "lq_ph", "vcc_v", "vbias_v"];
pub const SCALES: [f64; 4] = [10., 10., 1000., 1000.];
pub const FREQUENCIES: [u64; 14] = [
    1_000_000_000,
    5_000_000_000,
    10_000_000_000,
    20_000_000_000,
    30_000_000_000,
    40_000_000_000,
    50_000_000_000,
    55_000_000_000,
    58_000_000_000,
    59_000_000_000,
    60_000_000_000,
    61_000_000_000,
    62_000_000_000,
    65_000_000_000,
];
pub const BAND: [u64; 5] = [
    58_000_000_000,
    59_000_000_000,
    60_000_000_000,
    61_000_000_000,
    62_000_000_000,
];
pub const GUARD: [u64; 9] = [
    1_000_000_000,
    5_000_000_000,
    10_000_000_000,
    20_000_000_000,
    30_000_000_000,
    40_000_000_000,
    50_000_000_000,
    55_000_000_000,
    65_000_000_000,
];
pub fn space() -> Space {
    Space::new(
        [
            (250, 600, 5),
            (500, 1300, 10),
            (1200, 1500, 10),
            (1050, 1150, 5),
        ]
        .into_iter()
        .zip(NAMES)
        .map(|((minimum, maximum, step), name)| Dimension {
            name: name.into(),
            minimum,
            maximum,
            step,
        })
        .collect(),
    )
    .expect("fixed T1 dimensions")
}
pub fn closed<'a>(v: &'a Value, keys: &[&str]) -> Result<&'a serde_json::Map<String, Value>> {
    let map = v.as_object().ok_or("Expected closed object")?;
    if map.len() != keys.len() || keys.iter().any(|k| !map.contains_key(*k)) {
        return Err(format!("Requires exactly {}", keys.join(", ")));
    }
    Ok(map)
}
pub fn text(v: &Value) -> Result<&str> {
    v.as_str().ok_or_else(|| "Expected string".into())
}
pub fn finite(v: &Value) -> Result<f64> {
    v.as_f64()
        .filter(|n| n.is_finite())
        .ok_or_else(|| "Expected finite number".into())
}
pub fn positive(v: &Value, max: u64) -> Result<u64> {
    v.as_u64()
        .filter(|n| *n > 0 && *n <= max)
        .ok_or_else(|| "Expected bounded positive integer".into())
}
pub fn identifier(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 96
        && s.as_bytes()[0].is_ascii_alphabetic()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_-".contains(&b))
}
fn arm(arm: &str) -> Result<&str> {
    match arm {
        "ado" => Ok("t1ado"),
        "control" => Ok("t1ctl"),
        _ => Err("Arm must be ado or control".into()),
    }
}
pub fn point(indices: &Value) -> Result<Value> {
    let indices: Point = serde_json::from_value(indices.clone())
        .map_err(|_| "Exactly four integer lattice indices required")?;
    let units = space().units(&indices)?;
    Ok(Value::Object(
        NAMES
            .into_iter()
            .zip(SCALES)
            .map(|(n, s)| (n.into(), json!(units[n] as f64 / s)))
            .collect(),
    ))
}
pub fn indices(point: &Value) -> Result<Value> {
    closed(point, &NAMES)?;
    let mut units = Point::new();
    for (name, scale) in NAMES.into_iter().zip(SCALES) {
        let v = finite(&point[name])?;
        let scaled = v * scale;
        let rounded = scaled.round_ties_even();
        if !scaled.is_finite()
            || (scaled - rounded).abs() > 1e-9 * scaled.abs().max(1.)
            || !(-9_223_372_036_854_775_808. ..9_223_372_036_854_775_808.).contains(&rounded)
        {
            return Err("Point is not on the declared lattice".into());
        }
        units.insert(name.into(), rounded as i64);
    }
    let indices = space().indices_from_units(&units)?;
    let out = json!(indices);
    let reconstructed = self::point(&out)?;
    for name in NAMES {
        if finite(&reconstructed[name])? != finite(&point[name])? {
            return Err("Point does not reproduce exact lattice value".into());
        }
    }
    Ok(out)
}
pub fn point_key(indices: &Value) -> Result<String> {
    space().key(&serde_json::from_value(indices.clone()).map_err(|_| "Integer point required")?)
}
pub fn candidate_id(a: &str, kind: &str, round: Option<u64>) -> Result<String> {
    let prefix = arm(a)?;
    match kind {
        "baseline" => Ok(format!("{prefix}_b00")),
        "perturbation" => Ok(format!("{prefix}_p00")),
        "round" => Ok(format!(
            "{prefix}_r{:02}",
            round
                .filter(|n| (1..=99).contains(n))
                .ok_or("Round index must be 1..99")?
        )),
        _ => Err("Unsupported candidate identity".into()),
    }
}
pub fn trial_id(candidate: &str, sequence: u64, attempt: u64) -> Result<String> {
    let s = format!("{candidate}_t{sequence:02}_a{attempt}");
    if !identifier(candidate)
        || !identifier(&s)
        || !(1..=99).contains(&sequence)
        || !(1..=99).contains(&attempt)
    {
        return Err("Invalid trial identity".into());
    }
    Ok(s)
}
pub fn event_id(candidate: &str, sequence: u64) -> Result<String> {
    let s = format!("{candidate}_e{sequence:04}");
    if !identifier(&s) || !(1..=9999).contains(&sequence) {
        return Err("Invalid event identity".into());
    }
    Ok(s)
}
pub fn frozen(a: &str, timeout: u64) -> Result<Value> {
    arm(a)?;
    if !(1..=600).contains(&timeout) {
        return Err("Trial timeout must be 1..600 seconds".into());
    }
    let mut v: Value =
        serde_json::from_str(include_str!("frozen.json")).expect("retained frozen declaration");
    v["native"]["per_trial_timeout_seconds"] = json!(timeout);
    v["limits"]["native_minimum_remaining_seconds"] = json!(timeout);
    if a == "control" {
        v["model_compute"] =
            json!({"service":"none","owner":"none","governed_by_allocation":false});
    }
    Ok(v)
}
pub fn planner(a: &str, model: &str, endpoint: &str) -> Result<Value> {
    arm(a)?;
    Ok(if a == "control" {
        json!({"kind":"deterministic_control","schedule":"compass4d_persistent_restart8_v1","initial_step":8,"restart_step":8})
    } else {
        json!({"kind":"model","endpoint":endpoint,"model":model,"prompt_profile":"rfic_circuit_plan_v1","role":"geometry","master_seed":42,"timeout_seconds":90,"context_tokens":8192,"maximum_attempts":3,"offered_trials":8,"recent_plans":6})
    })
}
pub fn allocation(a: &str, id: &str, at: &str, timeout: u64) -> Result<Value> {
    arm(a)?;
    if !(1..=600).contains(&timeout) {
        return Err("Invalid native timeout".into());
    }
    let families = if a == "ado" {
        json!({"t1_trial":38,"model":18})
    } else {
        json!({"t1_trial":38})
    };
    Ok(allocation_value(
        id,
        at,
        38 * timeout + if a == "ado" { 18 * 90 } else { 0 },
        timeout.max(if a == "ado" { 90 } else { 0 }),
        families,
    ))
}
fn allocation_value(id: &str, at: &str, total: u64, job: u64, families: Value) -> Value {
    json!({"schema":"metahz.ado-campaign-allocation/1","campaign_id":id,"created_at":at,"total_seconds":total,"per_job_seconds":job,"ram_bytes":1_073_741_824u64,"vram_bytes":1,"bank_storage_bytes":33_554_432,"families":families})
}
pub fn stage_allocation(stage: &str, id: &str, at: &str) -> Result<Value> {
    match stage {
        "smoke" => Ok(allocation_value(id, at, 360, 120, json!({"t1_trial":3}))),
        "verify" => Ok(allocation_value(
            id,
            at,
            1680,
            180,
            json!({"t1_verify":2,"qualification":8}),
        )),
        _ => Err("Stage must be smoke or verify".into()),
    }
}
pub fn storage_arithmetic() -> Value {
    json!({"native_outputs_bytes":38u64*33_554_432,"snapshot_bytes":67_108_864,"model_retention_bytes":18*1_048_576,"journal_state_bytes":67_108_864,"total_bytes":(38*32+64+18+64)*1_048_576u64,"aggregate_cap_bytes":2_147_483_648u64,"per_launch_cap_bytes":33_554_432,"launch_headroom_bytes":67_108_864})
}
pub fn launch_storage_admissible(used: u64) -> bool {
    used <= 2_147_483_648 - 33_554_432 - 67_108_864
}
pub fn program_arithmetic(timeout: u64) -> Result<Value> {
    if !(1..=600).contains(&timeout) {
        return Err("Invalid native timeout".into());
    }
    Ok(
        json!({"native_attempts":{"smoke":3,"control":38,"ado":38,"verify":10},"native_attempt_total":89,"native_seconds":{"smoke":360,"control":38*timeout,"ado":38*timeout,"verify":1680},"native_seconds_total":360+76*timeout+1680,"model_requests":18,"model_seconds":1620}),
    )
}
pub fn parse_plan(v: &Value, parent: &str, offered: &[String]) -> Result<Value> {
    closed(
        v,
        &[
            "schema",
            "parent_candidate_id",
            "start_trial_id",
            "controls",
            "initial_step",
            "hypothesis",
        ],
    )?;
    if v["schema"] != PLAN_SCHEMA
        || v["parent_candidate_id"] != parent
        || !offered.iter().any(|id| v["start_trial_id"] == id.as_str())
    {
        return Err("Plan belongs to a stale parent or unoffered own-arm trial".into());
    }
    let controls = v["controls"].as_array().ok_or("Control list required")?;
    let names = controls.iter().map(text).collect::<Result<BTreeSet<_>>>()?;
    if !(1..=4).contains(&controls.len())
        || names.len() != controls.len()
        || names.iter().any(|n| !NAMES.contains(n))
    {
        return Err("Plan requires one to four unique T1 controls".into());
    }
    let step = positive(&v["initial_step"], 8)?;
    if ![1, 2, 4, 8].contains(&step) {
        return Err("Initial step must be 1, 2, 4 or 8".into());
    }
    let hypothesis = text(&v["hypothesis"])?;
    if hypothesis.trim().is_empty()
        || hypothesis.chars().count() > 300
        || hypothesis.chars().any(|c| c < ' ' && c != '\t')
    {
        return Err("Hypothesis must be a nonblank bounded line".into());
    }
    Ok(
        json!({"schema":PLAN_SCHEMA,"parent_candidate_id":parent,"start_trial_id":v["start_trial_id"],"controls":NAMES.into_iter().filter(|n|names.contains(n)).collect::<Vec<_>>(),"initial_step":step,"hypothesis":hypothesis}),
    )
}
pub fn plan_schema(parent: &str, offered: &[String]) -> Result<Value> {
    if offered.is_empty() {
        return Err("At least one eligible start trial must be offered".into());
    }
    Ok(
        json!({"type":"object","additionalProperties":false,"required":["schema","parent_candidate_id","start_trial_id","controls","initial_step","hypothesis"],"properties":{"schema":{"const":PLAN_SCHEMA},"parent_candidate_id":{"const":parent},"start_trial_id":{"enum":offered},"controls":{"type":"array","minItems":1,"maxItems":4,"uniqueItems":true,"items":{"enum":NAMES}},"initial_step":{"enum":[1,2,4,8]},"hypothesis":{"type":"string","minLength":1,"maxLength":300}}}),
    )
}
