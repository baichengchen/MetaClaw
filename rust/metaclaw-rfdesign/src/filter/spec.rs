//! `branched_studio.normalize_spec` and its validators, tolerance corners, negative controls and
//! the engine-owned presets.  Messages are the source's, character for character.
use super::network::{Sub, MU0};
use super::pyfmt::{fmt_g, int, num, obj, py_float, py_str};
use serde_json::{json, Map, Value};
use std::collections::BTreeSet;
use std::f64::consts::PI;

pub(crate) const SPEC_SCHEMA: &str = "metaclaw.filter-studio.spec/1";
pub(crate) const PRESETS_SCHEMA: &str = "metaclaw.filter-studio.presets/1";
pub(crate) const WIDTH_MIN_MM: f64 = 0.15;
pub(crate) const WIDTH_MAX_MM: f64 = 3.0;
pub(crate) const GAP_MIN_MM: f64 = 0.10;
pub(crate) const GAP_MAX_MM: f64 = 3.0;
pub(crate) const MAX_PATHS: usize = 3;
pub(crate) const MAX_CORNERS: usize = 32;
pub(crate) const CORNER_LIMITS: [(&str, f64); 3] = [("er_delta", 0.5), ("h_fraction", 0.2), ("etch_mm", 0.05)];
pub(crate) const DISSIPATION_LIMIT_RANGE: (f64, f64) = (0.001, 0.99);
pub(crate) const GROUP_DELAY_RIPPLE_RANGE_NS: (f64, f64) = (0.01, 1000.0);
pub(crate) const TOLERANCE_ER: f64 = 0.05;
pub(crate) const TOLERANCE_H_FRACTION: f64 = 0.05;
pub(crate) const TOLERANCE_ETCH_MM: f64 = 0.013;
pub(crate) const SEED_KINDS: [&str; 1] = ["hydra6_three_path"];
pub(crate) const SEED_MAX_ZEROS: usize = 4;

pub(crate) type R<T> = Result<T, String>;

pub(crate) fn substrates() -> Vec<Value> {
    vec![
        json!({"id": "ro4350b-0.508", "label": "Rogers RO4350B-like laminate, 0.508 mm, 35 um copper",
               "er": 3.66, "h_mm": 0.508, "tan_d": 0.0037, "t_um": 35.0, "sigma_s_per_m": 5.8e7}),
        json!({"id": "pla-1.0", "label": "Printed PLA, 1.0 mm, 60 um copper",
               "er": 2.70, "h_mm": 1.0, "tan_d": 0.009, "t_um": 60.0, "sigma_s_per_m": 5.8e7}),
    ]
}

/// `_num`: a finite JSON number (or numeric string, as Python `float()`), optionally bounded.
pub(crate) fn number(value: Option<&Value>, name: &str, lo: Option<f64>, hi: Option<f64>) -> R<f64> {
    let v = value.unwrap_or(&Value::Null);
    if v.is_boolean() {
        return Err(format!("{name} must be a number"));
    }
    let x = py_float(v).ok_or_else(|| format!("{name} must be a number"))?;
    if !x.is_finite() {
        return Err(format!("{name} must be finite"));
    }
    if let Some(lo) = lo
        && x < lo {
            return Err(format!("{name} must be at least {}", fmt_g(lo, 6, false)));
        }
    if let Some(hi) = hi
        && x > hi {
            return Err(format!("{name} must be at most {}", fmt_g(hi, 6, false)));
        }
    Ok(x)
}

/// `_int`: an integral finite number inside `[lo, hi]`.
pub(crate) fn integer(value: Option<&Value>, name: &str, lo: i64, hi: i64) -> R<i64> {
    let v = value.unwrap_or(&Value::Null);
    if v.is_boolean() {
        return Err(format!("{name} must be an integer"));
    }
    let x = py_float(v).ok_or_else(|| format!("{name} must be an integer"))?;
    if !x.is_finite() || x != x.trunc() {
        return Err(format!("{name} must be an integer"));
    }
    let n = x as i64;
    if !(lo <= n && n <= hi) {
        return Err(format!("{name} must be between {lo} and {hi}"));
    }
    Ok(n)
}

pub(crate) fn mapping<'a>(value: Option<&'a Value>, name: &str) -> R<&'a Map<String, Value>> {
    value.and_then(Value::as_object).ok_or_else(|| format!("{name} must be an object"))
}

pub(crate) fn check_keys(value: &Map<String, Value>, allowed: &[&str], name: &str) -> R<()> {
    let unknown: Vec<&str> =
        value.keys().map(String::as_str).filter(|k| !allowed.contains(k)).collect::<BTreeSet<_>>().into_iter().collect();
    if unknown.is_empty() {
        Ok(())
    } else {
        Err(format!("{name} has unknown field(s): {}", unknown.join(", ")))
    }
}

/// Elements of a JSON value seen as a Python `Sequence` (lists, and strings as characters).
fn sequence(value: &Value) -> Option<Vec<Value>> {
    match value {
        Value::Array(items) => Some(items.clone()),
        Value::String(s) => Some(s.chars().map(|c| Value::String(c.to_string())).collect()),
        _ => None,
    }
}

fn is_str(v: &Value, s: &str) -> bool {
    v.as_str() == Some(s)
}

/// `normalize_spec`: validate a studio spec, fill defaults and return a new normalized object.
pub fn normalize_spec(payload: &Value) -> R<Value> {
    let payload = mapping(Some(payload), "spec")?;
    check_keys(
        payload,
        &["schema", "f_start_hz", "f_stop_hz", "points", "z0_ohm", "substrate", "topology", "mask", "robustness", "seed"],
        "spec",
    )?;
    if let Some(schema) = payload.get("schema")
        && !is_str(schema, SPEC_SCHEMA) {
            return Err(format!("spec.schema must be '{SPEC_SCHEMA}'"));
        }
    let f_start = number(payload.get("f_start_hz"), "f_start_hz", Some(0.3e9), Some(12e9))?;
    let f_stop = number(payload.get("f_stop_hz"), "f_stop_hz", Some(0.3e9), Some(12e9))?;
    if f_stop <= f_start {
        return Err("f_stop_hz must be greater than f_start_hz".into());
    }
    if f_stop / f_start > 2.0 {
        return Err("the quasi-static studio model admits sweeps with f_stop/f_start <= 2".into());
    }
    let points = integer(Some(payload.get("points").unwrap_or(&json!(201))), "points", 41, 1601)?;
    let z0 = number(Some(payload.get("z0_ohm").unwrap_or(&json!(50.0))), "z0_ohm", Some(20.0), Some(120.0))?;

    let default_sub = json!({"id": "ro4350b-0.508"});
    let sub_in = mapping(Some(payload.get("substrate").unwrap_or(&default_sub)), "substrate")?;
    check_keys(sub_in, &["id", "label", "er", "h_mm", "tan_d", "t_um", "sigma_s_per_m"], "substrate")?;
    let known = substrates();
    let id_str = py_str(sub_in.get("id").unwrap_or(&Value::Null));
    let mut base: Map<String, Value> = known
        .iter()
        .find(|item| item["id"] == Value::String(id_str.clone()))
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let has_all = ["er", "h_mm", "tan_d", "t_um"].iter().all(|k| sub_in.contains_key(*k));
    let is_known = known.iter().any(|item| item["id"] == Value::String(id_str.clone()));
    if sub_in.contains_key("id") && !is_known && !has_all {
        return Err("a custom substrate needs er, h_mm, tan_d and t_um".into());
    }
    if base.is_empty() && !has_all {
        return Err("substrate needs a known id or er, h_mm, tan_d and t_um".into());
    }
    for key in ["er", "h_mm", "tan_d", "t_um", "sigma_s_per_m"] {
        if let Some(v) = sub_in.get(key) {
            base.insert(key.to_string(), v.clone());
        }
    }
    let sub_id = match sub_in.get("id") {
        Some(v) => py_str(v),
        None => base.get("id").map_or_else(|| "custom".to_string(), py_str),
    };
    let er = number(base.get("er"), "substrate.er", Some(1.5), Some(12.0))?;
    let h_mm = number(base.get("h_mm"), "substrate.h_mm", Some(0.1), Some(3.2))?;
    let tan_d = number(base.get("tan_d"), "substrate.tan_d", Some(0.0), Some(0.05))?;
    let t_um = number(base.get("t_um"), "substrate.t_um", Some(5.0), Some(200.0))?;
    let sigma = number(
        Some(base.get("sigma_s_per_m").unwrap_or(&json!(5.8e7))),
        "substrate.sigma_s_per_m",
        Some(1e6),
        Some(7e7),
    )?;
    let substrate = obj(vec![
        ("id", Value::String(sub_id)),
        ("er", num(er)),
        ("h_mm", num(h_mm)),
        ("tan_d", num(tan_d)),
        ("t_um", num(t_um)),
        ("sigma_s_per_m", num(sigma)),
    ]);
    let sub = Sub { er, h_mm, tan_d, t_um, sigma };
    sub.check().map_err(|e| format!("substrate: {e}"))?;
    if WIDTH_MIN_MM < 0.1 * sub.h_mm || WIDTH_MAX_MM > 10.0 * sub.h_mm {
        return Err("substrate height must keep 0.15-3.0 mm strip widths inside 0.1 <= w/h <= 10".into());
    }
    if GAP_MIN_MM < 0.1 * sub.h_mm * (1.0 - 1e-9) {
        return Err("substrate height must keep the 0.10 mm minimum gap inside gap/h >= 0.1".into());
    }
    if WIDTH_MIN_MM <= 2.0 * sub.t_m() * 1e3 {
        return Err("copper is too thick for the 0.15 mm minimum strip width".into());
    }
    let skin_mm = 1e3 / (PI * f_start * MU0 * sub.sigma).sqrt();
    if sub.t_um * 1e-3 <= 3.0 * skin_mm {
        return Err("copper must be thicker than three skin depths at f_start_hz".into());
    }
    if f_stop * 1e-9 * sub.h_mm > 20.0 {
        return Err("f_stop_GHz * h_mm must not exceed 20 for the coupled-line model".into());
    }

    let topo_in = mapping(payload.get("topology"), "topology")?;
    check_keys(
        topo_in,
        &["kind", "paths", "resonators_per_path", "cross_couplings", "divider", "phase", "min_path_power_fraction"],
        "topology",
    )?;
    let kind_v = topo_in.get("kind").cloned().unwrap_or(Value::Null);
    let kind = match kind_v.as_str() {
        Some("parallel_paths") => "parallel_paths",
        Some("cascade") => "cascade",
        _ => return Err("topology.kind must be 'parallel_paths' or 'cascade'".into()),
    };
    let cascade = kind == "cascade";
    let default_paths = json!(if cascade { 1 } else { 3 });
    let paths = integer(Some(topo_in.get("paths").unwrap_or(&default_paths)), "topology.paths", 1, 4)? as usize;
    if cascade && paths != 1 {
        return Err("a cascade has exactly one path".into());
    }
    if !cascade && paths > MAX_PATHS {
        return Err("a drawn single-point junction supports at most three paths (feed plus three branches)".into());
    }
    let rpp = match topo_in.get("resonators_per_path") {
        Some(Value::Array(items)) if items.len() == paths => items.clone(),
        _ => return Err("topology.resonators_per_path must list one resonator count per path".into()),
    };
    let max_res = if cascade { 12 } else { 6 };
    let mut resonators = Vec::new();
    for (i, v) in rpp.iter().enumerate() {
        resonators.push(integer(Some(v), &format!("topology.resonators_per_path[{i}]"), 1, max_res)? as usize);
    }

    let cross_in = match topo_in.get("cross_couplings") {
        None => Vec::new(),
        Some(Value::Array(items)) => items.clone(),
        Some(_) => return Err("topology.cross_couplings must be a list".into()),
    };
    let mut cross = Vec::new();
    let mut tapped: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut pairs: BTreeSet<(usize, usize)> = BTreeSet::new();
    for (i, item) in cross_in.iter().enumerate() {
        let item = mapping(Some(item), &format!("cross_couplings[{i}]"))?;
        check_keys(item, &["a", "b"], &format!("cross_couplings[{i}]"))?;
        let mut ends = Vec::new();
        for end in ["a", "b"] {
            let name = format!("cross_couplings[{i}].{end}");
            let r = mapping(item.get(end), &name)?;
            check_keys(r, &["path", "resonator"], &name)?;
            let p = integer(r.get("path"), &format!("{name}.path"), 0, paths as i64 - 1)? as usize;
            let res = integer(r.get("resonator"), &format!("{name}.resonator"), 0, resonators[p] as i64 - 1)? as usize;
            ends.push((p, res));
        }
        ends.sort();
        let ((pa, ra), (pb, rb)) = (ends[0], ends[1]);
        if pa == pb && !cascade {
            return Err("a cross coupling must join resonators on two different paths".into());
        }
        if cascade && rb <= ra + 1 {
            return Err("a cascade cross coupling must bypass at least one intermediate resonator".into());
        }
        if tapped.contains(&(pa, ra)) || tapped.contains(&(pb, rb)) {
            return Err("each resonator can carry at most one cross-coupling tap".into());
        }
        if !cascade && pairs.contains(&(pa, pb)) {
            return Err("at most one cross coupling is supported between the same two paths".into());
        }
        tapped.insert((pa, ra));
        tapped.insert((pb, rb));
        pairs.insert((pa, pb));
        cross.push(json!({"a": {"path": pa, "resonator": ra}, "b": {"path": pb, "resonator": rb}}));
    }
    if cascade {
        for (i, a) in cross.iter().enumerate() {
            for b in cross.iter().skip(i + 1) {
                let (a0, a1, b0, b1) = (a["a"]["resonator"].as_u64().unwrap(), a["b"]["resonator"].as_u64().unwrap(),
                    b["a"]["resonator"].as_u64().unwrap(), b["b"]["resonator"].as_u64().unwrap());
                if (a0 < b0 && b0 < a1 && a1 < b1) || (b0 < a0 && a0 < b1 && b1 < a1) {
                    return Err("cascade cross lines must be nested or disjoint for single-layer routing".into());
                }
            }
        }
    }
    if kind == "parallel_paths" && paths == 3 && pairs.len() == 3 {
        return Err("three pairwise cross couplings cannot all join adjacent rows of a single-layer layout".into());
    }

    let default_free = json!({"mode": "free"});
    let divider_in = mapping(Some(topo_in.get("divider").unwrap_or(&default_free)), "topology.divider")?;
    check_keys(divider_in, &["mode", "split_percent"], "topology.divider")?;
    let dmode_v = divider_in.get("mode").cloned().unwrap_or(json!("free"));
    let mut dmode = match dmode_v.as_str() {
        Some(m @ ("free" | "equal" | "fixed")) => m.to_string(),
        _ => return Err("topology.divider.mode must be free, equal or fixed".into()),
    };
    let mut split: Option<Vec<f64>> = None;
    if dmode == "fixed" {
        let raw = match divider_in.get("split_percent") {
            Some(Value::Array(items)) if items.len() == paths => items.clone(),
            _ => return Err("a fixed divider needs split_percent with one value per path".into()),
        };
        let mut values = Vec::new();
        for (i, v) in raw.iter().enumerate() {
            values.push(number(Some(v), &format!("split_percent[{i}]"), Some(1.0), Some(100.0))?);
        }
        let total: f64 = values.iter().fold(0.0, |acc, v| acc + v);
        if (total - 100.0).abs() > 0.5 {
            return Err("split_percent values must sum to 100".into());
        }
        split = Some(values.iter().map(|v| 100.0 * v / total).collect());
    }
    let phase_in = mapping(Some(topo_in.get("phase").unwrap_or(&default_free)), "topology.phase")?;
    check_keys(phase_in, &["mode", "deg"], "topology.phase")?;
    let pmode_v = phase_in.get("mode").cloned().unwrap_or(json!("free"));
    let mut pmode = match pmode_v.as_str() {
        Some(m @ ("free" | "zero" | "fixed")) => m.to_string(),
        _ => return Err("topology.phase.mode must be free, zero or fixed".into()),
    };
    let mut deg: Option<Vec<f64>> = None;
    if pmode == "fixed" {
        let raw = match phase_in.get("deg") {
            Some(Value::Array(items)) if items.len() == paths => items.clone(),
            _ => return Err("fixed phase needs deg with one value per path".into()),
        };
        let mut values = Vec::new();
        for (i, v) in raw.iter().enumerate() {
            values.push(number(Some(v), &format!("phase.deg[{i}]"), Some(0.0), Some(360.0))?);
        }
        deg = Some(values);
    }
    if cascade {
        dmode = "equal".into();
        split = None;
        pmode = "zero".into();
        deg = None;
    }
    let list = |v: &Option<Vec<f64>>| v.as_ref().map_or(Value::Null, |xs| Value::Array(xs.iter().map(|&x| num(x)).collect()));
    let mut topology = obj(vec![
        ("kind", json!(kind)),
        ("paths", int(paths)),
        ("resonators_per_path", Value::Array(resonators.iter().map(|&n| int(n)).collect())),
        ("cross_couplings", Value::Array(cross)),
        ("divider", obj(vec![("mode", json!(dmode)), ("split_percent", list(&split))])),
        ("phase", obj(vec![("mode", json!(pmode)), ("deg", list(&deg))])),
    ]);
    if let Some(raw) = topo_in.get("min_path_power_fraction") {
        let value = if raw.is_null() {
            Value::Null
        } else {
            num(number(Some(raw), "topology.min_path_power_fraction", Some(-1.0), Some(1.0 / paths as f64))?)
        };
        topology["min_path_power_fraction"] = value;
    }

    let mask_in = mapping(payload.get("mask"), "mask")?;
    check_keys(mask_in, &["passbands", "stopbands"], "mask")?;
    let empty = json!([]);
    let passbands_in = sequence(mask_in.get("passbands").unwrap_or(&empty));
    let passbands_in = match passbands_in {
        Some(items) if !items.is_empty() => items,
        _ => return Err("mask.passbands must contain at least one band".into()),
    };
    let stopbands_in = sequence(mask_in.get("stopbands").unwrap_or(&empty))
        .ok_or_else(|| "mask.stopbands must be a list".to_string())?;
    let mut passbands = Vec::new();
    let mut stopbands = Vec::new();
    for (i, band) in passbands_in.iter().enumerate() {
        let name = format!("passbands[{i}]");
        let band = mapping(Some(band), &name)?;
        check_keys(
            band,
            &["start_hz", "stop_hz", "min_s21_db", "max_s11_db", "max_dissipated_fraction", "max_group_delay_ripple_ns"],
            &name,
        )?;
        let start = number(band.get("start_hz"), &format!("{name}.start_hz"), Some(f_start), Some(f_stop))?;
        let stop = number(band.get("stop_hz"), &format!("{name}.stop_hz"), Some(f_start), Some(f_stop))?;
        if stop <= start {
            return Err(format!("{name} stop_hz must exceed start_hz"));
        }
        let min_s21 =
            number(Some(band.get("min_s21_db").unwrap_or(&json!(-3.0))), &format!("{name}.min_s21_db"), Some(-60.0), Some(0.0))?;
        let max_s11 =
            number(Some(band.get("max_s11_db").unwrap_or(&json!(-10.0))), &format!("{name}.max_s11_db"), Some(-60.0), Some(0.0))?;
        let mut entry = obj(vec![
            ("start_hz", num(start)),
            ("stop_hz", num(stop)),
            ("min_s21_db", num(min_s21)),
            ("max_s11_db", num(max_s11)),
        ]);
        for (key, (lo, hi)) in
            [("max_dissipated_fraction", DISSIPATION_LIMIT_RANGE), ("max_group_delay_ripple_ns", GROUP_DELAY_RIPPLE_RANGE_NS)]
        {
            if let Some(v) = band.get(key) {
                entry[key] =
                    if v.is_null() { Value::Null } else { num(number(Some(v), &format!("{name}.{key}"), Some(lo), Some(hi))?) };
            }
        }
        passbands.push(entry);
    }
    for (i, band) in stopbands_in.iter().enumerate() {
        let name = format!("stopbands[{i}]");
        let band = mapping(Some(band), &name)?;
        check_keys(band, &["start_hz", "stop_hz", "max_s21_db"], &name)?;
        let start = number(band.get("start_hz"), &format!("{name}.start_hz"), Some(f_start), Some(f_stop))?;
        let stop = number(band.get("stop_hz"), &format!("{name}.stop_hz"), Some(f_start), Some(f_stop))?;
        if stop <= start {
            return Err(format!("{name} stop_hz must exceed start_hz"));
        }
        let max_s21 =
            number(Some(band.get("max_s21_db").unwrap_or(&json!(-30.0))), &format!("{name}.max_s21_db"), Some(-150.0), Some(0.0))?;
        stopbands.push(obj(vec![("start_hz", num(start)), ("stop_hz", num(stop)), ("max_s21_db", num(max_s21))]));
    }
    for p in &passbands {
        for s in &stopbands {
            let (ps, pe) = (p["start_hz"].as_f64().unwrap_or(0.0), p["stop_hz"].as_f64().unwrap_or(0.0));
            let (ss, se) = (s["start_hz"].as_f64().unwrap_or(0.0), s["stop_hz"].as_f64().unwrap_or(0.0));
            if ps < se && ss < pe {
                return Err("passbands and stopbands must not overlap".into());
            }
        }
    }
    let mut out = obj(vec![
        ("schema", json!(SPEC_SCHEMA)),
        ("f_start_hz", num(f_start)),
        ("f_stop_hz", num(f_stop)),
        ("points", Value::from(points)),
        ("z0_ohm", num(z0)),
        ("substrate", substrate),
        ("topology", topology),
        ("mask", obj(vec![("passbands", Value::Array(passbands)), ("stopbands", Value::Array(stopbands))])),
    ]);
    if let Some(robustness) = payload.get("robustness") {
        out["robustness"] = normalize_robustness(robustness, &sub)?;
    }
    if let Some(seed) = payload.get("seed")
        && !seed.is_null() {
            out["seed"] = normalize_seed(seed, &out)?;
        }
    Ok(out)
}

fn normalize_seed(value: &Value, spec: &Value) -> R<Value> {
    let value = mapping(Some(value), "seed")?;
    check_keys(value, &["kind", "f0_hz", "bw_hz", "return_loss_db", "tx_zeros"], "seed")?;
    let kind = value.get("kind").and_then(Value::as_str).filter(|k| SEED_KINDS.contains(k));
    let Some(kind) = kind else {
        return Err(format!("seed.kind must be one of {}", SEED_KINDS.join(", ")));
    };
    let topo = &spec["topology"];
    if topo["kind"] != "parallel_paths" || topo["paths"] != 3 || topo["resonators_per_path"] != json!([2, 2, 2]) {
        return Err("seed.kind hydra6_three_path needs three parallel paths of two resonators each".into());
    }
    let (fs, fe) = (spec["f_start_hz"].as_f64(), spec["f_stop_hz"].as_f64());
    let f0 = number(value.get("f0_hz"), "seed.f0_hz", fs, fe)?;
    let bw = number(value.get("bw_hz"), "seed.bw_hz", Some(1e5), Some(0.5 * f0))?;
    let rl = number(value.get("return_loss_db"), "seed.return_loss_db", Some(3.0), Some(40.0))?;
    let zeros_in = match value.get("tx_zeros") {
        None => Vec::new(),
        Some(Value::Array(items)) if items.len() <= SEED_MAX_ZEROS => items.clone(),
        Some(_) => return Err(format!("seed.tx_zeros must list at most {SEED_MAX_ZEROS} normalized zeros")),
    };
    let mut zeros = Vec::new();
    for (i, z) in zeros_in.iter().enumerate() {
        let z = number(Some(z), &format!("seed.tx_zeros[{i}]"), Some(-20.0), Some(20.0))?;
        if z.abs() <= 1.0 {
            return Err("seed.tx_zeros must lie outside the passband (|omega| > 1)".into());
        }
        zeros.push(num(z));
    }
    Ok(obj(vec![
        ("kind", json!(kind)),
        ("f0_hz", num(f0)),
        ("bw_hz", num(bw)),
        ("return_loss_db", num(rl)),
        ("tx_zeros", Value::Array(zeros)),
    ]))
}

fn normalize_robustness(value: &Value, sub: &Sub) -> R<Value> {
    if value.is_null() {
        return Ok(Value::Null);
    }
    let value = mapping(Some(value), "robustness")?;
    check_keys(value, &["mode", "corners"], "robustness")?;
    let mode = match value.get("mode") {
        None => "nominal",
        Some(v) => match v.as_str() {
            Some(m @ ("nominal" | "worst_case")) => m,
            _ => return Err("robustness.mode must be 'nominal' or 'worst_case'".into()),
        },
    };
    let mut corners = Value::Null;
    if let Some(raw) = value.get("corners").filter(|v| !v.is_null()) {
        let items = match raw {
            Value::Array(items) if (1..=MAX_CORNERS).contains(&items.len()) => items,
            _ => return Err(format!("robustness.corners must list 1 to {MAX_CORNERS} corners")),
        };
        let mut out = Vec::new();
        for (i, item) in items.iter().enumerate() {
            let name = format!("robustness.corners[{i}]");
            let item = mapping(Some(item), &name)?;
            check_keys(item, &["label", "er_delta", "h_fraction", "etch_mm"], &name)?;
            let mut corner = Map::new();
            if let Some(label) = item.get("label") {
                let ok = label.as_str().filter(|s| !s.trim().is_empty() && s.chars().count() <= 80);
                let Some(label) = ok else {
                    return Err(format!("{name}.label must be a nonempty string of at most 80 characters"));
                };
                corner.insert("label".into(), json!(label.trim()));
            }
            for (key, limit) in CORNER_LIMITS {
                let v = number(Some(item.get(key).unwrap_or(&json!(0.0))), &format!("{name}.{key}"), Some(-limit), Some(limit))?;
                corner.insert(key.into(), num(v));
            }
            if sub.er + corner["er_delta"].as_f64().unwrap_or(0.0) <= 1.05 {
                return Err(format!("{name}.er_delta leaves a relative permittivity of at most 1.05"));
            }
            out.push(Value::Object(corner));
        }
        corners = Value::Array(out);
    }
    Ok(obj(vec![("mode", json!(mode)), ("corners", corners)]))
}

/// `tolerance_corners(combined)`: er +-0.05, h +-5 % and etch +-13 um one at a time, plus the box vertices.
pub fn tolerance_corners(combined: bool) -> Vec<Value> {
    let c = |e: f64, h: f64, x: f64| obj(vec![("er_delta", num(e)), ("h_fraction", num(h)), ("etch_mm", num(x))]);
    let mut out = vec![
        c(-TOLERANCE_ER, 0.0, 0.0),
        c(TOLERANCE_ER, 0.0, 0.0),
        c(0.0, -TOLERANCE_H_FRACTION, 0.0),
        c(0.0, TOLERANCE_H_FRACTION, 0.0),
        c(0.0, 0.0, TOLERANCE_ETCH_MM),
        c(0.0, 0.0, -TOLERANCE_ETCH_MM),
    ];
    if combined {
        for a in [-1.0, 1.0] {
            for b in [-1.0, 1.0] {
                for x in [-1.0, 1.0] {
                    out.push(c(a * TOLERANCE_ER, b * TOLERANCE_H_FRACTION, x * TOLERANCE_ETCH_MM));
                }
            }
        }
    }
    out
}

/// `control_specs`: in-line cascade and equal-split/no-phase ablation of a parallel_paths spec.
pub fn control_specs(spec: &Value) -> R<Vec<(String, Value)>> {
    let spec = normalize_spec(spec)?;
    let topo = spec["topology"].clone();
    if topo["kind"] != "parallel_paths" {
        return Ok(Vec::new());
    }
    let total: u64 = topo["resonators_per_path"].as_array().map_or(0, |a| a.iter().filter_map(Value::as_u64).sum());
    if total > 12 {
        return Err("Same-resonator controls support at most 12 total resonators; reduce the resonator counts or disable controls.".into());
    }
    let mut cascade = spec.clone();
    cascade["topology"] = json!({"kind": "cascade", "paths": 1, "resonators_per_path": [total], "cross_couplings": [],
                                 "divider": {"mode": "equal", "split_percent": null},
                                 "phase": {"mode": "zero", "deg": null}});
    if let Some(map) = cascade.as_object_mut() {
        map.remove("seed");
    }
    if let Some(v) = topo.get("min_path_power_fraction") {
        cascade["topology"]["min_path_power_fraction"] = v.clone();
    }
    let mut ablation = spec.clone();
    ablation["topology"]["divider"] = json!({"mode": "equal", "split_percent": null});
    ablation["topology"]["phase"] = json!({"mode": "zero", "deg": null});
    Ok(vec![
        (format!("In-line cascade, same resonator count ({total})"), normalize_spec(&cascade)?),
        (format!("{} paths, equal split, no phase lines", topo["paths"]), normalize_spec(&ablation)?),
    ])
}
