//! Spec editing from the original `lib/filter-studio/spec.ts`, and the atomic
//! application of pending text fields. Every edit keeps the optional objective
//! fields (robustness, dissipation and group-delay limits, path power floor and
//! seed hint). The engine's `normalize_spec` validates every commit.
use super::engine;
use crate::model::Result;
use serde_json::{Number, Value, json};
use std::collections::{BTreeMap, BTreeSet};

/// One drawn junction feeds at most three paths (engine limit).
pub const MAX_PATHS: usize = 3;
pub const MAX_CORNERS: usize = 32;
pub const POPULATION: (u64, u64) = (8, 256);
pub const GENERATIONS: (u64, u64) = (1, 2000);
pub const SECONDS: (f64, f64) = (1.0, 600.0);
pub const MAX_SEED: u64 = 2_147_483_647;
pub const SEARCH_KEYS: [&str; 5] = ["population", "generations", "max_seconds", "seed", "include_controls"];
pub const SUBSTRATE_KEYS: [&str; 5] = ["er", "h_mm", "tan_d", "t_um", "sigma_s_per_m"];

/// Fallback budget only; a preset's own budget takes precedence.
pub fn default_search() -> Value {
    json!({"population": 48, "generations": 400, "max_seconds": 60.0, "seed": 1, "include_controls": true})
}
pub fn max_resonators(kind: &str) -> usize {
    if kind == "cascade" { 12 } else { 6 }
}
pub fn float(x: f64) -> Value {
    Number::from_f64(x).map_or(Value::Null, Value::Number)
}
fn count(v: &Value) -> usize {
    v.as_u64().map_or(0, |n| n as usize)
}
pub fn kind(spec: &Value) -> &str {
    spec["topology"]["kind"].as_str().unwrap_or("parallel_paths")
}
pub fn per_path(spec: &Value) -> Vec<usize> {
    spec["topology"]["resonators_per_path"]
        .as_array()
        .map(|a| a.iter().map(count).collect())
        .unwrap_or_default()
}
pub fn ends(item: &Value) -> ((usize, usize), (usize, usize)) {
    let end = |v: &Value| (count(&v["path"]), count(&v["resonator"]));
    (end(&item["a"]), end(&item["b"]))
}
pub fn reference_value((path, resonator): (usize, usize)) -> String {
    format!("{path}:{resonator}")
}
fn reference((path, resonator): (usize, usize)) -> Value {
    json!({"path": path, "resonator": resonator})
}
fn valid((path, resonator): (usize, usize), per: &[usize]) -> bool {
    path < per.len() && resonator < per[path]
}
fn prune(cross: &Value, per: &[usize]) -> Value {
    Value::Array(
        cross
            .as_array()
            .into_iter()
            .flatten()
            .filter(|c| {
                let (a, b) = ends(c);
                valid(a, per) && valid(b, per)
            })
            .cloned()
            .collect(),
    )
}
fn remove_key(v: &mut Value, key: &str) {
    if let Some(o) = v.as_object_mut() {
        o.remove(key);
    }
}

pub fn with_paths(spec: &Value, paths: usize) -> Value {
    let n = if kind(spec) == "cascade" { 1 } else { paths.clamp(1, MAX_PATHS) };
    let old = per_path(spec);
    let last = old.last().copied().unwrap_or(2);
    let per: Vec<usize> = (0..n).map(|i| old.get(i).copied().unwrap_or(last)).collect();
    let fit = |v: &Value| {
        if v.as_array().is_some_and(|a| a.len() == n) { v.clone() } else { Value::Null }
    };
    let split = fit(&spec["topology"]["divider"]["split_percent"]);
    let deg = fit(&spec["topology"]["phase"]["deg"]);
    let floor = spec["topology"]["min_path_power_fraction"].as_f64();
    let mut out = spec.clone();
    let topo = &mut out["topology"];
    // The engine caps a path power floor at an equal share (1/paths).
    if let Some(floor) = floor
        && floor > 1.0 / n as f64
    {
        topo["min_path_power_fraction"] = float(1.0 / n as f64);
    }
    topo["paths"] = json!(n);
    topo["cross_couplings"] = prune(&spec["topology"]["cross_couplings"], &per);
    topo["resonators_per_path"] = json!(per);
    if spec["topology"]["divider"]["mode"] == "fixed" && split.is_null() {
        topo["divider"] = json!({"mode": "equal", "split_percent": null});
    } else {
        topo["divider"]["split_percent"] = split;
    }
    if spec["topology"]["phase"]["mode"] == "fixed" && deg.is_null() {
        topo["phase"] = json!({"mode": "zero", "deg": null});
    } else {
        topo["phase"]["deg"] = deg;
    }
    out
}

pub fn with_kind(spec: &Value, new_kind: &str) -> Value {
    let max = max_resonators(new_kind);
    let mut next = spec.clone();
    next["topology"]["kind"] = json!(new_kind);
    next["topology"]["resonators_per_path"] =
        json!(per_path(spec).into_iter().map(|c| c.clamp(1, max)).collect::<Vec<_>>());
    if new_kind == "cascade" {
        next["topology"]["cross_couplings"] = json!([]);
        with_paths(&next, 1)
    } else {
        let paths = count(&spec["topology"]["paths"]).max(2);
        with_paths(&next, paths)
    }
}

pub fn with_resonators(spec: &Value, path: usize, resonators: usize) -> Value {
    let max = max_resonators(kind(spec));
    let per: Vec<usize> = per_path(spec)
        .into_iter()
        .enumerate()
        .map(|(i, c)| if i == path { resonators.clamp(1, max) } else { c })
        .collect();
    let mut out = spec.clone();
    out["topology"]["cross_couplings"] = prune(&spec["topology"]["cross_couplings"], &per);
    out["topology"]["resonators_per_path"] = json!(per);
    out
}

/// Every resonator a cross coupling may attach to: (`path:resonator`, label).
pub fn resonator_options(spec: &Value) -> Vec<(String, String)> {
    per_path(spec)
        .into_iter()
        .enumerate()
        .flat_map(|(path, n)| {
            (0..n).map(move |r| (reference_value((path, r)), format!("Path {} · resonator {}", path + 1, r + 1)))
        })
        .collect()
}

/// Engine layout rules for drawn cross couplings (original `crossCouplingProblems`).
pub fn cross_problems(spec: &Value) -> Vec<String> {
    let cross: Vec<_> = spec["topology"]["cross_couplings"].as_array().into_iter().flatten().map(ends).collect();
    let mut out = Vec::new();
    if cross.iter().any(|(a, b)| a.0 == b.0) {
        out.push("A cross coupling must join resonators on two different paths.".into());
    }
    let taps: Vec<(usize, usize)> = cross.iter().flat_map(|(a, b)| [*a, *b]).collect();
    if taps.iter().collect::<BTreeSet<_>>().len() != taps.len() {
        out.push("Each resonator can carry at most one cross-coupling tap.".into());
    }
    let pairs: Vec<(usize, usize)> =
        cross.iter().filter(|(a, b)| a.0 != b.0).map(|(a, b)| (a.0.min(b.0), a.0.max(b.0))).collect();
    let distinct = pairs.iter().collect::<BTreeSet<_>>().len();
    if distinct != pairs.len() {
        out.push("Use at most one cross coupling between the same two paths.".into());
    }
    if kind(spec) == "parallel_paths" && count(&spec["topology"]["paths"]) == 3 && distinct == 3 {
        out.push("Three pairwise cross couplings cannot all join adjacent rows of a single-layer layout.".into());
    }
    out
}

/// Adds the first coupling the layout rules accept, or `None` when none remain.
pub fn add_cross(spec: &Value) -> Option<Value> {
    let options: Vec<(usize, usize)> = per_path(spec)
        .into_iter()
        .enumerate()
        .flat_map(|(p, n)| (0..n).map(move |r| (p, r)))
        .collect();
    for a in &options {
        for b in &options {
            if a.0 >= b.0 {
                continue;
            }
            let mut next = spec.clone();
            if let Some(list) = next["topology"]["cross_couplings"].as_array_mut() {
                list.push(json!({"a": reference(*a), "b": reference(*b)}));
            } else {
                next["topology"]["cross_couplings"] = json!([{"a": reference(*a), "b": reference(*b)}]);
            }
            if cross_problems(&next).is_empty() {
                return Some(next);
            }
        }
    }
    None
}

pub fn remove_cross(spec: &Value, index: usize) -> Result<Value> {
    let mut out = spec.clone();
    let list = out["topology"]["cross_couplings"].as_array_mut().ok_or("No cross couplings")?;
    if index >= list.len() {
        return Err("That cross coupling no longer exists".into());
    }
    list.remove(index);
    Ok(out)
}

pub fn parse_reference(text: &str) -> Result<(usize, usize)> {
    let (p, r) = text.split_once(':').ok_or("Choose a listed resonator")?;
    let p = p.parse::<usize>().map_err(|_| "Choose a listed resonator")?;
    let r = r.parse::<usize>().map_err(|_| "Choose a listed resonator")?;
    Ok((p, r))
}

/// Switches between scoring the tolerance corners (worst case) and reporting them; corners kept.
pub fn with_robustness_mode(spec: &Value, mode: &str) -> Value {
    let mut out = spec.clone();
    out["robustness"] = json!({"mode": mode, "corners": spec["robustness"]["corners"].clone()});
    out
}

/// Corner set controls: engine box (single/combined), engine default (`null`), or one more corner.
pub fn set_corners(spec: &Value, which: &str) -> Result<Value> {
    let mode = spec["robustness"]["mode"].as_str().unwrap_or("nominal").to_string();
    let corners = match which {
        "single" => Value::Array(engine::corners(false)),
        "combined" => Value::Array(engine::corners(true)),
        "default" => Value::Null,
        "add" => {
            let mut list = spec["robustness"]["corners"].as_array().cloned().unwrap_or_else(|| engine::corners(false));
            if list.len() >= MAX_CORNERS {
                return Err(format!("At most {MAX_CORNERS} tolerance corners are supported"));
            }
            list.push(json!({"er_delta": 0.05, "h_fraction": 0.0, "etch_mm": 0.0}));
            Value::Array(list)
        }
        _ => return Err("Unknown tolerance corner set".into()),
    };
    let mut out = spec.clone();
    out["robustness"] = json!({"mode": mode, "corners": corners});
    Ok(out)
}

pub fn remove_corner(spec: &Value, index: usize) -> Result<Value> {
    let mut list = spec["robustness"]["corners"].as_array().cloned().ok_or("No explicit tolerance corners")?;
    if index >= list.len() {
        return Err("That tolerance corner no longer exists".into());
    }
    list.remove(index);
    let mut out = spec.clone();
    out["robustness"]["corners"] = if list.is_empty() { Value::Null } else { Value::Array(list) };
    Ok(out)
}

pub fn with_substrate(spec: &Value, substrate: &Value) -> Value {
    let mut out = spec.clone();
    out["substrate"] = json!({"id": substrate["id"]});
    for key in SUBSTRATE_KEYS {
        out["substrate"][key] = substrate[key].clone();
    }
    out
}

pub fn without_seed(spec: &Value) -> Value {
    let mut out = spec.clone();
    remove_key(&mut out, "seed");
    out
}

fn spans(spec: &Value) -> Vec<(f64, f64)> {
    ["passbands", "stopbands"]
        .iter()
        .flat_map(|k| spec["mask"][*k].as_array().into_iter().flatten())
        .map(|b| (b["start_hz"].as_f64().unwrap_or(0.0), b["stop_hz"].as_f64().unwrap_or(0.0)))
        .collect()
}

/// A new band in the widest uncovered span of the window, so the edit stays admissible.
pub fn add_band(spec: &Value, pass: bool) -> Result<Value> {
    let (lo, hi) = (spec["f_start_hz"].as_f64().unwrap_or(0.0), spec["f_stop_hz"].as_f64().unwrap_or(0.0));
    let mut taken = spans(spec);
    taken.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut gaps = Vec::new();
    let mut cursor = lo;
    for (start, stop) in taken {
        if start > cursor {
            gaps.push((cursor, start));
        }
        cursor = cursor.max(stop);
    }
    if cursor < hi {
        gaps.push((cursor, hi));
    }
    let (a, b) = gaps
        .into_iter()
        .filter(|(a, b)| b - a >= 0.005 * (hi - lo))
        .max_by(|x, y| (x.1 - x.0).total_cmp(&(y.1 - y.0)))
        .ok_or("No free frequency span remains for another band; narrow an existing band first")?;
    let mut out = spec.clone();
    let (key, band) = if pass {
        let w = b - a;
        (
            "passbands",
            json!({"start_hz": float((a + 0.25 * w).round()), "stop_hz": float((b - 0.25 * w).round()), "min_s21_db": -3.0, "max_s11_db": -10.0}),
        )
    } else {
        ("stopbands", json!({"start_hz": float(a.ceil()), "stop_hz": float(b.floor()), "max_s21_db": -20.0}))
    };
    match out["mask"][key].as_array_mut() {
        Some(list) => list.push(band),
        None => out["mask"][key] = json!([band]),
    }
    Ok(out)
}

pub fn remove_band(spec: &Value, pass: bool, index: usize) -> Result<Value> {
    let key = if pass { "passbands" } else { "stopbands" };
    let mut out = spec.clone();
    let list = out["mask"][key].as_array_mut().ok_or("No such band")?;
    if index >= list.len() {
        return Err("That band no longer exists".into());
    }
    if pass && list.len() == 1 {
        return Err("The mask needs at least one passband".into());
    }
    list.remove(index);
    Ok(out)
}

/// Original `searchProblems` against the runtime/engine search bounds.
pub fn search_problems(search: &Value) -> Vec<String> {
    let int = |k: &str, lo: u64, hi: u64| {
        search[k].as_f64().is_some_and(|x| x.fract() == 0.0 && x >= lo as f64 && x <= hi as f64)
    };
    let mut out = Vec::new();
    if search.as_object().is_none_or(|o| o.len() != 5 || o.keys().any(|k| !SEARCH_KEYS.contains(&k.as_str()))) {
        out.push("The search budget lists exactly population, generations, max_seconds, seed and include_controls.".into());
    }
    if !int("population", POPULATION.0, POPULATION.1) {
        out.push(format!("Population must be {}–{}.", POPULATION.0, POPULATION.1));
    }
    if !int("generations", GENERATIONS.0, GENERATIONS.1) {
        out.push(format!("Generations must be {}–{}.", GENERATIONS.0, GENERATIONS.1));
    }
    if !search["max_seconds"].as_f64().is_some_and(|x| (SECONDS.0..=SECONDS.1).contains(&x)) {
        out.push(format!("Time budget must be {}–{} s.", SECONDS.0, SECONDS.1));
    }
    if !int("seed", 0, MAX_SEED) {
        out.push("Seed must be a non-negative integer below 2^31.".into());
    }
    if !search["include_controls"].is_boolean() {
        out.push("Negative controls must be on or off.".into());
    }
    out
}
pub fn check_search(search: &Value) -> Result<()> {
    let problems = search_problems(search);
    if problems.is_empty() { Ok(()) } else { Err(problems.join(" ")) }
}
/// The same-count cascade control supports at most twelve resonators in total.
pub fn control_problems(spec: &Value, search: &Value) -> Vec<String> {
    if search["include_controls"] == true && kind(spec) == "parallel_paths" && per_path(spec).iter().sum::<usize>() > 12 {
        vec!["Negative controls support at most 12 resonators in total. Reduce the resonator counts or turn off negative controls.".into()]
    } else {
        Vec::new()
    }
}

/// Engine design parameter names (`path0.section1.gap_mm`, `cross0.line_width_mm`, ...).
pub fn parameter(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 96
        && name.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'.')
}
pub fn check_design(design: &Value) -> Result<()> {
    let map = design.as_object().ok_or("A design is an object of named physical parameters")?;
    if map.is_empty() || map.len() > 512 {
        return Err("A design names 1–512 physical parameters".into());
    }
    for (name, value) in map {
        if !parameter(name) || !value.as_f64().is_some_and(f64::is_finite) {
            return Err(format!("Design parameter {name} must be a named finite number"));
        }
    }
    Ok(())
}
/// The draft design with its pending parameter text; the engine checks topology and bounds.
pub fn apply_design(design: &Value, pending: &BTreeMap<String, String>) -> Result<Value> {
    let mut out = design.clone();
    let map = out.as_object_mut().ok_or("No draft design")?;
    for (name, text) in pending {
        if !map.contains_key(name) {
            return Err(format!("Design parameter {name} is not part of this design"));
        }
        map.insert(name.clone(), float(parse(text, name)?));
    }
    check_design(&out)?;
    Ok(out)
}

pub fn parse(text: &str, label: &str) -> Result<f64> {
    text.trim()
        .parse::<f64>()
        .ok()
        .filter(|x| x.is_finite())
        .ok_or_else(|| format!("{label} must be a finite number"))
}
pub fn parse_int(text: &str, label: &str, lo: u64, hi: u64) -> Result<u64> {
    let x = parse(text, label)?;
    if x.fract() != 0.0 || x < lo as f64 || x > hi as f64 {
        return Err(format!("{label} must be an integer from {lo} to {hi}"));
    }
    Ok(x as u64)
}
fn hz(text: &str, label: &str) -> Result<Value> {
    Ok(float((parse(text, label)? * 1e9).round()))
}
/// Input text for a committed number (original `Number(value.toFixed(6))`).
pub fn num6(x: f64) -> String {
    if !x.is_finite() {
        return String::new();
    }
    let mut s = format!("{x:.6}");
    if s.contains('.') {
        while s.ends_with('0') {
            s.pop();
        }
        if s.ends_with('.') {
            s.pop();
        }
    }
    if s == "-0" { "0".into() } else { s }
}

const FIELDS: [&str; 21] = [
    "f_start_ghz",
    "f_stop_ghz",
    "points",
    "z0_ohm",
    "substrate.id",
    "substrate.er",
    "substrate.h_mm",
    "substrate.tan_d",
    "substrate.t_um",
    "substrate.sigma_s_per_m",
    "topology.kind",
    "topology.paths",
    "robustness.mode",
    "divider.mode",
    "phase.mode",
    "min_path_power_percent",
    "search.population",
    "search.generations",
    "search.max_seconds",
    "search.seed",
    "search.include_controls",
];
/// Pending field names the editor writes.
pub fn pending_key(key: &str) -> bool {
    if FIELDS.contains(&key) {
        return true;
    }
    let digits = |i: &str| !i.is_empty() && i.len() <= 2 && i.bytes().all(|b| b.is_ascii_digit());
    let indexed = |prefix: &str, fields: &[&str]| {
        key.strip_prefix(prefix)
            .and_then(|rest| rest.split_once('.'))
            .is_some_and(|(i, f)| digits(i) && fields.contains(&f))
    };
    indexed("pass.", &["start_ghz", "stop_ghz", "min_s21_db", "max_s11_db", "max_dissipated_percent", "max_group_delay_ripple_ns"])
        || indexed("stop.", &["start_ghz", "stop_ghz", "max_s21_db"])
        || indexed("corner.", &["label", "er_delta", "h_percent", "etch_um"])
        || indexed("cross.", &["a", "b"])
        || ["topology.res.", "divider.split.", "phase.deg."]
            .iter()
            .any(|p| key.strip_prefix(p).is_some_and(|i| i.len() == 1 && digits(i)))
}

struct Fields<'a> {
    pending: &'a BTreeMap<String, String>,
    used: BTreeSet<&'a str>,
}
impl<'a> Fields<'a> {
    fn take(&mut self, key: &str) -> Option<String> {
        let pending: &'a BTreeMap<String, String> = self.pending;
        let (k, v) = pending.get_key_value(key)?;
        self.used.insert(k.as_str());
        Some(v.trim().to_string())
    }
}

/// Applies every pending field to the committed spec and budget together; the result
/// is the engine-normalized spec. A field that no longer applies refuses the batch.
pub fn apply(
    spec: &Value,
    search: &Value,
    pending: &BTreeMap<String, String>,
    substrates: &[Value],
) -> Result<(Value, Value)> {
    let mut f = Fields { pending, used: BTreeSet::new() };
    let mut s = spec.clone();
    if let Some(k) = f.take("topology.kind") {
        if !["parallel_paths", "cascade"].contains(&k.as_str()) {
            return Err("Choose a supported topology".into());
        }
        if k != kind(&s) {
            s = with_kind(&s, &k);
        }
    }
    if let Some(t) = f.take("topology.paths") {
        let n = parse_int(&t, "Paths", 1, MAX_PATHS as u64)? as usize;
        if kind(&s) == "cascade" && n != 1 {
            return Err("An in-line cascade has exactly one path".into());
        }
        s = with_paths(&s, n);
    }
    let max = max_resonators(kind(&s));
    for p in 0..per_path(&s).len() {
        if let Some(t) = f.take(&format!("topology.res.{p}")) {
            let n = parse_int(&t, &format!("Path {} resonators", p + 1), 1, max as u64)? as usize;
            s = with_resonators(&s, p, n);
        }
    }
    if let Some(t) = f.take("f_start_ghz") {
        s["f_start_hz"] = hz(&t, "Start frequency")?;
    }
    if let Some(t) = f.take("f_stop_ghz") {
        s["f_stop_hz"] = hz(&t, "Stop frequency")?;
    }
    if let Some(t) = f.take("points") {
        s["points"] = json!(parse_int(&t, "Frequency points", 41, 1601)?);
    }
    if let Some(t) = f.take("z0_ohm") {
        s["z0_ohm"] = float(parse(&t, "Reference impedance")?);
    }
    if let Some(id) = f.take("substrate.id")
        && id != text_of(&s["substrate"]["id"])
    {
        if id == "custom" {
            s["substrate"]["id"] = json!("custom");
        } else {
            let known = substrates.iter().find(|x| x["id"] == id.as_str()).ok_or("Choose a listed substrate")?;
            s = with_substrate(&s, known);
        }
    }
    for key in SUBSTRATE_KEYS {
        if let Some(t) = f.take(&format!("substrate.{key}")) {
            s["substrate"][key] = float(parse(&t, &format!("Substrate {key}"))?);
            s["substrate"]["id"] = json!("custom");
        }
    }
    for i in 0..s["mask"]["passbands"].as_array().map_or(0, Vec::len) {
        let name = format!("Passband {}", i + 1);
        let band = &mut s["mask"]["passbands"][i];
        if let Some(t) = f.take(&format!("pass.{i}.start_ghz")) {
            band["start_hz"] = hz(&t, &format!("{name} start"))?;
        }
        if let Some(t) = f.take(&format!("pass.{i}.stop_ghz")) {
            band["stop_hz"] = hz(&t, &format!("{name} stop"))?;
        }
        if let Some(t) = f.take(&format!("pass.{i}.min_s21_db")) {
            band["min_s21_db"] = float(parse(&t, &format!("{name} minimum S21"))?);
        }
        if let Some(t) = f.take(&format!("pass.{i}.max_s11_db")) {
            band["max_s11_db"] = float(parse(&t, &format!("{name} maximum S11"))?);
        }
        if let Some(t) = f.take(&format!("pass.{i}.max_dissipated_percent")) {
            if t.is_empty() {
                remove_key(band, "max_dissipated_fraction");
            } else {
                band["max_dissipated_fraction"] = float(parse(&t, &format!("{name} dissipation limit"))? / 100.0);
            }
        }
        if let Some(t) = f.take(&format!("pass.{i}.max_group_delay_ripple_ns")) {
            if t.is_empty() {
                remove_key(band, "max_group_delay_ripple_ns");
            } else {
                band["max_group_delay_ripple_ns"] = float(parse(&t, &format!("{name} group-delay ripple"))?);
            }
        }
    }
    for i in 0..s["mask"]["stopbands"].as_array().map_or(0, Vec::len) {
        let name = format!("Stopband {}", i + 1);
        let band = &mut s["mask"]["stopbands"][i];
        if let Some(t) = f.take(&format!("stop.{i}.start_ghz")) {
            band["start_hz"] = hz(&t, &format!("{name} start"))?;
        }
        if let Some(t) = f.take(&format!("stop.{i}.stop_ghz")) {
            band["stop_hz"] = hz(&t, &format!("{name} stop"))?;
        }
        if let Some(t) = f.take(&format!("stop.{i}.max_s21_db")) {
            band["max_s21_db"] = float(parse(&t, &format!("{name} maximum S21"))?);
        }
    }
    if let Some(mode) = f.take("robustness.mode") {
        match mode.as_str() {
            "absent" => remove_key(&mut s, "robustness"),
            "nominal" | "worst_case" => s = with_robustness_mode(&s, &mode),
            _ => return Err("Choose a supported robustness objective".into()),
        }
    }
    for i in 0..s["robustness"]["corners"].as_array().map_or(0, Vec::len) {
        let name = format!("Corner {}", i + 1);
        let corner = &mut s["robustness"]["corners"][i];
        if let Some(t) = f.take(&format!("corner.{i}.label")) {
            if t.is_empty() {
                remove_key(corner, "label");
            } else {
                corner["label"] = json!(t);
            }
        }
        if let Some(t) = f.take(&format!("corner.{i}.er_delta")) {
            corner["er_delta"] = float(parse(&t, &format!("{name} permittivity step"))?);
        }
        if let Some(t) = f.take(&format!("corner.{i}.h_percent")) {
            corner["h_fraction"] = float(parse(&t, &format!("{name} height change"))? / 100.0);
        }
        if let Some(t) = f.take(&format!("corner.{i}.etch_um")) {
            corner["etch_mm"] = float(parse(&t, &format!("{name} etch bias"))? / 1000.0);
        }
    }
    let paths = per_path(&s).len().max(1);
    if let Some(mode) = f.take("divider.mode") {
        match mode.as_str() {
            "free" | "equal" => s["topology"]["divider"] = json!({"mode": mode.as_str(), "split_percent": null}),
            "fixed" if s["topology"]["divider"]["mode"] != "fixed" => {
                s["topology"]["divider"] = json!({"mode": "fixed", "split_percent": vec![100.0 / paths as f64; paths]})
            }
            "fixed" => {}
            _ => return Err("Choose a supported divider mode".into()),
        }
    }
    if s["topology"]["divider"]["mode"] == "fixed" {
        for p in 0..paths {
            if let Some(t) = f.take(&format!("divider.split.{p}")) {
                s["topology"]["divider"]["split_percent"][p] = float(parse(&t, &format!("Path {} split", p + 1))?);
            }
        }
    }
    if let Some(mode) = f.take("phase.mode") {
        match mode.as_str() {
            "free" | "zero" => s["topology"]["phase"] = json!({"mode": mode.as_str(), "deg": null}),
            "fixed" if s["topology"]["phase"]["mode"] != "fixed" => {
                s["topology"]["phase"] = json!({"mode": "fixed", "deg": vec![0.0; paths]})
            }
            "fixed" => {}
            _ => return Err("Choose a supported phase mode".into()),
        }
    }
    if s["topology"]["phase"]["mode"] == "fixed" {
        for p in 0..paths {
            if let Some(t) = f.take(&format!("phase.deg.{p}")) {
                s["topology"]["phase"]["deg"][p] = float(parse(&t, &format!("Path {} phase", p + 1))?);
            }
        }
    }
    if let Some(t) = f.take("min_path_power_percent") {
        if t.is_empty() {
            remove_key(&mut s["topology"], "min_path_power_fraction");
        } else {
            s["topology"]["min_path_power_fraction"] = float(parse(&t, "Path power floor")? / 100.0);
        }
    }
    for i in 0..s["topology"]["cross_couplings"].as_array().map_or(0, Vec::len) {
        for end in ["a", "b"] {
            if let Some(t) = f.take(&format!("cross.{i}.{end}")) {
                s["topology"]["cross_couplings"][i][end] = reference(parse_reference(&t)?);
            }
        }
    }
    let mut q = search.clone();
    if let Some(t) = f.take("search.population") {
        q["population"] = json!(parse_int(&t, "Population", POPULATION.0, POPULATION.1)?);
    }
    if let Some(t) = f.take("search.generations") {
        q["generations"] = json!(parse_int(&t, "Generations", GENERATIONS.0, GENERATIONS.1)?);
    }
    if let Some(t) = f.take("search.max_seconds") {
        q["max_seconds"] = float(parse(&t, "Time budget")?);
    }
    if let Some(t) = f.take("search.seed") {
        q["seed"] = json!(parse_int(&t, "Seed", 0, MAX_SEED)?);
    }
    if let Some(t) = f.take("search.include_controls") {
        q["include_controls"] = json!(match t.as_str() {
            "true" => true,
            "false" => false,
            _ => return Err("Negative controls must be on or off".into()),
        });
    }
    let unused: Vec<&str> = pending.keys().map(String::as_str).filter(|k| !f.used.contains(k)).collect();
    if !unused.is_empty() {
        return Err(format!(
            "Pending field {} does not apply to the edited specification; discard it or change the structure first",
            unused.join(", ")
        ));
    }
    let problems = cross_problems(&s);
    if !problems.is_empty() {
        return Err(problems.join(" "));
    }
    let s = engine::normalize(&s)?;
    check_search(&q)?;
    Ok((s, q))
}
fn text_of(v: &Value) -> &str {
    v.as_str().unwrap_or("")
}
