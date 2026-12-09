//! Persisted exact-workload qualification evidence: evidence, never
//! permission (`qualification_store.py`).
//!
//! An entry retains one successful FP64-reference qualification with every
//! input it depends on: the case (canonical sorted-key JSON compared as
//! bytes), clock, precision, representation, implementation identity and the
//! exact bytes of the bound arrays. A hit only supplies that evidence; the
//! executor still binds it with `assert_covers`, and buffers and the requested
//! propagation stay fresh. Nothing is hashed. Failed records are retained
//! under `failed-<id>` and never returned by lookup.
//!
//! Layout: `<root>/<case id>/<mode>/entry-<id>/{case.json, record.json,
//! binding.npz, complete.json}`. Records are JSON (the Python owner writes
//! YAML), so a Python-written entry is a miss here, never a false hit.
use super::compiler::CompiledStudy;
use super::contract::IMPLEMENTATION_REVISION;
use super::error::{GenericError, GenericResult};
use super::npz;
use super::qualification::{WorkloadQualification, binding, protocol};
use super::stepper::Stepper;
use crate::local_coupling::scalar::Real;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

pub const SCHEMA: &str = "metahz.harp-qualification-evidence/1";

/// Real-clock UTC ISO-8601 with milliseconds (`datetime.isoformat`).
pub fn timestamp() -> String {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let secs = now.as_secs() as i64;
    let millis = now.subsec_millis();
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    // Howard Hinnant's civil_from_days.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}.{millis:03}+00:00",
        rem / 3600,
        (rem % 3600) / 60,
        rem % 60
    )
}

/// Unique random-looking identifier in UUID text form (not a digest).
pub fn unique_id() -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos() as u64;
    let mut x = nanos
        ^ (u64::from(std::process::id()) << 32)
        ^ COUNTER
            .fetch_add(1, Ordering::Relaxed)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut next = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    let (a, b) = (next(), next());
    format!(
        "{:08x}-{:04x}-4{:03x}-{:04x}-{:012x}",
        a >> 32,
        (a >> 16) & 0xffff,
        a & 0xfff,
        (b >> 48) & 0x3fff | 0x8000,
        b & 0xffff_ffff_ffff
    )
}

/// Canonical sorted-key compact JSON of the validated case.
pub fn canonical_case(case: &Value) -> String {
    serde_json::to_string(case).unwrap_or_default()
}

/// Plain data naming the implementation that produced the evidence.
pub fn implementation_identity<T: Real>(
    stepper: &Stepper<T>,
    compiled: &CompiledStudy<T>,
) -> Value {
    let p = stepper.preparation();
    let get = |k: &str| p.get(k).cloned().unwrap_or(Value::Null);
    let build = p.get("native_build");
    json!({
        "implementation_revision": IMPLEMENTATION_REVISION,
        "stepper_implementation": get("implementation"),
        "execution_implementation": get("execution_implementation"),
        "observation_implementation": get("observation_implementation"),
        "native_library": get("native_library"),
        "native_identity": {"compiler": build.and_then(|b| b.get("compiler")).cloned().unwrap_or(Value::Null),
                            "abi": get("native_abi")},
        "precision": T::NAME,
        "spectral_precision": compiled.case["execution"]["spectral_precision"],
        "device": compiled.case["execution"]["device"],
        "qualification_protocol": protocol()
    })
}

fn dir_size(directory: &Path) -> u64 {
    std::fs::read_dir(directory)
        .map(|entries| {
            entries
                .filter_map(Result::ok)
                .filter_map(|e| e.metadata().ok())
                .filter(|m| m.is_file())
                .map(|m| m.len())
                .sum()
        })
        .unwrap_or(0)
}

fn read_json(path: &Path) -> GenericResult<Value> {
    let text = std::fs::read_to_string(path)?;
    serde_json::from_str(&text).map_err(|e| GenericError::value(e.to_string()))
}

fn valid_entry_name(name: &str) -> bool {
    let rest = name
        .strip_prefix("entry-")
        .or_else(|| name.strip_prefix("failed-"));
    rest.is_some_and(|r| r.len() == 36 && r.bytes().all(|b| b.is_ascii_hexdigit() || b == b'-'))
}

/// Bounded on-disk evidence entries.
#[derive(Clone, Debug)]
pub struct EvidenceStore {
    pub root: PathBuf,
    pub max_entry_bytes: u64,
    pub max_total_bytes: u64,
    pub max_entries: usize,
}

impl EvidenceStore {
    /// `None` uses `<temp>/metaclaw-harp/qualification-evidence`.
    pub fn new(root: Option<&Path>) -> Self {
        Self {
            root: root.map_or_else(
                || {
                    std::env::temp_dir()
                        .join("metaclaw-harp")
                        .join("qualification-evidence")
                },
                Path::to_path_buf,
            ),
            max_entry_bytes: 256 * 1024 * 1024,
            max_total_bytes: 2 * 1024 * 1024 * 1024,
            max_entries: 64,
        }
    }

    fn bucket(&self, case: &Value, mode: &str) -> PathBuf {
        let id: String = case["id"]
            .as_str()
            .unwrap_or_default()
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-') {
                    c
                } else {
                    '_'
                }
            })
            .take(128)
            .collect();
        self.root.join(id).join(mode)
    }

    /// The evidence whose bound inputs equal these exactly, or `None` with
    /// every skip reason.
    pub fn lookup<T: Real>(
        &self,
        compiled: &CompiledStudy<T>,
        stepper: &Stepper<T>,
        mode: &str,
        identity: &Value,
    ) -> (Option<WorkloadQualification>, Value) {
        let live = binding(compiled, stepper);
        let started = Instant::now();
        let canonical = canonical_case(&live.case);
        let mut skipped = Vec::new();
        let mut candidates = 0usize;
        let mut entries: Vec<PathBuf> = std::fs::read_dir(self.bucket(&live.case, mode))
            .map(|d| {
                d.filter_map(Result::ok)
                    .map(|e| e.path())
                    .filter(|p| {
                        p.file_name()
                            .and_then(|n| n.to_str())
                            .is_some_and(|n| n.starts_with("entry-"))
                    })
                    .collect()
            })
            .unwrap_or_default();
        entries.sort();
        for entry in entries {
            candidates += 1;
            let name = entry
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or_default()
                .to_string();
            let attempt = (|| -> GenericResult<WorkloadQualification> {
                if !entry.join("complete.json").is_file() {
                    return Err(GenericError::value(
                        "incomplete entry without complete.json",
                    ));
                }
                if std::fs::read_to_string(entry.join("case.json"))? != canonical {
                    return Err(GenericError::value("case differs"));
                }
                let stored = read_json(&entry.join("record.json"))?;
                let record = stored.get("record").cloned().unwrap_or(Value::Null);
                if stored["schema"] != json!(SCHEMA) || stored["kind"] != json!("entry") {
                    return Err(GenericError::value("foreign record"));
                }
                if record.get("qualified") != Some(&json!(true)) {
                    return Err(GenericError::value("record is not qualified"));
                }
                if stored["mode"] != json!(mode) {
                    return Err(GenericError::value("mode differs"));
                }
                if stored["dt_s"].as_f64().map(f64::to_bits) != Some(live.dt_s.to_bits()) {
                    return Err(GenericError::value("dt_s differs"));
                }
                if stored["dtype"] != json!(live.dtype) {
                    return Err(GenericError::value("dtype differs"));
                }
                if &stored["identity"] != identity {
                    return Err(GenericError::value("identity differs"));
                }
                let arrays = npz::load(&entry.join("binding.npz"))?;
                if arrays.keys().ne(live.arrays.keys()) {
                    return Err(GenericError::value("array roster differs"));
                }
                for (k, a) in &live.arrays {
                    if arrays.get(k) != Some(a) {
                        return Err(GenericError::value(format!("array {k} differs")));
                    }
                }
                Ok(WorkloadQualification {
                    record,
                    binding: live.clone(),
                    mode: mode.into(),
                })
            })();
            match attempt {
                Ok(found) => {
                    let receipt = json!({"entry": entry.to_string_lossy(), "candidates": candidates,
                        "validation_seconds": started.elapsed().as_secs_f64(), "reason": null,
                        "store": self.root.to_string_lossy()});
                    return (Some(found), receipt);
                }
                Err(e) => skipped.push(format!("{name}: {}", e.message())),
            }
        }
        let reason = if skipped.is_empty() {
            "no exact evidence entry".to_string()
        } else {
            format!(
                "no exact evidence entry: {}{}",
                skipped
                    .iter()
                    .take(8)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join("; "),
                if skipped.len() > 8 { " ..." } else { "" }
            )
        };
        (
            None,
            json!({"entry": null, "candidates": candidates, "validation_seconds": started.elapsed().as_secs_f64(),
                   "reason": reason, "store": self.root.to_string_lossy()}),
        )
    }

    /// Persist successful evidence bound to these exact inputs.
    pub fn save<T: Real>(
        &self,
        qualification: &WorkloadQualification,
        compiled: &CompiledStudy<T>,
        stepper: &Stepper<T>,
        mode: &str,
        identity: &Value,
    ) -> Value {
        if qualification.record.get("qualified") != Some(&json!(true)) {
            return json!({"entry": null, "persisted": false, "entry_bytes": 0, "evicted": 0,
                          "reason": "only successful evidence is persisted as an entry"});
        }
        if let Err(e) = qualification.assert_covers(compiled, stepper, mode) {
            return json!({"entry": null, "persisted": false, "entry_bytes": 0, "evicted": 0,
                          "reason": format!("evidence does not cover these inputs: {}", e.message())});
        }
        self.write(
            "entry",
            &qualification.record,
            compiled,
            stepper,
            mode,
            identity,
        )
    }

    /// Retain a failed record under `failed-<id>`; lookup never scans it.
    pub fn save_failed<T: Real>(
        &self,
        record: &Value,
        compiled: &CompiledStudy<T>,
        stepper: &Stepper<T>,
        mode: &str,
        identity: &Value,
    ) -> Value {
        let mut record = record.clone();
        if let Some(o) = record.as_object_mut() {
            o.insert("qualified".into(), json!(false));
        }
        self.write("failed", &record, compiled, stepper, mode, identity)
    }

    fn write<T: Real>(
        &self,
        kind: &str,
        record: &Value,
        compiled: &CompiledStudy<T>,
        stepper: &Stepper<T>,
        mode: &str,
        identity: &Value,
    ) -> Value {
        let live = binding(compiled, stepper);
        let nbytes: u64 = live.arrays.values().map(|a| a.data.len() as u64).sum();
        let mut receipt = json!({"entry": null, "persisted": false, "entry_bytes": nbytes, "evicted": 0, "reason": null});
        if nbytes > self.max_entry_bytes {
            receipt["reason"] = json!(format!(
                "binding {nbytes} bytes exceeds max_entry_bytes {}",
                self.max_entry_bytes
            ));
            return receipt;
        }
        let bucket = self.bucket(&live.case, mode);
        let outcome = (|| -> GenericResult<Value> {
            std::fs::create_dir_all(&bucket)?;
            let name = format!("{kind}-{}", unique_id());
            let recorded = timestamp();
            let staging = bucket.join(format!(".partial-{}", unique_id()));
            std::fs::create_dir(&staging)?;
            let result = (|| -> GenericResult<Value> {
                std::fs::write(staging.join("case.json"), canonical_case(&live.case))?;
                let arrays: serde_json::Map<String, Value> = live
                    .arrays
                    .iter()
                    .map(|(k, a)| (k.clone(), json!({"dtype": a.dtype_name(), "shape": a.shape, "nbytes": a.data.len()})))
                    .collect();
                let stored = json!({"schema": SCHEMA, "kind": kind, "entry": name, "mode": mode,
                    "case_id": live.case["id"], "case_file": "case.json", "dt_s": live.dt_s, "dtype": live.dtype,
                    "identity": identity, "record": record, "binding": "binding.npz", "binding_bytes": nbytes,
                    "arrays": arrays, "implementation_revision": IMPLEMENTATION_REVISION, "recorded_at": recorded});
                std::fs::write(
                    staging.join("record.json"),
                    serde_json::to_string(&stored).unwrap_or_default(),
                )?;
                npz::save(&staging.join("binding.npz"), &live.arrays)?;
                // The completion marker is written last.
                std::fs::write(
                    staging.join("complete.json"),
                    serde_json::to_string(&json!({"schema": SCHEMA, "kind": kind, "entry": name, "recorded_at": recorded}))
                        .unwrap_or_default(),
                )?;
                let size = dir_size(&staging);
                let mut rows = self.entries();
                let mut evicted = Vec::new();
                while !rows.is_empty()
                    && (rows.len() + 1 > self.max_entries
                        || rows.iter().map(|r| r.1).sum::<u64>() + size > self.max_total_bytes)
                {
                    evicted.push(rows.remove(0));
                }
                if size > self.max_total_bytes || self.max_entries < 1 {
                    return Ok(
                        json!({"entry": null, "persisted": false, "entry_bytes": size, "evicted": 0,
                                     "reason": format!("entry {size} bytes exceeds the store capacity")}),
                    );
                }
                for row in &evicted {
                    let _ = std::fs::remove_dir_all(&row.2);
                }
                let target = bucket.join(&name);
                std::fs::rename(&staging, &target)?;
                Ok(
                    json!({"entry": target.to_string_lossy(), "persisted": true, "entry_bytes": size,
                          "evicted": evicted.len(), "reason": null}),
                )
            })();
            if staging.exists() {
                let _ = std::fs::remove_dir_all(&staging);
            }
            result
        })();
        match outcome {
            Ok(v) => v,
            Err(e) => {
                receipt["reason"] = json!(format!("evidence persist failed: {}", e.message()));
                receipt
            }
        }
    }

    /// Complete entries and failed records across the store, oldest first.
    fn entries(&self) -> Vec<(String, u64, PathBuf)> {
        let mut rows = Vec::new();
        let level = |p: &Path| -> Vec<PathBuf> {
            std::fs::read_dir(p)
                .map(|d| {
                    d.filter_map(Result::ok)
                        .map(|e| e.path())
                        .filter(|p| p.is_dir())
                        .collect()
                })
                .unwrap_or_default()
        };
        for case in level(&self.root) {
            for mode in level(&case) {
                for entry in level(&mode) {
                    let name = entry
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or_default()
                        .to_string();
                    let marker = entry.join("complete.json");
                    if !valid_entry_name(&name) || !marker.is_file() {
                        continue;
                    }
                    let recorded = read_json(&marker)
                        .ok()
                        .and_then(|v| v["recorded_at"].as_str().map(str::to_string))
                        .unwrap_or_default();
                    rows.push((recorded, dir_size(&entry), entry));
                }
            }
        }
        rows.sort();
        rows
    }
}
