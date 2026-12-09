//! Persisted finite-window plans replay their numerical references. A stored
//! eligible/pass flag never creates native admission or a fresh output.
use super::{
    original::OriginalFamily,
    window_arrays, window_evaluator,
    window_evidence::{QUERY_SCHEMA, WindowEvidence},
    window_payload, window_selection,
    worker::{checked, write},
};
use serde_json::{Value, json};
use std::{collections::BTreeMap, fs, path::Path};
const MODES: [&str; 4] = ["direct", "hybrid", "hybrid_response", "whole_device_window"];
type References = BTreeMap<String, Value>;
pub struct SavedPlan {
    record: Value,
    references: BTreeMap<String, Value>,
    native_modes: Vec<&'static str>,
}

struct ReferenceContract<'a> {
    device: &'a str,
    dt: f64,
    steps: usize,
    frequencies: &'a [f64],
    local_limit: f64,
}
fn replay(
    record: &Value,
    references: &BTreeMap<String, Value>,
    contract: ReferenceContract<'_>,
    validate_window: impl Fn(&Value) -> Result<(), String>,
) -> Result<Vec<&'static str>, String> {
    if !["cpu", "cuda"].contains(&contract.device) {
        return Err("unrecognized native reference device".into());
    }
    window_selection::validate_costs(record)?;
    let reference = references
        .get("direct")
        .ok_or("persisted Direct reference missing")?;
    let rows = record["candidates"].as_array().ok_or("candidate rows")?;
    for (name, output) in references {
        if !MODES.contains(&name.as_str())
            || !rows.iter().any(|r| r["implementation"] == name.as_str())
        {
            return Err("undeclared persisted reference".into());
        }
        window_arrays::validate(output)?;
        if output["frequencies_hz"] != json!(contract.frequencies) {
            return Err("persisted reference frequency roster".into());
        }
        if name != "whole_device_window" {
            let n = &output["native"];
            if n["mode"] != name.as_str()
                || n["device"] != contract.device
                || n["precision"] != "float64/complex128"
                || n["completed_steps"].as_u64() != Some(contract.steps as u64)
                || n["dt_s"].as_f64().map(f64::to_bits) != Some(contract.dt.to_bits())
                || n["fresh_solve_count"].as_u64().is_none_or(|n| n == 0)
                || n["initial_state"] != "zero"
                || n["source_clock"]
                    != if name == "direct" {
                        "(n+1/2)*dt"
                    } else {
                        "n*dt"
                    }
            {
                return Err("persisted native reference mode/clock/counter binding".into());
            }
        } else {
            validate_window(output)?;
        }
    }
    let local_limit = contract.local_limit;
    let hybrid = references.get("hybrid");
    let hybrid_ok = match hybrid {
        Some(v) => window_arrays::compare(reference, v)?["maximum_complex_s11_error"]
            .as_f64()
            .is_some_and(|e| e <= local_limit),
        None => false,
    };
    let mut native_modes = vec!["direct"];
    for row in rows {
        let name = row["implementation"].as_str().ok_or("implementation")?;
        let output = references.get(name);
        if output.is_none() {
            if row["eligible"] != false
                || !row["complete_evaluation_s"].is_null()
                || row["unavailable_reason"].as_str().is_none_or(str::is_empty)
            {
                return Err("missing measured reference or explicit unavailability".into());
            }
            continue;
        }
        let output = output.unwrap();
        if row["complete_evaluation_s"]
            .as_f64()
            .is_none_or(|v| !v.is_finite() || v < 0.)
        {
            return Err("persisted reference lacks a valid measured complete cost".into());
        }
        let strict = window_arrays::compare(reference, output)?;
        let native = if name == "direct" || name == "whole_device_window" {
            true
        } else {
            hybrid_ok && strict["maximum_complex_s11_error"].as_f64().is_some_and(|e|e<=local_limit)
                    && window_arrays::compare(hybrid.ok_or("missing Hybrid reference")?,output)?["maximum_complex_s11_error"].as_f64().is_some_and(|e|e<=local_limit)
        };
        if row["eligible"] != json!(native && strict["passed"] == true) || row["accuracy"] != strict
        {
            return Err("persisted numerical qualification differs from actual references".into());
        }
        if native && name != "direct" && name != "whole_device_window" {
            native_modes.push(*MODES.iter().find(|&&m| m == name).unwrap());
        }
    }
    if !rows
        .iter()
        .any(|r| r["implementation"] == "direct" && r["eligible"] == true)
    {
        return Err("no admitted Direct reference row".into());
    }
    Ok(native_modes)
}
impl SavedPlan {
    /// Recompute every executable row's strict RF/pole result and the original
    /// local-versus-Direct/Hybrid admission. Exact identity includes the bundle,
    /// queried width, runtime package/device/precision and output policy.
    pub fn admit(
        record: Value,
        expected: &Value,
        references: BTreeMap<String, Value>,
        model: &OriginalFamily,
        evidence: &WindowEvidence,
    ) -> Result<Self, String> {
        if record["schema"] != "metaclaw.harp-finite-window-plan/1"
            || record["identity"] != *expected
            || expected["model_id"] != model.model_id()
            || expected["family_id"] != model.coefficients().family_id()
            || expected["bundle"] != *evidence.bundle()
            || expected["output_policy"] != super::window_evidence::OUTPUT_POLICY
            || !["hybrid", "hybrid_response", "adaptive"]
                .contains(&expected["candidate_pool"].as_str().unwrap_or(""))
        {
            return Err("persisted plan exact identity refused".into());
        }
        let local_limit = if evidence
            .bundle()
            .get("native_response")
            .is_some_and(|v| !v.is_null())
        {
            0.03
        } else {
            0.01
        };
        let native_modes = replay(
            &record,
            &references,
            ReferenceContract {
                device: expected["runtime"]["device"].as_str().unwrap_or("cpu"),
                dt: evidence.dt(),
                steps: evidence.source().len(),
                frequencies: evidence.frequencies(),
                local_limit,
            },
            |output| {
                let query = json!({"schema":QUERY_SCHEMA,"family_id":model.coefficients().family_id(),"width_mm":expected["width_mm"],"frequencies_hz":evidence.frequencies(),"accuracy_policy":"validated_points","expected_evaluations":output["query"]["expected_evaluations"]});
                window_evaluator::validate_admitted_result(
                    &query,
                    output,
                    &window_evaluator::describe(model, evidence),
                )
            },
        )?;
        Ok(Self {
            record,
            references,
            native_modes,
        })
    }
    pub fn record(&self) -> &Value {
        &self.record
    }
    pub fn identity(&self) -> &Value {
        &self.record["identity"]
    }
    pub fn reference(&self, implementation: &str) -> Option<&Value> {
        self.references.get(implementation)
    }
    pub(crate) fn native_modes(&self) -> &[&'static str] {
        &self.native_modes
    }
    /// A new immutable directory is committed only after all eight-array
    /// payloads and metadata have been read back. Failed stages stay unready.
    pub fn publish(&self, root: &Path, maximum_bytes: usize) -> Result<Value, String> {
        checked(root.parent().ok_or("plan parent")?)?;
        if !root.is_absolute()
            || root
                .file_name()
                .and_then(|s| s.to_str())
                .is_none_or(|s| !super::worker::safe_id(s))
        {
            return Err("safe new plan directory".into());
        }
        fs::create_dir(root).map_err(|e| e.to_string())?;
        checked(root)?;
        let mut remaining = maximum_bytes;
        write(&root.join("PLAN.json"), &self.record, &mut remaining)?;
        for (name, output) in &self.references {
            write(&root.join(format!("{name}.json")), output, &mut remaining)?;
            window_payload::save_arrays(&root.join(format!("{name}.npz")), output, &mut remaining)?;
        }
        let marker = json!({"schema":"metaclaw.finite-window-plan-completion/1","references":self.references.keys().collect::<Vec<_>>(),"numerical_references_replayed":true,"saved_output_is_fresh":false});
        write(&root.join("complete.pending"), &marker, &mut remaining)?;
        fs::rename(root.join("complete.pending"), root.join("complete.json"))
            .map_err(|e| e.to_string())?;
        Ok(
            json!({"directory":root,"charged_bytes":maximum_bytes-remaining,"reference_count":self.references.len(),"saved_output_is_fresh":false}),
        )
    }
    pub fn load(
        root: &Path,
        expected: &Value,
        model: &OriginalFamily,
        evidence: &WindowEvidence,
        maximum_bytes: usize,
    ) -> Result<Self, String> {
        let (record, outputs) = Self::read_files(root, maximum_bytes)?;
        Self::admit(record, expected, outputs, model, evidence)
    }
    fn read_files(root: &Path, maximum_bytes: usize) -> Result<(Value, References), String> {
        checked(root)?;
        let mut remaining = maximum_bytes;
        let mut read = |name: &str| -> Result<Value, String> {
            let p = root.join(name);
            checked(&p)?;
            let m = fs::symlink_metadata(&p).map_err(|e| e.to_string())?;
            let n = usize::try_from(m.len()).map_err(|_| "plan file size")?;
            if !m.is_file() || n > remaining {
                return Err("plan size/type budget".into());
            }
            remaining -= n;
            let raw = fs::read(&p).map_err(|e| e.to_string())?;
            if raw.len() != n {
                return Err("plan changed while opening".into());
            }
            serde_json::from_slice(&raw).map_err(|e| e.to_string())
        };
        let marker = read("complete.json")?;
        if marker["schema"] != "metaclaw.finite-window-plan-completion/1"
            || marker["saved_output_is_fresh"] != false
        {
            return Err("persisted plan not complete".into());
        }
        let names = marker["references"].as_array().ok_or("reference roster")?;
        let mut allowed = vec!["PLAN.json".to_owned(), "complete.json".to_owned()];
        let mut outputs = BTreeMap::new();
        let record = read("PLAN.json")?;
        for name in names {
            let name = name
                .as_str()
                .filter(|n| MODES.contains(n))
                .ok_or("fixed reference name")?;
            if outputs.contains_key(name) {
                return Err("duplicate reference".into());
            }
            outputs.insert(name.to_owned(), read(&format!("{name}.json"))?);
            allowed.push(format!("{name}.json"));
            allowed.push(format!("{name}.npz"));
        }
        for (name, output) in &outputs {
            let n = window_payload::verify_arrays(
                &root.join(format!("{name}.npz")),
                output,
                remaining,
            )?;
            remaining = remaining.checked_sub(n).ok_or("payload budget")?;
        }
        for entry in fs::read_dir(root).map_err(|e| e.to_string())? {
            let entry = entry.map_err(|e| e.to_string())?;
            if !allowed.iter().any(|s| entry.file_name() == s.as_str()) {
                return Err("unexpected file in persisted plan".into());
            }
        }
        checked(root)?;
        Ok((record, outputs))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::observe::Complex64 as C;
    fn data() -> (Value, References) {
        let mut outputs = BTreeMap::new();
        let mut rows = vec![];
        for (name, error) in [
            ("direct", 0.),
            ("hybrid", 0.001),
            ("hybrid_response", 0.015),
        ] {
            let current = (1. - error) / (50. * (1. + error));
            let mut output = window_arrays::from_spectrum(
                &[1.],
                &[
                    C { re: 1., im: 0. },
                    C {
                        re: current,
                        im: 0.,
                    },
                    C { re: 2., im: 0. },
                ],
                50.,
            )
            .unwrap();
            output["native"] = json!({"mode":name,"device":"cpu","precision":"float64/complex128","completed_steps":4,"dt_s":0.01,"fresh_solve_count":1,"initial_state":"zero","source_clock":if name=="direct"{"(n+1/2)*dt"}else{"n*dt"}});
            outputs.insert(name.into(), output);
        }
        for name in ["direct", "hybrid", "hybrid_response"] {
            let accuracy = window_arrays::compare(&outputs["direct"], &outputs[name]).unwrap();
            rows.push(json!({"implementation":name,"eligible":name!="hybrid_response","accuracy":accuracy,"complete_evaluation_s":1.}));
        }
        rows.push(json!({"implementation":"whole_device_window","eligible":false,"complete_evaluation_s":null,"unavailable_reason":"test has no admitted reduced family"}));
        (json!({"candidates":rows}), outputs)
    }
    fn check(record: &Value, refs: &References) -> Result<Vec<&'static str>, String> {
        replay(
            record,
            refs,
            ReferenceContract {
                device: "cpu",
                dt: 0.01,
                steps: 4,
                frequencies: &[1.],
                local_limit: 0.01,
            },
            |_| Err("no synthetic window admission".into()),
        )
    }
    #[test]
    fn actual_reference_comparisons_override_saved_pass_claims() {
        let (record, refs) = data();
        assert_eq!(check(&record, &refs).unwrap(), vec!["direct", "hybrid"]);
        let mut bad = record.clone();
        bad["candidates"][2]["eligible"] = json!(true);
        bad["candidates"][2]["accuracy"] = record["candidates"][1]["accuracy"].clone();
        assert!(check(&bad, &refs).is_err());
        let mut changed = refs.clone();
        changed.get_mut("hybrid").unwrap()["s11"][0][0] = json!(0.002);
        assert!(check(&record, &changed).is_err());
        let mut changed = refs.clone();
        changed.remove("direct");
        assert!(check(&record, &changed).is_err());
        let mut bad = record.clone();
        bad["candidates"][3]["complete_evaluation_s"] = json!(0.);
        assert!(check(&bad, &refs).is_err());
    }
    #[test]
    fn persisted_clock_counter_precision_and_roster_cannot_drift() {
        let (record, refs) = data();
        for (key, value) in [
            ("dt_s", json!(0.02)),
            ("completed_steps", json!(5)),
            ("fresh_solve_count", json!(0)),
            ("source_clock", json!("n*dt")),
            ("device", json!("cuda")),
            ("precision", json!("float32")),
        ] {
            let mut bad = refs.clone();
            bad.get_mut("direct").unwrap()["native"][key] = value;
            assert!(check(&record, &bad).is_err(), "{key}");
        }
        let mut bad = refs.clone();
        bad.get_mut("direct").unwrap()["frequencies_hz"] = json!([2.]);
        assert!(check(&record, &bad).is_err());
    }
    #[test]
    fn cuda_plan_replays_actual_device_and_refuses_cpu_substitution() {
        let (record, mut refs) = data();
        for output in refs.values_mut() {
            output["native"]["device"] = json!("cuda");
        }
        let check_cuda = |refs: &References| {
            replay(
                &record,
                refs,
                ReferenceContract {
                    device: "cuda",
                    dt: 0.01,
                    steps: 4,
                    frequencies: &[1.],
                    local_limit: 0.01,
                },
                |_| Err("no synthetic window admission".into()),
            )
        };
        assert_eq!(check_cuda(&refs).unwrap(), vec!["direct", "hybrid"]);
        assert!(check(&record, &refs).is_err());
        refs.get_mut("hybrid").unwrap()["native"]["device"] = json!("cpu");
        assert!(check_cuda(&refs).is_err());
    }
    #[test]
    fn transactional_plan_reopen_checks_payload_and_has_no_fresh_result() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let parent = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tmp")
            .canonicalize()
            .unwrap();
        let root = parent.join(format!(
            "finite-plan-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let (record, references) = data();
        let native_modes = check(&record, &references).unwrap();
        let saved = SavedPlan {
            record,
            references,
            native_modes,
        };
        let receipt = saved.publish(&root, 1 << 20).unwrap();
        assert_eq!(receipt["saved_output_is_fresh"], false);
        let (record, refs) = SavedPlan::read_files(&root, 1 << 20).unwrap();
        assert_eq!(check(&record, &refs).unwrap(), vec!["direct", "hybrid"]);
        let mut malformed = fs::read(root.join("direct.npz")).unwrap();
        let last = malformed.len() - 1;
        malformed[last] ^= 1;
        fs::write(root.join("direct.npz"), malformed).unwrap();
        // ZIP structural/readback failure is retained until this successful
        // regression has asserted it; no recursive shared-root removal.
        assert!(SavedPlan::read_files(&root, 1 << 20).is_err());
        for e in fs::read_dir(&root).unwrap() {
            let p = e.unwrap().path();
            assert!(p.is_file());
            fs::remove_file(p).unwrap();
        }
        fs::remove_dir(root).unwrap();
        let failed = parent.join(format!(
            "finite-plan-failed-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        assert!(saved.publish(&failed, 1).is_err());
        assert!(!failed.join("complete.json").exists());
        assert!(SavedPlan::read_files(&failed, 1 << 20).is_err());
        fs::remove_dir(failed).unwrap();
    }
}
