//! Fixed-query original FP64 family dispatcher admission. Replays retained
//! calibration arrays; no propagation or trusted serialized pass shortcuts.
use super::{DOCUMENT, Result, checked, keys, read};
use metaclaw_harp::whole_device::{
    original::{self, OriginalFamily},
    preparation,
    protocol::size,
    window, window_arrays,
    window_dispatcher::{self, Settings},
    window_evaluator,
    window_evidence::{self, WindowEvidence},
    window_family_worker, window_payload,
    window_plan::SavedPlan,
    window_selection::{self, Origin},
};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

pub(super) fn configured(c: &Value) -> bool {
    c["schema"] == "metaclaw.finite-window-family-worker-config/1"
}
pub(super) fn actual_device<'a>(c: &'a Value, mode: &str) -> &'a str {
    if mode == "whole_device_window" {
        "cpu"
    } else {
        c["device"].as_str().unwrap_or("cpu")
    }
}
fn profile(c: &Value) -> &'static str {
    if c["device"] == "cuda" {
        "finite_window_family_cuda"
    } else {
        "finite_window_family_cpu"
    }
}
fn runtime(c: &Value, ready: &Value) -> Result<Value> {
    let cpu = window_family_worker::runtime_identity(&c["package_identity"]);
    let identity = if c["device"] == "cuda" {
        &ready["runtime_identity"]
    } else {
        // Retained CPU packets predate the additive runtime_identity field.
        ready.get("runtime_identity").unwrap_or(&cpu)
    };
    if identity["device"] != c["device"]
        || identity["package_identity"] != c["package_identity"]
        || identity["numerical_runtime"] != "rust"
        || identity["precision"] != "float64/complex128"
        || identity["worker_profile"] != profile(c)
        || identity["cpu_threads"] != 1
    {
        return Err("family runtime identity".into());
    }
    if c["device"] == "cpu" && identity != &cpu {
        return Err("CPU family identity drift".into());
    }
    Ok(identity.clone())
}
fn path(c: &Value, key: &str) -> Result<PathBuf> {
    let p = Path::new(c[key].as_str().ok_or("family artifact path")?);
    checked(p)?;
    p.canonicalize().map_err(|e| e.to_string())
}
fn loaded<T>(
    c: &Value,
    action: impl FnOnce(&OriginalFamily, &WindowEvidence) -> Result<T>,
) -> Result<T> {
    if !configured(c)
        || !matches!(c["device"].as_str(), Some("cpu" | "cuda"))
        || c["precision"] != "float64"
        || !matches!(
            c["mode"].as_str(),
            Some("direct" | "hybrid" | "reduced" | "adaptive")
        )
        || !matches!(
            c["reduction_implementation"].as_str(),
            Some("auto" | "whole_device_window" | "local_response")
        )
    {
        return Err("family native FP64 route".into());
    }
    let l = &c["limits"];
    let m = OriginalFamily::load(
        &path(c, "model_path")?,
        c["family_id"].as_str().ok_or("family id")?,
        original::Limits {
            maximum_file_bytes: size(l, "artifact_bytes", 1 << 20, 512 << 20)?,
            maximum_array_bytes: size(l, "array_bytes", 1 << 20, 512 << 20)?,
            model: preparation::Limits {
                maximum_owned_bytes: size(l, "model_workspace_bytes", 1 << 20, 512 << 20)?,
                ..preparation::Limits::default()
            },
        },
    )?;
    let e = WindowEvidence::load(&path(c, "bundle_path")?, &m)?;
    if m.coefficients().rank() > size(l, "maximum_rank", 1, 1024)?
        || e.source().len() > size(l, "maximum_samples", 1, 10_000_000)?
    {
        return Err("family rank/sample budget".into());
    }
    window_evidence::validate_query(&c["query"])?;
    if c["query"]["family_id"] != c["family_id"]
        || c["query"]["frequencies_hz"] != json!(e.frequencies())
    {
        return Err("fixed family query".into());
    }
    let width = c["query"]["width_mm"].as_f64().ok_or("width")?;
    let knots = m.coefficients().knots();
    if width < knots[0] || width > knots[knots.len() - 1] {
        return Err("family width outside immutable model".into());
    }
    if c["mode"] == "reduced" && c["reduction_implementation"] != "local_response" {
        e.admit(&c["query"])?;
    }
    action(&m, &e)
}
fn settings_for<'a>(c: &'a Value, identity: &'a Value) -> Result<Settings<'a>> {
    let l = &c["limits"];
    Ok(Settings {
        logical_mode: c["mode"].as_str().ok_or("mode")?,
        reduction_implementation: c["reduction_implementation"]
            .as_str()
            .ok_or("reduction implementation")?,
        runtime_identity: identity,
        maximum_host_bytes: size(l, "native_host_bytes", 1 << 20, 2usize << 30)?,
        maximum_native_workspace_bytes: size(l, "native_workspace_bytes", 1 << 20, 2usize << 30)?,
        window: window::Limits {
            maximum_workspace_bytes: size(l, "window_workspace_bytes", 1 << 20, 2usize << 30)?,
            maximum_samples: size(l, "maximum_samples", 1, 10_000_000)?,
            decomposition_iterations: size(l, "decomposition_iterations", 1, 1_000_000)?,
        },
    })
}
pub(super) fn catalogue(c: &Value) -> Result<Value> {
    loaded(c, |m, e| {
        let mut d = window_evaluator::describe(m, e);
        d["actual_mode"] = json!("finite_window_family_prepared");
        d["supported_modes"] = json!([c["mode"]]);
        d["supported_reduction_implementations"] = json!([c["reduction_implementation"]]);
        d["fixed_query"] = c["query"].clone();
        d["selection_qualification_pending"] = json!(
            c["mode"] != "direct"
                && !(c["mode"] == "reduced" && c["reduction_implementation"] != "local_response")
        );
        d["worker_profile"] = json!(profile(c));
        d["native_backend"] = c["device"].clone();
        d["device"] = json!(if c["mode"] == "reduced"
            && c["reduction_implementation"] != "local_response"
        {
            "cpu"
        } else {
            "selection_pending"
        });
        Ok(d)
    })
}
pub(super) fn settings(request: &Value, c: &Value) -> Result<f64> {
    let s = &request["settings"];
    if request["query"] != c["query"]
        || !keys(
            s,
            &[
                "seconds",
                "host_memory_bytes",
                "device_memory_bytes",
                "storage_bytes",
                "harp_mode",
                "reduction_implementation",
            ],
        )
        || s["harp_mode"] != c["mode"]
        || s["reduction_implementation"] != c["reduction_implementation"]
    {
        return Err("family request must match its configured query/mode exactly".into());
    }
    let max = c["limits"]["query_seconds"]
        .as_f64()
        .filter(|n| n.is_finite() && *n > 0. && *n <= 3600.)
        .ok_or("configured family deadline")?;
    let seconds = s
        .get("seconds")
        .map_or(Some(max), Value::as_f64)
        .filter(|n| n.is_finite() && *n > 0. && *n <= 3600.)
        .ok_or("family request deadline")?;
    let workspace = [
        "array_bytes",
        "model_workspace_bytes",
        "window_workspace_bytes",
        "native_host_bytes",
        "native_workspace_bytes",
    ]
    .iter()
    .try_fold(0u64, |n, k| n.checked_add(c["limits"][k].as_u64()?))
    .ok_or("family aggregate workspace bounds")?;
    for (key, minimum) in [
        ("host_memory_bytes", workspace),
        (
            "device_memory_bytes",
            if c["device"] == "cuda" {
                c["limits"]["native_workspace_bytes"]
                    .as_u64()
                    .ok_or("device workspace")?
            } else {
                0
            },
        ),
        (
            "storage_bytes",
            c["limits"]["output_bytes"].as_u64().ok_or("storage")?,
        ),
    ] {
        if s.get(key)
            .is_some_and(|v| v.as_u64().is_none_or(|n| n < minimum))
        {
            return Err(format!("{key} smaller than configured family allowance"));
        }
    }
    Ok(seconds.min(max))
}
fn plan(
    c: &Value,
    root: &Path,
    reported: &Value,
    m: &OriginalFamily,
    e: &WindowEvidence,
    runtime: &Value,
) -> Result<Option<SavedPlan>> {
    let explicit = c["mode"] == "direct"
        || (c["mode"] == "reduced" && c["reduction_implementation"] != "local_response");
    if explicit {
        let expected = if c["mode"] == "direct" {
            "direct"
        } else {
            "whole_device_window"
        };
        if !c["saved_plan"].is_null()
            || reported["source"] != "explicit_mode"
            || reported["selected"] != expected
            || reported["candidates"] != json!([])
            || reported["operational_planning_solve_count"] != 0
            || reported["selection_wall_s"] != 0.
        {
            return Err("explicit family plan binding".into());
        }
        return Ok(None);
    }
    let settings = settings_for(c, runtime)?;
    let expected = window_dispatcher::saved_identity(m, e, &c["query"], &settings)?;
    let reused = !c["saved_plan"].is_null();
    let directory = if reused {
        path(c, "saved_plan")?
    } else {
        root.join("prepared-plan")
    };
    let saved = SavedPlan::load(
        &directory,
        &expected,
        m,
        e,
        size(&c["limits"], "output_bytes", 128 << 10, 1 << 30)?,
    )?;
    let selected = window_selection::select(
        saved.record(),
        &expected,
        settings.logical_mode,
        settings.reduction_implementation,
        c["query"]["expected_evaluations"]
            .as_u64()
            .ok_or("expected evaluations")? as usize,
        if reused {
            Origin::Persisted
        } else {
            Origin::FreshCalibration
        },
    )?;
    for key in [
        "source",
        "selected",
        "expected_evaluations",
        "estimated_remaining_cost_s",
    ] {
        if reported[key] != selected[key] {
            return Err(format!("family plan replay differs: {key}"));
        }
    }
    if reported["candidates"] != saved.record()["candidates"]
        || reported["persisted_plan_reuse"] != reused
        || reported["operational_planning_solve_count"]
            != if reused {
                json!(0)
            } else {
                saved.record()["planning_solve_count"].clone()
            }
    {
        return Err("family plan reference/count binding".into());
    }
    if reused {
        if reported["saved_output_is_fresh"] != false
            || reported["numerical_references_replayed"] != true
            || reported["historical_planning_solve_count"] != saved.record()["planning_solve_count"]
        {
            return Err("saved family plan freshness/history".into());
        }
    } else {
        let declared = Path::new(
            reported["record_receipt"]["directory"]
                .as_str()
                .ok_or("plan receipt directory")?,
        );
        checked(declared)?;
        if declared.canonicalize().map_err(|e| e.to_string())?
            != directory.canonicalize().map_err(|e| e.to_string())?
        {
            return Err("plan receipt outside owned preparation".into());
        }
    }
    Ok(Some(saved))
}
pub(super) fn ready(v: &Value, c: &Value, root: &Path, description: &Value) -> Result<()> {
    loaded(c, |m, e| {
        let a = &v["admission"];
        let base = window_evaluator::describe(m, e);
        if v["worker_profile"] != profile(c)
            || v["actual_device"]
                != actual_device(c, a["selected_implementation"].as_str().unwrap_or(""))
            || v["precision"] != "float64/complex128"
            || v["query"] != c["query"]
            || a["descriptor"] != base
            || description["model_id"] != base["model_id"]
            || a["query"] != c["query"]
            || a["requested_mode"] != c["mode"]
            || a["reduction_implementation"] != c["reduction_implementation"]
            || a["selected_implementation"] != a["plan"]["selected"]
        {
            return Err("family ready identity/mode/query mismatch".into());
        }
        plan(c, root, &a["plan"], m, e, &runtime(c, v)?)?;
        Ok(())
    })
}
pub(super) fn verify_payload(
    output: &Path,
    query: &Value,
    result: &Value,
    delivery: &Value,
    c: &Value,
    root: &Path,
) -> Result<()> {
    let ready = read(
        &root.parent().ok_or("owner parent")?.join("READY.json"),
        DOCUMENT,
    )?;
    let admission = read(&root.join("worker/ADMISSION.json"), DOCUMENT)?;
    if admission != ready["admission"]
        || result["planning"] != admission["plan"]
        || query != &c["query"]
    {
        return Err("family immutable admission/result binding".into());
    }
    loaded(c, |m, e| {
        let base = window_evaluator::describe(m, e);
        let saved = plan(c, root, &result["planning"], m, e, &runtime(c, &ready)?)?;
        verify_numerical(query, result, c, &base, saved.as_ref())
    })?;
    let bytes = window_payload::verify_arrays(
        &output.join("payload.npz"),
        result,
        size(&c["limits"], "output_bytes", 128 << 10, 1 << 30)?,
    )?;
    if delivery["schema"] != "metaclaw.finite-window-family-delivery/1"
        || delivery["payload"] != result["payload_receipt"]
        || delivery["payload"]["payload_file"] != "payload.npz"
        || delivery["payload"]["payload_bytes"].as_u64() != Some(bytes as u64)
        || delivery["payload"]["required_array_count"] != 8
        || delivery["payload"]["durable_file_contents_read_back"] != true
        || delivery["publication_origin"] != result["evidence"]["publication_origin"]
    {
        return Err("family payload/delivery differs".into());
    }
    Ok(())
}
fn verify_numerical(
    query: &Value,
    result: &Value,
    c: &Value,
    d: &Value,
    saved: Option<&SavedPlan>,
) -> Result<()> {
    window_arrays::validate(result)?;
    let mode = result["implementation_mode"]
        .as_str()
        .ok_or("implementation mode")?;
    let e = &result["evidence"];
    let p = &e["numerical_provenance"];
    let publication = e["fresh_solve_count"]
        .as_u64()
        .filter(|n| *n > 0)
        .ok_or("positive publication count")?;
    let fresh = e["publication_origin"] == "fresh_production";
    let pending = e["publication_origin"] == "fresh_selected_planning_trial";
    if result["schema"] != window_evaluator::RESULT_SCHEMA
        || result["query"] != *query
        || result["frequencies_hz"] != query["frequencies_hz"]
        || result["actual_mode"] != c["mode"]
        || result["requested_mode"] != c["mode"]
        || result["executed_mode"] != mode
        || result["planning"]["selected"] != mode
        || result["actual_device"] != actual_device(c, mode)
        || result["precision"] != "float64/complex128"
        || result["model_id"] != d["model_id"]
        || result["rank"] != d["rank"]
        || result["full_dimension"] != d["full_dimension"]
        || result["geometry"] != d["geometry"]
        || e["model_id"] != d["model_id"]
        || e["family_id"] != d["family_id"]
        || e["contract"] != d["contract"]
        || e["physical_convergence"] != "not_established"
        || e["mathematical_certificate"] != false
        || e["response_kind"] != window_evidence::RESPONSE_KIND
        || e["operational_reference_solves_this_evaluation"] != 0
        || e["planning_solve_count"] != result["planning"]["operational_planning_solve_count"]
        || (!fresh && !pending)
    {
        return Err("family numerical output/owner binding".into());
    }
    if pending
        && (publication != 1
            || e["production_solve_count"] != 0
            || saved.is_none()
            || result["planning"]["persisted_plan_reuse"] != false)
    {
        return Err("saved or repeated result cannot become fresh planning output".into());
    }
    if fresh && e["production_solve_count"].as_u64().is_none_or(|n| n == 0) {
        return Err("fresh family production counter".into());
    }
    if e["full_grid_update_calls_this_evaluation"]
        != if fresh && mode != "whole_device_window" {
            d["contract"]["sample_count"].clone()
        } else {
            json!(0)
        }
        || e["reduced_endpoint_executed"] != json!(fresh && mode == "whole_device_window")
    {
        return Err("family actual work counters".into());
    }
    if mode == "whole_device_window" {
        window_evaluator::admit_described_query(query, d)?;
        window_evaluator::validate_provenance(p, d)?;
        if e["actual_terminal_clock"] != "(n+1/2)*dt (explicit midpoint)" {
            return Err("window terminal clock".into());
        }
    } else {
        if !matches!(mode, "direct" | "hybrid" | "hybrid_response")
            || p["mode"] != mode
            || p["device"] != actual_device(c, mode)
            || p["precision"] != "float64/complex128"
            || p["completed_steps"] != d["contract"]["sample_count"]
            || p["dt_s"] != d["contract"]["dt_s"]
            || p["fresh_solve_count"].as_u64().is_none_or(|n| n == 0)
            || p["initial_state"] != "zero"
            || p["source_clock"]
                != if mode == "direct" {
                    "(n+1/2)*dt"
                } else {
                    "n*dt"
                }
            || e["actual_terminal_clock"]
                != if mode == "direct" {
                    "(n+1/2)*dt (explicit midpoint)"
                } else {
                    "n*dt (implicit local midpoint)"
                }
        {
            return Err("native FP64 clock/mode/counter binding".into());
        }
    }
    if let Some(saved) = saved {
        if window_arrays::compare(saved.reference("direct").ok_or("reference Direct")?, result)?["passed"]
            != true
        {
            return Err("fresh family output lost strict reference admission".into());
        }
        if pending {
            let reference = saved.reference(mode).ok_or("fresh selected reference")?;
            for key in [
                "frequencies_hz",
                "voltage",
                "current",
                "source_voltage",
                "s11",
                "impedance_ohm",
                "impedance_pole",
                "excitation_valid",
            ] {
                if result[key] != reference[key] {
                    return Err("fresh planning payload differs from executed reference".into());
                }
            }
        }
    } else if pending || !matches!(mode, "direct" | "whole_device_window") {
        return Err("implicit family result lacks replayed qualification".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn native_reader_binds_fp64_clock_fresh_work_and_requires_local_qualification() {
        let query = json!({"schema":window_evidence::QUERY_SCHEMA,"family_id":"f","width_mm":10.,"frequencies_hz":[4e9],"accuracy_policy":"validated_points","expected_evaluations":1});
        let config = json!({"mode":"direct"});
        let descriptor = json!({"model_id":"m","family_id":"f","rank":2,"full_dimension":100,"geometry":{},"contract":{"dt_s":1e-12,"sample_count":4}});
        let evidence = json!({"fresh_solve_count":1,"publication_origin":"fresh_production","production_solve_count":1,"model_id":"m","family_id":"f","contract":descriptor["contract"],"physical_convergence":"not_established","mathematical_certificate":false,"response_kind":window_evidence::RESPONSE_KIND,"operational_reference_solves_this_evaluation":0,"planning_solve_count":0,"full_grid_update_calls_this_evaluation":4,"reduced_endpoint_executed":false,"actual_terminal_clock":"(n+1/2)*dt (explicit midpoint)","numerical_provenance":{"mode":"direct","device":"cpu","precision":"float64/complex128","completed_steps":4,"dt_s":1e-12,"fresh_solve_count":1,"initial_state":"zero","source_clock":"(n+1/2)*dt"}});
        let mut result = json!({"schema":window_evaluator::RESULT_SCHEMA,"query":query,"frequencies_hz":[4e9],"voltage":[[1.,0.]],"current":[[0.02,0.]],"source_voltage":[[2.,0.]],"s11":[[0.,0.]],"impedance_ohm":[[50.,0.]],"impedance_pole":[false],"excitation_valid":[true],"actual_mode":"direct","requested_mode":"direct","implementation_mode":"direct","executed_mode":"direct","planning":{"selected":"direct","operational_planning_solve_count":0},"actual_device":"cpu","precision":"float64/complex128","model_id":"m","rank":2,"full_dimension":100,"geometry":{},"evidence":evidence});
        verify_numerical(&query, &result, &config, &descriptor, None).unwrap();
        let mut cuda = result.clone();
        cuda["actual_device"] = json!("cuda");
        cuda["evidence"]["numerical_provenance"]["device"] = json!("cuda");
        let cuda_config = json!({"mode":"direct","device":"cuda"});
        verify_numerical(&query, &cuda, &cuda_config, &descriptor, None).unwrap();
        assert!(verify_numerical(&query, &cuda, &config, &descriptor, None).is_err());
        assert!(verify_numerical(&query, &result, &cuda_config, &descriptor, None).is_err());
        for (key, v) in [
            ("completed_steps", json!(3)),
            ("dt_s", json!(2e-12)),
            ("precision", json!("float32/complex64")),
            ("source_clock", json!("n*dt")),
            ("fresh_solve_count", json!(0)),
            ("initial_state", json!("saved")),
        ] {
            let mut bad = result.clone();
            bad["evidence"]["numerical_provenance"][key] = v;
            assert!(
                verify_numerical(&query, &bad, &config, &descriptor, None).is_err(),
                "{key}"
            );
        }
        for (key, v) in [
            ("full_grid_update_calls_this_evaluation", json!(0)),
            ("publication_origin", json!("fresh_selected_planning_trial")),
            ("planning_solve_count", json!(1)),
            ("physical_convergence", json!("passed")),
        ] {
            let mut bad = result.clone();
            bad["evidence"][key] = v;
            assert!(
                verify_numerical(&query, &bad, &config, &descriptor, None).is_err(),
                "{key}"
            );
        }
        result["implementation_mode"] = json!("hybrid");
        result["executed_mode"] = json!("hybrid");
        result["planning"]["selected"] = json!("hybrid");
        result["evidence"]["numerical_provenance"]["mode"] = json!("hybrid");
        result["evidence"]["numerical_provenance"]["source_clock"] = json!("n*dt");
        result["evidence"]["actual_terminal_clock"] = json!("n*dt (implicit local midpoint)");
        assert!(verify_numerical(&query, &result, &config, &descriptor, None).is_err());
    }
    #[test]
    fn fixed_query_mode_and_resource_limits_cannot_be_selected_by_client() {
        let c = json!({"query":{"width":10},"mode":"adaptive","reduction_implementation":"auto","limits":{"query_seconds":30.,"array_bytes":10,"model_workspace_bytes":10,"window_workspace_bytes":10,"native_host_bytes":10,"native_workspace_bytes":10,"output_bytes":10}});
        let r = json!({"query":c["query"],"settings":{"harp_mode":"adaptive","reduction_implementation":"auto"}});
        assert_eq!(settings(&r, &c).unwrap(), 30.);
        for (key, v) in [
            ("harp_mode", json!("direct")),
            ("reduction_implementation", json!("whole_device_window")),
            ("host_memory_bytes", json!(49)),
            ("seconds", json!(-1)),
        ] {
            let mut bad = r.clone();
            bad["settings"][key] = v;
            assert!(settings(&bad, &c).is_err());
        }
        let mut bad = r;
        bad["query"]["width"] = json!(11);
        assert!(settings(&bad, &c).is_err());
    }
    #[test]
    fn reduced_selection_on_cuda_backend_still_reports_cpu() {
        let c = json!({"device":"cuda","package_identity":"owned"});
        assert_eq!(actual_device(&c, "whole_device_window"), "cpu");
        assert_eq!(actual_device(&c, "direct"), "cuda");
        assert!(
            runtime(
                &c,
                &json!({"runtime_identity":window_family_worker::runtime_identity(&json!("owned"))})
            )
            .is_err()
        );
        let ready = json!({"runtime_identity":{"device":"cuda","package_identity":"owned","numerical_runtime":"rust","precision":"float64/complex128","worker_profile":"finite_window_family_cuda","cpu_threads":1}});
        assert!(runtime(&c, &ready).is_ok());
        let mut wrong = ready.clone();
        wrong["runtime_identity"]["precision"] = json!("float32/complex64");
        assert!(runtime(&c, &wrong).is_err());
    }
}
