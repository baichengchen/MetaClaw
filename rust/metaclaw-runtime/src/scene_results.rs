//! General scene output admission and saved reopening. Exact input and native
//! arrays stay bound to one job; a read never dispatches a fresh solve.
use crate::field_view::{array, no_links, npy, owned_file};
use metaclaw_harp::scene::{ScenePlan, reuse::exact_json};
use metaclaw_harp::physical::PhysicalObserver;
use metaclaw_harp::{application_output, observe::Complex64};
use serde_json::{Value, json};
use std::{
    collections::BTreeSet,
    fs,
    io::Read,
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
mod modes;
mod spectral;
pub mod bank;
const LIMIT: u64 = 8 * 1024 * 1024;
// The residual calls host libm hypot; Linux and Windows may round its final
// scalar differently. RF values and all retained spectrum arrays remain exact.
// This is a floating-point replay allowance, not an output accuracy tolerance.
fn residual_matches(actual: f64, expected: f64) -> bool {
    actual.is_finite()
        && expected.is_finite()
        && actual >= 0.
        && expected >= 0.
        && (actual == expected
            || (actual - expected).abs() <= 8. * f64::EPSILON * actual.abs().max(expected.abs()))
}
fn read(root: &Path, name: &str) -> Result<Value> {
    let mut bytes = Vec::new();
    owned_file(root, name, LIMIT)?
        .take(LIMIT + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > LIMIT {
        return Err("scene receipt limit".into());
    }
    Ok(serde_json::from_slice(&bytes)?)
}

fn event_field_matches(name: &str, result: &Value, event: Option<&Value>) -> bool {
    if event == Some(result) {
        return true;
    }
    // Only DELIVERY includes the allocator sample, taken after serializing
    // the body. Verify every member committed earlier in RESULT.
    if name == "request_phase_timing"
        && let (Some(saved), Some(delivery)) = (result.as_object(), event.and_then(Value::as_object))
        && delivery.len() == saved.len() + 2
        && let (Some(live), Some(peak)) = (
            delivery.get("host_live_heap_bytes").and_then(Value::as_u64),
            delivery.get("host_peak_heap_bytes").and_then(Value::as_u64),
        )
    {
        return live <= peak
            && !saved.contains_key("host_live_heap_bytes")
            && !saved.contains_key("host_peak_heap_bytes")
            && saved.iter().all(|(key, value)| delivery.get(key) == Some(value));
    }
    false
}
fn flat(value: &Value) -> Result<Vec<f64>> {
    fn add(v: &Value, out: &mut Vec<f64>) -> Result<()> {
        if let Some(a) = v.as_array() {
            for v in a {
                add(v, out)?;
            }
        } else {
            out.push(
                v.as_f64()
                    .filter(|v| v.is_finite())
                    .ok_or("finite array value")?,
            );
        }
        Ok(())
    }
    let mut out = vec![];
    add(value, &mut out)?;
    Ok(out)
}
fn archive(root: &Path, name: &str, expected: &[&str]) -> Result<zip::ZipArchive<fs::File>> {
    let z = zip::ZipArchive::new(owned_file(root, name, 16 * 1024 * 1024)?)?;
    let names = z
        .file_names()
        .map(|n| n.map(|name| name.into_owned()))
        .collect::<std::result::Result<BTreeSet<_>, _>>()?;
    let expected: BTreeSet<_> = expected.iter().map(|s| format!("{s}.npy")).collect();
    if z.len() != names.len() || names != expected {
        return Err("native archive member roster differs".into());
    }
    Ok(z)
}
fn shape(dims: &[usize]) -> String {
    if dims.len() == 1 {
        format!("({},)", dims[0])
    } else {
        format!(
            "({})",
            dims.iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(",")
        )
    }
}
fn check_array(
    z: &mut zip::ZipArchive<fs::File>,
    name: &str,
    dtype: &str,
    dims: &[usize],
    expected: &[f64],
) -> Result<()> {
    let data = array(z, name, dtype, &shape(dims), expected.len())?;
    if data != expected {
        return Err(format!("{name} differs from the bound numerical receipt").into());
    }
    Ok(())
}
/// Terminal duration evidence is checked from immutable source/clock metadata;
/// reopening never allocates a mesh for every sampled-loss frequency.
fn duration_steps(
    plan: &ScenePlan,
    forwards: &[Value],
    aggregate: Option<&Value>,
) -> Result<Vec<usize>> {
    if forwards.len() != plan.forward_count() {
        return Err("complete native forward roster required".into());
    }
    let mut steps = Vec::with_capacity(forwards.len());
    for (index, forward) in forwards.iter().enumerate() {
        let count = usize::try_from(
            forward["completed_steps"]
                .as_u64()
                .ok_or("native completed steps required")?,
        )?;
        plan.validate_duration_report_for_forward(index, forward.get("automatic_duration"), count)?;
        steps.push(count);
    }
    if plan.automatic_duration().is_some() {
        let reports: Vec<_> = forwards
            .iter()
            .map(|f| f["automatic_duration"].clone())
            .collect();
        let expected = if reports.len() == 1 {
            reports[0].clone()
        } else {
            json!({"per_forward":reports,"scope":"independent fresh automatic-duration trajectory per material-frequency forward"})
        };
        if aggregate != Some(&expected) {
            return Err("aggregate automatic-duration report differs from native forwards".into());
        }
    } else if aggregate.is_some() {
        return Err("unrequested automatic-duration report".into());
    }
    Ok(steps)
}
fn validate_field_steps(
    plan: &ScenePlan,
    fields: &Value,
    observer: &Value,
    steps: &[usize],
) -> Result<()> {
    if plan.automatic_duration().is_none() {
        if fields["sample_count"] != plan.steps_per_forward() {
            return Err("field temporal sample count differs".into());
        }
        return Ok(());
    }
    let frequencies = observer["frequencies_hz"]
        .as_array()
        .ok_or("field frequencies")?;
    let counts = frequencies
        .iter()
        .map(|f| {
            let index = if plan.is_frequency_specific_loss() {
                plan.frequencies()
                    .iter()
                    .position(|v| f.as_f64() == Some(*v))
                    .ok_or("field frequency")?
            } else {
                0
            };
            steps.get(index).copied().ok_or("field forward step count")
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let minimum = *counts.iter().min().ok_or("field sample count roster")?;
    let maximum = *counts.iter().max().ok_or("field sample count roster")?;
    let sample_count = if minimum == maximum {
        json!(minimum)
    } else {
        json!(counts)
    };
    let coverage = json!({"complete":true,
        "expected_samples_per_observation":sample_count,"observed_min":minimum,"observed_max":maximum,
        "samples_per_frequency":counts,"frequencies_hz":frequencies,
        "scope":"actual completed trajectory per observed frequency; unexecuted allocation excluded"});
    if fields["sample_count"] != sample_count || fields["metadata"]["coverage"] != coverage {
        return Err(
            "automatic-duration field coverage differs from acknowledged native steps".into(),
        );
    }
    Ok(())
}
pub fn verify(output: &Path, job: &Value, event: &Value) -> Result<Value> {
    verify_policy(output, job, event, false)
}
/// Explicit future-mode route. Ordinary installed Direct readers remain strict.
pub fn verify_modes(output: &Path, job: &Value, event: &Value) -> Result<Value> {
    verify_policy(output, job, event, true)
}
fn verify_policy(output: &Path, job: &Value, event: &Value, local_modes: bool) -> Result<Value> {
    verify_timed(output, job, Some(event), local_modes, &mut VerifyTiming::default(), None, None)
}

#[derive(Default)]
pub(crate) struct VerifyTiming {
    pub scene_plan_s: f64,
    pub prepare_forward_s: f64,
    pub arrays_s: f64,
}

pub struct VerifyMemo {
    key: Value,
    plan: Arc<ScenePlan>,
    support_index: usize,
    axes: [Vec<f64>; 3],
    observer: Option<Arc<PhysicalObserver>>,
}

pub fn verify_cached(
    output: &Path,
    job: &Value,
    event: &Value,
    memo: &mut Option<VerifyMemo>,
) -> Result<Value> {
    verify_cached_timed(output, job, event, memo, None, &mut VerifyTiming::default())
}

pub(crate) fn verify_cached_timed(
    output: &Path,
    job: &Value,
    event: &Value,
    memo: &mut Option<VerifyMemo>,
    readiness: Option<&(Value, Arc<ScenePlan>)>,
    timing: &mut VerifyTiming,
) -> Result<Value> {
    verify_timed(output, job, Some(event), false, timing, Some(memo), readiness)
}

pub(crate) fn verify_durable(
    output: &Path,
    job: &Value,
    memo: &mut Option<VerifyMemo>,
    readiness: Option<&(Value, Arc<ScenePlan>)>,
    timing: &mut VerifyTiming,
) -> Result<Value> {
    verify_timed(output, job, None, false, timing, Some(memo), readiness)
}

fn bind_event(result: &Value, event: &Value) -> Result<()> {
    if result.as_object().is_none_or(|m| {
        m.iter().any(|(k, v)| !event_field_matches(k, v, event.get(k)))
    }) {
        return Err("immutable native result differs from terminal event".into());
    }
    Ok(())
}

pub(crate) fn bind_delivery(output: &Path, verified: &Value, event: &Value) -> Result<()> {
    bind_event(verified, event)?;
    no_links(output)?;
    if read(&fs::canonicalize(output)?, "DELIVERY.json")? != *event {
        return Err("durable native delivery differs from terminal event".into());
    }
    Ok(())
}

fn verify_timed(
    output: &Path,
    job: &Value,
    event: Option<&Value>,
    local_modes: bool,
    timing: &mut VerifyTiming,
    memo: Option<&mut Option<VerifyMemo>>,
    readiness: Option<&(Value, Arc<ScenePlan>)>,
) -> Result<Value> {
    no_links(output)?;
    let root = fs::canonicalize(output)?;
    let id = job["id"]
        .as_str()
        .filter(|s| crate::studio_history::valid_id(s))
        .ok_or("job identity")?;
    let request = json!({"scene":job["scene"],"solver":job["solver"],"candidate":job["requested_candidate"],"settings":job["settings"]});
    if read(&root, "case.json")? != request {
        return Err("saved physical request differs".into());
    }
    let result = read(&root, "RESULT.json")?;
    if let Some(event) = event {
        bind_event(&result, event)?;
    }
    let plan = if let Some(hit) = memo.as_ref().and_then(|entry| entry.as_ref())
        .filter(|entry| exact_json(&entry.key, &request))
    {
        Arc::clone(&hit.plan)
    } else if let Some((_, plan)) = readiness.filter(|(key, _)| {
        !request["candidate"].is_null()
            && ["scene", "candidate", "settings"].iter().all(|field| exact_json(&key[*field], &request[*field]))
    }) {
        Arc::clone(plan)
    } else {
        let plan_start = Instant::now();
        let plan = if local_modes {
            ScenePlan::from_mode_request(
                &job["scene"],
                Some(&job["requested_candidate"]),
                &job["settings"],
            )?.0
        } else {
            ScenePlan::from_request(
                &job["scene"],
                Some(&job["requested_candidate"]),
                &job["settings"],
            )?
        };
        timing.scene_plan_s = plan_start.elapsed().as_secs_f64();
        Arc::new(plan)
    };
    let actual = if local_modes && result.get("mode_plan").is_some() {
        result["mode_plan"]["executed"]
            .as_str()
            .ok_or("executed mode required")?
    } else {
        "direct"
    };
    let arrays_start = Instant::now();
    let support = memo.map(|entry| SupportMemo { entry, key: request, plan: &plan });
    verify_arrays_timed(&root, job, &result, &plan, NativeRun { id, actual }, timing, support)?;
    timing.arrays_s = (arrays_start.elapsed().as_secs_f64() - timing.prepare_forward_s).max(0.);
    if local_modes {
        modes::verify(&root, job, event.ok_or("mode completion event absent")?, &result, &plan)?;
    } else if result.get("mode_plan").is_some() {
        return Err("local-mode result in Direct profile".into());
    }
    Ok(result)
}
/// HARP-045: a saved check block must be exactly the one derived from this
/// verified result, so the runtime returns it unchanged. Results from workers
/// predating the block stay admissible and are returned without one; none is
/// synthesized for them.
fn verify_check_block(result: &Value, forward_count: usize) -> Result<()> {
    if let Some(checks) = result.get("checks")
        && *checks != application_output::check_block(result, forward_count)
    {
        return Err("HARP check block differs from the saved native result".into());
    }
    Ok(())
}
/// A pre-default tangent receipt cannot silently become causal on replay.
/// Ordinary conductivity/PEC scenes retain their existing saved-result format.
fn verify_material_models(expected: Option<&Value>, result: &Value) -> Result<()> {
    let Some(expected) = expected else { return Ok(()); };
    if result.get("material_models").is_none() {
        return Err("Saved loss-tangent result lacks its material-model receipt; retain it as legacy per_frequency evidence or request a fresh evaluation".into());
    }
    if result.get("material_models") != Some(expected)
        || result["native_forwards"].as_array().is_none_or(|forwards|
            forwards.iter().any(|forward| forward.get("material_models") != Some(expected)))
    {
        return Err("Material-model receipt differs from the planned material model".into());
    }
    Ok(())
}

fn verify_arrays(
    root: &Path,
    job: &Value,
    result: &Value,
    plan: &ScenePlan,
    id: &str,
    actual: &str,
) -> Result<()> {
    verify_arrays_timed(root, job, result, plan, NativeRun { id, actual }, &mut VerifyTiming::default(), None)
}

struct SupportMemo<'a> {
    entry: &'a mut Option<VerifyMemo>,
    key: Value,
    plan: &'a Arc<ScenePlan>,
}

/// The native run a saved result must name: its id and executed mode.
#[derive(Clone, Copy)]
struct NativeRun<'a> {
    id: &'a str,
    actual: &'a str,
}

fn verify_arrays_timed(
    root: &Path,
    job: &Value,
    result: &Value,
    plan: &ScenePlan,
    run: NativeRun<'_>,
    timing: &mut VerifyTiming,
    support_memo: Option<SupportMemo<'_>>,
) -> Result<()> {
    let NativeRun { id, actual } = run;
    verify_material_models(plan.resource().get("material_models"), result)?;
    if !["direct", "hybrid", "hybrid_response"].contains(&actual)
        || result["schema"] != "metaclaw.rust-scene-native-result/1"
        || result["status"] != "completed"
        || result["native_run_id"] != id
        || result["fresh_solve_performed"] != true
        || result["dynamic_state_reset"] != true
        || result["gpu_fence_verified"] != true
        || result["numerical_settings"] != job["settings"]
        || result["candidate"] != job["requested_candidate"]
        || result["resolved_settings"] != plan.effective_settings()
        || result["resources"] != *plan.resource()
        || result["evidence"]["actual_mode"] != actual
        || result["evidence"]["accuracy_qualified"] != false
        || result["evidence"]["radiation_calculated"] != plan.spectral_request().is_some_and(|r| r.radiation.is_some())
        || result["scene_ref"]
            != json!({"id":job["scene"]["id"],"revision":job["scene"]["revision"]})
        || result["solver"] != "harp_v1"
        || result["reference_ohm"] != 50.
        || result["frequencies_hz"] != json!(plan.frequencies())
    {
        return Err("native ownership, physical execution or mode differs".into());
    }
    let forwards = result["native_forwards"]
        .as_array()
        .filter(|v| v.len() == plan.forward_count())
        .ok_or("complete native forward roster required")?;
    let steps = duration_steps(plan, forwards, result.get("automatic_duration"))?;
    if plan.automatic_duration().is_some() && actual != "direct" {
        return Err("Automatic duration requires explicit Direct propagation".into());
    }
    let mut port_data = vec![];
    for (index, f) in forwards.iter().enumerate() {
        let frequencies = if plan.is_frequency_specific_loss() {
            json!([plan.frequencies()[index]])
        } else {
            json!(plan.frequencies())
        };
        if f["index"] != index
            || f["native_run_id"] != format!("{id}-f{index:04}")
            || f["frequencies_hz"] != frequencies
            || f["execution"] != "completed"
            || f["actual_mode"] != actual
            || f["fresh_solve_counter_before"] != 0
            || f["fresh_solve_counter"] != 1
            || f["dt_seconds"] != plan.dt()
            || f["gpu_fence_verified"] != true
            || f["dynamic_state_reset"] != true
        {
            return Err("native forward identity, clock or fresh-state counter differs".into());
        }
        let volts = flat(&f["port_voltage_dft"])?;
        let amps = flat(&f["port_current_dft"])?;
        let source = flat(&f["source_voltage_dft"])?;
        if volts.len() != frequencies.as_array().ok_or("frequencies")?.len() * 2
            || amps.len() != volts.len()
            || source.len() != volts.len()
        {
            return Err("incomplete port spectra".into());
        }
        for q in 0..volts.len() / 2 {
            port_data.extend_from_slice(&volts[2 * q..2 * q + 2]);
            port_data.extend_from_slice(&amps[2 * q..2 * q + 2]);
            port_data.extend_from_slice(&source[2 * q..2 * q + 2]);
        }
    }
    let has_fields = plan.field_request().is_some();
    let expected = if has_fields {
        vec![
            "frequencies_hz",
            "source_voltage",
            "s11",
            "impedance_ohm",
            "field_raw_dft",
            "field_peak",
            "field_source_voltage",
            "field_frequencies_hz",
            "field_points_m",
            "field_source_valid",
        ]
    } else {
        vec!["frequencies_hz", "source_voltage", "s11", "impedance_ohm"]
    };
    let mut payload = archive(root, "payload.npz", &expected)?;
    let n = plan.frequencies().len();
    check_array(
        &mut payload,
        "frequencies_hz",
        "<f8",
        &[n],
        plan.frequencies(),
    )?;
    check_array(&mut payload, "s11", "<c16", &[n], &flat(&result["s11"])?)?;
    check_array(
        &mut payload,
        "impedance_ohm",
        "<c16",
        &[n],
        &flat(&result["impedance_ohm"])?,
    )?;
    let sources: Vec<_> = port_data
        .as_chunks::<6>()
        .0
        .iter()
        .flat_map(|v| v[4..6].iter().copied())
        .collect();
    check_array(&mut payload, "source_voltage", "<c16", &[n], &sources)?;
    let pair = |re: f64, im: f64| Complex64 { re, im };
    let rf = port_data
        .as_chunks::<6>()
        .0
        .iter()
        .map(|v| application_output::rf(pair(v[0], v[1]), pair(v[2], v[3]), pair(v[4], v[5]), 50.))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    if result["s11"] != json!(rf.iter().map(|r| [r.s11.re, r.s11.im]).collect::<Vec<_>>())
        || result["impedance_ohm"]
            != json!(rf.iter().map(|r| [r.zin.re, r.zin.im]).collect::<Vec<_>>())
    {
        return Err("RF extraction differs from the retained native port spectrum".into());
    }
    let residuals = flat(&result["source_law_relative_residual"])?;
    if residuals.len() != rf.len()
        || residuals.iter().zip(&rf).any(|(&actual, expected)| {
            !residual_matches(actual, expected.source_law_relative_residual)
        })
    {
        return Err("source-law residual differs beyond host floating-point rounding".into());
    }
    verify_check_block(result, plan.forward_count())?;
    let mut native_names = vec![
        "frequencies_hz",
        "port_dft",
        "field_raw_dft",
        "axis_x_m",
        "axis_y_m",
        "axis_z_m",
    ];
    if has_fields {
        native_names.extend([
            "observer_offsets",
            "observer_indices",
            "observer_coefficients",
            "observer_magnetic",
        ]);
    }
    let mut native = archive(root, "native.npz", &native_names)?;
    // Recompile the physical sampling support from the exact submitted scene.
    // This is admission/readback work; it never propagates fields.
    let support_index = if plan.is_frequency_specific_loss() {
        plan.field_request()
            .and_then(|v| v["frequencies_hz"][0].as_f64())
            .and_then(|f| plan.frequencies().iter().position(|x| *x == f))
            .unwrap_or(0)
    } else {
        0
    };
    let prepared;
    let (axes, observer) = if let Some(cache) = support_memo {
        if cache.entry.as_ref().is_none_or(|entry| {
            entry.support_index != support_index || !exact_json(&entry.key, &cache.key)
        }) {
            let start = Instant::now();
            let physical = plan.prepare_forward(support_index)?;
            timing.prepare_forward_s = start.elapsed().as_secs_f64();
            *cache.entry = Some(VerifyMemo {
                key: cache.key,
                plan: Arc::clone(cache.plan),
                support_index,
                axes: physical.mesh.axes.clone(),
                observer: physical.observer.clone(),
            });
        }
        let entry = cache.entry.as_ref().expect("verified support");
        (&entry.axes, &entry.observer)
    } else {
        let start = Instant::now();
        prepared = plan.prepare_forward(support_index)?;
        timing.prepare_forward_s = start.elapsed().as_secs_f64();
        (&prepared.mesh.axes, &prepared.observer)
    };
    for (name, axis) in ["axis_x_m", "axis_y_m", "axis_z_m"]
        .iter()
        .zip(axes)
    {
        check_array(&mut native, name, "<f8", &[axis.len()], axis)?;
    }
    if has_fields {
        let support = observer.as_ref().ok_or("missing legacy observer support")?;
        let legacy;
        let support = if let Some(spectral) = plan.spectral_support() {
            let rows = spectral.legacy_scalars;
            let terms = support.offsets[rows];
            legacy = metaclaw_harp::physical::PhysicalObserver {
                offsets: support.offsets[..=rows].to_vec(),
                indices: support.indices[..terms].to_vec(),
                coefficients: support.coefficients[..terms].to_vec(),
                magnetic: support.magnetic[..rows].to_vec(),
            };
            &legacy
        } else { support.as_ref() };
        for (name, values) in [
            ("observer_offsets", &support.offsets),
            ("observer_indices", &support.indices),
        ] {
            let bytes = npy(
                &mut native,
                name,
                "<i8",
                &shape(&[values.len()]),
                values.len() * 8,
            )?;
            if bytes
                .as_chunks::<8>()
                .0
                .iter()
                .zip(values)
                .any(|(b, v)| i64::from_le_bytes(*b) != *v as i64)
            {
                return Err("native observation support indices differ".into());
            }
        }
        check_array(
            &mut native,
            "observer_coefficients",
            "<f8",
            &[support.coefficients.len()],
            &support.coefficients,
        )?;
        if npy(
            &mut native,
            "observer_magnetic",
            "|b1",
            &shape(&[support.magnetic.len()]),
            support.magnetic.len(),
        )? != support
            .magnetic
            .iter()
            .map(|v| u8::from(*v))
            .collect::<Vec<_>>()
        {
            return Err("native observation component or clock support differs".into());
        }
    }
    check_array(
        &mut native,
        "frequencies_hz",
        "<f8",
        &[n],
        plan.frequencies(),
    )?;
    check_array(&mut native, "port_dft", "<c16", &[n, 3], &port_data)?;
    if let Some(observer) = plan.field_request() {
        let fields = &result["field_observations"];
        metaclaw_studio::antenna_fields::validate_observations(
            fields,
            observer,
            &job["scene"],
            id,
        )?;
        validate_field_steps(plan, fields, observer, &steps)?;
        if fields["metadata"]["requested_mode"] != plan.effective_settings()["harp_mode"]
            || fields["metadata"]["executed_mode"] != actual
        {
            return Err("field output mode attribution differs".into());
        }
        let points = observer["points"].as_array().ok_or("observer points")?;
        let p = points.len();
        let c = observer["components"]
            .as_array()
            .ok_or("observer components")?
            .len();
        let frequencies = flat(&observer["frequencies_hz"])?;
        let f = frequencies.len();
        check_array(
            &mut payload,
            "field_frequencies_hz",
            "<f8",
            &[f],
            &frequencies,
        )?;
        check_array(
            &mut payload,
            "field_points_m",
            "<f8",
            &[p, 3],
            &flat(&json!(
                points
                    .iter()
                    .map(|p| p["position_m"].clone())
                    .collect::<Vec<_>>()
            ))?,
        )?;
        let peak = flat(&fields["values"])?;
        check_array(&mut payload, "field_peak", "<c16", &[p, c, f], &peak)?;
        let subset: Vec<_> = frequencies
            .iter()
            .map(|v| {
                plan.frequencies()
                    .iter()
                    .position(|x| x == v)
                    .ok_or("observed frequency")
            })
            .collect::<std::result::Result<Vec<_>, _>>()?
            .iter()
            .flat_map(|&i| sources[2 * i..2 * i + 2].iter().copied())
            .collect();
        if flat(&fields["source_voltage_dft"])? != subset {
            return Err("observed source is not the exact full-scene subset".into());
        }
        check_array(&mut payload, "field_source_voltage", "<c16", &[f], &subset)?;
        if npy(&mut payload, "field_source_valid", "|b1", &shape(&[f]), f)? != vec![1; f] {
            return Err("invalid field source flags".into());
        }
        let raw = array(
            &mut payload,
            "field_raw_dft",
            "<c16",
            &shape(&[p, c, f]),
            p * c * f * 2,
        )?;
        check_array(&mut native, "field_raw_dft", "<c16", &[p * c, f], &raw)?;
        let reference = sources
            .as_chunks::<2>()
            .0
            .iter()
            .map(|v| v[0].hypot(v[1]))
            .fold(0., f64::max);
        let scale = (8.
            * 50.
            * observer["available_power_w"]
                .as_f64()
                .ok_or("normalization power")?)
        .sqrt();
        for (index, (raw, peak)) in raw
            .as_chunks::<2>()
            .0
            .iter()
            .zip(peak.as_chunks::<2>().0)
            .enumerate()
        {
            let re = subset[2 * (index % f)];
            let im = subset[2 * (index % f) + 1];
            let magnitude = re.hypot(im);
            if magnitude
                < observer["source_floor_abs_v_s"]
                    .as_f64()
                    .ok_or("absolute floor")?
                || magnitude
                    < reference
                        * observer["source_floor_relative"]
                            .as_f64()
                            .ok_or("relative floor")?
                || reference <= 0.
            {
                return Err("source below requested full-roster floor".into());
            }
            let normalized = [
                (raw[0] * (re / magnitude) + raw[1] * (im / magnitude)) / magnitude * scale,
                (raw[1] * (re / magnitude) - raw[0] * (im / magnitude)) / magnitude * scale,
            ];
            let difference = (normalized[0] - peak[0]).hypot(normalized[1] - peak[1]);
            let relative_scale = normalized[0]
                .hypot(normalized[1])
                .max(peak[0].hypot(peak[1]))
                .max(1e-280);
            if normalized.iter().any(|x| !x.is_finite()) || difference > 1e-10 * relative_scale {
                return Err("field normalization differs from retained native spectrum".into());
            }
        }
    } else {
        if !result["field_observations"].is_null() {
            return Err("unrequested field outputs".into());
        }
        check_array(&mut native, "field_raw_dft", "<c16", &[0, 0], &[])?;
    }
    spectral::verify(root, job, result, plan)?;
    Ok(())
}
pub fn fields(output: &Path, job: &Value) -> Result<Value> {
    if job["status"] != "succeeded" {
        return Err("field view requires a completed owned job".into());
    }
    no_links(output)?;
    let root = fs::canonicalize(output)?;
    let event = read(&root, "DELIVERY.json")?;
    let result = verify_policy(output, job, &event, event.get("mode_plan").is_some())?;
    if result["field_observations"].is_null() {
        return Err("this job requested no field observations".into());
    }
    let view = json!({"schema":"metaclaw.rust-scene-field-view/1","job_id":job["id"],"scene_ref":{"id":job["scene"]["id"],"revision":job["scene"]["revision"]},"candidate":job["requested_candidate"],"settings":job["settings"],"observations":result["field_observations"],"fresh_solve_performed":false});
    metaclaw_studio::antenna_fields::validate_view(&view, job)?;
    Ok(view)
}
pub fn reopen(root: &Path, id: &str) -> Result<Option<(Value, PathBuf)>> {
    if !crate::studio_history::valid_id(id) {
        return Err("invalid job identity".into());
    }
    no_links(root)?;
    let root = fs::canonicalize(root)?;
    let mut found = None;
    for (count, entry) in fs::read_dir(&root)?.enumerate() {
        if count >= 4096 {
            return Err("session archive inventory limit".into());
        }
        let entry = entry?;
        if !entry
            .file_name()
            .to_string_lossy()
            .strip_prefix("session-")
            .is_some_and(crate::studio_history::valid_id)
        {
            continue;
        }
        no_links(&entry.path())?;
        if !entry.file_type()?.is_dir() {
            continue;
        }
        let jobs = entry.path().join("jobs");
        let file = jobs.join(format!("{id}.json"));
        if !file.exists() {
            continue;
        }
        no_links(&jobs)?;
        let mut job = read(&fs::canonicalize(&jobs)?, &format!("{id}.json"))?;
        if job["id"] != id || job["status"] != "succeeded" {
            continue;
        }
        metaclaw_studio::model::validate_job(&job, None, Some(id))?;
        let output = jobs.join("outputs").join(id);
        no_links(&output)?;
        let output = fs::canonicalize(output)?;
        if !output.starts_with(&root) {
            return Err("archive escape".into());
        }
        let event = read(&output, "DELIVERY.json")?;
        // The saved result's schema selects its verifier; neither accepts the other's results.
        let result = if event["schema"] == bank::SCHEMA {
            bank::verify(&output, &job, &event)?
        } else if crate::scene_feature_routes::is_feature_result(&event) {
            crate::scene_feature_routes::verify(&output, &job, &event)?
        } else {
            verify_policy(&output, &job, &event, event.get("mode_plan").is_some())?
        };
        if job["candidates"][0]["result"] != result || found.is_some() {
            return Err("ambiguous or changed archived result".into());
        }
        crate::studio_history::attach_timing(&jobs, id, &mut job)?;
        found = Some((job, output));
    }
    Ok(found)
}

#[cfg(test)]
mod tests {
    use super::{
        duration_steps, residual_matches, validate_field_steps, verify_check_block,
        verify_material_models,
    };
    use metaclaw_harp::scene::ScenePlan;
    use serde_json::{Value, json};

    #[test]
    fn durable_prefetch_cannot_admit_a_changed_terminal_result_or_delivery() {
        let root = std::env::temp_dir().join(format!("gpufix-delivery-binding-{}", std::process::id()));
        std::fs::create_dir(&root).unwrap();
        let verified = json!({"native_run_id":"job", "s11":[[0.5,0.0]]});
        let terminal = json!({"native_run_id":"job", "s11":[[0.5,0.0]],"status":"completed"});
        let path = root.join("DELIVERY.json");
        std::fs::write(&path, serde_json::to_vec(&terminal).unwrap()).unwrap();
        super::bind_delivery(&root, &verified, &terminal).unwrap();
        let mut changed = terminal.clone();
        changed["s11"][0][0] = json!(0.6);
        assert!(super::bind_delivery(&root, &verified, &changed).is_err());
        std::fs::write(&path, serde_json::to_vec(&changed).unwrap()).unwrap();
        assert!(super::bind_delivery(&root, &verified, &terminal).is_err());
        std::fs::remove_file(path).unwrap();
        std::fs::remove_dir(root).unwrap();
    }

    fn check_result() -> Value {
        let mut result = json!({"frequencies_hz":[1e9,2e9],"s11":[[0.5,0.0],[0.0,0.25]],
            "impedance_ohm":[[150.0,0.0],[30.0,20.0]],"source_law_relative_residual":[1e-16,2e-16],
            "resolved_settings":{"duration_ns":20},
            "native_forwards":[{"execution":"completed","fresh_solve_counter_before":0,
                "fresh_solve_counter":1,"dynamic_state_reset":true,"gpu_fence_verified":true}]});
        result["checks"] = metaclaw_harp::application_output::check_block(&result, 1);
        result
    }

    #[test]
    fn harp_check_block_is_returned_unchanged_when_it_matches_the_result() {
        let result = check_result();
        verify_check_block(&result, 1).unwrap();
        assert_eq!(result["checks"]["schema"], metaclaw_harp::application_output::CHECKS_SCHEMA);
        assert_eq!(result["checks"]["all_evaluated_passed"], true);
        assert_eq!(result["checks"]["duration_convergence"], "not_monitored_fixed_horizon");
        // The admitted value is what the job attaches; the harness reads
        // candidates[0].result.checks and records it as convergence.checks.
        let job = json!({"candidates":[{"result":result.clone()}]});
        assert_eq!(job["candidates"][0]["result"]["checks"], result["checks"]);
        // Legacy results from older workers stay admissible without a block.
        let mut legacy = result.clone();
        legacy.as_object_mut().unwrap().remove("checks");
        verify_check_block(&legacy, 1).unwrap();
        assert!(legacy.get("checks").is_none());
    }

    #[test]
    fn harp_check_block_refuses_edits_and_detached_results() {
        let mut edited = check_result();
        edited["checks"]["all_evaluated_passed"] = json!(false);
        assert!(verify_check_block(&edited, 1).unwrap_err().to_string().contains("check block"));
        let mut detached = check_result();
        detached["s11"][1] = json!([0.0, 0.75]);
        assert!(verify_check_block(&detached, 1).is_err());
        // A block written for another forward roster is not this result's block.
        assert!(verify_check_block(&check_result(), 2).is_err());
    }

    #[test]
    fn delivery_heap_extension_preserves_existing_timing_checks() {
        let saved = json!({"setup_s":0.25});
        let mut delivery = json!({"setup_s":0.25,"host_live_heap_bytes":12,"host_peak_heap_bytes":24});
        assert!(super::event_field_matches("request_phase_timing", &saved, Some(&delivery)));
        delivery["setup_s"] = json!(0.5);
        assert!(!super::event_field_matches("request_phase_timing", &saved, Some(&delivery)));
        delivery["setup_s"] = json!(0.25);
        delivery["host_peak_heap_bytes"] = json!(11);
        assert!(!super::event_field_matches("request_phase_timing", &saved, Some(&delivery)));
    }

    fn retained_jobs(root: &std::path::Path) -> Vec<(std::path::PathBuf, Value, Value)> {
        let mut paths: Vec<_> = std::fs::read_dir(root).unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| path.extension().is_some_and(|ext| ext == "json"))
            .filter(|path| path.file_stem().and_then(|stem| stem.to_str())
                .is_some_and(crate::studio_history::valid_id))
            .collect();
        paths.sort();
        assert!(!paths.is_empty(), "no retained jobs in {}", root.display());
        paths.into_iter().map(|path| {
            let job: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
            let output = root.join("outputs").join(job["id"].as_str().unwrap());
            super::no_links(&output).unwrap();
            let output = std::fs::canonicalize(output).unwrap();
            let event = super::read(&output, "DELIVERY.json").unwrap();
            (output, job, event)
        }).collect()
    }

    #[test]
    #[ignore = "requires retained GPUFIX jobs via GPUFIX_JOBS"]
    fn time_retained_verification() {
        let root = std::env::var_os("GPUFIX_JOBS").expect("GPUFIX_JOBS");
        for (output, job, event) in retained_jobs(std::path::Path::new(&root)) {
            let mut timing = super::VerifyTiming::default();
            let start = std::time::Instant::now();
            super::verify_timed(&output, &job, Some(&event), false, &mut timing, None, None).unwrap();
            let verification = start.elapsed().as_secs_f64();
            let start = std::time::Instant::now();
            metaclaw_studio::model::validate_job(&job, None, job["id"].as_str()).unwrap();
            let validate_job = start.elapsed().as_secs_f64();
            println!(
                "retained scene={} job={} plan_s={:.6} prepare_forward_s={:.6} arrays_s={:.6} validate_job_s={:.6} verify_policy_s={:.6} plan_prepare_pct={:.3}",
                job["scene"]["id"], job["id"], timing.scene_plan_s, timing.prepare_forward_s,
                timing.arrays_s, validate_job, verification,
                100. * (timing.scene_plan_s + timing.prepare_forward_s) / (verification + validate_job),
            );
        }
    }

    #[test]
    #[ignore = "requires retained GPUFIX_JOBS and GPUFIX_BASE_JOBS"]
    fn retained_verification_memo_checks_every_array() {
        let candidate = std::env::var_os("GPUFIX_JOBS").expect("GPUFIX_JOBS");
        let baseline = std::env::var_os("GPUFIX_BASE_JOBS").expect("GPUFIX_BASE_JOBS");
        let mut toy = None;
        let mut last = None;
        for jobs in [candidate, baseline] {
            for (output, job, event) in retained_jobs(std::path::Path::new(&jobs)) {
                let fresh = super::verify(&output, &job, &event).unwrap();
                let mut memo = None;
                assert_eq!(fresh, super::verify_cached(&output, &job, &event, &mut memo).unwrap());
                let mut timing = super::VerifyTiming::default();
                assert_eq!(fresh, super::verify_cached_timed(
                    &output, &job, &event, &mut memo, None, &mut timing,
                ).unwrap());
                assert_eq!(timing.scene_plan_s, 0.);
                assert_eq!(timing.prepare_forward_s, 0.);
                if job["scene"]["id"] == "physical-test" {
                    toy = Some((output, job, event, memo));
                } else {
                    last = Some((output, job, event));
                }
            }
        }
        let (output, job, event, mut memo) = toy.unwrap();
        let scratch = std::env::current_dir().unwrap().join("tmp").join(format!(
            "gpufix-altered-array-{}", std::process::id()
        ));
        std::fs::create_dir(&scratch).unwrap();
        for entry in std::fs::read_dir(&output).unwrap() {
            let entry = entry.unwrap();
            if entry.file_name() != "native.npz" {
                std::fs::copy(entry.path(), scratch.join(entry.file_name())).unwrap();
            }
        }
        let mut native = zip::ZipArchive::new(std::fs::File::open(output.join("native.npz")).unwrap()).unwrap();
        let mut altered = zip::ZipWriter::new(std::fs::File::create_new(scratch.join("native.npz")).unwrap());
        let mut corrupted = false;
        for index in 0..native.len() {
            use std::io::{Read, Write};
            let mut entry = native.by_index(index).unwrap();
            let mut bytes = Vec::new();
            entry.read_to_end(&mut bytes).unwrap();
            let name = entry.name().unwrap();
            if name == "observer_coefficients.npy" {
                let offset = 10 + u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
                let old = f64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap());
                bytes[offset..offset + 8].copy_from_slice(&(old + 1.).to_le_bytes());
                corrupted = true;
            }
            altered.start_file(name, zip::write::SimpleFileOptions::default()).unwrap();
            altered.write_all(&bytes).unwrap();
        }
        drop(altered.finish().unwrap());
        assert!(corrupted);
        let fresh_error = super::verify(&scratch, &job, &event).unwrap_err().to_string();
        let warm_error = super::verify_cached(&scratch, &job, &event, &mut memo).unwrap_err().to_string();
        assert_eq!(fresh_error, warm_error);
        assert!(fresh_error.contains("observer_coefficients"), "{fresh_error}");
        std::fs::remove_dir_all(&scratch).unwrap();

        let (other_output, other_job, other_event) = last.unwrap();
        assert!(!super::exact_json(&job["settings"], &other_job["settings"]));
        let mut timing = super::VerifyTiming::default();
        super::verify_cached_timed(&other_output, &other_job, &other_event, &mut memo, None, &mut timing).unwrap();
        assert!(timing.scene_plan_s > 0. && timing.prepare_forward_s > 0.);
    }

    fn duration_fixture(preset: bool) -> Value {
        serde_json::from_str(if preset {
            include_str!("../../metaclaw-cuda/tests/fixtures/automatic_duration/metamaterial-cuda-default.json")
        } else {
            include_str!("../../metaclaw-cuda/tests/fixtures/automatic_duration/small-cpu-early.json")
        }).unwrap()
    }
    fn duration_plan(fixture: &Value) -> ScenePlan {
        let model = &fixture["model"];
        let mut scene = model["scene"].clone();
        for material in scene["materials"].as_array_mut().unwrap() {
            if material["loss"]["kind"] == "loss_tangent" {
                material["loss"]["model"] = json!("per_frequency");
            }
        }
        ScenePlan::from_request(&scene, model.get("candidate"), &model["settings"])
            .unwrap()
    }
    #[test]
    fn material_model_receipts_cannot_silently_reinterpret_legacy_loss() {
        let models = json!([{"id":"substrate","used_model":"djordjevic_sarkar","reason":"default"}]);
        let legacy = json!({"native_forwards":[{}]});
        assert!(verify_material_models(None, &legacy).is_ok());
        assert!(verify_material_models(Some(&models), &legacy).unwrap_err().to_string().contains("legacy per_frequency"));
        let mut valid = json!({"material_models":models,"native_forwards":[{"material_models":models}]});
        assert!(verify_material_models(Some(&models), &valid).is_ok());
        valid["native_forwards"][0]["material_models"][0]["used_model"] = json!("per_frequency");
        assert!(verify_material_models(Some(&models), &valid).is_err());
        valid["native_forwards"][0]["material_models"] = models.clone();
        valid["material_models"][0]["reason"] = json!("tampered");
        assert!(verify_material_models(Some(&models), &valid).is_err());
    }

    #[test]
    fn automatic_reports_bind_terminal_steps_and_the_aggregate() {
        let fixture = duration_fixture(false);
        let plan = duration_plan(&fixture);
        let report = fixture["expected"]["automatic_duration"].clone();
        let forward =
            json!({"completed_steps":fixture["expected"]["steps"],"automatic_duration":report});
        assert_eq!(
            duration_steps(&plan, std::slice::from_ref(&forward), Some(&report)).unwrap(),
            vec![660]
        );
        let mut bad = forward.clone();
        bad.as_object_mut().unwrap().remove("automatic_duration");
        assert!(duration_steps(&plan, &[bad], Some(&report)).is_err());
        let mut bad = forward.clone();
        bad["completed_steps"] = json!(659);
        assert!(duration_steps(&plan, &[bad], Some(&report)).is_err());
        let mut bad = forward.clone();
        bad["automatic_duration"]["failed"] = json!(true);
        assert!(duration_steps(&plan, &[bad], Some(&report)).is_err());
        let mut bad = report.clone();
        bad["actual_steps"] = json!(659);
        assert!(duration_steps(&plan, &[forward], Some(&bad)).is_err());
    }
    #[test]
    fn sampled_loss_field_coverage_replays_each_acknowledged_forward() {
        let fixture = duration_fixture(true);
        let plan = duration_plan(&fixture);
        let expected = fixture["expected"]["forwards"].as_array().unwrap();
        let forwards: Vec<_> = expected.iter().map(|f| json!({"completed_steps":f["steps"],"automatic_duration":f["automatic_duration"]})).collect();
        let aggregate = json!({"per_forward":expected.iter().map(|f|f["automatic_duration"].clone()).collect::<Vec<_>>(),"scope":"independent fresh automatic-duration trajectory per material-frequency forward"});
        let steps = duration_steps(&plan, &forwards, Some(&aggregate)).unwrap();
        assert_eq!(steps, vec![12981, 6160, 3168, 2816, 2640]);
        let observer = json!({"frequencies_hz":[2450000000.,6500000000.]});
        let mut fields = json!({"sample_count":[6160,2816],"metadata":{"coverage":{
            "complete":true,"expected_samples_per_observation":[6160,2816],"observed_min":2816,"observed_max":6160,
            "samples_per_frequency":[6160,2816],"frequencies_hz":observer["frequencies_hz"],
            "scope":"actual completed trajectory per observed frequency; unexecuted allocation excluded"}}});
        validate_field_steps(&plan, &fields, &observer, &steps).unwrap();
        fields["sample_count"] = json!(plan.steps_per_forward());
        assert!(validate_field_steps(&plan, &fields, &observer, &steps).is_err());
        fields["sample_count"] = json!([2816, 6160]);
        assert!(validate_field_steps(&plan, &fields, &observer, &steps).is_err());
        let mut reordered = aggregate;
        reordered["per_forward"].as_array_mut().unwrap().swap(0, 1);
        assert!(duration_steps(&plan, &forwards, Some(&reordered)).is_err());
    }
    #[test]
    fn fixed_horizon_reopening_refuses_short_or_foreign_duration_evidence() {
        let mut fixture = duration_fixture(false);
        fixture["model"]["settings"]
            .as_object_mut()
            .unwrap()
            .remove("automatic_duration");
        let plan = duration_plan(&fixture);
        let forward = json!({"completed_steps":plan.steps_per_forward()});
        assert_eq!(
            duration_steps(&plan, std::slice::from_ref(&forward), None).unwrap(),
            vec![plan.steps_per_forward()]
        );
        assert!(duration_steps(&plan, &[json!({"completed_steps":660})], None).is_err());
        assert!(duration_steps(&plan, &[forward], Some(&json!({}))).is_err());
    }
    #[test]
    fn host_hypot_rounding_is_separate_from_result_accuracy() {
        let x = 2.7831367426624073e-9_f64;
        assert!(residual_matches(x.next_up(), x));
        assert!(residual_matches(x, x));
        assert!(!residual_matches(x + 1e-20, x));
        assert!(!residual_matches(x * 1.00000001, x));
        assert!(!residual_matches(-x, x));
        assert!(!residual_matches(f64::NAN, x));
        assert!(residual_matches(0., 0.));
        assert!(!residual_matches(1e-300, 0.));
    }
}
