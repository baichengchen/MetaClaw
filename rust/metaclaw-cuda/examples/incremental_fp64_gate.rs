//! Explicit GPU comparison for opt-in scene/factor transactions.
//! Run only after freezing the external gate and acquiring the shared GPU lock.
//! This small coupled antenna fixture establishes numerical equivalence, not
//! physical convergence, resonance qualification or installed adoption.
use metaclaw_cuda::float64::{CudaNative, Mode};
use metaclaw_harp::{
    float64::executor::State,
    local_coupling::{incremental::FactorCache64, partition::Partition},
    observe::Complex64,
    output,
    scene::{ScenePlan, float64::PreparedScene64, incremental::PreparedSession64},
};
use serde_json::{Value, json};
use std::{fs, path::Path, time::Instant};

const STATE_LIMIT: f64 = 1e-13;
const S_LIMIT: f64 = 1e-9;

fn plan(request: &Value) -> Result<ScenePlan, String> {
    ScenePlan::from_request(
        &request["scene"],
        Some(&request["candidate"]),
        &request["settings"],
    )
}

fn bits(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits())
}

fn prepared_equal(a: &PreparedScene64, b: &PreparedScene64) -> bool {
    a.mesh.layout == b.mesh.layout
        && a.mesh
            .axes
            .iter()
            .zip(&b.mesh.axes)
            .all(|(a, b)| bits(a, b))
        && [
            (&a.mesh.widths, &b.mesh.widths),
            (&a.mesh.sh, &b.mesh.sh),
            (&a.mesh.ie, &b.mesh.ie),
            (&a.mesh.mass, &b.mesh.mass),
            (&a.mesh.loss, &b.mesh.loss),
            (&a.mesh.copper_loss, &b.mesh.copper_loss),
            (&a.mesh.dielectric_loss, &b.mesh.dielectric_loss),
            (&a.ca, &b.ca),
            (&a.cb, &b.cb),
            (&a.profiles, &b.profiles),
            (&a.g, &b.g),
            (&a.pulse, &b.pulse),
            (&a.frequencies, &b.frequencies),
            (&a.observer_frequencies, &b.observer_frequencies),
        ]
        .iter()
        .all(|(a, b)| bits(a, b))
        && a.mesh.pec == b.mesh.pec
        && a.mesh.h_excluded == b.mesh.h_excluded
        && a.indices == b.indices
        && a.dt.to_bits() == b.dt.to_bits()
        && a.mesh.minimum_epsilon.to_bits() == b.mesh.minimum_epsilon.to_bits()
        && a.mesh.minimum_mu.to_bits() == b.mesh.minimum_mu.to_bits()
        && match (&a.observer, &b.observer) {
            (None, None) => true,
            (Some(a), Some(b)) => {
                a.indices == b.indices
                    && a.offsets == b.offsets
                    && a.magnetic == b.magnetic
                    && bits(&a.coefficients, &b.coefficients)
            }
            _ => false,
        }
}

fn flatten(values: &[Complex64]) -> Vec<f64> {
    values.iter().flat_map(|v| [v.re, v.im]).collect()
}

fn error(a: &[f64], b: &[f64]) -> f64 {
    if a.len() != b.len() || a.iter().chain(b).any(|v| !v.is_finite()) {
        return f64::INFINITY;
    }
    let scale = b.iter().map(|x| x.abs()).fold(0., f64::max).max(1e-300);
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs() / scale)
        .fold(0., f64::max)
}

fn max_complex_delta(a: &[Complex64], b: &[Complex64]) -> f64 {
    if a.len() != b.len() {
        return f64::INFINITY;
    }
    a.iter()
        .zip(b)
        .map(|(a, b)| (a.re - b.re).hypot(a.im - b.im))
        .fold(0., f64::max)
}

fn state_comparison(a: &State, b: &State) -> Value {
    let mut maximum: f64 = 0.;
    let mut exact = true;
    let mut arrays = serde_json::Map::new();
    for (name, a, b) in [
        ("E", a.e.clone(), b.e.clone()),
        ("H", a.h.clone(), b.h.clone()),
        ("electric_CPML", a.he.clone(), b.he.clone()),
        ("magnetic_CPML", a.hh.clone(), b.hh.clone()),
        ("port", a.port.to_vec(), b.port.to_vec()),
        ("port_DFT", flatten(&a.port_dft), flatten(&b.port_dft)),
        (
            "remote_observer_DFT",
            flatten(&a.observer_dft),
            flatten(&b.observer_dft),
        ),
    ] {
        let value = error(&a, &b);
        maximum = maximum.max(value);
        exact &= bits(&a, &b);
        arrays.insert(name.into(), json!(value));
    }
    json!({"relative_errors": arrays, "maximum_relative_error": maximum,
        "bitwise": exact, "completed_steps_equal": a.completed_steps == b.completed_steps,
        "observer_samples_equal": a.observer_samples == b.observer_samples,
        "passed": maximum <= STATE_LIMIT && a.completed_steps == b.completed_steps
            && a.observer_samples == b.observer_samples})
}

struct GpuRun {
    state: State,
    s: Vec<Complex64>,
    record: Value,
}

fn gpu(mode: Mode<'_>, ptx: &str, device: i32) -> Result<GpuRun, String> {
    let config = mode.config();
    let steps = config.pulse.len();
    let started = Instant::now();
    let mut owner = CudaNative::new(mode, ptx, device, 512 << 20).map_err(|e| format!("{e:?}"))?;
    let setup_s = started.elapsed().as_secs_f64();
    let result = (|| -> Result<GpuRun, String> {
        let initial_started = Instant::now();
        let initial = owner.diagnostic_state().map_err(|e| format!("{e:?}"))?;
        let initial_zero = initial.completed_steps == 0
            && initial
                .e
                .iter()
                .chain(&initial.h)
                .chain(&initial.he)
                .chain(&initial.hh)
                .chain(&initial.port)
                .all(|&x| x == 0.)
            && initial
                .port_dft
                .iter()
                .chain(&initial.observer_dft)
                .all(|z| z.re == 0. && z.im == 0.);
        if !initial_zero {
            return Err("Initial E, H, CPML, port or DFT state was nonzero.".into());
        }
        let initial_diagnostic_s = initial_started.elapsed().as_secs_f64();
        let completed = owner
            .advance(steps, || false)
            .map_err(|e| format!("{e:?}"))?;
        if completed != steps {
            return Err("GPU did not complete the requested trajectory.".into());
        }
        let read_started = Instant::now();
        let outputs = owner.outputs().map_err(|e| format!("{e:?}"))?;
        let state = owner.diagnostic_state().map_err(|e| format!("{e:?}"))?;
        let mut s = Vec::new();
        for q in outputs.port_dft.chunks_exact(3) {
            s.push(
                output::rf(q[0], q[1], q[2], 50.)
                    .map_err(|e| format!("RF output: {e:?}"))?
                    .s11,
            );
        }
        Ok(GpuRun {
            state,
            s,
            record: json!({"setup_including_context_module_upload_graph_s":setup_s,
                "initial_zero_state_diagnostic_s":initial_diagnostic_s,
                "propagation_wall_s":outputs.propagation_wall_s,
                "propagation_gpu_s":outputs.propagation_gpu_s,
                "diagnostic_readback_and_RF_s":read_started.elapsed().as_secs_f64(),
                "allocated_device_bytes":owner.allocated_bytes(),"initial_zero":initial_zero,
                "steps":completed,"auxiliary_copper_states":outputs.copper_state.len(),
                "explicit_close":true}),
        })
    })();
    let close_started = Instant::now();
    let close = owner
        .close()
        .map_err(|e| format!("FP64 explicit close failed: {e:?}"));
    close?;
    let explicit_close_s = close_started.elapsed().as_secs_f64();
    let mut run = result?;
    run.record["explicit_close_s"] = json!(explicit_close_s);
    run.record["gpu_owner_total_including_diagnostics_s"] = json!(started.elapsed().as_secs_f64());
    Ok(run)
}

fn run(request: &Value, ptx: &str, device: i32, out: &Path) -> Result<Value, String> {
    let mut all = Vec::new();
    let mut session_initialization = Vec::new();
    let mut passed = true;
    for local in [false, true] {
        let mode_name = if local { "hybrid" } else { "direct" };
        let initialization_started = Instant::now();
        let initial = plan(request)?;
        let initial_parse_lower_s = initialization_started.elapsed().as_secs_f64();
        let initial_prepare_started = Instant::now();
        let mut scene_cache = PreparedSession64::new(initial)?;
        session_initialization.push(json!({"mode":mode_name,
            "scene_parse_lower_s":initial_parse_lower_s,
            "full_preparation_and_minima_s":initial_prepare_started.elapsed().as_secs_f64(),
            "total_s":initialization_started.elapsed().as_secs_f64()}));
        let mut factor_cache = FactorCache64::default();
        let mut current = request.clone();
        let mut previous_remote: Option<Vec<Complex64>> = None;
        for kind in [
            "baseline",
            "no_op",
            "source_only",
            "local_material",
            "local_geometry_PEC",
            "local_geometry_dielectric",
        ] {
            let audit_pair_started = Instant::now();
            match kind {
                "source_only" => current["settings"]["source_amplitude"] = json!(1.125),
                "local_material" => current["scene"]["materials"][0]["epsilon_r"] = json!(3.36),
                "local_geometry_PEC" => current["candidate"]["conductor_ids"] = json!(["safe"]),
                "local_geometry_dielectric" => {
                    current["scene"]["dielectrics"][0]["bounds_m"][1] = json!(0.006)
                }
                _ => {}
            }
            current["candidate"]["id"] = json!(kind);
            let fresh_parse_started = Instant::now();
            let fresh_plan = plan(&current)?;
            let fresh_parse_lower_s = fresh_parse_started.elapsed().as_secs_f64();
            let prepare_started = Instant::now();
            let fresh = fresh_plan.prepare_forward_f64(0)?;
            let fresh_prepare_s = prepare_started.elapsed().as_secs_f64();
            let selective_parse_started = Instant::now();
            let selective_plan = plan(&current)?;
            let selective_parse_lower_s = selective_parse_started.elapsed().as_secs_f64();
            let staged = scene_cache.stage(scene_cache.revision(), selective_plan, false)?;
            let operator_compare_started = Instant::now();
            let exact_operator = prepared_equal(staged.prepared(), &fresh);
            let operator_compare_s = operator_compare_started.elapsed().as_secs_f64();
            let mut factor_record = Value::Null;
            let mut fresh_factor_record = Value::Null;
            let mut source_partition_record = Value::Null;
            let (incremental_run, fresh_run) = if local {
                let local_source_partition_started = Instant::now();
                let p = staged.prepared();
                let pulse = p.local_source().map_err(|e| format!("{e:?}"))?;
                let mut config = p.rank_one_config()?;
                config.pulse = &pulse;
                let partition = Partition::prepare(
                    p.mesh.layout,
                    &p.mesh.pec,
                    &p.indices,
                    &p.g,
                    Some(&[[7, 7, 7]]),
                )
                .map_err(|e| format!("{e:?}"))?;
                let incremental_source_partition_s =
                    local_source_partition_started.elapsed().as_secs_f64();
                let factors = factor_cache
                    .stage(config, partition.electric_indices(), &p.mesh.loss, false)
                    .map_err(|e| format!("{e:?}"))?;
                let fresh_source_partition_started = Instant::now();
                let fresh_pulse = fresh.local_source().map_err(|e| format!("{e:?}"))?;
                let mut fresh_config = fresh.rank_one_config()?;
                fresh_config.pulse = &fresh_pulse;
                let fresh_partition = Partition::prepare(
                    fresh.mesh.layout,
                    &fresh.mesh.pec,
                    &fresh.indices,
                    &fresh.g,
                    Some(&[[7, 7, 7]]),
                )
                .map_err(|e| format!("{e:?}"))?;
                let fresh_source_partition_s =
                    fresh_source_partition_started.elapsed().as_secs_f64();
                let forced = FactorCache64::default();
                let fresh_factors = forced
                    .stage(
                        fresh_config,
                        fresh_partition.electric_indices(),
                        &fresh.mesh.loss,
                        true,
                    )
                    .map_err(|e| format!("{e:?}"))?;
                fresh_factor_record = fresh_factors.record().to_json();
                source_partition_record = json!({
                    "incremental_source_partition_s":incremental_source_partition_s,
                    "fresh_source_partition_s":fresh_source_partition_s});
                let inc = gpu(Mode::Hybrid(factors.plan()), ptx, device)?;
                let reference = gpu(Mode::Hybrid(fresh_factors.plan()), ptx, device)?;
                factor_record = factors.record().to_json();
                // The production owner commits only after accepted execution.
                if exact_operator
                    && state_comparison(&inc.state, &reference.state)["passed"] == true
                    && max_complex_delta(&inc.s, &reference.s) <= S_LIMIT
                {
                    factor_cache.commit(&factors).map_err(str::to_owned)?;
                }
                (inc, reference)
            } else {
                let config = staged.prepared().rank_one_config()?;
                let fresh_config = fresh.rank_one_config()?;
                (
                    gpu(Mode::Direct(&config), ptx, device)?,
                    gpu(Mode::Direct(&fresh_config), ptx, device)?,
                )
            };
            let comparison = state_comparison(&incremental_run.state, &fresh_run.state);
            let s_error = max_complex_delta(&incremental_run.s, &fresh_run.s);
            let operator_probe = if local {
                Value::Null
            } else {
                let started = Instant::now();
                let config = staged.prepared().rank_one_config()?;
                let reference_config = fresh.rank_one_config()?;
                let vector = |length: usize, scale: f64, stride: usize| {
                    (0..length)
                        .map(|i| (((i * stride + 3) % 29) as f64 - 14.) * scale)
                        .collect::<Vec<_>>()
                };
                let ne = config.layout.count(true);
                let nh = config.layout.count(false);
                // Prescribed diagnostic vectors; candidate trajectories above
                // still use fresh zero initial fields and auxiliary histories.
                let e = vector(ne, 1e-7, 5);
                let h = vector(nh, 1e-7, 7);
                let he = vector(2 * ne, 1e-8, 11);
                let hh = vector(2 * nh, 1e-8, 13);
                let probe = CudaNative::direct_operator_probe(
                    config,
                    ptx,
                    device,
                    512 << 20,
                    &e,
                    &h,
                    &he,
                    &hh,
                )
                .map_err(|e| format!("Incremental operator probe: {e:?}"))?;
                let reference = CudaNative::direct_operator_probe(
                    reference_config,
                    ptx,
                    device,
                    512 << 20,
                    &e,
                    &h,
                    &he,
                    &hh,
                )
                .map_err(|e| format!("Fresh operator probe: {e:?}"))?;
                let mut comparison = state_comparison(&probe, &reference);
                comparison["two_probe_runs_wall_s"] = json!(started.elapsed().as_secs_f64());
                comparison["initial_vector_rule"] = json!(
                    "((index*stride+3)%29-14)*scale; E/H scale 1e-7; CPML scale 1e-8; strides 5,7,11,13"
                );
                comparison
            };
            let remote_delta = previous_remote
                .as_ref()
                .map(|old| max_complex_delta(&fresh_run.state.observer_dft, old));
            let local_edit = matches!(
                kind,
                "local_material" | "local_geometry_PEC" | "local_geometry_dielectric"
            );
            let remote_responded =
                !local_edit || remote_delta.is_some_and(|x| x > 0. && x.is_finite());
            let row_passed = exact_operator
                && comparison["passed"] == true
                && (local || operator_probe["passed"] == true)
                && s_error <= S_LIMIT
                && remote_responded;
            passed &= row_passed;
            previous_remote = Some(fresh_run.state.observer_dft.clone());
            let row = json!({"mode":mode_name,"edit":kind,"passed":row_passed,
                "operator_bitwise":exact_operator,"state_comparison":comparison,
                "direct_nonzero_operator_action_probe":operator_probe,
                "maximum_complex_S11_delta":s_error,"remote_complex_field_change_vs_previous":remote_delta,
                "local_edit_changes_remote_observable":remote_responded,
                "fresh_parse_lower_s":fresh_parse_lower_s,"fresh_preparation_s":fresh_prepare_s,
                "selective_parse_lower_s":selective_parse_lower_s,"selective":staged.record.to_json(),
                "operator_bitwise_comparison_s":operator_compare_s,
                "factors":factor_record,"fresh_factors":fresh_factor_record,"source_and_partition":source_partition_record,
                "incremental_gpu":incremental_run.record,"fresh_gpu":fresh_run.record,
                "audit_pair_total_before_write_s":audit_pair_started.elapsed().as_secs_f64(),
                "S11":fresh_run.s.iter().map(|z|[z.re,z.im]).collect::<Vec<_>>()});
            fs::write(
                out.join(format!("{mode_name}-{kind}.json")),
                serde_json::to_vec_pretty(&row).map_err(|e| e.to_string())?,
            )
            .map_err(|e| e.to_string())?;
            all.push(row);
            if row_passed {
                scene_cache.commit(staged)?;
            }
        }
    }
    Ok(
        json!({"status":if passed {"passed"} else {"failed"},"rows":all,
        "session_initialization":session_initialization,
        "state_relative_limit":STATE_LIMIT,"complex_S11_absolute_limit":S_LIMIT,
        "full_grid_evolution_every_candidate":true,"processes_started":0,
        "scope":"FP64 GPU numerical equivalence on an unqualified coupled small antenna; no mesh/horizon/resonance qualification"}),
    )
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    if !(3..=4).contains(&args.len()) {
        return Err("usage: incremental_fp64_gate PTX NEW_OUTPUT [DEVICE]".into());
    }
    let ptx = fs::read_to_string(&args[1])?;
    let out = Path::new(&args[2]);
    fs::create_dir(out)?;
    let device = args.get(3).map_or(Ok(0), |v| v.parse::<i32>())?;
    let mut request: Value = serde_json::from_str(include_str!("support/scene_mode_fixture.json"))?;
    request["scene"]["materials"][0]["loss"] = json!({"kind":"conductivity","sigma_s_m":0.});
    request["settings"]["harp_mode"] = json!("direct");
    request["settings"]["source_amplitude"] = json!(1.);
    request["settings"]["duration_ns"] = json!(2.);
    request["settings"]["field_observer"]["frequencies_hz"] =
        request["scene"]["frequencies_hz"].clone();
    request["settings"]
        .as_object_mut()
        .ok_or("settings")?
        .remove("native_response");
    fs::write(out.join("INPUT.json"), serde_json::to_vec_pretty(&request)?)?;
    match run(&request, &ptx, device, out) {
        Ok(record) => {
            fs::write(out.join("RESULT.json"), serde_json::to_vec_pretty(&record)?)?;
            println!(
                "{}",
                json!({"status":record["status"],"rows":record["rows"].as_array().map_or(0,Vec::len),
                    "evidence":"RESULT.json", "scope":record["scope"]})
            );
            if record["status"] != "passed" {
                return Err("One or more incremental FP64 gates failed; see RESULT.json.".into());
            }
            Ok(())
        }
        Err(error) => {
            fs::write(
                out.join("FAILURE.json"),
                serde_json::to_vec_pretty(&json!({"error":error}))?,
            )?;
            Err(error.into())
        }
    }
}
