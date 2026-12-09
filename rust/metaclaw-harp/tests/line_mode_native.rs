//! Explicitly invoked, single-excitation native observer-cost measurement.
//! It never runs in ordinary tests and does not establish convergence.
#[cfg(feature = "canonical-cuda")]
#[path = "../src/two_port/cuda_owner.rs"]
mod cuda_owner;

#[cfg(feature = "canonical-cuda")]
#[test]
#[ignore = "GPU run requires lane P's shared directory lock and explicit benchmark paths"]
fn line_mode_observer_cost_single_excitation() {
    use metaclaw_harp::{layout_em, two_port};
    use serde_json::{Value, json};
    use std::{path::PathBuf, time::{Instant, SystemTime, UNIX_EPOCH}};

    let lock = PathBuf::from("D:/MetaClaw/tmp/hx/GPU.lock");
    assert!(lock.is_dir(), "lane P must acquire the shared GPU directory lock");
    let owner = std::fs::read_to_string(lock.join("owner.txt")).expect("lock owner receipt");
    assert_eq!(owner.lines().next().unwrap_or("").trim(), "P", "lane P must own the GPU lock");
    let input_path = PathBuf::from(std::env::var_os("HARP_LINE_BENCH_INPUT").expect("HARP_LINE_BENCH_INPUT"));
    let output = PathBuf::from(std::env::var_os("HARP_LINE_BENCH_OUTPUT").expect("HARP_LINE_BENCH_OUTPUT"));
    let enabled = match std::env::var("HARP_LINE_BENCH_OBSERVERS").as_deref() {
        Ok("on") => true,
        Ok("off") => false,
        _ => panic!("HARP_LINE_BENCH_OBSERVERS must be on or off"),
    };
    let source: Value = serde_json::from_slice(&std::fs::read(&input_path).expect("benchmark input")).expect("valid input JSON");
    let input = if source.get("input").is_some() { &source["input"] } else { &source };
    assert_eq!(input["schema"], "metahz.layout-em-input/2");
    let frequencies: Vec<_> = input["frequencies_hz"].as_array().expect("frequencies")
        .iter().map(|f| f.as_f64().expect("finite frequency")).collect();
    let mut native = layout_em::compile(input, 1., &frequencies).expect("compile identical benchmark mesh").native;
    assert_eq!(native["settings"]["device"], "cuda:0", "no CPU fallback is admitted");
    assert!(native["line_mode_probes"].as_array().is_some_and(|v| !v.is_empty()), "input must contain line observers");
    if !enabled {
        native.as_object_mut().expect("native object").remove("line_mode_probes");
    }
    native["settings"]["excitation_ports"] = json!(["P1"]);
    std::fs::create_dir(&output).expect("benchmark output directory must be new");
    let write = |name: &str, value: &Value| {
        std::fs::write(output.join(name), serde_json::to_vec_pretty(value).unwrap()).unwrap();
    };
    write("input.json", input);
    write("compiled-native.json", &native);
    cuda_owner::register().expect("register CUDA executor");
    let started_unix_s = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs_f64();
    let started = Instant::now();
    let result = two_port::run(&native, two_port::Control::default());
    let wall_s = started.elapsed().as_secs_f64();
    let run = match result {
        Ok(run) => run,
        Err(error) => {
            write("benchmark.json", &json!({"status":"failed", "error":error.to_string(),
                "observers_enabled":enabled,"started_unix_s":started_unix_s,"wall_s":wall_s,
                "timing_note":"machine shared with other builds","lock_owner":owner}));
            panic!("native observer benchmark failed: {error}");
        }
    };
    assert_eq!(run.excitations.len(), 1, "exactly one GPU worker excitation per lock acquisition");
    write("native-result.json", &run.to_json());
    if let Some(s) = &run.excitations[0].line_mode_spectra {
        let encode = |rows: &[Vec<metaclaw_harp::observe::Complex64>]| {
            rows.iter().map(|r| r.iter().map(|z| json!({"re":z.re,"im":z.im})).collect::<Vec<_>>()).collect::<Vec<_>>()
        };
        write("line-mode-spectra.json", &json!({"frequencies_hz":s.frequencies_hz,
            "full":encode(&s.full),"short":encode(&s.short),"samples":s.samples,"short_samples":s.short_samples}));
    }
    let solve_s = run.runtime_s.iter().filter(|(name, _)| name.ends_with("_solve")).map(|(_, seconds)| *seconds).sum::<f64>();
    write("benchmark.json", &json!({"status":"completed","observers_enabled":enabled,
        "started_unix_s":started_unix_s,"wall_s":wall_s,"solve_s":solve_s,
        "steps":run.steps,"cells_xyz":run.cells,"dt_s":run.dt,
        "wall_s_per_step":wall_s/run.steps as f64,"solve_s_per_step":solve_s/run.steps as f64,
        "timing_note":"machine shared with other builds","lock_owner":owner}));
}
