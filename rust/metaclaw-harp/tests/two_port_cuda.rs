//! Frozen BRIEF-6 FP64 CPU/CUDA differential gates and opt-in throughput probe.
//! These compare one discrete operator; they do not establish physical convergence.
use metaclaw_harp::{layout_em, two_port};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
#[allow(dead_code)]
#[path = "fixtures/layout_em_h2.rs"]
mod h2;

// Frozen before the first BRIEF-6 GPU propagation. Never widen after a failure.
#[cfg(feature = "canonical-cuda")]
const S_COMPLEX_ABSOLUTE_GATE: f64 = 1e-9;
#[cfg(feature = "canonical-cuda")]
const HISTORY_PEAK_RELATIVE_GATE: f64 = 1e-9;
// WBF1 frozen before any capture GPU propagation: values are FP64 until the
// final physical-unit conversion and f32 cast on the host for both devices.
#[cfg(feature = "canonical-cuda")]
const CAPTURE_FRAME_ABSOLUTE_GATE: f64 = 0.;
// Explicit resource-bound native prefix; selected before rerunning any smoke
// mesh, independently of response values. The layout compiler keeps its 0.1ns
// minimum; only this native parity experiment shortens the compiled horizon.
const NATIVE_SMOKE_DURATION_S: f64 = 2e-11;
const FIXTURES: [(&str, &str); 2] = [
    (
        "small",
        "rust/metaclaw-harp/tests/fixtures/layout_em_requests/pilot-request.json",
    ),
    (
        "native-smoke-2",
        "rust/metaclaw-harp/tests/fixtures/layout_em_requests/native-smoke-2-request.json",
    ),
];

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn input(path: &str) -> Value {
    let request: Value = serde_json::from_slice(
        &std::fs::read(root().join(path)).expect("retained BRIEF-6 fixture is required"),
    )
    .expect("valid retained request JSON");
    let mut input = request["input"].clone();
    assert_eq!(input["schema"], "metahz.layout-em-input/2");
    input["settings"]["duration_ns"] = json!(0.1);
    // Resource-only adaptation after the concurrent 16-thread reference was
    // slow: thread-count parity is bitwise, so the scalar CPU worker preserves
    // all arithmetic, geometry, duration and the frozen numerical gates.
    input["settings"]["cpu_threads"] = json!(1);
    input["settings"]["max_wall_s"] = json!(900.);
    input["settings"]["memory_limit_mb"] = json!(0);
    input
}

fn frequencies(input: &Value) -> Vec<f64> {
    input["frequencies_hz"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| f.as_f64().unwrap())
        .collect()
}

fn compiled(path: &str, factor: f64, boundary: bool) -> Value {
    let mut source = input(path);
    if boundary {
        source["settings"]["air_padding_mm"] =
            json!(source["settings"]["air_padding_mm"].as_f64().unwrap() * 1.5);
        source["settings"]["pml_cells"] =
            json!(source["settings"]["pml_cells"].as_u64().unwrap() + 2);
    }
    let mut native = layout_em::compile(&source, factor, &frequencies(&source))
        .expect("specified parity mesh compiles")
        .native;
    if path == FIXTURES[1].1 {
        for case in native["cases"].as_array_mut().unwrap() {
            let dt = case["resource"]["dt_seconds"].as_f64().unwrap();
            let steps = (NATIVE_SMOKE_DURATION_S / dt).ceil() as usize;
            assert!(steps > 0);
            case["resource"]["required_time_steps_per_forward"] = json!(steps);
        }
    }
    native
}

#[test]
fn cuda_device_syntax_is_strict() {
    assert_eq!(
        two_port::Device::parse("cpu").unwrap(),
        two_port::Device::Cpu
    );
    assert_eq!(
        two_port::Device::parse("cuda").unwrap(),
        two_port::Device::Cuda(0)
    );
    assert_eq!(
        two_port::Device::parse("cuda:2").unwrap(),
        two_port::Device::Cuda(2)
    );
    for value in ["gpu", "cuda:", "cuda:-1", "cuda:1.0", "cuda:2147483648"] {
        assert!(two_port::Device::parse(value).is_err(), "{value}");
    }
}

#[cfg(not(feature = "canonical-cuda"))]
#[test]
fn cuda_request_without_feature_fails_closed() {
    let mut request = compiled(FIXTURES[0].1, 1., false);
    request["settings"]["device"] = json!("cuda:0");
    let error = two_port::run(&request, two_port::Control::default()).unwrap_err();
    assert!(matches!(error, two_port::TwoPortError::Unsupported(_)));
    assert!(error.message().contains("canonical-cuda"));
    eprintln!(
        "SKIP CUDA parity: canonical-cuda feature is not enabled; CUDA request refused without CPU fallback"
    );
}

#[cfg(feature = "canonical-cuda")]
#[path = "../src/two_port/cuda_owner.rs"]
mod cuda_owner;

#[cfg(feature = "canonical-cuda")]
mod native {
    use super::*;
    use std::sync::{Mutex, OnceLock};
    use std::time::Instant;

    static NATIVE_LOCK: Mutex<()> = Mutex::new(());
    static REGISTERED: OnceLock<Result<(), String>> = OnceLock::new();

    fn receipt(name: &str, value: &Value) {
        let directory = std::env::var_os("METACLAW_TWO_PORT_CUDA_EVIDENCE_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| root().join("tmp/board-kit-harp/gpu"));
        std::fs::create_dir_all(&directory).unwrap();
        std::fs::write(
            directory.join(name),
            serde_json::to_vec_pretty(value).unwrap(),
        )
        .unwrap();
    }

    // Only a missing driver/device may skip. Context, allocation, module, launch,
    // parity and cleanup failures on a present device must fail the test.
    fn cuda_ready() -> Option<(String, Value)> {
        let smi = std::process::Command::new("nvidia-smi").output();
        let smi_record = match smi {
            Ok(out) => json!({"success":out.status.success(),
                "stdout":String::from_utf8_lossy(&out.stdout),
                "stderr":String::from_utf8_lossy(&out.stderr)}),
            Err(error) => json!({"success":false,"error":error.to_string()}),
        };
        eprintln!("nvidia-smi before BRIEF-6 native work: {smi_record}");
        let device = match metaclaw_cuda_driver::driver::resource_probe(0) {
            Ok(device) => device,
            Err(error) => {
                let unavailable = format!("{:?}", error.code) == "ResourceUnavailable"
                    || error.message == "cuInit: CUDA driver status 100"
                    || error.message == "cuDeviceGet: CUDA driver status 101";
                if unavailable {
                    eprintln!("SKIP CUDA parity: no CUDA driver/device is available: {error}");
                    receipt(
                        "cuda-unavailable.json",
                        &json!({"status":"skipped",
                        "reason":error.to_string(),"nvidia_smi":smi_record,
                        "s_complex_absolute_gate":S_COMPLEX_ABSOLUTE_GATE,
                        "history_peak_relative_gate":HISTORY_PEAK_RELATIVE_GATE}),
                    );
                    return None;
                }
                panic!("CUDA readiness failed on a present device (not a skip): {error}");
            }
        };
        assert_eq!(
            smi_record["success"], true,
            "nvidia-smi must inspect other workloads before native work"
        );
        REGISTERED
            .get_or_init(|| cuda_owner::register().map_err(|e| e.to_string()))
            .as_ref()
            .expect("register the binary-owned CUDA executor");
        Some((device.device_name, smi_record))
    }

    fn run(request: &Value, device: &str) -> (two_port::TwoPortRun, f64) {
        let mut request = request.clone();
        request["settings"]["device"] = json!(device);
        let started = Instant::now();
        let result = two_port::run(&request, two_port::Control::default())
            .unwrap_or_else(|error| panic!("{device} execution refused: {error}"));
        let wall = started.elapsed().as_secs_f64();
        if device.starts_with("cuda") {
            assert_eq!(result.threads_used, 0);
            assert_eq!(result.native_preparation.len(), result.excitations.len());
            for preparation in &result.native_preparation {
                let cuda = &preparation["cuda"];
                assert_eq!(cuda["field_precision"], "float64");
                assert_eq!(cuda["completion_fence"], true);
                assert_eq!(cuda["context_closed"], true);
                assert_eq!(cuda["wait_receipt"], "completed");
                assert_eq!(cuda["close_receipt"], "closed");
                assert_eq!(cuda["completed_steps"].as_u64(), Some(result.steps as u64));
                assert!(cuda["device_payload_bytes"].as_u64().unwrap() > 0);
            }
        }
        (result, wall)
    }

    fn compare(cpu: &two_port::TwoPortRun, gpu: &two_port::TwoPortRun) -> Value {
        assert_eq!(cpu.frequencies, gpu.frequencies);
        assert_eq!(cpu.cells, gpu.cells);
        assert_eq!(cpu.dt, gpu.dt);
        assert_eq!(cpu.steps, gpu.steps);
        let (a, b) = (
            cpu.scattering.as_ref().unwrap(),
            gpu.scattering.as_ref().unwrap(),
        );
        assert_eq!(a.s.len(), cpu.frequencies.len());
        assert_eq!(a.s.len(), b.s.len());
        let ports = cpu.excitations.len();
        let mut s_max: f64 = 0.;
        let mut by_frequency = Vec::new();
        for (f, (left, right)) in a.s.iter().zip(&b.s).enumerate() {
            let mut maximum: f64 = 0.;
            for p in 0..ports {
                for d in 0..ports {
                    let error =
                        (left[p][d].re - right[p][d].re).hypot(left[p][d].im - right[p][d].im);
                    assert!(error.is_finite());
                    maximum = maximum.max(error);
                }
            }
            s_max = s_max.max(maximum);
            by_frequency.push(json!({"frequency_hz":cpu.frequencies[f],
                "s_complex_max_absolute_difference":maximum}));
        }
        assert_eq!(cpu.excitations.len(), gpu.excitations.len());
        let mut history_max: f64 = 0.;
        let mut histories = Vec::new();
        for (left, right) in cpu.excitations.iter().zip(&gpu.excitations) {
            assert_eq!(left.port, right.port);
            assert_eq!(left.history.len(), cpu.steps);
            assert_eq!(left.history.len(), right.history.len());
            for port in 0..ports {
                for channel in 0..2 {
                    let peak = left
                        .history
                        .iter()
                        .map(|r| r[port][channel].abs())
                        .fold(0., f64::max);
                    let difference = left
                        .history
                        .iter()
                        .zip(&right.history)
                        .map(|(a, b)| (a[port][channel] - b[port][channel]).abs())
                        .fold(0., f64::max);
                    let relative = if peak == 0. {
                        if difference == 0. { 0. } else { f64::INFINITY }
                    } else {
                        difference / peak
                    };
                    history_max = history_max.max(relative);
                    histories.push(json!({"excitation":left.port,"port":port+1,
                        "quantity":if channel==0 {"voltage"} else {"current"},
                        "cpu_peak":peak,"maximum_absolute_difference":difference,
                        "peak_relative_difference":relative}));
                }
            }
        }
        json!({"s_complex_max_absolute_difference":s_max,
            "history_max_peak_relative_difference":history_max,
            "frequencies":by_frequency,"histories":histories,
            "passed":s_max<=S_COMPLEX_ABSOLUTE_GATE && history_max<=HISTORY_PEAK_RELATIVE_GATE})
    }

    #[test]
    fn three_port_cuda_matches_cpu_at_the_frozen_one_e_minus_nine_gate() {
        let _guard = NATIVE_LOCK.lock().unwrap();
        let Some((device, smi)) = cuda_ready() else {
            return;
        };
        let mut input = h2::tee(20.);
        input["ports"][0]["reference_ohms"] = json!(25.);
        input["ports"][2]["reference_ohms"] = json!(75.);
        let native = layout_em::compile(&input, 1., &h2::frequencies(&input))
            .unwrap()
            .native;
        let (cpu, cpu_wall) = run(&native, "cpu");
        let (gpu, gpu_wall) = run(&native, "cuda:0");
        assert_eq!(cpu.excitations.len(), 3);
        let comparison = compare(&cpu, &gpu);
        receipt(
            "h2-three-port-parity.json",
            &json!({
                "schema":"metaclaw.n-port-cuda-parity/1","device_name":device,
                "nvidia_smi_before":smi,"s_complex_absolute_gate":S_COMPLEX_ABSOLUTE_GATE,
                "history_peak_relative_gate":HISTORY_PEAK_RELATIVE_GATE,
                "reference_ohms":[25.,50.,75.],"cpu_wall_s":cpu_wall,"gpu_wall_s":gpu_wall,
                "comparison":comparison,"cuda_preparation":gpu.native_preparation
            }),
        );
        assert_eq!(
            comparison["passed"], true,
            "frozen N-port parity failed: {comparison}"
        );
        let spec = two_port::capture::CaptureSpec::from_json(
            &json!({
                "component":"ez","frames":3,"mesh_level":"base",
                "excitation":{"port":"P3","waveform":"cw","frequency_hz":0.5e9,
                    "ramp_periods":0.01,"duration_ns":0.1}
            }),
            5.,
        )
        .unwrap();
        let mut requests = [native.clone(), native];
        requests[0]["settings"]["device"] = json!("cpu");
        requests[1]["settings"]["device"] = json!("cuda:0");
        let capture: Vec<_> = requests
            .iter()
            .map(|request| {
                let plan = two_port::capture::preflight(request, &spec).unwrap();
                two_port::capture::run_capture(request, &plan, two_port::Control::default())
                    .unwrap()
            })
            .collect();
        assert_eq!(
            capture[0].frames, capture[1].frames,
            "P3 CPU/CUDA capture differs after f32 conversion"
        );
        assert!(capture[0].frames.iter().any(|v| *v != 0.));
    }

    #[test]
    fn fp64_cuda_matches_both_retained_layouts_on_every_mesh_and_frequency() {
        let _guard = NATIVE_LOCK.lock().unwrap();
        let Some((device, smi)) = cuda_ready() else {
            return;
        };
        let mut results = Vec::new();
        for (name, path) in FIXTURES {
            for (level, factor, boundary) in [
                ("base", 1., false),
                ("fine", 0.5, false),
                ("boundary", 0.5, true),
            ] {
                let request = compiled(path, factor, boundary);
                let (cpu, cpu_wall) = run(&request, "cpu");
                let (gpu, gpu_wall) = run(&request, "cuda:0");
                let comparison = compare(&cpu, &gpu);
                eprintln!("CUDA parity {name}/{level}: {comparison}");
                results.push(json!({"fixture":name,"level":level,"cells_xyz":cpu.cells,
                    "steps":cpu.steps,"cpu_wall_s":cpu_wall,"gpu_wall_s":gpu_wall,
                    "duration_s":cpu.steps as f64 * cpu.dt,
                    "comparison":comparison,"cuda_preparation":gpu.native_preparation}));
                let report = json!({"schema":"metaclaw.two-port-cuda-parity/1","device_name":device,
                    "s_complex_absolute_gate":S_COMPLEX_ABSOLUTE_GATE,
                    "history_peak_relative_gate":HISTORY_PEAK_RELATIVE_GATE,
                    "duration_note":"small: 0.1ns; native-smoke-2: explicit 0.02ns native prefix; actual step-rounded durations recorded per case",
                    "nvidia_smi_before":smi,"cases":results});
                receipt("parity.json", &report);
                assert_eq!(
                    comparison["passed"], true,
                    "frozen CUDA parity gate failed for {name}/{level}"
                );
            }
        }
        assert_eq!(results.len(), 6);
    }

    #[test]
    fn capture_planes_are_identical_after_fp32_rounding_on_cpu_and_cuda() {
        let _guard = NATIVE_LOCK.lock().unwrap();
        let Some((device, smi)) = cuda_ready() else {
            return;
        };
        let mut cases = Vec::new();
        for (component, port) in [
            ("ez", "P1"),
            ("ex", "P2"),
            ("ey", "P1"),
            ("hx", "P2"),
            ("hy", "P1"),
        ] {
            let request = compiled(FIXTURES[0].1, 1., false);
            let spec = two_port::capture::CaptureSpec::from_json(
                &json!({
                    "plane":{"axis":"z"}, "component":component, "frames":4,
                    "window_mm":[0.,4.,-0.5,0.5],
                    "excitation":{"port":port,"waveform":"cw","frequency_hz":20e9,
                        "ramp_periods":0.1,"amplitude":1.,"duration_ns":0.02},
                    "mesh_level":"base"
                }),
                0.127,
            )
            .unwrap();
            let mut cpu_request = request.clone();
            cpu_request["settings"]["device"] = json!("cpu");
            let cpu_plan = two_port::capture::preflight(&cpu_request, &spec).unwrap();
            let cpu = two_port::capture::run_capture(
                &cpu_request,
                &cpu_plan,
                two_port::Control::default(),
            )
            .unwrap();
            let mut gpu_request = request;
            gpu_request["settings"]["device"] = json!("cuda:0");
            let gpu_plan = two_port::capture::preflight(&gpu_request, &spec).unwrap();
            let gpu = two_port::capture::run_capture(
                &gpu_request,
                &gpu_plan,
                two_port::Control::default(),
            )
            .unwrap();
            assert_eq!(cpu.frames.len(), gpu.frames.len());
            assert!(!cpu.frames.is_empty());
            assert!(
                cpu.frames.iter().any(|&value| value != 0.),
                "silent capture plane for {component}/{port}"
            );
            for key in [
                "shape",
                "x_mm",
                "y_mm",
                "z_mm",
                "times_seconds",
                "dt_seconds",
            ] {
                assert_eq!(cpu.header[key], gpu.header[key], "capture {key} differs");
            }
            let closed = &gpu.header["cuda_receipt"];
            assert_eq!(closed["completion_fence"], true);
            assert_eq!(closed["context_closed"], true);
            assert_eq!(
                closed["capture_plane_values"].as_u64(),
                Some((cpu.frames.len() / 4) as u64)
            );
            let maximum = cpu
                .frames
                .iter()
                .zip(&gpu.frames)
                .map(|(a, b)| (f64::from(*a) - f64::from(*b)).abs())
                .fold(0., f64::max);
            cases.push(json!({"component":component,"port":port,
                "shape":cpu.header["shape"],"values":cpu.frames.len(),
                "maximum_absolute_frame_difference":maximum,
                "cpu_header":cpu.header,"cuda_header":gpu.header}));
            receipt(
                "capture-parity.json",
                &json!({
                    "schema":"metaclaw.two-port-capture-parity/1", "device_name":device,
                    "nvidia_smi_before":smi,"absolute_frame_gate":CAPTURE_FRAME_ABSOLUTE_GATE,
                    "cases":cases
                }),
            );
            assert!(
                maximum <= CAPTURE_FRAME_ABSOLUTE_GATE,
                "frozen capture frame gate failed for {component}/{port}: {maximum}"
            );
        }
    }

    #[test]
    fn requested_cuda_memory_shortage_and_invalid_device_fail_closed() {
        let _guard = NATIVE_LOCK.lock().unwrap();
        let Some(_) = cuda_ready() else { return };
        let mut request = compiled(FIXTURES[0].1, 1., false);
        request["settings"]["device"] = json!("cuda:0");
        request["settings"]["device_memory_limit_bytes"] = json!(1.);
        let error = two_port::run(&request, two_port::Control::default()).unwrap_err();
        assert!(
            matches!(error, two_port::TwoPortError::Memory(_)),
            "{error}"
        );
        request["settings"]["device_memory_limit_bytes"] = json!(4_294_967_296_f64);
        request["settings"]["device"] = json!("cuda:2147483647");
        assert!(two_port::run(&request, two_port::Control::default()).is_err());
    }

    #[test]
    fn fp64_cuda_matches_lossy_materials_and_pec_solid() {
        let _guard = NATIVE_LOCK.lock().unwrap();
        let Some((device, smi)) = cuda_ready() else {
            return;
        };
        let fixture: Value = serde_json::from_slice(
            &std::fs::read(
                root().join("rust/metaclaw-harp/tests/fixtures/two_port/lossy_line_f64.json"),
            )
            .unwrap(),
        )
        .unwrap();
        let mut original = fixture["compiled"].clone();
        original["settings"]["output_dir"] = json!("unused-in-memory");
        original["settings"]["cpu_threads"] = json!(1);
        let mut compound = original.clone();
        for case in compound["cases"].as_array_mut().unwrap() {
            let scene = &mut case["scene"];
            // Exact existing mesh planes: the second lossy box is above the
            // substrate, while the solid sits beside it and away from ports.
            let axes = &scene["mesh"]["axes_m"];
            let x = axes["x"].as_array().unwrap();
            let y = axes["y"].as_array().unwrap();
            let z = axes["z"].as_array().unwrap();
            let dielectric = json!({"id":"second_dielectric", "material_id":"second_loss",
                "bounds_m":[x[10],x[14],y[8],y[16],z[11],z[12]]});
            let solid = json!({"id":"side_pec_solid", "kind":"solid", "role":"fixed",
                "bounds_m":[x[12],x[13],y[17],y[18],z[11],z[12]]});
            scene["materials"].as_array_mut().unwrap().push(json!({
                "id":"second_loss", "epsilon_r":2.2, "mu_r":1.,
                "loss":{"kind":"conductivity","sigma_s_m":0.05}
            }));
            scene["dielectrics"]
                .as_array_mut()
                .unwrap()
                .push(dielectric);
            scene["conductors"].as_array_mut().unwrap().push(solid);
        }
        let mut results = Vec::new();
        for (name, request) in [
            ("lossy_line_f64", original),
            ("two_lossy_boxes_and_pec_solid", compound),
        ] {
            let admitted = two_port::admit(&request).unwrap();
            let problem = two_port::construct(&admitted).unwrap();
            assert!(problem.mesh.loss.iter().any(|&loss| loss > 0.));
            assert!(problem.mesh.pec.iter().any(|&pec| pec == 1));
            if name == "two_lossy_boxes_and_pec_solid" {
                assert_eq!(
                    request["cases"][0]["scene"]["dielectrics"]
                        .as_array()
                        .unwrap()
                        .len(),
                    2
                );
                let loss_values: std::collections::BTreeSet<_> = problem
                    .mesh
                    .loss
                    .iter()
                    .filter(|&&loss| loss > 0.)
                    .map(|loss| loss.to_bits())
                    .collect();
                assert!(
                    loss_values.len() >= 2,
                    "second material must alter compiled loss coefficients"
                );
            }
            let (cpu, cpu_wall) = run(&request, "cpu");
            let (gpu, gpu_wall) = run(&request, "cuda:0");
            let comparison = compare(&cpu, &gpu);
            eprintln!("CUDA parity {name}: {comparison}");
            results.push(json!({"fixture":name,"comparison":comparison,
                "cpu_wall_s":cpu_wall,"gpu_wall_s":gpu_wall,
                "cuda_preparation":gpu.native_preparation}));
            receipt(
                "lossy-parity.json",
                &json!({"device_name":device,
                "s_complex_absolute_gate":S_COMPLEX_ABSOLUTE_GATE,
                "history_peak_relative_gate":HISTORY_PEAK_RELATIVE_GATE,
                "nvidia_smi_before":smi,"cases":results}),
            );
            assert_eq!(
                comparison["passed"], true,
                "frozen lossy-material CUDA parity gate failed"
            );
        }
    }

    #[test]
    fn cancellation_after_gpu_chunk_closes_and_allows_fresh_run() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let _guard = NATIVE_LOCK.lock().unwrap();
        let Some((device, smi)) = cuda_ready() else {
            return;
        };
        let mut request = compiled(FIXTURES[0].1, 1., false);
        request["settings"]["device"] = json!("cuda:0");
        request["settings"]["chunk_steps"] = json!(8);
        let cancelled = AtomicBool::new(false);
        let mut progress = |phase: &str, fraction: f64| {
            if phase == "P1_solve" && fraction > 0. {
                cancelled.store(true, Ordering::SeqCst);
            }
        };
        let cancel = || cancelled.load(Ordering::SeqCst);
        let error = two_port::run(
            &request,
            two_port::Control {
                progress: Some(&mut progress),
                cancel: Some(&cancel),
            },
        )
        .unwrap_err();
        assert!(cancelled.load(Ordering::SeqCst));
        assert!(
            matches!(error, two_port::TwoPortError::Cancelled(_)),
            "{error}"
        );
        let cleanup: Value = serde_json::from_str(
            error
                .message()
                .split_once("CUDA cleanup receipt: ")
                .unwrap()
                .1,
        )
        .unwrap();
        assert_eq!(cleanup["completion_fence"], true);
        assert_eq!(cleanup["context_closed"], true);
        let (fresh, _) = run(&request, "cuda:0");
        receipt(
            "cancellation.json",
            &json!({"device_name":device,
            "nvidia_smi_before":smi,"cancelled_after_native_chunk":true,
            "cancelled_error":error.to_string(),"fresh_completed_steps":fresh.steps,
            "fresh_cuda_preparation":fresh.native_preparation,
            "scope":"cancelled error plus fresh closed execution; does not measure global device allocation leakage"}),
        );
    }

    fn set_steps(request: &mut Value, steps: usize) {
        for case in request["cases"].as_array_mut().unwrap() {
            case["resource"]["required_time_steps_per_forward"] = json!(steps);
        }
        request["settings"]["throughput_only"] = json!(true);
    }

    fn large_request() -> Value {
        // A deterministic refinement of the same physical /2 scene, preserving
        // every authored mesh plane. This is a throughput mesh, not a new result.
        let mut request = compiled(FIXTURES[0].1, 1., false);
        let base: [Vec<f64>; 3] = std::array::from_fn(|a| {
            request["cases"][0]["scene"]["mesh"]["axes_m"][["x", "y", "z"][a]]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect()
        });
        let cells: usize = base.iter().map(|axis| axis.len() - 1).product();
        let mut division = 1;
        while cells * division * division * division < 3_000_000 {
            division += 1;
        }
        for case in request["cases"].as_array_mut().unwrap() {
            for a in 0..3 {
                let mut axis = vec![base[a][0]];
                for pair in base[a].windows(2) {
                    for k in 1..=division {
                        axis.push(if k == division {
                            pair[1]
                        } else {
                            pair[0] + (pair[1] - pair[0]) * k as f64 / division as f64
                        });
                    }
                }
                case["scene"]["mesh"]["axes_m"][["x", "y", "z"][a]] = json!(axis);
            }
            let pml = case["scene"]["mesh"]["pml_cells"].as_u64().unwrap();
            case["scene"]["mesh"]["pml_cells"] = json!(pml * division as u64);
            case["resource"]["dt_seconds"] =
                json!(case["resource"]["dt_seconds"].as_f64().unwrap() / division as f64);
        }
        request["settings"]["memory_limit_bytes"] = json!(32_f64 * 1024_f64.powi(3));
        set_steps(&mut request, 64);
        assert!(
            two_port::admit(&request)
                .unwrap()
                .cells
                .iter()
                .product::<usize>()
                >= 3_000_000
        );
        request
    }

    #[test]
    #[ignore = "explicit RTX 5090 throughput benchmark; runs CPU and CUDA at >=3 million cells"]
    fn throughput_small_and_three_million_cells() {
        let _guard = NATIVE_LOCK.lock().unwrap();
        let Some((device, smi)) = cuda_ready() else {
            return;
        };
        assert_eq!(
            device, "NVIDIA GeForce RTX 5090",
            "BRIEF-6 requests RTX 5090 measurements"
        );
        let mut small = compiled(FIXTURES[0].1, 1., false);
        small["settings"]["throughput_only"] = json!(true);
        let mut results = Vec::new();
        for (name, request) in [
            ("small", small),
            ("at_least_three_million", large_request()),
        ] {
            let (cpu, cpu_wall) = run(&request, "cpu");
            let (gpu, gpu_wall) = run(&request, "cuda:0");
            let steps = cpu.cells.iter().product::<usize>() * cpu.steps * cpu.excitations.len();
            let solve_seconds = |run: &two_port::TwoPortRun| {
                run.runtime_s
                    .iter()
                    .filter(|(phase, _)| phase.ends_with("_solve"))
                    .map(|(_, seconds)| seconds)
                    .sum::<f64>()
            };
            let (cpu_s, gpu_s) = (solve_seconds(&cpu), solve_seconds(&gpu));
            assert!(cpu_s > 0. && gpu_s > 0.);
            let record = json!({"case":name,"cells_xyz":cpu.cells,
                "cells":cpu.cells.iter().product::<usize>(),"steps_per_excitation":cpu.steps,
                "excitations":cpu.excitations.len(),"total_cell_steps":steps,
                "cpu_threads_requested":cpu.settings.cpu_threads,
                "cpu_solve_s":cpu_s,"gpu_solve_s":gpu_s,
                "cpu_cell_steps_per_second":steps as f64/cpu_s,
                "gpu_cell_steps_per_second":steps as f64/gpu_s,
                "cpu_end_to_end_s":cpu_wall,"gpu_end_to_end_s":gpu_wall,
                "cuda_preparation":gpu.native_preparation});
            eprintln!("BRIEF-6 throughput {record}");
            results.push(record);
            receipt(
                "throughput.json",
                &json!({"schema":"metaclaw.two-port-cuda-throughput/1",
                "device_name":device,"nvidia_smi_before":smi,"cases":results,
                "measurement_scope":"native solve includes chunk fences, energy/history readbacks; end-to-end also includes construction and module setup",
                "physical_qualification":false}),
            );
        }
    }

    // Frozen in lane harp033d PROTOCOL-GPU.md before any GPU run. Never widen.
    const ONE_TERMINAL_RELATIVE_L2_GATE: f64 = 1e-9;

    fn relative_l2(actual: &[f64], expected: &[f64]) -> f64 {
        assert_eq!(actual.len(), expected.len());
        let difference = actual
            .iter()
            .zip(expected)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt();
        let norm = expected.iter().map(|v| v * v).sum::<f64>().sqrt();
        if norm > 0. {
            difference / norm
        } else {
            difference
        }
    }

    #[test]
    #[ignore = "GPU queue: one-terminal CPU vs CUDA FP64 parity (HARP-033 item 1)"]
    fn one_terminal_cuda_matches_cpu_fp64() {
        use metaclaw_harp::two_port::{
            FieldCoefficients, MultiTerminal, MultiTerminalConfig, Terminal,
        };
        let _guard = NATIVE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Some((device, smi)) = cuda_ready() else {
            return;
        };
        let fixture: Value =
            serde_json::from_str(include_str!("fixtures/two_port/lossy_line_f64.json")).unwrap();
        let admitted = two_port::admit(&fixture["compiled"]).unwrap();
        let problem = two_port::construct(&admitted).unwrap();
        let owned = problem.coefficients::<f64>();
        let g = problem.ports[0].g_native::<f64>();
        let terminals = [Terminal {
            indices: &problem.ports[0].indices,
            g: &g,
        }];
        let config = MultiTerminalConfig {
            layout: problem.mesh.layout,
            coefficients: FieldCoefficients {
                widths: &owned.widths,
                sh: &owned.sh,
                ie: &owned.ie,
                ca: &owned.ca,
                cb: &owned.cb,
                profiles: &owned.profiles,
                pec: &problem.mesh.pec,
            },
            dt: problem.dt,
            pulse: &problem.pulses[0],
            terminals: &terminals,
            resistances: &problem.reference_ohms[..1],
            driven: 0,
            threads: 1,
        };
        let steps = problem.steps;
        let mut cpu = MultiTerminal::<f64>::new(config).unwrap();
        while cpu.completed_steps() < steps {
            cpu.advance(64.min(steps - cpu.completed_steps())).unwrap();
        }
        let factory = two_port::registered_cuda_factory().expect("registered CUDA owner");
        let mut gpu = factory(config, &[], 0, 8 * 1024 * 1024 * 1024).unwrap();
        let outcome = (|| {
            gpu.prepare_device_sampling()?;
            while gpu.completed_steps() < steps {
                gpu.advance(64.min(steps - gpu.completed_steps()))?;
            }
            let (electric, magnetic) = gpu.read_fields()?;
            Ok::<_, two_port::TwoPortError>((
                gpu.history().to_vec(),
                gpu.states().to_vec(),
                electric,
                magnetic,
            ))
        })();
        let closed = gpu.close().expect("explicit CUDA close");
        let (history, states, electric, magnetic) = outcome.expect("CUDA one-terminal trajectory");
        assert_eq!(closed["completion_fence"], true);
        assert_eq!(closed["context_closed"], true);
        assert_eq!(gpu.completed_steps(), cpu.completed_steps());
        assert_eq!(states.len(), 1);
        assert_eq!(states[0][4], cpu.states()[0][4]);
        let flat = |h: &[Vec<[f64; 3]>]| h.iter().flatten().flatten().copied().collect::<Vec<_>>();
        let errors = [
            (
                "history",
                relative_l2(&flat(&history), &flat(cpu.history())),
            ),
            ("electric", relative_l2(&electric, cpu.electric())),
            ("magnetic", relative_l2(&magnetic, cpu.magnetic())),
        ];
        receipt(
            "one-terminal-cuda.json",
            &json!({"schema":"metaclaw.harp033d.one-terminal-cuda/1","device_name":device,
                "nvidia_smi_before":smi,"steps":steps,"gate_relative_l2":ONE_TERMINAL_RELATIVE_L2_GATE,
                "relative_l2":errors.iter().map(|(k, v)| (k.to_string(), json!(v))).collect::<serde_json::Map<_, _>>(),
                "cuda_close_receipt":closed}),
        );
        for (name, error) in errors {
            assert!(
                error <= ONE_TERMINAL_RELATIVE_L2_GATE,
                "{name} relative L2 {error:e} exceeds {ONE_TERMINAL_RELATIVE_L2_GATE:e}"
            );
        }
    }
}
