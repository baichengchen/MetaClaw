//! Offline R6 on-chip probe column in FP64: legacy aperture Direct fields with passive terminals,
//! on the CPU (default) or, when built with `canonical-cuda`, on the registered CUDA FP64 owner.

#[path = "r6_port_spectra/field_energy.rs"]
#[allow(dead_code)]
mod field_energy;

#[cfg(feature = "canonical-cuda")]
#[path = "../src/two_port/cuda_owner.rs"]
#[allow(dead_code)]
mod cuda_owner;

use metaclaw_harp::two_port::{
    self, FieldCoefficients, MultiTerminal, MultiTerminalConfig, Precision, Terminal, TwoPortError,
    construct_legacy_views,
};
use serde_json::{Value, json};
use std::{
    fs::{self, File},
    io::{self, BufWriter, Read, Write},
    path::Path,
    time::Instant,
};

const REQUEST_LIMIT: u64 = 64 * 1024 * 1024;
/// The R6 device cap; a request may lower or raise it explicitly.
const DEFAULT_DEVICE_LIMIT: usize = 8 * 1024 * 1024 * 1024;
const REQUIRED_KEYS: [&str; 5] = ["cases", "driven", "threads", "chunk", "pulse_end_s"];
const OPTIONAL_KEYS: [&str; 2] = ["device", "device_memory_limit_bytes"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ProbeDevice {
    Cpu,
    Cuda(usize),
}

fn rejected(message: &str) -> TwoPortError {
    TwoPortError::Rejected(message.into())
}

fn io_error(error: io::Error) -> TwoPortError {
    TwoPortError::Io(error.to_string())
}

fn read_request(path: &Path) -> Result<Value, TwoPortError> {
    let file = File::open(path).map_err(io_error)?;
    if file.metadata().map_err(io_error)?.len() > REQUEST_LIMIT {
        return Err(rejected("Request exceeds 64 MiB"));
    }
    let mut bytes = Vec::new();
    file.take(REQUEST_LIMIT + 1)
        .read_to_end(&mut bytes)
        .map_err(io_error)?;
    if bytes.len() as u64 > REQUEST_LIMIT {
        return Err(rejected("Request exceeds 64 MiB"));
    }
    let request: Value = serde_json::from_slice(&bytes)
        .map_err(|error| TwoPortError::Rejected(error.to_string()))?;
    if !request.as_object().is_some_and(|object| {
        REQUIRED_KEYS.iter().all(|k| object.contains_key(*k))
            && object
                .keys()
                .all(|k| REQUIRED_KEYS.contains(&k.as_str()) || OPTIONAL_KEYS.contains(&k.as_str()))
    }) {
        return Err(rejected(
            "Expected cases, driven, threads, chunk and pulse_end_s (optional device, device_memory_limit_bytes)",
        ));
    }
    Ok(request)
}

/// Device and explicit device budget: absent or "cpu" is the CPU executor;
/// "cuda" or "cuda:N" the CUDA FP64 owner. The budget applies to CUDA only.
fn parse_device(request: &Value) -> Result<(ProbeDevice, Option<usize>), TwoPortError> {
    let invalid = || rejected("Device must be cpu, cuda or cuda:N");
    let device = match request.get("device") {
        None => ProbeDevice::Cpu,
        Some(Value::String(text)) if text == "cpu" => ProbeDevice::Cpu,
        Some(Value::String(text)) if text == "cuda" => ProbeDevice::Cuda(0),
        Some(Value::String(text)) => {
            let ordinal = text.strip_prefix("cuda:").ok_or_else(invalid)?;
            if ordinal.is_empty()
                || !ordinal.bytes().all(|b| b.is_ascii_digit())
                || ordinal.len() > 2
            {
                return Err(invalid());
            }
            let ordinal: usize = ordinal.parse().map_err(|_| invalid())?;
            if ordinal > 63 {
                return Err(invalid());
            }
            ProbeDevice::Cuda(ordinal)
        }
        Some(_) => return Err(invalid()),
    };
    let Some(value) = request.get("device_memory_limit_bytes") else {
        return Ok((device, None));
    };
    if device == ProbeDevice::Cpu {
        return Err(rejected(
            "device_memory_limit_bytes applies to a CUDA device only",
        ));
    }
    let limit = natural(value)
        .filter(|&limit| limit > 0)
        .ok_or_else(|| rejected("Positive integer device_memory_limit_bytes required"))?;
    Ok((device, Some(limit)))
}

fn natural(value: &Value) -> Option<usize> {
    value.as_u64().and_then(|value| usize::try_from(value).ok())
}

fn frequencies(case: &Value) -> Option<Vec<f64>> {
    case["scene"]["frequencies_hz"]
        .as_array()?
        .iter()
        .map(Value::as_f64)
        .collect()
}

fn write_values<'a>(path: &Path, values: impl Iterator<Item = &'a f64>) -> io::Result<()> {
    let mut output = BufWriter::new(File::create_new(path)?);
    for value in values {
        output.write_all(&value.to_le_bytes())?;
    }
    output.flush()
}

#[allow(clippy::excessive_precision, clippy::approx_constant)]
fn driven_dft(
    history: &[Vec<[f64; 3]>],
    driven: usize,
    frequencies: &[f64],
    dt: f64,
) -> Vec<[[f64; 2]; 3]> {
    frequencies
        .iter()
        .map(|&f| {
            let mut bins = [[0.; 2]; 3];
            for (n, row) in history.iter().enumerate() {
                let phase = -6.283185307179586476925286766559 * f * (n as f64 + 0.5) * dt;
                let re = phase.cos() * dt;
                let im = phase.sin() * dt;
                for (bin, &v) in bins.iter_mut().zip(&row[driven]) {
                    bin[0] += v * re;
                    bin[1] += v * im;
                }
            }
            bins
        })
        .collect()
}

/// One completed trajectory, independent of the executing device.
struct Column {
    history: Vec<Vec<[f64; 3]>>,
    electric: Vec<f64>,
    magnetic: Vec<f64>,
    states: Vec<[f64; 5]>,
    completed: usize,
    pulse_sample: Option<f64>,
    pulse_energy: Option<f64>,
    solve_seconds: f64,
    cuda_receipt: Option<Value>,
}

fn complete(completed: usize, states: &[[f64; 5]], steps: usize) -> Result<(), TwoPortError> {
    if completed != steps || states.iter().any(|state| state[4] != steps as f64) {
        return Err(TwoPortError::Arithmetic(
            "Terminal counter does not prove a complete trajectory".into(),
        ));
    }
    Ok(())
}

fn cpu_column(
    config: MultiTerminalConfig<'_, f64>,
    steps: usize,
    chunk: usize,
    dt: f64,
    pulse_end: Option<f64>,
) -> Result<Column, TwoPortError> {
    let mut executor = MultiTerminal::<f64>::new(config)
        .map_err(|e| TwoPortError::Rejected(format!("Multi-terminal executor admission: {e:?}")))?;
    let solving = Instant::now();
    let (mut pulse_sample, mut pulse_energy) = (None, None);
    while executor.completed_steps() < steps {
        executor
            .advance(chunk.min(steps - executor.completed_steps()))
            .map_err(|e| TwoPortError::Arithmetic(format!("Native chunk refused: {e:?}")))?;
        let time = executor.completed_steps() as f64 * dt;
        if pulse_sample.is_none() && pulse_end.is_some_and(|end| time >= end) {
            pulse_energy = Some(
                field_energy::energy_f64(executor.electric(), executor.magnetic())
                    .map_err(TwoPortError::Arithmetic)?,
            );
            pulse_sample = Some(time);
        }
    }
    let solve_seconds = solving.elapsed().as_secs_f64();
    complete(executor.completed_steps(), executor.states(), steps)?;
    Ok(Column {
        electric: executor.electric().to_vec(),
        magnetic: executor.magnetic().to_vec(),
        states: executor.states().to_vec(),
        completed: executor.completed_steps(),
        history: executor.into_history(),
        pulse_sample,
        pulse_energy,
        solve_seconds,
        cuda_receipt: None,
    })
}

#[cfg(not(feature = "canonical-cuda"))]
fn cuda_column(
    _config: MultiTerminalConfig<'_, f64>,
    _ordinal: usize,
    _limit: usize,
    _steps: usize,
    _chunk: usize,
    _dt: f64,
    _pulse_end: Option<f64>,
) -> Result<Column, TwoPortError> {
    Err(TwoPortError::Unsupported(
        "CUDA two-port execution is unavailable in this build; enable feature canonical-cuda (no CPU fallback)".into(),
    ))
}

#[cfg(feature = "canonical-cuda")]
fn cuda_column(
    config: MultiTerminalConfig<'_, f64>,
    ordinal: usize,
    limit: usize,
    steps: usize,
    chunk: usize,
    dt: f64,
    pulse_end: Option<f64>,
) -> Result<Column, TwoPortError> {
    if two_port::registered_cuda_factory().is_none() {
        cuda_owner::register()?;
    }
    let factory = two_port::registered_cuda_factory().ok_or_else(|| {
        TwoPortError::Unsupported(
            "The two-port CUDA owner is not registered (no CPU fallback)".into(),
        )
    })?;
    // Legacy aperture views carry no uniform terminal modes.
    let mut executor = factory(config, &[], ordinal, limit)?;
    let solving = Instant::now();
    // Every post-creation exit passes through close, as in two_port::cuda::solve.
    let outcome = (|| {
        executor.prepare_device_sampling()?;
        let (mut pulse_sample, mut pulse_energy) = (None, None);
        while executor.completed_steps() < steps {
            executor.advance(chunk.min(steps - executor.completed_steps()))?;
            let time = executor.completed_steps() as f64 * dt;
            if pulse_sample.is_none() && pulse_end.is_some_and(|end| time >= end) {
                let (electric, magnetic) = executor.read_fields()?;
                pulse_energy = Some(
                    field_energy::energy_f64(&electric, &magnetic)
                        .map_err(TwoPortError::Arithmetic)?,
                );
                pulse_sample = Some(time);
            }
        }
        if executor.history().len() != steps {
            return Err(TwoPortError::Arithmetic(
                "CUDA terminal history does not cover the complete trajectory".into(),
            ));
        }
        complete(executor.completed_steps(), executor.states(), steps)?;
        let (electric, magnetic) = executor.read_fields()?;
        Ok((
            executor.history().to_vec(),
            electric,
            magnetic,
            executor.states().to_vec(),
            executor.completed_steps(),
            pulse_sample,
            pulse_energy,
        ))
    })();
    let solve_seconds = solving.elapsed().as_secs_f64();
    let receipt = executor.close().map_err(|cleanup| {
        TwoPortError::Io(format!(
            "CUDA explicit close failed: {cleanup}; trajectory error: {:?}",
            outcome.as_ref().err()
        ))
    })?;
    let (history, electric, magnetic, states, completed, pulse_sample, pulse_energy) = outcome?;
    Ok(Column {
        history,
        electric,
        magnetic,
        states,
        completed,
        pulse_sample,
        pulse_energy,
        solve_seconds,
        cuda_receipt: Some(receipt),
    })
}

fn run(request_path: &Path, output: &Path) -> Result<(), TwoPortError> {
    let started = Instant::now();
    let request = read_request(request_path)?;
    let (device, limit) = parse_device(&request)?;
    let cases = request["cases"]
        .as_array()
        .filter(|cases| (1..=2).contains(&cases.len()))
        .ok_or_else(|| rejected("One or two independently compiled legacy aperture views required"))?;
    let driven = natural(&request["driven"])
        .filter(|&index| index < cases.len())
        .ok_or_else(|| rejected("Driven terminal index outside the port roster"))?;
    let threads = natural(&request["threads"])
        .filter(|threads| (1..=64).contains(threads))
        .ok_or_else(|| rejected("Threads must be an integer in 1..=64"))?;
    let chunk = natural(&request["chunk"])
        .filter(|chunk| (1..=4096).contains(chunk))
        .ok_or_else(|| rejected("Chunk must be an integer in 1..=4096"))?;
    let pulse_end = match &request["pulse_end_s"] {
        Value::Null => None,
        value => Some(
            value
                .as_f64()
                .filter(|&value| value.is_finite() && value > 0.)
                .ok_or_else(|| rejected("Positive finite or null pulse_end_s required"))?,
        ),
    };
    let dt = cases[0]["resource"]["dt_seconds"]
        .as_f64()
        .ok_or_else(|| rejected("Numeric dt_seconds required"))?;
    let steps = natural(&cases[0]["resource"]["required_time_steps_per_forward"])
        .ok_or_else(|| rejected("Positive step count required"))?;
    let grid =
        frequencies(&cases[0]).ok_or_else(|| rejected("Finite positive frequencies required"))?;
    for case in &cases[1..] {
        if case["resource"]["dt_seconds"].as_f64().map(f64::to_bits) != Some(dt.to_bits())
            || natural(&case["resource"]["required_time_steps_per_forward"]) != Some(steps)
            || !frequencies(case).is_some_and(|other| {
                other
                    .iter()
                    .map(|f| f.to_bits())
                    .eq(grid.iter().map(|f| f.to_bits()))
            })
        {
            return Err(rejected(
                "Port views declare different clocks, horizons or frequencies",
            ));
        }
    }

    let problem = construct_legacy_views(cases, dt, steps, grid)?;
    let owned = problem.coefficients::<f64>();
    let coefficients = FieldCoefficients {
        widths: &owned.widths,
        sh: &owned.sh,
        ie: &owned.ie,
        ca: &owned.ca,
        cb: &owned.cb,
        profiles: &owned.profiles,
        pec: &problem.mesh.pec,
    };
    let g = problem
        .ports
        .iter()
        .map(|port| port.g_native::<f64>())
        .collect::<Vec<_>>();
    let terminals = problem
        .ports
        .iter()
        .zip(&g)
        .map(|(port, g)| Terminal {
            indices: &port.indices,
            g,
        })
        .collect::<Vec<_>>();
    let config = MultiTerminalConfig {
        layout: problem.mesh.layout,
        coefficients,
        dt: problem.dt,
        pulse: &problem.pulses[driven],
        terminals: &terminals,
        resistances: &problem.reference_ohms,
        driven,
        threads,
    };
    let preparation_seconds = started.elapsed().as_secs_f64();
    let column = match device {
        ProbeDevice::Cpu => cpu_column(config, steps, chunk, dt, pulse_end)?,
        ProbeDevice::Cuda(ordinal) => {
            if !problem.uniform_terminals().is_empty() {
                return Err(rejected(
                    "The R6 probe CUDA route serves legacy aperture terminals only",
                ));
            }
            cuda_column(
                config,
                ordinal,
                limit.unwrap_or(DEFAULT_DEVICE_LIMIT),
                steps,
                chunk,
                dt,
                pulse_end,
            )?
        }
    };
    let history = &column.history;
    let (electric, magnetic) = (&column.electric, &column.magnetic);
    let history_values = || history.iter().flatten().flatten();
    if history_values()
        .chain(electric)
        .chain(magnetic)
        .any(|value| !value.is_finite())
    {
        return Err(TwoPortError::Arithmetic(
            "Probe produced nonfinite native fields or port history".into(),
        ));
    }
    let dft = driven_dft(history, driven, &problem.frequencies, dt);
    let final_energy =
        field_energy::energy_f64(electric, magnetic).map_err(TwoPortError::Arithmetic)?;

    fs::create_dir(output).map_err(io_error)?;
    write_values(&output.join("history.f64"), history_values()).map_err(io_error)?;
    write_values(&output.join("e.f64"), electric.iter()).map_err(io_error)?;
    write_values(&output.join("h.f64"), magnetic.iter()).map_err(io_error)?;
    write_values(&output.join("dft.f64"), dft.iter().flatten().flatten()).map_err(io_error)?;
    let ports: Vec<_> = problem.ports.iter().map(|port| &port.id).collect();
    let counters: Vec<_> = column
        .states
        .iter()
        .map(|state| state[4] as usize)
        .collect();
    let shape: [usize; 3] = std::array::from_fn(|axis| problem.mesh.axes[axis].len() - 1);
    let (device_label, executor, threads_used) = match device {
        ProbeDevice::Cpu => ("cpu".to_string(), two_port::EXECUTOR, threads),
        ProbeDevice::Cuda(ordinal) => (format!("cuda:{ordinal}"), two_port::CUDA_EXECUTOR, 0),
    };
    let mut receipt = json!({
        "schema": "metaclaw.r6.onchip-probe/1",
        "device": device_label,
        "precision": "float64",
        "executor": executor,
        "implementation": two_port::IMPLEMENTATION,
        "threads": threads_used,
        "chunk": chunk,
        "driven": driven,
        "ports": ports,
        "shape": shape,
        "electric_states": electric.len(),
        "magnetic_states": magnetic.len(),
        "steps": steps,
        "completed_steps": column.completed,
        "dt_s": dt,
        "frequencies_hz": problem.frequencies,
        "terminal_counters": counters,
        "pulse_end_policy_s": pulse_end,
        "pulse_end_sample_s": column.pulse_sample,
        "pulse_end_field_energy_j": column.pulse_energy,
        "final_field_energy_j": final_energy,
        "owned_bytes": problem.owned_bytes(Precision::Float64),
        "preparation_seconds": preparation_seconds,
        "solve_seconds": column.solve_seconds,
        "wall_seconds": started.elapsed().as_secs_f64(),
        "history_layout": ["step", "port", "voltage_current_source"],
        "dft_layout": ["frequency", "voltage_current_source", "real_imag"],
    });
    if let Some(cuda) = column.cuda_receipt {
        receipt["cuda_receipt"] = cuda;
        receipt["device_memory_limit_bytes"] = json!(limit.unwrap_or(DEFAULT_DEVICE_LIMIT));
    }
    let mut file = BufWriter::new(File::create_new(output.join("result.json")).map_err(io_error)?);
    serde_json::to_writer_pretty(&mut file, &receipt)
        .map_err(|error| TwoPortError::Io(error.to_string()))?;
    file.flush().map_err(io_error)
}

fn main() {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let result = match args.as_slice() {
        [request, output] => run(Path::new(request), Path::new(output)),
        _ => Err(rejected("Usage: r6_onchip_probe REQUEST_JSON NEW_OUTPUT_DIR")),
    };
    match result {
        Ok(()) => println!("{}", json!({"ok": true})),
        Err(error) => {
            println!(
                "{}",
                json!({"refused": error.kind(), "message": error.message()})
            );
            std::process::exit(2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn device(value: Value) -> Result<(ProbeDevice, Option<usize>), TwoPortError> {
        parse_device(&value)
    }

    #[test]
    fn device_absent_or_cpu_is_cpu() {
        assert_eq!(device(json!({})).unwrap(), (ProbeDevice::Cpu, None));
        assert_eq!(
            device(json!({"device": "cpu"})).unwrap(),
            (ProbeDevice::Cpu, None)
        );
    }

    #[test]
    fn device_cuda_and_ordinal_are_parsed() {
        assert_eq!(
            device(json!({"device": "cuda"})).unwrap(),
            (ProbeDevice::Cuda(0), None)
        );
        assert_eq!(
            device(json!({"device": "cuda:3", "device_memory_limit_bytes": 1024})).unwrap(),
            (ProbeDevice::Cuda(3), Some(1024))
        );
    }

    #[test]
    fn invalid_device_strings_are_rejected() {
        for value in [
            json!("gpu"),
            json!("cuda:"),
            json!("cuda:x"),
            json!("cuda:64"),
            json!(0),
        ] {
            let error = device(json!({"device": value})).unwrap_err();
            assert_eq!(error.kind(), "rejected");
            assert_eq!(error.message(), "Device must be cpu, cuda or cuda:N");
        }
    }

    #[test]
    fn memory_limit_requires_cuda_and_is_positive() {
        assert!(device(json!({"device_memory_limit_bytes": 1024})).is_err());
        assert!(device(json!({"device": "cpu", "device_memory_limit_bytes": 1024})).is_err());
        assert!(device(json!({"device": "cuda", "device_memory_limit_bytes": 0})).is_err());
        assert!(device(json!({"device": "cuda", "device_memory_limit_bytes": -1})).is_err());
    }

    fn request_file(name: &str, value: &Value) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!(
            "r6-onchip-probe-{name}-{}.json",
            std::process::id()
        ));
        fs::write(&path, serde_json::to_vec(value).unwrap()).unwrap();
        path
    }

    #[test]
    fn unknown_request_key_is_rejected_and_optional_keys_are_admitted() {
        let base = json!({"cases": [], "driven": 0, "threads": 1, "chunk": 1, "pulse_end_s": null});
        let mut unknown = base.clone();
        unknown["extra"] = json!(1);
        let path = request_file("unknown", &unknown);
        let error = read_request(&path).unwrap_err();
        fs::remove_file(&path).unwrap();
        assert_eq!(error.kind(), "rejected");
        let mut optional = base.clone();
        optional["device"] = json!("cuda:1");
        optional["device_memory_limit_bytes"] = json!(4096);
        let path = request_file("optional", &optional);
        let admitted = read_request(&path);
        fs::remove_file(&path).unwrap();
        assert!(admitted.is_ok());
        let mut missing = base;
        missing.as_object_mut().unwrap().remove("chunk");
        let path = request_file("missing", &missing);
        let error = read_request(&path).unwrap_err();
        fs::remove_file(&path).unwrap();
        assert_eq!(error.kind(), "rejected");
    }

    #[cfg(not(feature = "canonical-cuda"))]
    #[test]
    fn cuda_without_feature_refuses_before_field_work() {
        let fixture: Value = serde_json::from_str(include_str!(
            "../tests/fixtures/two_port/lossy_line_f64.json"
        ))
        .unwrap();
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
        let error = match cuda_column(config, 0, DEFAULT_DEVICE_LIMIT, 4, 2, problem.dt, None) {
            Ok(_) => panic!("CUDA column ran without the canonical-cuda feature"),
            Err(error) => error,
        };
        assert_eq!(error.kind(), "unsupported");
        assert!(error.message().contains("canonical-cuda"));
    }
}
