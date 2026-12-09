//! Observe R6 terminal histories and extract complete Norton scattering on CPU.
use metaclaw_harp::observe::Complex64;
use metaclaw_harp::port_models::multiport::{C64, NORTON_CONDITION_MAX, norton_extract_scattering};
use metaclaw_harp::two_port::observe_aperture_history;
use nalgebra::DMatrix;
use serde::Deserialize;
use serde_json::{Value, json};
use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::Path;

#[path = "r6_port_spectra/field_energy.rs"]
mod field_energy;
type Matrices = Vec<Vec<Vec<[f64; 2]>>>;

#[derive(Deserialize)]
struct Input {
    voltage: Matrices,
    source_current: Matrices,
    resistances: Vec<f64>,
}

fn decode(values: Matrices, ports: usize) -> Result<Vec<DMatrix<C64>>, &'static str> {
    values
        .into_iter()
        .map(|matrix| {
            if matrix.len() != ports || matrix.iter().any(|row| row.len() != ports) {
                return Err("Complete aligned voltage/current port matrices required");
            }
            Ok(DMatrix::from_fn(ports, ports, |row, col| {
                let [re, im] = matrix[row][col];
                C64::new(re, im)
            }))
        })
        .collect()
}

fn encode(values: &[DMatrix<C64>]) -> Matrices {
    values
        .iter()
        .map(|matrix| {
            (0..matrix.nrows())
                .map(|row| {
                    (0..matrix.ncols())
                        .map(|col| {
                            let z = matrix[(row, col)];
                            [z.re, z.im]
                        })
                        .collect()
                })
                .collect()
        })
        .collect()
}

fn extract(input: Input) -> Result<Value, String> {
    let n = input.resistances.len();
    if !(1..=2).contains(&n) {
        return Err("R6 requires one antenna port or two matching ports".into());
    }
    let voltage = decode(input.voltage, n)?;
    let source = decode(input.source_current, n)?;
    let waves =
        norton_extract_scattering(&voltage, &source, &input.resistances, NORTON_CONDITION_MAX)
            .map_err(|error| error.message)?;
    Ok(json!({
        "S": encode(&waves.s),
        "incident": encode(&waves.incident),
        "reflected": encode(&waves.reflected),
        "current_into": encode(&waves.current_into),
        "incident_condition": waves.incident_condition,
        "power_identity_absolute_error": waves.power_identity_absolute_error
    }))
}

#[derive(Deserialize)]
struct HistoryInput {
    steps: usize,
    ports: usize,
    driven: usize,
    frequencies_hz: Vec<f64>,
    dt_s: f64,
    reference_ohm: f64,
}

fn observe(input: HistoryInput, path: &Path) -> Result<Value, String> {
    let HistoryInput {
        steps,
        ports,
        driven,
        frequencies_hz,
        dt_s,
        reference_ohm,
    } = input;
    if steps == 0 || !(1..=2).contains(&ports) || driven >= ports {
        return Err("Complete aligned history for one or two ports required".into());
    }
    let row_bytes = ports * 24;
    let bytes = steps
        .checked_mul(row_bytes)
        .ok_or("Invalid measured history size")?;
    let file = File::open(path).map_err(|err| err.to_string())?;
    let metadata = file.metadata().map_err(|err| err.to_string())?;
    if !metadata.is_file() || metadata.len() != bytes as u64 {
        return Err("Measured history byte length disagrees with steps and ports".into());
    }
    let mut reader = BufReader::new(file);
    let mut rows = Vec::new();
    rows.try_reserve_exact(steps)
        .map_err(|_| "Measured history allocation failed")?;
    let mut record = [0u8; 48];
    for _ in 0..steps {
        reader
            .read_exact(&mut record[..row_bytes])
            .map_err(|err| err.to_string())?;
        let row = record[..row_bytes]
            .chunks_exact(24)
            .map(|terminal| {
                std::array::from_fn(|part| {
                    let start = 8 * part;
                    f64::from_le_bytes(terminal[start..start + 8].try_into().unwrap())
                })
            })
            .collect();
        rows.push(row);
    }
    if reader
        .read(&mut record[..1])
        .map_err(|err| err.to_string())?
        != 0
    {
        return Err("Measured history byte length changed during read".into());
    }
    let report = observe_aperture_history(&rows, driven, &frequencies_hz, dt_s, reference_ohm)?;
    let pair = |z: &Complex64| [z.re, z.im];
    let voltage = |values: &[Vec<Complex64>]| {
        values
            .iter()
            .map(|row| row.iter().map(pair).collect::<Vec<_>>())
            .collect::<Vec<_>>()
    };
    Ok(json!({
        "voltage": voltage(&report.voltage),
        "source_current": report.source_current.iter().map(pair).collect::<Vec<_>>(),
        "prefix_voltage": voltage(&report.prefix_voltage),
        "prefix_source_current": report.prefix_source_current.iter().map(pair).collect::<Vec<_>>(),
        "prefix_samples": report.prefix_samples,
        "source_scale": report.source_scale,
        "source_valid": report.source_valid,
        "last_tenth_voltage_over_peak": report.last_tenth_voltage_over_peak,
    }))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let result = match args.as_slice() {
        [] => extract(serde_json::from_reader(io::stdin().lock())?),
        [flag, path] if flag == "--observe-history" => observe(
            serde_json::from_reader(io::stdin().lock())?,
            Path::new(path),
        ),
        [flag, electric, magnetic, precision] if flag == "--field-energy" => {
            field_energy::observe(io::stdin().lock(), electric, magnetic, precision)
        }
        [flag, width] if flag == "--pulse-end-seconds" => field_energy::pulse_end_seconds(width),
        _ => Err("Usage: r6_port_spectra [--observe-history <fp64-le-file> | --field-energy <ne> <nh> <f32|f64> | --pulse-end-seconds <source-width-hz>]".into()),
    };
    let reply = match result {
        Ok(result) => json!({"result": result}),
        Err(reason) => json!({"refused": reason}),
    };
    serde_json::to_writer(io::stdout().lock(), &reply)?;
    Ok(())
}
