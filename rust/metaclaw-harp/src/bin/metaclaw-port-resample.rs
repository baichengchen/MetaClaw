//! Read a retained antenna-port record and evaluate a new frequency roster.
use metaclaw_harp::port_record::PortRecord;
use serde_json::Value;
use std::{env, fs, path::Path};

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.len() < 2 {
        return Err(
            "usage: metaclaw-port-resample HEADER.json FREQUENCIES.json | HEADER.json HZ [HZ ...]"
                .into(),
        );
    }
    let frequencies = if args.len() == 2 && Path::new(&args[1]).is_file() {
        let value: Value = serde_json::from_slice(&fs::read(&args[1]).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
        let array = value
            .as_array()
            .or_else(|| value["frequencies_hz"].as_array())
            .ok_or("frequency JSON must be an array or an object with frequencies_hz")?;
        array
            .iter()
            .map(|value| {
                value
                    .as_f64()
                    .ok_or_else(|| "frequency must be numeric".to_owned())
            })
            .collect::<Result<Vec<_>, _>>()?
    } else {
        args[1..]
            .iter()
            .map(|value| value.parse::<f64>().map_err(|e| e.to_string()))
            .collect::<Result<Vec<_>, _>>()?
    };
    let record = PortRecord::load(Path::new(&args[0]))?;
    let result = record.resample(&frequencies)?;
    println!(
        "{}",
        serde_json::to_string_pretty(&result).map_err(|e| e.to_string())?
    );
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}
