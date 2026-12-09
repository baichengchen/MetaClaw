//! Explicitly invoked transport-only probe: controlled delayed EOF, zero solves.
use metaclaw_remote::{
    preset,
    proxy::Config,
    transport::{Connection, WorkerSpec},
};
use serde_json::json;
use std::{
    path::Path,
    time::{Duration, Instant},
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 2 {
        return Err("usage: close_order CONFIG".into());
    }
    let config = Config::load(Path::new(&args[1]))?;
    let preset = preset::load_preset(&config.preset_store, &config.preset_id)?;
    for delay in ["0", "0.01", "0.1", "0.5"] {
        let connection = Connection::connect_trusted(&preset, config.known_hosts.as_deref())?;
        let spec = WorkerSpec {
            executable: "/bin/sh".into(),
            arguments: vec![
                "-c".into(),
                format!("printf '{{\"event\":\"closed\"}}\\n'; sleep {delay}"),
            ],
        };
        let mut channel = connection.start_worker(&spec)?;
        let event = channel.read_json(Duration::from_secs(5), 1024)?;
        if event != json!({"event":"closed"}) {
            return Err("unexpected test event".into());
        }
        let started = Instant::now();
        let status = channel.close(Duration::from_secs(5))?;
        println!(
            "{}",
            json!({"delay_s":delay,"close_s":started.elapsed().as_secs_f64(),
            "exit_status":status,"diagnostics":channel.close_diagnostics(),"native_solves":0})
        );
        if status != 0 {
            return Err("test command failed".into());
        }
    }
    Ok(())
}
