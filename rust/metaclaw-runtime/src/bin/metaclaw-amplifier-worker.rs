//! Explicit owned IHP circuit worker. ngspice remains the external native solver.
fn main() {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.len() != 1 {
        eprintln!("Expected one absolute owned request.json path");
        std::process::exit(2);
    }
    let path = std::path::Path::new(&args[0]);
    if let Err(error) = metaclaw_runtime::amplifier_service::worker_run(path) {
        if let Some(dir) = path.parent() {
            let _ = metaclaw_runtime::atomic_json_new(
                &dir.join("error.json"),
                &serde_json::json!({"error":error}),
            );
        }
        eprintln!("{error}");
        std::process::exit(1);
    }
}
