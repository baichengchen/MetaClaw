//! Installed Rust-only lens worker. Its parent must configure native ownership
//! and hard Job memory limits before launching this entrypoint.
fn main() {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.len() != 1 {
        eprintln!("Expected one absolute owned input.json path");
        std::process::exit(2);
    }
    if let Err(error) = metaclaw_runtime::lens_jobs::worker_run(std::path::Path::new(&args[0])) {
        eprintln!("{error}");
        std::process::exit(1);
    }
}
