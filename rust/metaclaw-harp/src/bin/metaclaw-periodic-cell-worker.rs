//! File-bound HARP periodic-cell worker:
//! `metaclaw-periodic-cell-worker REQUEST.json NEW_OUTPUT_DIRECTORY`.
//! Exit 0 on success, 2 on a refused request, 1 on a run failure.
use metaclaw_harp::periodic_cell;
use std::path::PathBuf;

fn main() {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.len() != 2 {
        eprintln!("usage: metaclaw-periodic-cell-worker REQUEST.json NEW_OUTPUT_DIRECTORY");
        std::process::exit(2);
    }
    let request = PathBuf::from(&args[0]);
    let output = PathBuf::from(&args[1]);
    match periodic_cell::run_worker(&request, &output, &mut |line| eprintln!("{line}")) {
        Ok(_) => println!("{}", output.join("result.json").display()),
        Err(e) => {
            eprintln!("metaclaw-periodic-cell-worker: {}", e.message);
            std::process::exit(e.exit_code);
        }
    }
}
