//! File-bound HARP aperture-tiles worker:
//! `metaclaw-aperture-tiles-worker REQUEST.json NEW_OUTPUT_DIRECTORY [--ptx FILE]`.
//! Exit 0 on success, 2 on a refused request, 1 on a run failure.
//! `--plan EPSILON_R LOSS_TANGENT FREQUENCY_HZ search|production` prints the
//! material plan instead.
use metaclaw_cuda::aperture_tiles::worker;
use metaclaw_harp::aperture_tiles::material::{Material, MaterialPlan, PlanRules};
use std::path::PathBuf;

/// `--plan EPSILON_R LOSS_TANGENT FREQUENCY_HZ search|production`: print the
/// height range, level table and mesh that follow from a material.
fn plan(args: &[std::ffi::OsString]) -> Result<String, String> {
    let number = |n: usize, what: &str| -> Result<f64, String> {
        args.get(n)
            .and_then(|a| a.to_str())
            .and_then(|a| a.parse::<f64>().ok())
            .ok_or_else(|| format!("--plan: {what} must be a number"))
    };
    let rules = match args.get(3).and_then(|a| a.to_str()) {
        Some("search") => PlanRules::search(),
        Some("production") => PlanRules::production(),
        _ => return Err("--plan: profile must be search or production".into()),
    };
    if args.len() != 4 {
        return Err("--plan: expected EPSILON_R LOSS_TANGENT FREQUENCY_HZ PROFILE".into());
    }
    let material = Material::new(number(0, "EPSILON_R")?, number(1, "LOSS_TANGENT")?)?;
    let plan = MaterialPlan::new(material, number(2, "FREQUENCY_HZ")?, &rules)?;
    serde_json::to_string_pretty(&plan.json()).map_err(|e| e.to_string())
}

fn main() {
    let mut args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.first().is_some_and(|a| a == "--plan") {
        match plan(&args[1..]) {
            Ok(text) => println!("{text}"),
            Err(e) => {
                eprintln!("metaclaw-aperture-tiles-worker: {e}");
                std::process::exit(2);
            }
        }
        return;
    }
    let mut ptx = None;
    if let Some(at) = args.iter().position(|a| a == "--ptx") {
        if at + 1 >= args.len() {
            eprintln!("--ptx needs a file");
            std::process::exit(2);
        }
        ptx = Some(PathBuf::from(args.remove(at + 1)));
        args.remove(at);
    }
    if args.len() != 2 {
        eprintln!(
            "usage: metaclaw-aperture-tiles-worker REQUEST.json NEW_OUTPUT_DIRECTORY [--ptx FILE]"
        );
        std::process::exit(2);
    }
    let request = PathBuf::from(&args[0]);
    let output = PathBuf::from(&args[1]);
    match worker::run_worker(&request, &output, ptx.as_deref(), &mut |line| {
        eprintln!("{line}")
    }) {
        Ok(_) => println!("{}", output.join("result.json").display()),
        Err(e) => {
            eprintln!("metaclaw-aperture-tiles-worker: {}", e.message);
            std::process::exit(e.exit_code);
        }
    }
}
