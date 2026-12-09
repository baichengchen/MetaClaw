//! Explicit wave-scene runner: REQUEST.json PTX OUTPUT_DIRECTORY.
use metaclaw_harp::wave_port::scene::WaveScenePlan;
use std::sync::atomic::AtomicBool;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let prepare = args.len() == 2 && args[1] == "--prepare";
    if args.len() != 3 && !prepare {
        return Err(
            "Usage: wave_port_scene REQUEST.json PTX OUTPUT_DIRECTORY, or REQUEST.json --prepare"
                .into(),
        );
    }
    let request: serde_json::Value = serde_json::from_slice(&std::fs::read(&args[0])?)?;
    let started = std::time::Instant::now();
    let plan = WaveScenePlan::from_request(
        &request["scene"],
        request.get("candidate"),
        &request["settings"],
    )?;
    let preparation_s = started.elapsed().as_secs_f64();
    if prepare {
        println!(
            "{}",
            serde_json::json!({"steps":plan.steps,"dt_s":plan.dt_s,"excitations":plan.sources.len(),"record_channels":plan.record.channels.len(),"record_bytes":8*plan.record.record_words(plan.steps)?,"modes":plan.modal_metadata,"preparation_s":preparation_s})
        );
        return Ok(());
    }
    let ptx = std::fs::read_to_string(&args[1])?;
    std::fs::create_dir(&args[2])?;
    std::fs::write(
        std::path::Path::new(&args[2]).join("case.json"),
        serde_json::to_vec_pretty(&request)?,
    )?;
    let deadline = started + std::time::Duration::from_secs_f64(plan.seconds);
    let mut output = metaclaw_cuda::wave_port::run_until(
        &plan,
        &ptx,
        0,
        &AtomicBool::new(false),
        deadline,
        plan.device_cap_bytes,
        &mut 0,
    )?;
    output.result["preparation_s"] = serde_json::json!(preparation_s);
    std::fs::write(
        std::path::Path::new(&args[2]).join("RESULT.json"),
        serde_json::to_vec_pretty(&output.result)?,
    )?;
    println!("{}", output.result);
    Ok(())
}
