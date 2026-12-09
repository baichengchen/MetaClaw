//! Single owned CPU attempt. Public frames are admitted before durable publication.
use super::*;
mod frequency;
pub fn main(args: &[String]) -> Result<()> {
    if args.len() != 2 || args[0] != "--run-dir" {
        return Err("Expected --run-dir ABSOLUTE_OWNED_DIRECTORY".into());
    }
    let dir = PathBuf::from(&args[1]);
    store::safe(&dir)?;
    if !dir.is_absolute() || !dir.is_dir() {
        return Err("Run directory missing".into());
    }
    let input = store::input(&dir.join("input.json"))?;
    let mut j = input["job"].clone();
    let run = j["run_id"].as_str().ok_or("Run missing")?.to_owned();
    validate_job(&j, &run)?;
    if input["schema"] != "metaclaw.flexible-worker-input/1"
        || dir.file_name().and_then(|s| s.to_str()) != Some(&run)
        || (contract::validate_project(&j["project"])? == Model::Printed
            && !cfg!(all(windows, feature = "flexible-printed")))
    {
        return Err("Worker input owner or supported model differs".into());
    }
    let budget = input["max_seconds"]
        .as_u64()
        .filter(|n| (1..=3600).contains(n))
        .ok_or("Worker budget invalid")?;
    if j["operation"] == "sweep" {
        return frequency::run(&dir, j, budget);
    }
    let start = Instant::now();
    let cancelled =
        || dir.join("cancel.json").exists() || start.elapsed() >= Duration::from_secs(budget);
    let outcome = (|| -> Result<()> {
        let points = points();
        for n in order(j["operation"].as_str().ok_or("Operation absent")?) {
            if j["completed_states"]
                .as_array()
                .is_some_and(|s| s.contains(&json!(n)))
            {
                let f = store::json(&dir.join(format!("frame-{n:02}.json")), store::FRAME)?;
                contract::frame::admit(&f, &j["project"], n, Some(&run))?;
                continue;
            }
            if cancelled() {
                return Err("cancelled".into());
            }
            j["status"] = json!("running");
            j["phase"] = json!("solving");
            j["current_state"] = json!(n);
            j["worker_active"] = json!(true);
            j["updated_at"] = json!(now()?);
            store::save(
                &dir.join("progress.json"),
                &j,
                dir.join("progress.json").exists(),
            )?;
            let f = if contract::validate_project(&j["project"])? == Model::Wire {
                let config = metaclaw_rfdesign::flexible_wire::Config {
                    curvature_m_inv: contract::curvature(n)?,
                    ..Default::default()
                };
                let result = metaclaw_rfdesign::flexible_wire::solve(&config, &points, &cancelled)
                    .map_err(|e| e.to_string())?;
                frame::pack(&result, &j["project"], &run, n, peak_rss()?)?
            } else {
                #[cfg(all(windows, feature = "flexible-printed"))]
                {
                    printed_state(&dir, &mut j, n, &input, &cancelled)?
                }
                #[cfg(not(all(windows, feature = "flexible-printed")))]
                {
                    return Err("Printed numerical backend absent".into());
                }
            };
            if cancelled() {
                return Err("cancelled".into());
            }
            store::save(&dir.join(format!("frame-{n:02}.json")), &f, false)?;
            absorb(&mut j, &f)?;
            j["phase"] = json!("state_complete");
            j["updated_at"] = json!(now()?);
            store::save(&dir.join("progress.json"), &j, true)?;
        }
        Ok(())
    })();
    let cleanup_failed = outcome
        .as_ref()
        .err()
        .is_some_and(|e| e.contains("cleanup remains unverified"));
    let failed = outcome.is_err() && (!cancelled() || cleanup_failed);
    j["status"] = json!(if outcome.is_ok() {
        "success"
    } else if cancelled() && !cleanup_failed {
        "cancelled"
    } else {
        "error"
    });
    j["phase"] = json!(if outcome.is_ok() {
        "complete"
    } else if cancelled() && !cleanup_failed {
        "cancelled"
    } else {
        "failed"
    });
    j["error"] = json!(outcome.err());
    j["worker_active"] = json!(false);
    j["current_state"] = Value::Null;
    j["solver_progress"] = Value::Null;
    j["updated_at"] = json!(now()?);
    j["worker_elapsed_s"] = json!(start.elapsed().as_secs_f64());
    store::save(&dir.join("terminal.json"), &j, false)?;
    if failed {
        Err("Flexible numerical attempt failed; see owned terminal.json".into())
    } else {
        Ok(())
    }
}
#[cfg(all(windows, feature = "flexible-printed"))]
fn printed_state(
    dir: &Path,
    j: &mut Value,
    state: usize,
    input: &Value,
    cancel: &dyn Fn() -> bool,
) -> Result<Value> {
    use metaclaw_rfdesign::flexible_surface::solve;
    let limit = input["memory_limit_bytes"]
        .as_u64()
        .ok_or("Printed process cap missing")?;
    let plan = resources::printed(dir, state, limit)?;
    store::save(&dir.join(format!("resource-{state:02}.json")), &plan, false)?;
    let mut config = solve::original_policy();
    config.geometry.curvature_m_inv = contract::curvature(state)?;
    let token = id(32)?;
    let owner = solve::SpoolOwner {
        root: dir.into(),
        child: format!("spool-{state:02}"),
        identity: json!({"pid":std::process::id(),"token":token,"run_id":j["run_id"],"state_index":state}),
        safety_reserve_bytes: resources::DISK_RESERVE,
    };
    let started = Instant::now();
    let mut last = Instant::now() - Duration::from_secs(5);
    let mut phase = String::new();
    let mut progress = |mut event: Value| -> surface_result::Result<()> {
        event["state_index"] = json!(state);
        contract::workspace::progress(&event, &json!(state))
            .map_err(surface_result::Error::domain)?;
        let next = event["phase"].as_str().unwrap_or("");
        if next != phase || last.elapsed() >= Duration::from_secs(5) {
            phase = next.into();
            last = Instant::now();
            j["solver_progress"] = event;
            j["updated_at"] = json!(now().map_err(surface_result::Error::numerical)?);
            store::save(&dir.join("progress.json"), j, true)
                .map_err(surface_result::Error::numerical)?;
        }
        Ok(())
    };
    let result = solve::solve(
        &config,
        Some(&printed::points()),
        Some(&owner),
        cancel,
        &mut progress,
    )
    .map_err(|e| e.to_string())?;
    if cancel() {
        return Err("cancelled".into());
    }
    printed::pack(
        &result,
        &j["project"],
        j["run_id"].as_str().ok_or("Printed run missing")?,
        state,
        peak_rss()?,
        started,
        cancel,
    )
}
#[cfg(all(windows, feature = "flexible-printed"))]
use metaclaw_rfdesign::flexible_surface as surface_result;
pub(super) fn points() -> Vec<[f64; 3]> {
    let mut out = Vec::with_capacity(16641);
    let dx = (0.045 - (-0.045)) / 128.;
    let dz = (0.035 - (-0.035)) / 128.;
    for z in 0..129 {
        for x in 0..129 {
            out.push([
                if x == 128 {
                    0.045
                } else {
                    -0.045 + x as f64 * dx
                },
                0.,
                if z == 128 {
                    0.035
                } else {
                    -0.035 + z as f64 * dz
                },
            ]);
        }
    }
    out
}
#[cfg(windows)]
fn peak_rss() -> Result<u64> {
    #[repr(C)]
    struct Counters {
        cb: u32,
        faults: u32,
        peak: usize,
        working: usize,
        paged: usize,
        paged_peak: usize,
        nonpaged: usize,
        nonpaged_peak: usize,
        pagefile: usize,
        pagefile_peak: usize,
    }
    #[link(name = "psapi")]
    unsafe extern "system" {
        fn GetProcessMemoryInfo(
            process: *mut std::ffi::c_void,
            counters: *mut Counters,
            size: u32,
        ) -> i32;
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut std::ffi::c_void;
    }
    let mut c = Counters {
        cb: std::mem::size_of::<Counters>() as u32,
        faults: 0,
        peak: 0,
        working: 0,
        paged: 0,
        paged_peak: 0,
        nonpaged: 0,
        nonpaged_peak: 0,
        pagefile: 0,
        pagefile_peak: 0,
    }; // SAFETY: Current-process pseudo handle and initialized exact PROCESS_MEMORY_COUNTERS layout.
    if unsafe {
        GetProcessMemoryInfo(
            GetCurrentProcess(),
            &mut c,
            std::mem::size_of::<Counters>() as u32,
        )
    } == 0
    {
        return Err(std::io::Error::last_os_error().to_string());
    }
    Ok(c.peak as u64)
}
#[cfg(not(windows))]
fn peak_rss() -> Result<u64> {
    Err("Native peak working set owner currently requires Windows".into())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn original_fixed_grid_order_and_endpoints() {
        let p = points();
        assert_eq!(p.len(), 16641);
        assert_eq!(p[0], [-0.045, 0., -0.035]);
        assert_eq!(p[128], [0.045, 0., -0.035]);
        assert_eq!(p[8320], [0., 0., 0.]);
        assert_eq!(p[16640], [0.045, 0., 0.035]);
    }
}
