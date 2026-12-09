use super::*;
pub(super) fn run(dir: &Path, mut j: Value, budget: u64) -> Result<()> {
    let start = Instant::now();
    let cancelled =
        || dir.join("cancel.json").exists() || start.elapsed() >= Duration::from_secs(budget);
    let run = j["run_id"].as_str().ok_or("Sweep owner absent")?.to_owned();
    let outcome = (|| -> Result<()> {
        let total = j["frequencies_hz"]
            .as_array()
            .ok_or("Frequencies missing")?
            .len();
        let completed = j["samples"].as_array().ok_or("Samples missing")?.len();
        // A completed point is published before progress. Recover exactly that
        // contiguous durable prefix after an interrupted status publication.
        for (index, p) in sweep::durable_points(dir, &j)?
            .into_iter()
            .enumerate()
            .skip(completed)
        {
            sweep::absorb(&mut j, &p, index)?;
        }
        for index in j["samples"].as_array().unwrap().len()..total {
            if cancelled() {
                return Err("cancelled".into());
            }
            j["status"] = json!("running");
            j["phase"] = json!("solving");
            j["current_point_index"] = json!(index);
            j["current_frequency_hz"] = j["frequencies_hz"][index].clone();
            j["worker_active"] = json!(true);
            j["updated_at"] = json!(now()?);
            store::save(
                &dir.join("progress.json"),
                &j,
                dir.join("progress.json").exists(),
            )?;
            let begin = Instant::now();
            let raw = metaclaw_rfdesign::flexible_wire::sweep::solve_port(
                j["curvature_m_inv"].as_f64().unwrap(),
                j["frequencies_hz"][index].as_f64().unwrap(),
                &cancelled,
            )
            .map_err(|e| e.to_string())?;
            if cancelled() {
                return Err("cancelled".into());
            }
            let sample = sweep::sample(&j, index, &raw, begin.elapsed().as_secs_f64())?;
            let point = sweep::point(&j, &sample, &run);
            sweep::validate_point(&point, &j, index)?;
            store::save(&dir.join(format!("point-{index:02}.json")), &point, false)?;
            sweep::absorb(&mut j, &point, index)?;
            j["updated_at"] = json!(now()?);
            store::save(&dir.join("progress.json"), &j, true)?;
        }
        Ok(())
    })();
    let failed = outcome.is_err() && !cancelled();
    j["status"] = json!(if outcome.is_ok() {
        "success"
    } else if cancelled() {
        "cancelled"
    } else {
        "error"
    });
    j["phase"] = json!(if outcome.is_ok() {
        "complete"
    } else if cancelled() {
        "cancelled"
    } else {
        "error"
    });
    j["error"] = json!(outcome.err());
    j["worker_active"] = json!(false);
    j["current_point_index"] = Value::Null;
    j["current_frequency_hz"] = Value::Null;
    j["updated_at"] = json!(now()?);
    j["worker_elapsed_s"] = json!(start.elapsed().as_secs_f64());
    sweep::validate_job(&j)?;
    store::save(&dir.join("terminal.json"), &j, false)?;
    if failed {
        Err("Frequency attempt failed; see owned terminal.json".into())
    } else {
        Ok(())
    }
}
