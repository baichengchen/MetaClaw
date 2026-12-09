// Original Flexible CPU jobs share the paired connection and durable browser store.
use super::*;
use flex::native::{self, Owner};
async fn save_owner(app: &Shared, model: Model, owner: Owner) -> Result<()> {
    owner.validate(model)?;
    let (expected, raw) = {
        let a = app.borrow();
        let mut v: Value =
            serde_json::from_str(&a.flexible.metadata()?).map_err(|e| e.to_string())?;
        v[model.key()]["native"] = serde_json::to_value(&owner).map_err(|e| e.to_string())?;
        (
            a.flexible_store.saved.clone(),
            serde_json::to_string(&v).map_err(|e| e.to_string())?,
        )
    };
    crate::browser_storage::write_for(flex::STORAGE, expected, raw.clone()).await?;
    let mut a = app.borrow_mut();
    if model == Model::Printed {
        a.flexible.printed.native = Some(owner);
    } else {
        a.flexible.wire.native = Some(owner);
    }
    a.flexible_store.saved = Some(raw);
    Ok(())
}
pub(super) fn start(app: Shared, action: String) -> Result<()> {
    let c = connection()?;
    {
        let a = app.borrow();
        if a.busy
            || a.flexible_busy
            || a.flexible_store.active
            || a.flexible_store.blocked
            || !a.flexible_store.loaded
        {
            return Err("Wait for the owned browser or runtime operation".into());
        }
        if a.flexible
            .work()
            .native
            .as_ref()
            .is_some_and(|o| o.base != c.base)
        {
            return Err("Reconnect the original Flexible runtime before reading its jobs".into());
        }
        if [
            "flexible-native-flat",
            "flexible-native-bends",
            "flexible-native-resume",
        ]
        .contains(&action.as_str())
            && (a.flexible.native_busy()
                || a.workspace.active()
                || a.workspace.unknown_submission
                || a.flexible
                    .harp
                    .as_ref()
                    .is_some_and(|w| w.active() || w.unknown_submission))
        {
            return Err(
                "Resolve the active or uncertain calculation before starting another".into(),
            );
        }
    }
    {
        let mut a = app.borrow_mut();
        a.flexible_busy = true;
        a.flexible.play_mode.clear();
        a.flexible.play_epoch = a.flexible.play_epoch.wrapping_add(1);
        a.render();
    }
    spawn_local(async move {
        let result = run(&app, &c, &action).await;
        let mut a = app.borrow_mut();
        a.flexible_busy = false;
        match result {
            Ok(m) => {
                a.message = m;
                a.error = false;
            }
            Err(e) => {
                a.message = e;
                a.error = true;
            }
        }
        a.render();
    });
    Ok(())
}
async fn run(app: &Shared, c: &Connection, action: &str) -> Result<String> {
    let model = app.borrow().flexible.model;
    if action == "flexible-native-catalog" {
        let cap = fetch(c, &format!("{}/catalog", native::API), None)
            .await
            .map_err(|e| e.message)?;
        let owner = if let Some(o) = app.borrow().flexible.work().native.clone() {
            o.check_connection(&c.base, &cap, model)?;
            o
        } else {
            Owner::new(&c.base, &cap, model)?
        };
        save_owner(app, model, owner).await?;
        app.borrow_mut().flexible.native_catalog = Some((c.base.clone(), cap));
        return Ok(
            "Native runtime physical admission and resource limits loaded; no calculation started."
                .into(),
        );
    }
    let mut owner = app
        .borrow()
        .flexible
        .work()
        .native
        .clone()
        .ok_or("Check native runtime first")?;
    if action == "flexible-native-history" {
        let v = fetch(c, &format!("{}/jobs", native::API), None)
            .await
            .map_err(|e| e.message)?;
        if v["namespace_id"] != owner.namespace_id {
            return Err("Saved sequence list belongs to another runtime namespace".into());
        }
        let jobs = v["jobs"]
            .as_array()
            .filter(|v| v.len() <= 10000)
            .ok_or("Invalid native job list")?
            .clone();
        for j in &jobs {
            let model = flex::validate_project(&j["project"])?;
            let mut check = owner.clone();
            check.accept(j.clone(), model, None, false)?;
        }
        app.borrow_mut().flexible.native_history = jobs;
        return Ok("Saved native sequence history read without calculation.".into());
    }
    let current = owner
        .job
        .as_ref()
        .and_then(|j| j["run_id"].as_str())
        .map(str::to_string);
    let mut exact_pending = false;
    let mut expected = None;
    let (tail, body) = match action {
        "flexible-native-flat" | "flexible-native-bends" | "flexible-native-resume" => {
            let (base, cap) = app
                .borrow()
                .flexible
                .native_catalog
                .clone()
                .ok_or("Check exact native runtime admission first")?;
            if base != c.base {
                return Err("Native readiness belongs to another runtime".into());
            }
            let mut bytes = [0u8; 16];
            window()
                .crypto()
                .map_err(|_| "Secure request identity unavailable")?
                .get_random_values_with_u8_array(&mut bytes)
                .map_err(|_| "Secure request identity unavailable")?;
            let id = bytes.iter().map(|v| format!("{v:02x}")).collect();
            let (tail, body) = owner.begin(
                &c.base,
                &cap,
                model,
                id,
                if action == "flexible-native-flat" {
                    "flat"
                } else {
                    "bends"
                },
                action == "flexible-native-resume",
            )?;
            save_owner(app, model, owner.clone()).await?;
            exact_pending = true;
            (tail, Some(body))
        }
        "flexible-native-refresh" => {
            let run = current.ok_or("No owned native run")?;
            expected = Some(run.clone());
            (format!("jobs/{run}"), None)
        }
        "flexible-native-cancel" => {
            if !owner.job.as_ref().is_some_and(native::active) {
                return Err("No active owned native worker".into());
            }
            let run = current.ok_or("No owned native run")?;
            expected = Some(run.clone());
            (format!("jobs/{run}/cancel"), Some(json!({})))
        }
        "flexible-native-recover" => {
            let id = &owner
                .pending
                .as_ref()
                .ok_or("No saved native request")?
                .client_request_id;
            (format!("requests/{id}"), None)
        }
        a if a.starts_with("flexible-native-open-") => {
            if owner.busy() {
                return Err(
                    "Resolve current native ownership before opening another sequence".into(),
                );
            }
            let id = a.strip_prefix("flexible-native-open-").unwrap();
            if id.len() != 12
                || !id
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
            {
                return Err("Invalid native run identity".into());
            }
            expected = Some(id.into());
            (format!("jobs/{id}"), None)
        }
        _ => return Err("Unknown native Flexible operation".into()),
    };
    // Every POST failure keeps the persisted request and uncertainty. GET is the
    // only recovery path, including when an HTTP error followed reservation.
    let response = fetch(c, &format!("{}/{tail}", native::API), body.as_ref())
        .await
        .map_err(|e| e.message)?;
    let message = if action == "flexible-native-recover" {
        owner.recover(response, model)?
    } else {
        owner.accept(response, model, expected.as_deref(), exact_pending)?;
        "Native job read back with exact physical input and owned run.".into()
    };
    save_owner(app, model, owner.clone()).await?;
    if let Some(job) = &owner.job {
        load_frames(app, c, model, job).await?;
    }
    Ok(message)
}
async fn load_frames(app: &Shared, c: &Connection, model: Model, job: &Value) -> Result<()> {
    let states = job["completed_states"]
        .as_array()
        .ok_or("Completed native states absent")?;
    if states.is_empty() {
        return Ok(());
    }
    let (prior, display, expected) = {
        let a = app.borrow();
        (
            a.flexible.work().saved.clone(),
            a.flexible.work().display.clone(),
            a.flexible_records[index(model)].saved.clone(),
        )
    };
    let run = job["run_id"].as_str().ok_or("Native run missing")?;
    let mut frames = Vec::with_capacity(states.len());
    for state in states {
        let i = state
            .as_u64()
            .filter(|i| *i <= 30)
            .ok_or("Invalid completed state")?;
        let existing = prior
            .as_ref()
            .filter(|v| v["job"]["run_id"] == run)
            .and_then(|v| v["frames"].as_array())
            .and_then(|a| a.iter().find(|f| f["state_index"] == i));
        let frame = if let Some(f) = existing {
            f.clone()
        } else {
            fetch(c, &format!("{}/jobs/{run}/frames/{i}", native::API), None)
                .await
                .map_err(|e| e.message)?
        };
        flex::frame::admit(&frame, &flex::project(model), i as usize, Some(run))?;
        frames.push(frame);
    }
    let value = json!({"schema":"metaclaw.flexible-project-file/1","project":flex::project(model),"job":job,"playback":flex::playback(),"display":display,"frames":frames});
    let mut admitted = Session {
        model,
        ..Default::default()
    };
    admitted.open(value)?;
    let raw = serde_json::to_string(
        admitted
            .work()
            .saved
            .as_ref()
            .ok_or("Admitted native record absent")?,
    )
    .map_err(|e| e.to_string())?;
    crate::browser_storage::write_for(key(model), expected, raw.clone()).await?;
    let mut a = app.borrow_mut();
    let owner = a.flexible.work().native.clone();
    admitted.work_mut().native = owner;
    admitted.work_mut().sweep = a.flexible.work().sweep.clone();
    if model == Model::Printed {
        a.flexible.printed = admitted.printed;
    } else {
        a.flexible.wire = admitted.wire;
    }
    a.flexible_records[index(model)].saved = Some(raw);
    a.flexible.refresh()?;
    let owner = a
        .flexible
        .work()
        .native
        .clone()
        .ok_or("Native owner lost during frame admission")?;
    drop(a);
    save_owner(app, model, owner).await
}
