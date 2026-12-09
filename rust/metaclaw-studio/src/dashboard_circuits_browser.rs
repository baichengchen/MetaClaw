//! Explicit paired-runtime circuit settings; no picker, scan or native startup.
use super::*;
use crate::dashboard_circuits as circuits;

pub(super) fn input(app: Shared, target: &Element, value: String) -> Result<()> {
    let field = target
        .get_attribute("data-circuit-field")
        .ok_or("Circuit input identity absent")?;
    let value = if field.ends_with(".enabled") {
        target
            .dyn_ref::<HtmlInputElement>()
            .ok_or("Circuit checkbox absent")?
            .checked()
            .to_string()
    } else {
        value
    };
    let mut a = app.borrow_mut();
    if a.busy {
        return Err("Wait for the pending runtime request".into());
    }
    a.dashboard_circuits.input(&field, value)?;
    // A toggle changes the enabled inputs. Text editing keeps cursor/focus.
    if field.ends_with(".enabled") {
        a.render();
    }
    Ok(())
}

pub(super) fn start(app: Shared, action: &str) -> Result<()> {
    if app.borrow().busy {
        return Err("Wait for the pending runtime request".into());
    }
    let action = action
        .strip_prefix("dashboard-circuits-")
        .ok_or("Circuit action absent")?
        .to_string();
    if action == "revert" {
        let mut a = app.borrow_mut();
        a.dashboard_circuits.revert()?;
        a.error = false;
        a.message =
            "Restored the last observed circuit settings. Nothing was saved or started.".into();
        a.render();
        return Ok(());
    }
    let c = connection()?;
    let same_owner = app
        .borrow()
        .dashboard_circuits
        .connection
        .as_ref()
        .is_some_and(|(base, token)| *base == c.base && *token == c.token);
    if !same_owner && action != "refresh" {
        return Err("The runtime or pairing changed. Read its circuit settings before validating or saving.".into());
    }
    if !same_owner && app.borrow().dashboard_circuits.dirty {
        return Err("Unsaved circuit edits belong to the earlier connection. Revert them before reading another runtime.".into());
    }
    let request = if action == "refresh" {
        None
    } else {
        Some(app.borrow().dashboard_circuits.request(&action)?)
    };
    {
        let mut a = app.borrow_mut();
        a.busy = true;
        a.error = false;
        a.message =
            "Checking the selected runtime’s circuit configuration. No solver is being started."
                .into();
    }
    spawn_local(async move {
        let result: Result<String> = async {
            let path = request.as_ref().and_then(|v| v["path"].as_str()).unwrap_or(circuits::API);
            let reply = api(path, request.as_ref().map(|v| &v["body"])).await.map_err(|e| e.message)?;
            current(&c)?;
            let mut a = app.borrow_mut();
            match action.as_str() {
                "refresh" => {
                    a.dashboard_circuits.observe(reply)?;
                    a.dashboard_circuits.connection = Some((c.base.clone(),c.token.clone()));
                    Ok("Circuit settings read. Unsaved form edits were preserved.".to_string())
                }
                "validate" => {
                    let submitted = &request.as_ref().ok_or("Circuit request missing")?["body"];
                    let valid = reply["valid"] == true;
                    a.dashboard_circuits.validation(reply, submitted)?;
                    Ok(if valid {"Configuration and file checks passed. Nothing was saved or executed."}else{"Configuration check found issues; see the separate service messages. Nothing was saved or executed."}.into())
                }
                "save" => {
                    let submitted = &request.as_ref().ok_or("Circuit request missing")?["body"];
                    a.dashboard_circuits.saved(reply, submitted)?;
                    Ok("Circuit configuration saved. Restart MetaClaw Runtime to apply it, then use the circuit workspace’s readiness checks. No solver was started.".into())
                }
                _ => Err("Unknown circuit operation".into()),
            }
        }.await;
        let mut a = app.borrow_mut();
        a.busy = false;
        match result {
            Ok(message) => {
                a.error = false;
                a.message = message;
            }
            Err(error) => {
                a.error = true;
                a.message = format!(
                    "Circuit settings were not confirmed: {error}. The draft is retained; read settings before repeating an uncertain save."
                );
            }
        }
        a.render();
    });
    Ok(())
}
