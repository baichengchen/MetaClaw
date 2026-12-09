//! Explicit paired-runtime setup; no file picker or numerical dispatch.
use super::*;
use crate::prepared_family_setup as setup;

pub(super) fn input(app: Shared, value: String) -> Result<()> {
    let mut a = app.borrow_mut();
    if a.busy || a.prepared_busy {
        return Err("Wait for the current family request".into());
    }
    a.prepared_setup.input(value)?;
    // Preserve text focus and selection while typing.
    Ok(())
}
pub(super) fn start(app: Shared, action: &str) -> Result<()> {
    if app.borrow().busy || app.borrow().prepared_busy {
        return Err("Wait for the current family request".into());
    }
    let action = action
        .strip_prefix("prepared-setup-")
        .ok_or("Family setup action missing")?
        .to_string();
    if action == "revert" {
        let mut a = app.borrow_mut();
        a.prepared_setup.revert()?;
        a.error = false;
        a.message =
            "Restored the last observed family settings. Nothing was saved or started.".into();
        a.render();
        return Ok(());
    }
    let c = connection()?;
    app.borrow()
        .prepared_setup
        .guard(&action, &c.base, &c.token)?;
    let submitted = if action == "refresh" {
        None
    } else {
        Some(app.borrow().prepared_setup.request(&action)?)
    };
    {
        let mut a = app.borrow_mut();
        if action == "save" {
            a.prepared_setup
                .begin_save(submitted.as_ref().ok_or("Family save input missing")?)?;
        }
        a.busy = true;
        a.error = false;
        a.message =
            "Checking prepared-family configuration. No numerical work is being started.".into();
        a.render();
    }
    spawn_local(async move {
        let result: Result<String> = async {
            current(&c)?;
            let path = if action == "refresh" { setup::API.to_string() } else { format!("{}/{}",setup::API,action) };
            let reply = api(&path, submitted.as_ref()).await.map_err(|e| e.message)?;
            current(&c)?;
            let mut a = app.borrow_mut();
            match action.as_str() {
                "refresh" => {
                    let recovered = a.prepared_setup.observe(reply,&c.base,&c.token)?;
                    Ok(if recovered {"The saved revision and exact family paths are confirmed. Restart MetaClaw Runtime to apply them."}else{"Family settings read. Unsaved edits retain their original revision."}.into())
                }
                "validate" => {
                    let valid = reply["valid"] == true;
                    a.prepared_setup.validation(reply,submitted.as_ref().ok_or("Family validation input missing")?)?;
                    Ok(if valid {"Family paths passed structural checks. Save explicitly, then restart the runtime to apply."}else{"Family checks found an issue. The draft is retained; review the details below."}.into())
                }
                "save" => {
                    a.prepared_setup.saved(reply,submitted.as_ref().ok_or("Family save input missing")?)?;
                    Ok("Family configuration saved. Restart MetaClaw Runtime, then refresh the family catalog. No solve was started.".into())
                }
                _ => Err("Unknown family setup action".into()),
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
                    "Family configuration was not confirmed: {error}. Your text is retained."
                );
            }
        }
        a.render();
    });
    Ok(())
}
