// Flexible physical views and retained native records. Original stores are read-only.
use super::*;
use crate::flexible::{self as flex, Model, Session};
mod legacy {
    include!("flexible_storage.rs");
}
mod harp_remote {
    include!("flexible_harp_browser.rs");
}
mod native_remote {
    include!("flexible_native_browser.rs");
}
mod sweep_remote {
    include!("flexible_sweep_browser.rs");
}
fn index(model: Model) -> usize {
    if model == Model::Printed { 0 } else { 1 }
}
fn key(model: Model) -> &'static str {
    if model == Model::Printed {
        "flexible-printed"
    } else {
        "flexible-wire"
    }
}
pub(super) fn render(a: &App) -> String {
    flex::view::render(
        &a.flexible,
        &a.flexible_document,
        a.flexible_store.error.as_deref().unwrap_or(&a.message),
        a.error || a.flexible_store.error.is_some(),
        a.flexible_busy
            || a.flexible_store.active
            || a.flexible_store.blocked
            || !a.flexible_store.loaded,
    )
}
pub(super) fn load(app: Shared) {
    spawn_local(async move {
        let result = load_inner(&app).await;
        let mut a = app.borrow_mut();
        if let Err(e) = result {
            a.flexible_store.blocked = true;
            a.flexible_store.error = Some(format!(
                "Flexible saved workspace refused: {e}. Original storage retained."
            ));
        }
        a.flexible_store.loaded = true;
        let _ = a.root.set_attribute("data-flexible-loaded", "true");
        if a.page == "flexible" {
            a.render();
        }
    });
}
async fn load_inner(app: &Shared) -> Result<()> {
    let meta = crate::browser_storage::read_for(flex::STORAGE).await?;
    let mut session = match &meta {
        Some(raw) => Session::restore(raw)?,
        None => Session::default(),
    };
    app.borrow_mut().flexible_store.saved = meta.clone();
    if meta.is_none()
        && let Some(storage) = window()
            .local_storage()
            .map_err(|_| "Browser preferences unavailable")?
    {
        if storage
            .get_item("metahz.flexible-model.v1")
            .ok()
            .flatten()
            .as_deref()
            == Some("wire")
        {
            session.model = Model::Wire;
        }
        if storage
            .get_item("metahz.flexible-antenna.solver.v1")
            .ok()
            .flatten()
            .as_deref()
            == Some("native")
        {
            session.solver = "native".into();
        }
    }
    let selected = session.model;
    for model in [Model::Printed, Model::Wire] {
        let raw = crate::browser_storage::read_for(key(model)).await?;
        app.borrow_mut().flexible_records[index(model)].saved = raw.clone();
        let incoming = if let Some(raw) = raw {
            Some(serde_json::from_str::<Value>(&raw).map_err(|e| e.to_string())?)
        } else {
            legacy::read(model).await?
        };
        if let Some(value) = incoming {
            let display = if model == Model::Printed {
                session.printed.display.clone()
            } else {
                session.wire.display.clone()
            };
            session.model = model;
            session.open(value)?;
            if meta.is_some() {
                session.work_mut().display = display;
            }
            if app.borrow().flexible_records[index(model)].saved.is_none() {
                let raw = serde_json::to_string(
                    session
                        .work()
                        .saved
                        .as_ref()
                        .ok_or("Imported native record missing")?,
                )
                .map_err(|e| e.to_string())?;
                crate::browser_storage::write_for(key(model), None, raw.clone()).await?;
                app.borrow_mut().flexible_records[index(model)].saved = Some(raw);
            }
        }
        app.borrow_mut().flexible_records[index(model)].loaded = true;
    }
    session.model = selected;
    session.refresh()?;
    app.borrow_mut().flexible = session;
    sweep_remote::load_legacy(app).await?;
    Ok(())
}
pub(super) fn input(app: Shared, target: &Element, value: String) -> Result<()> {
    let key = target
        .get_attribute("data-flexible-input")
        .ok_or("Flexible input missing")?;
    if key.starts_with("sweep-") {
        return sweep_remote::input(app, key, value);
    }
    {
        let mut a = app.borrow_mut();
        if key == "document" {
            a.flexible_document = value;
            return Ok(());
        }
        if a.flexible_busy || a.flexible_store.blocked || !a.flexible_store.loaded {
            return Err("Flexible storage is busy or unresolved; current draft retained".into());
        }
        let s = &mut a.flexible;
        s.play_mode.clear();
        s.play_epoch = s.play_epoch.wrapping_add(1);
        match key.as_str() {
            "model" => s.model = Model::parse(&json!(value))?,
            "solver" => {
                if !["harp_v1", "native"].contains(&value.as_str()) {
                    return Err("Unknown Flexible solver".into());
                }
                s.solver = value;
            }
            "field" => {
                if !["e", "h"].contains(&value.as_str()) {
                    return Err("Choose E or H".into());
                }
                s.work_mut().display.field = value;
            }
            "current-layer" => {
                if !["conductor", "electric", "magnetic"].contains(&value.as_str())
                    || s.model == Model::Wire && value != "conductor"
                {
                    return Err("Unavailable current layer".into());
                }
                s.work_mut().display.current_layer = value;
            }
            "position" => {
                let n = value
                    .parse::<usize>()
                    .map_err(|_| "Playback entry must be an integer")?;
                if n >= 61 {
                    return Err("Playback entry must be 0 to 60".into());
                }
                s.work_mut().display.position = n;
            }
            "phase" => {
                let n = value.parse::<f64>().map_err(|_| "Phase must be finite")?;
                if !(0.0..=360.).contains(&n) {
                    return Err("Phase must be 0 to 360 degrees".into());
                }
                s.work_mut().display.phase = n;
            }
            "x-index" | "z-index" => {
                let n = value
                    .parse::<usize>()
                    .map_err(|_| "Grid index must be an integer")?;
                if n >= 129 {
                    return Err("Grid index must be 0 to 128".into());
                }
                if key == "x-index" {
                    s.x_index = n;
                } else {
                    s.z_index = n;
                }
            }
            "instantaneous" | "show-fields" | "show-mesh" | "show-currents" => {
                let n = match value.as_str() {
                    "true" => true,
                    "false" => false,
                    _ => return Err("Invalid display switch".into()),
                };
                let d = &mut s.work_mut().display;
                match key.as_str() {
                    "instantaneous" => d.instantaneous = n,
                    "show-fields" => d.show_fields = n,
                    "show-mesh" => d.show_mesh = n,
                    _ => d.show_currents = n,
                }
            }
            _ => return Err("Unknown Flexible input".into()),
        }
        if ["model", "position"].contains(&key.as_str()) {
            s.refresh()?;
        }
        a.render();
    }
    save_display(app);
    Ok(())
}
fn save_display(app: Shared) {
    {
        let mut a = app.borrow_mut();
        a.flexible_store.requested = true;
        if a.flexible_store.active {
            return;
        }
        a.flexible_store.active = true;
        let _ = a.root.set_attribute("data-flexible-saving", "true");
    }
    spawn_local(async move {
        loop {
            let snapshot = {
                let mut a = app.borrow_mut();
                a.flexible_store.requested = false;
                a.flexible
                    .metadata()
                    .map(|raw| (a.flexible_store.saved.clone(), raw))
            };
            let result = match snapshot {
                Ok((prior, raw)) => {
                    crate::browser_storage::write_for(flex::STORAGE, prior, raw.clone())
                        .await
                        .map(|_| raw)
                }
                Err(e) => Err(e),
            };
            let mut a = app.borrow_mut();
            match result {
                Ok(raw) => {
                    a.flexible_store.saved = Some(raw);
                    a.flexible_store.error = None;
                }
                Err(e) => {
                    a.flexible_store.error = Some(format!(
                        "Display changes were not saved: {e}. Recorded arrays remain retained."
                    ));
                    a.flexible_store.requested = false;
                }
            }
            if a.flexible_store.requested {
                continue;
            }
            a.flexible_store.active = false;
            let _ = a.root.set_attribute("data-flexible-saving", "false");
            if a.page == "flexible" && !sweep_remote::editing_input() {
                a.render();
            }
            break;
        }
    });
}
pub(super) fn start(app: Shared, action: String) -> Result<()> {
    if action.starts_with("flexible-sweep-") {
        return sweep_remote::start(app, action);
    }
    if action.starts_with("flexible-native-") {
        return native_remote::start(app, action);
    }
    if action.starts_with("flexible-harp-") {
        return harp_remote::start(app, action);
    }
    if ["flexible-play", "flexible-phase-play"].contains(&action.as_str()) {
        let (epoch, play) = {
            let mut a = app.borrow_mut();
            if a.flexible_busy
                || a.flexible_store.active
                || a.flexible_store.blocked
                || !a.flexible_store.loaded
            {
                return Err("Wait for saved Flexible work".into());
            }
            let s = &mut a.flexible;
            let mode = if action == "flexible-play" {
                "bend"
            } else {
                "phase"
            };
            if s.solver != "native"
                || s.pane != "simulation"
                || s.frame().is_none()
                || mode == "bend"
                    && s.work()
                        .saved
                        .as_ref()
                        .is_none_or(|v| v["frames"].as_array().is_none_or(|a| a.len() != 31))
            {
                return Err("Playback requires the admitted saved states".into());
            }
            s.play_epoch = s.play_epoch.wrapping_add(1);
            if s.play_mode == mode {
                s.play_mode.clear();
            } else {
                s.play_mode = mode.into();
                if mode == "bend" && s.work().display.position == 60 {
                    s.work_mut().display.position = 0;
                    s.refresh()?;
                }
            }
            let out = (s.play_epoch, !s.play_mode.is_empty());
            a.render();
            out
        };
        if play {
            tick(app, epoch)?;
        } else {
            save_display(app);
        }
        return Ok(());
    }
    {
        let a = app.borrow();
        if a.flexible_busy
            || a.flexible_store.active
            || a.flexible_store.blocked
            || !a.flexible_store.loaded
        {
            return Err("Flexible operation is blocked until storage resolves".into());
        }
    }
    if action == "flexible-import" {
        if app.borrow().flexible.native_busy() {
            return Err(
                "Resolve active or uncertain native ownership before importing another record"
                    .into(),
            );
        }
        app.borrow_mut().flexible_busy = true;
        spawn_local(async move {
            let result = import(&app).await;
            let mut a = app.borrow_mut();
            a.flexible_busy = false;
            match result {
                Ok(()) => {
                    a.message = "Saved native project reopened. No solve was started.".into();
                    a.error = false;
                }
                Err(e) => {
                    a.message = e;
                    a.error = true;
                }
            }
            a.render();
        });
        return Ok(());
    }
    let mut a = app.borrow_mut();
    let s = &mut a.flexible;
    s.play_mode.clear();
    s.play_epoch = s.play_epoch.wrapping_add(1);
    match action.as_str() {
        "flexible-model" => s.pane = "model".into(),
        "flexible-simulation" => s.pane = "simulation".into(),
        "flexible-flat" => {
            s.work_mut().display.position = 0;
            s.refresh()?;
        }
        "flexible-previous" => {
            s.work_mut().display.position = s.work().display.position.saturating_sub(1);
            s.refresh()?;
        }
        "flexible-next" => {
            s.work_mut().display.position = (s.work().display.position + 1).min(60);
            s.refresh()?;
        }
        "flexible-validate" => {
            flex::validate_project(&flex::project(s.model))?;
            a.message="Fixed physical model accepted. No numerical execution or qualification was performed.".into();
        }
        "flexible-export" | "flexible-scene-export" => {
            let (v, name) = match action.as_str() {
                "flexible-export" => (s.export()?, "flexible-project.yaml"),
                "flexible-scene-export" => (
                    flex::scene::harp_scene(&flex::project(s.model), s.state())?,
                    "flexible-harp-scene.yaml",
                ),
                _ => unreachable!(),
            };
            let raw = metaclaw_contracts::yaml_output::encode_with_nodes(
                &v,
                2 * flex::MAX_DOCUMENT,
                4_500_000,
            )
            .map_err(|e| e.to_string())?;
            a.prepare_download(&raw, name)?;
            a.message = "Exact portable document prepared for download.".into();
        }
        _ => return Err("Unknown Flexible action".into()),
    }
    a.error = false;
    a.render();
    drop(a);
    save_display(app);
    Ok(())
}
fn tick(app: Shared, epoch: u64) -> Result<()> {
    let callback = Closure::once_into_js(move || {
        let result = (|| -> Result<bool> {
            let mut a = app.borrow_mut();
            if a.page != "flexible"
                || a.flexible.play_epoch != epoch
                || a.flexible.play_mode.is_empty()
            {
                return Ok(false);
            }
            let s = &mut a.flexible;
            if s.play_mode == "bend" {
                if s.work().display.position == 60 {
                    s.play_mode.clear();
                    return Ok(false);
                }
                s.work_mut().display.position += 1;
                s.refresh()?;
            } else {
                s.work_mut().display.phase = (s.work().display.phase + 15.) % 360.;
            }
            a.render();
            Ok(true)
        })();
        match result {
            Ok(true) => {
                if let Err(e) = tick(app.clone(), epoch) {
                    let mut a = app.borrow_mut();
                    a.flexible.play_mode.clear();
                    a.message = e;
                    a.error = true;
                    a.render();
                }
            }
            Ok(false) => {
                // An older animation callback must not start a persistence
                // transaction after an explicit edit or replacement import.
                if app.borrow().flexible.play_epoch == epoch {
                    save_display(app);
                }
            }
            Err(e) => {
                let mut a = app.borrow_mut();
                a.flexible.play_mode.clear();
                a.message = e;
                a.error = true;
                a.render();
            }
        }
    });
    window()
        .set_timeout_with_callback_and_timeout_and_arguments_0(callback.unchecked_ref(), 160)
        .map_err(|_| "Could not schedule saved playback")?;
    Ok(())
}
async fn import(app: &Shared) -> Result<()> {
    let (text, model, expected) = {
        let a = app.borrow();
        (
            a.flexible_document.clone(),
            a.flexible.model,
            a.flexible_records[index(a.flexible.model)].saved.clone(),
        )
    };
    if text.len() > flex::MAX_DOCUMENT {
        return Err("Saved project exceeds 128 MiB".into());
    }
    let value: Value = serde_yaml_ng::from_str(&text).map_err(|e| format!("Saved project: {e}"))?;
    let mut admitted = Session {
        model,
        ..Session::default()
    };
    admitted.open(value)?;
    admitted.work_mut().native = app.borrow().flexible.work().native.clone();
    let raw = serde_json::to_string(
        admitted
            .work()
            .saved
            .as_ref()
            .ok_or("Imported record missing")?,
    )
    .map_err(|e| e.to_string())?;
    crate::browser_storage::write_for(key(model), expected, raw.clone()).await?;
    let mut a = app.borrow_mut();
    a.flexible_records[index(model)].saved = Some(raw);
    if model == Model::Printed {
        a.flexible.printed = admitted.printed;
    } else {
        a.flexible.wire = admitted.wire;
    }
    a.flexible.refresh()?;
    a.flexible_document.clear();
    drop(a);
    save_display(app.clone());
    Ok(())
}
