//! Thin JSON command adapter. Native executable/module configuration belongs to
//! the operator's environment, never to model-authored request JSON.
use metaclaw_contracts::ApiError;
use metaclaw_runtime::rfic_service::designer::{ActorMode, Config, NativeAdapterConfig, Service};
use serde::Deserialize;
use serde_json::{Value, json};
use std::path::{Component, Path, PathBuf};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Command {
    schema: String,
    root: PathBuf,
    action: String,
    project_id: Option<String>,
    request: Option<Value>,
}
fn read(path: &Path) -> Result<Value, ApiError> {
    let absolute = if path.is_absolute() {
        path.to_owned()
    } else {
        std::env::current_dir()
            .map_err(|e| ApiError::invalid(e.to_string()))?
            .join(path)
    };
    metaclaw_runtime::rfic_service::designer::read_document(&absolute).map_err(ApiError::invalid)
}
fn native_config() -> Result<NativeAdapterConfig, ApiError> {
    let path = std::env::var_os("METACLAW_DESIGNER_CONFIG")
        .map(PathBuf::from).ok_or_else(|| ApiError::invalid(
            "Native sync requires the operator's METACLAW_DESIGNER_CONFIG; request JSON cannot configure an executor"))?;
    if !path.is_absolute() {
        return Err(ApiError::invalid(
            "METACLAW_DESIGNER_CONFIG must be absolute",
        ));
    }
    Ok(serde_json::from_value(read(&path)?)?)
}
fn actor_mode() -> Result<ActorMode, ApiError> {
    match std::env::var("METACLAW_DESIGNER_ACTOR") {
        Err(std::env::VarError::NotPresent) => Ok(ActorMode::Operator),
        Ok(value) if value == "operator" || value == "user" => Ok(ActorMode::Operator),
        Ok(value) if value == "agent" => Ok(ActorMode::Agent),
        _ => Err(ApiError::invalid(
            "METACLAW_DESIGNER_ACTOR must be agent or operator",
        )),
    }
}
fn admit_agent_scope(command: &Command, root: &Path, project_id: &str) -> Result<(), ApiError> {
    if !root.is_absolute()
        || root
            .components()
            .any(|part| matches!(part, Component::ParentDir))
        || !command.root.is_absolute()
        || command
            .root
            .components()
            .any(|part| matches!(part, Component::ParentDir))
        || command.root != root
        || project_id.trim().is_empty()
        || project_id.len() > 128
    {
        return Err(ApiError::invalid(
            "Agent command root differs from the launcher's pinned absolute root",
        ));
    }
    if command.action == "list" {
        return Err(ApiError::invalid(
            "Agent mode does not enumerate other projects; use the pinned project",
        ));
    }
    if matches!(command.action.as_str(), "import" | "import_native") {
        return Err(ApiError::invalid(
            "The operator must first admit the base HFSS project and editable bounds; agent mode cannot import",
        ));
    }
    let selected = command.project_id.as_deref();
    if command.action != "capabilities" && selected != Some(project_id) {
        return Err(ApiError::invalid(
            "Agent command project differs from the launcher's pinned project",
        ));
    }
    Ok(())
}
fn trusted_agent_scope(command: &Command) -> Result<(), ApiError> {
    let root = std::env::var_os("METACLAW_DESIGNER_ROOT")
        .map(PathBuf::from)
        .ok_or_else(|| ApiError::invalid("Agent mode requires trusted METACLAW_DESIGNER_ROOT"))?;
    let project = std::env::var("METACLAW_DESIGNER_PROJECT")
        .map_err(|_| ApiError::invalid("Agent mode requires trusted METACLAW_DESIGNER_PROJECT"))?;
    admit_agent_scope(command, &root, &project)
}
pub fn execute(path: &Path) -> Result<Value, ApiError> {
    let command: Command = serde_json::from_value(read(path)?)?;
    if command.schema != "metaclaw.designer.command/1" {
        return Err(ApiError::invalid("Unsupported designer command schema"));
    }
    let no_fields = matches!(command.action.as_str(), "capabilities" | "list");
    let id_only = matches!(command.action.as_str(), "get" | "history");
    let import = matches!(command.action.as_str(), "import" | "import_native");
    let edit = matches!(
        command.action.as_str(),
        "context"
            | "intent_preview"
            | "transact"
            | "transact_preview"
            | "undo_preview"
            | "undo_commit"
            | "native_sync"
            | "native_reconcile"
    );
    if (!no_fields && !id_only && !import && !edit)
        || (no_fields && (command.project_id.is_some() || command.request.is_some()))
        || (id_only && (command.project_id.is_none() || command.request.is_some()))
        || (import && (command.project_id.is_some() || command.request.is_none()))
        || (edit && (command.project_id.is_none() || command.request.is_none()))
    {
        return Err(ApiError::invalid(
            "Designer action has missing, extraneous or unsupported fields",
        ));
    }
    let actor = actor_mode()?;
    if actor == ActorMode::Agent {
        trusted_agent_scope(&command)?;
    }
    let mut service = Service::open_with_actor(Config { root: command.root }, actor)
        .map_err(ApiError::invalid)?;
    let id = command.project_id.as_deref().unwrap_or_default();
    let request = command.request.as_ref().unwrap_or(&Value::Null);
    let result = match command.action.as_str() {
        "capabilities" => Ok(service.capabilities()),
        "list" => service.list(),
        "import" => service.import(request),
        "import_native" => native_config()
            .map_err(|e| e.to_string())
            .and_then(|config| service.import_native(request, &config)),
        "get" => service.get(id),
        "history" => service.history(id),
        "context" => service.context(id, request),
        "intent_preview" => service.preview_intent(id, request),
        "transact_preview" => service.preview_transaction(id, request),
        "transact" => service.transact(id, request),
        "undo_preview" => service.preview_undo(id, request),
        "undo_commit" => service.commit_undo(id, request),
        "native_sync" => native_config()
            .map_err(|e| e.to_string())
            .and_then(|config| service.native_sync(id, request, &config)),
        "native_reconcile" => service.native_reconcile(id, request),
        _ => unreachable!("action already admitted"),
    };
    let close = service.close().map_err(ApiError::invalid)?;
    match result {
        Ok(result) => Ok(
            json!({"schema":"metaclaw.designer.command-result/1","action":command.action,
            "result":result,"owner_close":close}),
        ),
        Err(error) => Err(ApiError::invalid(error)),
    }
}

/// The desktop demo uses the production Studio server, including its pairing,
/// origin checks and static-export roster. It does not create a second HTTP
/// implementation or eagerly launch an antenna/GPU worker.
pub fn serve(path: &Path) -> Result<(), ApiError> {
    let config: metaclaw_runtime::studio_service::Config = serde_json::from_value(read(path)?)?;
    if config.designer_profile.is_none() || !config.defer_antenna_start {
        return Err(ApiError::invalid(
            "designer-serve requires a trusted designer_profile and defer_antenna_start=true",
        ));
    }
    metaclaw_runtime::studio_service::serve(config).map_err(|e| ApiError::invalid(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn agent_scope_refuses_wrong_roots_projects_imports_and_enumeration_before_open() {
        let root = std::env::current_dir()
            .unwrap()
            .join("agent-scope-software-fixture");
        let mut command = Command {
            schema: "metaclaw.designer.command/1".into(),
            root: root.clone(),
            action: "get".into(),
            project_id: Some("allowed".into()),
            request: None,
        };
        admit_agent_scope(&command, &root, "allowed").unwrap();
        assert!(admit_agent_scope(&command, &root, "other").is_err());
        assert!(admit_agent_scope(&command, &root.join("other"), "allowed").is_err());
        command.action = "import_native".into();
        command.project_id = None;
        command.request = Some(json!({"project_id":"other"}));
        assert!(admit_agent_scope(&command, &root, "allowed").is_err());
        command.request = Some(json!({"project_id":"allowed"}));
        assert!(admit_agent_scope(&command, &root, "allowed").is_err());
        command.action = "import".into();
        assert!(admit_agent_scope(&command, &root, "allowed").is_err());
        command.action = "list".into();
        assert!(admit_agent_scope(&command, &root, "allowed").is_err());
        command.action = "capabilities".into();
        command.root = root.join("..");
        assert!(admit_agent_scope(&command, &root, "allowed").is_err());
        assert!(!root.exists());
    }
}
