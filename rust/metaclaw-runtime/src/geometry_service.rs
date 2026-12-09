//! Geometry draft service: owns the Python geometry worker
//! (`python -m metaclaw_core.geometry.assistant_worker --root <dir>`) and
//! hosts the assistant loop for a geometry draft.
//!
//! The process owner, JSON-lines transport, start and restart bounds,
//! capabilities admission and the assistant routes are the board service's
//! (`board_service::Service` with the `GEOMETRY` kind): the same interpreter
//! resolution, environment withholding, working directory (`--root`) and
//! framing. Differences from the board kind: route prefix `/api/geometry/`
//! and collection `models`, ready schema `metaclaw.geometry-worker/1`, no
//! required dependency flags, no board state note, and no start on the first
//! host tick (the worker starts on its first request).
//!
//! Worker routes pass through unchanged (`capabilities`, `models`,
//! `models/{id}`, `models/{id}/undo`, `models/{id}/assistant-tools`,
//! `models/{id}/assistant-call`, and SOL-004's
//! `POST models/{id}/lower-to-harp-scene`, which calls
//! `metaclaw_core.geometry.scene_lowering.lower_draft` in the worker and
//! answers a HARP scene request with status `prepared_not_started`; the host
//! starts nothing and the worker's 400/404/503 refusals pass through). The
//! `lower_to_harp_scene` assistant tool is the worker's 19th tool, reached
//! through `assistant-call` like every other tool. The host owns
//! `/api/geometry/assistant/capabilities` and
//! `/api/geometry/models/{id}/assistant[/jobs[/{job}[/cancel]]]`.
use crate::board_service::{Kind, Service, assistant};

pub(crate) mod installed;

pub use crate::board_service::Config;
pub const PREFIX: &str = "/api/geometry/";
pub const SCHEMA: &str = "metaclaw.geometry-worker/1";
pub const MODULE: &str = "metaclaw_core.geometry.assistant_worker";
/// The "reason" of a 503 after a failed start.
pub(crate) const START_FAILURE_REASON: &str =
    "see worker.stderr.log in the geometry service's data folder";
/// The "reason" when the runtime has no geometry binding.
pub(crate) const NO_BINDING_REASON: &str =
    "geometry_profile is not set in this runtime's configuration";

pub(crate) const GEOMETRY: Kind = Kind {
    scope: assistant::GEOMETRY,
    module: MODULE,
    schema: SCHEMA,
    principal: "desktop:geometry",
    event: "geometry_worker",
    dependencies: &[],
    start_failure_reason: START_FAILURE_REASON,
    no_binding_reason: NO_BINDING_REASON,
    early_start: false,
};

/// A geometry service for this host executable; `None` leaves it unbound
/// (every request then answers 503 with `NO_BINDING_REASON`).
pub fn new(config: Option<Config>) -> Service {
    let executable = std::env::current_exe().ok();
    Service::for_kind(&GEOMETRY, config, executable.as_deref())
}

/// Host-owned geometry assistant routes; the worker's `assistant-tools` and
/// `assistant-call` still pass through.
pub fn owns_assistant(path: &str) -> bool {
    assistant::route_in(&assistant::GEOMETRY, path).is_some()
}

/// Whether this geometry assistant route reads the model choice
/// (capabilities and submit).
pub fn assistant_uses_models(method: &str, path: &str) -> bool {
    assistant::uses_models_in(&assistant::GEOMETRY, method, path)
}

#[cfg(test)]
mod tests;
