//! Free bridge: the shared host owns authentication, origin binding and polling.
use crate::whole_device_service::{Result, Service};
use serde_json::{Value, json};
pub fn dispatch(
    service: Option<&mut Service>,
    external_busy: bool,
    path: &str,
    post: bool,
    request: Value,
) -> Result<Value> {
    let tail = path
        .strip_prefix("/api/antenna/live/workspace/reduced/")
        .ok_or("unsupported reduced route")?;
    let Some(service) = service else {
        if tail == "families" && !post {
            return Ok(
                json!({"schema":"metaclaw.harp-whole-device-families/1","families":[],"available":false,"reason":"No original reduced-family owner configured"}),
            );
        }
        return Err("whole-device reduced service unavailable".into());
    };
    if tail == "evaluations" && post && external_busy {
        return Err("another antenna/discovery owner is active".into());
    }
    service.dispatch(tail, post, request)
}
