//! Shared admission/dispatch for the two original distant-lens protocols.
//! The selected physical experiment remains explicit in the scene and result.
use crate::{
    distant_result::{Complete, Result},
    planar_result::EvaluationIdentity,
};
use serde_json::Value;
pub const OPERATIONS: [&str; 4] = ["collimation", "qualification", "observe", "array_control"];
pub fn estimate(scene: &Value) -> Result<Value> {
    if scene["distant_focus"]["operation"] == "collimation" {
        crate::distant_collimation::estimate(scene)
    } else {
        crate::distant_focus_cases::estimate(scene)
    }
}
pub fn run(
    scene: &Value,
    identity: EvaluationIdentity<'_>,
    bytes: usize,
    check: &mut dyn FnMut() -> Result<()>,
    progress: &mut dyn FnMut(Value) -> Result<()>,
) -> Result<Complete> {
    if scene["distant_focus"]["operation"] == "collimation" {
        crate::distant_collimation::run(scene, identity, bytes, check, progress)
    } else {
        crate::distant_focus::run(scene, identity, bytes, check, progress)
    }
}
