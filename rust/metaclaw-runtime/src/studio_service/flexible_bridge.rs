//! Authenticated single browser-owner Flexible route; no implicit HARP conversion.
use super::{Result, State};
use serde_json::{Value, json};
pub(super) const PREFIX: &str = "/api/antenna/live/flexible/";
impl State {
    pub(super) fn flexible_api(
        &mut self,
        path: &str,
        post: bool,
        input: Value,
        origin: &str,
    ) -> Result<Value> {
        if origin != self.flexible_origin {
            return Err("Flexible browser owner differs".into());
        }
        let tail = path
            .strip_prefix(PREFIX)
            .ok_or("Flexible route prefix missing")?;
        if tail.contains('?') {
            return Err("Flexible query parameters are unsupported".into());
        }
        if !post && tail == "catalog" && self.flexible.is_none() {
            return Ok(
                json!({"schema":"metaclaw.flexible-antenna/1","ready":false,"reason":"Original Flexible worker is not configured","models":{"wire":"flex_wire_mom_v1","printed":"flex_surface_mom_v1"},"model_availability":{"wire":{"ready":false},"printed":{"ready":false}},"frequency_sweep":{"ready":false},"supports_client_request_id":true}),
            );
        }
        if post
            && (tail == "jobs" || tail == "sweeps" || tail.ends_with("/resume"))
            && self.external_compute_busy("flexible")
        {
            return Err("Another compute owner is active or unfenced".into());
        }
        let s = self
            .flexible
            .as_mut()
            .ok_or("Flexible service is not configured")?;
        s.poll()?;
        let parts = tail.split('/').collect::<Vec<_>>();
        Ok(match (post, parts.as_slice()) {
            (false, ["catalog"]) => s.catalog(),
            (false, ["jobs"]) => s.list_kind(false)?,
            (true, ["jobs"]) => s.submit(&input)?,
            (false, ["requests", id]) => s.lookup(id)?,
            (false, ["jobs", id]) => s.get_kind(id, false)?,
            (false, ["jobs", id, "frames", index]) => s.frame(id, index.parse::<usize>()?)?,
            (true, ["jobs", id, "cancel"]) if input.as_object().is_some_and(|v| v.is_empty()) => {
                s.get_kind(id, false)?;
                s.cancel(id)?
            }
            (true, ["jobs", id, "resume"]) => s.resume(id, &input)?,
            (false, ["sweeps"]) => s.list_kind(true)?,
            (true, ["sweeps"]) => s.submit_sweep(&input)?,
            (false, ["sweeps", id]) => s.get_kind(id, true)?,
            (false, ["sweeps", id, "points", index]) => s.point(id, index.parse::<usize>()?)?,
            (true, ["sweeps", id, "cancel"]) if input.as_object().is_some_and(|v| v.is_empty()) => {
                s.get_kind(id, true)?;
                s.cancel(id)?
            }
            (true, ["sweeps", id, "resume"]) => s.resume_sweep(id, &input)?,
            _ => return Err("Unknown Flexible route or method".into()),
        })
    }
}
