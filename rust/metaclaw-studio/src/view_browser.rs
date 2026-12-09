//! DOM-only antenna framing; no scene, persistence, solver or runtime effects.
use crate::model::Result;
use web_sys::Element;

pub fn handle(action: &str, target: &Element) -> Result<()> {
    let frame = target
        .closest("[data-antenna-view]")
        .map_err(|_| "Antenna camera container unavailable")?
        .ok_or("Antenna camera container unavailable")?;
    let svg = frame
        .query_selector("svg[role=img]")
        .map_err(|_| "Antenna view unavailable")?
        .ok_or("Antenna view unavailable")?;
    let next = super::camera_viewbox(&svg.get_attribute("viewBox").unwrap_or_default(), action)?;
    svg.set_attribute("viewBox", &next)
        .map_err(|_| "Antenna camera frame could not be applied".into())
}
