//! Admission helpers for opt-in session-owned Direct device preparation.
//! This module does not relax numerical binding or cache transient fields.
use crate::driver::DeviceResources;
use std::ffi::OsString;

pub(super) fn enabled(value: Option<OsString>) -> Result<bool, &'static str> {
    match value.as_ref().and_then(|v| v.to_str()) {
        None if value.is_none() => Ok(false),
        Some("0") => Ok(false),
        Some("1") => Ok(true),
        _ => Err("METACLAW_HARP_SESSION_RESIDENT requires 0 or 1"),
    }
}

pub(super) fn admit_route(
    enabled: bool,
    settings: &serde_json::Value,
    scene: &serde_json::Value,
) -> Result<(), &'static str> {
    if enabled && (scene["excitation"]["type"] == "plane_wave"
        || metaclaw_harp::wave_port::scene::WaveScenePlan::requested(scene)
        || settings.get("multi_device").is_some())
    {
        return Err("Session device reuse requires the single-device driven Direct route.");
    }
    Ok(())
}

/// The HTTP cache owns only the single driven terminal Direct route.
pub(super) fn http_reuse_route(
    enabled: bool,
    cpu: bool,
    settings: &serde_json::Value,
    scene: &serde_json::Value,
) -> bool {
    enabled && !cpu
        && settings.get("harp_mode").is_none_or(|mode| mode == "direct")
        && settings.get("multi_device").is_none()
        && settings.get("native_response").is_none()
        && settings.get("radiation").is_none()
        && settings.get("surface_current").is_none()
        && settings.get("field_export").is_none()
        && settings["port_record"] != true
        && scene.get("excitation").is_none()
        && scene.get("symmetry").is_none()
        && !scene["boundary"]["faces"].as_object()
            .is_some_and(|faces| faces.values().any(|face| face == "pmc"))
        && scene.get("lumped_elements").is_none_or(|elements| elements.as_array().is_some_and(Vec::is_empty))
        && scene["ports"].as_array().is_some_and(|ports|
            ports.len() == 1 && ports[0]["type"] == "lumped"
            && ports[0]["reference_ohm"].as_f64() == Some(50.))
}

/// Compact reassembly allocates transient scratch under its construction cap.
/// A lower request cap therefore requires a fresh owner even if its current
/// retained allocations would fit. Never infer the scratch bound from those
/// retained allocations alone.
pub(super) fn cap_allows_reuse(construction_cap: Option<usize>, request_cap: usize) -> bool {
    construction_cap.is_some_and(|cap| request_cap >= cap)
}

/// A retained owner can either be updated in place or explicitly closed before
/// replacement. Credit only its measured allocations, never another process's
/// memory or estimated context overhead. The original observation is retained
/// separately in the request receipt.
pub(super) fn with_reclaimable(
    observed: &DeviceResources,
    bytes: usize,
) -> Result<DeviceResources, &'static str> {
    if observed.total_bytes == 0 || observed.free_bytes > observed.total_bytes {
        return Err("Invalid device memory observation for resident admission.");
    }
    let mut admitted = observed.clone();
    admitted.free_bytes = observed.free_bytes.saturating_add(bytes).min(observed.total_bytes);
    Ok(admitted)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_opt_in_only() {
        assert!(!enabled(None).unwrap());
        assert!(!enabled(Some("0".into())).unwrap());
        assert!(enabled(Some("1".into())).unwrap());
        for value in ["", "true", "2"] {
            assert!(enabled(Some(value.into())).is_err());
        }
    }

    #[test]
    fn session_reuse_refuses_special_owners_only_when_requested() {
        use serde_json::json;
        let reason = "Session device reuse requires the single-device driven Direct route.";
        for (settings, scene) in [
            (json!({}), json!({"ports":[{"type":"wave"}]})),
            (json!({}), json!({"excitation":{"type":"plane_wave"}})),
            (json!({"multi_device":{"schema":"metaclaw.harp-multi-device/1","devices":[0,1]}}), json!({})),
        ] {
            assert_eq!(admit_route(false, &settings, &scene), Ok(()));
            assert_eq!(admit_route(true, &settings, &scene), Err(reason));
        }
        assert_eq!(admit_route(true, &json!({}), &json!({})), Ok(()));
    }

    #[test]
    fn http_reuse_coexists_with_incremental_admission_and_coupled_slabs() {
        use serde_json::json;
        let scene = json!({"ports":[{"type":"lumped","reference_ohm":50}]});
        let direct = json!({"harp_mode":"direct"});
        assert!(http_reuse_route(true, false, &direct, &scene));
        assert!(!http_reuse_route(false, false, &direct, &scene));
        assert!(!http_reuse_route(true, true, &direct, &scene));
        assert_eq!(admit_route(true, &direct, &scene), Ok(()));
        assert!(!cap_allows_reuse(Some(4096), 4095));
        assert!(cap_allows_reuse(Some(4096), 4096));

        let slabs = json!({"harp_mode":"direct","multi_device":{
            "schema":"metaclaw.harp-multi-device/1","devices":[0,1]}});
        assert!(metaclaw_harp::scene::multi_device::parse(&slabs, &scene).unwrap().is_some());
        assert!(!http_reuse_route(true, false, &slabs, &scene));
        assert_eq!(admit_route(false, &slabs, &scene), Ok(()));
        assert!(admit_route(true, &slabs, &scene).is_err());

        for special in [
            json!({"ports":[{"type":"wave"}]}),
            json!({"boundary":{"faces":{"x_min":"pmc"}},"ports":scene["ports"]}),
            json!({"excitation":{"type":"plane_wave"},"ports":scene["ports"]}),
            json!({"ports":[{"type":"lumped","reference_ohm":50},{"type":"lumped","reference_ohm":50}]}),
        ] {
            assert!(!http_reuse_route(true, false, &direct, &special));
        }
    }

    #[test]
    fn lowered_cap_rebuilds_even_when_retained_allocations_would_fit() {
        assert!(cap_allows_reuse(Some(1000), 1000));
        assert!(cap_allows_reuse(Some(1000), 1200));
        assert!(!cap_allows_reuse(Some(1000), 999));
        assert!(!cap_allows_reuse(None, 1200));
    }

    #[test]
    fn owned_bytes_only_and_original_observation_is_unchanged() {
        let observed = DeviceResources {
            device_ordinal: 0,
            device_name: "test".into(),
            device_uuid: "test".into(),
            free_bytes: 400,
            total_bytes: 1000,
            kernel_loads: Vec::new(),
        };
        assert_eq!(with_reclaimable(&observed, 300).unwrap().free_bytes, 700);
        assert_eq!(with_reclaimable(&observed, usize::MAX).unwrap().free_bytes, 1000);
        assert_eq!(observed.free_bytes, 400);
        let mut invalid = observed.clone();
        invalid.free_bytes = 1001;
        assert!(with_reclaimable(&invalid, 0).is_err());
    }
}
