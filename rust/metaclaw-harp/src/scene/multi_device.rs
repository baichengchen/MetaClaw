//! Additive Direct scene execution policy.
use crate::multi_gpu::scene_slab::{PHYSICS_REFUSAL, PORT_REFUSAL};
use serde_json::Value;

pub const EXCITATION_REFUSAL: &str =
    "Multi-device propagation does not support plane-wave or wave-port excitation.";
pub const LUMPED_REFUSAL: &str = "Multi-device propagation does not support lumped elements.";
pub const WALL_REFUSAL: &str =
    "Multi-device propagation does not support magnetic walls or symmetry planes.";
pub const EXPORT_REFUSAL: &str =
    "Multi-device propagation does not support retained port recording or spectral exports.";

pub const CPU_REFUSAL: &str =
    "multi_device requires a CUDA worker; the CPU device runs one domain.";
pub const MODE_REFUSAL: &str = "multi_device supports Direct propagation only.";
pub const DURATION_REFUSAL: &str =
    "multi_device does not support automatic_duration; give a fixed duration.";
pub const SCHEMA_REFUSAL: &str = "multi_device.schema must be metaclaw.harp-multi-device/1.";
pub const DEVICES_REFUSAL: &str = "multi_device.devices must list 2 to 8 CUDA ordinals.";
pub const SHARED_REFUSAL: &str = "multi_device.devices repeats an ordinal; set diagnostic_shared_device to run several contexts on one GPU.";
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MultiDevice {
    pub devices: Vec<usize>,
    pub axis: Option<usize>,
    pub max_cut_shift_cells: u64,
}
pub fn parse(settings: &Value, scene: &Value) -> Result<Option<MultiDevice>, String> {
    let Some(v) = settings.get("multi_device") else {
        return Ok(None);
    };
    if v["schema"] != "metaclaw.harp-multi-device/1" {
        return Err(SCHEMA_REFUSAL.into());
    }
    if v.as_object().is_none_or(|o| {
        o.keys().any(|k| {
            ![
                "schema",
                "devices",
                "axis",
                "max_cut_shift_cells",
                "diagnostic_shared_device",
            ]
            .contains(&k.as_str())
        })
    }) {
        return Err("unknown or missing contract field".into());
    }
    let devices = v["devices"]
        .as_array()
        .filter(|a| (2..=8).contains(&a.len()))
        .ok_or(DEVICES_REFUSAL)?;
    let devices = devices
        .iter()
        .map(|v| {
            v.as_u64()
                .filter(|&n| n <= i32::MAX as u64)
                .map(|n| n as usize)
                .ok_or(DEVICES_REFUSAL)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let shared = v
        .get("diagnostic_shared_device")
        .map(|x| {
            x.as_bool()
                .ok_or("multi_device.diagnostic_shared_device must be boolean.")
        })
        .transpose()?
        .unwrap_or(false);
    if !shared
        && devices
            .iter()
            .collect::<std::collections::BTreeSet<_>>()
            .len()
            != devices.len()
    {
        return Err(SHARED_REFUSAL.into());
    }
    let axis = match v.get("axis").map(Value::as_str) {
        None | Some(Some("auto")) => None,
        Some(Some("x")) => Some(0),
        Some(Some("y")) => Some(1),
        Some(Some("z")) => Some(2),
        _ => return Err("multi_device.axis must be auto, x, y or z.".into()),
    };
    let max_cut_shift_cells = v
        .get("max_cut_shift_cells")
        .map(|x| {
            x.as_u64()
                .filter(|&n| n <= 256)
                .ok_or("multi_device.max_cut_shift_cells must be an integer from 0 to 256.")
        })
        .transpose()?
        .unwrap_or(16);
    if settings.get("harp_mode").is_some_and(|x| x != "direct") {
        return Err(MODE_REFUSAL.into());
    }
    if settings.get("automatic_duration").is_some() {
        return Err(DURATION_REFUSAL.into());
    }
    if scene["excitation"]["type"] == "plane_wave"
        || crate::wave_port::scene::WaveScenePlan::requested(scene)
    {
        return Err(EXCITATION_REFUSAL.into());
    }
    if scene.get("symmetry").is_some() || super::symmetry::pmc_faces(scene).contains(&true) {
        return Err(WALL_REFUSAL.into());
    }
    if scene["lumped_elements"].as_array().is_some_and(|elements| !elements.is_empty()) {
        return Err(LUMPED_REFUSAL.into());
    }
    if scene["ports"].as_array().is_some_and(|ports| {
        ports.len() > 1 || ports.first().is_some_and(|port| {
            port["reference_ohm"].as_f64().is_some_and(|resistance| resistance != 50.0)
        })
    }) || settings.get("excitation_port_ids").is_some() {
        return Err(PORT_REFUSAL.into());
    }
    if settings["port_record"] == true
        || ["radiation", "surface_current", "field_export"]
            .iter().any(|key| settings.get(key).is_some())
    {
        return Err(EXPORT_REFUSAL.into());
    }
    let dispersion = scene["materials"].as_array().is_some_and(|a| {
        a.iter().any(|m| {
            matches!(
                m["loss"]["kind"].as_str(),
                Some("debye" | "djordjevic_sarkar")
            ) || m["loss"].get("model").is_some()
        })
    });
    if dispersion
        || [
            "finite_conductor",
            "power_outputs",
            "thin_conductor_edges",
            "radiation_flux_box_m",
            "radiation_flux_boxes_m",
        ]
        .iter()
        .any(|&k| settings.get(k).is_some())
    {
        return Err(PHYSICS_REFUSAL.into());
    }
    if scene["ports"]
        .as_array()
        .is_some_and(|p| p.iter().any(|p| p.get("representation").is_some()))
    {
        return Err(PORT_REFUSAL.into());
    }
    Ok(Some(MultiDevice {
        devices,
        axis,
        max_cut_shift_cells,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn multi_device_schema() {
        let scene = json!({});
        let settings =
            json!({"multi_device":{"schema":"metaclaw.harp-multi-device/1","devices":[0,1]}});
        assert_eq!(parse(&settings, &scene).unwrap().unwrap().devices, [0, 1]);
        for (key, value, error) in [
            ("schema", json!("bad"), SCHEMA_REFUSAL),
            ("devices", json!([0]), DEVICES_REFUSAL),
            ("devices", json!([0, 0]), SHARED_REFUSAL),
        ] {
            let mut s = settings.clone();
            s["multi_device"][key] = value;
            assert_eq!(parse(&s, &scene).unwrap_err(), error);
        }
        for (key, value, error) in [
            ("automatic_duration", json!({}), DURATION_REFUSAL),
            ("harp_mode", json!("adaptive"), MODE_REFUSAL),
            ("power_outputs", json!(true), PHYSICS_REFUSAL),
        ] {
            let mut s = settings.clone();
            s[key] = value;
            assert_eq!(parse(&s, &scene).unwrap_err(), error);
        }
        assert_eq!(
            parse(
                &settings,
                &json!({"ports":[{"representation":"distributed_edges"}]})
            )
            .unwrap_err(),
            PORT_REFUSAL
        );
        assert_eq!(parse(&json!({"duration_ns":2}), &scene), Ok(None));
    }
}
