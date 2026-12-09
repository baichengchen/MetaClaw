//! Scene adapter for the independent TFSF source and matched receive loads.
//! Existing driven-port preparation rejects this excitation explicitly.
use super::{PhysicalMesh, Result, ScenePlan, geometry, mapped};
use crate::plane_wave_tfsf::{PreparedTfsf, ReceivePort, ScatteringMonitor};
use serde_json::Value;

pub(super) fn admit_interactions(scene: &Value, settings: &Value) -> Result<()> {
    if let Some(ports) = scene["ports"].as_array() {
        if ports.iter().any(|port| port["type"] == "wave") {
            return Err("Plane-wave excitation cannot be combined with wave ports.".into());
        }
        if ports.len() > 1 {
            return Err("Plane-wave excitation supports at most one passive receive port.".into());
        }
        if ports.first().is_some_and(|port| port["reference_ohm"].as_f64() != Some(50.0)) {
            return Err("Plane-wave receive ports require a 50-ohm reference load.".into());
        }
    }
    if scene.get("excitations").is_some() || settings.get("excitation_port_ids").is_some() {
        return Err("Plane-wave excitation cannot be combined with driven lumped ports.".into());
    }
    if scene["lumped_elements"].as_array().is_some_and(|elements| !elements.is_empty()) {
        return Err("Plane-wave excitation cannot be combined with lumped elements.".into());
    }
    if scene.get("symmetry").is_some()
        || scene["boundary"]["faces"].as_object()
            .is_some_and(|faces| faces.values().any(|face| face == "pmc"))
    {
        return Err("Plane-wave excitation does not support symmetry planes or magnetic walls.".into());
    }
    if settings["port_record"] == true {
        return Err("Plane-wave excitation does not support the driven-port record.".into());
    }
    Ok(())
}

pub(super) fn validate_observers(excitation: &Value) -> Result<()> {
    if excitation
        .get("leakage_monitor")
        .is_some_and(|v| !v.is_boolean())
    {
        return Err("Plane-wave leakage_monitor must be a boolean".into());
    }
    if let Some(scattering) = excitation.get("scattering") {
        ScatteringMonitor::read_request(scattering)?;
    }
    Ok(())
}

impl ScenePlan {
    pub fn plane_wave(&self) -> Option<&crate::plane_wave::Spec> {
        self.plane_wave.as_ref()
    }

    /// Construct one broadband incident-field run. The optional existing port
    /// is retained as a passive reference load, with its original signed
    /// power-conjugate voltage weights. No lumped excitation is produced.
    pub fn prepare_plane_wave(&self) -> Result<PreparedTfsf> {
        self.prepare_plane_wave_with_scattering()
            .map(|(prepared, _)| prepared)
    }

    pub fn prepare_plane_wave_with_scattering(
        &self,
    ) -> Result<(PreparedTfsf, Option<ScatteringMonitor>)> {
        let source = self
            .plane_wave
            .as_ref()
            .ok_or("Scene has no plane-wave excitation")?;
        if self.sampled_loss
            || self.dispersive_materials.iter().any(Option::is_some)
            || self.thin_edges.is_some()
            || self.copper_options.is_some()
            || self.automatic_duration.is_some()
            || self.distributed
            || self.power
            || self.field.is_some()
        {
            return Err("Plane-wave TFSF does not support the requested material, port or observer combination".into());
        }
        let mut materials = self.materials.clone();
        for (material, loss) in materials.iter_mut().zip(&self.losses) {
            material.sigma_s_m = loss.sigma;
        }
        let mut mesh = PhysicalMesh::compile_with(
            self.axes.clone(),
            &materials,
            &self.dielectrics,
            &self.finite,
            self.allow_unaligned,
        )
        .map_err(mapped)?;
        for &edge in &self.geometry.selected_edges {
            let index = geometry::index(&mesh.layout, edge)?;
            mesh.pec[index] = 1;
        }
        let mut receivers = Vec::new();
        if !self.geometry.source.is_empty() {
            let port = &self.scene["ports"][0];
            let mut indices = Vec::with_capacity(self.geometry.source.len());
            let mut g = Vec::with_capacity(self.geometry.source.len());
            for (&edge, &weight) in self.geometry.source.iter().zip(&self.geometry.weights) {
                let index = geometry::index(&mesh.layout, edge)?;
                if mesh.pec[index] != 0 {
                    return Err("Plane-wave receive port overlaps PEC".into());
                }
                indices.push(index);
                g.push(weight / mesh.mass[index].sqrt());
            }
            receivers.push(ReceivePort {
                id: port["id"]
                    .as_str()
                    .ok_or("Missing receive-port identity")?
                    .into(),
                indices,
                g,
                resistance_ohm: port["reference_ohm"]
                    .as_f64()
                    .ok_or("Missing receive reference load")?,
                drive_v: None,
            });
        }
        let budget = self
            .settings
            .get("host_memory_bytes")
            .and_then(|v| v.as_u64())
            .unwrap_or(32 * 1024 * 1024 * 1024);
        let budget = usize::try_from(budget).map_err(mapped)?;
        let mut prepared = PreparedTfsf::new_zero(
            &mesh,
            self.dt,
            self.layers,
            self.cpml,
            source.clone(),
            budget,
            self.steps,
        )?;
        for port in &receivers {
            prepared.admit_receive_port(port)?;
        }
        prepared.receivers = receivers;
        prepared.frequencies_hz = self.frequencies.clone();
        let excitation = &self.scene["excitation"];
        if excitation["leakage_monitor"] == true {
            prepared.enable_leakage_monitor();
        }
        let scattering = excitation
            .get("scattering")
            .map(|v| {
                let (bounds, directions, order) = ScatteringMonitor::read_request(v)?;
                ScatteringMonitor::new(&mesh, &prepared, self.layers, bounds, directions, order)
            })
            .transpose()?;
        if let Some(monitor) = &scattering {
            prepared.surface = Some(monitor.support.clone());
        }
        Ok((prepared, scattering))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    fn scene() -> Value {
        let axis: Vec<_> = (0..=16).map(|i| i as f64 * 0.01).collect();
        json!({"schema":"metaclaw.antenna-scene/1", "id":"plane-test", "revision":0,
            "name":"Plane wave passive scene", "units":"m", "provenance":{"scope":"unit arithmetic"},
            "materials":[],"dielectrics":[],"conductors":[],"initial_conductor_ids":[],"ports":[],
            "frequencies_hz":[0.9e9,1e9,1.1e9],"targets":[],
            "mesh":{"axes_m":{"x":axis,"y":axis,"z":axis},"pml_cells":1},
            "boundary":{"type":"open","padding_m":0.01},
            "excitation":{"type":"plane_wave","theta_deg":35.,"phi_deg":41.,
                "polarization":{"type":"linear","angle_deg":20.},"electric_peak_v_m":1.,
                "bounds_m":[[0.04,0.12],[0.04,0.12],[0.04,0.12]],
                "pulse":{"center_frequency_hz":1e9,"bandwidth_hz":0.8e9}}})
    }

    #[test]
    fn passive_scene_has_no_synthetic_port_and_cannot_take_driven_path() {
        let plan = ScenePlan::from_request(&scene(), None, &json!({"duration_ns":30.})).unwrap();
        assert!(plan.plane_wave().is_some());
        assert!(plan.geometry.source.is_empty());
        assert!(!plan.requires_multiport());
        assert_eq!(plan.forward_count(), 1);
        assert_eq!(plan.resource()["forward_count"], 1);
        assert!(plan.prepare_forward(0).is_err());
        assert!(plan.prepare_device_forward(0).is_err());
        let prepared = plan.prepare_plane_wave().unwrap();
        assert!(prepared.receivers.is_empty());
        assert_eq!(prepared.frequencies_hz, [0.9e9, 1e9, 1.1e9]);
    }

    #[test]
    fn passive_receive_port_cannot_enter_driven_multiport_preparation() {
        let mut input = scene();
        input["conductors"] = json!([
            {"id":"minus","kind":"sheet","role":"fixed",
                "bounds_m":[0.07,0.09,0.06,0.07,0.08,0.08]},
            {"id":"plus","kind":"sheet","role":"fixed",
                "bounds_m":[0.07,0.09,0.09,0.10,0.08,0.08]},
        ]);
        input["ports"] = json!([{"id":"receive","type":"lumped","reference_ohm":50,
            "positive_conductor_ids":["plus"],"negative_conductor_ids":["minus"],
            "sheet_bounds_m":[0.07,0.09,0.07,0.09,0.08,0.08],
            "integration_line_m":[[0.08,0.09,0.08],[0.08,0.07,0.08]],"deembed_m":0}]);
        let plan = ScenePlan::from_request(&input, None, &json!({"duration_ns":30.})).unwrap();
        assert_eq!(plan.prepare_plane_wave().unwrap().receivers.len(), 1);
        assert_eq!(plan.prepare_multiport().err().unwrap(),
            "Driven multiport execution does not support plane-wave excitation.");
    }

    #[test]
    fn passive_conductor_is_applied_and_surface_crossing_refused() {
        let mut input = scene();
        input["conductors"] = json!([{"id":"plate","kind":"sheet","role":"fixed",
            "bounds_m":[0.07,0.09,0.07,0.09,0.08,0.08]}]);
        let plan = ScenePlan::from_request(&input, None, &json!({"duration_ns":30.})).unwrap();
        assert!(
            plan.prepare_plane_wave()
                .unwrap()
                .pec
                .iter()
                .any(|&v| v != 0)
        );
        input["conductors"][0]["bounds_m"] = json!([0.04, 0.09, 0.07, 0.09, 0.08, 0.08]);
        let plan = ScenePlan::from_request(&input, None, &json!({"duration_ns":30.})).unwrap();
        assert!(plan.prepare_plane_wave().is_err());
    }

    #[test]
    fn plane_wave_does_not_silently_mix_legacy_drives_or_sampled_loss() {
        let mut input = scene();
        input["excitations"] = json!([]);
        assert!(ScenePlan::from_request(&input, None, &json!({})).is_err());
        input = scene();
        assert!(ScenePlan::from_request(&input, None, &json!({"source_amplitude":1.})).is_err());
        input["materials"] = json!([{"id":"m","epsilon_r":2.,"mu_r":1.,
            "loss":{"kind":"loss_tangent","tan_delta":0.01}}]);
        assert!(ScenePlan::from_request(&input, None, &json!({})).is_err());
    }

    #[test]
    fn plane_wave_refuses_unqualified_scene_combinations() {
        type SceneEdit = fn(&mut Value, &mut Value);
        let cases: &[(SceneEdit, &str)] = &[
            (|s, _| s["ports"] = json!([{"type":"wave"}]),
                "Plane-wave excitation cannot be combined with wave ports."),
            (|s, _| s["ports"] = json!([{"type":"lumped"},{"type":"lumped"}]),
                "Plane-wave excitation supports at most one passive receive port."),
            (|s, _| s["excitations"] = json!([{"kind":"lumped_voltage"}]),
                "Plane-wave excitation cannot be combined with driven lumped ports."),
            (|s, _| s["lumped_elements"] = json!([{"type":"resistor"}]),
                "Plane-wave excitation cannot be combined with lumped elements."),
            (|s, _| s["symmetry"] = json!({"plane":"x_low","kind":"electric"}),
                "Plane-wave excitation does not support symmetry planes or magnetic walls."),
            (|s, _| s["boundary"] = json!({"type":"faces","faces":{"x_low":"pmc"}}),
                "Plane-wave excitation does not support symmetry planes or magnetic walls."),
            (|_, settings| settings["port_record"] = json!(true),
                "Plane-wave excitation does not support the driven-port record."),
        ];
        for (change, expected) in cases {
            let mut input = scene();
            let mut settings = json!({"duration_ns":30.});
            change(&mut input, &mut settings);
            assert_eq!(ScenePlan::from_request(&input, None, &settings).err().unwrap(), *expected);
        }
        let mut wave = scene();
        wave["ports"] = json!([{"type":"wave"}]);
        assert_eq!(
            crate::wave_port::scene::WaveScenePlan::from_request(&wave, None, &json!({})).err().unwrap(),
            "Plane-wave excitation cannot be combined with wave ports."
        );
    }

    #[test]
    fn plane_wave_refuses_dispersive_material_crossing_total_field_boundary() {
        let mut input = scene();
        input["materials"] = json!([{"id":"debye","epsilon_r":3.2,"mu_r":1.0,
            "loss":{"kind":"debye","poles":[{"delta_epsilon":0.5,"tau_seconds":1e-10}]}}]);
        input["dielectrics"] = json!([{"id":"slab","material_id":"debye",
            "bounds_m":[0.03,0.05,0.06,0.09,0.06,0.09]}]);
        let settings = json!({"duration_ns":30.});
        assert_eq!(
            ScenePlan::from_request(&input, None, &settings).err().unwrap(),
            "Plane-wave TFSF does not support dispersive materials"
        );
    }

    #[test]
    fn scene_refuses_band_edge_and_fp32() {
        let mut input = scene();
        let settings = json!({"duration_ns":30.,"precision":"float32"});
        assert_eq!(
            ScenePlan::from_request(&input, None, &settings)
                .err()
                .unwrap(),
            "Plane-wave TFSF runs in FP64 only"
        );
        input["frequencies_hz"] = json!([1.32e9]);
        assert!(
            ScenePlan::from_request(&input, None, &json!({}))
                .err()
                .unwrap()
                .contains("within 0.35")
        );
    }

    #[test]
    fn scattering_surface_admission() {
        let mut input = scene();
        input["excitation"]["scattering"] = json!({"huygens_bounds_m":[[0.03,0.13],[0.03,0.13],[0.03,0.13]],
            "directions_deg":[[90.,0.]]});
        let plan = ScenePlan::from_request(&input, None, &json!({"duration_ns":30.})).unwrap();
        assert!(
            plan.prepare_plane_wave()
                .err()
                .unwrap()
                .contains("two cells outside")
        );
    }

    #[test]
    fn existing_lumped_port_becomes_a_passive_reference_load() {
        let mut input = scene();
        input["conductors"] = json!([
            {"id":"negative","kind":"sheet","role":"fixed","bounds_m":[0.07,0.09,0.07,0.08,0.08,0.08]},
            {"id":"positive","kind":"sheet","role":"fixed","bounds_m":[0.07,0.09,0.09,0.10,0.08,0.08]}]);
        input["ports"] = json!([{"id":"P1","type":"lumped","reference_ohm":50.,
            "positive_conductor_ids":["positive"],"negative_conductor_ids":["negative"],
            "sheet_bounds_m":[0.08,0.09,0.08,0.09,0.08,0.08],
            "integration_line_m":[[0.085,0.09,0.08],[0.085,0.08,0.08]],"deembed_m":0.}]);
        let plan = ScenePlan::from_request(&input, None, &json!({"duration_ns":30.})).unwrap();
        assert_eq!(plan.source().amplitude, 0.);
        let prepared = plan.prepare_plane_wave().unwrap();
        assert_eq!(prepared.receivers.len(), 1);
        assert_eq!(prepared.receivers[0].id, "P1");
        assert_eq!(prepared.receivers[0].resistance_ohm, 50.);
        assert!(!prepared.receivers[0].indices.is_empty());
        assert!(prepared.receivers[0].g.iter().all(|&v| v < 0.));
        let mut port = prepared.receivers[0].clone();
        port.indices = vec![prepared.layout.electric_index(0, [4, 7, 7]).unwrap()];
        assert!(
            prepared
                .admit_receive_port(&port)
                .err()
                .unwrap()
                .contains("two cells inside")
        );
    }
}
