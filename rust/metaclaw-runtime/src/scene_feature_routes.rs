//! HARP-009: wave-port readiness and plane-wave / wave-port result admission
//! for the general antenna scene API. Lumped-port scenes keep scene_results.
use metaclaw_harp::wave_port::scene::WaveScenePlan;
use serde_json::{Value, json};
use std::{fs, io::Read, path::Path};

pub use metaclaw_studio::model::{PLANE_WAVE_RESULT_SCHEMA, WAVE_PORT_RESULT_SCHEMA};

/// Public names of the scene features this runtime admits, for /catalog.
pub fn catalog() -> Value {
    json!([
        {"id":"dispersive_dielectrics","fields":["loss.kind: loss_tangent (default causal Djordjevic-Sarkar)","loss.model","loss.kind: djordjevic_sarkar","loss.kind: debye"]},
        {"id":"plane_wave_excitation","fields":["scene.excitation.type: plane_wave"],"result_schema":PLANE_WAVE_RESULT_SCHEMA},
        {"id":"wave_ports","fields":["scene.ports[].type: wave"],"result_schema":WAVE_PORT_RESULT_SCHEMA}
    ])
}

/// True when the request's scene declares wave ports.
pub fn wave_requested(r: &Value) -> bool {
    WaveScenePlan::requested(&r["scene"])
}

/// Readiness for a wave-port request; same schema and keys as the existing general readiness reply.
pub fn wave_readiness(r: &Value, profile_id: &str) -> Value {
    let mut reply = json!({
        "schema":"metaclaw.antenna-readiness/1",
        "scene_id":r["scene"]["id"],
        "scene_revision":r["scene"]["revision"],
        "solver":r["solver"]
    });
    let plan = if r["solver"] == "harp_v1" {
        WaveScenePlan::from_request(&r["scene"], r.get("candidate"), &r["settings"])
    } else {
        Err("HARP scene Direct requires exact request fields and known live worker ownership".into())
    };
    match plan {
        Ok(plan) => {
            let grid_cells = plan.mesh.axes.iter().map(|axis| axis.len() - 1).product::<usize>();
            reply["ready"] = json!(true);
            reply["requirements"] = json!([]);
            reply["profile_id"] = json!(profile_id);
            reply["resource"] = json!({
                "route":"wave_port",
                "grid_cells":grid_cells,
                "port_count":plan.ports.len(),
                "frequency_count":plan.frequencies_hz.len(),
                "dt_seconds":plan.dt_s,
                "time_steps_per_excitation":plan.steps,
                "excitation_count":plan.sources.len(),
                "seconds":plan.seconds,
                "device_cap_bytes":plan.device_cap_bytes,
                "estimates_are_measurements":false,
                "accuracy_qualified":false
            });
            reply["requested_mode"] = r["settings"]["harp_mode"].clone();
            reply["actual_mode"] = json!("direct");
            reply["runtime_resource_check"] = json!("performed again before native allocation");
            reply["scientific_qualification"] = json!(false);
        }
        Err(error) => {
            reply["ready"] = json!(false);
            reply["requirements"] = json!([{"id":"rust_wave_port","status":"unavailable","message":error}]);
        }
    }
    reply
}

/// True for the two feature result schemas.
pub fn is_feature_result(result: &Value) -> bool {
    matches!(
        result["schema"].as_str(),
        Some(PLANE_WAVE_RESULT_SCHEMA | WAVE_PORT_RESULT_SCHEMA)
    )
}

// The wave worker publishes only after its explicit CUDA close succeeds.
pub(crate) fn has_completion_fence(result: &Value) -> bool {
    result["gpu_fence_verified"] == true
        || (result["schema"] == WAVE_PORT_RESULT_SCHEMA
            && result["status"] == "completed"
            && result.get("gpu_fence_verified").is_none()
            && result["gpu_cleanup_verified"] == true)
}

fn read_receipt(output: &Path, name: &str) -> Result<Value, String> {
    const LIMIT: u64 = 64 * 1024 * 1024;
    let mut bytes = Vec::new();
    crate::field_view::owned_file(output, name, LIMIT)
        .map_err(|_| format!("{name} is not an owned result file"))?
        .take(LIMIT + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| format!("{name} could not be read"))?;
    if bytes.len() as u64 > LIMIT {
        return Err(format!("{name} exceeds the result file limit"));
    }
    serde_json::from_slice(&bytes).map_err(|_| format!("{name} contains invalid JSON"))
}

fn matrix_shape(value: &Value, frequencies: usize, channels: usize) -> bool {
    value.as_array().is_some_and(|matrices| {
        matrices.len() == frequencies && matrices.iter().all(|matrix| {
            matrix.as_array().is_some_and(|rows| {
                rows.len() == channels && rows.iter().all(|row| {
                    row.as_array().is_some_and(|cells| {
                        cells.len() == channels
                            && cells.iter().all(|cell| cell.as_f64().is_some_and(f64::is_finite))
                    })
                })
            })
        })
    })
}

/// Verify a completed plane-wave or wave-port delivery and build the job candidate result.
pub fn verify(output: &Path, job: &Value, event: &Value) -> Result<Value, String> {
    let (route, schema) = match event["schema"].as_str() {
        Some(PLANE_WAVE_RESULT_SCHEMA) => ("plane_wave", PLANE_WAVE_RESULT_SCHEMA),
        Some(WAVE_PORT_RESULT_SCHEMA) => ("wave_port", WAVE_PORT_RESULT_SCHEMA),
        _ => return Err("Unsupported feature result schema".into()),
    };
    if event["status"] != "completed"
        || job["id"].as_str().is_none_or(str::is_empty)
        || event["native_run_id"] != job["id"]
        || !has_completion_fence(event)
    {
        return Err("Feature result owner, status or fence differs".into());
    }
    crate::field_view::no_links(output).map_err(|_| "Feature output path refused")?;
    let output = fs::canonicalize(output).map_err(|_| "Feature output path unavailable")?;
    if read_receipt(&output, "DELIVERY.json")? != *event {
        return Err("Feature delivery differs from the worker event".into());
    }
    let result = read_receipt(&output, "RESULT.json")?;
    if ["schema", "status", "native_run_id"].iter().any(|&key| result[key] != event[key]) {
        return Err("Feature result receipt identity differs".into());
    }
    let scene = &job["scene"];
    let expected = scene["frequencies_hz"].as_array().ok_or("Scene frequencies absent")?;
    let actual = result["frequencies_hz"].as_array().ok_or("Feature result frequencies absent")?;
    if actual.len() != expected.len() || actual.iter().zip(expected).any(|(a, b)| {
        match (a.as_f64(), b.as_f64()) {
            (Some(a), Some(b)) => a.to_bits() != b.to_bits(),
            _ => true,
        }
    }) {
        return Err("Feature result frequencies differ from the scene".into());
    }
    let completed_steps = event.get("completed_steps_total")
        .unwrap_or(&result["completed_steps_total"])
        .as_u64()
        .filter(|steps| *steps > 0)
        .ok_or("Feature result has no completed steps")?;
    if schema == PLANE_WAVE_RESULT_SCHEMA {
        if result["excitation"] != scene["excitation"] {
            return Err("Plane-wave result excitation differs from the scene".into());
        }
    } else {
        let channels = result["channels"].as_array()
            .filter(|channels| !channels.is_empty())
            .ok_or("Wave result channels absent")?
            .len();
        if !matrix_shape(&result["s_re"], expected.len(), channels)
            || !matrix_shape(&result["s_im"], expected.len(), channels)
        {
            return Err("Wave result scattering matrix shape or values are invalid".into());
        }
    }
    Ok(json!({
        "scene_ref":{"id":scene["id"],"revision":scene["revision"]},
        "candidate":job["requested_candidate"],
        "solver":"harp_v1",
        "frequencies_hz":scene["frequencies_hz"],
        "route":route,
        "result_schema":schema,
        "native_result":result,
        "resources":{"completed_steps_total":completed_steps,"precision":result["precision"]},
        "evidence":{"execution":"completed","native_run_id":job["id"],"fresh_solve_performed":true,
            "implementation":"Rust HARP CUDA FP64 scene worker","scientific_qualification":false}
    }))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use metaclaw_harp::scene::ScenePlan;
    use metaclaw_studio::model::{ValidatedSceneCandidate, validate_job};
    use std::{path::PathBuf, sync::atomic::{AtomicUsize, Ordering}};

    fn example(name: &str) -> Value {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../demos/metaRayBan_antenna/site/public/api-reference")
            .join(name);
        serde_yaml_ng::from_slice(&fs::read(path).unwrap()).unwrap()
    }

    fn guide_request() -> Value {
        let dx = 0.02286 / 16.;
        let coords = |n| (0..=n).map(|i| f64::from(i) * dx).collect::<Vec<_>>();
        let port = |id, k, d| {
            json!({"id":id,"type":"wave","normal_axis":"z","direction":d,
                "sheet_bounds_m":[0.,16.*dx,0.,8.*dx,k as f64*dx,k as f64*dx],
                "modes":[{"family":"te","m":1,"n":0}],"deembed_m":22.*dx})
        };
        json!({
            "scene":{"schema":"metaclaw.antenna-scene/1","units":"m","materials":[],"dielectrics":[],
                "conductors":[],"initial_conductor_ids":[],"ports":[port("P1",26,1),port("P2",74,-1)],
                "frequencies_hz":[8.5e9,10e9,12e9],
                "mesh":{"axes_m":{"x":coords(16),"y":coords(8),"z":coords(100)},"pml_cells":20},
                "boundary":{"type":"faces","faces":{"x_low":"pec","x_high":"pec",
                    "y_low":"pec","y_high":"pec","z_low":"pml","z_high":"pml"}}},
            "solver":"harp_v1",
            "settings":{"harp_mode":"direct","time_steps":4000,"wave_settle_relative":1e-7}
        })
    }

    #[test]
    fn catalog_lists_three_scene_features() {
        let catalog = catalog();
        let ids: Vec<_> = catalog.as_array().unwrap().iter().map(|row| row["id"].as_str()).collect();
        assert_eq!(ids, [
            Some("dispersive_dielectrics"), Some("plane_wave_excitation"), Some("wave_ports"),
        ]);
        assert_eq!(catalog[1]["result_schema"], PLANE_WAVE_RESULT_SCHEMA);
        assert_eq!(catalog[2]["result_schema"], WAVE_PORT_RESULT_SCHEMA);
    }

    #[test]
    fn wave_readiness_reports_plan_resource() {
        let request = guide_request();
        assert!(wave_requested(&request));
        let reply = wave_readiness(&request, "test");
        assert_eq!(reply["ready"], true, "{reply}");
        assert_eq!(reply["resource"]["route"], "wave_port");
        assert_eq!(reply["resource"]["grid_cells"], 16 * 8 * 100);
    }

    #[test]
    fn wave_readiness_refuses_with_the_harp_reason() {
        let mut request = guide_request();
        request["scene"]["excitation"] = json!({"type":"plane_wave"});
        let reply = wave_readiness(&request, "test");
        assert_eq!(reply["ready"], false);
        assert_eq!(reply["requirements"][0]["message"],
            "Plane-wave excitation cannot be combined with wave ports.");
        request["solver"] = json!("unsupported");
        let reply = wave_readiness(&request, "test");
        assert_eq!(reply["requirements"][0]["id"], "rust_wave_port");
        assert_eq!(reply["requirements"][0]["message"],
            "HARP scene Direct requires exact request fields and known live worker ownership");
    }

    struct Receipts(PathBuf);

    impl Receipts {
        fn new() -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let root = std::env::temp_dir().join(format!(
                "scene-feature-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed),
            ));
            fs::create_dir(&root).unwrap();
            Self(root)
        }

        fn write(&self, name: &str, json: &Value) {
            fs::write(self.0.join(name), serde_json::to_vec(json).unwrap()).unwrap();
        }
    }

    impl Drop for Receipts {
        fn drop(&mut self) {
            let _ = fs::remove_file(self.0.join("DELIVERY.json"));
            let _ = fs::remove_file(self.0.join("RESULT.json"));
            let _ = fs::remove_dir(&self.0);
        }
    }

    pub(crate) fn plane_job() -> (Value, Value, Value) {
        let request = example("example-plane-wave.yaml");
        let job = json!({"id":"0123456789abcdef0123456789abcdef","status":"succeeded",
            "algorithm":"evaluate","solver":"harp_v1","scene":request["scene"],
            "settings":request["settings"],"requested_candidate":request["candidate"],
            "best_candidate_id":request["candidate"]["id"]});
        let result = json!({"schema":PLANE_WAVE_RESULT_SCHEMA,"status":"completed",
            "native_run_id":job["id"],"gpu_fence_verified":true,
            "frequencies_hz":job["scene"]["frequencies_hz"],
            "excitation":job["scene"]["excitation"],"completed_steps_total":16,
            "precision":"float64/complex128"});
        let event = json!({"schema":PLANE_WAVE_RESULT_SCHEMA,"status":"completed",
            "native_run_id":job["id"],"gpu_fence_verified":true});
        (job, event, result)
    }

    #[test]
    fn verify_binds_delivery_result_frequencies_and_owner() {
        let receipts = Receipts::new();
        let (mut job, event, result) = plane_job();
        receipts.write("DELIVERY.json", &event);
        receipts.write("RESULT.json", &result);
        let verified = verify(&receipts.0, &job, &event).unwrap();
        assert_eq!(verified["resources"]["completed_steps_total"], 16);
        job["candidates"] = json!([{"candidate":job["requested_candidate"],"result":verified,
            "score":{"value":0.,"kind":"single_evaluation_no_optimization"}}]);
        validate_job(&job, None, job["id"].as_str()).unwrap();
    }

    #[test]
    fn verify_refuses_changed_delivery_frequency_or_owner() {
        let receipts = Receipts::new();
        let (job, event, mut result) = plane_job();
        let mut changed_event = event.clone();
        changed_event["completed_steps_total"] = json!(17);
        receipts.write("DELIVERY.json", &changed_event);
        receipts.write("RESULT.json", &result);
        assert!(verify(&receipts.0, &job, &event).is_err());

        receipts.write("DELIVERY.json", &event);
        let original = result["frequencies_hz"][0].as_f64().unwrap();
        result["frequencies_hz"][0] = json!(f64::from_bits(original.to_bits() + 1));
        receipts.write("RESULT.json", &result);
        assert!(verify(&receipts.0, &job, &event).is_err());

        result["frequencies_hz"][0] = json!(original);
        result["native_run_id"] = json!("different owner");
        receipts.write("RESULT.json", &result);
        assert!(verify(&receipts.0, &job, &event).is_err());
    }

    #[test]
    fn verify_checks_wave_matrix_shape() {
        let receipts = Receipts::new();
        let job = json!({"id":"test-job","scene":{"frequencies_hz":[1e9]}});
        let event = json!({"schema":WAVE_PORT_RESULT_SCHEMA,"status":"completed",
            "native_run_id":job["id"],"gpu_cleanup_verified":true,"completed_steps_total":16});
        let mut result = event.clone();
        result["frequencies_hz"] = json!([1e9]);
        result["channels"] = json!(["P1","P2"]);
        result["s_re"] = json!([[[0.1,0.9],[0.9]]]);
        result["s_im"] = json!([[[0.,0.],[0.,0.]]]);
        receipts.write("DELIVERY.json", &event);
        receipts.write("RESULT.json", &result);
        assert!(verify(&receipts.0, &job, &event).is_err());
        result["s_re"][0][1] = json!([0.9,0.1]);
        receipts.write("RESULT.json", &result);
        assert!(verify(&receipts.0, &job, &event).is_ok());
    }

    #[test]
    fn public_examples_are_admitted_by_the_rust_runtime() {
        for file in ["example-evaluation.yaml", "example-dispersive.yaml",
            "example-plane-wave.yaml", "example-wave-port.yaml"]
        {
            let request = example(file);
            let scene = &request["scene"];
            let candidate = &request["candidate"];
            let settings = &request["settings"];
            let object = request.as_object().unwrap();
            assert_eq!(object.len(), 4, "{file}");
            assert!(["scene","candidate","solver","settings"].iter()
                .all(|key| object.contains_key(*key)), "{file}");
            ValidatedSceneCandidate::new(scene, candidate)
                .unwrap_or_else(|error| panic!("{file}: {error}"));
            if file == "example-wave-port.yaml" {
                WaveScenePlan::from_request(scene, Some(candidate), settings)
                    .unwrap_or_else(|error| panic!("{file}: {error}"));
            } else {
                let plan = ScenePlan::from_request(scene, Some(candidate), settings)
                    .unwrap_or_else(|error| panic!("{file}: {error}"));
                if file == "example-dispersive.yaml" {
                    assert_eq!(plan.resource()["material_models"][0]["used_model"], "djordjevic_sarkar");
                }
                if file == "example-plane-wave.yaml" {
                    assert!(plan.plane_wave().is_some());
                }
            }
        }
    }
}
