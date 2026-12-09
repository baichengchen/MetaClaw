use metaclaw_harp::whole_device::{
    artifact::{self, Binding, Limits},
    offline::Projection,
    preparation::Limits as ModelLimits,
    reconstruction::{Limits as FieldLimits, ProjectedFamily},
    response::Limits as ResponseLimits,
};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicUsize, Ordering},
};
#[path = "../tools/reconstruction_replay.rs"]
#[allow(dead_code)]
mod helper;
static NEXT: AtomicUsize = AtomicUsize::new(0);
struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .ancestors()
            .nth(2)
            .unwrap()
            .join("tmp/test-fixtures/whole-device-artifact");
        fs::create_dir_all(&root).unwrap();
        let p = root.join(format!(
            "test-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            fs::remove_dir_all(&self.0).unwrap();
        }
    }
}
fn fixture() -> Value {
    serde_json::from_str(include_str!(
        "fixtures/whole-device-reconstruction-original-01.json"
    ))
    .unwrap()
}
fn call(
    test: impl FnOnce(
        &Path,
        &ProjectedFamily<'_, '_, '_>,
        &metaclaw_harp::whole_device::width::WidthFamily<'_, '_>,
        &Binding<'_>,
    ),
) {
    let v = fixture();
    let p = helper::prepared::prepared(&v["request"], None);
    let d = helper::prepared::descriptor(&p);
    let width = helper::width(&d, &p);
    let e = helper::prepared::values(&v["electric_basis"]);
    let h = helper::prepared::values(&v["magnetic_basis"]);
    let projection = Projection::prepare(&d, &e, 4, &h, 3, 256 << 20, || false).unwrap();
    let family = ProjectedFamily::prepare(
        &projection,
        &width,
        "coarse-original",
        [4e9, 8e9],
        256 << 20,
        ModelLimits::default(),
        || false,
    )
    .unwrap();
    let provenance = json!({"origin":"retained original numerical fixture","training":"synthetic basis; no claimed native training"});
    let online_contract = json!({"frequencies_hz":[4.1e9,5.9e9,7.2e9],"geometry":{"kind":"retained closed cavity","parameter_name":"width_mm"}});
    let binding = Binding {
        artifact_id: "fixture-source-01",
        family_id: "coarse-original",
        frequency_band_hz: [4e9, 8e9],
        online_contract: &online_contract,
        physical_input: &v["request"],
        provenance: &provenance,
    };
    let t = Temp::new();
    test(&t.0.join("family"), &family, &width, &binding);
}
fn change_word(path: &Path, index: usize) {
    let mut b = fs::read(path).unwrap();
    b[8 * index] ^= 1;
    fs::write(path, b).unwrap();
}

#[test]
fn deployment_compiles_real_physical_family_once_and_durable_queries_are_fresh() {
    use metaclaw_harp::whole_device::{deployment, worker};
    call(|path, family, _, binding| {
        let mut contract = binding.online_contract.clone();
        contract["frequencies_hz"] = binding.physical_input["scene"]["frequencies_hz"].clone();
        let expected = Binding {
            online_contract: &contract,
            ..*binding
        };
        artifact::save(path, family, &expected, Limits::default(), || false).unwrap();
        let admitted = deployment::load(
            path,
            &expected,
            "insert",
            [9.5, 12.5],
            deployment::Limits::default(),
            || false,
        )
        .unwrap();
        assert_eq!(admitted.cost["retained_full_grid_arrays"], 0);
        let root = path.parent().unwrap().join("worker");
        let mut session =
            worker::Session::new(&admitted, &root, worker::Limits::default()).unwrap();
        let mut query = json!({"schema":"metaclaw.harp-whole-device-query/1","family_id":expected.family_id,"width_mm":9.5,"frequencies_hz":contract["frequencies_hz"],"accuracy_policy":"diagnostic"});
        let first = session.evaluate("first", &query, || false).unwrap();
        let second = session.evaluate("second", &query, || false).unwrap();
        assert_eq!(first["event"], "result");
        assert_eq!(second["result"]["s11"], first["result"]["s11"]);
        assert_eq!(second["result"]["evidence"]["fresh_solve_count"], 2);
        assert_eq!(
            second["result"]["evidence"]["same_operator_factors_reused"],
            true
        );
        for id in ["first", "second"] {
            let raw: Value =
                serde_json::from_slice(&fs::read(root.join(id).join("RESULT.json")).unwrap())
                    .unwrap();
            let event = if id == "first" { &first } else { &second };
            assert_eq!(raw, event["result"]);
            assert!(root.join(id).join("complete.json").is_file());
        }
        assert!(session.evaluate("first", &query, || false).is_err());
        assert!(session.evaluate("../escape", &query, || false).is_err());
        query["accuracy_policy"] = json!("engineering_validated_domain");
        assert_eq!(
            session.evaluate("refused", &query, || false).unwrap()["event"],
            "failed"
        );
        assert!(!root.join("refused/complete.json").exists());
        assert_eq!(session.fresh_solve_count(), 2);
        query["accuracy_policy"] = json!("diagnostic");
        assert_eq!(
            session.evaluate("cancelled", &query, || true).unwrap()["event"],
            "failed"
        );
        assert!(!root.join("cancelled/complete.json").exists());
        query["width_mm"] = json!(10.375);
        assert_eq!(
            session.evaluate("fresh", &query, || false).unwrap()["result"]["evidence"]["fresh_solve_count"],
            3
        );
        assert_eq!(
            session.close("explicit").unwrap()["owned_numerical_resources_released"],
            true
        );
        assert!(session.evaluate("closed", &query, || false).is_err());
        assert!(worker::Session::new(&admitted, &root, worker::Limits::default()).is_err());
        let deadline_root = path.parent().unwrap().join("deadline");
        let mut expired = worker::Session::new(
            &admitted,
            &deadline_root,
            worker::Limits {
                query_seconds: 1e-20,
                session_seconds: 1e-20,
                ..worker::Limits::default()
            },
        )
        .unwrap();
        assert!(expired.evaluate("late", &query, || false).is_err());
        expired.close("deadline").unwrap();
    });
}

#[test]
fn physical_width_domain_refuses_dispersion_overlap_changed_roster_and_budget() {
    use metaclaw_harp::{scene::ScenePlan, whole_device::deployment};
    let v = fixture();
    let request = &v["request"];
    let plan = ScenePlan::from_request(
        &request["scene"],
        request.get("candidate"),
        &request["settings"],
    )
    .unwrap();
    assert!(
        plan.prepare_width_domain("missing", [9.5, 12.5], 512 << 20)
            .is_err()
    );
    assert!(plan.prepare_width_domain("insert", [9.5, 12.5], 1).is_err());
    assert!(
        plan.prepare_width_domain("insert", [11., 12.5], 512 << 20)
            .is_err()
    );
    assert!(
        plan.prepare_width_domain("insert", [9.5, 100.], 512 << 20)
            .is_err()
    );
    let mut scene = request["scene"].clone();
    scene["materials"][0]["loss"] = json!({"kind":"loss_tangent","tan_delta":0.001});
    let plan =
        ScenePlan::from_request(&scene, request.get("candidate"), &request["settings"]).unwrap();
    assert!(
        plan.prepare_width_domain("insert", [9.5, 12.5], 512 << 20)
            .is_err()
    );
    let mut scene = request["scene"].clone();
    scene["dielectrics"].as_array_mut().unwrap().push(json!({"id":"other","material_id":"insert-material","bounds_m":[0.0055,0.006,-0.004,0.004,0.,0.004]}));
    let plan =
        ScenePlan::from_request(&scene, request.get("candidate"), &request["settings"]).unwrap();
    assert!(
        plan.prepare_width_domain("insert", [9.5, 12.5], 512 << 20)
            .is_err()
    );
    call(|path, family, _, binding| {
        artifact::save(path, family, binding, Limits::default(), || false).unwrap();
        // Artifact's frequency subset is valid numerically, but this deployment
        // promises all requested scene frequencies and must refuse the mismatch.
        assert!(
            deployment::load(
                path,
                binding,
                "insert",
                [9.5, 12.5],
                deployment::Limits::default(),
                || false
            )
            .err()
            .unwrap()
            .contains("roster")
        );
        assert!(
            deployment::load(
                path,
                binding,
                "insert",
                [9.5, 12.5],
                deployment::Limits::default(),
                || true
            )
            .err()
            .unwrap()
            .contains("cancelled")
        );
    });
}
#[test]
fn roundtrip_reprojects_every_operator_and_reconstructs_exactly() {
    call(|path, family, width, binding| {
        let saved = artifact::save(path, family, binding, Limits::default(), || false).unwrap();
        let loaded = artifact::load(path, binding, width, Limits::default(), || false).unwrap();
        assert_eq!(loaded.manifest(), &saved);
        let projection = loaded.projection(256 << 20, || false).unwrap();
        let restored = ProjectedFamily::prepare(
            &projection,
            width,
            "coarse-original",
            [4e9, 8e9],
            256 << 20,
            ModelLimits::default(),
            || false,
        )
        .unwrap();
        let values = |f: &ProjectedFamily<'_, '_, '_>| {
            let mut out = vec![];
            let r = f
                .evaluate_fields(
                    10.375,
                    &[4.1e9, 5.9e9, 7.2e9],
                    FieldLimits {
                        row_chunk: 128,
                        ..FieldLimits::default()
                    },
                    ResponseLimits::default(),
                    |b| {
                        out.extend_from_slice(b.values);
                        Ok(())
                    },
                    || false,
                )
                .unwrap();
            (out, r.spectrum.s11)
        };
        assert_eq!(values(family), values(&restored));
        drop(restored);
        drop(projection);
        let online = loaded.into_online();
        assert_eq!(online.terminal(), family.model().terminal());
        assert_eq!(online.skew(), family.model().skew());
    });
}
#[test]
fn expected_source_and_band_binding_are_required() {
    call(|path, family, width, binding| {
        artifact::save(path, family, binding, Limits::default(), || false).unwrap();
        let altered = json!({"source":"different"});
        let wrong = Binding {
            physical_input: &altered,
            ..*binding
        };
        assert!(artifact::load(path, &wrong, width, Limits::default(), || false).is_err());
        let wrong = Binding {
            frequency_band_hz: [3e9, 9e9],
            ..*binding
        };
        assert!(artifact::load(path, &wrong, width, Limits::default(), || false).is_err());
    });
}
#[test]
fn equal_shape_rotated_basis_and_changed_reduced_word_are_refused() {
    call(|path, family, width, binding| {
        artifact::save(path, family, binding, Limits::default(), || false).unwrap();
        let basis = path.join("electric.f64");
        let before = fs::read(&basis).unwrap();
        let mut changed = before.clone();
        for row in changed.as_chunks_mut::<32>().0 {
            let raw: f64 = f64::from_le_bytes(row[..8].try_into().unwrap());
            row[..8].copy_from_slice(&(-raw).to_le_bytes());
        }
        fs::write(&basis, changed).unwrap();
        assert!(artifact::load(path, binding, width, Limits::default(), || false).is_err());
        fs::write(&basis, before).unwrap();
        change_word(&path.join("reduced.f64"), 7);
        assert!(artifact::load(path, binding, width, Limits::default(), || false).is_err());
    });
}
#[test]
fn changed_native_map_missing_marker_and_extra_payload_are_refused() {
    call(|path, family, width, binding| {
        artifact::save(path, family, binding, Limits::default(), || false).unwrap();
        let native = fs::read(path.join("native.u64")).unwrap();
        change_word(&path.join("native.u64"), 36);
        assert!(artifact::load(path, binding, width, Limits::default(), || false).is_err());
        fs::write(path.join("native.u64"), native).unwrap();
        let marker = fs::read(path.join("complete.json")).unwrap();
        fs::remove_file(path.join("complete.json")).unwrap();
        assert!(artifact::load(path, binding, width, Limits::default(), || false).is_err());
        fs::write(path.join("complete.json"), marker).unwrap();
        fs::write(path.join("extra.bin"), b"extra").unwrap();
        assert!(artifact::load(path, binding, width, Limits::default(), || false).is_err());
    });
}
#[test]
fn bounded_shape_and_partial_transaction_fail_closed_without_replacement() {
    call(|path, family, width, binding| {
        assert!(
            artifact::save(
                path,
                family,
                binding,
                Limits {
                    maximum_total_bytes: 1,
                    ..Limits::default()
                },
                || false
            )
            .is_err()
        );
        assert!(!path.exists());
        assert!(
            artifact::save(path, family, binding, Limits::default(), || path
                .join("electric.f64")
                .exists())
            .is_err()
        );
        assert!(path.exists());
        assert!(!path.join("complete.json").exists());
        assert!(artifact::load(path, binding, width, Limits::default(), || false).is_err());
        assert!(artifact::save(path, family, binding, Limits::default(), || false).is_err());
        let next = path.with_file_name("second");
        artifact::save(&next, family, binding, Limits::default(), || false).unwrap();
        let mut value: Value =
            serde_json::from_slice(&fs::read(next.join("manifest.json")).unwrap()).unwrap();
        value["electric_rank"] = json!(u64::MAX);
        for name in ["manifest.json", "complete.json"] {
            fs::write(next.join(name), serde_json::to_vec(&value).unwrap()).unwrap();
        }
        assert!(artifact::load(&next, binding, width, Limits::default(), || false).is_err());
    });
}
#[test]
fn truncated_nonfinite_and_unknown_schema_refuse() {
    call(|path, family, width, binding| {
        artifact::save(path, family, binding, Limits::default(), || false).unwrap();
        let b = path.join("magnetic.f64");
        let original = fs::read(&b).unwrap();
        fs::write(&b, &original[..original.len() - 1]).unwrap();
        assert!(artifact::load(path, binding, width, Limits::default(), || false).is_err());
        let mut nan = original.clone();
        nan[..8].copy_from_slice(&f64::NAN.to_le_bytes());
        fs::write(&b, nan).unwrap();
        assert!(artifact::load(path, binding, width, Limits::default(), || false).is_err());
        fs::write(&b, original).unwrap();
        let mut value: Value =
            serde_json::from_slice(&fs::read(path.join("manifest.json")).unwrap()).unwrap();
        value["unexpected"] = json!(true);
        for name in ["manifest.json", "complete.json"] {
            fs::write(path.join(name), serde_json::to_vec(&value).unwrap()).unwrap();
        }
        assert!(artifact::load(path, binding, width, Limits::default(), || false).is_err());
    });
}
#[cfg(windows)]
#[test]
fn actual_windows_junction_root_and_ancestor_are_refused() {
    call(|path, family, width, binding| {
        artifact::save(path, family, binding, Limits::default(), || false).unwrap();
        let alias = path.with_file_name("junction");
        let status = std::process::Command::new("cmd.exe")
            .args(["/d", "/c", "mklink", "/J"])
            .arg(alias.to_string_lossy().replace('/', "\\"))
            .arg(path.to_string_lossy().replace('/', "\\"))
            .output()
            .unwrap();
        assert!(
            status.status.success(),
            "{}",
            String::from_utf8_lossy(&status.stderr)
        );
        assert!(artifact::load(&alias, binding, width, Limits::default(), || false).is_err());
        let target = alias.join("child");
        assert!(artifact::save(&target, family, binding, Limits::default(), || false).is_err());
        fs::remove_dir(alias).unwrap();
        assert!(path.join("complete.json").is_file());
    });
}

#[test]
fn reduced_caller_fresh_counters_factor_reuse_and_fail_closed_query_replacement() {
    call(|path, family, width, binding| {
        use metaclaw_harp::whole_device::evaluator::{PreparedOnline, QUERY_SCHEMA};
        artifact::save(path, family, binding, Limits::default(), || false).unwrap();
        let loaded = artifact::load(path, binding, width, Limits::default(), || false).unwrap();
        let online = PreparedOnline::from_loaded(loaded).unwrap();
        let mut evaluator = online.evaluator(ResponseLimits::default()).unwrap();
        let q = json!({"schema":QUERY_SCHEMA,"family_id":binding.family_id,"width_mm":10.,"frequencies_hz":[4.1e9,5.9e9,7.2e9],"accuracy_policy":"diagnostic"});
        evaluator.set_query(&q, "cpu", "float64").unwrap();
        let first = evaluator.evaluate(|| false).unwrap();
        let second = evaluator.evaluate(|| false).unwrap();
        assert_eq!(first.spectrum.s11, second.spectrum.s11);
        assert_eq!(first.spectrum.fresh_solve_count, 1);
        assert_eq!(second.spectrum.fresh_solve_count, 2);
        assert!(!first.spectrum.same_operator_factors_reused);
        assert!(second.spectrum.same_operator_factors_reused);
        assert!(second.spectrum.reduced_states.is_none());
        for name in [
            "full_grid_update_calls",
            "full_grid_field_allocations",
            "operational_reference_solves",
            "basis_reconstructions",
        ] {
            assert_eq!(second.result["evidence"][name], 0);
        }
        let mut altered = q.clone();
        altered["width_mm"] = json!(11.);
        evaluator.set_query(&altered, "cpu", "float64").unwrap();
        let changed = evaluator.evaluate(|| false).unwrap();
        assert!(!changed.spectrum.same_operator_factors_reused);
        assert_eq!(changed.spectrum.fresh_solve_count, 3);
        assert!(evaluator.evaluate(|| true).is_err());
        assert_eq!(evaluator.fresh_solve_count(), 3);
        altered["path"] = json!("forbidden");
        assert!(evaluator.set_query(&altered, "cpu", "float64").is_err());
        assert!(evaluator.evaluate(|| false).is_err());
        assert!(evaluator.set_query(&q, "cuda", "float64").is_err());
        assert!(evaluator.set_query(&q, "cpu", "float32").is_err());
        for policy in ["engineering_validated_domain", "certified_pointwise"] {
            let mut strict = q.clone();
            strict["accuracy_policy"] = json!(policy);
            evaluator.set_query(&strict, "cpu", "float64").unwrap();
            assert!(evaluator.evaluate(|| false).is_err());
            assert_eq!(evaluator.fresh_solve_count(), 3);
        }
        evaluator.close();
        evaluator.close();
        assert!(evaluator.set_query(&q, "cpu", "float64").is_err());
        assert!(evaluator.evaluate(|| false).is_err());
    });
}
