//! Scene admission binds Python's duration policy to each actual native clock.
use metaclaw_harp::scene::ScenePlan;
use serde_json::{Value, json};

fn fixture(name: &str) -> Value {
    let text = match name {
        "small" => include_str!(
            "../../metaclaw-cuda/tests/fixtures/automatic_duration/small-cpu-early.json"
        ),
        "preset" => include_str!(
            "../../metaclaw-cuda/tests/fixtures/automatic_duration/metamaterial-cuda-default.json"
        ),
        _ => unreachable!(),
    };
    serde_json::from_str(text).unwrap()
}

fn plan(model: &Value) -> Result<ScenePlan, String> {
    ScenePlan::from_request(&model["scene"], model.get("candidate"), &model["settings"])
}

#[test]
fn scene_binds_python_policy_clock_and_exact_observation_schedule() {
    let fixture = fixture("small");
    let model = &fixture["model"];
    let expected = &fixture["expected"];
    let plan = plan(model).unwrap();
    let prepared = plan.prepare_forward(0).unwrap();
    let monitor = plan.duration_monitor(&prepared).unwrap().unwrap();
    let report = monitor.report();
    let mut device = plan.prepare_device_forward(0).unwrap().unwrap();
    let device_monitor = plan.duration_monitor_device(&device).unwrap().unwrap();
    assert_eq!(device_monitor.report(), report);
    assert_eq!(device_monitor.targets(), monitor.targets());
    let reference = &expected["automatic_duration"];
    let steps = expected["steps"].as_u64().unwrap() as usize;
    plan.validate_duration_report(&prepared, Some(reference), steps)
        .unwrap();
    plan.validate_duration_report_device(&device, Some(reference), steps)
        .unwrap();
    assert_eq!(
        plan.validate_duration_report(&prepared, Some(reference), steps + 1),
        plan.validate_duration_report_device(&device, Some(reference), steps + 1)
    );
    assert!(
        plan.validate_duration_report_device(&device, Some(reference), steps + 1)
            .is_err()
    );
    device.pulse.pop();
    assert_eq!(
        plan.validate_duration_report_device(&device, Some(reference), steps)
            .unwrap_err(),
        "automatic-duration prepared clock differs from admitted plan"
    );
    assert_eq!(plan.settings, model["settings"]);
    assert_eq!(plan.source().frequency_hz, prepared.source.frequency_hz);
    assert_eq!(plan.source().width_hz, prepared.source.width_hz);
    assert_eq!(plan.dt(), expected["dt_s"].as_f64().unwrap());
    assert!(monitor.max_steps() < plan.steps_per_forward());
    for key in [
        "policy",
        "max_steps",
        "sample_stride_steps",
        "initial_estimate",
    ] {
        assert_eq!(report[key], reference[key], "{key}");
    }
    let observed: Vec<_> = reference["decision_history"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row["steps"].as_u64().unwrap() as usize)
        .collect();
    assert_eq!(&monitor.targets()[..observed.len()], observed.as_slice());
    assert_eq!(
        monitor.targets().last(),
        Some(&monitor.max_steps()),
        "the final observation uses the floored cap"
    );
    assert!(observed.iter().any(|step| !step.is_multiple_of(128)));
    assert_eq!(
        plan.effective_settings()["automatic_duration"],
        reference["policy"]
    );
}

#[test]
fn preset_monitors_use_each_frequency_specific_forward() {
    let mut fixture = fixture("preset");
    for material in fixture["model"]["scene"]["materials"].as_array_mut().unwrap() {
        if material["loss"]["kind"] == "loss_tangent" {
            material["loss"]["model"] = json!("per_frequency");
        }
    }
    let plan = plan(&fixture["model"]).unwrap();
    let expected = fixture["expected"]["forwards"].as_array().unwrap();
    assert_eq!(plan.forward_count(), expected.len());
    let mut eligibility = Vec::new();
    for (index, expected) in expected.iter().enumerate() {
        let prepared = plan.prepare_forward(index).unwrap();
        assert_eq!(prepared.frequencies, vec![plan.frequencies()[index]]);
        let monitor = plan.duration_monitor(&prepared).unwrap().unwrap();
        let report = monitor.report();
        let device = plan.prepare_device_forward(index).unwrap().unwrap();
        let device_monitor = plan.duration_monitor_device(&device).unwrap().unwrap();
        assert_eq!(device.frequencies, prepared.frequencies);
        assert_eq!(device_monitor.report(), report);
        assert_eq!(device_monitor.targets(), monitor.targets());
        let terminal = &expected["automatic_duration"];
        let steps = terminal["actual_steps"].as_u64().unwrap() as usize;
        plan.validate_duration_report(&prepared, Some(terminal), steps)
            .unwrap();
        plan.validate_duration_report_device(&device, Some(terminal), steps)
            .unwrap();
        for key in [
            "policy",
            "max_steps",
            "sample_stride_steps",
            "initial_estimate",
        ] {
            assert_eq!(
                report[key], expected["automatic_duration"][key],
                "{index}: {key}"
            );
        }
        eligibility.push(monitor.first_eligible_s());
    }
    assert!(eligibility.windows(2).any(|pair| pair[0] != pair[1]));
}

#[test]
fn default_preset_uses_one_broadband_monitor_with_pole_state() {
    let fixture = fixture("preset");
    let plan = plan(&fixture["model"]).unwrap();
    assert_eq!(plan.forward_count(), 1);
    assert_eq!(plan.resource()["forward_count"], 1);
    let prepared = plan.prepare_forward(0).unwrap();
    assert_eq!(prepared.frequencies.as_slice(), plan.frequencies());
    assert!(prepared.dispersive.is_some());
    let monitor = plan.duration_monitor(&prepared).unwrap().unwrap();
    assert!(!monitor.targets().is_empty());
    assert_eq!(monitor.targets().last(), Some(&monitor.max_steps()));
    assert_eq!(monitor.report()["policy"], plan.effective_settings()["automatic_duration"]);
    assert_eq!(plan.source().frequency_hz, prepared.source.frequency_hz);
    assert_eq!(plan.source().width_hz, prepared.source.width_hz);
}

#[test]
fn malformed_policy_and_unallocated_horizon_are_refused_before_preparation() {
    let original = fixture("small")["model"].clone();
    for policy in [
        Value::Null,
        json!(false),
        json!(true),
        json!([]),
        json!({"unknown": 1}),
        json!({"samples_per_window": 2.0}),
        json!({"consecutive_passes": true}),
        json!({"min_ns": 2., "initial_ns": 1.}),
        json!({"max_observations": 1}),
    ] {
        let mut model = original.clone();
        model["settings"]["automatic_duration"] = policy.clone();
        assert!(plan(&model).is_err(), "{policy}");
    }
    let mut model = original.clone();
    model["settings"]["duration_ns"] = json!(0.5);
    assert_eq!(
        plan(&model).err().unwrap(),
        "already-allocated native horizon must cover the policy maximum"
    );
    let mut model = original.clone();
    model["settings"]["automatic_duration"]["max_observations"] = json!(2);
    assert_eq!(
        plan(&model).err().unwrap(),
        "sampling schedule exceeds finite observation cap"
    );
    let admitted = plan(&original).unwrap();
    let mut model = original;
    model["settings"]["source_frequency_hz"] = json!(0.6 / admitted.dt());
    assert_eq!(
        plan(&model).err().unwrap(),
        "native source center and every requested frequency must be strictly below Nyquist"
    );
}

#[test]
fn local_requests_cannot_hide_automatic_duration_behind_direct_fallback() {
    let fixture = fixture("small");
    let mut model = fixture["model"].clone();
    for mode in [
        "hybrid",
        "hybrid_response",
        "adaptive",
        "reduced",
        "whole_device_rom",
    ] {
        model["settings"]["harp_mode"] = json!(mode);
        assert_eq!(
            ScenePlan::from_mode_request(
                &model["scene"],
                model.get("candidate"),
                &model["settings"]
            )
            .err()
            .unwrap(),
            "Automatic duration requires explicit Direct propagation"
        );
        assert_eq!(
            plan(&model).err().unwrap(),
            "Automatic duration requires explicit Direct propagation"
        );
    }
    model["settings"]["harp_mode"] = json!("direct");
    let (plan, _) =
        ScenePlan::from_mode_request(&model["scene"], model.get("candidate"), &model["settings"])
            .unwrap();
    assert!(plan.automatic_duration().is_some());
}

#[test]
fn ordinary_scene_retains_allocation_settings_and_has_no_monitor() {
    let mut model = fixture("small")["model"].clone();
    model["settings"]
        .as_object_mut()
        .unwrap()
        .remove("automatic_duration");
    let plan = plan(&model).unwrap();
    assert!(plan.automatic_duration().is_none());
    assert!(
        plan.effective_settings()
            .get("automatic_duration")
            .is_none()
    );
    assert!(
        plan.duration_monitor(&plan.prepare_forward(0).unwrap())
            .unwrap()
            .is_none()
    );
    let device = plan.prepare_device_forward(0).unwrap().unwrap();
    assert!(plan.duration_monitor_device(&device).unwrap().is_none());
    plan.validate_duration_report_device(&device, None, plan.steps_per_forward())
        .unwrap();
    assert!(
        plan.validate_duration_report_device(&device, None, plan.steps_per_forward() - 1)
            .is_err()
    );
    assert_eq!(plan.settings, model["settings"]);
    assert_eq!(plan.steps_per_forward(), (2e-9 / plan.dt()).ceil() as usize);
}
