use metaclaw_hfss::native::resources::{self, Discrete, Expected, ReadRequest};
use serde_json::{Value, json};
use std::{fs, path::PathBuf};

const PROFILE: &str = include_str!(
    "../../../python/simulation/tests/fixtures/canonical-design/v242-manual-discrete9.prof"
);
fn expected() -> Expected {
    Expected {
        project: "CanonicalDesign".into(),
        design: "HFSSDesign1".into(),
        setup: "study_design".into(),
        frequency: "77GHz".into(),
        minimum_adaptive_passes: 2,
        discrete_profile_contract: Some(Discrete {
            schema: resources::DISCRETE_SCHEMA.into(),
            sweep: "DesignSweep".into(),
            excitation_count: 2,
            frequency_hz: (0..9).map(|i| 69.3e9 + 1.925e9 * i as f64).collect(),
        }),
    }
}
fn changed_cases() -> Vec<(&'static str, String)> {
    let mut cases = vec![("accepted_original", PROFILE.to_owned())];
    for (label, from, to) in [
        (
            "wrong_first_frequency",
            "Frequency - 84.7GHz",
            "Frequency - 84.6GHz",
        ),
        (
            "missing_frequency",
            "Frequency - 82.775GHz",
            "Missing - 82.775GHz",
        ),
        ("wrong_count", "9 Frequencies", "8 Frequencies"),
        (
            "bad_cache",
            "Frequency: 77GHz has already been solved",
            "Frequency: 78GHz has already been solved",
        ),
        (
            "extra_cache",
            "Frequency: 77GHz has already been solved",
            "Frequency: 77GHz has already been solved\n Frequency: 84.7GHz has already been solved",
        ),
        ("wrong_cores", "Type: DCA, Cores: 4", "Type: DCA, Cores: 8"),
        (
            "wrong_summary",
            "Total number of cores: 4",
            "Total number of cores: 8",
        ),
        ("wrong_tasks", "Tasks: 1", "Tasks: 2"),
        ("automatic", "Type: Manual", "Type: Auto"),
        (
            "explicit_auto",
            "  Two Level",
            " UseAutoSettings=true\n  Two Level",
        ),
        ("nonzero_gpu", "  Two Level", "  GPU  GPUs: 1\n  Two Level"),
        ("malformed_gpu", "  Two Level", "  GPU enabled\n  Two Level"),
        ("bad_terminal", "Normal Completion", "Abnormal Completion"),
        ("missing_recovery", "  Field Recovery", "  Recovery omitted"),
        ("wrong_excitations", "Excitations: 2", "Excitations: 1"),
        (
            "other_sweep",
            "Solution - DesignSweep",
            "Solution - OtherSweep",
        ),
        ("missing_matrix", "  Matrix Solve", "  Matrix missing"),
        (
            "wrong_project",
            "Project: CanonicalDesign",
            "Project: Another",
        ),
        ("wrong_design", "Design: HFSSDesign1", "Design: HFSSDesign2"),
        (
            "wrong_setup",
            "Solution setup: study_design",
            "Solution setup: Another",
        ),
        (
            "missing_adaptive_pass",
            "Adaptive Pass 3",
            "Adaptive Pass 4",
        ),
        (
            "duplicate_adaptive_pass",
            "Adaptive Pass 3",
            "Adaptive Pass 2",
        ),
        (
            "adaptive_frequency",
            "Frequency: 77GHz",
            "Frequency: 77.000000000000000001GHz",
        ),
    ] {
        cases.push((label, PROFILE.replace(from, to)));
    }
    cases.push(("duplicate_process", format!("{PROFILE}{PROFILE}")));
    cases.push((
        "exact_decimal_units",
        PROFILE.replace("Frequency: 77GHz", "Frequency: 77000MHz"),
    ));
    cases.push((
        "zero_gpu",
        PROFILE.replace("  Two Level", "  GPU  GPUs: 0\n  Two Level"),
    ));
    let (a, b) = PROFILE.split_once("  Solution - DesignSweep").unwrap();
    for (label, from, to) in [
        ("sweep_cores", "Cores: 4", "Cores: 8"),
        (
            "sweep_processes",
            "Max number of processes/frequency: 1",
            "Max number of processes/frequency: 2",
        ),
        (
            "sweep_summary",
            "Total number of cores: 4",
            "Total number of cores: 8",
        ),
        ("sweep_sources", "Excitations: 2", "Excitations: 1"),
        ("sweep_matrix", "  Matrix Solve", "  Matrix missing"),
        (
            "sweep_recovery",
            "  Field Recovery",
            "  Field recovery omitted",
        ),
    ] {
        cases.push((
            label,
            format!("{a}  Solution - DesignSweep{}", b.replacen(from, to, 1)),
        ));
    }
    cases
}
#[test]
fn retained_native_profile_and_original_adversaries() {
    for (label, text) in changed_cases() {
        let actual = resources::assess_profile(text.as_bytes(), &expected());
        assert_eq!(
            actual.is_ok(),
            ["accepted_original", "exact_decimal_units", "zero_gpu"].contains(&label),
            "{label}: {actual:?}"
        );
    }
    let result = resources::assess_profile(PROFILE.as_bytes(), &expected()).unwrap();
    assert_eq!(result["adaptive_pass_count"], 3);
    assert_eq!(
        result["discrete_sweep"]["matrix_rows"]
            .as_array()
            .unwrap()
            .len(),
        8
    );
    assert_eq!(
        result["discrete_sweep"]["frequency_observations"]
            .as_array()
            .unwrap()
            .len(),
        9
    );
    assert_eq!(
        result["discrete_sweep"]["stored_field_presence_verified"],
        false
    );
}
#[test]
fn no_discrete_contract_does_not_accept_a_sweep_or_changed_roster() {
    let mut e = expected();
    e.discrete_profile_contract = None;
    assert!(resources::assess_profile(PROFILE.as_bytes(), &e).is_err());
    let mut e = expected();
    e.discrete_profile_contract.as_mut().unwrap().frequency_hz[1] += 1e6;
    assert!(resources::assess_profile(PROFILE.as_bytes(), &e).is_err());
    let mut e = expected();
    e.discrete_profile_contract
        .as_mut()
        .unwrap()
        .excitation_count = 1;
    assert!(resources::assess_profile(PROFILE.as_bytes(), &e).is_err());
    let mut e = expected();
    e.minimum_adaptive_passes = 4;
    assert!(resources::assess_profile(PROFILE.as_bytes(), &e).is_err());
}
#[test]
fn one_frequency_native_adaptive_cache_is_not_a_second_solve() {
    let (a, b) = PROFILE.split_once("  Solution - DesignSweep").unwrap();
    let (_, tail) = b.split_once("  Solution - DesignSweep").unwrap();
    let replaced_tail=tail.replace("  Frequency Sweep                                      Elapsed Time: 00:05:47, Average memory/process: 6.6 GB, Max memory/process: 6.6 GB, Max number of processes/frequency: 1, Total number of cores: 4","  Frequency Sweep                                      Elapsed Time: 00:00:00, Total Memory: 0 Bytes");
    let text = format!(
        "{a}  Solution - DesignSweep  Discrete HFSS Frequency Sweep\n  Single frequency simulation at 77GHz\n  Frequency: 77GHz has already been solved\n  Solution - DesignSweep{replaced_tail}"
    );
    let mut e = expected();
    e.discrete_profile_contract.as_mut().unwrap().frequency_hz = vec![77e9];
    let actual = resources::assess_profile(text.as_bytes(), &e).unwrap();
    assert_eq!(
        actual["discrete_sweep"]["reused_current_adaptive_solution_only"],
        true
    );
    assert_eq!(actual["discrete_sweep"]["matrix_rows"], json!([]));
    assert!(
        resources::assess_profile(
            text.replace("Total Memory: 0 Bytes", "Total Memory: 1 Bytes")
                .as_bytes(),
            &e
        )
        .is_err()
    );
}
#[test]
fn original_scene_binds_profile_frequency_mode_count_and_policy() {
    use metaclaw_hfss::native::{scene, scripting::Args, wire};
    for raw in [
        include_str!("fixtures/canonical_filter_scene.json"),
        include_str!("fixtures/canonical_hollow_scene.json"),
    ] {
        let p = scene::Preparation {
            schema: scene::SCHEMA.into(),
            run_root: std::env::temp_dir().join("resource33"),
            project_name: "Canonical".into(),
            design_name: "Design1".into(),
            simir: serde_json::from_str(raw).unwrap(),
        };
        let e = Expected::from_scene(&p).unwrap();
        assert_eq!(e.project, "Canonical");
        assert_eq!(e.design, "Design1");
        assert_eq!(e.minimum_adaptive_passes, 2);
        assert_eq!(e.discrete_profile_contract.unwrap().excitation_count, 2);
    }
    let call = wire::ExportProfile {
        setup: "Setup1".into(),
        variation: String::new(),
        path: "C:/owned/one.prof".into(),
        overwrite: 0,
    };
    assert_eq!(
        call.args().unwrap(),
        vec![
            json!("Setup1"),
            json!(""),
            json!("C:/owned/one.prof"),
            json!(0)
        ]
    );
    assert_eq!(
        wire::Method::ExportProfile.path(),
        "/aedt.hfss.design.HfssDesignIDL/ExportProfile"
    );
}

#[test]
fn canonical_study_contract_is_exact_and_bounded() {
    let study = json!({"sweeps":[{"name":"DesignSweep","sweep_type":"Discrete","start":{"value":69.3,"unit":"GHz"},"stop":{"value":84.7,"unit":"GHz"},"points":9}]});
    assert_eq!(
        Discrete::from_study(&study, 2).unwrap(),
        expected().discrete_profile_contract.unwrap()
    );
    let mut explicit = study.clone();
    let s = &mut explicit["sweeps"][0];
    s.as_object_mut().unwrap().remove("start");
    s.as_object_mut().unwrap().remove("stop");
    s.as_object_mut().unwrap().remove("points");
    s["frequencies"] = json!([{"value":77,"unit":"GHz"}]);
    assert_eq!(
        Discrete::from_study(&explicit, 2).unwrap().frequency_hz,
        vec![77e9]
    );
    explicit["sweeps"][0]["points"] = json!(9);
    assert!(Discrete::from_study(&explicit, 2).is_err());
    assert!(Discrete::from_study(&study, 0).is_err());
    let mut study = study;
    study["sweeps"][0]["points"] = json!(true);
    assert!(Discrete::from_study(&study, 2).is_err());
}
#[test]
fn manual_acf_is_verified_without_applying_it() {
    let text = "$begin 'DSOConfig'\nConfigName='OwnedConfig'\nDesignType='HFSS'\n$begin 'DSOMachineInfo'\nMachineName='localhost'\nNumEngines=1\nNumCores=4\nIsEnabled=true\nRAMPercent=90\nNumJobCores=0\nNumGPUs=0\nUseAutoSettings=false\nNumVariationsToDistribute=1\n$end 'DSOMachineInfo'\n$end 'DSOConfig'\n";
    let result = resources::assess_manual_acf(text.as_bytes(), "OwnedConfig").unwrap();
    assert_eq!(result["configuration_applied"], false);
    for (a, b) in [
        ("NumCores=4", "NumCores=8"),
        ("NumGPUs=0", "NumGPUs=1"),
        ("UseAutoSettings=false", "UseAutoSettings=true"),
        ("ConfigName='OwnedConfig'", "ConfigName='Other'"),
    ] {
        assert!(
            resources::assess_manual_acf(text.replace(a, b).as_bytes(), "OwnedConfig").is_err()
        );
    }
    assert!(
        resources::assess_manual_acf(format!("{text}NumCores=4\n").as_bytes(), "OwnedConfig")
            .is_err()
    );
}
#[test]
fn readback_rejects_scope_changes_and_corruption() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tmp")
        .join(format!("resource-profile-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let path = dir.join("observed.prof");
    fs::write(&path, PROFILE).unwrap();
    let mut request = ReadRequest {
        schema: resources::PROFILE_SCHEMA.into(),
        source_run_id: "retained-native-profile".into(),
        owner_root: dir.clone(),
        profile_file: path.clone(),
        expected: expected(),
    };
    let result = resources::read(&request).unwrap();
    assert_eq!(result["native_launches"], 0);
    request.profile_file = dir.parent().unwrap().join("foreign.prof");
    assert!(resources::read(&request).is_err());
    request.profile_file = path.clone();
    fs::write(&path, PROFILE.replace("Cores: 4", "Cores: 8")).unwrap();
    assert!(resources::read(&request).is_err());
    fs::remove_file(path).unwrap();
    fs::remove_dir(dir).unwrap();
}
#[test]
#[ignore = "Explicit retained-data differential export only; never launches a solver"]
fn emit_original_differential_cases() {
    let target = std::env::var("METACLAW_RESOURCE_CASES").expect("Explicit output path");
    let cases = changed_cases()
        .into_iter()
        .map(|(label, text)| {
            let result = resources::assess_profile(text.as_bytes(), &expected());
            json!({"label":label,"profile":text,"accepted":result.is_ok(),"observed":result.ok()})
        })
        .collect::<Vec<Value>>();
    let output = json!({"expected":expected(),"cases":cases});
    let mut f = fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(target)
        .unwrap();
    serde_json::to_writer_pretty(&mut f, &output).unwrap();
    f.sync_all().unwrap();
}
