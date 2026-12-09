use super::*;

#[derive(Default)]
struct WriteProbe {
    bytes: Vec<u8>,
    writes: usize,
    flushes: usize,
    fail_write: Option<usize>,
    fail_flush: bool,
}
impl std::io::Write for WriteProbe {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.writes += 1;
        if self.fail_write == Some(self.writes) {
            return Err(std::io::Error::other("injected underlying write failure"));
        }
        self.bytes.extend_from_slice(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.flushes += 1;
        if self.fail_flush {
            return Err(std::io::Error::other("injected underlying flush failure"));
        }
        Ok(())
    }
}
fn nested_evidence() -> Value {
    json!({"canonical":{"bodies":(0..12000).map(|i|json!({"id":format!("body_{i}"),"bounds":[0.,1.,2.,3.,4.,5.],"material":{"epsilon":3.,"sigma":58000000.},"source":{"name":"source µm – unchanged","owners":["Q1","INPUT"]}})).collect::<Vec<_>>()}})
}
#[test]
fn file_generation_large_json_writes_scale_with_byte_chunks_not_tokens() {
    let value = nested_evidence();
    let mut expected = serde_json::to_vec_pretty(&value).unwrap();
    expected.push(b'\n');
    assert!(expected.len() > 2 * 1024 * 1024);
    let mut probe = WriteProbe::default();
    write_json_buffered(&mut probe, &value).unwrap();
    assert_eq!(probe.bytes, expected);
    assert_eq!(probe.flushes, 1);
    assert!(
        probe.writes
            <= (expected.len() + JSON_WRITE_BUFFER_BYTES - 1) / JSON_WRITE_BUFFER_BYTES + 1,
        "{} underlying writes for {} bytes",
        probe.writes,
        expected.len()
    );
    assert!(
        probe.writes < 120,
        "Must not emit per-token or per-body writes"
    );
}
#[test]
fn file_generation_buffered_write_and_flush_failures_never_acknowledge_success() {
    let value = nested_evidence();
    let mut failed_write = WriteProbe {
        fail_write: Some(2),
        ..Default::default()
    };
    let error = write_json_buffered(&mut failed_write, &value).unwrap_err();
    assert!(error.message.contains("write failure"));
    assert_eq!(
        failed_write.writes, 2,
        "No implicit destructor retry after failure"
    );
    assert_eq!(failed_write.flushes, 0);
    let mut failed_flush = WriteProbe {
        fail_flush: true,
        ..Default::default()
    };
    let error = write_json_buffered(
        &mut failed_flush,
        &json!({"small":"complete bytes are not a flush receipt"}),
    )
    .unwrap_err();
    assert!(error.message.contains("flush failure"));
    assert_eq!(failed_flush.flushes, 1);
    assert_eq!(failed_flush.writes, 1);
}

fn template() -> Template {
    Template {
        id: "HEX_1P8MM".into(),
        source: PathBuf::from("D:/Templates/one.aedt"),
        single_file: true,
        facts: json!({"hole_flat_to_flat_mm":1.8,"thickness_mm":1.0}),
        limitations: vec!["Global XY phase binding pending".into()],
        prior_native_evidence: vec![],
        setup_binding: None,
    }
}
fn plan(frequency: Option<f64>) -> Plan {
    Plan {
        schema: PLAN_SCHEMA.into(),
        template_id: Some("HEX_1P8MM".into()),
        setup_frequency_ghz: frequency,
        message: "Use the exact declared template.".into(),
    }
}
fn inspection() -> Value {
    json!({"designs":[{"name":"Screen","setups":[{"name":"Pilot81","frequency":"81GHz"}]}],
        "block_paths":[["AnsoftProject","HFSSModel","AnalysisSetup","SolveSetups","Pilot81"]],
        "setup_binding_text":"Frequency='81GHz'"})
}

#[test]
fn file_generation_explicit_opt_in_refuses_other_actions_and_edit_mix() {
    assert!(!enabled(&json!({})).unwrap());
    assert!(enabled(&json!({"file_generation":{"schema":FLAG_SCHEMA,"enabled":true}})).unwrap());
    for context in [
        json!({"file_generation":{"schema":FLAG_SCHEMA,"enabled":false}}),
        json!({"file_generation":{"schema":"other","enabled":true}}),
        json!({"file_generation":{"schema":FLAG_SCHEMA,"enabled":true,"solve":true}}),
        json!({"file_generation":{"schema":FLAG_SCHEMA,"enabled":true},"editing":{}}),
    ] {
        assert!(enabled(&context).is_err());
    }
}

#[test]
fn file_generation_model_has_only_catalog_template_and_saved_frequency_authority() {
    let valid = json!({"schema":PLAN_SCHEMA,"template_id":"HEX_1P8MM","setup_frequency_ghz":80.5,"message":"Requested exact geometry."});
    assert_eq!(
        decode_plan(&valid.to_string(), &[template()], false)
            .unwrap()
            .template_id
            .as_deref(),
        Some("HEX_1P8MM")
    );
    for (key, value) in [
        ("template_id", json!("../../foreign")),
        ("schema", json!("other")),
        ("setup_frequency_ghz", json!(-1)),
        ("setup_frequency_ghz", json!(1001)),
        ("shell", json!("powershell")),
        ("output", json!("D:/foreign.aedt")),
        ("message", json!("")),
    ] {
        let mut bad = valid.clone();
        bad[key] = value;
        assert!(
            decode_plan(&bad.to_string(), &[template()], false).is_err(),
            "field {key}"
        );
    }
    assert!(decode_plan(&valid.to_string(), &[template()], true).is_err());
    let duplicate = r#"{"schema":"metahz.aedt-project-file-plan/1","template_id":"HEX_1P8MM","template_id":"other","setup_frequency_ghz":null,"message":"A"}"#;
    assert!(decode_plan(duplicate, &[template()], false).is_err());
}

#[test]
fn file_generation_unsupported_model_request_can_clarify_without_file_dispatch() {
    let text=json!({"schema":PLAN_SCHEMA,"template_id":null,"setup_frequency_ghz":null,"message":"No matching geometry recipe exists."}).to_string();
    assert!(
        decode_plan(&text, &[template()], false)
            .unwrap()
            .template_id
            .is_none()
    );
}

#[test]
fn file_generation_recipe_uses_actual_hierarchical_setup_selector_and_assertion() {
    let request = request_for(
        &template(),
        Path::new("D:/Owned/new.aedt"),
        &plan(Some(80.5)),
        &inspection(),
    )
    .unwrap();
    assert_eq!(
        request["operations"][0]["selector"]["path"],
        inspection()["block_paths"][0]
    );
    assert_eq!(request["operations"][0]["old"], "Frequency='81GHz'");
    assert_eq!(request["operations"][0]["new"], "Frequency='80.5GHz'");
    assert_eq!(request["operations"][0]["expected_count"], 1);
    assert_eq!(request["assertions"][0]["text"], "Frequency='80.5GHz'");
    assert!(request.get("solve").is_none());
    assert!(request.get("python").is_none());
}

#[test]
fn file_generation_copy_preserves_definitions_and_geometry_draft_status() {
    let request = request_for(
        &template(),
        Path::new("D:/Owned/new.aedt"),
        &plan(None),
        &json!({"designs":[{"setups":[]}]}),
    )
    .unwrap();
    assert_eq!(request["operations"], json!([]));
    assert_eq!(request["assertions"], json!([]));
    let request = request_for(
        &template(),
        Path::new("D:/Owned/new.aedt"),
        &plan(Some(81.)),
        &inspection(),
    )
    .unwrap();
    assert_eq!(request["operations"], json!([]));
    assert!(
        request_for(
            &template(),
            Path::new("D:/Owned/new.aedt"),
            &plan(Some(81.)),
            &json!({"designs":[{"setups":[]}]})
        )
        .is_err()
    );
}

#[test]
fn file_generation_ambiguous_or_missing_native_setup_paths_refuse() {
    let mut value = inspection();
    value["block_paths"] = json!([]);
    assert!(
        request_for(
            &template(),
            Path::new("D:/Owned/new.aedt"),
            &plan(Some(80.)),
            &value
        )
        .is_err()
    );
    value["block_paths"] = json!([
        inspection()["block_paths"][0],
        inspection()["block_paths"][0]
    ]);
    assert!(
        request_for(
            &template(),
            Path::new("D:/Owned/new.aedt"),
            &plan(Some(80.)),
            &value
        )
        .is_err()
    );
}

#[test]
fn file_generation_template_identifiers_cannot_escape_owned_output_directory() {
    assert!(safe_id("HEX_1P8MM"));
    for id in ["", "..", "a/b", "a\\b", "C:other", " x", "x.aedt", "x\0"] {
        assert!(!safe_id(id), "{id:?}");
    }
}

#[test]
fn file_generation_preview_stage_is_explicit_and_legacy_generate_is_preserved() {
    let mut context = json!({"file_generation":{"schema":FLAG_SCHEMA,"enabled":true}});
    assert!(enabled(&context).unwrap());
    assert!(!preview_requested(&context));
    context["file_generation"]["stage"] = json!("preview");
    assert!(enabled(&context).unwrap());
    assert!(preview_requested(&context));
    context["file_generation"]["stage"] = json!("generate");
    assert!(enabled(&context).unwrap());
    assert!(!preview_requested(&context));
    context["file_generation"]["stage"] = json!("solve");
    assert!(enabled(&context).is_err());
}

struct PreviewFixture {
    root: PathBuf,
}
impl PreviewFixture {
    fn new() -> Self {
        let mut random = [0u8; 16];
        getrandom::fill(&mut random).unwrap();
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tmp")
            .join(format!(
                "aedt-preview-{}",
                random
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect::<String>()
            ));
        fs::create_dir(&root).unwrap();
        fs::create_dir(root.join("scripts")).unwrap();
        fs::write(
            root.join("source.aedt"),
            b"Source bytes retained exactly; never executed",
        )
        .unwrap();
        fs::write(root.join("SKILL.md"), b"File-only skill").unwrap();
        fs::write(
            root.join("scripts/aedt_file.py"),
            b"File-only helper fixture; never executed",
        )
        .unwrap();
        Self { root }
    }
    fn binding(&self) -> TemplateBinding {
        let mut template = template();
        template.source = self.root.join("source.aedt");
        template.facts["geometry"] = json!({"kind":"periodic_hex_screen","screen_polygons":[{"exterior_xy_mm":[[0,0],[1,0],[0,1]]}]});
        let request=Request::parse(json!({"request_id":"a".repeat(32),"messages":[{"role":"user","content":"Prepare a preview only."}],
            "context":{"file_generation":{"schema":FLAG_SCHEMA,"enabled":true,"stage":"preview"}}})).unwrap();
        let config = Config {
            python: self.root.join("unused-python.exe"),
            repository: self.root.clone(),
            skill_root: self.root.clone(),
            catalog: self.root.join("catalog.json"),
            output_root: self.root.join("not-created"),
        };
        make_binding(
            config,
            vec![template],
            plan(Some(81.)),
            &request,
            ModelEvidence {
                model: json!({"provider":"ollama","model":"local-llama"}),
                skill: "File-only skill".into(),
                usage: json!({"requests":1}),
                transport: json!({"inference":"fixture; no request"}),
            },
        )
        .unwrap()
    }
}
impl Drop for PreviewFixture {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.root).unwrap();
    }
}

#[test]
fn file_generation_preview_binds_full_display_facts_without_output_or_helper_dispatch() {
    let fixture = PreviewFixture::new();
    let binding = fixture.binding();
    assert_eq!(binding.preview["schema"], "metahz.aedt-design-preview/1");
    assert_eq!(
        binding.preview["facts"]["geometry"]["screen_polygons"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    assert_eq!(binding.preview["file_created"], false);
    assert_eq!(binding.preview["native_launches"], 0);
    assert_eq!(binding.preview["model"]["model"], "local-llama");
    assert!(!binding.config.output_root.exists());
    assert_eq!(
        fs::read(&binding.template.source).unwrap(),
        binding.source_snapshot
    );
    assert_eq!(fs::read_dir(&fixture.root).unwrap().count(), 3);
}

#[test]
fn file_generation_export_refuses_changed_source_skill_or_helper_without_hash_audit() {
    let fixture = PreviewFixture::new();
    let binding = fixture.binding();
    assert!(binding.validate_files().is_ok());
    for (path, bytes) in [
        (&binding.template.source, binding.source_snapshot.as_slice()),
        (
            &fixture.root.join("SKILL.md"),
            binding.skill_snapshot.as_slice(),
        ),
        (
            &fixture.root.join("scripts/aedt_file.py"),
            binding.helper_snapshot.as_slice(),
        ),
    ] {
        fs::write(path, b"changed input").unwrap();
        assert!(binding.validate_files().is_err());
        fs::write(path, bytes).unwrap();
    }
    assert!(!binding.config.output_root.exists());
}

#[test]
fn file_generation_export_refuses_config_paths_or_catalog_fact_changes() {
    let fixture = PreviewFixture::new();
    let binding = fixture.binding();
    assert!(
        binding
            .validate_context(&binding.config, &binding.templates)
            .is_ok()
    );
    let mut changed = binding.config.clone();
    changed.output_root = fixture.root.join("different-target");
    assert!(
        binding
            .validate_context(&changed, &binding.templates)
            .is_err()
    );
    let mut changed = binding.templates.clone();
    changed[0].facts["hole_flat_to_flat_mm"] = json!(3.7);
    assert!(binding.validate_context(&binding.config, &changed).is_err());
    changed = binding.templates.clone();
    changed[0].source = fixture.root.join("other.aedt");
    assert!(binding.validate_context(&binding.config, &changed).is_err());
    assert!(!binding.config.output_root.exists());
}

#[test]
fn file_generation_model_summary_omits_display_mesh_but_preserves_design_facts() {
    let fixture = PreviewFixture::new();
    let binding = fixture.binding();
    let summary = model_template(&binding.template);
    assert_eq!(summary["facts"]["hole_flat_to_flat_mm"], 1.8);
    assert_eq!(summary["facts"]["geometry_kind"], "periodic_hex_screen");
    assert!(summary.to_string().find("screen_polygons").is_none());
    assert!(!summary.to_string().contains("source.aedt"));
}

#[test]
fn file_generation_output_hierarchy_contains_model_setup_and_materials_not_environments() {
    let paths = json!({"block_paths":[["AnsoftProject"],["AnsoftProject","HFSSEnvironment"],
        ["AnsoftProject","Definitions","Materials","conductive_pla"],
        ["AnsoftProject","HFSSModel","ModelSetup","GeometryCore"],
        ["AnsoftProject","HFSSModel","BoundarySetup","P1"],
        ["AnsoftProject","HFSSModel","AnalysisSetup","SolveSetups","Pilot81"],
        ["AnsoftProject","HFSSModel","DisplayMap"]]});
    let hierarchy = focused_hierarchy(&paths);
    assert_eq!(hierarchy.len(), 4);
    assert!(hierarchy.iter().any(|p| p.ends_with("Pilot81")));
    assert!(
        !hierarchy
            .iter()
            .any(|p| p.contains("Environment") || p.contains("DisplayMap"))
    );
}

fn reference_template() -> Template {
    let mut value = template();
    value.id = "HEX_REFERENCE".into();
    value.setup_binding = Some(SetupBinding {
        setup_name: "Setup1".into(),
        saved_frequency_ghz: 80.,
    });
    value
}
fn reference_inspection() -> Value {
    json!({"designs":[{"name":"Reference","setups":[{"name":"Setup1","frequency":"80GHz"}]}],
        "block_paths":[["AnsoftProject","HFSSModel","AnalysisSetup","SolveSetups","Setup1"]],
        "setup_binding_text":"Frequency='80GHz'\nRangeStart='77GHz'\nRangeEnd='85GHz'"})
}

#[test]
fn file_generation_reviewed_setup_binding_supports_setup1_80_and_equal_copy() {
    let template = reference_template();
    let mut model_plan = plan(Some(80.));
    model_plan.template_id = Some(template.id.clone());
    let request = request_for(
        &template,
        Path::new("D:/Owned/reference.aedt"),
        &model_plan,
        &reference_inspection(),
    )
    .unwrap();
    assert_eq!(request["operations"], json!([]));
    assert_eq!(request["assertions"], json!([]));
    model_plan.setup_frequency_ghz = Some(82.);
    let request = request_for(
        &template,
        Path::new("D:/Owned/reference.aedt"),
        &model_plan,
        &reference_inspection(),
    )
    .unwrap();
    assert_eq!(request["operations"][0]["old"], "Frequency='80GHz'");
    assert_eq!(request["operations"][0]["new"], "Frequency='82GHz'");
    assert_eq!(request["operations"][0]["selector"]["path"][4], "Setup1");
    model_plan.setup_frequency_ghz = None;
    assert_eq!(
        request_for(
            &template,
            Path::new("D:/Owned/reference.aedt"),
            &model_plan,
            &reference_inspection()
        )
        .unwrap()["operations"],
        json!([])
    );
}

#[test]
fn file_generation_saved_setup_binding_compares_quantities_without_changing_edit_identity() {
    for literal in [
        "80.000GHz",
        " 8.0e1 GHz ",
        "80000MHz",
        "80000000000Hz",
        "79.99999999999999GHz",
    ] {
        let mut inspected = reference_inspection();
        inspected["designs"][0]["setups"][0]["frequency"] = json!(literal);
        let (_, exact_old_text) = setup_selector(&reference_template(), &inspected).unwrap();
        assert_eq!(exact_old_text, format!("Frequency='{literal}'"));
    }
    for literal in [
        "80MHz",
        "80mm",
        "80",
        "NaNGHz",
        "1e309GHz",
        "1e-999GHz",
        "setup_frequency",
    ] {
        let mut inspected = reference_inspection();
        inspected["designs"][0]["setups"][0]["frequency"] = json!(literal);
        assert!(
            setup_selector(&reference_template(), &inspected).is_err(),
            "{literal}"
        );
    }
}

#[test]
fn file_generation_reviewed_setup_binding_rejects_ambiguity_wrong_frequency_and_literal_counts() {
    let template = reference_template();
    for kind in 0..6 {
        let mut inspected = reference_inspection();
        match kind {
            0 => inspected["designs"][0]["setups"][0]["frequency"] = json!("60GHz"),
            1 => {
                inspected["block_paths"] = json!([
                    reference_inspection()["block_paths"][0],
                    reference_inspection()["block_paths"][0]
                ])
            }
            2 => inspected["setup_binding_text"] = json!("Frequency='80GHz'\nFrequency='80GHz'"),
            3 => inspected["setup_binding_text"] = json!("Frequency='60GHz'"),
            4 => {
                inspected["designs"][0]["setups"] = json!([{"name":"Setup1","frequency":"80GHz"},{"name":"Setup1","frequency":"80GHz"}])
            }
            _ => {
                inspected["block_paths"] = json!([[
                    "AnsoftProject",
                    "HFSSEnvironment",
                    "AnalysisSetup",
                    "SolveSetups",
                    "Setup1"
                ]])
            }
        }
        assert!(
            request_for(
                &template,
                Path::new("D:/Owned/reference.aedt"),
                &plan(Some(80.)),
                &inspected
            )
            .is_err(),
            "case {kind}"
        );
    }
}

#[test]
fn file_generation_saved_setup_binding_is_closed_trusted_catalog_data() {
    let parsed: SetupBinding =
        serde_json::from_value(json!({"setup_name":"Setup1","saved_frequency_ghz":80})).unwrap();
    assert!(parsed.validate().is_ok());
    assert!(
        serde_json::from_value::<SetupBinding>(
            json!({"setup_name":"Setup1","saved_frequency_ghz":80,"target":"D:/foreign.aedt"})
        )
        .is_err()
    );
    for name in [
        "",
        "  ",
        "../Setup1",
        "Setup1/other",
        "Setup1\\other",
        "Setup\n1",
    ] {
        assert!(
            SetupBinding {
                setup_name: name.into(),
                saved_frequency_ghz: 80.
            }
            .validate()
            .is_err()
        );
    }
    assert!(
        SetupBinding {
            setup_name: "Setup1".into(),
            saved_frequency_ghz: f64::NAN
        }
        .validate()
        .is_err()
    );
}
