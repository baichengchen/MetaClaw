//! Unit Cell scope fixtures. The model endpoint is the canned loopback protocol
//! server of the parent tests; no installed model or worker is called.
use super::*;

/// One malformation applied to a valid request.
type Edit = Box<dyn Fn(&mut Value)>;

fn fixture(default_model: &str, base_url: &str) -> (State, std::path::PathBuf) {
    let path = std::env::current_dir().unwrap().join("tmp").join(format!(
        "unit-cell-scope-{}",
        super::super::super::id().unwrap()
    ));
    std::fs::create_dir_all(&path).unwrap();
    let mut tools = serde_json::Map::new();
    for (id, enabled, solver) in [
        ("unit_cell", true, "hfss_simir"),
        ("ris", false, "sionna"),
        ("filter", false, "filterlib"),
        ("antenna", true, "harp_v1"),
        ("calculator", true, "analytical_rf"),
        ("simulation", true, "skill_profile"),
    ] {
        tools.insert(id.into(), json!({"llm":{"provider":if enabled {"runtime"} else {"none"},"model":""},"solver":solver}));
    }
    tools["antenna"]["llm"] = json!({"provider":"ollama","model":"antenna-choice"});
    let saved = json!({"revision":7,"default_llm":{"provider":if default_model.is_empty(){"none"}else{"ollama"},"model":default_model},"tools":tools});
    std::fs::write(
        path.join("setup.yaml"),
        serde_yaml_ng::to_string(&saved).unwrap(),
    )
    .unwrap();
    let models = crate::suite_service::models::Models::open(crate::suite_service::models::Config {
        setup_path: path.join("setup.yaml"),
        local_base_url: base_url.into(),
        remote: None,
    })
    .unwrap();
    let mut state = super::super::super::tests::lifecycle_fixture(path.clone());
    state.suite_models = Some(models);
    (state, path)
}
fn clean(state: State, path: std::path::PathBuf) {
    drop(state);
    assert!(path.starts_with(std::env::current_dir().unwrap().join("tmp")));
    std::fs::remove_dir_all(path).unwrap();
}
fn context() -> Value {
    json!({"project_id":"unit-cell","project_name":"MilliMirror cell","context_kind":"Unit Cell Designer project",
        "editing":{"schema":"metahz.design-edit/1","project_id":"unit-cell:millimirror","revision":"rev-7","max_operations":16,
            "operations":[
                {"op":"set_variable","summary":"Set a variable's expression.","args":{"name":{"type":"string","enum":["f0","pitch","h"]},"expression":{"type":"string"}},"required":["name","expression"]},
                {"op":"set_material","summary":"Change a material's properties.","args":{"id":{"type":"string","enum":["copper","pa12"]},"eps_r":{"type":"number","minimum":1},"loss_tangent":{"type":"number","minimum":0}},"required":["id"]},
                {"op":"set_part","summary":"Change a part.","args":{"id":{"type":"string","enum":["ground","cuboid"]},"material":{"type":"string","enum":["copper","pa12"]}},"required":["id"]}]},
        "design":{"units":{"length":"mm","frequency":"GHz","angle":"deg"},
            "variables":[{"name":"h","expression":"1.0","value":1.0,"unit":"mm"}],
            "materials":[{"id":"copper","kind":"conductor","conductivity_s_m":5.8e7},{"id":"pa12","name":"HP PA 12","kind":"dielectric","eps_r":2.55,"loss_tangent":0}],
            "parts":[{"id":"cuboid","name":"Cuboid","shape":"box","material":"pa12","size":["pitch","pitch","h"],"resolved":{"size_mm":[2.5,2.5,1.0]}}]}})
}
fn ask(id: char, text: &str) -> Value {
    json!({"request_id":id.to_string().repeat(32),"messages":[{"role":"user","content":text}],"context":context()})
}
fn model_reply(content: Value) -> Value {
    json!({"model":"exact-model","done":true,"done_reason":"stop","message":{"role":"assistant","content":content.to_string()},"prompt_eval_count":900,"eval_count":40})
}

#[test]
fn unit_cell_scope_is_routed_tagged_and_uses_the_saved_default_model() {
    assert_eq!(Scope::from_path(UNIT_CELL_PREFIX), Some(Scope::UnitCell));
    assert_eq!(
        Scope::from_path(&format!("{UNIT_CELL_PREFIX}/requests/{}", "a".repeat(32))),
        Some(Scope::UnitCell)
    );
    assert_eq!(Scope::from_path(RFIC_STUDIO_PREFIX), Some(Scope::Rfic));
    let (mut state, path) = fixture("global-choice", "http://127.0.0.1:1");
    let value = state
        .assistant_api(UNIT_CELL_PREFIX, false, Value::Null, "origin")
        .unwrap();
    assert_eq!(value["schema"], SCHEMA);
    assert_eq!(value["scope"], "unit_cell");
    assert_eq!(value["model_selection_source"], "saved_default");
    assert_eq!(value["selection"]["model"], "global-choice");
    assert_eq!(value["available"], true);
    assert!(
        value["edit_protocols"]
            .as_array()
            .unwrap()
            .contains(&json!("metahz.design-edit/1"))
    );
    assert!(
        value["limits"]["system_prompt_bytes"].as_u64().unwrap()
            >= unit_cell_scope::SYSTEM.len() as u64
    );
    assert!(
        state
            .assistant_api(
                &format!("{UNIT_CELL_PREFIX}x"),
                false,
                Value::Null,
                "origin"
            )
            .is_err()
    );
    clean(state, path);
    let (mut state, path) = fixture("", "http://127.0.0.1:1");
    let value = state
        .assistant_api(UNIT_CELL_PREFIX, false, Value::Null, "origin")
        .unwrap();
    assert_eq!(value["available"], false);
    assert!(
        value["reason"]
            .as_str()
            .unwrap()
            .contains("Unit Cell uses your saved default model")
    );
    clean(state, path);
}

#[test]
fn unit_cell_scope_sends_its_prompt_and_catalog_and_returns_an_admitted_edit() {
    let edit = json!({"intent":"edit","message":"Raised the cuboid height to 1.2 mm.",
        "edit":{"project_id":"unit-cell:millimirror","base_revision":"rev-7","operations":[{"op":"set_variable","name":"h","expression":"1.2"}]}});
    let (selection, requests, worker) = server(vec![tags(), model_reply(edit)]);
    let (mut state, path) = fixture("exact-model", &selection.base_url);
    let request = ask('a', "Make the cuboid 1.2 mm tall");
    let running = state
        .assistant_api(
            &format!("{UNIT_CELL_PREFIX}/requests"),
            true,
            request.clone(),
            "origin",
        )
        .unwrap();
    assert_eq!(running["scope"], "unit_cell");
    assert_eq!(running["status"], "running");
    wait(&mut state.assistant);
    worker.join().unwrap();
    let id = "a".repeat(32);
    let done = state
        .assistant_api(
            &format!("{UNIT_CELL_PREFIX}/requests/{id}"),
            false,
            Value::Null,
            "origin",
        )
        .unwrap();
    assert_eq!(done["status"], "succeeded", "{done}");
    assert_eq!(done["scope"], "unit_cell");
    assert_eq!(done["model_selection_source"], "saved_default");
    assert_eq!(
        done["reply"]["content"],
        "Raised the cuboid height to 1.2 mm."
    );
    assert_eq!(done["edit"]["project_id"], "unit-cell:millimirror");
    assert_eq!(done["edit"]["base_revision"], "rev-7");
    assert_eq!(
        done["edit"]["operations"],
        json!([{"op":"set_variable","name":"h","expression":"1.2"}])
    );
    let wire = &requests.lock().unwrap()[1];
    assert_eq!(wire["model"], "exact-model");
    assert_eq!(wire["messages"][0]["content"], unit_cell_scope::SYSTEM);
    assert!(
        wire["messages"][1]["content"]
            .as_str()
            .unwrap()
            .contains("HP PA 12")
    );
    assert_eq!(wire["options"]["temperature"], 0);
    let branches = wire["format"]["properties"]["edit"]["anyOf"][1]["properties"]["operations"]["items"]["anyOf"]
        .as_array()
        .unwrap();
    assert_eq!(branches.len(), 3);
    // The same request is a lookup; the RFIC scope cannot read it.
    assert_eq!(
        state
            .assistant_api(
                &format!("{UNIT_CELL_PREFIX}/requests"),
                true,
                request,
                "origin"
            )
            .unwrap(),
        done
    );
    assert!(
        state
            .assistant_api(
                &format!("{RFIC_STUDIO_PREFIX}/requests/{id}"),
                false,
                Value::Null,
                "origin"
            )
            .is_err()
    );
    assert!(
        state
            .assistant_api(
                &format!("{UNIT_CELL_PREFIX}/requests/{id}"),
                false,
                Value::Null,
                "other"
            )
            .is_err()
    );
    clean(state, path);
}

#[test]
fn unit_cell_scope_refuses_other_catalogs_out_of_catalog_edits_and_browser_overrides() {
    let stray = json!({"intent":"edit","message":"Deleted the ground.",
        "edit":{"project_id":"unit-cell:millimirror","base_revision":"rev-7","operations":[{"op":"remove_part","id":"ground"}]}});
    let (selection, _requests, worker) = server(vec![tags(), model_reply(stray)]);
    let (mut state, path) = fixture("exact-model", &selection.base_url);
    let route = format!("{UNIT_CELL_PREFIX}/requests");
    let edits: Vec<Edit> = vec![
        Box::new(|v| {
            v["context"].as_object_mut().unwrap().remove("editing");
        }),
        Box::new(|v| v["context"]["editing"]["schema"] = json!("metahz.antenna-edit/1")),
        Box::new(|v| {
            v["context"].as_object_mut().unwrap().remove("design");
        }),
        Box::new(|v| v["context"]["file_generation"] = json!(true)),
        Box::new(|v| v["unit_cell"] = json!(true)),
        Box::new(|v| v["scope"] = json!("rfic")),
    ];
    for (i, edit) in edits.iter().enumerate() {
        let mut value = ask(char::from(b'1' + i as u8), "Make the cuboid taller");
        edit(&mut value);
        assert!(
            state.assistant_api(&route, true, value, "origin").is_err(),
            "{i}"
        );
        assert!(state.assistant.active.is_none());
    }
    // A reply outside the page's catalog is refused, not passed to the page.
    state
        .assistant_api(&route, true, ask('9', "Remove the ground"), "origin")
        .unwrap();
    wait(&mut state.assistant);
    worker.join().unwrap();
    let done = state
        .assistant_api(
            &format!("{route}/{}", "9".repeat(32)),
            false,
            Value::Null,
            "origin",
        )
        .unwrap();
    assert_eq!(done["status"], "failed", "{done}");
    assert!(done["edit"].is_null());
    clean(state, path);
}
