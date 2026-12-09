//! RFIC route ownership fixtures only. The model endpoint below is a canned
//! loopback protocol server; no installed model or numerical worker is called.
use super::*;

fn scope_fixture(
    default_provider: &str,
    default_model: &str,
    antenna_model: &str,
    base_url: &str,
) -> (State, std::path::PathBuf) {
    let path = std::env::current_dir().unwrap().join("tmp").join(format!(
        "rfic-scope46-{}",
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
        tools.insert(id.into(),json!({"llm":{"provider":if enabled{"runtime"}else{"none"},"model":""},"solver":solver}));
    }
    tools["antenna"]["llm"] = json!({"provider":"ollama","model":antenna_model});
    let saved = json!({"revision":7,"default_llm":{"provider":default_provider,"model":default_model},"tools":tools});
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
    let parent = std::env::current_dir().unwrap().join("tmp");
    assert!(path.starts_with(&parent));
    std::fs::remove_dir_all(path).unwrap();
}

#[test]
fn rfic_scope46_longest_prefix_and_capabilities_keep_antenna_override() {
    assert_eq!(Scope::from_path(RFIC_STUDIO_PREFIX), Some(Scope::Rfic));
    assert_eq!(
        Scope::from_path(&format!("{RFIC_STUDIO_PREFIX}/requests/{}", "a".repeat(32))),
        Some(Scope::Rfic)
    );
    assert_eq!(Scope::from_path(PREFIX), Some(Scope::Original));
    let (mut state, path) = scope_fixture(
        "ollama",
        "global-choice",
        "antenna-choice",
        "http://127.0.0.1:1",
    );
    let rfic = state
        .assistant_api(RFIC_STUDIO_PREFIX, false, Value::Null, "origin")
        .unwrap();
    assert_eq!(rfic["scope"], "rfic");
    assert_eq!(rfic["model_selection_source"], "saved_default");
    assert_eq!(rfic["selection"]["model"], "global-choice");
    assert_eq!(rfic["available"], true);
    let antenna = state
        .assistant_api(PREFIX, false, Value::Null, "origin")
        .unwrap();
    assert_eq!(antenna["selection"]["model"], "antenna-choice");
    assert!(antenna.get("scope").is_none());
    assert!(antenna.get("model_selection_source").is_none());
    assert!(
        state
            .assistant_api(
                &format!("{RFIC_STUDIO_PREFIX}x"),
                false,
                Value::Null,
                "origin"
            )
            .is_err()
    );
    assert!(state.assistant.active.is_none());
    clean(state, path);
}

#[test]
fn rfic_scope46_missing_default_never_uses_antenna_and_file_generation_never_dispatches() {
    let (mut state, path) = scope_fixture("none", "", "antenna-choice", "http://127.0.0.1:1");
    let rfic = state
        .assistant_api(RFIC_STUDIO_PREFIX, false, Value::Null, "origin")
        .unwrap();
    assert_eq!(rfic["available"], false);
    assert!(rfic["selection"].is_null());
    assert_eq!(
        state
            .assistant_api(PREFIX, false, Value::Null, "origin")
            .unwrap()["available"],
        true
    );
    assert!(
        state
            .assistant_api(
                &format!("{RFIC_STUDIO_PREFIX}/requests"),
                true,
                input('a'),
                "origin"
            )
            .is_err()
    );
    for marker in [
        json!(false),
        json!(true),
        json!({"schema":"untrusted-file-request"}),
    ] {
        let mut value = input('b');
        value["context"]["file_generation"] = marker;
        let error = state
            .assistant_api(
                &format!("{RFIC_STUDIO_PREFIX}/requests"),
                true,
                value,
                "origin",
            )
            .unwrap_err()
            .to_string();
        assert!(error.contains("file-generation"));
        assert!(state.assistant.active.is_none());
    }
    clean(state, path);
}

#[test]
fn rfic_scope46_post_uses_default_and_cross_alias_read_cancel_replay_refuse() {
    let (selection, requests, worker) = server(vec![tags(), reply("exact-model")]);
    let (mut state, path) = scope_fixture(
        "ollama",
        "exact-model",
        "antenna-choice",
        &selection.base_url,
    );
    let request = input('d');
    let id = request["request_id"].as_str().unwrap().to_owned();
    let running = state
        .assistant_api(
            &format!("{RFIC_STUDIO_PREFIX}/requests"),
            true,
            request.clone(),
            "origin",
        )
        .unwrap();
    assert_eq!(running["selection"]["model"], "exact-model");
    assert_eq!(running["scope"], "rfic");
    wait(&mut state.assistant);
    worker.join().unwrap();
    let terminal = state
        .assistant_api(
            &format!("{RFIC_STUDIO_PREFIX}/requests/{id}"),
            false,
            Value::Null,
            "origin",
        )
        .unwrap();
    assert_eq!(terminal["status"], "succeeded");
    assert_eq!(terminal["model_selection_source"], "saved_default");
    assert_eq!(
        state
            .assistant_api(
                &format!("{RFIC_STUDIO_PREFIX}/requests"),
                true,
                request.clone(),
                "origin"
            )
            .unwrap(),
        terminal
    );
    for stranger in [PREFIX, RFIC_STUDIO_PREFIX] {
        let owner = if stranger == PREFIX {
            "origin"
        } else {
            "other-origin"
        };
        assert!(
            state
                .assistant_api(
                    &format!("{stranger}/requests/{id}"),
                    false,
                    Value::Null,
                    owner
                )
                .is_err()
        );
        assert!(
            state
                .assistant_api(
                    &format!("{stranger}/requests/{id}/cancel"),
                    true,
                    json!({}),
                    owner
                )
                .is_err()
        );
        assert!(
            state
                .assistant_api(
                    &format!("{stranger}/requests"),
                    true,
                    request.clone(),
                    owner
                )
                .is_err()
        );
    }
    let antenna = state
        .assistant_api(PREFIX, false, Value::Null, "origin")
        .unwrap();
    assert!(antenna["active_request_id"].is_null());
    let mut changed = request.clone();
    changed["context"]["changed"] = json!(true);
    assert!(
        state
            .assistant_api(
                &format!("{RFIC_STUDIO_PREFIX}/requests"),
                true,
                changed,
                "origin"
            )
            .is_err()
    );
    state.active = Some("f".repeat(32));
    assert_eq!(
        state
            .assistant_api(RFIC_STUDIO_PREFIX, false, Value::Null, "origin")
            .unwrap()["busy"],
        true
    );
    assert!(
        state
            .assistant_api(
                &format!("{RFIC_STUDIO_PREFIX}/requests"),
                true,
                input('e'),
                "origin"
            )
            .is_err()
    );
    state.active = None;
    state.assistant.records.remove(&id);
    for prefix in [PREFIX, RFIC_STUDIO_PREFIX] {
        assert!(
            state
                .assistant_api(
                    &format!("{prefix}/requests"),
                    true,
                    request.clone(),
                    "origin"
                )
                .is_err()
        );
    }
    assert_eq!(requests.lock().unwrap().len(), 2);
    clean(state, path);
}

#[test]
fn rfic_scope46_body_cannot_choose_scope_provider_or_model() {
    let (mut state, path) = scope_fixture(
        "ollama",
        "global-choice",
        "antenna-choice",
        "http://127.0.0.1:1",
    );
    for key in ["scope", "provider", "model"] {
        let mut value = input('a');
        value[key] = json!("browser-override");
        assert!(
            state
                .assistant_api(
                    &format!("{RFIC_STUDIO_PREFIX}/requests"),
                    true,
                    value,
                    "origin"
                )
                .is_err()
        );
        assert!(state.assistant.active.is_none());
    }
    clean(state, path);
}

#[test]
fn rfic_scope46_active_id_is_private_to_scope_and_busy_owner_is_shared() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let (arrived, ready) = mpsc::channel();
    let (release, hold) = mpsc::channel();
    let worker = thread::spawn(move || {
        for index in 0..2 {
            let (mut stream, _) = listener.accept().unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(3)))
                .unwrap();
            let mut raw = Vec::new();
            let mut buf = [0u8; 2048];
            let (end, length) = loop {
                let n = stream.read(&mut buf).unwrap();
                assert!(n > 0);
                raw.extend_from_slice(&buf[..n]);
                if let Some(end) = raw.windows(4).position(|v| v == b"\r\n\r\n") {
                    let headers = String::from_utf8_lossy(&raw[..end]);
                    let length = headers
                        .lines()
                        .find_map(|s| s.strip_prefix("Content-Length: "))
                        .unwrap()
                        .parse::<usize>()
                        .unwrap();
                    break (end + 4, length);
                }
            };
            while raw.len() < end + length {
                let n = stream.read(&mut buf).unwrap();
                assert!(n > 0);
                raw.extend_from_slice(&buf[..n]);
            }
            if index == 1 {
                arrived.send(()).unwrap();
                hold.recv_timeout(Duration::from_secs(3)).unwrap();
            }
            let body = serde_json::to_vec(&if index == 0 {
                tags()
            } else {
                reply("exact-model")
            })
            .unwrap();
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            )
            .unwrap();
            stream.write_all(&body).unwrap();
        }
    });
    let (mut state, path) = scope_fixture("ollama", "exact-model", "exact-model", &base);
    let request = input('f');
    let id = request["request_id"].as_str().unwrap();
    state
        .assistant_api(
            &format!("{RFIC_STUDIO_PREFIX}/requests"),
            true,
            request.clone(),
            "origin",
        )
        .unwrap();
    ready.recv_timeout(Duration::from_secs(3)).unwrap();
    let antenna = state
        .assistant_api(PREFIX, false, Value::Null, "origin")
        .unwrap();
    let rfic = state
        .assistant_api(RFIC_STUDIO_PREFIX, false, Value::Null, "origin")
        .unwrap();
    assert!(antenna["active_request_id"].is_null());
    assert_eq!(antenna["busy"], true);
    assert_eq!(rfic["active_request_id"], id);
    assert_eq!(rfic["busy"], true);
    assert!(
        state
            .assistant_api(
                &format!("{PREFIX}/requests/{id}/cancel"),
                true,
                json!({}),
                "origin"
            )
            .is_err()
    );
    assert!(
        !state
            .assistant
            .active
            .as_ref()
            .unwrap()
            .cancel
            .load(Ordering::Acquire)
    );
    assert!(
        state
            .assistant_api(&format!("{PREFIX}/requests"), true, input('e'), "origin")
            .is_err()
    );
    release.send(()).unwrap();
    wait(&mut state.assistant);
    worker.join().unwrap();
    clean(state, path);
}
