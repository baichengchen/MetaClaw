use super::*;
use std::{
    io::{Read, Write},
    net::TcpStream,
    thread::{self, JoinHandle},
};

struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tmp")
            .join(format!(
                "antenna-project-sync-{}",
                super::super::id().unwrap()
            ));
        fs::create_dir_all(&root).unwrap();
        Self(fs::canonicalize(root).unwrap())
    }
    fn store(&self) -> Projects {
        Projects::open(&self.0).unwrap()
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}
fn document(name: &str) -> Value {
    json!({"schema":DOCUMENT_SCHEMA,"name":name,"preset":"metamaterial-antenna",
        "draft":{"schema":"metahz.surface3d-draft/1","copper":["top:0:0"]},
        "history":{"schema":"metahz.surface3d-edit-history/1","versions":[{"summary":name,"source":"assistant","model":"local-model"}]}})
}
fn save_request(store: &Projects, revision: u64, document: Value) -> Value {
    json!({"namespace":store.namespace,"expected_revision":revision,"document":document})
}
fn status(error: &(dyn std::error::Error + Send + Sync + 'static)) -> u16 {
    error.downcast_ref::<Error>().unwrap().status
}

#[test]
fn project_sync_two_clients_compare_and_swap_preserves_winner_and_history() {
    let fixture = Fixture::new();
    let mut a = fixture.store();
    let mut b = fixture.store();
    assert_eq!(a.namespace, b.namespace);
    assert_eq!(a.read("metamaterial-antenna").unwrap()["revision"], 0);
    let saved = a
        .save(
            "metamaterial-antenna",
            save_request(&a, 0, document("first")),
        )
        .unwrap();
    assert_eq!(b.read("metamaterial-antenna").unwrap(), saved);
    let stale = b
        .save(
            "metamaterial-antenna",
            save_request(&b, 0, document("stale")),
        )
        .unwrap_err();
    assert_eq!(status(stale.as_ref()), 409);
    let conflict = stale.downcast_ref::<Error>().unwrap();
    assert_eq!(conflict.payload["document"], document("first"));
    assert_eq!(conflict.payload["reason"], "revision_changed");
    let second = b
        .save(
            "metamaterial-antenna",
            save_request(&b, 1, document("second")),
        )
        .unwrap();
    assert_eq!(second["revision"], 2);
    assert_eq!(a.read("metamaterial-antenna").unwrap(), second);
    assert_eq!(a.catalog().unwrap()["projects"][0]["document"], Value::Null);
}

#[test]
fn project_sync_restart_preserves_namespace_exact_document_and_conflicts() {
    let fixture = Fixture::new();
    let (namespace, saved) = {
        let mut store = fixture.store();
        let saved = store
            .save(
                "metamaterial-antenna",
                save_request(&store, 0, document("persistent")),
            )
            .unwrap();
        (store.namespace.clone(), saved)
    };
    let mut reopened = fixture.store();
    assert_eq!(reopened.namespace, namespace);
    assert_eq!(reopened.read("metamaterial-antenna").unwrap(), saved);
    let mut request = save_request(&reopened, 1, document("foreign"));
    request["namespace"] = json!("f".repeat(32));
    let error = reopened.save("metamaterial-antenna", request).unwrap_err();
    assert_eq!(status(error.as_ref()), 409);
    assert_eq!(
        error.downcast_ref::<Error>().unwrap().payload["reason"],
        "namespace_changed"
    );
    assert_eq!(reopened.read("metamaterial-antenna").unwrap(), saved);
}

#[test]
fn project_sync_current_frontend_recents_preserves_independent_pane_selection() {
    let fixture = Fixture::new();
    let mut store = fixture.store();
    let document = |preset: &str| json!({"schema":DOCUMENT_SCHEMA,"name":"Recent antenna projects","preset":"workspace","selection":{"preset":preset}});
    for (revision, preset) in [
        "metamaterial-antenna",
        "metarayban",
        "empty",
        "flexible-antenna",
        "custom",
    ]
    .iter()
    .enumerate()
    {
        let value = document(preset);
        let saved = store
            .save(
                "recent-projects",
                save_request(&store, revision as u64, value.clone()),
            )
            .unwrap();
        assert_eq!(saved["document"], value);
        assert!(saved["document"]["selection"].get("pane").is_none());
    }
    let mut old = document("metamaterial-antenna");
    old["selection"]["pane"] = json!("simulation");
    store
        .save("recent-projects", save_request(&store, 5, old.clone()))
        .unwrap();
    old["selection"]["pane"] = json!("unsupported");
    assert!(
        store
            .save("recent-projects", save_request(&store, 6, old))
            .is_err()
    );
}

#[test]
fn project_sync_owner_documents_are_disjoint_and_catalog_is_metadata_only() {
    let fixture = Fixture::new();
    let mut store = fixture.store();
    let entries = [
        (
            "recent-projects",
            json!({"schema":DOCUMENT_SCHEMA,"name":"Recent projects","preset":"workspace","selection":{"preset":"metamaterial-antenna","pane":"simulation"}}),
        ),
        ("metamaterial-antenna", document("model")),
        (
            "metarayban",
            json!({"schema":DOCUMENT_SCHEMA,"name":"Glasses","preset":"metarayban","draft":{"unit":"mm"}}),
        ),
        (
            "metamaterial-results",
            json!({"schema":DOCUMENT_SCHEMA,"name":"Current ADO","preset":"metamaterial-antenna","selection":{"kind":"runtime","run_id":"a".repeat(32),"candidate_id":"c000112","follow":false,"show_native":true}}),
        ),
    ];
    for (id, value) in &entries {
        store
            .save(id, save_request(&store, 0, value.clone()))
            .unwrap();
    }
    let catalog = store.catalog().unwrap();
    assert_eq!(catalog["projects"].as_array().unwrap().len(), 4);
    for (id, value) in entries {
        assert_eq!(store.read(id).unwrap()["document"], value);
    }
    for entry in catalog["projects"].as_array().unwrap() {
        assert_eq!(entry.as_object().unwrap().len(), 3);
    }
}

#[test]
fn project_sync_rejects_unknown_credentials_legacy_records_and_invalid_selections() {
    let fixture = Fixture::new();
    let mut store = fixture.store();
    for id in [
        "../escape",
        "metamaterial-antenna/basic",
        "pngf",
        "",
        "recent-projects?other=true",
    ] {
        assert!(store.read(id).is_err());
    }
    let mut cases = Vec::new();
    let mut value = document("unknown");
    value["unknown"] = json!(true);
    cases.push(value);
    let mut value = document("wrong-owner");
    value["preset"] = json!("metarayban");
    cases.push(value);
    for key in [
        "token",
        "api_key",
        "password",
        "credentials",
        "metahz.antenna.shared-execution.v2",
        "savedResponses",
    ] {
        let mut value = document("unsafe");
        value["draft"][key] = json!("private-value");
        cases.push(value);
    }
    for value in cases {
        let error = store
            .save("metamaterial-antenna", save_request(&store, 0, value))
            .unwrap_err();
        assert_eq!(status(error.as_ref()), 422);
    }
    let bad_result = json!({"schema":DOCUMENT_SCHEMA,"name":"RF payload","preset":"metamaterial-antenna","selection":{"kind":"runtime","run_id":"a".repeat(32),"s11":[1,2]}});
    assert!(
        store
            .save("metamaterial-results", save_request(&store, 0, bad_result))
            .is_err()
    );
    assert_eq!(store.catalog().unwrap()["projects"], json!([]));
}

#[test]
fn project_sync_bounds_depth_bytes_and_safe_integer_without_mutation() {
    let fixture = Fixture::new();
    let mut store = fixture.store();
    let mut deep = json!({});
    for _ in 0..65 {
        deep = json!({"child":deep});
    }
    let mut value = document("deep");
    value["draft"] = deep;
    assert!(
        store
            .save("metamaterial-antenna", save_request(&store, 0, value))
            .is_err()
    );
    let mut value = document("oversized");
    value["draft"]["description"] = json!("x".repeat(DOCUMENT_LIMIT));
    assert!(
        store
            .save("metamaterial-antenna", save_request(&store, 0, value))
            .is_err()
    );
    assert!(
        store
            .save(
                "metamaterial-antenna",
                save_request(&store, 9_007_199_254_740_991, document("future"))
            )
            .is_err()
    );
    assert_eq!(store.read("metamaterial-antenna").unwrap()["revision"], 0);
}

#[test]
fn project_sync_corrupt_existing_store_is_retained_and_not_reinitialized() {
    let fixture = Fixture::new();
    let path = fixture.0.join("antenna-projects.sqlite3");
    fs::write(&path, b"retained-invalid-database").unwrap();
    assert!(Projects::open(&fixture.0).is_err());
    assert_eq!(fs::read(&path).unwrap(), b"retained-invalid-database");
}

#[test]
fn project_sync_fresh_nested_settings_directory_is_created_and_persists() {
    let fixture = Fixture::new();
    let fresh = fixture.0.join("never-saved").join("settings");
    assert!(!fresh.exists());
    let namespace = {
        let mut store = Projects::open(&fresh).unwrap();
        store
            .save(
                "metamaterial-antenna",
                save_request(&store, 0, document("fresh installation")),
            )
            .unwrap();
        store.namespace.clone()
    };
    assert!(fresh.join("antenna-projects.sqlite3").is_file());
    let reopened = Projects::open(&fresh).unwrap();
    assert_eq!(reopened.namespace, namespace);
    assert_eq!(
        reopened.read("metamaterial-antenna").unwrap()["document"],
        document("fresh installation")
    );
}

#[test]
fn project_sync_existing_settings_file_is_refused_without_replacement() {
    let fixture = Fixture::new();
    let file = fixture.0.join("settings");
    fs::write(&file, b"existing unrelated file").unwrap();
    assert!(Projects::open(&file).is_err());
    assert!(Projects::open(&file.join("nested")).is_err());
    assert_eq!(fs::read(&file).unwrap(), b"existing unrelated file");
    assert!(Projects::open(Path::new("relative-settings")).is_err());
}

struct HttpHost {
    address: String,
    handle: Option<JoinHandle<()>>,
    first: String,
    second: String,
}
impl HttpHost {
    fn start(root: &Path) -> Self {
        let server = tiny_http::Server::http("127.0.0.1:0").unwrap();
        let address = server.server_addr().to_ip().unwrap().to_string();
        let mut access =
            crate::browser_access::BrowserAccess::new(Some(crate::browser_access::HostedBrowser {
                origins: vec!["https://metahz.ai".into(), "https://test.metahz.ai".into()],
                automatic_pairing_origins: vec![
                    "https://metahz.ai".into(),
                    "https://test.metahz.ai".into(),
                ],
                release_version: "fixture".into(),
                contract_fingerprint: "metaclaw.suite-desktop/1".into(),
            }))
            .unwrap();
        let first = access
            .pair(
                "https://metahz.ai",
                &json!({"automatic":true}),
                std::time::Instant::now(),
            )
            .unwrap()["token"]
            .as_str()
            .unwrap()
            .to_string();
        let second = access
            .pair(
                "https://test.metahz.ai",
                &json!({"automatic":true}),
                std::time::Instant::now(),
            )
            .unwrap()["token"]
            .as_str()
            .unwrap()
            .to_string();
        let address_copy = address.clone();
        let root = root.to_path_buf();
        let handle = thread::spawn(move || {
            let mut state = super::super::tests::lifecycle_fixture(root.clone());
            state.antenna_projects = Some(Projects::open(&root).unwrap());
            super::super::serve_requests(
                &server,
                &root,
                &address_copy,
                &format!("http://{address_copy}"),
                "local-fixture-owner",
                &mut state,
                &mut access,
            )
            .unwrap();
            assert!(state.jobs.is_empty());
            assert!(state.active.is_none());
            assert_eq!(state.worker.pid(), None);
        });
        Self {
            address,
            handle: Some(handle),
            first,
            second,
        }
    }
    fn request(
        &self,
        method: &str,
        path: &str,
        origin: Option<&str>,
        token: Option<&str>,
        body: &str,
    ) -> (u16, Value) {
        let mut stream = TcpStream::connect(&self.address).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(15)))
            .unwrap();
        stream
            .set_write_timeout(Some(Duration::from_secs(15)))
            .unwrap();
        write!(stream, "{method} {path} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n", self.address, body.len()).unwrap();
        if let Some(origin) = origin {
            write!(stream, "Origin: {origin}\r\n").unwrap();
        }
        if let Some(token) = token {
            write!(stream, "X-MetaClaw-Control-Token: {token}\r\n").unwrap();
        }
        stream.write_all(b"\r\n").unwrap();
        stream.write_all(body.as_bytes()).unwrap();
        let mut raw = String::new();
        stream.read_to_string(&mut raw).unwrap();
        let (headers, body) = raw.split_once("\r\n\r\n").unwrap();
        let code = headers.split_whitespace().nth(1).unwrap().parse().unwrap();
        (code, serde_yaml_ng::from_str(body).unwrap())
    }
}
impl Drop for HttpHost {
    fn drop(&mut self) {
        let _ = self.request(
            "POST",
            "/api/lifecycle/shutdown-idle",
            None,
            Some("local-fixture-owner"),
            "{}",
        );
        if let Some(handle) = self.handle.take() {
            handle.join().unwrap();
        }
    }
}

#[test]
fn project_sync_http_two_paired_clients_share_only_after_independent_authentication() {
    let fixture = Fixture::new();
    let host = HttpHost::start(&fixture.0);
    let route = format!("{PREFIX}/metamaterial-antenna");
    assert_eq!(
        host.request("GET", &route, Some("https://metahz.ai"), None, "")
            .0,
        403
    );
    assert_eq!(
        host.request(
            "GET",
            &route,
            Some("https://test.metahz.ai"),
            Some(&host.first),
            ""
        )
        .0,
        403
    );
    assert_eq!(
        host.request(
            "GET",
            &route,
            Some("https://foreign.invalid"),
            Some(&host.first),
            ""
        )
        .0,
        403
    );
    let (code, empty) = host.request(
        "GET",
        &route,
        Some("https://metahz.ai"),
        Some(&host.first),
        "",
    );
    assert_eq!(code, 200);
    assert_eq!(empty["revision"], 0);
    // A history larger than the old generic 2 MiB HTTP cap is still bounded and exact.
    let mut large = document("browser A");
    large["history"]["description"] = json!("x".repeat(3 * 1024 * 1024));
    let request =
        json!({"namespace":empty["namespace"],"expected_revision":0,"document":large}).to_string();
    let (code, saved) = host.request(
        "POST",
        &route,
        Some("https://metahz.ai"),
        Some(&host.first),
        &request,
    );
    assert_eq!(code, 200);
    assert_eq!(saved["document"], large);
    let (code, read) = host.request(
        "GET",
        &route,
        Some("https://test.metahz.ai"),
        Some(&host.second),
        "",
    );
    assert_eq!(code, 200);
    assert_eq!(read, saved);
    let (code, conflict) = host.request(
        "POST",
        &route,
        Some("https://test.metahz.ai"),
        Some(&host.second),
        &request,
    );
    assert_eq!(code, 409);
    assert_eq!(conflict["document"], large);
    assert_eq!(conflict["revision"], 1);
    let (code, invalid) = host.request(
        "POST",
        &route,
        Some("https://metahz.ai"),
        Some(&host.first),
        "{invalid}",
    );
    assert_eq!(code, 422);
    assert!(invalid["error"].is_string());
}
