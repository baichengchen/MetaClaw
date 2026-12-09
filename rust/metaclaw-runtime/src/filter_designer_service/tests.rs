use super::*;
use serde_json::{Value, json};
use std::process::Command;

pub(crate) struct Fixture {
    pub(crate) root: PathBuf,
}
impl Fixture {
    pub(crate) fn new() -> Self {
        let mut id = [0u8; 8];
        getrandom::fill(&mut id).unwrap();
        let name = id.iter().map(|b| format!("{b:02x}")).collect::<String>();
        let base = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tmp/board-kit-harp/filter-host-tests");
        let root = base.join(name);
        fs::create_dir_all(root.join("package")).unwrap();
        fs::write(root.join("package/filter_designer_worker.py"), FAKE).unwrap();
        Self { root }
    }
    pub(crate) fn config(&self, python: PathBuf) -> Config {
        Config {
            root: self.root.join("data"),
            python_package_root: self.root.join("package"),
            python: Some(python),
        }
    }
    pub(crate) fn service(&self) -> Option<Service> {
        let python = test_python()?;
        Some(Service::new(Some(self.config(python))))
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            let root = fs::canonicalize(&self.root).unwrap();
            let parent = fs::canonicalize(self.root.parent().unwrap()).unwrap();
            assert_eq!(root.parent(), Some(parent.as_path()));
            fs::remove_dir_all(root).unwrap();
        }
    }
}
pub(crate) fn test_python() -> Option<PathBuf> {
    let candidates = if let Some(path) = std::env::var_os("METACLAW_TEST_PYTHON") {
        vec![PathBuf::from(path)]
    } else {
        std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default())
            .flat_map(|p| [p.join("python.exe"), p.join("python3"), p.join("python")])
            .collect()
    };
    for path in candidates {
        if path.is_file()
            && Command::new(&path)
                .args([
                    "-I",
                    "-c",
                    "import sys;sys.exit(sys.version_info.major != 3)",
                ])
                .status()
                .is_ok_and(|s| s.success())
        {
            return fs::canonicalize(path).ok();
        }
    }
    eprintln!("SKIP Filter Designer process fixture: no Python 3 on PATH or METACLAW_TEST_PYTHON");
    None
}

const FAKE: &str = r#"import base64,json,os,sys,time
from pathlib import Path
root=Path(sys.argv[sys.argv.index('--root')+1])
root.mkdir(parents=True,exist_ok=True)
mode=(root.parent/'mode').read_text() if (root.parent/'mode').exists() else ''
if mode=='startup_timeout': time.sleep(10)
if mode=='startup_failure':
 print(json.dumps({'schema':'metaclaw.filter-designer-worker/1','ready':False,'error':'C:/private/missing'}),flush=True)
 sys.exit(1)
print(json.dumps({'schema':'metaclaw.filter-designer-worker/1','ready':True,'pid':os.getpid()}),flush=True)
if mode=='no_read': time.sleep(10)
for line in sys.stdin:
 r=json.loads(line)
 tail=r['path'].rsplit('/',1)[-1]
 occ=root.parent/'occupied'
 if r['method']=='OCCUPANCY':
  print(json.dumps({'id':r['id'],'status':200,'content_type':'application/json','headers':{},'body_b64':'','occupied':occ.exists() and occ.read_text()=='1'}),flush=True)
  continue
 if tail=='crash': os._exit(7)
 if tail=='timeout': time.sleep(10)
 if tail=='malformed':
  print('not protocol',flush=True)
  continue
 body=json.dumps({'pid':os.getpid(),'request':r}).encode()
 status=200; media='application/yaml'; headers={'Cache-Control':'no-store','Vary':'Accept'}
 if tail=='export':
  body=b'\x00\xff\nexport\r\n'; media='application/octet-stream'
  headers={'Content-Disposition':'attachment; filename="filter.bin"','Cache-Control':'no-store','X-Content-Type-Options':'nosniff'}
 if tail=='echo': body=base64.b64decode(r['body_b64'])
 if tail=='optimize':
  status=202; body=json.dumps({'job_id':'job-r2','state':'RUNNING'}).encode(); occ.write_text('1')
 if tail in ('job-r2','jobs'):
  state=(root.parent/'job-state').read_text() if (root.parent/'job-state').exists() else 'RUNNING'
  job={'job_id':'job-r2','state':state}
  body=json.dumps({'jobs':[job]} if tail=='jobs' else job).encode()
 if tail.isdigit(): status=int(tail); body=b'error: worker rejection\n'
 if tail=='unknown': status=404; body=b'error: Unknown Filter Designer route\n'
 response={'id':r['id'],'status':status,'content_type':media,'headers':headers,'body_b64':base64.b64encode(body).decode(),
  'occupied':occ.exists() and occ.read_text()=='1'}
 if tail=='wrong_id': response['id']+=1
 if tail=='bad_header': response['headers']={'Content-Disposition':'x\r\nInjected: yes'}
 if tail=='bad_base64': response['body_b64']='%%'
 print(json.dumps(response),flush=True)
(root/'orderly-close').write_text('closed')
"#;

#[test]
fn default_geometry_requires_its_own_registered_interpreter() {
    let fixture = Fixture::new();
    let main_python = fixture.root.join("python-runtime/python.exe");
    let geometry_python = fixture.root.join("geometry-runtime/python.exe");
    let host = fixture.root.join("metaclaw-suite/bin/metaclaw-studio-runtime.exe");
    let registration = fixture.root.join("version.yaml");
    let module = crate::geometry_service::MODULE;
    let mut config = fixture.config(main_python.clone());
    config.python = None;
    let geometry_module = config.python_package_root.join("metaclaw_core/geometry/assistant_worker.py");
    for file in [&main_python, &geometry_python, &host, &geometry_module] {
        fs::create_dir_all(file.parent().unwrap()).unwrap();
        fs::write(file, b"inert fixture").unwrap();
    }

    let main_registration = "managedPython:\n  verified: true\n  relativeExecutable: python-runtime/python.exe\n";
    fs::write(&registration, main_registration).unwrap();
    let other = resolve_worker(&config, &host, "filter_designer_worker", "test").unwrap();
    assert_eq!(other.python, fs::canonicalize(&main_python).unwrap());
    assert!(!other.installed_geometry);
    assert!(resolve_worker(&config, &host, module, "test").is_err());

    let geometry_registration = "managedGeometry:\n  verified: true\n  pythonVersion: '3.12.14'\n  relativeExecutable: geometry-runtime/python.exe\n";
    fs::write(&registration, format!("{main_registration}{geometry_registration}")).unwrap();
    let installed = resolve_worker(&config, &host, module, "test").unwrap();
    assert_eq!(installed.python, fs::canonicalize(&geometry_python).unwrap());
    assert!(installed.installed_geometry);

    config.python = Some(main_python.clone());
    let explicit = resolve_worker(&config, &host, module, "test").unwrap();
    assert_eq!(explicit.python, fs::canonicalize(main_python).unwrap());
    assert!(!explicit.installed_geometry);
}

#[test]
fn filter_designer_config_explicit_and_static_admission() {
    let f = Fixture::new();
    let python = f.root.join("python.exe");
    fs::write(&python, b"fixture executable identity only").unwrap();
    let config = f.config(python);
    let mut s = Service::new(Some(config.clone()));
    assert!(s.available());
    assert_eq!(s.worker.phase(), Phase::Configured);
    assert!(!config.root.exists());
    fs::remove_file(config.python_package_root.join("filter_designer_worker.py")).unwrap();
    assert!(!s.available());
    assert_eq!(
        s.request("GET", &format!("{PREFIX}capabilities"), "", b"")
            .status,
        503
    );
    assert!(s.close());
    assert!(!s.available());
}

#[test]
fn filter_designer_config_refuses_relative_or_missing_inputs() {
    let f = Fixture::new();
    let python = f.root.join("python.exe");
    fs::write(&python, b"").unwrap();
    let mut c = f.config(python.clone());
    for field in ["python", "root", "package"] {
        match field {
            "python" => c.python = Some("python.exe".into()),
            "root" => c.root = "data".into(),
            _ => c.python_package_root = "package".into(),
        }
        assert!(resolve(&c, &python).is_none());
        c = f.config(python.clone());
    }
    c.python = Some(f.root.join("missing.exe"));
    assert!(resolve(&c, &python).is_none());
    c.python = Some(f.root.clone());
    assert!(resolve(&c, &python).is_none());
}

#[test]
fn filter_designer_managed_python_requires_verified_contained_file() {
    let f = Fixture::new();
    let install = f.root.join("install");
    fs::create_dir_all(install.join("metaclaw-suite/bin")).unwrap();
    fs::create_dir_all(install.join("python-runtime/runtime")).unwrap();
    let exe = install.join("metaclaw-suite/bin/metaclaw-studio-runtime.exe");
    let python = install.join("python-runtime/runtime/python.exe");
    fs::write(&python, b"").unwrap();
    let mut c = f.config(python.clone());
    c.python = None;
    let manifest = install.join("version.yaml");
    assert!(resolve(&c, &exe).is_none());
    fs::write(&manifest, "managedPython:\n  verified: true\n  relativeExecutable: python-runtime/runtime/python.exe\n").unwrap();
    assert_eq!(
        resolve(&c, &exe).unwrap().python,
        fs::canonicalize(&python).unwrap()
    );
    let outside = f.root.join("outside.exe");
    fs::write(&outside, b"").unwrap();
    for value in [
        json!({"verified":false,"relativeExecutable":"python-runtime/runtime/python.exe"}),
        json!({"relativeExecutable":"python-runtime/runtime/python.exe"}),
        json!({"verified":true,"relativeExecutable":"python-runtime/missing.exe"}),
        json!({"verified":true,"relativeExecutable":"../outside.exe"}),
        json!({"verified":true,"relativeExecutable":outside}),
        json!({"verified":true,"relativeExecutable":"python-runtime"}),
    ] {
        fs::write(
            &manifest,
            serde_yaml_ng::to_string(&json!({"managedPython":value})).unwrap(),
        )
        .unwrap();
        assert!(resolve(&c, &exe).is_none());
    }
    fs::write(&manifest, "not: [valid").unwrap();
    assert!(resolve(&c, &exe).is_none());
    assert!(resolve(&c, &f.root.join("host.exe")).is_none());
}

/// RS-1: every refusal of the shared resolution keeps a reason that names no
/// path; the Filter Designer's own `resolve` still refuses exactly the same
/// inputs (the tests above are unchanged).
#[test]
fn filter_designer_resolution_refusals_keep_a_pathless_reason() {
    let f = Fixture::new();
    let module = "filter_designer_worker";
    let schema = "metaclaw.filter-designer-worker/1";
    let install = f.root.join("install");
    fs::create_dir_all(install.join("metaclaw-suite/bin")).unwrap();
    fs::create_dir_all(install.join("python-runtime/runtime")).unwrap();
    let exe = install.join("metaclaw-suite/bin/metaclaw-studio-runtime.exe");
    let python = install.join("python-runtime/runtime/python.exe");
    fs::write(&python, b"").unwrap();
    let mut c = f.config(python.clone());
    c.python = None;
    let reason = |c: &Config, exe: &Path| {
        let refused = resolve_worker(c, exe, module, schema).err().unwrap();
        let root = f.root.to_string_lossy().into_owned();
        assert!(!refused.contains(&root) && !refused.contains(":\\"), "{refused}");
        assert!(resolve(c, exe).is_none());
        refused
    };
    assert_eq!(reason(&c, &f.root.join("host.exe")), NOT_UNDER_SUITE_BIN);
    assert_eq!(reason(&c, &exe), NO_VERIFIED_PYTHON);
    let manifest = install.join("version.yaml");
    for (value, expected) in [
        (json!({"verified":false,"relativeExecutable":"python-runtime/runtime/python.exe"}), NO_VERIFIED_PYTHON),
        (json!({"relativeExecutable":"python-runtime/runtime/python.exe"}), NO_VERIFIED_PYTHON),
        (json!({"verified":true}), NO_VERIFIED_PYTHON),
        (json!({"verified":true,"relativeExecutable":"python-runtime/missing.exe"}), NO_VERIFIED_PYTHON),
        (json!({"verified":true,"relativeExecutable":"python-runtime"}), NO_VERIFIED_PYTHON),
        (json!({"verified":true,"relativeExecutable":"../outside.exe"}), PYTHON_LEAVES_INSTALLATION),
        (json!({"verified":true,"relativeExecutable":f.root.join("outside.exe")}), PYTHON_LEAVES_INSTALLATION),
    ] {
        fs::write(&manifest, serde_yaml_ng::to_string(&json!({"managedPython":value})).unwrap()).unwrap();
        assert_eq!(reason(&c, &exe), expected, "{value}");
    }
    fs::write(&manifest, "not: [valid").unwrap();
    assert_eq!(reason(&c, &exe), NO_VERIFIED_PYTHON);
    fs::write(&manifest, "managedPython:\n  verified: true\n  relativeExecutable: python-runtime/runtime/python.exe\n").unwrap();
    assert!(resolve_worker(&c, &exe, module, schema).is_ok());
    fs::remove_file(c.python_package_root.join("filter_designer_worker.py")).unwrap();
    assert_eq!(reason(&c, &exe), "package root has no filter_designer_worker.py");
    c.python_package_root = f.root.join("missing-package");
    assert_eq!(reason(&c, &exe), "package root has no filter_designer_worker.py");
}

#[test]
fn filter_designer_unavailable_and_request_limits_fail_before_spawn() {
    let mut s = Service::new(None);
    let response = s.request("GET", &format!("{PREFIX}capabilities"), "", b"");
    assert_eq!(response.status, 503);
    assert_eq!(
        response.body,
        b"error: Filter Designer is not available in this runtime\n"
    );
    assert_eq!(
        s.request("DELETE", &format!("{PREFIX}jobs"), "", b"")
            .status,
        405
    );
    assert_eq!(
        s.request("GET", "/api/filter/studio/capabilities", "", b"")
            .status,
        404
    );
    assert_eq!(
        s.request(
            "POST",
            &format!("{PREFIX}interpret"),
            "",
            &vec![0; MAX_REQUEST_BYTES + 1]
        )
        .status,
        413
    );
    assert!(s.worker.current().is_none());
}

#[test]
fn filter_designer_process_preserves_bytes_identity_query_status_and_export() {
    let f = Fixture::new();
    let Some(mut s) = f.service() else {
        return;
    };
    let r = s.request(
        "POST",
        &format!("{PREFIX}interpret?limit=3&raw=a%20b"),
        "application/yaml; charset=utf-8",
        b"prompt: test\n",
    );
    assert_eq!(r.status, 200);
    let value: Value = serde_json::from_slice(&r.body).unwrap();
    let request = &value["request"];
    assert_eq!(request["method"], "POST");
    assert_eq!(request["path"], format!("{PREFIX}interpret"));
    assert_eq!(request["query"], "limit=3&raw=a%20b");
    assert_eq!(request["owner"], PRINCIPAL);
    assert_eq!(request["content_type"], "application/yaml; charset=utf-8");
    assert_eq!(
        STANDARD
            .decode(request["body_b64"].as_str().unwrap())
            .unwrap(),
        b"prompt: test\n"
    );
    let pid = value["pid"].clone();
    let r = s.request("GET", &format!("{PREFIX}runs"), "", b"");
    assert_eq!(
        serde_json::from_slice::<Value>(&r.body).unwrap()["pid"],
        pid
    );
    let bytes = vec![b'a'; MAX_REQUEST_BYTES];
    assert_eq!(
        s.request("POST", &format!("{PREFIX}echo"), "application/yaml", &bytes)
            .body,
        bytes
    );
    for status in [202, 400, 404, 409, 413, 422, 503] {
        let r = s.request("POST", &format!("{PREFIX}{status}"), "", b"");
        assert_eq!(r.status, status);
        assert_eq!(r.body, b"error: worker rejection\n");
    }
    let r = s.request("POST", &format!("{PREFIX}export"), "", b"");
    assert_eq!(r.body, b"\0\xff\nexport\r\n");
    assert_eq!(r.content_type, "application/octet-stream");
    assert_eq!(
        r.headers["Content-Disposition"],
        "attachment; filename=\"filter.bin\""
    );
    assert!(s.close());
    assert!(s.close());
    assert!(f.root.join("data/orderly-close").is_file());
}

#[test]
fn filter_designer_crash_throttles_restart_and_never_replays_request() {
    let f = Fixture::new();
    let Some(mut s) = f.service() else {
        return;
    };
    let reply = s.request("POST", &format!("{PREFIX}crash"), "", b"");
    assert_eq!(reply.status, 503);
    assert_eq!(reply.body, b"error: worker unavailable\n");
    assert_eq!(s.worker.phase(), Phase::RetiredAfterFailure);
    assert_eq!(s.next_id, 1);
    assert_eq!(
        s.request("GET", &format!("{PREFIX}jobs"), "", b"").status,
        503
    );
    assert_eq!(s.next_id, 1);
    s.last_start = Some(Instant::now() - RESTART_INTERVAL);
    assert_eq!(
        s.request("GET", &format!("{PREFIX}jobs"), "", b"").status,
        200
    );
    assert_eq!(s.next_id, 2);
    assert!(s.close());
}

#[test]
fn filter_designer_protocol_corruption_reaps_owned_worker() {
    let f = Fixture::new();
    for route in ["malformed", "wrong_id", "bad_header", "bad_base64"] {
        let Some(mut s) = f.service() else {
            return;
        };
        assert_eq!(
            s.request("GET", &format!("{PREFIX}{route}"), "", b"").body,
            b"error: worker unavailable\n"
        );
        assert_eq!(s.worker.phase(), Phase::RetiredAfterFailure);
        assert!(s.close());
    }
}

#[test]
fn filter_designer_startup_failure_timeout_and_request_timeout_are_bounded() {
    let f = Fixture::new();
    for mode in ["startup_failure", "startup_timeout", "request_timeout"] {
        fs::write(f.root.join("mode"), mode).unwrap();
        let Some(mut s) = f.service() else {
            return;
        };
        s.startup_timeout = if mode == "startup_timeout" {
            Duration::from_millis(100)
        } else {
            STARTUP_TIMEOUT
        };
        s.request_timeout = Duration::from_millis(100);
        let start = Instant::now();
        let r = s.request("GET", &format!("{PREFIX}timeout"), "", b"");
        assert_eq!(r.status, 503);
        assert_eq!(r.body, b"error: worker unavailable\n");
        assert!(start.elapsed() < Duration::from_secs(5));
        assert!(s.close());
    }
}

#[test]
fn filter_designer_deadline_includes_a_worker_that_does_not_read_stdin() {
    let f = Fixture::new();
    fs::write(f.root.join("mode"), "no_read").unwrap();
    let Some(mut s) = f.service() else {
        return;
    };
    s.request_timeout = Duration::from_millis(100);
    let start = Instant::now();
    let r = s.request(
        "POST",
        &format!("{PREFIX}echo"),
        "",
        &vec![b'a'; MAX_REQUEST_BYTES],
    );
    assert_eq!(r.status, 503);
    assert!(start.elapsed() < Duration::from_secs(5));
    assert_eq!(s.worker.phase(), Phase::RetiredAfterFailure);
    assert!(s.close());
}

#[test]
fn filter_designer_guard_follows_worker_occupancy_not_reported_state() {
    // R3-03: a CANCELLED/COMPLETED state does not release while the job thread still runs.
    let f = Fixture::new();
    let Some(mut s) = f.service() else {
        return;
    };
    assert!(!s.busy());
    assert_eq!(
        s.request("POST", &format!("{PREFIX}optimize"), "", b"{}")
            .status,
        202
    );
    assert!(s.busy());
    fs::write(f.root.join("job-state"), "CANCELLED").unwrap();
    s.request("GET", &format!("{PREFIX}jobs/job-r2"), "", b"");
    assert!(s.busy(), "terminal state with a live thread must hold the guard");
    fs::write(f.root.join("occupied"), "0").unwrap();
    s.request("GET", &format!("{PREFIX}jobs/job-r2"), "", b"");
    assert!(!s.busy(), "thread exit releases the guard");
    assert!(s.close());
}

#[test]
fn filter_designer_host_poll_releases_without_a_browser() {
    // R3-01: the tab closed after admission; only the host loop observes completion.
    let f = Fixture::new();
    let Some(mut s) = f.service() else {
        return;
    };
    s.occupancy_interval = Duration::ZERO;
    assert_eq!(
        s.request("POST", &format!("{PREFIX}optimize"), "", b"{}")
            .status,
        202
    );
    s.poll();
    assert!(s.busy());
    fs::write(f.root.join("occupied"), "0").unwrap();
    s.poll();
    assert!(!s.busy(), "the host poll must release a finished job");
    assert!(s.close());
}

#[test]
fn filter_designer_confirmed_reaping_settles_the_guard() {
    // R3-02: a worker that dies mid-request is reaped; nothing of it can still execute.
    let f = Fixture::new();
    let Some(mut s) = f.service() else {
        return;
    };
    assert_eq!(
        s.request("POST", &format!("{PREFIX}optimize"), "", b"{}")
            .status,
        202
    );
    assert!(s.busy());
    assert_eq!(s.request("POST", &format!("{PREFIX}crash"), "", b"").status, 503);
    assert_eq!(s.worker.phase(), Phase::RetiredAfterFailure);
    assert!(!s.busy(), "a reaped worker leaves no executing job");
    assert!(s.close());
}
