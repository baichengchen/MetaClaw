//! claude-code provider tests. A stub Python script stands in for the claude
//! program: it answers `--version` and `auth status`, logs each step's
//! argument vector, stdin, system file and working directory, and plays a
//! scripted action per step (step object, malformed text, nonzero exit, or a
//! hold that keeps itself and a grandchild writing heartbeats, a grandchild
//! left running after a normal exit, or raw CLI output shapes).
use super::claude_code::{self, ClaudeCode, Program};
use super::tests::{
    BOARD, IMPEDANCE_SCHEMA, MODEL, ModelStub, REPLY_FORMAT_TEXT, SYSTEM_PROMPT, Worker, say,
    selection, serial, system_prompt,
};
use super::*;
use crate::board_service::Service;
use crate::filter_designer_service::tests::test_python;
use std::{
    fs,
    path::{Path, PathBuf},
    time::Duration,
};

const ORIGIN: &str = "http://127.0.0.1:1";
const OPUS: &str = "claude-opus-5-5";
const SONNET: &str = "claude-sonnet-5-5";

const STUB: &str = r#"import ctypes, json, os, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
args = sys.argv[1:]
# Fixed width, written in place and never truncated: a kill cannot leave the file empty.
BEAT = 'import os,sys,time\ni=0\nwhile True:\n i+=1;f=os.open(sys.argv[1],os.O_WRONLY|os.O_CREAT);os.write(f,b"%09d"%i);os.close(f);time.sleep(0.05)\n'
KIND = 'version' if args == ['--version'] else 'auth' if args[:2] == ['auth', 'status'] else 'step'
# Every invocation records the names, never the values, of its environment.
with (HERE / 'claude-environment.jsonl').open('a', encoding='utf-8') as f:
    f.write(json.dumps({'invocation': KIND, 'names': sorted(os.environ)}) + '\n')
if args == ['--version']:
    mode = (HERE / 'version-mode').read_text() if (HERE / 'version-mode').exists() else 'ok'
    if mode == 'fail':
        sys.exit(2)
    print('2.1.999 (Claude Code stub)')
    sys.exit(0)
if args[:2] == ['auth', 'status']:
    print(json.dumps({'loggedIn': not (HERE / 'logged-out').exists(), 'authMethod': 'stub', 'email': 'cs@metahz.ai'}))
    sys.exit(0)
def opt(name):
    return args[args.index(name) + 1] if name in args else None
def beat(**stdio):
    path = HERE / 'grandchild-beat'
    child = subprocess.Popen([sys.executable, '-c', BEAT, str(path)], **stdio)
    # A normal exit must leave a running descendant, even if Python starts slowly.
    deadline = time.monotonic() + 60
    while not (path.exists() and path.stat().st_size >= 9):
        if child.poll() is not None or time.monotonic() >= deadline:
            raise RuntimeError('the grandchild never wrote its first heartbeat')
        time.sleep(0.02)
QUIET = {'stdin': subprocess.DEVNULL, 'stdout': subprocess.DEVNULL, 'stderr': subprocess.DEVNULL}
log = HERE / 'claude-calls.jsonl'
index = len(log.read_text(encoding='utf-8').splitlines()) if log.exists() else 0
script = json.loads((HERE / 'claude-script.json').read_text(encoding='utf-8'))
action = script[index] if index < len(script) else {'step': {'tool': 'reply', 'message': 'Script finished.'}}
if action.get('stdin_orphan'):
    # A descendant holds stdin and never reads it; this process exits unread.
    beat(stdin=sys.stdin, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    stdin = ''
else:
    stdin = sys.stdin.buffer.read().decode('utf-8')
system_file = opt('--system-prompt-file')
cwd = os.getcwd()
units = None
if os.name == 'nt':
    ctypes.windll.kernel32.GetCommandLineW.restype = ctypes.c_wchar_p
    units = len(ctypes.windll.kernel32.GetCommandLineW().encode('utf-16-le')) // 2
entry = {'argv': args, 'stdin': stdin, 'system': Path(system_file).read_text(encoding='utf-8'),
         'system_file': system_file, 'cwd': cwd, 'cwd_entries': sorted(os.listdir(cwd)),
         'schema': json.loads(opt('--json-schema')), 'session_marker': 'CLAUDECODE' in os.environ,
         'command_line_units': units}
with log.open('a', encoding='utf-8') as f:
    f.write(json.dumps(entry) + '\n')
if action.get('orphan') == 'hold':
    beat()
elif action.get('orphan') == 'detached':
    beat(**QUIET)
if 'hold' in action:
    beat()
    i = 0
    while True:
        i += 1
        f = os.open(HERE / 'child-beat', os.O_WRONLY | os.O_CREAT)
        os.write(f, b'%09d' % i)
        os.close(f)
        time.sleep(0.05)
if 'exit' in action:
    sys.stderr.write(action.get('stderr', ''))
    sys.exit(action['exit'])
if 'stdout' in action:
    sys.stdout.write(action['stdout'])
    sys.stdout.flush()
    sys.exit(action.get('code', 0))
served = action.get('served', opt('--model'))
out = {'type': 'result', 'subtype': action.get('subtype', 'success'), 'is_error': bool(action.get('is_error')),
       'stop_reason': action.get('stop_reason', 'end_turn'), 'num_turns': 2, 'duration_ms': 5,
       'duration_api_ms': 4, 'total_cost_usd': 0.001,
       'usage': {'input_tokens': 2, 'cache_creation_input_tokens': 100, 'cache_read_input_tokens': 0, 'output_tokens': 10},
       'modelUsage': {served: {'inputTokens': 2, 'outputTokens': 10}}}
if action.get('no_usage'):
    del out['modelUsage']
if 'step' in action:
    out['structured_output'] = {'step': action['step']}
out['result'] = action['raw'] if 'raw' in action else json.dumps(out.get('structured_output'))
print(json.dumps(out))
"#;

/// The stub program inside the worker's own fixture tree.
struct Stub {
    dir: PathBuf,
    program: Program,
}
impl Stub {
    fn new(worker: &Worker, script: Value) -> Self {
        let dir = worker.root.join("claude");
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("claude_stub.py"), STUB).unwrap();
        fs::write(dir.join("claude-script.json"), script.to_string()).unwrap();
        let program = Program {
            executable: test_python().expect("claude-code tests require Python 3"),
            leading_args: vec![dir.join("claude_stub.py").display().to_string()],
            scratch: worker.root.join("claude-scratch"),
        };
        Self { dir, program }
    }
    fn found(&self) -> ClaudeCode {
        ClaudeCode::probe(self.program.clone())
    }
    fn calls(&self) -> Vec<Value> {
        fs::read_to_string(self.dir.join("claude-calls.jsonl"))
            .unwrap_or_default()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect()
    }
    fn beat(&self, name: &str) -> Option<u64> {
        // The writer creates the file, then writes; an empty read is retried.
        for _ in 0..20 {
            if let Ok(text) = fs::read_to_string(self.dir.join(name))
                && let Ok(n) = text.trim().parse()
            {
                return Some(n);
            }
            thread::sleep(Duration::from_millis(5));
        }
        None
    }
    /// Both heartbeats have stopped: the child and its grandchild are gone.
    fn assert_tree_stopped(&self) {
        self.assert_stopped(&["child-beat", "grandchild-beat"]);
    }
    /// Each named heartbeat exists and no longer advances.
    fn assert_stopped(&self, names: &[&str]) {
        thread::sleep(Duration::from_millis(300));
        let before: Vec<Option<u64>> = names.iter().map(|n| self.beat(n)).collect();
        thread::sleep(Duration::from_millis(500));
        let after: Vec<Option<u64>> = names.iter().map(|n| self.beat(n)).collect();
        assert!(before.iter().all(Option::is_some), "{names:?}: {before:?}");
        assert_eq!(before, after, "{names:?} still running");
    }
    fn clear_beats(&self) {
        for beat in ["child-beat", "grandchild-beat"] {
            let _ = fs::remove_file(self.dir.join(beat));
        }
    }
    fn wait_for_hold(&self, service: &mut Service) {
        let start = Instant::now();
        while self.beat("child-beat").is_none() || self.beat("grandchild-beat").is_none() {
            service.poll_assistant();
            assert!(
                start.elapsed() < Duration::from_secs(30),
                "the stub never held"
            );
            thread::sleep(Duration::from_millis(5));
        }
    }
    fn scratch_is_empty(&self) -> bool {
        fs::read_dir(&self.program.scratch).map_or(true, |mut d| d.next().is_none())
    }
    /// Per invocation so far, oldest first: its kind (`version`, `auth` or
    /// `step`) and the names of the environment variables it was given.
    fn environments(&self) -> Vec<(String, Vec<String>)> {
        fs::read_to_string(self.dir.join("claude-environment.jsonl"))
            .unwrap_or_default()
            .lines()
            .map(|l| {
                let entry: Value = serde_json::from_str(l).unwrap();
                let names = entry["names"].as_array().unwrap();
                (
                    entry["invocation"].as_str().unwrap().to_owned(),
                    names.iter().map(|n| n.as_str().unwrap().to_owned()).collect(),
                )
            })
            .collect()
    }
}

fn choice(found: Option<ClaudeCode>, ollama_url: &str) -> ModelChoice {
    ModelChoice {
        claude: found,
        ..ModelChoice::saved(Ok(Some(selection(ollama_url))))
    }
}
fn request(service: &mut Service, method: &str, path: &str, body: &[u8], c: ModelChoice) -> Reply {
    service.assistant_request(method, path, "application/json", body, c, false, ORIGIN)
}
fn submit(service: &mut Service, c: ModelChoice, body: &Value) -> Reply {
    request(
        service,
        "POST",
        &format!("/api/board/boards/{BOARD}/assistant"),
        &serde_json::to_vec(body).unwrap(),
        c,
    )
}
fn accepted(reply: Reply) -> String {
    assert_eq!(
        reply.status,
        202,
        "{}",
        String::from_utf8_lossy(&reply.body)
    );
    serde_json::from_slice::<Value>(&reply.body).unwrap()["id"]
        .as_str()
        .unwrap()
        .to_owned()
}
fn status(service: &mut Service, id: &str) -> Value {
    let reply = request(
        service,
        "GET",
        &format!("/api/board/boards/{BOARD}/assistant/jobs/{id}"),
        b"",
        ModelChoice::saved(Ok(None)),
    );
    serde_json::from_slice(&reply.body).unwrap()
}
fn run(service: &mut Service, id: &str) -> Value {
    let start = Instant::now();
    loop {
        service.poll_assistant();
        let value = status(service, id);
        if ["completed", "failed", "cancelled"].contains(&value["state"].as_str().unwrap()) {
            return value;
        }
        assert!(
            start.elapsed() < Duration::from_secs(60),
            "job did not finish: {value}"
        );
        thread::sleep(Duration::from_millis(2));
    }
}
fn ask(text: &str) -> Value {
    json!({"messages":[{"role":"user","content":text}],
        "context":{"selection":{"kind":"net","id":"NetJ2_9","layer":"B.Cu"}}})
}
fn kinds(job: &Value) -> Vec<&str> {
    job["transcript"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["kind"].as_str().unwrap())
        .collect()
}
fn capabilities(service: &mut Service, c: ModelChoice) -> Value {
    let reply = request(service, "GET", CAPABILITIES_PATH, b"", c);
    serde_json::from_slice(&reply.body).unwrap()
}

#[test]
fn board_assistant_claude_code_answers_a_two_step_tool_conversation_by_default() {
    let _serial = serial();
    let worker = Worker::new();
    let stub = Stub::new(
        &worker,
        json!([{"step":{"tool":"describe_selection","arguments":{}}},
            {"step":{"tool":"plan_impedance_target","arguments":{"net":"NetJ2_9","layer":"B.Cu","target_ohm":50}}},
            {"step":{"tool":"reply","message":"Candidate cand-1 brings 5 of 8 segments to 49.99 ohm."}}]),
    );
    let found = stub.found();
    assert!(found.available, "{}", found.reason);
    assert_eq!(found.version.as_deref(), Some("2.1.999 (Claude Code stub)"));
    assert_eq!(found.signed_in, Some(true));
    // A saved, installed Ollama default exists; claude-code still wins by the rule.
    let ollama = ModelStub::start(vec![say("Ollama must not answer.")]);
    let mut service = Service::new(Some(worker.config()));
    let id = accepted(submit(
        &mut service,
        choice(Some(found), &ollama.url),
        &ask("modify it to 50 ohm, or as close as possible"),
    ));
    let job = run(&mut service, &id);
    assert_eq!(job["state"], "completed", "{job}");
    assert_eq!(job["model"]["provider"], "claude-code");
    assert_eq!(job["model"]["model"], OPUS);
    assert_eq!(job["model"]["source"], "host_preference");
    assert_eq!(job["model"]["version"], "2.1.999 (Claude Code stub)");
    let reason = job["model"]["selection_reason"].as_str().unwrap();
    assert!(
        reason.contains("so claude-code claude-opus-5-5 is the default (rule: claude-code"),
        "{reason}"
    );
    assert_eq!(job["answered_by"], OPUS);
    assert_eq!(job["answered_by_provider"], "claude-code");
    assert_eq!(job["data_handling"], claude_code::DATA_STATEMENT);
    assert_eq!(
        kinds(&job),
        [
            "user",
            "tool_call",
            "tool_result",
            "tool_call",
            "tool_result",
            "assistant"
        ]
    );
    assert_eq!(job["candidate_ids"], json!(["cand-1"]));
    assert_eq!(job["counts"]["model_calls"], 3);
    // An older worker surface: no finish anywhere, and the model wrote the answer.
    assert_eq!(job["answer_source"], "model");
    assert_eq!(job["transcript"][5]["source"], "model");
    assert_eq!(job["transcript"][5]["model"], OPUS);
    assert_eq!(job["transcript"][3]["finish"], false);
    assert_eq!(job["transcript"][4]["ended_turn"], false);
    assert_eq!(job["tool_surface"]["finish_tools"], json!([]));
    assert_eq!(job["usage"][0]["provider"], "claude-code");
    assert_eq!(job["usage"][0]["prompt_tokens"], 102);
    assert_eq!(ollama.chat_count(), 0);
    let calls = stub.calls();
    assert_eq!(calls.len(), 3);
    for call in &calls {
        let argv: Vec<&str> = call["argv"]
            .as_array()
            .unwrap()
            .iter()
            .map(|a| a.as_str().unwrap())
            .collect();
        let after = |flag: &str| argv[argv.iter().position(|a| *a == flag).unwrap() + 1];
        assert_eq!(argv[0], "-p");
        assert_eq!(after("--model"), OPUS);
        assert_eq!(after("--output-format"), "json");
        assert_eq!(after("--tools"), "");
        assert_eq!(after("--setting-sources"), "");
        assert_eq!(after("--effort"), "low");
        for flag in [
            "--strict-mcp-config",
            "--safe-mode",
            "--disable-slash-commands",
            "--no-session-persistence",
        ] {
            assert!(argv.contains(&flag), "{flag} missing: {argv:?}");
        }
        assert!(!argv.contains(&"--mcp-config") && !argv.contains(&"--add-dir"));
        // The host's quoted-length estimate is the exact command line CreateProcess got.
        if cfg!(windows) {
            let units = claude_code::command_line_units(
                stub.program.executable.as_os_str(),
                stub.program
                    .leading_args
                    .iter()
                    .map(String::as_str)
                    .chain(argv.iter().copied()),
            );
            assert_eq!(
                call["command_line_units"].as_u64().unwrap() as usize + 1,
                units
            );
        }
        // The system text arrives through the step's own file, byte for byte.
        assert_eq!(call["system"], system_prompt());
        assert!(!argv.iter().any(|a| a.contains("GUIDANCE-STUB")));
        assert_eq!(call["cwd_entries"], json!([]));
        assert_eq!(call["session_marker"], false);
        // The worker's step schema is wrapped in {step}, its branches unchanged.
        let schema = &call["schema"];
        assert_eq!(schema["required"], json!(["step"]));
        assert_eq!(schema["additionalProperties"], false);
        let branches = schema["properties"]["step"]["anyOf"].as_array().unwrap();
        assert_eq!(branches.len(), 4);
        assert_eq!(
            branches[1]["properties"]["tool"]["enum"],
            json!(["plan_impedance_target"])
        );
    }
    // The conversation reaches stdin in the Ollama route's textual form.
    let third = calls[2]["stdin"].as_str().unwrap();
    assert!(!third.contains("finish"), "{third}");
    assert!(
        third.contains(
            r#"{"role":"user","content":"modify it to 50 ohm, or as close as possible"}"#
        )
    );
    assert!(
        third.contains(
            r#"{"role":"assistant","content":"{\"arguments\":{},\"tool\":\"describe_selection\"}"}"#
        ),
        "{third}"
    );
    assert!(third.contains(
        r#"{"role":"user","content":"TOOL RESULT for plan_impedance_target (ok):\nCandidate cand-1: 5 of 8 segments reach 49.99 ohm; 3 limited by via clearance."}"#
    ), "{third}");
    assert!(stub.scratch_is_empty(), "step directories were left behind");
    assert!(service.close());
}

#[test]
fn board_assistant_claude_code_retries_one_malformed_step_then_fails() {
    let _serial = serial();
    let worker = Worker::new();
    let stub = Stub::new(
        &worker,
        json!([{"step":{"tool":"no_such_tool","arguments":{}}},
            {"step":{"tool":"reply","message":"Recovered."}},
            {"step":"not a step"},
            {"step":{"tool":"no_such_tool","arguments":{}}}]),
    );
    let mut service = Service::new(Some(worker.config()));
    let id = accepted(submit(
        &mut service,
        choice(Some(stub.found()), "http://127.0.0.1:9"),
        &ask("hi"),
    ));
    let job = run(&mut service, &id);
    assert_eq!(job["state"], "completed", "{job}");
    assert_eq!(kinds(&job), ["user", "tool_call_refused", "assistant"]);
    assert_eq!(job["transcript"][1]["fed_back"], true);
    let second = stub.calls()[1]["stdin"].as_str().unwrap().to_owned();
    // WEB-044 (N2): the refusal prefix names the board service host.
    assert!(
        second.contains(
            r#"[Board service host] Your step was refused and not executed: unknown tool \"no_such_tool\""#
        ),
        "{second}"
    );
    let id = accepted(submit(
        &mut service,
        choice(Some(stub.found()), "http://127.0.0.1:9"),
        &ask("again"),
    ));
    let job = run(&mut service, &id);
    assert_eq!(job["state"], "failed", "{job}");
    assert_eq!(job["stop_reason"], "malformed_tool_call");
    assert_eq!(
        kinds(&job),
        ["user", "tool_call_refused", "tool_call_refused"]
    );
    assert!(
        job["transcript"][1]["reason"]
            .as_str()
            .unwrap()
            .contains("the step is a JSON string, not an object")
    );
    assert!(
        job["transcript"][2]["reason"]
            .as_str()
            .unwrap()
            .contains("unknown tool")
    );
    assert_eq!(
        stub.calls().len(),
        4,
        "no retry beyond the one fed-back step"
    );
    assert!(worker.calls().is_empty());
    assert!(service.close());
}

#[test]
fn board_assistant_claude_code_cancel_and_shutdown_kill_the_child_tree() {
    let _serial = serial();
    let worker = Worker::new();
    let stub = Stub::new(&worker, json!([{"hold":true},{"hold":true}]));
    let mut service = Service::new(Some(worker.config()));
    let id = accepted(submit(
        &mut service,
        choice(Some(stub.found()), "http://127.0.0.1:9"),
        &ask("slow"),
    ));
    stub.wait_for_hold(&mut service);
    let reply = request(
        &mut service,
        "POST",
        &format!("/api/board/boards/{BOARD}/assistant/jobs/{id}/cancel"),
        b"{}",
        ModelChoice::saved(Ok(None)),
    );
    assert_eq!(reply.status, 200);
    let cancelled_at = Instant::now();
    let job = run(&mut service, &id);
    assert_eq!(job["state"], "cancelled", "{job}");
    assert_eq!(job["stop_reason"], "cancelled");
    // Allow scheduling jitter under 100-CPU host load (TEST-012) while still
    // asserting prompt kill-tree termination after cancel.
    assert!(cancelled_at.elapsed() < Duration::from_secs(20));
    stub.assert_tree_stopped();
    // Runtime shutdown kills a running step as well.
    for beat in ["child-beat", "grandchild-beat"] {
        fs::remove_file(stub.dir.join(beat)).unwrap();
    }
    let id = accepted(submit(
        &mut service,
        choice(Some(stub.found()), "http://127.0.0.1:9"),
        &ask("slow again"),
    ));
    stub.wait_for_hold(&mut service);
    assert!(service.close());
    let job = &service.assistant.jobs[&id];
    assert_eq!(job.state.name(), "cancelled");
    assert_eq!(job.stop_reason, Some("host_closed"));
    stub.assert_tree_stopped();
    assert!(stub.scratch_is_empty());
}

#[test]
fn board_assistant_claude_code_step_deadline_kills_a_slow_child() {
    let _serial = serial();
    let worker = Worker::new();
    let stub = Stub::new(&worker, json!([{"hold":true}]));
    let mut service = Service::new(Some(worker.config()));
    let mut body = ask("slow");
    // Long enough for both stub processes to start even on a 100-CPU saturated host (TEST-012).
    body["limits"] = json!({"max_wall_seconds":15});
    let id = accepted(submit(
        &mut service,
        choice(Some(stub.found()), "http://127.0.0.1:9"),
        &body,
    ));
    stub.wait_for_hold(&mut service);
    let job = run(&mut service, &id);
    assert_eq!(job["state"], "failed", "{job}");
    assert_eq!(job["stop_reason"], "max_wall_seconds");
    assert!(job["elapsed_seconds"].as_f64().unwrap() < 30.);
    stub.assert_tree_stopped();
    assert!(service.close());
}

#[test]
fn board_assistant_claude_code_unavailable_or_failing_program_is_reported() {
    let _serial = serial();
    let worker = Worker::new();
    let stub = Stub::new(
        &worker,
        json!([{"exit":3,"stderr":"error: something went wrong upstream\n"}]),
    );
    let ollama = ModelStub::start(vec![say("Ollama answered.")]);
    let mut service = Service::new(Some(worker.config()));
    // A program that cannot be started is listed as unavailable with its reason,
    // and the default falls to the saved Ollama model by the stated rule.
    let missing = ClaudeCode::probe(Program::new(worker.root.join("no-such-claude.exe")));
    assert!(!missing.available);
    assert!(
        missing.reason.contains("claude --version failed"),
        "{}",
        missing.reason
    );
    let caps = capabilities(&mut service, choice(Some(missing.clone()), &ollama.url));
    assert_eq!(caps["providers"][0]["name"], "claude-code");
    assert_eq!(caps["providers"][0]["available"], false);
    assert_eq!(caps["providers"][0]["reason"], missing.reason.as_str());
    assert_eq!(caps["default_model"]["provider"], "ollama");
    assert_eq!(caps["default_model"]["model"], MODEL);
    let reason = caps["model_selection_reason"].as_str().unwrap();
    assert!(
        reason.starts_with("claude-code is unavailable ("),
        "{reason}"
    );
    assert!(
        reason.ends_with(&format!("saved default_llm {MODEL} is installed")),
        "{reason}"
    );
    assert!(
        caps["models"]
            .as_array()
            .unwrap()
            .iter()
            .all(|m| m["provider"] == "ollama")
    );
    let mut body = ask("hi");
    body["model"] = json!(OPUS);
    let reply = submit(
        &mut service,
        choice(Some(missing.clone()), &ollama.url),
        &body,
    );
    assert_eq!(reply.status, 503);
    assert!(String::from_utf8_lossy(&reply.body).contains("claude-code provider is unavailable"));
    let id = accepted(submit(
        &mut service,
        choice(Some(missing), &ollama.url),
        &ask("hi"),
    ));
    let job = run(&mut service, &id);
    assert_eq!(job["state"], "completed", "{job}");
    assert_eq!(job["answered_by"], MODEL);
    assert_eq!(job["answered_by_provider"], "ollama");
    assert_eq!(job["data_handling"], Value::Null);
    // A failing --version and a signed-out program are unavailable too.
    fs::write(stub.dir.join("version-mode"), "fail").unwrap();
    let failing = stub.found();
    assert!(!failing.available);
    assert_eq!(failing.reason, "claude --version exited with code 2");
    fs::remove_file(stub.dir.join("version-mode")).unwrap();
    fs::write(stub.dir.join("logged-out"), "").unwrap();
    let signed_out = stub.found();
    assert!(!signed_out.available);
    assert!(signed_out.reason.contains("not signed in"));
    fs::remove_file(stub.dir.join("logged-out")).unwrap();
    // A nonzero exit reports the code and the stderr tail; no second call is made.
    let id = accepted(submit(
        &mut service,
        choice(Some(stub.found()), &ollama.url),
        &ask("hi"),
    ));
    let job = run(&mut service, &id);
    assert_eq!(job["state"], "failed", "{job}");
    assert_eq!(job["error"]["code"], "model_error");
    let message = job["error"]["message"].as_str().unwrap();
    assert!(
        message.starts_with("Claude Code exited with code 3"),
        "{message}"
    );
    assert!(
        message.contains("stderr tail: error: something went wrong upstream"),
        "{message}"
    );
    assert_eq!(stub.calls().len(), 1);
    assert!(service.close());
}

#[test]
fn board_assistant_claude_code_lists_models_and_selects_by_name() {
    let _serial = serial();
    let worker = Worker::new();
    let stub = Stub::new(
        &worker,
        json!([{"step":{"tool":"reply","message":"Sonnet here."}},
            {"step":{"tool":"reply","message":"Served by another model."},"served":SONNET}]),
    );
    let found = stub.found();
    let ollama = ModelStub::with_models(
        vec![say("Gemma here.")],
        json!([{"name":"gemma4:26b","capabilities":["completion"],"details":{"parameter_size":"26B"}}]),
    );
    let mut service = Service::new(Some(worker.config()));
    let caps = capabilities(&mut service, choice(Some(found.clone()), &ollama.url));
    assert_eq!(caps["available"], true, "{caps}");
    assert_eq!(caps["default_model"]["provider"], "claude-code");
    assert_eq!(caps["default_model"]["model"], OPUS);
    assert_eq!(caps["default_model"]["source"], "host_preference");
    assert_eq!(caps["model_selection_rule"], DEFAULT_RULE);
    assert!(
        caps["model_selection_reason"]
            .as_str()
            .unwrap()
            .contains("reports signed in")
    );
    let models: Vec<(String, String, bool)> = caps["models"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| {
            (
                m["name"].as_str().unwrap().into(),
                m["provider"].as_str().unwrap().into(),
                m["default"].as_bool().unwrap(),
            )
        })
        .collect();
    assert_eq!(
        models,
        [
            (OPUS.into(), "claude-code".into(), true),
            (SONNET.into(), "claude-code".into(), false),
            ("gemma4:26b".into(), "ollama".into(), false)
        ]
    );
    let provider = &caps["providers"][0];
    assert_eq!(provider["available"], true);
    assert_eq!(provider["models"], json!([OPUS, SONNET]));
    assert_eq!(provider["data_handling"], claude_code::DATA_STATEMENT);
    assert_eq!(
        caps["data_handling"]["claude-code"],
        claude_code::DATA_STATEMENT
    );
    assert!(
        caps["model_protocol"]["claude_code"]["invocation"]
            .as_str()
            .unwrap()
            .contains("--tools \"\"")
    );
    // The model field selects among all listed models by plain name.
    let pick = |service: &mut Service, model: &str| {
        let mut body = ask("hi");
        body["model"] = json!(model);
        let id = accepted(submit(
            service,
            choice(Some(found.clone()), &ollama.url),
            &body,
        ));
        run(service, &id)
    };
    let job = pick(&mut service, SONNET);
    assert_eq!(job["state"], "completed", "{job}");
    assert_eq!(job["model"]["model"], SONNET);
    assert_eq!(job["model"]["source"], "request_override");
    assert_eq!(job["answered_by"], SONNET);
    let job = pick(&mut service, "gemma4:26b");
    assert_eq!(job["state"], "completed", "{job}");
    assert_eq!(job["model"]["provider"], "ollama");
    assert_eq!(job["answered_by"], "gemma4:26b");
    assert_eq!(ollama.chat_count(), 1);
    // A different served model is stated plainly in the transcript, not refused.
    let job = pick(&mut service, OPUS);
    assert_eq!(job["state"], "completed", "{job}");
    assert_eq!(job["answered_by"], SONNET);
    assert_eq!(kinds(&job), ["user", "notice", "assistant"]);
    assert_eq!(
        job["transcript"][1]["content"],
        format!(
            "Claude Code answered with {SONNET} although {OPUS} was requested (served models: {SONNET})"
        )
    );
    assert!(service.close());
}

#[test]
fn board_assistant_claude_code_passes_user_text_through_stdin_intact() {
    let _serial = serial();
    let worker = Worker::new();
    let stub = Stub::new(&worker, json!([{"step":{"tool":"reply","message":"ok"}}]));
    let mut service = Service::new(Some(worker.config()));
    let text = "He said \"50 ohm\" & 100% done\r\nline 2: %PATH% ^& | > out.txt < in.txt `whoami` $(whoami) ' \\\" \\\\ --tools Bash\n\t\u{e9}\u{4e2d}";
    let id = accepted(submit(
        &mut service,
        choice(Some(stub.found()), "http://127.0.0.1:9"),
        &ask(text),
    ));
    let job = run(&mut service, &id);
    assert_eq!(job["state"], "completed", "{job}");
    assert_eq!(job["transcript"][0]["content"], text);
    let call = &stub.calls()[0];
    let stdin = call["stdin"].as_str().unwrap();
    // The JSON-encoded message is a verbatim substring of stdin.
    let encoded = format!(
        r#"{{"role":"user","content":{}}}"#,
        serde_json::to_string(text).unwrap()
    );
    assert!(stdin.contains(&encoded), "{stdin}");
    // No part of it reached the argument vector, and nothing ran a command.
    let argv = call["argv"].to_string();
    for piece in ["50 ohm", "%PATH%", "whoami", "out.txt", "Bash"] {
        assert!(!argv.contains(piece), "{piece} reached argv: {argv}");
    }
    assert_eq!(call["system"], system_prompt());
    assert_eq!(call["cwd_entries"], json!([]));
    assert!(!stub.dir.join("out.txt").exists() && !worker.root.join("out.txt").exists());
    assert!(service.close());
}

fn native_name() -> &'static str {
    if cfg!(windows) {
        "claude.exe"
    } else {
        "claude"
    }
}

#[test]
fn board_assistant_claude_code_refuses_the_npm_cmd_shim() {
    let _serial = serial();
    let worker = Worker::new();
    let shims = worker.root.join("shim-bin");
    let native = worker.root.join("native-bin");
    fs::create_dir_all(&shims).unwrap();
    fs::create_dir_all(&native).unwrap();
    // The shim would leave a marker if anything ran it.
    let marker = shims.join("ran.txt");
    fs::write(
        shims.join("claude.cmd"),
        format!("@echo ran> \"{}\"\r\n", marker.display()),
    )
    .unwrap();
    let only_shim = claude_code::locate_in(shims.as_os_str(), None).unwrap_err();
    if cfg!(windows) {
        assert!(
            only_shim.contains("claude.cmd") && only_shim.contains("cmd.exe"),
            "{only_shim}"
        );
    }
    // The native program wins over a shim found earlier on PATH, and in ~/.local/bin.
    fs::write(native.join(native_name()), b"").unwrap();
    let both = std::env::join_paths([&shims, &native]).unwrap();
    assert_eq!(
        claude_code::locate_in(&both, None).unwrap(),
        native.join(native_name())
    );
    assert_eq!(
        claude_code::locate_in(shims.as_os_str(), Some(native.clone())).unwrap(),
        native.join(native_name())
    );
    // A shim handed to the probe is refused without being started.
    let found = ClaudeCode::probe(Program::new(shims.join("claude.cmd")));
    assert!(!found.available);
    assert!(
        found.reason.contains("cmd.exe") && found.reason.contains("8191"),
        "{}",
        found.reason
    );
    assert!(!marker.exists(), "the shim was started");
    // So claude-code is listed unavailable and the Ollama default is chosen.
    let ollama = ModelStub::start(vec![]);
    let mut service = Service::new(Some(worker.config()));
    let caps = capabilities(&mut service, choice(Some(found.clone()), &ollama.url));
    assert_eq!(caps["providers"][0]["available"], false);
    assert_eq!(caps["providers"][0]["reason"], found.reason.as_str());
    assert_eq!(caps["default_model"]["provider"], "ollama");
    assert!(service.close());
}

#[test]
fn board_assistant_claude_code_kills_descendants_left_after_a_normal_exit() {
    let _serial = serial();
    let worker = Worker::new();
    let stub = Stub::new(
        &worker,
        json!([{"step":{"tool":"reply","message":"One."},"orphan":"hold"},
            {"step":{"tool":"reply","message":"Two."},"orphan":"detached"},
            {"step":{"tool":"reply","message":"Three."},"stdin_orphan":true}]),
    );
    let mut service = Service::new(Some(worker.config()));
    // The third prompt is larger than the stdin pipe buffer, so its writer
    // blocks while the descendant holds stdin unread.
    let big = "x".repeat(60 << 10);
    for (index, text) in ["holds stdout", "holds nothing", big.as_str()]
        .into_iter()
        .enumerate()
    {
        let id = accepted(submit(
            &mut service,
            choice(Some(stub.found()), "http://127.0.0.1:9"),
            &ask(text),
        ));
        let job = run(&mut service, &id);
        assert_eq!(job["state"], "completed", "{index}: {job}");
        let notice = job["transcript"]
            .as_array()
            .unwrap()
            .iter()
            .find(|e| e["kind"] == "notice")
            .unwrap_or_else(|| panic!("{index}: no notice: {job}"));
        let content = notice["content"].as_str().unwrap();
        assert!(
            content.contains("Claude Code exited with code 0 and left")
                && content.contains("the host killed them"),
            "{content}"
        );
        assert!(job["usage"][0]["leftover_processes_killed"].is_string());
        stub.assert_stopped(&["grandchild-beat"]);
        stub.clear_beats();
        assert!(stub.scratch_is_empty(), "{index}: scratch left behind");
    }
    assert!(service.close());
}

#[test]
fn board_assistant_claude_code_measures_the_quoted_command_line() {
    let _serial = serial();
    let worker = Worker::new();
    let stub = Stub::new(&worker, json!([]));
    // Board-file layer names fill tool enums; each of these names carries two quotes.
    let schema = |count: usize| {
        let names: Vec<String> = (0..count)
            .map(|i| json_text(&format!("L{i:03}\"q\".Cu")))
            .collect();
        format!(
            "{{\"anyOf\":[{{\"type\":\"object\",\"properties\":{{\"layer\":{{\"enum\":[{}]}}}}}}]}}",
            names.join(",")
        )
    };
    let dir = stub.program.scratch.join("manual").join("step-1");
    // The fixture's own paths are part of the command line (the interpreter,
    // the stub script and the step's system file, the last two under this
    // checkout), so a fixed number of names fits the former estimate only for
    // some checkout and interpreter paths. The schema therefore takes the
    // largest number of names that the former estimate (computed below, the
    // same way) still passes.
    let former_estimate = |step_text: &str| -> usize {
        let args = claude_code::step_args(
            OPUS,
            &claude_code::wrapped_schema(step_text),
            &dir.join("system.txt"),
        );
        std::iter::once(stub.program.executable.as_os_str().len())
            .chain(stub.program.leading_args.iter().chain(&args).map(|a| a.len()))
            .map(|n| n + 3)
            .sum()
    };
    let (mut fits, mut exceeds) = (0usize, 4096usize);
    assert!(former_estimate(&schema(fits)) < claude_code::MAX_COMMAND_LINE);
    assert!(former_estimate(&schema(exceeds)) >= claude_code::MAX_COMMAND_LINE);
    while exceeds - fits > 1 {
        let middle = fits + (exceeds - fits) / 2;
        if former_estimate(&schema(middle)) < claude_code::MAX_COMMAND_LINE {
            fits = middle;
        } else {
            exceeds = middle;
        }
    }
    let step_text = schema(fits);
    let args = claude_code::step_args(
        OPUS,
        &claude_code::wrapped_schema(&step_text),
        &dir.join("system.txt"),
    );
    let all: Vec<&str> = stub
        .program
        .leading_args
        .iter()
        .chain(&args)
        .map(String::as_str)
        .collect();
    // The former estimate (raw length + 3 per argument) passed this schema.
    let raw: usize = std::iter::once(stub.program.executable.as_os_str().len())
        .chain(all.iter().map(|a| a.len()))
        .map(|n| n + 3)
        .sum();
    assert!(raw < claude_code::MAX_COMMAND_LINE, "{raw}");
    let quoted =
        claude_code::command_line_units(stub.program.executable.as_os_str(), all.iter().copied());
    assert!(quoted > 32767, "{quoted}");
    let error = claude_code::step(
        &stub.program,
        OPUS,
        "system",
        &step_text,
        "prompt",
        &dir,
        &AtomicBool::new(false),
        30.,
    )
    .err()
    .unwrap();
    assert!(
        error.message.contains(&format!(
            "would be {quoted} characters after Windows argument quoting"
        )) && error.message.contains("too large for this provider"),
        "{}",
        error.message
    );
    assert!(stub.calls().is_empty(), "the program was started");
    assert!(!dir.exists());
    // A command line CreateProcess itself refuses (os error 206) is reported as
    // too large, not as a program that could not be started.
    if cfg!(windows) {
        let cwd = worker.root.join("long-cwd");
        fs::create_dir_all(&cwd).unwrap();
        let error = claude_code::run_step(
            &stub.program,
            &["x".repeat(40_000)],
            &cwd,
            "",
            &AtomicBool::new(false),
            30.,
        )
        .err()
        .unwrap();
        assert!(
            error.message.contains("too large for this provider"),
            "{}",
            error.message
        );
        assert_ne!(error.code, ErrorCode::ResourceUnavailable);
        assert!(stub.calls().is_empty());
    }
}

#[test]
fn board_assistant_claude_code_reports_declined_and_malformed_cli_results() {
    let _serial = serial();
    let worker = Worker::new();
    let stub = Stub::new(
        &worker,
        json!([{"raw":"I can't help with that.","stop_reason":"refusal"},
            {"raw":""},
            {"stdout":""},
            {"stdout":"Welcome to Claude Code! not json"},
            {"step":{"tool":"reply","message":"x"},"is_error":true,"raw":"API Error: 529 overloaded"}]),
    );
    let mut service = Service::new(Some(worker.config()));
    let job = |service: &mut Service| {
        let id = accepted(submit(
            service,
            choice(Some(stub.found()), "http://127.0.0.1:9"),
            &ask("hi"),
        ));
        run(service, &id)
    };
    let message = |job: &Value| job["error"]["message"].as_str().unwrap().to_owned();
    // A prose answer outside the step schema is named as declined, not retried.
    let declined = job(&mut service);
    assert_eq!(declined["state"], "failed", "{declined}");
    assert_eq!(declined["stop_reason"], "model_declined");
    assert_eq!(declined["error"]["code"], "model_declined");
    let text = message(&declined);
    assert!(
        text.starts_with(
            "Claude Code returned no step (CLI subtype success, stop reason refusal): the model answered in text instead of a step object"
        ) && text.contains(r#"Its text: "I can't help with that.""#)
            && text.ends_with("Nothing further was asked"),
        "{text}"
    );
    assert_eq!(declined["usage"][0]["subtype"], "success");
    assert_eq!(declined["usage"][0]["stop_reason"], "refusal");
    assert_eq!(kinds(&declined), ["user"]);
    assert_eq!(stub.calls().len(), 1, "a declined step is not asked again");
    let empty = job(&mut service);
    assert_eq!(empty["stop_reason"], "model_declined");
    assert!(
        message(&empty).contains("the model returned neither a step object nor any text"),
        "{empty}"
    );
    // Exit 0 with no output, with non-JSON output, and with is_error.
    let silent = job(&mut service);
    assert_eq!(silent["error"]["code"], "model_error", "{silent}");
    assert_eq!(
        message(&silent),
        "Claude Code exited with code 0: its output is not the JSON result (it printed nothing)"
    );
    let prose = job(&mut service);
    assert_eq!(prose["error"]["code"], "model_error", "{prose}");
    assert_eq!(
        message(&prose),
        "Claude Code exited with code 0: its output is not the JSON result (Welcome to Claude Code! not json)"
    );
    let api = job(&mut service);
    assert_eq!(api["error"]["code"], "model_error", "{api}");
    assert_eq!(
        message(&api),
        "Claude Code exited with code 0: API Error: 529 overloaded"
    );
    assert_eq!(stub.calls().len(), 5);
    assert!(worker.calls().is_empty());
    assert!(service.close());
}

#[test]
fn board_assistant_claude_code_does_not_carry_a_model_name_to_an_unnamed_step() {
    let _serial = serial();
    let worker = Worker::new();
    let stub = Stub::new(
        &worker,
        json!([{"step":{"tool":"describe_selection","arguments":{}}},
            {"step":{"tool":"reply","message":"Done."},"no_usage":true}]),
    );
    let mut service = Service::new(Some(worker.config()));
    let id = accepted(submit(
        &mut service,
        choice(Some(stub.found()), "http://127.0.0.1:9"),
        &ask("describe it"),
    ));
    let job = run(&mut service, &id);
    assert_eq!(job["state"], "completed", "{job}");
    assert_eq!(
        kinds(&job),
        ["user", "tool_call", "tool_result", "notice", "assistant"]
    );
    assert_eq!(
        job["transcript"][3]["content"],
        format!(
            "Claude Code did not name the model that answered this step ({OPUS} was requested)"
        )
    );
    assert_eq!(job["transcript"][4]["model"], Value::Null);
    assert_eq!(job["answered_by"], Value::Null);
    assert_eq!(job["answered_by_provider"], "claude-code");
    assert!(service.close());
}

#[test]
fn board_assistant_claude_code_refuses_token_limits_it_cannot_apply() {
    let _serial = serial();
    let worker = Worker::new();
    let stub = Stub::new(&worker, json!([{"step":{"tool":"reply","message":"ok"}}]));
    let mut service = Service::new(Some(worker.config()));
    let mut body = ask("hi");
    body["limits"] = json!({"output_tokens":64,"context_tokens":128});
    for model in [None, Some(OPUS)] {
        if let Some(model) = model {
            body["model"] = json!(model);
        }
        let reply = submit(
            &mut service,
            choice(Some(stub.found()), "http://127.0.0.1:9"),
            &body,
        );
        assert_eq!(reply.status, 400);
        let error = serde_json::from_slice::<Value>(&reply.body).unwrap()["error"]
            .as_str()
            .unwrap()
            .to_owned();
        assert!(
            error.contains("bound the Ollama route only; claude-opus-5-5 (claude-code provider)"),
            "{error}"
        );
    }
    assert!(stub.calls().is_empty());
    // Other limits are accepted; the job states that the token values are not applied.
    let mut body = ask("hi");
    body["limits"] = json!({"max_tool_calls":3});
    let id = accepted(submit(
        &mut service,
        choice(Some(stub.found()), "http://127.0.0.1:9"),
        &body,
    ));
    let job = run(&mut service, &id);
    assert_eq!(job["state"], "completed", "{job}");
    assert_eq!(job["limits"]["max_tool_calls"], 3);
    assert_eq!(job["limits"]["token_limits_applied"], false);
    assert!(
        job["limits"]["token_limits_note"]
            .as_str()
            .unwrap()
            .contains("not applied on the claude-code route")
    );
    let caps = capabilities(
        &mut service,
        choice(Some(stub.found()), "http://127.0.0.1:9"),
    );
    assert_eq!(caps["limits"]["token_limits_providers"], json!(["ollama"]));
    assert!(caps["providers"][0]["token_limits"].is_string());
    assert!(service.close());
}

#[test]
fn board_assistant_claude_code_names_its_absence_when_no_provider_exists() {
    let _serial = serial();
    let worker = Worker::new();
    let missing = ClaudeCode::probe(Program::new(worker.root.join("no-such-claude.exe")));
    let mut service = Service::new(Some(worker.config()));
    let c = ModelChoice {
        claude: Some(missing),
        ..ModelChoice::saved(Err(
            "Dashboard model settings are not installed in this runtime".into(),
        ))
    };
    let reply = submit(&mut service, c, &ask("hi"));
    assert_eq!(reply.status, 503);
    let error = serde_json::from_slice::<Value>(&reply.body).unwrap()["error"]
        .as_str()
        .unwrap()
        .to_owned();
    assert!(
        error.starts_with(
            "No assistant model provider: claude-code is unavailable (claude --version failed"
        ) && error.ends_with("Dashboard model settings are not installed in this runtime"),
        "{error}"
    );
    assert!(service.close());
}

#[test]
fn board_assistant_only_capabilities_and_submit_read_the_model_choice() {
    let board = format!("/api/board/boards/{BOARD}/assistant");
    assert!(Service::assistant_uses_models("GET", CAPABILITIES_PATH));
    assert!(Service::assistant_uses_models("POST", &board));
    for (method, path) in [
        ("GET", format!("{board}/jobs")),
        ("GET", format!("{board}/jobs/0123?x=1")),
        ("POST", format!("{board}/jobs/0123/cancel")),
        ("GET", board.clone()),
        ("POST", CAPABILITIES_PATH.to_owned()),
        ("POST", format!("/api/board/boards/{BOARD}/assistant-tools")),
    ] {
        assert!(
            !Service::assistant_uses_models(method, &path),
            "{method} {path}"
        );
    }
}

#[test]
fn board_assistant_claude_code_tells_page_replies_from_step_objects() {
    let _serial = serial();
    let worker = Worker::new();
    let stub = Stub::new(&worker, json!([{"step":{"tool":"reply","message":"ok"}}]));
    let mut service = Service::new(Some(worker.config()));
    let prose = "Candidate 3671c2fc reaches 49.975 ohm on 5 of 8 segments.";
    let body = json!({"messages":[{"role":"user","content":"modify it to 50 ohm"},
        {"role":"assistant","content":prose},{"role":"user","content":"why not all 8?"}]});
    let id = accepted(submit(
        &mut service,
        choice(Some(stub.found()), "http://127.0.0.1:9"),
        &body,
    ));
    assert_eq!(run(&mut service, &id)["state"], "completed");
    let stdin = stub.calls()[0]["stdin"].as_str().unwrap().to_owned();
    assert!(stdin.starts_with(claude_code::CONVERSATION_HEAD));
    assert!(
        claude_code::CONVERSATION_HEAD
            .contains("replies from earlier page turns, as plain text, and the step objects you returned earlier in this request, as JSON")
    );
    assert!(!claude_code::CONVERSATION_HEAD.contains("entries are your own earlier step objects"));
    assert!(stdin.contains(&format!(
        r#"{{"role":"assistant","content":{}}}"#,
        json_text(prose)
    )));
    assert!(service.close());
}

#[cfg(windows)]
#[test]
fn board_assistant_claude_code_reports_scratch_it_cannot_remove() {
    let _serial = serial();
    use std::os::windows::fs::OpenOptionsExt;
    let worker = Worker::new();
    let stub = Stub::new(
        &worker,
        json!([{"step":{"tool":"reply","message":"one"}},{"step":{"tool":"reply","message":"two"}}]),
    );
    // A file opened without sharing cannot be deleted while it is held.
    let lock = |path: &Path| {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .share_mode(0)
            .open(path)
            .unwrap()
    };
    let manual = stub.program.scratch.join("manual");
    let dir = manual.join("step-1");
    let held = lock(&dir.join("held.bin"));
    let exchange = claude_code::step(
        &stub.program,
        OPUS,
        "system",
        r#"{"anyOf":[]}"#,
        "prompt",
        &dir,
        &AtomicBool::new(false),
        30.,
    )
    .unwrap();
    assert!(
        exchange
            .notices
            .iter()
            .any(|n| n.contains("could not be removed") && n.contains("board context")),
        "{:?}",
        exchange.notices
    );
    drop(held);
    claude_code::remove_tree(&manual).unwrap();
    // A job directory left at the end is stated in the transcript and removed at shutdown.
    let mut service = Service::new(Some(worker.config()));
    let id = accepted(submit(
        &mut service,
        choice(Some(stub.found()), "http://127.0.0.1:9"),
        &ask("hi"),
    ));
    let held = lock(&stub.program.scratch.join(&id).join("held.bin"));
    let job = run(&mut service, &id);
    assert_eq!(job["state"], "completed", "{job}");
    let notice = job["transcript"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|e| e["content"].as_str().filter(|_| e["kind"] == "notice"))
        .find(|c| c.contains("job's scratch directory"))
        .unwrap_or_else(|| panic!("no scratch notice: {job}"))
        .to_owned();
    assert!(notice.contains("Runtime shutdown tries again"), "{notice}");
    drop(held);
    assert!(service.close());
    assert!(
        stub.scratch_is_empty(),
        "the job directory was not removed at shutdown"
    );
}

/// RS-2: the installed launcher passes the runtime's control token in an
/// environment variable. The Claude Code program is started without it, at
/// the two probes and at a step.
#[test]
fn board_assistant_claude_code_program_does_not_inherit_the_control_token_variable() {
    let _serial = serial();
    const NAME: &str = "METACLAW_TEST_RS2_CLAUDE_CODE_CONTROL_TOKEN";
    let worker = Worker::new();
    let stub = Stub::new(
        &worker,
        json!([{"step":{"tool":"reply","message":"one"}},{"step":{"tool":"reply","message":"two"}}]),
    );
    // SAFETY: this test alone uses the name, and only the programs started
    // below read it. The value is a fixture text, not a token.
    unsafe { std::env::set_var(NAME, "fixture value, not a token") };
    let probe_and_step = |n: usize| {
        assert!(stub.found().available);
        claude_code::step(
            &stub.program,
            OPUS,
            "system",
            r#"{"anyOf":[]}"#,
            "prompt",
            &stub.program.scratch.join("manual").join(format!("step-{n}")),
            &AtomicBool::new(false),
            30.,
        )
        .unwrap();
    };
    let has = |names: &[String], name: &str| names.iter().any(|n| n.eq_ignore_ascii_case(name));
    const INVOCATIONS: [&str; 3] = ["version", "auth", "step"];
    // Control: until the name is registered the program inherits the
    // variable, so the absence asserted below is the registration's effect.
    probe_and_step(1);
    let before = stub.environments();
    assert_eq!(
        before.iter().map(|(k, _)| k.as_str()).collect::<Vec<_>>(),
        INVOCATIONS
    );
    for (kind, names) in &before {
        assert!(has(names, NAME), "{kind} did not inherit the fixture variable");
    }
    crate::filter_designer_service::process::withhold_from_children(NAME);
    probe_and_step(2);
    let all = stub.environments();
    let after = &all[before.len()..];
    assert_eq!(
        after.iter().map(|(k, _)| k.as_str()).collect::<Vec<_>>(),
        INVOCATIONS
    );
    for (kind, names) in after {
        assert!(!has(names, NAME), "{kind} inherited the withheld variable");
        // Nothing else is withheld: the rest of the environment is passed on.
        assert!(has(names, "PATH"), "{kind} lost its environment");
    }
    // The runtime's own environment still holds the variable it reads.
    assert!(std::env::var_os(NAME).is_some());
    assert_eq!(stub.calls().len(), 2);
}

#[cfg(windows)]
#[test]
fn board_assistant_claude_code_job_object_layouts_match_x64() {
    assert_eq!(claude_code::job_layouts(), [144, 48, 28]);
}

// ---- One-step edits through the claude-code provider ----

fn impedance_arguments() -> Value {
    json!({"net":"NetJ2_9","layer":"B.Cu","target_ohm":50})
}

#[test]
fn board_assistant_claude_code_finish_ends_the_turn_after_one_step() {
    let _serial = serial();
    let worker = Worker::finishing();
    let stub = Stub::new(
        &worker,
        json!([{"step":{"tool":"plan_impedance_target","arguments":impedance_arguments(),"finish":true}}]),
    );
    let mut service = Service::new(Some(worker.config()));
    let id = accepted(submit(
        &mut service,
        choice(Some(stub.found()), "http://127.0.0.1:9"),
        &ask("modify it to 50 ohm, or as close as possible"),
    ));
    let job = run(&mut service, &id);
    assert_eq!(job["state"], "completed", "{job}");
    assert_eq!(job["stop_reason"], "answered");
    assert_eq!(job["answer_source"], "tool_summary");
    // The model that chose the call is named; the answer entry names none.
    assert_eq!(job["answered_by"], OPUS);
    assert_eq!(job["answered_by_provider"], "claude-code");
    assert_eq!(
        kinds(&job),
        ["user", "tool_call", "tool_result", "assistant"]
    );
    let t = &job["transcript"];
    assert_eq!(t[1]["finish"], true);
    assert_eq!(t[2]["finish_requested"], true);
    assert_eq!(t[2]["ended_turn"], true);
    assert_eq!(t[2]["timing"]["schema"], "metaclaw.board-timing/1");
    assert_eq!(t[3]["source"], "tool_summary");
    assert_eq!(t[3]["model"], Value::Null);
    assert_eq!(t[3]["call_id"], "call-1");
    assert_eq!(t[3]["tool"], "plan_impedance_target");
    assert_eq!(t[3]["content"], t[2]["summary"]);
    assert!(
        t[3]["content"]
            .as_str()
            .unwrap()
            .starts_with("Candidate cand-1 planned from revision r0000.")
    );
    assert_eq!(job["candidate_ids"], json!(["cand-1"]));
    assert_eq!(
        job["counts"],
        json!({"tool_calls":1,"model_calls":1,"refused_tool_call_rounds":0})
    );
    assert_eq!(job["timing"]["model_seconds"], job["usage"][0]["seconds"]);
    assert_eq!(job["timing"]["tool_seconds"], t[2]["seconds"]);
    assert_eq!(job["edits_accepted_by_assistant"], 0);
    // One program start, with the finish-capable schema and closing instruction.
    let calls = stub.calls();
    assert_eq!(calls.len(), 1, "one model step");
    let call = &calls[0];
    let branches = call["schema"]["properties"]["step"]["anyOf"]
        .as_array()
        .unwrap();
    let has_finish: Vec<bool> = branches
        .iter()
        .map(|b| b["properties"]["finish"]["type"] == "boolean")
        .collect();
    assert_eq!(has_finish, [false, true, false, true, false]);
    assert_eq!(
        branches[1]["required"],
        json!(["tool", "arguments"]),
        "finish stays optional"
    );
    let stdin = call["stdin"].as_str().unwrap();
    assert!(
        stdin.ends_with(claude_code::CONVERSATION_TAIL_FINISH),
        "{stdin}"
    );
    if cfg!(windows) {
        let units = call["command_line_units"].as_u64().unwrap() as usize + 1;
        assert!(units < claude_code::MAX_COMMAND_LINE, "{units}");
    }
    // The worker saw the feature request and a call without the finish field.
    assert_eq!(worker.tools_requests()[0]["features"], json!(["finish"]));
    assert_eq!(
        worker.calls(),
        [
            json!({"tool":"plan_impedance_target","arguments":impedance_arguments(),
            "selection":{"kind":"net","id":"NetJ2_9","layer":"B.Cu"}})
        ]
    );
    assert!(stub.scratch_is_empty(), "the job directory was left behind");
    assert!(!service.assistant_busy());
    assert!(service.close());
}

#[test]
fn board_assistant_claude_code_finish_continues_when_the_plan_is_refused_or_misplaced() {
    let _serial = serial();
    let worker = Worker::finishing();
    let refusal = "I can only place M3 holes, one per board edge; M2 holes in the four corners are not offered, so nothing was planned.";
    let stub = Stub::new(
        &worker,
        json!([
            // The M2 sentence: the worker refuses the plan, so the loop goes on.
            {"step":{"tool":"plan_mounting_holes_per_edge","arguments":{"hole":"M2"},"finish":true}},
            {"step":{"tool":"reply","message":refusal}},
            // finish on a tool that produces no candidate is a malformed step.
            {"step":{"tool":"describe_selection","arguments":{},"finish":true}},
            {"step":{"tool":"reply","message":"The selection is an 87.41 ohm trace."}},
            // finish false on a plan that would stand alone.
            {"step":{"tool":"plan_impedance_target","arguments":impedance_arguments(),"finish":false}},
            {"step":{"tool":"reply","message":"Planned cand-1."}}]),
    );
    let mut service = Service::new(Some(worker.config()));
    let turn = |service: &mut Service, text: &str| {
        let id = accepted(submit(
            service,
            choice(Some(stub.found()), "http://127.0.0.1:9"),
            &ask(text),
        ));
        run(service, &id)
    };
    let job = turn(&mut service, "add M2 holes in the four corners");
    assert_eq!(job["state"], "completed", "{job}");
    assert_eq!(
        kinds(&job),
        ["user", "tool_call", "tool_result", "assistant"]
    );
    assert_eq!(job["transcript"][2]["outcome"], "invalid_arguments");
    assert_eq!(job["transcript"][2]["finish_requested"], true);
    assert_eq!(job["transcript"][2]["ended_turn"], false);
    assert_eq!(job["transcript"][3]["content"], refusal);
    assert_eq!(job["transcript"][3]["source"], "model");
    assert_eq!(job["transcript"][3]["model"], OPUS);
    assert_eq!(job["answer_source"], "model");
    assert_eq!(job["candidate_ids"], json!([]), "no candidate");
    assert_eq!(job["counts"]["model_calls"], 2);
    let second = stub.calls()[1]["stdin"].as_str().unwrap().to_owned();
    assert!(
        second.contains(
            r#"TOOL RESULT for plan_mounting_holes_per_edge (invalid_arguments):\nplan_mounting_holes_per_edge was not run: hole M2 is not offered"#
        ),
        "{second}"
    );
    // The model's own finish step is in the conversation it sees next.
    assert!(second.contains(r#"\"finish\":true"#), "{second}");

    let job = turn(&mut service, "what is selected?");
    assert_eq!(job["state"], "completed", "{job}");
    assert_eq!(kinds(&job), ["user", "tool_call_refused", "assistant"]);
    let reason = job["transcript"][1]["reason"].as_str().unwrap();
    assert!(
        reason.contains(
            "the describe_selection step has unknown field(s) finish; allowed: tool, arguments"
        ),
        "{reason}"
    );
    assert_eq!(job["transcript"][1]["executed"], false);
    let fourth = stub.calls()[3]["stdin"].as_str().unwrap().to_owned();
    // WEB-044 (N2): the refusal prefix names the board service host.
    assert!(
        fourth.contains("[Board service host] Your step was refused and not executed: the describe_selection step has unknown field(s) finish"),
        "{fourth}"
    );
    assert!(fourth.contains("Only a step for a tool whose step schema lists the optional"));

    let job = turn(&mut service, "50 ohm");
    assert_eq!(job["state"], "completed", "{job}");
    assert_eq!(
        kinds(&job),
        ["user", "tool_call", "tool_result", "assistant"]
    );
    assert_eq!(job["transcript"][1]["finish"], false);
    assert_eq!(job["transcript"][2]["ended_turn"], false);
    assert_eq!(job["answer_source"], "model");
    assert_eq!(job["candidate_ids"], json!(["cand-1"]));
    assert_eq!(stub.calls().len(), 6);
    // Only the refused holes plan and the impedance plan reached the worker.
    assert_eq!(worker.calls().len(), 2);
    assert!(stub.scratch_is_empty());
    assert!(service.close());
}

#[test]
fn board_assistant_claude_code_step_with_finish_round_trips_and_fits_the_command_line() {
    let _serial = serial();
    let worker = Worker::finishing();
    let stub = Stub::new(
        &worker,
        json!([{"step":{"tool":"plan_impedance_target","arguments":impedance_arguments(),"finish":true}}]),
    );
    // A two-branch step schema in the worker's finish-capable form.
    let step_text = format!(
        r#"{{"anyOf":[{{"type":"object","properties":{{"tool":{{"type":"string","enum":["plan_impedance_target"]}},"arguments":{},"finish":{{"type":"boolean","description":"true: end your turn with this tool's result summary as the answer when the plan succeeds"}}}},"required":["tool","arguments"],"additionalProperties":false}},{{"type":"object","properties":{{"tool":{{"type":"string","enum":["reply"]}},"message":{{"type":"string"}}}},"required":["tool","message"],"additionalProperties":false}}]}}"#,
        IMPEDANCE_SCHEMA
    );
    let dir = stub.program.scratch.join("manual").join("step-1");
    let args = claude_code::step_args(
        OPUS,
        &claude_code::wrapped_schema(&step_text),
        &dir.join("system.txt"),
    );
    let units = claude_code::command_line_units(
        stub.program.executable.as_os_str(),
        stub.program
            .leading_args
            .iter()
            .chain(&args)
            .map(String::as_str),
    );
    assert!(units < claude_code::MAX_COMMAND_LINE, "{units}");
    let exchange = claude_code::step(
        &stub.program,
        OPUS,
        "system",
        &step_text,
        &claude_code::prompt(&[json!({"role":"user","content":"50 ohm"})], true),
        &dir,
        &AtomicBool::new(false),
        30.,
    )
    .unwrap_or_else(|e| panic!("{}", e.message));
    assert_eq!(exchange.declined, None);
    // structured_output.step comes back as the step object, finish included.
    assert_eq!(
        serde_json::from_str::<Value>(&exchange.content).unwrap(),
        json!({"tool":"plan_impedance_target","arguments":impedance_arguments(),"finish":true})
    );
    let call = &stub.calls()[0];
    // The wrapped schema reached the program unchanged, apostrophe and all.
    assert_eq!(
        call["schema"],
        serde_json::from_str::<Value>(&claude_code::wrapped_schema(&step_text)).unwrap()
    );
    if cfg!(windows) {
        assert_eq!(
            call["command_line_units"].as_u64().unwrap() as usize + 1,
            units
        );
    }
    assert!(
        call["stdin"]
            .as_str()
            .unwrap()
            .ends_with(claude_code::CONVERSATION_TAIL_FINISH)
    );
    // Without finishable tools the closing instruction is the old one.
    let plain = claude_code::prompt(&[json!({"role":"user","content":"x"})], false);
    assert!(!plain.contains("finish"), "{plain}");
    assert!(!dir.exists());
    let _ = claude_code::remove_tree(&stub.program.scratch);
}

#[test]
fn board_assistant_claude_code_discovery_keeps_an_available_program_without_probing() {
    let _serial = serial();
    use std::cell::Cell;
    let cache = claude_code::DiscoveryCache::new();
    let program = |name: &str| Program {
        executable: PathBuf::from(name),
        leading_args: Vec::new(),
        scratch: PathBuf::new(),
    };
    let (probes, available) = (Cell::new(0u32), Cell::new(true));
    // Each probe numbers its result; `get` returns that number.
    let get = |fresh: Duration, available_for: Duration| {
        cache
            .get(
                || {
                    probes.set(probes.get() + 1);
                    ClaudeCode {
                        program: Some(program("claude")),
                        version: Some(format!("probe-{}", probes.get())),
                        signed_in: Some(true),
                        available: available.get(),
                        reason: String::new(),
                    }
                },
                fresh,
                available_for,
            )
            .version
            .unwrap()
    };
    let (none, short, long) = (
        Duration::ZERO,
        Duration::from_millis(250),
        Duration::from_secs(600),
    );
    // Nothing cached: probed. Fresh, or available within its time: not probed.
    assert_eq!(get(long, long), "probe-1");
    assert_eq!(get(long, none), "probe-1");
    assert_eq!(get(none, long), "probe-1");
    assert_eq!(probes.get(), 1);
    // Past both times it is probed before use.
    assert_eq!(get(none, none), "probe-2");
    // A step that returned a result restarts the available time, but only
    // for the program that ran it.
    thread::sleep(Duration::from_millis(400));
    cache.confirm(&program("other"));
    assert_eq!(get(none, short), "probe-3");
    thread::sleep(Duration::from_millis(400));
    cache.confirm(&program("claude"));
    assert_eq!(get(none, short), "probe-3");
    // A failed step of that program makes the next request probe again.
    cache.forget(&program("other"));
    assert_eq!(get(long, long), "probe-3");
    cache.forget(&program("claude"));
    assert_eq!(get(long, long), "probe-4");
    // An unavailable program is never kept past the cache time, and a step
    // cannot confirm it.
    available.set(false);
    assert_eq!(get(none, none), "probe-5");
    assert_eq!(get(long, long), "probe-5", "cached while fresh");
    cache.confirm(&program("claude"));
    assert_eq!(get(none, long), "probe-6");
    assert_eq!(probes.get(), 6);
}

#[test]
fn board_assistant_claude_code_reads_the_board_state_note_in_its_system_file() {
    let _serial = serial();
    // The user accepted candidate cand-1 as r0001 before this message.
    let worker = Worker::new();
    worker.revisions(
        json!({"head":"r0001","revisions":[
            {"id":"r0000","parent":null,"operation":"open","head":false},
            {"id":"r0001","parent":"r0000","operation":"impedance_target","head":true}]}),
        json!({"r0001":{"id":"r0001","parent":"r0000","candidate":"cand-1"}}),
    );
    let stub = Stub::new(
        &worker,
        json!([{"step":{"tool":"reply","message":"The 50 ohm edit is in the board as r0001."}}]),
    );
    let ollama = ModelStub::start(vec![say("Ollama must not answer.")]);
    let mut service = Service::new(Some(worker.config()));
    let id = accepted(submit(
        &mut service,
        choice(Some(stub.found()), &ollama.url),
        &ask("is the 50 ohm candidate still waiting?"),
    ));
    let job = run(&mut service, &id);
    assert_eq!(job["state"], "completed", "{job}");
    assert_eq!(job["model"]["provider"], "claude-code");
    assert_eq!(
        job["counts"]["model_calls"], 1,
        "the state read is no model step"
    );
    let note = job["board_state"]["note"].as_str().unwrap();
    assert!(
        note.contains("\n- r0001 (made from r0000), impedance_target: candidate cand-1 was ACCEPTED as r0001. It is the head."),
        "{note}"
    );
    let calls = stub.calls();
    assert_eq!(calls.len(), 1);
    assert_eq!(
        calls[0]["system"],
        format!("{SYSTEM_PROMPT}\n\n{REPLY_FORMAT_TEXT}\n\n{note}")
    );
    // The note is in the system file only: not in the argument vector or stdin.
    assert!(!calls[0]["argv"].to_string().contains("BOARD STATE NOW"));
    assert!(
        !calls[0]["stdin"]
            .as_str()
            .unwrap()
            .contains("BOARD STATE NOW")
    );
    assert_eq!(job["edits_accepted_by_assistant"], 0);
    assert_eq!(ollama.chat_count(), 0);
    assert!(service.close());
}
