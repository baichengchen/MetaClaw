//! Geometry service tests: a stub Python geometry worker that speaks the
//! board worker's JSON-lines framing and the `assistant-tools` /
//! `assistant-call` shapes, and the board tests' scripted model server. No
//! geometry kernel, solver or real model runs.
use super::*;
use crate::board_service::assistant::tests::{
    ModelStub, Scripted, Worker as BoardWorker, saved, say, serial, step,
};
use crate::board_service::assistant::{ModelChoice, tests::BOARD};
use crate::filter_designer_service::{Reply, tests::test_python};
use serde_json::{Value, json};
use std::{
    fs,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
    thread,
    time::{Duration, Instant},
};

const MODEL_ID: &str = "0123456789abcdef";
const ORIGIN: &str = "http://127.0.0.1:1";
const LIST_SCHEMA: &str = r#"{"type":"object","properties":{"category":{"type":"string","enum":["dielectric","conductor"]}},"additionalProperties":false}"#;
const BOX_SCHEMA: &str = r#"{"type":"object","properties":{"name":{"type":"string"},"material":{"type":"string","enum":["ro4350","copper","pec"]},"size_mm":{"type":"array"}},"required":["name","material","size_mm"],"additionalProperties":false}"#;

const STUB: &str = r##"import base64,json,os,sys
from pathlib import Path
root=Path(sys.argv[sys.argv.index('--root')+1])
root.mkdir(parents=True,exist_ok=True)
SCHEMAS=[('list_materials','List catalogue materials.',r'''@LIST@'''),('add_box','Add a box part.',r'''@BOX@'''),('lower_to_harp_scene','Prepare a scene.',r'''{"type":"object","additionalProperties":false}''')]
def step_text():
 b=['{"type":"object","properties":{"tool":{"type":"string","enum":['+json.dumps(n)+']},"arguments":'+t+'},"required":["tool","arguments"],"additionalProperties":false}' for n,d,t in SCHEMAS]
 b.append('{"type":"object","properties":{"tool":{"type":"string","enum":["reply"]},"message":{"type":"string","maxLength":2000}},"required":["tool","message"],"additionalProperties":false}')
 return '{"anyOf":['+','.join(b)+']}'
def log(name,req):
 with (root/name).open('a') as f: f.write(json.dumps(req)+'\n')
print(json.dumps({'schema':'metaclaw.geometry-worker/1','ready':True,'pid':os.getpid()}),flush=True)
for line in sys.stdin:
 r=json.loads(line); path=r['path']; parts=path.split('/'); tail=parts[-1]; status=200
 raw=base64.b64decode(r.get('body_b64') or '')
 req=json.loads(raw) if raw else {}
 log('requests.jsonl',{'method':r['method'],'path':path,'owner':r['owner']})
 if path=='/api/geometry/capabilities':
  body={'schema':'metaclaw.geometry-worker/1','ready':True,'assistant':{'features':[]},'kernel':{'available':False,'reason':'stub'},
   'limits':{'maximum_request_bytes':8<<20,'maximum_response_bytes':64<<20,'request_timeout_seconds':120},'host_limits_seen':req.get('host_limits')}
 elif path=='/api/geometry/models' and r['method']=='POST':
  body={'ok':True,'id':'@MODEL@','model':{'id':'@MODEL@','name':req.get('name'),'parts':0,'revision':1}}
 elif path=='/api/geometry/models':
  body=[{'id':'@MODEL@','name':'draft','parts':0,'revision':1}]
 elif tail=='lower-to-harp-scene' and r['method']=='POST':
  log('lower.jsonl',dict(req,path=path))
  if parts[-2]!='@MODEL@': status=404; body={'error':'Model not found','kind':'KeyError'}
  elif not isinstance(req.get('cell_mm'),(int,float)) or req['cell_mm']<=0: status=400; body={'error':'lower-to-harp-scene was not run: cell_mm must be positive','kind':'ValueError'}
  elif req.get('positive_part')==req.get('negative_part'): status=400; body={'error':'lower-to-harp-scene was not run: positive_part and negative_part must be two different conductor parts','kind':'ValueError'}
  elif req.get('positive_part')=='slab': status=400; body={'error':'the draft cannot be lowered: slab is a dielectric part','kind':'LoweringError'}
  else: body={'ok':True,'schema':'metaclaw.geometry-scene-lowering/1','status':'prepared_not_started','physical_qualified':False,
   'model':'@MODEL@','revision':4,'request':{'scene':{'id':'@MODEL@-r4','materials':[{'id':'fr4_epoxy'}]}},
   'material_table':{'schema':'metaclaw.scene-material-table/1','parts':[],'pec_approximated_parts':[]}}
 elif tail=='assistant-tools':
  log('tools.jsonl',req)
  if parts[-2]!='@MODEL@': status=404; body={'error':'Model not found','kind':'KeyError'}
  else:
   tools=[{'name':n,'description':d,'parameters':json.loads(t),'parameters_text':t} for n,d,t in SCHEMAS]
   st=step_text()
   body={'ok':True,'schema':'metaclaw.geometry-assistant-tools/1','tools':tools,'step_schema':json.loads(st),'step_schema_text':st,
    'guidance_text':'GEOMETRY-GUIDANCE','catalog_text':'GEOMETRY-CATALOG','context':{'text':'Draft with 0 parts.','selection':req.get('selection')},
    'summary_limit':1200,'accepts_edits':False}
 elif tail=='assistant-call':
  log('calls.jsonl',dict(req,path=path))
  tool=req.get('tool'); base={'ok':True,'schema':'metaclaw.geometry-assistant-result/1','tool':tool,'candidate':None}
  if tool=='list_materials': body=dict(base,status='ok',summary='ro4350 (Rogers RO4350 (tm), dielectric): eps_r 3.66, loss tangent 0.004; copper: conductivity 5.8e+07 S/m',result={'ids':['ro4350','copper']})
  elif tool=='add_box': body=dict(base,status='ok',summary='Added box '+req['arguments']['name']+' of copper; the draft has 1 part (revision 2).',result={'revision':2})
  elif tool=='lower_to_harp_scene': body=dict(base,status='invalid_arguments',summary='negative_part substrate is a dielectric part',result={})
  else: body=dict(base,status='unknown_tool',summary='There is no tool.',result={})
 else:
  status=404; body={'error':'Unknown geometry service route','kind':'RequestError'}
 print(json.dumps({'id':r['id'],'status':status,'content_type':'application/json','headers':{},
  'body_b64':base64.b64encode(json.dumps(body).encode()).decode()}),flush=True)
"##;

static NEXT: AtomicU64 = AtomicU64::new(0);
fn parent() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tmp/geometry-assistant-tests")
}

/// A stub geometry worker package in its own tree, removed on success.
struct Worker {
    root: PathBuf,
}
impl Worker {
    fn new() -> Self {
        fs::create_dir_all(parent()).unwrap();
        let name = format!(
            "{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        );
        let root = parent().join(name);
        let package = root.join("package/metaclaw_core/geometry");
        fs::create_dir_all(&package).unwrap();
        fs::write(root.join("package/metaclaw_core/__init__.py"), b"").unwrap();
        fs::write(package.join("__init__.py"), b"").unwrap();
        let stub = STUB
            .replace("@LIST@", LIST_SCHEMA)
            .replace("@BOX@", BOX_SCHEMA)
            .replace("@MODEL@", MODEL_ID);
        fs::write(package.join("assistant_worker.py"), stub).unwrap();
        Self {
            root: root.canonicalize().unwrap(),
        }
    }
    fn config(&self) -> Config {
        Config {
            root: self.root.join("data"),
            python_package_root: self.root.join("package"),
            python: Some(test_python().expect("Geometry service tests require Python 3")),
        }
    }
    fn log(&self, name: &str) -> Vec<Value> {
        fs::read_to_string(self.root.join("data").join(name))
            .unwrap_or_default()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect()
    }
}
impl Drop for Worker {
    fn drop(&mut self) {
        if !thread::panicking() {
            let parent = parent().canonicalize().unwrap();
            assert_eq!(self.root.parent(), Some(parent.as_path()));
            fs::remove_dir_all(&self.root).unwrap();
        }
    }
}

fn service(worker: &Worker) -> Service {
    new(Some(worker.config()))
}
fn value(reply: &Reply) -> Value {
    serde_json::from_slice(&reply.body).unwrap()
}
fn none() -> ModelChoice {
    ModelChoice::saved(Ok(None))
}
fn assistant(
    service: &mut Service,
    method: &str,
    url: &str,
    body: &[u8],
    choice: ModelChoice,
) -> Reply {
    let content_type = if body.is_empty() {
        ""
    } else {
        "application/json"
    };
    service.assistant_request(method, url, content_type, body, choice, false, ORIGIN)
}
fn submit(service: &mut Service, url: &str, text: &str) -> String {
    submit_messages(service, url, json!([{"role":"user","content":text}]))
}
fn submit_messages(service: &mut Service, url: &str, messages: Value) -> String {
    let body = json!({"messages":messages});
    let reply = assistant(
        service,
        "POST",
        &format!("/api/geometry/models/{MODEL_ID}/assistant"),
        &serde_json::to_vec(&body).unwrap(),
        saved(url),
    );
    assert_eq!(
        reply.status,
        202,
        "{}",
        String::from_utf8_lossy(&reply.body)
    );
    value(&reply)["id"].as_str().unwrap().to_owned()
}
fn status(service: &mut Service, id: &str) -> Value {
    let reply = assistant(
        service,
        "GET",
        &format!("/api/geometry/models/{MODEL_ID}/assistant/jobs/{id}"),
        b"",
        none(),
    );
    assert_eq!(
        reply.status,
        200,
        "{}",
        String::from_utf8_lossy(&reply.body)
    );
    value(&reply)
}
fn terminal(job: &Value) -> bool {
    ["completed", "failed", "cancelled"].contains(&job["state"].as_str().unwrap())
}
fn run(service: &mut Service, id: &str) -> Value {
    let start = Instant::now();
    loop {
        service.poll_assistant();
        let job = status(service, id);
        if terminal(&job) {
            return job;
        }
        assert!(
            start.elapsed() < Duration::from_secs(60),
            "job did not finish: {job}"
        );
        thread::sleep(Duration::from_millis(2));
    }
}
fn kinds(job: &Value) -> Vec<&str> {
    job["transcript"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["kind"].as_str().unwrap())
        .collect()
}

#[test]
fn geometry_worker_routes_pass_through_with_the_host_limits() {
    let _serial = serial();
    let worker = Worker::new();
    let mut service = service(&worker);
    let reply = service.request("GET", "/api/geometry/capabilities", "", b"");
    assert_eq!(
        reply.status,
        200,
        "{}",
        String::from_utf8_lossy(&reply.body)
    );
    let caps = value(&reply);
    assert_eq!(caps["schema"], SCHEMA);
    assert_eq!(caps["limits"]["maximum_request_bytes"], 8 << 20);
    assert_eq!(caps["host_limits_seen"]["maximum_request_bytes"], 32 << 20);
    let created = service.request(
        "POST",
        "/api/geometry/models",
        "application/json",
        br#"{"name":"patch"}"#,
    );
    assert_eq!(created.status, 200);
    let created = value(&created);
    assert_eq!(created["id"], MODEL_ID);
    assert_eq!(created["model"]["name"], "patch");
    let listed = value(&service.request("GET", "/api/geometry/models", "", b""));
    assert_eq!(listed[0]["id"], MODEL_ID);
    assert_eq!(
        service
            .request("GET", "/api/board/capabilities", "", b"")
            .status,
        404
    );
    let requests = worker.log("requests.jsonl");
    assert!(
        requests.iter().all(|r| r["owner"] == "desktop:geometry"),
        "{requests:?}"
    );
    assert!(service.close());
}

#[test]
fn geometry_assistant_calls_worker_tools_then_replies() {
    let _serial = serial();
    let worker = Worker::new();
    let model = ModelStub::start(vec![
        step("list_materials", json!({"category":"conductor"})),
        step(
            "add_box",
            json!({"name":"b1","material":"copper","size_mm":[10,10,0.035]}),
        ),
        say("Added a 10 mm by 10 mm copper box, b1."),
    ]);
    let mut service = service(&worker);
    let caps = value(&assistant(
        &mut service,
        "GET",
        "/api/geometry/assistant/capabilities",
        b"",
        saved(&model.url),
    ));
    assert_eq!(caps["schema"], "metaclaw.geometry-assistant/1");
    assert_eq!(caps["available"], true, "{caps}");
    assert_eq!(
        caps["routes"]["submit"],
        "POST /api/geometry/models/{model}/assistant"
    );
    assert!(caps["model_protocol"].get("board_state").is_none());
    let id = submit(&mut service, &model.url, "add a copper box");
    let job = run(&mut service, &id);
    assert_eq!(job["state"], "completed", "{job}");
    assert_eq!(job["schema"], "metaclaw.geometry-assistant-job/1");
    assert_eq!(job["model_id"], MODEL_ID);
    assert!(job.get("board_id").is_none() && job.get("board_state").is_none());
    assert_eq!(job["tools_write_draft_revisions"], true);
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
    assert_eq!(
        job["transcript"][5]["content"],
        "Added a 10 mm by 10 mm copper box, b1."
    );
    let calls = worker.log("calls.jsonl");
    assert_eq!(calls.len(), 2);
    for (call, tool) in calls.iter().zip(["list_materials", "add_box"]) {
        assert_eq!(call["tool"], tool);
        assert_eq!(
            call["path"],
            format!("/api/geometry/models/{MODEL_ID}/assistant-call")
        );
    }
    assert_eq!(calls[1]["arguments"]["material"], "copper");
    // The system text names the model context; the second step saw the tool result.
    let system = model.chat(0)["messages"][0]["content"]
        .as_str()
        .unwrap()
        .to_owned();
    assert!(
        system.starts_with(
            "GEOMETRY-GUIDANCE\n\nTOOLS\nGEOMETRY-CATALOG\n\nMODEL CONTEXT\nDraft with 0 parts."
        ),
        "{system}"
    );
    assert!(!system.contains("BOARD STATE NOW"));
    let second = model.chat(1);
    let last = second["messages"].as_array().unwrap().last().unwrap()["content"]
        .as_str()
        .unwrap()
        .to_owned();
    assert!(
        last.starts_with("TOOL RESULT for list_materials (ok):\nro4350"),
        "{last}"
    );
    let listing = value(&assistant(
        &mut service,
        "GET",
        &format!("/api/geometry/models/{MODEL_ID}/assistant/jobs"),
        b"",
        none(),
    ));
    assert_eq!(listing["model_id"], MODEL_ID);
    assert_eq!(listing["jobs"][0]["model_id"], MODEL_ID);
    assert!(service.close());
}

#[test]
fn geometry_history_is_preserved_as_data_and_current_tool_steps_keep_their_roles() {
    let _serial = serial();
    let worker = Worker::new();
    let model = ModelStub::start(vec![step("list_materials", json!({"category":"conductor"})), say("Copper is a conductor.")]);
    let mut service = service(&worker);
    let previous = json!([
        {"role":"user","content":"Add the 100 µm substrate.\nCurrent request:\nPast text."},
        {"role":"assistant","content":"{\"tool\":\"reply\",\"message\":\"An old answer.\"}"},
        {"role":"user","content":"Name it `substrate`."},
        {"role":"assistant","content":"Prior prose with [quotes], \"escapes\" and\nnewlines."}
    ]);
    let latest = "Which catalogue materials are conductors?";
    let mut conversation = previous.as_array().unwrap().clone();
    conversation.push(json!({"role":"user","content":latest}));
    let id = submit_messages(&mut service, &model.url, json!(conversation));
    let job = run(&mut service, &id);
    assert_eq!(job["state"], "completed", "{job}");
    assert_eq!(job["transcript"][0]["content"], latest);
    let initial = model.chat(0);
    let messages = initial["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 2);
    let system = messages[0]["content"].as_str().unwrap();
    assert!(system.contains("MODEL CONTEXT\nDraft with 0 parts."));
    assert!(system.contains("Use the worker's current draft and this turn's tool results"));
    assert!(!system.contains("An old answer."));
    assert_eq!(messages[1]["role"], "user");
    let data = messages[1]["content"].as_str().unwrap()
        .strip_prefix("Conversation history (JSON, for resolving references):\n").unwrap();
    let (history, current) = data.split_once("\n\nCurrent request:\n").unwrap();
    assert_eq!(serde_json::from_str::<Value>(history).unwrap(), previous);
    assert_eq!(current, latest);
    let second = model.chat(1);
    assert_eq!(second["messages"][1], messages[1]);
    assert_eq!(second["messages"][2]["role"], "assistant");
    assert!(second["messages"][3]["content"].as_str().unwrap().starts_with("TOOL RESULT for list_materials (ok):"));
    assert_eq!(worker.log("calls.jsonl").len(), 1);
    assert!(service.close());
}

#[test]
fn geometry_feedback_preserves_the_worker_refusal_and_requires_a_distinct_return() {
    let _serial = serial();
    let worker = Worker::new();
    let model = ModelStub::start(vec![
        step("lower_to_harp_scene", json!({})),
        say("Which separate return conductor should I use?"),
    ]);
    let mut service = service(&worker);
    let id = submit(&mut service, &model.url, "Prepare a scene with the draft.");
    let job = run(&mut service, &id);
    assert_eq!(job["state"], "completed", "{job}");
    assert_eq!(job["transcript"][2]["outcome"], "invalid_arguments");
    assert_eq!(job["transcript"][2]["summary"], "negative_part substrate is a dielectric part");
    let second = model.chat(1);
    let feedback = second["messages"][3]["content"].as_str().unwrap();
    assert!(feedback.starts_with("TOOL RESULT for lower_to_harp_scene (invalid_arguments):\nnegative_part substrate is a dielectric part"));
    assert!(feedback.contains("A HARP port needs two distinct conductor parts"));
    assert!(feedback.contains("This refusal did not prepare a scene"));
    assert_eq!(worker.log("calls.jsonl").len(), 1);
    assert!(service.close());
}

#[test]
fn geometry_assistant_refuses_an_unknown_tool_step_with_the_refusal_text() {
    let _serial = serial();
    let worker = Worker::new();
    let model = ModelStub::start(vec![
        step("delete_everything", json!({})),
        say("I can only list materials and add boxes."),
    ]);
    let mut service = service(&worker);
    let id = submit(&mut service, &model.url, "delete everything");
    let job = run(&mut service, &id);
    assert_eq!(job["state"], "completed", "{job}");
    assert_eq!(kinds(&job), ["user", "tool_call_refused", "assistant"]);
    assert_eq!(job["transcript"][1]["executed"], false);
    let second = model.chat(1);
    let feedback = second["messages"].as_array().unwrap().last().unwrap()["content"]
        .as_str()
        .unwrap()
        .to_owned();
    assert!(
        feedback.starts_with("[Geometry service host] Your step was refused and not executed: "),
        "{feedback}"
    );
    assert!(worker.log("calls.jsonl").is_empty());
    assert!(service.close());
}

#[test]
fn geometry_assistant_job_is_cancelled() {
    let _serial = serial();
    let worker = Worker::new();
    let model = ModelStub::start(vec![Scripted::Hold]);
    let mut service = service(&worker);
    let id = submit(&mut service, &model.url, "make a patch");
    let start = Instant::now();
    while status(&mut service, &id)["state"] != "running" {
        service.poll_assistant();
        assert!(start.elapsed() < Duration::from_secs(30));
        thread::sleep(Duration::from_millis(2));
    }
    let cancel = assistant(
        &mut service,
        "POST",
        &format!("/api/geometry/models/{MODEL_ID}/assistant/jobs/{id}/cancel"),
        b"{}",
        none(),
    );
    assert_eq!(
        cancel.status,
        200,
        "{}",
        String::from_utf8_lossy(&cancel.body)
    );
    let job = run(&mut service, &id);
    assert_eq!(job["state"], "cancelled", "{job}");
    assert!(worker.log("calls.jsonl").is_empty());
    let unknown = assistant(
        &mut service,
        "GET",
        &format!(
            "/api/geometry/models/{MODEL_ID}/assistant/jobs/{}",
            "0".repeat(32)
        ),
        b"",
        none(),
    );
    assert_eq!(unknown.status, 404);
    assert_eq!(
        value(&unknown)["error"],
        "Assistant job is unknown for this model and browser owner"
    );
    assert_eq!(value(&unknown)["kind"], "GeometryAssistantError");
    assert!(service.close());
}

/// One assistant job runs at a time across the board and geometry owners:
/// the geometry job stays queued while the board job runs, then runs.
#[test]
fn board_and_geometry_jobs_do_not_run_at_once() {
    let _serial = serial();
    let board_worker = BoardWorker::new();
    let geometry_worker = Worker::new();
    let board_model = ModelStub::start(vec![Scripted::Hold]);
    let geometry_model = ModelStub::start(vec![say("The draft is empty.")]);
    let mut board = crate::board_service::Service::new(Some(board_worker.config()));
    let mut geometry = service(&geometry_worker);
    let body = json!({"messages":[{"role":"user","content":"what is this?"}]});
    let reply = board.assistant_request(
        "POST",
        &format!("/api/board/boards/{BOARD}/assistant"),
        "application/json",
        &serde_json::to_vec(&body).unwrap(),
        saved(&board_model.url),
        false,
        ORIGIN,
    );
    assert_eq!(
        reply.status,
        202,
        "{}",
        String::from_utf8_lossy(&reply.body)
    );
    let board_job = value(&reply)["id"].as_str().unwrap().to_owned();
    let geometry_job = submit(&mut geometry, &geometry_model.url, "what is in the draft?");
    let start = Instant::now();
    while !board.assistant_running() {
        board.poll_assistant_beside(geometry.assistant_running());
        assert!(start.elapsed() < Duration::from_secs(30));
    }
    for _ in 0..50 {
        board.poll_assistant_beside(geometry.assistant_running());
        geometry.poll_assistant_beside(board.assistant_running());
        thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(status(&mut geometry, &geometry_job)["state"], "queued");
    assert!(!geometry.assistant_running());
    let cancel = board.assistant_request(
        "POST",
        &format!("/api/board/boards/{BOARD}/assistant/jobs/{board_job}/cancel"),
        "application/json",
        b"{}",
        none(),
        false,
        ORIGIN,
    );
    assert_eq!(cancel.status, 200);
    let start = Instant::now();
    let job = loop {
        board.poll_assistant_beside(geometry.assistant_running());
        geometry.poll_assistant_beside(board.assistant_running());
        let job = status(&mut geometry, &geometry_job);
        if terminal(&job) {
            break job;
        }
        assert!(start.elapsed() < Duration::from_secs(60), "{job}");
        thread::sleep(Duration::from_millis(2));
    };
    assert_eq!(job["state"], "completed", "{job}");
    assert_eq!(geometry_model.chat_count(), 1);
    assert!(board.close() && geometry.close());
}

#[test]
fn absent_geometry_worker_answers_plain_unavailable() {
    let mut service = new(None);
    let reply = service.request("GET", "/api/geometry/capabilities", "", b"");
    assert_eq!(reply.status, 503);
    let body = value(&reply);
    assert_eq!(body["error"], "Geometry service worker unavailable");
    assert_eq!(body["reason"], NO_BINDING_REASON);
    assert_eq!(body["kind"], "WorkerError");
    let caps = value(&assistant(
        &mut service,
        "GET",
        "/api/geometry/assistant/capabilities",
        b"",
        none(),
    ));
    assert_eq!(caps["available"], false);
    assert_eq!(caps["reason"], "Geometry service worker unavailable");
    assert_eq!(
        service
            .request("GET", "/api/board/capabilities", "", b"")
            .status,
        404
    );
    assert!(owns_assistant(
        "/api/geometry/models/0123456789abcdef/assistant"
    ));
    assert!(owns_assistant("/api/geometry/assistant/capabilities"));
    assert!(!owns_assistant(
        "/api/geometry/models/0123456789abcdef/assistant-call"
    ));
    assert!(!owns_assistant(
        "/api/board/boards/0123456789abcdef/assistant"
    ));
    assert!(assistant_uses_models(
        "POST",
        "/api/geometry/models/0123456789abcdef/assistant"
    ));
    assert!(!assistant_uses_models(
        "GET",
        "/api/geometry/models/0123456789abcdef/assistant/jobs"
    ));
    assert!(service.close());
}

/// SOL-004: `POST models/{id}/lower-to-harp-scene` is a worker route. The host
/// forwards the tool-shaped body unchanged, never claims the route as its own,
/// returns the worker's `prepared_not_started` reply as it is, and passes the
/// worker's fail-closed refusals (bad cell, same-part port, dielectric port,
/// unknown model) through with their status.
#[test]
fn geometry_lower_to_harp_scene_passes_through_prepared_not_started_and_refusals() {
    let _serial = serial();
    let worker = Worker::new();
    let mut service = service(&worker);
    let route = format!("/api/geometry/models/{MODEL_ID}/lower-to-harp-scene");
    assert!(!owns_assistant(&route));
    assert!(!assistant_uses_models("POST", &route));
    let args = json!({"positive_part":"patch","negative_part":"ground","start_mm":[1.0,1.0,0.5],
        "end_mm":[1.0,1.0,0.0],"cell_mm":0.1,"frequencies_ghz":[1.0,2.0]});
    let post = |service: &mut Service, url: &str, body: &Value| {
        service.request(
            "POST",
            url,
            "application/json",
            &serde_json::to_vec(body).unwrap(),
        )
    };

    let reply = post(&mut service, &route, &args);
    assert_eq!(
        reply.status,
        200,
        "{}",
        String::from_utf8_lossy(&reply.body)
    );
    let lowered = value(&reply);
    assert_eq!(lowered["status"], "prepared_not_started");
    assert_eq!(lowered["physical_qualified"], false);
    assert_eq!(lowered["schema"], "metaclaw.geometry-scene-lowering/1");
    assert_eq!(
        lowered["request"]["scene"]["id"],
        format!("{MODEL_ID}-r4")
    );
    assert_eq!(
        lowered["material_table"]["schema"],
        "metaclaw.scene-material-table/1"
    );

    let refusals = [
        (json!({"cell_mm":0.0}), "cell_mm must be positive"),
        (json!({"cell_mm":"fine"}), "cell_mm must be positive"),
        (json!({"negative_part":"patch"}), "two different conductor parts"),
        (json!({"positive_part":"slab"}), "cannot be lowered"),
    ];
    for (change, text) in &refusals {
        let mut body = args.clone();
        for (key, item) in change.as_object().unwrap() {
            body[key] = item.clone();
        }
        let reply = post(&mut service, &route, &body);
        assert_eq!(reply.status, 400, "{change}");
        let error = value(&reply)["error"].as_str().unwrap().to_owned();
        assert!(error.contains(text), "{change}: {error}");
    }
    let unknown = post(
        &mut service,
        "/api/geometry/models/fedcba9876543210/lower-to-harp-scene",
        &args,
    );
    assert_eq!(unknown.status, 404);

    let calls = worker.log("lower.jsonl");
    assert_eq!(calls.len(), 2 + refusals.len());
    assert_eq!(calls[0]["path"], route);
    for key in ["positive_part", "negative_part", "start_mm", "end_mm", "cell_mm", "frequencies_ghz"] {
        assert_eq!(calls[0][key], args[key], "{key} reached the worker changed");
    }
    assert!(
        worker
            .log("requests.jsonl")
            .iter()
            .all(|r| r["owner"] == "desktop:geometry")
    );
    assert!(service.close());
}
