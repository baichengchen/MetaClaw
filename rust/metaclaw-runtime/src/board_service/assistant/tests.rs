//! Assistant loop tests: a stub model server on a loopback port and a stub
//! Python board worker that speaks the real `assistant-tools` and
//! `assistant-call` shapes of `python/metaclaw_board/assistant_tools.py`.
//! Neither stub does geometry, solver or model work.
use super::*;
use crate::board_service::{Config as BoardConfig, Service};
use crate::filter_designer_service::tests::test_python;
use std::{
    fs,
    io::{Read, Write},
    net::{TcpListener, TcpStream},
    path::PathBuf,
    sync::{Mutex, atomic::AtomicU64},
    time::Duration,
};

pub(crate) const BOARD: &str = "0123456789abcdef01234567";
pub(crate) const MODEL: &str = "stub-tools:1b";
/// A scripted reply naming this model answers as whichever model was requested.
pub(crate) const ECHO: &str = "@request";
pub(crate) const ORIGIN: &str = "http://127.0.0.1:1";
/// Deliberately not in sorted key order: a key-sorting serializer would move
/// "additionalProperties" first and "net" before "target_ohm".
pub(crate) const IMPEDANCE_SCHEMA: &str = r#"{"type":"object","properties":{"target_ohm":{"type":"number","description":"Target Z0 in ohm"},"net":{"type":"string"},"layer":{"type":"string","enum":["F.Cu","B.Cu"]}},"required":["net","layer","target_ohm"],"additionalProperties":false}"#;
const SELECTION_SCHEMA: &str = r#"{"type":"object","properties":{},"additionalProperties":false}"#;
/// Only the finish-capable stub worker (mode `finish`) lists this tool. The
/// hole size is free text: the worker, not the host, refuses M2.
pub(crate) const HOLES_SCHEMA: &str = r#"{"type":"object","properties":{"hole":{"type":"string"}},"required":["hole"],"additionalProperties":false}"#;
const CHECK_SCHEMA: &str =
    r#"{"type":"object","properties":{"candidate":{"type":"string"}},"required":["candidate"]}"#;
pub(crate) const SYSTEM_PROMPT: &str = "GUIDANCE-STUB\n\nTOOLS\nCATALOG-STUB\n\nBOARD CONTEXT\nBoard stub. Selected in the page: net NetJ2_9.";
/// The host's reply-format section, written out here and not derived from
/// the source constant: the text the model reads is pinned by the tests.
pub(crate) const REPLY_FORMAT_TEXT: &str = "REPLY FORMAT\nWrite the message of a reply step as a few short plain sentences. A simple list (lines that start with \"- \") and **bold** for a value or a name are the only markup the page shows; use them sparingly. Do not use headings, tables, code fences, backticks, links or nested lists.";
/// The board state note when the stub worker has no `revisions` route (no
/// `revisions.json` beside its data root: it answers 404, as an older worker would).
pub(crate) const STATE_UNREAD_TEXT: &str = "BOARD STATE NOW\nThe board service's revision state could not be read for this message (its revisions route answered HTTP 404). Do not state whether an earlier candidate was accepted or is still waiting; say that you cannot see it. A new plan starts from the head revision. You never accept an edit: only the user's Accept button in the page does.";
/// The whole system text of a job on the default stub worker.
pub(crate) fn system_prompt() -> String {
    format!("{SYSTEM_PROMPT}\n\n{REPLY_FORMAT_TEXT}\n\n{STATE_UNREAD_TEXT}")
}

const STUB: &str = r##"import base64,json,os,subprocess,sys,time
from pathlib import Path
root=Path(sys.argv[sys.argv.index('--root')+1])
root.mkdir(parents=True,exist_ok=True)
mode=set(((root.parent/'mode').read_text() if (root.parent/'mode').exists() else '').split(','))
FIN='finish' in mode
SCHEMAS=[('describe_selection','Describe the page selection.',r'''@SELECTION@'''),
 ('plan_impedance_target','Plan a track width change toward a target Z0.',r'''@IMPEDANCE@'''),
 ('check_candidate','Run KiCad DRC on a candidate.',r'''@CHECK@''')]
if FIN: SCHEMAS.append(('plan_mounting_holes_per_edge','Plan one mounting hole per board edge.',r'''@HOLES@'''))
FINISH=',"finish":{"type":"boolean","description":"true: end your turn with the result summary of this tool as the answer when the plan succeeds"}'
TIMING={'schema':'metaclaw.board-timing/1','total_seconds':0.02,'phases':[{'phase':'prepare','seconds':0.01},{'phase':'kicad','seconds':0.01}],
 'kicad':[{'purpose':'refill_save_drc','seconds':0.01}],
 'baseline_drc':{'revision':'r0000','source':'prewarmed','seconds':0.01,'waited_seconds':0.0},'caches':{'board':'ready'}}
DRC={'run':True,'passed':True,'base_count':1004,'candidate_count':1004,'new_count':0,'new':[]}
# Fixed width, written in place and never truncated: a kill cannot leave the file empty.
BEAT='import os,sys,time\nfor i in range(600):\n f=os.open(sys.argv[1],os.O_WRONLY|os.O_CREAT);os.write(f,b"%09d"%(i+1));os.close(f);time.sleep(0.05)\n'
def step_text(fin):
 b=[]
 for n,d,t in SCHEMAS:
  f=FINISH if fin and n.startswith('plan_') and 'finish_disagree' not in mode else ''
  b.append('{"type":"object","properties":{"tool":{"type":"string","enum":['+json.dumps(n)+']},"arguments":'+t+f+'},"required":["tool","arguments"],"additionalProperties":false}')
 b.append('{"type":"object","properties":{"tool":{"type":"string","enum":["reply"]},"message":{"type":"string","maxLength":2000}},"required":["tool","message"],"additionalProperties":false}')
 return '{"anyOf":['+','.join(b)+']}'
def sel_text(s):
 if not s: return 'Nothing is selected in the page.'
 return 'Selected in the page: '+str(s.get('kind'))+' '+str(s.get('id'))+'.'
def log(name,req):
 with (root/name).open('a') as f: f.write(json.dumps(req)+'\n')
def plan(base,cid,operation,summary):
 return dict(base,status='ok',summary=summary,
  result={'candidate':{'id':cid,'admissible':True,'results':{'segments':[]},'kicad_drc':DRC},'kicad_drc':DRC},
  candidate={'id':cid,'operation':operation,'admissible':True,'summary':'stub','base':'r0000','kicad_drc_passed':True},
  summary_stands_alone=True,timing=TIMING)
print(json.dumps({'schema':'metaclaw.board-worker/1','ready':True,'pid':os.getpid()}),flush=True)
for line in sys.stdin:
 r=json.loads(line); parts=r['path'].split('/'); tail=parts[-1]; status=200
 raw=base64.b64decode(r.get('body_b64') or '')
 req=json.loads(raw) if raw else {}
 if tail=='capabilities':
  body={'schema':'metaclaw.board-worker/1','ready':True,'dependencies':{'numpy':True,'shapely':True},
   'limits':{'maximum_request_bytes':8<<20,'maximum_response_bytes':64<<20,'request_timeout_seconds':120}}
  if FIN: body['assistant']={'features':['finish'],'plan_summary_limit':2400}
  if 'grandchild' in mode:
   # A background child like the worker's kicad-cli runs, with no pipe to this process.
   subprocess.Popen([sys.executable,'-c',BEAT,str(root.parent/'worker-grandchild-beat')],
    stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
 elif tail=='assistant-tools':
  log('tools.jsonl',req)
  allowed={'selection','features'} if FIN else {'selection'}
  if parts[-2]!='@BOARD@': status=404; body={'error':'Board not found','kind':'KeyError'}
  elif set(req)-allowed: status=400; body={'error':'Unknown assistant-tools fields; allowed: selection','kind':'ToolError'}
  else:
   fin=FIN and 'finish' in (req.get('features') or [])
   tools=[{'name':n,'description':d,'parameters':json.loads(t),'parameters_text':t,'produces_candidate':n.startswith('plan_')} for n,d,t in SCHEMAS]
   if fin:
    for t in tools: t['finish']=t['produces_candidate']
   st=step_text(fin)
   body={'ok':True,'schema':'metaclaw.board-assistant-tools/1','tools':tools,'step_schema':json.loads(st),'step_schema_text':st,
    'guidance_text':'GUIDANCE-STUB','catalog_text':'CATALOG-STUB',
    'context':{'text':'Board stub. '+sel_text(req.get('selection')),'selection':req.get('selection'),'revision':'r0000'},
    'summary_limit':1200,'accepts_edits':False}
   if FIN: body['features']=['finish'] if fin else []
   if 'no_text' in mode:
    for t in tools: del t['parameters_text']
   if 'no_step' in mode: del body['step_schema_text']
   if 'accepts' in mode: body['accepts_edits']=True
 elif tail=='assistant-call':
  log('calls.jsonl',req)
  tool=req.get('tool'); args=req.get('arguments') or {}
  base={'ok':True,'schema':'metaclaw.board-assistant-result/1','tool':tool,'arguments':req.get('arguments'),
   'candidate':None,'selection':req.get('selection'),'revision':'r0000'}
  unknown=set(req)-{'tool','arguments','selection'}
  if unknown:
   body=dict(base,status='invalid_request',summary='The host sent unknown assistant-call fields: '+', '.join(sorted(unknown)),result={'errors':sorted(unknown)})
  elif tool=='describe_selection':
   body=dict(base,status='ok',summary='Selection NetJ2_9 on B.Cu: 8 segments 0.381 mm wide, Z0 87.41 ohm (analytical).',
    result={'net':'NetJ2_9','layer':'B.Cu','z0_ohm':87.409})
  elif tool=='plan_impedance_target' and not FIN:
   body=dict(base,status='ok',summary='Candidate cand-1: 5 of 8 segments reach 49.99 ohm; 3 limited by via clearance.',
    result={'candidate':{'id':'cand-1','admissible':True,'results':{'segments':[]}}},
    candidate={'id':'cand-1','operation':'impedance_target','admissible':True})
  elif tool=='plan_impedance_target':
   # The net argument selects the reply variant; NetJ2_9 is the plain success.
   net=args.get('net')
   body=plan(base,'cand-1','impedance_target','Candidate cand-1 planned from revision r0000. Nothing is applied until you press Accept in Edit review. '
    'Target 50 ohm on NetJ2_9 (B.Cu): 5 of 8 segments reach it; 3 are limited by via clearance. KiCad refilled 2 ground zone(s). '
    'Clearance checks pass. KiCad 10.0.8 DRC: 1004 violations before, 1004 after, 0 new: passed. '
    'Z0 values are analytical line-model estimates, not field solves.')
   if net=='NOT_ALONE': body['summary_stands_alone']=False
   if net=='NO_FLAG': del body['summary_stands_alone']
   if net=='NO_CANDIDATE': body['candidate']=None
   if net=='LONG': body['summary']='Candidate cand-1 planned from revision r0000. '+'x'*1500
   if net=='SLOW': time.sleep(2.5)
  elif tool=='plan_mounting_holes_per_edge':
   if args.get('hole')!='M3':
    body=dict(base,status='invalid_arguments',summary='plan_mounting_holes_per_edge was not run: hole '+str(args.get('hole'))+' is not offered; this tool places M3 holes, one per board edge.',
     result={'errors':['hole']},summary_stands_alone=False)
   else:
    body=plan(base,'cand-2','mounting_holes_per_edge','Candidate cand-2 planned from revision r0000. Nothing is applied until you press Accept in Edit review. '
     'M3 holes: 8 of 8 edges placed. KiCad 10.0.8 DRC: 1004 violations before, 1004 after, 0 new: passed.')
  elif tool=='check_candidate':
   if 'http400' in mode: status=400; body={'error':'Request body must be a JSON object','kind':'RequestError'}
   elif 'no_status' in mode: body={'ok':True,'summary':'no status here'}
   else: body=dict(base,status='refused',summary='check_candidate was refused by the edit engine: KiCad DRC reports 1 new violation',
    result={'errors':['KiCad DRC reports 1 new violation']})
  else:
   body=dict(base,status='unknown_tool',summary='There is no tool.',result={'errors':['unknown tool']})
 elif tail=='revisions' and r['method']=='GET' and (root.parent/'revisions.json').exists():
  # What the page's Accept, Undo and Restore leave in the worker; a test writes it.
  log('state.jsonl',{'route':'revisions','board':parts[-2]})
  body=dict(json.loads((root.parent/'revisions.json').read_text()),ok=True)
 elif tail=='revision' and r['method']=='POST' and (root.parent/'revisions.json').exists():
  log('state.jsonl',{'route':'revision','board':parts[-2],'request':req})
  records=json.loads((root.parent/'records.json').read_text()) if (root.parent/'records.json').exists() else {}
  if req.get('revision') in records: body={'ok':True,'revision':records[req['revision']]}
  else: status=404; body={'error':'Revision does not exist','kind':'EditRefused'}
 else:
  status=404; body={'error':'Unknown board service route','kind':'RequestError'}  # WEB-044 (N2): the worker's renamed refusal
 print(json.dumps({'id':r['id'],'status':status,'content_type':'application/json','headers':{},
  'body_b64':base64.b64encode(json.dumps(body).encode()).decode()}),flush=True)
if 'ignore_eof' in mode:
 # A worker that does not leave when its input ends: the host has to kill it.
 time.sleep(30)
"##;

/// The step schema text the stub worker sends: one branch per tool plus reply.
fn step_text() -> String {
    let branch = |name: &str, schema: &str| {
        format!(
            r#"{{"type":"object","properties":{{"tool":{{"type":"string","enum":["{name}"]}},"arguments":{schema}}},"required":["tool","arguments"],"additionalProperties":false}}"#
        )
    };
    format!(
        r#"{{"anyOf":[{},{},{},{{"type":"object","properties":{{"tool":{{"type":"string","enum":["reply"]}},"message":{{"type":"string","maxLength":2000}}}},"required":["tool","message"],"additionalProperties":false}}]}}"#,
        branch("describe_selection", SELECTION_SCHEMA),
        branch("plan_impedance_target", IMPEDANCE_SCHEMA),
        branch("check_candidate", CHECK_SCHEMA)
    )
}

/// The one process-wide lock of the board tests that start a worker, stub or
/// assistant child process or assert on a wall-clock bound (TEST-012). Taken
/// as the first statement of such a test and held until it ends, so that it
/// is released only after the test's processes are closed. Run side by side,
/// these tests start a few hundred Python processes within seconds and, on a
/// host that carries other load, starve one another: the short product bounds
/// they assert (the 3 s hello wait, an 8 s step deadline) then run out before
/// a stub has started. The runtime itself owns one worker and runs one
/// assistant step at a time. The lock removes only the tests' load on each
/// other; it changes no bound. A test that failed while holding the lock must
/// not fail the others, so poison is ignored. Never take it twice in one
/// test: it is not reentrant.
///
/// The lock alone does not make the default run stable. Two fixture races
/// remain under it and are closed in the fixtures, so keep the three
/// together: the stubs' heartbeat writers write a fixed-width count in place
/// (`BEAT` here and in `claude_code_tests.rs`), because a kill between
/// truncate and write left the file empty for good, and `wait_for_start` in
/// `host_tests.rs` waits for the stub's whole line in `starts`, because the
/// file exists before its line is written.
pub(crate) fn serial() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

static NEXT: AtomicU64 = AtomicU64::new(0);
fn parent() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tmp/board-kit-harp/board-assistant-tests")
}

/// A stub board worker package in its own tree, removed on success.
pub(crate) struct Worker {
    pub(crate) root: PathBuf,
}
impl Worker {
    pub(crate) fn new() -> Self {
        fs::create_dir_all(parent()).unwrap();
        let name = format!(
            "{}-{}-{}",
            std::process::id(),
            now_ms(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        );
        let root = parent().join(name);
        fs::create_dir_all(root.join("package/metaclaw_board")).unwrap();
        fs::write(root.join("package/metaclaw_board/__init__.py"), b"").unwrap();
        let stub = STUB
            .replace("@SELECTION@", SELECTION_SCHEMA)
            .replace("@IMPEDANCE@", IMPEDANCE_SCHEMA)
            .replace("@CHECK@", CHECK_SCHEMA)
            .replace("@HOLES@", HOLES_SCHEMA)
            .replace("@BOARD@", BOARD);
        fs::write(root.join("package/metaclaw_board/worker.py"), stub).unwrap();
        Self {
            root: root.canonicalize().unwrap(),
        }
    }
    pub(crate) fn config(&self) -> BoardConfig {
        BoardConfig {
            root: self.root.join("data"),
            python_package_root: self.root.join("package"),
            python: Some(test_python().expect("Board assistant tests require Python 3")),
        }
    }
    /// Comma-separated stub flags, read when the worker process starts.
    pub(crate) fn mode(&self, mode: &str) {
        fs::write(self.root.join("mode"), mode).unwrap();
    }
    /// A stub worker that advertises and implements the `finish` feature.
    pub(crate) fn finishing() -> Self {
        let worker = Self::new();
        worker.mode("finish");
        worker
    }
    fn log(&self, name: &str) -> Vec<Value> {
        fs::read_to_string(self.root.join("data").join(name))
            .unwrap_or_default()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect()
    }
    /// Bodies the worker received on assistant-call.
    pub(crate) fn calls(&self) -> Vec<Value> {
        self.log("calls.jsonl")
    }
    /// Bodies the worker received on assistant-tools.
    pub(crate) fn tools_requests(&self) -> Vec<Value> {
        self.log("tools.jsonl")
    }
    /// The revision-state requests the worker received, in order.
    pub(crate) fn state_requests(&self) -> Vec<Value> {
        self.log("state.jsonl")
    }
    /// Sets what the worker answers on `revisions` and `revision`, as the
    /// page's Accept, Undo and Restore would leave it. Read on every request.
    pub(crate) fn revisions(&self, listing: Value, records: Value) {
        fs::write(
            self.root.join("revisions.json"),
            serde_json::to_vec(&listing).unwrap(),
        )
        .unwrap();
        fs::write(
            self.root.join("records.json"),
            serde_json::to_vec(&records).unwrap(),
        )
        .unwrap();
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

pub(crate) enum Scripted {
    Reply(Value),
    /// Accept the chat request and never answer it.
    Hold,
}
/// A chat reply whose message content is `content`, answered as the requested model.
pub(crate) fn content_reply(content: &str) -> Scripted {
    Scripted::Reply(json!({"model":ECHO,"created_at":"2026-11-12T00:00:00Z",
        "message":{"role":"assistant","content":content},
        "done":true,"done_reason":"stop","prompt_eval_count":120,"eval_count":12,"total_duration":1000}))
}
/// One tool step, written as the grammar would: tool first, then arguments.
pub(crate) fn step(tool: &str, arguments: Value) -> Scripted {
    content_reply(&format!(
        "{{\"tool\":{},\"arguments\":{arguments}}}",
        json_text(tool)
    ))
}
/// A reply step that ends the turn.
pub(crate) fn say(text: &str) -> Scripted {
    content_reply(&format!(
        "{{\"tool\":\"reply\",\"message\":{}}}",
        json_text(text)
    ))
}

/// Loopback stand-in for Ollama's /api/tags and /api/chat.
pub(crate) struct ModelStub {
    pub(crate) url: String,
    pub(crate) chats: Arc<Mutex<Vec<Vec<u8>>>>,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}
fn read_request(stream: &mut TcpStream) -> Option<(String, Vec<u8>)> {
    stream.set_read_timeout(Some(Duration::from_secs(5))).ok()?;
    let mut raw = Vec::new();
    let mut buffer = [0u8; 8192];
    let end = loop {
        let n = stream.read(&mut buffer).ok()?;
        if n == 0 {
            return None;
        }
        raw.extend_from_slice(&buffer[..n]);
        if let Some(end) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
            break end;
        }
    };
    let head = String::from_utf8_lossy(&raw[..end]).to_string();
    let length = head
        .lines()
        .find_map(|l| {
            l.to_ascii_lowercase()
                .strip_prefix("content-length:")
                .map(|v| v.trim().parse::<usize>().unwrap())
        })
        .unwrap_or(0);
    while raw.len() < end + 4 + length {
        let n = stream.read(&mut buffer).ok()?;
        if n == 0 {
            return None;
        }
        raw.extend_from_slice(&buffer[..n]);
    }
    let path = head.split_whitespace().nth(1)?.to_owned();
    Some((path, raw[end + 4..end + 4 + length].to_vec()))
}
fn respond(stream: &mut TcpStream, value: &Value) {
    let body = serde_json::to_vec(value).unwrap();
    let _ = write!(
        stream,
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(&body);
}
impl ModelStub {
    pub(crate) fn start(script: Vec<Scripted>) -> Self {
        Self::with_models(
            script,
            json!([
                {"name":MODEL,"capabilities":["completion","tools"],"details":{"parameter_size":"1B"}},
                {"name":"no-tools:1b","capabilities":["completion"],"details":{"parameter_size":"1B"}}]),
        )
    }
    pub(crate) fn with_models(script: Vec<Scripted>, models: Value) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let chats = Arc::new(Mutex::new(Vec::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let (seen, halt) = (chats.clone(), stop.clone());
        let handle = thread::spawn(move || {
            let mut script: VecDeque<Scripted> = script.into();
            while !halt.load(Ordering::Acquire) {
                let mut stream = match listener.accept() {
                    Ok((stream, _)) => stream,
                    Err(_) => {
                        thread::sleep(Duration::from_millis(5));
                        continue;
                    }
                };
                stream.set_nonblocking(false).unwrap();
                let Some((path, body)) = read_request(&mut stream) else {
                    continue;
                };
                if path == "/api/tags" {
                    respond(&mut stream, &json!({"models":models}));
                    continue;
                }
                let requested = serde_json::from_slice::<Value>(&body)
                    .ok()
                    .and_then(|v| v["model"].as_str().map(str::to_owned));
                seen.lock().unwrap().push(body);
                let next = script
                    .pop_front()
                    .unwrap_or_else(|| say("Script finished."));
                match next {
                    Scripted::Reply(mut value) => {
                        if value["model"] == ECHO {
                            value["model"] = json!(requested);
                        }
                        respond(&mut stream, &value)
                    }
                    Scripted::Hold => {
                        // Hold until the client hangs up or the stub stops.
                        stream
                            .set_read_timeout(Some(Duration::from_millis(10)))
                            .unwrap();
                        let mut byte = [0u8; 1];
                        while !halt.load(Ordering::Acquire) {
                            match stream.read(&mut byte) {
                                Ok(0) => break,
                                Ok(_) => {}
                                Err(e)
                                    if matches!(
                                        e.kind(),
                                        std::io::ErrorKind::WouldBlock
                                            | std::io::ErrorKind::TimedOut
                                    ) => {}
                                Err(_) => break,
                            }
                        }
                    }
                }
            }
        });
        Self {
            url,
            chats,
            stop,
            handle: Some(handle),
        }
    }
    pub(crate) fn chat(&self, index: usize) -> Value {
        serde_json::from_slice(&self.chats.lock().unwrap()[index]).unwrap()
    }
    pub(crate) fn chat_count(&self) -> usize {
        self.chats.lock().unwrap().len()
    }
}
impl Drop for ModelStub {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

pub(crate) fn selection(url: &str) -> Selection {
    Selection {
        provider: "ollama".into(),
        model: MODEL.into(),
        base_url: url.into(),
        remote: None,
    }
}
pub(crate) fn saved(url: &str) -> ModelChoice {
    ModelChoice::saved(Ok(Some(selection(url))))
}
fn none() -> ModelChoice {
    ModelChoice::saved(Ok(None))
}
fn submit_with(service: &mut Service, choice: ModelChoice, body: &Value) -> Reply {
    service.assistant_request(
        "POST",
        &format!("/api/board/boards/{BOARD}/assistant"),
        "application/json",
        &serde_json::to_vec(body).unwrap(),
        choice,
        false,
        ORIGIN,
    )
}
fn submit_raw(service: &mut Service, url: &str, body: &Value) -> Reply {
    submit_with(service, saved(url), body)
}
pub(crate) fn accepted(reply: Reply) -> String {
    assert_eq!(
        reply.status,
        202,
        "{}",
        String::from_utf8_lossy(&reply.body)
    );
    let value: Value = serde_json::from_slice(&reply.body).unwrap();
    assert_eq!(value["state"], "queued");
    value["id"].as_str().unwrap().to_owned()
}
pub(crate) fn submit(service: &mut Service, url: &str, body: Value) -> String {
    accepted(submit_raw(service, url, &body))
}
fn status(service: &mut Service, id: &str) -> Value {
    let reply = service.assistant_request(
        "GET",
        &format!("/api/board/boards/{BOARD}/assistant/jobs/{id}"),
        "",
        b"",
        none(),
        false,
        ORIGIN,
    );
    assert_eq!(reply.status, 200);
    serde_json::from_slice(&reply.body).unwrap()
}
pub(crate) fn run(service: &mut Service, id: &str) -> Value {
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
/// The page's selection carries display keys the worker does not accept.
pub(crate) fn ask(text: &str) -> Value {
    json!({"messages":[{"role":"user","content":text}],
        "context":{"selection":{"kind":"net","id":"NetJ2_9","layer":"B.Cu","label":"NetJ2_9 (B.Cu)","revision":"r0000"},
            "page":"board"}})
}
fn kinds(job: &Value) -> Vec<String> {
    job["transcript"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["kind"].as_str().unwrap().to_owned())
        .collect()
}
fn worker_selection() -> Value {
    json!({"kind":"net","id":"NetJ2_9","layer":"B.Cu"})
}

#[test]
fn board_assistant_runs_a_two_step_tool_conversation_and_names_the_model() {
    let _serial = serial();
    let worker = Worker::new();
    let model = ModelStub::start(vec![
        step("describe_selection", json!({})),
        step(
            "plan_impedance_target",
            json!({"net":"NetJ2_9","layer":"B.Cu","target_ohm":50}),
        ),
        say("Candidate cand-1 brings 5 of 8 segments to 49.99 ohm; 3 are limited by vias."),
    ]);
    let mut service = Service::new(Some(worker.config()));
    let id = submit(
        &mut service,
        &model.url,
        ask("modify it to 50 ohm, or as close as possible"),
    );
    let job = run(&mut service, &id);
    assert_eq!(job["state"], "completed", "{job}");
    assert_eq!(job["stop_reason"], "answered");
    assert_eq!(job["answered_by"], MODEL);
    assert_eq!(job["model"]["model"], MODEL);
    assert_eq!(job["model"]["source"], "host_default_llm");
    assert_eq!(
        job["model"]["selection_reason"],
        format!("saved default_llm {MODEL} is installed")
    );
    assert_eq!(job["selection"], worker_selection());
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
    let t = &job["transcript"];
    assert_eq!(t[1]["tool"], "describe_selection");
    assert_eq!(t[2]["outcome"], "ok");
    assert_eq!(t[2]["ok"], true);
    assert_eq!(t[2]["status"], 200);
    assert!(t[2]["summary"].as_str().unwrap().contains("87.41"));
    assert_eq!(t[2]["candidate_ids"], json!([]));
    assert_eq!(t[3]["arguments"]["target_ohm"], 50);
    assert_eq!(t[4]["candidate_ids"], json!(["cand-1"]));
    assert_eq!(t[4]["candidate"]["id"], "cand-1");
    assert_eq!(t[4]["result"]["candidate"]["id"], "cand-1");
    assert_eq!(
        t[5]["content"],
        "Candidate cand-1 brings 5 of 8 segments to 49.99 ohm; 3 are limited by vias."
    );
    assert_eq!(job["candidate_ids"], json!(["cand-1"]));
    assert_eq!(job["counts"]["tool_calls"], 2);
    assert_eq!(job["counts"]["model_calls"], 3);
    assert_eq!(job["edits_accepted_by_assistant"], 0);
    assert_eq!(job["board_file_written_by_assistant"], false);
    // The worker got exactly {selection} and {tool, arguments, selection}, with
    // the page's display keys stripped from the selection.
    assert_eq!(
        worker.tools_requests(),
        [json!({"selection":worker_selection()})]
    );
    let calls = worker.calls();
    assert_eq!(
        calls,
        [
            json!({"tool":"describe_selection","arguments":{},"selection":worker_selection()}),
            json!({"tool":"plan_impedance_target","arguments":{"net":"NetJ2_9","layer":"B.Cu","target_ohm":50},
                "selection":worker_selection()})
        ]
    );
    // The model saw the worker's prompt text, its own steps and the results.
    let third = model.chat(2);
    let messages = third["messages"].as_array().unwrap();
    assert_eq!(
        messages[0],
        json!({"role":"system","content":system_prompt()})
    );
    assert_eq!(
        messages[1],
        json!({"role":"user","content":"modify it to 50 ohm, or as close as possible"})
    );
    assert_eq!(
        messages[2],
        json!({"role":"assistant","content":"{\"tool\":\"describe_selection\",\"arguments\":{}}"})
    );
    assert_eq!(messages[3]["role"], "user");
    assert_eq!(
        messages[3]["content"],
        "TOOL RESULT for describe_selection (ok):\nSelection NetJ2_9 on B.Cu: 8 segments 0.381 mm wide, Z0 87.41 ohm (analytical)."
    );
    assert_eq!(
        messages[5]["content"],
        "TOOL RESULT for plan_impedance_target (ok):\nCandidate cand-1: 5 of 8 segments reach 49.99 ohm; 3 limited by via clearance."
    );
    assert_eq!(messages.len(), 6);
    assert_eq!(third["stream"], false);
    assert_eq!(third["think"], false);
    assert_eq!(third["options"]["temperature"], 0);
    assert!(third.get("tools").is_none(), "no native tools array");
    // Listing shows the job for this board and owner only.
    let list = service.assistant_request(
        "GET",
        &format!("/api/board/boards/{BOARD}/assistant/jobs"),
        "",
        b"",
        none(),
        false,
        ORIGIN,
    );
    let list: Value = serde_json::from_slice(&list.body).unwrap();
    assert_eq!(list["jobs"][0]["id"], id.as_str());
    // The list says who wrote the answer, as the job itself does.
    assert_eq!(list["jobs"][0]["answer_source"], "model");
    assert_eq!(list["jobs"][0]["answered_by"], MODEL);
    let other = service.assistant_request(
        "GET",
        &format!("/api/board/boards/{BOARD}/assistant/jobs/{id}"),
        "",
        b"",
        none(),
        false,
        "https://other.test",
    );
    assert_eq!(other.status, 404);
    assert!(service.close());
}

#[test]
fn board_assistant_sends_the_worker_ordered_step_schema_text_byte_for_byte() {
    let _serial = serial();
    let worker = Worker::new();
    let model = ModelStub::start(vec![say("Nothing to do.")]);
    let mut service = Service::new(Some(worker.config()));
    let mut body = ask("hello");
    body["context"] = json!({});
    let id = submit(&mut service, &model.url, body);
    let job = run(&mut service, &id);
    assert_eq!(job["state"], "completed", "{job}");
    assert_eq!(job["transcript"][1]["content"], "Nothing to do.");
    let raw = String::from_utf8(model.chats.lock().unwrap()[0].clone()).unwrap();
    let expected = step_text();
    assert!(raw.contains(IMPEDANCE_SCHEMA));
    // A key-sorting serializer would have produced this instead.
    let sorted =
        serde_json::to_string(&serde_json::from_str::<Value>(IMPEDANCE_SCHEMA).unwrap()).unwrap();
    assert_ne!(sorted, IMPEDANCE_SCHEMA);
    assert!(!raw.contains(&sorted));
    assert!(raw.starts_with(&format!(
        "{{\"model\":\"{MODEL}\",\"stream\":false,\"think\":false,"
    )));
    assert!(
        raw.ends_with(&format!(",\"format\":{expected}}}")),
        "format is not the worker's step text: {raw}"
    );
    // Nothing selected: assistant-tools gets {} and the call would carry no selection.
    assert_eq!(worker.tools_requests(), [json!({})]);
    assert_eq!(job["selection"], Value::Null);
    let job = status(&mut service, &id);
    assert_eq!(job["tool_surface"]["source"], "worker step_schema_text");
    assert_eq!(
        job["tool_surface"]["step_schema_text_bytes"],
        expected.len()
    );
    assert_eq!(
        job["tool_surface"]["tools"],
        json!([
            "describe_selection",
            "plan_impedance_target",
            "check_candidate"
        ])
    );
    assert!(service.close());
}

#[test]
fn board_assistant_recovers_one_malformed_tool_call_and_fails_on_a_second() {
    let _serial = serial();
    let worker = Worker::new();
    let model = ModelStub::start(vec![
        // Arguments as a string, not an object.
        content_reply(r#"{"tool":"plan_impedance_target","arguments":"{\"net\":\"NetJ2_9\"}"}"#),
        step(
            "plan_impedance_target",
            json!({"net":"NetJ2_9","layer":"B.Cu","target_ohm":50}),
        ),
        say("Planned candidate cand-1."),
    ]);
    let mut service = Service::new(Some(worker.config()));
    let id = submit(&mut service, &model.url, ask("50 ohm please"));
    let job = run(&mut service, &id);
    assert_eq!(job["state"], "completed", "{job}");
    assert_eq!(
        kinds(&job),
        [
            "user",
            "tool_call_refused",
            "tool_call",
            "tool_result",
            "assistant"
        ]
    );
    let refused = &job["transcript"][1];
    assert_eq!(refused["fed_back"], true);
    assert_eq!(refused["executed"], false);
    assert_eq!(refused["tool"], "plan_impedance_target");
    assert!(
        refused["reason"]
            .as_str()
            .unwrap()
            .contains("must be a JSON object, not string")
    );
    assert_eq!(job["counts"]["refused_tool_call_rounds"], 1);
    // The reason reached the model once, as a host message after its own step.
    let second = model.chat(1);
    let messages = second["messages"].as_array().unwrap();
    assert_eq!(messages[messages.len() - 2]["role"], "assistant");
    let feedback = messages.last().unwrap().clone();
    assert_eq!(feedback["role"], "user");
    let feedback = feedback["content"].as_str().unwrap();
    assert!(feedback.starts_with(REFUSAL_PREFIX));
    assert!(feedback.contains("must be a JSON object"));
    assert_eq!(worker.calls().len(), 1);

    // Missing required arguments, then a wrong type: the second refusal ends the loop.
    let model = ModelStub::start(vec![
        step("plan_impedance_target", json!({"net":"NetJ2_9"})),
        step(
            "plan_impedance_target",
            json!({"net":"NetJ2_9","layer":"In1.Cu","target_ohm":"fifty"}),
        ),
    ]);
    let id = submit(&mut service, &model.url, ask("50 ohm please"));
    let job = run(&mut service, &id);
    assert_eq!(job["state"], "failed");
    assert_eq!(job["stop_reason"], "malformed_tool_call");
    assert_eq!(job["error"]["code"], "malformed_tool_call");
    assert!(
        job["transcript"][1]["reason"]
            .as_str()
            .unwrap()
            .contains("requires layer, target_ohm")
    );
    assert_eq!(job["transcript"][2]["fed_back"], false);
    let second = job["transcript"][2]["reason"].as_str().unwrap();
    assert!(
        second.contains("target_ohm must be number, not string"),
        "{second}"
    );
    assert!(
        second.contains("layer must be one of [\"F.Cu\",\"B.Cu\"]"),
        "{second}"
    );
    assert_eq!(
        worker.calls().len(),
        1,
        "no malformed call reached the worker"
    );

    // Prose instead of a step, an extra field and an empty reply are refused the same way.
    for (content, needle) in [
        ("Sure, I will plan it.", "not one JSON object"),
        (
            r#"{"tool":"describe_selection","arguments":{},"note":"x"}"#,
            "unknown field(s) note",
        ),
        (r#"{"tool":"reply","message":"  "}"#, "nonempty message"),
        ("[1,2]", "not an object"),
    ] {
        let model = ModelStub::start(vec![content_reply(content), say("Done.")]);
        let id = submit(&mut service, &model.url, ask("x"));
        let job = run(&mut service, &id);
        assert_eq!(job["state"], "completed", "{job}");
        assert_eq!(kinds(&job), ["user", "tool_call_refused", "assistant"]);
        let reason = job["transcript"][1]["reason"].as_str().unwrap();
        assert!(reason.contains(needle), "{content}: {reason}");
    }
    // Null on an optional argument means the default and is not refused; an
    // unknown key or a null required argument still is.
    assert!(
        check_arguments(
            "t",
            &serde_json::from_str(IMPEDANCE_SCHEMA).unwrap(),
            &json!({"net":"N","layer":"B.Cu","target_ohm":50,"extra":null})
        )
        .is_err()
    );
    let optional: Value = serde_json::from_str(
        r#"{"type":"object","properties":{"layer":{"type":"string"}},"additionalProperties":false}"#,
    )
    .unwrap();
    assert!(check_arguments("t", &optional, &json!({"layer":null})).is_ok());
    assert!(
        check_arguments(
            "t",
            &serde_json::from_str(IMPEDANCE_SCHEMA).unwrap(),
            &json!({"net":"N","layer":"B.Cu","target_ohm":null})
        )
        .unwrap_err()
        .contains("requires target_ohm")
    );
    assert!(service.close());
}

#[test]
fn board_assistant_refuses_an_unknown_tool_without_calling_the_worker() {
    let _serial = serial();
    let worker = Worker::new();
    let model = ModelStub::start(vec![
        step("accept_edit", json!({"candidate":"cand-1"})),
        // WEB-044 (N2): the canned model reply names the page by its tab.
        say("I cannot accept edits; please review candidate cand-1 in the PCB layout tab."),
    ]);
    let mut service = Service::new(Some(worker.config()));
    let id = submit(&mut service, &model.url, ask("accept it"));
    let job = run(&mut service, &id);
    assert_eq!(job["state"], "completed", "{job}");
    assert_eq!(kinds(&job), ["user", "tool_call_refused", "assistant"]);
    let refused = &job["transcript"][1];
    assert_eq!(refused["tool"], "accept_edit");
    let reason = refused["reason"].as_str().unwrap();
    assert!(reason.contains("unknown tool \"accept_edit\""), "{reason}");
    assert!(reason.contains("describe_selection, plan_impedance_target, check_candidate"));
    assert!(worker.calls().is_empty());
    assert_eq!(job["counts"]["tool_calls"], 0);
    assert_eq!(job["edits_accepted_by_assistant"], 0);
    assert!(service.close());
}

#[test]
fn board_assistant_stops_at_the_tool_call_bound_and_feeds_tool_errors_back() {
    let _serial = serial();
    let worker = Worker::new();
    let check = || step("check_candidate", json!({"candidate":"cand-1"}));
    let model = ModelStub::start(vec![check(), check(), check()]);
    let mut service = Service::new(Some(worker.config()));
    let mut body = ask("check it");
    body["limits"] = json!({"max_tool_calls":2});
    let id = submit(&mut service, &model.url, body);
    let job = run(&mut service, &id);
    assert_eq!(job["state"], "failed", "{job}");
    assert_eq!(job["stop_reason"], "max_tool_calls");
    assert_eq!(job["error"]["code"], "bound_reached");
    assert_eq!(job["counts"]["tool_calls"], 2);
    assert_eq!(job["limits"]["max_tool_calls"], 2);
    assert_eq!(
        kinds(&job),
        [
            "user",
            "tool_call",
            "tool_result",
            "tool_call",
            "tool_result",
            "notice"
        ]
    );
    // A refused outcome is HTTP 200 with a status: a result for the model, not a failure.
    let result = &job["transcript"][2];
    assert_eq!(result["ok"], false);
    assert_eq!(result["outcome"], "refused");
    assert_eq!(result["status"], 200);
    assert_eq!(result["error"], Value::Null);
    assert_eq!(result["candidate_ids"], json!([]));
    assert!(
        result["summary"]
            .as_str()
            .unwrap()
            .contains("KiCad DRC reports 1 new violation")
    );
    let fed = model.chat(1);
    let last = fed["messages"].as_array().unwrap().last().unwrap().clone();
    assert!(
        last["content"]
            .as_str()
            .unwrap()
            .starts_with("TOOL RESULT for check_candidate (refused):\n")
    );
    assert_eq!(worker.calls().len(), 2);

    // An HTTP 4xx from the worker is fed back too; a reply without a status fails the job.
    worker.mode("http400");
    assert!(service.close());
    let mut service = Service::new(Some(worker.config()));
    let model = ModelStub::start(vec![check(), say("The check could not run.")]);
    let id = submit(&mut service, &model.url, ask("check it"));
    let job = run(&mut service, &id);
    assert_eq!(job["state"], "completed", "{job}");
    let result = &job["transcript"][2];
    assert_eq!(result["outcome"], "http_error");
    assert_eq!(result["status"], 400);
    assert_eq!(result["error"], "Request body must be a JSON object");
    assert!(
        model.chat(1)["messages"]
            .as_array()
            .unwrap()
            .last()
            .unwrap()["content"]
            .as_str()
            .unwrap()
            .starts_with("TOOL RESULT for check_candidate (http_error):\nTool error (HTTP 400)")
    );
    worker.mode("no_status");
    assert!(service.close());
    let mut service = Service::new(Some(worker.config()));
    let model = ModelStub::start(vec![check()]);
    let id = submit(&mut service, &model.url, ask("check it"));
    let job = run(&mut service, &id);
    assert_eq!(job["state"], "failed", "{job}");
    assert_eq!(job["stop_reason"], "worker_error");
    assert!(service.close());
}

#[test]
fn board_assistant_cancel_stops_a_running_model_call_and_a_queued_job() {
    let _serial = serial();
    let worker = Worker::new();
    let model = ModelStub::start(vec![Scripted::Hold]);
    let mut service = Service::new(Some(worker.config()));
    let first = submit(&mut service, &model.url, ask("slow"));
    let second = submit(&mut service, &model.url, ask("queued"));
    let start = Instant::now();
    while model.chat_count() == 0 {
        service.poll_assistant();
        assert!(start.elapsed() < Duration::from_secs(20));
        thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(status(&mut service, &first)["state"], "running");
    assert_eq!(status(&mut service, &second)["state"], "queued");
    let cancel = |service: &mut Service, id: &str| {
        let reply = service.assistant_request(
            "POST",
            &format!("/api/board/boards/{BOARD}/assistant/jobs/{id}/cancel"),
            "application/json",
            b"{}",
            none(),
            false,
            ORIGIN,
        );
        assert_eq!(reply.status, 200);
        serde_json::from_slice::<Value>(&reply.body).unwrap()
    };
    let queued = cancel(&mut service, &second);
    assert_eq!(queued["state"], "cancelled");
    assert_eq!(cancel(&mut service, &first)["cancel_requested"], true);
    let cancelled_at = Instant::now();
    let job = run(&mut service, &first);
    assert_eq!(job["state"], "cancelled", "{job}");
    assert_eq!(job["stop_reason"], "cancelled");
    assert!(cancelled_at.elapsed() < Duration::from_secs(2));
    assert!(!service.assistant_busy());
    assert!(worker.calls().is_empty());
    assert!(service.close());
}

#[test]
fn board_assistant_unreachable_or_unusable_model_fails_with_a_clear_error() {
    let _serial = serial();
    let worker = Worker::new();
    let closed = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", closed.local_addr().unwrap());
    drop(closed);
    let mut service = Service::new(Some(worker.config()));
    let id = submit(&mut service, &url, ask("hello"));
    let job = run(&mut service, &id);
    assert_eq!(job["state"], "failed");
    assert_eq!(job["error"]["code"], "model_unreachable");
    let message = job["error"]["message"].as_str().unwrap();
    assert!(message.starts_with("No model is reachable"), "{message}");
    assert!(message.contains(MODEL));
    assert_eq!(job["answered_by"], Value::Null);
    assert_eq!(kinds(&job), ["user"]);
    assert!(
        job["model"]["selection_reason"]
            .as_str()
            .unwrap()
            .contains("could not be read")
    );

    // A model without native tool calling is usable (the step is a format-constrained
    // object); an absent model is refused before inference.
    let model = ModelStub::start(vec![]);
    let mut body = ask("hello");
    body["model"] = json!("no-tools:1b");
    let id = submit(&mut service, &model.url, body);
    let job = run(&mut service, &id);
    assert_eq!(job["state"], "completed", "{job}");
    assert_eq!(job["answered_by"], "no-tools:1b");
    assert_eq!(job["model"]["source"], "request_override");
    assert_eq!(
        job["model_inventory"]["capabilities"],
        json!(["completion"])
    );
    let mut body = ask("hello");
    body["model"] = json!("absent:1b");
    let id = submit(&mut service, &model.url, body);
    let job = run(&mut service, &id);
    assert_eq!(job["state"], "failed");
    assert_eq!(job["error"]["code"], "model_not_usable");
    assert!(
        job["error"]["message"]
            .as_str()
            .unwrap()
            .contains("is not installed")
    );
    assert_eq!(model.chat_count(), 1);
    // A reply naming another model is refused.
    let model = ModelStub::start(vec![Scripted::Reply(
        json!({"model":"other:1b","message":{"role":"assistant","content":"{\"tool\":\"reply\",\"message\":\"x\"}"},
            "done":true,"done_reason":"stop"}),
    )]);
    let id = submit(&mut service, &model.url, ask("hello"));
    let job = run(&mut service, &id);
    assert_eq!(job["state"], "failed");
    assert_eq!(job["error"]["code"], "protocol_mismatch");
    // No configured model at all is refused at submission.
    let reply = submit_with(&mut service, none(), &ask("hello"));
    assert_eq!(reply.status, 503);
    assert!(String::from_utf8_lossy(&reply.body).contains("No assistant model is configured"));
    assert!(service.close());
}

#[test]
fn board_assistant_prefers_installed_gemma4_26b_then_e4b_when_the_saved_default_is_absent() {
    let _serial = serial();
    let worker = Worker::new();
    let both = json!([{"name":"gemma4:e4b","capabilities":["completion"]},
        {"name":"gemma4:26b","capabilities":["completion"]}]);
    let model = ModelStub::with_models(vec![say("Hello.")], both.clone());
    let mut service = Service::new(Some(worker.config()));
    let local = Selection {
        model: "inventory-only".into(),
        ..selection(&model.url)
    };
    // Nothing saved: the local provider's installed gemma4:26b.
    let unsaved = ModelChoice {
        saved: Ok(None),
        local: Some(local.clone()),
        claude: None,
    };
    let caps = service.assistant_request(
        "GET",
        CAPABILITIES_PATH,
        "",
        b"",
        unsaved.clone(),
        false,
        ORIGIN,
    );
    let caps: Value = serde_json::from_slice(&caps.body).unwrap();
    assert_eq!(caps["available"], true, "{caps}");
    assert_eq!(caps["default_model"]["model"], "gemma4:26b");
    assert_eq!(caps["default_model"]["source"], "host_preference");
    assert_eq!(
        caps["model_selection_reason"],
        "no default LLM is saved; chose installed gemma4:26b by the host preference gemma4:26b, then gemma4:e4b"
    );
    assert_eq!(caps["models"][1]["default"], true);
    let id = accepted(submit_with(&mut service, unsaved, &ask("hi")));
    let job = run(&mut service, &id);
    assert_eq!(job["state"], "completed", "{job}");
    assert_eq!(job["answered_by"], "gemma4:26b");
    assert_eq!(job["model"]["source"], "host_preference");
    // A saved default that is not installed falls to gemma4:e4b when 26b is absent too.
    let only_e4b = ModelStub::with_models(
        vec![say("Hello.")],
        json!([{"name":"gemma4:e4b","capabilities":["completion"]}]),
    );
    let missing = ModelChoice::saved(Ok(Some(Selection {
        model: "missing:1b".into(),
        ..selection(&only_e4b.url)
    })));
    let id = accepted(submit_with(&mut service, missing, &ask("hi")));
    let job = run(&mut service, &id);
    assert_eq!(job["state"], "completed", "{job}");
    assert_eq!(job["answered_by"], "gemma4:e4b");
    assert_eq!(
        job["model"]["selection_reason"],
        "saved default_llm missing:1b is not installed on the ollama provider; chose installed gemma4:e4b by the host preference gemma4:26b, then gemma4:e4b"
    );
    // Neither preferred model installed and nothing saved: refused, nothing downloaded.
    let neither = ModelStub::with_models(vec![], json!([{"name":"other:1b"}]));
    let reply = submit_with(
        &mut service,
        ModelChoice {
            saved: Ok(None),
            local: Some(Selection {
                model: "inventory-only".into(),
                ..selection(&neither.url)
            }),
            claude: None,
        },
        &ask("hi"),
    );
    assert_eq!(reply.status, 503);
    assert!(
        String::from_utf8_lossy(&reply.body)
            .contains("none of gemma4:26b, gemma4:e4b is installed")
    );
    assert_eq!(neither.chat_count(), 0);
    assert!(service.close());
}

#[test]
fn board_assistant_wall_time_bound_stops_a_slow_model() {
    let _serial = serial();
    let worker = Worker::new();
    let model = ModelStub::start(vec![Scripted::Hold]);
    let mut service = Service::new(Some(worker.config()));
    let mut body = ask("slow");
    body["limits"] = json!({"max_wall_seconds":0.5});
    let id = submit(&mut service, &model.url, body);
    let job = run(&mut service, &id);
    assert_eq!(job["state"], "failed", "{job}");
    assert_eq!(job["stop_reason"], "max_wall_seconds");
    assert!(job["elapsed_seconds"].as_f64().unwrap() < 5.);
    assert!(service.close());
}

#[test]
fn board_assistant_submission_and_tool_surface_are_validated() {
    let _serial = serial();
    let worker = Worker::new();
    let model = ModelStub::start(vec![]);
    let mut service = Service::new(Some(worker.config()));
    for (body, needle) in [
        (json!({"messages":[]}), "messages must be"),
        (
            json!({"messages":[{"role":"assistant","content":"x"}]}),
            "ending with the user's message",
        ),
        (
            json!({"messages":[{"role":"user","content":"x"}],"extra":1}),
            "unknown field",
        ),
        (
            json!({"messages":[{"role":"user","content":"x"}],"limits":{"max_tool_calls":0}}),
            "max_tool_calls",
        ),
        (
            json!({"messages":[{"role":"user","content":"x"}],"limits":{"max_wall_seconds":-1}}),
            "max_wall_seconds",
        ),
        (
            json!({"messages":[{"role":"user","content":"x"}],"context":[1]}),
            "context must be",
        ),
        (
            json!({"messages":[{"role":"user","content":"x"}],"context":{"selection":"NetJ2_9"}}),
            "context.selection must be an object",
        ),
    ] {
        let reply = submit_raw(&mut service, &model.url, &body);
        assert_eq!(reply.status, 400, "{body}");
        assert!(
            String::from_utf8_lossy(&reply.body).contains(needle),
            "{body}"
        );
    }
    // A worker-unknown board is relayed as 404 with the worker's reason.
    let reply = service.assistant_request(
        "POST",
        "/api/board/boards/ffffffffffffffffffffffff/assistant",
        "application/json",
        &serde_json::to_vec(&ask("x")).unwrap(),
        saved(&model.url),
        false,
        ORIGIN,
    );
    assert_eq!(reply.status, 404);
    assert!(String::from_utf8_lossy(&reply.body).contains("Board not found"));
    // Idempotent client_request_id.
    let mut body = ask("x");
    body["client_request_id"] = json!("chat-1");
    let first = submit_raw(&mut service, &model.url, &body);
    assert_eq!(first.status, 202);
    let again = submit_raw(&mut service, &model.url, &body);
    assert_eq!(again.status, 200);
    let (a, b): (Value, Value) = (
        serde_json::from_slice(&first.body).unwrap(),
        serde_json::from_slice(&again.body).unwrap(),
    );
    assert_eq!(a["id"], b["id"]);
    body["messages"][0]["content"] = json!("different");
    assert_eq!(submit_raw(&mut service, &model.url, &body).status, 409);
    assert!(service.close());
    // A worker without ordered schema text, without step text, or claiming to
    // accept edits is refused; the host never rebuilds schema text.
    for (mode, needle) in [
        ("no_text", "parameters_text"),
        ("no_step", "step_schema_text"),
        ("accepts", "never accepts an edit"),
    ] {
        worker.mode(mode);
        let mut service = Service::new(Some(worker.config()));
        let reply = submit_raw(&mut service, &model.url, &ask("x"));
        assert_eq!(reply.status, 502, "{mode}");
        assert!(
            String::from_utf8_lossy(&reply.body).contains(needle),
            "{mode}: {}",
            String::from_utf8_lossy(&reply.body)
        );
        assert!(service.close());
    }
}

#[test]
fn board_assistant_surface_parser_keeps_worker_text_and_checks_consistency() {
    let tool = |name: &str, text: &str, parameters: Option<Value>| {
        let mut t = json!({"name":name,"description":"d","parameters_text":text});
        if let Some(p) = parameters {
            t["parameters"] = p;
        }
        t
    };
    let surface = |tools: Vec<Value>, step: &str| {
        json!({"tools":tools,"step_schema_text":step,"guidance_text":"G","catalog_text":"C",
            "context":{"text":"B","selection":null}})
    };
    let one = r#"{"anyOf":[{"x":1},{"y":2}]}"#;
    let ok = Surface::parse(
        &serde_json::to_vec(&surface(vec![tool("plan", IMPEDANCE_SCHEMA, None)], one)).unwrap(),
    )
    .unwrap();
    assert_eq!(ok.step_text, one);
    assert_eq!(
        ok.system,
        format!("G\n\nTOOLS\nC\n\nBOARD CONTEXT\nB\n\n{REPLY_FORMAT_TEXT}")
    );
    assert_eq!(REPLY_FORMAT, REPLY_FORMAT_TEXT);
    let parse = |v: Value| Surface::parse(&serde_json::to_vec(&v).unwrap());
    let mismatch = surface(
        vec![tool(
            "plan",
            IMPEDANCE_SCHEMA,
            Some(json!({"type":"object"})),
        )],
        one,
    );
    assert!(parse(mismatch).unwrap_err().contains("different schemas"));
    assert!(parse(surface(vec![tool("plan", "[1]", None)], one)).is_err());
    let twice = surface(
        vec![
            tool("plan", SELECTION_SCHEMA, None),
            tool("plan", SELECTION_SCHEMA, None),
        ],
        r#"{"anyOf":[1,2,3]}"#,
    );
    assert!(parse(twice).unwrap_err().contains("twice"));
    // "reply" is the host's end-of-turn step, never a worker tool.
    assert!(parse(surface(vec![tool("reply", SELECTION_SCHEMA, None)], one)).is_err());
    // The step grammar must have one branch per tool plus reply, and agree with step_schema.
    assert!(
        parse(surface(
            vec![tool("plan", SELECTION_SCHEMA, None)],
            r#"{"anyOf":[{}]}"#
        ))
        .unwrap_err()
        .contains("one branch per tool")
    );
    let mut disagree = surface(vec![tool("plan", SELECTION_SCHEMA, None)], one);
    disagree["step_schema"] = json!({"anyOf":[]});
    assert!(parse(disagree).unwrap_err().contains("step_schema"));
    let mut no_context = surface(vec![tool("plan", SELECTION_SCHEMA, None)], one);
    no_context["context"] = json!({});
    assert!(parse(no_context).unwrap_err().contains("context.text"));
    // Routes: worker operations with similar names still pass through.
    assert_eq!(
        route(&format!("/api/board/boards/{BOARD}/assistant")),
        Some(Route::Submit(BOARD))
    );
    assert_eq!(
        route(&format!(
            "/api/board/boards/{BOARD}/assistant/jobs/j1/cancel"
        )),
        Some(Route::Cancel(BOARD, "j1"))
    );
    assert_eq!(
        route(&format!("/api/board/boards/{BOARD}/assistant-tools")),
        None
    );
    assert_eq!(
        route(&format!("/api/board/boards/{BOARD}/assistant-call")),
        None
    );
    assert_eq!(
        route("/api/board/assistant/capabilities?x=1"),
        Some(Route::Capabilities)
    );
    assert_eq!(
        route(&format!("/api/board/boards/{BOARD}/assistant/other")),
        Some(Route::Unknown)
    );
}

#[test]
fn board_assistant_capabilities_list_local_models_and_state_the_gate() {
    let _serial = serial();
    let worker = Worker::new();
    let model = ModelStub::start(vec![]);
    let mut service = Service::new(Some(worker.config()));
    let reply = service.assistant_request(
        "GET",
        CAPABILITIES_PATH,
        "",
        b"",
        saved(&model.url),
        false,
        ORIGIN,
    );
    assert_eq!(reply.status, 200);
    let value: Value = serde_json::from_slice(&reply.body).unwrap();
    assert_eq!(value["available"], true, "{value}");
    assert_eq!(value["default_model"]["model"], MODEL);
    assert_eq!(value["default_model"]["source"], "host default_llm");
    assert_eq!(
        value["model_selection_reason"],
        format!("saved default_llm {MODEL} is installed")
    );
    assert_eq!(
        value["models"][0],
        json!({"name":MODEL,"provider":"ollama","tools":true,"parameter_size":"1B","default":true})
    );
    assert_eq!(value["models"][1]["tools"], false);
    assert_eq!(
        value["preferred_models"],
        json!(["gemma4:26b", "gemma4:e4b"])
    );
    assert_eq!(value["model_protocol"]["tools_capability_required"], false);
    assert_eq!(value["limits"]["defaults"]["max_tool_calls"], 8);
    assert_eq!(value["limits"]["defaults"]["max_wall_seconds"], 900.);
    assert_eq!(value["compute_gate"]["participates"], false);
    assert_eq!(value["tool_accepting_edits"], false);
    let none_reply =
        service.assistant_request("GET", CAPABILITIES_PATH, "", b"", none(), false, ORIGIN);
    let none_value: Value = serde_json::from_slice(&none_reply.body).unwrap();
    assert_eq!(none_value["available"], false);
    assert!(none_value["reason"].as_str().unwrap().contains("Dashboard"));
    assert_eq!(
        service
            .assistant_request("DELETE", CAPABILITIES_PATH, "", b"", none(), false, ORIGIN)
            .status,
        405
    );
    assert!(service.close());
}

// ---- One-step edits: the optional `finish` field on plan_ steps ----

/// A plan step as the finish-capable grammar writes it: tool, arguments, finish.
pub(crate) fn finishing_step(tool: &str, arguments: Value, finish: Value) -> Scripted {
    content_reply(&format!(
        "{{\"tool\":{},\"arguments\":{arguments},\"finish\":{finish}}}",
        json_text(tool)
    ))
}
pub(crate) fn impedance(net: &str) -> Value {
    json!({"net":net,"layer":"B.Cu","target_ohm":50})
}
/// The transcript's byte count is the sum of its entries as served.
fn assert_transcript_bytes(job: &Value) {
    let sum: usize = job["transcript"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| serde_json::to_vec(e).unwrap().len())
        .sum();
    assert_eq!(job["transcript_bytes"], sum, "{job}");
}

#[test]
fn board_assistant_finish_ends_the_turn_with_the_tools_own_summary_in_one_model_step() {
    let _serial = serial();
    let worker = Worker::finishing();
    // A second model call would get the stub's default "Script finished." reply.
    let model = ModelStub::start(vec![finishing_step(
        "plan_impedance_target",
        impedance("NetJ2_9"),
        json!(true),
    )]);
    let mut service = Service::new(Some(worker.config()));
    let id = submit(
        &mut service,
        &model.url,
        ask("modify it to 50 ohm, or as close as possible"),
    );
    let job = run(&mut service, &id);
    assert_eq!(job["state"], "completed", "{job}");
    assert_eq!(job["stop_reason"], "answered");
    assert_eq!(job["answer_source"], "tool_summary");
    // The model chose the tool call; it did not write the answer text.
    assert_eq!(job["answered_by"], MODEL);
    assert_eq!(
        kinds(&job),
        ["user", "tool_call", "tool_result", "assistant"]
    );
    assert_eq!(model.chat_count(), 1, "one model step");
    assert_eq!(
        job["counts"],
        json!({"tool_calls":1,"model_calls":1,"refused_tool_call_rounds":0})
    );
    let t = &job["transcript"];
    assert_eq!(t[1]["tool"], "plan_impedance_target");
    assert_eq!(t[1]["finish"], true);
    assert_eq!(t[1]["call_id"], "call-1");
    let result = &t[2];
    assert_eq!(result["outcome"], "ok");
    assert_eq!(result["finish_requested"], true);
    assert_eq!(result["ended_turn"], true);
    assert_eq!(result["summary_shortened"], false);
    assert_eq!(result["timing"]["schema"], "metaclaw.board-timing/1");
    assert_eq!(result["timing"]["kicad"][0]["purpose"], "refill_save_drc");
    assert_eq!(result["candidate"]["kicad_drc_passed"], true);
    assert_eq!(result["result"]["kicad_drc"]["new_count"], 0);
    assert_eq!(result["result"]["candidate"]["id"], "cand-1");
    let summary = result["summary"].as_str().unwrap();
    assert!(summary.starts_with(
        "Candidate cand-1 planned from revision r0000. Nothing is applied until you press Accept"
    ));
    // The answer entry: the same text, marked as the tool's, with no model named.
    let mut answer = t[3].clone();
    assert!(answer["at_seconds"].is_number());
    answer.as_object_mut().unwrap().remove("at_seconds");
    assert_eq!(
        answer,
        json!({"kind":"assistant","content":summary,"truncated":false,"model":null,
            "source":"tool_summary","call_id":"call-1","tool":"plan_impedance_target","index":3})
    );
    assert_eq!(job["candidate_ids"], json!(["cand-1"]));
    assert_eq!(job["edits_accepted_by_assistant"], 0);
    assert_eq!(job["board_file_written_by_assistant"], false);
    assert_transcript_bytes(&job);
    // Host timing: measured sums only.
    let timing = &job["timing"];
    assert_eq!(timing["tool_seconds"], result["seconds"]);
    assert_eq!(timing["model_seconds"], job["usage"][0]["seconds"]);
    assert_eq!(timing["elapsed_seconds"], job["elapsed_seconds"]);
    assert!(
        timing["elapsed_seconds"].as_f64().unwrap()
            >= timing["model_seconds"].as_f64().unwrap() + timing["tool_seconds"].as_f64().unwrap()
    );
    assert_eq!(
        job["tool_surface"]["finish_tools"],
        json!(["plan_impedance_target", "plan_mounting_holes_per_edge"])
    );
    // The worker was asked for the feature, and the tool call itself carries
    // no finish field (the worker refuses unknown assistant-call fields).
    assert_eq!(
        worker.tools_requests(),
        [json!({"selection":worker_selection(),"features":["finish"]})]
    );
    assert_eq!(
        worker.calls(),
        [
            json!({"tool":"plan_impedance_target","arguments":impedance("NetJ2_9"),"selection":worker_selection()})
        ]
    );
    // The grammar the model was held to has finish on the plan_ branches only.
    let format = &model.chat(0)["format"]["anyOf"];
    let has_finish: Vec<bool> = format
        .as_array()
        .unwrap()
        .iter()
        .map(|b| b["properties"]["finish"]["type"] == "boolean")
        .collect();
    assert_eq!(has_finish, [false, true, false, true, false]);
    assert!(!service.assistant_busy());
    // Capabilities state the rule.
    let caps = service.assistant_request(
        "GET",
        CAPABILITIES_PATH,
        "",
        b"",
        saved(&model.url),
        false,
        ORIGIN,
    );
    let caps: Value = serde_json::from_slice(&caps.body).unwrap();
    assert_eq!(
        caps["finish"],
        json!({"supported":true,"requires_worker_feature":"finish","rule":FINISH_RULE})
    );
    assert!(service.close());
}

#[test]
fn board_assistant_holds_a_due_tool_call_until_one_status_view_names_the_tool() {
    let _serial = serial();
    let worker = Worker::finishing();
    let model = ModelStub::start(vec![finishing_step(
        "plan_impedance_target",
        impedance("NetJ2_9"),
        json!(true),
    )]);
    let mut service = Service::new(Some(worker.config()));
    // A hold far longer than the test: only a status view can release the call.
    service
        .assistant
        .test_announce_wait(Duration::from_secs(600));
    let id = submit(
        &mut service,
        &model.url,
        ask("modify it to 50 ohm, or as close as possible"),
    );
    // No status is asked while the model step runs and for a while after it.
    let start = Instant::now();
    while model.chat_count() < 1 {
        service.poll_assistant();
        assert!(start.elapsed() < Duration::from_secs(60), "no model step");
        thread::sleep(Duration::from_millis(2));
    }
    for _ in 0..200 {
        service.poll_assistant();
        thread::sleep(Duration::from_millis(2));
    }
    assert!(worker.calls().is_empty(), "the tool call ran unannounced");
    // The first status view says which tool is about to run; it is not
    // "waiting for the model" any more.
    let view = status(&mut service, &id);
    assert_eq!(view["state"], "running", "{view}");
    assert_eq!(kinds(&view), ["user", "tool_call"]);
    assert_eq!(view["transcript"][1]["tool"], "plan_impedance_target");
    assert_eq!(view["counts"]["tool_calls"], 1);
    assert!(worker.calls().is_empty(), "a status view runs nothing");
    // That view releases the call: the next loop step runs it and ends the turn.
    service.poll_assistant();
    assert_eq!(worker.calls().len(), 1);
    let job = run(&mut service, &id);
    assert_eq!(job["state"], "completed", "{job}");
    assert_eq!(job["answer_source"], "tool_summary");
    assert_eq!(model.chat_count(), 1, "one model step");

    // Nobody asks: the call starts by itself after the bound.
    let worker = Worker::finishing();
    let model = ModelStub::start(vec![finishing_step(
        "plan_impedance_target",
        impedance("NetJ2_9"),
        json!(true),
    )]);
    let mut service = Service::new(Some(worker.config()));
    service
        .assistant
        .test_announce_wait(Duration::from_millis(300));
    submit(
        &mut service,
        &model.url,
        ask("modify it to 50 ohm, or as close as possible"),
    );
    let start = Instant::now();
    let mut modelled = None;
    while worker.calls().is_empty() {
        service.poll_assistant();
        if modelled.is_none() && model.chat_count() == 1 {
            modelled = Some(Instant::now());
        }
        assert!(
            start.elapsed() < Duration::from_secs(60),
            "the call never ran"
        );
        thread::sleep(Duration::from_millis(2));
    }
    let held = modelled.expect("model step seen").elapsed();
    assert!(
        held >= Duration::from_millis(250),
        "released after {held:?}"
    );
    assert!(held < Duration::from_secs(20), "held for {held:?}");
}

#[test]
fn board_assistant_finish_continues_the_loop_unless_the_plan_result_stands_alone() {
    let _serial = serial();
    let worker = Worker::finishing();
    let mut service = Service::new(Some(worker.config()));
    // Each case: one finish step, then the model's own reply ends the turn.
    let turn = |service: &mut Service, first: Scripted, reply: &str, body: Value| {
        let model = ModelStub::start(vec![first, say(reply)]);
        let id = submit(service, &model.url, body);
        let job = run(service, &id);
        assert_eq!(job["state"], "completed", "{job}");
        assert_eq!(
            kinds(&job),
            ["user", "tool_call", "tool_result", "assistant"],
            "{job}"
        );
        assert_eq!(model.chat_count(), 2, "the model was asked again");
        assert_eq!(job["answer_source"], "model");
        assert_eq!(job["transcript"][2]["ended_turn"], false);
        assert_eq!(job["transcript"][3]["source"], "model");
        assert_eq!(job["transcript"][3]["model"], MODEL);
        assert_eq!(job["transcript"][3]["content"], reply);
        assert!(job["transcript"][3].get("call_id").is_none());
        assert_transcript_bytes(&job);
        // The model got the tool result exactly as before.
        let fed = model.chat(1);
        let last = fed["messages"].as_array().unwrap().last().unwrap().clone();
        (job, last["content"].as_str().unwrap().to_owned())
    };
    let finish = |net: &str| finishing_step("plan_impedance_target", impedance(net), json!(true));

    // (b) The M2 sentence: a plan the worker refuses does not end the turn and
    // leaves no candidate; the model's refusal is the answer.
    let refusal = "I can only place M3 holes, one per board edge; M2 holes in the four corners are not offered, so nothing was planned.";
    let (job, fed) = turn(
        &mut service,
        finishing_step(
            "plan_mounting_holes_per_edge",
            json!({"hole":"M2"}),
            json!(true),
        ),
        refusal,
        ask("add M2 holes in the four corners"),
    );
    assert_eq!(job["transcript"][1]["finish"], true);
    assert_eq!(job["transcript"][2]["outcome"], "invalid_arguments");
    assert_eq!(job["transcript"][2]["ok"], false);
    assert_eq!(job["transcript"][2]["finish_requested"], true);
    assert_eq!(job["transcript"][2]["candidate"], Value::Null);
    assert_eq!(job["transcript"][2]["candidate_ids"], json!([]));
    assert_eq!(job["candidate_ids"], json!([]));
    assert!(
        fed.starts_with("TOOL RESULT for plan_mounting_holes_per_edge (invalid_arguments):\n"),
        "{fed}"
    );

    // (c) ok with a candidate, but the worker does not mark the summary as standing alone.
    for net in ["NOT_ALONE", "NO_FLAG"] {
        let (job, fed) = turn(&mut service, finish(net), "Planned cand-1.", ask("50 ohm"));
        assert_eq!(job["transcript"][2]["outcome"], "ok", "{net}");
        assert_eq!(job["transcript"][2]["finish_requested"], true);
        assert_eq!(job["candidate_ids"], json!(["cand-1"]));
        assert!(
            fed.starts_with(
                "TOOL RESULT for plan_impedance_target (ok):\nCandidate cand-1 planned"
            )
        );
    }

    // (d) ok, but the host had to shorten the summary: it cannot stand as the answer.
    let mut body = ask("50 ohm");
    body["limits"] = json!({"max_tool_result_bytes":256});
    let (job, fed) = turn(&mut service, finish("LONG"), "Planned cand-1.", body);
    assert_eq!(job["transcript"][2]["summary_shortened"], true);
    assert_eq!(job["candidate_ids"], json!(["cand-1"]));
    // WEB-044 (N2): the shortening note names the board service host.
    assert!(fed.contains("[Board service host: tool result shortened from"));

    // (e) ok without a candidate.
    let (job, _) = turn(
        &mut service,
        finish("NO_CANDIDATE"),
        "Nothing was planned.",
        ask("50 ohm"),
    );
    assert_eq!(job["transcript"][2]["outcome"], "ok");
    assert_eq!(job["candidate_ids"], json!([]));

    // (f) finish false, and no finish field at all, on a plan that would stand alone.
    let (job, _) = turn(
        &mut service,
        finishing_step("plan_impedance_target", impedance("NetJ2_9"), json!(false)),
        "Planned cand-1.",
        ask("50 ohm"),
    );
    assert_eq!(job["transcript"][1]["finish"], false);
    assert_eq!(job["transcript"][2]["finish_requested"], false);
    let (job, _) = turn(
        &mut service,
        step("plan_impedance_target", impedance("NetJ2_9")),
        "Planned cand-1.",
        ask("50 ohm"),
    );
    assert_eq!(job["transcript"][1]["finish"], false);
    assert_eq!(job["transcript"][2]["finish_requested"], false);
    assert_eq!(
        job["transcript"][2]["timing"]["schema"],
        "metaclaw.board-timing/1"
    );
    assert_eq!(job["counts"]["tool_calls"], 1);
    assert_eq!(job["counts"]["model_calls"], 2);

    // A successful hole plan with finish ends the turn like the impedance one.
    let model = ModelStub::start(vec![finishing_step(
        "plan_mounting_holes_per_edge",
        json!({"hole":"M3"}),
        json!(true),
    )]);
    let id = submit(&mut service, &model.url, ask("add M3 holes on the edges"));
    let job = run(&mut service, &id);
    assert_eq!(job["state"], "completed", "{job}");
    assert_eq!(job["answer_source"], "tool_summary");
    assert_eq!(job["candidate_ids"], json!(["cand-2"]));
    assert_eq!(job["transcript"][3]["tool"], "plan_mounting_holes_per_edge");
    assert_eq!(model.chat_count(), 1);
    assert!(service.close());
}

#[test]
fn board_assistant_finish_is_refused_on_other_steps_and_with_a_wrong_type() {
    let _serial = serial();
    let worker = Worker::finishing();
    let mut service = Service::new(Some(worker.config()));
    for (content, needle) in [
        // Not a plan_ tool.
        (
            r#"{"tool":"describe_selection","arguments":{},"finish":true}"#,
            "the describe_selection step has unknown field(s) finish; allowed: tool, arguments",
        ),
        (
            r#"{"tool":"check_candidate","arguments":{"candidate":"cand-1"},"finish":false}"#,
            "the check_candidate step has unknown field(s) finish",
        ),
        // A reply cannot carry it either.
        (
            r#"{"tool":"reply","message":"Done.","finish":true}"#,
            "the reply step has unknown field(s) finish; allowed: tool, message",
        ),
        // On a plan_ tool it must be a JSON boolean.
        (
            r#"{"tool":"plan_impedance_target","arguments":{"net":"NetJ2_9","layer":"B.Cu","target_ohm":50},"finish":"true"}"#,
            "the finish field must be true or false",
        ),
        (
            r#"{"tool":"plan_impedance_target","arguments":{"net":"NetJ2_9","layer":"B.Cu","target_ohm":50},"finish":null}"#,
            "the finish field must be true or false",
        ),
        (
            r#"{"tool":"plan_impedance_target","arguments":{"net":"NetJ2_9","layer":"B.Cu","target_ohm":50},"finish":true,"note":"x"}"#,
            "the plan_impedance_target step has unknown field(s) note; allowed: tool, arguments, finish",
        ),
    ] {
        let model = ModelStub::start(vec![content_reply(content), say("Understood.")]);
        let id = submit(&mut service, &model.url, ask("x"));
        let job = run(&mut service, &id);
        assert_eq!(job["state"], "completed", "{job}");
        assert_eq!(kinds(&job), ["user", "tool_call_refused", "assistant"]);
        let refused = &job["transcript"][1];
        assert_eq!(refused["executed"], false);
        assert_eq!(refused["fed_back"], true);
        let reason = refused["reason"].as_str().unwrap();
        assert!(reason.contains(needle), "{content}: {reason}");
        assert_eq!(job["answer_source"], "model");
        // Fed back once, naming where finish is allowed.
        let fed = model.chat(1);
        let feedback = fed["messages"].as_array().unwrap().last().unwrap()["content"]
            .as_str()
            .unwrap()
            .to_owned();
        assert!(feedback.starts_with(REFUSAL_PREFIX), "{feedback}");
        assert!(feedback.ends_with(REFUSAL_FINISH), "{feedback}");
    }
    assert!(
        worker.calls().is_empty(),
        "no refused step reached the worker"
    );
    // A second malformed finish step fails the job, as for any malformed step.
    let bad = r#"{"tool":"describe_selection","arguments":{},"finish":true}"#;
    let model = ModelStub::start(vec![content_reply(bad), content_reply(bad)]);
    let id = submit(&mut service, &model.url, ask("x"));
    let job = run(&mut service, &id);
    assert_eq!(job["state"], "failed", "{job}");
    assert_eq!(job["stop_reason"], "malformed_tool_call");
    assert_eq!(job["answer_source"], Value::Null);
    assert!(worker.calls().is_empty());
    assert!(service.close());
}

#[test]
fn board_assistant_without_the_worker_feature_behaves_as_before() {
    let _serial = serial();
    // The plain stub worker advertises no feature and refuses unknown
    // assistant-tools fields, like a worker from before this change.
    let worker = Worker::new();
    let model = ModelStub::start(vec![
        step("plan_impedance_target", impedance("NetJ2_9")),
        say("Candidate cand-1 planned."),
    ]);
    let mut service = Service::new(Some(worker.config()));
    let id = submit(&mut service, &model.url, ask("50 ohm"));
    let job = run(&mut service, &id);
    assert_eq!(job["state"], "completed", "{job}");
    assert_eq!(
        kinds(&job),
        ["user", "tool_call", "tool_result", "assistant"]
    );
    assert_eq!(
        worker.tools_requests(),
        [json!({"selection":worker_selection()})],
        "no features field reaches an older worker"
    );
    assert_eq!(job["tool_surface"]["finish_tools"], json!([]));
    assert_eq!(job["answer_source"], "model");
    let t = &job["transcript"];
    assert_eq!(t[1]["finish"], false);
    assert_eq!(t[2]["finish_requested"], false);
    assert_eq!(t[2]["ended_turn"], false);
    assert_eq!(t[2]["timing"], Value::Null);
    assert_eq!(t[3]["source"], "model");
    assert_eq!(t[3]["model"], MODEL);
    assert_eq!(job["timing"]["tool_seconds"], t[2]["seconds"]);
    let usage: f64 = job["usage"]
        .as_array()
        .unwrap()
        .iter()
        .map(|u| u["seconds"].as_f64().unwrap())
        .sum();
    assert_eq!(job["timing"]["model_seconds"], usage);
    assert!(
        !String::from_utf8(model.chats.lock().unwrap()[0].clone())
            .unwrap()
            .contains("finish"),
        "the old grammar has no finish field"
    );
    // On this surface finish is an unknown field on every step, plan_ included.
    let model = ModelStub::start(vec![
        finishing_step("plan_impedance_target", impedance("NetJ2_9"), json!(true)),
        say("Understood."),
    ]);
    let id = submit(&mut service, &model.url, ask("50 ohm"));
    let job = run(&mut service, &id);
    assert_eq!(kinds(&job), ["user", "tool_call_refused", "assistant"]);
    assert!(
        job["transcript"][1]["reason"]
            .as_str()
            .unwrap()
            .contains("unknown field(s) finish; allowed: tool, arguments")
    );
    let fed = model.chat(1);
    let feedback = fed["messages"].as_array().unwrap().last().unwrap()["content"]
        .as_str()
        .unwrap()
        .to_owned();
    assert!(feedback.ends_with(REFUSAL_SUFFIX), "{feedback}");
    assert_eq!(worker.calls().len(), 1);
    // The submission body with and without the worker feature.
    let prepared = Assistant::default()
        .prepare(
            BOARD,
            &serde_json::to_vec(&ask("x")).unwrap(),
            saved(&model.url),
            ORIGIN,
        )
        .ok()
        .unwrap();
    let body = |finish| serde_json::from_slice::<Value>(&prepared.tools_body(finish)).unwrap();
    assert_eq!(body(false), json!({"selection":worker_selection()}));
    assert_eq!(
        body(true),
        json!({"selection":worker_selection(),"features":["finish"]})
    );
    let mut nothing = ask("x");
    nothing["context"] = json!({});
    let prepared = Assistant::default()
        .prepare(
            BOARD,
            &serde_json::to_vec(&nothing).unwrap(),
            saved(&model.url),
            ORIGIN,
        )
        .ok()
        .unwrap();
    assert_eq!(prepared.tools_body(false), b"{}");
    assert_eq!(
        serde_json::from_slice::<Value>(&prepared.tools_body(true)).unwrap(),
        json!({"features":["finish"]})
    );
    assert!(service.close());
}

#[test]
fn board_assistant_finish_respects_the_transcript_and_wall_bounds() {
    let _serial = serial();
    let worker = Worker::finishing();
    let mut service = Service::new(Some(worker.config()));
    // (h) The tool result fits the transcript bound; the answer entry (the
    // 1.5 kB summary a second time) does not. The job fails by the bound and
    // the tool result is not marked as having ended the turn.
    let model = ModelStub::start(vec![finishing_step(
        "plan_impedance_target",
        impedance("LONG"),
        json!(true),
    )]);
    let mut body = ask("50 ohm");
    body["limits"] = json!({"max_transcript_bytes":4096});
    let id = submit(&mut service, &model.url, body);
    let job = run(&mut service, &id);
    assert_eq!(job["state"], "failed", "{job}");
    assert_eq!(job["stop_reason"], "max_transcript_bytes");
    assert_eq!(job["error"]["code"], "bound_reached");
    assert_eq!(kinds(&job), ["user", "tool_call", "tool_result"]);
    let result = &job["transcript"][2];
    assert!(
        result["result"].is_object(),
        "the result itself fitted: {job}"
    );
    assert_eq!(result["finish_requested"], true);
    assert_eq!(result["ended_turn"], false);
    assert_eq!(result["summary_shortened"], false);
    assert_eq!(job["answer_source"], Value::Null);
    assert_eq!(job["candidate_ids"], json!(["cand-1"]));
    assert!(job["transcript_bytes"].as_u64().unwrap() <= 4096);
    assert_transcript_bytes(&job);
    assert_eq!(model.chat_count(), 1);

    // A plan that returns after the wall bound does not answer: the loop's own
    // wall-time stop applies, as it does to a model reply that arrives late.
    let model = ModelStub::start(vec![finishing_step(
        "plan_impedance_target",
        impedance("SLOW"),
        json!(true),
    )]);
    let mut body = ask("50 ohm");
    body["limits"] = json!({"max_wall_seconds":2.0});
    let id = submit(&mut service, &model.url, body);
    let job = run(&mut service, &id);
    assert_eq!(job["state"], "failed", "{job}");
    assert_eq!(job["stop_reason"], "max_wall_seconds");
    assert_eq!(kinds(&job), ["user", "tool_call", "tool_result"]);
    assert_eq!(job["transcript"][2]["finish_requested"], true);
    assert_eq!(job["transcript"][2]["ended_turn"], false);
    assert_eq!(job["answer_source"], Value::Null);
    assert_eq!(model.chat_count(), 1);
    assert!(service.close());
}

fn finish_surface() -> Surface {
    let branch = |name: &str, schema: &str, finish: bool| {
        format!(
            r#"{{"type":"object","properties":{{"tool":{{"type":"string","enum":["{name}"]}},"arguments":{schema}{}}},"required":["tool","arguments"],"additionalProperties":false}}"#,
            if finish {
                r#","finish":{"type":"boolean"}"#
            } else {
                ""
            }
        )
    };
    let step = format!(
        r#"{{"anyOf":[{},{},{{"type":"object","properties":{{"tool":{{"type":"string","enum":["reply"]}},"message":{{"type":"string"}}}},"required":["tool","message"],"additionalProperties":false}}]}}"#,
        branch("describe_selection", SELECTION_SCHEMA, false),
        branch("plan_impedance_target", IMPEDANCE_SCHEMA, true),
    );
    let body = json!({"tools":[
            {"name":"describe_selection","description":"d","parameters_text":SELECTION_SCHEMA,"finish":false},
            {"name":"plan_impedance_target","description":"d","parameters_text":IMPEDANCE_SCHEMA,"finish":true}],
        "step_schema_text":step,"guidance_text":"G","catalog_text":"C","context":{"text":"B","selection":null},
        "features":["finish"]});
    Surface::parse(&serde_json::to_vec(&body).unwrap()).unwrap()
}

#[test]
fn board_assistant_parse_step_reads_finish_only_where_the_worker_allows_it() {
    let surface = finish_surface();
    assert_eq!(surface.finish_tools(), ["plan_impedance_target"]);
    assert_eq!(
        surface.view()["finish_tools"],
        json!(["plan_impedance_target"])
    );
    let arguments = r#"{"net":"N","layer":"B.Cu","target_ohm":50}"#;
    let plan = |tail: &str| {
        parse_step(
            &format!(r#"{{"tool":"plan_impedance_target","arguments":{arguments}{tail}}}"#),
            &surface,
        )
    };
    let call = |finish| ModelStep::Call {
        tool: "plan_impedance_target".into(),
        arguments: serde_json::from_str(arguments).unwrap(),
        finish,
    };
    assert_eq!(plan(r#","finish":true"#), Ok(call(true)));
    assert_eq!(plan(r#","finish":false"#), Ok(call(false)));
    assert_eq!(plan(""), Ok(call(false)), "absent means false");
    for bad in [r#""true""#, "1", "null", "[true]", "{}"] {
        assert_eq!(
            plan(&format!(r#","finish":{bad}"#)),
            Err("the finish field must be true or false".into()),
            "{bad}"
        );
    }
    // Arguments are still checked on a finish step.
    assert!(
        parse_step(
            r#"{"tool":"plan_impedance_target","arguments":{"net":"N"},"finish":true}"#,
            &surface
        )
        .unwrap_err()
        .contains("requires layer, target_ohm")
    );
    // Not finishable, unknown and reply steps: finish is an unknown field.
    assert_eq!(
        parse_step(r#"{"tool":"describe_selection","arguments":{}}"#, &surface),
        Ok(ModelStep::Call {
            tool: "describe_selection".into(),
            arguments: json!({}),
            finish: false
        })
    );
    for (step, needle) in [
        (
            r#"{"tool":"describe_selection","arguments":{},"finish":false}"#,
            "the describe_selection step has unknown field(s) finish; allowed: tool, arguments",
        ),
        (
            r#"{"tool":"accept_edit","arguments":{},"finish":true}"#,
            "the accept_edit step has unknown field(s) finish",
        ),
        (
            r#"{"tool":"reply","message":"m","finish":true}"#,
            "the reply step has unknown field(s) finish; allowed: tool, message",
        ),
    ] {
        let reason = parse_step(step, &surface).unwrap_err();
        assert!(reason.contains(needle), "{step}: {reason}");
    }
    assert_eq!(
        parse_step(r#"{"tool":"reply","message":"m"}"#, &surface),
        Ok(ModelStep::Reply("m".into()))
    );
}

#[test]
fn board_assistant_surface_refuses_tool_rows_and_step_schema_that_disagree_about_finish() {
    let _serial = serial();
    let branch = |name: &str, finish: &str| {
        format!(
            r#"{{"properties":{{"tool":{{"enum":["{name}"]}},"arguments":{{"type":"object"}}{finish}}}}}"#
        )
    };
    let surface = |rows: [Value; 2], finishes: [&str; 3]| {
        let tools: Vec<Value> = ["describe_selection", "plan_track_width"]
            .iter()
            .zip(rows)
            .map(|(name, finish)| {
                let mut tool =
                    json!({"name":name,"description":"d","parameters_text":SELECTION_SCHEMA});
                if !finish.is_null() {
                    tool["finish"] = finish;
                }
                tool
            })
            .collect();
        let step = format!(
            r#"{{"anyOf":[{},{},{}]}}"#,
            branch("describe_selection", finishes[0]),
            branch("plan_track_width", finishes[1]),
            branch("reply", finishes[2])
        );
        Surface::parse(
            &serde_json::to_vec(
                &json!({"tools":tools,"step_schema_text":step,"guidance_text":"G",
                "catalog_text":"C","context":{"text":"B","selection":null}}),
            )
            .unwrap(),
        )
    };
    const BOOLEAN: &str = r#","finish":{"type":"boolean","description":"x"}"#;
    // Agreement, with the feature and without it.
    let ok = surface([json!(false), json!(true)], ["", BOOLEAN, ""]).unwrap();
    assert_eq!(ok.finish_tools(), ["plan_track_width"]);
    let old = surface([Value::Null, Value::Null], ["", "", ""]).unwrap();
    assert!(old.finishable.is_empty());
    assert!(
        surface([json!(false), json!(false)], ["", "", ""])
            .unwrap()
            .finishable
            .is_empty()
    );
    // A row that says finish without the grammar, and the grammar without the row.
    for (rows, finishes, name) in [
        (
            [json!(false), json!(true)],
            ["", "", ""],
            "plan_track_width",
        ),
        (
            [Value::Null, Value::Null],
            ["", BOOLEAN, ""],
            "plan_track_width",
        ),
        (
            [json!(true), json!(true)],
            ["", BOOLEAN, ""],
            "describe_selection",
        ),
        (
            [json!(false), json!(true)],
            [BOOLEAN, BOOLEAN, ""],
            "describe_selection",
        ),
        ([json!(false), json!(true)], ["", BOOLEAN, BOOLEAN], "reply"),
    ] {
        let error = surface(rows, finishes).unwrap_err();
        assert_eq!(
            error,
            format!("tool rows and step_schema_text disagree about finish for {name}")
        );
    }
    assert_eq!(
        surface(
            [json!(false), json!(true)],
            ["", r#","finish":{"type":"string"}"#, ""]
        )
        .unwrap_err(),
        "step_schema_text gives plan_track_width a finish field that is not a boolean"
    );
    assert_eq!(
        surface([json!(false), json!("yes")], ["", BOOLEAN, ""]).unwrap_err(),
        "tool plan_track_width finish must be true or false"
    );
    // The same refusal at submission: nothing is queued.
    let worker = Worker::new();
    worker.mode("finish,finish_disagree");
    let model = ModelStub::start(vec![]);
    let mut service = Service::new(Some(worker.config()));
    let reply = submit_raw(&mut service, &model.url, &ask("x"));
    assert_eq!(reply.status, 502);
    assert!(
        String::from_utf8_lossy(&reply.body).contains(
            "Board worker tool surface refused: tool rows and step_schema_text disagree about finish for plan_impedance_target"
        ),
        "{}",
        String::from_utf8_lossy(&reply.body)
    );
    assert!(!service.assistant_busy());
    assert!(service.close());
}

// ---- The worker's descendants end with it ----

/// The heartbeat a stub worker's background child writes, or None.
fn grandchild_beat(worker: &Worker) -> Option<u64> {
    for _ in 0..20 {
        if let Ok(text) = fs::read_to_string(worker.root.join("worker-grandchild-beat"))
            && let Ok(n) = text.trim().parse()
        {
            return Some(n);
        }
        thread::sleep(Duration::from_millis(5));
    }
    None
}
/// Starts the service's worker and waits for it as a request for the worker
/// does: within the startup bound. `available()` is the hello's question and
/// waits only `HELLO_WAIT` (1 s) for the greeting; on a loaded host the stub's
/// interpreter takes longer to start, and the hello then answers false for a
/// worker that is still starting, which is not a failed start. These tests
/// are about what the worker leaves behind, not about the hello's bound.
fn start_worker(service: &mut Service, mode: &str) {
    // This fixture starts its descendant before answering capabilities.
    service.test_capabilities_wait(Duration::from_secs(60));
    assert!(
        service.ready_for_request(),
        "{mode}: the worker did not start (stage {:?})",
        service.start_failure
    );
}
fn wait_for_grandchild(worker: &Worker) {
    let start = Instant::now();
    while grandchild_beat(worker).is_none() {
        assert!(
            start.elapsed() < Duration::from_secs(30),
            "the worker's background child never started"
        );
        thread::sleep(Duration::from_millis(10));
    }
}
fn assert_grandchild_stopped(worker: &Worker) {
    thread::sleep(Duration::from_millis(300));
    let before = grandchild_beat(worker);
    thread::sleep(Duration::from_millis(500));
    assert!(before.is_some());
    assert_eq!(before, grandchild_beat(worker), "still running");
}

#[test]
fn board_worker_background_children_end_with_the_worker_on_close_and_on_kill() {
    let _serial = serial();
    // The worker leaves by itself when its input ends, but its background
    // child (a stand-in for a kicad-cli run) keeps running; then a worker that
    // ignores the end of input and has to be killed. Both leave nothing behind.
    for mode in ["grandchild", "grandchild,ignore_eof"] {
        let worker = Worker::new();
        worker.mode(mode);
        let mut service = Service::new(Some(worker.config()));
        start_worker(&mut service, mode);
        wait_for_grandchild(&worker);
        if cfg!(windows) {
            #[cfg(windows)]
            assert!(
                service.descendants.as_ref().unwrap().active() >= 2,
                "{mode}: the worker and its child are in the Job"
            );
            let closing = Instant::now();
            assert!(service.close(), "{mode}");
            assert!(closing.elapsed() < Duration::from_secs(6), "{mode}");
            assert!(service.descendants.is_none());
            assert_grandchild_stopped(&worker);
        } else {
            assert!(service.close(), "{mode}");
        }
    }
    // A worker that fails (here: it stops answering) is closed the same way.
    let worker = Worker::new();
    worker.mode("grandchild");
    let mut service = Service::new(Some(worker.config()));
    start_worker(&mut service, "grandchild");
    wait_for_grandchild(&worker);
    service.fail(false, "test");
    assert!(service.descendants.is_none());
    if cfg!(windows) {
        assert_grandchild_stopped(&worker);
    }
    assert!(service.close());
}
