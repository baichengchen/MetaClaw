//! Native measurements with the real Python board worker (and, when a claude
//! program is named, one real model conversation). Ignored by default and
//! admitted only by environment variables:
//!
//! - `METACLAW_BOARD_NATIVE_PYTHON`: the interpreter with numpy and shapely.
//! - `METACLAW_BOARD_NATIVE_PACKAGE`: the folder that holds `metaclaw_board`.
//! - `METACLAW_BOARD_NATIVE_BOARD`: a `.kicad_pcb` file (read only).
//! - `METACLAW_BOARD_NATIVE_ROOT`: an empty folder for the worker's data.
//! - `METACLAW_BOARD_NATIVE_CLAUDE` (optional): the claude program. The
//!   conversation and board context then go to the model through it.
//!
//! The test acts as the page where a user action is needed: it calls the
//! worker's `edit-accept` itself. The assistant never does.
//! Run: `cargo test -p metaclaw-runtime board_native --lib -- --ignored --nocapture`.
use super::*;
use assistant::{ClaudeCode, ModelChoice, claude_code::Program, tests::serial};
use std::path::PathBuf;

const ORIGIN: &str = "http://127.0.0.1:1";

fn variable(name: &str) -> PathBuf {
    PathBuf::from(std::env::var_os(name).unwrap_or_else(|| panic!("{name} is not set")))
}
fn service(name: &str) -> Service {
    let root = variable("METACLAW_BOARD_NATIVE_ROOT").join(name);
    assert!(!root.exists(), "{} must not exist", root.display());
    Service::new(Some(Config {
        root,
        python_package_root: variable("METACLAW_BOARD_NATIVE_PACKAGE"),
        python: Some(variable("METACLAW_BOARD_NATIVE_PYTHON")),
    }))
}
fn post(service: &mut Service, url: &str, body: Value) -> Value {
    let reply = service.request(
        "POST",
        url,
        "application/json",
        &serde_json::to_vec(&body).unwrap(),
    );
    assert_eq!(
        reply.status,
        200,
        "{url}: {}",
        String::from_utf8_lossy(&reply.body)
    );
    serde_json::from_slice(&reply.body).unwrap()
}
fn upload(service: &mut Service) -> (String, f64) {
    let bytes = std::fs::read(variable("METACLAW_BOARD_NATIVE_BOARD")).unwrap();
    let start = Instant::now();
    let reply = service.request(
        "POST",
        &format!("{PREFIX}boards"),
        "application/octet-stream",
        &bytes,
    );
    let seconds = start.elapsed().as_secs_f64();
    assert_eq!(
        reply.status,
        200,
        "first upload: {}",
        String::from_utf8_lossy(&reply.body)
    );
    let value: Value = serde_json::from_slice(&reply.body).unwrap();
    (value["id"].as_str().unwrap().to_owned(), seconds)
}
/// Plans with a worker tool and accepts the candidate, as the page's Accept does.
fn plan_and_accept(service: &mut Service, board: &str, call: Value) -> (String, String) {
    let base = format!("{PREFIX}boards/{board}");
    let plan = post(service, &format!("{base}/assistant-call"), call);
    assert_eq!(plan["status"], "ok", "{}", plan["summary"]);
    let candidate = plan["candidate"]["id"].as_str().unwrap().to_owned();
    let accepted = post(
        service,
        &format!("{base}/edit-accept"),
        json!({"candidate":candidate}),
    );
    (
        candidate,
        accepted["revision"]["id"].as_str().unwrap().to_owned(),
    )
}
/// Times 21 state reads (the first, then 20 more) and returns the note of the last.
fn time_state(service: &mut Service, board: &str, label: &str) -> String {
    let mut times = Vec::new();
    let mut counts = Vec::new();
    let mut last = None;
    for _ in 0..21 {
        let start = Instant::now();
        let read = service.read_board_state(board).unwrap();
        times.push(start.elapsed().as_secs_f64() * 1e3);
        counts.push(read.1);
        last = Some(read);
    }
    let (first, first_requests) = (times[0], counts[0]);
    let mut later = times.split_off(1);
    later.sort_by(f64::total_cmp);
    println!(
        "NATIVE state read, {label}: first read {first:.2} ms with {first_requests} worker request(s); 20 later reads with {} request(s) each, median {:.2} ms, largest {:.2} ms",
        counts[20], later[10], later[19]
    );
    let (listing, requests) = last.unwrap();
    assistant::board_state::compose(&listing, &[], &assistant::iso_now(), 0., requests).text
}

#[test]
#[ignore = "starts the real Python board worker; admitted by METACLAW_BOARD_NATIVE_* variables"]
fn board_native_first_requests_after_a_start_and_the_state_read_time() {
    let _serial = serial();
    // 1. A tick, then hello as soon as possible: how long each takes.
    let mut a = service("hello");
    let start = Instant::now();
    a.poll_assistant();
    let tick = start.elapsed().as_secs_f64();
    assert!(a.test_starting());
    let asked = Instant::now();
    let listed = a.available();
    let hello = asked.elapsed().as_secs_f64();
    // UX-013: the hello only glances at the background start; hellos list the
    // worker once it has greeted.
    let deadline = Instant::now() + Duration::from_secs(60);
    while !a.available() {
        assert!(Instant::now() < deadline, "the started worker was never listed");
        std::thread::sleep(Duration::from_millis(20));
    }
    let again = Instant::now();
    assert!(a.available(), "a later hello finds the worker");
    println!(
        "NATIVE first tick {tick:.4} s; first hello right after it: board listed {listed} after {hello:.3} s; next hello {:.4} s",
        again.elapsed().as_secs_f64()
    );
    assert!(hello < 3.5, "hello is bounded by its wait");
    assert!(a.close());

    // 2. A tick, then the upload as the very first request.
    let mut b = service("upload");
    b.poll_assistant();
    let (board, seconds) = upload(&mut b);
    println!("NATIVE first upload right after the first tick: HTTP 200 in {seconds:.3} s");

    // 3. The state read: no revision, one accepted edit, two accepted edits.
    let _note = time_state(&mut b, &board, "board as opened");
    let (candidate, revision) = plan_and_accept(
        &mut b,
        &board,
        json!({"tool":"plan_impedance_target","arguments":{"target_ohm":50},
            "selection":{"kind":"net","id":"NetJ2_9","layer":"B.Cu"}}),
    );
    let note = time_state(&mut b, &board, "one accepted edit");
    assert!(
        note.contains(&format!(
            "candidate {candidate} was ACCEPTED as {revision}. It is the head."
        )),
        "{note}"
    );
    let (candidate, revision) = plan_and_accept(
        &mut b,
        &board,
        json!({"tool":"plan_mounting_holes_per_edge","arguments":{"hole":"M3"}}),
    );
    let note = time_state(&mut b, &board, "two accepted edits");
    assert!(
        note.contains(&format!(
            "candidate {candidate} was ACCEPTED as {revision}. It is the head."
        )),
        "{note}"
    );
    println!("NATIVE note with two accepted edits:\n{note}");
    assert!(b.close());
}

fn chat(service: &mut Service, board: &str, claude: &ClaudeCode, body: Value) -> Value {
    let choice = || ModelChoice {
        claude: Some(claude.clone()),
        ..ModelChoice::saved(Ok(None))
    };
    let sent = Instant::now();
    let reply = service.assistant_request(
        "POST",
        &format!("{PREFIX}boards/{board}/assistant"),
        "application/json",
        &serde_json::to_vec(&body).unwrap(),
        choice(),
        false,
        ORIGIN,
    );
    assert_eq!(
        reply.status,
        202,
        "{}",
        String::from_utf8_lossy(&reply.body)
    );
    let id = serde_json::from_slice::<Value>(&reply.body).unwrap()["id"]
        .as_str()
        .unwrap()
        .to_owned();
    loop {
        service.poll_assistant();
        let reply = service.assistant_request(
            "GET",
            &format!("{PREFIX}boards/{board}/assistant/jobs/{id}"),
            "",
            b"",
            ModelChoice::saved(Ok(None)),
            false,
            ORIGIN,
        );
        let job: Value = serde_json::from_slice(&reply.body).unwrap();
        if ["completed", "failed", "cancelled"].contains(&job["state"].as_str().unwrap()) {
            println!(
                "NATIVE turn: state {}, send to answer {:.2} s, job timing {}, counts {}, answer source {}",
                job["state"],
                sent.elapsed().as_secs_f64(),
                job["timing"],
                job["counts"],
                job["answer_source"]
            );
            return job;
        }
        assert!(sent.elapsed().as_secs() < 300, "{job}");
        std::thread::sleep(Duration::from_millis(20));
    }
}
fn answer(job: &Value) -> String {
    job["transcript"]
        .as_array()
        .unwrap()
        .iter()
        .rev()
        .find(|e| e["kind"] == "assistant")
        .and_then(|e| e["content"].as_str())
        .unwrap_or("")
        .to_owned()
}

#[test]
#[ignore = "real worker and one real model conversation through the named claude program"]
fn board_native_model_is_told_that_the_candidate_was_accepted() {
    let _serial = serial();
    let claude = ClaudeCode::probe(Program::new(variable("METACLAW_BOARD_NATIVE_CLAUDE")));
    assert!(claude.available, "{}", claude.reason);
    let mut service = service("chat");
    service.poll_assistant();
    let (board, _) = upload(&mut service);
    let selection = json!({"selection":{"kind":"net","id":"NetJ2_9","layer":"B.Cu"}});
    let first_text = "modify it to 50 ohm, or as close as possible";
    let first = chat(
        &mut service,
        &board,
        &claude,
        json!({"messages":[{"role":"user","content":first_text}],"context":selection,
            "model":"claude-opus-5-5"}),
    );
    assert_eq!(first["state"], "completed", "{first}");
    let candidate = first["candidate_ids"][0].as_str().unwrap().to_owned();
    let summary = answer(&first);
    // The user presses Accept in the page.
    let accepted = post(
        &mut service,
        &format!("{PREFIX}boards/{board}/edit-accept"),
        json!({"candidate":candidate}),
    );
    let revision = accepted["revision"]["id"].as_str().unwrap().to_owned();
    println!("NATIVE accepted {candidate} as {revision} (by the test, standing in for the page)");
    let mut history = vec![
        json!({"role":"user","content":first_text}),
        json!({"role":"assistant","content":summary}),
    ];
    for (index, question) in [
        "add M2 holes in the four corners",
        "is the 50 ohm candidate still waiting for my review?",
    ]
    .into_iter()
    .enumerate()
    {
        history.push(json!({"role":"user","content":question}));
        let job = chat(
            &mut service,
            &board,
            &claude,
            json!({"messages":history,"context":selection,"model":"claude-opus-5-5"}),
        );
        assert_eq!(job["state"], "completed", "{job}");
        let text = answer(&job);
        println!(
            "NATIVE question: {question}\nNATIVE board_state: seconds {}, worker requests {}, candidates {}\nNATIVE reply: {text}",
            job["board_state"]["seconds"],
            job["board_state"]["worker_requests"],
            job["board_state"]["candidates"]
        );
        assert_eq!(job["counts"]["model_calls"], 1, "no model step was added");
        assert_eq!(job["candidate_ids"], json!([]), "nothing was planned");
        assert_eq!(job["edits_accepted_by_assistant"], 0);
        assert_eq!(
            job["board_state"]["candidates"][0]["state"], "accepted",
            "{}",
            job["board_state"]
        );
        // The sentence that drew "is still waiting for your review" before the fix.
        assert!(
            index != 0 || !text.to_lowercase().contains("still waiting"),
            "the reply says the accepted candidate is still waiting: {text}"
        );
        history.push(json!({"role":"assistant","content":text}));
    }
    // The second question asks about the state itself: the reply names the revision.
    assert!(
        history.last().unwrap()["content"]
            .as_str()
            .unwrap()
            .contains(&revision),
        "{}",
        history.last().unwrap()
    );
    assert!(service.close());
}

#[test]
#[ignore = "real worker and real model: the plain edit sentence on three fresh boards"]
fn board_native_plain_edit_turn_still_takes_one_model_step() {
    let _serial = serial();
    let claude = ClaudeCode::probe(Program::new(variable("METACLAW_BOARD_NATIVE_CLAUDE")));
    assert!(claude.available, "{}", claude.reason);
    let mut service = service("one-step");
    service.poll_assistant();
    let mut steps = Vec::new();
    for _ in 0..3 {
        let (board, _) = upload(&mut service);
        let job = chat(
            &mut service,
            &board,
            &claude,
            json!({"messages":[{"role":"user","content":"modify it to 50 ohm, or as close as possible"}],
                "context":{"selection":{"kind":"net","id":"NetJ2_9","layer":"B.Cu"}},
                "model":"claude-opus-5-5"}),
        );
        assert_eq!(job["state"], "completed", "{job}");
        let call = job["transcript"]
            .as_array()
            .unwrap()
            .iter()
            .find(|e| e["kind"] == "tool_call")
            .cloned()
            .unwrap_or(Value::Null);
        println!(
            "NATIVE plain edit: model calls {}, tool {}, finish {}, answer source {}, system bytes {}",
            job["counts"]["model_calls"],
            call["tool"],
            call["finish"],
            job["answer_source"],
            job["system_prompt_bytes"]
        );
        steps.push(job["counts"]["model_calls"].as_u64().unwrap());
    }
    assert_eq!(steps, [1, 1, 1], "a plain edit ends with the tool summary");
    assert!(service.close());
}

#[test]
#[ignore = "real worker: prints the board context the model reads for the demo selection"]
fn board_native_prints_the_worker_context_for_the_demo_selection() {
    let _serial = serial();
    let mut service = service("context");
    service.poll_assistant();
    let (board, _) = upload(&mut service);
    let tools = post(
        &mut service,
        &format!("{PREFIX}boards/{board}/assistant-tools"),
        json!({"selection":{"kind":"net","id":"NetJ2_9","layer":"B.Cu"},"features":["finish"]}),
    );
    println!(
        "NATIVE context text:\n{}\nNATIVE guidance bytes {}, features {}",
        tools["context"]["text"].as_str().unwrap(),
        tools["guidance_text"].as_str().unwrap().len(),
        tools["features"]
    );
    assert!(service.close());
}

#[test]
#[ignore = "real worker; ticks for 65 s (past the 60 s startup bound) before the first hello and upload"]
fn board_native_first_hello_and_upload_a_minute_after_the_start() {
    let _serial = serial();
    let mut service = service("late");
    let begun = Instant::now();
    service.poll_assistant();
    assert!(service.starting());
    // The serve loop: a tick every 20 ms, no request at all.
    let mut longest_tick = 0f64;
    while begun.elapsed() < Duration::from_secs(65) {
        let tick = Instant::now();
        service.poll_assistant();
        longest_tick = longest_tick.max(tick.elapsed().as_secs_f64());
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(service.starting(), "the first caller finishes the start");
    let after = begun.elapsed().as_secs_f64();
    let asked = Instant::now();
    let listed = service.available();
    let hello = asked.elapsed().as_secs_f64();
    println!(
        "NATIVE first hello {after:.1} s after the start (longest tick in between {:.2} ms): board listed {listed} in {:.2} ms, greeting read and capabilities exchange included",
        longest_tick * 1e3,
        hello * 1e3
    );
    assert!(!service.starting());
    // WEB-044 (N2): the failure message names the board service.
    assert!(
        listed,
        "the first hello after more than the startup bound lists the board service"
    );
    let (_board, seconds) = upload(&mut service);
    println!("NATIVE first upload after that hello: HTTP 200 in {seconds:.3} s");
    assert!(service.close());
}
