//! Board state note tests: what the model is told about accepted, stale and
//! unaccepted candidates, read through the stub worker's `revisions` and
//! `revision` routes, and that the read adds no model step and accepts nothing.
use super::board_state::{self, Known, Listing};
use super::tests::{
    BOARD, MODEL, ModelStub, ORIGIN, REPLY_FORMAT_TEXT, SYSTEM_PROMPT, Worker, accepted, ask,
    finishing_step, impedance, run, saved, say, serial, submit,
};
use super::*;
use crate::board_service::Service;

fn opened() -> Value {
    json!({"id":"r0000","parent":null,"created_at":"2026-11-13T00:00:00+00:00","operation":"open",
        "summary":"Opened board (never modified)","objects_changed":0,"head":true})
}
fn row(id: &str, parent: &str, operation: &str) -> Value {
    json!({"id":id,"parent":parent,"created_at":"2026-11-13T00:00:01+00:00","operation":operation,
        "summary":"stub","objects_changed":8,"head":false})
}
fn record(id: &str, parent: &str, candidate: Value) -> Value {
    json!({"schema":"metaclaw.board-revision/1","id":id,"parent":parent,"operation":"impedance_target",
        "candidate":candidate,"summary":"stub"})
}
/// One whole chat turn: submit, then tick until the job ends.
fn turn(service: &mut Service, url: &str, body: Value) -> Value {
    let id = submit(service, url, body);
    run(service, &id)
}
fn system_of(model: &ModelStub, chat: usize) -> String {
    model.chat(chat)["messages"][0]["content"]
        .as_str()
        .unwrap()
        .to_owned()
}
/// The system text with `note` as its last section.
fn system_with(note: &str) -> String {
    format!("{SYSTEM_PROMPT}\n\n{REPLY_FORMAT_TEXT}\n\n{note}")
}
const CLOSING: &str = "A new plan starts from the head revision. You never accept an edit: only the user's Accept button in the page does.";
fn head_lines(at: &str, head: &str) -> String {
    format!(
        "BOARD STATE NOW\nRead from the board service at {at} for this message. It is newer than every earlier message and tool result in this conversation: where an earlier message says a candidate is not applied or is waiting for review, this note decides.\nHead revision: {head}."
    )
}

#[test]
fn board_assistant_tells_the_model_that_an_earlier_candidate_was_accepted() {
    let _serial = serial();
    let worker = Worker::finishing();
    worker.revisions(json!({"head":"r0000","revisions":[opened()]}), json!({}));
    let model = ModelStub::start(vec![
        finishing_step("plan_impedance_target", impedance("NetJ2_9"), json!(true)),
        say("M2 holes are not offered."),
    ]);
    let mut service = Service::new(Some(worker.config()));
    let first = turn(
        &mut service,
        &model.url,
        ask("modify it to 50 ohm, or as close as possible"),
    );
    assert_eq!(first["state"], "completed", "{first}");
    assert_eq!(first["candidate_ids"], json!(["cand-1"]));
    // Nothing accepted yet: one worker request, and the note says so.
    let state = &first["board_state"];
    assert_eq!(state["available"], true);
    assert_eq!(state["head"], "r0000");
    assert_eq!(state["accepted_revisions"], 0);
    assert_eq!(state["worker_requests"], 1);
    assert_eq!(state["candidates"], json!([]));
    assert_eq!(state["discards_known"], false);
    let at = state["read_at"].as_str().unwrap();
    let note = format!(
        "{} No edit has been accepted: the board is as it was opened.\n{CLOSING}",
        head_lines(at, "r0000")
    );
    assert_eq!(state["note"], note);
    assert_eq!(system_of(&model, 0), system_with(&note));
    assert_eq!(first["system_prompt_bytes"], system_with(&note).len());

    // The user presses Accept in the page: the worker now has r0001 from cand-1.
    let mut accepted_row = row("r0001", "r0000", "impedance_target");
    accepted_row["head"] = json!(true);
    let mut root = opened();
    root["head"] = json!(false);
    worker.revisions(
        json!({"head":"r0001","revisions":[root, accepted_row]}),
        json!({"r0001":record("r0001","r0000",json!("cand-1"))}),
    );
    let summary = first["transcript"][3]["content"].as_str().unwrap();
    assert!(summary.contains("Nothing is applied until you press Accept"));
    let second = turn(
        &mut service,
        &model.url,
        json!({"messages":[
                {"role":"user","content":"modify it to 50 ohm, or as close as possible"},
                {"role":"assistant","content":summary},
                {"role":"user","content":"add M2 holes in the four corners"}],
                "context":{"selection":{"kind":"net","id":"NetJ2_9","layer":"B.Cu"}}}),
    );
    assert_eq!(second["state"], "completed", "{second}");
    let state = &second["board_state"];
    let at = state["read_at"].as_str().unwrap();
    let note = format!(
        "{} 1 edit(s) were accepted by the user in the page since the board was opened (r0000). Oldest first:\n- r0001 (made from r0000), impedance_target: candidate cand-1 was ACCEPTED as r0001. It is the head.\nCandidates planned in earlier turns of this browser's chat on this board:\n- cand-1 (plan_impedance_target): ACCEPTED by the user as r0001. It is not waiting for review.\n{CLOSING}",
        head_lines(at, "r0001")
    );
    assert_eq!(state["note"], note);
    // The model read exactly that, after the worker's text, in its one step.
    assert_eq!(system_of(&model, 1), system_with(&note));
    assert_eq!(model.chat_count(), 2, "one model step per turn");
    assert_eq!(
        second["counts"],
        json!({"tool_calls":0,"model_calls":1,"refused_tool_call_rounds":0})
    );
    assert_eq!(state["head"], "r0001");
    assert_eq!(state["worker_requests"], 2);
    assert_eq!(
        state["revisions"],
        json!([{"id":"r0001","parent":"r0000","operation":"impedance_target","candidate":"cand-1","head":true,"in_head":true}])
    );
    assert_eq!(
        state["candidates"],
        json!([{"id":"cand-1","tool":"plan_impedance_target","base":"r0000","state":"accepted","revision":"r0001"}])
    );
    // The read is timed, stated beside the job's own clock, and is not a transcript entry.
    let seconds = state["seconds"].as_f64().unwrap();
    assert!((0. ..5.).contains(&seconds), "{seconds}");
    assert_eq!(second["timing"]["board_state_seconds"], state["seconds"]);
    assert!(
        second["transcript"]
            .as_array()
            .unwrap()
            .iter()
            .all(|e| ["user", "assistant"].contains(&e["kind"].as_str().unwrap()))
    );
    // Read-only worker routes, and only when a job starts; nothing was accepted.
    assert_eq!(
        worker.state_requests(),
        [
            json!({"route":"revisions","board":BOARD}),
            json!({"route":"revisions","board":BOARD}),
            json!({"route":"revision","board":BOARD,"request":{"revision":"r0001"}})
        ]
    );
    assert_eq!(worker.calls().len(), 1, "the plan of the first turn only");
    assert_eq!(second["edits_accepted_by_assistant"], 0);
    assert_eq!(second["board_file_written_by_assistant"], false);
    assert!(service.close());
}

#[test]
fn board_assistant_state_note_tells_stale_unaccepted_and_undone_apart_per_browser_owner() {
    let _serial = serial();
    let worker = Worker::finishing();
    worker.revisions(json!({"head":"r0000","revisions":[opened()]}), json!({}));
    let model = ModelStub::start(vec![
        finishing_step("plan_impedance_target", impedance("NetJ2_9"), json!(true)),
        finishing_step(
            "plan_mounting_holes_per_edge",
            json!({"hole":"M3"}),
            json!(true),
        ),
        say("third"),
        say("fourth"),
        say("other owner"),
    ]);
    let mut service = Service::new(Some(worker.config()));
    let first = turn(&mut service, &model.url, ask("50 ohm"));
    assert_eq!(first["candidate_ids"], json!(["cand-1"]));
    // Second turn: cand-1 is neither accepted nor stale. The worker cannot
    // say whether the page still shows it, and the note does not pretend to.
    let second = turn(&mut service, &model.url, ask("M3 holes on each edge"));
    assert_eq!(second["candidate_ids"], json!(["cand-2"]));
    let note = second["board_state"]["note"].as_str().unwrap();
    assert!(
        note.contains("\n- cand-1 (plan_impedance_target): not accepted so far. It may still be open for review in the page, or the user may have discarded it; the board service is not told about a discard."),
        "{note}"
    );
    assert_eq!(
        second["board_state"]["candidates"][0]["state"],
        "not_accepted"
    );

    // The user accepts the hole candidate: cand-1 was planned from r0000 and is stale.
    let root = || {
        let mut root = opened();
        root["head"] = json!(false);
        root
    };
    worker.revisions(
        json!({"head":"r0001","revisions":[root(), row("r0001","r0000","mounting_holes_per_edge")]}),
        json!({"r0001":record("r0001","r0000",json!("cand-2"))}),
    );
    let third = turn(&mut service, &model.url, ask("what now?"));
    let note = third["board_state"]["note"].as_str().unwrap();
    assert!(
        note.contains("\n- cand-1 (plan_impedance_target): not accepted. It was planned from r0000 and the head is now r0001, so it can no longer be accepted as planned; it would have to be planned again."),
        "{note}"
    );
    assert!(
        note.contains("\n- cand-2 (plan_mounting_holes_per_edge): ACCEPTED by the user as r0001. It is not waiting for review."),
        "{note}"
    );
    assert_eq!(
        third["board_state"]["candidates"],
        json!([{"id":"cand-1","tool":"plan_impedance_target","base":"r0000","state":"not_accepted_stale","revision":null},
            {"id":"cand-2","tool":"plan_mounting_holes_per_edge","base":"r0000","state":"accepted","revision":"r0001"}])
    );

    // The user presses Undo: the head is the opened board again and r0001 is not in it.
    worker.revisions(
        json!({"head":"r0000","revisions":[opened(), row("r0001","r0000","mounting_holes_per_edge")]}),
        json!({"r0001":record("r0001","r0000",json!("cand-2"))}),
    );
    let fourth = turn(&mut service, &model.url, ask("and now?"));
    let note = fourth["board_state"]["note"].as_str().unwrap();
    assert!(
        note.contains("\nHead revision: r0000. 1 edit(s) were accepted"),
        "{note}"
    );
    assert!(
        note.contains("\n- r0001 (made from r0000), mounting_holes_per_edge: candidate cand-2 was ACCEPTED as r0001. It is NOT part of the head board (the head was moved by Undo or Restore)."),
        "{note}"
    );
    assert_eq!(fourth["board_state"]["revisions"][0]["in_head"], false);
    assert_eq!(system_of(&model, 3), system_with(note));

    // Another browser owner's chat sees the revisions but none of these candidates.
    let reply = service.assistant_request(
        "POST",
        &format!("/api/board/boards/{BOARD}/assistant"),
        "application/json",
        &serde_json::to_vec(&ask("hello")).unwrap(),
        saved(&model.url),
        false,
        "http://127.0.0.1:2",
    );
    let id = accepted(reply);
    let start = Instant::now();
    let other = loop {
        service.poll_assistant();
        let reply = service.assistant_request(
            "GET",
            &format!("/api/board/boards/{BOARD}/assistant/jobs/{id}"),
            "",
            b"",
            saved(&model.url),
            false,
            "http://127.0.0.1:2",
        );
        let value: Value = serde_json::from_slice(&reply.body).unwrap();
        if value["state"] == "completed" {
            break value;
        }
        assert!(start.elapsed().as_secs() < 60, "{value}");
        thread::sleep(std::time::Duration::from_millis(2));
    };
    assert_ne!(ORIGIN, "http://127.0.0.1:2");
    assert_eq!(other["board_state"]["candidates"], json!([]));
    let note = other["board_state"]["note"].as_str().unwrap();
    assert!(
        !note.contains("Candidates planned in earlier turns"),
        "{note}"
    );
    assert!(
        note.contains("candidate cand-2 was ACCEPTED as r0001"),
        "{note}"
    );
    assert_eq!(other["answered_by"], MODEL);
    assert!(service.close());
}

#[test]
fn board_assistant_state_read_uses_the_listing_candidate_and_survives_a_bad_reply() {
    let _serial = serial();
    // A worker whose listing names each revision's candidate needs no record read.
    let worker = Worker::finishing();
    let mut listed = row("r0001", "r0000", "impedance_target");
    listed["candidate"] = json!("cand-9");
    listed["head"] = json!(true);
    worker.revisions(
        json!({"head":"r0001","revisions":[opened(), listed]}),
        json!({}),
    );
    let model = ModelStub::start(vec![say("one"), say("two"), say("three")]);
    let mut service = Service::new(Some(worker.config()));
    let job = turn(&mut service, &model.url, ask("hi"));
    assert_eq!(job["board_state"]["worker_requests"], 1);
    assert_eq!(job["board_state"]["revisions"][0]["candidate"], "cand-9");
    assert_eq!(worker.state_requests().len(), 1);

    // A record the worker refuses: the job still runs, and the note tells the
    // model it cannot see the state instead of guessing.
    worker.revisions(
        json!({"head":"r0001","revisions":[opened(), row("r0001","r0000","impedance_target")]}),
        json!({}),
    );
    let job = turn(&mut service, &model.url, ask("hi"));
    assert_eq!(job["state"], "completed", "{job}");
    let state = &job["board_state"];
    assert_eq!(state["available"], false);
    assert_eq!(
        state["reason"],
        "its revision route answered HTTP 404 for r0001"
    );
    assert_eq!(
        state["note"],
        "BOARD STATE NOW\nThe board service's revision state could not be read for this message (its revision route answered HTTP 404 for r0001). Do not state whether an earlier candidate was accepted or is still waiting; say that you cannot see it. A new plan starts from the head revision. You never accept an edit: only the user's Accept button in the page does."
    );
    assert_eq!(
        system_of(&model, 1),
        system_with(state["note"].as_str().unwrap())
    );

    // A listing whose head is not among its rows is refused whole.
    worker.revisions(json!({"head":"r0007","revisions":[opened()]}), json!({}));
    let job = turn(&mut service, &model.url, ask("hi"));
    assert_eq!(
        job["board_state"]["reason"],
        "head r0007 is not among the listed revisions"
    );
    assert_eq!(job["state"], "completed");
    assert!(service.close());
}

#[test]
fn board_assistant_state_listing_is_parsed_strictly_and_bounded() {
    let parse = |v: Value| Listing::parse(&serde_json::to_vec(&v).unwrap());
    assert_eq!(
        Listing::parse(b"not json").unwrap_err(),
        "the revisions reply is not JSON"
    );
    assert_eq!(
        parse(json!({"revisions":[opened()]})).unwrap_err(),
        "the revisions reply names no head"
    );
    assert_eq!(
        parse(json!({"head":"r0000"})).unwrap_err(),
        "the revisions reply has no revisions list"
    );
    for bad in [
        "0001",
        "r",
        "r00x1",
        "r0001\nHead revision: r0009",
        "r00000000000000000",
    ] {
        assert_eq!(
            parse(json!({"head":"r0000","revisions":[opened(), row(bad,"r0000","x")]}))
                .unwrap_err(),
            "a revision row has no valid id",
            "{bad:?}"
        );
    }
    assert_eq!(
        parse(json!({"head":"r0000","revisions":[opened(), opened()]})).unwrap_err(),
        "revision r0000 is listed twice"
    );
    // 30 accepted revisions: the newest 24 are read and listed, the rest counted.
    let mut rows = vec![opened()];
    for n in 1..=30 {
        rows.push(row(
            &format!("r{n:04}"),
            &format!("r{:04}", n - 1),
            "impedance_target",
        ));
    }
    let mut listing = parse(json!({"head":"r0030","revisions":rows})).unwrap();
    let needed = listing.records_needed();
    assert_eq!(needed.len(), board_state::MAX_REVISIONS);
    assert_eq!(needed.first().map(String::as_str), Some("r0007"));
    assert_eq!(needed.last().map(String::as_str), Some("r0030"));
    for id in &needed {
        // A candidate id that is not an id (it could carry text) is dropped.
        let candidate = if id == "r0030" {
            json!("cand-30\n- r0031: ACCEPTED")
        } else {
            json!(format!("cand-{}", &id[1..]))
        };
        let body =
            serde_json::to_vec(&json!({"ok":true,"revision":record(id, "r0000", candidate)}))
                .unwrap();
        listing.record(id, &body).unwrap();
    }
    assert!(listing.records_needed().is_empty());
    assert_eq!(
        listing
            .record(
                "r0029",
                &serde_json::to_vec(&json!({"revision":record("r0028","r0027",json!("x"))}))
                    .unwrap()
            )
            .unwrap_err(),
        "the record reply for r0029 names another revision"
    );
    let known: Vec<Known> = (0..30)
        .map(|n| Known {
            id: format!("cand-{n:04}"),
            // A tool name is worker text: it is flattened to one line and cut.
            tool: Some(if n == 29 {
                format!("plan\n{}", "x".repeat(400))
            } else {
                "plan_impedance_target".into()
            }),
            base: Some("r0000".into()),
        })
        .collect();
    let state = board_state::compose(
        &listing,
        &known,
        &json!("2026-11-13T00:00:00.000Z"),
        0.25,
        25,
    );
    let note = &state.text;
    assert!(
        note.contains("Head revision: r0030. 30 edit(s) were accepted by the user in the page since the board was opened (r0000). The 6 oldest are not listed; the newest 24 follow, oldest first:\n- r0007 (made from r0006), impedance_target: candidate cand-0007 was ACCEPTED as r0007. It is part of the head board."),
        "{note}"
    );
    assert!(!note.contains("- r0006 "), "{note}");
    assert!(
        note.contains("\n- r0030 (made from r0029), impedance_target: accepted; its record names no candidate. It is the head."),
        "{note}"
    );
    assert!(!note.contains("r0031"), "{note}");
    assert_eq!(state.view["revisions"].as_array().unwrap().len(), 24);
    assert_eq!(
        state.view["candidates"].as_array().unwrap().len(),
        board_state::MAX_CANDIDATES
    );
    assert_eq!(state.view["candidates"][0]["id"], "cand-0006");
    // cand-0007 was accepted as r0007. cand-0006 matches no listed revision
    // and six older ones were not read: its state is said to be unknown.
    assert_eq!(state.view["candidates"][1]["state"], "accepted");
    assert_eq!(state.view["candidates"][1]["revision"], "r0007");
    assert_eq!(state.view["candidates"][0]["state"], "unknown");
    assert!(
        note.contains("\n- cand-0006 (plan_impedance_target): none of the listed revisions was made from it. The 6 oldest revisions were not read, so whether it was accepted is not known here."),
        "{note}"
    );
    assert!(
        note.contains(&format!(
            "\n- cand-0029 (plan {} [cut]): ACCEPTED by the user as r0029. It is not waiting for review.",
            "x".repeat(155)
        )),
        "{note}"
    );
    assert_eq!(note.lines().count(), 3 + 24 + 1 + 24 + 1, "{note}");
    assert_eq!(state.view["seconds"], 0.25);
    assert_eq!(state.view["worker_requests"], 25);
    let unread = board_state::unavailable("a\nb", &json!(null), 0.5);
    assert!(
        unread
            .text
            .contains("could not be read for this message (a b).")
    );
    assert_eq!(unread.view["available"], false);
}

#[test]
fn board_assistant_state_reads_a_revision_record_once_until_it_is_another_revision() {
    let _serial = serial();
    let worker = Worker::finishing();
    let listing = |created: &str| {
        let mut accepted = row("r0001", "r0000", "impedance_target");
        accepted["created_at"] = json!(created);
        json!({"head":"r0001","revisions":[opened(), accepted]})
    };
    worker.revisions(
        listing("2026-11-13T00:00:01+00:00"),
        json!({"r0001":record("r0001","r0000",json!("cand-1"))}),
    );
    let model = ModelStub::start(vec![say("one"), say("two"), say("three")]);
    let mut service = Service::new(Some(worker.config()));
    let first = turn(&mut service, &model.url, ask("hi"));
    assert_eq!(first["board_state"]["worker_requests"], 2);
    // The record of r0001 does not change: the next turn reads the listing only.
    let second = turn(&mut service, &model.url, ask("hi"));
    assert_eq!(second["board_state"]["worker_requests"], 1);
    assert_eq!(second["board_state"]["revisions"][0]["candidate"], "cand-1");
    assert_eq!(
        second["board_state"]["revisions"],
        first["board_state"]["revisions"]
    );
    // The same id with another creation time is another revision (the board
    // was removed and opened again): its record is read, not remembered.
    worker.revisions(
        listing("2026-11-13T00:09:00+00:00"),
        json!({"r0001":record("r0001","r0000",json!("cand-7"))}),
    );
    let third = turn(&mut service, &model.url, ask("hi"));
    assert_eq!(third["board_state"]["worker_requests"], 2);
    assert_eq!(third["board_state"]["revisions"][0]["candidate"], "cand-7");
    let note = third["board_state"]["note"].as_str().unwrap();
    assert!(note.contains("candidate cand-7 was ACCEPTED as r0001") && !note.contains("cand-1"));
    let routes: Vec<String> = worker
        .state_requests()
        .iter()
        .map(|r| r["route"].as_str().unwrap().to_owned())
        .collect();
    assert_eq!(
        routes,
        [
            "revisions",
            "revision",
            "revisions",
            "revisions",
            "revision"
        ]
    );
    assert!(service.close());
}
