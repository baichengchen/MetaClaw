//! The shared assistant contract on the board surface (WEB-042): the board
//! assistant only proposes. No model, worker or network is used here.
use super::tests::IMPEDANCE_SCHEMA;
use super::*;
use crate::assistant_core::{self, Surface as Contract};

const BOARD_ID: &str = "0123456789abcdef01234567";
const ORIGIN: &str = "http://127.0.0.1:1";

/// A one-tool surface body as the worker's `assistant-tools` reply writes it.
fn surface_body(tool: Value) -> Vec<u8> {
    let step = r#"{"anyOf":[{"x":1},{"y":2}]}"#;
    serde_json::to_vec(&json!({"tools":[tool],"step_schema_text":step,"guidance_text":"G",
        "catalog_text":"C","context":{"text":"B","selection":null}}))
    .unwrap()
}
fn tool(name: &str) -> Value {
    json!({"name":name,"description":"d","parameters_text":IMPEDANCE_SCHEMA})
}
fn submission(context: Value) -> Vec<u8> {
    serde_json::to_vec(&json!({"messages":[{"role":"user","content":"make it 50 ohm"}],"context":context}))
        .unwrap()
}
fn refusal(body: &[u8]) -> (u16, String) {
    let reply = Assistant::default()
        .prepare(BOARD_ID, body, ModelChoice::saved(Ok(None)), ORIGIN)
        .err()
        .expect("the submission must be refused");
    let value: Value = serde_json::from_slice(&reply.body).unwrap();
    (reply.status, value["error"].as_str().unwrap().to_owned())
}

#[test]
fn board_tool_surface_with_an_accepting_tool_is_refused_whole() {
    assert!(Surface::parse(&surface_body(tool("plan_impedance_target"))).is_ok());
    for name in ["edit-accept", "accept_candidate", "apply_edit", "revision-revert"] {
        let error = Surface::parse(&surface_body(tool(name))).unwrap_err();
        assert!(error.contains(name), "{error}");
        assert!(error.contains("only proposes"), "{error}");
    }
    for mark in ["accepts_edits", "applies_edits"] {
        let mut marked = tool("plan_impedance_target");
        marked[mark] = json!(true);
        let error = Surface::parse(&surface_body(marked)).unwrap_err();
        assert!(error.contains("would accept or apply an edit"), "{error}");
    }
}

#[test]
fn geometry_tool_surface_is_not_held_to_the_board_rule() {
    // A geometry draft's tools write draft revisions; that scope states
    // `tools_write_draft_revisions` and carries no board claim.
    assert!(Surface::parse_in(&surface_body(tool("apply_fillet")), &GEOMETRY).is_ok());
    assert!(Surface::parse_in(&surface_body(tool("apply_fillet")), &BOARD).is_err());
}

#[test]
fn board_submission_that_asks_for_acceptance_is_refused_before_any_model_call() {
    for context in [
        json!({"auto_accept":true}),
        json!({"apply":true}),
        json!({"accept_edit":"cand-1"}),
        json!({"edits_accepted_by_assistant":1}),
        json!({"options":{"auto_apply":true}}),
    ] {
        let (status, error) = refusal(&submission(context));
        assert_eq!(status, 400, "{error}");
        assert!(error.contains("is refused"), "{error}");
        assert!(error.contains("the board assistant only proposes"), "{error}");
    }
    // A field the submission does not have is refused by the struct itself.
    let body = serde_json::to_vec(&json!({"messages":[{"role":"user","content":"x"}],"accept":true}))
        .unwrap();
    let (status, error) = refusal(&body);
    assert_eq!(status, 400);
    assert!(error.contains("unknown field"), "{error}");
}

#[test]
fn board_views_carry_the_shared_contract_and_other_scopes_drop_it() {
    let mut view = json!({"schema":BOARD.job_schema,"board_id":BOARD_ID,"transcript":[],
        "board_file_written_by_assistant":false});
    assistant_core::stamp(&mut view, Contract::Board);
    BOARD.rekey(&mut view);
    assert_eq!(view["edits_accepted_by_assistant"], 0);
    assert_eq!(view["proposal_contract"], assistant_core::contract(Contract::Board));
    assert_eq!(view["proposal_contract"]["schema"], "metahz.assistant-proposal/1");
    assert!(assistant_core::verify(Contract::Board, &view).is_ok());
    // The geometry scope makes no board claim: both keys go with the others.
    GEOMETRY.rekey(&mut view);
    assert!(view.get("edits_accepted_by_assistant").is_none());
    assert!(view.get("proposal_contract").is_none());
    assert_eq!(view["tools_write_draft_revisions"], true);
}
