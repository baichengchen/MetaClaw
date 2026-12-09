//! The one assistant contract of the studio (WEB-042): every assistant surface
//! proposes, and only the user accepts.
//!
//! Two back ends answer the studio today: the board assistant jobs
//! (`board_service/assistant.rs`, checked candidates on the board service) and
//! the design-edit assistant (`studio_service/antenna_assistant.rs`, validated
//! edit proposals for the page's draft). Both state and enforce the same
//! contract through this module:
//!
//! - a reply carries `edits_accepted_by_assistant: 0` and the contract block
//!   of `contract`;
//! - a tool or operation that would accept, apply or revert an edit is never
//!   admitted to an assistant's tool surface (`refuse_tool`);
//! - a request that asks the assistant to accept or apply its own proposal is
//!   refused before any model call (`refuse_request`);
//! - a reply that claims an accepted or applied edit is refused before it is
//!   stored (`verify`).
//!
//! Nothing here calls a model, a worker or a solver, and nothing is logged.
use serde_json::{Value, json};

/// The contract both surfaces state in their capabilities and replies.
pub(crate) const CONTRACT: &str = "metahz.assistant-proposal/1";
/// The number of edits an assistant has accepted. It is a constant: no code
/// path of either surface accepts an edit.
pub(crate) const EDITS_ACCEPTED_BY_ASSISTANT: u64 = 0;
/// The reply key that carries `EDITS_ACCEPTED_BY_ASSISTANT`.
pub(crate) const ACCEPTED_KEY: &str = "edits_accepted_by_assistant";
/// The reply key that carries the contract block.
pub(crate) const CONTRACT_KEY: &str = "proposal_contract";

/// An assistant surface of the studio.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Surface {
    /// Board assistant jobs: proposals are checked candidates held by the
    /// board service; the page's Accept calls the worker's `edit-accept`.
    Board,
    /// Design edits (circuit, transmitter, unit cell, antenna draft):
    /// proposals are validated edit lists; the page's draft owner applies one.
    Design,
}
impl Surface {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Board => "board",
            Self::Design => "design",
        }
    }
    /// What a proposal of this surface is.
    pub(crate) fn proposal(self) -> &'static str {
        match self {
            Self::Board => "checked candidate",
            Self::Design => "validated edit list",
        }
    }
    /// Who turns a proposal into a change, and how.
    pub(crate) fn accepted_by(self) -> &'static str {
        match self {
            Self::Board => "the user's Accept in the page, which calls the board service's edit-accept",
            Self::Design => "the user's Accept in the page, whose draft owner applies the edit",
        }
    }
}

/// The contract block of a surface, the same shape for both.
pub(crate) fn contract(surface: Surface) -> Value {
    json!({"schema":CONTRACT,"surface":surface.name(),"read_only":true,
        "proposal":surface.proposal(),"accepted_by":surface.accepted_by(),
        ACCEPTED_KEY:EDITS_ACCEPTED_BY_ASSISTANT,"assistant_accepts_edits":false})
}

/// Writes the contract into a capabilities reply, a job view or a request
/// record. An object only; anything else is left as it is.
pub(crate) fn stamp(view: &mut Value, surface: Surface) {
    if let Some(object) = view.as_object_mut() {
        object.insert(ACCEPTED_KEY.into(), json!(EDITS_ACCEPTED_BY_ASSISTANT));
        object.insert(CONTRACT_KEY.into(), contract(surface));
    }
}

/// Lower-case words of a tool, operation or key name (`edit-accept`,
/// `applyEdit`, `auto_apply` give `edit accept`, `apply edit`, `auto apply`).
fn words(name: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut current = String::new();
    let mut previous_lower = false;
    for c in name.chars() {
        if !c.is_ascii_alphanumeric() {
            if !current.is_empty() {
                out.push(std::mem::take(&mut current));
            }
            previous_lower = false;
            continue;
        }
        if c.is_ascii_uppercase() && previous_lower && !current.is_empty() {
            out.push(std::mem::take(&mut current));
        }
        previous_lower = c.is_ascii_lowercase() || c.is_ascii_digit();
        current.push(c.to_ascii_lowercase());
    }
    if !current.is_empty() {
        out.push(current);
    }
    out
}

/// Words that name a change of stored state made on the user's behalf.
const MUTATING_WORDS: [&str; 8] = [
    "accept", "accepts", "accepted", "apply", "applies", "applied", "revert", "commit",
];

/// True when a tool or operation name says it accepts, applies, reverts or
/// commits an edit.
pub(crate) fn names_direct_mutation(name: &str) -> bool {
    words(name)
        .iter()
        .any(|word| MUTATING_WORDS.contains(&word.as_str()))
}

/// Refuses a tool of an assistant's tool surface that would change stored
/// state without the user: by its name, or by its own `accepts_edits` /
/// `applies_edits` mark.
pub(crate) fn refuse_tool(surface: Surface, name: &str, tool: &Value) -> Result<(), String> {
    if names_direct_mutation(name)
        || tool["accepts_edits"] == true
        || tool["applies_edits"] == true
    {
        return Err(format!(
            "tool {name} would accept or apply an edit; the {} assistant only proposes and the user accepts",
            surface.name()
        ));
    }
    Ok(())
}

/// Request keys that ask the assistant to accept or apply its own proposal.
/// They are refused whatever their value: a request never carries them.
const DIRECT_MUTATION_KEYS: [&str; 10] = [
    "accept",
    "auto_accept",
    "accept_edit",
    "accept_edits",
    "apply",
    "auto_apply",
    "apply_edit",
    "apply_edits",
    "applied_by_assistant",
    ACCEPTED_KEY,
];

/// Refuses a submission (or the context object inside it) that asks the
/// assistant to accept or apply an edit. Looks at the object's own keys and
/// at the keys of its `editing` and `options` objects; conversation text and
/// catalog content are not read.
pub(crate) fn refuse_request(surface: Surface, value: &Value) -> Result<(), String> {
    let own = value.as_object();
    let nested = ["editing", "options"]
        .into_iter()
        .filter_map(|key| value.get(key).and_then(Value::as_object));
    for object in own.into_iter().chain(nested) {
        if let Some(key) = DIRECT_MUTATION_KEYS
            .iter()
            .find(|key| object.contains_key(**key))
        {
            return Err(format!(
                "Assistant request field {key} is refused: the {} assistant only proposes an edit, and the user accepts it in the page",
                surface.name()
            ));
        }
    }
    Ok(())
}

/// Checks a reply before it is stored or sent: its accepted count, when it
/// states one, is zero, and a proposal inside it does not claim to have been
/// accepted or applied.
pub(crate) fn verify(surface: Surface, view: &Value) -> Result<(), String> {
    let refused = |what: &str| -> Result<(), String> {
        Err(format!(
            "the {} assistant reply claims {what}; an assistant never accepts or applies an edit",
            surface.name()
        ))
    };
    if view
        .get(ACCEPTED_KEY)
        .is_some_and(|count| *count != json!(EDITS_ACCEPTED_BY_ASSISTANT))
    {
        return refused("accepted edits");
    }
    for key in ["edit", "proposal"] {
        let Some(proposal) = view.get(key).and_then(Value::as_object) else {
            continue;
        };
        for claim in ["accepted", "applied", "accepted_by_assistant", "applied_by_assistant"] {
            if proposal.get(claim).is_some_and(|v| *v == json!(true)) {
                return refused("an accepted or applied proposal");
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_surfaces_state_the_same_contract_with_zero_accepted_edits() {
        let (board, design) = (contract(Surface::Board), contract(Surface::Design));
        for block in [&board, &design] {
            assert_eq!(block["schema"], CONTRACT);
            assert_eq!(block["read_only"], true);
            assert_eq!(block[ACCEPTED_KEY], 0);
            assert_eq!(block["assistant_accepts_edits"], false);
            assert!(block["accepted_by"].as_str().unwrap().starts_with("the user's Accept"));
        }
        let keys = |v: &Value| v.as_object().unwrap().keys().cloned().collect::<Vec<_>>();
        assert_eq!(keys(&board), keys(&design));
        assert_eq!(board["surface"], "board");
        assert_eq!(design["surface"], "design");
    }

    #[test]
    fn stamp_writes_zero_and_overwrites_a_wrong_count() {
        for surface in [Surface::Board, Surface::Design] {
            let mut view = json!({"id":"a","edits_accepted_by_assistant":3});
            stamp(&mut view, surface);
            assert_eq!(view[ACCEPTED_KEY], 0);
            assert_eq!(view[CONTRACT_KEY], contract(surface));
            assert_eq!(view["id"], "a");
            assert!(verify(surface, &view).is_ok());
        }
        let mut text = json!("not an object");
        stamp(&mut text, Surface::Board);
        assert_eq!(text, json!("not an object"));
    }

    #[test]
    fn mutating_names_are_recognised_by_word_not_by_substring() {
        for name in [
            "edit-accept", "edit_accept", "accept", "acceptCandidate", "apply_edit", "applyEdit",
            "auto.apply", "revision-revert", "commit_revision", "ACCEPT",
        ] {
            assert!(names_direct_mutation(name), "{name}");
        }
        // Read and planning tools, including names that only contain the letters.
        for name in [
            "edit-plan", "edit-check", "plan_track_width", "list_revisions", "describe_part",
            "acceptance_criteria", "applicable_rules", "reply", "committed_revisions",
        ] {
            assert!(!names_direct_mutation(name), "{name}");
        }
    }

    #[test]
    fn a_tool_that_accepts_or_applies_is_refused_on_both_surfaces() {
        for surface in [Surface::Board, Surface::Design] {
            assert!(refuse_tool(surface, "edit-plan", &json!({"name":"edit-plan"})).is_ok());
            for (name, tool) in [
                ("edit-accept", json!({})),
                ("apply_edit", json!({})),
                ("revision-revert", json!({})),
                ("plan_width", json!({"accepts_edits":true})),
                ("plan_width", json!({"applies_edits":true})),
            ] {
                let error = refuse_tool(surface, name, &tool).unwrap_err();
                assert!(error.contains("only proposes"), "{error}");
                assert!(error.contains(surface.name()), "{error}");
            }
        }
    }

    #[test]
    fn a_request_that_asks_for_acceptance_is_refused_on_both_surfaces() {
        for surface in [Surface::Board, Surface::Design] {
            assert!(refuse_request(surface, &json!({"messages":[],"context":{}})).is_ok());
            assert!(refuse_request(surface, &json!({"editing":{"schema":"metahz.design-edit/1"}})).is_ok());
            // Conversation text may say anything; only request fields are read.
            assert!(refuse_request(surface, &json!({"messages":[{"role":"user","content":"accept it"}]})).is_ok());
            for request in [
                json!({"accept":true}),
                json!({"accept":false}),
                json!({"auto_apply":true}),
                json!({"apply_edits":[]}),
                json!({"edits_accepted_by_assistant":1}),
                json!({"editing":{"auto_accept":true}}),
                json!({"options":{"apply":true}}),
            ] {
                let error = refuse_request(surface, &request).unwrap_err();
                assert!(error.contains("is refused"), "{error}");
                assert!(error.contains("the user accepts it"), "{error}");
            }
        }
    }

    #[test]
    fn a_reply_that_claims_an_accepted_edit_is_refused_on_both_surfaces() {
        for surface in [Surface::Board, Surface::Design] {
            assert!(verify(surface, &json!({"edit":null,"reply":"text"})).is_ok());
            assert!(verify(surface, &json!({"edit":{"operations":[]},"edits_accepted_by_assistant":0})).is_ok());
            for view in [
                json!({"edits_accepted_by_assistant":1}),
                json!({"edits_accepted_by_assistant":"0"}),
                json!({"edit":{"applied":true}}),
                json!({"edit":{"accepted":true}}),
                json!({"proposal":{"applied_by_assistant":true}}),
            ] {
                assert!(verify(surface, &view).is_err(), "{view}");
            }
        }
    }
}
