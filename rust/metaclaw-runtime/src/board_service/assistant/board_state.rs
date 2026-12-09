//! The board's revision state, read from the worker when an assistant job
//! starts and given to the model as one labelled factual note.
//!
//! The page sends a conversation and a selection; it does not say that the
//! user accepted a candidate after an earlier turn. The earlier turn's text
//! ("nothing is applied until you press Accept") then reads as current. The
//! host therefore asks the worker, through routes that already exist
//! (`revisions`, and `revision` for a record's candidate id), what the head
//! revision is and which candidate each revision was accepted from, and says
//! so in the system text of both providers. No model step is added.
//!
//! What the worker does not know is said as unknown: a discard is a page
//! action the worker is never told about, so a candidate with no revision is
//! reported as "not accepted", never as "discarded" or "pending".
//!
//! This module only composes text from worker replies; it reads no file,
//! calls no process and never accepts an edit.
use serde_json::{Value, json};
use std::collections::BTreeSet;

pub(in crate::board_service) const HEADING: &str = "BOARD STATE NOW";
/// The newest revisions whose records are read and listed; older ones are counted.
pub(in crate::board_service) const MAX_REVISIONS: usize = 24;
/// The newest candidates of earlier jobs that are listed.
pub(in crate::board_service) const MAX_CANDIDATES: usize = 24;
const MAX_FIELD_CHARS: usize = 160;
const ROOT: &str = "r0000";
const CLOSING: &str = "A new plan starts from the head revision. You never accept an edit: only the user's Accept button in the page does.";

/// A candidate an earlier assistant job of the same browser owner produced
/// for this board, as that job's tool result named it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::board_service) struct Known {
    pub(in crate::board_service) id: String,
    pub(in crate::board_service) tool: Option<String>,
    pub(in crate::board_service) base: Option<String>,
}

/// One row of the worker's `revisions` listing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::board_service) struct Row {
    pub(in crate::board_service) id: String,
    parent: Option<String>,
    operation: Option<String>,
    /// The worker's creation time of this revision, as it printed it.
    created_at: Option<String>,
    /// `None`: not known yet (the listing does not carry it and the record
    /// was not read). `Some(None)`: the record names no candidate.
    candidate: Option<Option<String>>,
}

/// The worker's listing: the head and every revision, oldest first.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::board_service) struct Listing {
    head: String,
    pub(in crate::board_service) rows: Vec<Row>,
}

/// The note and its machine-readable form for the job status.
#[derive(Clone, Debug)]
pub(in crate::board_service) struct BoardState {
    pub(in crate::board_service) text: String,
    pub(in crate::board_service) view: Value,
}

fn revision_id(value: &Value) -> Option<String> {
    value
        .as_str()
        .filter(|s| {
            (2..=16).contains(&s.len())
                && s.starts_with('r')
                && s[1..].bytes().all(|b| b.is_ascii_digit())
        })
        .map(str::to_owned)
}
fn candidate_id(value: &Value) -> Option<String> {
    value
        .as_str()
        .filter(|s| {
            (1..=128).contains(&s.len())
                && s.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        })
        .map(str::to_owned)
}
/// One line of worker text: control characters become spaces and a long
/// value is cut, with the cut shown.
fn clean(text: &str) -> String {
    let flat: String = text
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect();
    let flat = flat.trim();
    if flat.chars().count() <= MAX_FIELD_CHARS {
        return flat.to_owned();
    }
    let cut: String = flat.chars().take(MAX_FIELD_CHARS).collect();
    format!("{cut} [cut]")
}

impl Listing {
    /// Reads the `revisions` reply. Refuses a reply without a valid head or
    /// with a row it cannot identify; nothing is guessed.
    pub(in crate::board_service) fn parse(body: &[u8]) -> Result<Self, String> {
        let value: Value =
            serde_json::from_slice(body).map_err(|_| "the revisions reply is not JSON")?;
        let head = revision_id(&value["head"]).ok_or("the revisions reply names no head")?;
        let listed = value["revisions"]
            .as_array()
            .ok_or("the revisions reply has no revisions list")?;
        let mut rows = Vec::with_capacity(listed.len());
        let mut seen = BTreeSet::new();
        for row in listed {
            let id = revision_id(&row["id"]).ok_or("a revision row has no valid id")?;
            if !seen.insert(id.clone()) {
                return Err(format!("revision {id} is listed twice"));
            }
            rows.push(Row {
                parent: revision_id(&row["parent"]),
                operation: row["operation"].as_str().map(clean),
                created_at: row["created_at"].as_str().map(clean),
                // A newer worker may list the candidate; then no record is read.
                candidate: row.get("candidate").map(candidate_id),
                id,
            });
        }
        if !seen.contains(&head) {
            return Err(format!("head {head} is not among the listed revisions"));
        }
        Ok(Self { head, rows })
    }
    /// Revisions whose record must be read to learn their candidate: the
    /// newest `MAX_REVISIONS` accepted ones the listing did not answer for.
    pub(in crate::board_service) fn records_needed(&self) -> Vec<String> {
        self.shown()
            .filter(|r| r.candidate.is_none())
            .map(|r| r.id.clone())
            .collect()
    }
    /// What identifies one revision of one board for as long as the host
    /// runs: its id and the creation time the worker lists for it. `None`
    /// when the listing gives no creation time (nothing is remembered then).
    pub(in crate::board_service) fn identity(&self, id: &str) -> Option<(String, String)> {
        let row = self.rows.iter().find(|r| r.id == id)?;
        Some((row.id.clone(), row.created_at.clone()?))
    }
    /// The candidate a revision was accepted from, once it is known.
    pub(in crate::board_service) fn candidate(&self, id: &str) -> Option<Option<String>> {
        self.rows.iter().find(|r| r.id == id)?.candidate.clone()
    }
    /// Sets a revision's candidate from an earlier read of the same record.
    pub(in crate::board_service) fn remembered(&mut self, id: &str, candidate: Option<String>) {
        if let Some(row) = self.rows.iter_mut().find(|r| r.id == id) {
            row.candidate = Some(candidate);
        }
    }
    /// Stores the candidate id a revision's record names (`revision` reply).
    pub(in crate::board_service) fn record(&mut self, id: &str, body: &[u8]) -> Result<(), String> {
        let value: Value =
            serde_json::from_slice(body).map_err(|_| format!("the record of {id} is not JSON"))?;
        let record = &value["revision"];
        if revision_id(&record["id"]).as_deref() != Some(id) {
            return Err(format!("the record reply for {id} names another revision"));
        }
        if let Some(row) = self.rows.iter_mut().find(|r| r.id == id) {
            row.candidate = Some(candidate_id(&record["candidate"]));
        }
        Ok(())
    }
    /// Accepted revisions (every row but the opened board), oldest first.
    fn accepted(&self) -> impl Iterator<Item = &Row> {
        self.rows.iter().filter(|r| r.id != ROOT)
    }
    /// The newest `MAX_REVISIONS` accepted revisions, oldest first.
    fn shown(&self) -> impl Iterator<Item = &Row> {
        let skip = self.accepted().count().saturating_sub(MAX_REVISIONS);
        self.accepted().skip(skip)
    }
    /// The head and its ancestors: the revisions the head board contains.
    fn in_head(&self) -> BTreeSet<&str> {
        let mut chain = BTreeSet::new();
        let mut at = Some(self.head.as_str());
        while let Some(id) = at {
            if !chain.insert(id) {
                break;
            }
            at = self
                .rows
                .iter()
                .find(|r| r.id == id)
                .and_then(|r| r.parent.as_deref());
        }
        chain
    }
}

/// The note when the worker's state could not be read. The model is told not
/// to state what it cannot see.
pub(in crate::board_service) fn unavailable(reason: &str, at: &Value, seconds: f64) -> BoardState {
    let reason = clean(reason);
    BoardState {
        text: format!(
            "{HEADING}\nThe board service's revision state could not be read for this message ({reason}). Do not state whether an earlier candidate was accepted or is still waiting; say that you cannot see it. {CLOSING}"
        ),
        view: json!({"available":false,"reason":reason,"read_at":at,"seconds":seconds,
            "source":"worker revisions","worker_requests":Value::Null}),
    }
}

/// Composes the note from a listing whose needed records were read.
pub(in crate::board_service) fn compose(
    listing: &Listing,
    known: &[Known],
    at: &Value,
    seconds: f64,
    worker_requests: usize,
) -> BoardState {
    let in_head = listing.in_head();
    let accepted = listing.accepted().count();
    let mut text = format!(
        "{HEADING}\nRead from the board service at {} for this message. It is newer than every earlier message and tool result in this conversation: where an earlier message says a candidate is not applied or is waiting for review, this note decides.\nHead revision: {}.",
        at.as_str().unwrap_or("an unknown time"),
        listing.head
    );
    let mut revisions = Vec::new();
    let hidden = accepted - listing.shown().count();
    if accepted == 0 {
        text.push_str(" No edit has been accepted: the board is as it was opened.");
    } else {
        text.push_str(&format!(
            " {accepted} edit(s) were accepted by the user in the page since the board was opened ({ROOT})."
        ));
        if hidden > 0 {
            text.push_str(&format!(
                " The {hidden} oldest are not listed; the newest {MAX_REVISIONS} follow, oldest first:"
            ));
        } else {
            text.push_str(" Oldest first:");
        }
        for row in listing.shown() {
            let candidate = row.candidate.clone().flatten();
            let part = in_head.contains(row.id.as_str());
            text.push_str(&format!("\n- {}", row.id));
            if let Some(parent) = &row.parent {
                text.push_str(&format!(" (made from {parent})"));
            }
            if let Some(operation) = &row.operation {
                text.push_str(&format!(", {operation}"));
            }
            match &candidate {
                Some(candidate) => text.push_str(&format!(
                    ": candidate {candidate} was ACCEPTED as {}.",
                    row.id
                )),
                None => text.push_str(": accepted; its record names no candidate."),
            }
            text.push_str(if row.id == listing.head {
                " It is the head."
            } else if part {
                " It is part of the head board."
            } else {
                " It is NOT part of the head board (the head was moved by Undo or Restore)."
            });
            revisions.push(
                json!({"id":row.id,"parent":row.parent,"operation":row.operation,
                "candidate":candidate,"head":row.id==listing.head,"in_head":part}),
            );
        }
    }
    // Candidates of earlier jobs: accepted as a revision, or not accepted.
    let skip = known.len().saturating_sub(MAX_CANDIDATES);
    let mut candidates = Vec::new();
    let mut lines = String::new();
    for known in &known[skip..] {
        let made = listing
            .accepted()
            .find(|r| r.candidate.clone().flatten().as_deref() == Some(known.id.as_str()));
        let tool = known
            .tool
            .as_deref()
            .map_or(String::new(), |t| format!(" ({})", clean(t)));
        let state = match (made, known.base.as_deref()) {
            (Some(row), _) => {
                lines.push_str(&format!(
                    "\n- {}{tool}: ACCEPTED by the user as {}. It is not waiting for review.",
                    known.id, row.id
                ));
                "accepted"
            }
            // An older, unread revision may have been made from it.
            (None, _) if hidden > 0 => {
                lines.push_str(&format!(
                    "\n- {}{tool}: none of the listed revisions was made from it. The {hidden} oldest revisions were not read, so whether it was accepted is not known here.",
                    known.id
                ));
                "unknown"
            }
            (None, Some(base)) if base != listing.head => {
                lines.push_str(&format!(
                    "\n- {}{tool}: not accepted. It was planned from {base} and the head is now {}, so it can no longer be accepted as planned; it would have to be planned again.",
                    known.id, listing.head
                ));
                "not_accepted_stale"
            }
            (None, _) => {
                lines.push_str(&format!(
                    "\n- {}{tool}: not accepted so far. It may still be open for review in the page, or the user may have discarded it; the board service is not told about a discard.",
                    known.id
                ));
                "not_accepted"
            }
        };
        candidates.push(
            json!({"id":known.id,"tool":known.tool,"base":known.base,"state":state,
            "revision":made.map(|r|&r.id)}),
        );
    }
    if !lines.is_empty() {
        text.push_str(
            "\nCandidates planned in earlier turns of this browser's chat on this board:",
        );
        text.push_str(&lines);
    }
    text.push('\n');
    text.push_str(CLOSING);
    BoardState {
        text,
        view: json!({"available":true,"reason":Value::Null,"read_at":at,"seconds":seconds,
            "source":"worker revisions","worker_requests":worker_requests,
            "head":listing.head,"accepted_revisions":accepted,"revisions":revisions,"candidates":candidates,
            "discards_known":false}),
    }
}
