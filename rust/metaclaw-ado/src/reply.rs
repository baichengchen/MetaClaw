//! A provider reply selects only a current shown legal experiment. Evidence is
//! counted as field use only when it cites that parent's bound eligible row.
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Reply {
    pub experiment_id: String,
    pub evidence_refs: Vec<String>,
    pub explanation: String,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Validated {
    pub experiment_id: String,
    pub evidence_refs: Vec<String>,
    pub evidence_refs_as_written: Vec<String>,
    pub explanation: String,
    pub field_refs_cited: Vec<String>,
}
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Context {
    pub experiment_ids: Vec<String>,
    pub ref_ids: Vec<String>,
    #[serde(default)]
    pub stale_ids: Vec<String>,
    #[serde(default)]
    pub duplicate_ids: Vec<String>,
    #[serde(default)]
    pub omitted_ids: Vec<String>,
    #[serde(default)]
    pub stale_refs: Vec<String>,
    #[serde(default)]
    pub aliases: BTreeMap<String, String>,
    #[serde(default)]
    pub citeable: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    pub field_required: bool,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Rejection {
    pub code: String,
    pub message: String,
}
fn reject(code: &str, message: &str) -> Rejection {
    Rejection {
        code: code.into(),
        message: message.into(),
    }
}
pub fn validate(content: &str, done_reason: &str, ctx: &Context) -> Result<Validated, Rejection> {
    if done_reason != "stop" {
        return Err(reject(
            "truncated_output",
            "Provider reply did not end normally; no partial repair or selection accepted",
        ));
    }
    if content.len() > 65536 {
        return Err(reject("malformed_reply", "Reply exceeds 65536 bytes"));
    }
    let reply: Reply = serde_json::from_str(content).map_err(|_| {
        reject(
            "malformed_reply",
            "Exactly experiment_id, evidence_refs and explanation are required",
        )
    })?;
    if !ctx.experiment_ids.contains(&reply.experiment_id) {
        let code = if ctx.omitted_ids.contains(&reply.experiment_id) {
            "omitted_experiment"
        } else if ctx.duplicate_ids.contains(&reply.experiment_id) {
            "duplicate_experiment"
        } else if ctx.stale_ids.contains(&reply.experiment_id) {
            "stale_experiment"
        } else {
            "unknown_experiment"
        };
        return Err(reject(
            code,
            "Selected experiment is not in the current shown legal menu",
        ));
    }
    let max_refs = if ctx.field_required { 1 } else { 2 };
    if reply.evidence_refs.is_empty() || reply.evidence_refs.len() > max_refs {
        return Err(reject(
            "evidence_refs_count",
            "Reply must cite the bounded number of references",
        ));
    }
    let mut resolved = vec![];
    let mut seen = BTreeSet::new();
    for ref_id in &reply.evidence_refs {
        let r = ctx.aliases.get(ref_id).unwrap_or(ref_id);
        if !ctx.ref_ids.contains(r) {
            return Err(reject(
                if ctx.stale_refs.contains(r) {
                    "stale_evidence_ref"
                } else {
                    "invalid_evidence_ref"
                },
                "Reference is not current-parent supplied evidence",
            ));
        }
        if !seen.insert(r) {
            return Err(reject(
                "duplicate_evidence_ref",
                "Aliases resolve to a repeated evidence reference",
            ));
        }
        resolved.push(r.clone());
    }
    if reply.explanation.trim().is_empty() {
        return Err(reject("malformed_reply", "Explanation must be nonblank"));
    }
    if reply.explanation.chars().count() > 100 || reply.explanation.split_whitespace().count() > 12
    {
        return Err(reject(
            "explanation_too_long",
            "Explanation exceeds 100 characters or 12 words",
        ));
    }
    if reply
        .explanation
        .bytes()
        .any(|b| !(32..=126).contains(&b) || b == b'"' || b == b'\\')
    {
        return Err(reject(
            "malformed_reply",
            "Explanation must be printable ASCII without quotes or backslashes",
        ));
    }
    let cited: Vec<String> = resolved
        .iter()
        .filter(|r| {
            ctx.citeable
                .get(&reply.experiment_id)
                .is_some_and(|refs| refs.contains(r))
        })
        .cloned()
        .collect();
    if ctx.field_required && cited.is_empty() {
        return Err(reject(
            "field_citation_missing",
            "Selection must cite a current-parent field row for a region touched by this experiment",
        ));
    }
    Ok(Validated {
        experiment_id: reply.experiment_id,
        evidence_refs: resolved,
        evidence_refs_as_written: reply.evidence_refs,
        explanation: reply.explanation,
        field_refs_cited: cited,
    })
}
