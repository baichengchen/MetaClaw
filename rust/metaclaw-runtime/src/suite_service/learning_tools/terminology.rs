//! Original vocabulary search ranking. A mapping describes terminology only;
//! it does not grant solver availability or equivalent physical execution.
use super::{Result, Value, json};
mod translation;
pub(super) use translation::{translate, verify};
fn fold(s: &str) -> String {
    super::casefold::fold(s)
}
fn words(s: &str) -> String {
    fold(s)
        .split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}
fn normalized(s: &str) -> String {
    fold(s)
        .split(|c: char| c.is_whitespace() || "_./\\:-".contains(c))
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}
fn text<'a>(v: &'a Value, key: &str) -> &'a str {
    v[key].as_str().unwrap_or("")
}
fn strings(v: &Value) -> Vec<&str> {
    v.as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect()
}
pub(super) fn solver(catalog: &Value, reference: &str) -> Result<String> {
    let n = normalized(reference);
    if ["canonical", "simir", "metaclaw simir"].contains(&n.as_str()) {
        return Ok("canonical".into());
    }
    let mut matches = Vec::new();
    for (id, s) in catalog["solvers"]
        .as_object()
        .ok_or("Vocabulary roster missing")?
    {
        let mut aliases = vec![id.as_str(), text(s, "name"), text(s, "product")];
        aliases.extend(strings(&s["aliases"]));
        if aliases.iter().any(|a| normalized(a) == n) {
            matches.push(id.clone());
        }
    }
    if matches.len() != 1 {
        return Err("Unknown or ambiguous solver vocabulary".into());
    }
    Ok(matches.remove(0))
}
fn score(query: &str, primary: Vec<&str>, secondary: Vec<&str>) -> usize {
    let direct: Vec<_> = primary
        .iter()
        .filter(|v| !v.is_empty())
        .map(|s| words(s))
        .collect();
    let related: Vec<_> = secondary
        .iter()
        .filter(|v| !v.is_empty())
        .map(|s| words(s))
        .collect();
    let compact = query.replace(' ', "");
    if direct.iter().any(|v| v == query) {
        return 120;
    }
    if direct.iter().any(|v| v.replace(' ', "") == compact) {
        return 115;
    }
    if direct.iter().any(|v| v.starts_with(query)) {
        return 100;
    }
    if direct.iter().any(|v| v.contains(query)) {
        return 90;
    }
    let matches = |values: &[String]| {
        query.split_whitespace().all(|q| {
            values
                .iter()
                .flat_map(|v| v.split_whitespace())
                .any(|w| w.starts_with(q))
        })
    };
    if matches(&direct) {
        return 75;
    }
    if related.iter().any(|v| v == query) {
        return 65;
    }
    if related.iter().any(|v| v.replace(' ', "") == compact) {
        return 60;
    }
    if related.iter().any(|v| v.contains(query)) {
        return 50;
    }
    let both: Vec<_> = direct.into_iter().chain(related).collect();
    if matches(&both) { 35 } else { 0 }
}
pub(super) fn search(catalog: &Value, body: &Value) -> Result<Value> {
    let query = body["q"]
        .as_str()
        .filter(|q| !q.trim().is_empty() && q.len() <= 1024)
        .ok_or("A bounded query is required")?
        .trim();
    let limit = match body.get("limit") {
        None => 25,
        Some(Value::String(s)) => s.parse::<usize>().map_err(|_| "Invalid search limit")?,
        Some(v) => v.as_u64().ok_or("Invalid search limit")? as usize,
    };
    if !(1..=100).contains(&limit) {
        return Err("Search limit must be 1..100".into());
    }
    let reference = body["solver"].as_str().filter(|s| !s.trim().is_empty());
    let selected = reference.map(|s| solver(catalog, s)).transpose()?;
    let needle = words(query);
    let mut rows = Vec::<(usize, Value)>::new();
    if !needle.is_empty() {
        for c in catalog["concepts"]
            .as_object()
            .ok_or("Concepts missing")?
            .values()
        {
            let mut primary = vec![text(c, "id"), text(c, "label")];
            primary.extend(strings(&c["aliases"]));
            let rank = score(
                &needle,
                primary,
                vec![text(c, "description"), text(c, "parent"), text(c, "kind")],
            );
            if rank > 0 {
                let mut row = c.clone();
                row["source"] = json!("canonical");
                rows.push((rank, row));
            }
        }
        for (id, s) in catalog["solvers"]
            .as_object()
            .ok_or("Vocabularies missing")?
        {
            if selected.as_ref().is_some_and(|selected| selected != id) {
                continue;
            }
            for term in s["terms"].as_array().ok_or("Vocabulary terms missing")? {
                let c = &catalog["concepts"][text(term, "canonical")];
                let mut primary = vec![text(term, "native"), text(term, "native_path")];
                primary.extend(strings(&term["aliases"]));
                let mut secondary = vec![
                    text(c, "id"),
                    text(c, "label"),
                    text(c, "description"),
                    text(term, "scope"),
                    text(term, "physics"),
                    text(term, "kind"),
                    text(term, "notes"),
                ];
                secondary.extend(strings(&c["aliases"]));
                let rank = score(&needle, primary, secondary);
                if rank > 0 {
                    let mut row = term.clone();
                    row["source"] = json!(id);
                    row["canonical_id"] = term["canonical"].clone();
                    row["canonical_label"] = c["label"].clone();
                    row["description"] = c["description"].clone();
                    rows.push((rank, row));
                }
            }
        }
    }
    rows.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| (a.1["source"] != "canonical").cmp(&(b.1["source"] != "canonical")))
            .then_with(|| text(&a.1, "source").cmp(text(&b.1, "source")))
            .then_with(|| {
                a.1.get("id")
                    .unwrap_or(&a.1["canonical_id"])
                    .as_str()
                    .cmp(&b.1.get("id").unwrap_or(&b.1["canonical_id"]).as_str())
            })
            .then_with(|| text(&a.1, "native").cmp(text(&b.1, "native")))
            .then_with(|| text(&a.1, "scope").cmp(text(&b.1, "scope")))
    });
    rows.truncate(limit);
    let results: Vec<_> = rows.into_iter().map(|(_, v)| v).collect();
    Ok(
        json!({"success":true,"query":query,"solver":reference,"result_count":results.len(),"results":results,"execution_policy":{"mode":"terminology_search_only","artifact_translation":false,"solver_execution":false}}),
    )
}
