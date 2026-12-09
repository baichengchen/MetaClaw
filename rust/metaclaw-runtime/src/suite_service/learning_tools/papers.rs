use super::{Result, Value, casefold::fold, json};
use std::collections::{BTreeMap, BTreeSet};
fn field(body: &Value, name: &str, max: usize) -> Result<String> {
    let s = match body.get(name) {
        None | Some(Value::Null) => "",
        Some(Value::String(s)) => s,
        _ => return Err(format!("{name} must be a string")),
    };
    let s = s.trim();
    if s.chars().count() > max {
        return Err(format!("{name} exceeds bound"));
    }
    Ok(s.into())
}
fn relevance(v: &Value) -> usize {
    match v.as_str().unwrap_or("").to_lowercase().as_str() {
        "high" => 3,
        "medium" => 2,
        "low" => 1,
        _ => 0,
    }
}
pub(super) fn search(catalog: &Value, body: &Value) -> Result<Value> {
    if !body.is_object() {
        return Err("A paper-search mapping is required".into());
    }
    let query = field(body, "query", 256)?;
    let category = field(body, "category", 64)?;
    let minimum = field(body, "min_relevance", 16)?.to_lowercase();
    if !minimum.is_empty() && !["high", "medium", "low"].contains(&minimum.as_str()) {
        return Err("Unknown minimum relevance".into());
    }
    if !category.is_empty()
        && (!category.as_bytes()[0].is_ascii_alphanumeric()
            || !category
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"_.:-".contains(&b)))
    {
        return Err("Category contains unsupported characters".into());
    }
    let lower = fold(&query);
    let mut seen = BTreeSet::new();
    let mut words: Vec<_> = lower
        .split(|c: char| !c.is_alphanumeric() && !"_.+-".contains(c))
        .filter(|s| !s.is_empty())
        .filter(|s| seen.insert(*s))
        .take(32)
        .collect();
    if !query.is_empty() && words.is_empty() {
        words.push(&lower);
    }
    let mut rows = Vec::new();
    let mut categories = BTreeMap::<String, usize>::new();
    for paper in catalog["papers"]
        .as_array()
        .ok_or("Paper catalogue missing")?
    {
        if relevance(&paper["metaclaw_relevance"]) < relevance(&json!(minimum))
            || (!category.is_empty()
                && fold(paper["category"].as_str().unwrap_or("")) != fold(&category))
        {
            continue;
        }
        let mut text = [
            "title",
            "conf",
            "category",
            "challenge_summary",
            "metaclaw_better_summary",
            "metaclaw_tool",
        ]
        .iter()
        .map(|k| paper[k].as_str().unwrap_or(""))
        .collect::<Vec<_>>();
        text.extend(
            paper["authors"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_str),
        );
        let text = fold(&text.join(" "));
        let hits = words.iter().filter(|w| text.contains(**w)).count();
        if !words.is_empty() && hits == 0 {
            continue;
        }
        let score = relevance(&paper["metaclaw_relevance"]) * 100 + hits;
        *categories
            .entry(paper["category"].as_str().unwrap_or("other").into())
            .or_default() += 1;
        let mut row = serde_json::Map::new();
        for k in [
            "title",
            "conf",
            "year",
            "category",
            "metaclaw_relevance",
            "challenge_summary",
            "metaclaw_better_summary",
            "metaclaw_tool",
        ] {
            row.insert(k.into(), paper.get(k).cloned().unwrap_or(json!("")));
        }
        row.insert("score".into(), json!(score));
        row.insert("word_hits".into(), json!(hits));
        rows.push(Value::Object(row));
    }
    rows.sort_by_key(|v| std::cmp::Reverse(v["score"].as_u64().unwrap_or(0)));
    let total = rows.len();
    rows.truncate(20);
    Ok(
        json!({"success":true,"operation_completed":true,"scientific_success":false,"solver_execution":false,"source":catalog["source"],"total_matches":total,"category_breakdown":categories,"results":rows}),
    )
}
