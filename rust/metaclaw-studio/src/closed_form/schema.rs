//! The original JSON Schema 2020-12 data contracts (`schemas.mjs`) and their closed
//! validator subset. Validation reports the first failure in JavaScript order.
use super::data::{Data, js_number};
use super::pattern::{Pattern, absolute_url};
use super::{ACTIONS, CLASS_IDS, FAMILY_IDS};
use serde_json::{Value, json};
use std::sync::OnceLock;

const DIALECT: &str = "https://json-schema.org/draft/2020-12/schema";
const KEYWORDS: [&str; 24] = [
    "$schema",
    "title",
    "description",
    "type",
    "const",
    "enum",
    "properties",
    "required",
    "additionalProperties",
    "items",
    "minLength",
    "maxLength",
    "pattern",
    "format",
    "minItems",
    "maxItems",
    "uniqueItems",
    "minimum",
    "maximum",
    "allOf",
    "anyOf",
    "if",
    "then",
    "else",
];
const TYPES: [&str; 7] = [
    "null", "boolean", "number", "integer", "string", "array", "object",
];
pub const OUTPUT_REQUIRED: [&str; 7] = [
    "answer",
    "assumptions",
    "exactness",
    "equations",
    "checks",
    "citations",
    "unresolved",
];

fn obj(pairs: Vec<(&str, Value)>) -> Value {
    Value::Object(pairs.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
}
fn entry_id() -> String {
    format!("(?:{})-\\d{{3}}", FAMILY_IDS.join("|"))
}
fn text() -> Value {
    json!({"type": "string", "minLength": 1, "pattern": "\\S"})
}
fn strings() -> Value {
    json!({"type": "array", "items": text()})
}
fn nonempty_strings() -> Value {
    json!({"type": "array", "items": text(), "minItems": 1})
}
fn formulas() -> Value {
    let formula = obj(vec![
        ("type", json!("object")),
        ("additionalProperties", json!(false)),
        ("required", json!(["label", "latex", "units"])),
        (
            "properties",
            obj(vec![("label", text()), ("latex", text()), ("units", text())]),
        ),
    ]);
    json!({"type": "array", "minItems": 1, "items": formula})
}
fn references() -> Value {
    let url = json!({"type": "string", "pattern": "^https://[^\\s]+$", "format": "uri"});
    let reference = obj(vec![
        ("type", json!("object")),
        ("additionalProperties", json!(false)),
        ("required", json!(["title", "url", "locator"])),
        (
            "properties",
            obj(vec![("title", text()), ("url", url), ("locator", text())]),
        ),
    ]);
    json!({"type": "array", "minItems": 1, "items": reference})
}
fn closed(required: &[&str], properties: Vec<(&str, Value)>) -> Value {
    obj(vec![
        ("type", json!("object")),
        ("additionalProperties", json!(false)),
        ("required", json!(required)),
        ("properties", obj(properties)),
    ])
}
/// The study-procedure input contract embedded in every skill.
pub fn input_schema() -> Value {
    let properties = obj(vec![
        ("question", json!({"type": "string", "maxLength": 4000})),
        ("assumptions", json!({"type": "array", "items": {"type": "string"}})),
    ]);
    obj(vec![
        ("type", json!("object")),
        ("properties", properties),
        ("additionalProperties", json!(false)),
    ])
}

/// `ENTRY_SCHEMA`: the entry object inside a `metahz.closed-form-entry/1` envelope.
pub fn entry_schema() -> &'static Value {
    static SCHEMA: OnceLock<Value> = OnceLock::new();
    SCHEMA.get_or_init(|| {
        let id = entry_id();
        let facets = closed(
            &[
                "regime",
                "source",
                "medium",
                "boundaries",
                "method",
                "specialFunctions",
                "outputs",
            ],
            vec![
                ("regime", text()),
                ("source", text()),
                ("medium", nonempty_strings()),
                ("boundaries", nonempty_strings()),
                ("method", nonempty_strings()),
                ("specialFunctions", strings()),
                ("outputs", nonempty_strings()),
            ],
        );
        let changes = json!({
            "description": "The resulting exactness class; null retains the source entry class under its stated assumptions.",
            "anyOf": [{"type": "string", "enum": CLASS_IDS}, {"type": "null"}],
        });
        let extension = closed(
            &["title", "steps", "changesClassTo"],
            vec![
                ("title", text()),
                ("steps", nonempty_strings()),
                ("changesClassTo", changes),
            ],
        );
        let application = closed(
            &["domain", "device", "useMode", "limit"],
            vec![
                ("domain", text()),
                ("device", text()),
                ("useMode", text()),
                ("limit", text()),
            ],
        );
        let benchmark = closed(
            &["parameters", "tests", "pitfalls"],
            vec![
                ("parameters", text()),
                ("tests", nonempty_strings()),
                ("pitfalls", nonempty_strings()),
            ],
        );
        let properties = obj(vec![
            ("id", json!({"type": "string", "pattern": format!("^{id}$")})),
            ("name", text()),
            ("family", json!({"type": "string", "enum": FAMILY_IDS})),
            ("class", json!({"type": "string", "enum": CLASS_IDS})),
            ("history", text()),
            ("problem", text()),
            ("equation", text()),
            ("reduction", text()),
            ("geometry", text()),
            ("facets", facets),
            ("results", formulas()),
            ("method", text()),
            ("proof", nonempty_strings()),
            (
                "extensions",
                json!({"type": "array", "minItems": 1, "items": extension}),
            ),
            ("validity", nonempty_strings()),
            ("limitCheck", text()),
            ("dimensionCheck", text()),
            (
                "applications",
                json!({"type": "array", "minItems": 1, "items": application}),
            ),
            ("benchmark", benchmark),
            (
                "related",
                json!({"type": "array", "uniqueItems": true, "items": {"type": "string", "pattern": format!("^{id}$")}}),
            ),
            ("references", references()),
            (
                "confidence",
                json!({"type": "string", "enum": ["high", "medium", "low"]}),
            ),
            ("verificationNotes", strings()),
            (
                "seedCoverage",
                json!({"type": "array", "items": text(), "minItems": 1, "uniqueItems": true}),
            ),
        ]);
        let all_of: Vec<Value> = FAMILY_IDS
            .iter()
            .map(|family| {
                json!({
                    "if": {"properties": {"family": {"const": family}}, "required": ["family"]},
                    "then": {"properties": {"id": {"pattern": format!("^{family}-\\d{{3}}$")}}},
                })
            })
            .collect();
        obj(vec![
            ("$schema", json!(DIALECT)),
            ("title", json!("Closed-form electromagnetic solution entry")),
            ("type", json!("object")),
            ("additionalProperties", json!(false)),
            (
                "required",
                json!([
                    "id", "name", "family", "class", "history", "problem", "equation", "reduction",
                    "geometry", "facets", "results", "method", "proof", "extensions", "validity",
                    "limitCheck", "dimensionCheck", "applications", "benchmark", "related",
                    "references", "confidence", "verificationNotes", "seedCoverage"
                ]),
            ),
            ("properties", properties),
            ("allOf", Value::Array(all_of)),
        ])
    })
}

/// `SKILL_SCHEMA`: a retrieved study procedure is inert data.
pub fn skill_schema() -> &'static Value {
    static SCHEMA: OnceLock<Value> = OnceLock::new();
    SCHEMA.get_or_init(|| {
        let id = entry_id();
        let actions = ACTIONS.join("|");
        let output = closed(
            &["required", "evidence"],
            vec![
                ("required", json!({"const": OUTPUT_REQUIRED})),
                ("evidence", text()),
            ],
        );
        let links = closed(
            &["entry", "self"],
            vec![
                (
                    "entry",
                    json!({"type": "string", "pattern": format!("^/api/closed-form/v1/entries/{id}\\.yaml$")}),
                ),
                (
                    "self",
                    json!({"type": "string", "pattern": format!("^/api/closed-form/v1/skills/{id}\\.(?:{actions})\\.yaml$")}),
                ),
            ],
        );
        let properties = obj(vec![
            ("schema", json!({"const": "metahz.closed-form-skill/1"})),
            (
                "id",
                json!({"type": "string", "pattern": format!("^{id}\\.(?:{actions})$")}),
            ),
            ("entryId", json!({"type": "string", "pattern": format!("^{id}$")})),
            ("title", text()),
            ("action", json!({"type": "string", "enum": ACTIONS})),
            ("execution", json!({"const": "study-procedure"})),
            ("exactness", json!({"type": "string", "enum": CLASS_IDS})),
            ("equation", text()),
            (
                "inputSchema",
                json!({
                    "description": "Schema for context supplied by a consumer executing the study procedure, not a numerical evaluator request.",
                    "const": input_schema(),
                }),
            ),
            ("outputContract", output),
            ("steps", nonempty_strings()),
            ("equations", formulas()),
            ("assumptions", nonempty_strings()),
            ("constraints", nonempty_strings()),
            ("reviewItems", strings()),
            ("references", references()),
            ("links", links),
        ]);
        let all_of: Vec<Value> = ACTIONS
            .iter()
            .map(|action| {
                json!({
                    "if": {"properties": {"action": {"const": action}}, "required": ["action"]},
                    "then": {"properties": {
                        "id": {"pattern": format!("\\.{action}$")},
                        "links": {"properties": {"self": {"pattern": format!("\\.{action}\\.yaml$")}}},
                    }},
                })
            })
            .collect();
        obj(vec![
            ("$schema", json!(DIALECT)),
            ("title", json!("Closed-form study procedure")),
            ("type", json!("object")),
            ("additionalProperties", json!(false)),
            (
                "required",
                json!([
                    "schema", "id", "entryId", "title", "action", "execution", "exactness",
                    "equation", "inputSchema", "outputContract", "steps", "equations", "assumptions",
                    "constraints", "reviewItems", "references", "links"
                ]),
            ),
            ("properties", properties),
            ("allOf", Value::Array(all_of)),
        ])
    })
}

/// `assertSchema(value, schema, path)`: closed keyword subset; unsupported keywords
/// or malformed schemas always reject. Not a general JSON Schema engine.
pub fn assert_schema(value: &Data, schema: &Value, path: &str) -> Result<(), String> {
    shape(schema, "$schema")?;
    plain(value, path, 0)?;
    check(value, schema, path)
}

fn plain(v: &Data, path: &str, depth: usize) -> Result<(), String> {
    if depth > 128 {
        return Err(format!("{path}: data nesting exceeds the supported depth"));
    }
    match v {
        Data::Undefined => Err(format!("{path}: expected plain finite data")),
        Data::Number(x) if !x.is_finite() => Err(format!("{path}: expected plain finite data")),
        Data::List(items) => items
            .iter()
            .enumerate()
            .try_for_each(|(i, item)| plain(item, &format!("{path}.{i}"), depth + 1)),
        Data::Map(fields) => fields
            .iter()
            .try_for_each(|(k, item)| plain(item, &format!("{path}.{k}"), depth + 1)),
        _ => Ok(()),
    }
}

fn shape(s: &Value, path: &str) -> Result<(), String> {
    let Some(map) = s.as_object() else {
        return Err(format!("{path}: schema must be an object"));
    };
    if let Some(key) = map.keys().find(|k| !KEYWORDS.contains(&k.as_str())) {
        return Err(format!("{path}: unsupported schema keyword {key}"));
    }
    if map.get("$schema").is_some_and(|d| d.as_str() != Some(DIALECT)) {
        return Err(format!("{path}: unsupported schema dialect"));
    }
    for key in ["title", "description"] {
        if map.get(key).is_some_and(|v| !v.is_string()) {
            return Err(format!("{path}: {key} must be a string"));
        }
    }
    if map
        .get("type")
        .is_some_and(|t| !t.as_str().is_some_and(|t| TYPES.contains(&t)))
    {
        return Err(format!("{path}: unsupported schema type"));
    }
    if map
        .get("enum")
        .is_some_and(|e| !e.as_array().is_some_and(|a| !a.is_empty()))
    {
        return Err(format!("{path}: enum must be a nonempty array"));
    }
    for key in ["minLength", "maxLength", "minItems", "maxItems"] {
        if map.get(key).is_some_and(|n| {
            !n.as_f64()
                .is_some_and(|x| x >= 0.0 && x.fract() == 0.0 && x <= 9_007_199_254_740_991.0)
        }) {
            return Err(format!("{path}: {key} must be a nonnegative safe integer"));
        }
    }
    for key in ["minimum", "maximum"] {
        if map.get(key).is_some_and(|n| !n.is_number()) {
            return Err(format!("{path}: {key} must be a finite number"));
        }
    }
    for key in ["uniqueItems", "additionalProperties"] {
        if map.get(key).is_some_and(|b| !b.is_boolean()) {
            return Err(format!("{path}: only boolean {key} is supported"));
        }
    }
    if let Some(p) = map.get("pattern") {
        let Some(p) = p.as_str() else {
            return Err(format!("{path}: pattern must be a string"));
        };
        if Pattern::new(p, false).is_err() {
            return Err(format!("{path}: invalid schema pattern"));
        }
    }
    if map.get("format").is_some_and(|f| f.as_str() != Some("uri")) {
        return Err(format!("{path}: only URI format is supported"));
    }
    if let Some(r) = map.get("required") {
        let names: Option<Vec<&str>> = r
            .as_array()
            .and_then(|a| a.iter().map(Value::as_str).collect());
        let unique = names.is_some_and(|n| {
            let mut u = n.clone();
            u.sort_unstable();
            u.dedup();
            u.len() == n.len()
        });
        if !unique {
            return Err(format!("{path}: required must list unique property names"));
        }
    }
    if let Some(p) = map.get("properties") {
        let Some(p) = p.as_object() else {
            return Err(format!("{path}: properties must be an object"));
        };
        for (key, nested) in p {
            shape(nested, &format!("{path}.properties.{key}"))?;
        }
    }
    for key in ["items", "if", "then", "else"] {
        if let Some(nested) = map.get(key) {
            shape(nested, &format!("{path}.{key}"))?;
        }
    }
    for key in ["allOf", "anyOf"] {
        if let Some(list) = map.get(key) {
            let Some(list) = list.as_array().filter(|l| !l.is_empty()) else {
                return Err(format!("{path}: {key} must be a nonempty schema array"));
            };
            for (i, nested) in list.iter().enumerate() {
                shape(nested, &format!("{path}.{key}[{i}]"))?;
            }
        }
    }
    Ok(())
}

/// Structural equality: object key order is ignored, numbers compare by value.
pub fn same(a: &Data, b: &Data) -> bool {
    match (a, b) {
        (Data::List(x), Data::List(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(a, b)| same(a, b))
        }
        (Data::Map(x), Data::Map(y)) => {
            x.len() == y.len()
                && x
                    .iter()
                    .all(|(k, v)| y.iter().any(|(k2, v2)| k == k2 && same(v, v2)))
        }
        _ => a == b,
    }
}

fn check(v: &Data, s: &Value, path: &str) -> Result<(), String> {
    let fail = |message: &str| -> Result<(), String> { Err(format!("{path}: {message}")) };
    if let Some(t) = s.get("type").and_then(Value::as_str) {
        let ok = match (t, v) {
            ("null", Data::Null)
            | ("boolean", Data::Bool(_))
            | ("number", Data::Number(_))
            | ("string", Data::Text(_))
            | ("array", Data::List(_))
            | ("object", Data::Map(_)) => true,
            ("integer", Data::Number(x)) => x.fract() == 0.0,
            _ => false,
        };
        if !ok {
            return fail(&format!("expected {t}"));
        }
    }
    if let Some(c) = s.get("const") && !same(v, &Data::from_json(c)) {
            return fail("does not equal the declared constant");
    }
    if let Some(e) = s.get("enum").and_then(Value::as_array) && !e.iter().any(|item| same(v, &Data::from_json(item))) {
            return fail("is not in the permitted enum");
    }
    if let Data::Number(x) = v {
        if let Some(m) = s.get("minimum").and_then(Value::as_f64) && *x < m {
                return fail(&format!("must be >= {}", js_number(m)));
        }
        if let Some(m) = s.get("maximum").and_then(Value::as_f64) && *x > m {
                return fail(&format!("must be <= {}", js_number(m)));
        }
    }
    if let Data::Text(text) = v {
        let length = text.chars().count() as f64;
        if let Some(n) = s.get("minLength").and_then(Value::as_f64) && length < n {
                return fail(&format!("must contain at least {} characters", js_number(n)));
        }
        if let Some(n) = s.get("maxLength").and_then(Value::as_f64) && length > n {
                return fail(&format!("must contain at most {} characters", js_number(n)));
        }
        if let Some(p) = s.get("pattern").and_then(Value::as_str).filter(|p| !p.is_empty()) && !Pattern::new(p, false).is_ok_and(|p| p.test(text)) {
                return fail("does not match the declared pattern");
        }
        if s.get("format").and_then(Value::as_str) == Some("uri") && !absolute_url(text) {
            return fail("must be an absolute URI");
        }
    }
    if let Data::List(items) = v {
        let length = items.len() as f64;
        if let Some(n) = s.get("minItems").and_then(Value::as_f64) && length < n {
                return fail(&format!("must contain at least {} items", js_number(n)));
        }
        if let Some(n) = s.get("maxItems").and_then(Value::as_f64) && length > n {
                return fail(&format!("must contain at most {} items", js_number(n)));
        }
        if s.get("uniqueItems").and_then(Value::as_bool) == Some(true)
            && items
                .iter()
                .enumerate()
                .any(|(i, a)| items[..i].iter().any(|b| same(a, b)))
        {
            return fail("must contain unique items");
        }
        if let Some(item_schema) = s.get("items") {
            for (i, item) in items.iter().enumerate() {
                check(item, item_schema, &format!("{path}[{i}]"))?;
            }
        }
    }
    if let Data::Map(fields) = v {
        for key in s
            .get("required")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
        {
            if !fields.iter().any(|(k, _)| k == key) {
                return fail(&format!("missing required property {key}"));
            }
        }
        let properties = s.get("properties").and_then(Value::as_object);
        for (key, child) in fields {
            match properties.and_then(|p| p.get(key)) {
                Some(child_schema) => check(child, child_schema, &format!("{path}.{key}"))?,
                None if s.get("additionalProperties").and_then(Value::as_bool) == Some(false) => {
                    return fail(&format!("unsupported property {key}"));
                }
                None => {}
            }
        }
    }
    if let Some(all) = s.get("allOf").and_then(Value::as_array) {
        for sub in all {
            check(v, sub, path)?;
        }
    }
    if let Some(any) = s.get("anyOf").and_then(Value::as_array) && !any.iter().any(|sub| check(v, sub, path).is_ok()) {
            return fail("does not match any permitted schema");
    }
    if let Some(condition) = s.get("if") {
        let branch = if check(v, condition, path).is_ok() {
            s.get("then")
        } else {
            s.get("else")
        };
        if let Some(branch) = branch {
            check(v, branch, path)?;
        }
    }
    Ok(())
}
