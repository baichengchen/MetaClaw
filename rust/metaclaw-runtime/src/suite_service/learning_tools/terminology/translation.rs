//! Deterministic reviewed vocabulary mapping, including original contextual
//! requirements, product-version bounds and flattened configuration semantics.
use super::{Result, Value, json, normalized, solver, strings, text};
use std::collections::BTreeSet;
fn python_repr(value: &str) -> String {
    let quote = if value.contains('\'') && !value.contains('"') {
        '"'
    } else {
        '\''
    };
    let escaped = value
        .replace('\\', "\\\\")
        .replace(quote, &format!("\\{quote}"))
        .replace('\n', "\\n")
        .replace('\r', "\\r")
        .replace('\t', "\\t");
    format!("{quote}{escaped}{quote}")
}

fn truth(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(v) => *v,
        Value::Number(v) => v.as_f64() != Some(0.),
        Value::String(v) => !v.is_empty(),
        Value::Array(v) => !v.is_empty(),
        Value::Object(v) => !v.is_empty(),
    }
}
fn scalar(v: &Value) -> String {
    match v {
        Value::Null => String::new(),
        Value::String(s) => s.clone(),
        Value::Bool(b) => if *b { "True" } else { "False" }.into(),
        _ => v.to_string(),
    }
}
fn version(v: &str) -> Vec<u64> {
    let mut out: Vec<_> = v
        .split(|c: char| !c.is_ascii_digit())
        .filter(|s| !s.is_empty())
        .map(|s| s.parse().unwrap_or(u64::MAX))
        .collect();
    while out.len() > 1 && out.last() == Some(&0) {
        out.pop();
    }
    if out.is_empty() {
        out.push(0);
    }
    out
}
fn allowed(t: &Value, v: &str) -> bool {
    v.is_empty()
        || ((text(t, "since").is_empty() || version(v) >= version(text(t, "since")))
            && (text(t, "until").is_empty() || version(v) <= version(text(t, "until"))))
}
fn requested_version(c: &Value, id: &str, v: &str) -> Result<()> {
    if v.is_empty() || id == "canonical" {
        return Ok(());
    }
    if v.len() > 64
        || !v.chars().next().is_some_and(|c| c.is_ascii_alphanumeric())
        || !v
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || " ._+-".contains(c))
    {
        return Err("Invalid product/API version".into());
    }
    let s = &c["solvers"][id];
    let choices: Vec<_> = strings(&s["product_versions"])
        .into_iter()
        .chain(strings(&s["api_versions"]))
        .collect();
    if s["version_policy"] == "documented_versions_only"
        && !choices.is_empty()
        && !choices.iter().any(|s| normalized(s) == normalized(v))
    {
        return Err(format!(
            "Version is not documented by the {id} terminology profile"
        ));
    }
    Ok(())
}
fn score(t: &Value, context: &Value) -> i32 {
    let mut score = 0;
    for key in ["scope", "physics", "kind"] {
        let requested = normalized(&scalar(&context[key]));
        let actual = normalized(text(t, key));
        if !requested.is_empty() {
            if actual == requested {
                score += 4;
            } else if !actual.is_empty() {
                score -= 8;
            }
        }
    }
    let prefix = text(context, "canonical_prefix").trim();
    if !prefix.is_empty() {
        score += if text(t, "canonical").starts_with(prefix) {
            4
        } else {
            -8
        };
    }
    score
}
fn best<'a>(terms: Vec<&'a Value>, context: &Value) -> Vec<&'a Value> {
    if context.as_object().is_none_or(|o| o.is_empty()) {
        return terms;
    }
    let max = terms.iter().map(|t| score(t, context)).max().unwrap_or(-1);
    terms
        .into_iter()
        .filter(|t| max >= 0 && score(t, context) == max)
        .collect()
}
fn target_context(c: &Value) -> Value {
    let mut out = json!({});
    for key in ["scope", "physics", "kind"] {
        let t = &c[format!("target_{key}")];
        if truth(t) {
            out[key] = t.clone();
        } else if key != "scope" && truth(&c[key]) {
            out[key] = c[key].clone();
        }
    }
    if truth(&c["canonical_prefix"]) {
        out["canonical_prefix"] = c["canonical_prefix"].clone();
    }
    out
}
fn unmet(terms: &[&Value], c: &Value) -> Vec<String> {
    let declared: Vec<_> = strings(&c["requirements"])
        .into_iter()
        .map(normalized)
        .collect();
    let mut out = Vec::new();
    for t in terms {
        for r in strings(&t["requires"]) {
            let missing = if let Some((k, v)) = r.split_once('=') {
                normalized(&scalar(&c[k.trim()])) != normalized(v)
            } else {
                !truth(&c[normalized(r).replace(' ', "_")]) && !declared.contains(&normalized(r))
            };
            if missing && !out.iter().any(|s| s == r) {
                out.push(r.to_owned());
            }
        }
    }
    out
}
fn losses(terms: &[&Value], missing: &[String]) -> Vec<Value> {
    let mut out = Vec::new();
    for t in terms {
        if t["equivalence"] != "exact" {
            let e = text(t, "equivalence");
            let msg = if text(t, "notes").is_empty() {
                format!(
                    "Mapping to {} is {e} rather than exact.",
                    text(t, "canonical")
                )
            } else {
                text(t, "notes").into()
            };
            out.push(json!({"code":format!("{e}_mapping"),"severity":"warning","message":msg}));
        }
    }
    if !missing.is_empty() {
        out.push(json!({"code":"unmet_mapping_requirements","severity":"error","message":"The mapping is conditional on additional context.","requirements":missing}));
    }
    out
}

struct Request<'a> {
    source: String,
    target: String,
    sv: String,
    tv: String,
    context: &'a Value,
    strict: bool,
    representation: &'a str,
}
impl<'a> Request<'a> {
    fn new(c: &Value, body: &'a Value) -> Result<Self> {
        if !body.is_object() {
            return Err("Translation requires an object".into());
        }
        let source = solver(c, text(body, "source"))?;
        let target = solver(c, text(body, "target"))?;
        if body.get("versions").is_some_and(|v| !v.is_object()) {
            return Err("versions must be an object".into());
        }
        let get = |key: &str, side: &str| -> Result<String> {
            let v = body.get(key).unwrap_or(&body["versions"][side]);
            if !(v.is_null() || v.is_string() || v.is_number()) {
                return Err("Version must be a string or number".into());
            }
            Ok(scalar(v).trim().to_owned())
        };
        let sv = get("source_version", "source")?;
        let tv = get("target_version", "target")?;
        requested_version(c, &source, &sv)?;
        requested_version(c, &target, &tv)?;
        let context = &body["context"];
        if !context.is_null() && !context.is_object() {
            return Err("context must be an object".into());
        }
        let strict = match body.get("strict") {
            None => true,
            Some(v) => v.as_bool().ok_or("strict must be boolean")?,
        };
        let representation = body
            .get("representation")
            .and_then(Value::as_str)
            .unwrap_or("term");
        if !["term", "config"].contains(&representation) {
            return Err("representation must be term or config".into());
        }
        Ok(Self {
            source,
            target,
            sv,
            tv,
            context,
            strict,
            representation,
        })
    }
    fn term(&self, c: &Value, input: &str) -> Result<Value> {
        if input.trim().is_empty() || input.len() > 4096 {
            return Err("A bounded non-empty term is required".into());
        }
        let needle = normalized(input);
        let mut source_terms = Vec::new();
        let mut ids = BTreeSet::new();
        if self.source == "canonical" {
            for term in c["concepts"]
                .as_object()
                .ok_or("Concept roster missing")?
                .values()
            {
                let mut names = vec![text(term, "id"), text(term, "label")];
                names.extend(strings(&term["aliases"]));
                if names.iter().any(|s| normalized(s) == needle) {
                    let replaced = text(term, "replaced_by");
                    ids.insert(
                        if replaced.is_empty() {
                            text(term, "id")
                        } else {
                            replaced
                        }
                        .to_owned(),
                    );
                }
            }
        } else {
            let terms = c["solvers"][&self.source]["terms"]
                .as_array()
                .ok_or("Term roster missing")?;
            let matches = terms
                .iter()
                .filter(|t| {
                    let mut names = vec![text(t, "native")];
                    names.extend(strings(&t["aliases"]));
                    if self.representation == "config" && !text(t, "native_path").is_empty() {
                        names.push(text(t, "native_path"));
                    }
                    matches!(text(t, "direction"), "both" | "to_canonical")
                        && allowed(t, &self.sv)
                        && names.iter().any(|s| normalized(s) == needle)
                })
                .collect();
            source_terms = best(matches, self.context);
            for t in &source_terms {
                ids.insert(text(t, "canonical").to_owned());
            }
        }
        let mapping = |id: &str| {
            if id == "canonical" {
                c["ontology_version"].clone()
            } else {
                c["solvers"][id]["mapping_version"].clone()
            }
        };
        let mut result = json!({"source":self.source,"target":self.target,"input":input,"status":"unmapped","representation":self.representation,"canonical_id":null,"output":null,"candidates":[],"alternatives":[],"losses":[],"round_trip_safe":false,"source_mapping_version":mapping(&self.source),"target_mapping_version":mapping(&self.target),"source_product_version":self.sv,"target_product_version":self.tv,"selected_mapping":{}});
        if ids.is_empty() {
            result["losses"] = json!([{"code":"unmapped_source_term","severity":if self.strict{"error"}else{"warning"},"message":format!("No canonical mapping exists for {} in {}.", python_repr(input), self.source)}]);
            if !self.strict {
                result["output"] = json!(input);
            }
            return Ok(result);
        }
        if ids.len() > 1 {
            result["status"] = json!("ambiguous");
            result["candidates"] = json!(
                ids.iter()
                    .map(|id| c["concepts"][id].clone())
                    .collect::<Vec<_>>()
            );
            result["losses"] = json!([{"code":"ambiguous_source_term","severity":"error","message":"The source term has multiple meanings; add scope, physics, kind, or canonical_prefix context."}]);
            return Ok(result);
        }
        let id = ids.into_iter().next().unwrap();
        result["canonical_id"] = json!(id);
        let mut all = source_terms.clone();
        if self.target == "canonical" {
            result["output"] = json!(id);
        } else {
            let terms = c["solvers"][&self.target]["terms"]
                .as_array()
                .ok_or("Target roster missing")?;
            let mut targets = best(
                terms
                    .iter()
                    .filter(|t| {
                        text(t, "canonical") == id
                            && matches!(text(t, "direction"), "both" | "from_canonical")
                            && allowed(t, &self.tv)
                    })
                    .collect(),
                &target_context(self.context),
            );
            if targets.is_empty() {
                result["losses"] = json!([{"code":"unmapped_target_term","severity":if self.strict{"error"}else{"warning"},"message":format!("{} has no representation for canonical concept {}.", self.target, python_repr(&id))}]);
                if !self.strict {
                    result["output"] = json!(id);
                }
                return Ok(result);
            }
            targets.sort_by_key(|t| {
                (
                    !truth(&t["preferred"]),
                    t["equivalence"] != "exact",
                    super::fold(text(t, "native")),
                )
            });
            let selected = targets[0];
            let output = |t: &Value| -> String {
                let p = text(t, "native_path");
                if self.representation == "config" && !p.is_empty() {
                    p.into()
                } else {
                    text(t, "native").into()
                }
            };
            let chosen = output(selected);
            result["output"] = json!(chosen);
            result["selected_mapping"] = selected.clone();
            result["alternatives"] = json!(
                targets
                    .iter()
                    .skip(1)
                    .map(|t| output(t))
                    .filter(|v| v != &chosen)
                    .collect::<BTreeSet<_>>()
            );
            all.push(selected);
        }
        let missing = unmet(&all, self.context);
        result["status"] = json!(if !missing.is_empty() {
            "conditional"
        } else if all.iter().all(|t| t["equivalence"] == "exact") {
            "exact"
        } else {
            "lossy"
        });
        result["round_trip_safe"] = json!(
            missing.is_empty()
                && all
                    .iter()
                    .all(|t| t["equivalence"] == "exact" && t["direction"] == "both")
        );
        result["losses"] = json!(losses(&all, &missing));
        Ok(result)
    }
    fn config(&self, c: &Value, input: &Value) -> Result<Value> {
        if !input.is_object() {
            return Err("config must be an object".into());
        }
        let mut leaves = Vec::new();
        fn flatten<'a>(
            v: &'a Value,
            path: Vec<String>,
            out: &mut Vec<(Vec<String>, &'a Value)>,
        ) -> Result<()> {
            if path.len() > 32 || out.len() > 4096 {
                return Err("Configuration translation exceeds bound".into());
            }
            if let Some(o) = v.as_object().filter(|o| !o.is_empty()) {
                for (k, v) in o {
                    let mut p = path.clone();
                    p.push(k.clone());
                    flatten(v, p, out)?;
                }
            } else {
                out.push((path, v));
            }
            Ok(())
        }
        flatten(input, vec![], &mut leaves)?;
        let mut translated = json!({});
        let mut reports = Vec::new();
        let mut translated_count = 0;
        for (path, v) in leaves {
            if path.is_empty() {
                continue;
            }
            let mut first = None;
            let mut chosen = None;
            for i in 0..path.len() {
                let req = Self {
                    representation: "config",
                    ..Self {
                        source: self.source.clone(),
                        target: self.target.clone(),
                        sv: self.sv.clone(),
                        tv: self.tv.clone(),
                        context: self.context,
                        strict: self.strict,
                        representation: self.representation,
                    }
                };
                let report = req.term(c, &path[i..].join("."))?;
                if matches!(
                    text(&report, "status"),
                    "exact" | "lossy" | "conditional" | "ambiguous"
                ) {
                    chosen = Some((i, report));
                    break;
                }
                if first.is_none() {
                    first = Some(report);
                }
            }
            let (i, mut report) = match chosen {
                Some(v) => v,
                None => (0, first.ok_or("Empty config path")?),
            };
            if i > 0 {
                if report["status"] == "exact" {
                    report["status"] = json!("lossy");
                    report["round_trip_safe"] = json!(false);
                }
                report["losses"].as_array_mut().unwrap().push(json!({"code":"opaque_config_prefix_preserved","severity":"warning","message":"An unmapped parent config path was preserved around a mapped suffix.","prefix":path[..i].join(".")}));
            }
            let suffix = report["output"]
                .as_str()
                .map(str::to_owned)
                .unwrap_or(path[i..].join("."));
            let key = path[..i]
                .iter()
                .map(String::as_str)
                .chain(std::iter::once(suffix.as_str()))
                .collect::<Vec<_>>()
                .join(".");
            if translated.get(&key).is_some() {
                return Err("Config path collision".into());
            }
            translated[key] = v.clone();
            if matches!(text(&report, "status"), "exact" | "lossy") {
                translated_count += 1;
            }
            report["path"] = json!(path.join("."));
            reports.push(report);
        }
        let unresolved = reports
            .iter()
            .filter(|r| matches!(text(r, "status"), "unmapped" | "ambiguous" | "conditional"))
            .count();
        Ok(
            json!({"success":!self.strict || unresolved==0,"source":self.source,"target":self.target,"source_product_version":self.sv,"target_product_version":self.tv,"path_contract":"flattened_dotted_keys","config":translated,"translated_key_count":translated_count,"reports":reports,"unresolved_count":unresolved}),
        )
    }
}
pub fn translate(c: &Value, body: &Value) -> Result<Value> {
    if body.get("term").is_some() == body.get("config").is_some() {
        return Err("Provide exactly one of term or config".into());
    }
    if body.get("model_assist").is_some_and(|v| v != false) {
        return Err("Model-assisted candidate selection requires the separately configured model owner; deterministic translation remains available".into());
    }
    let request = Request::new(c, body)?;
    let (kind, result) = if let Some(term) = body.get("term") {
        (
            "term",
            request.term(c, term.as_str().ok_or("term must be a string")?)?,
        )
    } else {
        ("config", request.config(c, &body["config"])?)
    };
    let success = if kind == "term" {
        matches!(text(&result, "status"), "exact" | "lossy")
    } else {
        result["success"] == true
    };
    Ok(
        json!({"success":success,"kind":kind,"result":result,"model_assist":{"requested":false,"provider":"none","resolution":"not_requested","authoritative_translation":"deterministic_registry"},"execution_policy":{"mode":"terminology_translation_only","artifact_translation":false,"solver_execution":false,"model_role":"candidate_selection_only"}}),
    )
}
fn context(t: &Value) -> Value {
    let mut c = json!({});
    for k in ["scope", "physics", "kind"] {
        if truth(&t[k]) {
            c[k] = t[k].clone();
        }
    }
    let mut plain = Vec::new();
    for r in strings(&t["requires"]) {
        if let Some((k, v)) = r.split_once('=') {
            c[k.trim()] = json!(v.trim());
        } else {
            plain.push(r);
        }
    }
    if !plain.is_empty() {
        c["requirements"] = json!(plain);
    }
    c
}
pub fn verify(c: &Value, body: &Value) -> Result<Value> {
    let request = Request::new(c, body)?;
    let mut records = Vec::new();
    let mut seen = BTreeSet::new();
    if request.source == "canonical" {
        for (id, t) in c["concepts"].as_object().ok_or("Missing concepts")? {
            if t["kind"] != "group" {
                for representation in ["term", "config"] {
                    records.push((id.clone(), id.clone(), representation, json!({})));
                }
            }
        }
    } else {
        for t in c["solvers"][&request.source]["terms"]
            .as_array()
            .ok_or("Missing terms")?
        {
            if !matches!(text(t, "direction"), "both" | "to_canonical") || !allowed(t, &request.sv)
            {
                continue;
            }
            let context = context(t);
            for representation in ["term", "config"] {
                let input = if representation == "config" && !text(t, "native_path").is_empty() {
                    text(t, "native_path")
                } else {
                    text(t, "native")
                };
                let id = text(t, "canonical");
                if seen.insert((
                    id.to_owned(),
                    input.to_owned(),
                    representation,
                    context.to_string(),
                )) {
                    records.push((
                        id.to_owned(),
                        input.to_owned(),
                        representation,
                        context.clone(),
                    ));
                }
            }
        }
    }
    let blank = || json!({"exact":0,"lossy":0,"conditional":0,"unmapped":0,"ambiguous":0,"round_trip_safe":0});
    let mut counts = blank();
    let mut representation_counts = json!({"term":blank(),"config":blank()});
    let mut rows = Vec::new();
    for (id, input, repr, context) in records {
        let r = Request {
            source: request.source.clone(),
            target: request.target.clone(),
            sv: request.sv.clone(),
            tv: request.tv.clone(),
            context: &context,
            strict: true,
            representation: repr,
        };
        let f = r.term(c, &input)?;
        let mut backward = None;
        let mut round_trip = false;
        if let Some(output) = f["output"]
            .as_str()
            .filter(|_| matches!(text(&f, "status"), "exact" | "lossy"))
        {
            let bc = self::context(&f["selected_mapping"]);
            let b = Request {
                source: r.target.clone(),
                target: "canonical".into(),
                sv: r.tv.clone(),
                tv: String::new(),
                context: &bc,
                strict: true,
                representation: repr,
            }
            .term(c, output)?;
            round_trip = b["canonical_id"] == id;
            backward = Some(b);
        }
        let status = text(&f, "status");
        counts[status] = json!(counts[status].as_u64().unwrap() + 1);
        representation_counts[repr][status] =
            json!(representation_counts[repr][status].as_u64().unwrap() + 1);
        let safe = f["round_trip_safe"] == true && round_trip;
        if safe {
            counts["round_trip_safe"] = json!(counts["round_trip_safe"].as_u64().unwrap() + 1);
            representation_counts[repr]["round_trip_safe"] = json!(
                representation_counts[repr]["round_trip_safe"]
                    .as_u64()
                    .unwrap()
                    + 1
            );
        }
        rows.push(json!({"canonical_id":id,"representation":repr,"source_term":input,"target_term":f["output"],"status":status,"round_trip_canonical":round_trip,"round_trip_safe":safe,"losses":f["losses"],"backward_status":backward.as_ref().map(|b|b["status"].clone())}));
    }
    let mapped = counts["exact"].as_u64().unwrap() + counts["lossy"].as_u64().unwrap();
    let success = ["ambiguous", "unmapped", "conditional"]
        .iter()
        .all(|k| counts[k] == 0);
    let result = json!({"success":success,"verification_scope":"terminology_and_config_representations_only","solver_execution_verified":false,"source":request.source,"target":request.target,"source_version":if request.sv.is_empty(){None}else{Some(request.sv)},"target_version":if request.tv.is_empty(){None}else{Some(request.tv)},"total_source_representations":rows.len(),"mapped_count":mapped,"coverage_ratio":if rows.is_empty(){1.}else{mapped as f64/rows.len() as f64},"counts":counts,"representation_counts":representation_counts,"rows":rows});
    Ok(
        json!({"success":success,"result":result,"execution_policy":{"mode":"terminology_verification_only","artifact_translation":false,"solver_execution":false}}),
    )
}
