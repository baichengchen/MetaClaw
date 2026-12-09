//! Models select bounded data; the reviewed equations/registry remain final.
use super::{Result, Value, calculator, json, terminology};
use crate::lens_model::{Selection, interpret_data};
fn parse(raw: &str) -> Result<Value> {
    if raw.len() > 24000 {
        return Err("Model data exceeds bound".into());
    }
    let raw = raw.trim();
    let text = if raw.starts_with("```") {
        let (first, rest) = raw.split_once('\n').ok_or("Invalid data fence")?;
        if !["```yaml", "```yml", "```json", "```"].contains(&first) {
            return Err("Invalid data fence".into());
        }
        rest.strip_suffix("\n```")
            .filter(|s| !s.contains("```"))
            .ok_or("Invalid data fence")?
    } else {
        raw
    };
    let parsed: serde_yaml_ng::Value =
        serde_yaml_ng::from_str(text).map_err(|_| "Invalid model data mapping")?;
    let value = serde_json::to_value(parsed).map_err(|_| "Invalid model scalar")?;
    fn bounded(v: &Value, depth: usize) -> bool {
        depth <= 12
            && match v {
                Value::String(v) => v.chars().count() <= 2000,
                Value::Array(a) => a.len() <= 128 && a.iter().all(|v| bounded(v, depth + 1)),
                Value::Object(o) => {
                    o.len() <= 128
                        && o.iter()
                            .all(|(k, v)| k.len() <= 128 && bounded(v, depth + 1))
                }
                Value::Number(n) => n.as_f64().is_some_and(f64::is_finite),
                _ => true,
            }
    }
    if !bounded(&value, 0) {
        return Err("Model data exceeds structural bound".into());
    }
    Ok(value)
}
fn invalid() -> Value {
    json!({"status":"error","code":"model_response_invalid","message":"The model returned an invalid calculator request. Please clarify your inputs or use the fixed input forms."})
}
fn needs_model() -> Value {
    json!({"status":"needs_model","message":"Chat needs a local model or a connected LM service. You can still use the fixed input forms."})
}
pub(super) fn calculation(
    catalog: &Value,
    body: &Value,
    model: Option<&Selection>,
) -> Result<Value> {
    let query = body["query"]
        .as_str()
        .filter(|s| !s.trim().is_empty() && s.chars().count() <= 4000)
        .ok_or("query must be 1–4000 characters")?;
    let mut prior = Vec::new();
    if let Some(context) = body.get("context") {
        let context = context
            .as_array()
            .filter(|a| a.len() <= 6)
            .ok_or("Use at most six prior calculator messages")?;
        for m in context {
            if m.as_object().is_none_or(|o| o.len() != 2)
                || !matches!(m["role"].as_str(), Some("user" | "assistant"))
            {
                return Err("Invalid prior calculator message".into());
            }
            let content = m["content"]
                .as_str()
                .filter(|s| !s.is_empty() && s.chars().count() <= 1200)
                .ok_or("Prior calculator message exceeds bound")?;
            prior.push(format!("{}: {content}", m["role"].as_str().unwrap()));
        }
    }
    if prior.is_empty()
        && let Some(result) = calculator::explicit_query(query)
    {
        return result.map(|value| json!({"success":true,"result":value}));
    }
    let request = if prior.is_empty() {
        query.to_owned()
    } else {
        format!(
            "Previous calculator conversation:\n{}\nCurrent user request:\n{query}",
            prior.join("\n")
        )
    };
    if request.chars().count() > 4000 {
        return Err("Keep the calculator conversation under 4000 characters".into());
    }
    let Some(model) = model else {
        return Ok(json!({"success":true,"result":needs_model()}));
    };
    let definitions = catalog["calculator_definitions"]
        .as_array()
        .ok_or("Calculator definitions missing")?;
    let definition_data:Vec<_>=definitions.iter().map(|d|json!({"id":d["id"],"title":d["title"],"description":d["description"],"parameters":d["parameters"]})).collect();
    let prompt = json!({"catalogue":definition_data,"request":request});
    let system = catalog["calculator_system"]
        .as_str()
        .ok_or("Original calculator interpretation contract missing")?;
    let raw = match interpret_data(model, system, &prompt, 60., 4096) {
        Ok((raw, _)) => raw,
        Err(_) => return Ok(json!({"success":true,"result":needs_model()})),
    };
    Ok(json!({"success":true,"result":calculation_response(catalog,&raw)}))
}
fn calculation_response(catalog: &Value, raw: &str) -> Value {
    let Ok(v) = parse(raw) else {
        return invalid();
    };
    if v.as_object().is_none_or(|o| o.len() != 3)
        || !v["params"].is_object()
        || v.get("calculator").is_none()
        || (!v["calculator"].is_string() && !v["calculator"].is_null())
    {
        return invalid();
    }
    let Some(questions) = v["questions"].as_array().filter(|a| a.len() <= 8) else {
        return invalid();
    };
    let Some(questions) = questions
        .iter()
        .map(|q| {
            q.as_str()
                .filter(|s| !s.trim().is_empty() && s.chars().count() <= 500)
                .map(|s| s.trim().to_owned())
        })
        .collect::<Option<Vec<_>>>()
    else {
        return invalid();
    };
    if v["calculator"].is_null() {
        if v["params"].as_object().is_none_or(|o| !o.is_empty()) {
            return invalid();
        }
        let q = if questions.is_empty() {
            vec!["Which supported RF quantity would you like to calculate?".to_owned()]
        } else {
            questions
        };
        return json!({"status":"needs_input","message":q.join(" "),"questions":q});
    }
    let Some(definitions) = catalog["calculator_definitions"].as_array() else {
        return invalid();
    };
    let Some(d) = definitions.iter().find(|d| d["id"] == v["calculator"]) else {
        return invalid();
    };
    let schema = &d["parameters"];
    if v["params"]
        .as_object()
        .unwrap()
        .keys()
        .any(|k| schema["properties"].get(k).is_none())
    {
        return invalid();
    }
    // Validate every supplied value before asking for missing values. A model may
    // omit a required input, but may not sneak malformed values through a follow-up.
    for (k, value) in v["params"].as_object().unwrap() {
        if calculator::validate(value, &schema["properties"][k], k, &mut vec![], None).is_err() {
            return invalid();
        }
    }
    if calculator::alternatives(v["calculator"].as_str().unwrap())
        .iter()
        .filter(|k| v["params"].get(**k).is_some())
        .count()
        > 1
    {
        return invalid();
    }
    let mut missing: Vec<_> = schema["required"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .filter(|k| v["params"].get(*k).is_none())
        .collect();
    missing.sort();
    if !questions.is_empty() || !missing.is_empty() {
        let q: Vec<_> = if questions.is_empty() {
            missing
                .iter()
                .take(8)
                .map(|k| {
                    format!(
                        "What is {}?",
                        schema["properties"][*k]["title"].as_str().unwrap_or(k)
                    )
                })
                .collect()
        } else {
            questions
        };
        return json!({"status":"needs_input","calculator":v["calculator"],"message":q.join(" "),"questions":q,"missing_inputs":missing});
    }
    match calculator::calculate(
        catalog,
        &json!({"calculator":v["calculator"],"params":v["params"]}),
    ) {
        Ok(mut v) => {
            let r = &mut v["result"];
            r["interpretation"] = json!({"mode":"lm","inputs":r["submitted_inputs"]});
            r.clone()
        }
        Err(e) => {
            json!({"status":"needs_input","calculator":v["calculator"],"message":e,"questions":[e],"missing_inputs":[]})
        }
    }
}
pub(super) fn translate(catalog: &Value, body: &Value, model: Option<&Selection>) -> Result<Value> {
    let mut deterministic = body.clone();
    deterministic["model_assist"] = json!(false);
    let mut output = terminology::translate(catalog, &deterministic)?;
    if body.get("config").is_some() {
        return Err("Model assistance is only supported for an ambiguous single term".into());
    }
    let mut resolution = "not_needed";
    if output["result"]["status"] == "ambiguous" {
        let candidates = output["result"]["candidates"]
            .as_array()
            .ok_or("Missing ambiguity roster")?;
        let mut context = json!({});
        for k in [
            "scope",
            "physics",
            "kind",
            "sentence",
            "surrounding_text",
            "description",
        ] {
            let v = &body["context"][k];
            if let Some(s) = v.as_str() {
                context[k] = json!(s.chars().take(2000).collect::<String>());
            } else if v.is_number() {
                context[k] = json!(v.to_string());
            } else if let Some(a) = v.as_array() {
                context[k] = json!(
                    a.iter()
                        .take(20)
                        .map(|v| v
                            .as_str()
                            .map(str::to_owned)
                            .unwrap_or_else(|| v.to_string())
                            .chars()
                            .take(500)
                            .collect::<String>())
                        .collect::<Vec<_>>()
                );
            }
        }
        let candidates:Vec<_>=candidates.iter().map(|c|json!({"canonical_id":c["id"],"label":c["label"],"parent":c["parent"],"kind":c["kind"],"description":c["description"]})).collect();
        let prompt = json!({"term":body["term"],"source_solver":output["result"]["source"],"context":context,"candidates":candidates});
        let response=model.map(|m|interpret_data(m,"Select exactly one supplied canonical_id only when the context resolves the ambiguity. Return one YAML mapping, canonical_id: <supplied id>. Never invent an ID.",&prompt,8.,80));
        let selected = match &response {
            Some(Ok((raw, _))) => {
                let raw = raw.trim();
                if candidates.iter().any(|c| c["canonical_id"] == raw) {
                    Some(raw.to_owned())
                } else {
                    parse(raw)
                        .ok()
                        .filter(|v| v.as_object().is_some_and(|o| o.len() == 1))
                        .and_then(|v| v["canonical_id"].as_str().map(str::to_owned))
                }
            }
            _ => None,
        };
        if let Some(selected) =
            selected.filter(|id| candidates.iter().any(|c| c["canonical_id"] == *id))
        {
            if !deterministic["context"].is_object() {
                deterministic["context"] = json!({});
            }
            deterministic["context"]["canonical_prefix"] = json!(selected);
            output = terminology::translate(catalog, &deterministic)?;
            output["result"]["round_trip_safe"] = json!(false);
            output["result"]["losses"].as_array_mut().unwrap().push(json!({"code":"model_disambiguated","severity":"info","message":"A constrained contextual model selected among deterministic registry candidates."}));
            resolution = "candidate_selected";
        } else {
            let failed = matches!(response, Some(Err(_)));
            output["result"]["losses"].as_array_mut().unwrap().push(if failed{json!({"code":"model_selection_failed","severity":"error","message":"The optional contextual model failed; the deterministic ambiguity was preserved."})}else{json!({"code":"invalid_model_selection","severity":"error","message":"The contextual model did not select one of the registry-provided canonical candidates."})});
            resolution = "failed_or_abstained";
        }
    }
    output["model_assist"] = json!({"requested":true,"provider":"ollama","resolution":resolution,"authoritative_translation":"deterministic_registry"});
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn model_envelopes_are_data_only_and_duplicate_keys_refuse() {
        assert!(parse("calculator: a\ncalculator: b\n").is_err());
        assert!(parse("```python\nprint(1)\n```").is_err());
        assert!(parse(&format!("value: {}", "x".repeat(2001))).is_err());
        assert_eq!(parse("```yaml\nvalue: 1\n```").unwrap(), json!({"value":1}));
    }
    #[test]
    fn invented_tool_or_supplied_units_never_reach_equations() {
        let catalog = json!({"calculator_definitions":[{"id":"wavelength_freq","parameters":{"type":"object","required":["freq_ghz"],"properties":{"freq_ghz":{"type":"number","exclusiveMinimum":0}}}}]});
        for raw in [
            "calculator: shell\nparams: {}\nquestions: []",
            "calculator: wavelength_freq\nparams: {freq_ghz: '1 GHz'}\nquestions: []",
            "calculator: wavelength_freq\nparams: {unknown: 1}\nquestions: []",
        ] {
            assert_eq!(
                calculation_response(&catalog, raw)["code"],
                "model_response_invalid"
            );
        }
        let pending = calculation_response(
            &catalog,
            "calculator: wavelength_freq\nparams: {}\nquestions: []",
        );
        assert_eq!(pending["status"], "needs_input");
        assert_eq!(pending["missing_inputs"], json!(["freq_ghz"]));
    }
    #[test]
    fn model_reply_for_a_runtime_owned_coplanar_calculator() {
        let mut catalog = json!({"calculator_definitions":[],"calculator_argument_order":{}});
        calculator::merge_runtime_definitions(&mut catalog).unwrap();
        let reply = calculation_response(
            &catalog,
            "calculator: coplanar_waveguide\nparams: {structure: cpw, width_mm: 1, gap_mm: 0.3, height_mm: 1.6, eps_r: 4.4, t_mm: 0.03479, freq_ghz: 5}\nquestions: []",
        );
        assert_eq!(reply["status"], "calculated");
        assert_eq!(reply["calculator"], "coplanar_waveguide");
        assert!((reply["Z0_ohm"].as_f64().unwrap() - 58.02943491).abs() < 1e-7);
        assert_eq!(reply["interpretation"]["mode"], "lm");
        assert_eq!(reply["interpretation"]["inputs"]["structure"], "cpw");
        // The structure is never defaulted: the model must ask.
        let pending = calculation_response(
            &catalog,
            "calculator: coplanar_waveguide\nparams: {width_mm: 1, gap_mm: 0.3, height_mm: 1.6, eps_r: 4.4}\nquestions: []",
        );
        assert_eq!(pending["status"], "needs_input");
        assert_eq!(pending["missing_inputs"], json!(["structure"]));
        assert!(pending["message"].as_str().unwrap().contains("Structure"));
        for raw in [
            "calculator: coplanar_waveguide\nparams: {structure: cpw, width_mm: 1, gap_mm: 0.3, height_mm: 1.6, eps_r: 4.4, lid_height_mm: 5}\nquestions: []",
            "calculator: coplanar_waveguide\nparams: {structure: stripline, width_mm: 1, gap_mm: 0.3, height_mm: 1.6, eps_r: 4.4}\nquestions: []",
            "calculator: coplanar_waveguide\nparams: {structure: cpw, width_mm: 1 mm, gap_mm: 0.3, height_mm: 1.6, eps_r: 4.4}\nquestions: []",
        ] {
            assert_eq!(
                calculation_response(&catalog, raw)["code"],
                "model_response_invalid"
            );
        }
        // A kernel refusal comes back as a question, not as a number.
        let refused = calculation_response(
            &catalog,
            "calculator: coplanar_waveguide\nparams: {structure: gcpw, width_mm: 1, gap_mm: 0.09, height_mm: 1.6, eps_r: 4.4, t_mm: 0.03479}\nquestions: []",
        );
        assert_eq!(refused["status"], "needs_input");
        assert!(refused["message"].as_str().unwrap().contains("Delta"));
        let solved = calculation_response(
            &catalog,
            "calculator: coplanar_waveguide_synthesis\nparams: {structure: gcpw, target_ohm: 50, gap_mm: 0.3, height_mm: 0.508, eps_r: 3.48, t_mm: 0.03479}\nquestions: []",
        );
        assert!((solved["synthesis"]["solution_mm"].as_f64().unwrap() - 0.940913537).abs() < 1e-8);
    }
    #[test]
    fn unconfigured_query_retains_needs_model_without_network() {
        let out = calculation(&json!({}), &json!({"query":"Calculate wavelength"}), None).unwrap();
        assert_eq!(out["result"]["status"], "needs_model");
    }
    #[test]
    fn conflicting_conversion_inputs_refuse_even_with_followup_questions() {
        let catalog = json!({"calculator_definitions":[{"id":"dbm_watts","parameters":{"type":"object","properties":{"dbm":{"type":"number"},"watts":{"type":"number","exclusiveMinimum":0}}}}]});
        let response = calculation_response(
            &catalog,
            "calculator: dbm_watts\nparams: {dbm: 0, watts: 2}\nquestions: [Clarify the power]",
        );
        assert_eq!(response["code"], "model_response_invalid");
    }
}
