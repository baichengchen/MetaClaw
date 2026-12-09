//! Original local Ollama T1 planner. Inference is an explicitly external service.
//! One exact charged request, no download, model switching, fallback or POST retry.
use super::{Result, ledger, prompt_yaml, store::Store};
use crate::amplifier_service::storage as files;
use metaclaw_amplifier::t1::{model, protocol::*, search};
use metaclaw_contracts::{ApiError, ErrorCode};
use serde_json::{Value, json};
use std::{
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};
pub struct Request<'a> {
    pub root: &'a Path,
    pub campaign: &'a Value,
    pub state: &'a Value,
    pub parent: &'a str,
    pub round: u64,
    pub trials: &'a [Value],
    pub repair: Option<&'a str>,
    pub timeout: u64,
    pub cancel: &'a AtomicBool,
}
pub fn body(campaign: &Value, evidence: &Value, schema: &Value, decision: u64) -> Result<Value> {
    if campaign["planner"]["role"] != "geometry"
        || campaign["planner"]["prompt_profile"] != "rfic_circuit_plan_v1"
        || decision >= 18
    {
        return Err("Original T1 planner contract required".into());
    }
    let content = prompt_yaml::encode(&json!({"evidence":evidence,"response_schema":schema}))?;
    if content.len() + model::PROMPT.len() > 16384 {
        return Err(
            "Required constraints/schema exceed original conservative context bound; no truncation"
                .into(),
        );
    }
    let seed = (42u64 * 1000003 + 10007 + decision) % 2147483647;
    Ok(
        json!({"model":campaign["planner"]["model"],"stream":false,"think":false,"messages":[{"role":"system","content":model::PROMPT},{"role":"user","content":content}],"options":{"temperature":0,"seed":seed,"num_ctx":8192,"num_predict":1024}}),
    )
}
fn reject(code: &str, message: &str) -> (String, String) {
    (code.into(), message.into())
}
fn action(response: &Value, expected: &str) -> std::result::Result<Value, (String, String)> {
    if !response.is_object() || !response["message"].is_object() {
        return Err(reject(
            "MODEL_OUTPUT_INVALID",
            "Ollama must return an object containing an assistant message.",
        ));
    }
    if response["done"] != true
        || response["done_reason"] != "stop"
        || response["message"]
            .get("tool_calls")
            .is_some_and(|v| !v.is_null() && v.as_array().is_none_or(|a| !a.is_empty()))
    {
        return Err(reject(
            "MODEL_OUTPUT_INCOMPLETE",
            "Incomplete, truncated or tool-bearing model output cannot be executed.",
        ));
    }
    if !response["model"].is_null() && response["model"] != expected {
        return Err(reject(
            "MODEL_CHANGED",
            "Ollama returned a different model identity.",
        ));
    }
    let raw = response["message"]["content"]
        .as_str()
        .ok_or_else(|| reject("MODEL_OUTPUT_INVALID", "Text content required"))?;
    if raw.len() > 1 << 20 || raw.contains("```") {
        return Err(reject(
            "MODEL_OUTPUT_INVALID",
            "The original T1 response requires one bare action YAML mapping.",
        ));
    }
    // Only inert primitive values are admitted. Scan YAML token starts before
    // parsing to exclude anchor/alias expansion and tag construction entirely.
    let mut quote = None;
    let mut escaped = false;
    let mut prior = ' ';
    for c in raw.chars() {
        if let Some(q) = quote {
            if q == '"' && c == '\\' && !escaped {
                escaped = true;
                continue;
            }
            if c == q && !escaped {
                quote = None;
            }
            escaped = false;
        } else if matches!(c, '\'' | '"') {
            quote = Some(c);
        } else if matches!(c, '&' | '*' | '!') && (prior.is_whitespace() || "[:,{-".contains(prior))
        {
            return Err(reject(
                "MODEL_OUTPUT_INVALID",
                "Aliases and tags are not supported in model actions; quote literal text.",
            ));
        }
        prior = c;
    }
    let parsed: serde_yaml_ng::Value = serde_yaml_ng::from_str(raw).map_err(|_| {
        reject(
            "MODEL_OUTPUT_INVALID",
            "The model returned malformed action YAML; no transport retry was attempted.",
        )
    })?;
    let value = serde_json::to_value(parsed).map_err(|_| {
        reject(
            "MODEL_OUTPUT_INVALID",
            "Only primitive YAML action data is supported.",
        )
    })?;
    if !value.is_object() {
        return Err(reject("MODEL_OUTPUT_INVALID", "Action mapping required."));
    }
    Ok(value)
}
pub fn propose(store: &mut Store, request: Request<'_>) -> Result<(Value, Value)> {
    let Request {
        root,
        campaign,
        state,
        parent,
        round,
        trials,
        repair,
        timeout,
        cancel,
    } = request;
    if timeout == 0 || timeout > 90 || cancel.load(Ordering::SeqCst) {
        return Err("No admitted T1 model request allowance".into());
    }
    let campaign_id = text(&campaign["id"])?;
    if store.get(campaign_id, None)?.as_ref() != Some(state)
        || state["pending"]["kind"] != "model"
        || state["pending"]["round"] != round
    {
        return Err("Exact durably reserved model operation required".into());
    }
    let usage = ledger::snapshot(store)?;
    let executions = usage["executions"]
        .as_array()
        .ok_or("Ledger inventory required")?;
    let model_used = executions.iter().filter(|e| e["family"] == "model").count() as u64;
    let native_used = executions
        .iter()
        .filter(|e| e["family"] == "t1_trial")
        .count() as u64;
    let evidence = model::evidence(model::Context {
        campaign,
        state,
        parent,
        round,
        trials,
        native_used,
        model_used,
        repair,
    })?;
    let offered = search::offered(campaign, trials)?
        .iter()
        .map(|t| text(&t["id"]).map(str::to_owned))
        .collect::<Result<Vec<_>>>()?;
    let schema = plan_schema(parent, &offered)?;
    let input = body(campaign, &evidence, &schema, model_used)?;
    let candidate = candidate_id("ado", "round", Some(round))?;
    let prefix = format!("{candidate}_m");
    let attempt = 1 + executions
        .iter()
        .filter(|e| {
            e["family"] == "model" && e["case"].as_str().is_some_and(|c| c.starts_with(&prefix))
        })
        .count() as u64;
    if attempt > 3 || state["pending"]["attempt"] != attempt {
        return Err("Model attempt differs from original three-attempt round reservation".into());
    }
    let model = text(&campaign["planner"]["model"])?;
    let endpoint = text(&campaign["planner"]["endpoint"])?;
    crate::lens_model::Selection {
        provider: "ollama".into(),
        model: model.into(),
        base_url: endpoint.into(),
        remote: None,
    }
    .validate()
    .map_err(|e| e.to_string())?;
    let directory = root.join("model-requests");
    files::directory(&directory)?;
    let execution = ledger::reserve(
        store,
        ledger::Request {
            family: "model",
            case: &format!("{prefix}{attempt}"),
            engine: &format!("ollama {model}"),
            timeout,
            heavy: true,
            resources: &json!({"inference_implementation":"external Ollama service","owns_model_server":false}),
            at: &files::now()?,
        },
    )?;
    let relative = format!("model-requests/{}.yaml", text(&execution["id"])?);
    let mut record = json!({"schema":"metahz.rfic-circuit-t1-model-attempt/1","campaign_id":campaign_id,"execution_id":execution["id"],"round":round,"attempt":attempt,"decision_index":model_used,"timeout_seconds":timeout,"offered_trial_ids":offered,"calls":[],"recorded_at":null,"outcome":null,"intervention_code":null,"receipt":null});
    let clock = Instant::now();
    let mut post_entered = false;
    let mut post_returned = false;
    let mut check = || -> std::result::Result<(), ApiError> {
        if cancel.load(Ordering::SeqCst) || clock.elapsed().as_secs_f64() >= timeout as f64 {
            Err(ApiError::new(
                ErrorCode::Cancelled,
                "T1 model request cancelled or allowance elapsed",
            ))
        } else {
            Ok(())
        }
    };
    let result = (|| -> std::result::Result<(Value, Value), (String, String)> {
        let started = files::now().map_err(|e| reject("MODEL_REQUEST_ERROR", &e))?;
        let tags = crate::lens_model::request(
            endpoint,
            "/api/tags",
            None,
            (timeout as f64).min(5.),
            &mut check,
        )
        .map_err(|e| reject("MODEL_UNAVAILABLE", &e.to_string()));
        let entry = match &tags {
            Ok(v) => {
                json!({"path":"/api/tags","timeout_seconds":(timeout as f64).min(5.),"started_at":started,"request":null,"response":{"models":v["models"].as_array().map(|a|a.iter().map(|m|json!({"name":m["name"]})).collect::<Vec<_>>())},"finished_at":files::now().ok()})
            }
            Err((code, error)) => {
                json!({"path":"/api/tags","timeout_seconds":(timeout as f64).min(5.),"started_at":started,"request":null,"transport_error":{"type":"ModelIntervention","code":code,"message":error}})
            }
        };
        record["calls"].as_array_mut().unwrap().push(entry);
        let tags = tags?;
        let models = tags["models"]
            .as_array()
            .filter(|a| a.len() <= 1000)
            .ok_or_else(|| reject("MODEL_CATALOG_INVALID", "Invalid installed model catalog."))?;
        if models.iter().any(|m| {
            m["name"]
                .as_str()
                .is_none_or(|n| n.is_empty() || n.len() > 256)
        }) {
            return Err(reject(
                "MODEL_CATALOG_INVALID",
                "Invalid installed model entry.",
            ));
        }
        let installed=models.iter().find(|m|m["name"]==model&&m.get("remote_host").is_none_or(Value::is_null)&&m.get("remote_model").is_none_or(Value::is_null)&&!model.ends_with("-cloud")).ok_or_else(||reject("MODEL_NOT_INSTALLED","Select the configured installed local model; downloading and switching are disabled."))?;
        let remaining = timeout as f64 - clock.elapsed().as_secs_f64();
        if remaining <= 0. {
            return Err(reject(
                "MODEL_TIME_BUDGET",
                "Model discovery consumed request allowance.",
            ));
        }
        let mut call = json!({"path":"/api/chat","timeout_seconds":remaining,"started_at":files::now().ok(),"request":input});
        // Persist the exact complete request before entering POST. No retry path
        // generates another identity for this same uncertain request.
        files::new(
            &directory.join(format!("{}.request.json", text(&execution["id"]).unwrap())),
            &call,
        )
        .map_err(|e| reject("MODEL_REQUEST_ERROR", &e))?;
        post_entered = true;
        let response =
            crate::lens_model::request(endpoint, "/api/chat", Some(&input), remaining, &mut check)
                .map_err(|e| reject("MODEL_UNAVAILABLE", &e.to_string()));
        match &response {
            Ok(v) => {
                post_returned = true;
                call["response"] = v.clone();
                call["finished_at"] = json!(files::now().ok());
            }
            Err((code, error)) => {
                call["transport_error"] =
                    json!({"type":"ModelIntervention","code":code,"message":error})
            }
        };
        record["calls"].as_array_mut().unwrap().push(call);
        let response = response?;
        let proposal = action(&response, model)?;
        let receipt = json!({"schema_version":"ado.model-receipt.v2","role":"geometry","model":model,"model_digest":installed.get("digest"),"prompt_version":"ado.rfic.circuit-plan.v1","seed":input["options"]["seed"],"options":input["options"],"elapsed_seconds":clock.elapsed().as_secs_f64(),"server_total_duration_ns":response.get("total_duration"),"proposal":proposal,"automatic_retries":0,"execution_id":execution["id"],"offered_trial_ids":offered,"feedback_evaluation_ids":state["evaluations"].as_array().unwrap().iter().map(|e|&e["id"]).collect::<Vec<_>>(),"round":round,"attempt":attempt});
        Ok((proposal, receipt))
    })();
    let unknown = post_entered && !post_returned;
    let returned = match &result {
        Ok((proposal, receipt)) => {
            record["outcome"] = json!("accepted");
            record["receipt"] = receipt.clone();
            let mut receipt = receipt.clone();
            receipt["retained_request"] = json!(relative);
            Ok((proposal.clone(), receipt))
        }
        Err((code, error)) => {
            let rejected =
                ["MODEL_OUTPUT_INVALID", "MODEL_OUTPUT_INCOMPLETE"].contains(&code.as_str());
            record["outcome"] = json!(if rejected {
                "rejected_output"
            } else {
                "fatal_intervention"
            });
            record["intervention_code"] = json!(code);
            record["error"] = json!({"type":"ModelIntervention","message":error});
            if rejected {
                Ok((
                    json!({"invalid_model_output":code,"message":error}),
                    json!({"schema":"metahz.rfic-circuit-t1-model-attempt/1","outcome":"rejected_output","intervention_code":code,"execution_id":execution["id"],"retained_request":relative,"model":model,"feedback_evaluation_ids":state["evaluations"].as_array().unwrap().iter().map(|e|&e["id"]).collect::<Vec<_>>()}),
                ))
            } else {
                Err(format!("{code}: {error}"))
            }
        }
    };
    record["recorded_at"] = json!(files::now()?);
    let bytes =
        metaclaw_contracts::yaml_output::encode(&record, 2 << 20).map_err(|e| e.to_string())?;
    files::save(&root.join(relative), bytes.as_bytes(), false)?;
    ledger::finish(
        store,
        &execution,
        &json!({"socket_closed":true,"owns_model_server":false,"external_completion_unknown":unknown,"error":result.as_ref().err().map(|(code,message)|json!({"type":"ModelIntervention","code":code,"message":message}))}),
        if unknown {
            "completion_unknown"
        } else if returned.is_ok() {
            "process_completed"
        } else {
            "failed_or_interrupted"
        },
        clock.elapsed().as_secs_f64(),
        &files::now()?,
    )?;
    returned
}
