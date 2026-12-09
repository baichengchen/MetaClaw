//! Bounded pure original-codec oracle. No model, process or ledger work.
use metaclaw_amplifier::{
    Result, raw,
    t1::{campaign, circuit, metrics, model, pilot, records, reports, search},
};
use serde_json::{Value, json};
use std::io::{Read, Write};
fn apply(v: &Value) -> Result<Value> {
    let okay = |r: Result<()>| r.map(|_| json!(true));
    match v["op"].as_str().ok_or("Operation required")? {
        "verification_groups" => metaclaw_amplifier::t1::verification::groups(
            v["members"].as_array().ok_or("Members required")?,
        )
        .map(|v| json!(v)),
        "verification_fresh" => metaclaw_amplifier::t1::verification::fresh(
            v["members"].as_array().ok_or("Members required")?,
            &v["outcome"],
            &v["receipt"],
            v["snapshot"].as_str().ok_or("Snapshot required")?,
        ),
        "study_plan" => metaclaw_amplifier::study60::plan(
            &v["proposal"],
            v["campaign_id"].as_str().ok_or("Campaign required")?,
            v["created_at"].as_str().ok_or("Time required")?,
        ),
        "study_complete" => metaclaw_amplifier::study60::finish_study(
            &v["plan"],
            v["cases"].as_array().ok_or("Cases required")?,
        ),
        "terminal_deck" => metaclaw_amplifier::terminal::compile(
            &v["voltages"],
            &serde_json::from_value::<Vec<f64>>(v["frequencies_Hz"].clone())
                .map_err(|e| e.to_string())?,
        )
        .map(Value::String),
        "reference_deck" => metaclaw_amplifier::terminal::reference_deck(
            &v["fixture"],
            &serde_json::from_value::<Vec<f64>>(v["frequencies_Hz"].clone())
                .map_err(|e| e.to_string())?,
        )
        .map(Value::String),
        "terminal_readback" => metaclaw_amplifier::terminal::readback(
            &serde_json::from_value::<Vec<f64>>(v["frequencies_Hz"].clone())
                .map_err(|e| e.to_string())?,
            &raw::parse(v["op_raw"].as_str().ok_or("DC raw required")?)?,
            |f, c| raw::parse(v["ac_raw"][f][c].as_str().ok_or("AC raw required")?),
            &v["solver"],
        ),
        "reference_readback" => metaclaw_amplifier::terminal::reference_readback(
            &v["fixture"],
            &serde_json::from_value::<Vec<f64>>(v["frequencies_Hz"].clone())
                .map_err(|e| e.to_string())?,
            &raw::parse(v["op_raw"].as_str().ok_or("DC raw required")?)?,
            |f, c| raw::parse(v["ac_raw"][f][c].as_str().ok_or("AC raw required")?),
            &v["solver"],
        ),
        "study_finish" => metaclaw_amplifier::study60::finish_case(
            &v["fixture"],
            &v["direct"],
            &v["active"],
            v["case_id"].as_str().ok_or("Case required")?,
            v["q_reference_Hz"].as_f64().ok_or("Q reference required")?,
        ),
        "study_baseline" => metaclaw_amplifier::study60::baseline(),
        "study_proposal" => metaclaw_amplifier::study60::proposal(&v["proposal"]),
        "study_metrics" => metaclaw_amplifier::study60::metrics(&v["S"]),
        "compose" => metaclaw_amplifier::coupling::compose(
            &serde_json::from_value(v["input"].clone()).map_err(|e| e.to_string())?,
        ),
        "pilot_reference" => okay(pilot::reference(&v["reference"])),
        "pilot_outcome" => {
            pilot::outcome(&v["document"]).map(|(outcome, detail)| json!([outcome, detail]))
        }
        "pilot_public" => pilot::public_report(
            &v["document"],
            v["trials"].as_array().ok_or("Pilot trials missing")?,
            &v["usage"],
            v["pair_id"].as_str().ok_or("Pair missing")?,
        ),
        "pilot_plan" => okay(pilot::validate_plan(&v["plan"])),
        "pilot_next" => pilot::next(
            &v["plan"],
            v["trials"].as_array().ok_or("Pilot trials required")?,
            &v["usage"],
            v["stopped"].as_str(),
            v["at"].as_str().ok_or("Pilot timestamp required")?,
        ),
        "pilot_report" => pilot::report(
            &v["plan"],
            v["trials"].as_array().ok_or("Pilot trials required")?,
            &v["usage"],
            &v["reference"],
            v["stopped"].as_str(),
            v["at"].as_str().ok_or("Pilot timestamp required")?,
        ),
        "report_catalog" => reports::catalog(),
        "report_inputs" => reports::inputs(&v["campaign"]),
        "report_trial" => reports::trial(
            &v["trial"],
            v["charged_index"].as_u64().map(|n| n as usize),
            v["round"].as_u64(),
        ),
        "report_arm" => reports::arm(reports::Arm {
            campaign: &v["campaign"],
            state: v.get("state").filter(|s| !s.is_null()),
            trials: v["trials"].as_array().ok_or("Missing report trials")?,
            usage: &v["usage"],
            terminal: v.get("terminal").filter(|s| !s.is_null()),
            deadline: v["deadline"] == true,
            cancel: v["cancel"] == true,
            live: v["live"] == true,
            blockers: &serde_json::from_value::<Vec<String>>(v["blockers"].clone())
                .map_err(|e| e.to_string())?,
            at: v["at"].as_str().ok_or("Missing report timestamp")?,
        }),
        "campaign" => campaign::create(&v["input"]),
        "validate_campaign" => okay(campaign::validate(&v["input"])),
        "budget" => campaign::budget(&v["input"]),
        "model_evidence" => model::evidence(model::Context {
            campaign: &v["campaign"],
            state: &v["state"],
            parent: v["parent"].as_str().ok_or("Parent required")?,
            round: v["round"].as_u64().ok_or("Round required")?,
            trials: v["trials"].as_array().ok_or("Trials required")?,
            native_used: v["native_used"].as_u64().ok_or("Native count required")?,
            model_used: v["model_used"].as_u64().ok_or("Model count required")?,
            repair: v["repair"].as_str(),
        }),
        "finish_batch" => search::finish_batch(
            &v["campaign"],
            &v["candidate"],
            v["trials"].as_array().ok_or("Trials required")?,
            v["events"].as_array().ok_or("Events required")?,
            v["previous"].as_array().ok_or("Previous events required")?,
            v["charged_arm"].as_u64().ok_or("Charge required")?,
            v["charged_batch"].as_u64().ok_or("Batch charge required")?,
        ),
        "offered" => Ok(json!(search::offered(
            &v["campaign"],
            v["trials"].as_array().ok_or("Trials required")?
        )?)),
        "control_proposal" => Ok(search::control_proposal(
            &v["campaign"],
            v["trials"].as_array().ok_or("Trials required")?,
            v["round"].as_u64().ok_or("Round required")?,
            v["previous"].as_array().ok_or("Previous events required")?,
        )?
        .unwrap_or(Value::Null)),
        "compile_model" => search::compile_model(
            &v["campaign"],
            v["trials"].as_array().ok_or("Trials required")?,
            v["parent"].as_str().ok_or("Parent required")?,
            v["round"].as_u64().ok_or("Round required")?,
            v["execution"].as_str().ok_or("Model execution required")?,
            &v["proposal"],
        ),
        "search_next" => search::next(
            &v["campaign"],
            &v["candidate"],
            v["trials"].as_array().ok_or("Trials required")?,
            v["events"].as_array().ok_or("Events required")?,
            v["previous"].as_array().ok_or("Previous events required")?,
            v["charged_arm"].as_u64().ok_or("Charge required")?,
            v["charged_batch"].as_u64().ok_or("Batch charge required")?,
        ),
        "trial" => okay(records::trial(&v["input"])),
        "checked_trial" => okay(records::checked_trial(&v["input"])),
        "batch" => okay(records::batch(&v["input"])),
        "comparison" => okay(records::comparison(&v["input"])),
        "recheck" => metrics::recheck(&v["input"]),
        "metrics" => metrics::from_network(
            &metrics::network(&v["S"])?,
            v["pdc"].as_f64().ok_or("DC power required")?,
        ),
        "fixture" => circuit::fixture(&v["indices"]),
        "deck" => circuit::deck(&v["indices"]).map(Value::String),
        "finish" => circuit::finish(
            &v["indices"],
            &raw::parse(v["op_raw"].as_str().ok_or("DC raw required")?)?,
            |f, c| raw::parse(v["ac_raw"][f][c].as_str().ok_or("AC raw required")?),
        ),
        "log" => Ok(json!(circuit::log_outcome(
            v["text"].as_str().ok_or("Log text required")?
        ))),
        _ => Err("Unsupported pure T1 operation".into()),
    }
}
fn main() -> Result<()> {
    let mut bytes = vec![];
    std::io::stdin()
        .take(64 * 1024 * 1024 + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    if bytes.len() > 64 * 1024 * 1024 {
        return Err("Oracle request exceeds 64 MiB".into());
    }
    let input: Vec<Value> = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
    if input.len() > 2000 {
        return Err("Oracle operation bound exceeded".into());
    }
    let out = input
        .iter()
        .map(|v| match apply(v) {
            Ok(v) => json!({"ok":v}),
            Err(e) => json!({"error":e}),
        })
        .collect::<Vec<_>>();
    std::io::stdout()
        .write_all(&serde_json::to_vec(&out).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())
}
