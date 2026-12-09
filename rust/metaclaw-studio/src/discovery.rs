//! Sole Metamaterial discovery command authoring. A review/export does not start
//! work or stand in for the runtime's physical catalogue/model admission.
use crate::{
    model::{Result, Workspace},
    view,
};
use metaclaw_ado::{
    budget::Budget,
    command::{Command, Model, SCHEMA, Search},
    scoring::{Objective, Target},
};
use std::collections::BTreeMap;

pub fn defaults() -> BTreeMap<String, String> {
    [
        ("ado_goal","Improve the sampled S11 at the declared targets using the exact current physical scene."),
        ("ado_model",""),("ado_seed","42"),("ado_designs","4"),("ado_forwards","484"),
        ("ado_model_calls","8"),("ado_seconds","2400"),("ado_eval_timeout","600"),("ado_rounds","64"),("ado_invalid_reply_policy","stop"),("ado_stop_when_met","true"),
        ("ado_verify_designs","1"),("ado_verify_forwards","121"),("ado_verify_seconds","600"),("ado_verify_timeout","600"),
        ("ado_model_timeout","120"),("ado_tolerance_hz","0"),("ado_resolution_db","0.1"),
        ("ado_target1_hz","2450000000"),("ado_target2_hz","5500000000"),("ado_target3_hz","6500000000"),
        ("ado_target1_db","-10"),("ado_target2_db","-10"),("ado_target3_db","-10"),
    ].into_iter().map(|(k,v)|(k.into(),v.into())).collect()
}
pub fn values(draft: Option<&BTreeMap<String, String>>) -> BTreeMap<String, String> {
    let mut v = defaults();
    if let Some(d) = draft {
        for (k, text) in d {
            if v.contains_key(k) {
                v.insert(k.clone(), text.clone());
            }
        }
    }
    v
}
pub fn command(workspace: &Workspace, draft: Option<&BTreeMap<String, String>>) -> Result<Command> {
    let v = values(draft);
    let integer = |k: &str| -> Result<u32> {
        v[k].parse()
            .map_err(|_| format!("{k}: an unsigned whole number is required; draft retained"))
    };
    let number = |k: &str| -> Result<f64> {
        let n: f64 = v[k]
            .parse()
            .map_err(|_| format!("{k}: a finite number is required; draft retained"))?;
        if !n.is_finite() {
            return Err(format!("{k}: finite number required"));
        }
        Ok(n)
    };
    let input = workspace.request()?;
    if input["scene"]["id"] != "metamaterial-antenna" {
        return Err("Discovery review belongs only to the Metamaterial physical scene".into());
    }
    let mut targets = vec![];
    for i in 1..=3 {
        targets.push(Target {
            id: format!("target{i}"),
            frequency_hz: v[&format!("ado_target{i}_hz")]
                .parse()
                .map_err(|_| format!("Target {i}: positive whole Hz required"))?,
            threshold_db: number(&format!("ado_target{i}_db"))?,
        });
    }
    let cmd = Command {
        schema: SCHEMA.into(),
        preset_id: "metamaterial-antenna".into(),
        goal_text: v["ado_goal"].clone(),
        input,
        objective: Objective {
            targets,
            sample_tolerance_hz: v["ado_tolerance_hz"]
                .parse()
                .map_err(|_| "Sample tolerance requires whole Hz")?,
            min_improvement_db: number("ado_resolution_db")?,
        },
        budget: Budget {
            max_design_evaluations: integer("ado_designs")?,
            max_native_forwards: integer("ado_forwards")?,
            max_model_calls: integer("ado_model_calls")?,
            max_active_seconds: number("ado_seconds")?,
            verification_designs: integer("ado_verify_designs")?,
            verification_native_forwards: integer("ado_verify_forwards")?,
            verification_reserve_seconds: number("ado_verify_seconds")?,
            evaluation_timeout_seconds: number("ado_eval_timeout")?,
            verification_timeout_seconds: number("ado_verify_timeout")?,
            model_timeout_seconds: number("ado_model_timeout")?,
        },
        search: Search {
            max_rounds: integer("ado_rounds")?,
            stop_when_targets_met: match v["ado_stop_when_met"].as_str() {"true"=>true,"false"=>false,_=>return Err("Target stopping requires true or false".into())},
            ..Search::default()
        },
        model: Model {
            name: v["ado_model"].clone(),
            master_seed: integer("ado_seed")?,
            repair_attempts: 1,
            unavailable_policy: "stop".into(),
            invalid_reply_policy: v["ado_invalid_reply_policy"].clone(),
        },
    };
    cmd.validate()?;
    let frequencies = cmd.input["scene"]["frequencies_hz"]
        .as_array()
        .ok_or("Scene frequencies absent")?;
    for target in &cmd.objective.targets {
        if !frequencies
            .iter()
            .filter_map(|f| f.as_u64())
            .any(|f| f.abs_diff(target.frequency_hz) <= cmd.objective.sample_tolerance_hz)
        {
            return Err(format!(
                "{} has no requested RF sample within the declared tolerance; scene sweep was not changed",
                target.id
            ));
        }
    }
    if cmd.budget.max_native_forwards < frequencies.len() as u32 {
        return Err("Native-forward allowance cannot cover one full declared RF sweep; no frequencies were removed".into());
    }
    Ok(cmd)
}
pub fn render(draft: Option<&BTreeMap<String, String>>, disabled: bool) -> String {
    let values = values(draft);
    let field = |key: &str, label: &str| {
        format!(
            "<label>{}<input type=\"text\" data-preset-field=\"{}\" value=\"{}\" {}></label>",
            view::escape(label),
            key,
            view::escape(&values[key]),
            if disabled { "disabled" } else { "" }
        )
    };
    let mut h = String::from(
        "<section data-discovery-review=\"true\"><h3>ADO discovery review</h3><p>One discovery owner uses this preset's exact current model. Review and export a bounded command here. Starting requires the runtime's admitted physical edit catalogue, durable campaign runner and configured model provider.</p>",
    );
    h.push_str(&field(
        "ado_goal",
        "Goal (recorded text; targets below define the objective)",
    ));
    h.push_str(&field("ado_model", "Exact configured runtime model name"));
    h.push_str(&format!("<label>After invalid model replies<select data-preset-field=\"ado_invalid_reply_policy\" {}><option value=\"stop\" {}>Stop without another native design</option><option value=\"deterministic_fallback\" {}>Use recorded deterministic fallback</option></select></label>",if disabled{"disabled"}else{""},if values["ado_invalid_reply_policy"]=="stop"{"selected"}else{""},if values["ado_invalid_reply_policy"]=="deterministic_fallback"{"selected"}else{""}));
    h.push_str(&format!("<label>When all sampled targets are met<select data-preset-field=\"ado_stop_when_met\" {}><option value=\"true\" {}>Stop discovery</option><option value=\"false\" {}>Continue within declared rounds and budget</option></select></label>",if disabled{"disabled"}else{""},if values["ado_stop_when_met"]=="true"{"selected"}else{""},if values["ado_stop_when_met"]=="false"{"selected"}else{""}));
    h.push_str("<details open><summary>Sampled S11 targets</summary>");
    for i in 1..=3 {
        h.push_str(&field(
            &format!("ado_target{i}_hz"),
            &format!("Target {i} frequency (Hz)"),
        ));
        h.push_str(&field(
            &format!("ado_target{i}_db"),
            &format!("Target {i} threshold (dB)"),
        ));
    }
    h.push_str(&field(
        "ado_tolerance_hz",
        "Nearest requested sample tolerance (Hz)",
    ));
    h.push_str(&field(
        "ado_resolution_db",
        "Required summed S11 improvement (dB)",
    ));
    h.push_str("</details><details><summary>Aggregate allowances and reserve</summary>");
    for (key, label) in [
        (
            "ado_designs",
            "Maximum design evaluations (includes verification)",
        ),
        (
            "ado_forwards",
            "Maximum native frequency forwards (includes verification)",
        ),
        (
            "ado_model_calls",
            "Maximum model calls (includes warm-up and repairs)",
        ),
        ("ado_seconds", "Maximum active campaign seconds"),
        ("ado_eval_timeout", "Evaluation timeout seconds"),
        (
            "ado_verify_designs",
            "Reserved verification design evaluations",
        ),
        (
            "ado_verify_forwards",
            "Reserved verification native forwards",
        ),
        (
            "ado_verify_seconds",
            "Reserved verification seconds",
        ),
        ("ado_verify_timeout", "Verification timeout seconds"),
        ("ado_model_timeout", "Model timeout seconds"),
        ("ado_rounds", "Maximum measured edit rounds after baseline"),
        ("ado_seed", "Deterministic master seed"),
    ] {
        h.push_str(&field(key, label));
    }
    h.push_str("</details><p>Constant loss tangent retains a separate native forward per RF frequency. No field-informed claim is made from requesting a plot; the model must cite admitted current-parent evidence. Qualification requires explicit evaluator verification.</p>");
    h.push_str(&format!("<button data-action=\"preset-discovery-export\" {}>Validate and export discovery command</button></section>",if disabled{"disabled"}else{""}));
    h
}
