//! Immutable paired source capture. Each arm owns its own database and budget.
use super::{Result, application::Config, ledger, store::Store};
use crate::amplifier_service::storage as files;
use metaclaw_amplifier::t1::{campaign, protocol::*, reports};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
};
pub const MODELS: [&str; 7] = [
    "ngspice/cornerHBT.lib",
    "ngspice/sg13g2_hbt_mod.lib",
    "ngspice/sg13g2_hbt_mod_mismatch.lib",
    "ngspice/sg13g2_hbt_stat.lib",
    "LICENSE",
    "academy/input_matching.sch",
    "academy/LICENSE",
];
pub fn pair_id(s: &str) -> bool {
    let Some(s) = s.strip_prefix("t1pair_") else {
        return false;
    };
    let b = s.as_bytes();
    b.len() == 25
        && b[8] == b't'
        && b[18] == b'_'
        && b[..8].iter().chain(&b[9..18]).all(u8::is_ascii_digit)
        && b[19..]
            .iter()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(b))
}
pub fn model_name(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 128
        && s.as_bytes()[0].is_ascii_alphanumeric()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._:/-".contains(&b))
}
pub fn directory(root: &Path, id: &str) -> Result<PathBuf> {
    if !pair_id(id) {
        return Err("Invalid paired T1 study identity".into());
    }
    Ok(root.join("p").join(&id[id.len() - 6..]))
}
pub fn new_record(root: &Path, model: &str, run_id: &str) -> Result<Value> {
    if !model_name(model) {
        return Err("Installed local model identifier required".into());
    }
    if fs::read_dir(root.join("catalog"))
        .map_err(|e| e.to_string())?
        .take(128)
        .count()
        >= 128
    {
        return Err("T1 paired-study catalogue bound reached".into());
    }
    let at = files::now()?;
    let stamp = at
        .chars()
        .filter(|c| c.is_ascii_digit() || *c == 'T')
        .collect::<String>()
        .to_ascii_lowercase();
    let suffix = format!("{stamp}_{}", &files::id()?[..6]);
    let id = format!("t1pair_{suffix}");
    let dir = directory(root, &id)?;
    fs::create_dir(&dir).map_err(|e| format!("Cannot reserve new paired study: {e}"))?;
    files::safe(&dir)?;
    Ok(
        json!({"schema":"metahz.rfic-circuit-t1-catalog/1","pair_id":id,"created_at":at,"updated_at":at,"state":"initializing","model":model,"arms":{"control":format!("t1ctl_{suffix}"),"ado":format!("t1ado_{suffix}")},"campaigns":null,"init_run_id":run_id,"comparison_run_id":null,"latest_comparison_run_id":null,"error":null}),
    )
}
pub fn load(root: &Path, id: &str) -> Result<Value> {
    directory(root, id)?;
    let v = files::json(&root.join("catalog").join(format!("{id}.json")), 2 << 20)?;
    if v["schema"] != "metahz.rfic-circuit-t1-catalog/1"
        || v["pair_id"] != id
        || !["initializing", "ready", "init_failed"].contains(&text(&v["state"])?)
        || !model_name(text(&v["model"])?)
    {
        return Err("Invalid retained paired study".into());
    }
    for (arm, prefix) in [("control", "t1ctl_"), ("ado", "t1ado_")] {
        if v["arms"][arm] != format!("{prefix}{}", id.strip_prefix("t1pair_").unwrap()) {
            return Err("Paired arm identity differs".into());
        }
    }
    Ok(v)
}
pub fn save(root: &Path, record: &Value, replace: bool) -> Result<()> {
    let id = text(&record["pair_id"])?;
    directory(root, id)?;
    files::save(
        &root.join("catalog").join(format!("{id}.json")),
        &serde_json::to_vec(record).map_err(|e| e.to_string())?,
        replace,
    )
}
pub fn public(record: &Value) -> Value {
    let mut v = record.clone();
    v["schema"] = json!("metahz.rfic-circuit-t1-pair/1");
    v["searches_frozen"] = json!(!record["comparison_run_id"].is_null());
    v["arms"] = json!({"control":{"campaign_id":record["arms"]["control"]},"ado":{"campaign_id":record["arms"]["ado"]}});
    if v["campaigns"].is_null() {
        v["campaigns"] = json!({"control":null,"ado":null})
    }
    v
}
pub fn initialize(config: &Config, record: &Value) -> Result<Value> {
    let pair = directory(&config.root, text(&record["pair_id"])?)?;
    let mut inputs = json!({});
    // A failed or partial initialization is retained; it is never overwritten.
    for arm in ["control", "ado"] {
        let root = pair.join(arm);
        fs::create_dir(&root).map_err(|e| e.to_string())?;
        capture(config, &root)?;
        let source_identity = json!({"contract_revision":REVISION,"model_revision":MODEL_REVISION,"ngspice_version":config.native.expected_version,"ngspice_executable":config.native.ngspice_executable,"study60_schema":"metahz.rfic-60ghz-circuit-study/1","proposal_bounds":{"cq_ff":[25.0,60.0],"lq_ph":[50.0,130.0],"vcc_v":[1.2,1.5],"vbias_v":[1.05,1.15]}});
        let snapshot = json!({"directory":"snapshot","comparison":"direct_byte_equality","maximum_bytes":67108864,"sources":config.source_files,"models":MODELS});
        let c = campaign::create(
            &json!({"arm":arm,"campaign_id":record["arms"][arm],"pair_id":record["pair_id"],"created_at":files::now()?,"source_identity":source_identity,"snapshot":snapshot,"model":record["model"],"endpoint":config.model_endpoint,"native_timeout_seconds":120}),
        )?;
        files::save_yaml(&root.join("campaign.yaml"), &c, false)?;
        let mut store = Store::open(&root, true, false)?;
        let initialized = ledger::initialize(&mut store, &c["allocation"]);
        let closed = store.close();
        initialized?;
        closed?;
        inputs[arm] = reports::inputs(&c)?;
    }
    Ok(inputs)
}
pub fn capture(config: &Config, root: &Path) -> Result<usize> {
    let mut bytes = 0usize;
    for (live, group, names) in [
        (
            &config.source_root,
            "source",
            config
                .source_files
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>(),
        ),
        (&config.model_root, "models", MODELS.to_vec()),
    ] {
        for name in names {
            super::store::artifact_name(name)?;
            let contents = files::bytes(&live.join(name), 64 << 20)?;
            bytes = bytes
                .checked_add(contents.len())
                .ok_or("Snapshot size overflow")?;
            if bytes > 64 << 20 {
                return Err("T1 source/model snapshot exceeds 64 MiB".into());
            }
            let target = root.join("snapshot").join(group).join(name);
            files::directory(target.parent().ok_or("Snapshot parent missing")?)?;
            files::save(&target, &contents, false)?;
            if files::bytes(&target, 64 << 20)? != contents {
                return Err("Snapshot byte readback differs".into());
            }
        }
    }
    Ok(bytes)
}
pub fn arm_report(root: &Path, live: bool) -> Result<Value> {
    let (report, _) = arm_evidence(root, live)?;
    Ok(report)
}
pub fn arm_evidence(root: &Path, live: bool) -> Result<(Value, Value)> {
    let c = files::yaml(&root.join("campaign.yaml"), 1 << 20)?;
    campaign::validate(&c)?;
    let mut store = Store::open(root, false, true)?;
    let result = (|| -> Result<(Value, Value)> {
        let state = store.get(text(&c["id"])?, None)?;
        let trials = super::journal::Journal::new(&mut store, text(&c["id"])?, text(&c["arm"])?)?
            .trials()?;
        let usage = ledger::snapshot(&store)?;
        let terminal = root.join("arm-terminal.yaml");
        let terminal = if terminal.exists() {
            Some(files::yaml(&terminal, 16 << 10)?)
        } else {
            None
        };
        let at = files::now()?;
        let report = reports::arm(reports::Arm {
            campaign: &c,
            state: state.as_ref(),
            trials: &trials,
            usage: &usage,
            terminal: terminal.as_ref(),
            deadline: root.join("deadline-reached.yaml").exists(),
            cancel: root.join("cancel.requested").exists(),
            live,
            blockers: &[],
            at: &at,
        })?;
        Ok((
            report,
            json!({"campaign":c,"state":state,"trials":trials,"usage":usage,"terminal":terminal,"deadline":root.join("deadline-reached.yaml").exists(),"cancel":root.join("cancel.requested").exists(),"live":live,"at":at}),
        ))
    })();
    let closed = store.close();
    let v = result?;
    closed?;
    Ok(v)
}
pub fn verify_arm_evidence(root: &Path, e: &Value, report: &Value) -> Result<()> {
    let c = files::yaml(&root.join("campaign.yaml"), 1 << 20)?;
    if c != e["campaign"] {
        return Err("Report campaign differs from immutable input".into());
    }
    let mut store = Store::open(root, false, true)?;
    let result = (|| -> Result<()> {
        if !e["state"].is_null()
            && store
                .get(
                    text(&c["id"])?,
                    Some(positive(&e["state"]["revision"], u64::MAX)?),
                )?
                .as_ref()
                != Some(&e["state"])
        {
            return Err("Report state differs from its journal revision".into());
        }
        let trials = e["trials"]
            .as_array()
            .ok_or("Report trial source missing")?;
        for t in trials {
            if store
                .get(text(&t["id"])?, Some(positive(&t["revision"], u64::MAX)?))?
                .as_ref()
                != Some(t)
            {
                return Err("Report trial differs from its journal revision".into());
            }
        }
        let usage = ledger::snapshot(&store)?;
        let old = e["usage"]["executions"]
            .as_array()
            .ok_or("Report execution source missing")?;
        if usage["allocation"] != e["usage"]["allocation"]
            || usage["executions"]
                .as_array()
                .ok_or("Execution inventory missing")?
                .get(..old.len())
                != Some(old.as_slice())
        {
            return Err("Report execution prefix differs from its durable ledger".into());
        }
        let rebuilt = reports::arm(reports::Arm {
            campaign: &c,
            state: e.get("state").filter(|s| !s.is_null()),
            trials,
            usage: &e["usage"],
            terminal: e.get("terminal").filter(|t| !t.is_null()),
            deadline: e["deadline"] == true,
            cancel: e["cancel"] == true,
            live: e["live"] == true,
            blockers: &[],
            at: text(&e["at"])?,
        })?;
        if rebuilt != *report {
            return Err(
                "Stored report differs from exact recorded campaign/trial projection".into(),
            );
        }
        Ok(())
    })();
    let close = store.close();
    result?;
    close
}
