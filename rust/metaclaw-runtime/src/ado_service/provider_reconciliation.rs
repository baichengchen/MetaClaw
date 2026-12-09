//! Explicit reconciliation of the old HTTP400 context-rejection receipt.
//! The failed journal is immutable. No inference, retry, server stop or model
//! unloading occurs. Other errors and remote providers remain unresolved.
use serde_json::{Value, json};
use std::{
    fs,
    io::Read,
    path::Path,
    time::{SystemTime, UNIX_EPOCH},
};
type Result<T> = std::result::Result<T, String>;
const NAME: &str = "PROVIDER_RECONCILIATION.json";

fn binding(path: &Path, record: &Value) -> Result<Value> {
    let file = path.join("model-service-binding.json");
    crate::field_view::no_links(&file).map_err(|e| e.to_string())?;
    if fs::metadata(&file).map_err(|e| e.to_string())?.len() > 16384 {
        return Err("Oversized frozen model binding".into());
    }
    let value: Value = serde_json::from_slice(&fs::read(file).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    validate_binding(value, record)
}
fn validate_binding(value: Value, record: &Value) -> Result<Value> {
    let selected: crate::lens_model::Selection =
        serde_json::from_value(value["selection"].clone()).map_err(|e| e.to_string())?;
    selected.validate().map_err(|e| e.to_string())?;
    // This legacy compatibility path has evidence for the standard Windows
    // Ollama service only. Alternate loopback servers need their own attestation.
    if value["schema"] != "metaclaw.ado-model-service-binding/1"
        || selected.provider != "ollama"
        || selected.remote.is_some()
        || selected.base_url != "http://127.0.0.1:11434"
        || selected.model != record["provider"]["name"]
        || value["context_tokens"] != record["provider"]["context_tokens"]
        || value["output_tokens"] != record["provider"]["output_tokens"]
    {
        return Err("Frozen endpoint/model/context differs from the local Ollama log owner".into());
    }
    Ok(value)
}

pub(super) fn read(path: &Path, record: &Value) -> Result<Option<Value>> {
    let file = path.join(NAME);
    if !file.exists() {
        return Ok(None);
    }
    crate::field_view::no_links(&file).map_err(|e| e.to_string())?;
    if fs::metadata(&file).map_err(|e| e.to_string())?.len() > 8 << 20 {
        return Err("Oversized provider reconciliation".into());
    }
    let value: Value = serde_json::from_slice(&fs::read(file).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    if value["schema"] != "metaclaw.ado-provider-reconciliation/1"
        || value["retained_record"] != *record
        || value["run_id"] != record["id"]
        || value["cleanup_verified"] != true
        || value["native_dispatches"] != 0
        || value["model_dispatches"] != 0
        || value["evidence"]["rejected_before_inference"] != true
        || value["frozen_provider_binding"] != binding(path, record)?
        || value["evidence"]["log_endpoint"] != "http://127.0.0.1:11434"
    {
        return Err("Provider reconciliation differs from immutable failed record".into());
    }
    Ok(Some(value))
}

fn eligible(record: &Value) -> Result<()> {
    if record["status"] != "cleanup_failed"
        || record["phase"] != "closed"
        || !record["budget"]["pending"].is_null()
        || !record["pending"].is_null()
        || record["provider"]["engine"] != "configured_external_ollama_service"
        || record["provider"]["selection"]["provider"] != "ollama"
        || record["provider"]["last_request"]["completion"] != "unknown"
        || record["provider"]["last_request"]["error"]
            != "NativeFailure: Model HTTP response was not 200; no redirect or fallback allowed"
        || record["cleanup"]["client_transport_returned"] != true
        || record["cleanup"]["transport_cleanup_verified"] != true
        || record["cleanup"]["server_process_owned"] != false
    {
        return Err(
            "Only a closed local Ollama legacy HTTP rejection can use this reconciliation".into(),
        );
    }
    Ok(())
}

// Strict Gregorian UTC conversion for the retained server's timestamp. The
// offset comes from its adjacent RFC3339 line, never the host's current timezone.
fn epoch(date: &str, clock: &str, offset: &str) -> Option<f64> {
    let d: Vec<i64> = date
        .split('/')
        .map(str::parse)
        .collect::<std::result::Result<_, _>>()
        .ok()?;
    let t: Vec<i64> = clock
        .split(':')
        .map(str::parse)
        .collect::<std::result::Result<_, _>>()
        .ok()?;
    if d.len() != 3
        || t.len() != 3
        || !(1970..=9999).contains(&d[0])
        || !(1..=12).contains(&d[1])
        || !(1..=31).contains(&d[2])
        || !(0..24).contains(&t[0])
        || !(0..60).contains(&t[1])
        || !(0..60).contains(&t[2])
        || offset.len() != 6
        || !offset.is_ascii()
        || !b"+-".contains(&offset.as_bytes()[0])
        || &offset[3..4] != ":"
    {
        return None;
    }
    let oh: i64 = offset[1..3].parse().ok()?;
    let om: i64 = offset[4..6].parse().ok()?;
    if oh > 23 || om > 59 {
        return None;
    }
    let y = d[0] - i64::from(d[1] <= 2);
    let era = y / 400;
    let yoe = y - era * 400;
    let mp = d[1] + if d[1] > 2 { -3 } else { 9 };
    let days =
        era * 146097 + yoe * 365 + yoe / 4 - yoe / 100 + (153 * mp + 2) / 5 + d[2] - 1 - 719468;
    let zone = (oh * 60 + om) * 60 * if offset.starts_with('-') { -1 } else { 1 };
    Some((days * 86400 + t[0] * 3600 + t[1] * 60 + t[2] - zone) as f64)
}

fn proof(log: &str, record: &Value, earliest: f64, latest: f64) -> Result<Value> {
    eligible(record)?;
    let lines: Vec<_> = log.lines().collect();
    let end = lines
        .iter()
        .rposition(|v| v.starts_with("[GIN]") && v.contains("POST") && v.contains("\"/api/chat\""))
        .ok_or("No completed model request in local Ollama log")?;
    let log_endpoint = lines[..end]
        .iter()
        .rev()
        .find_map(|line| {
            line.split_once("OLLAMA_HOST:").map(|(_, v)| {
                v.split(|c: char| c.is_ascii_whitespace() || c == ']')
                    .next()
                    .unwrap_or("")
            })
        })
        .ok_or("Ollama service endpoint is absent from its log")?;
    if log_endpoint != "http://127.0.0.1:11434" {
        return Err("Ollama log belongs to a different or unproven endpoint".into());
    }
    let fields: Vec<_> = lines[end].split('|').map(str::trim).collect();
    if fields.len() != 5 || fields[1] != "400" || fields[3] != "127.0.0.1" {
        return Err("Last model request was not an explicit local HTTP400".into());
    }
    let elapsed: f64 = fields[2]
        .strip_suffix('s')
        .and_then(|v| v.trim().parse().ok())
        .ok_or("Missing server elapsed seconds")?;
    let expected = record["provider"]["last_request"]["elapsed_seconds"]
        .as_f64()
        .ok_or("Missing retained request duration")?;
    if !elapsed.is_finite() || (elapsed - expected).abs() > 0.1 {
        return Err("Server rejection duration differs from retained request".into());
    }
    let ts: Vec<_> = fields[0].split_whitespace().collect();
    let offset = lines[..end]
        .iter()
        .rev()
        .find_map(|v| {
            v.strip_prefix("time=")
                .and_then(|v| v.split_whitespace().next())
                .and_then(|v| v.get(v.len().checked_sub(6)?..))
        })
        .ok_or("Missing server timezone")?;
    let time = if ts.len() == 4 {
        epoch(ts[1], ts[3], offset)
    } else {
        None
    }
    .ok_or("Malformed server rejection time")?;
    if time + 1.0 < earliest || time > latest + 2.0 {
        return Err("Server rejection is outside the retained request interval".into());
    }
    let start = lines[..end]
        .iter()
        .rposition(|v| v.contains("new prompt, n_ctx_slot = "))
        .ok_or("Missing original prompt admission")?;
    let context = record["provider"]["context_tokens"]
        .as_u64()
        .ok_or("Missing original context")?;
    if !lines[start].contains(&format!("n_ctx_slot = {context},")) {
        return Err("Log context differs from frozen provider".into());
    }
    let model = record["provider"]["name"]
        .as_str()
        .ok_or("Missing original model")?;
    let selection = lines[..start]
        .iter()
        .rev()
        .find(|v| v.contains("msg=\"template selection\""))
        .ok_or("Missing server model selection")?;
    if !selection.contains(&format!("/{model} selected=")) {
        return Err("Server model differs from retained provider".into());
    }
    let block = &lines[start..end];
    let slot_task = |line: &str| -> Option<(u64, u64)> {
        let (_, ids) = line.split_once(": id")?;
        let mut parts = ids.split('|');
        Some((
            parts.next()?.trim().parse().ok()?,
            parts.next()?.trim().strip_prefix("task ")?.parse().ok()?,
        ))
    };
    let owner = slot_task(lines[start]).ok_or("Missing admitted task/slot identity")?;
    if block
        .iter()
        .filter_map(|v| slot_task(v))
        .any(|ids| ids != owner)
        || block.iter().filter(|v| v.contains("send_error:")).count() != 1
        || !block
            .iter()
            .any(|v| v.contains(&format!("send_error: task id = {}, error:", owner.1)))
        || !block.iter().any(|v| {
            v.trim_end()
                .ends_with(&format!("cancel task, id_task = {}", owner.1))
        })
    {
        return Err("Interleaved or mismatched model task evidence".into());
    }
    let error = block
        .iter()
        .find_map(|v| v.rsplit_once("error: ").map(|(_, e)| e))
        .ok_or("Missing explicit context rejection")?;
    let detail = json!({"status":400,"body_complete":true,"body":{"error":error}});
    if !super::provider::context_rejection(&detail, context as u32)
        || !block.iter().any(|v| {
            slot_task(v) == Some(owner)
                && v.contains("stop processing: n_tokens = 0, truncated = 0")
        })
        || !block
            .last()
            .is_some_and(|v| v.contains("all slots are idle"))
        || lines[end + 1..]
            .iter()
            .any(|v| v.contains("processing task") || v.contains("new prompt,"))
    {
        return Err(
            "Log does not establish zero generation and settled slots for the rejected request"
                .into(),
        );
    }
    Ok(
        json!({"rejected_before_inference":true,"http_error":detail,"server_elapsed_seconds":elapsed,"server_completed_epoch_seconds":time,"log_excerpt":lines[start..=end].join("\n"),"inference_tokens_observed":0,"slot_id":owner.0,"task_id":owner.1,"log_endpoint":log_endpoint}),
    )
}

pub(super) fn reconcile(path: &Path, record: &Value) -> Result<Value> {
    if let Some(saved) = read(path, record)? {
        return Ok(saved);
    }
    eligible(record)?;
    let frozen_binding = binding(path, record)?;
    let journal = path.join("journal");
    let request_id = record["provider"]["last_request"]["request_id"]
        .as_str()
        .ok_or("Missing exact model request")?;
    let mut earliest = None;
    let mut latest = 0f64;
    for item in fs::read_dir(&journal).map_err(|e| e.to_string())? {
        let item = item.map_err(|e| e.to_string())?;
        if !item.file_name().to_string_lossy().starts_with("e-") {
            continue;
        }
        crate::field_view::no_links(&item.path()).map_err(|e| e.to_string())?;
        let meta = item.metadata().map_err(|e| e.to_string())?;
        if meta.len() > 8 << 20 {
            return Err("Oversized journal evidence".into());
        }
        let modified = meta
            .modified()
            .map_err(|e| e.to_string())?
            .duration_since(UNIX_EPOCH)
            .map_err(|e| e.to_string())?
            .as_secs_f64();
        latest = latest.max(modified);
        let event: Value =
            serde_json::from_slice(&fs::read(item.path()).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
        if event["event"]["change"]["operation"]["request_id"] == request_id {
            earliest = Some(modified);
        }
    }
    let log_path = std::env::var_os("LOCALAPPDATA")
        .map(std::path::PathBuf::from)
        .ok_or("Local Ollama log owner unavailable")?
        .join("Ollama/server.log");
    crate::field_view::no_links(&log_path).map_err(|e| e.to_string())?;
    let file = fs::File::open(&log_path).map_err(|e| e.to_string())?;
    let size = file.metadata().map_err(|e| e.to_string())?.len();
    if size > 16 * 1024 * 1024 {
        return Err("Ollama log exceeds bounded reconciliation input".into());
    }
    let mut text = String::new();
    file.take(16 * 1024 * 1024 + 1)
        .read_to_string(&mut text)
        .map_err(|e| e.to_string())?;
    if text.len() > 16 * 1024 * 1024 {
        return Err("Ollama log grew during bounded read".into());
    }
    let evidence = proof(
        &text,
        record,
        earliest.ok_or("Exact request charge absent from journal")?,
        latest,
    )?;
    let value = json!({"schema":"metaclaw.ado-provider-reconciliation/1","run_id":record["id"],"request_id":request_id,"retained_record":record,"frozen_provider_binding":frozen_binding,"evidence":evidence,"cleanup_verified":true,"native_dispatches":0,"model_dispatches":0,"shared_server_stopped":false,"failed_run_status_preserved":true,"recorded_epoch_ms":SystemTime::now().duration_since(UNIX_EPOCH).map_err(|e|e.to_string())?.as_millis()});
    crate::atomic_json_new(&path.join(NAME), &value).map_err(|e| e.to_string())?;
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn record() -> Value {
        json!({"status":"cleanup_failed","phase":"closed","budget":{"pending":null},"pending":null,
            "provider":{"engine":"configured_external_ollama_service","name":"gemma4:26b","context_tokens":4096,"output_tokens":200,"selection":{"provider":"ollama"},"last_request":{"completion":"unknown","error":"NativeFailure: Model HTTP response was not 200; no redirect or fallback allowed","elapsed_seconds":31.3847765}},
            "cleanup":{"client_transport_returned":true,"transport_cleanup_verified":true,"server_process_owned":false}})
    }
    const LOG: &str = "config OLLAMA_HOST:http://127.0.0.1:11434\ntime=2026-10-17T03:52:14.157-07:00 level=INFO msg=\"template selection\" model=registry.ollama.ai/library/gemma4:26b selected=renderer_parser\nslot   operator(): id  0 | task 0 | new prompt, n_ctx_slot = 4096, n_keep = 4, task.n_tokens = 4640\nsrv    send_error: task id = 0, error: request (4640 tokens) exceeds the available context size (4096 tokens), try increasing it\nslot      release: id  0 | task 0 | stop processing: n_tokens = 0, truncated = 0\nsrv          stop: cancel task, id_task = 0\nsrv  update_slots: all slots are idle\n[GIN] 2026/10/17 - 03:52:14 | 400 |   31.3836088s |       127.0.0.1 | POST     \"/api/chat\"\n";
    #[test]
    fn exact_local_rejection_settles_without_changing_failed_record() {
        let original = record();
        let time = epoch("2026/10/17", "03:52:14", "-07:00").unwrap();
        let value = proof(LOG, &original, time - 32., time + 1.).unwrap();
        assert_eq!(value["rejected_before_inference"], true);
        assert_eq!(value["inference_tokens_observed"], 0);
        assert_eq!(original, record());
        assert_eq!(epoch("1970/01/01", "00:00:00", "+00:00"), Some(0.));
    }
    #[test]
    fn ambiguous_unrelated_and_active_requests_remain_blocked() {
        let time = epoch("2026/10/17", "03:52:14", "-07:00").unwrap();
        for text in [LOG.replace("| 400 |","| 500 |"),LOG.replace("31.3836088s","29.0s"),LOG.replace("gemma4:26b","other:1"),LOG.replace("n_tokens = 0, truncated = 0","n_tokens = 100, truncated = 0"),LOG.replace("all slots are idle","one slot is active"),format!("{LOG}slot launch_slot_: processing task\n"),LOG.replace("request (4640 tokens) exceeds the available context size (4096 tokens), try increasing it","out of memory")] {
            assert!(proof(&text,&record(),time-32.,time+1.).is_err());
        }
        assert!(proof(LOG, &record(), time + 5., time + 10.).is_err());
        let mut pending = record();
        pending["budget"]["pending"] = json!({"operation":"native"});
        assert!(proof(LOG, &pending, time - 32., time + 1.).is_err());
        let mut remote = record();
        remote["provider"]["selection"]["provider"] = json!("remote_ollama");
        assert!(proof(LOG, &remote, time - 32., time + 1.).is_err());
    }

    #[test]
    fn malformed_unicode_and_cross_task_or_endpoint_evidence_refuse() {
        assert_eq!(epoch("2026/10/17", "03:52:14", "+é000"), None);
        assert_eq!(epoch("2026/10/17", "03:52:14", "+0é00"), None);
        let time = epoch("2026/10/17", "03:52:14", "-07:00").unwrap();
        for log in [
            LOG.replace(
                "OLLAMA_HOST:http://127.0.0.1:11434",
                "OLLAMA_HOST:http://127.0.0.1:11435",
            ),
            LOG.replace("task id = 0, error:", "task id = 1, error:"),
            LOG.replace("release: id  0 | task 0", "release: id  0 | task 1"),
            LOG.replace("cancel task, id_task = 0", "cancel task, id_task = 1"),
            LOG.replace("release: id  0 | task 0", "release: id  1 | task 0"),
        ] {
            assert!(proof(&log, &record(), time - 32., time + 1.).is_err());
        }
        let binding = json!({"schema":"metaclaw.ado-model-service-binding/1","selection":{"provider":"ollama","model":"gemma4:26b","base_url":"http://127.0.0.1:11434"},"context_tokens":4096,"output_tokens":200});
        assert!(validate_binding(binding.clone(), &record()).is_ok());
        for endpoint in [
            "http://127.0.0.1:11435",
            "http://[::1]:11434",
            "http://localhost:11434",
        ] {
            let mut other = binding.clone();
            other["selection"]["base_url"] = json!(endpoint);
            assert!(validate_binding(other, &record()).is_err());
        }
    }
}
