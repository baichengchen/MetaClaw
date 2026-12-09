//! Explicit reconciliation of a cancelled local Ollama request. Never retries
//! inference or refunds its charge. The original failed projection is retained.
use serde_json::{Value, json};
use std::{fs, io::Read, path::Path, time::{SystemTime, UNIX_EPOCH}};
type Result<T> = std::result::Result<T,String>;
const SCHEMA:&str="metaclaw.ado-provider-cancellation-reconciliation/1";
const CANCEL:&str="NativeFailure: Discovery model request cancelled";
const ENDPOINT:&str="http://127.0.0.1:11434";

fn document(path:&Path,limit:u64)->Result<Value>{
    crate::field_view::no_links(path).map_err(|e|e.to_string())?;
    let f=fs::File::open(path).map_err(|e|e.to_string())?;
    if !f.metadata().map_err(|e|e.to_string())?.is_file(){return Err("Reconciliation input is not a regular file".into());}
    let mut bytes=Vec::new();f.take(limit+1).read_to_end(&mut bytes).map_err(|e|e.to_string())?;
    if bytes.len() as u64>limit{return Err("Reconciliation input exceeds bound".into());}
    serde_json::from_slice(&bytes).map_err(|e|e.to_string())
}
pub(super) fn receipt_name(record:&Value)->Result<String> {
    let id=record["id"].as_str().ok_or("Cancelled run ID absent")?;
    let request=record["provider"]["last_request"]["request_id"].as_str().ok_or("Cancelled request ID absent")?;
    let suffix=request.strip_prefix(&format!("{id}-model-")).ok_or("Cancelled request does not belong to this run")?;
    if id.len()!=32 || !id.bytes().all(|c|c.is_ascii_hexdigit()&&!c.is_ascii_uppercase())
        || suffix.len()!=6 || !suffix.bytes().all(|c|c.is_ascii_digit()) {
        return Err("Cancelled request identity is outside the owned model namespace".into());
    }
    Ok(format!("PROVIDER_CANCELLATION-model-{suffix}.json"))
}
fn eligible(record:&Value)->Result<()> {
    receipt_name(record)?;
    if record["status"]!="cleanup_failed" || record["phase"]!="closed"
        || record["budget"]["status"]!="ready" || !record["budget"]["pending"].is_null() || !record["pending"].is_null()
        || record["provider"]["engine"]!="configured_external_ollama_service"
        || record["provider"]["selection"]["provider"]!="ollama"
        || record["provider"]["last_request"]["completion"]!="unknown"
        || record["provider"]["last_request"]["error"]!=CANCEL
        || record["cleanup"]["cleanup_verified"]!=false || record["cleanup"]["unknown_inference"]!=true
        || record["cleanup"]["client_transport_returned"]!=true || record["cleanup"]["transport_cleanup_verified"]!=true
        || record["cleanup"]["server_process_owned"]!=false {
        return Err("Only an exact closed cancelled local model request with settled transport and no pending operation can be reconciled".into());
    }
    Ok(())
}
fn frozen_binding(path:&Path,record:&Value,configured:&Value)->Result<Value>{
    let mut value=document(&path.join("model-service-binding.json"),16384)?;
    // Execution-policy compatibility is separately enforced by the service.
    value.as_object_mut().ok_or("Provider binding is not an object")?.remove("execution_policy");
    let selection=&value["selection"];
    if &value!=configured || value["schema"]!="metaclaw.ado-model-service-binding/1"
        || selection["provider"]!="ollama" || selection["base_url"]!=ENDPOINT
        || !selection["remote"].is_null() || selection["model"]!=record["provider"]["name"]
        || value["context_tokens"]!=record["provider"]["context_tokens"]
        || value["output_tokens"]!=record["provider"]["output_tokens"] {
        return Err("Configured/frozen local endpoint, model or context differs".into());
    }
    Ok(value)
}
fn epoch(date:&str,clock:&str,offset:&str)->Option<f64>{
    let d=date.split('/').map(str::parse::<i64>).collect::<std::result::Result<Vec<_>,_>>().ok()?;
    let t=clock.split(':').map(str::parse::<i64>).collect::<std::result::Result<Vec<_>,_>>().ok()?;
    if d.len()!=3||t.len()!=3||!(1970..=9999).contains(&d[0])||!(1..=12).contains(&d[1])
        ||!(0..24).contains(&t[0])||!(0..60).contains(&t[1])||!(0..60).contains(&t[2])
        ||offset.len()!=6||!offset.is_ascii()||!b"+-".contains(&offset.as_bytes()[0])||&offset[3..4]!=":"
        ||![1usize,2,4,5].iter().all(|i|offset.as_bytes()[*i].is_ascii_digit()) {return None;}
    let days_in_month=[31,if d[0]%4==0&&(d[0]%100!=0||d[0]%400==0){29}else{28},31,30,31,30,31,31,30,31,30,31];
    if !(1..=days_in_month[(d[1]-1)as usize]).contains(&d[2]){return None;}
    let oh=offset[1..3].parse::<i64>().ok()?;let om=offset[4..].parse::<i64>().ok()?;
    if oh>23||om>59{return None;}
    let y=d[0]-i64::from(d[1]<=2);let era=y/400;let yoe=y-era*400;let mp=d[1]+if d[1]>2{-3}else{9};
    let days=era*146097+yoe*365+yoe/4-yoe/100+(153*mp+2)/5+d[2]-1-719468;
    let zone=(oh*60+om)*60*if offset.starts_with('-'){-1}else{1};
    Some((days*86400+t[0]*3600+t[1]*60+t[2]-zone)as f64)
}
fn slot_task(line:&str)->Option<(u64,u64)>{
    let (_,ids)=line.split_once(": id")?;let mut parts=ids.split('|');
    Some((parts.next()?.trim().parse().ok()?,parts.next()?.trim().strip_prefix("task ")?.parse().ok()?))
}
fn number_after(line:&str,key:&str)->Option<u64>{
    line.split_once(key)?.1.split(|c:char|!c.is_ascii_digit()).next()?.parse().ok()
}
fn proof(log:&str,record:&Value,earliest:f64,latest:f64)->Result<Value>{
    eligible(record)?;
    if !earliest.is_finite()||!latest.is_finite()||earliest>latest{return Err("Invalid retained request interval".into());}
    let lines=log.lines().collect::<Vec<_>>();
    let chats=lines.iter().enumerate().filter(|(_,l)|l.starts_with("[GIN]")&&l.contains("POST")&&l.contains("\"/api/chat\"")).map(|(i,_)|i).collect::<Vec<_>>();
    let end=*chats.last().ok_or("No completed local model request")?;
    let endpoint=lines[..end].iter().rev().find_map(|l|l.split_once("OLLAMA_HOST:").map(|(_,v)|v.split(|c:char|c.is_ascii_whitespace()||c==']').next().unwrap_or(""))).ok_or("Log endpoint absent")?;
    if endpoint!=ENDPOINT{return Err("Ollama log endpoint differs".into());}
    let offset=lines[..end].iter().rev().find_map(|l|l.strip_prefix("time=").and_then(|s|s.split_whitespace().next()).and_then(|s|s.get(s.len().checked_sub(6)?..))).ok_or("Log timezone absent")?;
    let gin_time=|line:&str|->Option<f64>{let first=line.split('|').next()?;let parts=first.split_whitespace().collect::<Vec<_>>();if parts.len()!=4{return None;}epoch(parts[1],parts[3],offset)};
    let completed=gin_time(lines[end]).ok_or("Malformed server completion time")?;
    if completed+1.<earliest||completed>latest+1.{return Err("Server completion outside exact charged request interval".into());}
    let matching=chats.iter().filter(|i|gin_time(lines[**i]).is_some_and(|t|t>=earliest-1.&&t<=latest+1.)).copied().collect::<Vec<_>>();
    if matching!=[end]{return Err("Several HTTP requests could match this cancellation".into());}
    let fields=lines[end].split('|').map(str::trim).collect::<Vec<_>>();
    if fields.len()!=5||fields[1]!="500"||fields[3]!="127.0.0.1"{return Err("Final request is not the cancelled local HTTP500".into());}
    let elapsed=fields[2].strip_suffix('s').and_then(|v|v.trim().parse::<f64>().ok()).ok_or("Server duration absent")?;
    let expected=record["provider"]["last_request"]["elapsed_seconds"].as_f64().ok_or("Client duration absent")?;
    if !elapsed.is_finite()||!expected.is_finite()||elapsed<=0.||(elapsed-expected).abs()>0.1{return Err("Client/server request durations differ".into());}
    let start=lines[..end].iter().rposition(|l|l.contains("new prompt, n_ctx_slot = ")).ok_or("Prompt identity absent")?;
    let owner=slot_task(lines[start]).ok_or("Prompt slot/task absent")?;
    let context=number_after(lines[start],"n_ctx_slot = ").ok_or("Prompt context absent")?;
    let prompt=number_after(lines[start],"task.n_tokens = ").ok_or("Prompt token count absent")?;
    if Some(context)!=record["provider"]["context_tokens"].as_u64(){return Err("Prompt context differs".into());}
    let model=record["provider"]["name"].as_str().ok_or("Model absent")?;
    let selection=lines[..start].iter().rev().find(|l|l.contains("msg=\"template selection\"")).ok_or("Server model selection absent")?;
    if !selection.contains(&format!("/{model} selected=")){return Err("Server selected a different model".into());}
    let block=&lines[start..];
    if block.iter().filter_map(|l|slot_task(l)).any(|pair|pair!=owner)
        ||block.iter().filter(|l|l.contains("new prompt,")).count()!=1
        ||block.iter().any(|l|l.contains("send_error:")) {return Err("Interleaved task or provider rejection is not this cancellation".into());}
    let cancels=block.iter().enumerate().filter(|(_,l)|l.trim_end().ends_with(&format!("cancel task, id_task = {}",owner.1))).map(|(i,_)|i).collect::<Vec<_>>();
    let releases=block.iter().enumerate().filter(|(_,l)|l.starts_with("slot      release:")&&l.contains("stop processing:")).map(|(i,_)|i).collect::<Vec<_>>();
    let idle=block.iter().enumerate().filter(|(_,l)|l.trim()=="srv  update_slots: all slots are idle").map(|(i,_)|i).collect::<Vec<_>>();
    if cancels.len()!=1||releases.len()!=1||idle.len()!=1||!(cancels[0]<releases[0]&&releases[0]<idle[0])
        ||slot_task(block[releases[0]])!=Some(owner)||number_after(block[releases[0]],"truncated = ")!=Some(0)
        ||block[idle[0]+1..].iter().any(|l|l.contains("processing task")||l.contains("new prompt,")) {
        return Err("Exact cancelled task release followed by all-slots-idle is unproven".into());
    }
    let released=number_after(block[releases[0]],"n_tokens = ").ok_or("Released context count absent")?;
    // Retain enough exact log context to revalidate the attestation without
    // depending on future rotations or unrelated later model requests.
    let proof_log=format!("config OLLAMA_HOST:{endpoint}\n{selection}\n{}",lines[start..].join("\n"));
    Ok(json!({"request_id":record["provider"]["last_request"]["request_id"],"slot_id":owner.0,"task_id":owner.1,
        "model":model,"context_tokens":context,"prompt_context_tokens":prompt,"released_context_tokens":released,
        "server_http_status":500,"server_elapsed_seconds":elapsed,"client_elapsed_seconds":expected,
        "server_completed_epoch_seconds":completed,"charge_epoch_seconds":earliest,"terminal_epoch_seconds":latest,
        "log_endpoint":endpoint,"proof_log":proof_log,"unique_http_completion_in_request_window":true,
        "cancel_release_idle_observed":true,"rejected_before_inference":false,"usable_reply":false,
        "inference_tokens_observed":null,"association":"Unique local completion time/duration, fixed model/context, slot/task sequence; Ollama does not echo application request IDs"}))
}
fn request_interval(path:&Path,record:&Value)->Result<(f64,f64)>{
    let journal=path.join("journal");crate::field_view::no_links(&journal).map_err(|e|e.to_string())?;
    let mut entries=fs::read_dir(&journal).map_err(|e|e.to_string())?.map(|e|e.map(|e|e.path()).map_err(|e|e.to_string())).collect::<Result<Vec<_>>>()?;
    entries.retain(|p|p.file_name().and_then(|n|n.to_str()).is_some_and(|s|s.starts_with("e-")&&s.ends_with(".json")));
    if entries.is_empty()||entries.len()>100_000{return Err("Journal event roster outside bounded reconciliation scope".into());}
    entries.sort();let tail=&entries[entries.len().saturating_sub(32)..];
    let mut charge=None;let mut latest=0f64;
    for p in tail {
        let event=document(p,8<<20)?;
        let modified=fs::metadata(p).and_then(|m|m.modified()).map_err(|e|e.to_string())?.duration_since(UNIX_EPOCH).map_err(|e|e.to_string())?.as_secs_f64();
        latest=latest.max(modified);
        let change=&event["event"]["change"];
        if change["operation"]["request_id"]==record["provider"]["last_request"]["request_id"] {
            if charge.is_some()||change["kind"]!="charge"||change["operation"]["kind"]!="model"||change["operation"]["native_forwards"]!=0{return Err("Exact model charge is absent or ambiguous".into());}
            charge=Some(modified);
        }
    }
    Ok((charge.ok_or("Exact model charge absent from latest32 durable events")?,latest))
}
fn validate_receipt(value:&Value,failed:&Value,binding:&Value)->Result<()> {
    eligible(failed)?;
    if value["schema"]!=SCHEMA||value["retained_record"]!=*failed||value["run_id"]!=failed["id"]
        ||value["request_id"]!=failed["provider"]["last_request"]["request_id"]||value["frozen_provider_binding"]!=*binding
        ||value["native_dispatches"]!=0||value["model_dispatches"]!=0||value["model_calls_refunded"]!=0
        ||value["seconds_refunded"]!=0||value["shared_server_stopped"]!=false {return Err("Cancellation attestation differs from retained failure/binding".into());}
    let evidence=&value["evidence"];
    let again=proof(evidence["proof_log"].as_str().ok_or("Retained cancellation log absent")?,failed,
        evidence["charge_epoch_seconds"].as_f64().ok_or("Charge time absent")?,evidence["terminal_epoch_seconds"].as_f64().ok_or("Terminal time absent")?)?;
    if again!=*evidence{return Err("Retained cancellation proof is inconsistent".into());}
    Ok(())
}
pub(super) fn recovered_record(failed:&Value,receipt:&Value)->Result<Value>{
    validate_receipt(receipt,failed,&receipt["frozen_provider_binding"])?;
    let name=receipt_name(failed)?;
    let mut result=failed.clone();let request=receipt["request_id"].clone();
    result["status"]=json!("stopped");result["phase"]=json!("closed");
    result["reason"]=json!("Explicit cancellation reconciliation: local task released and slots idle; original failure and charged budget retained");
    let cleanup=&mut result["cleanup"];
    cleanup["cleanup_verified"]=json!(true);cleanup["unknown_inference"]=json!(false);cleanup["inference_completion_verified"]=json!(true);
    cleanup["reconciliation"]=json!({"schema":SCHEMA,"request_id":request,"receipt":name,"completion":"cancelled_task_released","usable_model_reply":false,"historical_failure_retained":true});
    let parent=failed["beam"].as_array().and_then(|v|v.first()).cloned().unwrap_or(Value::Null);
    result["decisions"].as_array_mut().ok_or("Decision history absent")?.push(json!({"kind":"provider_cancellation_reconciliation","schema":SCHEMA,"request_id":request,"receipt":name,"round":failed["round"],"parent_id":parent,"budget_unchanged":true,"native_dispatches":0,"model_dispatches":0}));
    if result["budget"]!=failed["budget"]||result["candidates"]!=failed["candidates"] {return Err("Reconciliation changed scientific/budget state".into());}
    Ok(result)
}
pub(super) fn read(path:&Path,current:&Value,configured:&Value)->Result<Option<Value>>{
    let file=path.join(receipt_name(current)?);if !file.exists(){return Ok(None);}
    let value=document(&file,16<<20)?;let failed=&value["retained_record"];
    let binding=frozen_binding(path,failed,configured)?;validate_receipt(&value,failed,&binding)?;
    if current!=failed && current!=&recovered_record(failed,&value)? {return Err("Current run differs from exact failed or reconciled projection".into());}
    Ok(Some(value))
}
pub(super) fn reconcile(path:&Path,record:&Value,configured:&Value)->Result<Value>{
    if let Some(value)=read(path,record,configured)?{return Ok(value);}
    eligible(record)?;let binding=frozen_binding(path,record,configured)?;
    let (earliest,latest)=request_interval(path,record)?;
    let log=std::env::var_os("LOCALAPPDATA").map(std::path::PathBuf::from).ok_or("Standard local Ollama log owner absent")?.join("Ollama/server.log");
    crate::field_view::no_links(&log).map_err(|e|e.to_string())?;
    let mut text=String::new();fs::File::open(&log).map_err(|e|e.to_string())?.take(16*1024*1024+1).read_to_string(&mut text).map_err(|e|e.to_string())?;
    if text.len()>16*1024*1024{return Err("Ollama log exceeds bounded cancellation input".into());}
    let evidence=proof(&text,record,earliest,latest)?;
    let value=json!({"schema":SCHEMA,"run_id":record["id"],"request_id":record["provider"]["last_request"]["request_id"],
        "retained_record":record,"frozen_provider_binding":binding,"evidence":evidence,
        "native_dispatches":0,"model_dispatches":0,"model_calls_refunded":0,"seconds_refunded":0,
        "shared_server_stopped":false,"recorded_epoch_ms":SystemTime::now().duration_since(UNIX_EPOCH).map_err(|e|e.to_string())?.as_millis()});
    validate_receipt(&value,record,&binding)?;
    crate::atomic_json_new(&path.join(receipt_name(record)?),&value).map_err(|e|e.to_string())?;
    Ok(value)
}

/// Synthetic fixture uses the production parser and immutable receipt writer;
/// no environment variable, model server or native worker is touched.
#[cfg(test)]
pub(super) fn fixture_receipt(path:&Path,record:&Value,binding:&Value)->Result<Value>{
    let model=record["provider"]["name"].as_str().ok_or("Fixture model absent")?;
    let context=record["provider"]["context_tokens"].as_u64().ok_or("Fixture context absent")?;
    let elapsed=record["provider"]["last_request"]["elapsed_seconds"].as_f64().ok_or("Fixture duration absent")?;
    let log=format!("config OLLAMA_HOST:{ENDPOINT}\ntime=2026-10-17T04:16:51.376-07:00 level=INFO msg=\"template selection\" model=registry.ollama.ai/library/{model} selected=renderer_parser\nslot   operator(): id  0 | task 2057 | new prompt, n_ctx_slot = {context}, n_keep = 4, task.n_tokens = 4810\n[GIN] 2026/10/17 - 04:43:34 | 500 | {elapsed}s | 127.0.0.1 | POST \"/api/chat\"\nsrv          stop: cancel task, id_task = 2057\nslot      release: id  0 | task 2057 | stop processing: n_tokens = 4811, truncated = 0\nsrv  update_slots: all slots are idle\n");
    let time=epoch("2026/10/17","04:43:34","-07:00").unwrap();
    let evidence=proof(&log,record,time-1.,time+1.)?;
    let value=json!({"schema":SCHEMA,"run_id":record["id"],"request_id":record["provider"]["last_request"]["request_id"],"retained_record":record,"frozen_provider_binding":binding,"evidence":evidence,"native_dispatches":0,"model_dispatches":0,"model_calls_refunded":0,"seconds_refunded":0,"shared_server_stopped":false});
    validate_receipt(&value,record,binding)?;
    crate::atomic_json_new(&path.join(receipt_name(record)?),&value).map_err(|e|e.to_string())?;
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn record()->Value{json!({"id":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","status":"cleanup_failed","phase":"closed","round":88,"beam":["c000042"],"decisions":[{"round":87}],"candidates":[{"id":"c000042","score":10.}],"budget":{"pending":null,"status":"ready","design_evaluations":89,"model_calls":90,"charged_seconds":1552.3},"pending":null,
        "provider":{"engine":"configured_external_ollama_service","name":"gemma4:26b","context_tokens":8192,"output_tokens":200,"selection":{"provider":"ollama"},"last_request":{"request_id":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-model-000089","completion":"unknown","error":CANCEL,"elapsed_seconds":1.0478391}},
        "cleanup":{"cleanup_verified":false,"unknown_inference":true,"inference_completion_verified":false,"client_transport_returned":true,"transport_cleanup_verified":true,"server_process_owned":false}})}
    const LOG:&str="config OLLAMA_HOST:http://127.0.0.1:11434\ntime=2026-10-17T04:16:51.376-07:00 level=INFO msg=\"template selection\" model=registry.ollama.ai/library/gemma4:26b selected=renderer_parser\nslot   operator(): id  0 | task 2057 | new prompt, n_ctx_slot = 8192, n_keep = 4, task.n_tokens = 4810\n[GIN] 2026/10/17 - 04:43:34 | 500 | 1.0473943s | 127.0.0.1 | POST \"/api/chat\"\nsrv          stop: cancel task, id_task = 2057\nslot      release: id  0 | task 2057 | stop processing: n_tokens = 4811, truncated = 0\nsrv  update_slots: all slots are idle\n";
    fn evidence()->Value{let t=epoch("2026/10/17","04:43:34","-07:00").unwrap();proof(LOG,&record(),t-0.8,t+0.6).unwrap()}
    fn receipt()->Value{json!({"schema":SCHEMA,"run_id":record()["id"],"request_id":record()["provider"]["last_request"]["request_id"],"retained_record":record(),"frozen_provider_binding":{},"evidence":evidence(),"native_dispatches":0,"model_dispatches":0,"model_calls_refunded":0,"seconds_refunded":0,"shared_server_stopped":false})}
    #[test]fn cancelled_release_is_not_rejection_or_refund(){let before=record();let value=evidence();assert_eq!(value["rejected_before_inference"],false);assert_eq!(value["inference_tokens_observed"],Value::Null);let after=recovered_record(&before,&receipt()).unwrap();assert_eq!(before,record());assert_eq!(after["status"],"stopped");for key in ["budget","candidates","round","beam","provider"]{assert_eq!(after[key],before[key]);}assert_eq!(after["decisions"].as_array().unwrap().len(),2);}
    #[test]fn rejects_ambiguous_active_other_task_endpoint_or_model(){let t=epoch("2026/10/17","04:43:34","-07:00").unwrap();for text in [LOG.replace("| 500 |","| 400 |"),LOG.replace("1.0473943s","2.0s"),LOG.replace("gemma4:26b","other:1"),LOG.replace("n_ctx_slot = 8192","n_ctx_slot = 4096"),LOG.replace("release: id  0 | task 2057","release: id  1 | task 2057"),LOG.replace("cancel task, id_task = 2057","cancel task, id_task = 2058"),LOG.replace("all slots are idle","one slot active"),LOG.replace("truncated = 0","truncated = 1"),LOG.replace(ENDPOINT,"http://127.0.0.1:11435"),format!("{LOG}slot launch_slot_: processing task\n"),format!("{LOG}[GIN] 2026/10/17 - 04:43:34 | 500 | 1.0473943s | 127.0.0.1 | POST \"/api/chat\"\n")]{assert!(proof(&text,&record(),t-0.8,t+0.6).is_err(),"{text}");}assert!(proof(LOG,&record(),t+9.,t+10.).is_err());}
    #[test]fn refuses_pending_or_wrong_terminal_and_tampered_attestation(){let t=epoch("2026/10/17","04:43:34","-07:00").unwrap();for key in ["pending","budget"]{let mut r=record();r[key]=json!({"pending":{"operation":"native"}});assert!(proof(LOG,&r,t-0.8,t+0.6).is_err());}let mut r=record();r["status"]=json!("running");assert!(proof(LOG,&r,t-0.8,t+0.6).is_err());let mut v=receipt();v["model_calls_refunded"]=json!(1);assert!(recovered_record(&record(),&v).is_err());let mut v=receipt();v["evidence"]["task_id"]=json!(999);assert!(recovered_record(&record(),&v).is_err());assert!(epoch("2026/02/30","01:00:00","-07:00").is_none());for offset in ["+é000","+-1:00","+01:-1"]{assert!(epoch("2026/10/17","01:00:00",offset).is_none());}}
    #[test]fn later_cancel_keeps_prior_receipt_and_charged_budget_immutable(){
        let owner=Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tmp/ado-cancellation-tests");
        fs::create_dir_all(&owner).unwrap();
        let path=owner.join(format!("{}-{}",std::process::id(),SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()));fs::create_dir(&path).unwrap();
        let first=record();let binding=json!({"schema":"metaclaw.ado-model-service-binding/1","selection":{"provider":"ollama","base_url":ENDPOINT,"model":"gemma4:26b","remote":null},"context_tokens":8192,"output_tokens":200});
        crate::atomic_json_new(&path.join("model-service-binding.json"),&binding).unwrap();
        let a=fixture_receipt(&path,&first,&binding).unwrap();let first_name=receipt_name(&first).unwrap();let bytes=fs::read(path.join(&first_name)).unwrap();
        let prior_stopped=recovered_record(&first,&a).unwrap();assert_eq!(read(&path,&prior_stopped,&binding).unwrap(),Some(a));
        let mut second=first.clone();second["provider"]["last_request"]["request_id"]=json!("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-model-000090");second["budget"]["model_calls"]=json!(91);second["budget"]["charged_seconds"]=json!(1553.4);second["decisions"]=prior_stopped["decisions"].clone();
        assert!(read(&path,&second,&binding).unwrap().is_none());let b=fixture_receipt(&path,&second,&binding).unwrap();let second_name=receipt_name(&second).unwrap();assert_ne!(first_name,second_name);
        let stopped=recovered_record(&second,&b).unwrap();assert_eq!(stopped["budget"],second["budget"]);assert_eq!(read(&path,&stopped,&binding).unwrap(),Some(b));assert_eq!(fs::read(path.join(first_name)).unwrap(),bytes);
        assert_eq!(stopped["decisions"].as_array().unwrap()[..2],prior_stopped["decisions"].as_array().unwrap()[..]);
        let target=path.canonicalize().unwrap();assert!(target.starts_with(owner.canonicalize().unwrap()));fs::remove_dir_all(target).unwrap();
    }
    #[test]#[ignore="Requires explicitly supplied retained cancellation observation"]fn retained_actual_cancellation_is_exact(){let source=std::env::var_os("CANCELLATION_OBSERVATION").unwrap();let retained:Value=serde_json::from_slice(&fs::read(source).unwrap()).unwrap();let failed:Value=serde_json::from_slice(&fs::read(Path::new(&std::env::var_os("CANCELLATION_FAILED_RECORD").unwrap())).unwrap()).unwrap();let log=std::env::var_os("CANCELLATION_SERVER_LOG").unwrap();let e=&retained["evidence"];let p=proof(&fs::read_to_string(log).unwrap(),&failed,e["charge_epoch_seconds"].as_f64().unwrap(),e["terminal_journal_epoch_seconds"].as_f64().unwrap()).unwrap();assert_eq!(p["task_id"],2057);assert_eq!(p["request_id"],failed["provider"]["last_request"]["request_id"]);println!("retained cancellation task={} request={}",p["task_id"],p["request_id"]);}
}
