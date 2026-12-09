//! NDJSON software service driver. Only the named inert native executable is admitted.
use metaclaw_runtime::t1_service::{
    Result,
    application::{Config, Reply, Service},
};
use serde_json::{Value, json};
use std::io::{BufRead, Write};
fn main() -> Result<()> {
    let mut lines = std::io::stdin().lock().lines();
    let config: Config = serde_json::from_str(
        &lines
            .next()
            .ok_or("Config missing")?
            .map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    if config
        .native
        .ngspice_executable
        .file_name()
        .and_then(|s| s.to_str())
        != Some("t1_ngspice_fixture.exe")
    {
        return Err("Only inert T1 fixture allowed".into());
    }
    let mut service = Service::open(config.clone())?;
    let mut out = std::io::stdout();
    writeln!(
        out,
        "{}",
        json!({"opened":true,"capabilities":service.capabilities()})
    )
    .map_err(|e| e.to_string())?;
    out.flush().map_err(|e| e.to_string())?;
    for line in lines {
        let v: Value =
            serde_json::from_str(&line.map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        let r: Result<Value> = if let Some(ms) = v["close_bounded_ms"].as_u64() {
            let result = service.close_bounded(std::time::Duration::from_millis(ms));
            Ok(
                json!({"result":result.as_ref().ok(),"error":result.as_ref().err(),"receipt":service.close_receipt()}),
            )
        } else if v["second_owner"] == true {
            Ok(json!({"refused":Service::open(config.clone()).is_err()}))
        } else if v["close"] == true {
            service.close()
        } else if v["receipt"] == true {
            service.poll().map(|()| service.close_receipt())
        } else if v["abort"] == true {
            std::process::exit(37)
        } else if let Some(id) = v["prepare_pilot"].as_str() {
            if service.busy() {
                Err("Fixture cannot prepare an active pilot".into())
            } else {
                use metaclaw_runtime::t1_service::pilot;
                service.dispatch(&format!("campaigns/{id}"), false, None)?;
                let root = config
                    .root
                    .join("p")
                    .join(&id[id.len() - 6..])
                    .join("smoke");
                pilot::initialize(
                    &config,
                    &root,
                    &format!(
                        "t1smk_{}",
                        id.strip_prefix("t1pair_").ok_or("Pair required")?
                    ),
                )
            }
        } else {
            service.dispatch(v["tail"].as_str().ok_or("Tail missing")?,v["post"]==true,v.get("body")).map(|r|match r{Reply::Json(v)=>v,Reply::Artifact{name,content_type,bytes}=>json!({"name":name,"content_type":content_type,"text":String::from_utf8(bytes).unwrap()})})
        };
        writeln!(
            out,
            "{}",
            match r {
                Ok(v) => json!({"ok":v}),
                Err(e) => json!({"error":e}),
            }
        )
        .map_err(|e| e.to_string())?;
        out.flush().map_err(|e| e.to_string())?;
        if v["close"] == true && !service.busy() {
            break;
        }
    }
    Ok(())
}
