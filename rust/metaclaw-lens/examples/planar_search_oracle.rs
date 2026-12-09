//! Original-controller differential input; explicitly scoped software fixture.
use metaclaw_lens::planar_search as search;
use serde_json::{Value,json};
use std::io::{self,BufRead,Read,Write};
fn run(v:Value)->Result<Value,metaclaw_contracts::ApiError>{
    match v["operation"].as_str(){
        Some("variables")=>Ok(json!(search::variables(&v["scene"],&v["initial"])?)),
        Some("objectives")=>Ok(json!(search::objectives(&v["scene"])?)),
        Some("candidate")=>{
            let specs=search::variables(&v["scene"],&v["initial"])?;
            let vector:Vec<f64>=serde_json::from_value(v["vector"].clone()).map_err(|e|metaclaw_contracts::ApiError::invalid(e.to_string()))?;
            let(s,c)=search::candidate(&v["scene"],&v["initial"],&specs,&vector,4,&mut||Ok(()))?;
            Ok(json!({"scene":s,"candidate":c}))
        },
        Some("score")=>{
            let o=search::objectives(&v["scene"])?;
            let scales=serde_json::from_value(v["scales"].clone()).map_err(|e|metaclaw_contracts::ApiError::invalid(e.to_string()))?;
            Ok(json!(search::score(&v["result"],&o,&scales,v["scene"]["optimization"]["aggregation"].as_str().unwrap_or(""))?))
        },
        _=>Err(metaclaw_contracts::ApiError::invalid("Unknown oracle action"))
    }
}
fn main()->io::Result<()>{
    let mut input=io::stdin().lock();let mut output=io::stdout().lock();
    loop{
        let mut raw=Vec::new();input.by_ref().take(16*1024*1024+1).read_until(b'\n',&mut raw)?;
        if raw.is_empty(){break;}
        if raw.len()>16*1024*1024||!raw.ends_with(b"\n"){return Err(io::Error::other("Bounded complete line required"));}
        let result=serde_json::from_slice(&raw).map_err(|e|metaclaw_contracts::ApiError::invalid(e.to_string())).and_then(run);
        let value=match result{Ok(v)=>json!({"ok":true,"value":v}),Err(e)=>json!({"ok":false,"error":e.message})};
        writeln!(output,"{value}")?;output.flush()?;
    }Ok(())
}
