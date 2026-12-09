//! Pure analytical evaluator routes; API access still uses normal pairing.
use metaclaw_studio::closed_form::{self as cf,evaluation as ev};
use serde_json::{Value,json};
pub(super) fn dispatch(path:&str,post:bool,body:Value)->Result<Value,String>{
    if post && path=="/api/closed-form/v1/evaluate" {return ev::evaluate(&body);}
    if post {return Err("Unsupported closed-form route or method".into());}
    if path=="/api/closed-form/v1/evaluators.yaml" {return Ok(json!({"schema":ev::SCHEMA,"evaluators":ev::list_evaluators()}));}
    if let Some(id)=path.strip_prefix("/api/closed-form/v1/evaluators/").and_then(|v|v.strip_suffix(".yaml")){return ev::describe(id);}
    match path.strip_prefix("/api/closed-form/v1/").ok_or("Unknown closed-form route")? {
        "catalog.yaml"=>cf::catalog(),"indices.yaml"=>cf::cross_indices(),"audit.yaml"=>cf::audit(),"skills.yaml"=>cf::skills(),"openapi.yaml"=>cf::openapi(),
        tail if tail.starts_with("entries/") && tail.ends_with(".yaml")=>cf::entry(&tail[8..tail.len()-5]),
        _=>Err("Unknown closed-form route".into()),
    }
}
