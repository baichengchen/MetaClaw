use metaclaw_studio::closed_form as cf;
use serde_json::{Value,json};
#[test]
fn reader_exports_and_unknown_inputs_are_explicit() {
    let query=cf::query(&json!({})).unwrap();
    assert!(query["count"].as_u64().unwrap()>30);
    assert_eq!(cf::query(&json!({"family":"UNKNOWN"})).unwrap()["count"],0);
    assert!(cf::create_skill(&json!({"entryId":"absent","action":"verify"})).is_err());
    let state=cf::initial_state();
    for view in ["catalog","index","audit","api"] {
        let next=cf::apply(&state,&json!({"action":"closed-form-view","value":view})).unwrap();
        assert!(cf::render(&next).contains("closed-form"));
    }
    for document in ["catalog","skills","audit","openapi","evaluators","entry-schema","skill-schema"] {
        let export=cf::export(&json!({"document":document,"format":"json"})).unwrap();
        let expected=match document {"catalog"=>cf::catalog().unwrap(),"skills"=>cf::skills().unwrap(),"audit"=>cf::audit().unwrap(),"openapi"=>cf::openapi().unwrap(),"evaluators"=>cf::evaluators().unwrap(),"entry-schema"=>cf::entry_schema().clone(),_=>cf::skill_schema().clone()};
        same(&serde_json::from_str::<Value>(export["text"].as_str().unwrap()).unwrap(),&expected,document);
    }
}
#[test]
#[ignore="requires retained original Node oracle"]
fn original_reader_contract_and_projection_parity() {
    let path=std::env::var("METACLAW_CLOSED_FORM_ORACLE").expect("original oracle path");
    let v:Value=serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let query=cf::query(&json!({})).unwrap();
    assert_eq!(query["ids"],v["readerIds"],"reader order");
    same(&query["entries"],&v["reader"],"reader content");
    assert_eq!(query["facets"]["applicationDomains"],v["applicationDomains"]);
    for (k,want) in v["contracts"].as_object().unwrap() {assert_eq!(&cf::contracts()[k],want,"contract {k}");}
    for row in v["filters"].as_array().unwrap() {assert_eq!(cf::query(&row["filters"]).unwrap()["ids"],row["ids"],"filter {}",row["filters"]);}
    same(&cf::cross_indices().unwrap(),&v["crossIndices"],"crossIndices");
    for (key,want) in v["skills"].as_object().unwrap() {
        let (entry,action)=key.rsplit_once('.').unwrap();
        same(&cf::create_skill(&json!({"entryId":entry,"action":action})).unwrap(),want,key);
    }
    for row in v["catalogFailures"].as_array().unwrap() {
        let got=cf::validate_catalog(&row["entries"]);
        if row.get("error").is_some(){assert!(got.is_err(),"{}",row["name"]);}else{assert_eq!(got.unwrap(),row["result"],"{}",row["name"]);}
    }
    for row in v["skillFailures"].as_array().unwrap() {
        let got=cf::create_skill(&json!({"entry":row["entry"],"action":row["action"]}));
        if row.get("error").is_some(){assert!(got.is_err(),"{}",row["name"]);}else{assert_eq!(got.unwrap(),row["result"],"{}",row["name"]);}
    }
    for (name,got) in [("catalog",cf::catalog()),("skills",cf::skills()),("audit",cf::audit()),("openapi",cf::openapi()),("evaluators",cf::evaluators())] {
        same(&got.unwrap(),&v["projection"][name],name);
    }
    for (id,want) in v["projection"]["entries"].as_object().unwrap() {assert_eq!(&cf::entry(id).unwrap(),want,"entry {id}");}
}
fn same(got:&Value,want:&Value,path:&str) {
    match(got,want) {
        // JSON has one number domain; integer/exponent spellings are equivalent.
        (Value::Number(g),Value::Number(w))=>assert_eq!(g.as_f64(),w.as_f64(),"{path}"),
        (Value::Object(g),Value::Object(w))=>{assert_eq!(g.keys().collect::<Vec<_>>(),w.keys().collect::<Vec<_>>(),"{path}");for(k,v) in g{same(v,&w[k],&format!("{path}.{k}"));}},
        (Value::Array(g),Value::Array(w))=>{assert_eq!(g.len(),w.len(),"{path}");for(i,(a,b)) in g.iter().zip(w).enumerate(){same(a,b,&format!("{path}[{i}]"));}},
        _=>assert_eq!(got,want,"{path}")
    }
}
