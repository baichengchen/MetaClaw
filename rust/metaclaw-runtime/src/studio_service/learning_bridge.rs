//! Bounded query decoding for the original learning APIs. Duplicate keys reject.
use serde_json::{Value,Map};
/// A stored paper file below `/papers/`. The bare `/papers/` is the Papers page of the static export, not a paper
/// file: treating it as one made the installed page answer 403 "pairing required" (WEB-065).
pub(super) fn paper_resource(path:&str)->bool {
    let path=path.split('?').next().unwrap_or(path);
    path.strip_prefix("/papers/").is_some_and(|name|!name.is_empty())
}
pub(super) fn owns(path:&str)->bool {
    let path=path.split('?').next().unwrap_or(path);
    matches!(path,"/api/suite/learning"|"/api/skills"|"/api/challenge-index"|"/api/paper-search"|"/api/touchstone"|"/api/calc"|"/api/terminology/search"|"/api/terminology/translate"|"/api/terminology/verify"|"/api/terminology/catalog") || paper_resource(path)
}
pub(super) fn input(path:&str,post:bool,body:Value)->Result<(String,Value),String> {
    let (route,query)=path.split_once('?').unwrap_or((path,""));
    if path.len()>8192 {return Err("Learning URL exceeds limit".into());}
    if post {if !query.is_empty(){return Err("POST query parameters are not supported".into());}return Ok((route.into(),body));}
    if !body.is_null(){return Err("GET requests cannot carry a calculation body".into());}
    let mut values=Map::new();
    for pair in query.split('&').filter(|v|!v.is_empty()) {
        let(k,v)=pair.split_once('=').unwrap_or((pair,""));
        let key=decode(k)?;let value=decode(v)?;
        if key.is_empty() || values.len()>=32 || values.insert(key,Value::String(value)).is_some(){return Err("Empty, duplicate or excess query parameter".into());}
    }
    Ok((route.into(),Value::Object(values)))
}
fn decode(value:&str)->Result<String,String> {
    let mut out=Vec::new();let mut bytes=value.bytes();
    while let Some(b)=bytes.next() {
        out.push(match b {
            b'+'=>b' ',b'%'=>{let a=bytes.next().and_then(|v|(v as char).to_digit(16));let b=bytes.next().and_then(|v|(v as char).to_digit(16));match(a,b){(Some(a),Some(b))=>((a<<4)|b)as u8,_=>return Err("Malformed URL encoding".into())}},
            b=>b,
        });
    }
    let text=String::from_utf8(out).map_err(|_|"Invalid URL text")?;
    if text.chars().any(|c|c=='\0'||c=='\r'||c=='\n'){return Err("Query contains control characters".into());}
    Ok(text)
}
#[cfg(test)]mod tests {
    use super::*;
    #[test]fn query_is_bounded_unambiguous_and_unicode(){
        let(_,v)=input("/api/terminology/search?q=wave+port&solver=hfss&text=%CE%BC",false,Value::Null).unwrap();
        assert_eq!(v["q"],"wave port");assert_eq!(v["text"],"μ");
        for path in ["/api/skills?q=a&q=b","/api/skills?q=%","/api/skills?q=%ff","/api/skills?q=%00"]{assert!(input(path,false,Value::Null).is_err());}
        assert!(input("/api/calc?q=x",true,Value::Null).is_err());
    }
}
#[cfg(test)]
mod paper_route_tests {
    use super::{owns,paper_resource};
    #[test]
    fn the_papers_page_is_not_a_paper_file() {
        assert!(paper_resource("/papers/a.pdf") && owns("/papers/a.pdf"));
        for page in ["/papers/","/papers/?tab=1","/papers"] { assert!(!paper_resource(page) && !owns(page),"{page}"); }
    }
}
