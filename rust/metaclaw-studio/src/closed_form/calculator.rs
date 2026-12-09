//! Explicit formula execution, with the same seven admitted SI contracts.
use super::evaluation;
use crate::view::{escape, pretty};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fmt::Write;

#[derive(Clone, Default)]
pub struct Calculator {
    pub selected: String,
    pub drafts: BTreeMap<String, BTreeMap<String, String>>,
    pub result: Option<Value>,
    pub error: Option<String>,
}
impl Calculator {
    pub fn select(&mut self, id: &str) -> Result<(), String> {
        let spec = evaluation::describe(id)?;
        self.drafts.entry(id.into()).or_insert_with(|| {
            spec["input_schema"]["properties"].as_object().unwrap().iter().map(|(key, p)| {
                let v = spec["example_request"]["inputs"].get(key).unwrap_or(&p["default"]);
                (key.clone(), v.as_str().map(str::to_owned).unwrap_or_else(|| if v.is_null() {String::new()} else {v.to_string()}))
            }).collect()
        });
        self.selected = id.into(); self.result = None; self.error = None; Ok(())
    }
    pub fn edit(&mut self, key: &str, text: &str) -> Result<(), String> {
        let draft = self.drafts.get_mut(&self.selected).ok_or("Choose a formula first")?;
        let value = draft.get_mut(key).ok_or("Unknown formula input")?;
        if text.len() > 256 { return Err("Formula input exceeds text limit".into()); }
        *value = text.into(); self.result = None; self.error = None; Ok(())
    }
    pub fn calculate(&mut self) {
        self.result = None;
        let run = || -> Result<Value, String> {
            let spec = evaluation::describe(&self.selected)?;
            let draft = self.drafts.get(&self.selected).ok_or("Choose a formula first")?;
            let mut inputs = serde_json::Map::new();
            for (key, text) in draft {
                let p = &spec["input_schema"]["properties"][key];
                let v = if p["type"] == "string" { Value::String(text.clone()) }
                    else { serde_json::from_str::<Value>(text).map_err(|_|format!("{key} must be a valid SI number"))? };
                inputs.insert(key.clone(), v);
            }
            evaluation::evaluate(&json!({"evaluator":self.selected,"inputs":inputs}))
        };
        match run() { Ok(v) => { self.result = Some(v); self.error = None; }, Err(e) => self.error = Some(e) }
    }
    pub fn render(&self) -> String {
        let mut h = String::from("<section class=\"closed-form-calculator\" aria-label=\"Numerical formula evaluator\"><h2>Calculate an analytical solution</h2><p>SI inputs · peak amplitudes · exp(jωt). These formulas enforce their stated domain. They do not run an antenna solver.</p><label>Formula <select id=\"cf-numeric-formula\" data-cf-numeric=\"formula\"><option value=\"\">Choose a formula</option>");
        for item in evaluation::list_evaluators().as_array().unwrap() {
            let id = item["id"].as_str().unwrap();
            let _ = write!(h,"<option value=\"{}\"{}>{}</option>", escape(id),if self.selected==id {" selected"}else{""},escape(item["name"].as_str().unwrap()));
        }
        h.push_str("</select></label>");
        if let Ok(spec) = evaluation::describe(&self.selected) {
            let _ = write!(h,"<p>{}</p><div class=\"learning-inputs\">",escape(spec["model"].as_str().unwrap_or_default()));
            for (key,p) in spec["input_schema"]["properties"].as_object().unwrap() {
                let text = self.drafts.get(&self.selected).and_then(|d|d.get(key)).map(String::as_str).unwrap_or_default();
                let _ = write!(h,"<label>{} ({})",escape(key),escape(p["unit"].as_str().unwrap_or("SI")));
                if let Some(choices) = p["enum"].as_array() {
                    let _ = write!(h,"<select data-cf-numeric=\"{}\">",escape(key));
                    for c in choices { let c=c.as_str().unwrap(); let _=write!(h,"<option{}>{}</option>",if text==c {" selected"}else{""},escape(c)); }
                    h.push_str("</select>");
                } else {
                    let _ = write!(h,"<input data-cf-numeric=\"{}\" value=\"{}\" type=\"text\" inputmode=\"decimal\">",escape(key),escape(text));
                }
                h.push_str("</label>");
            }
            h.push_str("</div><button data-action=\"closed-calculate\">Calculate formula</button><details><summary>Assumptions, equations and derivation</summary>");
            for key in ["assumptions","equations","proof_outline"] { let _=write!(h,"<h3>{}</h3><ul>",escape(key)); for v in spec[key].as_array().unwrap() {let _=write!(h,"<li>{}</li>",escape(v.as_str().unwrap_or_default()));} h.push_str("</ul>"); }
            h.push_str("</details>");
        }
        h.push_str("<div data-cf-numeric-output>");
        if let Some(e)=&self.error {let _=write!(h,"<p role=\"alert\">{}</p>",escape(e));}
        if let Some(r)=&self.result {let _=write!(h,"<pre>{}</pre><button data-action=\"closed-export-calculation\">Export calculation</button>",escape(&pretty(r)));}
        h.push_str("</div></section>"); h
    }
}

#[cfg(test)] mod tests {
    use super::*;
    #[test] fn edited_input_invalidates_result_and_drafts_survive_selection() {
        let mut c=Calculator::default(); c.select("coax_tem").unwrap(); c.calculate(); assert!(c.result.is_some());
        c.edit("inner_radius_m","invalid").unwrap(); assert!(c.result.is_none()); c.calculate(); assert!(c.error.is_some());
        c.select("fresnel_normal").unwrap(); c.calculate(); assert!(c.result.is_some());
        c.select("coax_tem").unwrap(); assert_eq!(c.drafts["coax_tem"]["inner_radius_m"],"invalid"); assert!(c.result.is_none());
        assert!(c.select("unknown").is_err());
    }
}
