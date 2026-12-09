//! Read-only original learning resources and bounded CPU tool actions. The
//! package builder is separate; installed execution never imports source Python.
use super::{Result, models::safe};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{fs::File, io::Read, path::PathBuf};
mod assistance;
mod calculator;
mod casefold;
mod papers;
mod terminology;
#[cfg(test)]
mod tests;
mod touchstone;

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub resource_root: PathBuf,
    #[serde(default)]
    pub paper_root: Option<PathBuf>,
}
pub struct Service {
    catalog: Value,
    paper_root: Option<PathBuf>,
}
impl Service {
    pub fn open(config: Config) -> Result<Self> {
        if !config.resource_root.is_absolute() {
            return Err("Installed learning resources require an absolute path".into());
        }
        let path = config.resource_root.join("catalog.json");
        safe(&path)?;
        let mut bytes = Vec::new();
        File::open(path)
            .map_err(|_| "Learning resources are not installed")?
            .take(16 * 1024 * 1024 + 1)
            .read_to_end(&mut bytes)
            .map_err(|_| "Learning resources cannot be read")?;
        if bytes.len() > 16 * 1024 * 1024 {
            return Err("Learning resources exceed bound".into());
        }
        let mut catalog: Value =
            serde_json::from_slice(&bytes).map_err(|_| "Malformed learning resources")?;
        if catalog["schema"] != "metaclaw.learning-resources/1"
            || !catalog["skills"].is_array()
            || !catalog["papers"].is_array()
            || !catalog["taxonomy"].is_array()
            || !catalog["terminology"]["concepts"].is_object()
            || !catalog["terminology"]["solvers"].is_object()
            || catalog["calculator_definitions"]
                .as_array()
                .is_none_or(|a| a.is_empty() || a.len() > 128)
            || !catalog["calculator_argument_order"].is_object()
            || catalog["calculator_system"]
                .as_str()
                .is_none_or(|s| s.is_empty() || s.len() > 8192)
        {
            return Err("Learning resource schema differs".into());
        }
        calculator::merge_runtime_definitions(&mut catalog)?;
        for d in catalog["calculator_definitions"].as_array().unwrap() {
            let id = d["id"].as_str().ok_or("Calculator identifier missing")?;
            let properties = d["parameters"]["properties"]
                .as_object()
                .ok_or("Calculator properties missing")?;
            let order = catalog["calculator_argument_order"][id]
                .as_array()
                .ok_or("Calculator argument order missing")?;
            let ordered = order
                .iter()
                .map(Value::as_str)
                .collect::<Option<std::collections::BTreeSet<_>>>()
                .ok_or("Invalid calculator argument order")?;
            if ordered.len() != order.len()
                || ordered.len() != properties.len()
                || ordered.iter().any(|k| !properties.contains_key(*k))
            {
                return Err("Calculator argument order differs from parameters".into());
            }
        }
        if let Some(root) = &config.paper_root {
            if !root.is_absolute() || !root.is_dir() {
                return Err("Configured local paper library is absent or not absolute".into());
            }
            safe(root)?;
        }
        Ok(Self {
            catalog,
            paper_root: config.paper_root,
        })
    }
    pub fn capabilities(&self) -> Value {
        json!({"schema":"metaclaw.learning-tools/1","configured":true,"skills":self.catalog["skills"].as_array().map(Vec::len),"papers":self.catalog["papers"].as_array().map(Vec::len),"local_paper_files_configured":self.paper_root.is_some(),"calculators":self.catalog["calculator_definitions"].as_array().map(Vec::len),"solver_execution":false,"model_inference":false,"production_python_dependency":false})
    }
    pub fn paper_resource(&self, filename: &str) -> Result<Vec<u8>> {
        if filename.len() > 160
            || !filename.ends_with(".pdf")
            || filename.contains("..")
            || !filename
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
        {
            return Err("A single local PDF filename is required".into());
        }
        let root = self
            .paper_root
            .as_ref()
            .ok_or("Local PDF library is not configured; metadata remains available")?;
        let path = root.join(filename);
        safe(&path)?;
        let actual = path
            .canonicalize()
            .map_err(|_| "Local paper is not present")?;
        if actual.parent()
            != Some(
                root.canonicalize()
                    .map_err(|_| "Paper library disappeared")?
                    .as_path(),
            )
        {
            return Err("Paper escaped configured library".into());
        }
        let mut bytes = Vec::new();
        File::open(actual)
            .map_err(|_| "Paper is not readable")?
            .take(64 * 1024 * 1024 + 1)
            .read_to_end(&mut bytes)
            .map_err(|_| "Paper read failed")?;
        if bytes.len() > 64 * 1024 * 1024 || !bytes.starts_with(b"%PDF-") {
            return Err("Paper exceeds bound or is not a PDF".into());
        }
        Ok(bytes)
    }
    /// GET query parameters arrive as a JSON object from the shared HTTP parser.
    pub fn dispatch(&self, path: &str, post: bool, body: &Value) -> Result<Value> {
        self.dispatch_with_model(path, post, body, None)
    }
    pub fn dispatch_with_model(
        &self,
        path: &str,
        post: bool,
        body: &Value,
        model: Option<&crate::lens_model::Selection>,
    ) -> Result<Value> {
        if path == "/api/calc" && post && body.get("query").is_some() {
            return assistance::calculation(&self.catalog, body, model);
        }
        if path == "/api/terminology/translate" && post && body["model_assist"] == true {
            return assistance::translate(&self.catalog["terminology"], body, model);
        }
        match (path, post) {
            ("/api/suite/learning", false) => Ok(self.capabilities()),
            ("/api/skills", false) => Ok(
                json!({"skills":self.catalog["skills"],"count":self.catalog["skills"].as_array().map(Vec::len)}),
            ),
            ("/api/challenge-index", false) => Ok(
                json!({"success":true,"taxonomy":self.catalog["taxonomy"],"papers":self.catalog["papers"],"total_papers":self.catalog["papers"].as_array().map(Vec::len),"source":self.catalog["source"]}),
            ),
            ("/api/paper-search", true) => papers::search(&self.catalog, body),
            ("/api/touchstone", true) => touchstone::parse(body),
            ("/api/calc", true) => {
                let mut value = calculator::calculate(&self.catalog, body)?;
                if value.get("definitions").is_some() {
                    value["lm"] = json!({"configured":model.is_some(),"provider":model.map(|m|&m.provider),"model":model.map(|m|&m.model),"message":if model.is_some(){"The selected model interprets inputs; reviewed equations perform the calculation."}else{"Chat needs a local model or a connected LM service. You can still use the fixed input forms."}});
                }
                Ok(value)
            }
            ("/api/terminology/search", false) => {
                terminology::search(&self.catalog["terminology"], body)
            }
            ("/api/terminology/translate", true) => {
                terminology::translate(&self.catalog["terminology"], body)
            }
            ("/api/terminology/verify", false) => {
                terminology::verify(&self.catalog["terminology"], body)
            }
            ("/api/terminology/catalog", false) => {
                let mut value = self.catalog["terminology"]["catalog"].clone();
                let include = matches!(
                    body["include_terms"].as_str(),
                    Some("1" | "true" | "yes" | "on")
                ) || body["include_terms"] == true;
                if !include {
                    for s in value["solvers"]
                        .as_array_mut()
                        .ok_or("Terminology roster malformed")?
                    {
                        s.as_object_mut()
                            .ok_or("Vocabulary malformed")?
                            .remove("terms");
                    }
                }
                Ok(
                    json!({"success":true,"catalog":value,"execution_policy":{"mode":"terminology_catalog_only","artifact_translation":false,"solver_execution":false}}),
                )
            }
            _ => Err("Unsupported learning tool route or method".into()),
        }
    }
}
