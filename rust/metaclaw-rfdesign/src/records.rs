use serde_json::{Value, json};

#[derive(Debug, Clone, PartialEq)]
pub struct Error {
    pub code: String,
    pub message: String,
    pub field_path: String,
    pub related_ids: Vec<String>,
}
pub type Result<T> = std::result::Result<T, Error>;
impl Error {
    pub fn new(code: &str, message: impl Into<String>, path: impl Into<String>) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
            field_path: path.into(),
            related_ids: vec![],
        }
    }
    pub fn related(mut self, ids: Vec<String>) -> Self {
        self.related_ids = ids;
        self
    }
    pub fn issue(&self) -> Value {
        issue(
            &self.code,
            &self.message,
            &self.field_path,
            "error",
            &self.related_ids,
        )
    }
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {} [{}]", self.code, self.message, self.field_path)
    }
}
impl std::error::Error for Error {}
pub fn issue(code: &str, message: &str, path: &str, severity: &str, related: &[String]) -> Value {
    json!({"code":code,"severity":severity,"field_path":path,"message":message,"affected_commands":[],"repair_action":"","related_ids":related})
}
pub fn sorted_issues(mut issues: Vec<Value>) -> Vec<Value> {
    issues.sort_by_key(|v| {
        (
            match v["severity"].as_str() {
                Some("error") => 0,
                Some("warning") => 1,
                _ => 2,
            },
            s(&v["field_path"]).to_owned(),
            s(&v["code"]).to_owned(),
            s(&v["message"]).to_owned(),
        )
    });
    issues
}
pub fn has_errors(issues: &[Value]) -> bool {
    issues.iter().any(|v| v["severity"] == "error")
}
pub fn s(v: &Value) -> &str {
    v.as_str().unwrap_or("")
}
pub fn rows(v: &Value) -> &[Value] {
    v.as_array().map(Vec::as_slice).unwrap_or(&[])
}
pub fn number(v: &Value, path: &str) -> Result<f64> {
    v.as_f64()
        .filter(|v| v.is_finite())
        .ok_or_else(|| Error::new("INVALID_TYPE", "expected a finite number", path))
}
pub fn identifier<'a>(v: &'a Value, path: &str) -> Result<&'a str> {
    let id = s(v);
    let mut chars = id.chars();
    if id.len() > 120
        || !chars.next().is_some_and(|c| c.is_ascii_alphabetic())
        || !chars.all(|c| c.is_ascii_alphanumeric() || "_.:-".contains(c))
    {
        return Err(Error::new(
            "INVALID_IDENTIFIER",
            "expected a stable identifier",
            path,
        ));
    }
    Ok(id)
}
pub fn closed(v: &Value, path: &str, required: &[&str], optional: &[&str]) -> Result<()> {
    let m = v
        .as_object()
        .ok_or_else(|| Error::new("INVALID_TYPE", "expected an object", path))?;
    let unknown: Vec<_> = m
        .keys()
        .filter(|k| !required.contains(&k.as_str()) && !optional.contains(&k.as_str()))
        .cloned()
        .collect();
    if !unknown.is_empty() {
        return Err(Error::new(
            "UNKNOWN_FIELD",
            format!("unrecognized field(s): {}", unknown.join(", ")),
            path,
        ));
    }
    let mut missing: Vec<_> = required
        .iter()
        .filter(|k| !m.contains_key(**k))
        .copied()
        .collect();
    missing.sort();
    if !missing.is_empty() {
        return Err(Error::new(
            "MISSING_FIELD",
            format!("missing field(s): {}", missing.join(", ")),
            path,
        ));
    }
    Ok(())
}
