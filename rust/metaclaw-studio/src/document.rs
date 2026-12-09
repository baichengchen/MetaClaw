//! Bounded YAML/JSON transport shared by offline desktop workspaces.
use crate::model::Result;
use serde_json::Value;

pub fn decode(text: &str, bytes: usize, nodes: usize) -> Result<Value> {
    if text.len() > bytes {
        return Err(format!(
            "Document exceeds its {} MiB limit",
            bytes / 1024 / 1024
        ));
    }
    let yaml: serde_yaml_ng::Value =
        serde_yaml_ng::from_str(text).map_err(|_| "Invalid YAML/JSON document")?;
    let mut pending = vec![(&yaml, 0)];
    let mut remaining = nodes;
    while let Some((value, depth)) = pending.pop() {
        if remaining == 0 || depth > 64 {
            return Err("Document nesting or node limit exceeded".into());
        }
        remaining -= 1;
        match value {
            serde_yaml_ng::Value::Tagged(_) => return Err("YAML tags are unsupported".into()),
            serde_yaml_ng::Value::Sequence(values) => {
                if values.len() > remaining {
                    return Err("Document node limit exceeded".into());
                }
                pending.extend(values.iter().map(|v| (v, depth + 1)));
            }
            serde_yaml_ng::Value::Mapping(values) => {
                if values.len() > remaining {
                    return Err("Document node limit exceeded".into());
                }
                for (key, value) in values {
                    if !key.is_string() {
                        return Err("Mapping keys must be strings".into());
                    }
                    pending.push((value, depth + 1));
                }
            }
            serde_yaml_ng::Value::Number(value)
                if value.as_f64().is_some_and(|n| !n.is_finite()) =>
            {
                return Err("Nonfinite number".into());
            }
            _ => {}
        }
    }
    serde_json::to_value(yaml).map_err(|_| "Document contains unsupported values".into())
}
