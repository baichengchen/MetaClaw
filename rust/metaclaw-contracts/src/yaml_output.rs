//! Readable block YAML accepted by MetaClaw's existing bounded YAML reader.
//! In particular, nested lists use explicit indented list blocks, not `- -`.
use crate::ApiError;
use serde_json::Value;
pub fn encode(value: &Value, max_bytes: usize) -> Result<String, ApiError> {
    encode_with_nodes(value, max_bytes, 100000)
}
/// Large numerical results use the same explicit node bound as their reader.
/// Control-message callers retain `encode` and its100000-node limit.
pub fn encode_with_nodes(
    value: &Value,
    max_bytes: usize,
    max_nodes: usize,
) -> Result<String, ApiError> {
    if !(1..=4_500_000).contains(&max_nodes) {
        return Err(ApiError::invalid("Invalid YAML node budget"));
    }
    fn scalar(v: &Value) -> bool {
        !matches!(v,Value::Array(a) if !a.is_empty())
            && !matches!(v,Value::Object(a) if !a.is_empty())
    }
    fn token(v: &Value) -> Result<String, ApiError> {
        serde_json::to_string(v).map_err(ApiError::from)
    }
    fn render(
        v: &Value,
        depth: usize,
        nodes: &mut usize,
        out: &mut String,
        max: usize,
        max_nodes: usize,
    ) -> Result<(), ApiError> {
        *nodes += 1;
        if depth > 64 || *nodes > max_nodes {
            return Err(ApiError::invalid("YAML structural bound exceeded"));
        }
        let prefix = "  ".repeat(depth);
        match v {
            Value::Object(o) if !o.is_empty() => {
                for (k, v) in o {
                    *nodes += 1;
                    out.push_str(&prefix);
                    out.push_str(&token(&Value::String(k.clone()))?);
                    out.push(':');
                    if scalar(v) {
                        out.push(' ');
                        out.push_str(&token(v)?);
                        out.push('\n');
                    } else {
                        out.push('\n');
                        render(v, depth + 1, nodes, out, max, max_nodes)?;
                    }
                }
            }
            Value::Array(a) if !a.is_empty() => {
                for v in a {
                    out.push_str(&prefix);
                    out.push('-');
                    if scalar(v) {
                        *nodes += 1;
                        out.push(' ');
                        out.push_str(&token(v)?);
                        out.push('\n');
                    } else {
                        out.push('\n');
                        render(v, depth + 1, nodes, out, max, max_nodes)?;
                    }
                }
            }
            _ => {
                out.push_str(&prefix);
                out.push_str(&token(v)?);
                out.push('\n');
            }
        }
        if *nodes > max_nodes {
            return Err(ApiError::invalid("YAML structural bound exceeded"));
        }
        if out.len() > max {
            return Err(ApiError::invalid("YAML size bound exceeded"));
        }
        Ok(())
    }
    let mut out = String::new();
    render(value, 0, &mut 0, &mut out, max_bytes, max_nodes)?;
    Ok(out)
}
#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn explicit_nested_sequence_and_quoted_strings() {
        let text = encode(
            &json!({"rows":[[1,-0.0],[2,3]],"name":"true\nquoted: value"}),
            4096,
        )
        .unwrap();
        assert!(text.contains("  -\n    - 1\n    - -0.0\n"));
        assert!(!text.contains("- - "));
        assert!(text.contains("\"true\\nquoted: value\""));
        assert!(encode(&json!([1, 2, 3]), 2).is_err());
    }
    #[test]
    fn numerical_response_has_explicit_nodes_without_relaxing_control_limits() {
        let v = json!({"samples":vec![0.25;100001]});
        assert!(
            encode(&v, 2 << 20)
                .unwrap_err()
                .message
                .contains("structural")
        );
        let raw = encode_with_nodes(&v, 2 << 20, 200000).unwrap();
        assert_eq!(raw.lines().skip(1).map(|line|serde_json::from_str::<f64>(line.trim().strip_prefix("- ").unwrap()).unwrap()).collect::<Vec<_>>(),vec![0.25;100001]);
        assert!(encode_with_nodes(&v, 1024, 200000).is_err());
        assert!(encode_with_nodes(&v, 2 << 20, 4_500_001).is_err());
    }
}
