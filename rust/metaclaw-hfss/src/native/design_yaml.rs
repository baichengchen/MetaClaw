//! Canonical, sorted block YAML for the original generated-design protocol.
//! This is product request identity, not an additional audit/checksum workflow.
use serde_json::Value;
pub const ENCODING: &str = "metaclaw.hfss-native-yaml/3";

fn string(s: &str) -> String {
    let lower = s.to_ascii_lowercase();
    let numeric = s
        .strip_prefix('+')
        .or_else(|| s.strip_prefix('-'))
        .unwrap_or(s);
    let special = lower
        .strip_prefix('+')
        .or_else(|| lower.strip_prefix('-'))
        .unwrap_or(&lower);
    let starts_number = numeric.as_bytes().first().is_some_and(u8::is_ascii_digit)
        || numeric
            .strip_prefix('.')
            .and_then(|v| v.as_bytes().first())
            .is_some_and(u8::is_ascii_digit);
    let plain = !s.is_empty()
        && s.trim() == s
        && !["---", "...", "<<", "~"].contains(&s)
        && !s.starts_with([
            '-', '?', ':', ',', '[', ']', '{', '}', '#', '&', '*', '!', '|', '>', '\'', '"', '%',
            '@', '`',
        ])
        && !s.contains(['\n', '\r', '\t', '#', '[', ']', '{', '}'])
        && !s.contains(": ")
        && !s.ends_with(':')
        && !s.chars().any(control)
        && !starts_number
        && ![
            "null", "Null", "NULL", "true", "True", "TRUE", "false", "False", "FALSE",
        ]
        .contains(&s)
        && !["yes", "no", "on", "off", "y", "n"].contains(&lower.as_str())
        && ![".nan", "nan", ".inf", "inf", "infinity"].contains(&special);
    if plain {
        return s.to_string();
    }
    if s.chars().any(control) {
        let mut out = String::from("\"");
        for c in s.chars() {
            match c {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c if control(c) => out.push_str(&format!("\\u{:04x}", c as u32)),
                c => out.push(c),
            }
        }
        out.push('"');
        out
    } else {
        format!("'{}'", s.replace('\'', "''"))
    }
}
fn control(c: char) -> bool {
    c < ' ' || matches!(c, '\u{7f}' | '\u{85}' | '\u{2028}' | '\u{2029}')
}
fn float(f: f64) -> String {
    let raw = format!("{f:?}");
    if let Some((m, e)) = raw.split_once('e') {
        let e: i32 = e.parse().expect("finite Rust exponent");
        format!(
            "{}e{e:+03}",
            if m.contains('.') {
                m.to_string()
            } else {
                format!("{m}.0")
            }
        )
    } else {
        raw
    }
}
pub fn encode(v: &Value) -> Result<String, String> {
    fn render(
        v: &Value,
        level: usize,
        depth: usize,
        count: &mut usize,
    ) -> Result<Vec<String>, String> {
        *count += 1;
        if depth > 64 || *count > 100_000 {
            return Err("Generated design exceeds canonical YAML bounds".into());
        }
        let pad = " ".repeat(level);
        let scalar = match v {
            Value::Null => Some("null".into()),
            Value::Bool(v) => Some(v.to_string()),
            Value::Number(v) => Some(if v.is_f64() {
                float(v.as_f64().ok_or("Nonfinite number")?)
            } else {
                v.to_string()
            }),
            Value::String(s) => {
                if s.contains(['\n', '\r']) {
                    return Err("Generated design identity does not admit multiline strings".into());
                }
                Some(string(s))
            }
            Value::Array(a) if a.is_empty() => Some("[]".into()),
            Value::Object(o) if o.is_empty() => Some("{}".into()),
            _ => None,
        };
        if let Some(s) = scalar {
            return Ok(vec![format!("{pad}{s}")]);
        }
        let mut out = vec![];
        match v {
            Value::Array(a) => {
                for child in a {
                    let rows = render(child, level + 2, depth + 1, count)?;
                    if child.as_array().is_some_and(|a| !a.is_empty()) {
                        out.push(format!("{pad}-"));
                        out.extend(rows);
                    } else {
                        out.push(format!("{pad}- {}", &rows[0][level + 2..]));
                        out.extend(rows.into_iter().skip(1));
                    }
                }
            }
            Value::Object(o) => {
                let mut keys: Vec<_> = o.keys().collect();
                keys.sort();
                for key in keys {
                    *count += 1;
                    let child = &o[key];
                    let rows = render(child, level + 2, depth + 1, count)?;
                    if child.as_object().is_some_and(|a| !a.is_empty())
                        || child.as_array().is_some_and(|a| !a.is_empty())
                    {
                        out.push(format!("{pad}{}:", string(key)));
                        out.extend(rows);
                    } else {
                        out.push(format!("{pad}{}: {}", string(key), &rows[0][level + 2..]));
                    }
                }
            }
            _ => return Err("Unsupported generated design type".into()),
        }
        Ok(out)
    }
    let out = render(v, 0, 0, &mut 0)?.join("\n") + "\n";
    if out.len() > 2 * 1024 * 1024 {
        return Err("Generated design exceeds 2MiB".into());
    }
    Ok(out)
}
pub(crate) fn identity(v: &Value) -> Result<String, String> {
    Ok(crate::session::sha256_hex(
        format!("{ENCODING}\n{}", encode(v)?).as_bytes(),
    ))
}
#[cfg(test)]
mod tests {
    #[test]
    fn original_plain_and_reserved_spelling_rules_remain_distinct() {
        for s in ["TruE", "nuLl", "++1", "+material", "mat_1"] {
            assert_eq!(super::string(s), s);
        }
        for s in [
            "true",
            "FALSE",
            "null",
            "yes",
            "+NaN",
            "-.inf",
            "1 material",
        ] {
            assert_eq!(super::string(s), format!("'{s}'"));
        }
        assert_eq!(super::float(1e-5), "1.0e-05");
    }
}
