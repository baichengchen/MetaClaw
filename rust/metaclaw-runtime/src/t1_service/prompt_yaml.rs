//! Original sorted readable YAML rendering for the bounded T1 prompt. Model
//! request text is part of the experiment input, so it is not reformatted by a
//! different YAML emitter. This is an encoder only, never an object loader.
use super::Result;
use serde_json::Value;
fn control(c: char) -> bool {
    (c as u32) < 32 || matches!(c, '\u{7f}' | '\u{85}' | '\u{2028}' | '\u{2029}')
}
fn string(s: &str) -> String {
    let lower = s.to_ascii_lowercase();
    let first = s.chars().next();
    let numeric_text = s.strip_prefix(['-', '+']).unwrap_or(s);
    let numeric = numeric_text
        .chars()
        .next()
        .is_some_and(|c| c.is_ascii_digit())
        || numeric_text
            .strip_prefix('.')
            .is_some_and(|v| v.chars().next().is_some_and(|c| c.is_ascii_digit()));
    let special = lower.trim_start_matches(['-', '+']).trim_start_matches('.');
    let plain = !s.is_empty()
        && s.trim() == s
        && !matches!(s, "---" | "..." | "<<" | "~")
        && !first.is_some_and(|c| "-?:,[]{}#&*!|>'\"%@`".contains(c))
        && !s.contains(['\n', '\r', '\t', '#', '[', ']', '{', '}'])
        && !s.contains(": ")
        && !s.ends_with(':')
        && !s.chars().any(control)
        && !matches!(lower.as_str(), "yes" | "no" | "on" | "off" | "y" | "n")
        && !matches!(
            s,
            "null" | "Null" | "NULL" | "true" | "True" | "TRUE" | "false" | "False" | "FALSE"
        )
        && !matches!(special, "inf" | "nan" | "infinity")
        && !numeric;
    if plain {
        return s.into();
    }
    if !s.chars().any(control) {
        return format!("'{}'", s.replace('\'', "''"));
    }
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
}
fn number(v: &serde_json::Number) -> Result<String> {
    if !v.is_f64() {
        return Ok(v.to_string());
    }
    let n = v
        .as_f64()
        .filter(|n| n.is_finite())
        .ok_or("Nonfinite prompt value")?;
    let raw = format!("{n:?}");
    if let Some((m, e)) = raw.split_once('e') {
        let e = e.parse::<i32>().map_err(|e| e.to_string())?;
        Ok(format!(
            "{}e{:+03}",
            if m.contains('.') {
                m.to_owned()
            } else {
                format!("{m}.0")
            },
            e
        ))
    } else {
        Ok(raw)
    }
}
fn nonempty(v: &Value) -> bool {
    matches!(v,Value::Array(a)if !a.is_empty()) || matches!(v,Value::Object(a)if !a.is_empty())
}
fn render(v: &Value, level: usize, depth: usize, nodes: &mut usize) -> Result<Vec<String>> {
    *nodes += 1;
    if depth > 16 || *nodes > 10000 {
        return Err("Prompt YAML structural bound exceeded".into());
    }
    let prefix = " ".repeat(level);
    match v {
        Value::Null => Ok(vec![format!("{prefix}null")]),
        Value::Bool(v) => Ok(vec![format!("{prefix}{v}")]),
        Value::Number(v) => Ok(vec![format!("{prefix}{}", number(v)?)]),
        Value::String(s) => {
            if depth > 0
                && s.contains('\n')
                && !s.contains('\r')
                && !s.chars().any(|c| c < ' ' && c != '\n' && c != '\t')
            {
                let suffix = if s.ends_with("\n\n") || s.trim_matches('\n').is_empty() {
                    "+"
                } else if s.ends_with('\n') {
                    ""
                } else {
                    "-"
                };
                let mut out = vec![format!("{prefix}|2{suffix}")];
                let mut rows = s.split('\n').collect::<Vec<_>>();
                if s.ends_with('\n') {
                    rows.pop();
                }
                out.extend(rows.into_iter().map(|r| format!("{prefix}  {r}")));
                Ok(out)
            } else {
                Ok(vec![format!("{prefix}{}", string(s))])
            }
        }
        Value::Array(a) => {
            if a.is_empty() {
                return Ok(vec![format!("{prefix}[]")]);
            }
            let mut out = vec![];
            for child in a {
                let rows = render(child, level + 2, depth + 1, nodes)?;
                if matches!(child,Value::Array(a)if !a.is_empty()) {
                    out.push(format!("{prefix}-"));
                    out.extend(rows);
                } else {
                    out.push(format!("{prefix}- {}", &rows[0][level + 2..]));
                    out.extend(rows.into_iter().skip(1).map(|row| {
                        if child.is_string() {
                            row[2..].into()
                        } else {
                            row
                        }
                    }));
                }
            }
            Ok(out)
        }
        Value::Object(o) => {
            if o.is_empty() {
                return Ok(vec![format!("{prefix}{{}}")]);
            }
            let mut out = vec![];
            for (k, v) in o {
                *nodes += 1;
                if *nodes > 10000 {
                    return Err("Prompt YAML node bound exceeded".into());
                }
                let rows = render(v, level + 2, depth + 1, nodes)?;
                if nonempty(v) {
                    out.push(format!("{prefix}{}:", string(k)));
                    out.extend(rows);
                } else {
                    out.push(format!("{prefix}{}: {}", string(k), &rows[0][level + 2..]));
                    out.extend(rows.into_iter().skip(1).map(|r| r[2..].into()));
                }
            }
            Ok(out)
        }
    }
}
pub fn encode(v: &Value) -> Result<String> {
    let out = render(v, 0, 0, &mut 0)?.join("\n") + "\n";
    if out.len() > 16384 {
        return Err("Original model context admission exceeded; no prompt truncation".into());
    }
    Ok(out)
}
