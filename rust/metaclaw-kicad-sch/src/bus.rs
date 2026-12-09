//! Bus names as KiCad reads them: vectors `D[0..7]`, groups `USB{DP DM}` and bus aliases, with the member
//! net names they stand for (`NET_SETTINGS::ParseBusVector` / `ParseBusGroup`, `SCH_CONNECTION`).

use std::collections::HashMap;

use serde::Serialize;

/// Bus aliases by name (from every file's `bus_alias`).
pub type Aliases = HashMap<String, Vec<String>>;

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub enum BusKind {
    Vector,
    Group,
}

/// A member of a bus connection. `name` is the net (or nested bus) name without the sheet path.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Member {
    pub name: String,
    /// Name without the group prefix, used to match members of groups.
    pub local: String,
    /// Position in a vector bus (from 0), used to match members of vectors.
    pub index: Option<usize>,
    /// Members of a vector nested in a group.
    pub nested: Vec<Member>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Bus {
    pub kind: BusKind,
    pub members: Vec<Member>,
}

impl Bus {
    /// Every net member, nested vectors flattened.
    pub fn nets(&self) -> Vec<&Member> {
        let mut out = Vec::new();
        for m in &self.members {
            if m.nested.is_empty() {
                out.push(m);
            } else {
                out.extend(m.nested.iter());
            }
        }
        out
    }
}

fn is_markup(c: char) -> bool {
    c == '_' || c == '^' || c == '~'
}

/// KiCad's net-name escaping: `/` becomes `{slash}`, line breaks are dropped.
pub fn escape_net_name(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '/' => out.push_str("{slash}"),
            '\n' | '\r' => {}
            c => out.push(c),
        }
    }
    out
}

/// Undo KiCad's escape tokens (`{slash}`, `{backslash}`, ..) before parsing a bus name.
pub fn unescape(s: &str) -> String {
    if !s.contains('{') {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(i) = rest.find('{') {
        out.push_str(&rest[..i]);
        let tail = &rest[i..];
        let token = [
            ("{slash}", "/"),
            ("{backslash}", "\\"),
            ("{lt}", "<"),
            ("{gt}", ">"),
            ("{colon}", ":"),
            ("{dblquote}", "\""),
            ("{quote}", "'"),
            ("{tab}", "\t"),
            ("{return}", "\n"),
            ("{space}", " "),
            ("{comma}", ","),
            ("{brace}", "{"),
        ]
        .iter()
        .find(|(t, _)| tail.starts_with(t));
        match token {
            Some((t, v)) => {
                out.push_str(v);
                rest = &tail[t.len()..];
            }
            None => {
                out.push('{');
                rest = &tail[1..];
            }
        }
    }
    out.push_str(rest);
    out
}

/// `PREFIX[a..b]`: the prefix and the member names, ascending.
pub fn parse_vector(text: &str) -> Option<(String, Vec<String>)> {
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let mut i = 0;
    let mut prefix = String::new();
    let mut nesting = 0i32;
    while i < n {
        let c = chars[i];
        if c == '{' {
            if i > 0 && is_markup(chars[i - 1]) {
                nesting += 1;
            } else {
                return None;
            }
        } else if c == '}' {
            nesting -= 1;
        }
        if c == ' ' || c == ']' {
            return None;
        }
        if c == '[' {
            break;
        }
        prefix.push(c);
        i += 1;
    }
    i += 1;
    if i >= n {
        return None;
    }
    let mut tmp = String::new();
    let mut begin: Option<i64> = None;
    while i < n {
        if chars[i] == '.' && i + 1 < n && chars[i + 1] == '.' {
            begin = tmp.parse().ok();
            i += 2;
            break;
        }
        if !chars[i].is_ascii_digit() {
            return None;
        }
        tmp.push(chars[i]);
        i += 1;
    }
    let begin = begin?;
    tmp.clear();
    if i >= n {
        return None;
    }
    let mut end: Option<i64> = None;
    while i < n {
        if chars[i] == ']' {
            end = tmp.parse().ok();
            i += 1;
            break;
        }
        if !chars[i].is_ascii_digit() {
            return None;
        }
        tmp.push(chars[i]);
        i += 1;
    }
    let end = end?;
    let mut suffix = String::new();
    while i < n {
        match chars[i] {
            '}' => {
                nesting -= 1;
                suffix.push('}');
            }
            '~' => suffix.push('~'),
            _ => return None,
        }
        i += 1;
    }
    if nesting != 0 || begin == end {
        return None;
    }
    let (a, b) = if begin > end {
        (end, begin)
    } else {
        (begin, end)
    };
    if b - a > 100_000 {
        return None;
    }
    let members = (a..=b).map(|k| format!("{prefix}{k}{suffix}")).collect();
    Some((prefix, members))
}

/// `NAME{A B C}` or `{A B}`: the prefix and the member texts (escaped as net names).
pub fn parse_group(text: &str) -> Option<(String, Vec<String>)> {
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let mut i = 0;
    let mut prefix = String::new();
    let mut nesting = 0i32;
    while i < n {
        let c = chars[i];
        if c == '{' {
            if i > 0 && is_markup(chars[i - 1]) {
                nesting += 1;
            } else {
                break;
            }
        } else if c == '}' {
            nesting -= 1;
        }
        if c == ' ' || c == '[' || c == ']' {
            return None;
        }
        prefix.push(c);
        i += 1;
    }
    if nesting != 0 {
        return None;
    }
    i += 1;
    if i >= n {
        return None;
    }
    let mut members = Vec::new();
    let mut tmp = String::new();
    while i < n {
        let c = chars[i];
        if c == '{' {
            if is_markup(chars[i - 1]) {
                nesting += 1;
            } else {
                return None;
            }
        } else if c == '}' {
            if nesting > 0 {
                nesting -= 1;
            } else {
                if !tmp.is_empty() {
                    members.push(escape_net_name(&tmp));
                }
                return Some((prefix, members));
            }
        }
        if c == ' ' || c == ',' {
            if !tmp.is_empty() {
                members.push(escape_net_name(&tmp));
            }
            tmp.clear();
        } else {
            tmp.push(c);
        }
        i += 1;
    }
    None
}

/// The bus a label, sheet pin or bus text stands for; `None` for a plain net name.
pub fn parse_bus(text: &str, aliases: &Aliases) -> Option<Bus> {
    let un = unescape(text);
    if let Some((_, names)) = parse_vector(&un) {
        return Some(Bus {
            kind: BusKind::Vector,
            members: vector_members("", names),
        });
    }
    if let Some((prefix, names)) = parse_group(&un) {
        let pre = if prefix.is_empty() {
            String::new()
        } else {
            format!("{prefix}.")
        };
        let mut members = Vec::new();
        for g in names {
            if let Some(alias) = aliases.get(&g) {
                for a in alias {
                    members.push(group_member(&pre, &escape_net_name(a)));
                }
            } else {
                members.push(group_member(&pre, &g));
            }
        }
        return Some(Bus {
            kind: BusKind::Group,
            members,
        });
    }
    if let Some(alias) = aliases.get(&un) {
        return Some(Bus {
            kind: BusKind::Group,
            members: alias
                .iter()
                .map(|a| group_member("", &escape_net_name(a)))
                .collect(),
        });
    }
    None
}

fn vector_members(prefix: &str, names: Vec<String>) -> Vec<Member> {
    names
        .into_iter()
        .enumerate()
        .map(|(i, n)| Member {
            name: format!("{prefix}{n}"),
            local: n,
            index: Some(i),
            nested: Vec::new(),
        })
        .collect()
}

fn group_member(prefix: &str, text: &str) -> Member {
    match parse_vector(&unescape(text)) {
        Some((_, names)) => Member {
            name: format!("{prefix}{text}"),
            local: text.to_string(),
            index: None,
            nested: vector_members(prefix, names),
        },
        None => Member {
            name: format!("{prefix}{text}"),
            local: text.to_string(),
            index: None,
            nested: Vec::new(),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vectors_and_groups() {
        let (p, m) = parse_vector("D[7..0]").unwrap();
        assert_eq!(p, "D");
        assert_eq!(m.len(), 8);
        assert_eq!(m[0], "D0");
        assert!(parse_vector("D[3..3]").is_none());
        assert!(parse_vector("D0").is_none());
        assert!(parse_vector("A B[0..1]").is_none());
        let (p, m) = parse_group("USB{DP DM}").unwrap();
        assert_eq!(p, "USB");
        assert_eq!(m, vec!["DP", "DM"]);
        assert!(parse_group("~{RESET}").is_none());
        let a = Aliases::new();
        let b = parse_bus("USB{DP D[0..1]}", &a).unwrap();
        let nets: Vec<&str> = b.nets().iter().map(|m| m.name.as_str()).collect();
        assert_eq!(nets, vec!["USB.DP", "USB.D0", "USB.D1"]);
        let mut al = Aliases::new();
        al.insert("DPHY".into(), vec!["C_N".into(), "C_P".into()]);
        let b = parse_bus("CSI{DPHY}", &al).unwrap();
        let nets: Vec<&str> = b.nets().iter().map(|m| m.name.as_str()).collect();
        assert_eq!(nets, vec!["CSI.C_N", "CSI.C_P"]);
        assert!(parse_bus("DPHY", &al).is_some());
        assert!(parse_bus("GND", &al).is_none());
        assert_eq!(escape_net_name("A/B"), "A{slash}B");
        assert_eq!(unescape("A{slash}B{x}"), "A/B{x}");
    }
}
