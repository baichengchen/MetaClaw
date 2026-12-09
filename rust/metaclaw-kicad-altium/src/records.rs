//! Reader of Altium ASCII record lines (PCB ASCII and schematic ASCII), used by the tests to check what the
//! writers produced and to compare with text Altium wrote itself.

/// One record: fields in file order. Keys are kept as written (Altium writes duplicates in a few records).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Record {
    pub fields: Vec<(String, String)>,
}

impl Record {
    /// First value of a key.
    pub fn get(&self, key: &str) -> Option<&str> {
        self.fields
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    /// `RECORD=` value (or `HEADER` for the schematic header line).
    pub fn kind(&self) -> &str {
        self.get("RECORD")
            .or_else(|| self.get("HEADER").map(|_| "HEADER"))
            .unwrap_or("")
    }

    pub fn keys(&self) -> Vec<&str> {
        self.fields.iter().map(|(k, _)| k.as_str()).collect()
    }
}

/// Split a file into records. Lines are LF or CRLF separated; bytes are Latin-1. A line that does not start with
/// `|` or `RECORD=` continues the previous record's last value (Altium's form for values with a line break).
pub fn parse(bytes: &[u8]) -> Vec<Record> {
    let text: String = bytes.iter().map(|b| *b as char).collect();
    let mut out: Vec<Record> = Vec::new();
    for raw in text.split('\n') {
        let line = raw.strip_suffix('\r').unwrap_or(raw);
        if line.is_empty() {
            continue;
        }
        let body = if let Some(s) = line.strip_prefix('|') {
            s
        } else if line.starts_with("RECORD=") {
            line
        } else {
            if let Some(last) = out.last_mut().and_then(|r| r.fields.last_mut()) {
                last.1.push('\n');
                last.1.push_str(line);
            }
            continue;
        };
        let fields = body
            .split('|')
            .map(|kv| match kv.split_once('=') {
                Some((k, v)) => (k.to_string(), v.to_string()),
                None => (kv.to_string(), String::new()),
            })
            .collect();
        out.push(Record { fields });
    }
    out
}

/// Parse `1311.1024mil` (or a plain number of mil) into Coord.
pub fn parse_mil(v: &str) -> Option<i64> {
    let s = v.trim().strip_suffix("mil").unwrap_or(v.trim());
    let neg = s.starts_with('-');
    let s = s.trim_start_matches('-');
    let (int, frac) = s.split_once('.').unwrap_or((s, ""));
    let int: i64 = if int.is_empty() { 0 } else { int.parse().ok()? };
    let mut f = frac.to_string();
    if f.len() > 4 {
        // Altium writes at most 4 decimals for lengths; round anything finer
        let extra: f64 = format!("0.{}", &f[4..]).parse().ok()?;
        f.truncate(4);
        let base: i64 = f.parse().ok()?;
        let c = int * 10_000 + base + if extra >= 0.5 { 1 } else { 0 };
        return Some(if neg { -c } else { c });
    }
    while f.len() < 4 {
        f.push('0');
    }
    let c = int * 10_000 + f.parse::<i64>().ok()?;
    Some(if neg { -c } else { c })
}

/// Parse Altium's float form (`' 2.70000000000000E+0002'`).
pub fn parse_float(v: &str) -> Option<f64> {
    v.trim().parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_records_and_continuations() {
        let t = b"|RECORD=Board|KIND=x\n|RECORD=Text|TEXT=a\nb\nRECORD=Region|KIND=0\r\n";
        let r = parse(t);
        assert_eq!(r.len(), 3);
        assert_eq!(r[1].get("TEXT"), Some("a\nb"));
        assert_eq!(r[2].kind(), "Region");
    }

    #[test]
    fn mil_values() {
        assert_eq!(parse_mil("1311.1024mil"), Some(13_111_024));
        assert_eq!(parse_mil("0mil"), Some(0));
        assert_eq!(parse_mil("-3.937mil"), Some(-39_370));
        assert_eq!(parse_mil("1000"), Some(10_000_000));
        assert_eq!(parse_float(" 2.70000000000000E+0002"), Some(270.0));
    }
}
