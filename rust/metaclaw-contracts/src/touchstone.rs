//! Original one/two-port Touchstone compatibility plus explicitly bound 1..32
//! single-mode networks for the shared saved-output caller.
//! Saved bytes are an observation, never evidence that this request ran HFSS.
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const MAX_BYTES: usize = 8 * 1024 * 1024;
pub const MAX_PORTS: usize = 32;
type Pair = [f64; 2];
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Network {
    pub schema: String,
    pub path: Option<String>,
    pub header_comments: Vec<String>,
    pub frequency_unit: String,
    pub format: String,
    pub reference_impedance_ohm: f64,
    pub port_count: usize,
    pub port_names: Vec<String>,
    pub port_names_declared: bool,
    pub frequencies_ghz: Vec<f64>,
    pub s_pairs: Vec<Vec<Vec<Pair>>>,
    pub gamma_pairs_per_m: Vec<Vec<Pair>>,
    pub port_impedance_pairs_ohm: Vec<Vec<Pair>>,
}
fn numbers(text: &str) -> Result<Vec<f64>, String> {
    text.split(|c: char| c.is_whitespace() || c == ',')
        .filter(|s| !s.is_empty())
        .map(|s| {
            s.parse::<f64>()
                .ok()
                .filter(|n| n.is_finite())
                .ok_or("Nonfinite or malformed network scalar".into())
        })
        .collect()
}
fn pairs(text: &str) -> Result<Vec<Pair>, String> {
    let n = numbers(text)?;
    if n.is_empty() || n.len() % 2 != 0 {
        return Err("Per-port row requires complex pairs".into());
    }
    Ok(n.as_chunks::<2>().0.to_vec())
}
fn comment_values<'a>(comment: &'a str, prefix: &str) -> Option<&'a str> {
    comment
        .strip_prefix(prefix)
        .filter(|rest| rest.chars().next().is_some_and(char::is_whitespace))
}
pub fn parse(text: &str) -> Result<Network, String> {
    parse_bound(text, None).map(|v| v.0)
}

/// Touchstone 1.x with an explicit port count supplied by the owned caller.
/// Two ports use historical 11,21,12,22 order. Three or more use row-major
/// matrix order, four complex pairs at most per line, one new line per row.
/// See IBIS Touchstone 2.1 pp. 16-19, retained version-1.x rules.
pub fn parse_with_ports(text: &str, ports: usize) -> Result<Network, String> {
    parse_with_si_frequencies(text, ports).map(|v| v.0)
}

/// Native SI frequencies converted once from the declared header unit, before
/// the legacy GHz presentation conversion. Exact RFIC admission uses this to
/// avoid a Hz -> GHz -> Hz round trip. Legacy Network serialization is unchanged.
pub fn parse_with_si_frequencies(text: &str, ports: usize) -> Result<(Network, Vec<f64>), String> {
    if !(1..=MAX_PORTS).contains(&ports) {
        return Err("Explicit Touchstone port count must be 1..32".into());
    }
    parse_bound(text, Some(ports))
}

fn parse_bound(text: &str, bound_ports: Option<usize>) -> Result<(Network, Vec<f64>), String> {
    if text.len() > MAX_BYTES {
        return Err("Touchstone exceeds 8 MiB".into());
    }
    let mut result = Network {
        schema: "metamaxwell.unit-cell-touchstone/1".into(),
        path: None,
        header_comments: vec![],
        frequency_unit: "GHZ".into(),
        format: "MA".into(),
        reference_impedance_ohm: 50.,
        port_count: 0,
        port_names: vec![],
        port_names_declared: false,
        frequencies_ghz: vec![],
        s_pairs: vec![],
        gamma_pairs_per_m: vec![],
        port_impedance_pairs_ohm: vec![],
    };
    let mut option = false;
    let mut frequencies_hz = vec![];
    let mut names = BTreeMap::new();
    let mut gamma: Vec<Option<Vec<Pair>>> = vec![];
    let mut impedance: Vec<Option<Vec<Pair>>> = vec![];
    let mut pending = Vec::<f64>::new();
    for raw in text.trim_start_matches('\u{feff}').lines() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(comment) = line.strip_prefix('!') {
            let comment = comment.trim();
            if matches!(comment, "Gamma" | "Port Impedance") {
                return Err("Empty per-port network comment".into());
            }
            if let Some(rest) = comment.strip_prefix("Port[") {
                let (index, name) = rest.split_once(']').ok_or("Invalid native port roster")?;
                let index: usize = index.parse().map_err(|_| "Invalid native port number")?;
                let name = name
                    .trim()
                    .strip_prefix('=')
                    .ok_or("Invalid native port assignment")?
                    .trim();
                if !(1..=bound_ports.unwrap_or(2)).contains(&index)
                    || name.is_empty()
                    || name.len() > 128
                    || name.chars().any(char::is_whitespace)
                    || names.insert(index, name.to_owned()).is_some()
                {
                    return Err("Duplicate/invalid native port identity".into());
                }
                continue;
            }
            let row = if let Some(text) = comment_values(comment, "Gamma") {
                Some((text, &mut gamma))
            } else {
                comment_values(comment, "Port Impedance").map(|text| (text, &mut impedance))
            };
            if let Some((text, rows)) = row {
                if !pending.is_empty() {
                    return Err(
                        "Per-port metadata interrupts an incomplete frequency matrix".into(),
                    );
                }
                let last = rows
                    .last_mut()
                    .ok_or("Per-port row before any network frequency")?;
                if last.is_some() {
                    return Err("Duplicate per-port row for one frequency".into());
                }
                *last = Some(pairs(text)?);
            } else if !option {
                result.header_comments.push(comment.into());
            }
            continue;
        }
        if let Some(header) = line.strip_prefix('#') {
            if option {
                return Err("Multiple Touchstone option lines".into());
            }
            let tokens: Vec<_> = header
                .split_whitespace()
                .map(str::to_ascii_uppercase)
                .collect();
            let mut i = 0;
            while i < tokens.len() {
                match tokens[i].as_str() {
                    "HZ" | "KHZ" | "MHZ" | "GHZ" => result.frequency_unit = tokens[i].clone(),
                    "S" => (),
                    "MA" | "DB" | "RI" => result.format = tokens[i].clone(),
                    "R" => {
                        i += 1;
                        result.reference_impedance_ohm = tokens
                            .get(i)
                            .and_then(|s| s.parse::<f64>().ok())
                            .filter(|v| v.is_finite() && *v > 0.)
                            .ok_or("Positive reference impedance required")?;
                    }
                    _ => {
                        return Err(
                            "Only the original S-parameter Touchstone 1.x options are supported"
                                .into(),
                        );
                    }
                }
                i += 1;
            }
            option = true;
            continue;
        }
        if !option {
            return Err("Network data precedes option line".into());
        }
        let mut n = numbers(line)?;
        let ports = if let Some(ports) = bound_ports.filter(|n| *n >= 3) {
            // The first line begins with frequency. Later lines contain only
            // pairs; a stray next frequency therefore fails the length check.
            let first = pending.is_empty();
            let row_used = pending.len().saturating_sub(1) / 2 % ports;
            let pair_count = (ports - row_used).min(4);
            if n.len() != pair_count * 2 + usize::from(first) {
                return Err("Bound N-port matrix line/row length differs".into());
            }
            pending.extend(n);
            if pending.len() < 1 + 2 * ports * ports {
                continue;
            }
            n = std::mem::take(&mut pending);
            ports
        } else {
            let ports = match n.len() {
                3 => 1,
                9 => 2,
                _ => {
                    return Err(
                        "Only complete one/two-port rows supported without N-port binding".into(),
                    );
                }
            };
            if bound_ports.is_some_and(|expected| expected != ports) {
                return Err("Network differs from explicit port count".into());
            }
            ports
        };
        if result.port_count != 0 && result.port_count != ports {
            return Err("Network port count changes".into());
        }
        result.port_count = ports;
        let scale = match result.frequency_unit.as_str() {
            "HZ" => 1e-9,
            "KHZ" => 1e-6,
            "MHZ" => 1e-3,
            _ => 1.,
        };
        let f = n[0] * scale;
        let native_hz = n[0]
            * match result.frequency_unit.as_str() {
                "HZ" => 1.,
                "KHZ" => 1e3,
                "MHZ" => 1e6,
                _ => 1e9,
            };
        if !f.is_finite()
            || !native_hz.is_finite()
            || f <= 0.
            || result.frequencies_ghz.last().is_some_and(|last| *last >= f)
            || result.frequencies_ghz.len() >= 100000
        {
            return Err("Bounded, positive, increasing network frequencies required".into());
        }
        let terms = n[1..]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|v| {
                let value = if result.format == "RI" {
                    [v[0], v[1]]
                } else {
                    let magnitude = if result.format == "DB" {
                        10f64.powf(v[0] / 20.)
                    } else {
                        v[0]
                    };
                    let phase = v[1].to_radians();
                    [magnitude * phase.cos(), magnitude * phase.sin()]
                };
                if value.iter().all(|v| v.is_finite()) {
                    Ok(value)
                } else {
                    Err("Nonfinite converted network value")
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        result.s_pairs.push(if ports == 1 {
            vec![vec![terms[0]]]
        } else if ports == 2 {
            vec![vec![terms[0], terms[2]], vec![terms[1], terms[3]]]
        } else {
            terms.chunks_exact(ports).map(<[Pair]>::to_vec).collect()
        });
        result.frequencies_ghz.push(f);
        frequencies_hz.push(native_hz);
        gamma.push(None);
        impedance.push(None);
    }
    if !option || result.frequencies_ghz.is_empty() || !pending.is_empty() {
        return Err("Missing network option/data".into());
    }
    let complete = |rows: Vec<Option<Vec<Pair>>>| -> Result<Vec<Vec<Pair>>, String> {
        if rows.iter().all(Option::is_none) {
            return Ok(vec![]);
        }
        rows.into_iter()
            .map(|r| {
                r.filter(|r| r.len() == result.port_count)
                    .ok_or("Incomplete per-frequency port rows".into())
            })
            .collect()
    };
    result.gamma_pairs_per_m = complete(gamma)?;
    result.port_impedance_pairs_ohm = complete(impedance)?;
    if !names.is_empty()
        && (names.len() != result.port_count
            || names.keys().any(|n| *n > result.port_count)
            || names
                .values()
                .collect::<std::collections::BTreeSet<_>>()
                .len()
                != names.len())
    {
        return Err("Incomplete native port name roster".into());
    }
    result.port_names_declared = !names.is_empty();
    result.port_names = (1..=result.port_count)
        .map(|i| names.remove(&i).unwrap_or(format!("port{i}")))
        .collect();
    Ok((result, frequencies_hz))
}
