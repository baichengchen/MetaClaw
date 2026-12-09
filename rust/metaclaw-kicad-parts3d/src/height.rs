//! Heights (DESIGN.md 3.2): from the name, from the height table `data/heights.tsv` (derived from the
//! bounding boxes of KiCad 10's STEP models, see `data/HEIGHTS.md`), from the family median, or today's rule.

use std::collections::HashMap;
use std::sync::OnceLock;

use crate::classify::{Classified, Family, footprint_name, model_stem, tokens};
use crate::dims::body_rect;
use crate::input::{PadIn, PartIn};

/// The height table as shipped (`family type size n height min max below`, tab-separated, one header line).
pub const HEIGHTS_TSV: &str = include_str!("../data/heights.tsv");

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Row {
    pub n: u32,
    pub height: f64,
    pub min: f64,
    pub max: f64,
    pub below: f64,
}

type Key = (String, String, String);

/// The parsed table (rows that do not parse are skipped).
pub fn table() -> &'static HashMap<Key, Row> {
    static T: OnceLock<HashMap<Key, Row>> = OnceLock::new();
    T.get_or_init(|| {
        let mut m = HashMap::new();
        for line in HEIGHTS_TSV.lines().skip(1) {
            let f: Vec<&str> = line.split('\t').collect();
            if f.len() < 8 {
                continue;
            }
            let num = |s: &str| s.trim().parse::<f64>().ok();
            if let (Some(n), Some(h), Some(lo), Some(hi), Some(b)) =
                (num(f[3]), num(f[4]), num(f[5]), num(f[6]), num(f[7]))
            {
                m.insert(
                    (f[0].to_string(), f[1].to_string(), f[2].to_string()),
                    Row {
                        n: n as u32,
                        height: h,
                        min: lo,
                        max: hi,
                        below: b,
                    },
                );
            }
        }
        m
    })
}

fn row(f: &str, t: &str, s: &str) -> Option<&'static Row> {
    table().get(&(f.to_string(), t.to_string(), s.to_string()))
}

/// End of `\d+(\.\d+)?` at `i`, if any.
pub(crate) fn num_end(b: &[u8], i: usize) -> Option<usize> {
    let d = crate::classify::digit_run(b, i);
    if d == 0 {
        return None;
    }
    let mut j = i + d;
    if b.get(j) == Some(&b'.') {
        let f = crate::classify::digit_run(b, j + 1);
        if f > 0 {
            j += 1 + f;
        }
    }
    Some(j)
}

fn parse_f(b: &[u8], a: usize, e: usize) -> f64 {
    std::str::from_utf8(&b[a..e])
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.0)
}

/// Search `<lit>(\d+(?:\.\d+)?)<tail>`: the number's text of the leftmost match.
fn find_num_between<'a>(s: &'a str, lit: &str, tail: &str) -> Option<&'a str> {
    let b = s.as_bytes();
    let mut i = 0;
    while let Some(k) = s.get(i..).and_then(|r| r.find(lit)) {
        let a = i + k + lit.len();
        if let Some(e) = num_end(b, a)
            && b.get(e..).is_some_and(|r| r.starts_with(tail.as_bytes()))
        {
            return s.get(a..e);
        }
        i += k + 1;
    }
    None
}

/// `(?<![\d.])(\d+(?:\.\d+)?)x(\d+(?:\.\d+)?)(?:x(\d+(?:\.\d+)?))?(?:mm)?(?![\d.])`: the body token
/// `AxB` or `AxBxC`, leftmost match.
pub fn body_token(name: &str) -> Option<(f64, f64, Option<f64>)> {
    let b = name.as_bytes();
    let free = |j: usize| b.get(j).is_none_or(|c| !c.is_ascii_digit() && *c != b'.');
    for i in 0..b.len() {
        if i > 0 && (b[i - 1].is_ascii_digit() || b[i - 1] == b'.') {
            continue;
        }
        let Some(e1) = num_end(b, i) else { continue };
        if b.get(e1) != Some(&b'x') {
            continue;
        }
        let Some(e2) = num_end(b, e1 + 1) else {
            continue;
        };
        let x = parse_f(b, i, e1);
        let y = parse_f(b, e1 + 1, e2);
        let end_ok = |j: usize| {
            if b.get(j..).is_some_and(|r| r.starts_with(b"mm")) && free(j + 2) {
                return true;
            }
            free(j)
        };
        if b.get(e2) == Some(&b'x')
            && let Some(e3) = num_end(b, e2 + 1)
            && end_ok(e3)
        {
            return Some((x, y, Some(parse_f(b, e2 + 1, e3))));
        }
        if end_ok(e2) {
            return Some((x, y, None));
        }
    }
    None
}

/// Python's `f'{v:g}'` for the sizes of names (shortest form, no trailing `.0`).
fn g(v: f64) -> String {
    format!("{v}")
}

const METRIC: [(&str, &str); 14] = [
    ("0402", "01005"),
    ("0603", "0201"),
    ("1005", "0402"),
    ("1608", "0603"),
    ("2012", "0805"),
    ("3216", "1206"),
    ("3225", "1210"),
    ("4532", "1812"),
    ("5025", "2010"),
    ("6332", "2512"),
    ("4520", "1808"),
    ("5750", "2220"),
    ("2016", "0806"),
    ("1310", "0504"),
];

const IMPERIAL: [&str; 18] = [
    "01005", "0201", "0402", "0603", "0805", "1008", "1206", "1210", "1806", "1812", "2010",
    "2512", "2220", "2225", "0612", "1218", "2816", "3920",
];

fn orient(name: &str) -> &'static str {
    let u = name.to_ascii_uppercase();
    if u.contains("HORIZONTAL") {
        "H"
    } else if u.contains("SMD") {
        "S"
    } else {
        "V"
    }
}

/// (family, type, variant): the lookup key of the height table (prototype `heights.py` `key_of`).
pub fn height_key(family: Family, name: &str) -> (Family, String, String) {
    let t = tokens(name);
    let u = name.to_ascii_uppercase();
    let mut typ = t
        .first()
        .map(|s| s.to_ascii_uppercase())
        .unwrap_or_else(|| "-".to_string());
    let mut size = "-".to_string();
    let body = body_token(name);
    if family == Family::Nolead
        && table()
            .get(&("nolead".to_string(), typ.clone(), "-".to_string()))
            .is_none()
        && let Some(w) = t
            .iter()
            .skip(1)
            .map(|s| s.to_ascii_uppercase())
            .find(|w| table().contains_key(&("nolead".to_string(), w.clone(), "-".to_string())))
    {
        // `Winbond_USON-8-...`: the package word is a later token (referee 2026-11-15).
        typ = w;
    }
    match family {
        Family::Chip | Family::ChipLed => {
            let tail = t
                .first()
                .and_then(|t0| t0.get(1..))
                .filter(|s| !s.is_empty())
                .unwrap_or("");
            let cands = t.iter().skip(1).copied().chain(std::iter::once(tail));
            for tok in cands {
                if IMPERIAL.contains(&tok) {
                    size = tok.to_string();
                    break;
                }
                if let Some((_, imp)) = METRIC.iter().find(|(m, _)| *m == tok) {
                    size = imp.to_string();
                    break;
                }
            }
            let ub = u.as_bytes();
            for p in ["RES", "CAP", "IND", "LED", "DIO", "FUS"] {
                if u.starts_with(p)
                    && ub.get(3) == Some(&b'C')
                    && crate::classify::digit_run(ub, 4) >= 4
                {
                    typ = p.to_string();
                    let code = &u[4..8];
                    size = METRIC
                        .iter()
                        .find(|(m, _)| *m == code)
                        .map(|(_, i)| i.to_string())
                        .unwrap_or_else(|| code.to_string());
                    break;
                }
            }
            typ = match typ.as_str() {
                "RES" => "R",
                "CAP" => "C",
                "IND" => "L",
                "LED" => "LED",
                "DIO" => "D",
                "FUS" => "FUSE",
                "FB" => "L",
                other => other,
            }
            .to_string();
            if family == Family::ChipLed {
                typ = "LED".to_string();
            }
        }
        Family::Sot => {
            // (?:SOT|SC)-?(\d+(?:-\d+)?), leftmost
            let b = u.as_bytes();
            let mut found = None;
            for i in 0..b.len() {
                for lit in ["SOT", "SC"] {
                    if found.is_some() {
                        break;
                    }
                    if !b[i..].starts_with(lit.as_bytes()) {
                        continue;
                    }
                    let mut j = i + lit.len();
                    if b.get(j) == Some(&b'-') && crate::classify::digit_run(b, j + 1) > 0 {
                        j += 1;
                    }
                    let d = crate::classify::digit_run(b, j);
                    if d == 0 {
                        continue;
                    }
                    let mut e = j + d;
                    if b.get(e) == Some(&b'-') {
                        let d2 = crate::classify::digit_run(b, e + 1);
                        if d2 > 0 {
                            e += 1 + d2;
                        }
                    }
                    found = Some(u[j..e].to_string());
                }
                if found.is_some() {
                    break;
                }
            }
            if let Some(f) = found {
                size = f;
            }
        }
        Family::Gullwing2 | Family::Qfp | Family::Nolead | Family::Bga if body.is_some() => {
            let (a, b2, _) = body.unwrap_or((0.0, 0.0, None));
            size = if family == Family::Gullwing2 {
                g(a)
            } else {
                format!("{}x{}", g(a), g(b2))
            };
        }
        Family::PinHeader => {
            let p = find_num_between(&u, "P", "MM").unwrap_or("-");
            size = format!("{p}/{}", orient(name));
        }
        Family::ToTht | Family::Crystal => {
            let t1 = t
                .get(1)
                .map(|s| s.to_ascii_uppercase())
                .unwrap_or_else(|| "-".to_string());
            size = format!("{t1}/{}", orient(name));
        }
        Family::ElecCan | Family::RadialDisc | Family::Dip => {
            if let Some(d) = find_num_between(&u, "_D", "MM") {
                size = format!("D{}", g(d.parse::<f64>().unwrap_or(0.0)));
            } else if let Some((a, b2, _)) = body {
                size = format!("{}x{}", g(a), g(b2));
            }
            if family == Family::Dip {
                size = format!("W{}", find_num_between(&u, "W", "MM").unwrap_or("-"));
            }
        }
        _ => {
            if let Some((a, b2, _)) = body {
                size = format!("{}x{}", g(a), g(b2));
            }
        }
    }
    (family, typ, size)
}

/// IPC-7351 heights and the `AxBxC` body token (prototype `ipc_height`).
pub fn ipc_height(name: &str) -> Option<f64> {
    use crate::classify::digit_run as dr;
    let u = name.to_ascii_uppercase();
    let b = u.as_bytes();
    let int = |a: usize, e: usize| -> f64 {
        u.get(a..e)
            .and_then(|s| s.parse::<u64>().ok())
            .map(|v| v as f64 / 100.0)
            .unwrap_or(0.0)
    };
    // ^(RES|CAP|IND|LED|DIO|FUS)C\d{4}X(\d+)
    if ["RES", "CAP", "IND", "LED", "DIO", "FUS"]
        .iter()
        .any(|p| u.starts_with(p))
        && b.get(3) == Some(&b'C')
        && dr(b, 4) >= 4
        && b.get(8) == Some(&b'X')
    {
        let d = dr(b, 9);
        if d > 0 {
            return Some(int(9, 9 + d));
        }
    }
    // ^[A-Z]+\d+P\d+X\d+X(\d+), then ^[A-Z]+\d+P\d+X(\d+)
    let letters = b.iter().take_while(|c| c.is_ascii_uppercase()).count();
    if letters > 0 {
        let d1 = dr(b, letters);
        if d1 > 0 && b.get(letters + d1) == Some(&b'P') {
            let j = letters + d1 + 1;
            let d2 = dr(b, j);
            if d2 > 0 && b.get(j + d2) == Some(&b'X') {
                let k = j + d2 + 1;
                let d3 = dr(b, k);
                if d3 > 0 {
                    if b.get(k + d3) == Some(&b'X') {
                        let d4 = dr(b, k + d3 + 1);
                        if d4 > 0 {
                            return Some(int(k + d3 + 1, k + d3 + 1 + d4));
                        }
                    }
                    return Some(int(k, k + d3));
                }
            }
        }
    }
    // ^BGA\d+C\d+P\d+X\d+_\d+X\d+X(\d+)
    if u.starts_with("BGA") {
        let mut j = 3;
        let mut ok = true;
        for sep in *b"CPX_XX" {
            let d = dr(b, j);
            if d == 0 || b.get(j + d) != Some(&sep) {
                ok = false;
                break;
            }
            j += d + 1;
        }
        let d = dr(b, j);
        if ok && d > 0 {
            return Some(int(j, j + d));
        }
    }
    // ^CAPPR\d+-\d+X(\d+): polarised radial, spacing - diameter X height, hundredths of a mm
    if u.starts_with("CAPPR") {
        let d1 = dr(b, 5);
        if d1 > 0 && b.get(5 + d1) == Some(&b'-') {
            let j = 6 + d1;
            let d2 = dr(b, j);
            if d2 > 0 && b.get(j + d2) == Some(&b'X') {
                let d3 = dr(b, j + d2 + 1);
                if d3 > 0 {
                    return Some(int(j + d2 + 1, j + d2 + 1 + d3));
                }
            }
        }
    }
    // ^SODFL\d{4}X(\d+) | ^SOD\d{4}X(\d+)
    for p in ["SODFL", "SOD"] {
        let l = p.len();
        if u.starts_with(p) && dr(b, l) == 4 && b.get(l + 4) == Some(&b'X') {
            let d = dr(b, l + 5);
            if d > 0 {
                return Some(int(l + 5, l + 5 + d));
            }
        }
    }
    body_token(name).and_then(|(_, _, c)| c)
}

/// The tantalum rule (review amendment): `CP_EIA-<4 digits>-<HH>` -> HH / 10.
fn tantalum_height(name: &str) -> Option<f64> {
    let u = name.to_ascii_uppercase();
    let b = u.as_bytes();
    if !u.starts_with("CP_EIA-") {
        return None;
    }
    let j = 7;
    if crate::classify::digit_run(b, j) == 4 && b.get(j + 4) == Some(&b'-') {
        let d = crate::classify::digit_run(b, j + 5);
        if d == 2 {
            return u[j + 5..j + 7].parse::<f64>().ok().map(|v| v / 10.0);
        }
    }
    None
}

/// A height and where it came from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Height {
    pub mm: f64,
    /// THT pins under the far surface (mm).
    pub below: f64,
    /// "name" | "table" | "family" | "rule".
    pub from: &'static str,
}

fn below_of(r: Option<&Row>) -> f64 {
    match r {
        Some(r) if r.below >= 0.5 => r.below.min(6.0),
        _ => 1.5,
    }
}

fn in_range(v: f64) -> bool {
    v.is_finite() && v > 0.05 && v < 40.0
}

/// The height of a part's body (DESIGN.md 3.2, the first rule that gives a number).
pub fn height_of(part: &PartIn, pads: &[PadIn], c: &Classified) -> Height {
    let rect = body_rect(part, pads, c.family == Family::Box);
    let (w, h) = rect.map(|r| (r.w(), r.h())).unwrap_or((0.0, 0.0));
    height_with(part, c.family, w, h)
}

/// `height_of` for a body of `w` x `h`.
pub fn height_with(part: &PartIn, family: Family, w: f64, h: f64) -> Height {
    let mut out = height_rules(part, family, w, h);
    // Murata's RF test switch-connectors: about 1 mm (MM8130 SWF 0.9 mm, MM8030 HSC 1.0 mm seated).
    if family == Family::Coax {
        let u = footprint_name(&part.lib_id).to_ascii_uppercase();
        if u.contains("MM8130") || u.contains("MM8030") || u.contains("MURATA_SWF") {
            out = Height {
                mm: 1.0,
                below: 0.0,
                from: "name",
            };
        }
    }
    // A wire-to-board housing is at most about three pitches tall: the `JST` row (4.85 mm) is the median of
    // PH / XH / SH together, which made 1.0 mm JST SH housings 4.85 mm tall against about 2.9 mm (referee
    // 2026-11-15, StickHub). The pitch comes from the name's `P<x>mm`.
    if family == Family::HousingConnector && out.from != "name" {
        let u = footprint_name(&part.lib_id).to_ascii_uppercase();
        if let Some(p) = find_num_between(&u, "_P", "MM").and_then(|s| s.parse::<f64>().ok())
            && (0.3..=10.0).contains(&p)
        {
            // Vertical (top-entry) housings stand taller: JST SH BM04B is 4.32 mm at P1.0.
            let cap = if u.contains("HORIZONTAL") {
                3.0 * p
            } else {
                3.0 * p + 1.5
            };
            out.mm = out.mm.min(cap.max(1.0));
        }
    }
    out
}

fn height_rules(part: &PartIn, family: Family, w: f64, h: f64) -> Height {
    let name = footprint_name(&part.lib_id);
    let stem = if part.model.is_empty() {
        String::new()
    } else {
        model_stem(&part.model)
    };
    let fam = family.name();
    let fam_row = row(fam, "-", "-");
    let from_name = |v: f64| Height {
        mm: v,
        below: below_of(fam_row),
        from: "name",
    };
    let u = name.to_ascii_uppercase();
    // 1. The name carries it.
    if family == Family::Axial {
        let v = find_num_between(&u, "_D", "MM")
            .and_then(|s| s.parse::<f64>().ok())
            .unwrap_or(w.min(h));
        if in_range(v) {
            return from_name(v);
        }
    }
    if family == Family::RadialDisc
        && u.starts_with("C_DISC")
        && let Some(v) = find_num_between(&u, "_D", "MM").and_then(|s| s.parse::<f64>().ok())
        && in_range(v + 0.1)
    {
        return from_name(v + 0.1);
    }
    if family == Family::PowerInductor
        && let Some(v) = inductor_code_height(&u)
        && in_range(v)
    {
        return from_name(v);
    }
    for n in [name, stem.as_str()] {
        if n.is_empty() {
            continue;
        }
        if let Some(v) = tantalum_height(n)
            && in_range(v)
        {
            return from_name(v);
        }
        if let Some(v) = ipc_height(n)
            && in_range(v)
        {
            return from_name(v);
        }
    }
    // 2. The table.
    for n in [name, stem.as_str()] {
        if n.is_empty() {
            continue;
        }
        let (_, t, s) = height_key(family, n);
        let mut keys: Vec<(&str, String, String)> = vec![(fam, t.clone(), s.clone())];
        // An SMD crystal or oscillator whose variant has no row (`Crystal_4-SMD_2.5x2mm` -> `4/S`) takes the
        // SMD row (0.83 mm), not the type median over every can (3.4 mm; referee 2026-11-15).
        if family == Family::Crystal
            && (s.ends_with("/S") || part.attr & crate::input::part_attr::SMD != 0)
        {
            keys.push((fam, t.clone(), "SMD/S".to_string()));
        }
        keys.push((fam, t.clone(), "-".to_string()));
        if matches!(family, Family::Chip | Family::ChipLed) {
            keys.push((fam, "*".to_string(), s.clone()));
            keys.push(("chip", "*".to_string(), s.clone()));
        }
        // A chip's type row (no size) is a median over every size of that type; when the size is known, keep
        // the result inside the range KiCad's models of that size span (any type), so a `D_0402` does not
        // get the 0.88 mm of the diode median (referee 2026-11-15: 0.88 against KiCad's 0.37 mm).
        // With no size in the name, the body gives it (`Duo_LED_1.6x0.8_...` -> 0603), within 25 %.
        let s_eff = if s == "-" {
            chip_size_of(w, h).unwrap_or("-").to_string()
        } else {
            s.clone()
        };
        let size_range = if matches!(family, Family::Chip | Family::ChipLed) && s_eff != "-" {
            row(fam, "*", &s_eff)
                .or_else(|| row("chip", "*", &s_eff))
                .map(|r| (r.min, r.max))
                .filter(|(a, b)| in_range(*a) && in_range(*b) && a <= b)
        } else {
            None
        };
        for (f, t, k) in keys {
            if f == "box" && t == "-" && k == "-" {
                continue;
            }
            if let Some(r) = row(f, &t, &k)
                && in_range(r.height)
            {
                let mm = match size_range {
                    Some((a, b)) if k == "-" => r.height.clamp(a, b),
                    _ => r.height,
                };
                return Height {
                    mm,
                    below: below_of(Some(r)),
                    from: "table",
                };
            }
        }
    }
    // 3. The family median (never for `box`), at most 1.2 x the longer side.
    if family != Family::Box
        && let Some(r) = fam_row
    {
        let cap = 1.2 * w.max(h);
        let v = if cap > 0.0 {
            r.height.min(cap)
        } else {
            r.height
        };
        if in_range(v) {
            return Height {
                mm: v,
                below: below_of(Some(r)),
                from: "family",
            };
        }
    }
    // 4. Today's rule (the non-chip branch of `metaclaw_kicad_pcb::body_height`).
    let s = w.min(h);
    let v = if s.is_finite() {
        (0.4 * s).clamp(0.2, 2.5)
    } else {
        0.2
    };
    Height {
        mm: v,
        below: below_of(fam_row),
        from: "rule",
    }
}

/// The imperial chip size whose nominal body (length x width, mm) is within 25 % of `w` x `h` in both
/// directions, the closest one; None when none is.
fn chip_size_of(w: f64, h: f64) -> Option<&'static str> {
    const SIZES: [(&str, f64, f64); 9] = [
        ("01005", 0.4, 0.2),
        ("0201", 0.6, 0.3),
        ("0402", 1.0, 0.5),
        ("0603", 1.6, 0.8),
        ("0805", 2.0, 1.25),
        ("1206", 3.2, 1.6),
        ("1210", 3.2, 2.5),
        ("2010", 5.0, 2.5),
        ("2512", 6.3, 3.2),
    ];
    let (l, b) = (w.max(h), w.min(h));
    if !(l.is_finite() && b > 0.0) {
        return None;
    }
    SIZES
        .iter()
        .map(|(n, sl, sb)| (n, ((l - sl) / sl).abs().max(((b - sb) / sb).abs())))
        .filter(|(_, e)| *e <= 0.25)
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(n, _)| *n)
}

/// `(?:XAL|XEL|XFL|LPS|MAPI|XGL|SRP|SRN|IHLP)[-_ ]?(\d{2})(\d{2})` -> the last two digits / 10.
fn inductor_code_height(u: &str) -> Option<f64> {
    let b = u.as_bytes();
    for i in 0..b.len() {
        for code in [
            "XAL", "XEL", "XFL", "LPS", "MAPI", "XGL", "SRP", "SRN", "IHLP",
        ] {
            if !b[i..].starts_with(code.as_bytes()) {
                continue;
            }
            let mut j = i + code.len();
            let four = |j: usize| crate::classify::digit_run(b, j) >= 4;
            if matches!(b.get(j), Some(b'-' | b'_' | b' ')) && four(j + 1) {
                j += 1;
            }
            if four(j) {
                return u[j + 2..j + 4].parse::<f64>().ok().map(|v| v / 10.0);
            }
        }
    }
    None
}
