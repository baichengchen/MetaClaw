//! The JSON + binary dump of INTERFACE.md 6 (no file I/O here: the `dump` example writes the files).

use serde::Serialize;
use serde_json::{Value, json};

use crate::PARTS3D_VERSION;
use crate::input::InputArrays;
use crate::scene::{ArrayRef, PartInfo, PartsArrays};

pub const DUMP_FORMAT: &str = "metaclaw-parts3d-dump/1";

/// The board block of the dump.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DumpBoard {
    pub file: String,
    /// The board outline's box: x0, y0, x1, y1.
    pub r#box: [f64; 4],
    pub total_thickness: f64,
    pub laminate_bottom: f64,
    pub laminate_top: f64,
    /// Front and back part surfaces (`Body.z_base` of each side).
    pub z_top: f64,
    pub z_bottom: f64,
    pub outline: Vec<DumpPolygon>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct DumpPolygon {
    pub outer: Vec<[f64; 2]>,
    pub holes: Vec<Vec<[f64; 2]>>,
}

/// The three files' contents: `parts3d.json`, `parts3d.bin`, `parts.tsv`.
pub struct DumpFiles {
    pub json: String,
    pub bin: Vec<u8>,
    pub tsv: String,
}

fn civil(days: i64) -> (i64, u32, u32) {
    // Howard Hinnant's days-from-civil inverse.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// The real clock as ISO 8601 with milliseconds, UTC (`Z`).
pub fn now_iso() -> String {
    #[cfg(not(target_arch = "wasm32"))]
    {
        use std::time::{SystemTime, UNIX_EPOCH};
        let ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as i64)
            .unwrap_or(0);
        let (days, rem) = (ms.div_euclid(86_400_000), ms.rem_euclid(86_400_000));
        let (y, m, d) = civil(days);
        let (h, mi, s, milli) = (
            rem / 3_600_000,
            (rem / 60_000) % 60,
            (rem / 1000) % 60,
            rem % 1000,
        );
        format!("{y:04}-{m:02}-{d:02}T{h:02}:{mi:02}:{s:02}.{milli:03}Z")
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = civil(0);
        String::new()
    }
}

fn input_named(a: &InputArrays) -> Vec<(&'static str, ArrayRef<'_>, usize)> {
    vec![
        ("inParts", ArrayRef::F32(&a.in_parts), 14),
        ("inPartU", ArrayRef::U32(&a.in_part_u), 4),
        ("inPads", ArrayRef::F32(&a.in_pads), 8),
        ("inPadU8", ArrayRef::U8(&a.in_pad_u8), 4),
    ]
}

/// The dump of a scene's arrays.
pub fn write_dump(
    arrays: &PartsArrays,
    board: &DumpBoard,
    parts: &[PartInfo],
    input: Option<&InputArrays>,
) -> DumpFiles {
    let mut named = arrays.named();
    if let Some(i) = input {
        named.extend(input_named(i));
    }
    let mut bin: Vec<u8> = Vec::new();
    let mut list = serde_json::Map::new();
    for (name, a, stride) in &named {
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        let offset = bin.len();
        bin.extend_from_slice(&a.bytes());
        list.insert(
            name.to_string(),
            json!({ "type": a.type_name(), "offset": offset, "length": a.len(), "stride": stride }),
        );
    }
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    let plist: Vec<Value> = parts
        .iter()
        .map(|p| {
            json!({
                "index": p.index, "item": p.item, "reference": p.reference, "lib": p.lib,
                "family": p.family.name(), "kind": p.kind, "confidence": p.confidence,
                "rule": p.rule, "top": p.top, "heightFrom": p.height_from,
            })
        })
        .collect();
    let mut doc = json!({
        "format": DUMP_FORMAT,
        "version": PARTS3D_VERSION,
        "written": now_iso(),
        "board": board,
        "meta": arrays.meta,
        "arrays": Value::Object(list),
        "parts": plist,
    });
    if let (Some(i), Some(o)) = (input, doc.as_object_mut()) {
        o.insert(
            "input".into(),
            json!({ "version": i.version, "strings": i.strings }),
        );
    }
    let mut tsv = String::from(
        "index\titem\treference\tlib\tfamily\tkind\tconfidence\trule\ttop\theightFrom\n",
    );
    for p in parts {
        tsv.push_str(&format!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{:.2}\t{}\t{:.3}\t{}\n",
            p.index,
            p.item,
            p.reference,
            p.lib,
            p.family.name(),
            p.kind,
            p.confidence,
            p.rule,
            p.top,
            p.height_from
        ));
    }
    DumpFiles {
        json: serde_json::to_string_pretty(&doc).unwrap_or_default(),
        bin,
        tsv,
    }
}

/// Arrays read back from a dump, by name.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ReadArrays {
    pub f32s: Vec<(String, Vec<f32>)>,
    pub u32s: Vec<(String, Vec<u32>)>,
    pub u8s: Vec<(String, Vec<u8>)>,
}

impl ReadArrays {
    pub fn f32(&self, n: &str) -> Option<&[f32]> {
        self.f32s.iter().find(|a| a.0 == n).map(|a| a.1.as_slice())
    }
    pub fn u32(&self, n: &str) -> Option<&[u32]> {
        self.u32s.iter().find(|a| a.0 == n).map(|a| a.1.as_slice())
    }
    pub fn u8(&self, n: &str) -> Option<&[u8]> {
        self.u8s.iter().find(|a| a.0 == n).map(|a| a.1.as_slice())
    }
}

/// Read the arrays of a dump back (for the round-trip test and the referee). Never panics.
pub fn read_dump(json: &str, bin: &[u8]) -> Result<(Value, ReadArrays), String> {
    let v: Value = serde_json::from_str(json).map_err(|e| format!("dump json: {e}"))?;
    if v.get("format").and_then(|f| f.as_str()) != Some(DUMP_FORMAT) {
        return Err("dump: not a parts3d dump".into());
    }
    let list = v
        .get("arrays")
        .and_then(|a| a.as_object())
        .ok_or("dump: no arrays")?;
    let mut out = ReadArrays::default();
    for (name, a) in list {
        let ty = a.get("type").and_then(|x| x.as_str()).unwrap_or("");
        let off = a.get("offset").and_then(|x| x.as_u64()).unwrap_or(u64::MAX) as usize;
        let len = a.get("length").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
        let size = match ty {
            "f32" | "u32" => 4,
            "u8" => 1,
            _ => return Err(format!("dump: array {name} of type {ty}")),
        };
        let end = off
            .checked_add(len.checked_mul(size).ok_or("dump: length")?)
            .ok_or("dump: offset")?;
        let bytes = bin
            .get(off..end)
            .ok_or_else(|| format!("dump: array {name} outside the binary"))?;
        match ty {
            "f32" => out.f32s.push((
                name.clone(),
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect(),
            )),
            "u32" => out.u32s.push((
                name.clone(),
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect(),
            )),
            _ => out.u8s.push((name.clone(), bytes.to_vec())),
        }
    }
    Ok((v, out))
}
