//! Cold persistence of the edit bank and the PEC toggle bank
//! (`copper_edit_bank.EditBank.save/load`, `pec_toggle_bank.PecToggleBank.save/load`).
//!
//! Both formats are NumPy `.npz` archives (ZIP_STORED `.npy` members, C order,
//! little-endian) so a bank saved by either language loads in the other:
//!
//! * the edit bank is a directory with `bank-arrays.npz` and
//!   `bank-manifest.json`; the manifest text is exactly Python
//!   `json.dumps(manifest, indent=2, sort_keys=True)` and is embedded again
//!   in the archive (`manifest_json`), which both loaders compare;
//! * the toggle bank is one `.npz` (union, G, z0, h, v0, tile slots,
//!   frequency and a JSON `meta` string).
//!
//! No factor, operator or callable is persisted. A cold-loaded edit bank
//! evaluates from its stored arrays; materialization and full-order residuals
//! need `rebuild_factor`. Stored baseline outputs are references, never a
//! candidate solution.
//!
//! Factor backends differ between the languages (SciPy SuperLU / oneMKL
//! PARDISO in Python, pure-Rust LU here). The manifest `config` therefore
//! always carries a Python-admissible `BankConfig`; a Rust-saved bank adds
//! its exact Rust policy under `rust_config`, which the Rust loader prefers
//! after checking that it maps to `config`. A Python-saved bank is mapped
//! to the nearest Rust backend and the mapping is recorded in the cold-load
//! ledger. Backends only matter after `rebuild_factor`; evaluation uses the
//! stored arrays and the recorded numerical thresholds.
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

use serde_json::{Map, Value, json};
use zip::{CompressionMethod, ZipArchive, ZipWriter, write::SimpleFileOptions};

use super::bank::{
    BankConfig, BankParts, COMPACT_KIND, DeltaValues, EditBank, Fallback, LOCAL_KINDS, LinearEntry,
    OutputValidator, QuadraticEntry, SCHEMA, WEIGHT_SOURCES, quadratic_spec,
};
use super::dense::DMat;
use super::factor::{SCALED_BACKEND, SPARSE_BACKEND};
use super::toggle::{BankIdentity, PecToggleBank};
use super::{C64, EditError, ToggleRefusal};

pub const ARRAYS_FILE: &str = "bank-arrays.npz";
pub const MANIFEST_FILE: &str = "bank-manifest.json";
const PERSISTENCE_POLICY: &str = "numeric arrays plus this manifest; no factor or operator is persisted; stored y0/p0 are baseline references and never a candidate solution";

// ---------------------------------------------------------------------------
// Python json.dumps text
// ---------------------------------------------------------------------------

/// Python `repr(float)` (shortest round trip; exponent form outside [1e-4, 1e16)).
pub fn py_float(x: f64) -> String {
    if x.is_nan() {
        return "NaN".into();
    }
    if x.is_infinite() {
        return if x > 0. { "Infinity" } else { "-Infinity" }.into();
    }
    if x == 0. {
        return if x.is_sign_negative() { "-0.0" } else { "0.0" }.into();
    }
    let text = format!("{:e}", x.abs());
    let (mantissa, exponent) = text.split_once('e').unwrap_or((&text, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    let sign = if x < 0. { "-" } else { "" };
    let n = digits.len() as i32;
    let point = exponent + 1;
    let body = if (-4..16).contains(&exponent) {
        if point <= 0 {
            format!("0.{}{digits}", "0".repeat((-point) as usize))
        } else if point >= n {
            format!("{digits}{}.0", "0".repeat((point - n) as usize))
        } else {
            format!(
                "{}.{}",
                &digits[..point as usize],
                &digits[point as usize..]
            )
        }
    } else {
        let mut m = digits[..1].to_string();
        if n > 1 {
            m.push('.');
            m.push_str(&digits[1..]);
        }
        format!(
            "{m}e{}{:02}",
            if exponent < 0 { '-' } else { '+' },
            exponent.abs()
        )
    };
    format!("{sign}{body}")
}

fn py_string(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            ' '..='~' => out.push(c),
            _ => {
                let mut units = [0u16; 2];
                for unit in c.encode_utf16(&mut units) {
                    out.push_str(&format!("\\u{unit:04x}"));
                }
            }
        }
    }
    out.push('"');
}

fn py_json(value: &Value, indent: Option<usize>, level: usize, out: &mut String) {
    let newline = |out: &mut String, depth: usize| {
        if let Some(width) = indent {
            out.push('\n');
            out.push_str(&" ".repeat(width * depth));
        }
    };
    let separator = if indent.is_some() { "," } else { ", " };
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                out.push_str(&i.to_string());
            } else if let Some(u) = n.as_u64() {
                out.push_str(&u.to_string());
            } else {
                out.push_str(&py_float(n.as_f64().unwrap_or(f64::NAN)));
            }
        }
        Value::String(s) => py_string(s, out),
        Value::Array(items) => {
            if items.is_empty() {
                out.push_str("[]");
                return;
            }
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(separator);
                }
                newline(out, level + 1);
                py_json(item, indent, level + 1, out);
            }
            newline(out, level);
            out.push(']');
        }
        Value::Object(map) => {
            if map.is_empty() {
                out.push_str("{}");
                return;
            }
            // Python sorts str keys by code point, which is UTF-8 byte order.
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            out.push('{');
            for (i, key) in keys.into_iter().enumerate() {
                if i > 0 {
                    out.push_str(separator);
                }
                newline(out, level + 1);
                py_string(key, out);
                out.push_str(": ");
                py_json(&map[key], indent, level + 1, out);
            }
            newline(out, level);
            out.push('}');
        }
    }
}

/// Python `json.dumps(value, sort_keys=True)` (default separators, ensure_ascii).
pub fn py_dumps(value: &Value) -> String {
    let mut out = String::new();
    py_json(value, None, 0, &mut out);
    out
}

/// Python `json.dumps(value, indent=2, sort_keys=True)`.
pub fn py_dumps_indent(value: &Value) -> String {
    let mut out = String::new();
    py_json(value, Some(2), 0, &mut out);
    out
}

/// Python `==` on JSON values (int 1 equals float 1.0).
fn py_eq(a: &Value, b: &Value) -> bool {
    crate::metamaterial::py_eq(a, b)
}

// ---------------------------------------------------------------------------
// NumPy .npy / .npz
// ---------------------------------------------------------------------------

/// Typed payload of one `.npy` member (the dtypes the HARP banks store).
#[derive(Clone, Debug, PartialEq)]
pub enum NpyData {
    I64(Vec<i64>),
    I32(Vec<i32>),
    F64(Vec<f64>),
    C128(Vec<C64>),
    /// NumPy `bool` (`|b1`, one byte per value).
    Bool(Vec<bool>),
    /// `<U{width}` text, one string per element (trailing NULs stripped).
    Unicode(usize, Vec<String>),
}

/// One C-order array.
#[derive(Clone, Debug, PartialEq)]
pub struct NpyArray {
    pub shape: Vec<usize>,
    pub data: NpyData,
}

fn tuple(shape: &[usize]) -> String {
    match shape {
        [] => "()".into(),
        [n] => format!("({n},)"),
        _ => format!(
            "({})",
            shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

impl NpyArray {
    pub fn i64(values: &[usize], shape: &[usize]) -> Self {
        Self {
            shape: shape.to_vec(),
            data: NpyData::I64(values.iter().map(|&v| v as i64).collect()),
        }
    }
    pub fn f64(values: &[f64], shape: &[usize]) -> Self {
        Self {
            shape: shape.to_vec(),
            data: NpyData::F64(values.to_vec()),
        }
    }
    pub fn c128(values: &[C64], shape: &[usize]) -> Self {
        Self {
            shape: shape.to_vec(),
            data: NpyData::C128(values.to_vec()),
        }
    }
    pub fn bools(values: &[bool], shape: &[usize]) -> Self {
        Self {
            shape: shape.to_vec(),
            data: NpyData::Bool(values.to_vec()),
        }
    }
    pub fn dense(m: &DMat) -> Self {
        Self::c128(&m.data, &[m.rows, m.cols])
    }
    /// NumPy `np.array(text)`: a 0-d `<U` array.
    pub fn text(text: &str) -> Self {
        let width = text.chars().count().max(1);
        Self {
            shape: Vec::new(),
            data: NpyData::Unicode(width, vec![text.to_string()]),
        }
    }
    /// NumPy `np.asarray(list_of_str)`: a 1-d `<U` array.
    pub fn texts(values: &[String]) -> Self {
        let width = values
            .iter()
            .map(|s| s.chars().count())
            .max()
            .unwrap_or(1)
            .max(1);
        Self {
            shape: vec![values.len()],
            data: NpyData::Unicode(width, values.to_vec()),
        }
    }
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Python `str(array.dtype)`.
    pub fn dtype_name(&self) -> String {
        match &self.data {
            NpyData::I64(_) => "int64".into(),
            NpyData::I32(_) => "int32".into(),
            NpyData::F64(_) => "float64".into(),
            NpyData::C128(_) => "complex128".into(),
            NpyData::Bool(_) => "bool".into(),
            NpyData::Unicode(width, _) => format!("<U{width}"),
        }
    }
    fn descr(&self) -> String {
        match &self.data {
            NpyData::I64(_) => "<i8".into(),
            NpyData::I32(_) => "<i4".into(),
            NpyData::F64(_) => "<f8".into(),
            NpyData::C128(_) => "<c16".into(),
            NpyData::Bool(_) => "|b1".into(),
            NpyData::Unicode(width, _) => format!("<U{width}"),
        }
    }
    /// NumPy `array.nbytes`.
    pub fn nbytes(&self) -> usize {
        let item = match &self.data {
            NpyData::I64(_) | NpyData::F64(_) => 8,
            NpyData::I32(_) => 4,
            NpyData::C128(_) => 16,
            NpyData::Bool(_) => 1,
            NpyData::Unicode(width, _) => 4 * width,
        };
        item * self.len()
    }
    /// True when every float/complex value is finite (integers and text always are).
    pub fn all_finite(&self) -> bool {
        match &self.data {
            NpyData::F64(v) => v.iter().all(|x| x.is_finite()),
            NpyData::C128(v) => v.iter().all(|x| x.re.is_finite() && x.im.is_finite()),
            _ => true,
        }
    }
    fn header(&self) -> Vec<u8> {
        let mut header = format!(
            "{{'descr': '{}', 'fortran_order': False, 'shape': {}, }}",
            self.descr(),
            tuple(&self.shape)
        );
        let (version, prefix) = if header.len() + 11 <= 65535 {
            (1u8, 10)
        } else {
            (2u8, 12)
        };
        let pad = (64 - (prefix + header.len() + 1) % 64) % 64;
        header.push_str(&" ".repeat(pad));
        header.push('\n');
        let mut out = b"\x93NUMPY".to_vec();
        out.push(version);
        out.push(0);
        if version == 1 {
            out.extend((header.len() as u16).to_le_bytes());
        } else {
            out.extend((header.len() as u32).to_le_bytes());
        }
        out.extend(header.as_bytes());
        out
    }
    fn write_payload(&self, sink: &mut impl Write) -> std::io::Result<()> {
        const CHUNK: usize = 1 << 16;
        let mut buffer: Vec<u8> = Vec::with_capacity(CHUNK * 16);
        let flush = |buffer: &mut Vec<u8>, sink: &mut dyn Write| -> std::io::Result<()> {
            sink.write_all(buffer)?;
            buffer.clear();
            Ok(())
        };
        match &self.data {
            NpyData::I64(v) => {
                for chunk in v.chunks(CHUNK) {
                    chunk
                        .iter()
                        .for_each(|x| buffer.extend_from_slice(&x.to_le_bytes()));
                    flush(&mut buffer, sink)?;
                }
            }
            NpyData::I32(v) => {
                for chunk in v.chunks(CHUNK) {
                    chunk
                        .iter()
                        .for_each(|x| buffer.extend_from_slice(&x.to_le_bytes()));
                    flush(&mut buffer, sink)?;
                }
            }
            NpyData::F64(v) => {
                for chunk in v.chunks(CHUNK) {
                    chunk
                        .iter()
                        .for_each(|x| buffer.extend_from_slice(&x.to_le_bytes()));
                    flush(&mut buffer, sink)?;
                }
            }
            NpyData::C128(v) => {
                for chunk in v.chunks(CHUNK) {
                    for z in chunk {
                        buffer.extend_from_slice(&z.re.to_le_bytes());
                        buffer.extend_from_slice(&z.im.to_le_bytes());
                    }
                    flush(&mut buffer, sink)?;
                }
            }
            NpyData::Bool(v) => {
                buffer.extend(v.iter().map(|&b| u8::from(b)));
                flush(&mut buffer, sink)?;
            }
            NpyData::Unicode(width, values) => {
                for s in values {
                    let mut count = 0;
                    for c in s.chars() {
                        buffer.extend_from_slice(&(c as u32).to_le_bytes());
                        count += 1;
                    }
                    for _ in count..*width {
                        buffer.extend_from_slice(&0u32.to_le_bytes());
                    }
                    if buffer.len() >= CHUNK * 16 {
                        flush(&mut buffer, sink)?;
                    }
                }
                flush(&mut buffer, sink)?;
            }
        }
        Ok(())
    }
    /// Complete `.npy` bytes (NumPy format 1.0, or 2.0 for very long headers).
    pub fn encode(&self) -> Vec<u8> {
        let mut out = self.header();
        out.reserve(self.nbytes());
        self.write_payload(&mut out)
            .expect("writing into a Vec cannot fail");
        out
    }
    /// Parse one `.npy` member written by NumPy or by [`NpyArray::encode`].
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        let bad = |what: &str| format!("unreadable .npy member: {what}");
        if bytes.len() < 10 || &bytes[..6] != b"\x93NUMPY" {
            return Err(bad("magic"));
        }
        let (length, start) = match bytes[6] {
            1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10),
            2 | 3 => {
                let raw: [u8; 4] = bytes
                    .get(8..12)
                    .and_then(|s| s.try_into().ok())
                    .ok_or_else(|| bad("header length"))?;
                (u32::from_le_bytes(raw) as usize, 12)
            }
            _ => return Err(bad("format version")),
        };
        let header = bytes
            .get(start..start + length)
            .ok_or_else(|| bad("header"))?;
        let header = String::from_utf8_lossy(header);
        let field = |key: &str| -> Result<String, String> {
            let at = header.find(&format!("'{key}':")).ok_or_else(|| bad(key))? + key.len() + 3;
            Ok(header[at..].trim_start().to_string())
        };
        let descr_text = field("descr")?;
        let quote = descr_text.chars().next().ok_or_else(|| bad("descr"))?;
        if quote != '\'' && quote != '"' {
            return Err(bad("structured dtypes are not bank arrays"));
        }
        let descr: String = descr_text[1..]
            .chars()
            .take_while(|c| *c != quote)
            .collect();
        let fortran = field("fortran_order")?.starts_with("True");
        let shape_text = field("shape")?;
        let close = shape_text.find(')').ok_or_else(|| bad("shape"))?;
        let shape: Vec<usize> = shape_text[1..close]
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| {
                s.trim_end_matches('L')
                    .parse::<usize>()
                    .map_err(|_| bad("shape"))
            })
            .collect::<Result<_, _>>()?;
        let count: usize = shape.iter().product();
        let data = &bytes[start + length..];
        let take = |item: usize| -> Result<&[u8], String> {
            data.get(..count * item)
                .filter(|_| data.len() == count * item)
                .ok_or_else(|| bad("payload length"))
        };
        let parsed = match descr.as_str() {
            "<i8" => NpyData::I64(
                take(8)?
                    .chunks_exact(8)
                    .map(|c| i64::from_le_bytes(c.try_into().unwrap_or([0; 8])))
                    .collect(),
            ),
            "<i4" => NpyData::I32(
                take(4)?
                    .chunks_exact(4)
                    .map(|c| i32::from_le_bytes(c.try_into().unwrap_or([0; 4])))
                    .collect(),
            ),
            "<f8" => NpyData::F64(
                take(8)?
                    .chunks_exact(8)
                    .map(|c| f64::from_le_bytes(c.try_into().unwrap_or([0; 8])))
                    .collect(),
            ),
            "<c16" => NpyData::C128(
                take(16)?
                    .chunks_exact(16)
                    .map(|c| {
                        C64::new(
                            f64::from_le_bytes(c[..8].try_into().unwrap_or([0; 8])),
                            f64::from_le_bytes(c[8..].try_into().unwrap_or([0; 8])),
                        )
                    })
                    .collect(),
            ),
            "|b1" => NpyData::Bool(take(1)?.iter().map(|&b| b != 0).collect()),
            d if d.starts_with("<U") => {
                let width: usize = d[2..].parse().map_err(|_| bad("unicode width"))?;
                let raw = take(4 * width)?;
                let mut values = Vec::with_capacity(count);
                for item in raw.chunks_exact((4 * width).max(1)).take(count) {
                    let mut s = String::new();
                    for unit in item.chunks_exact(4) {
                        let code = u32::from_le_bytes(unit.try_into().unwrap_or([0; 4]));
                        if code == 0 {
                            break;
                        }
                        s.push(char::from_u32(code).ok_or_else(|| bad("unicode code point"))?);
                    }
                    values.push(s);
                }
                if width == 0 {
                    values = vec![String::new(); count];
                }
                NpyData::Unicode(width, values)
            }
            other => return Err(bad(&format!("unsupported dtype {other}"))),
        };
        let mut array = Self {
            shape,
            data: parsed,
        };
        if fortran && array.shape.len() > 1 {
            array = array.from_fortran()?;
        }
        Ok(array)
    }
    fn from_fortran(self) -> Result<Self, String> {
        if self.shape.len() != 2 {
            return Err("unreadable .npy member: Fortran order above two dimensions".into());
        }
        let (r, c) = (self.shape[0], self.shape[1]);
        fn reorder<T: Clone>(v: &[T], r: usize, c: usize) -> Vec<T> {
            let mut out = Vec::with_capacity(v.len());
            for i in 0..r {
                for j in 0..c {
                    out.push(v[j * r + i].clone());
                }
            }
            out
        }
        let data = match &self.data {
            NpyData::I64(v) => NpyData::I64(reorder(v, r, c)),
            NpyData::I32(v) => NpyData::I32(reorder(v, r, c)),
            NpyData::F64(v) => NpyData::F64(reorder(v, r, c)),
            NpyData::C128(v) => NpyData::C128(reorder(v, r, c)),
            NpyData::Bool(v) => NpyData::Bool(reorder(v, r, c)),
            NpyData::Unicode(w, v) => NpyData::Unicode(*w, reorder(v, r, c)),
        };
        Ok(Self {
            shape: self.shape,
            data,
        })
    }
    pub fn as_c128(&self) -> Option<&[C64]> {
        match &self.data {
            NpyData::C128(v) => Some(v),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<&[f64]> {
        match &self.data {
            NpyData::F64(v) => Some(v),
            _ => None,
        }
    }
    /// Integer values as indices (int64 or int32; negative values refused).
    pub fn as_indices(&self) -> Option<Vec<usize>> {
        let wide: Vec<i64> = match &self.data {
            NpyData::I64(v) => v.clone(),
            NpyData::I32(v) => v.iter().map(|&x| i64::from(x)).collect(),
            _ => return None,
        };
        wide.iter()
            .map(|&x| usize::try_from(x).ok())
            .collect::<Option<Vec<_>>>()
    }
    pub fn as_texts(&self) -> Option<&[String]> {
        match &self.data {
            NpyData::Unicode(_, v) => Some(v),
            _ => None,
        }
    }
}

/// Write `np.savez`-compatible members (`<name>.npy`, ZIP_STORED) in the given order.
pub fn write_npz(path: &Path, members: &[(String, NpyArray)]) -> std::io::Result<()> {
    let file = fs::File::create(path)?;
    let mut writer = ZipWriter::new(file);
    for (name, array) in members {
        let size = array.nbytes() as u64 + 4096;
        let options = SimpleFileOptions::default()
            .compression_method(CompressionMethod::Stored)
            .large_file(size >= u64::from(u32::MAX));
        writer
            .start_file(format!("{name}.npy"), options)
            .map_err(std::io::Error::other)?;
        writer.write_all(&array.header())?;
        array.write_payload(&mut writer)?;
    }
    let file = writer.finish().map_err(std::io::Error::other)?;
    file.sync_all()?;
    Ok(())
}

/// Read every `.npy` member of an `.npz` (member names without `.npy`).
pub fn read_npz(path: &Path) -> Result<BTreeMap<String, NpyArray>, String> {
    let file = fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut archive = ZipArchive::new(file).map_err(|e| e.to_string())?;
    let mut out = BTreeMap::new();
    for i in 0..archive.len() {
        let mut member = archive.by_index(i).map_err(|e| e.to_string())?;
        let name = member.name().map_err(|e| e.to_string())?.to_string();
        let key = name.strip_suffix(".npy").unwrap_or(&name).to_string();
        let mut bytes = Vec::with_capacity(member.size() as usize);
        member.read_to_end(&mut bytes).map_err(|e| e.to_string())?;
        out.insert(key, NpyArray::decode(&bytes)?);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// BankConfig mapping between the Python and Rust factor backends
// ---------------------------------------------------------------------------

const PY_SUPERLU: &str = "scipy_superlu_csc";
const PY_PARDISO: &str = "mkl_pardiso_lp64";
const PY_PARDISO_SYMMETRIC: &str = "mkl_pardiso_cpml_symmetric_lp64";
const PY_FIELDS: [&str; 20] = [
    "batch_columns",
    "ordering",
    "factorization",
    "factor_threads",
    "factor_memory_budget_bytes",
    "factor_precision",
    "factor_max_refinement_steps",
    "fill_assumption",
    "retain_factor",
    "retain_operator",
    "quadratic_strategy",
    "scratch_block_columns",
    "condition_threshold",
    "residual_threshold",
    "scaled_residual_threshold",
    "factor_residual_threshold",
    "reverify_after_commits",
    "condition_flag_triggers_maintenance",
    "reverification_tolerance",
    "real_part_tolerance",
];

/// The Python-admissible `BankConfig` written as the manifest `config`.
///
/// rust_sparse_lu and rust_dense_lu map to SciPy SuperLU (MD to its
/// minimum-degree order on A^T + A, RCM to COLAMD, NATURAL unchanged); the
/// CPML equation-scaled backend maps to the CPML-symmetric PARDISO backend
/// when an explicit memory budget is recorded, otherwise to SuperLU.
pub fn python_config(config: &BankConfig) -> Value {
    let ordering = match config.ordering.as_str() {
        "MD" => "MMD_AT_PLUS_A",
        "NATURAL" => "NATURAL",
        _ => "COLAMD",
    };
    let (factorization, ordering) = match (
        config.factorization.as_str(),
        config.factor_memory_budget_bytes,
    ) {
        (SCALED_BACKEND, Some(_)) => (PY_PARDISO_SYMMETRIC, "METIS"),
        _ => (PY_SUPERLU, ordering),
    };
    let mut value = config.to_json();
    value["factorization"] = json!(factorization);
    value["ordering"] = json!(ordering);
    value["factor_precision"] = json!("complex128");
    value
}

fn py_int(value: &Value, name: &str) -> Result<usize, EditError> {
    value
        .as_u64()
        .map(|v| v as usize)
        .ok_or_else(|| EditError::bank(format!("BankConfig.{name}: integer required")))
}

/// Python `BankConfig(**config)` (defaults for absent fields, Python admission
/// rules) mapped to the nearest Rust backend; returns the config and the mapping record.
pub fn rust_config_from_python(config: &Value) -> Result<(BankConfig, Value), EditError> {
    let object = config
        .as_object()
        .ok_or_else(|| EditError::bank_load("bank manifest config must be an object"))?;
    if let Some(key) = object.keys().find(|k| !PY_FIELDS.contains(&k.as_str())) {
        return Err(EditError::bank_load(format!(
            "bank manifest config field {key:?} is not a BankConfig field"
        )));
    }
    let get = |key: &str| object.get(key);
    let text = |key: &str, default: &str| -> Result<String, EditError> {
        match get(key) {
            None => Ok(default.into()),
            Some(v) => v
                .as_str()
                .map(str::to_string)
                .ok_or_else(|| EditError::bank(format!("BankConfig.{key}: string required"))),
        }
    };
    let integer = |key: &str, default: usize| -> Result<usize, EditError> {
        get(key).map_or(Ok(default), |v| py_int(v, key))
    };
    let real = |key: &str, default: f64| -> Result<f64, EditError> {
        match get(key) {
            None => Ok(default),
            Some(v) if v.is_number() => Ok(v.as_f64().unwrap_or(f64::NAN)),
            Some(_) => Err(EditError::bank(format!(
                "BankConfig.{key}: finite positive value required"
            ))),
        }
    };
    let boolean = |key: &str, default: bool| -> Result<bool, EditError> {
        match get(key) {
            None => Ok(default),
            Some(v) => v
                .as_bool()
                .ok_or_else(|| EditError::bank(format!("BankConfig.{key}: boolean required"))),
        }
    };
    let factorization = text("factorization", PY_SUPERLU)?;
    let ordering = text("ordering", "COLAMD")?;
    let precision = text("factor_precision", "complex128")?;
    let budget = match get("factor_memory_budget_bytes") {
        None | Some(Value::Null) => None,
        Some(v) => Some(v.as_u64().ok_or_else(|| {
            EditError::bank(
                "BankConfig.factor_memory_budget_bytes: explicit native allocation budget required",
            )
        })?),
    };
    let batch_columns = integer("batch_columns", 32)?;
    if batch_columns == 0 {
        return Err(EditError::bank(
            "BankConfig.batch_columns: positive integer required",
        ));
    }
    if ![PY_SUPERLU, PY_PARDISO, PY_PARDISO_SYMMETRIC].contains(&factorization.as_str()) {
        return Err(EditError::bank(
            "BankConfig.factorization: explicitly supported backend required",
        ));
    }
    let native = factorization != PY_SUPERLU;
    if precision != "complex128" && precision != "complex64" {
        return Err(EditError::bank(
            "BankConfig.factor_precision: complex128 or complex64 required",
        ));
    }
    if !native && precision != "complex128" {
        return Err(EditError::bank(
            "BankConfig.factor_precision: mixed precision requires an explicit native backend",
        ));
    }
    let choices: &[&str] = if native {
        &["METIS"]
    } else {
        &["COLAMD", "NATURAL", "MMD_ATA", "MMD_AT_PLUS_A"]
    };
    if !choices.contains(&ordering.as_str()) {
        return Err(EditError::bank(
            "BankConfig.ordering does not match the selected factor backend",
        ));
    }
    if native && budget.is_none_or(|b| b == 0) {
        return Err(EditError::bank(
            "BankConfig.factor_memory_budget_bytes: explicit native allocation budget required",
        ));
    }
    let rust = BankConfig {
        batch_columns,
        ordering: match ordering.as_str() {
            "NATURAL" => "NATURAL",
            "MMD_ATA" | "MMD_AT_PLUS_A" => "MD",
            _ => super::factor::DEFAULT_ORDERING,
        }
        .into(),
        factorization: if factorization == PY_PARDISO_SYMMETRIC {
            SCALED_BACKEND
        } else {
            SPARSE_BACKEND
        }
        .into(),
        factor_threads: integer("factor_threads", 4)?,
        factor_memory_budget_bytes: budget,
        factor_precision: "complex128".into(),
        factor_max_refinement_steps: integer("factor_max_refinement_steps", 8)?,
        fill_assumption: real("fill_assumption", 40.)?,
        retain_factor: boolean("retain_factor", true)?,
        retain_operator: boolean("retain_operator", true)?,
        quadratic_strategy: text("quadratic_strategy", "auto")?,
        scratch_block_columns: integer("scratch_block_columns", 256)?,
        condition_threshold: real("condition_threshold", 1e12)?,
        residual_threshold: real("residual_threshold", 1e-10)?,
        scaled_residual_threshold: real("scaled_residual_threshold", 1e-10)?,
        factor_residual_threshold: real("factor_residual_threshold", 1e-9)?,
        reverify_after_commits: integer("reverify_after_commits", 16)?,
        condition_flag_triggers_maintenance: boolean("condition_flag_triggers_maintenance", true)?,
        reverification_tolerance: real("reverification_tolerance", 1e-8)?,
        real_part_tolerance: real("real_part_tolerance", 1e-12)?,
    };
    rust.validate()?;
    let mapping = json!({
        "persisted_config": config,
        "python_backend": factorization, "python_ordering": ordering, "python_precision": precision,
        "rust_backend": rust.factorization, "rust_ordering": rust.ordering, "rust_precision": rust.factor_precision,
        "rule": "Python factor backends are not ported: SuperLU/PARDISO map to the pure-Rust sparse LU (CPML-symmetric PARDISO to its equation-scaled form), COLAMD/MMD/METIS to minimum degree; complex64 factors are refactored in complex128. Only rebuild_factor() reads the backend."
    });
    Ok((rust, mapping))
}

fn config_from_manifest(manifest: &Value) -> Result<(BankConfig, Value), EditError> {
    match manifest.get("rust_config") {
        Some(rust) => {
            let config = BankConfig::from_json(rust)?;
            if !py_eq(&python_config(&config), &manifest["config"]) {
                return Err(EditError::bank_load(
                    "bank manifest rust_config does not map to its Python config",
                ));
            }
            Ok((config, json!({"source": "rust_config"})))
        }
        None => rust_config_from_python(&manifest["config"]),
    }
}

// ---------------------------------------------------------------------------
// EditBank persistence
// ---------------------------------------------------------------------------

fn io_error(error: impl std::fmt::Display) -> EditError {
    EditError::bank(format!("bank save failed: {error}"))
}

impl EditBank {
    /// Persist the numeric arrays and the manifest (`EditBank.save`).
    ///
    /// The arrays file is written atomically through `bank-arrays.npz.writing`.
    /// Returns `{'directory', 'arrays', 'bytes'}` as Python does.
    pub fn save(&self, directory: &Path, include_baseline_state: bool) -> Result<Value, EditError> {
        fs::create_dir_all(directory).map_err(io_error)?;
        let m = self.m;
        let mut members: Vec<(String, NpyArray)> = vec![
            ("union_indices".into(), NpyArray::i64(&self.union, &[m])),
            ("z0".into(), NpyArray::c128(&self.z0, &[m])),
            ("G".into(), NpyArray::dense(&self.g)),
        ];
        for entry in &self.linear {
            let name = &entry.name;
            members.push((format!("linear__{name}__Q"), NpyArray::dense(&entry.q)));
            members.push((
                format!("linear__{name}__y0"),
                NpyArray::c128(&entry.y0, &[entry.y0.len()]),
            ));
        }
        for entry in &self.quadratic {
            let name = &entry.name;
            members.push((format!("quadratic__{name}__R"), NpyArray::dense(&entry.r)));
            members.push((
                format!("quadratic__{name}__g"),
                NpyArray::c128(&entry.g, &[entry.g.len()]),
            ));
            members.push((
                format!("quadratic__{name}__p0"),
                NpyArray::f64(&[entry.p0], &[]),
            ));
            if entry.local_kind == COMPACT_KIND {
                members.push((
                    format!("quadratic__{name}__w0"),
                    NpyArray::f64(
                        &entry.union_baseline_weight,
                        &[entry.union_baseline_weight.len()],
                    ),
                ));
                members.push((
                    format!("quadratic__{name}__union"),
                    NpyArray::i64(&entry.union_coordinates, &[entry.union_coordinates.len()]),
                ));
            }
        }
        if include_baseline_state {
            let x0 = self
                .x0
                .as_ref()
                .ok_or_else(|| EditError::bank("baseline state is not available in this bank"))?;
            members.push(("x0".into(), NpyArray::c128(x0, &[x0.len()])));
        }
        let supported = self.accepted.as_ref().is_none_or(|c| c.delta.supported());
        let mut accepted = json!({"design_id": self.accepted_design_id(), "generation": self.generation, "supported": supported});
        if let Some(candidate) = self.accepted.as_ref().filter(|c| c.delta.supported()) {
            let array = match &candidate.delta.values {
                DeltaValues::Diagonal(v) => NpyArray::c128(v, &[v.len()]),
                DeltaValues::General(d) => NpyArray::dense(d),
                DeltaValues::Unsupported => unreachable!("supported deltas carry values"),
            };
            members.push(("accepted_values".into(), array));
            accepted["kind"] = json!(candidate.delta.kind());
        }
        let arrays: Map<String, Value> = members
            .iter()
            .map(|(name, a)| {
                (
                    name.clone(),
                    json!({"shape": a.shape, "dtype": a.dtype_name()}),
                )
            })
            .collect();
        let mut manifest = json!({
            "schema": SCHEMA, "identity": self.identity, "token": self.token,
            "baseline_design_id": self.baseline_design_id, "m": m, "n": self.n,
            "config": python_config(&self.config), "rust_config": self.config.to_json(),
            "policy": self.policy, "arrays": arrays,
            "linear_maps": self.linear.iter().map(|e| (e.name.clone(), json!({"rows": e.rows, "identity": e.identity}))).collect::<Map<_, _>>(),
            "quadratic_maps": self.quadratic.iter().map(|e| (e.name.clone(), quadratic_spec(e))).collect::<Map<_, _>>(),
            "counters_at_save": self.counters.to_json(), "timings_at_save": self.timings,
            "ledger_at_save": self.ledger, "build": self.build_record, "accepted_at_save": accepted,
            "maintenance": {"due": self.maintenance_due, "condition_flag": self.condition_flag,
                            "commits_since_reverification": self.commits_since_reverification, "log": self.maintenance_log},
            "factor_retained_at_save": self.factor_retained(),
            "baseline_state_included": include_baseline_state,
            "persistence_policy": PERSISTENCE_POLICY,
        });
        if let Some(view) = &self.reference {
            manifest["reference_view_at_save"] = view.persistence_record();
        }
        let text = py_dumps_indent(&manifest);
        members.push(("manifest_json".into(), NpyArray::text(&text)));
        let temporary = directory.join(format!("{ARRAYS_FILE}.writing"));
        let written = write_npz(&temporary, &members)
            .and_then(|()| fs::rename(&temporary, directory.join(ARRAYS_FILE)));
        if let Err(error) = written {
            let _ = fs::remove_file(&temporary);
            return Err(io_error(error));
        }
        fs::write(directory.join(MANIFEST_FILE), text.as_bytes()).map_err(io_error)?;
        let mut names: Vec<String> = members.iter().map(|(n, _)| n.clone()).collect();
        names.sort();
        let bytes: usize = members.iter().map(|(_, a)| a.nbytes()).sum();
        Ok(json!({"directory": directory.display().to_string(), "arrays": names, "bytes": bytes}))
    }

    /// Validate every structural identity, shape, dtype and value of a saved
    /// bank (`EditBank.load`); never executes persisted code.
    pub fn load(
        directory: &Path,
        expected_identity: Option<&Value>,
        fallback: Option<Fallback>,
        output_validator: Option<OutputValidator>,
    ) -> Result<EditBank, EditError> {
        let manifest_path = directory.join(MANIFEST_FILE);
        let arrays_path = directory.join(ARRAYS_FILE);
        if !manifest_path.is_file() || !arrays_path.is_file() {
            return Err(EditError::bank_load(
                "bank directory is missing its manifest or arrays file",
            ));
        }
        let text = fs::read_to_string(&manifest_path)
            .map_err(|_| EditError::bank_load("bank manifest is not valid JSON"))?;
        let manifest: Value = serde_json::from_str(&text)
            .map_err(|_| EditError::bank_load("bank manifest is not valid JSON"))?;
        if !manifest.is_object() || manifest.get("schema") != Some(&json!(SCHEMA)) {
            return Err(EditError::bank_load("bank manifest schema mismatch"));
        }
        for key in [
            "identity",
            "token",
            "baseline_design_id",
            "m",
            "config",
            "arrays",
            "linear_maps",
            "quadratic_maps",
        ] {
            if manifest.get(key).is_none() {
                return Err(EditError::bank_load(format!("bank manifest lacks {key}")));
            }
        }
        if let Some(expected) = expected_identity
            && !py_eq(expected, &manifest["identity"])
        {
            return Err(EditError::bank_load(
                "bank identity differs from the expected structural identity",
            ));
        }
        if manifest["token"].as_str() != Some(py_dumps(&manifest["identity"]).as_str()) {
            return Err(EditError::bank_load(
                "bank token does not match its identity",
            ));
        }
        let (config, config_mapping) = config_from_manifest(&manifest)?;
        let expected_arrays = manifest["arrays"]
            .as_object()
            .ok_or_else(|| EditError::bank_load("bank manifest arrays must be an object"))?;
        let mut data = read_npz(&arrays_path)
            .map_err(|e| EditError::bank_load(format!("bank arrays unreadable: {e}")))?;
        let embedded = data
            .remove("manifest_json")
            .ok_or_else(|| EditError::bank_load("bank arrays lack the embedded manifest"))?;
        let embedded_text = embedded
            .as_texts()
            .filter(|t| t.len() == 1 && embedded.shape.is_empty())
            .map(|t| t[0].clone());
        if embedded_text.as_deref() != Some(py_dumps_indent(&manifest).as_str()) {
            return Err(EditError::bank_load(
                "embedded manifest differs from the manifest file",
            ));
        }
        let files: BTreeSet<&String> = data.keys().collect();
        let declared: BTreeSet<&String> = expected_arrays.keys().collect();
        let missing: Vec<Value> = declared.difference(&files).map(|s| json!(s)).collect();
        let extra: Vec<Value> = files.difference(&declared).map(|s| json!(s)).collect();
        if !missing.is_empty() || !extra.is_empty() {
            return Err(EditError::bank_load(format!(
                "bank arrays incomplete or foreign: missing {}, extra {}",
                crate::metamaterial::py_repr(&Value::Array(missing)),
                crate::metamaterial::py_repr(&Value::Array(extra))
            )));
        }
        let mut arrays_bytes = 0usize;
        for (name, spec) in expected_arrays {
            let value = &data[name];
            let shape: Option<Vec<usize>> = spec["shape"]
                .as_array()
                .and_then(|a| a.iter().map(|v| v.as_u64().map(|x| x as usize)).collect());
            if shape.as_ref() != Some(&value.shape)
                || spec["dtype"].as_str() != Some(value.dtype_name().as_str())
            {
                return Err(EditError::bank_load(format!(
                    "bank array {name:?}: shape/dtype {}/{} differs from manifest {}",
                    tuple(&value.shape),
                    value.dtype_name(),
                    py_dumps(spec)
                )));
            }
            if !value.all_finite() {
                return Err(EditError::bank_load(format!(
                    "bank array {name:?}: non-finite values"
                )));
            }
            arrays_bytes += value.nbytes();
        }
        let m = manifest["m"]
            .as_u64()
            .ok_or_else(|| EditError::bank_load("bank manifest m must be an integer"))?
            as usize;
        let union_array = &data["union_indices"];
        let union = match (&union_array.data, union_array.as_indices()) {
            (NpyData::I64(_), Some(u)) if union_array.shape == [m] => {
                let unique: BTreeSet<&usize> = u.iter().collect();
                (unique.len() == m).then_some(u)
            }
            _ => None,
        }
        .ok_or_else(|| {
            EditError::bank_load(
                "bank union indices are not a unique nonnegative int64 roster of the recorded size",
            )
        })?;
        let g = data.get("G").and_then(|a| {
            (a.shape == [m, m])
                .then(|| a.as_c128())
                .flatten()
                .map(|v| DMat::from_rows(m, m, v.to_vec()))
        });
        let z0 = data
            .get("z0")
            .and_then(|a| (a.shape == [m]).then(|| a.as_c128()).flatten())
            .map(<[C64]>::to_vec);
        let (Some(g), Some(z0)) = (g, z0) else {
            return Err(EditError::bank_load("bank G/z0 shape or dtype mismatch"));
        };
        let mut linear = Vec::new();
        for (name, spec) in manifest["linear_maps"]
            .as_object()
            .ok_or_else(|| EditError::bank_load("bank manifest linear_maps must be an object"))?
        {
            let rows = spec["rows"].as_u64().map(|r| r as usize);
            let q = data.get(&format!("linear__{name}__Q"));
            let y0 = data.get(&format!("linear__{name}__y0"));
            let entry = match (rows, q, y0) {
                (Some(rows), Some(q), Some(y0))
                    if q.shape == [rows, m]
                        && y0.shape == [rows]
                        && q.as_c128().is_some()
                        && y0.as_c128().is_some() =>
                {
                    LinearEntry {
                        name: name.clone(),
                        map: None,
                        q: DMat::from_rows(rows, m, q.as_c128().unwrap_or_default().to_vec()),
                        y0: y0.as_c128().unwrap_or_default().to_vec(),
                        identity: spec["identity"].clone(),
                        rows,
                    }
                }
                _ => {
                    return Err(EditError::bank_load(format!(
                        "linear map {name:?}: persisted arrays incomplete or mismatched"
                    )));
                }
            };
            linear.push(entry);
        }
        let mut quadratic = Vec::new();
        for (name, spec) in manifest["quadratic_maps"]
            .as_object()
            .ok_or_else(|| EditError::bank_load("bank manifest quadratic_maps must be an object"))?
        {
            let r = data.get(&format!("quadratic__{name}__R"));
            let gq = data.get(&format!("quadratic__{name}__g"));
            let p0 = data.get(&format!("quadratic__{name}__p0"));
            let (Some(r), Some(gq), Some(p0)) = (r, gq, p0) else {
                return Err(EditError::bank_load(format!(
                    "quadratic map {name:?}: persisted arrays incomplete or mismatched"
                )));
            };
            if r.shape != [m, m]
                || gq.shape != [m]
                || !p0.shape.is_empty()
                || r.as_c128().is_none()
                || gq.as_c128().is_none()
                || p0.as_f64().is_none()
            {
                return Err(EditError::bank_load(format!(
                    "quadratic map {name:?}: persisted arrays incomplete or mismatched"
                )));
            }
            let local_kind = spec["local_kind"].as_str().unwrap_or_default();
            if !LOCAL_KINDS.contains(&local_kind) {
                return Err(EditError::bank_load(format!(
                    "quadratic map {name:?}: unknown local correction kind"
                )));
            }
            let variable_local_factor =
                spec["variable_local_factor"].as_f64().ok_or_else(|| {
                    EditError::bank_load(format!(
                        "quadratic map {name:?}: variable_local_factor must be a number"
                    ))
                })?;
            let mut entry = QuadraticEntry {
                name: name.clone(),
                map: None,
                r: DMat::from_rows(m, m, r.as_c128().unwrap_or_default().to_vec()),
                g: gq.as_c128().unwrap_or_default().to_vec(),
                p0: p0.as_f64().unwrap_or_default()[0],
                identity: spec["identity"].clone(),
                rows: spec["rows"].as_u64().unwrap_or(0) as usize,
                strategy: spec["strategy"].as_str().map(str::to_string),
                variable_local_factor,
                local_kind: local_kind.into(),
                baseline_sample_imaginary_residue: 0.,
                union_coordinates: Vec::new(),
                union_baseline_weight: Vec::new(),
                weight_source: "none".into(),
                weight_roundoff_tolerance: 0.,
                p0_union: 0.,
                baseline_weight_diagnostics: Value::Null,
                hermitian_defect: 0.,
            };
            let w0 = data.get(&format!("quadratic__{name}__w0"));
            let bound = data.get(&format!("quadratic__{name}__union"));
            if local_kind == COMPACT_KIND {
                let source = spec["weight_source"].as_str();
                if !source.is_some_and(|s| WEIGHT_SOURCES.contains(&s)) {
                    return Err(EditError::bank_load(format!(
                        "quadratic map {name:?}: compact total policy needs an explicit persisted weight_source in {WEIGHT_SOURCES:?}; no silent reinterpretation of an older bank"
                    )));
                }
                let tolerance = spec["weight_roundoff_tolerance"]
                    .as_f64()
                    .filter(|_| spec["weight_roundoff_tolerance"].is_number());
                let p0_union = spec["p0_union"]
                    .as_f64()
                    .filter(|_| spec["p0_union"].is_number());
                let (Some(w0), Some(bound), Some(tolerance), Some(p0_union)) =
                    (w0, bound, tolerance, p0_union)
                else {
                    return Err(EditError::bank_load(format!(
                        "quadratic map {name:?}: compact total policy needs persisted union weights, coordinates, tolerance and baseline union value"
                    )));
                };
                let weights = w0.as_f64().filter(|_| w0.shape == [m]);
                let coordinates = match bound.data {
                    NpyData::I64(_) if bound.shape == [m] => bound.as_indices(),
                    _ => None,
                };
                let (Some(weights), Some(coordinates)) = (weights, coordinates) else {
                    return Err(EditError::bank_load(format!(
                        "quadratic map {name:?}: compact weight/coordinate arrays have the wrong shape or dtype"
                    )));
                };
                if weights.iter().any(|w| *w < 0.)
                    || !tolerance.is_finite()
                    || tolerance < 0.
                    || !p0_union.is_finite()
                {
                    return Err(EditError::bank_load(format!(
                        "quadratic map {name:?}: compact weights must be nonnegative with a finite nonnegative tolerance"
                    )));
                }
                if coordinates != union {
                    return Err(EditError::bank_load(format!(
                        "quadratic map {name:?}: compact union coordinates differ from the bank union"
                    )));
                }
                if variable_local_factor <= 0. {
                    return Err(EditError::bank_load(format!(
                        "quadratic map {name:?}: compact policy needs a positive delta-to-weight factor"
                    )));
                }
                entry.union_coordinates = coordinates;
                entry.union_baseline_weight = weights.to_vec();
                entry.weight_roundoff_tolerance = tolerance;
                entry.p0_union = p0_union;
                entry.weight_source = source.unwrap_or_default().into();
            } else if w0.is_some() || bound.is_some() {
                return Err(EditError::bank_load(format!(
                    "quadratic map {name:?}: compact weight arrays are present for a non-compact policy; no silent reinterpretation"
                )));
            }
            quadratic.push(entry);
        }
        let x0 = match data.get("x0") {
            None => None,
            Some(a) => Some(
                a.as_c128()
                    .filter(|_| a.shape.len() == 1)
                    .ok_or_else(|| {
                        EditError::bank_load("bank baseline state x0 must be a complex vector")
                    })?
                    .to_vec(),
            ),
        };
        let baseline_design_id = manifest["baseline_design_id"]
            .as_str()
            .ok_or_else(|| EditError::bank_load("bank baseline_design_id must be text"))?
            .to_string();
        let mut bank = EditBank::from_parts(BankParts {
            identity: manifest["identity"].clone(),
            union,
            g: Arc::new(g),
            z0: Arc::new(z0),
            linear,
            quadratic,
            config,
            baseline_design_id,
        })?;
        if bank.token != manifest["token"].as_str().unwrap_or_default() {
            return Err(EditError::bank_load(
                "reconstructed bank token differs from the persisted token",
            ));
        }
        let included = x0.is_some();
        bank.n = x0.as_ref().map(Vec::len);
        bank.x0 = x0;
        if let Some(n) = manifest["n"].as_u64() {
            bank.n = Some(n as usize);
        }
        bank.fallback = fallback;
        bank.output_validator = output_validator;
        bank.ledger = manifest["ledger_at_save"]
            .as_object()
            .cloned()
            .unwrap_or_default();
        bank.build_record = manifest["build"].as_object().cloned().unwrap_or_default();
        bank.cold = true;
        bank.counters.extra.insert(
            "counters_at_save".into(),
            manifest
                .get("counters_at_save")
                .cloned()
                .unwrap_or_else(|| json!({})),
        );
        bank.ledger.insert(
            "cold_load".into(),
            json!({"directory": directory.display().to_string(), "factor_retained": false,
                   "baseline_state_included": included, "arrays_bytes": arrays_bytes,
                   "config_mapping": config_mapping}),
        );
        Ok(bank)
    }
}

// ---------------------------------------------------------------------------
// PecToggleBank persistence
// ---------------------------------------------------------------------------

fn npz_path(path: &Path) -> PathBuf {
    if path.extension().and_then(|e| e.to_str()) == Some("npz") {
        path.to_path_buf()
    } else {
        let mut text = path.as_os_str().to_owned();
        text.push(".npz");
        PathBuf::from(text)
    }
}

/// Distinguishes concurrent temporary files of one process.
static TEMPORARY_COUNTER: AtomicUsize = AtomicUsize::new(0);

impl PecToggleBank {
    /// `PecToggleBank.save`: one `.npz` (NumPy appends `.npz` when absent);
    /// returns the written path.
    pub fn save(&self, path: &Path) -> Result<PathBuf, EditError> {
        self.save_members(path, None)
    }

    /// [`Self::save`] plus an `identity` member (the compact JSON identity
    /// record; schema, caller's canonical scene identity text, frequency, tile
    /// ids, unknown count) for [`Self::load_checked`]. Plain [`Self::load`]
    /// ignores the extra member.
    pub fn save_with_identity(
        &self,
        path: &Path,
        identity: &BankIdentity,
    ) -> Result<PathBuf, EditError> {
        self.save_members(path, Some(identity))
    }

    fn save_members(
        &self,
        path: &Path,
        identity: Option<&BankIdentity>,
    ) -> Result<PathBuf, EditError> {
        let target = npz_path(path);
        if let Some(parent) = target.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)
                .map_err(|e| EditError::pec_bank(format!("toggle bank save failed: {e}")))?;
        }
        let tiles: Vec<String> = self.slots.keys().cloned().collect();
        let lengths: Vec<usize> = tiles.iter().map(|t| self.slots[t].len()).collect();
        let values: Vec<usize> = tiles.iter().flat_map(|t| self.slots[t].clone()).collect();
        let m = self.union.len();
        let mut members = vec![
            ("union".to_string(), NpyArray::i64(&self.union, &[m])),
            ("G".into(), NpyArray::dense(&self.g)),
            ("z0".into(), NpyArray::c128(&self.z0, &[self.z0.len()])),
            ("h".into(), NpyArray::c128(&self.h, &[self.h.len()])),
            ("v0".into(), NpyArray::c128(&[self.v0], &[])),
            ("tile_ids".into(), NpyArray::texts(&tiles)),
            (
                "slot_lengths".into(),
                NpyArray::i64(&lengths, &[lengths.len()]),
            ),
            (
                "slot_values".into(),
                NpyArray::i64(&values, &[values.len()]),
            ),
            (
                "frequency_hz".into(),
                NpyArray::f64(&[self.frequency_hz], &[]),
            ),
            ("meta".into(), NpyArray::text(&py_dumps(&self.meta))),
        ];
        if let Some(identity) = identity {
            members.push((
                "identity".into(),
                NpyArray::text(&py_dumps(&identity.to_json())),
            ));
        }
        // Write a sibling temporary file, sync it, then rename it over the
        // target: a reader sees the old file or the complete new one, never
        // a partial write, and a crash leaves at most a stray temporary.
        let mut temporary = target.as_os_str().to_owned();
        temporary.push(format!(
            ".partial-{}-{}",
            std::process::id(),
            TEMPORARY_COUNTER.fetch_add(1, AtomicOrdering::Relaxed)
        ));
        let temporary = PathBuf::from(temporary);
        let written =
            write_npz(&temporary, &members).and_then(|()| fs::rename(&temporary, &target));
        if let Err(e) = written {
            let _ = fs::remove_file(&temporary);
            return Err(EditError::pec_bank(format!("toggle bank save failed: {e}")));
        }
        Ok(target)
    }

    /// `PecToggleBank.load`, with shape checks the Python loader leaves implicit.
    pub fn load(path: &Path) -> Result<PecToggleBank, EditError> {
        let data = read_npz(path)
            .map_err(|e| EditError::pec_bank(format!("toggle bank unreadable: {e}")))?;
        Self::from_members(&data)
    }

    /// [`Self::load`] that also requires the saved identity record to equal
    /// `expected` exactly (floats bitwise) and to agree with the loaded bank
    /// (frequency, operator clock, tile ids and unknown count against its
    /// arrays and meta). Every refusal is kind `BankLoad` with a typed reason:
    /// `BankMissing` (no file: the normal cache miss), `BankUnreadable`
    /// (unreadable, truncated or malformed file), `IdentityMissing`, or
    /// `IdentityMismatch(field)` with field `schema`, `operator_revision`,
    /// `scene_identity`, `frequency_hz`, `dt_s`, `theta`, `tile_ids`,
    /// `unknowns` or `bank` (the record disagrees with the loaded bank).
    pub fn load_checked(path: &Path, expected: &BankIdentity) -> Result<PecToggleBank, EditError> {
        let unreadable = |e: String| {
            EditError::bank_load(format!("toggle bank unreadable: {e}"))
                .with_refusal(ToggleRefusal::BankUnreadable)
        };
        match fs::metadata(path) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Err(EditError::bank_load(format!(
                    "toggle bank missing: {}",
                    path.display()
                ))
                .with_refusal(ToggleRefusal::BankMissing));
            }
            Err(e) => return Err(unreadable(format!("{}: {e}", path.display()))),
            Ok(_) => {}
        }
        let data = read_npz(path).map_err(unreadable)?;
        let missing = || {
            EditError::bank_load("toggle bank has no identity record")
                .with_refusal(ToggleRefusal::IdentityMissing)
        };
        let text = data
            .get("identity")
            .and_then(|a| a.as_texts())
            .filter(|t| t.len() == 1)
            .map(|t| t[0].clone())
            .ok_or_else(missing)?;
        let mismatch = |field: &'static str| {
            EditError::bank_load(format!(
                "toggle bank identity differs from the request: {field}"
            ))
            .with_refusal(ToggleRefusal::IdentityMismatch(field))
        };
        let record = serde_json::from_str::<Value>(&text).map_err(|_| missing())?;
        // A record of another schema version (e.g. /1 without the operator
        // clock) is a schema mismatch, not a missing identity.
        if let Some(schema) = record["schema"].as_str()
            && schema != super::toggle::IDENTITY_SCHEMA
        {
            return Err(mismatch("schema"));
        }
        let saved = BankIdentity::from_json(&record).ok_or_else(missing)?;
        let bank = Self::from_members(&data).map_err(|e| {
            unreadable(
                e.message
                    .trim_start_matches("toggle bank unreadable: ")
                    .to_string(),
            )
        })?;
        if !saved.describes(&bank) {
            return Err(mismatch("bank"));
        }
        if let Some(field) = saved.mismatch(expected) {
            return Err(mismatch(field));
        }
        Ok(bank)
    }

    fn from_members(data: &BTreeMap<String, NpyArray>) -> Result<PecToggleBank, EditError> {
        let bad = |what: &str| EditError::pec_bank(format!("toggle bank unreadable: {what}"));
        let get = |name: &str| {
            data.get(name)
                .ok_or_else(|| bad(&format!("missing {name}")))
        };
        let union = get("union")?
            .as_indices()
            .ok_or_else(|| bad("union must be nonnegative integers"))?;
        let m = union.len();
        let g = get("G")?;
        if g.shape != [m, m] {
            return Err(bad("G must be union x union"));
        }
        let g = DMat::from_rows(
            m,
            m,
            g.as_c128()
                .ok_or_else(|| bad("G must be complex128"))?
                .to_vec(),
        );
        let vector = |name: &str| -> Result<Vec<C64>, EditError> {
            let a = get(name)?;
            if a.shape != [m] {
                return Err(bad(&format!("{name} must have the union length")));
            }
            Ok(a.as_c128()
                .ok_or_else(|| bad(&format!("{name} must be complex128")))?
                .to_vec())
        };
        let z0 = vector("z0")?;
        let h = vector("h")?;
        let v0 = get("v0")?
            .as_c128()
            .filter(|v| v.len() == 1)
            .ok_or_else(|| bad("v0 must be one complex value"))?[0];
        let tiles: Vec<String> = {
            let a = get("tile_ids")?;
            match a.as_texts() {
                Some(t) => t.to_vec(),
                None if a.is_empty() => Vec::new(),
                None => return Err(bad("tile_ids must be text")),
            }
        };
        let lengths = get("slot_lengths")?
            .as_indices()
            .ok_or_else(|| bad("slot_lengths must be nonnegative integers"))?;
        let values = get("slot_values")?
            .as_indices()
            .ok_or_else(|| bad("slot_values must be nonnegative integers"))?;
        if lengths.len() != tiles.len()
            || lengths.iter().sum::<usize>() != values.len()
            || values.iter().any(|&v| v >= m)
        {
            return Err(bad("tile slots disagree with the union"));
        }
        let mut slots = BTreeMap::new();
        let mut start = 0;
        for (tile, &length) in tiles.iter().zip(&lengths) {
            slots.insert(tile.clone(), values[start..start + length].to_vec());
            start += length;
        }
        let frequency_hz = get("frequency_hz")?
            .as_f64()
            .filter(|v| v.len() == 1)
            .ok_or_else(|| bad("frequency_hz must be one float"))?[0];
        let meta_text = get("meta")?
            .as_texts()
            .filter(|t| t.len() == 1)
            .map(|t| t[0].clone())
            .ok_or_else(|| bad("meta must be one JSON string"))?;
        let meta: Value =
            serde_json::from_str(&meta_text).map_err(|_| bad("meta is not valid JSON"))?;
        Ok(PecToggleBank {
            frequency_hz,
            union,
            slots,
            g,
            z0,
            h,
            v0,
            meta,
            last_diagnostics: json!({}),
            lu_threads: 1,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_json_text() {
        let v = json!({"b": [1, 2.5, {}], "a": {"z": [], "y": 1e-10, "x": 1e16, "w": "é"}});
        assert_eq!(
            py_dumps(&v),
            r#"{"a": {"w": "\u00e9", "x": 1e+16, "y": 1e-10, "z": []}, "b": [1, 2.5, {}]}"#
        );
        assert_eq!(
            py_dumps_indent(&v),
            "{\n  \"a\": {\n    \"w\": \"\\u00e9\",\n    \"x\": 1e+16,\n    \"y\": 1e-10,\n    \"z\": []\n  },\n  \"b\": [\n    1,\n    2.5,\n    {}\n  ]\n}"
        );
        assert_eq!(py_float(0.1), "0.1");
        assert_eq!(py_float(1e-5), "1e-05");
        assert_eq!(py_float(123456789012345680.), "1.2345678901234568e+17");
        assert_eq!(py_float(1000000000000.), "1000000000000.0");
    }

    #[test]
    fn npy_round_trip() {
        let arrays = [
            NpyArray::i64(&[1, 2, 3], &[3]),
            NpyArray::f64(&[0.5], &[]),
            NpyArray::c128(&[C64::new(1., -2.), C64::new(3., 4.)], &[1, 2]),
            NpyArray::text("ab\u{e9}"),
            NpyArray::texts(&["x".into(), "longer".into()]),
            NpyArray::bools(&[true, false, true], &[3]),
        ];
        for a in arrays {
            let bytes = a.encode();
            assert_eq!(
                (u16::from_le_bytes([bytes[8], bytes[9]]) as usize + 10) % 64,
                0
            );
            assert_eq!(NpyArray::decode(&bytes).unwrap(), a);
        }
    }
}
