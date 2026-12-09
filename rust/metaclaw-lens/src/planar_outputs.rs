//! Bounded original export of complete analytical planar lens results.
//!
//! Port of python/metaclaw_solvers/lens/worker.py `export_result` (lines
//! 149-208) for `metahz.lens-result/v1` and of geometry.py `export_geometry`.
//! The export only re-serializes stored numerical evidence: fields are never
//! recomputed, and the geometry is the exact evaluated cell union (no
//! decimation, no substitution). Every artifact is encoded and checked in
//! memory before the first file is created. Files are created new (never
//! overwritten), flushed with `sync_all` and read back byte for byte. The
//! `result.yaml` completion marker is published last through a non-replacing
//! hard link. This is not a power-loss guarantee.
//!
//! Detailed distant-focus arrays (`distant-focus.npz`) are a separate migration
//! route; such results are refused
//! before any output instead of being exported without that data.
use crate::{
    planar_candidate::{FAMILIES, MAX_LENSES},
    planar_geometry::lens_grid,
    planar_material::{effective_permittivity, unit_cell_transmission},
    planar_mesh::{
        MAX_GEOMETRY_BYTES, MAX_STL_FACES, ascii_stl, binary_stl, cell_grid, cell_values,
        indexed_mesh, mesh_topology, pec_backing_record, py_repr, zone_plate_pattern,
    },
    planar_weights::aperture_elements,
};
use metaclaw_contracts::{ApiError, ErrorCode};
use num_complex::Complex64 as C;
use serde_json::{Map, Value, json};
use std::{
    fs,
    io::{Cursor, ErrorKind, Read, Write},
    path::Path,
};
use zip::{CompressionMethod, ZipWriter, write::SimpleFileOptions};

type Result<T> = std::result::Result<T, ApiError>;

/// Result schema exported by this module.
pub const RESULT_SCHEMA: &str = "metahz.lens-result/v1";
/// `fields.npz` schema.
pub const FIELDS_SCHEMA: &str = "metahz.lens-complex-fields/v1";
/// `geometry.npz` schema.
pub const SOLID_SCHEMA: &str = "metahz.lens-indexed-solid/v1";
/// Original byte bounds of the YAML artifacts.
pub const MAX_RESULT_BYTES: usize = 48 << 20;
pub const MAX_SCENE_BYTES: usize = 2 << 20;
pub const MAX_CANDIDATE_BYTES: usize = 8 << 20;
pub const MAX_METRICS_BYTES: usize = 2 << 20;
pub const MAX_PATTERN_BYTES: usize = 16 << 20;
pub const MAX_UNIT_CELL_TABLE_BYTES: usize = 16 << 20;
/// Explicit bound of every CSV table. The 48 MiB result bounds the stored
/// samples, so an original export stays below it; overrun fails closed.
pub const MAX_TABLE_BYTES: usize = 384 << 20;
/// Explicit bound of the numbers read from stored field and point arrays.
pub const MAX_FIELD_NUMBERS: usize = 16 << 20;
/// Field ownership roster in the original record order.
pub const FIELD_NAMES: [&str; 4] = ["tx_bare", "tx_lens", "rx_bare", "rx_lens"];
/// Artifacts every export produces, in the original roster order.
pub const BASE_ARTIFACTS: [&str; 8] = [
    "scene.yaml",
    "candidate.yaml",
    "result.yaml",
    "metrics.yaml",
    "fields.npz",
    "fields.csv",
    "weights.csv",
    "geometry.csv",
];
/// Family-dependent artifacts, in the original roster order.
pub const OPTIONAL_ARTIFACTS: [&str; 7] = [
    "lens.stl",
    "geometry.npz",
    "pattern.yaml",
    "pattern.csv",
    "infill.csv",
    "cell-states.csv",
    "unit-cell-table.yaml",
];
/// Every name this module may create.
pub const ARTIFACT_WHITELIST: [&str; 17] = [
    "scene.yaml",
    "candidate.yaml",
    "result.yaml",
    "metrics.yaml",
    "fields.npz",
    "fields.csv",
    "weights.csv",
    "geometry.csv",
    "lens.stl",
    "geometry.npz",
    "pattern.yaml",
    "pattern.csv",
    "infill.csv",
    "cell-states.csv",
    "unit-cell-table.yaml",
    "trace.yaml",
    "distant-focus.npz",
];
/// Result keys written by the export itself.
pub const EXPORT_KEYS: [&str; 6] = [
    "artifacts",
    "geometry_export",
    "fabrication_export",
    "pattern_export",
    "infill_export",
    "state_map_export",
];
const STAGING: &str = "result.yaml.partial";
/// Names of refused routes and staging that must not pre-exist either.
const RESERVED: [&str; 2] = [STAGING, "distant-focus.npz"];
const WEIGHT_CONVENTION: &str = "reciprocal transmit equivalent; receive combiner conjugated";

/// Encoded export: the result with its export metadata and every artifact.
#[derive(Debug, Clone)]
pub struct Bundle {
    /// The result with the original export records and artifact roster.
    pub result: Value,
    /// Artifact names and exact bytes in original write order; `result.yaml` last.
    pub files: Vec<(&'static str, Vec<u8>)>,
}

fn invalid<T>(message: impl Into<String>) -> Result<T> {
    Err(ApiError::invalid(message))
}

fn io_error(message: impl std::fmt::Display) -> ApiError {
    ApiError::new(ErrorCode::Io, message.to_string())
}

/// Python truthiness of an optional value.
fn truthy(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64() != Some(0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

fn identity<'a>(value: &'a Value, name: &str) -> Result<&'a str> {
    match value.as_str() {
        Some(s) if !s.is_empty() && s.len() <= 256 && !s.contains('\0') => Ok(s),
        _ => invalid(format!("{name} must be a bounded nonempty string")),
    }
}

fn required<'a>(value: &'a Value, key: &str) -> Result<&'a Value> {
    value
        .get(key)
        .ok_or_else(|| ApiError::invalid(format!("Required export value '{key}' is absent")))
}

fn item<'a>(lens: &'a Value, key: &str, cell: usize) -> Result<&'a Value> {
    lens.get(key)
        .and_then(Value::as_array)
        .and_then(|values| values.get(cell))
        .ok_or_else(|| ApiError::invalid(format!("lens.{key} has no value for cell {cell}")))
}

fn number(value: &Value, name: &str) -> Result<f64> {
    value
        .as_f64()
        .filter(|x| x.is_finite())
        .ok_or_else(|| ApiError::invalid(format!("{name} must be a finite number")))
}

/// Text Python's csv writer emits for a scalar (`str`, so `repr` for floats).
fn py_text(value: &Value) -> Result<String> {
    Ok(match value {
        Value::String(s) => s.clone(),
        Value::Bool(b) => if *b { "True" } else { "False" }.into(),
        Value::Null => String::new(),
        Value::Number(n) => match (n.as_i64(), n.as_u64(), n.as_f64()) {
            (Some(i), _, _) => i.to_string(),
            (_, Some(u), _) => u.to_string(),
            (_, _, Some(f)) => py_repr(f),
            _ => return invalid("Unrepresentable number"),
        },
        _ => return invalid("A table cell must be a scalar"),
    })
}

/// Python `csv.writer` excel dialect: minimal quoting and `\r\n` rows.
struct Table {
    text: String,
}

impl Table {
    fn new(header: &[&str]) -> Result<Self> {
        let mut table = Table {
            text: String::new(),
        };
        table.row(header.iter().map(|s| s.to_string()))?;
        Ok(table)
    }

    fn row(&mut self, cells: impl IntoIterator<Item = String>) -> Result<()> {
        for (i, cell) in cells.into_iter().enumerate() {
            if i > 0 {
                self.text.push(',');
            }
            if cell.contains([',', '"', '\r', '\n']) {
                self.text.push('"');
                self.text.push_str(&cell.replace('"', "\"\""));
                self.text.push('"');
            } else {
                self.text.push_str(&cell);
            }
        }
        self.text.push_str("\r\n");
        if self.text.len() > MAX_TABLE_BYTES {
            return invalid(
                "Table artifact exceeds its bounded size; sampling and geometry were not changed",
            );
        }
        Ok(())
    }

    fn into_bytes(self) -> Vec<u8> {
        self.text.into_bytes()
    }
}

/// NumPy format 1.0 array bytes with NumPy's header and growth padding.
pub(crate) fn npy(descr: &str, shape: &[usize], payload: &[u8]) -> Vec<u8> {
    let shape_text = match shape {
        [] => "()".to_string(),
        [n] => format!("({n},)"),
        _ => format!(
            "({})",
            shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        ),
    };
    let mut header =
        format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape_text}, }}");
    if let Some(first) = shape.first() {
        header.push_str(&" ".repeat(21usize.saturating_sub(first.to_string().len())));
    }
    let padding = 64 - (10 + header.len() + 1) % 64;
    header.push_str(&" ".repeat(padding));
    header.push('\n');
    let mut out = Vec::with_capacity(10 + header.len() + payload.len());
    out.extend(b"\x93NUMPY\x01\x00");
    out.extend((header.len() as u16).to_le_bytes());
    out.extend(header.as_bytes());
    out.extend(payload);
    out
}

fn unicode_npy(values: &[&str], shape: &[usize]) -> Result<Vec<u8>> {
    if values.iter().any(|v| v.contains('\0')) {
        return invalid("Text arrays cannot hold NUL characters");
    }
    let width = values
        .iter()
        .map(|v| v.chars().count())
        .max()
        .unwrap_or(0)
        .max(1);
    let mut payload = Vec::with_capacity(values.len() * width * 4);
    for value in values {
        let mut count = 0;
        for c in value.chars() {
            payload.extend((c as u32).to_le_bytes());
            count += 1;
        }
        payload.resize(payload.len() + (width - count) * 4, 0);
    }
    Ok(npy(&format!("<U{width}"), shape, &payload))
}

pub(crate) fn text_npy(value: &str) -> Result<Vec<u8>> {
    unicode_npy(&[value], &[])
}

pub(crate) fn f64_npy(shape: &[usize], values: impl IntoIterator<Item = f64>) -> Vec<u8> {
    let payload: Vec<u8> = values.into_iter().flat_map(f64::to_le_bytes).collect();
    npy("<f8", shape, &payload)
}

fn u32_npy(shape: &[usize], values: impl IntoIterator<Item = u32>) -> Vec<u8> {
    let payload: Vec<u8> = values.into_iter().flat_map(u32::to_le_bytes).collect();
    npy("<u4", shape, &payload)
}

/// Rectangular numeric array as `np.asarray` sees it.
struct Tensor {
    shape: Vec<usize>,
    values: Vec<f64>,
    integer: bool,
}

fn tensor(value: &Value, budget: &mut usize) -> Result<Tensor> {
    fn walk(v: &Value, depth: usize, t: &mut Tensor, budget: &mut usize) -> Result<()> {
        match v {
            Value::Array(items) => {
                if depth >= 8 {
                    return invalid("Numerical array nesting exceeds 8 dimensions");
                }
                if t.shape.len() == depth {
                    if !t.values.is_empty() {
                        return invalid("Numerical array is ragged");
                    }
                    t.shape.push(items.len());
                } else if t.shape.len() < depth || t.shape[depth] != items.len() {
                    return invalid("Numerical array is ragged");
                }
                items
                    .iter()
                    .try_for_each(|item| walk(item, depth + 1, t, budget))
            }
            Value::Number(n) => {
                if t.shape.len() != depth {
                    return invalid("Numerical array is ragged");
                }
                if *budget == 0 {
                    return invalid("Stored numerical arrays exceed the bounded export size");
                }
                *budget -= 1;
                let x = number(v, "Numerical array value")?;
                if n.is_i64() || n.is_u64() {
                    if x.abs() > 9_007_199_254_740_992.0 {
                        return invalid("Integer array value is not exactly representable");
                    }
                } else {
                    t.integer = false;
                }
                t.values.push(x);
                Ok(())
            }
            _ => invalid("Numerical arrays hold only numbers"),
        }
    }
    let mut t = Tensor {
        shape: Vec::new(),
        values: Vec::new(),
        integer: true,
    };
    walk(value, 0, &mut t, budget)?;
    if t.values.is_empty() {
        t.integer = false;
    }
    Ok(t)
}

fn real_npy(t: &Tensor) -> Vec<u8> {
    if t.integer {
        let payload: Vec<u8> = t
            .values
            .iter()
            .flat_map(|v| (*v as i64).to_le_bytes())
            .collect();
        npy("<i8", &t.shape, &payload)
    } else {
        f64_npy(&t.shape, t.values.iter().copied())
    }
}

/// `np.asarray(real) + 1j * np.asarray(imag)`, including NumPy's signed zeros.
fn numpy_complex(re: f64, im: f64) -> (f64, f64) {
    let (scaled_re, scaled_im) = (0.0 * im - 1.0 * 0.0, 0.0 * 0.0 + 1.0 * im);
    (re + scaled_re, 0.0 + scaled_im)
}

/// NumPy `exp(0 + j y)`: exactly `(1, y)` for a zero argument, else `(cos y, sin y)`.
fn cexp_imag(y: f64) -> C {
    if y == 0.0 {
        C::new(1.0, y)
    } else {
        C::new(y.cos(), y.sin())
    }
}

/// NumPy pairwise summation of a contiguous complex128 vector.
fn pairwise_complex(values: &[C]) -> C {
    let n = values.len();
    if n < 4 {
        let mut total = C::new(0.0, 0.0);
        for v in values {
            total.re += v.re;
            total.im += v.im;
        }
        return total;
    }
    if n <= 64 {
        let mut r = [values[0], values[1], values[2], values[3]];
        let mut i = 4;
        while i < n - n % 4 {
            for (k, slot) in r.iter_mut().enumerate() {
                slot.re += values[i + k].re;
                slot.im += values[i + k].im;
            }
            i += 4;
        }
        let mut total = C::new(
            (r[0].re + r[1].re) + (r[2].re + r[3].re),
            (r[0].im + r[1].im) + (r[2].im + r[3].im),
        );
        for v in &values[i..] {
            total.re += v.re;
            total.im += v.im;
        }
        return total;
    }
    let split = (n - n % 8) / 2;
    let (a, b) = (
        pairwise_complex(&values[..split]),
        pairwise_complex(&values[split..]),
    );
    C::new(a.re + b.re, a.im + b.im)
}

/// Block YAML in the format of `metaclaw_contracts::yaml_output` with a byte
/// bound only (large field results exceed that encoder's node allowance).
fn yaml_text(value: &Value, max: usize) -> Result<String> {
    fn scalar(v: &Value) -> bool {
        !matches!(v, Value::Array(a) if !a.is_empty())
            && !matches!(v, Value::Object(o) if !o.is_empty())
    }
    fn token(v: &Value) -> Result<String> {
        serde_json::to_string(v).map_err(ApiError::from)
    }
    fn render(v: &Value, depth: usize, out: &mut String, max: usize) -> Result<()> {
        if depth > 64 {
            return invalid("YAML structural bound exceeded");
        }
        let prefix = "  ".repeat(depth);
        let entry = |out: &mut String, head: String, item: &Value| -> Result<()> {
            out.push_str(&prefix);
            out.push_str(&head);
            if scalar(item) {
                out.push(' ');
                out.push_str(&token(item)?);
                out.push('\n');
            } else {
                out.push('\n');
                render(item, depth + 1, out, max)?;
            }
            if out.len() > max {
                return invalid("YAML size bound exceeded");
            }
            Ok(())
        };
        match v {
            Value::Object(o) if !o.is_empty() => {
                for (key, item) in o {
                    let head = format!("{}:", serde_json::to_string(key).map_err(ApiError::from)?);
                    entry(out, head, item)?;
                }
            }
            Value::Array(a) if !a.is_empty() => {
                for item in a {
                    entry(out, "-".into(), item)?;
                }
            }
            _ => {
                out.push_str(&prefix);
                out.push_str(&token(v)?);
                out.push('\n');
            }
        }
        if out.len() > max {
            return invalid("YAML size bound exceeded");
        }
        Ok(())
    }
    let mut out = String::new();
    render(value, 0, &mut out, max)?;
    Ok(out)
}

/// Encodes YAML and requires that it parses back to exactly the same data.
pub(crate) fn yaml_checked(value: &Value, max: usize) -> Result<Vec<u8>> {
    let text = yaml_text(value, max)?;
    let parsed: Value = serde_yaml_ng::from_str(&text)
        .map_err(|e| ApiError::invalid(format!("YAML export does not parse back: {e}")))?;
    if &parsed != value {
        return invalid("YAML export verification changed the supplied data");
    }
    Ok(text.into_bytes())
}

/// Deterministic deflated NPZ with an exact member roster readback.
pub(crate) fn npz(arrays: &[(String, Vec<u8>)]) -> Result<Vec<u8>> {
    let options = SimpleFileOptions::default()
        .compression_method(CompressionMethod::Deflated)
        .last_modified_time(zip::DateTime::default());
    let mut zip = ZipWriter::new(Cursor::new(Vec::new()));
    for (name, bytes) in arrays {
        zip.start_file(format!("{name}.npy"), options)
            .map_err(io_error)?;
        zip.write_all(bytes)?;
    }
    let out = zip.finish().map_err(io_error)?.into_inner();
    let mut check = zip::ZipArchive::new(Cursor::new(&out[..])).map_err(io_error)?;
    if check.len() != arrays.len() {
        return Err(io_error("Numerical array roster differs"));
    }
    for (index, (name, expected)) in arrays.iter().enumerate() {
        let mut member = check.by_index(index).map_err(io_error)?;
        if member.name().map_err(io_error)? != format!("{name}.npy") {
            return Err(io_error("Numerical array roster differs"));
        }
        let mut data = Vec::with_capacity(expected.len());
        (&mut member)
            .take(expected.len() as u64 + 1)
            .read_to_end(&mut data)?;
        if data != *expected {
            return Err(io_error("Numerical array readback differs"));
        }
    }
    Ok(out)
}

/// `fields.npz` and `fields.csv` from the stored records (no recomputation).
fn field_exports(result: &Value, run_id: &str, candidate_id: &str) -> Result<(Vec<u8>, Vec<u8>)> {
    let mut arrays = vec![
        ("schema".to_string(), text_npy(FIELDS_SCHEMA)?),
        ("run_id".to_string(), text_npy(run_id)?),
        ("candidate_id".to_string(), text_npy(candidate_id)?),
    ];
    let mut table = Table::new(&[
        "record",
        "frequency_Hz",
        "beam_id",
        "field",
        "sample",
        "real",
        "imag",
    ])?;
    let mut budget = MAX_FIELD_NUMBERS;
    let records = match result.get("records") {
        None => &[][..],
        Some(v) => v
            .as_array()
            .ok_or_else(|| ApiError::invalid("records must be a list"))?
            .as_slice(),
    };
    for (i, record) in records.iter().enumerate() {
        if !record.is_object() {
            return invalid("Each record must be an object");
        }
        let frequency = number(required(record, "frequency_Hz")?, "record.frequency_Hz")?;
        let beam_id = record
            .get("beam_id")
            .and_then(Value::as_str)
            .ok_or_else(|| ApiError::invalid("record.beam_id must be a string"))?;
        arrays.push((format!("r{i}_frequency_Hz"), f64_npy(&[], [frequency])));
        arrays.push((format!("r{i}_beam_id"), text_npy(beam_id)?));
        let observation = record.get("observation").unwrap_or(record);
        if let Some(points) = observation.get("points_m") {
            arrays.push((
                format!("r{i}_points_m"),
                real_npy(&tensor(points, &mut budget)?),
            ));
        }
        let fields = match record.get("fields") {
            None => continue,
            Some(Value::Object(fields)) => fields,
            Some(_) => return invalid("record.fields must be an object"),
        };
        if let Some(name) = fields.keys().find(|k| !FIELD_NAMES.contains(&k.as_str())) {
            return invalid(format!(
                "Unrecognized stored field '{name}'; its ownership order is not defined"
            ));
        }
        let (frequency_text, beam_text) = (
            py_text(&record["frequency_Hz"])?,
            py_text(&record["beam_id"])?,
        );
        for name in FIELD_NAMES {
            let Some(field) = fields.get(name) else {
                continue;
            };
            let (Some(real), Some(imag)) = (field.get("real"), field.get("imag")) else {
                return invalid(format!("Field '{name}' must hold real and imag arrays"));
            };
            let (re, im) = (tensor(real, &mut budget)?, tensor(imag, &mut budget)?);
            if re.shape != im.shape {
                return invalid(format!("Field '{name}' real and imag shapes differ"));
            }
            let pairs: Vec<(f64, f64)> = re
                .values
                .iter()
                .zip(&im.values)
                .map(|(a, b)| numpy_complex(*a, *b))
                .collect();
            let payload: Vec<u8> = pairs
                .iter()
                .flat_map(|(a, b)| a.to_le_bytes().into_iter().chain(b.to_le_bytes()))
                .collect();
            arrays.push((format!("r{i}_{name}"), npy("<c16", &re.shape, &payload)));
            for (j, (a, b)) in pairs.iter().enumerate() {
                table.row([
                    i.to_string(),
                    frequency_text.clone(),
                    beam_text.clone(),
                    name.to_string(),
                    j.to_string(),
                    py_repr(*a),
                    py_repr(*b),
                ])?;
            }
        }
    }
    Ok((npz(&arrays)?, table.into_bytes()))
}

/// Original intermediate complex field archive. Unlike a final result, this
/// generation is admitted only by its atomically published checkpoint pointer.
pub fn checkpoint_fields(result:&Value,run_id:&str)->Result<Vec<u8>> {
    crate::planar_result::validate_result(result,None,None)?;
    let mut arrays=vec![("schema".into(),text_npy("metahz.lens-best-fields/v1")?),
        ("run_id".into(),text_npy(run_id)?),("candidate_id".into(),text_npy(identity(&result["candidate_id"],"candidate_id")?)?)];
    let mut budget=MAX_FIELD_NUMBERS;
    for (i,row) in result["records"].as_array().unwrap().iter().enumerate(){
        arrays.push((format!("r{i}_points_m"),real_npy(&tensor(&row["points_m"],&mut budget)?)));
        arrays.push((format!("r{i}_frequency_Hz"),f64_npy(&[],[number(&row["frequency_Hz"],"frequency")?])));
        arrays.push((format!("r{i}_beam_id"),text_npy(identity(&row["beam_id"],"beam_id")?)?));
        for name in FIELD_NAMES {
            let re=tensor(&row["fields"][name]["real"],&mut budget)?;let im=tensor(&row["fields"][name]["imag"],&mut budget)?;
            if re.shape!=im.shape{return invalid("Checkpoint complex shape differs");}
            let bytes=re.values.iter().zip(im.values).flat_map(|(a,b)|{let (r,i)=numpy_complex(*a,b);r.to_le_bytes().into_iter().chain(i.to_le_bytes())}).collect::<Vec<_>>();
            arrays.push((format!("r{i}_{name}"),npy("<c16",&re.shape,&bytes)));
        }
    }
    if arrays.iter().map(|(_,v)|v.len()).sum::<usize>()>64<<20 {return invalid("Checkpoint fields exceed original 64 MiB expanded allowance");}
    let data=npz(&arrays)?;
    if data.len()>64<<20{return invalid("Checkpoint fields exceed original 64 MiB stored allowance");}
    Ok(data)
}

fn state_id<'a>(lens: &'a Value, state: &Value) -> Result<&'a Value> {
    let index = state
        .as_u64()
        .and_then(|s| usize::try_from(s).ok())
        .ok_or_else(|| ApiError::invalid("Unit-cell state index must be a nonnegative integer"))?;
    lens["cell_table"]["states"]
        .as_array()
        .and_then(|states| states.get(index))
        .and_then(|state| state.get("id"))
        .ok_or_else(|| ApiError::invalid("Unit-cell state index outside table"))
}

/// Sorted unique active cells with `(cell, ix, iy, x_local, y_local)` (`_cell_rows`).
type CellRow = (usize, usize, usize, f64, f64);
fn cell_rows(lens: &Value) -> Result<Vec<CellRow>> {
    let (nx, ny, width, height) = cell_grid(lens)?;
    let mut cells = lens_grid(lens, 1)?.cells;
    cells.sort_unstable();
    cells.dedup();
    Ok(cells
        .into_iter()
        .map(|cell| {
            let (ix, iy) = (cell % nx, cell / nx);
            let x = (ix as f64 + 0.5) * width / nx as f64 - width / 2.0;
            let y = (iy as f64 + 0.5) * height / ny as f64 - height / 2.0;
            (cell, ix, iy, x, y)
        })
        .collect())
}

fn ids_of(lenses: &[&Value]) -> Vec<Value> {
    lenses.iter().map(|lens| lens["id"].clone()).collect()
}

/// Port of `export_geometry`: tables, family artifacts and export records.
fn geometry_exports(
    result: &Value,
    out: &mut Map<String, Value>,
    files: &mut Vec<(&'static str, Vec<u8>)>,
    run_id: &str,
    candidate_id: &str,
) -> Result<()> {
    let scene = result.get("evaluated_scene").unwrap_or(&result["scene"]);
    let lenses = result["candidate"]
        .get("lenses")
        .and_then(Value::as_array)
        .filter(|l| !l.is_empty() && l.len() <= MAX_LENSES)
        .ok_or_else(|| ApiError::invalid("candidate.lenses must hold 1-2 lenses"))?;
    let (mut ids, mut families) = (Vec::new(), Vec::new());
    for lens in lenses {
        let id = identity(&lens["id"], "lens.id")?;
        if ids.contains(&id) {
            return invalid("Lens ids must be unique for keyed exports");
        }
        ids.push(id);
        families.push(
            lens.get("family")
                .and_then(Value::as_str)
                .filter(|f| FAMILIES.contains(f))
                .ok_or_else(|| ApiError::invalid("Unknown lens family"))?,
        );
    }
    let of_family = |name: &str| -> Vec<&Value> {
        lenses
            .iter()
            .zip(&families)
            .filter(|(_, f)| **f == name)
            .map(|(l, _)| l)
            .collect()
    };

    let mut geometry = Table::new(&[
        "candidate_id",
        "lens_id",
        "family",
        "interaction",
        "cell",
        "x_world_m",
        "y_world_m",
        "z_world_m",
        "thickness_m",
        "phase_spec_rad",
        "mask",
        "infill_fraction",
        "epsilon_r_eff",
        "loss_tangent_eff",
        "state_index",
        "state_id",
    ])?;
    for (lens, family) in lenses.iter().zip(&families) {
        let (nx, ny, _, _) = cell_grid(lens)?;
        let grid = lens_grid(lens, 1)?;
        let eps = if *family == "dielectric_grin" {
            effective_permittivity(
                &lens["material"],
                &cell_values(lens, "infill_fraction", nx * ny)?,
            )?
        } else {
            Vec::new()
        };
        let (id, interaction) = (
            py_text(&lens["id"])?,
            py_text(required(lens, "interaction")?)?,
        );
        for (point, &cell) in grid.points.iter().zip(&grid.cells) {
            let mut extra = vec![String::new(); 6];
            match *family {
                "metal_zone_plate" => extra[0] = py_text(item(lens, "mask", cell)?)?,
                "dielectric_grin" => {
                    let e = eps[cell];
                    extra[1] = py_text(item(lens, "infill_fraction", cell)?)?;
                    extra[2] = py_repr(e.re);
                    extra[3] = py_repr(-e.im / e.re);
                }
                "transmitarray" => {
                    let state = item(lens, "state_index", cell)?;
                    extra[4] = py_text(state)?;
                    extra[5] = py_text(state_id(lens, state)?)?;
                }
                _ => {}
            }
            let mut row = vec![
                candidate_id.to_string(),
                id.clone(),
                family.to_string(),
                interaction.clone(),
                cell.to_string(),
                py_repr(point[0]),
                py_repr(point[1]),
                py_repr(point[2]),
                py_text(item(lens, "thickness_m", cell)?)?,
                py_text(item(lens, "phase_rad", cell)?)?,
            ];
            row.extend(extra);
            geometry.row(row)?;
        }
    }
    let mut weights = Table::new(&[
        "beam_id",
        "frequency_Hz",
        "aperture",
        "element",
        "x_m",
        "y_m",
        "z_m",
        "weight_real",
        "weight_imag",
        "convention",
    ])?;
    let records = result
        .get("records")
        .and_then(Value::as_array)
        .map_or(&[][..], Vec::as_slice);
    if !records.is_empty() {
        let apertures = [
            ("tx", aperture_elements(&scene["tx"])?),
            ("rx", aperture_elements(&scene["rx"])?),
        ];
        for record in records {
            let (beam, frequency) = (
                py_text(&record["beam_id"])?,
                py_text(required(record, "frequency_Hz")?)?,
            );
            for (side, points) in &apertures {
                let stored = &record["weights"][*side];
                let (Some(re), Some(im)) = (stored["real"].as_array(), stored["imag"].as_array())
                else {
                    return invalid("Stored excitation weights must hold real and imag lists");
                };
                if re.len() != points.len() || im.len() != points.len() {
                    return invalid("Stored excitation weights do not match the aperture elements");
                }
                for (i, p) in points.iter().enumerate() {
                    weights.row([
                        beam.clone(),
                        frequency.clone(),
                        side.to_string(),
                        i.to_string(),
                        py_repr(p[0]),
                        py_repr(p[1]),
                        py_repr(p[2]),
                        py_text(&re[i])?,
                        py_text(&im[i])?,
                        WEIGHT_CONVENTION.to_string(),
                    ])?;
                }
            }
        }
    }
    files.push(("geometry.csv", geometry.into_bytes()));
    files.push(("weights.csv", weights.into_bytes()));

    let physical: Vec<(usize, &Value)> = lenses
        .iter()
        .enumerate()
        .filter(|(i, _)| matches!(families[*i], "dielectric_thickness" | "dielectric_grin"))
        .collect();
    if !physical.is_empty() {
        let (mut vertices, mut faces, mut face_lenses) =
            (Vec::new(), Vec::new(), Vec::<u32>::new());
        for &(index, lens) in &physical {
            let mesh = indexed_mesh(lens, MAX_STL_FACES - faces.len())?;
            let offset = u32::try_from(vertices.len())
                .map_err(|_| ApiError::invalid("Indexed solid vertex table overflow"))?;
            faces.extend(mesh.faces.iter().map(|f| f.map(|v| v + offset)));
            face_lenses.extend(std::iter::repeat_n(index as u32, mesh.faces.len()));
            vertices.extend(mesh.vertices);
        }
        if vertices.len() * 24 + faces.len() * 12 + face_lenses.len() * 4 > MAX_GEOMETRY_BYTES {
            return invalid("Expanded indexed solid exceeds the 64 MiB geometry artifact limit");
        }
        let reflective: Vec<(usize, &Value)> = physical
            .iter()
            .copied()
            .filter(|(_, l)| l["interaction"] == "reflective")
            .collect();
        let backings = reflective
            .iter()
            .map(|(_, l)| pec_backing_record(l))
            .collect::<Result<Vec<_>>>()?;
        let mut arrays = vec![
            ("schema".to_string(), text_npy(SOLID_SCHEMA)?),
            ("run_id".to_string(), text_npy(run_id)?),
            ("candidate_id".to_string(), text_npy(candidate_id)?),
            (
                "vertices_m".to_string(),
                f64_npy(&[vertices.len(), 3], vertices.iter().flatten().copied()),
            ),
            (
                "faces".to_string(),
                u32_npy(&[faces.len(), 3], faces.iter().flatten().copied()),
            ),
            (
                "lens_index".to_string(),
                u32_npy(&[face_lenses.len()], face_lenses.iter().copied()),
            ),
            ("lens_ids".to_string(), unicode_npy(&ids, &[ids.len()])?),
            ("units".to_string(), text_npy("m")?),
            ("frame".to_string(), text_npy("world")?),
        ];
        if !backings.is_empty() {
            let mut footprints = Vec::with_capacity(backings.len() * 12);
            for record in &backings {
                for corner in record["footprint_world_m"].as_array().into_iter().flatten() {
                    for c in corner.as_array().into_iter().flatten() {
                        footprints.push(number(c, "PEC footprint")?);
                    }
                }
            }
            if footprints.len() != backings.len() * 12 {
                return invalid("PEC backing footprint must have four world corners");
            }
            arrays.push((
                "pec_backing_lens_index".to_string(),
                u32_npy(
                    &[reflective.len()],
                    reflective.iter().map(|(i, _)| *i as u32),
                ),
            ));
            arrays.push((
                "pec_backing_footprint_world_m".to_string(),
                f64_npy(&[backings.len(), 4, 3], footprints),
            ));
            arrays.push((
                "pec_backing_thickness_m".to_string(),
                f64_npy(&[backings.len()], vec![0.0; backings.len()]),
            ));
        }
        files.push(("geometry.npz", npz(&arrays)?));
        let binary = truthy(scene.get("distant_focus")) || faces.len() > 65536;
        let (stl, rounding) = if binary {
            let (bytes, error) = binary_stl(&vertices, &faces)?;
            (bytes, json!(error))
        } else {
            (ascii_stl(&vertices, &faces)?, Value::Null)
        };
        files.push(("lens.stl", stl));
        let scopes: Vec<String> = physical
            .iter()
            .map(|(_, l)| {
                let id = l["id"].as_str().unwrap_or_default();
                if l["family"] == "dielectric_grin" {
                    format!("{id}: uniform slab outer solid only; per-cell infill is in infill.csv and is not encoded by the STL")
                } else if l["interaction"] == "reflective" {
                    format!("{id}: stepped dielectric facing the source (lens local -z) on a flat PEC backing recorded in geometry_export.pec_backing")
                } else {
                    format!("{id}: exact evaluated union of stepped dielectric columns")
                }
            })
            .collect();
        out.insert("geometry_export".into(), json!({
            "artifact": "geometry.npz", "schema": SOLID_SCHEMA, "run_id": run_id, "candidate_id": candidate_id,
            "units": "m", "frame": "world", "vertex_count": vertices.len(), "triangle_count": faces.len(),
            "indexed_shared_vertices": true,
            "lens_index_semantics": "Per face; original candidate lens index into lens_ids",
            "geometry_precision": "float64", "geometry_decimated": false, "topology": mesh_topology(&faces),
            "topology_note": "Diagonal columns can touch along an edge; such exact union contacts are reported, not filled or removed.",
            "pec_backing": backings,
        }));
        out.insert("fabrication_export".into(), json!({
            "artifact": "lens.stl", "units": "mm", "frame": "world", "candidate_id": candidate_id, "run_id": run_id,
            "format": if binary { "binary" } else { "ascii" }, "triangle_count": faces.len(),
            "indexed_geometry": "geometry.npz", "maximum_stl_coordinate_rounding_m": rounding,
            "scope": format!("{}; printer/process qualification is separate.", scopes.join("; ")),
        }));
    }

    let zone = of_family("metal_zone_plate");
    if !zone.is_empty() {
        let patterns = zone
            .iter()
            .map(|l| zone_plate_pattern(l, run_id, candidate_id))
            .collect::<Result<Vec<_>>>()?;
        let document = json!({"schema": "metahz.lens-zone-plate-patterns/v1", "run_id": run_id,
            "candidate_id": candidate_id, "patterns": patterns});
        files.push(("pattern.yaml", yaml_checked(&document, MAX_PATTERN_BYTES)?));
        let mut table = Table::new(&[
            "lens_id",
            "polyline",
            "orientation",
            "vertex",
            "x_local_mm",
            "y_local_mm",
            "x_world_m",
            "y_world_m",
            "z_world_m",
        ])?;
        let mut polyline_count = 0;
        for pattern in &patterns {
            for polyline in pattern["polylines"].as_array().into_iter().flatten() {
                polyline_count += 1;
                let local = polyline["vertices_local_m"]
                    .as_array()
                    .map_or(&[][..], Vec::as_slice);
                let world = polyline["vertices_world_m"]
                    .as_array()
                    .map_or(&[][..], Vec::as_slice);
                for (index, (l, w)) in local.iter().zip(world).enumerate() {
                    table.row([
                        py_text(&pattern["lens_id"])?,
                        py_text(&polyline["id"])?,
                        py_text(&polyline["orientation"])?,
                        index.to_string(),
                        py_repr(number(&l[0], "outline x")? * 1000.0),
                        py_repr(number(&l[1], "outline y")? * 1000.0),
                        py_repr(number(&w[0], "outline world x")?),
                        py_repr(number(&w[1], "outline world y")?),
                        py_repr(number(&w[2], "outline world z")?),
                    ])?;
                }
            }
        }
        files.push(("pattern.csv", table.into_bytes()));
        out.insert("pattern_export".into(), json!({
            "artifacts": ["pattern.yaml", "pattern.csv"], "run_id": run_id, "candidate_id": candidate_id,
            "lens_ids": ids_of(&zone), "polyline_count": polyline_count,
            "scope": "binary opaque-pixel outlines in lens-local mm and world m; no solid/STL for a zero-thickness screen",
        }));
    }

    let grin = of_family("dielectric_grin");
    if !grin.is_empty() {
        let mut table = Table::new(&[
            "lens_id",
            "cell",
            "ix",
            "iy",
            "x_local_m",
            "y_local_m",
            "infill_fraction",
            "epsilon_r_eff",
            "loss_tangent_eff",
            "slab_thickness_m",
            "mixing_model",
            "mixing_model_status",
        ])?;
        let mut models = Map::new();
        for lens in &grin {
            let (nx, ny, _, _) = cell_grid(lens)?;
            let eps = effective_permittivity(
                &lens["material"],
                &cell_values(lens, "infill_fraction", nx * ny)?,
            )?;
            let model = required(required(lens, "material")?, "effective_permittivity")?;
            let (name, status) = (required(model, "model")?, required(model, "status")?);
            let (id, slab) = (
                py_text(&lens["id"])?,
                py_text(required(lens, "slab_thickness_m")?)?,
            );
            for (cell, ix, iy, x, y) in cell_rows(lens)? {
                let e = eps[cell];
                table.row([
                    id.clone(),
                    cell.to_string(),
                    ix.to_string(),
                    iy.to_string(),
                    py_repr(x),
                    py_repr(y),
                    py_text(item(lens, "infill_fraction", cell)?)?,
                    py_repr(e.re),
                    py_repr(-e.im / e.re),
                    slab.clone(),
                    py_text(name)?,
                    py_text(status)?,
                ])?;
            }
            models.insert(id, json!({"mixing_model": name, "status": status}));
        }
        files.push(("infill.csv", table.into_bytes()));
        out.insert("infill_export".into(), json!({
            "artifact": "infill.csv", "run_id": run_id, "candidate_id": candidate_id,
            "lens_ids": ids_of(&grin), "model": models,
            "scope": "per-cell infill fraction and user-declared effective permittivity; not a measured infill characterization",
        }));
    }

    let arrays = of_family("transmitarray");
    if !arrays.is_empty() {
        let reference = number(
            required(scene, "reference_frequency_Hz")?,
            "reference_frequency_Hz",
        )?;
        let mut table = Table::new(&[
            "lens_id",
            "cell",
            "ix",
            "iy",
            "x_local_m",
            "y_local_m",
            "state_index",
            "state_id",
            "required_phase_rad",
            "realized_phase_rad_at_reference",
            "realized_amplitude_at_reference",
            "phase_error_rad_after_piston",
            "table_id",
            "table_status",
        ])?;
        let (mut tables, mut qualification) = (Map::new(), Map::new());
        for lens in &arrays {
            let (nx, ny, _, _) = cell_grid(lens)?;
            let cell_table = required(lens, "cell_table")?;
            let states = lens["state_index"]
                .as_array()
                .filter(|s| s.len() == nx * ny)
                .ok_or_else(|| ApiError::invalid("lens.state_index must hold one state per cell"))?
                .iter()
                .map(|v| {
                    v.as_u64()
                        .and_then(|s| usize::try_from(s).ok())
                        .ok_or_else(|| {
                            ApiError::invalid("Nonnegative integer state index required")
                        })
                })
                .collect::<Result<Vec<_>>>()?;
            let response = unit_cell_transmission(cell_table, &states, reference)?;
            let desired = cell_values(lens, "phase_rad", nx * ny)?;
            let errors: Vec<f64> = response
                .iter()
                .zip(&desired)
                .map(|(r, d)| (*r * cexp_imag(-0.0 + (-1.0 * d))).arg())
                .collect();
            let rows = cell_rows(lens)?;
            let phasors: Vec<C> = rows
                .iter()
                .map(|row| cexp_imag(0.0 + errors[row.0]))
                .collect();
            let total = pairwise_complex(&phasors);
            // np.mean: complex128 / count by NumPy's scaled complex division.
            let scale = 1.0 / (phasors.len() as f64 + 0.0 * 0.0);
            let piston = C::new(
                (total.re + total.im * 0.0) * scale,
                (total.im - total.re * 0.0) * scale,
            )
            .arg();
            let errors: Vec<f64> = errors
                .iter()
                .map(|e| cexp_imag(0.0 + (e - piston)).arg())
                .collect();
            let (table_id, status) = (required(cell_table, "id")?, required(cell_table, "status")?);
            let id = py_text(&lens["id"])?;
            for (cell, ix, iy, x, y) in rows {
                let state = item(lens, "state_index", cell)?;
                table.row([
                    id.clone(),
                    cell.to_string(),
                    ix.to_string(),
                    iy.to_string(),
                    py_repr(x),
                    py_repr(y),
                    py_text(state)?,
                    py_text(state_id(lens, state)?)?,
                    py_repr(desired[cell]),
                    py_repr(response[cell].arg()),
                    py_repr(response[cell].norm()),
                    py_repr(errors[cell]),
                    py_text(table_id)?,
                    py_text(status)?,
                ])?;
            }
            tables.insert(id.clone(), cell_table.clone());
            qualification.insert(id, status.clone());
        }
        files.push(("cell-states.csv", table.into_bytes()));
        let document = json!({"schema": "metahz.lens-unit-cell-tables/v1", "run_id": run_id,
            "candidate_id": candidate_id, "tables": tables});
        files.push((
            "unit-cell-table.yaml",
            yaml_checked(&document, MAX_UNIT_CELL_TABLE_BYTES)?,
        ));
        out.insert("state_map_export".into(), json!({
            "artifacts": ["cell-states.csv", "unit-cell-table.yaml"], "run_id": run_id, "candidate_id": candidate_id,
            "lens_ids": ids_of(&arrays), "qualification": qualification,
            "scope": "per-cell characterized state selection; the qualification label is the table's declared status and is not verified by this evaluator",
        }));
    }
    Ok(())
}

/// Encodes every original artifact of a complete planar result in memory,
/// without touching the disk. Unsupported routes and malformed stored arrays
/// fail here, before any file exists.
pub fn build(result: &Value) -> Result<Bundle> {
    let source = result
        .as_object()
        .ok_or_else(|| ApiError::invalid("Planar lens result must be an object"))?;
    if source.get("schema").and_then(Value::as_str) != Some(RESULT_SCHEMA) {
        return invalid("Only complete metahz.lens-result/v1 planar results are exported here");
    }
    if source.contains_key("_distant_focus_arrays") {
        return invalid(
            "Detailed distant-focus arrays (distant-focus.npz) are a separate migration route and are not exported here; nothing was written",
        );
    }
    if truthy(source.get("search")) {
        crate::planar_search::validate_result(result, None)?;
    }
    if let Some(key) = EXPORT_KEYS.iter().find(|k| source.contains_key(**k)) {
        return invalid(format!(
            "Result already carries export record '{key}'; it is not exported again"
        ));
    }
    let run_id = identity(&result["run_id"], "run_id")?;
    let candidate = result
        .get("candidate")
        .filter(|c| c.is_object())
        .ok_or_else(|| ApiError::invalid("Result candidate must be an object"))?;
    let candidate_id = identity(&candidate["id"], "candidate.id")?;
    let scene = result
        .get("scene")
        .filter(|s| s.is_object())
        .ok_or_else(|| ApiError::invalid("Result scene must be an object"))?;
    let empty = json!({});
    let mut files: Vec<(&'static str, Vec<u8>)> = vec![
        ("scene.yaml", yaml_checked(scene, MAX_SCENE_BYTES)?),
        (
            "candidate.yaml",
            yaml_checked(candidate, MAX_CANDIDATE_BYTES)?,
        ),
        (
            "metrics.yaml",
            yaml_checked(result.get("metrics").unwrap_or(&empty), MAX_METRICS_BYTES)?,
        ),
    ];
    let (fields_npz, fields_csv) = field_exports(result, run_id, candidate_id)?;
    files.push(("fields.csv", fields_csv));
    files.push(("fields.npz", fields_npz));
    let mut out = source.clone();
    geometry_exports(result, &mut out, &mut files, run_id, candidate_id)?;
    let mut artifacts: Vec<&str> = BASE_ARTIFACTS.to_vec();
    artifacts.extend(
        OPTIONAL_ARTIFACTS
            .iter()
            .filter(|name| files.iter().any(|(n, _)| n == *name)),
    );
    if truthy(source.get("search")) {
        files.push(("trace.yaml",yaml_checked(&result["search"],8<<20)?));
        artifacts.push("trace.yaml");
    }
    out.insert("artifacts".into(), json!(artifacts));
    let out = Value::Object(out);
    files.push(("result.yaml", yaml_checked(&out, MAX_RESULT_BYTES)?));
    Ok(Bundle { result: out, files })
}

pub(crate) fn real_directory(directory: &Path) -> Result<()> {
    no_links(directory)?;
    let meta = fs::symlink_metadata(directory)?;
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return Err(io_error(
            "Export directory must be a real directory, not a link or file",
        ));
    }
    Ok(())
}

fn no_links(path: &Path) -> Result<()> {
    for ancestor in path.ancestors().filter(|p| !p.as_os_str().is_empty()) {
        let metadata = fs::symlink_metadata(ancestor)?;
        #[cfg(windows)]
        let linked = {
            use std::os::windows::fs::MetadataExt;
            metadata.file_attributes() & 0x400 != 0
        };
        #[cfg(not(windows))]
        let linked = metadata.file_type().is_symlink();
        if linked {
            return invalid("Export path contains a link or reparse point");
        }
    }
    Ok(())
}

pub(crate) fn read_bounded(path: &Path, limit: usize) -> Result<Vec<u8>> {
    no_links(path)?;
    let meta = fs::symlink_metadata(path)?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return Err(io_error("Export artifacts must be regular files"));
    }
    if meta.len() > limit as u64 {
        return Err(io_error("Export artifact exceeds its expected size"));
    }
    let mut data = Vec::with_capacity(meta.len() as usize);
    fs::File::open(path)?
        .take(limit as u64 + 1)
        .read_to_end(&mut data)?;
    if data.len() > limit {
        return Err(io_error("Export artifact exceeds its expected size"));
    }
    Ok(data)
}

fn write_new(path: &Path, bytes: &[u8]) -> Result<()> {
    {
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)?;
        file.write_all(bytes)?;
        file.sync_all()?;
    }
    if read_bounded(path, bytes.len())? != bytes {
        return Err(io_error("Artifact readback differs"));
    }
    Ok(())
}

pub(crate) fn publish(directory: &Path, bundle: &Bundle) -> Result<()> {
    if let Some(parent) = directory.parent().filter(|p| !p.as_os_str().is_empty()) {
        no_links(parent)?;
    }
    match fs::symlink_metadata(directory) {
        Ok(_) => real_directory(directory)?,
        Err(e) if e.kind() == ErrorKind::NotFound => {
            fs::create_dir(directory)?;
            real_directory(directory)?;
        }
        Err(e) => return Err(e.into()),
    }
    for name in ARTIFACT_WHITELIST.iter().chain(&RESERVED) {
        match fs::symlink_metadata(directory.join(name)) {
            Err(e) if e.kind() == ErrorKind::NotFound => {}
            Ok(_) => {
                return Err(io_error(format!(
                    "{name} already exists; existing exports are never overwritten"
                )));
            }
            Err(e) => return Err(e.into()),
        }
    }
    let mut marker = None;
    for (name, bytes) in &bundle.files {
        if *name == "result.yaml" {
            marker = Some(bytes);
        } else {
            write_new(&directory.join(name), bytes)?;
        }
    }
    let marker = marker.ok_or_else(|| io_error("Result marker is missing"))?;
    let staging = directory.join(STAGING);
    write_new(&staging, marker)?;
    // A hard link publishes atomically and never replaces a concurrent marker.
    let target = directory.join("result.yaml");
    fs::hard_link(&staging, &target)?;
    let published = read_bounded(&target, marker.len());
    fs::remove_file(&staging)?;
    if published? != *marker {
        return Err(io_error("Published result marker differs"));
    }
    Ok(())
}

/// Port of the planar branch of `export_result`: writes the original artifact
/// set into `directory` (an existing real directory or a new one whose parent
/// exists) and records the export metadata and artifact roster in `result`.
/// Nothing is written unless every artifact encodes within its bounds; no
/// existing artifact is overwritten; `result.yaml` is published last.
pub fn save(directory: &Path, result: &mut Value) -> Result<()> {
    let bundle = build(result)?;
    publish(directory, &bundle)?;
    *result = bundle.result;
    Ok(())
}

/// Verifies an exported bundle from its immutable content: `result.yaml` is
/// parsed, its export records are removed, the original artifacts are
/// re-encoded from the stored scene, candidate, metrics and records (fields
/// are never recalculated) and every listed artifact must match byte for byte.
/// Returns the stored result.
pub fn verify(directory: &Path) -> Result<Value> {
    verified_bundle(directory).map(|bundle| bundle.result)
}

/// Return the exact verified buffers. Serving them needs no second filesystem
/// read, so a later path replacement cannot alter an already verified download.
pub fn verified_bundle(directory: &Path) -> Result<Bundle> {
    real_directory(directory)?;
    let text = read_bounded(&directory.join("result.yaml"), MAX_RESULT_BYTES)?;
    let parsed: Value = serde_yaml_ng::from_slice(&text)
        .map_err(|e| ApiError::invalid(format!("result.yaml does not parse: {e}")))?;
    if parsed["distant_focus"].get("field_artifact").is_some() {
        return crate::distant_outputs::verified_bundle(directory,parsed);
    }
    let mut source = parsed
        .as_object()
        .cloned()
        .ok_or_else(|| ApiError::invalid("result.yaml must hold an object"))?;
    for key in EXPORT_KEYS {
        source.remove(key);
    }
    let bundle = build(&Value::Object(source))?;
    if bundle.result != parsed {
        return invalid("result.yaml export records disagree with the stored evidence");
    }
    if fs::symlink_metadata(directory.join(STAGING)).is_ok() {
        return invalid("An unpublished result staging file is present");
    }
    for (name, bytes) in &bundle.files {
        if read_bounded(&directory.join(name), bytes.len())? != *bytes {
            return invalid(format!("{name} disagrees with the stored result"));
        }
    }
    Ok(bundle)
}
