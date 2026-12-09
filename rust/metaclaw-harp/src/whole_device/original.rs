//! Bounded reader for the original NumPy reduced-family artifact.
//!
//! This preserves its intrinsic content-integrity admission. It is not an
//! additional campaign audit. Only the retained C-order, little-endian six-array
//! format is admitted here; residual certificates need their own later reader.
use super::preparation::{AffineCoefficients, CoefficientsInput, Limits as ModelLimits};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fs::File, io::Read, path::Path};

type Result<T> = core::result::Result<T, String>;
const NAMES: [&str; 6] = [
    "J.npy",
    "b.npy",
    "knots.npy",
    "losses.npy",
    "manifest.npy",
    "masses.npy",
];
const MAX_ARRAYS: usize = 512 * 1024 * 1024;
const MAX_MANIFEST: usize = 4 * 1024 * 1024;

#[derive(Clone, Copy)]
pub struct Limits {
    pub maximum_file_bytes: usize,
    pub maximum_array_bytes: usize,
    pub model: ModelLimits,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            maximum_file_bytes: MAX_ARRAYS + MAX_MANIFEST,
            maximum_array_bytes: MAX_ARRAYS,
            model: ModelLimits::default(),
        }
    }
}
pub struct OriginalFamily {
    coefficients: AffineCoefficients,
    metadata: Value,
    model_id: String,
    parameter_name: String,
    archive_bytes: u64,
}
struct Header {
    dtype: String,
    shape: Vec<usize>,
    bytes: usize,
}
fn io<T>(r: std::io::Result<T>) -> Result<T> {
    r.map_err(|e| e.to_string())
}

fn header(reader: &mut impl Read, size: u64) -> Result<Header> {
    let mut magic = [0; 8];
    io(reader.read_exact(&mut magic))?;
    if &magic[..6] != b"\x93NUMPY" {
        return Err("NPY magic".into());
    }
    let (length, prefix) = match &magic[6..] {
        [1, 0] => {
            let mut b = [0; 2];
            io(reader.read_exact(&mut b))?;
            (u16::from_le_bytes(b) as usize, 10)
        }
        [2, 0] => {
            let mut b = [0; 4];
            io(reader.read_exact(&mut b))?;
            (u32::from_le_bytes(b) as usize, 12)
        }
        _ => return Err("unsupported NPY version".into()),
    };
    if length == 0 || length > 16384 {
        return Err("NPY header budget".into());
    }
    let mut raw = vec![0; length];
    io(reader.read_exact(&mut raw))?;
    let text = std::str::from_utf8(&raw)
        .map_err(|_| "NPY header encoding")?
        .trim();
    for key in ["descr", "fortran_order", "shape"] {
        if text.matches(&format!("'{key}'")).count() != 1 {
            return Err("NPY header keys".into());
        }
    }
    // Restricted NumPy scalar/tuple literal; never execute Python or pickle.
    let json = text
        .replace('\'', "\"")
        .replace("False", "false")
        .replace("True", "true")
        .replace('(', "[")
        .replace(')', "]")
        .replace(",]", "]")
        .replace(", }", "}");
    let v: Value = serde_json::from_str(&json).map_err(|_| "NPY literal")?;
    if v.as_object().is_none_or(|m| m.len() != 3) || v["fortran_order"] != false {
        return Err("only original C-order arrays admitted".into());
    }
    let dtype = v["descr"].as_str().ok_or("NPY dtype")?.to_owned();
    let shape = v["shape"]
        .as_array()
        .ok_or("NPY shape")?
        .iter()
        .map(|v| {
            v.as_u64()
                .and_then(|x| usize::try_from(x).ok())
                .ok_or("NPY dimension".to_owned())
        })
        .collect::<Result<Vec<_>>>()?;
    if shape.len() > 3 {
        return Err("NPY rank".into());
    }
    let item = if dtype == "<f8" {
        8
    } else if let Some(s) = dtype.strip_prefix("<U") {
        s.parse::<usize>()
            .ok()
            .and_then(|n| n.checked_mul(4))
            .ok_or("NPY Unicode size")?
    } else {
        return Err("unsupported original dtype".into());
    };
    let bytes = shape
        .iter()
        .try_fold(item, |a, b| a.checked_mul(*b))
        .ok_or("NPY size overflow")?;
    if (prefix + length) as u64 + bytes as u64 != size {
        return Err("NPY shape/payload mismatch".into());
    }
    Ok(Header {
        dtype,
        shape,
        bytes,
    })
}

// Keep the original Python JSON number lexemes when removing its intrinsic
// identity field. Re-serializing with another language changes e.g. exponent
// spelling and would invalidate an otherwise unchanged producer artifact.
fn identity_input(raw: &str) -> Result<(String, String)> {
    if !raw.starts_with('{') || !raw.ends_with('}') {
        return Err("manifest object".into());
    }
    let mut depth = 0usize;
    let mut quoted = false;
    let mut escaped = false;
    let mut start = 1;
    let mut fields = Vec::new();
    for (i, c) in raw
        .char_indices()
        .skip(1)
        .take_while(|(i, _)| *i < raw.len() - 1)
    {
        if quoted {
            if escaped {
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == '"' {
                quoted = false;
            }
            continue;
        }
        match c {
            '"' => quoted = true,
            '{' | '[' => depth += 1,
            '}' | ']' => depth = depth.checked_sub(1).ok_or("manifest nesting")?,
            ',' if depth == 0 => {
                fields.push(&raw[start..i]);
                start = i + 1;
            }
            _ => {}
        }
    }
    fields.push(&raw[start..raw.len() - 1]);
    let mut kept = Vec::new();
    let mut id = None;
    let mut prior = None;
    for field in fields {
        let field = field.trim();
        let (key, value) = field
            .split_once(": ")
            .ok_or("original manifest separator")?;
        let key: String = serde_json::from_str(key).map_err(|_| "manifest key")?;
        if prior.as_ref().is_some_and(|p: &String| p >= &key) {
            return Err("manifest keys must be uniquely sorted".into());
        }
        prior = Some(key.clone());
        if key == "content_sha256" {
            let value: String = serde_json::from_str(value).map_err(|_| "manifest identity")?;
            if value.len() != 64
                || !value
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
            {
                return Err("manifest identity format".into());
            }
            id = Some(value);
        } else {
            kept.push(field);
        }
    }
    Ok((
        format!("{{{}}}", kept.join(", ")),
        id.ok_or("missing intrinsic artifact identity")?,
    ))
}
fn tuple(shape: &[usize]) -> String {
    let mut s = shape
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    if shape.len() == 1 {
        s.push(',');
    }
    format!("({s})")
}
impl OriginalFamily {
    pub fn coefficients(&self) -> &AffineCoefficients {
        &self.coefficients
    }
    pub fn metadata(&self) -> &Value {
        &self.metadata
    }
    pub fn model_id(&self) -> &str {
        &self.model_id
    }
    pub fn parameter_name(&self) -> &str {
        &self.parameter_name
    }
    pub fn archive_bytes(&self) -> u64 {
        self.archive_bytes
    }
    pub fn load(path: &Path, expected_family: &str, limits: Limits) -> Result<Self> {
        if limits.maximum_array_bytes == 0
            || limits.maximum_array_bytes > MAX_ARRAYS
            || limits.maximum_file_bytes == 0
            || limits.maximum_file_bytes > MAX_ARRAYS + MAX_MANIFEST
        {
            return Err("archive limits".into());
        }
        let meta = io(std::fs::symlink_metadata(path))?;
        if !meta.is_file()
            || meta.file_type().is_symlink()
            || meta.len() > limits.maximum_file_bytes as u64
        {
            return Err("original artifact path/size".into());
        }
        let file = io(File::open(path))?;
        let mut zip = zip::ZipArchive::new(file).map_err(|e| e.to_string())?;
        if zip.len() != NAMES.len() {
            return Err(
                "only retained six-array family supported; no basis or residual payload".into(),
            );
        }
        let mut headers = BTreeMap::new();
        let mut total = 0usize;
        for i in 0..zip.len() {
            let mut member = zip.by_index(i).map_err(|e| e.to_string())?;
            let name = member.name().map_err(|e| e.to_string())?.into_owned();
            if !NAMES.contains(&name.as_str())
                || headers.contains_key(&name)
                || member.size() > (MAX_ARRAYS + 16384) as u64
            {
                return Err("archive roster/size".into());
            }
            let size = member.size();
            let h = header(&mut member, size)?;
            if name == "manifest.npy" {
                if !h.shape.is_empty() || !h.dtype.starts_with("<U") || h.bytes > MAX_MANIFEST {
                    return Err("manifest scalar budget".into());
                }
            } else {
                if h.dtype != "<f8" {
                    return Err("coefficients must be FP64".into());
                }
                total = total.checked_add(h.bytes).ok_or("array sum overflow")?;
            }
            headers.insert(name, h);
        }
        if total > limits.maximum_array_bytes {
            return Err("array payload budget".into());
        }
        let rank = &headers["b.npy"].shape;
        let knots = &headers["knots.npy"].shape;
        if rank.len() != 1
            || rank[0] == 0
            || rank[0] > 4096
            || knots.len() != 1
            || knots[0] < 2
            || headers["J.npy"].shape != [rank[0], rank[0]]
            || ["masses.npy", "losses.npy"]
                .iter()
                .any(|n| headers[*n].shape != [knots[0], rank[0], rank[0]])
        {
            return Err("coefficient shapes".into());
        }
        let mut read = |name: &str| -> Result<Vec<u8>> {
            let mut m = zip.by_name(name).map_err(|e| e.to_string())?;
            let size = m.size();
            let h = header(&mut m, size)?;
            let mut bytes = vec![0; h.bytes];
            io(m.read_exact(&mut bytes))?;
            let mut extra = [0];
            if io(m.read(&mut extra))? != 0 {
                return Err("trailing array payload".into());
            }
            Ok(bytes)
        };
        let bytes = read("manifest.npy")?;
        let mut raw = String::new();
        for b in bytes.as_chunks::<4>().0 {
            raw.push(char::from_u32(u32::from_le_bytes(*b)).ok_or("manifest Unicode codepoint")?);
        }
        let metadata: Value = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
        let keys = [
            "schema",
            "z0",
            "family_id",
            "frequency_band_hz",
            "full_dimension",
            "accuracy_scope",
            "parameter_name",
            "metadata",
            "residual_intervals",
            "content_sha256",
        ];
        if metadata
            .as_object()
            .is_none_or(|m| m.len() != keys.len() || m.keys().any(|k| !keys.contains(&k.as_str())))
        {
            return Err("unsupported original manifest fields".into());
        }
        if metadata["schema"] != "metaclaw.harp-whole-device-response/1"
            || metadata["family_id"] != expected_family
            || metadata["residual_intervals"] != serde_json::json!([])
        {
            return Err("original family/schema/residual binding".into());
        }
        let (manifest_input, model_id) = identity_input(&raw)?;
        let mut integrity = Sha256::new();
        integrity.update(manifest_input.as_bytes());
        let mut arrays = BTreeMap::new();
        for name in ["knots", "masses", "losses", "J", "b"] {
            let key = format!("{name}.npy");
            let bytes = read(&key)?;
            integrity.update(name.as_bytes());
            integrity.update(tuple(&headers[&key].shape).as_bytes());
            integrity.update(&bytes);
            let values = bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|b| f64::from_le_bytes(*b))
                .collect::<Vec<_>>();
            arrays.insert(name, values);
        }
        // This is the unchanged intrinsic artifact-load rule, not a public
        // identity report. Never admit a modified coefficient under an old ID.
        if format!("{:x}", integrity.finalize()) != model_id {
            return Err("original artifact integrity admission failed".into());
        }
        let band = metadata["frequency_band_hz"]
            .as_array()
            .filter(|a| a.len() == 2)
            .ok_or("frequency band")?;
        let coefficients = AffineCoefficients::prepare_exact_piecewise_affine(
            CoefficientsInput {
                knots: &arrays["knots"],
                masses: &arrays["masses"],
                intrinsic_losses: &arrays["losses"],
                skew: &arrays["J"],
                terminal: &arrays["b"],
                z0: metadata["z0"].as_f64().ok_or("z0")?,
                family_id: expected_family,
                frequency_band_hz: [
                    band[0].as_f64().ok_or("band")?,
                    band[1].as_f64().ok_or("band")?,
                ],
                full_dimension: metadata["full_dimension"]
                    .as_u64()
                    .and_then(|x| usize::try_from(x).ok())
                    .ok_or("full dimension")?,
                accuracy_scope: metadata["accuracy_scope"]
                    .as_str()
                    .ok_or("accuracy scope")?,
            },
            limits.model,
        )
        .map_err(|e| format!("original coefficient structure: {e:?}"))?;
        let parameter_name = metadata["parameter_name"]
            .as_str()
            .ok_or("parameter")?
            .to_owned();
        if metadata["metadata"].as_object().is_none()
            || metadata["metadata"].to_string().len() > 1024 * 1024
        {
            return Err("original metadata budget".into());
        }
        Ok(Self {
            coefficients,
            metadata,
            model_id,
            parameter_name,
            archive_bytes: meta.len(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn original_number_lexemes_are_not_reserialized() {
        let identity = "0".repeat(64);
        let raw = format!(
            "{{\"a\": 1e-07, \"content_sha256\": \"{identity}\", \"z\": [1.0, {{\"q\": \"a, b\"}}]}}"
        );
        let (canonical, id) = identity_input(&raw).unwrap();
        assert_eq!(id, identity);
        assert_eq!(canonical, "{\"a\": 1e-07, \"z\": [1.0, {\"q\": \"a, b\"}]}");
        assert!(identity_input(&raw.replace("\"z\"", "\"a\"")).is_err());
    }
    #[test]
    fn huge_shape_refuses_before_payload_allocation() {
        let text =
            "{'descr': '<f8', 'fortran_order': False, 'shape': (18446744073709551615, 2), }\n";
        let mut data = b"\x93NUMPY\x01\x00".to_vec();
        data.extend((text.len() as u16).to_le_bytes());
        data.extend(text.as_bytes());
        assert!(header(&mut data.as_slice(), data.len() as u64).is_err());
    }
}
