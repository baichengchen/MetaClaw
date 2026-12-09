//! Writer for the original `whole_device_core.ReducedFamily.save` archive, so
//! families projected in Rust (for example curl-complete models) can be
//! published to the routes that load the original six-array format through
//! `original::OriginalFamily::load`. The manifest is serialized exactly as
//! Python `json.dumps(manifest, sort_keys=True)` (ensure_ascii, float repr),
//! because the archive's intrinsic content identity covers that text. No basis,
//! residual factor or full-grid payload is written; nothing is qualified.
use super::preparation::AffineCoefficients;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    fs::{File, OpenOptions},
    io::Write,
    path::Path,
};
use zip::{CompressionMethod, ZipWriter, write::SimpleFileOptions};

pub const SCHEMA: &str = "metaclaw.harp-whole-device-response/1";
const MAX_METADATA_BYTES: usize = 1024 * 1024;

/// Python `repr(float)`: shortest round-trip digits, fixed notation for
/// decimal exponents in [-4, 16), otherwise `d.ddde+XX`.
pub fn python_float_repr(x: f64) -> Result<String, String> {
    if !x.is_finite() {
        return Err("Nonfinite manifest number".into());
    }
    if x == 0. {
        return Ok(if x.is_sign_negative() { "-0.0" } else { "0.0" }.into());
    }
    let scientific = format!("{:e}", x.abs());
    let (mantissa, exponent) = scientific.split_once('e').unwrap();
    let exponent: i32 = exponent.parse().unwrap();
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    let sign = if x < 0. { "-" } else { "" };
    if (-4..16).contains(&exponent) {
        let point = exponent + 1;
        let body = if point <= 0 {
            format!("0.{}{digits}", "0".repeat((-point) as usize))
        } else if point as usize >= digits.len() {
            format!("{digits}{}.0", "0".repeat(point as usize - digits.len()))
        } else {
            format!(
                "{}.{}",
                &digits[..point as usize],
                &digits[point as usize..]
            )
        };
        Ok(format!("{sign}{body}"))
    } else {
        let m = if digits.len() == 1 {
            digits
        } else {
            format!("{}.{}", &digits[..1], &digits[1..])
        };
        let s = if exponent < 0 { '-' } else { '+' };
        Ok(format!("{sign}{m}e{s}{:02}", exponent.abs()))
    }
}

fn python_string(s: &str, out: &mut String) {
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

/// Python `json.dumps(value, sort_keys=True)` with default separators.
pub fn python_json(value: &Value, out: &mut String) -> Result<(), String> {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                out.push_str(&i.to_string());
            } else if let Some(u) = n.as_u64() {
                out.push_str(&u.to_string());
            } else {
                out.push_str(&python_float_repr(n.as_f64().ok_or("manifest number")?)?);
            }
        }
        Value::String(s) => python_string(s, out),
        Value::Array(a) => {
            out.push('[');
            for (i, v) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                python_json(v, out)?;
            }
            out.push(']');
        }
        Value::Object(m) => {
            let mut keys: Vec<&String> = m.keys().collect();
            // Python sorts str keys by code point, which is UTF-8 byte order.
            keys.sort();
            out.push('{');
            for (i, k) in keys.into_iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                python_string(k, out);
                out.push_str(": ");
                python_json(&m[k], out)?;
            }
            out.push('}');
        }
    }
    Ok(())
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

/// NumPy format 1.0 member with the 64-byte aligned header of `np.save`.
fn npy(descr: &str, shape: &[usize], payload: &[u8]) -> Vec<u8> {
    let mut header = format!(
        "{{'descr': '{descr}', 'fortran_order': False, 'shape': {}, }}",
        tuple(shape)
    );
    let pad = (64 - (10 + header.len() + 1) % 64) % 64;
    header.extend(std::iter::repeat_n(' ', pad));
    header.push('\n');
    let mut raw = b"\x93NUMPY\x01\x00".to_vec();
    raw.extend((header.len() as u16).to_le_bytes());
    raw.extend(header.as_bytes());
    raw.extend(payload);
    raw
}

/// The saved manifest text and arrays of one family, without writing.
pub struct Archive {
    /// Exactly `json.dumps(manifest_with_identity, sort_keys=True)`.
    pub manifest: String,
    members: Vec<(&'static str, Vec<u8>)>,
}

/// Original manifest and C-order arrays. `metadata` must be the projected
/// family metadata object (original JSON-normalized dictionary).
pub fn archive(
    model: &AffineCoefficients,
    parameter_name: &str,
    metadata: &Value,
) -> Result<Archive, String> {
    let object = metadata
        .as_object()
        .ok_or("Metadata and accuracy scope must be explicit")?;
    let mut text = String::new();
    python_json(metadata, &mut text)?;
    if text.len() > MAX_METADATA_BYTES {
        return Err(
            "Reduced metadata exceeds the one MiB budget; full arrays belong offline".into(),
        );
    }
    if object
        .get("coefficient_law")
        .is_some_and(|law| law != "exact_piecewise_affine")
    {
        return Err(
            "This core admits only the proven exact piecewise-affine coefficient law".into(),
        );
    }
    let mut manifest = serde_json::json!({"schema":SCHEMA,"z0":model.z0(),"family_id":model.family_id(),
        "frequency_band_hz":model.frequency_band_hz(),"full_dimension":model.full_dimension(),
        "accuracy_scope":model.accuracy_scope(),"parameter_name":parameter_name,
        "metadata":metadata,"residual_intervals":[]});
    let mut body = String::new();
    python_json(&manifest, &mut body)?;
    let r = model.rank();
    let k = model.knots().len();
    let masses: Vec<f64> = (0..k)
        .flat_map(|i| model.endpoint_mass(i).unwrap().iter().copied())
        .collect();
    let losses: Vec<f64> = (0..k)
        .flat_map(|i| model.endpoint_intrinsic_loss(i).unwrap().iter().copied())
        .collect();
    let arrays: [(&'static str, Vec<usize>, Vec<f64>); 5] = [
        ("knots", vec![k], model.knots().to_vec()),
        ("masses", vec![k, r, r], masses),
        ("losses", vec![k, r, r], losses),
        ("J", vec![r, r], model.skew().to_vec()),
        ("b", vec![r], model.terminal().to_vec()),
    ];
    let mut identity = Sha256::new();
    identity.update(body.as_bytes());
    let mut members = Vec::with_capacity(6);
    for (name, shape, values) in arrays {
        let bytes: Vec<u8> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
        identity.update(name.as_bytes());
        identity.update(tuple(&shape).as_bytes());
        identity.update(&bytes);
        members.push((name, npy("<f8", &shape, &bytes)));
    }
    manifest["content_sha256"] = Value::String(format!("{:x}", identity.finalize()));
    let mut saved = String::new();
    python_json(&manifest, &mut saved)?;
    let utf32: Vec<u8> = saved
        .chars()
        .flat_map(|c| (c as u32).to_le_bytes())
        .collect();
    members.push((
        "manifest",
        npy(&format!("<U{}", saved.chars().count()), &[], &utf32),
    ));
    Ok(Archive {
        manifest: saved,
        members,
    })
}

/// Original `ReducedFamily.save`: `.npz` suffix, parent creation, a flushed
/// `.partial` file atomically replacing the target. Members are stored
/// uncompressed. Returns the saved manifest text.
pub fn save(
    path: &Path,
    model: &AffineCoefficients,
    parameter_name: &str,
    metadata: &Value,
) -> Result<String, String> {
    if path.extension().and_then(|e| e.to_str()) != Some("npz") {
        return Err("Artifact must have .npz suffix".into());
    }
    let archive = archive(model, parameter_name, metadata)?;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or("Artifact file name required")?;
    let temporary = path.with_file_name(format!("{name}.partial"));
    let result = (|| -> Result<(), String> {
        let file: File = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&temporary)
            .map_err(|e| e.to_string())?;
        let mut writer = ZipWriter::new(file);
        for (member, bytes) in &archive.members {
            writer
                .start_file(
                    format!("{member}.npy"),
                    SimpleFileOptions::default().compression_method(CompressionMethod::Stored),
                )
                .map_err(|e| e.to_string())?;
            writer.write_all(bytes).map_err(|e| e.to_string())?;
        }
        let file = writer.finish().map_err(|e| e.to_string())?;
        file.sync_all().map_err(|e| e.to_string())?;
        drop(file);
        std::fs::rename(&temporary, path).map_err(|e| e.to_string())
    })();
    let _ = std::fs::remove_file(&temporary);
    result.map(|()| archive.manifest)
}
