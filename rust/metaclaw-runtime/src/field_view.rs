//! Read-only display of owned, completed NumPy output. Never starts a solve.
use serde_json::{Value, json};
use std::{
    collections::BTreeSet,
    fs::{self, File},
    io::Read,
    path::Path,
};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
const CASE_LIMIT: u64 = 4 * 1024 * 1024;
const PAYLOAD_LIMIT: u64 = 16 * 1024 * 1024;
const IDENTITIES: [&str; 8] = [
    "physics_id",
    "design_id",
    "source_id",
    "output_contract_id",
    "normalization_id",
    "phasor",
    "field_amplitude",
    "component_order",
];

pub(crate) fn no_links(path: &Path) -> Result<()> {
    for ancestor in path.ancestors() {
        let metadata = fs::symlink_metadata(ancestor)?;
        #[cfg(windows)]
        let linked = {
            use std::os::windows::fs::MetadataExt;
            metadata.file_attributes() & 0x400 != 0
        };
        #[cfg(not(windows))]
        let linked = metadata.file_type().is_symlink();
        if linked {
            return Err("display path contains a link or reparse point".into());
        }
    }
    Ok(())
}

// The installed session owner must prevent concurrent path replacement. These
// checks reject saved links and escapes; they are not a race-proof sandbox.
pub(crate) fn owned_file(root: &Path, name: &str, limit: u64) -> Result<File> {
    let path = root.join(name);
    no_links(&path)?;
    let canonical = fs::canonicalize(&path)?;
    if canonical.parent() != Some(root) {
        return Err("display artifact escaped owned output".into());
    }
    let file = File::open(canonical)?;
    let metadata = file.metadata()?;
    if !metadata.is_file() || metadata.len() == 0 || metadata.len() > limit {
        return Err("display artifact type or size refused".into());
    }
    Ok(file)
}

pub(crate) fn npy(
    z: &mut zip::ZipArchive<File>,
    name: &str,
    dtype: &str,
    shape: &str,
    bytes: usize,
) -> Result<Vec<u8>> {
    let mut entry = z.by_name(&format!("{name}.npy"))?;
    let max = bytes.checked_add(4096).ok_or("array overflow")?;
    if entry.size() > max as u64 {
        return Err("array exceeds output contract".into());
    }
    let mut b = Vec::new();
    entry.by_ref().take(max as u64 + 1).read_to_end(&mut b)?;
    if b.len() < 10 || &b[..8] != b"\x93NUMPY\x01\x00" {
        return Err("unsupported NPY envelope".into());
    }
    let offset = 10 + u16::from_le_bytes([b[8], b[9]]) as usize;
    let header = std::str::from_utf8(b.get(10..offset).ok_or("truncated header")?)?;
    let normalized: String = header
        .chars()
        .filter(|c| !c.is_ascii_whitespace())
        .collect();
    if normalized != format!("{{'descr':'{dtype}','fortran_order':False,'shape':{shape},}}") {
        return Err("NPY dtype, layout or shape differs".into());
    }
    if b.len() - offset != bytes {
        return Err("array length differs".into());
    }
    Ok(b[offset..].to_vec())
}

pub(crate) fn array(
    z: &mut zip::ZipArchive<File>,
    name: &str,
    dtype: &str,
    shape: &str,
    count: usize,
) -> Result<Vec<f64>> {
    let bytes = npy(
        z,
        name,
        dtype,
        shape,
        count.checked_mul(8).ok_or("array overflow")?,
    )?;
    let values = bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| f64::from_le_bytes(*b))
        .collect::<Vec<_>>();
    if values.iter().any(|v| !v.is_finite()) {
        return Err("nonfinite display output".into());
    }
    Ok(values)
}

fn check_strings(
    z: &mut zip::ZipArchive<File>,
    name: &str,
    shape: &str,
    expected: &[&str],
) -> Result<()> {
    let width = expected
        .iter()
        .map(|s| s.chars().count())
        .max()
        .unwrap_or(1)
        .max(1);
    if width > 256 {
        return Err("display metadata string too long".into());
    }
    let count = expected
        .len()
        .checked_mul(width)
        .and_then(|n| n.checked_mul(4))
        .ok_or("string array overflow")?;
    let bytes = npy(z, name, &format!("<U{width}"), shape, count)?;
    for (value, text) in bytes.chunks_exact(width * 4).zip(expected) {
        let expected = text
            .chars()
            .map(u32::from)
            .chain(std::iter::repeat(0))
            .take(width);
        if value
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .ne(expected)
        {
            return Err("field metadata identity or ordering differs".into());
        }
    }
    Ok(())
}

pub fn load(root: &Path, job: &Value, model: &Value) -> Result<Value> {
    no_links(root)?;
    let root = fs::canonicalize(root)?;
    let mut bytes = Vec::new();
    owned_file(&root, "case.json", CASE_LIMIT)?
        .take(CASE_LIMIT + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > CASE_LIMIT {
        return Err("case exceeds display limit".into());
    }
    let case: Value = serde_json::from_slice(&bytes)?;
    if !metaclaw_studio::model::same_data(&case, model)
        || !metaclaw_studio::model::same_data(&model["scene"], &job["scene"])
    {
        return Err("field physical model or scene owner differs from installed profile".into());
    }
    let contract = &model["output_contract"];
    for (key, value) in [
        ("normalization_id", "one_watt_incident_phase_zero"),
        ("phasor", "exp(+jwt)"),
        ("field_amplitude", "peak"),
        ("component_order", "xyz"),
    ] {
        if contract[key] != value {
            return Err("unsupported installed field normalization".into());
        }
    }
    if model["source"]["frequency_hz"].as_f64() != Some(60e9) {
        return Err("unsupported installed field frequency".into());
    }
    let mut z = zip::ZipArchive::new(owned_file(&root, "payload.npz", PAYLOAD_LIMIT)?)?;
    if z.len() > 64 {
        return Err("payload member count exceeds display contract".into());
    }
    let names = z
        .file_names()
        .collect::<std::result::Result<BTreeSet<_>, _>>()?;
    if names.len() != z.len() || names.iter().any(|n| n.contains(['/', '\\'])) {
        return Err("payload member identity is ambiguous".into());
    }
    for key in IDENTITIES {
        check_strings(
            &mut z,
            key,
            "()",
            &[contract[key]
                .as_str()
                .ok_or("installed output identity absent")?],
        )?;
    }
    for key in [
        "frequencies_hz",
        "field_frequencies_hz",
        "power_frequencies_hz",
    ] {
        if array(&mut z, key, "<f8", "(1,)", 1)? != [60e9] {
            return Err("payload frequency differs".into());
        }
    }
    if array(&mut z, "pinc", "<f8", "(1,)", 1)? != [1.] {
        return Err("payload incident power differs".into());
    }
    for key in ["region_ids", "point_ids"] {
        let expected = contract[key]
            .as_array()
            .ok_or("installed metadata missing")?;
        if expected.len() != 5038 {
            return Err("installed metadata count differs".into());
        }
        let expected = expected
            .iter()
            .map(|s| s.as_str().ok_or("installed metadata is not text"))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        check_strings(&mut z, key, "(5038,)", &expected)?;
    }
    let weights = array(&mut z, "weights_m2", "<f8", "(5038,)", 5038)?;
    let expected_weights = contract["weights_m2"]
        .as_array()
        .ok_or("installed weights missing")?;
    if expected_weights.len() != 5038
        || weights
            .iter()
            .zip(expected_weights)
            .any(|(a, b)| *a <= 0. || b.as_f64() != Some(*a))
    {
        return Err("field weights differ".into());
    }
    let points = array(&mut z, "points_m", "<f8", "(5038,3)", 5038 * 3)?;
    let e = array(&mut z, "E", "<c16", "(1,5038,3)", 5038 * 6)?;
    let h = array(&mut z, "H", "<c16", "(1,5038,3)", 5038 * 6)?;
    let expected = contract["points_m"]
        .as_array()
        .ok_or("frozen coordinates missing")?;
    if expected.len() != 5038 {
        return Err("frozen coordinate count differs".into());
    }
    for (p, v) in points.as_chunks::<3>().0.iter().zip(expected) {
        for i in 0..3 {
            if v[i].as_f64() != Some(p[i]) {
                return Err("field coordinates differ".into());
            }
        }
    }
    let norm = |data: &[f64]| {
        data.as_chunks::<6>()
            .0
            .iter()
            .map(|v| v.iter().fold(0f64, |a, x| a.hypot(*x)))
            .collect::<Vec<_>>()
    };
    Ok(
        json!({"schema":"metaclaw.rust-field-view/1","native_run_id":job["id"],"scene_ref":{"id":job["scene"]["id"],"revision":job["scene"]["revision"]},"frequency_hz":60e9,"incident_power_w":1.,"incident_phase_rad":0.,"points_m":points.as_chunks::<3>().0,"E_magnitude_v_m":norm(&e),"H_magnitude_a_m":norm(&h),"region_ids":contract["region_ids"],"weights_m2":weights,"representation":"magnitude of complex vector at each exact physical sample; no spatial interpolation","fresh_solve_performed":false}),
    )
}

#[cfg(test)]
mod tests;
