//! Exact small complete-network archives for the original independent study.
use super::Result;
use metaclaw_amplifier::{coupling, study60};
use serde_json::Value;
use std::io::{Cursor, Write};
use zip::{CompressionMethod, ZipWriter, write::SimpleFileOptions};

fn npy(dtype: &str, shape: &str, payload: &[u8]) -> Result<Vec<u8>> {
    let mut header = format!("{{'descr': '{dtype}', 'fortran_order': False, 'shape': {shape}, }}");
    let padding = (64 - (10 + header.len() + 1) % 64) % 64;
    header.push_str(&" ".repeat(padding));
    header.push('\n');
    let length = u16::try_from(header.len()).map_err(|_| "NPY header exceeds v1 bound")?;
    let mut out = b"\x93NUMPY\x01\x00".to_vec();
    out.extend_from_slice(&length.to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(payload);
    Ok(out)
}
pub(super) fn arrays(value: &Value) -> Result<Vec<u8>> {
    let mut archive = ZipWriter::new(Cursor::new(Vec::new()));
    let options = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
    let mut write = |name: &str, dtype: &str, shape: &str, bytes: Vec<u8>| -> Result<()> {
        archive
            .start_file(format!("{name}.npy"), options)
            .map_err(|e| e.to_string())?;
        archive
            .write_all(&npy(dtype, shape, &bytes)?)
            .map_err(|e| e.to_string())
    };
    if !metaclaw_amplifier::same_data(
        &value["frequencies_Hz"],
        &serde_json::json!(study60::FREQUENCIES),
    ) {
        return Err("Complete original study frequencies required".into());
    }
    write(
        "frequencies_Hz",
        "<f8",
        "(3,)",
        study60::FREQUENCIES
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
    )?;
    for (name, n) in [
        ("direct_S", 2),
        ("active_Y_S", 4),
        ("composed_S", 2),
        ("direct_voltage_basis_rms_V", 2),
        ("direct_current_basis_into_rms_A", 2),
    ] {
        let frames = value[name]
            .as_array()
            .filter(|a| a.len() == 3)
            .ok_or("Complete study array roster required")?;
        let mut bytes = vec![];
        for frame in frames {
            let m = coupling::decode_matrix(frame, n, n)?;
            // NumPy stores C order; nalgebra's internal matrix order is column major.
            for i in 0..n {
                for j in 0..n {
                    let z = m[(i, j)];
                    bytes.extend_from_slice(&z.re.to_le_bytes());
                    bytes.extend_from_slice(&z.im.to_le_bytes());
                }
            }
        }
        write(name, "<c16", &format!("(3, {n}, {n})"), bytes)?;
    }
    archive
        .finish()
        .map(|c| c.into_inner())
        .map_err(|e| e.to_string())
}
