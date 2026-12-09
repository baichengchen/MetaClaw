//! Original eight-array uncompressed NPZ contract, durable and read back.
//! Explicit impedance poles are NaN in NPZ and null in the JSON result, as in
//! the original payload writer. No other nonfinite value is admitted.
use super::{window_evaluator::validate_result, worker};
use serde_json::Value;
use std::{
    fs::File,
    io::{Read, Write},
    path::Path,
};
use zip::{CompressionMethod, ZipArchive, ZipWriter, write::SimpleFileOptions};
const NAMES: [&str; 8] = [
    "frequencies_hz",
    "voltage",
    "current",
    "source_voltage",
    "s11",
    "impedance_ohm",
    "impedance_pole",
    "excitation_valid",
];
fn array(name: &str, result: &Value) -> Result<Vec<u8>, String> {
    let values = result[name].as_array().ok_or("output array required")?;
    let dtype = match name {
        "frequencies_hz" => "<f8",
        "impedance_pole" | "excitation_valid" => "|b1",
        _ => "<c16",
    };
    let mut header = format!(
        "{{'descr': '{dtype}', 'fortran_order': False, 'shape': ({},), }}",
        values.len()
    );
    let pad = (64 - (10 + header.len() + 1) % 64) % 64;
    header.extend(std::iter::repeat_n(' ', pad));
    header.push('\n');
    let mut raw = b"\x93NUMPY\x01\x00".to_vec();
    raw.extend(
        u16::try_from(header.len())
            .map_err(|_| "NPY header")?
            .to_le_bytes(),
    );
    raw.extend(header.as_bytes());
    for v in values {
        if dtype == "|b1" {
            raw.push(u8::from(v.as_bool().ok_or("boolean array")?));
        } else if dtype == "<f8" {
            raw.extend(v.as_f64().ok_or("real array")?.to_le_bytes());
        } else if v.is_null() {
            raw.extend(f64::NAN.to_le_bytes());
            raw.extend(f64::NAN.to_le_bytes());
        } else {
            for i in 0..2 {
                raw.extend(v[i].as_f64().ok_or("complex pair")?.to_le_bytes());
            }
        }
    }
    Ok(raw)
}
pub fn save(
    path: &Path,
    query: &Value,
    result: &Value,
    remaining: &mut usize,
) -> Result<usize, String> {
    validate_result(query, result)?;
    save_arrays(path, result, remaining)
}
/// Same durable eight arrays for actual native candidate calibration. Identity
/// and mode admission belong to the native owner; the reduced worker retains
/// its stronger validate_result wrapper above.
pub fn save_arrays(path: &Path, result: &Value, remaining: &mut usize) -> Result<usize, String> {
    super::window_arrays::validate(result)?;
    worker::checked(path.parent().ok_or("payload parent")?)?;
    let n = result["frequencies_hz"]
        .as_array()
        .ok_or("frequencies")?
        .len();
    let maximum = n
        .checked_mul(90)
        .and_then(|v| v.checked_add(8192))
        .ok_or("NPZ budget overflow")?;
    if maximum > *remaining {
        return Err("NPZ output budget".into());
    }
    // Charge a conservative upper bound, including any failed partial archive.
    *remaining -= maximum;
    let mut writer = ZipWriter::new(File::create_new(path).map_err(|e| e.to_string())?);
    for name in NAMES {
        writer
            .start_file(
                format!("{name}.npy"),
                SimpleFileOptions::default().compression_method(CompressionMethod::Stored),
            )
            .map_err(|e| e.to_string())?;
        writer
            .write_all(&array(name, result)?)
            .map_err(|e| e.to_string())?;
    }
    writer
        .finish()
        .and_then(|f| f.sync_all().map_err(Into::into))
        .map_err(|e| e.to_string())?;
    verify_arrays(path, result, maximum)
}
/// Independently read the saved uncompressed array roster against the admitted
/// result. Used again by the host and saved-result reopening.
pub fn verify(path: &Path, query: &Value, result: &Value, maximum: usize) -> Result<usize, String> {
    validate_result(query, result)?;
    verify_arrays(path, result, maximum)
}
pub fn verify_arrays(path: &Path, result: &Value, maximum: usize) -> Result<usize, String> {
    super::window_arrays::validate(result)?;
    worker::checked(path)?;
    let file = File::open(path).map_err(|e| e.to_string())?;
    let bytes = usize::try_from(file.metadata().map_err(|e| e.to_string())?.len())
        .map_err(|_| "payload size")?;
    if bytes > maximum {
        return Err("NPZ exceeded admitted size".into());
    }
    let mut archive = ZipArchive::new(file).map_err(|e| e.to_string())?;
    if archive.len() != NAMES.len() {
        return Err("NPZ array roster".into());
    }
    for name in NAMES {
        let expected = array(name, result)?;
        let mut entry = archive
            .by_name(&format!("{name}.npy"))
            .map_err(|e| e.to_string())?;
        if entry.size() != expected.len() as u64 || entry.compression() != CompressionMethod::Stored
        {
            return Err("NPZ array format/size".into());
        }
        let mut actual = Vec::new();
        entry.read_to_end(&mut actual).map_err(|e| e.to_string())?;
        if actual != expected {
            return Err("NPZ durable array readback".into());
        }
    }
    worker::checked(path)?;
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn pole_encoding_and_all_eight_rosters_are_explicit() {
        let v = json!({"frequencies_hz":[4e9],"voltage":[[1.,2.]],"current":[[0.,0.]],"source_voltage":[[1.,0.]],"s11":[[1.,0.]],"impedance_ohm":[null],"impedance_pole":[true],"excitation_valid":[true]});
        for name in NAMES {
            assert_eq!(&array(name, &v).unwrap()[..8], b"\x93NUMPY\x01\x00");
        }
        let z = array("impedance_ohm", &v).unwrap();
        assert!(f64::from_le_bytes(z[z.len() - 16..z.len() - 8].try_into().unwrap()).is_nan());
        assert_eq!(*array("impedance_pole", &v).unwrap().last().unwrap(), 1);
    }
}
