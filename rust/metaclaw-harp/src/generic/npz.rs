//! Typed byte-exact arrays and NumPy `.npz` (ZIP_STORED `.npy`) artifacts.
//!
//! Checkpoints, evidence bindings and worker artifacts keep NumPy-readable
//! layouts (`np.savez` member names, little-endian C-order arrays), so the
//! Python tooling can inspect Rust outputs. Identity comparisons are exact
//! byte equality of dtype, shape and data; nothing is hashed.
use super::error::{GenericError, GenericResult};
use crate::local_coupling::scalar::{Precisioned, Real};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;
use zip::{CompressionMethod, ZipArchive, ZipWriter, write::SimpleFileOptions};

/// One array with a NumPy dtype tag (`<f8`, `<f4`, `<i8`, `<i4`, `|i1`).
#[derive(Clone, Debug, PartialEq)]
pub struct Array {
    pub descr: &'static str,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

impl Array {
    pub fn f64(values: &[f64], shape: &[usize]) -> Self {
        Self {
            descr: "<f8",
            shape: shape.to_vec(),
            data: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        }
    }
    pub fn f32(values: &[f32], shape: &[usize]) -> Self {
        Self {
            descr: "<f4",
            shape: shape.to_vec(),
            data: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        }
    }
    pub fn real<T: Real>(values: &[T], shape: &[usize]) -> Self {
        if T::BYTES == 4 {
            Self::f32(
                &values.iter().map(|v| v.to_f64() as f32).collect::<Vec<_>>(),
                shape,
            )
        } else {
            Self::f64(
                &values.iter().map(|v| v.to_f64()).collect::<Vec<_>>(),
                shape,
            )
        }
    }
    pub fn precisioned(values: &Precisioned, shape: &[usize]) -> Self {
        match values {
            Precisioned::F32(v) => Self::f32(v, shape),
            Precisioned::F64(v) => Self::f64(v, shape),
        }
    }
    /// Complex array from interleaved `(re, im)` field-precision values
    /// (`complex64` for FP32, `complex128` for FP64).
    pub fn complex<T: Real>(interleaved: &[T], shape: &[usize]) -> Self {
        let real = Self::real(interleaved, &[interleaved.len()]);
        Self {
            descr: if T::BYTES == 4 { "<c8" } else { "<c16" },
            shape: shape.to_vec(),
            data: real.data,
        }
    }
    /// Interleaved `(re, im)` values in `T`; refuses another precision.
    pub fn to_complex<T: Real>(&self) -> GenericResult<Vec<T>> {
        let (expected, real) = if T::BYTES == 4 {
            ("<c8", "<f4")
        } else {
            ("<c16", "<f8")
        };
        if self.descr != expected {
            return Err(GenericError::value(
                "Checkpoint numerical shape/precision/finiteness differs",
            ));
        }
        let widened = Self {
            descr: real,
            shape: vec![2 * self.len()],
            data: self.data.clone(),
        };
        Ok(widened.to_f64()?.into_iter().map(T::from_f64).collect())
    }
    pub fn i64(values: &[usize], shape: &[usize]) -> Self {
        Self {
            descr: "<i8",
            shape: shape.to_vec(),
            data: values
                .iter()
                .flat_map(|&v| (v as i64).to_le_bytes())
                .collect(),
        }
    }
    pub fn i32(values: &[usize], shape: &[usize]) -> Self {
        Self {
            descr: "<i4",
            shape: shape.to_vec(),
            data: values
                .iter()
                .flat_map(|&v| (v as i32).to_le_bytes())
                .collect(),
        }
    }
    pub fn i8(values: &[u8], shape: &[usize]) -> Self {
        Self {
            descr: "|i1",
            shape: shape.to_vec(),
            data: values.to_vec(),
        }
    }
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn dtype_name(&self) -> &'static str {
        match self.descr {
            "<f8" => "float64",
            "<f4" => "float32",
            "<i8" => "int64",
            "<i4" => "int32",
            "<c8" => "complex64",
            "<c16" => "complex128",
            _ => "int8",
        }
    }
    pub fn to_f64(&self) -> GenericResult<Vec<f64>> {
        match self.descr {
            "<f8" => Ok(self
                .data
                .chunks_exact(8)
                .map(|c| f64::from_le_bytes(c.try_into().unwrap_or([0; 8])))
                .collect()),
            "<f4" => Ok(self
                .data
                .chunks_exact(4)
                .map(|c| f64::from(f32::from_le_bytes(c.try_into().unwrap_or([0; 4]))))
                .collect()),
            _ => Err(GenericError::value("floating array required")),
        }
    }
    /// Values in field precision `T`; refuses a different stored precision.
    pub fn to_real<T: Real>(&self) -> GenericResult<Vec<T>> {
        let expected = if T::BYTES == 4 { "<f4" } else { "<f8" };
        if self.descr != expected {
            return Err(GenericError::value(
                "Checkpoint numerical shape/precision/finiteness differs",
            ));
        }
        Ok(self.to_f64()?.into_iter().map(T::from_f64).collect())
    }
    pub fn to_indices(&self) -> GenericResult<Vec<usize>> {
        match self.descr {
            "<i8" => Ok(self
                .data
                .chunks_exact(8)
                .map(|c| i64::from_le_bytes(c.try_into().unwrap_or([0; 8])) as usize)
                .collect()),
            "<i4" => Ok(self
                .data
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes(c.try_into().unwrap_or([0; 4])) as usize)
                .collect()),
            _ => Err(GenericError::value("integer array required")),
        }
    }

    fn npy(&self) -> Vec<u8> {
        let shape = match self.shape.len() {
            0 => "()".to_string(),
            1 => format!("({},)", self.shape[0]),
            _ => format!(
                "({})",
                self.shape
                    .iter()
                    .map(usize::to_string)
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        };
        let mut header = format!(
            "{{'descr': '{}', 'fortran_order': False, 'shape': {}, }}",
            self.descr, shape
        );
        let total = 10 + header.len() + 1;
        header.push_str(&" ".repeat((64 - total % 64) % 64));
        header.push('\n');
        let mut out = b"\x93NUMPY\x01\x00".to_vec();
        out.extend_from_slice(&(header.len() as u16).to_le_bytes());
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(&self.data);
        out
    }

    fn parse(bytes: &[u8]) -> GenericResult<Self> {
        let bad = || GenericError::value("unreadable .npy member");
        if bytes.len() < 10 || &bytes[..6] != b"\x93NUMPY" {
            return Err(bad());
        }
        let (len, start) = match bytes[6] {
            1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10),
            2 | 3 => (
                u32::from_le_bytes(
                    bytes
                        .get(8..12)
                        .ok_or_else(bad)?
                        .try_into()
                        .map_err(|_| bad())?,
                ) as usize,
                12,
            ),
            _ => return Err(bad()),
        };
        let header = std::str::from_utf8(bytes.get(start..start + len).ok_or_else(bad)?)
            .map_err(|_| bad())?;
        let descr = ["<f8", "<f4", "<i8", "<i4", "<c8", "<c16", "|i1"]
            .into_iter()
            .find(|d| header.contains(&format!("'descr': '{d}'")))
            .ok_or_else(bad)?;
        if header.contains("'fortran_order': True") {
            return Err(bad());
        }
        let open = header.find("'shape': (").ok_or_else(bad)? + 10;
        let close = open + header[open..].find(')').ok_or_else(bad)?;
        let shape: Vec<usize> = header[open..close]
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.parse::<usize>().map_err(|_| bad()))
            .collect::<GenericResult<_>>()?;
        let data = bytes[start + len..].to_vec();
        let item = match descr {
            "|i1" => 1,
            "<c8" => 8,
            "<c16" => 16,
            _ => descr[2..].parse::<usize>().map_err(|_| bad())?,
        };
        if data.len() != shape.iter().product::<usize>() * item {
            return Err(bad());
        }
        Ok(Self { descr, shape, data })
    }
}

/// Write `np.savez`-compatible members; refuses to overwrite.
pub fn save(path: &Path, arrays: &BTreeMap<String, Array>) -> GenericResult<()> {
    let file =
        File::create_new(path).map_err(|e| GenericError::io(format!("{}: {e}", path.display())))?;
    let mut writer = ZipWriter::new(file);
    for (name, array) in arrays {
        writer
            .start_file(
                format!("{name}.npy"),
                SimpleFileOptions::default().compression_method(CompressionMethod::Stored),
            )
            .map_err(|e| GenericError::io(e.to_string()))?;
        writer.write_all(&array.npy())?;
    }
    writer
        .finish()
        .map_err(|e| GenericError::io(e.to_string()))?;
    Ok(())
}

/// Read every `.npy` member of an `.npz`.
pub fn load(path: &Path) -> GenericResult<BTreeMap<String, Array>> {
    let file =
        File::open(path).map_err(|e| GenericError::io(format!("{}: {e}", path.display())))?;
    let mut archive = ZipArchive::new(file).map_err(|e| GenericError::io(e.to_string()))?;
    let mut out = BTreeMap::new();
    for i in 0..archive.len() {
        let mut member = archive
            .by_index(i)
            .map_err(|e| GenericError::io(e.to_string()))?;
        let name = member
            .name()
            .map_err(|e| GenericError::io(e.to_string()))?
            .trim_end_matches(".npy")
            .to_string();
        let mut bytes = Vec::new();
        member.read_to_end(&mut bytes)?;
        out.insert(name, Array::parse(&bytes)?);
    }
    Ok(out)
}
