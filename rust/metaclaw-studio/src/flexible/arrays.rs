//! Bounded strict base64 and explicit little-endian legacy array decoding.
use super::*;
pub fn bytes(v: &Value, dtype: &str, expected: Option<&[usize]>) -> Result<Vec<u8>> {
    require(v["dtype"] == dtype, "Numerical array precision differs")?;
    let shape = v["shape"]
        .as_array()
        .filter(|a| !a.is_empty())
        .ok_or("Numerical array shape missing")?;
    let dims: Vec<usize> = shape
        .iter()
        .map(|n| {
            integer(n, 2_000_000).and_then(|x| {
                if x > 0 {
                    Ok(x)
                } else {
                    Err("Empty array dimension".into())
                }
            })
        })
        .collect::<Result<_>>()?;
    require(
        expected.is_none_or(|s| s == dims),
        "Numerical array shape differs",
    )?;
    let count = dims
        .iter()
        .try_fold(1usize, |a, b| a.checked_mul(*b))
        .filter(|n| *n <= 2_000_000)
        .ok_or("Numerical array exceeds result limit")?;
    let width = match dtype {
        "<f8" => 8,
        "<i4" => 4,
        "|u1" => 1,
        _ => return Err("Unsupported array precision".into()),
    };
    let text = v["data_base64"].as_str().ok_or("Encoded array missing")?;
    require(
        text.len() % 4 == 0 && text.len() == 4 * (count * width).div_ceil(3),
        "Encoded array byte length differs",
    )?;
    fn digit(b: u8) -> Result<u8> {
        match b {
            b'A'..=b'Z' => Ok(b - b'A'),
            b'a'..=b'z' => Ok(b - b'a' + 26),
            b'0'..=b'9' => Ok(b - b'0' + 52),
            b'+' => Ok(62),
            b'/' => Ok(63),
            _ => Err("Malformed base64 array".into()),
        }
    }
    let mut output = Vec::with_capacity(count * width);
    for (i, c) in text.as_bytes().as_chunks::<4>().0.iter().enumerate() {
        let a = digit(c[0])?;
        let b = digit(c[1])?;
        output.push((a << 2) | (b >> 4));
        if c[2] == b'=' {
            require(
                i * 4 + 4 == text.len() && c[3] == b'=' && b & 15 == 0,
                "Malformed base64 tail",
            )?;
        } else {
            let d = digit(c[2])?;
            output.push((b << 4) | (d >> 2));
            if c[3] == b'=' {
                require(
                    i * 4 + 4 == text.len() && d & 3 == 0,
                    "Malformed base64 tail",
                )?;
            } else {
                output.push((d << 6) | digit(c[3])?);
            }
        }
    }
    require(output.len() == count * width, "Truncated numerical array")?;
    Ok(output)
}
pub fn floats(v: &Value, shape: Option<&[usize]>, finite: bool) -> Result<Vec<f64>> {
    let data = bytes(v, "<f8", shape)?
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| f64::from_le_bytes(*b))
        .collect::<Vec<_>>();
    require(
        !finite || data.iter().all(|x| x.is_finite()),
        "Nonfinite physical array",
    )?;
    Ok(data)
}
pub fn ints(v: &Value, shape: Option<&[usize]>) -> Result<Vec<i32>> {
    Ok(bytes(v, "<i4", shape)?
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| i32::from_le_bytes(*b))
        .collect())
}
