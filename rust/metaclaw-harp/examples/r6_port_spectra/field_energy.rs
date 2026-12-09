use metaclaw_harp::filter_observers::numeric::pairwise_sum_by;
use serde_json::{Value, json};
use std::ffi::OsStr;
use std::io::Read;

const BLOCK: usize = 16_384;

pub(super) fn pulse_end_seconds(width: &OsStr) -> Result<Value, String> {
    let width = width
        .to_str()
        .and_then(|value| value.parse::<f64>().ok())
        .filter(|value| value.is_finite() && *value > 0.0)
        .ok_or("Positive finite source width required")?;
    let seconds = 12.0 / (2.0 * std::f64::consts::PI * width);
    Ok(json!(seconds.is_finite().then_some(seconds)))
}

fn accumulate_block(sum: &mut f64, correction: &mut f64, block: f64) -> Result<(), &'static str> {
    let increment = block - *correction;
    let next = *sum + increment;
    if !next.is_finite() {
        return Err("Nonfinite field or squared field sum");
    }
    *correction = (next - *sum) - increment;
    *sum = next;
    Ok(())
}

fn combined_energy(e: f64, h: f64) -> Result<f64, &'static str> {
    let energy = (e + h) / 2.0;
    if !energy.is_finite() {
        return Err("Nonfinite combined squared field sum");
    }
    Ok(energy)
}

#[allow(dead_code)] // Shared by the in-memory probe and the stream example.
pub(super) fn energy_f64(electric: &[f64], magnetic: &[f64]) -> Result<f64, String> {
    if electric.is_empty() || magnetic.is_empty() {
        return Err("Positive electric and magnetic field lengths required".into());
    }
    let square_sum = |field: &[f64]| -> Result<f64, &'static str> {
        let mut sum = 0.0;
        let mut correction = 0.0;
        for values in field.chunks(BLOCK) {
            let block = pairwise_sum_by(values.len(), |i| values[i] * values[i]);
            accumulate_block(&mut sum, &mut correction, block)?;
        }
        Ok(sum)
    };
    Ok(combined_energy(square_sum(electric)?, square_sum(magnetic)?)?)
}

fn square_sum(
    input: &mut impl Read,
    count: usize,
    buffer: &mut [u8],
    width: usize,
) -> Result<f64, &'static str> {
    let mut sum = 0.0;
    let mut correction = 0.0;
    let mut remaining = count;
    while remaining > 0 {
        let size = remaining.min(BLOCK);
        let bytes = &mut buffer[..size * width];
        input
            .read_exact(bytes)
            .map_err(|_| "Truncated field bytes")?;
        let block = pairwise_sum_by(size, |index| {
            let start = index * width;
            let x = if width == 4 {
                f64::from(f32::from_le_bytes(
                    bytes[start..start + 4].try_into().unwrap(),
                ))
            } else {
                f64::from_le_bytes(bytes[start..start + 8].try_into().unwrap())
            };
            x * x
        });
        accumulate_block(&mut sum, &mut correction, block)?;
        remaining -= size;
    }
    Ok(sum)
}

pub(super) fn observe(
    mut input: impl Read,
    electric: &OsStr,
    magnetic: &OsStr,
    precision: &OsStr,
) -> Result<Value, String> {
    let count = |arg: &OsStr| {
        arg.to_str()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n != 0)
            .ok_or("Positive electric and magnetic field lengths required")
    };
    let width = match precision.to_str() {
        Some("f32") => 4,
        Some("f64") => 8,
        _ => return Err("Expected f32 or f64 field precision".into()),
    };
    let (electric, magnetic) = (count(electric)?, count(magnetic)?);
    electric
        .checked_add(magnetic)
        .and_then(|n| n.checked_mul(width))
        .ok_or("Invalid total field byte length")?;
    let mut buffer = vec![0; BLOCK * width];
    let e = square_sum(&mut input, electric, &mut buffer, width)?;
    let h = square_sum(&mut input, magnetic, &mut buffer, width)?;
    if input.read(&mut [0u8]).map_err(|err| err.to_string())? != 0 {
        return Err("Unexpected trailing field bytes".into());
    }
    Ok(json!(combined_energy(e, h)?))
}
