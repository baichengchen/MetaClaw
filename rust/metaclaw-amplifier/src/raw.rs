//! Bounded ngspice ASCII raw reader. No native process is started here.
use crate::Result;
use num_complex::Complex64;
use std::collections::BTreeMap;
pub type Raw = BTreeMap<String, Vec<Complex64>>;
pub fn parse(text: &str) -> Result<Raw> {
    if text.len() > 128 * 1024 * 1024 {
        return Err("Native raw output exceeds 128 MiB".into());
    }
    let mut lines = text.lines();
    let mut dimensions = [None, None];
    let mut roster = false;
    for line in lines.by_ref().take(64) {
        if line.trim() == "Variables:" {
            roster = true;
            break;
        }
        if let Some((key, value)) = line.split_once(':') {
            let index = match key.trim() {
                "No. Variables" => Some(0),
                "No. Points" => Some(1),
                _ => None,
            };
            if let Some(index) = index {
                if dimensions[index].is_some() {
                    return Err("Repeated native dimension".into());
                }
                dimensions[index] = Some(
                    value
                        .trim()
                        .parse::<usize>()
                        .map_err(|_| "Invalid native dimensions")?,
                );
            }
        }
    }
    if !roster {
        return Err("Native variable roster missing".into());
    }
    let nv = dimensions[0].ok_or("Native dimensions missing")?;
    let nt = dimensions[1].ok_or("Native dimensions missing")?;
    if !(1..=256).contains(&nv) || nt == 0 || nv.checked_mul(nt).is_none_or(|n| n > 4_000_000) {
        return Err("Native raw dimensions exceed bounded memory".into());
    }
    let mut names = vec![];
    let mut out = Raw::new();
    for i in 0..nv {
        let line = lines.next().ok_or("Incomplete native variable roster")?;
        let parts: Vec<_> = line.split_whitespace().collect();
        if parts.len() < 3 || parts[0].parse::<usize>() != Ok(i) {
            return Err("Native variable order differs".into());
        }
        let name = parts[1].to_ascii_lowercase();
        if name.len() > 256 || out.insert(name.clone(), Vec::with_capacity(nt)).is_some() {
            return Err("Invalid or repeated native variable".into());
        }
        names.push(name);
    }
    if lines.next().is_none_or(|s| s.trim() != "Values:") {
        return Err("Incomplete native variable roster".into());
    }
    let mut entries = lines.filter(|l| !l.trim().is_empty());
    for point in 0..nt {
        for (index, name) in names.iter().enumerate() {
            let line = entries.next().ok_or("Native raw output is incomplete")?;
            let parts: Vec<_> = line.split_whitespace().collect();
            if parts.len() != if index == 0 { 2 } else { 1 }
                || index == 0 && parts[0].parse::<usize>() != Ok(point)
            {
                return Err("Native point framing differs".into());
            }
            let parts: Vec<_> = parts.last().unwrap().split(',').collect();
            if parts.len() > 2 {
                return Err("Invalid native complex sample".into());
            }
            let real = parts[0]
                .parse::<f64>()
                .map_err(|_| "Invalid native scalar")?;
            let imag = if parts.len() == 2 {
                parts[1]
                    .parse::<f64>()
                    .map_err(|_| "Invalid native imaginary scalar")?
            } else {
                0.
            };
            if !real.is_finite() || !imag.is_finite() {
                return Err("Nonfinite native raw output".into());
            }
            out.get_mut(name).unwrap().push(Complex64::new(real, imag));
        }
    }
    if entries.next().is_some() {
        return Err("Unexpected trailing native samples".into());
    }
    Ok(out)
}
