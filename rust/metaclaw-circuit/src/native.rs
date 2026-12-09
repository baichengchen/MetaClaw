//! Native Xyce harmonic deck and readback contracts.
//!
//! This module performs no process launch and grants no device admission.
//! A caller must supervise the executable and bind exact model bytes, native
//! identity, diagnostics and its separately frozen scientific requirements.
use num_complex::Complex64;
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, fs, path::PathBuf};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativeError(pub String);
impl std::fmt::Display for NativeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for NativeError {}
type Result<T> = std::result::Result<T, NativeError>;
fn refuse(message: &str) -> NativeError {
    NativeError(message.into())
}
fn native_number(text: &str) -> Result<f64> {
    let value = text
        .parse::<f64>()
        .map_err(|_| refuse("invalid native number"))?;
    let mantissa = text.split(['e', 'E']).next().unwrap_or(text);
    if !value.is_finite() || (value == 0. && mantissa.bytes().any(|b| matches!(b, b'1'..=b'9'))) {
        return Err(refuse("nonfinite or underflowed native number"));
    }
    Ok(value)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Tone {
    pub frequency_hz: f64,
    pub order: u16,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct XyceHbSpec {
    pub tones: Vec<Tone>,
    pub startup_periods: u16,
    pub reltol: f64,
    pub abstol: f64,
    pub rhstol: f64,
    /// Xyce 7.10 NUMTPTS controls reconstruction, not internal AFT sampling.
    pub reconstruction_points: Option<usize>,
    /// Only one is admitted here. Independent nonlinear AFT oversampling has
    /// no established Xyce 7.10 control and must never map to NUMTPTS.
    pub aft_oversample: usize,
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct HarmonicBin {
    pub indices: Vec<i16>,
    pub frequency_hz: f64,
}
impl XyceHbSpec {
    pub fn grid(&self) -> Result<Vec<HarmonicBin>> {
        if self.tones.is_empty() || self.tones.len() > 3 || self.startup_periods > 128 {
            return Err(refuse("one to three tones and bounded startup required"));
        }
        if self.aft_oversample != 1 {
            return Err(refuse("independent native AFT oversampling is unsupported"));
        }
        if [self.reltol, self.abstol, self.rhstol]
            .iter()
            .any(|v| !v.is_finite() || *v <= 0.)
        {
            return Err(refuse("finite positive native tolerances required"));
        }
        if self.reltol >= 1. {
            return Err(refuse("native relative tolerance must be below one"));
        }
        let mut count = 1usize;
        for tone in &self.tones {
            if !tone.frequency_hz.is_finite()
                || tone.frequency_hz <= 0.
                || tone.order == 0
                || tone.order > 255
            {
                return Err(refuse(
                    "finite positive tones and harmonic orders in 1..255 required",
                ));
            }
            count = count
                .checked_mul(2 * usize::from(tone.order) + 1)
                .ok_or_else(|| refuse("harmonic budget"))?;
            if count > 65_535 {
                return Err(refuse("native harmonic lattice exceeds 65535 bins"));
            }
        }
        if self
            .reconstruction_points
            .is_some_and(|p| !(count..=1_000_001).contains(&p) || p % 2 == 0)
        {
            return Err(refuse(
                "odd reconstruction count at least the lattice size required",
            ));
        }
        let mut grid = vec![HarmonicBin {
            indices: Vec::new(),
            frequency_hz: 0.,
        }];
        for tone in &self.tones {
            let mut next = Vec::with_capacity(grid.len() * (2 * usize::from(tone.order) + 1));
            for bin in &grid {
                for k in -(tone.order as i16)..=tone.order as i16 {
                    let mut indices = bin.indices.clone();
                    indices.push(k);
                    let frequency_hz = bin.frequency_hz + f64::from(k) * tone.frequency_hz;
                    if !frequency_hz.is_finite() {
                        return Err(refuse("nonfinite harmonic frequency"));
                    }
                    next.push(HarmonicBin {
                        indices,
                        frequency_hz,
                    });
                }
            }
            grid = next;
        }
        grid.sort_by(|a, b| a.frequency_hz.total_cmp(&b.frequency_hz));
        let scale = self.tones.iter().map(|t| t.frequency_hz).fold(1., f64::max);
        if grid
            .windows(2)
            .any(|p| (p[1].frequency_hz - p[0].frequency_hz).abs() <= 1e-12 * scale)
        {
            return Err(refuse(
                "aliased or unresolved mixing lattice; scalar frequency cannot identify its bins",
            ));
        }
        Ok(grid)
    }
    /// Analysis directives only. Circuit topology/model parsing has a separate
    /// owner; this function never accepts arbitrary analysis statements.
    pub fn directives(&self, outputs: &[String]) -> Result<String> {
        self.grid()?;
        if outputs.is_empty() || outputs.len() > 256 || outputs.iter().any(|s| !safe_probe(s)) {
            return Err(refuse("bounded explicit voltage/current probes required"));
        }
        let frequencies = self
            .tones
            .iter()
            .map(|t| format!("{:.17e}", t.frequency_hz))
            .collect::<Vec<_>>()
            .join(" ");
        let orders = self
            .tones
            .iter()
            .map(|t| t.order.to_string())
            .collect::<Vec<_>>()
            .join(",");
        let points = self
            .reconstruction_points
            .map(|p| format!(" NUMTPTS={p}"))
            .unwrap_or_default();
        Ok(format!(
            ".HB {frequencies}\n.OPTIONS HBINT NUMFREQ={orders} SELECTHARMS=BOX STARTUPPERIODS={}{points}\n.OPTIONS NONLIN-HB RELTOL={:.17e} ABSTOL={:.17e} RHSTOL={:.17e}\n.PRINT HB FORMAT=STD PRECISION=17 {}\n",
            self.startup_periods,
            self.reltol,
            self.abstol,
            self.rhstol,
            outputs.join(" ")
        ))
    }
}
fn safe_probe(s: &str) -> bool {
    let bytes = s.as_bytes();
    bytes.len() >= 4
        && bytes.len() <= 160
        && matches!(bytes[0], b'V' | b'v' | b'I' | b'i')
        && bytes[1] == b'('
        && bytes.last() == Some(&b')')
        && bytes[2..bytes.len() - 1]
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b':' | b','))
}

/// Caller-supplied frozen file snapshot. Byte comparison is deliberate: no
/// checksum substitutes for the exact model input retained by the run owner.
#[derive(Clone, Debug)]
pub struct BoundModelFile {
    pub path: PathBuf,
    pub expected_bytes: Vec<u8>,
}
#[derive(Clone, Debug)]
pub struct ModelBinding {
    pub device: String,
    pub corner: String,
    pub admission_reference: String,
    /// Exact scoped admission record snapshot. Its domain must still be
    /// interpreted by the scientific owner; byte equality grants no new scope.
    pub admission_file: BoundModelFile,
    pub files: Vec<BoundModelFile>,
}
impl ModelBinding {
    pub fn verify(&self) -> Result<()> {
        if self.device.is_empty()
            || self.corner.is_empty()
            || self.admission_reference.is_empty()
            || self.files.is_empty()
            || self.files.len() > 64
        {
            return Err(refuse(
                "explicit device, corner, admission reference and input closure required",
            ));
        }
        let mut total = 0usize;
        for file in self
            .files
            .iter()
            .chain(std::iter::once(&self.admission_file))
        {
            total = total
                .checked_add(file.expected_bytes.len())
                .ok_or_else(|| refuse("model input budget"))?;
            if !file.path.is_absolute()
                || file.expected_bytes.is_empty()
                || total > 32 * 1024 * 1024
            {
                return Err(refuse("bounded absolute model file snapshot required"));
            }
            let metadata = fs::symlink_metadata(&file.path)
                .map_err(|_| refuse("bound model file unavailable"))?;
            if !metadata.is_file()
                || metadata.file_type().is_symlink()
                || metadata.len() != file.expected_bytes.len() as u64
            {
                return Err(refuse("bound model file identity or size changed"));
            }
            let current =
                fs::read(&file.path).map_err(|_| refuse("bound model file unreadable"))?;
            if current != file.expected_bytes {
                return Err(refuse("bound model file bytes changed"));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct FourierValue {
    pub re: f64,
    pub im: f64,
}
impl FourierValue {
    pub fn complex(&self) -> Complex64 {
        Complex64::new(self.re, self.im)
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HbSpectrum {
    pub bins: Vec<HarmonicBin>,
    /// Fourier coefficients c_k in x(t)=sum c_k exp(+j omega_k t).
    pub coefficients: BTreeMap<String, Vec<FourierValue>>,
    pub convention: String,
}
/// Parse the complete native `.HB.FD.prn` box lattice. Duplicate/missing rows,
/// partial complex columns, nonfinite data and broken real-waveform symmetry
/// refuse the entire result. No approximate or truncated spectrum is returned.
pub fn parse_hb_frequency_table(spec: &XyceHbSpec, text: &str) -> Result<HbSpectrum> {
    let grid = spec.grid()?;
    if text.len() > 128 * 1024 * 1024 {
        return Err(refuse("native table byte budget"));
    }
    let lines = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>();
    if lines.len() != grid.len() + 2 || lines.last() != Some(&"End of Xyce(TM) Simulation") {
        return Err(refuse("complete native frequency table required"));
    }
    let headers = lines[0].split_whitespace().collect::<Vec<_>>();
    if headers.len() < 4
        || headers[0] != "Index"
        || !headers[1].eq_ignore_ascii_case("FREQ")
        || (headers.len() - 2) % 2 != 0
        || headers.len() > 514
    {
        return Err(refuse("explicit complex frequency table header required"));
    }
    let mut names = Vec::new();
    for pair in headers[2..].as_chunks::<2>().0 {
        let re = pair[0]
            .strip_prefix("Re(")
            .and_then(|s| s.strip_suffix(')'))
            .ok_or_else(|| refuse("real complex header required"))?;
        let im = pair[1]
            .strip_prefix("Im(")
            .and_then(|s| s.strip_suffix(')'))
            .ok_or_else(|| refuse("imaginary complex header required"))?;
        if re != im || !safe_probe(re) || names.contains(&re.to_ascii_lowercase()) {
            return Err(refuse("unique paired native probes required"));
        }
        names.push(re.to_ascii_lowercase());
    }
    let mut columns = names
        .iter()
        .map(|n| (n.clone(), Vec::with_capacity(grid.len())))
        .collect::<BTreeMap<_, _>>();
    let scale = spec.tones.iter().map(|t| t.frequency_hz).fold(1., f64::max);
    for (row, (line, bin)) in lines[1..lines.len() - 1].iter().zip(&grid).enumerate() {
        let cells = line.split_whitespace().collect::<Vec<_>>();
        if cells.len() != headers.len() || cells[0].parse::<usize>() != Ok(row) {
            return Err(refuse("complete ordered native rows required"));
        }
        let numeric = cells[1..]
            .iter()
            .map(|s| native_number(s))
            .collect::<Result<Vec<_>>>()?;
        if numeric.iter().any(|v| !v.is_finite())
            || (numeric[0] - bin.frequency_hz).abs() > 1e-12 * scale
        {
            return Err(refuse("nonfinite or different native harmonic grid"));
        }
        for (name, pair) in names.iter().zip(numeric[1..].as_chunks::<2>().0) {
            columns
                .get_mut(name)
                .expect("declared column")
                .push(FourierValue {
                    re: pair[0],
                    im: pair[1],
                });
        }
    }
    for column in columns.values() {
        for (left, right) in column.iter().zip(column.iter().rev()) {
            let a = left.complex();
            let b = right.complex().conj();
            if (a - b).norm() > 1e-12 + 1e-9 * a.norm().max(b.norm()) {
                return Err(refuse("real-waveform conjugate symmetry required"));
            }
        }
    }
    Ok(HbSpectrum {
        bins: grid,
        coefficients: columns,
        convention: "x(t)=sum_k c_k exp(+j omega_k t); positive harmonic peak phasor=2c_k".into(),
    })
}

/// Convergence provenance is distinct from waveform parsing and device physics.
/// Exactly the three known Xyce ignored SOA ratings can be retained under an
/// explicit policy; they always report loss of the native SOA monitor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativeDiagnostics {
    pub soa_monitoring_lost: bool,
}
pub fn validate_xyce_log(
    log: &str,
    allow_ignored_npn13g2_ratings: bool,
) -> Result<NativeDiagnostics> {
    if !log.contains("XyceNF Release 7.10.0") || !log.contains("End of Xyce(TM) Simulation") {
        return Err(refuse("exact native identity and completion required"));
    }
    let lines = log.lines().collect::<Vec<_>>();
    let mut reviewed = String::new();
    let mut ignored = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        if allow_ignored_npn13g2_ratings
            && lines[i].trim_start().starts_with("Netlist warning in file")
        {
            let mut block = String::new();
            let mut end = i;
            while end < lines.len() && end < i + 5 {
                block.push_str(lines[end]);
                block.push(' ');
                end += 1;
                if block.contains("parameter ignored.") {
                    break;
                }
            }
            let compact = block.split_whitespace().collect::<Vec<_>>().join(" ");
            let known = ["VBE_MAX", "VBC_MAX", "VCE_MAX"].into_iter().find(|name| {
                let suffix = format!("No model parameter {name} found for model NPN13G2_NX_VBIC of type NPN, parameter ignored.");
                let Some(prefix) = compact.strip_suffix(&suffix) else { return false; };
                let Some((file, line)) = prefix.trim().rsplit_once(" at or near line ") else { return false; };
                let lower = file.to_ascii_lowercase();
                line.parse::<usize>().is_ok()
                    && file.starts_with("Netlist warning in file ")
                    && lower.matches("warning").count() == 1
                    && !["error", "fatal", "ignored"].iter().any(|word| lower.contains(word))
            });
            if let Some(name) = known {
                ignored.push(name);
                i = end;
                continue;
            }
        }
        reviewed.push_str(lines[i]);
        reviewed.push('\n');
        i += 1;
    }
    ignored.sort_unstable();
    if !ignored.is_empty() && ignored != ["VBC_MAX", "VBE_MAX", "VCE_MAX"] {
        return Err(refuse("exact known SOA warning set required"));
    }
    let lower = reviewed.to_ascii_lowercase();
    if [
        "warning",
        "error",
        "failed to converge",
        "simulation aborted",
        "fatal",
        "has exceeded",
    ]
    .iter()
    .any(|word| lower.contains(word))
    {
        return Err(refuse("native diagnostic rejected"));
    }
    Ok(NativeDiagnostics {
        soa_monitoring_lost: !ignored.is_empty(),
    })
}
