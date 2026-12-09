//! Portable, lossless antenna-port histories and read-only frequency evaluation.
//!
//! This is a finite discrete transform, not a new solve or a continuum-accuracy
//! certificate. Voltage keeps the selected port's original sampling and multiply
//! order; current and source keep the half-step clock. No interpolation or FFT
//! bin snapping is used when evaluating a requested frequency.
use crate::{
    application_output,
    observe::{self, Complex64 as C},
};
use rustfft::{FftPlanner, num_complex::Complex};
use serde_json::{Value, json};
use std::{
    fs::{self, OpenOptions},
    io::Write,
    path::Path,
};

pub const SCHEMA: &str = "metaclaw.port-record/1";
pub const SOURCE_FLOOR_DB: f64 = -40.0;
const MAX_HEADER_BYTES: u64 = 16 * 1024 * 1024;
const MAX_SAMPLES: usize = 100_000_000;
const MAX_FFT_SAMPLES: usize = 1 << 24;
const MAX_TRANSFORM_TERMS: usize = 500_000_000;

/// Rows are `[port_voltage_V, port_current_A, source_voltage_V]`, in step order.
#[derive(Clone, Debug)]
pub struct PortRecord {
    pub header: Value,
    pub samples: Vec<[f64; 3]>,
}

fn positive(header: &Value, key: &str) -> Result<f64, String> {
    header[key]
        .as_f64()
        .filter(|v| v.is_finite() && *v > 0.)
        .ok_or_else(|| format!("port record requires positive finite {key}"))
}

fn count(header: &Value) -> Result<usize, String> {
    header["completed_steps"]
        .as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .filter(|n| *n > 0 && *n <= MAX_SAMPLES)
        .ok_or_else(|| "port record has an invalid completed_steps".into())
}

fn validate_header(header: &Value) -> Result<(), String> {
    if header["schema"] != SCHEMA || header["decimation"] != 1 {
        return Err("unsupported port record schema or decimation".into());
    }
    let n = count(header)?;
    let dt = positive(header, "dt_seconds")?;
    if !(dt * n as f64).is_finite() || !(0.5 / dt).is_finite() {
        return Err("port record sample clock is not representable".into());
    }
    if let Some(planned) = header.get("planned_steps")
        && planned.as_u64().is_none_or(|planned| planned < n as u64)
    {
        return Err("port record completed_steps exceeds its planned_steps".into());
    }
    positive(header, "reference_ohm")?;
    positive(&header["mesh"], "maximum_frequency_hz")?;
    match header["voltage_phase"].as_str() {
        Some("half_step") | Some("distributed_integer_step") => (),
        _ => return Err("unsupported port voltage phase convention".into()),
    }
    if header["native_run_id"].as_str().is_none_or(str::is_empty)
        || header["forward_index"].as_u64().is_none()
        || !header["scene_ref"].is_object()
        || !header["candidate"].is_object()
    {
        return Err("port record lacks its native scene and forward identity".into());
    }
    if let Some(f) = header
        .get("valid_only_frequency_hz")
        .filter(|f| !f.is_null())
        && f.as_f64().is_none_or(|f| !f.is_finite() || f <= 0.)
    {
        return Err("port record has an invalid material frequency".into());
    }
    let original = header["original_frequencies_hz"]
        .as_array()
        .filter(|values| !values.is_empty() && values.len() <= 100_000)
        .ok_or("port record lacks its original frequency roster")?;
    if original
        .iter()
        .any(|f| f.as_f64().is_none_or(|f| !f.is_finite() || f <= 0.))
    {
        return Err("port record original frequencies must be positive and finite".into());
    }
    match header["material_scope"].as_str() {
        Some("nondispersive conductivity") if header["valid_only_frequency_hz"].is_null() => (),
        Some("frequency-specific conductivity; not broadband transient loss tangent")
            if original.len() == 1
                && header["valid_only_frequency_hz"].as_f64() == original[0].as_f64() => {}
        _ => return Err("port record material scope and frequency restriction disagree".into()),
    }
    if let Some(band) = header.get("operator_band_hz").filter(|v| !v.is_null()) {
        let band = band
            .as_array()
            .filter(|v| v.len() == 2)
            .ok_or("port record operator band must have two frequencies")?;
        let low = band[0]
            .as_f64()
            .filter(|v| v.is_finite() && *v > 0.)
            .ok_or("port record operator band is invalid")?;
        if band[1].as_f64().is_none_or(|v| !v.is_finite() || v <= low) {
            return Err("port record operator band is invalid".into());
        }
    }
    if let Some(options) = header["numerical_settings"].get("finite_conductor") {
        let expected = crate::surface_copper::SurfaceOptions::from_json(options)
            .map_err(|e| e.to_string())?
            .fit_band_hz;
        if header["operator_band_hz"] != json!(expected) {
            return Err(
                "port record surface-conductor band differs from its operator settings".into(),
            );
        }
    }
    if let Some(binary) = header.get("binary")
        && (binary["type"] != "f64"
            || binary["endianness"] != "little"
            || binary["shape"] != json!([n, 3]))
    {
        return Err("port record binary description does not match its sample layout".into());
    }
    if header
        .get("automatic_duration")
        .is_some_and(|v| !v.is_null() && !v.is_object())
    {
        return Err("port record automatic_duration must be an object or null".into());
    }
    Ok(())
}

impl PortRecord {
    pub fn new(header: Value, samples: Vec<[f64; 3]>) -> Result<Self, String> {
        validate_header(&header)?;
        if samples.len() != count(&header)? || samples.iter().flatten().any(|v| !v.is_finite()) {
            return Err(
                "port record sample count or finite values disagree with its header".into(),
            );
        }
        Ok(Self { header, samples })
    }

    /// Decode explicit little-endian f64 values without alignment or host-endian
    /// assumptions. The caller can safely obtain the two files under its own
    /// workspace/path policy before passing their bytes here.
    pub fn from_bytes(header: Value, bytes: &[u8]) -> Result<Self, String> {
        validate_header(&header)?;
        let n = count(&header)?;
        let expected = n.checked_mul(24).ok_or("port record byte count overflow")?;
        if bytes.len() != expected {
            return Err("port record binary length disagrees with completed_steps".into());
        }
        let samples = bytes
            .as_chunks::<24>()
            .0
            .iter()
            .map(|row| {
                std::array::from_fn(|i| {
                    f64::from_le_bytes(row[i * 8..i * 8 + 8].try_into().expect("exact f64 chunk"))
                })
            })
            .collect();
        Self::new(header, samples)
    }

    /// Read a header and its explicitly named sibling data file. Runtime callers
    /// additionally enforce their owned-output/no-link policy before decoding.
    pub fn load(header_path: &Path) -> Result<Self, String> {
        let metadata = fs::metadata(header_path).map_err(|e| e.to_string())?;
        if metadata.len() > MAX_HEADER_BYTES {
            return Err("port record header exceeds 16 MiB".into());
        }
        let header: Value =
            serde_json::from_slice(&fs::read(header_path).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
        validate_header(&header)?;
        let name = header["data_file"]
            .as_str()
            .ok_or("port record lacks data_file")?;
        if name.is_empty() || name == "." || name == ".." || name.contains(['/', '\\', ':']) {
            return Err("port record data_file must be a sibling filename".into());
        }
        let data_path = header_path.with_file_name(name);
        let expected = count(&header)?
            .checked_mul(24)
            .ok_or("port record byte count overflow")?;
        if fs::metadata(&data_path).map_err(|e| e.to_string())?.len() != expected as u64 {
            return Err("port record binary length disagrees with completed_steps".into());
        }
        Self::from_bytes(header, &fs::read(data_path).map_err(|e| e.to_string())?)
    }

    /// Create both files without replacing an existing result. The returned
    /// header includes the sibling binary filename used on disk.
    pub fn save(&self, header_path: &Path) -> Result<Value, String> {
        validate_header(&self.header)?;
        if self.samples.len() != count(&self.header)?
            || self.samples.iter().flatten().any(|v| !v.is_finite())
        {
            return Err("port record samples changed after admission".into());
        }
        let stem = header_path
            .file_stem()
            .and_then(|s| s.to_str())
            .ok_or("port record filename is not UTF-8")?;
        let data_name = format!("{stem}.f64le");
        let data_path = header_path.with_file_name(&data_name);
        let mut header = self.header.clone();
        header["data_file"] = json!(data_name);
        header["binary"] = json!({"type":"f64", "endianness":"little", "shape":[self.samples.len(),3], "columns":["port_voltage_v","port_current_a","source_voltage_v"]});
        let text = serde_json::to_vec_pretty(&header).map_err(|e| e.to_string())?;
        let mut data = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&data_path)
            .map_err(|e| e.to_string())?;
        let written = (|| -> std::io::Result<()> {
            let mut buffer = Vec::with_capacity(64 * 1024);
            for row in &self.samples {
                for value in row {
                    buffer.extend_from_slice(&value.to_le_bytes());
                }
                if buffer.len() >= 64 * 1024 {
                    data.write_all(&buffer)?;
                    buffer.clear();
                }
            }
            data.write_all(&buffer)?;
            data.sync_all()
        })();
        drop(data);
        if let Err(e) = written {
            let _ = fs::remove_file(&data_path);
            return Err(e.to_string());
        }
        let result = (|| -> std::io::Result<()> {
            let mut out = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(header_path)?;
            out.write_all(&text)?;
            out.sync_all()
        })();
        if let Err(e) = result {
            let _ = fs::remove_file(&data_path);
            return Err(e.to_string());
        }
        Ok(header)
    }

    /// Prepare the source-spectrum reference once and reuse it for evaluations.
    pub fn prepare(&self) -> Result<PreparedResample<'_>, String> {
        validate_header(&self.header)?;
        if self.samples.len() != count(&self.header)?
            || self.samples.iter().flatten().any(|v| !v.is_finite())
        {
            return Err("port record samples changed after admission".into());
        }
        let dt = positive(&self.header, "dt_seconds")?;
        let (peak_frequency, peak, peak_upper_bound) = source_peak(&self.samples, dt)?;
        Ok(PreparedResample {
            record: self,
            peak_frequency,
            peak,
            peak_upper_bound,
        })
    }

    pub fn resample(&self, frequencies_hz: &[f64]) -> Result<Value, String> {
        self.prepare()?.evaluate(frequencies_hz)
    }
}

/// Exact finite sums in the same operation order as `harp_rust_observe`.
pub fn transform(
    samples: &[[f64; 3]],
    dt: f64,
    frequency_hz: f64,
    distributed: bool,
) -> Result<[C; 3], String> {
    if !dt.is_finite()
        || dt <= 0.
        || !frequency_hz.is_finite()
        || frequency_hz < 0.
        || samples.iter().flatten().any(|v| !v.is_finite())
    {
        return Err(
            "finite port samples, nonnegative frequency and positive dt are required".into(),
        );
    }
    transform_validated(samples, dt, frequency_hz, distributed)
}

// The public entrypoint validates arbitrary slices; prepared re-sweeps already
// hold an immutable borrow of an admitted record and validate each frequency.
fn transform_validated(
    samples: &[[f64; 3]],
    dt: f64,
    frequency_hz: f64,
    distributed: bool,
) -> Result<[C; 3], String> {
    let mut sum = [C::default(); 3];
    for (step, row) in samples.iter().enumerate() {
        let angle = observe::phase_angle(frequency_hz, step, dt, true);
        let phase = C {
            re: angle.cos(),
            im: angle.sin(),
        };
        let scaled = C {
            re: phase.re * dt,
            im: phase.im * dt,
        };
        if distributed {
            let angle_v = angle - core::f64::consts::PI * frequency_hz * dt;
            observe::accumulate_surface(
                &mut sum[0],
                row[0],
                C {
                    re: angle_v.cos(),
                    im: angle_v.sin(),
                },
                dt,
            );
        } else {
            observe::accumulate(&mut sum[0], row[0], scaled);
        }
        observe::accumulate(&mut sum[1], row[1], scaled);
        observe::accumulate(&mut sum[2], row[2], scaled);
    }
    if sum.iter().any(|v| !v.re.is_finite() || !v.im.is_finite()) {
        return Err("port transform overflow".into());
    }
    Ok(sum)
}

fn source_magnitude(samples: &[[f64; 3]], dt: f64, f: f64) -> f64 {
    let mut re = 0.;
    let mut im = 0.;
    for (step, row) in samples.iter().enumerate() {
        let angle = observe::phase_angle(f, step, dt, true);
        re += row[2] * (angle.cos() * dt);
        im += row[2] * (angle.sin() * dt);
    }
    re.hypot(im)
}

/// Locate the actual retained source's positive-frequency peak, including DC
/// and Nyquist. Padding locates the lobe; direct sums refine its maximum. Only
/// exact zero tails are omitted. Requested transforms still use every sample.
fn source_peak(samples: &[[f64; 3]], dt: f64) -> Result<(f64, f64, f64), String> {
    let end = samples
        .iter()
        .rposition(|v| v[2] != 0.)
        .map(|i| i + 1)
        .ok_or("port record has a zero source spectrum")?;
    let start = samples[..end]
        .iter()
        .position(|v| v[2] != 0.)
        .expect("nonzero source");
    let source = &samples[start..end];
    let nfft = source
        .len()
        .checked_mul(8)
        .and_then(|n| n.checked_next_power_of_two())
        .filter(|n| *n <= MAX_FFT_SAMPLES)
        .ok_or("port source peak search exceeds its 2^24-point admission")?
        .max(256);
    let mut input = vec![Complex::new(0., 0.); nfft];
    let scale = source.iter().map(|row| row[2].abs()).fold(0_f64, f64::max);
    for (slot, row) in input.iter_mut().zip(source) {
        slot.re = row[2] / scale;
    }
    FftPlanner::<f64>::new()
        .plan_fft_forward(nfft)
        .process(&mut input);
    let index = (0..=nfft / 2)
        .max_by(|&a, &b| input[a].norm_sqr().total_cmp(&input[b].norm_sqr()))
        .ok_or("port source peak search is empty")?;
    let spacing = 1. / (nfft as f64 * dt);
    // For the phase-centered Fourier polynomial, |S''(f)| <= M2. Linear
    // interpolation between adjacent FFT bins differs by at most
    // M2 * spacing^2 / 8; its modulus is at most the larger endpoint modulus.
    // Thus the bound covers all positive frequencies, including other lobes.
    // Centering at the absolute-amplitude centroid changes no modulus and
    // minimizes M2. The roundoff allowance below is conservative engineering
    // margin, not an interval-arithmetic certificate for the FFT library.
    let weights = source.iter().map(|row| row[2].abs() / scale).sum::<f64>();
    let center = source
        .iter()
        .enumerate()
        .map(|(i, row)| i as f64 * (row[2].abs() / scale))
        .sum::<f64>()
        / weights;
    let l1 = source.iter().map(|row| row[2].abs() * dt).sum::<f64>();
    let moment2 = source
        .iter()
        .enumerate()
        .map(|(i, row)| {
            let time = (i as f64 - center) * dt;
            row[2].abs() * dt * time * time
        })
        .sum::<f64>();
    let second_derivative_bound = core::f64::consts::TAU.powi(2) * moment2;
    let grid_peak = input[index].norm() * scale * dt;
    let roundoff_allowance = 64. * f64::EPSILON * (nfft as f64).log2() * l1;
    let peak_upper_bound =
        (grid_peak + second_derivative_bound * spacing * spacing / 8. + roundoff_allowance)
            * (1. + 4. * source.len() as f64 * f64::EPSILON);
    let nyquist = 0.5 / dt;
    let mut lo = ((index as f64 - 1.) * spacing).max(0.);
    let mut hi = ((index as f64 + 1.) * spacing).min(nyquist);
    let ratio = (5_f64.sqrt() - 1.) / 2.;
    let mut a = hi - ratio * (hi - lo);
    let mut b = lo + ratio * (hi - lo);
    let mut fa = source_magnitude(source, dt, a);
    let mut fb = source_magnitude(source, dt, b);
    for _ in 0..64 {
        if fa < fb {
            lo = a;
            a = b;
            fa = fb;
            b = lo + ratio * (hi - lo);
            fb = source_magnitude(source, dt, b);
        } else {
            hi = b;
            b = a;
            fb = fa;
            a = hi - ratio * (hi - lo);
            fa = source_magnitude(source, dt, a);
        }
    }
    let mut best = (a, fa);
    for f in [b, index as f64 * spacing, 0., nyquist] {
        let value = source_magnitude(source, dt, f);
        if value > best.1 {
            best = (f, value);
        }
    }
    if !best.1.is_finite()
        || best.1 <= 0.
        || !peak_upper_bound.is_finite()
        || peak_upper_bound < best.1
    {
        return Err("port record has an invalid source spectrum".into());
    }
    Ok((best.0, best.1, peak_upper_bound))
}

pub struct PreparedResample<'a> {
    record: &'a PortRecord,
    peak_frequency: f64,
    peak: f64,
    peak_upper_bound: f64,
}

impl PreparedResample<'_> {
    pub fn evaluate(&self, frequencies_hz: &[f64]) -> Result<Value, String> {
        if frequencies_hz.is_empty() || frequencies_hz.len() > 100_000 {
            return Err("re-sweep requires between 1 and 100000 frequencies".into());
        }
        if frequencies_hz
            .len()
            .checked_mul(self.record.samples.len())
            .is_none_or(|terms| terms > MAX_TRANSFORM_TERMS)
        {
            return Err("re-sweep exceeds the 500000000 sample-frequency operation budget".into());
        }
        let header = &self.record.header;
        let dt = positive(header, "dt_seconds")?;
        let z0 = positive(header, "reference_ohm")?;
        let mesh_limit = positive(&header["mesh"], "maximum_frequency_hz")?;
        let sampling_limit = 0.125 / dt;
        let distributed = header["voltage_phase"] == "distributed_integer_step";
        let only = header["valid_only_frequency_hz"].as_f64();
        let operator_band = header["operator_band_hz"].as_array();
        let automatic = header.get("automatic_duration").filter(|v| !v.is_null());
        let mut rows = Vec::with_capacity(frequencies_hz.len());
        let mut s11 = Vec::with_capacity(frequencies_hz.len());
        let mut impedance = Vec::with_capacity(frequencies_hz.len());
        let original = header["original_frequencies_hz"].as_array();
        for &f in frequencies_hz {
            let mut row =
                json!({"frequency_hz":f,"status":"refused","s11":null,"impedance_ohm":null});
            let reason = if !f.is_finite() || f <= 0. {
                Some("frequency must be positive and finite".to_owned())
            } else if only.is_some_and(|only| only.to_bits() != f.to_bits()) {
                Some(format!(
                    "this record is valid only at {} Hz",
                    only.expect("present frequency")
                ))
            } else if f > sampling_limit {
                Some("frequency exceeds one quarter of the record Nyquist frequency".into())
            } else if f > mesh_limit {
                Some("frequency exceeds the retained mesh cells-per-wavelength limit".into())
            } else if operator_band.is_some_and(|band| {
                f < band[0].as_f64().expect("validated lower band")
                    || f > band[1].as_f64().expect("validated upper band")
            }) {
                Some("frequency is outside the retained surface-conductor fit band".into())
            } else if automatic.is_some_and(|a| a["failed"] == true || a["converged"] != true) {
                Some("the retained automatic-duration truncation indicator did not converge".into())
            } else {
                None
            };
            if let Some(reason) = reason {
                row["reason"] = json!(reason);
            } else {
                let spectrum = transform_validated(&self.record.samples, dt, f, distributed)?;
                let magnitude = spectrum[2].re.hypot(spectrum[2].im);
                let ratio = magnitude / self.peak_upper_bound;
                row["source_relative_magnitude"] = json!(ratio);
                row["source_relative_to_located_peak"] = json!(magnitude / self.peak);
                row["source_level_db"] = if ratio > 0. {
                    json!(20. * ratio.log10())
                } else {
                    Value::Null
                };
                if ratio < 10_f64.powf(SOURCE_FLOOR_DB / 20.) {
                    row["reason"] =
                        json!("source spectrum does not meet the conservative -40 dB peak bound");
                } else {
                    match application_output::rf(spectrum[0], spectrum[1], spectrum[2], z0) {
                        Err(reason) => row["reason"] = json!(reason),
                        Ok(rf) => {
                            row["status"] = json!("accepted");
                            row["s11"] = json!([rf.s11.re, rf.s11.im]);
                            row["impedance_ohm"] = json!([rf.zin.re, rf.zin.im]);
                            let original_frequency =
                                original.is_some_and(|fs| fs.iter().any(|v| v.as_f64() == Some(f)));
                            row["checks"] = json!({
                                "source_law_relative_residual":rf.source_law_relative_residual,
                                "source_spectrum_valid":true,
                                "mesh_sampling_valid":true,
                                "record_sampling_valid":true,
                                "automatic_duration":automatic,
                                "truncation_indicator":if automatic.is_none(){"not_measured"}else if original_frequency{"retained_original_frequency"}else{"retained_run_only_new_frequency_not_checked"},
                                "accuracy_qualified":false
                            });
                        }
                    }
                }
            }
            s11.push(row["s11"].clone());
            impedance.push(row["impedance_ohm"].clone());
            rows.push(row);
        }
        Ok(json!({
            "schema":"metaclaw.port-resweep/1", "native_run_id":header["native_run_id"],
            "scene_ref":header["scene_ref"], "candidate":header["candidate"], "forward_index":header["forward_index"],
            "frequencies_hz":frequencies_hz,"reference_ohm":z0,"s11":s11,"impedance_ohm":impedance,"samples":rows,
            "source_spectrum":{"minimum_level_db":SOURCE_FLOOR_DB,"located_peak_frequency_hz":self.peak_frequency,"located_peak_magnitude_v_s":self.peak,"peak_upper_bound_v_s":self.peak_upper_bound,"peak_method":"8x zero-padded FFT plus global second-derivative bound and 64 direct-sum peak refinements","admission_reference":"conservative global peak upper bound including floating-point roundoff allowance"},
            "mesh":header["mesh"],"record_sampling_maximum_frequency_hz":sampling_limit,"automatic_duration":automatic,
            "effective_cpml":header["effective_cpml"],
            "cpml_scope":"retained original-frequency admission; not requalified for the new frequency roster",
            "operator_band_hz":header["operator_band_hz"],
            "fresh_solve_performed":false,"accuracy_qualified":false,
            "scope":"finite retained-time transform; no new field, mesh, horizon or independent physical qualification"
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header(n: usize, dt: f64) -> Value {
        json!({"schema":SCHEMA,"completed_steps":n,"decimation":1,"dt_seconds":dt,
            "reference_ohm":50.,"voltage_phase":"half_step","forward_index":0,
            "native_run_id":"synthetic-f0000","scene_ref":{"id":"synthetic","revision":1},"candidate":{},
            "material_scope":"nondispersive conductivity",
            "mesh":{"maximum_frequency_hz":1e9},"original_frequencies_hz":[13.]})
    }

    // Closed-form finite geometric series, independent of the sample sum.
    fn exponential_sum(n: usize, dt: f64, decay: f64, angular: f64) -> Complex<f64> {
        let exponent = Complex::new(-decay * dt, angular * dt);
        let ratio = exponent.exp();
        (Complex::new(1., 0.) - (exponent * n as f64).exp()) / (Complex::new(1., 0.) - ratio)
    }

    #[test]
    fn damped_sinusoid_matches_analytic_finite_transform() {
        let (n, dt, decay, carrier) = (8192, 0.00025, 3.75, 13.);
        let samples: Vec<_> = (0..n)
            .map(|i| {
                let time = i as f64 * dt;
                let value = (-decay * time).exp() * (core::f64::consts::TAU * carrier * time).cos();
                [75. * value, value, 125. * value]
            })
            .collect();
        let mut maximum = 0_f64;
        for frequency in [0., 0.7, 4.2, 12.5, 13., 19.3, 100.] {
            let angular = core::f64::consts::TAU * frequency;
            let analytic =
                (exponential_sum(n, dt, decay, core::f64::consts::TAU * carrier - angular)
                    + exponential_sum(n, dt, decay, -core::f64::consts::TAU * carrier - angular))
                    * 0.5
                    * Complex::from_polar(dt, -angular * 0.5 * dt);
            for distributed in [false, true] {
                let got = transform(&samples, dt, frequency, distributed).unwrap();
                for (slot, scale) in [75., 1., 125.].iter().enumerate() {
                    let clock = if distributed && slot == 0 {
                        Complex::from_polar(1., -angular * 0.5 * dt)
                    } else {
                        Complex::new(1., 0.)
                    };
                    maximum = maximum.max(
                        (Complex::new(got[slot].re, got[slot].im) - analytic * scale * clock)
                            .norm(),
                    );
                }
            }
        }
        eprintln!("damped_sinusoid maximum absolute transform error={maximum:.17e}");
        assert!(maximum <= 1e-10, "measured error {maximum}");
    }

    #[test]
    fn distributed_voltage_keeps_subtracted_phase_and_multiply_order() {
        let (dt, f) = (0.013, 1.73);
        let samples = vec![[1.2, 0.01, 1.7], [0.2, 0.05, 2.7], [-3., -0.1, -8.]];
        let actual = transform(&samples, dt, f, true).unwrap();
        let mut expected = C::default();
        for (step, row) in samples.iter().enumerate() {
            let phase = observe::phase_angle(f, step, dt, true) - core::f64::consts::PI * f * dt;
            expected.re += row[0] * phase.cos() * dt;
            expected.im += row[0] * phase.sin() * dt;
        }
        assert_eq!(actual[0], expected);
    }

    #[test]
    fn binary_decode_is_lossless_and_rejects_bad_lengths_or_values() {
        let values: Vec<[f64; 3]> = vec![[1., -0., f64::MIN_POSITIVE], [0.5, 2., 3.]];
        let bytes: Vec<_> = values
            .iter()
            .flatten()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let record = PortRecord::from_bytes(header(2, 0.001), &bytes).unwrap();
        assert!(
            record
                .samples
                .iter()
                .flatten()
                .zip(values.iter().flatten())
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        assert!(PortRecord::from_bytes(header(2, 0.001), &bytes[..47]).is_err());
        let mut invalid = bytes;
        invalid[..8].copy_from_slice(&f64::NAN.to_le_bytes());
        assert!(PortRecord::from_bytes(header(2, 0.001), &invalid).is_err());
    }

    #[test]
    fn resweep_checks_each_frequency_and_reuses_prepared_source() {
        let samples: Vec<_> = (0..4096)
            .map(|i| {
                let t = i as f64 * 0.001;
                let value = (-0.5 * ((t - 0.5) / 0.04).powi(2)).exp()
                    * (core::f64::consts::TAU * 13. * t).cos();
                [75. * value, value, 125. * value]
            })
            .collect();
        let mut h = header(samples.len(), 0.001);
        h["mesh"]["maximum_frequency_hz"] = json!(50.);
        let record = PortRecord::new(h, samples).unwrap();
        let prepared = record.prepare().unwrap();
        let result = prepared.evaluate(&[13., 26., 51., 126., -1.]).unwrap();
        assert_eq!(result["samples"][0]["status"], "accepted");
        assert!((result["s11"][0][0].as_f64().unwrap() - 0.2).abs() < 1e-14);
        for index in 1..5 {
            assert_eq!(result["samples"][index]["status"], "refused");
        }
        assert_eq!(
            result["samples"][1]["reason"],
            "source spectrum does not meet the conservative -40 dB peak bound"
        );
        assert!(
            result["samples"][1]["source_relative_magnitude"]
                .as_f64()
                .unwrap()
                < 0.01
        );
        assert!(prepared.peak_upper_bound >= prepared.peak);
        assert!(prepared.peak_upper_bound < prepared.peak * 1.01);
        let mut h = record.header.clone();
        h["valid_only_frequency_hz"] = json!(13.);
        h["material_scope"] =
            json!("frequency-specific conductivity; not broadband transient loss tangent");
        let fixed = PortRecord::new(h, record.samples.clone())
            .unwrap()
            .resample(&[13., 14.])
            .unwrap();
        assert_eq!(
            fixed["samples"][1]["reason"],
            "this record is valid only at 13 Hz"
        );
    }

    #[test]
    fn source_envelope_covers_other_lobes_and_between_bin_frequencies() {
        let samples: Vec<_> = (0..73)
            .map(|i| {
                let value = ((i * 17 % 23) as f64 - 11.) * (1. + (i as f64 * 0.8).cos());
                [value, value, value]
            })
            .collect();
        let (_, located, upper) = source_peak(&samples, 0.01).unwrap();
        assert!(upper >= located);
        for i in 0..4097 {
            let frequency = 50. * i as f64 / 4096.;
            assert!(source_magnitude(&samples, 0.01, frequency) <= upper);
        }
    }

    #[test]
    fn malformed_or_mutated_record_and_unconverged_duration_fail_closed() {
        let samples = vec![[75., 1., 125.]; 4];
        let mut h = header(4, 0.01);
        h["planned_steps"] = json!(3);
        assert!(PortRecord::new(h, samples.clone()).is_err());
        let mut h = header(4, 0.01);
        h["material_scope"] =
            json!("frequency-specific conductivity; not broadband transient loss tangent");
        assert!(PortRecord::new(h, samples.clone()).is_err());
        let mut h = header(4, 0.01);
        h["binary"] = json!({"type":"f64","endianness":"big","shape":[4,3]});
        assert!(PortRecord::new(h, samples.clone()).is_err());
        let mut record = PortRecord::new(header(4, 0.01), samples).unwrap();
        record.header["completed_steps"] = json!(3);
        assert!(record.prepare().is_err());
        record.header["completed_steps"] = json!(4);
        record.header["automatic_duration"] = json!({"converged":false,"failed":false});
        let result = record.resample(&[1.]).unwrap();
        assert_eq!(
            result["samples"][0]["reason"],
            "the retained automatic-duration truncation indicator did not converge"
        );
        record.samples[0][0] = f64::NAN;
        assert!(record.prepare().is_err());
    }
}
