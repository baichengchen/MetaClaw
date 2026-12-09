//! Scene-side assembly of independently driven, resistively terminated ports.
//!
//! The executor supplies voltage spectra and the actual sampled Norton drive;
//! this module shares the board route's Fourier and full-basis extraction.
//! It does not impose reciprocity/passivity or infer uncomputed columns.
use crate::{
    observe::Complex64,
    port_models::multiport::{C64, power_waves},
    two_port::{complex_divide, extract_scattering_n, spectra_n},
};
use serde_json::{Value, json};

/// One excitation's midpoint terminal history, step x port x (V, I, Vsource).
#[derive(Clone, Debug)]
pub struct ExcitationHistory {
    pub driven_port: usize,
    pub history: Vec<Vec<[f64; 3]>>,
}

/// One excitation's spectra. The Norton source is nonzero at `driven_port`
/// only; every port's resistor remains present during propagation.
#[derive(Clone, Debug)]
pub struct SpectralColumn {
    pub driven_port: usize,
    /// frequency x port, volts integrated over the midpoint clock.
    pub voltage: Vec<Vec<Complex64>>,
    /// frequency, sampled Thevenin voltage integral / driven resistance.
    pub source_current: Vec<Complex64>,
}

#[derive(Clone, Debug)]
pub struct ResponseColumn {
    pub driven_port: usize,
    /// All arrays except impedance are frequency x port.
    pub incident: Vec<Vec<Complex64>>,
    pub reflected: Vec<Vec<Complex64>>,
    pub current_into: Vec<Vec<Complex64>>,
    pub scattering: Vec<Vec<Complex64>>,
    pub input_impedance_ohm: Vec<Complex64>,
}

#[derive(Clone, Debug)]
pub struct MultiportResponse {
    pub frequencies_hz: Vec<f64>,
    pub reference_ohm: Vec<f64>,
    /// Requested order is retained, including a noncanonical full roster.
    pub columns: Vec<ResponseColumn>,
    /// frequency x response port x driven port, available for a full roster.
    pub scattering: Option<Vec<Vec<Vec<Complex64>>>>,
    pub reciprocity_max: Option<f64>,
    pub largest_singular_value: Option<f64>,
    pub reciprocity_per_frequency: Option<Vec<f64>>,
    pub largest_singular_value_per_frequency: Option<Vec<f64>>,
    pub incident_condition: Option<Vec<f64>>,
    pub power_identity_absolute_error: f64,
}

fn finite(z: Complex64) -> bool {
    z.re.is_finite() && z.im.is_finite()
}

fn nonzero(z: Complex64) -> bool {
    finite(z) && (z.re != 0. || z.im != 0.)
}

fn subtract(a: Complex64, b: Complex64) -> Complex64 {
    Complex64 {
        re: a.re - b.re,
        im: a.im - b.im,
    }
}

fn as_native(z: C64) -> Complex64 {
    Complex64 { re: z.re, im: z.im }
}

/// Convert retained histories using the existing board-route midpoint DFT.
pub fn extract_histories(
    histories: &[ExcitationHistory],
    reference_ohm: &[f64],
    frequencies_hz: &[f64],
    dt_s: f64,
) -> Result<MultiportResponse, String> {
    if !dt_s.is_finite() || dt_s <= 0. {
        return Err("Scene multiport extraction requires a positive finite timestep.".into());
    }
    let n = reference_ohm.len();
    let mut columns = Vec::with_capacity(histories.len());
    for history in histories {
        if history.driven_port >= n
            || history.history.is_empty()
            || history
                .history
                .iter()
                .any(|row| row.len() != n || row.iter().flatten().any(|x| !x.is_finite()))
        {
            return Err(
                "Scene multiport extraction requires complete finite terminal histories.".into(),
            );
        }
        let (voltage, source_current) = spectra_n(
            &history.history,
            history.driven_port,
            frequencies_hz,
            dt_s,
            reference_ohm[history.driven_port],
        );
        columns.push(SpectralColumn {
            driven_port: history.driven_port,
            voltage,
            source_current,
        });
    }
    extract_spectra(&columns, reference_ohm, frequencies_hz)
}

/// Extract selected columns. A partial excitation roster returns only those
/// columns and waves; its absent S columns and matrix diagnostics stay absent.
pub fn extract_spectra(
    spectra: &[SpectralColumn],
    reference_ohm: &[f64],
    frequencies_hz: &[f64],
) -> Result<MultiportResponse, String> {
    let n = reference_ohm.len();
    let nf = frequencies_hz.len();
    if n == 0
        || nf == 0
        || spectra.is_empty()
        || reference_ohm.iter().any(|r| !r.is_finite() || *r <= 0.)
        || frequencies_hz.iter().any(|f| !f.is_finite() || *f <= 0.)
    {
        return Err(
            "Scene multiport extraction requires positive finite references and frequencies."
                .into(),
        );
    }
    let mut seen = vec![false; n];
    for column in spectra {
        if column.driven_port >= n || seen[column.driven_port] {
            return Err(
                "Scene multiport extraction requires unique in-range excitation columns.".into(),
            );
        }
        seen[column.driven_port] = true;
        if column.voltage.len() != nf
            || column.source_current.len() != nf
            || column
                .voltage
                .iter()
                .any(|row| row.len() != n || row.iter().any(|z| !finite(*z)))
            || column.source_current.iter().any(|z| !nonzero(*z))
        {
            return Err(
                "Scene multiport extraction requires complete finite spectra and nonzero drives."
                    .into(),
            );
        }
    }
    let mut out = MultiportResponse {
        frequencies_hz: frequencies_hz.to_vec(),
        reference_ohm: reference_ohm.to_vec(),
        columns: Vec::with_capacity(spectra.len()),
        scattering: None,
        reciprocity_max: None,
        largest_singular_value: None,
        reciprocity_per_frequency: None,
        largest_singular_value_per_frequency: None,
        incident_condition: None,
        power_identity_absolute_error: 0.,
    };
    for spectrum in spectra {
        let driven = spectrum.driven_port;
        let mut column = ResponseColumn {
            driven_port: driven,
            incident: Vec::with_capacity(nf),
            reflected: Vec::with_capacity(nf),
            current_into: Vec::with_capacity(nf),
            scattering: Vec::with_capacity(nf),
            input_impedance_ohm: Vec::with_capacity(nf),
        };
        for f in 0..nf {
            let voltage = &spectrum.voltage[f];
            let current: Vec<_> = voltage
                .iter()
                .enumerate()
                .map(|(p, &v)| {
                    let source = if p == driven {
                        spectrum.source_current[f]
                    } else {
                        Complex64::default()
                    };
                    subtract(
                        source,
                        complex_divide(
                            v,
                            Complex64 {
                                re: reference_ohm[p],
                                im: 0.,
                            },
                        ),
                    )
                })
                .collect();
            let native_v: Vec<_> = voltage.iter().map(|z| C64::new(z.re, z.im)).collect();
            let native_i: Vec<_> = current.iter().map(|z| C64::new(z.re, z.im)).collect();
            let (a, b) = power_waves(&native_v, &native_i, n, reference_ohm).map_err(|e| {
                format!(
                    "Scene multiport power-wave extraction failed: {}.",
                    e.message
                )
            })?;
            let a: Vec<_> = a.into_iter().map(as_native).collect();
            let b: Vec<_> = b.into_iter().map(as_native).collect();
            if !nonzero(a[driven]) || !nonzero(current[driven]) {
                return Err(
                    "Scene multiport drive or input current is zero at a requested frequency."
                        .into(),
                );
            }
            let s: Vec<_> = b.iter().map(|&z| complex_divide(z, a[driven])).collect();
            let impedance = complex_divide(voltage[driven], current[driven]);
            if s.iter().any(|z| !finite(*z)) || !finite(impedance) {
                return Err("Scene multiport normalization produced nonfinite values.".into());
            }
            for p in 0..n {
                let power =
                    a[p].re * a[p].re + a[p].im * a[p].im - b[p].re * b[p].re - b[p].im * b[p].im;
                let accepted = voltage[p].re * current[p].re + voltage[p].im * current[p].im;
                out.power_identity_absolute_error = out
                    .power_identity_absolute_error
                    .max((power - accepted).abs());
            }
            column.incident.push(a);
            column.reflected.push(b);
            column.current_into.push(current);
            column.scattering.push(s);
            column.input_impedance_ohm.push(impedance);
        }
        out.columns.push(column);
    }
    if spectra.len() == n {
        let s = if n == 1 {
            out.incident_condition = Some(vec![1.; nf]);
            out.columns[0]
                .scattering
                .iter()
                .map(|row| vec![row.clone()])
                .collect()
        } else {
            let mut voltage = vec![vec![vec![Complex64::default(); n]; n]; nf];
            let mut source = voltage.clone();
            for spectrum in spectra {
                for f in 0..nf {
                    for (p, row) in voltage[f].iter_mut().enumerate() {
                        row[spectrum.driven_port] = spectrum.voltage[f][p];
                    }
                    source[f][spectrum.driven_port][spectrum.driven_port] =
                        spectrum.source_current[f];
                }
            }
            let full = extract_scattering_n(&voltage, &source, reference_ohm, 1e12)
                .map_err(|e| format!("Scene multiport full-basis extraction failed: {e:?}."))?;
            out.incident_condition = Some(full.incident_condition);
            out.power_identity_absolute_error = out
                .power_identity_absolute_error
                .max(full.power_identity_absolute_error);
            for column in &mut out.columns {
                for f in 0..nf {
                    for p in 0..n {
                        column.incident[f][p] = full.incident[f][p][column.driven_port];
                        column.reflected[f][p] = full.reflected[f][p][column.driven_port];
                        column.current_into[f][p] = full.current_into[f][p][column.driven_port];
                        column.scattering[f][p] = full.s[f][p][column.driven_port];
                    }
                }
            }
            full.s
        };
        let mut reciprocal = Vec::with_capacity(nf);
        let mut passive = Vec::with_capacity(nf);
        for matrix in &s {
            let mut defect: f64 = 0.;
            for (i, row) in matrix[..n].iter().enumerate() {
                for (j, &value) in row[..n].iter().enumerate() {
                    let d = subtract(value, matrix[j][i]);
                    defect = defect.max(d.re.hypot(d.im));
                }
            }
            let native =
                nalgebra::DMatrix::from_fn(n, n, |i, j| C64::new(matrix[i][j].re, matrix[i][j].im));
            reciprocal.push(defect);
            passive.push(native.singular_values().iter().copied().fold(0., f64::max));
        }
        if s.iter().flatten().flatten().any(|z| !finite(*z))
            || passive.iter().any(|x| !x.is_finite())
        {
            return Err("Scene multiport matrix diagnostics produced nonfinite values.".into());
        }
        out.reciprocity_max = Some(reciprocal.iter().copied().fold(0., f64::max));
        out.largest_singular_value = Some(passive.iter().copied().fold(0., f64::max));
        out.reciprocity_per_frequency = Some(reciprocal);
        out.largest_singular_value_per_frequency = Some(passive);
        out.scattering = Some(s);
    }
    Ok(out)
}

fn pairs(values: &[Vec<Complex64>]) -> Value {
    json!(
        values
            .iter()
            .map(|row| row.iter().map(|z| [z.re, z.im]).collect::<Vec<_>>())
            .collect::<Vec<_>>()
    )
}

impl MultiportResponse {
    /// Additive network-ready payload; missing columns are explicit `null`.
    pub fn to_json(&self) -> Value {
        let columns: Vec<_> = self.columns.iter().map(|column| json!({
            "driven_port": column.driven_port,
            "a": pairs(&column.incident), "b": pairs(&column.reflected),
            "current_into": pairs(&column.current_into), "s": pairs(&column.scattering),
            "input_impedance_ohm": column.input_impedance_ohm.iter().map(|z| [z.re, z.im]).collect::<Vec<_>>(),
        })).collect();
        json!({
            "schema": "metahz.harp.scene-multiport/1", "port_count": self.reference_ohm.len(),
            "frequencies_hz": self.frequencies_hz, "reference_ohm": self.reference_ohm,
            "excitation_columns": self.columns.iter().map(|column| column.driven_port).collect::<Vec<_>>(),
            "columns": columns,
            "s": self.scattering.as_ref().map(|matrices| matrices.iter().map(|m| pairs(m)).collect::<Vec<_>>()),
            "complete_matrix": self.scattering.is_some(),
            "reciprocity_max_abs": self.reciprocity_max,
            "largest_singular_value": self.largest_singular_value,
            "reciprocity_per_frequency": self.reciprocity_per_frequency,
            "largest_singular_value_per_frequency": self.largest_singular_value_per_frequency,
            "incident_condition": self.incident_condition,
            "power_identity_absolute_error": self.power_identity_absolute_error,
            "normalization": "RMS power waves; current enters passive network; exp(-i omega t)",
        })
    }
}
