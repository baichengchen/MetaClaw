//! Exact-frequency composition of measured/simulated passive S samples with RLC.
//! Samples have no inferred DC, time-domain, interpolation or physical authority.
use crate::{
    DaeModel, Error, Result,
    hb::Fourier,
    network::{Element, Network},
    numerics::NewtonOptions,
    scattering::{FrequencyPoint, Port, Report},
};
use nalgebra::{DMatrix, SymmetricEigen};
use num_complex::Complex64 as Z;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

pub const PASSIVITY_TOLERANCE: f64 = 1e-9;
pub const EXTERNAL_MAXIMUM_CONDITION: f64 = 1e6;
const MAX_PORTS: usize = 8;
const MAX_BLOCKS: usize = 8;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
pub enum Source {
    #[serde(rename = "em_simulation")]
    EmSimulation {
        job_id: String,
        native_run_id: String,
        candidate_id: String,
        scene_id: String,
        scene_revision: u64,
        solver: String,
        geometry_artifact: String,
        network_artifact: String,
        limitations: Vec<String>,
    },
    #[serde(rename = "touchstone_file")]
    TouchstoneFile {
        source_name: String,
        source_format: String,
        port_count: usize,
        frequency_samples: usize,
        wave_convention_declaration: String,
        limitations: Vec<String>,
    },
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Terminals {
    pub positive: Option<usize>,
    pub negative: Option<usize>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sample {
    pub frequency_hz: f64,
    /// Output-port-major complete S matrix.
    pub s: Vec<Fourier>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SampledNetwork {
    pub id: String,
    pub source: Source,
    pub port_names: Vec<String>,
    pub terminals: Vec<Terminals>,
    pub reference_ohms: Vec<f64>,
    pub wave_convention: String,
    pub samples: Vec<Sample>,
}
fn text(value: &str, limit: usize) -> bool {
    !value.trim().is_empty() && value.len() <= limit && !value.chars().any(char::is_control)
}
impl Source {
    fn valid(&self, ports: usize, samples: usize) -> bool {
        let (identity_valid, limitations) = match self {
            Self::EmSimulation {
                job_id,
                native_run_id,
                candidate_id,
                scene_id,
                solver,
                geometry_artifact,
                network_artifact,
                limitations,
                ..
            } => (
                [
                    job_id,
                    native_run_id,
                    candidate_id,
                    scene_id,
                    solver,
                    geometry_artifact,
                    network_artifact,
                ]
                .iter()
                .all(|s| text(s, 4096)),
                limitations,
            ),
            Self::TouchstoneFile {
                source_name,
                source_format,
                port_count,
                frequency_samples,
                wave_convention_declaration,
                limitations,
            } => (
                text(source_name, 800)
                    && matches!(source_format.as_str(), "1.0" | "2.0")
                    && ports <= MAX_PORTS
                    && *port_count == ports
                    && *frequency_samples == samples
                    && wave_convention_declaration == "user-declared:power-rms:+jwt"
                    && !limitations.is_empty(),
                limitations,
            ),
        };
        identity_valid && limitations.len() <= 128 && limitations.iter().all(|s| text(s, 4096))
    }
}
fn pair(pair: &Terminals, nodes: usize) -> Result<()> {
    if pair.positive == pair.negative
        || pair
            .positive
            .into_iter()
            .chain(pair.negative)
            .any(|n| n >= nodes)
    {
        return Err(Error::InvalidInput("sampled network terminal pair".into()));
    }
    Ok(())
}
impl SampledNetwork {
    fn validate(&self, nodes: usize) -> Result<Vec<Vec<Z>>> {
        let ports = self.port_names.len();
        let source = &self.source;
        if !text(&self.id, 64)
            || !source.valid(ports, self.samples.len())
            || ports == 0
            || ports > MAX_PORTS
            || self.terminals.len() != ports
            || self.reference_ohms.len() != ports
            || self.port_names.iter().any(|s| !text(s, 64))
            || self.port_names.iter().collect::<BTreeSet<_>>().len() != ports
            || self
                .reference_ohms
                .iter()
                .any(|r| !r.is_finite() || !(1e-9..=1e12).contains(r))
            || self.wave_convention != "power-rms:+jwt"
            || self.samples.is_empty()
            || self.samples.len() > 256
        {
            return Err(Error::InvalidInput(
                "complete bounded sampled network source, ports and convention required".into(),
            ));
        }
        for terminal in &self.terminals {
            pair(terminal, nodes)?;
        }
        let mut previous = 0.;
        self.samples.iter().map(|sample| {
            if !sample.frequency_hz.is_finite() || sample.frequency_hz <= previous || sample.s.len() != ports * ports {
                return Err(Error::InvalidInput("strictly increasing positive sampled frequencies and full matrices required".into()));
            }
            previous = sample.frequency_hz;
            if sample.s.iter().any(|s| !s.re.is_finite() || !s.im.is_finite() || s.re.hypot(s.im) > 1. + PASSIVITY_TOLERANCE) {
                return Err(Error::InvalidInput("nonfinite or active sampled S entry".into()));
            }
            let s: Vec<Z> = sample.s.iter().map(|s| Z::new(s.re, s.im)).collect();
            if matches!(source, Source::TouchstoneFile { .. }) {
                let denominator = DMatrix::<Z>::identity(ports, ports) + DMatrix::from_row_slice(ports, ports, &s);
                let singular = denominator.svd(false, false).singular_values;
                if singular.min() <= 0. || singular.max() / singular.min() > EXTERNAL_MAXIMUM_CONDITION {
                    return Err(Error::InvalidInput("imported S matrix is too ill-conditioned for exact sampled admittance conversion".into()));
                }
            }
            let y = crate::coupling::scattering_to_admittance(&s, &self.reference_ohms)?;
            let matrix = DMatrix::from_row_slice(ports, ports, &y);
            let hermitian = (&matrix + matrix.adjoint()) * Z::new(0.5, 0.);
            let scale = matrix.norm().max(1e-12);
            let minimum = SymmetricEigen::new(hermitian).eigenvalues.min();
            if !minimum.is_finite() || minimum < -PASSIVITY_TOLERANCE * scale {
                return Err(Error::InvalidInput("negative sampled network loss".into()));
            }
            Ok(y)
        }).collect()
    }
}

/// RLC is linear, so its zero-state derivative is exact and requires no DC solve.
/// Empty core networks are useful for an unmodified imported antenna baseline.
#[allow(clippy::too_many_arguments)]
pub fn analyze(
    network: &Network,
    state_scales: &[f64],
    equation_scales: &[f64],
    ports: &[Port],
    frequencies: &[f64],
    blocks: &[SampledNetwork],
    options: &NewtonOptions,
) -> Result<Report> {
    options.validate()?;
    if network.node_count == 0
        || network.node_count > 64
        || network.elements.len() > 1024
        || network.elements.iter().any(|e| {
            !matches!(
                e,
                Element::Resistor { .. }
                    | Element::Capacitor { .. }
                    | Element::Inductor { .. }
                    | Element::TransmissionLine { .. }
                    | Element::LossyTransmissionLine { .. }
                    | Element::MicrostripLine { .. }
                    | Element::MicrostripDispersive { .. }
                    | Element::MicrostripCorner { .. }
                    | Element::MicrostripStep { .. }
            )
        })
    {
        return Err(Error::Unsupported("sampled_scattering requires a linear passive RLC core (optionally transmission lines or microstrip models) without independent sources or nonlinear devices".into()));
    }
    if !network.elements.is_empty() {
        network.validate()?;
    }
    let n = network.dimension();
    if n > 256
        || state_scales.len() != n
        || equation_scales.len() != n
        || state_scales
            .iter()
            .chain(equation_scales)
            .any(|v| !v.is_finite() || *v <= 0.)
        || ports.is_empty()
        || ports.len() > MAX_PORTS
        || blocks.is_empty()
        || blocks.len() > MAX_BLOCKS
        || frequencies.is_empty()
        || frequencies.len() > 256
        || blocks.iter().map(|b| &b.id).collect::<BTreeSet<_>>().len() != blocks.len()
    {
        return Err(Error::InvalidInput(
            "sampled_scattering dimensions, scales or identities".into(),
        ));
    }
    let mut previous = 0.;
    for &f in frequencies {
        if !f.is_finite() || f <= previous {
            return Err(Error::InvalidInput(
                "positive increasing requested frequencies".into(),
            ));
        }
        previous = f;
    }
    let mut ids = BTreeSet::new();
    for port in ports {
        if !text(&port.id, 64)
            || !ids.insert(&port.id)
            || !port.reference_ohms.is_finite()
            || !(1e-9..=1e12).contains(&port.reference_ohms)
        {
            return Err(Error::InvalidInput(
                "measurement port identity/reference".into(),
            ));
        }
        pair(
            &Terminals {
                positive: port.positive,
                negative: port.negative,
            },
            network.node_count,
        )?;
    }
    let admitted: Vec<_> = blocks
        .iter()
        .map(|b| b.validate(network.node_count))
        .collect::<Result<_>>()?;
    let mut conductance = DMatrix::<Z>::zeros(n, n);
    let mut capacitance = DMatrix::<Z>::zeros(n, n);
    if !network.elements.is_empty() {
        let derivatives = network
            .analytic_jacobian(&vec![0.; n])?
            .ok_or_else(|| Error::Unsupported("RLC derivatives absent".into()))?;
        for (r, c, v) in derivatives.current {
            conductance[(r, c)] += Z::new(v, 0.);
        }
        for (r, c, v) in derivatives.charge {
            capacitance[(r, c)] += Z::new(v, 0.);
        }
    }
    let mut reference = DMatrix::<Z>::zeros(n, n);
    let mut rhs = DMatrix::<Z>::zeros(n, ports.len());
    for (j, port) in ports.iter().enumerate() {
        let ends = [(port.positive, 1.), (port.negative, -1.)];
        for (r, sign) in ends {
            if let Some(r) = r {
                rhs[(r, j)] = Z::new(
                    sign * 2. * (2. / port.reference_ohms).sqrt() / equation_scales[r],
                    0.,
                );
                for (c, other) in ends {
                    if let Some(c) = c {
                        reference[(r, c)] += Z::new(sign * other / port.reference_ohms, 0.);
                    }
                }
            }
        }
    }
    let mut responses = Vec::with_capacity(frequencies.len());
    for &frequency_hz in frequencies {
        network.admit_frequencies(&[frequency_hz])?;
        let mut physical = &conductance
            + &capacitance * Z::new(0., std::f64::consts::TAU * frequency_hz)
            + &reference;
        for (r, c, v) in crate::linear::frequency_correction(network, frequency_hz)? {
            physical[(r, c)] += v;
        }
        for (block, ys) in blocks.iter().zip(&admitted) {
            let index = block.samples.iter().position(|sample| sample.frequency_hz == frequency_hz).ok_or_else(|| Error::InvalidInput(format!("{} lacks exact source frequency {frequency_hz}; interpolation/extrapolation is forbidden",block.id)))?;
            let count = block.terminals.len();
            for (i, a) in block.terminals.iter().enumerate() {
                for (j, b) in block.terminals.iter().enumerate() {
                    for (r, sign) in [(a.positive, 1.), (a.negative, -1.)] {
                        for (c, other) in [(b.positive, 1.), (b.negative, -1.)] {
                            if let (Some(r), Some(c)) = (r, c) {
                                physical[(r, c)] += ys[index][i * count + j] * sign * other;
                            }
                        }
                    }
                }
            }
        }
        let matrix = DMatrix::from_fn(n, n, |r, c| {
            physical[(r, c)] * state_scales[c] / equation_scales[r]
        });
        if matrix
            .iter()
            .chain(rhs.iter())
            .any(|v| !v.re.is_finite() || !v.im.is_finite())
        {
            return Err(Error::NonFinite);
        }
        let solved = matrix.clone().lu().solve(&rhs).ok_or(Error::Singular)?;
        if solved
            .iter()
            .any(|v| !v.re.is_finite() || !v.im.is_finite())
        {
            return Err(Error::NonFinite);
        }
        let residual = &matrix * &solved - &rhs;
        let norms: Vec<_> = (0..ports.len())
            .map(|j| residual.column(j).norm())
            .collect();
        let limits: Vec<_> = (0..ports.len())
            .map(|j| {
                options
                    .absolute_tolerance
                    .max(options.relative_tolerance * rhs.column(j).norm())
            })
            .collect();
        if norms
            .iter()
            .zip(&limits)
            .any(|(v, limit)| !v.is_finite() || *v > *limit)
        {
            return Err(Error::AnalysisFailure {
                stage: "sampled scattering MNA residual".into(),
                receipt: serde_json::json!({"frequency_hz":frequency_hz,"residuals":norms,"limits":limits}),
            });
        }
        let s: Vec<Vec<Fourier>> = ports
            .iter()
            .enumerate()
            .map(|(i, p)| {
                (0..ports.len())
                    .map(|j| {
                        let voltage = |terminal: Option<usize>| {
                            terminal.map_or(Z::default(), |r| solved[(r, j)] * state_scales[r])
                        };
                        Fourier::from(
                            (voltage(p.positive) - voltage(p.negative))
                                / (2. * p.reference_ohms).sqrt()
                                - Z::new(if i == j { 1. } else { 0. }, 0.),
                        )
                    })
                    .collect()
            })
            .collect();
        if s.iter()
            .flatten()
            .any(|v| !v.re.is_finite() || !v.im.is_finite())
        {
            return Err(Error::NonFinite);
        }
        responses.push(FrequencyPoint {
            frequency_hz,
            s,
            normalized_mna_residuals: norms,
            normalized_mna_residual_limits: limits,
        });
    }
    Ok(Report {
        schema: "metaclaw.small-signal-scattering/1".into(),
        phasor_convention: "peak exp(+j omega t)".into(),
        wave_normalization: "a=(V+RI)/(2sqrt(2R)); b=(V-RI)/(2sqrt(2R)); P=abs(a)^2-abs(b)^2"
            .into(),
        reference_terminations: "RF-only Norton references; no DC model inferred from samples"
            .into(),
        ports: ports.to_vec(),
        responses,
        linearizations: usize::from(!network.elements.is_empty()),
        factorizations: frequencies.len(),
        solved_rhs: frequencies.len() * ports.len(),
        physical_qualified: false,
    })
}
