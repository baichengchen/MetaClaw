//! Exact discrete-frequency diagnostic of the native copper antenna update
//! (`copper_frequency.py`).
//!
//! Includes every recursive CPML derivative, the finite midpoint Thevenin
//! port, instantaneous dielectric loss and the passive copper auxiliary state.
//! This is a diagnostic direct solve, not the timed Direct propagation path;
//! agreement with native steps checks implementation consistency and does not
//! qualify a mesh. Python's SuperLU solve is replaced by the banded LU in
//! [`super::linear`], so solutions agree to the operator's conditioning.

use super::{
    C64, Result,
    complex::{ZERO, norm, norm_real, pairwise_sum_complex},
    linear::{BandLu, Csr, identity},
    refuse,
};
use crate::{Error, Layout};
use core::f64::consts::{PI, TAU};

/// Modal source constraint: driven tangential trace `u` and zeroed edges.
#[derive(Clone, Copy, Debug)]
pub struct PortMode<'a> {
    pub u: &'a [f64],
    pub zero_indices: &'a [usize],
}

/// Installed copper surface state for harmonic algebra.
#[derive(Clone, Copy, Debug)]
pub struct CopperState<'a> {
    pub indices: &'a [usize],
    pub poles: &'a [f64],
    /// Row-major `surface x pole` coupling (`host['skin_coupling']`).
    pub coupling: &'a [f64],
}

/// Non-geometric facts the harmonic operator needs (Evaluator host state).
#[derive(Clone, Copy, Debug)]
pub struct HarmonicFacts<'a> {
    pub ne: usize,
    pub nh: usize,
    pub loss: &'a [f64],
    pub pec: &'a [u8],
    pub port_indices: &'a [usize],
    /// Port source weights `host['g']` (per port index).
    pub g: &'a [f64],
    pub port_mode: Option<PortMode<'a>>,
    pub copper: Option<CopperState<'a>>,
    pub dt: f64,
}

/// Complete installed FP64 Direct state used by the Python diagnostic.
#[derive(Clone, Copy, Debug)]
pub struct HarmonicInput<'a> {
    pub axes: [&'a [f64]; 3],
    pub widths: &'a [f64],
    pub sh: &'a [f64],
    pub ie: &'a [f64],
    /// Host CPML table, three binary64 entries per profile row.
    pub profiles: &'a [f64],
    pub facts: HarmonicFacts<'a>,
}

impl HarmonicFacts<'_> {
    pub(crate) fn validate(&self) -> Result<()> {
        let shape = refuse(
            Error::Shape,
            "Harmonic copper input arrays are inconsistent",
        );
        if self.loss.len() != self.ne
            || self.pec.len() != self.ne
            || self.g.len() != self.port_indices.len()
            || self.port_indices.iter().any(|&i| i >= self.ne)
        {
            return Err(shape);
        }
        if let Some(mode) = self.port_mode
            && (mode.u.len() != self.port_indices.len()
                || mode.zero_indices.iter().any(|&i| i >= self.ne))
        {
            return Err(shape);
        }
        if let Some(c) = self.copper
            && (c.coupling.len() != c.indices.len() * c.poles.len()
                || c.indices.iter().any(|&i| i >= self.ne))
        {
            return Err(shape);
        }
        if !self.dt.is_finite() || self.dt <= 0. {
            return Err(refuse(
                Error::InvalidCoefficient,
                "Positive finite time step required",
            ));
        }
        Ok(())
    }

    /// `loss` as complex, with the copper surface admittance added at
    /// `effective` angular frequency: `sum c^2 / (p + j effective)`.
    pub(crate) fn complex_loss(&self, effective: f64) -> Vec<C64> {
        let mut loss: Vec<C64> = self.loss.iter().map(|&x| C64::real(x)).collect();
        if let Some(c) = self.copper {
            let nk = c.poles.len();
            let mut terms = vec![ZERO; nk];
            for (m, &i) in c.indices.iter().enumerate() {
                for k in 0..nk {
                    let w = c.coupling[m * nk + k];
                    terms[k] = C64::real(w * w).div_numpy(C64::new(c.poles[k], effective));
                }
                loss[i] += pairwise_sum_complex(&terms);
            }
        }
        loss
    }

    /// Full-length real port vector `g` with the source weights.
    pub(crate) fn full_g(&self) -> Vec<f64> {
        let mut g = vec![0.; self.ne];
        for (&i, &v) in self.port_indices.iter().zip(self.g) {
            g[i] = v;
        }
        g
    }

    /// `coupling * e[ids] / (p + j effective)`, row-major surface x pole.
    pub(crate) fn copper_phasor(&self, electric: &[C64], effective: f64) -> Vec<C64> {
        let Some(c) = self.copper else {
            return Vec::new();
        };
        let nk = c.poles.len();
        let mut out = Vec::with_capacity(c.coupling.len());
        for (m, &i) in c.indices.iter().enumerate() {
            for k in 0..nk {
                out.push(
                    electric[i].scale(c.coupling[m * nk + k]) / C64::new(c.poles[k], effective),
                );
            }
        }
        out
    }

    /// Source-constraint lift (`ne x dimension`) onto free coordinates; with a
    /// modal port, the driven trace is one orthonormalized coordinate.
    pub(crate) fn lift(&self) -> Result<Csr> {
        let free: Vec<usize> = (0..self.ne).filter(|&i| self.pec[i] == 0).collect();
        match self.port_mode {
            None => Csr::from_triplets(
                self.ne,
                free.len(),
                free.iter().enumerate().map(|(j, &i)| (i, j, C64::real(1.))),
            ),
            Some(mode) => {
                let mut removed: Vec<usize> = self
                    .port_indices
                    .iter()
                    .chain(mode.zero_indices)
                    .copied()
                    .collect();
                removed.sort_unstable();
                removed.dedup();
                let free: Vec<usize> = free
                    .into_iter()
                    .filter(|i| removed.binary_search(i).is_err())
                    .collect();
                let length = norm_real(mode.u);
                let column = free.len();
                let triplets = free
                    .iter()
                    .enumerate()
                    .map(|(j, &i)| (i, j, C64::real(1.)))
                    .chain(
                        self.port_indices
                            .iter()
                            .zip(mode.u)
                            .map(|(&i, &u)| (i, column, C64::real(u / length))),
                    );
                Csr::from_triplets(self.ne, column + 1, triplets)
            }
        }
    }
}

impl<'a> HarmonicInput<'a> {
    pub fn layout(&self) -> Result<Layout> {
        let layout = Layout::new(self.axes.map(|a| a.len().saturating_sub(1)))
            .map_err(|kind| refuse(kind, "Invalid harmonic grid"))?;
        if layout.count(true) != self.facts.ne
            || layout.count(false) != self.facts.nh
            || self.ie.len() != self.facts.ne
            || self.sh.len() != self.facts.nh
            || self.widths.len() != self.axes.iter().map(|a| a.len() - 1).sum::<usize>()
            || self.profiles.len() != 3 * layout.profile_rows()
        {
            return Err(refuse(
                Error::Shape,
                "Harmonic copper input arrays are inconsistent",
            ));
        }
        self.facts.validate()?;
        Ok(layout)
    }
}

/// `whole_device_native.native_curl`: the metric curl mapping native
/// energy-normalized E to minus the H derivative, four entries per E.
/// Returns `(h, e, value)` sorted by `(h, e)` (canonical CSR order).
pub fn native_curl(
    layout: &Layout,
    widths: &[f64],
    sh: &[f64],
    ie: &[f64],
) -> Vec<(usize, usize, f64)> {
    let ne = layout.count(true);
    let mut entries = Vec::with_capacity(4 * ne);
    for e in 0..ne {
        let (c, q) = layout.decode(e, true);
        let mut g = q;
        for (a, x) in g.iter_mut().enumerate() {
            if a != c {
                *x += 1;
            }
        }
        for a in 0..3 {
            if a == c {
                continue;
            }
            let b = 3 - a - c;
            let sign = if c == (a + 2) % 3 { 1. } else { -1. };
            for (shift, orientation) in [(0isize, -1.), (-1, 1.)] {
                let mut h_grid = g;
                h_grid[b] = (h_grid[b] as isize + shift) as usize;
                let h = layout
                    .magnetic_index(a, h_grid.map(|x| x as i32))
                    .expect("interior electric edge has both magnetic neighbours");
                let width = widths[layout.v[28 + b] as usize + h_grid[b]];
                entries.push((h, e, ie[e] * sign * orientation * sh[h] / width));
            }
        }
    }
    entries.sort_unstable_by_key(|&(h, e, _)| (h, e));
    entries
}

/// Stretched curls at the staggered clocks: `Ch` (nh x ne), `Ce` (ne x nh)
/// and the CPML history maps `Hh` (2nh x ne), `He` (2ne x nh).
#[derive(Clone, Debug)]
pub struct StretchedCurls {
    pub ch: Csr,
    pub ce: Csr,
    pub hh: Csr,
    pub he: Csr,
}

/// `copper_frequency._stretched_curls`: transfer of the native recursion
/// `hist' = b hist + a d` at the actual staggered clocks.
pub fn stretched_curls(input: &HarmonicInput<'_>, frequency: f64) -> Result<StretchedCurls> {
    let layout = input.layout()?;
    let (ne, nh) = (input.facts.ne, input.facts.nh);
    let curl = native_curl(&layout, input.widths, input.sh, input.ie);
    let mut offsets = [0usize; 3];
    for b in 1..3 {
        offsets[b] = offsets[b - 1] + 2 * input.axes[b - 1].len() - 1;
    }
    let zinv = C64::cis(-TAU * frequency * input.facts.dt);
    let factor = |row: usize| {
        let p = &input.profiles[3 * row..3 * row + 3];
        let memory = C64::real(p[1]).div_numpy(C64::real(1.) - zinv.scale(p[2]));
        (C64::real(p[0]) + memory, memory)
    };
    let mut ch = Vec::with_capacity(curl.len());
    let mut ce = Vec::with_capacity(curl.len());
    let mut hh = Vec::with_capacity(curl.len());
    let mut he = Vec::with_capacity(curl.len());
    for &(h, e, value) in &curl {
        let (c, eq) = layout.decode(e, true);
        let (a, hq) = layout.decode(h, false);
        let b = 3 - a - c;
        let eprofile = offsets[b] + eq[b] + 1;
        let hprofile = offsets[b] + input.axes[b].len() + hq[b];
        let eterm = usize::from(a > (0..3).find(|&v| v != c).expect("two tangents"));
        let hterm = if c == (a + 2) % 3 { 0 } else { 1 };
        let (fh, mh) = factor(hprofile);
        let (fe, me) = factor(eprofile);
        ch.push((h, e, fh.scale(value)));
        ce.push((e, h, fe.scale(value)));
        hh.push((hterm * nh + h, e, mh.scale(value)));
        he.push((eterm * ne + e, h, me.scale(value)));
    }
    Ok(StretchedCurls {
        ch: Csr::from_triplets(nh, ne, ch)?,
        ce: Csr::from_triplets(ne, nh, ce)?,
        hh: Csr::from_triplets(2 * nh, ne, hh)?,
        he: Csr::from_triplets(2 * ne, nh, he)?,
    })
}

/// Discrete clock factors: `theta = omega dt`, `Omega = 2 sin(theta/2)/dt`,
/// `cosine = cos(theta/2)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Clock {
    pub theta: f64,
    pub omega: f64,
    pub cosine: f64,
}

impl Clock {
    pub fn new(frequency: f64, dt: f64) -> Result<Self> {
        let theta = TAU * frequency * dt;
        if !theta.is_finite() || !(0. < theta && theta < PI) {
            return Err(refuse(
                Error::InvalidClock,
                "Exact diagnostic requires a positive frequency below the discrete Nyquist limit",
            ));
        }
        Ok(Self {
            theta,
            omega: 2. * (theta / 2.).sin() / dt,
            cosine: (theta / 2.).cos(),
        })
    }
}

/// `lift^T Ce Ch lift / Omega^2 - I + lift^T diag(j c/Omega loss) lift
/// + j c/(50 Omega) g g^T` with projected `g`.
pub(crate) fn assemble_operator(
    curls: &StretchedCurls,
    lift: &Csr,
    loss: &[C64],
    projected_g: &[f64],
    clock: &Clock,
) -> Csr {
    let lift_t = lift.transpose();
    let curl_curl = lift_t.matmul(&curls.ce).matmul(&curls.ch).matmul(lift);
    let inverse = 1. / (clock.omega * clock.omega);
    let curl_curl = curl_curl.map(|v| v.scale(inverse));
    let shifted = curl_curl.add_scaled(C64::real(1.), &identity(lift.cols), C64::real(-1.));
    let k = C64::imag(1.)
        .scale(clock.cosine)
        .div_python(C64::real(clock.omega));
    let diagonal: Vec<C64> = loss.iter().map(|&l| k * l).collect();
    let local = lift_t.matmul(&Csr::diagonal_matrix(&diagonal)).matmul(lift);
    let mut operator = shifted.add(&local);
    let port_factor = C64::imag(clock.cosine).div_python(C64::real(clock.omega * 50.));
    let support: Vec<usize> = (0..projected_g.len())
        .filter(|&i| projected_g[i] != 0.)
        .collect();
    if !support.is_empty() {
        let outer = Csr::from_triplets(
            lift.cols,
            lift.cols,
            support.iter().flat_map(|&i| {
                support
                    .iter()
                    .map(move |&j| (i, j, port_factor.scale(projected_g[i] * projected_g[j])))
            }),
        )
        .expect("port support inside the projected space");
        operator = operator.add(&outer);
    }
    operator
}

/// Real lift transpose action on a real vector (projected source weights).
pub(crate) fn project_real(lift: &Csr, values: &[f64]) -> Vec<f64> {
    let lift_t = lift.transpose();
    (0..lift_t.rows)
        .map(|j| {
            let mut sum = 0.;
            for (i, v) in lift_t.row(j) {
                sum += v.re * values[i];
            }
            sum
        })
        .collect()
}

/// `-(Ch e)/(j Omega)` with NumPy's division by the imaginary scalar.
pub(crate) fn magnetic_from_electric(ch: &Csr, electric: &[C64], omega: f64) -> Vec<C64> {
    ch.matvec(electric)
        .into_iter()
        .map(|v| (-v).div_numpy(C64::imag(omega)))
        .collect()
}

/// Exact harmonic solution and the Python receipt fields.
#[derive(Clone, Debug)]
pub struct ExactSolution {
    pub frequency_hz: f64,
    pub clock: Clock,
    pub s11: C64,
    pub voltage: C64,
    pub current: C64,
    pub algebraic_relative_residual: f64,
    pub dimension: usize,
    pub native_unknowns: usize,
    pub zero_transverse_edges: usize,
    pub electric: Vec<C64>,
    pub magnetic: Vec<C64>,
    /// Row-major surface x pole copper phasor (empty without copper).
    pub copper: Vec<C64>,
    pub electric_cpml_initial: Vec<C64>,
    pub magnetic_cpml_initial: Vec<C64>,
    /// Banded LU lower/upper bandwidths after reordering.
    pub bandwidths: (usize, usize),
}

/// `copper_frequency.solve` harmonic part: one fresh direct solve of the
/// projected discrete Ampere equation. `requested` are the Evaluator output
/// frequencies; the diagnostic frequency must be one of them.
pub fn exact_diagnostic(
    input: &HarmonicInput<'_>,
    frequency: f64,
    requested: &[f64],
) -> Result<ExactSolution> {
    if !requested.contains(&frequency) {
        return Err(refuse(
            Error::InvalidCoefficient,
            "Diagnostic frequency must be a requested native output",
        ));
    }
    input.layout()?;
    let facts = &input.facts;
    let clock = Clock::new(frequency, facts.dt)?;
    let effective = clock.omega / clock.cosine;
    let curls = stretched_curls(input, frequency)?;
    let lift = facts.lift()?;
    let loss = facts.complex_loss(effective);
    let projected_g = project_real(&lift, &facts.full_g());
    let operator = assemble_operator(&curls, &lift, &loss, &projected_g, &clock);
    let rhs: Vec<C64> = projected_g
        .iter()
        .map(|&g| C64::imag(g).div_numpy(C64::real(clock.omega * 50.)))
        .collect();
    let lu = BandLu::factor(&operator)?;
    let efree = lu.solve(&rhs);
    let applied = operator.matvec(&efree);
    let residual_vector: Vec<C64> = applied.iter().zip(&rhs).map(|(a, b)| *a - *b).collect();
    let algebraic_relative_residual = norm(&residual_vector) / norm(&rhs);
    let electric = lift.matvec(&efree);
    let magnetic = magnetic_from_electric(&curls.ch, &electric, clock.omega);
    let copper = facts.copper_phasor(&electric, effective);
    let rotate = |values: Vec<C64>, phase: C64| -> Vec<C64> {
        values.into_iter().map(|v| v * phase).collect()
    };
    let electric_cpml_initial = rotate(curls.he.matvec(&magnetic), C64::cis(-0.5 * clock.theta));
    let magnetic_cpml_initial = rotate(curls.hh.matvec(&electric), C64::cis(-clock.theta));
    let mut dot = ZERO;
    for (&i, &g) in facts.port_indices.iter().zip(facts.g) {
        dot += electric[i].scale(g);
    }
    let voltage = dot.scale(clock.cosine);
    let current = (C64::real(1.) - voltage) / C64::real(50.);
    let s11 = (voltage - current.scale(50.)) / (voltage + current.scale(50.));
    Ok(ExactSolution {
        frequency_hz: frequency,
        clock,
        s11,
        voltage,
        current,
        algebraic_relative_residual,
        dimension: lift.cols,
        native_unknowns: facts.ne + facts.nh,
        zero_transverse_edges: facts.port_mode.map_or(0, |m| m.zero_indices.len()),
        electric,
        magnetic,
        copper,
        electric_cpml_initial,
        magnetic_cpml_initial,
        bandwidths: lu.bandwidths(),
    })
}

/// Seeded harmonic initial state for one native quadrature check.
#[derive(Clone, Debug)]
pub struct HarmonicSeed {
    pub phase: f64,
    pub e: Vec<f64>,
    pub h: Vec<f64>,
    /// Dense CPML histories (two terms per component).
    pub he: Vec<f64>,
    pub hh: Vec<f64>,
    pub copper: Vec<f64>,
    /// Initial `port[0] = g . e`.
    pub port_voltage: f64,
    /// Midpoint-clock cosine source `cos(phase + (n + 1/2) theta)`.
    pub pulse: Vec<f64>,
}

/// Native buffers after `native_steps` Direct steps from a seed.
#[derive(Clone, Debug)]
pub struct NativeFinal<'a> {
    pub e: &'a [f64],
    pub h: &'a [f64],
    pub he: &'a [f64],
    pub hh: &'a [f64],
    pub copper: &'a [f64],
    pub port_voltage: f64,
    pub port_current: f64,
    pub completed_steps: usize,
}

/// Relative harmonic errors of one seeded native check.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct NativeErrors {
    pub electric: f64,
    pub magnetic: f64,
    pub copper_auxiliary: Option<f64>,
    pub he_cpml: f64,
    pub hh_cpml: f64,
    pub port_voltage: f64,
    pub port_current: f64,
}

fn real_rotated(values: &[C64], phase: C64) -> Vec<f64> {
    values.iter().map(|v| (*v * phase).re).collect()
}

fn relative_real(actual: &[f64], expected: &[f64], scale: f64) -> f64 {
    let difference: f64 = actual
        .iter()
        .zip(expected)
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f64>()
        .sqrt();
    difference / scale
}

impl ExactSolution {
    /// Python's seeded state for `phase` (0 and pi/2 in the receipt).
    pub fn seed(&self, facts: &HarmonicFacts<'_>, phase: f64, steps: usize) -> HarmonicSeed {
        let rotation = C64::cis(phase);
        let e = real_rotated(&self.electric, rotation);
        let h = real_rotated(&self.magnetic, rotation * C64::cis(-0.5 * self.clock.theta));
        let mut port_voltage = 0.;
        for (&i, &g) in facts.port_indices.iter().zip(facts.g) {
            port_voltage += g * e[i];
        }
        HarmonicSeed {
            phase,
            he: real_rotated(&self.electric_cpml_initial, rotation),
            hh: real_rotated(&self.magnetic_cpml_initial, rotation),
            copper: real_rotated(&self.copper, rotation),
            e,
            h,
            port_voltage,
            pulse: (0..steps)
                .map(|n| (phase + (n as f64 + 0.5) * self.clock.theta).cos())
                .collect(),
        }
    }

    /// Error entries of `native_harmonic_relative_errors` for one phase.
    pub fn native_errors(
        &self,
        phase: f64,
        native_steps: usize,
        native: &NativeFinal<'_>,
    ) -> Result<NativeErrors> {
        if native.completed_steps != native_steps {
            return Err(refuse(
                Error::InvalidClock,
                "Native harmonic check did not execute its complete step count",
            ));
        }
        let rotation = C64::cis(phase);
        let theta = self.clock.theta;
        let steps = native_steps as f64;
        let integer = rotation * C64::cis(steps * theta);
        let half = rotation * C64::cis((steps - 0.5) * theta);
        let mut out = NativeErrors {
            electric: relative_real(
                native.e,
                &real_rotated(&self.electric, integer),
                norm(&self.electric),
            ),
            magnetic: relative_real(
                native.h,
                &real_rotated(&self.magnetic, half),
                norm(&self.magnetic),
            ),
            ..NativeErrors::default()
        };
        if !self.copper.is_empty() {
            out.copper_auxiliary = Some(relative_real(
                native.copper,
                &real_rotated(&self.copper, integer),
                norm(&self.copper),
            ));
        }
        out.he_cpml = relative_real(
            native.he,
            &real_rotated(&self.electric_cpml_initial, integer),
            norm(&self.electric_cpml_initial).max(1e-300),
        );
        out.hh_cpml = relative_real(
            native.hh,
            &real_rotated(&self.magnetic_cpml_initial, integer),
            norm(&self.magnetic_cpml_initial).max(1e-300),
        );
        out.port_voltage =
            (native.port_voltage - (self.voltage * half).re).abs() / self.voltage.abs().max(1e-300);
        out.port_current =
            (native.port_current - (self.current * half).re).abs() / self.current.abs().max(1e-300);
        Ok(out)
    }
}
