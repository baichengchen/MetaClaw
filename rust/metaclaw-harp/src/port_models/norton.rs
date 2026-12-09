//! Same-step passive Norton loads on explicit, power-conjugate Yee ports
//! (`norton_ports.NortonPorts`). Each port is a physical resistor across its
//! terminal pattern; loss is accounted separately from material loss.
//!
//! The reference admits only CPU Direct (YeeNative/YeeReference) or the
//! unreduced hybrid stepper; the caller owns that solver-type admission.
//! Field arrays are `(ne, sources)` row-major, patterns `(ne, ports)`.
use super::{PortError, Result, fail};
use crate::Error;
use nalgebra::{DMatrix, DVector, Dyn, LU};
use serde_json::{Value, json};

pub const IMPLEMENTATION: &str = "explicit_norton_same_step_port_feedback/1";

pub struct NortonPorts {
    ne: usize,
    port_count: usize,
    dt: f64,
    patterns: Vec<f64>,
    loss_rate: Vec<f64>,
    resistance_ohm: Vec<f64>,
    conductance_s: Vec<f64>,
    correction: Vec<f64>,
    d: DMatrix<f64>,
    loop_matrix: DMatrix<f64>,
    factor: LU<f64, Dyn, Dyn>,
    condition: f64,
    solve_count: usize,
}

/// Port voltage/current and the explicit work terms of one correction.
#[derive(Clone, Debug, PartialEq)]
pub struct NortonCorrection {
    /// `(ports, sources)` midpoint terminal voltage B^T e_mid.
    pub voltage: Vec<f64>,
    pub source_current: Vec<f64>,
    /// Current into the passive network (the solved terminal current).
    pub network_current: Vec<f64>,
    pub source_work_j: Vec<f64>,
    pub reference_resistor_loss_j: Vec<f64>,
    pub material_loss_j: Vec<f64>,
}

/// `norton_ports.NortonStep`.
#[derive(Clone, Debug, PartialEq)]
pub struct NortonStep {
    pub voltage: Vec<f64>,
    pub source_current: Vec<f64>,
    pub network_current: Vec<f64>,
    pub source_work_j: Vec<f64>,
    pub reference_resistor_loss_j: Vec<f64>,
    pub material_loss_j: Vec<f64>,
    pub energy_change_j: Vec<f64>,
    pub energy_residual_j: Vec<f64>,
}

impl NortonCorrection {
    /// Add the solver's discrete energy before the free step and after the
    /// correction: residual = dE - source work + resistor + material loss.
    pub fn complete(self, old_energy_j: &[f64], new_energy_j: &[f64]) -> NortonStep {
        let energy_change_j: Vec<f64> = new_energy_j
            .iter()
            .zip(old_energy_j)
            .map(|(n, o)| n - o)
            .collect();
        let energy_residual_j = (0..energy_change_j.len())
            .map(|s| {
                energy_change_j[s] - self.source_work_j[s]
                    + self.reference_resistor_loss_j[s]
                    + self.material_loss_j[s]
            })
            .collect();
        NortonStep {
            voltage: self.voltage,
            source_current: self.source_current,
            network_current: self.network_current,
            source_work_j: self.source_work_j,
            reference_resistor_loss_j: self.reference_resistor_loss_j,
            material_loss_j: self.material_loss_j,
            energy_change_j,
            energy_residual_j,
        }
    }
}

/// 2-norm condition number from singular values, as `np.linalg.cond`
/// (0/0 of a finite matrix is reported as infinity).
pub(crate) fn condition_number(singular: &[f64]) -> f64 {
    let max = singular.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let min = singular.iter().copied().fold(f64::INFINITY, f64::min);
    let ratio = max / min;
    if ratio.is_nan() { f64::INFINITY } else { ratio }
}

impl NortonPorts {
    /// `NortonPorts(solver, patterns, resistance_ohm, max_ports=...)`.
    /// `cb`, `electric_time_offsets_s`, `loss_rate` and `dt` are the solver's
    /// installed step coefficient, electric clock offsets, material loss rate
    /// and timestep.
    #[allow(
        clippy::too_many_arguments,
        reason = "The reference reads these solver facts explicitly"
    )]
    pub fn new(
        cb: &[f64],
        electric_time_offsets_s: &[f64],
        loss_rate: &[f64],
        dt: f64,
        patterns: &[f64],
        port_count: usize,
        resistance_ohm: &[f64],
        max_ports: usize,
    ) -> Result<Self> {
        let ne = cb.len();
        if electric_time_offsets_s.len() != ne || loss_rate.len() != ne {
            return fail(
                Error::Shape,
                "Norton solver facts do not share one electric length",
            );
        }
        let column_zero = |j: usize| {
            (0..ne)
                .map(|i| patterns[i * port_count + j].powi(2))
                .sum::<f64>()
                .sqrt()
                == 0.
        };
        if port_count == 0
            || patterns.len() != ne * port_count
            || port_count > max_ports.min(16)
            || patterns.iter().any(|x| !x.is_finite())
            || (0..port_count).any(column_zero)
        {
            return fail(
                Error::Shape,
                "finite nonzero bounded power-conjugate port patterns required",
            );
        }
        if resistance_ohm.len() != port_count
            || resistance_ohm.iter().any(|r| !r.is_finite() || *r <= 0.)
        {
            return fail(
                Error::InvalidCoefficient,
                "finite positive physical reference resistances required",
            );
        }
        let conductance_s: Vec<f64> = resistance_ohm.iter().map(|r| 1. / r).collect();
        let active =
            (0..ne).filter(|&i| (0..port_count).any(|j| patterns[i * port_count + j] != 0.));
        if active.clone().any(|i| electric_time_offsets_s[i] != 0.) {
            return fail(
                Error::InvalidClock,
                "Norton feedback currently requires explicit-only terminal supports",
            );
        }
        let correction: Vec<f64> = (0..ne * port_count)
            .map(|k| cb[k / port_count] * patterns[k])
            .collect();
        let mut d = DMatrix::<f64>::zeros(port_count, port_count);
        for i in active {
            for j in 0..port_count {
                let b = 0.5 * patterns[i * port_count + j];
                for k in 0..port_count {
                    d[(j, k)] += b * correction[i * port_count + k];
                }
            }
        }
        let loop_matrix = DMatrix::from_fn(port_count, port_count, |j, k| {
            f64::from(u8::from(j == k)) + conductance_s[j] * d[(j, k)]
        });
        let condition = condition_number(loop_matrix.singular_values().as_slice());
        if !condition.is_finite() || condition > 1e12 {
            return fail(
                Error::InvalidCoefficient,
                "passive terminal loop is ill-conditioned",
            );
        }
        let factor = loop_matrix.clone().lu();
        Ok(Self {
            ne,
            port_count,
            dt,
            patterns: patterns.to_vec(),
            loss_rate: loss_rate.to_vec(),
            resistance_ohm: resistance_ohm.to_vec(),
            conductance_s,
            correction,
            d,
            loop_matrix,
            factor,
            condition,
            solve_count: 0,
        })
    }

    pub fn port_count(&self) -> usize {
        self.port_count
    }
    /// `cb[:, None] * B`, `(ne, ports)` row-major.
    pub fn correction(&self) -> &[f64] {
        &self.correction
    }
    /// `0.5 * B.T @ correction`.
    pub fn d(&self) -> &DMatrix<f64> {
        &self.d
    }
    /// `I + G * D`.
    pub fn loop_matrix(&self) -> &DMatrix<f64> {
        &self.loop_matrix
    }
    pub fn condition(&self) -> f64 {
        self.condition
    }
    pub fn solve_count(&self) -> usize {
        self.solve_count
    }

    /// `NortonPorts.metadata`.
    pub fn metadata(&self) -> Value {
        let p = self.port_count;
        json!({
            "implementation": IMPLEMENTATION,
            "port_count": p,
            "port_factor_dimension": p,
            "factorization_count": 1,
            "port_loop_condition": self.condition,
            "reference_resistance_ohm": self.resistance_ohm,
            "voltage_current_time": "common explicit-electric midpoint",
            "physical_load": "resistor across each existing terminal pair",
            "material_loss_changed": false,
            "delayed_feedback": false,
            "factor_bytes": 8 * p * p + 4 * p,
        })
    }

    /// The part of `NortonPorts.step` after the solver's free step:
    /// `previous` is e before the step and `e` the free result, corrected in
    /// place. `source` is `(ports, sources)`. Complete the step with the
    /// solver energies through [`NortonCorrection::complete`].
    pub fn correct(
        &mut self,
        previous: &[f64],
        e: &mut [f64],
        source: &[f64],
        sources: usize,
    ) -> Result<NortonCorrection> {
        let (ne, p) = (self.ne, self.port_count);
        if sources == 0 || source.len() != p * sources || source.iter().any(|x| !x.is_finite()) {
            return fail(
                Error::Shape,
                "finite port by independent-source current matrix required",
            );
        }
        if previous.len() != ne * sources || e.len() != ne * sources {
            return fail(
                Error::Shape,
                "Norton field state does not match the port patterns",
            );
        }
        let b = |i: usize, j: usize| self.patterns[i * p + j];
        let mut current = vec![0.; p * sources];
        for s in 0..sources {
            let mut rhs = DVector::<f64>::zeros(p);
            for j in 0..p {
                let mut free_voltage = 0.;
                for i in 0..ne {
                    free_voltage +=
                        0.5 * b(i, j) * (previous[i * sources + s] + e[i * sources + s]);
                }
                rhs[j] = source[j * sources + s] - self.conductance_s[j] * free_voltage;
            }
            let solved = self.factor.solve(&rhs).ok_or_else(|| {
                PortError::new(
                    Error::InvalidCoefficient,
                    "passive terminal loop is ill-conditioned",
                )
            })?;
            for j in 0..p {
                current[j * sources + s] = solved[j];
            }
        }
        for i in 0..ne {
            for s in 0..sources {
                let mut add = 0.;
                for j in 0..p {
                    add += self.correction[i * p + j] * current[j * sources + s];
                }
                e[i * sources + s] += add;
            }
        }
        if e.iter().any(|x| !x.is_finite()) {
            return fail(Error::NonFinite, "nonfinite passive terminal correction");
        }
        let midpoint: Vec<f64> = previous
            .iter()
            .zip(e.iter())
            .map(|(a, b)| 0.5 * (a + b))
            .collect();
        let mut voltage = vec![0.; p * sources];
        for j in 0..p {
            for s in 0..sources {
                let mut v = 0.;
                for i in 0..ne {
                    v += b(i, j) * midpoint[i * sources + s];
                }
                voltage[j * sources + s] = v;
            }
        }
        let mut source_work_j = vec![0.; sources];
        let mut reference_resistor_loss_j = vec![0.; sources];
        let mut material_loss_j = vec![0.; sources];
        for s in 0..sources {
            let (mut work, mut resistor, mut material) = (0., 0., 0.);
            for j in 0..p {
                let v = voltage[j * sources + s];
                work += v * source[j * sources + s];
                resistor += self.conductance_s[j] * (v * v);
            }
            for i in 0..ne {
                let m = midpoint[i * sources + s];
                material += self.loss_rate[i] * (m * m);
            }
            source_work_j[s] = self.dt * work;
            reference_resistor_loss_j[s] = self.dt * resistor;
            material_loss_j[s] = self.dt * material;
        }
        self.solve_count += 1;
        Ok(NortonCorrection {
            voltage,
            source_current: source.to_vec(),
            network_current: current,
            source_work_j,
            reference_resistor_loss_j,
            material_loss_j,
        })
    }
}
