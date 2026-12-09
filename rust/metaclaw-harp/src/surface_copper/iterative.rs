//! SF-02 small-case matrix-free solve of HARP's exact discrete harmonic
//! update (`copper_frequency_iterative.py`).
//!
//! The applied operator composes the native Yee curl coefficients, CPML
//! transfers, material loss and the modal port lift. The diagonal
//! preconditioner and the direct control are ported; SciPy's SuperLU ILU
//! preconditioners (`shifted_ilu`, `ilu`) are not, and are refused. This
//! research diagnostic is not an antenna-scale production solver.

use super::{
    C64, Result,
    complex::{ZERO, norm},
    frequency::{
        Clock, HarmonicFacts, HarmonicInput, StretchedCurls, assemble_operator,
        magnetic_from_electric, project_real, stretched_curls,
    },
    linear::{BandLu, Csr, GmresResult, gmres, probe},
    refuse,
};
use crate::{Error, Layout};

/// Python's small-fixture admission bounds.
pub const MAX_NATIVE_UNKNOWNS: usize = 10_000;
pub const MAX_DIMENSION: usize = 5_000;
pub const SF02_FREQUENCY_HZ: f64 = 60e9;

/// Mesh facts kept for the nodal auxiliary correction.
#[derive(Clone, Debug)]
pub struct NodalGeometry {
    pub axes: [Vec<f64>; 3],
    pub layout: Layout,
    pub ie: Vec<f64>,
}

#[derive(Clone, Debug)]
struct OwnedCopper {
    indices: Vec<usize>,
    poles: Vec<f64>,
    coupling: Vec<f64>,
}

/// Harmonic arrays reconstructed from reduced coordinates.
#[derive(Clone, Debug)]
pub struct HarmonicArrays {
    pub electric: Vec<C64>,
    pub magnetic: Vec<C64>,
    pub copper: Vec<C64>,
    pub electric_cpml_initial: Vec<C64>,
    pub magnetic_cpml_initial: Vec<C64>,
}

/// `DiscreteProblem`: sparse curls, lift and vectors for exact application.
#[derive(Clone, Debug)]
pub struct DiscreteProblem {
    pub clock: Clock,
    pub curls: StretchedCurls,
    pub lift: Csr,
    pub dimension: usize,
    pub loss: Vec<C64>,
    /// Projected real source vector `lift^T g`.
    pub g: Vec<f64>,
    pub rhs: Vec<C64>,
    pub projected_ch: Csr,
    pub projected_ce: Csr,
    pub local: Vec<C64>,
    pub port_factor: C64,
    pub diagonal: Vec<C64>,
    pub scale: Vec<f64>,
    pub ne: usize,
    pub nh: usize,
    pub(crate) pec: Vec<u8>,
    pub(crate) port_indices: Vec<usize>,
    pub(crate) zero_indices: Vec<usize>,
    pub(crate) geometry: Option<NodalGeometry>,
    copper: Option<OwnedCopper>,
}

/// Iterative receipt (Python `metaclaw.harp-sf02-iterative/1` fields).
#[derive(Clone, Debug)]
pub struct IterativeReceipt {
    pub dimension: usize,
    pub gmres_info: usize,
    pub inner_iterations: usize,
    pub operator_applications: usize,
    pub preconditioner_applications: usize,
    pub preconditioned_residual_history: Vec<f64>,
    pub original_relative_residual: f64,
    pub scaled_relative_residual: f64,
    pub algebraic_target_passed: bool,
    pub rhs_solution_norm_gain: f64,
}

/// Direct-control receipt (Python `metaclaw.harp-sf02-sparse-control/1`).
#[derive(Clone, Debug)]
pub struct ControlReceipt {
    pub dimension: usize,
    pub original_relative_residual: f64,
    pub scaled_relative_residual: f64,
    pub independent_sparse_action_relative_error: f64,
    pub algebraic_target_passed: bool,
    pub sparse_operator_nnz: usize,
    pub bandwidths: (usize, usize),
}

/// Preconditioner names accepted by the Python `solve`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Preconditioner {
    Diagonal,
    ShiftedIlu,
    Ilu,
}

impl Preconditioner {
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "diagonal" => Ok(Self::Diagonal),
            "shifted_ilu" => Ok(Self::ShiftedIlu),
            "ilu" => Ok(Self::Ilu),
            _ => Err(refuse(Error::InvalidCoefficient, "Unknown preconditioner")),
        }
    }
}

/// Bounded iterative controls; defaults equal the Python keyword defaults.
#[derive(Clone, Copy, Debug)]
pub struct IterativeControls {
    pub rtol: f64,
    pub restart: usize,
    pub max_cycles: usize,
    pub shift: f64,
    pub drop_tol: f64,
    pub fill_factor: f64,
}

impl Default for IterativeControls {
    fn default() -> Self {
        Self {
            rtol: 1e-11,
            restart: 80,
            max_cycles: 40,
            shift: 0.15,
            drop_tol: 1e-3,
            fill_factor: 8.,
        }
    }
}

pub(crate) fn relative(residual: &[C64], reference: &[C64]) -> f64 {
    norm(residual) / norm(reference)
}

impl DiscreteProblem {
    /// Python `DiscreteProblem(ev, frequency)` on the installed FP64 state.
    pub fn new(input: &HarmonicInput<'_>, frequency: f64, requested: &[f64]) -> Result<Self> {
        Self::admit(&input.facts, frequency, requested)?;
        let layout = input.layout()?;
        let clock = Clock::new(frequency, input.facts.dt)?;
        let curls = stretched_curls(input, frequency)?;
        let mut problem = Self::assemble(curls, &input.facts, clock)?;
        problem.geometry = Some(NodalGeometry {
            axes: input.axes.map(<[f64]>::to_vec),
            layout,
            ie: input.ie.to_vec(),
        });
        Ok(problem)
    }

    /// Construction from explicit stretched curls (the Python tests replace
    /// `_stretched_curls`); no nodal geometry is retained.
    pub fn from_operators(
        curls: StretchedCurls,
        facts: &HarmonicFacts<'_>,
        frequency: f64,
        requested: &[f64],
    ) -> Result<Self> {
        Self::admit(facts, frequency, requested)?;
        facts.validate()?;
        let clock = Clock::new(frequency, facts.dt)?;
        Self::assemble(curls, facts, clock)
    }

    fn admit(facts: &HarmonicFacts<'_>, frequency: f64, requested: &[f64]) -> Result<()> {
        if frequency != SF02_FREQUENCY_HZ || requested != [frequency] {
            return Err(refuse(
                Error::InvalidCoefficient,
                "SF-02 requires exactly one 60 GHz frequency",
            ));
        }
        if facts.ne + facts.nh > MAX_NATIVE_UNKNOWNS {
            return Err(refuse(
                Error::Overflow,
                "SF-02 small-fixture admission exceeded; not a convergence decision",
            ));
        }
        Ok(())
    }

    fn assemble(curls: StretchedCurls, facts: &HarmonicFacts<'_>, clock: Clock) -> Result<Self> {
        let lift = facts.lift()?;
        let dimension = lift.cols;
        if !(0 < dimension && dimension <= MAX_DIMENSION) {
            return Err(refuse(
                Error::Overflow,
                "SF-02 reduced coordinate admission exceeded",
            ));
        }
        // 1j*omega/cosine is a CPython complex quotient: (0, omega/cosine).
        let effective = C64::imag(clock.omega)
            .div_python(C64::real(clock.cosine))
            .im;
        let loss = facts.complex_loss(effective);
        let g = project_real(&lift, &facts.full_g());
        let rhs: Vec<C64> = g
            .iter()
            .map(|&x| C64::imag(x).div_numpy(C64::real(clock.omega * 50.)))
            .collect();
        let projected_ch = curls.ch.matmul(&lift);
        let projected_ce = lift.transpose().matmul(&curls.ce);
        // Disjoint orthonormal lift columns make projected local loss diagonal.
        let k = C64::imag(clock.cosine).div_python(C64::real(clock.omega));
        let lift_t = lift.transpose();
        let local: Vec<C64> = (0..dimension)
            .map(|j| {
                let mut sum = ZERO;
                for (i, v) in lift_t.row(j) {
                    sum += C64::real(v.re * v.re) * loss[i];
                }
                C64::real(-1.) + k * sum
            })
            .collect();
        let port_factor = C64::imag(clock.cosine).div_python(C64::real(clock.omega * 50.));
        let omega2 = clock.omega * clock.omega;
        let transposed_ch = projected_ch.transpose();
        let diagonal: Vec<C64> = (0..dimension)
            .map(|j| {
                // Row sums of projected_ce .* projected_ch^T.
                let mut sum = ZERO;
                let mut q = transposed_ch.indptr[j];
                for (i, a) in projected_ce.row(j) {
                    while q < transposed_ch.indptr[j + 1] && transposed_ch.indices[q] < i {
                        q += 1;
                    }
                    if q < transposed_ch.indptr[j + 1] && transposed_ch.indices[q] == i {
                        sum += a * transposed_ch.data[q];
                    }
                }
                sum.div_numpy(C64::real(omega2)) + (local[j] + port_factor.scale(g[j] * g[j]))
            })
            .collect();
        if diagonal.iter().any(|d| !d.is_finite()) || norm(&rhs) == 0. {
            return Err(refuse(
                Error::InvalidCoefficient,
                "Invalid diagonal or unrepresented source",
            ));
        }
        let largest = diagonal
            .iter()
            .map(|d| d.abs())
            .fold(f64::NEG_INFINITY, f64::max);
        let floor = (largest * f64::EPSILON).max(f64::MIN_POSITIVE);
        let scale = diagonal
            .iter()
            .map(|d| 1. / d.abs().max(floor).sqrt())
            .collect();
        Ok(Self {
            clock,
            curls,
            lift,
            dimension,
            loss,
            g,
            rhs,
            projected_ch,
            projected_ce,
            local,
            port_factor,
            diagonal,
            scale,
            ne: facts.ne,
            nh: facts.nh,
            pec: facts.pec.to_vec(),
            port_indices: facts.port_indices.to_vec(),
            zero_indices: facts
                .port_mode
                .map_or_else(Vec::new, |m| m.zero_indices.to_vec()),
            geometry: None,
            copper: facts.copper.map(|c| OwnedCopper {
                indices: c.indices.to_vec(),
                poles: c.poles.to_vec(),
                coupling: c.coupling.to_vec(),
            }),
        })
    }

    /// Exact matrix-free operator application.
    pub fn apply(&self, vector: &[C64]) -> Vec<C64> {
        let omega2 = C64::real(self.clock.omega * self.clock.omega);
        let curl = self.projected_ce.matvec(&self.projected_ch.matvec(vector));
        let mut dot = ZERO;
        for (g, v) in self.g.iter().zip(vector) {
            dot += v.scale(*g);
        }
        curl.iter()
            .zip(&self.local)
            .zip(vector)
            .zip(&self.g)
            .map(|(((c, l), v), g)| {
                (c.div_numpy(omega2) + *l * *v) + self.port_factor.scale(*g) * dot
            })
            .collect()
    }

    /// `scale * apply(scale * value)`: the operator GMRES sees.
    pub fn scaled_apply(&self, value: &[C64]) -> Vec<C64> {
        let scaled: Vec<C64> = value
            .iter()
            .zip(&self.scale)
            .map(|(v, s)| v.scale(*s))
            .collect();
        self.apply(&scaled)
            .into_iter()
            .zip(&self.scale)
            .map(|(v, s)| v.scale(*s))
            .collect()
    }

    pub fn reconstruct(&self, reduced: &[C64]) -> HarmonicArrays {
        let electric = self.lift.matvec(reduced);
        let magnetic = magnetic_from_electric(&self.curls.ch, &electric, self.clock.omega);
        let effective = C64::imag(self.clock.omega)
            .div_python(C64::real(self.clock.cosine))
            .im;
        let copper = match &self.copper {
            None => Vec::new(),
            Some(c) => {
                let nk = c.poles.len();
                let mut out = Vec::with_capacity(c.coupling.len());
                for (m, &i) in c.indices.iter().enumerate() {
                    for k in 0..nk {
                        out.push(
                            electric[i].scale(c.coupling[m * nk + k])
                                / C64::new(c.poles[k], effective),
                        );
                    }
                }
                out
            }
        };
        let rotate = |values: Vec<C64>, phase: C64| -> Vec<C64> {
            values.into_iter().map(|v| v * phase).collect()
        };
        HarmonicArrays {
            electric_cpml_initial: rotate(
                self.curls.he.matvec(&magnetic),
                C64::cis(-0.5 * self.clock.theta),
            ),
            magnetic_cpml_initial: rotate(
                self.curls.hh.matvec(&electric),
                C64::cis(-self.clock.theta),
            ),
            electric,
            magnetic,
            copper,
        }
    }

    fn residuals(&self, reduced: &[C64]) -> (f64, f64) {
        let residual: Vec<C64> = self
            .apply(reduced)
            .iter()
            .zip(&self.rhs)
            .map(|(a, b)| *a - *b)
            .collect();
        let original = relative(&residual, &self.rhs);
        let scaled_residual: Vec<C64> = residual
            .iter()
            .zip(&self.scale)
            .map(|(v, s)| v.scale(*s))
            .collect();
        let scaled_rhs: Vec<C64> = self
            .rhs
            .iter()
            .zip(&self.scale)
            .map(|(v, s)| v.scale(*s))
            .collect();
        (original, relative(&scaled_residual, &scaled_rhs))
    }

    /// Assembled sparse operator (independent assembly order).
    pub fn sparse_operator(&self) -> Csr {
        assemble_operator(&self.curls, &self.lift, &self.loss, &self.g, &self.clock)
    }

    /// `solve_sparse_control`: one fresh direct solve of the full operator.
    pub fn solve_sparse_control(&self) -> Result<(ControlReceipt, HarmonicArrays)> {
        let operator = self.sparse_operator();
        let probe = probe(self.dimension);
        let assembled = operator.matvec(&probe);
        let difference: Vec<C64> = self
            .apply(&probe)
            .iter()
            .zip(&assembled)
            .map(|(a, b)| *a - *b)
            .collect();
        let action_error = relative(&difference, &assembled);
        let lu = BandLu::factor(&operator)?;
        let reduced = lu.solve(&self.rhs);
        let (original, scaled) = self.residuals(&reduced);
        Ok((
            ControlReceipt {
                dimension: self.dimension,
                original_relative_residual: original,
                scaled_relative_residual: scaled,
                independent_sparse_action_relative_error: action_error,
                algebraic_target_passed: original <= 1e-10
                    && scaled <= 1e-11
                    && action_error <= 1e-12,
                sparse_operator_nnz: operator.nnz(),
                bandwidths: lu.bandwidths(),
            },
            self.reconstruct(&reduced),
        ))
    }

    /// Python `solve(preconditioner, ...)`: zero initial guess, explicit
    /// counts, true residuals; the restart ceiling is never convergence.
    pub fn solve(
        &self,
        preconditioner: Preconditioner,
        controls: IterativeControls,
    ) -> Result<(IterativeReceipt, HarmonicArrays)> {
        let c = controls;
        if !c.rtol.is_finite()
            || !(0. < c.rtol && c.rtol < 1.)
            || !(1..=100).contains(&c.restart)
            || !(1..=100).contains(&c.max_cycles)
        {
            return Err(refuse(
                Error::InvalidCoefficient,
                "Invalid bounded iterative controls",
            ));
        }
        if ![c.shift, c.drop_tol, c.fill_factor]
            .iter()
            .all(|x| x.is_finite())
            || c.shift <= 0.
            || !(0. ..=1.).contains(&c.drop_tol)
            || !(1. ..=12.).contains(&c.fill_factor)
        {
            return Err(refuse(
                Error::InvalidCoefficient,
                "Invalid sparse preconditioner controls",
            ));
        }
        if preconditioner != Preconditioner::Diagonal {
            return Err(refuse(
                Error::InvalidCoefficient,
                "SuperLU ILU preconditioners are not ported to Rust; use the diagonal preconditioner",
            ));
        }
        let diagonal: Vec<C64> = self
            .diagonal
            .iter()
            .zip(&self.scale)
            .map(|(d, s)| d.scale(s * s))
            .collect();
        if diagonal.iter().any(|d| d.abs() <= f64::EPSILON) {
            return Err(refuse(
                Error::InvalidCoefficient,
                "Diagonal preconditioner is singular",
            ));
        }
        let mut operator_applications = 0;
        let mut preconditioner_applications = 0;
        let b: Vec<C64> = self
            .rhs
            .iter()
            .zip(&self.scale)
            .map(|(v, s)| v.scale(*s))
            .collect();
        let GmresResult {
            solution,
            info,
            history,
        } = {
            let operator_count = &mut operator_applications;
            let preconditioner_count = &mut preconditioner_applications;
            gmres(
                self.dimension,
                |v| {
                    *operator_count += 1;
                    self.scaled_apply(v)
                },
                |v| {
                    *preconditioner_count += 1;
                    v.iter().zip(&diagonal).map(|(x, d)| *x / *d).collect()
                },
                &b,
                c.rtol,
                c.restart,
                c.max_cycles,
            )
        };
        let reduced: Vec<C64> = solution
            .iter()
            .zip(&self.scale)
            .map(|(v, s)| v.scale(*s))
            .collect();
        let (original, scaled) = self.residuals(&reduced);
        Ok((
            IterativeReceipt {
                dimension: self.dimension,
                gmres_info: info,
                inner_iterations: history.len(),
                operator_applications,
                preconditioner_applications,
                preconditioned_residual_history: history,
                original_relative_residual: original,
                scaled_relative_residual: scaled,
                algebraic_target_passed: info == 0 && original <= 1e-10 && scaled <= c.rtol,
                rhs_solution_norm_gain: norm(&reduced) / norm(&self.rhs),
            },
            self.reconstruct(&reduced),
        ))
    }
}
