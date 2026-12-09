//! Sparse modal lifting, port termination and power-normalized scattering.

use super::transfer::PortTransfer;
use crate::fem::DofMap;
use crate::solve::SolverFactory;
#[cfg(feature = "harp-lu")]
use crate::solve::direct::solve_verified;
use crate::sparse::Csr;
use crate::{C64, FemError, MU0, Result};
use std::collections::BTreeMap;
use std::f64::consts::TAU;

const TOLERANCE: f64 = 1e-10;
const REFINEMENTS: u32 = 3;

/// A transferred mode associated with a boundary label.
#[derive(Clone, Copy, Debug)]
pub struct PortMode<'a> {
    /// Label of the port on which this mode is supported.
    pub port_label: u32,
    /// Transferred fields in the same numbering as the system matrix.
    pub transfer: &'a PortTransfer,
}

/// A terminated operator in interior-then-modal coordinates.
#[derive(Clone, Debug)]
pub struct ModalSystem {
    /// The Galerkin reduction Pᴴ A P with the modal boundary form added.
    pub reduced: Csr<C64>,
    /// Modal columns in input order, identified by port and zero-based index on that port.
    pub columns: Vec<(u32, usize)>,
    /// Free DOFs off every modal port, in ascending full numbering.
    pub interior: Vec<u32>,
    /// Number of interior coordinates preceding the modal columns.
    pub n_interior: usize,
    boundary_rows: Vec<Vec<C64>>,
}

/// Scattering matrix and verified solutions for all incident modes.
#[derive(Clone, Debug)]
pub struct SResult {
    /// Power-normalized scattering matrix. Rows are outgoing and columns are incident.
    pub s: Vec<Vec<C64>>,
    /// Full-numbering electric field coefficients, one vector per excitation.
    pub fields: Vec<Vec<C64>>,
    /// Relative residuals against the terminated equation, one per excitation.
    pub residuals: Vec<f64>,
}

fn j_omega_mu(frequency_hz: f64) -> Result<C64> {
    let scale = TAU * frequency_hz * MU0;
    if !scale.is_finite() || scale <= 0.0 {
        return Err(FemError::Invalid(
            "modal frequency must give a finite positive angular frequency times MU0".into(),
        ));
    }
    Ok(C64::new(0.0, scale))
}

#[derive(Clone, Copy)]
enum LiftRow {
    Fixed,
    Interior(usize),
    Port(usize),
}

struct Lift<'a> {
    rows: Vec<LiftRow>,
    interior: Vec<u32>,
    columns: Vec<(u32, usize)>,
    groups: Vec<Vec<usize>>,
    group_of: Vec<usize>,
    modes: &'a [PortMode<'a>],
}

impl<'a> Lift<'a> {
    fn new(map: &DofMap, modes: &'a [PortMode<'a>]) -> Result<Self> {
        if map.free.len() != map.ndof || modes.is_empty() {
            return Err(FemError::Invalid(
                "modal lift needs a full free mask and at least one port mode".into(),
            ));
        }
        if map.ndof > u32::MAX as usize {
            return Err(FemError::Refused(
                "modal lift DOFs exceed u32 indexing".into(),
            ));
        }
        let mut rows = vec![LiftRow::Fixed; map.ndof];
        let mut label_groups = BTreeMap::new();
        let mut groups: Vec<Vec<usize>> = Vec::new();
        let mut group_of = Vec::with_capacity(modes.len());
        let mut columns = Vec::with_capacity(modes.len());
        for (m, mode) in modes.iter().enumerate() {
            let t = mode.transfer;
            if t.port_label != mode.port_label
                || t.electric_trace.len() != map.ndof
                || t.magnetic_load.len() != map.ndof
                || t.port_dofs.is_empty()
                || t.port_dofs.windows(2).any(|d| d[0] >= d[1])
                || t.port_dofs.last().is_some_and(|&d| d as usize >= map.ndof)
            {
                return Err(FemError::Invalid(
                    "invalid port label, trace support, or transfer dimensions".into(),
                ));
            }
            let group = *label_groups.entry(mode.port_label).or_insert_with(|| {
                groups.push(Vec::new());
                groups.len() - 1
            });
            if let Some(&first) = groups[group].first() {
                if t.port_dofs != modes[first].transfer.port_dofs {
                    return Err(FemError::Invalid(
                        "modes on a port must have the same geometric trace support".into(),
                    ));
                }
            } else {
                for &d in &t.port_dofs {
                    let d = d as usize;
                    if map.free[d] {
                        if matches!(rows[d], LiftRow::Port(_)) {
                            return Err(FemError::Invalid(format!(
                                "free trace DOF {d} is shared by different ports"
                            )));
                        }
                        rows[d] = LiftRow::Port(group);
                    }
                }
            }
            if t.electric_trace
                .iter()
                .chain(&t.magnetic_load)
                .any(|z| !z.is_finite())
                || !t.flux.is_finite()
            {
                return Err(FemError::Invalid(
                    "modal trace, load and flux must be finite".into(),
                ));
            }
            if t.flux.re <= 0.0 {
                return Err(FemError::Refused(
                    "mode must have positive incident flux".into(),
                ));
            }
            let mut nonzero = false;
            let mut flux = C64::ZERO;
            for (d, (&coefficient, row)) in t.electric_trace.iter().zip(&rows).enumerate() {
                if coefficient != C64::ZERO {
                    if !matches!(*row, LiftRow::Port(p) if p == group) {
                        return Err(FemError::Invalid(format!(
                            "electric trace at DOF {d} violates its port support or free mask"
                        )));
                    }
                    nonzero = true;
                    flux += coefficient.conj() * t.magnetic_load[d];
                }
            }
            if !nonzero {
                return Err(FemError::Refused(
                    "mode has a zero electric lift column".into(),
                ));
            }
            if !flux.is_finite() {
                return Err(FemError::Numerical(
                    "nonfinite modal trace and load pairing".into(),
                ));
            }
            if flux.re <= 0.0 {
                return Err(FemError::Refused(
                    "modal boundary diagonal needs positive incident power".into(),
                ));
            }
            let scale = t.flux.re.abs().max(t.flux.im.abs());
            if (flux / scale - t.flux / scale).norm() > TOLERANCE {
                return Err(FemError::Invalid(
                    "reported modal flux differs from trace and load pairing".into(),
                ));
            }
            columns.push((mode.port_label, groups[group].len()));
            groups[group].push(m);
            group_of.push(group);
        }
        let mut interior = Vec::new();
        for (d, (row, &free)) in rows.iter_mut().zip(&map.free).enumerate() {
            if free && matches!(*row, LiftRow::Fixed) {
                *row = LiftRow::Interior(interior.len());
                interior.push(d as u32);
            }
        }
        if interior.len().saturating_add(modes.len()) > u32::MAX as usize {
            return Err(FemError::Refused(
                "modal coordinates exceed u32 indexing".into(),
            ));
        }
        Ok(Self {
            rows,
            interior,
            columns,
            groups,
            group_of,
            modes,
        })
    }

    fn len(&self) -> usize {
        self.interior.len() + self.modes.len()
    }

    fn check_system(&self, sys: &ModalSystem) -> Result<()> {
        if sys.n_interior != self.interior.len()
            || sys.interior != self.interior
            || sys.columns != self.columns
            || sys.reduced.nrows != self.len()
            || sys.reduced.ncols != self.len()
            || sys.boundary_rows.len() != self.modes.len()
            || sys
                .boundary_rows
                .iter()
                .zip(&self.group_of)
                .any(|(row, &group)| row.len() != self.groups[group].len())
        {
            return Err(FemError::Invalid(
                "modal system does not match its supplied map and modes".into(),
            ));
        }
        validate_reduced(&sys.reduced)
    }

    fn for_row(&self, d: usize, mut visit: impl FnMut(usize, C64)) {
        match self.rows[d] {
            LiftRow::Fixed => {}
            LiftRow::Interior(i) => visit(i, C64::ONE),
            LiftRow::Port(p) => {
                for &m in &self.groups[p] {
                    let value = self.modes[m].transfer.electric_trace[d];
                    if value != C64::ZERO {
                        visit(self.interior.len() + m, value);
                    }
                }
            }
        }
    }

    fn add_product_row(&self, a: &Csr<C64>, full: usize, left: C64, out: &mut SparseRow) {
        for p in a.indptr[full]..a.indptr[full + 1] {
            let value = left * a.data[p];
            if value != C64::ZERO {
                self.for_row(a.indices[p] as usize, |col, right| {
                    out.add(col, value * right)
                });
            }
        }
    }

    fn boundary(&self, m: usize, n: usize, scale: C64) -> C64 {
        let t = self.modes[m].transfer;
        let load = &self.modes[n].transfer.magnetic_load;
        let flux: C64 = t
            .port_dofs
            .iter()
            .map(|&d| {
                let d = d as usize;
                t.electric_trace[d].conj() * load[d]
            })
            .sum();
        scale * flux
    }

    fn excitation(&self, sys: &ModalSystem, j: usize, scale: C64) -> Result<Vec<C64>> {
        let incident = self
            .modes
            .get(j)
            .ok_or_else(|| FemError::Invalid("excited modal column is out of range".into()))?;
        let mut projected = vec![C64::ZERO; self.len()];
        for (d, &value) in incident.transfer.magnetic_load.iter().enumerate() {
            if value != C64::ZERO {
                self.for_row(d, |i, coefficient| {
                    projected[i] += coefficient.conj() * value
                });
            }
        }
        for value in &mut projected {
            *value *= 2.0 * scale;
        }
        let mut expected = vec![C64::ZERO; self.len()];
        for &m in &self.groups[self.group_of[j]] {
            expected[self.interior.len() + m] = 2.0 * sys.boundary_rows[m][self.columns[j].1];
        }
        let reference_scale = expected
            .iter()
            .fold(0.0_f64, |scale, z| scale.max(z.re.abs()).max(z.im.abs()));
        let norm = |x: C64| x.re.hypot(x.im);
        let (mut difference, mut reference) = (0.0_f64, 0.0_f64);
        for (&actual, &want) in projected.iter().zip(&expected) {
            difference = difference.hypot(norm((actual - want) / reference_scale));
            reference = reference.hypot(norm(want / reference_scale));
        }
        let relative = difference / reference;
        if !relative.is_finite() || relative > TOLERANCE {
            return Err(FemError::Numerical(format!(
                "projected modal excitation mismatch (relative error {relative:e})"
            )));
        }
        Ok(projected)
    }

    fn expand(&self, q: &[C64]) -> Result<Vec<C64>> {
        let mut field = vec![C64::ZERO; self.rows.len()];
        for (d, value) in field.iter_mut().enumerate() {
            self.for_row(d, |i, coefficient| *value += coefficient * q[i]);
            if !value.is_finite() {
                return Err(FemError::Numerical(
                    "nonfinite lifted electric field".into(),
                ));
            }
        }
        Ok(field)
    }
}

// Reuse one sparse accumulator across the output rows. Only touched columns
// are sorted and reset, so work stays proportional to the contributing entries.
struct SparseRow {
    touched: Vec<u32>,
    present: Vec<bool>,
    values: Vec<C64>,
}

impl SparseRow {
    fn new(n: usize) -> Self {
        Self {
            touched: Vec::new(),
            present: vec![false; n],
            values: vec![C64::ZERO; n],
        }
    }

    fn add(&mut self, col: usize, value: C64) {
        if !self.present[col] {
            self.present[col] = true;
            self.touched.push(col as u32);
        }
        self.values[col] += value;
    }

    fn append_to(&mut self, a: &mut Csr<C64>, row: usize) {
        self.touched.sort_unstable();
        for col in self.touched.drain(..) {
            let k = col as usize;
            self.present[k] = false;
            let value = std::mem::take(&mut self.values[k]);
            if value != C64::ZERO {
                a.indices.push(col);
                a.data.push(value);
            }
        }
        a.indptr[row + 1] = a.data.len();
    }
}

fn validate_reduced(a: &Csr<C64>) -> Result<()> {
    a.validate()?;
    if !a.all_finite() {
        return Err(FemError::Numerical("nonfinite terminated equation".into()));
    }
    if let Some(i) = a
        .indptr
        .windows(2)
        .position(|p| a.data[p[0]..p[1]].iter().all(|&v| v == C64::ZERO))
    {
        return Err(FemError::Refused(format!(
            "structurally empty reduced equation row {i}"
        )));
    }
    Ok(())
}

/// Form Pᴴ A P directly from full CSR entries and add the same-port modal blocks.
pub fn terminate(
    a_full: &Csr<C64>,
    map: &DofMap,
    modes: &[PortMode<'_>],
    frequency_hz: f64,
) -> Result<ModalSystem> {
    if a_full.nrows != map.ndof || a_full.ncols != map.ndof {
        return Err(FemError::Invalid(
            "modal matrix and DOF map dimensions differ".into(),
        ));
    }
    a_full.validate()?;
    if !a_full.all_finite() {
        return Err(FemError::Invalid("full modal matrix must be finite".into()));
    }
    let scale = j_omega_mu(frequency_hz)?;
    let lift = Lift::new(map, modes)?;
    let n_interior = lift.interior.len();
    let mut reduced = Csr::zeros(lift.len(), lift.len());
    let mut row = SparseRow::new(lift.len());
    let mut boundary_rows = Vec::with_capacity(modes.len());
    for (i, &d) in lift.interior.iter().enumerate() {
        lift.add_product_row(a_full, d as usize, C64::ONE, &mut row);
        row.append_to(&mut reduced, i);
    }
    for (m, mode) in modes.iter().enumerate() {
        let group = &lift.groups[lift.group_of[m]];
        let mut boundary_row = Vec::with_capacity(group.len());
        for &d in &mode.transfer.port_dofs {
            let d = d as usize;
            let left = mode.transfer.electric_trace[d].conj();
            if left != C64::ZERO {
                lift.add_product_row(a_full, d, left, &mut row);
            }
        }
        for &n in group {
            let b = lift.boundary(m, n, scale);
            if !b.is_finite() {
                return Err(FemError::Numerical(
                    "nonfinite modal boundary coefficient".into(),
                ));
            }
            if m == n && b.im <= 0.0 {
                return Err(FemError::Refused(
                    "modal boundary diagonal needs positive incident power".into(),
                ));
            }
            row.add(n_interior + n, b);
            boundary_row.push(b);
        }
        row.append_to(&mut reduced, n_interior + m);
        boundary_rows.push(boundary_row);
    }
    validate_reduced(&reduced)?;
    Ok(ModalSystem {
        reduced,
        columns: lift.columns,
        interior: lift.interior,
        n_interior,
        boundary_rows,
    })
}

/// Project the incident magnetic source and verify its same-port boundary identity.
pub fn excitation(
    sys: &ModalSystem,
    a_full_map: &DofMap,
    modes: &[PortMode<'_>],
    j: usize,
    frequency_hz: f64,
) -> Result<Vec<C64>> {
    let lift = Lift::new(a_full_map, modes)?;
    lift.check_system(sys)?;
    lift.excitation(sys, j, j_omega_mu(frequency_hz)?)
}

/// Factor the terminated matrix once and solve every excitation with verified residuals.
pub fn solve_s_parameters(
    sys: &ModalSystem,
    map: &DofMap,
    modes: &[PortMode<'_>],
    frequency_hz: f64,
    factory: &dyn SolverFactory<C64>,
) -> Result<SResult> {
    let lift = Lift::new(map, modes)?;
    lift.check_system(sys)?;
    let scale = j_omega_mu(frequency_hz)?;
    let n = modes.len();
    let powers: Vec<_> = modes.iter().map(|m| m.transfer.flux.re.sqrt()).collect();
    let mut result = SResult {
        s: vec![vec![C64::ZERO; n]; n],
        fields: Vec::with_capacity(n),
        residuals: Vec::with_capacity(n),
    };
    let factor = factory.factor(&sys.reduced)?;
    for (j, &incident) in powers.iter().enumerate() {
        let rhs = lift.excitation(sys, j, scale)?;
        let (q, residual) = verified_solution(&sys.reduced, &rhs, factor.as_ref())?;
        for (i, (row, &outgoing)) in result.s.iter_mut().zip(&powers).enumerate() {
            let value = (q[sys.n_interior + i] - f64::from(i == j)) * (outgoing / incident);
            if !value.is_finite() {
                return Err(FemError::Numerical(
                    "nonfinite scattering coefficient".into(),
                ));
            }
            row[j] = value;
        }
        result.fields.push(lift.expand(&q)?);
        result.residuals.push(residual);
    }
    Ok(result)
}

#[cfg(feature = "harp-lu")]
fn verified_solution(
    a: &Csr<C64>,
    rhs: &[C64],
    solver: &dyn crate::solve::LinearSolver<C64>,
) -> Result<(Vec<C64>, f64)> {
    let (q, receipt) = solve_verified(a, rhs, solver, REFINEMENTS, TOLERANCE)?;
    Ok((q, receipt.relative_residual))
}

// The shared verifier lives behind harp-lu. Preserve verification for other
// factories when that feature is disabled.
#[cfg(not(feature = "harp-lu"))]
fn verified_solution(
    a: &Csr<C64>,
    rhs: &[C64],
    solver: &dyn crate::solve::LinearSolver<C64>,
) -> Result<(Vec<C64>, f64)> {
    if solver.n() != a.nrows {
        return Err(FemError::Invalid("modal solver dimension mismatch".into()));
    }
    let mut q = vec![C64::ZERO; rhs.len()];
    let mut residual = vec![C64::ZERO; rhs.len()];
    let mut correction = vec![C64::ZERO; rhs.len()];
    let scale = rhs
        .iter()
        .fold(0.0_f64, |scale, z| scale.max(z.re.abs()).max(z.im.abs()));
    let scaled_norm = |x: &[C64]| {
        x.iter().fold(0.0_f64, |acc, z| {
            acc.hypot(z.re / scale).hypot(z.im / scale)
        })
    };
    solver.solve(rhs, &mut q)?;
    for i in 0..=REFINEMENTS {
        a.matvec(&q, &mut residual)?;
        for (r, &b) in residual.iter_mut().zip(rhs) {
            *r = b - *r;
        }
        let relative = scaled_norm(&residual) / scaled_norm(rhs);
        if relative.is_finite() && relative <= TOLERANCE {
            return Ok((q, relative));
        }
        if !relative.is_finite() || i == REFINEMENTS {
            return Err(FemError::Numerical(format!(
                "modal solve residual {relative:e} exceeds tolerance"
            )));
        }
        solver.solve(&residual, &mut correction)?;
        for (v, &delta) in q.iter_mut().zip(&correction) {
            *v += delta;
        }
    }
    Err(FemError::Numerical(
        "modal solve verification did not complete".into(),
    ))
}

/// Return Γ for a one-port, one-mode system.
pub fn reflection(
    sys: &ModalSystem,
    map: &DofMap,
    mode: &PortMode<'_>,
    frequency_hz: f64,
    factory: &dyn SolverFactory<C64>,
) -> Result<C64> {
    Ok(solve_s_parameters(sys, map, std::slice::from_ref(mode), frequency_hz, factory)?.s[0][0])
}
