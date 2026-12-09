//! H1-only manufactured 1D explicit/implicit interface reference
//! (`hybrid_1d_reference.py`).
//!
//! A dimensionless periodic Maxwell fixture, not a production solver or a
//! validation of the staggered 3D Tierens schedule. Electric nodes `x=j h` and
//! magnetic nodes `x=(j+1/2) h` share one time. The left half of E uses
//! explicit Verlet, the right half the local midpoint solve, composed
//! symmetrically with midpoint manufactured forcing; both regions share one
//! magnetic state. `interface_sign = -1` is the intentional wrong-sign
//! feedback mutation, never an admitted method. The local solve uses a dense
//! partial-pivot LU instead of SuperLU (same equation, roundoff differences).
use super::closed_pec::Csr;
use super::dense::{Dense, LocalError, LocalResult, Lu};

const K: f64 = 2. * core::f64::consts::PI;
const OMEGA: f64 = 0.7 * 2. * core::f64::consts::PI;

fn fields(xe: &[f64], xh: &[f64], time: f64) -> (Vec<f64>, Vec<f64>) {
    (
        xe.iter()
            .map(|x| (K * x).sin() * (OMEGA * time).cos())
            .collect(),
        xh.iter()
            .map(|x| -(K * x).cos() * (OMEGA * time).sin())
            .collect(),
    )
}

fn forcing(xe: &[f64], xh: &[f64], time: f64) -> (Vec<f64>, Vec<f64>) {
    (
        xe.iter()
            .map(|x| (K - OMEGA) * (K * x).sin() * (OMEGA * time).sin())
            .collect(),
        xh.iter()
            .map(|x| (K - OMEGA) * (K * x).cos() * (OMEGA * time).cos())
            .collect(),
    )
}

#[derive(Clone, Debug, PartialEq)]
pub struct ManufacturedRun {
    pub cells: usize,
    pub dx: f64,
    pub dt: f64,
    pub steps: usize,
    pub final_time: f64,
    pub local_indices: Vec<usize>,
    pub electric: Vec<f64>,
    pub magnetic: Vec<f64>,
    pub exact_electric: Vec<f64>,
    pub exact_magnetic: Vec<f64>,
    pub error: f64,
    pub interface_sign: f64,
}

pub fn manufactured_interface(
    cells: usize,
    cfl: f64,
    final_time: f64,
    interface_sign: f64,
) -> LocalResult<ManufacturedRun> {
    if cells < 8 || !cells.is_multiple_of(2) {
        return Err(LocalError::Value("an even cell count >= 8 is required"));
    }
    if ![cfl, final_time, interface_sign]
        .iter()
        .all(|x| x.is_finite())
        || !(0. < cfl && cfl < 0.5)
        || final_time <= 0.
        || (interface_sign != -1. && interface_sign != 1.)
    {
        return Err(LocalError::Value(
            "finite 0<cfl<.5, positive duration and sign +/-1 required",
        ));
    }
    let dx = 1. / cells as f64;
    let xe: Vec<f64> = (0..cells).map(|j| j as f64 * dx).collect();
    let xh: Vec<f64> = xe.iter().map(|x| x + 0.5 * dx).collect();
    // Canonical sorted rows: (i, -1/dx) and ((i+1) mod cells, 1/dx).
    let mut indptr = vec![0];
    let mut indices = Vec::new();
    let mut data = Vec::new();
    for i in 0..cells {
        let mut row = [(i, -1. / dx), ((i + 1) % cells, 1. / dx)];
        row.sort_by_key(|e| e.0);
        for (j, v) in row {
            indices.push(j);
            data.push(v);
        }
        indptr.push(indices.len());
    }
    let curl = Csr::new(cells, cells, indptr, indices, data)?;
    let local_indices: Vec<usize> = (cells / 2..cells).collect();
    let mut mask = vec![false; cells];
    for &i in &local_indices {
        mask[i] = true;
    }
    let explicit = curl.explicit_complement_raw(&mask);
    let explicit_t = explicit.transpose();
    let local = curl.select_columns(&local_indices);
    let local_t = local.transpose();
    let steps = (final_time / (cfl * dx)).ceil() as usize;
    let dt = final_time / steps as f64;
    let n = local_indices.len();
    let mut gram = Dense::zeros(n, n);
    for r in 0..local.rows {
        let range = local.indptr[r]..local.indptr[r + 1];
        for a in range.clone() {
            for b in range.clone() {
                let (i, j) = (local.indices[a], local.indices[b]);
                gram.set(i, j, gram.get(i, j) + local.data[a] * local.data[b]);
            }
        }
    }
    let scale = interface_sign * 0.25 * (dt * dt);
    let correction = gram.scale(scale);
    let factor = Lu::factor(&Dense::identity(n).add(&correction))?;
    let old_action = Dense::identity(n).sub(&correction);
    let (mut electric, mut magnetic) = fields(&xe, &xh, 0.);
    let explicit_half = |e: &mut Vec<f64>, h: &mut Vec<f64>| {
        let tau = 0.5 * dt;
        let c = 0.5 * tau;
        let de = explicit.matvec(e);
        for (hv, d) in h.iter_mut().zip(de) {
            *hv -= c * d;
        }
        let dh = explicit_t.matvec(h);
        for (ev, d) in e.iter_mut().zip(dh) {
            *ev += tau * d;
        }
        let de = explicit.matvec(e);
        for (hv, d) in h.iter_mut().zip(de) {
            *hv -= c * d;
        }
    };
    for step in 0..steps {
        let (fe, fh) = forcing(&xe, &xh, (step as f64 + 0.5) * dt);
        for (e, f) in electric.iter_mut().zip(&fe) {
            *e += 0.5 * dt * f;
        }
        for (h, f) in magnetic.iter_mut().zip(&fh) {
            *h += 0.5 * dt * f;
        }
        explicit_half(&mut electric, &mut magnetic);
        let old_local: Vec<f64> = local_indices.iter().map(|&i| electric[i]).collect();
        let action = old_action.matvec(&old_local);
        let coupling = local_t.matvec(&magnetic);
        let rhs: Vec<f64> = action
            .iter()
            .zip(&coupling)
            .map(|(a, c)| a + dt * c)
            .collect();
        let new_local = factor.solve_vector(&rhs);
        let sum: Vec<f64> = old_local
            .iter()
            .zip(&new_local)
            .map(|(a, b)| a + b)
            .collect();
        let feedback = local.matvec(&sum);
        let c = interface_sign * 0.5 * dt;
        for (h, f) in magnetic.iter_mut().zip(feedback) {
            *h -= c * f;
        }
        for (&i, v) in local_indices.iter().zip(new_local) {
            electric[i] = v;
        }
        explicit_half(&mut electric, &mut magnetic);
        for (e, f) in electric.iter_mut().zip(&fe) {
            *e += 0.5 * dt * f;
        }
        for (h, f) in magnetic.iter_mut().zip(&fh) {
            *h += 0.5 * dt * f;
        }
    }
    let (exact_electric, exact_magnetic) = fields(&xe, &xh, final_time);
    let mut delta = 0.;
    let mut norm = 0.;
    for (a, b) in electric
        .iter()
        .chain(&magnetic)
        .zip(exact_electric.iter().chain(&exact_magnetic))
    {
        delta += (a - b) * (a - b);
        norm += b * b;
    }
    Ok(ManufacturedRun {
        cells,
        dx,
        dt,
        steps,
        final_time,
        local_indices,
        electric,
        magnetic,
        exact_electric,
        exact_magnetic,
        error: delta.sqrt() / norm.sqrt(),
        interface_sign,
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct RefinementStudy {
    pub levels: Vec<usize>,
    pub errors: Vec<f64>,
    pub orders: Vec<f64>,
    pub runs: Vec<ManufacturedRun>,
}

/// Fixed physical duration/CFL; successive observed orders.
pub fn refinement_study(
    levels: &[usize],
    cfl: f64,
    final_time: f64,
    interface_sign: f64,
) -> LocalResult<RefinementStudy> {
    if levels.len() < 3 || levels.windows(2).any(|w| w[1] <= w[0]) {
        return Err(LocalError::Value(
            "at least three strictly increasing cell counts required",
        ));
    }
    let runs = levels
        .iter()
        .map(|&l| manufactured_interface(l, cfl, final_time, interface_sign))
        .collect::<LocalResult<Vec<_>>>()?;
    let errors: Vec<f64> = runs.iter().map(|r| r.error).collect();
    let orders = (0..levels.len() - 1)
        .map(|i| (errors[i] / errors[i + 1]).ln() / (levels[i + 1] as f64 / levels[i] as f64).ln())
        .collect();
    Ok(RefinementStudy {
        levels: levels.to_vec(),
        errors,
        orders,
        runs,
    })
}
