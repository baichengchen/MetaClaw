//! Small independent reduced-algebra references from whole_device_core and the
//! offline TSQR utility of whole_device_offline. `dense_reduced_states` is the
//! original column-by-column dense solve; `midpoint` the passive reduced
//! implicit-midpoint transient (no claim of matching native leapfrog at finite
//! dt); `campaign_break_even` the strict campaign win count. None of these
//! touches a full-grid field, basis or saved spectrum.
use super::{
    family_law::{check, householder_r},
    preparation::AffineCoefficients,
    response::Complex64,
};
use nalgebra::{DMatrix, DVector};

const MAX_FREQUENCIES: usize = 16384;

/// Original `frequencies_checked`: a nonempty bounded vector of positive finite
/// frequencies. The prepared band is NOT checked here, as in the original.
pub fn frequencies_checked(frequencies: &[f64]) -> Result<(), String> {
    if frequencies.is_empty()
        || frequencies.len() > MAX_FREQUENCIES
        || frequencies.iter().any(|f| !f.is_finite() || *f <= 0.)
    {
        return Err(
            "A nonempty vector of positive frequencies is required; DC is not admitted".into(),
        );
    }
    Ok(())
}

fn assemble(model: &AffineCoefficients, width: f64) -> Result<(Vec<f64>, Vec<f64>), String> {
    let n = model.rank();
    let mut m = vec![0.; n * n];
    let mut r = vec![0.; n * n];
    model
        .assemble_into(width, &mut m, &mut r)
        .map_err(|_| "Parameter outside prepared interval; extrapolation is prohibited")?;
    Ok((m, r))
}

/// Independent reduced reference: states (rank x frequencies, row-major) of
/// (2 pi i f M + A0) q = b / z0 with A0 = -J + R + b b^T / z0.
pub fn dense_reduced_states(
    model: &AffineCoefficients,
    width: f64,
    frequencies: &[f64],
) -> Result<Vec<Complex64>, String> {
    frequencies_checked(frequencies)?;
    let n = model.rank();
    let (m, r) = assemble(model, width)?;
    let (b, j, z0) = (model.terminal(), model.skew(), model.z0());
    let a0: Vec<f64> = (0..n * n)
        .map(|k| (-j[k] + r[k]) + b[k / n] * b[k % n] / z0)
        .collect();
    let rhs = DVector::from_fn(n, |i, _| Complex64::new(b[i] / z0, 0.));
    let mut states = vec![Complex64::new(0., 0.); n * frequencies.len()];
    for (column, &f) in frequencies.iter().enumerate() {
        let omega = core::f64::consts::TAU * f;
        let matrix = DMatrix::from_fn(n, n, |i, k| {
            Complex64::new(a0[i * n + k], omega * m[i * n + k])
        });
        let solution = matrix
            .lu()
            .solve(&rhs)
            .ok_or("Singular reduced dense reference system")?;
        for i in 0..n {
            if !solution[i].re.is_finite() || !solution[i].im.is_finite() {
                return Err("Nonfinite reduced dense reference state".into());
            }
            states[i * frequencies.len() + column] = solution[i];
        }
    }
    Ok(states)
}

/// Passive reduced implicit-midpoint transient result.
pub struct Midpoint {
    /// (samples + 1) x rank, row-major; row 0 is the initial state.
    pub states: Vec<f64>,
    pub energy: Vec<f64>,
    pub voltage: Vec<f64>,
    pub factorization_count: usize,
    pub solve_count: usize,
}

/// `source_midpoint[k]` is the real Thevenin voltage at (k+1/2) dt. One LU of
/// M - dt/2 A is reused, A = J - R - b b^T / z0. A separate time-step study is
/// required before any accuracy statement.
pub fn midpoint(
    model: &AffineCoefficients,
    width: f64,
    dt: f64,
    source_midpoint: &[f64],
    initial_state: Option<&[f64]>,
    mut cancel: impl FnMut() -> bool,
) -> Result<Midpoint, String> {
    check(&mut cancel)?;
    if !dt.is_finite() || dt <= 0. {
        return Err("dt must be positive".into());
    }
    if source_midpoint.iter().any(|x| !x.is_finite()) {
        return Err("source_midpoint contains nonfinite values".into());
    }
    if source_midpoint.is_empty() {
        return Err("source_midpoint must be a nonempty vector".into());
    }
    let n = model.rank();
    let (m, r) = assemble(model, width)?;
    let (b, j, z0) = (model.terminal(), model.skew(), model.z0());
    let a: Vec<f64> = (0..n * n)
        .map(|k| j[k] - (r[k] + b[k / n] * b[k % n] / z0))
        .collect();
    let mut q = match initial_state {
        None => vec![0.; n],
        Some(v) => {
            if v.iter().any(|x| !x.is_finite()) {
                return Err("initial_state contains nonfinite values".into());
            }
            if v.len() != n {
                return Err("Wrong initial reduced-state dimension".into());
            }
            v.to_vec()
        }
    };
    let left = DMatrix::from_fn(n, n, |i, k| m[i * n + k] - 0.5 * dt * a[i * n + k]);
    let right: Vec<f64> = (0..n * n).map(|k| m[k] + 0.5 * dt * a[k]).collect();
    let lu = left.lu();
    // The original lu_factor warning is raised only for an exactly zero pivot.
    if lu.u().diagonal().iter().any(|&d| d == 0. || !d.is_finite()) {
        return Err("Singular reduced midpoint system".into());
    }
    let mut states = Vec::with_capacity((source_midpoint.len() + 1) * n);
    states.extend_from_slice(&q);
    let mut rhs = DVector::zeros(n);
    for (k, &u) in source_midpoint.iter().enumerate() {
        if k % 32 == 0 {
            check(&mut cancel)?;
        }
        for i in 0..n {
            let product: f64 = (0..n).map(|l| right[i * n + l] * q[l]).sum();
            rhs[i] = product + dt * b[i] * u / z0;
        }
        let next = lu.solve(&rhs).ok_or("Singular reduced midpoint system")?;
        if next.iter().any(|x| !x.is_finite()) {
            return Err("Nonfinite reduced midpoint response".into());
        }
        q.copy_from_slice(next.as_slice());
        states.extend_from_slice(&q);
    }
    let rows = source_midpoint.len() + 1;
    let mut energy = Vec::with_capacity(rows);
    let mut voltage = Vec::with_capacity(rows);
    for row in states.chunks_exact(n) {
        let mut e = 0.;
        for i in 0..n {
            for l in 0..n {
                e += row[i] * m[i * n + l] * row[l];
            }
        }
        energy.push(0.5 * e);
        voltage.push(row.iter().zip(b).map(|(x, y)| x * y).sum());
    }
    check(&mut cancel)?;
    Ok(Midpoint {
        states,
        energy,
        voltage,
        factorization_count: 1,
        solve_count: source_midpoint.len(),
    })
}

/// Strict campaign win: K (direct - reduced) > extra preparation. None when
/// the reduced query has no per-query slope advantage.
pub fn campaign_break_even(
    preparation_extra: f64,
    direct_query: f64,
    reduced_query: f64,
) -> Result<Option<u64>, String> {
    if !preparation_extra.is_finite()
        || !direct_query.is_finite()
        || !reduced_query.is_finite()
        || preparation_extra < 0.
        || direct_query <= 0.
        || reduced_query < 0.
    {
        return Err("Invalid cost inputs".into());
    }
    let gap = direct_query - reduced_query;
    if gap <= 0. {
        return Ok(None);
    }
    let count = (preparation_extra / gap).floor() + 1.;
    if !count.is_finite() || count >= u64::MAX as f64 {
        return Err("Invalid cost inputs".into());
    }
    Ok(Some((count as u64).max(1)))
}

/// Original `tsqr_factor`: row-streamed Householder R of the stacked blocks.
/// Each block is (rows, row-major values) with a common column count. Returns
/// (factor rows, row-major factor). All tall work stays offline.
pub fn tsqr_factor<'a>(
    blocks: impl IntoIterator<Item = (usize, &'a [f64])>,
    columns: usize,
    mut cancel: impl FnMut() -> bool,
) -> Result<(usize, Vec<f64>), String> {
    let mut factor: Option<DMatrix<f64>> = None;
    for (rows, values) in blocks {
        check(&mut cancel)?;
        if columns == 0 || rows.checked_mul(columns) != Some(values.len()) {
            return Err("Invalid streamed residual block".into());
        }
        if values.iter().any(|x| !x.is_finite()) {
            return Err("Invalid streamed residual block".into());
        }
        let block = DMatrix::from_row_slice(rows, columns, values);
        let stacked = match factor.take() {
            None => block,
            Some(f) => {
                let mut s = DMatrix::zeros(f.nrows() + rows, columns);
                s.rows_mut(0, f.nrows()).copy_from(&f);
                s.rows_mut(f.nrows(), rows).copy_from(&block);
                s
            }
        };
        factor = Some(householder_r(stacked));
    }
    let f = factor.ok_or("No residual rows supplied")?;
    let rows = f.nrows();
    let mut out = Vec::with_capacity(rows * columns);
    for i in 0..rows {
        for k in 0..columns {
            out.push(f[(i, k)]);
        }
    }
    Ok((rows, out))
}
