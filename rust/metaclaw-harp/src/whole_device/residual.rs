//! Original whole_device_residual row blocks and TSQR. The complete native
//! equation residual is preserved without normal-equation Gram subtraction.
//! Preparation is offline; only the small factor enters online FrozenEvidence.
use super::{
    accuracy::ResidualInput,
    native::NativeError,
    offline::{Projection, ProjectionError},
    preparation::AffineCoefficients,
    width::WidthFamily,
};
use nalgebra::DMatrix;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResidualError {
    Shape,
    Owner,
    Interval,
    Budget,
    NonFinite,
    Cancelled,
    Native(NativeError),
    Projection(ProjectionError),
}
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub row_chunk: usize,
    pub maximum_additional_bytes: usize,
    pub maximum_factor_bytes: usize,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            row_chunk: 8192,
            maximum_additional_bytes: 2 * 1024 * 1024 * 1024,
            maximum_factor_bytes: 512 * 1024 * 1024,
        }
    }
}
#[derive(Clone, Copy, Debug)]
pub struct Report {
    pub rank: usize,
    pub full_dimension: usize,
    pub columns: usize,
    pub rows: usize,
    pub blocks: usize,
    pub additional_bytes_estimate: usize,
    pub factor_bytes: usize,
}
pub struct ResidualFactor {
    interval: [f64; 2],
    values: Vec<f64>,
    rows: usize,
    report: Report,
    mass: [Vec<f64>; 2],
    loss: [Vec<f64>; 2],
    skew: Vec<f64>,
    terminal: Vec<f64>,
}
fn check(cancel: &mut impl FnMut() -> bool) -> Result<(), ResidualError> {
    if cancel() {
        Err(ResidualError::Cancelled)
    } else {
        Ok(())
    }
}
fn row_major(matrix: &DMatrix<f64>) -> Vec<f64> {
    (0..matrix.nrows())
        .flat_map(|i| (0..matrix.ncols()).map(move |j| matrix[(i, j)]))
        .collect()
}
impl ResidualFactor {
    /// Requires the same descriptor owner. Memory accounts for new arrays and
    /// conservative QR workspace; caller additionally admits live RSS and host
    /// availability. Cancellation can include the caller's original deadline.
    pub fn prepare(
        projection: &Projection<'_, '_>,
        family: &WidthFamily<'_, '_>,
        index: usize,
        limits: Limits,
        mut cancel: impl FnMut() -> bool,
    ) -> Result<Self, ResidualError> {
        let d = projection.descriptor();
        if !core::ptr::eq(d, family.descriptor()) {
            return Err(ResidualError::Owner);
        }
        if index >= family.knots().len() - 1 {
            return Err(ResidualError::Interval);
        }
        if limits.row_chunk == 0
            || limits.maximum_additional_bytes == 0
            || limits.maximum_factor_bytes == 0
            || limits.maximum_factor_bytes > 512 * 1024 * 1024
        {
            return Err(ResidualError::Budget);
        }
        let n = d.dimension();
        let rank = projection.rank();
        let columns = 1 + 5 * rank;
        let ne = d.electric_indices().len();
        let nh = d.magnetic_indices().len();
        let chunk = limits.row_chunk.min(ne.max(nh));
        let factor_rows = columns.min(n);
        let factor_bytes = factor_rows
            .checked_mul(columns)
            .and_then(|n| n.checked_mul(8))
            .ok_or(ResidualError::Budget)?;
        let estimate = (|| {
            let vectors = n.checked_mul(64)?;
            let sparse = d
                .curl_values()
                .len()
                .checked_mul(32)?
                .checked_add((ne + 1).checked_mul(16)?)?;
            let qr = chunk
                .checked_add(columns)?
                .checked_mul(columns)?
                .checked_mul(5 * 8)?;
            let row_work = chunk.checked_mul(rank)?.checked_mul(4 * 8)?;
            let binding = rank.checked_mul(rank)?.checked_mul(5 * 8)?;
            vectors
                .checked_add(sparse)?
                .checked_add(qr)?
                .checked_add(row_work)?
                .checked_add(binding)?
                .checked_add(factor_bytes)
        })()
        .ok_or(ResidualError::Budget)?;
        if estimate > limits.maximum_additional_bytes || factor_bytes > limits.maximum_factor_bytes
        {
            return Err(ResidualError::Budget);
        }
        check(&mut cancel)?;
        let mut m0 = vec![0.; n];
        let mut r0 = m0.clone();
        let mut m1 = m0.clone();
        let mut r1 = m0.clone();
        family
            .coefficients_into(family.knots()[index], &mut m0, &mut r0)
            .map_err(ResidualError::Native)?;
        family
            .coefficients_into(family.knots()[index + 1], &mut m1, &mut r1)
            .map_err(ResidualError::Native)?;
        let mut offsets = vec![0; ne + 1];
        for &e in d.curl_columns() {
            offsets[e + 1] += 1;
        }
        for e in 1..offsets.len() {
            offsets[e] += offsets[e - 1];
        }
        let mut next = offsets.clone();
        let mut hcolumns = vec![0; d.curl_values().len()];
        let mut transposed = vec![0.; hcolumns.len()];
        for h in 0..nh {
            if h % 1024 == 0 {
                check(&mut cancel)?;
            }
            for p in d.curl_offsets()[h]..d.curl_offsets()[h + 1] {
                let e = d.curl_columns()[p];
                let q = next[e];
                next[e] += 1;
                hcolumns[q] = h;
                transposed[q] = d.curl_values()[p];
            }
        }
        let (ve, re) = projection.electric_basis();
        let (vh, rh) = projection.magnetic_basis();
        let mut factor = DMatrix::zeros(0, columns);
        let mut processed = 0;
        let mut blocks = 0;
        for (
            basis,
            own_rank,
            offset,
            start,
            other,
            other_rank,
            joffset,
            csr_offsets,
            csr_columns,
            csr_values,
            sign,
        ) in [
            (
                ve,
                re,
                0,
                0,
                vh,
                rh,
                re,
                offsets.as_slice(),
                hcolumns.as_slice(),
                transposed.as_slice(),
                1.,
            ),
            (
                vh,
                rh,
                re,
                ne,
                ve,
                re,
                0,
                d.curl_offsets(),
                d.curl_columns(),
                d.curl_values(),
                -1.,
            ),
        ] {
            let count = basis.len() / own_rank;
            for lo in (0..count).step_by(chunk) {
                check(&mut cancel)?;
                let rows = (count - lo).min(chunk);
                let prior = factor.nrows();
                let mut combined = DMatrix::zeros(prior + rows, columns);
                for i in 0..prior {
                    for j in 0..columns {
                        combined[(i, j)] = factor[(i, j)];
                    }
                }
                for row in 0..rows {
                    let global = start + lo + row;
                    let native = lo + row;
                    let dest = prior + row;
                    combined[(dest, 0)] = d.terminal()[global] / 50.;
                    for (block, coefficients) in [(0, &m0), (1, &m1), (3, &r0), (4, &r1)] {
                        for j in 0..own_rank {
                            combined[(dest, 1 + block * rank + offset + j)] =
                                coefficients[global] * basis[native * own_rank + j];
                        }
                    }
                    for p in csr_offsets[native]..csr_offsets[native + 1] {
                        for j in 0..other_rank {
                            combined[(dest, 1 + 2 * rank + joffset + j)] +=
                                csr_values[p] * other[csr_columns[p] * other_rank + j];
                        }
                    }
                    if sign < 0. {
                        for j in 0..other_rank {
                            combined[(dest, 1 + 2 * rank + joffset + j)] =
                                -combined[(dest, 1 + 2 * rank + joffset + j)];
                        }
                    }
                    for j in 0..rank {
                        let termination = d.terminal()[global] * projection.terminal()[j] / 50.;
                        combined[(dest, 1 + 3 * rank + j)] += termination;
                        combined[(dest, 1 + 4 * rank + j)] += termination;
                    }
                }
                if combined.iter().any(|v| !v.is_finite()) {
                    return Err(ResidualError::NonFinite);
                }
                check(&mut cancel)?;
                factor = combined.qr().r();
                check(&mut cancel)?;
                if factor.iter().any(|v| !v.is_finite()) {
                    return Err(ResidualError::NonFinite);
                }
                processed += rows;
                blocks += 1;
            }
        }
        if processed != n {
            return Err(ResidualError::Shape);
        }
        let mut mass = [vec![0.; rank * rank], vec![0.; rank * rank]];
        let mut loss = mass.clone();
        projection
            .endpoint_into(&m0, &r0, &mut mass[0], &mut loss[0], &mut cancel)
            .map_err(ResidualError::Projection)?;
        projection
            .endpoint_into(&m1, &r1, &mut mass[1], &mut loss[1], &mut cancel)
            .map_err(ResidualError::Projection)?;
        let rows = factor.nrows();
        let values = row_major(&factor);
        Ok(Self {
            interval: [family.knots()[index], family.knots()[index + 1]],
            values,
            rows,
            report: Report {
                rank,
                full_dimension: n,
                columns,
                rows,
                blocks,
                additional_bytes_estimate: estimate,
                factor_bytes: rows * columns * 8,
            },
            mass,
            loss,
            skew: projection.skew().to_vec(),
            terminal: projection.terminal().to_vec(),
        })
    }
    pub fn report(&self) -> Report {
        self.report
    }
    pub fn values(&self) -> &[f64] {
        &self.values
    }
    /// Check exact reduced endpoint/operator bytes before passing a small
    /// factor to the existing immutable online evidence owner. No string ID
    /// alone can substitute for the actual projected matrices.
    pub fn input_for(
        &self,
        model: &AffineCoefficients,
    ) -> Result<ResidualInput<'_>, ResidualError> {
        let index = model
            .knots()
            .windows(2)
            .position(|x| x == self.interval)
            .ok_or(ResidualError::Interval)?;
        if model.rank() != self.report.rank
            || model.full_dimension() != self.report.full_dimension
            || model.z0() != 50.
            || model.skew() != self.skew
            || model.terminal() != self.terminal
            || (0..2).any(|k| {
                model.endpoint_mass(index + k) != Some(self.mass[k].as_slice())
                    || model.endpoint_intrinsic_loss(index + k) != Some(self.loss[k].as_slice())
            })
        {
            return Err(ResidualError::Owner);
        }
        Ok(ResidualInput {
            interval: self.interval,
            rows: self.rows,
            values: &self.values,
        })
    }
}
