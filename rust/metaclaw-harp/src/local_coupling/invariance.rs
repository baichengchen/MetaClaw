//! Original roundoff-level certificate for immutable host reduced maps.
//! This is stronger than 1% input/trajectory admission but proves only local
//! reduced/full-Hybrid equivalence from zero state. Native map readback and a
//! transactional device update remain distinct requirements.
use super::{ReducedMaps, finite, multiply, transpose};
use crate::Error;

pub const INVARIANCE_LIMIT: f64 = 1e-12;
#[derive(Clone, Debug)]
pub struct Residuals {
    pub orthogonality: f64,
    pub complete_input_span: f64,
    pub schur_invariant_subspace: f64,
    pub old_state_invariant_subspace: f64,
    pub installed_old_map: f64,
    pub installed_h_map: f64,
    pub installed_source_map: f64,
}
impl Residuals {
    pub fn values(&self) -> [f64; 7] {
        [
            self.orthogonality,
            self.complete_input_span,
            self.schur_invariant_subspace,
            self.old_state_invariant_subspace,
            self.installed_old_map,
            self.installed_h_map,
            self.installed_source_map,
        ]
    }
}
pub struct HostInvariantCertificate<'a> {
    maps: &'a ReducedMaps<'a>,
    residuals: Residuals,
}
impl HostInvariantCertificate<'_> {
    pub fn residuals(&self) -> &Residuals {
        &self.residuals
    }
    pub fn local_states(&self) -> usize {
        self.maps.n
    }
    pub fn rank(&self) -> usize {
        self.maps.rank
    }
    /// Exact immutable-map identity. A different map needs a new certificate.
    pub fn bound_to(&self, maps: &ReducedMaps<'_>) -> bool {
        std::ptr::eq(self.maps, maps)
    }
}
fn norm(values: &[f64]) -> f64 {
    values.iter().fold(0f64, |n, &v| n.hypot(v))
}
fn residual(actual: &[f64], expected: &[f64]) -> f64 {
    let difference: Vec<_> = actual.iter().zip(expected).map(|(a, b)| a - b).collect();
    norm(&difference) / norm(expected).max(f64::MIN_POSITIVE)
}
impl<'a> ReducedMaps<'a> {
    /// No new factorization. Reconstruct the Schur/old-state action from exact
    /// curl, source and loss data, then certify every consumed map. Source cast
    /// containment is independent of the physical FP64 load vector.
    pub fn certify_host_invariance(&'a self) -> Result<HostInvariantCertificate<'a>, Error> {
        let op = self.operator;
        let n = self.n;
        let r = self.rank;
        let nh = self.nh;
        if r == 0
            || r >= n
            || !(op.dt as f32).is_finite()
            || op.physical_loss.iter().any(|&v| v != 0.)
        {
            return Err(Error::InvalidCoefficient);
        }
        for values in [
            &self.basis,
            &self.old,
            &self.magnetic,
            &self.source,
            &op.curl,
            &op.source_geometry,
        ] {
            finite(values)?;
        }
        if op
            .source
            .iter()
            .zip(&op.source_geometry)
            .any(|(&a, &b)| a.to_bits() != (b as f32).to_bits())
        {
            return Err(Error::InvalidCoefficient);
        }
        let u = &self.basis;
        let ut = transpose(u, n, r);
        let scaled: Vec<_> = op.curl.iter().map(|v| op.dt * v).collect();
        let stiffness = multiply(
            &transpose(&scaled, nh, n),
            &multiply(&scaled, u, nh, n, r),
            n,
            nh,
            r,
        );
        let gu = multiply(&op.source_geometry, u, 1, n, r);
        let mut a = u.clone();
        let mut old = u.clone();
        for i in 0..n {
            for j in 0..r {
                let load = op.dt / 100. * op.source_geometry[i] * gu[j];
                a[i * r + j] = u[i * r + j] + 0.25 * stiffness[i * r + j] + load;
                old[i * r + j] = u[i * r + j] + 0.25 * stiffness[i * r + j] - load;
            }
        }
        let projected = multiply(&ut, &a, r, n, r);
        let columns = nh + 2;
        let mut inputs = vec![0.; n * columns];
        for i in 0..n {
            for j in 0..nh {
                inputs[i * columns + j] = op.dt * op.curl[j * n + i];
            }
            inputs[i * columns + nh] = op.dt * op.source_geometry[i] / 50.;
            // Original NumPy 1.26 expression dt * native_g / 50 retains the
            // native FP32 array precision until column_stack widens it.
            inputs[i * columns + nh + 1] = f64::from((op.dt as f32 * op.source[i]) / 50f32);
        }
        finite(&inputs)?;
        let contained = multiply(u, &multiply(&ut, &inputs, r, n, columns), n, r, columns);
        let mut input_error = 0f64;
        for j in 0..columns {
            let mut delta = 0f64;
            let mut scale = 0f64;
            for i in 0..n {
                delta = delta.hypot(contained[i * columns + j] - inputs[i * columns + j]);
                scale = scale.hypot(inputs[i * columns + j]);
            }
            input_error = input_error.max(delta / scale.max(f64::MIN_POSITIVE));
        }
        let gram = multiply(&ut, u, r, n, r);
        let identity: Vec<_> = (0..r * r).map(|i| f64::from(i / r == i % r)).collect();
        let orthogonality = norm(
            &gram
                .iter()
                .zip(identity)
                .map(|(a, b)| a - b)
                .collect::<Vec<_>>(),
        );
        let scaled_ut: Vec<_> = ut.iter().map(|v| 0.5 * op.dt * v).collect();
        let expected_h = multiply(&scaled_ut, &transpose(&op.curl, nh, n), r, n, nh);
        let native_source: Vec<_> = op.source.iter().map(|&x| f64::from(x)).collect();
        let scaled_ut: Vec<_> = ut.iter().map(|v| op.dt / 50. * v).collect();
        let expected_source = multiply(&scaled_ut, &native_source, r, n, 1);
        let residuals = Residuals {
            orthogonality,
            complete_input_span: input_error,
            schur_invariant_subspace: residual(
                &multiply(u, &multiply(&ut, &a, r, n, r), n, r, r),
                &a,
            ),
            old_state_invariant_subspace: residual(
                &multiply(u, &multiply(&ut, &old, r, n, r), n, r, r),
                &old,
            ),
            installed_old_map: residual(
                &multiply(&projected, &self.old, r, r, r),
                &multiply(&ut, &old, r, n, r),
            ),
            installed_h_map: residual(&multiply(&projected, &self.magnetic, r, r, nh), &expected_h),
            installed_source_map: residual(
                &multiply(&projected, &self.source, r, r, 1),
                &expected_source,
            ),
        };
        if residuals
            .values()
            .iter()
            .any(|v| !v.is_finite() || *v > INVARIANCE_LIMIT)
        {
            return Err(Error::InvalidCoefficient);
        }
        Ok(HostInvariantCertificate {
            maps: self,
            residuals,
        })
    }
}

#[cfg(test)]
mod tests {
    use crate::local_coupling::LocalOperator;
    #[test]
    fn one_percent_basis_is_not_an_exact_invariant_certificate() {
        let op = LocalOperator::prepare(
            4,
            2,
            0.01,
            &[1., 0., 0., 0., 0., 2., 0., 0.],
            &[0.5, 0.25, 0., 0.],
            &[0.; 4],
        )
        .unwrap();
        let u = [1., 0., 0., 1., 0., 0., 0., 0.];
        let maps = op.project(&u, 2).unwrap();
        let certificate = maps.certify_host_invariance().unwrap();
        assert!(certificate.bound_to(&maps));
        let theta = 0.005f64;
        let rotated = [theta.cos(), 0., 0., 1., theta.sin(), 0., 0., 0.];
        assert!(op.qualify_basis(&rotated, 2).unwrap().accepted);
        let approximate = op.project(&rotated, 2).unwrap();
        assert!(approximate.certify_host_invariance().is_err());
        assert!(!certificate.bound_to(&approximate));
        let mut altered = maps.clone();
        altered.old[0] += 1e-6;
        assert!(altered.certify_host_invariance().is_err());
        let loss = LocalOperator::prepare(
            4,
            2,
            0.01,
            &[1., 0., 0., 0., 0., 2., 0., 0.],
            &[0.5, 0.25, 0., 0.],
            &[0.1; 4],
        )
        .unwrap();
        assert!(
            loss.project(&u, 2)
                .unwrap()
                .certify_host_invariance()
                .is_err()
        );
    }
}
