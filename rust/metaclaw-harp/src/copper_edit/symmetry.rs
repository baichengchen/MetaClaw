//! Exact diagonal equation scaling of HARP's separable frequency CPML (`copper_edit_symmetry`).
//!
//! With f_a the native recursive derivative transfer on axis a, W*Ce*Ch is
//! transpose-symmetric for W_e = 1/(f_x f_y f_z) at native E locations, and
//! diagonal material terms preserve that. The modal source must have W = 1 on
//! its support. No field variable or physical model changes: (W A) x = W b is
//! factored and every solve is verified on the ORIGINAL equation. Python hands
//! W*A to oneMKL PARDISO's complex-symmetric type 6; this port factors W*A
//! with the general Rust sparse LU (no symmetric storage saving).
use serde_json::{Value, json};

use super::dense::Trans;
use super::factor::{Factor, FactorStorage, SparseLu};
use super::operator::{DiscreteOperator, OperatorContext};
use super::sparse::{Csr, cdiv, norm2};
use super::{C64, EditError};

/// Local off-diagonal backward error |Aij - Aji| / max(offdiag rowmax_i, offdiag rowmax_j).
pub fn transpose_symmetry_record(matrix: &Csr<C64>) -> Value {
    let n = matrix.nrows;
    let mut row = vec![0f64; n];
    for (i, r) in row.iter_mut().enumerate() {
        let (cols, vals) = matrix.row(i);
        for (c, v) in cols.iter().zip(vals) {
            if *c != i && *v != C64::new(0., 0.) {
                *r = r.max(v.norm());
            }
        }
    }
    let skew = matrix.sub(&matrix.transpose());
    let mut relative: f64 = 0.;
    let mut max_skew: f64 = 0.;
    for i in 0..skew.nrows {
        let (cols, vals) = skew.row(i);
        for (c, v) in cols.iter().zip(vals) {
            let d = v.norm();
            let scale = row[i].max(row[*c]).max(f64::MIN_POSITIVE);
            relative = relative.max(d / scale);
            max_skew = max_skew.max(d);
        }
    }
    json!({"off_diagonal_row_scaled_defect": relative, "max_absolute_skew": max_skew,
           "maximum_off_diagonal_coefficient": row.iter().cloned().fold(0f64, f64::max),
           "tolerance": 128. * f64::EPSILON,
           "criterion": "abs(Aij-Aji) / max(offdiag_rowmax_i,offdiag_rowmax_j); diagonal excluded"})
}

/// Native E-location scale W = 1/(f_x f_y f_z) on the operator's reduced coordinates.
pub fn cpml_equation_scale(
    operator: &DiscreteOperator,
    context: &OperatorContext,
) -> Result<(Vec<C64>, Csr<C64>, Value), EditError> {
    let mesh = &context.mesh;
    let layout = &mesh.layout;
    let rows = layout.profile_rows();
    let angle = -2. * core::f64::consts::PI * context.frequency * context.dt;
    let zinv = C64::new(angle.cos(), angle.sin());
    let transfer: Vec<C64> = (0..rows)
        .map(|r| {
            let p = &context.profiles[3 * r..3 * r + 3];
            let denominator = C64::new(1. - p[2] * zinv.re, -(p[2] * zinv.im));
            let memory = cdiv(C64::new(p[1], 0.), denominator);
            C64::new(p[0] + memory.re, memory.im)
        })
        .collect();
    if !transfer
        .iter()
        .all(|t| t.re.is_finite() && t.im.is_finite() && t.norm() != 0.)
    {
        return Err(EditError::value(
            "CPML equation scaling requires finite nonzero native transfers",
        ));
    }
    let lens: Vec<usize> = mesh.axes.iter().map(Vec::len).collect();
    let offsets = [0, 2 * lens[0] - 1, 2 * lens[0] - 1 + 2 * lens[1] - 1];
    let mut native = vec![C64::new(0., 0.); mesh.ne()];
    for component in 0..3 {
        let shape = layout.dims(true, component);
        let start = layout.offset(true, component);
        for i in 0..shape[0] {
            for j in 0..shape[1] {
                for k in 0..shape[2] {
                    let mut value = C64::new(1., 0.);
                    for (axis, index) in [i, j, k].into_iter().enumerate() {
                        let shift = if axis == component { lens[axis] } else { 1 };
                        value = cdiv(value, transfer[offsets[axis] + index + shift]);
                    }
                    native[start + (i * shape[1] + j) * shape[2] + k] = value;
                }
            }
        }
    }
    let mut scale: Vec<C64> = operator.free.iter().map(|&i| native[i]).collect();
    if operator.modal_coordinate.is_some() {
        if mesh
            .port_indices
            .iter()
            .any(|&i| native[i] != C64::new(1., 0.))
        {
            return Err(EditError::value(
                "Modal port reaches stretched CPML; symmetric scaling is not admitted",
            ));
        }
        scale.push(C64::new(1., 0.));
    }
    if scale.len() != operator.n() {
        return Err(EditError::value(
            "Equation scale does not match the modal lift",
        ));
    }
    let matrix = Csr::diag(&scale).matmul(&operator.matrix);
    let proof = transpose_symmetry_record(&matrix);
    let defect = proof["off_diagonal_row_scaled_defect"]
        .as_f64()
        .unwrap_or(f64::NAN);
    if !defect.is_finite() || defect > proof["tolerance"].as_f64().unwrap_or(0.) {
        return Err(EditError::value(format!(
            "Native equation scaling failed transpose-symmetry proof: {defect}"
        )));
    }
    let moduli: Vec<f64> = scale.iter().map(|s| s.norm()).collect();
    let receipt = json!({"equation": "(W*A)x=W*b; W=diag(1/(f_x*f_y*f_z)) at native E locations",
        "field_variable_unchanged": true, "physical_operator_unchanged": true, "transpose_symmetry": proof,
        "absolute_scale_min": moduli.iter().cloned().fold(f64::INFINITY, f64::min),
        "absolute_scale_max": moduli.iter().cloned().fold(0f64, f64::max),
        "modal_port_unstretched": true, "original_equation_residual_required": true});
    Ok((scale, matrix, receipt))
}

/// Factor of W*A exposing solves of the original A, A^T and A^H with original-equation residual checks.
pub struct EquationScaledFactor {
    original: Csr<C64>,
    original_t: Csr<C64>,
    scale: Vec<C64>,
    native: SparseLu,
    pub residual_tolerance: f64,
    pub last_unscaled_equation_relative_residuals: std::cell::RefCell<Vec<f64>>,
}

impl EquationScaledFactor {
    pub fn new(matrix: &Csr<C64>, left_scale: &[C64], ordering: &str) -> Result<Self, EditError> {
        if left_scale.len() != matrix.nrows
            || !left_scale
                .iter()
                .all(|s| s.re.is_finite() && s.im.is_finite() && s.norm() != 0.)
        {
            return Err(EditError::value(
                "Finite nonzero equation scale matching the operator required",
            ));
        }
        let scaled = Csr::diag(left_scale).matmul(matrix);
        let native = SparseLu::factorize(&scaled, ordering)?;
        Ok(Self {
            original: matrix.clone(),
            original_t: matrix.transpose(),
            scale: left_scale.to_vec(),
            native,
            residual_tolerance: 1e-9,
            last_unscaled_equation_relative_residuals: std::cell::RefCell::new(Vec::new()),
        })
    }
}

impl Factor for EquationScaledFactor {
    fn n(&self) -> usize {
        self.native.n()
    }

    /// A^-1 = B^-1 W; A^-T = W B^-T; A^-H = conj(W) B^-H; refuse when the original residual exceeds the tolerance.
    fn solve(&self, rhs: &[C64], trans: Trans) -> Result<Vec<C64>, EditError> {
        if rhs.len() != self.original.nrows {
            return Err(EditError::value(
                "Original RHS dimensions do not match the factor",
            ));
        }
        let x: Vec<C64> = match trans {
            Trans::N => {
                let wb: Vec<C64> = self.scale.iter().zip(rhs).map(|(w, b)| w * b).collect();
                self.native.solve(&wb, Trans::N)?
            }
            Trans::T => self
                .native
                .solve(rhs, Trans::T)?
                .iter()
                .zip(&self.scale)
                .map(|(y, w)| w * y)
                .collect(),
            Trans::H => self
                .native
                .solve(rhs, Trans::H)?
                .iter()
                .zip(&self.scale)
                .map(|(y, w)| w.conj() * y)
                .collect(),
        };
        let applied = match trans {
            Trans::N => self.original.matvec_c(&x),
            Trans::T => self.original_t.matvec_c(&x),
            Trans::H => self
                .original_t
                .matvec_c(&x.iter().map(|v| v.conj()).collect::<Vec<_>>())
                .iter()
                .map(|v| v.conj())
                .collect(),
        };
        let r: Vec<C64> = applied.iter().zip(rhs).map(|(a, b)| a - b).collect();
        let error = norm2(&r) / norm2(rhs).max(f64::MIN_POSITIVE);
        *self.last_unscaled_equation_relative_residuals.borrow_mut() = vec![error];
        if !error.is_finite() || error > self.residual_tolerance {
            return Err(EditError::arithmetic(
                "Scaled factor failed the original unscaled equation residual",
            ));
        }
        Ok(x)
    }

    fn storage(&self, operator_nnz: usize) -> FactorStorage {
        let mut record = self.native.storage(operator_nnz);
        let retained = self.original.nnz() * 20 + self.scale.len() * 16;
        record.factor_bytes_measured = record.factor_bytes_measured.map(|b| b + retained);
        record.factor_storage_method = format!(
            "{} of W*A plus the retained original operator and W ({retained} bytes)",
            record.factor_storage_method
        );
        record
    }

    fn close(&mut self) {
        self.native.close();
        self.original = Csr::zeros(0, 0);
        self.original_t = Csr::zeros(0, 0);
        self.scale = Vec::new();
    }

    fn closed(&self) -> bool {
        self.native.closed()
    }
}
