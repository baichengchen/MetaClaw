//! Borrowed native operator and coefficient-law views shared by the offline
//! curl-complete, enrichment and constraint routes. These mirror the duck-typed
//! `family.descriptor` / `family.coefficients(width)` objects of the original
//! Python modules. They own no full-grid field state and perform no solve.
use super::{native::Descriptor, width::WidthFamily};

/// Native fixed-coordinate operator: CSR curl `C` (nh rows, ne columns),
/// terminal `b` over ne+nh coordinates and the constant reference impedance.
#[derive(Clone, Copy)]
pub struct NativeOperator<'a> {
    pub ne: usize,
    pub nh: usize,
    pub curl_offsets: &'a [usize],
    pub curl_columns: &'a [usize],
    pub curl_values: &'a [f64],
    pub terminal: &'a [f64],
    pub z0: f64,
}

impl<'a> NativeOperator<'a> {
    /// The original descriptor's z0 property is the fixed 50 ohm port.
    pub fn from_descriptor(d: &'a Descriptor<'_>) -> Self {
        Self {
            ne: d.electric_indices().len(),
            nh: d.magnetic_indices().len(),
            curl_offsets: d.curl_offsets(),
            curl_columns: d.curl_columns(),
            curl_values: d.curl_values(),
            terminal: d.terminal(),
            z0: 50.,
        }
    }
    pub fn dimension(&self) -> usize {
        self.ne + self.nh
    }
    pub fn validate(&self) -> Result<(), String> {
        let o = self.curl_offsets;
        if self.ne == 0
            || self.nh == 0
            || o.len() != self.nh + 1
            || o[0] != 0
            || o.windows(2).any(|w| w[1] < w[0])
            || o[self.nh] != self.curl_columns.len()
            || self.curl_values.len() != self.curl_columns.len()
            || self.curl_columns.iter().any(|&c| c >= self.ne)
            || self.terminal.len() != self.ne + self.nh
        {
            return Err("Native operator CSR/terminal dimensions disagree".into());
        }
        if self
            .curl_values
            .iter()
            .chain(self.terminal)
            .any(|x| !x.is_finite())
            || !self.z0.is_finite()
        {
            return Err("Native operator contains nonfinite values".into());
        }
        Ok(())
    }
    /// Row `h` of `C @ x` for a row-major dense block with `columns` columns,
    /// accumulated in CSR index order (the scipy csr_matvecs order).
    pub fn curl_row_times(&self, h: usize, x: &[f64], columns: usize, out: &mut [f64]) {
        out.fill(0.);
        for p in self.curl_offsets[h]..self.curl_offsets[h + 1] {
            let a = self.curl_values[p];
            let row = &x[self.curl_columns[p] * columns..(self.curl_columns[p] + 1) * columns];
            for (y, &v) in out.iter_mut().zip(row) {
                *y += a * v;
            }
        }
    }
}

/// The original `family.knots` and `family.coefficients(width)` pair. The
/// returned vectors span all ne+nh fixed coordinates; intrinsic loss excludes
/// the terminal resistor.
pub trait CoefficientLaw {
    fn knots(&self) -> &[f64];
    fn coefficients_into(
        &self,
        width: f64,
        mass: &mut [f64],
        loss: &mut [f64],
    ) -> Result<(), String>;
}

impl CoefficientLaw for WidthFamily<'_, '_> {
    fn knots(&self) -> &[f64] {
        WidthFamily::knots(self)
    }
    fn coefficients_into(
        &self,
        width: f64,
        mass: &mut [f64],
        loss: &mut [f64],
    ) -> Result<(), String> {
        WidthFamily::coefficients_into(self, width, mass, loss).map_err(|e| format!("{e:?}"))
    }
}

/// Closure-backed law for explicitly tabulated or analytic offline families.
pub struct FnLaw<'a, F> {
    pub knots: &'a [f64],
    pub law: F,
}
impl<F> CoefficientLaw for FnLaw<'_, F>
where
    F: Fn(f64, &mut [f64], &mut [f64]) -> Result<(), String>,
{
    fn knots(&self) -> &[f64] {
        self.knots
    }
    fn coefficients_into(
        &self,
        width: f64,
        mass: &mut [f64],
        loss: &mut [f64],
    ) -> Result<(), String> {
        (self.law)(width, mass, loss)
    }
}

/// Original `NativeDescriptor.collocate_native` core in fixed coordinates:
/// H at (n - 1/2) dt is advanced by its half step, H -= dt/2 C E / M_h, giving a
/// second-order endpoint estimate collocated with E at n dt.
pub fn collocate_fixed(
    op: &NativeOperator<'_>,
    z: &mut [f64],
    magnetic_mass: &[f64],
    dt: f64,
) -> Result<(), String> {
    op.validate()?;
    if z.len() != op.dimension() || magnetic_mass.len() != op.nh {
        return Err("Collocation vector/mass dimensions disagree".into());
    }
    if !dt.is_finite() || z.iter().chain(magnetic_mass).any(|x| !x.is_finite()) {
        return Err("Collocation input contains nonfinite values".into());
    }
    let (electric, magnetic) = z.split_at_mut(op.ne);
    let mut row = [0.];
    for h in 0..op.nh {
        op.curl_row_times(h, electric, 1, &mut row);
        magnetic[h] -= 0.5 * dt * row[0] / magnetic_mass[h];
    }
    Ok(())
}

/// Original `collocate_native(e, h, dt, mesh)`: map complete native E/H arrays
/// to fixed coordinates, then collocate H with E using the mesh's mass law.
#[allow(clippy::too_many_arguments)]
pub fn collocate_native(
    d: &Descriptor<'_>,
    electric: &[f64],
    magnetic: &[f64],
    dt: f64,
    mesh: &crate::physical::PhysicalMesh,
    port_indices: &[usize],
    port_g: &[f64],
    output: &mut [f64],
) -> Result<(), String> {
    d.native_to_fixed(electric, magnetic, mesh, port_indices, port_g, output)
        .map_err(|e| format!("{e:?}"))?;
    let (mass, _) = d
        .coefficients(mesh, port_indices, port_g)
        .map_err(|e| format!("{e:?}"))?;
    let op = NativeOperator::from_descriptor(d);
    collocate_fixed(&op, output, &mass[op.ne..], dt)
}

pub(crate) fn check(cancel: &mut impl FnMut() -> bool) -> Result<(), String> {
    if cancel() {
        Err("cancelled".into())
    } else {
        Ok(())
    }
}

/// Frobenius norm with the overflow-safe hypot accumulation used elsewhere.
pub(crate) fn frobenius(values: impl Iterator<Item = f64>) -> f64 {
    values.fold(0f64, |a, b| a.hypot(b))
}

/// Householder R in the LAPACK geqr2/dlarfg convention used by
/// `scipy.linalg.qr(mode='r')`: diagonal beta = -sign(alpha) * norm, and an
/// exactly zero subcolumn leaves its row unreflected (tau = 0). Returns the
/// leading min(rows, columns) rows. (nalgebra's `QR::r` instead normalizes the
/// diagonal to be nonnegative, which flips row signs relative to LAPACK.)
pub fn householder_r(mut a: nalgebra::DMatrix<f64>) -> nalgebra::DMatrix<f64> {
    let (m, n) = (a.nrows(), a.ncols());
    let k = m.min(n);
    let mut v = vec![0.; m];
    for j in 0..k {
        let alpha = a[(j, j)];
        let xnorm = frobenius((j + 1..m).map(|i| a[(i, j)]));
        if xnorm == 0. {
            continue;
        }
        let beta = -alpha.hypot(xnorm).copysign(alpha);
        let tau = (beta - alpha) / beta;
        let scale = 1. / (alpha - beta);
        v[j] = 1.;
        for i in j + 1..m {
            v[i] = a[(i, j)] * scale;
        }
        for c in j + 1..n {
            let w: f64 = (j..m).map(|i| v[i] * a[(i, c)]).sum();
            for i in j..m {
                a[(i, c)] -= tau * v[i] * w;
            }
        }
        a[(j, j)] = beta;
        for i in j + 1..m {
            a[(i, j)] = 0.;
        }
    }
    let mut r = a.rows(0, k).into_owned();
    for i in 0..k {
        for c in 0..i.min(n) {
            r[(i, c)] = 0.;
        }
    }
    r
}

/// Python `format(x, '.{precision}g')` for finite and nonfinite binary64.
/// Both use exact correctly rounded decimal conversion, so outputs agree.
pub fn format_g(x: f64, precision: usize) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0. { "inf".into() } else { "-inf".into() };
    }
    let p = precision.max(1);
    if x == 0. {
        return if x.is_sign_negative() {
            "-0".into()
        } else {
            "0".into()
        };
    }
    let scientific = format!("{:.*e}", p - 1, x);
    let (mantissa, exponent) = scientific.split_once('e').unwrap();
    let exponent: i32 = exponent.parse().unwrap();
    let strip = |s: &str| -> String {
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            s.to_string()
        }
    };
    if exponent < -4 || exponent >= p as i32 {
        let sign = if exponent < 0 { '-' } else { '+' };
        format!("{}e{sign}{:02}", strip(mantissa), exponent.abs())
    } else {
        strip(&format!("{:.*}", (p as i32 - 1 - exponent) as usize, x))
    }
}

/// ||Q^T Q - I||_F for a row-major tall block.
pub(crate) fn orthogonality_error(q: &[f64], rows: usize, columns: usize) -> f64 {
    let mut gram = vec![0.; columns * columns];
    for r in 0..rows {
        let row = &q[r * columns..(r + 1) * columns];
        for i in 0..columns {
            for j in 0..columns {
                gram[i * columns + j] += row[i] * row[j];
            }
        }
    }
    frobenius((0..columns * columns).map(|k| gram[k] - f64::from(k / columns == k % columns)))
}
