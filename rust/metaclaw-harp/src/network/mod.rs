//! Pure, finite-frequency N-port post-processing; no Maxwell execution.
//!
//! RMS phasors use exp(+j omega t), and current enters the network. The default
//! is HARP's real-reference power-wave convention. For complex Z (Re Z > 0):
//! power waves are a=(V+ZI)/(2 sqrt(Re Z)), b=(V-conj(Z)I)/(2 sqrt(Re Z));
//! pseudo waves are a=sqrt(Re Z)(V+ZI)/(2|Z|), b=sqrt(Re Z)(V-ZI)/(2|Z|).
//! Both reduce exactly to the convention in `port_models::multiport` for real Z.
//! Transformations operate on voltage/current bases, so perfect through lines
//! need not have a finite Z or Y matrix. No singular conversion is regularized.

use nalgebra::DMatrix;
use std::fmt;

pub mod io;
pub mod sources;
#[cfg(test)]
mod tests;
pub mod touchstone;

pub type Complex64 = nalgebra::Complex<f64>;
pub type Matrix = DMatrix<Complex64>;
pub type Result<T> = std::result::Result<T, NetworkError>;
pub const MAX_CONDITION: f64 = 1e12;
pub const MAX_PORTS: usize = 256;
pub const MAX_SAMPLES: usize = 100_000;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NetworkError(pub String);
impl fmt::Display for NetworkError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for NetworkError {}
impl From<&str> for NetworkError {
    fn from(value: &str) -> Self {
        Self(value.into())
    }
}
impl From<String> for NetworkError {
    fn from(value: String) -> Self {
        Self(value)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WaveConvention {
    #[default]
    Power,
    Pseudo,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Network {
    pub ports: usize,
    pub frequencies_hz: Vec<f64>,
    /// Constant per-port references; gamma and line impedance may vary with f.
    pub reference_impedances: Vec<Complex64>,
    pub convention: WaveConvention,
    /// Per-frequency output-port by incident-port matrix.
    pub s: Vec<Matrix>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlaneShift {
    Embed,
    Deembed,
}

#[derive(Clone, Debug)]
pub struct PortLine {
    pub port: usize,
    pub length_m: f64,
    /// Either one constant value or one value for every frequency.
    pub gamma_per_m: Vec<Complex64>,
    /// Either one constant value or one value for every frequency.
    pub zc_ohm: Vec<Complex64>,
}

#[derive(Clone, Copy, Debug)]
pub struct Diagnostics {
    /// Computed in power waves; thus meaningful even for a pseudo-wave input.
    pub max_singular_value: f64,
    pub passive: bool,
    /// Symmetry residual after renormalising to real 50-ohm power waves.
    pub max_reciprocity_error: f64,
    pub reciprocal: bool,
}

pub(super) fn finite(z: Complex64) -> bool {
    z.re.is_finite() && z.im.is_finite()
}

fn validate_references(refs: &[Complex64], n: usize) -> Result<()> {
    if n == 0
        || n > MAX_PORTS
        || refs.len() != n
        || refs
            .iter()
            .any(|z| !finite(*z) || z.re <= 0. || !z.norm().is_finite())
    {
        return Err(
            "Every port requires a finite reference impedance with positive real part".into(),
        );
    }
    Ok(())
}

fn validate_matrix(matrix: &Matrix) -> Result<()> {
    if matrix.nrows() == 0
        || matrix.nrows() > MAX_PORTS
        || matrix.nrows() != matrix.ncols()
        || matrix.iter().any(|z| !finite(*z))
    {
        return Err("A finite nonempty square network matrix is required".into());
    }
    Ok(())
}

/// Returns component scale and the extrema of the scaled singular values.
/// Scaling before nalgebra avoids overflow in its complex one-norm scaling;
/// component division also remains safe when the scale is subnormal.
fn scaled_singular_bounds(matrix: &Matrix) -> Result<(f64, f64, f64)> {
    validate_matrix(matrix)?;
    let scale = matrix
        .iter()
        .fold(0_f64, |scale, z| scale.max(z.re.abs()).max(z.im.abs()));
    if scale == 0. {
        return Ok((0., 0., 0.));
    }
    let normalized = matrix.map(|z| Complex64::new(z.re / scale, z.im / scale));
    let singular = normalized
        .try_svd_unordered(false, false, 5. * f64::EPSILON, 1000 * matrix.nrows())
        .ok_or_else(|| NetworkError("Network singular-value calculation did not converge".into()))?
        .singular_values;
    if singular
        .iter()
        .any(|value| !value.is_finite() || *value < 0.)
    {
        return Err("Network singular-value calculation is nonfinite".into());
    }
    Ok((scale, singular.min(), singular.max()))
}

/// Measured 2-norm condition; the zero matrix has infinite condition.
pub fn condition_number(matrix: &Matrix) -> Result<f64> {
    let (_, low, high) = scaled_singular_bounds(matrix)?;
    Ok(if low > 0. { high / low } else { f64::INFINITY })
}

/// Maximum singular value and transpose-symmetry residual in the caller's
/// reference basis. The physical interpretation depends on the wave convention.
pub(crate) fn scattering_metrics(s: &Matrix) -> Result<(f64, f64)> {
    validate_matrix(s)?;
    // The SVD iteration can put an exactly unitary through one ULP above
    // one. A small Gram matrix has an exact diagonal answer in that case,
    // and a two-port has a closed-form largest eigenvalue even with coupling.
    let maximum = if s.nrows() <= 4 {
        let scale = s
            .iter()
            .fold(0_f64, |a, z| a.max(z.re.abs()).max(z.im.abs()));
        if scale == 0. {
            0.
        } else {
            let scaled = s.map(|z| Complex64::new(z.re / scale, z.im / scale));
            let gram = scaled.adjoint() * &scaled;
            if (0..s.nrows()).all(|r| (0..r).all(|c| gram[(r, c)] == Complex64::ZERO)) {
                let largest = gram.diagonal().iter().map(|z| z.re).fold(0., f64::max);
                scale * largest.sqrt()
            } else if s.nrows() == 2 {
                let (a, b) = (gram[(0, 0)].re, gram[(1, 1)].re);
                let spread = (a - b).hypot(2. * gram[(0, 1)].norm());
                scale * ((a + b + spread) * 0.5).sqrt()
            } else {
                let (_, _, largest) = scaled_singular_bounds(s)?;
                scale * largest
            }
        }
    } else {
        let (scale, _, largest) = scaled_singular_bounds(s)?;
        scale * largest
    };
    let mut reciprocity = 0_f64;
    for r in 0..s.nrows() {
        for c in 0..r {
            reciprocity = reciprocity.max((s[(r, c)] - s[(c, r)]).norm());
        }
    }
    if !maximum.is_finite() {
        return Err("Network singular-value diagnostic is nonfinite".into());
    }
    if !reciprocity.is_finite() {
        return Err("Network reciprocity diagnostic is nonfinite".into());
    }
    Ok((maximum, reciprocity))
}

/// Solve X A = B without explicitly forming A^-1; fail closed at poles.
pub(super) fn checked_right_solve(a: &Matrix, b: &Matrix, context: &str) -> Result<Matrix> {
    validate_matrix(a)?;
    if b.ncols() != a.nrows() || b.nrows() == 0 || b.iter().any(|z| !finite(*z)) {
        return Err("Network solve numerator has invalid dimensions or values".into());
    }
    let condition = condition_number(a)?;
    if !condition.is_finite() || condition > MAX_CONDITION {
        return Err(format!(
            "{context} refused: condition number {condition:.17e} exceeds {MAX_CONDITION:.1e}"
        )
        .into());
    }
    let solved = a
        .transpose()
        .lu()
        .solve(&b.transpose())
        .map(|x| x.transpose())
        .ok_or_else(|| {
            NetworkError(format!(
                "{context} refused: singular matrix with condition number {condition:.17e}"
            ))
        })?;
    if solved.iter().any(|z| !finite(*z)) {
        return Err(format!(
            "{context} refused: nonfinite result with condition number {condition:.17e}"
        )
        .into());
    }
    Ok(solved)
}

pub fn invert_matrix(matrix: &Matrix, context: &str) -> Result<Matrix> {
    validate_matrix(matrix)?;
    checked_right_solve(
        matrix,
        &Matrix::identity(matrix.nrows(), matrix.nrows()),
        context,
    )
}

/// Voltage/current basis for a unit incident wave on each port, b = S a.
fn voltage_current(
    s: &Matrix,
    refs: &[Complex64],
    convention: WaveConvention,
) -> Result<(Matrix, Matrix)> {
    validate_matrix(s)?;
    validate_references(refs, s.nrows())?;
    let n = s.nrows();
    let mut v = Matrix::zeros(n, n);
    let mut i = Matrix::zeros(n, n);
    for r in 0..n {
        let z = refs[r];
        let root = z.re.sqrt();
        let (va, vb, ia) = match convention {
            WaveConvention::Power => (z.conj() / root, z / root, Complex64::new(1. / root, 0.)),
            WaveConvention::Pseudo => {
                let scale = z.norm() / root;
                (
                    Complex64::new(scale, 0.),
                    Complex64::new(scale, 0.),
                    Complex64::new(scale, 0.) / z,
                )
            }
        };
        for c in 0..n {
            let identity = if r == c { 1. } else { 0. };
            v[(r, c)] = va * identity + vb * s[(r, c)];
            i[(r, c)] = ia * (Complex64::new(identity, 0.) - s[(r, c)]);
        }
    }
    Ok((v, i))
}

fn from_voltage_current(
    v: &Matrix,
    i: &Matrix,
    refs: &[Complex64],
    convention: WaveConvention,
    context: &str,
) -> Result<Matrix> {
    validate_matrix(v)?;
    validate_matrix(i)?;
    validate_references(refs, v.nrows())?;
    if v.shape() != i.shape() {
        return Err("Voltage and current bases must have equal dimensions".into());
    }
    let n = v.nrows();
    let mut a = Matrix::zeros(n, n);
    let mut b = Matrix::zeros(n, n);
    for r in 0..n {
        let z = refs[r];
        let (scale, reflected_z) = match convention {
            WaveConvention::Power => (0.5 / z.re.sqrt(), z.conj()),
            WaveConvention::Pseudo => (0.5 * z.re.sqrt() / z.norm(), z),
        };
        for c in 0..n {
            a[(r, c)] = (v[(r, c)] + z * i[(r, c)]) * scale;
            b[(r, c)] = (v[(r, c)] - reflected_z * i[(r, c)]) * scale;
        }
    }
    checked_right_solve(&a, &b, context)
}

pub fn scattering_to_impedance(
    s: &Matrix,
    refs: &[Complex64],
    convention: WaveConvention,
) -> Result<Matrix> {
    let (v, i) = voltage_current(s, refs, convention)?;
    checked_right_solve(&i, &v, "S to Z conversion")
}
pub fn scattering_to_admittance(
    s: &Matrix,
    refs: &[Complex64],
    convention: WaveConvention,
) -> Result<Matrix> {
    let (v, i) = voltage_current(s, refs, convention)?;
    checked_right_solve(&v, &i, "S to Y conversion")
}
pub fn impedance_to_scattering(
    z: &Matrix,
    refs: &[Complex64],
    convention: WaveConvention,
) -> Result<Matrix> {
    validate_matrix(z)?;
    from_voltage_current(
        z,
        &Matrix::identity(z.nrows(), z.nrows()),
        refs,
        convention,
        "Z to S conversion",
    )
}
pub fn admittance_to_scattering(
    y: &Matrix,
    refs: &[Complex64],
    convention: WaveConvention,
) -> Result<Matrix> {
    validate_matrix(y)?;
    from_voltage_current(
        &Matrix::identity(y.nrows(), y.nrows()),
        y,
        refs,
        convention,
        "Y to S conversion",
    )
}

impl Network {
    pub fn validate(&self) -> Result<()> {
        validate_references(&self.reference_impedances, self.ports)?;
        if self.s.is_empty()
            || self.s.len() > MAX_SAMPLES
            || self.s.len() != self.frequencies_hz.len()
        {
            return Err("A bounded complete frequency roster and S matrices are required".into());
        }
        let mut previous = -1.;
        for (&f, s) in self.frequencies_hz.iter().zip(&self.s) {
            if !f.is_finite() || f < 0. || f <= previous || s.nrows() != self.ports {
                return Err("Frequencies must be finite nonnegative and increasing with matching port dimensions".into());
            }
            validate_matrix(s)?;
            previous = f;
        }
        Ok(())
    }

    pub fn renormalize(&self, refs: &[Complex64], convention: WaveConvention) -> Result<Self> {
        self.validate()?;
        validate_references(refs, self.ports)?;
        // A no-op must preserve every bit, including signed zero.
        if refs == self.reference_impedances && convention == self.convention {
            return Ok(self.clone());
        }
        let s = self
            .s
            .iter()
            .map(|s| {
                let (v, i) = voltage_current(s, &self.reference_impedances, self.convention)?;
                from_voltage_current(&v, &i, refs, convention, "Reference renormalisation")
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            ports: self.ports,
            frequencies_hz: self.frequencies_hz.clone(),
            reference_impedances: refs.to_vec(),
            convention,
            s,
        })
    }

    pub fn impedances(&self) -> Result<Vec<Matrix>> {
        self.validate()?;
        self.s
            .iter()
            .map(|s| scattering_to_impedance(s, &self.reference_impedances, self.convention))
            .collect()
    }
    pub fn admittances(&self) -> Result<Vec<Matrix>> {
        self.validate()?;
        self.s
            .iter()
            .map(|s| scattering_to_admittance(s, &self.reference_impedances, self.convention))
            .collect()
    }

    /// Cascade independent uniform lines outward from the existing port planes.
    /// Deembed applies the exact inverse transfer, not a matched-line shortcut.
    pub fn shift_reference_planes(
        &self,
        lines: &[PortLine],
        direction: PlaneShift,
    ) -> Result<Self> {
        self.validate()?;
        let nf = self.s.len();
        let mut used = vec![false; self.ports];
        for line in lines {
            if line.port >= self.ports
                || used[line.port]
                || !line.length_m.is_finite()
                || line.length_m < 0.
                || ![1, nf].contains(&line.gamma_per_m.len())
                || ![1, nf].contains(&line.zc_ohm.len())
                || line.gamma_per_m.iter().any(|g| !finite(*g))
                || line
                    .zc_ohm
                    .iter()
                    .any(|z| !finite(*z) || z.re <= 0. || !z.norm().is_finite())
            {
                return Err("Port lines require unique valid ports, nonnegative lengths and complete finite gamma/Zc samples with Re(Zc)>0".into());
            }
            used[line.port] = true;
        }
        if lines.iter().all(|line| line.length_m == 0.) || lines.is_empty() {
            return Ok(self.clone());
        }
        let sign = if direction == PlaneShift::Embed {
            1.
        } else {
            -1.
        };
        let mut transformed = Vec::with_capacity(nf);
        for (f, s) in self.s.iter().enumerate() {
            let (mut v, mut i) = voltage_current(s, &self.reference_impedances, self.convention)?;
            for line in lines {
                let p = line.port;
                let gl = line.gamma_per_m[if line.gamma_per_m.len() == 1 { 0 } else { f }]
                    * (sign * line.length_m);
                let zc = line.zc_ohm[if line.zc_ohm.len() == 1 { 0 } else { f }];
                let (a, h) = (gl.cosh(), gl.sinh());
                let (b, c) = (zc * h, h / zc);
                if [a, b, c].iter().any(|x| !finite(*x)) {
                    return Err("Uniform line transfer overflowed; the requested de-embedding is unsupported".into());
                }
                for col in 0..self.ports {
                    let (old_v, old_i) = (v[(p, col)], i[(p, col)]);
                    v[(p, col)] = a * old_v + b * old_i;
                    i[(p, col)] = c * old_v + a * old_i;
                }
            }
            transformed.push(from_voltage_current(
                &v,
                &i,
                &self.reference_impedances,
                self.convention,
                "Line plane transformation",
            )?);
        }
        Ok(Self {
            ports: self.ports,
            frequencies_hz: self.frequencies_hz.clone(),
            reference_impedances: self.reference_impedances.clone(),
            convention: self.convention,
            s: transformed,
        })
    }

    /// Output order: all differential ports, all common ports, then unpaired
    /// ports in input order. Vd=Vp-Vn, Id=(Ip-In)/2; Vc=(Vp+Vn)/2, Ic=Ip+In.
    /// This dual basis preserves complex power for arbitrary input references.
    pub fn mixed_mode(
        &self,
        pairs: &[(usize, usize)],
        output_refs: &[Complex64],
        convention: WaveConvention,
    ) -> Result<Self> {
        self.validate()?;
        validate_references(output_refs, self.ports)?;
        if pairs.is_empty() {
            return self.renormalize(output_refs, convention);
        }
        if pairs.len() > self.ports / 2 {
            return Err("Mixed-mode pairs exceed the available port count".into());
        }
        let mut used = vec![false; self.ports];
        let mut tv = Matrix::zeros(self.ports, self.ports);
        let mut ti = Matrix::zeros(self.ports, self.ports);
        for (k, &(p, n)) in pairs.iter().enumerate() {
            if p >= self.ports || n >= self.ports || p == n || used[p] || used[n] {
                return Err(
                    "Mixed-mode pairs must contain distinct, disjoint existing ports".into(),
                );
            }
            used[p] = true;
            used[n] = true;
            for (col, sign) in [(p, 1.), (n, -1.)] {
                tv[(k, col)] = Complex64::new(sign, 0.);
                ti[(k, col)] = Complex64::new(0.5 * sign, 0.);
                tv[(k + pairs.len(), col)] = Complex64::new(0.5, 0.);
                ti[(k + pairs.len(), col)] = Complex64::new(1., 0.);
            }
        }
        let mut row = 2 * pairs.len();
        for (p, &is_used) in used.iter().enumerate() {
            if !is_used {
                tv[(row, p)] = Complex64::new(1., 0.);
                ti[(row, p)] = Complex64::new(1., 0.);
                row += 1;
            }
        }
        let s = self
            .s
            .iter()
            .map(|s| {
                let (v, i) = voltage_current(s, &self.reference_impedances, self.convention)?;
                from_voltage_current(
                    &(&tv * v),
                    &(&ti * i),
                    output_refs,
                    convention,
                    "Mixed-mode transformation",
                )
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            ports: self.ports,
            frequencies_hz: self.frequencies_hz.clone(),
            reference_impedances: output_refs.to_vec(),
            convention,
            s,
        })
    }

    /// Generic N-port spectral passivity and reciprocity checks. The existing
    /// layout checks consume a two-port solver summary and cannot handle these
    /// references or arbitrary N; these use the same singular-value criterion.
    pub fn diagnostics(&self, tolerance: f64) -> Result<Vec<Diagnostics>> {
        self.validate()?;
        if !tolerance.is_finite() || tolerance < 0. {
            return Err("Network diagnostic tolerance must be finite and nonnegative".into());
        }
        let canonical;
        let spectra = if self.convention == WaveConvention::Power
            && self
                .reference_impedances
                .iter()
                .all(|z| *z == Complex64::new(50., 0.))
        {
            &self.s
        } else {
            canonical = self.renormalize(
                &vec![Complex64::new(50., 0.); self.ports],
                WaveConvention::Power,
            )?;
            &canonical.s
        };
        spectra
            .iter()
            .map(|s| {
                let (maximum, reciprocity) = scattering_metrics(s)?;
                Ok(Diagnostics {
                    max_singular_value: maximum,
                    passive: maximum <= 1. + tolerance,
                    max_reciprocity_error: reciprocity,
                    reciprocal: reciprocity <= tolerance,
                })
            })
            .collect()
    }
}

impl PortLine {
    /// Positive delay uses exp(-j omega delay) for a matched transmitted wave.
    pub fn ideal_delay(
        port: usize,
        delay_s: f64,
        frequencies: &[f64],
        zc: Complex64,
    ) -> Result<Self> {
        if !delay_s.is_finite()
            || delay_s < 0.
            || frequencies.is_empty()
            || frequencies.iter().any(|f| !f.is_finite() || *f < 0.)
            || !finite(zc)
            || zc.re <= 0.
            || !zc.norm().is_finite()
        {
            return Err(
                "An ideal delay requires finite nonnegative time/frequencies and Re(Zc)>0".into(),
            );
        }
        let gamma_per_m: Vec<_> = frequencies
            .iter()
            .map(|f| Complex64::new(0., std::f64::consts::TAU * (f * delay_s)))
            .collect();
        if gamma_per_m.iter().any(|g| !finite(*g)) {
            return Err("The requested ideal delay phase exceeds the finite numeric range".into());
        }
        Ok(Self {
            port,
            length_m: 1.,
            gamma_per_m,
            zc_ohm: vec![zc],
        })
    }
}
