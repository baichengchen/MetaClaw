//! Port reference planes and analytic feed-line de-embedding for planar layout results (CIR-004).
//!
//! The layout solver excites each port with a gap source at the drawn trace end. A designer's
//! reference plane usually sits further along the feed trace, at the device. This module adapts
//! the drawn port and its feed trace to a reference plane ([`reference_planes`]) and removes the
//! feed line between the gap port and that plane from a solved S matrix ([`deembed`]).
//!
//! Each feed is an explicit uniform line (characteristic impedance, effective permittivity and
//! attenuation) given by the caller. Each port's fixture is the closed-form two-port of that line
//! in the port's real reference impedance; the fixtures are diagonal, so
//! `S_m = E11 + E12 S_d (I - E22 S_d)^-1 E21` is inverted exactly as
//! `S_d = (I + Y E22)^-1 Y` with `Y = E12^-1 (S_m - E11) E21^-1`.
//!
//! Limits: this is fixture-model de-embedding, not modal (TRL or multiline) calibration. It does
//! not measure the line, does not remove the gap-source parasitics and does not qualify the result
//! physically. Inputs are refused (never repaired) when they are nonfinite, outside the feed trace,
//! not passive, or would leave a non-passive de-embedded matrix.
// Index loops and NaN-refusing `!(a <= b)` comparisons are deliberate.
#![allow(clippy::needless_range_loop, clippy::neg_cmp_op_on_partial_ord)]

use std::ops::{Add, Div, Mul, Neg, Sub};

pub const SCHEMA: &str = "metaclaw.layout-em-deembed/1";
pub const SPEED_OF_LIGHT_M_PER_S: f64 = 299_792_458.0;
pub const MAX_PORTS: usize = 64;
/// Distance (mm) within which a point counts as on the closed feed rectangle.
pub const GEOMETRY_TOLERANCE_MM: f64 = 1e-9;

pub type Result<T> = std::result::Result<T, String>;

/// Minimal FP64 complex number; the module has no dependency outside `std`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct C64 {
    pub re: f64,
    pub im: f64,
}

impl C64 {
    pub const ZERO: C64 = C64 { re: 0.0, im: 0.0 };
    pub const ONE: C64 = C64 { re: 1.0, im: 0.0 };
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }
    pub fn real(re: f64) -> Self {
        Self { re, im: 0.0 }
    }
    pub fn conj(self) -> Self {
        Self::new(self.re, -self.im)
    }
    pub fn norm_sqr(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
    pub fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }
    pub fn is_finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }
    pub fn exp(self) -> Self {
        let m = self.re.exp();
        Self::new(m * self.im.cos(), m * self.im.sin())
    }
    pub fn sinh(self) -> Self {
        Self::new(
            self.re.sinh() * self.im.cos(),
            self.re.cosh() * self.im.sin(),
        )
    }
    pub fn cosh(self) -> Self {
        Self::new(
            self.re.cosh() * self.im.cos(),
            self.re.sinh() * self.im.sin(),
        )
    }
    pub fn scale(self, k: f64) -> Self {
        Self::new(self.re * k, self.im * k)
    }
}

impl Add for C64 {
    type Output = C64;
    fn add(self, o: C64) -> C64 {
        C64::new(self.re + o.re, self.im + o.im)
    }
}
impl Sub for C64 {
    type Output = C64;
    fn sub(self, o: C64) -> C64 {
        C64::new(self.re - o.re, self.im - o.im)
    }
}
impl Mul for C64 {
    type Output = C64;
    fn mul(self, o: C64) -> C64 {
        C64::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }
}
impl Div for C64 {
    type Output = C64;
    fn div(self, o: C64) -> C64 {
        // Smith's algorithm keeps the quotient accurate over a wide magnitude range.
        if o.re.abs() >= o.im.abs() {
            let r = o.im / o.re;
            let d = o.re + o.im * r;
            C64::new((self.re + self.im * r) / d, (self.im - self.re * r) / d)
        } else {
            let r = o.re / o.im;
            let d = o.re * r + o.im;
            C64::new((self.re * r + self.im) / d, (self.im * r - self.re) / d)
        }
    }
}
impl Neg for C64 {
    type Output = C64;
    fn neg(self) -> C64 {
        C64::new(-self.re, -self.im)
    }
}

pub type Matrix = Vec<Vec<C64>>;

/// A uniform feed line, stated by the caller (for example from the line-mode solve); never guessed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FeedLine {
    /// Real characteristic impedance (ohm).
    pub z0_ohms: f64,
    /// Effective relative permittivity (phase velocity c / sqrt(eps_eff)), at least 1.
    pub eps_eff: f64,
    /// Attenuation (dB per metre), frequency independent; zero for a lossless line.
    pub loss_db_per_m: f64,
}

impl FeedLine {
    fn validate(&self, port: &str) -> Result<()> {
        if !(self.z0_ohms.is_finite() && self.z0_ohms > 0.0 && self.z0_ohms <= 1e6) {
            return Err(format!(
                "Port {port}: feed line z0_ohms must be finite and in (0, 1e6]"
            ));
        }
        if !(self.eps_eff.is_finite() && (1.0..=1e4).contains(&self.eps_eff)) {
            return Err(format!(
                "Port {port}: feed line eps_eff must be finite and in [1, 1e4]"
            ));
        }
        if !(self.loss_db_per_m.is_finite() && (0.0..=1e5).contains(&self.loss_db_per_m)) {
            return Err(format!(
                "Port {port}: feed line loss_db_per_m must be finite and in [0, 1e5]"
            ));
        }
        Ok(())
    }

    /// Propagation constant gamma = alpha + j beta (1/m) at `frequency_hz`.
    pub fn gamma(&self, frequency_hz: f64) -> C64 {
        let alpha = self.loss_db_per_m * std::f64::consts::LN_10 / 20.0;
        let beta = 2.0 * std::f64::consts::PI * frequency_hz * self.eps_eff.sqrt()
            / SPEED_OF_LIGHT_M_PER_S;
        C64::new(alpha, beta)
    }
}

/// Unit direction along a feed trace, from the gap port toward the device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Toward {
    PlusX,
    MinusX,
    PlusY,
    MinusY,
}

impl Toward {
    fn unit(self) -> [f64; 2] {
        match self {
            Toward::PlusX => [1.0, 0.0],
            Toward::MinusX => [-1.0, 0.0],
            Toward::PlusY => [0.0, 1.0],
            Toward::MinusY => [0.0, -1.0],
        }
    }
}

/// One drawn port: the gap port's location, the feed trace it drives and the reference-plane shift.
#[derive(Clone, Debug, PartialEq)]
pub struct LayoutPort {
    pub id: String,
    /// Gap-port location on the trace (mm), as drawn.
    pub position_mm: [f64; 2],
    pub toward: Toward,
    /// Feed trace rectangle `[xmin, xmax, ymin, ymax]` (mm) the plane must stay on.
    pub feed_bounds_mm: [f64; 4],
    /// Distance (mm) the reference plane moves from the gap port toward the device; zero keeps it.
    pub shift_mm: f64,
    pub line: FeedLine,
    /// Real reference impedance of the solved S matrix at this port (ohm).
    pub reference_ohms: f64,
}

/// The adapted reference plane of one port.
#[derive(Clone, Debug, PartialEq)]
pub struct ReferencePlane {
    pub port: String,
    pub position_mm: [f64; 2],
    pub shift_m: f64,
    pub line: FeedLine,
    pub reference_ohms: f64,
}

fn on_rect(p: [f64; 2], r: [f64; 4]) -> bool {
    let t = GEOMETRY_TOLERANCE_MM;
    p[0] >= r[0] - t && p[0] <= r[1] + t && p[1] >= r[2] - t && p[1] <= r[3] + t
}

/// The closed axis-aligned segment from a port to its plane, as a degenerate rectangle.
fn segment(a: [f64; 2], b: [f64; 2]) -> [f64; 4] {
    [
        a[0].min(b[0]),
        a[0].max(b[0]),
        a[1].min(b[1]),
        a[1].max(b[1]),
    ]
}

fn rects_touch(a: [f64; 4], b: [f64; 4]) -> bool {
    let t = GEOMETRY_TOLERANCE_MM;
    a[0] <= b[1] + t && b[0] <= a[1] + t && a[2] <= b[3] + t && b[2] <= a[3] + t
}

/// Adapts drawn ports to reference planes, in port order, refusing anything it cannot place exactly.
pub fn reference_planes(ports: &[LayoutPort]) -> Result<Vec<ReferencePlane>> {
    if ports.is_empty() || ports.len() > MAX_PORTS {
        return Err(format!("De-embedding needs 1 to {MAX_PORTS} ports"));
    }
    let mut planes: Vec<ReferencePlane> = Vec::with_capacity(ports.len());
    let mut segments: Vec<[f64; 4]> = Vec::with_capacity(ports.len());
    for port in ports {
        let id = port.id.as_str();
        if id.is_empty() || id.len() > 64 || id.chars().any(|c| c.is_control() || c.is_whitespace())
        {
            return Err(
                "A port id must be 1 to 64 characters without spaces or control characters".into(),
            );
        }
        if planes.iter().any(|p| p.port == id) {
            return Err(format!("Port {id} is listed twice"));
        }
        port.line.validate(id)?;
        if !(port.reference_ohms.is_finite()
            && port.reference_ohms > 0.0
            && port.reference_ohms <= 1e6)
        {
            return Err(format!(
                "Port {id}: reference_ohms must be finite and in (0, 1e6]"
            ));
        }
        if !(port.shift_mm.is_finite() && port.shift_mm >= 0.0) {
            return Err(format!(
                "Port {id}: shift_mm must be finite and not negative (a plane moves toward the device only)"
            ));
        }
        let r = port.feed_bounds_mm;
        if r.iter().any(|v| !v.is_finite()) || !(r[0] < r[1] && r[2] < r[3]) {
            return Err(format!(
                "Port {id}: feed_bounds_mm must be finite [xmin, xmax, ymin, ymax] with xmin < xmax and ymin < ymax"
            ));
        }
        let p = port.position_mm;
        if p.iter().any(|v| !v.is_finite()) || !on_rect(p, r) {
            return Err(format!("Port {id}: the gap port is not on its feed trace"));
        }
        let u = port.toward.unit();
        let q = [p[0] + port.shift_mm * u[0], p[1] + port.shift_mm * u[1]];
        if !on_rect(q, r) {
            return Err(format!(
                "Port {id}: a {} mm shift leaves the feed trace; the reference plane must stay on the drawn line",
                port.shift_mm
            ));
        }
        let s = segment(p, q);
        if let Some(other) = segments.iter().position(|o| rects_touch(*o, s)) {
            return Err(format!(
                "Ports {} and {id}: their feed sections overlap, so one line cannot be removed per port",
                planes[other].port
            ));
        }
        segments.push(s);
        planes.push(ReferencePlane {
            port: id.to_string(),
            position_mm: q,
            shift_m: port.shift_mm * 1e-3,
            line: port.line,
            reference_ohms: port.reference_ohms,
        });
    }
    Ok(planes)
}

/// Closed-form S matrix of a uniform line of `length_m` in a real reference `z_ref_ohms`.
///
/// `D = 2 Zc Zr cosh(gl) + (Zc^2 + Zr^2) sinh(gl)`, `S11 = S22 = (Zc^2 - Zr^2) sinh(gl) / D`,
/// `S21 = S12 = 2 Zc Zr / D`.
pub fn line_s(line: &FeedLine, length_m: f64, frequency_hz: f64, z_ref_ohms: f64) -> [[C64; 2]; 2] {
    let gl = line.gamma(frequency_hz).scale(length_m);
    let (zc, zr) = (line.z0_ohms, z_ref_ohms);
    let d = gl.cosh().scale(2.0 * zc * zr) + gl.sinh().scale(zc * zc + zr * zr);
    let s11 = gl.sinh().scale(zc * zc - zr * zr) / d;
    let s21 = C64::real(2.0 * zc * zr) / d;
    [[s11, s21], [s21, s11]]
}

/// Solves `A X = B` for square complex `A` by Gaussian elimination with partial pivoting.
fn solve(mut a: Matrix, mut b: Matrix) -> Result<Matrix> {
    let n = a.len();
    let scale = a.iter().flatten().map(|v| v.abs()).fold(0.0, f64::max);
    for k in 0..n {
        let pivot = (k..n)
            .max_by(|&i, &j| a[i][k].abs().total_cmp(&a[j][k].abs()))
            .unwrap_or(k);
        if !(a[pivot][k].abs() > 1e-13 * scale.max(f64::MIN_POSITIVE)) {
            return Err("The de-embedding system is singular at this frequency".into());
        }
        a.swap(k, pivot);
        b.swap(k, pivot);
        for i in k + 1..n {
            let f = a[i][k] / a[k][k];
            if f == C64::ZERO {
                continue;
            }
            for j in k..n {
                let v = a[k][j];
                a[i][j] = a[i][j] - f * v;
            }
            for j in 0..b[0].len() {
                let v = b[k][j];
                b[i][j] = b[i][j] - f * v;
            }
        }
    }
    for k in (0..n).rev() {
        for j in 0..b[0].len() {
            let mut v = b[k][j];
            for i in k + 1..n {
                v = v - a[k][i] * b[i][j];
            }
            b[k][j] = v / a[k][k];
        }
    }
    Ok(b)
}

fn matmul(a: &Matrix, b: &Matrix) -> Matrix {
    let (n, m, p) = (a.len(), b.len(), b[0].len());
    let mut out = vec![vec![C64::ZERO; p]; n];
    for i in 0..n {
        for k in 0..m {
            for j in 0..p {
                out[i][j] = out[i][j] + a[i][k] * b[k][j];
            }
        }
    }
    out
}

/// Largest singular value of a square complex matrix: the square root of the largest eigenvalue of
/// `S^H S`, from cyclic Jacobi on its real symmetric `2N` embedding `[[A, -B], [B, A]]`.
pub fn largest_singular_value(s: &Matrix) -> f64 {
    let n = s.len();
    let mut h = vec![vec![C64::ZERO; n]; n];
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                h[i][j] = h[i][j] + s[k][i].conj() * s[k][j];
            }
        }
    }
    let m = 2 * n;
    let mut r = vec![vec![0.0f64; m]; m];
    for i in 0..n {
        for j in 0..n {
            r[i][j] = h[i][j].re;
            r[i + n][j + n] = h[i][j].re;
            r[i][j + n] = -h[i][j].im;
            r[i + n][j] = h[i][j].im;
        }
    }
    let total: f64 = r.iter().flatten().map(|v| v * v).sum::<f64>().sqrt();
    for _ in 0..100 {
        let off: f64 = (0..m)
            .flat_map(|i| (0..m).filter(move |&j| j != i).map(move |j| (i, j)))
            .map(|(i, j)| r[i][j] * r[i][j])
            .sum::<f64>()
            .sqrt();
        if off <= 1e-15 * total.max(f64::MIN_POSITIVE) {
            break;
        }
        for p in 0..m {
            for q in p + 1..m {
                if r[p][q] == 0.0 {
                    continue;
                }
                let theta = (r[q][q] - r[p][p]) / (2.0 * r[p][q]);
                let t = (if theta >= 0.0 { 1.0 } else { -1.0 })
                    / (theta.abs() + (theta * theta + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let sn = t * c;
                for k in 0..m {
                    let (a, b) = (r[k][p], r[k][q]);
                    r[k][p] = c * a - sn * b;
                    r[k][q] = sn * a + c * b;
                }
                for k in 0..m {
                    let (a, b) = (r[p][k], r[q][k]);
                    r[p][k] = c * a - sn * b;
                    r[q][k] = sn * a + c * b;
                }
            }
        }
    }
    (0..m).map(|i| r[i][i]).fold(0.0, f64::max).max(0.0).sqrt()
}

/// Per-port fixture terms at one frequency: (E11, E12, E21, E22), port 1 at the gap port.
fn fixtures(planes: &[ReferencePlane], frequency_hz: f64) -> Vec<[C64; 4]> {
    planes
        .iter()
        .map(|p| {
            let e = line_s(&p.line, p.shift_m, frequency_hz, p.reference_ohms);
            [e[0][0], e[0][1], e[1][0], e[1][1]]
        })
        .collect()
}

fn check_inputs(planes: &[ReferencePlane], frequencies_hz: &[f64], s: &[Matrix]) -> Result<()> {
    let n = planes.len();
    if n == 0 || n > MAX_PORTS {
        return Err(format!(
            "De-embedding needs 1 to {MAX_PORTS} reference planes"
        ));
    }
    if frequencies_hz.is_empty() || frequencies_hz.len() != s.len() {
        return Err("Each frequency needs exactly one S matrix".into());
    }
    for (i, f) in frequencies_hz.iter().enumerate() {
        if !(f.is_finite() && *f > 0.0) || (i > 0 && !(*f > frequencies_hz[i - 1])) {
            return Err("Frequencies must be finite, positive and strictly increasing".into());
        }
    }
    for (k, m) in s.iter().enumerate() {
        if m.len() != n || m.iter().any(|row| row.len() != n) {
            return Err(format!(
                "S matrix {k} is not {n} x {n} (one row and column per reference plane)"
            ));
        }
        if m.iter().flatten().any(|v| !v.is_finite()) {
            return Err(format!("S matrix {k} holds a nonfinite value"));
        }
    }
    Ok(())
}

/// Moves the planes outward: the matrix a solver at the gap ports would see for device `s_device`.
pub fn embed(
    planes: &[ReferencePlane],
    frequencies_hz: &[f64],
    s_device: &[Matrix],
) -> Result<Vec<Matrix>> {
    check_inputs(planes, frequencies_hz, s_device)?;
    let n = planes.len();
    frequencies_hz
        .iter()
        .zip(s_device)
        .map(|(&f, sd)| {
            let e = fixtures(planes, f);
            // (I - E22 S_d) X = E21  =>  S_m = E11 + E12 S_d X
            let a: Matrix = (0..n)
                .map(|i| {
                    (0..n)
                        .map(|j| if i == j { C64::ONE } else { C64::ZERO } - e[i][3] * sd[i][j])
                        .collect()
                })
                .collect();
            let b: Matrix = (0..n)
                .map(|i| {
                    (0..n)
                        .map(|j| if i == j { e[i][2] } else { C64::ZERO })
                        .collect()
                })
                .collect();
            let x = matmul(sd, &solve(a, b)?);
            Ok((0..n)
                .map(|i| {
                    (0..n)
                        .map(|j| e[i][1] * x[i][j] + if i == j { e[i][0] } else { C64::ZERO })
                        .collect()
                })
                .collect())
        })
        .collect()
}

/// A de-embedded result with the passivity record of each frequency.
#[derive(Clone, Debug, PartialEq)]
pub struct Deembedded {
    pub schema: &'static str,
    pub ports: Vec<String>,
    pub frequencies_hz: Vec<f64>,
    pub s: Vec<Matrix>,
    /// Largest singular value at the gap ports, per frequency.
    pub sigma_measured: Vec<f64>,
    /// Largest singular value at the reference planes, per frequency.
    pub sigma_deembedded: Vec<f64>,
}

/// Removes each port's feed line between the gap port and its reference plane.
///
/// Refuses a measured matrix that is already non-passive (largest singular value above
/// `1 + passivity_tolerance`), and a de-embedded matrix that would be: removing a lossy line
/// amplifies, so an inconsistent line model shows up here instead of in the circuit.
pub fn deembed(
    planes: &[ReferencePlane],
    frequencies_hz: &[f64],
    s_measured: &[Matrix],
    passivity_tolerance: f64,
) -> Result<Deembedded> {
    check_inputs(planes, frequencies_hz, s_measured)?;
    if !(passivity_tolerance.is_finite() && (0.0..=1e-2).contains(&passivity_tolerance)) {
        return Err("passivity_tolerance must be finite and in [0, 0.01]".into());
    }
    let n = planes.len();
    let limit = 1.0 + passivity_tolerance;
    let mut out = Deembedded {
        schema: SCHEMA,
        ports: planes.iter().map(|p| p.port.clone()).collect(),
        frequencies_hz: frequencies_hz.to_vec(),
        s: Vec::with_capacity(s_measured.len()),
        sigma_measured: Vec::with_capacity(s_measured.len()),
        sigma_deembedded: Vec::with_capacity(s_measured.len()),
    };
    for (&f, sm) in frequencies_hz.iter().zip(s_measured) {
        let before = largest_singular_value(sm);
        if !(before <= limit) {
            return Err(format!(
                "The solved S matrix at {f} Hz is not passive (largest singular value {before}); it is not de-embedded"
            ));
        }
        let e = fixtures(planes, f);
        if e.iter()
            .any(|t| !(t[1].abs() > 1e-300 && t[2].abs() > 1e-300))
        {
            return Err(format!(
                "A feed line at {f} Hz transmits nothing; its plane cannot be moved"
            ));
        }
        // Y = E12^-1 (S_m - E11) E21^-1, then (I + Y E22) S_d = Y.
        let y: Matrix = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| {
                        (sm[i][j] - if i == j { e[i][0] } else { C64::ZERO }) / (e[i][1] * e[j][2])
                    })
                    .collect()
            })
            .collect();
        let a: Matrix = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| if i == j { C64::ONE } else { C64::ZERO } + y[i][j] * e[j][3])
                    .collect()
            })
            .collect();
        let sd = solve(a, y.clone())?;
        if sd.iter().flatten().any(|v| !v.is_finite()) {
            return Err(format!("De-embedding at {f} Hz produced a nonfinite value"));
        }
        let after = largest_singular_value(&sd);
        if !(after <= limit) {
            return Err(format!(
                "De-embedding at {f} Hz leaves a non-passive matrix (largest singular value {after}); \
                 the stated feed line does not match the solved layout"
            ));
        }
        out.s.push(sd);
        out.sigma_measured.push(before);
        out.sigma_deembedded.push(after);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const LINE50: FeedLine = FeedLine {
        z0_ohms: 50.0,
        eps_eff: 3.27,
        loss_db_per_m: 0.0,
    };
    const LINE70_LOSSY: FeedLine = FeedLine {
        z0_ohms: 70.0,
        eps_eff: 2.9,
        loss_db_per_m: 4.5,
    };

    fn port(id: &str, x: f64, toward: Toward, shift_mm: f64, line: FeedLine) -> LayoutPort {
        // A 20 mm trace along x, 1 mm wide, centred on y = 0, starting at x.
        let bounds = match toward {
            Toward::PlusX => [x, x + 20.0, -0.5, 0.5],
            Toward::MinusX => [x - 20.0, x, -0.5, 0.5],
            _ => [x - 0.5, x + 0.5, 0.0, 20.0],
        };
        LayoutPort {
            id: id.into(),
            position_mm: [x, 0.0],
            toward,
            feed_bounds_mm: bounds,
            shift_mm,
            line,
            reference_ohms: 50.0,
        }
    }

    fn two_planes(l1: f64, l2: f64, line: FeedLine) -> Vec<ReferencePlane> {
        reference_planes(&[
            port("P1", 0.0, Toward::PlusX, l1, line),
            port("P2", 60.0, Toward::MinusX, l2, line),
        ])
        .unwrap()
    }

    fn max_diff(a: &Matrix, b: &Matrix) -> f64 {
        a.iter()
            .flatten()
            .zip(b.iter().flatten())
            .map(|(x, y)| (*x - *y).abs())
            .fold(0.0, f64::max)
    }

    const FREQS: [f64; 4] = [1e8, 2.4e9, 10e9, 40e9];

    fn device3() -> Matrix {
        // Reciprocal, Frobenius norm < 0.9 so the largest singular value is below 0.9.
        let v = |re, im| C64::new(re, im);
        vec![
            vec![v(0.21, -0.12), v(0.18, 0.2), v(-0.05, 0.1)],
            vec![v(0.18, 0.2), v(-0.3, 0.05), v(0.12, -0.16)],
            vec![v(-0.05, 0.1), v(0.12, -0.16), v(0.08, 0.22)],
        ]
    }

    #[test]
    fn plane_adapter_places_planes_on_the_drawn_feed() {
        let planes = two_planes(3.0, 4.5, LINE50);
        assert_eq!(planes[0].position_mm, [3.0, 0.0]);
        assert_eq!(planes[1].position_mm, [55.5, 0.0]);
        assert_eq!(planes[0].shift_m, 3e-3);
        let y = reference_planes(&[port("A", 0.0, Toward::PlusY, 20.0, LINE50)]).unwrap();
        assert_eq!(y[0].position_mm, [0.0, 20.0]);
    }

    #[test]
    fn matched_lossless_line_matches_the_closed_form_phase_shift() {
        let planes = two_planes(5.0, 12.0, LINE50);
        let device = vec![
            vec![C64::new(0.3, -0.1), C64::new(0.5, 0.3)],
            vec![C64::new(0.5, 0.3), C64::new(-0.2, 0.25)],
        ];
        let s: Vec<Matrix> = FREQS.iter().map(|_| device.clone()).collect();
        let measured = embed(&planes, &FREQS, &s).unwrap();
        let lengths = [5e-3, 12e-3];
        for (k, &f) in FREQS.iter().enumerate() {
            let g = LINE50.gamma(f);
            for i in 0..2 {
                for j in 0..2 {
                    let expected = device[i][j] * (-g.scale(lengths[i] + lengths[j])).exp();
                    assert!(
                        (measured[k][i][j] - expected).abs() < 1e-12,
                        "embed {f} {i}{j}"
                    );
                }
            }
        }
        let back = deembed(&planes, &FREQS, &measured, 0.0).unwrap();
        for k in 0..FREQS.len() {
            assert!(max_diff(&back.s[k], &device) < 1e-10);
            // A matched lossless line is a unitary change of reference: passivity is unchanged.
            assert!((back.sigma_deembedded[k] - back.sigma_measured[k]).abs() < 1e-12);
        }
        assert_eq!(back.schema, SCHEMA);
        assert_eq!(back.ports, vec!["P1".to_string(), "P2".to_string()]);
    }

    #[test]
    fn thru_line_deembeds_to_an_ideal_thru_for_matched_and_mismatched_lines() {
        for line in [LINE50, LINE70_LOSSY] {
            let (l1, l2) = (7.25, 11.5);
            let planes = two_planes(l1, l2, line);
            let measured: Vec<Matrix> = FREQS
                .iter()
                .map(|&f| {
                    line_s(&line, (l1 + l2) * 1e-3, f, 50.0)
                        .iter()
                        .map(|r| r.to_vec())
                        .collect()
                })
                .collect();
            let out = deembed(&planes, &FREQS, &measured, 1e-12).unwrap();
            let thru = vec![vec![C64::ZERO, C64::ONE], vec![C64::ONE, C64::ZERO]];
            for k in 0..FREQS.len() {
                assert!(
                    max_diff(&out.s[k], &thru) < 1e-10,
                    "{line:?} at {}: {:?}",
                    FREQS[k],
                    out.s[k]
                );
            }
        }
    }

    #[test]
    fn one_port_load_matches_the_transmission_line_input_impedance() {
        // Zin = Zc (ZL + Zc tanh gl) / (Zc + ZL tanh gl); the de-embedded reflection is (ZL - Zr) / (ZL + Zr).
        let zl = C64::new(23.0, -41.0);
        let zr = 50.0;
        let line = LINE70_LOSSY;
        let shift_mm = 9.0;
        let planes = reference_planes(&[port("P1", 0.0, Toward::PlusX, shift_mm, line)]).unwrap();
        let measured: Vec<Matrix> = FREQS
            .iter()
            .map(|&f| {
                let gl = line.gamma(f).scale(shift_mm * 1e-3);
                let th = gl.sinh() / gl.cosh();
                let zc = C64::real(line.z0_ohms);
                let zin = zc * (zl + zc * th) / (zc + zl * th);
                vec![vec![(zin - C64::real(zr)) / (zin + C64::real(zr))]]
            })
            .collect();
        let out = deembed(&planes, &FREQS, &measured, 1e-12).unwrap();
        let gamma_load = (zl - C64::real(zr)) / (zl + C64::real(zr));
        for k in 0..FREQS.len() {
            assert!(
                (out.s[k][0][0] - gamma_load).abs() < 1e-10,
                "{} {:?}",
                FREQS[k],
                out.s[k][0][0]
            );
        }
    }

    #[test]
    fn mismatched_lossy_three_port_round_trips() {
        let planes = reference_planes(&[
            port("P1", 0.0, Toward::PlusX, 2.0, LINE70_LOSSY),
            port(
                "P2",
                60.0,
                Toward::MinusX,
                6.5,
                FeedLine {
                    z0_ohms: 35.0,
                    eps_eff: 6.1,
                    loss_db_per_m: 9.0,
                },
            ),
            port("P3", 30.0, Toward::PlusY, 4.0, LINE50),
        ])
        .unwrap();
        let s: Vec<Matrix> = FREQS.iter().map(|_| device3()).collect();
        let measured = embed(&planes, &FREQS, &s).unwrap();
        let back = deembed(&planes, &FREQS, &measured, 1e-12).unwrap();
        for k in 0..FREQS.len() {
            assert!(max_diff(&back.s[k], &device3()) < 1e-10);
            // Reciprocity survives: the fixtures are reciprocal.
            assert!((back.s[k][0][1] - back.s[k][1][0]).abs() < 1e-10);
            // A lossy feed makes the gap-port matrix no more active than the device.
            assert!(back.sigma_measured[k] <= back.sigma_deembedded[k] + 1e-12);
        }
    }

    #[test]
    fn zero_shift_is_the_identity() {
        let planes = reference_planes(&[
            port("P1", 0.0, Toward::PlusX, 0.0, LINE70_LOSSY),
            port("P2", 60.0, Toward::MinusX, 0.0, LINE50),
            port("P3", 30.0, Toward::PlusY, 0.0, LINE50),
        ])
        .unwrap();
        let s: Vec<Matrix> = FREQS.iter().map(|_| device3()).collect();
        let out = deembed(&planes, &FREQS, &s, 0.0).unwrap();
        for k in 0..FREQS.len() {
            assert!(max_diff(&out.s[k], &device3()) < 1e-15);
        }
    }

    #[test]
    fn singular_value_matches_known_matrices() {
        let thru = vec![vec![C64::ZERO, C64::ONE], vec![C64::ONE, C64::ZERO]];
        assert!((largest_singular_value(&thru) - 1.0).abs() < 1e-14);
        let diag = vec![
            vec![C64::new(0.0, 0.3), C64::ZERO],
            vec![C64::ZERO, C64::new(-0.4, 0.3)],
        ];
        assert!((largest_singular_value(&diag) - 0.5).abs() < 1e-14);
        // Rank one u v^H with |u| = |v| = 1 scaled by 0.7.
        let u = [C64::new(0.6, 0.0), C64::new(0.0, 0.8)];
        let v = [
            C64::new(0.0, 1.0 / 2f64.sqrt()),
            C64::new(1.0 / 2f64.sqrt(), 0.0),
        ];
        let r: Matrix = (0..2)
            .map(|i| (0..2).map(|j| (u[i] * v[j].conj()).scale(0.7)).collect())
            .collect();
        assert!((largest_singular_value(&r) - 0.7).abs() < 1e-13);
    }

    #[test]
    fn removing_more_loss_than_the_layout_has_is_refused_as_non_passive() {
        let lossless = two_planes(10.0, 10.0, LINE50);
        let thru: Vec<Matrix> = FREQS
            .iter()
            .map(|&f| {
                line_s(&LINE50, 20e-3, f, 50.0)
                    .iter()
                    .map(|r| r.to_vec())
                    .collect()
            })
            .collect();
        assert!(deembed(&lossless, &FREQS, &thru, 1e-9).is_ok());
        let lossy = two_planes(
            10.0,
            10.0,
            FeedLine {
                loss_db_per_m: 20.0,
                ..LINE50
            },
        );
        let err = deembed(&lossy, &FREQS, &thru, 1e-9).unwrap_err();
        assert!(err.contains("non-passive"), "{err}");
        let active = vec![vec![
            vec![C64::new(1.2, 0.0), C64::ZERO],
            vec![C64::ZERO, C64::ZERO],
        ]];
        let err = deembed(&lossless, &FREQS[..1], &active, 1e-9).unwrap_err();
        assert!(err.contains("not passive"), "{err}");
    }

    #[test]
    fn invalid_ports_and_planes_are_refused() {
        let ok = port("P1", 0.0, Toward::PlusX, 3.0, LINE50);
        let refuse = |p: LayoutPort, text: &str| {
            let err = reference_planes(&[p]).unwrap_err();
            assert!(err.contains(text), "{err} lacks {text}");
        };
        refuse(
            LayoutPort {
                shift_mm: -1.0,
                ..ok.clone()
            },
            "not negative",
        );
        refuse(
            LayoutPort {
                shift_mm: f64::NAN,
                ..ok.clone()
            },
            "shift_mm",
        );
        refuse(
            LayoutPort {
                shift_mm: 20.5,
                ..ok.clone()
            },
            "leaves the feed trace",
        );
        refuse(
            LayoutPort {
                toward: Toward::MinusX,
                ..ok.clone()
            },
            "leaves the feed trace",
        );
        refuse(
            LayoutPort {
                position_mm: [0.0, 2.0],
                ..ok.clone()
            },
            "not on its feed trace",
        );
        refuse(
            LayoutPort {
                feed_bounds_mm: [1.0, 0.0, -0.5, 0.5],
                ..ok.clone()
            },
            "feed_bounds_mm",
        );
        refuse(
            LayoutPort {
                reference_ohms: 0.0,
                ..ok.clone()
            },
            "reference_ohms",
        );
        refuse(
            LayoutPort {
                line: FeedLine {
                    z0_ohms: -50.0,
                    ..LINE50
                },
                ..ok.clone()
            },
            "z0_ohms",
        );
        refuse(
            LayoutPort {
                line: FeedLine {
                    eps_eff: 0.5,
                    ..LINE50
                },
                ..ok.clone()
            },
            "eps_eff",
        );
        refuse(
            LayoutPort {
                line: FeedLine {
                    loss_db_per_m: -1.0,
                    ..LINE50
                },
                ..ok.clone()
            },
            "loss_db_per_m",
        );
        refuse(
            LayoutPort {
                id: "P 1".into(),
                ..ok.clone()
            },
            "port id",
        );
        assert!(reference_planes(&[]).unwrap_err().contains("1 to"));
        assert!(
            reference_planes(&[ok.clone(), ok.clone()])
                .unwrap_err()
                .contains("twice")
        );
        let crossing = LayoutPort {
            id: "P2".into(),
            position_mm: [2.0, 0.0],
            feed_bounds_mm: [0.0, 20.0, -0.5, 0.5],
            ..ok.clone()
        };
        assert!(
            reference_planes(&[ok.clone(), crossing])
                .unwrap_err()
                .contains("overlap")
        );
    }

    #[test]
    fn malformed_frequencies_and_matrices_are_refused() {
        let planes = two_planes(1.0, 1.0, LINE50);
        let id2 = vec![vec![C64::ZERO, C64::ONE], vec![C64::ONE, C64::ZERO]];
        let err = |f: &[f64], s: Vec<Matrix>| deembed(&planes, f, &s, 0.0).unwrap_err();
        assert!(err(&[1e9, 1e9], vec![id2.clone(), id2.clone()]).contains("strictly increasing"));
        assert!(err(&[-1e9], vec![id2.clone()]).contains("positive"));
        assert!(err(&[f64::NAN], vec![id2.clone()]).contains("finite"));
        assert!(err(&[1e9, 2e9], vec![id2.clone()]).contains("exactly one"));
        assert!(err(&[1e9], vec![vec![vec![C64::ZERO]]]).contains("2 x 2"));
        assert!(
            err(
                &[1e9],
                vec![vec![
                    vec![C64::ZERO, C64::new(f64::INFINITY, 0.0)],
                    vec![C64::ONE, C64::ZERO]
                ]]
            )
            .contains("nonfinite")
        );
        assert!(
            deembed(&planes, &[1e9], std::slice::from_ref(&id2), f64::NAN)
                .unwrap_err()
                .contains("passivity_tolerance")
        );
        assert!(
            deembed(&planes, &[1e9], std::slice::from_ref(&id2), 0.5)
                .unwrap_err()
                .contains("passivity_tolerance")
        );
        assert!(
            deembed(&[], &[1e9], &[id2], 0.0)
                .unwrap_err()
                .contains("reference planes")
        );
    }
}
