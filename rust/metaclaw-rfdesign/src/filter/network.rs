//! Port of `filterlib.branched_network`: quasi-static microstrip element stamps from drawn
//! dimensions, two-port conversions and the terminated nodal (Kirchhoff) solve.
//!
//! Element models are the module's: Hammerstad-Jensen single-strip impedance and effective
//! permittivity, Kirschning-Jansen zero-thickness even/odd modes, dielectric plus smooth-copper
//! conductor attenuation and the Hammerstad open-end extension.  No dispersion, discontinuity,
//! radiation, roughness or parasitic-coupling model exists in the source and none is added here.
use super::complex::{solve, C64, M2, J, ONE, ZERO};
use std::f64::consts::PI;

pub(crate) const C0: f64 = 299_792_458.0;
pub(crate) const ETA0: f64 = 376.730313461;
pub(crate) const MU0: f64 = 4e-7 * PI;
pub(crate) const ENGINE_VERSION: &str = "branched-network-1";

/// Per-row substrate (nominal or one tolerance corner); `er`/`h_mm` move, loss parameters stay.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Sub {
    pub er: f64,
    pub h_mm: f64,
    pub tan_d: f64,
    pub t_um: f64,
    pub sigma: f64,
}

impl Sub {
    pub(crate) fn h_m(&self) -> f64 {
        self.h_mm * 1e-3
    }
    pub(crate) fn t_m(&self) -> f64 {
        self.t_um * 1e-6
    }
    /// `Substrate.__post_init__` admission (values already finite numbers).
    pub(crate) fn check(&self) -> Result<(), String> {
        if !(self.er > 1.0 && self.er <= 18.0) {
            return Err("substrate er must satisfy 1 < er <= 18".into());
        }
        if self.tan_d > 0.2 {
            return Err("substrate tan_d must not exceed 0.2".into());
        }
        if self.t_um * 1e-3 / self.h_mm > 0.1 {
            return Err("copper thickness must not exceed h/10".into());
        }
        if self.sigma < 1e5 {
            return Err("conductivity must be at least 1e5 S/m".into());
        }
        Ok(())
    }
}

/// Hammerstad-Jensen zero-thickness impedance and effective permittivity `(z0_ohm, eps_eff)`.
pub(crate) fn microstrip_static(width_m: f64, h_m: f64, er: f64) -> (f64, f64) {
    let u = width_m / h_m;
    let u4 = u.powf(4.0);
    let a = 1.0 + ((u4 + (u / 52.0) * (u / 52.0)) / (u4 + 0.432)).ln() / 49.0
        + (1.0 + (u / 18.1).powf(3.0)).ln() / 18.7;
    let b = 0.564 * ((er - 0.9) / (er + 3.0)).powf(0.053);
    let ee = (er + 1.0) / 2.0 + (er - 1.0) / 2.0 * (1.0 + 10.0 / u).powf(-a * b);
    let fu = 6.0 + (2.0 * PI - 6.0) * (-(30.666 / u).powf(0.7528)).exp();
    let z_air = ETA0 / (2.0 * PI) * (fu / u + (1.0 + (2.0 / u) * (2.0 / u)).sqrt()).ln();
    (z_air / ee.sqrt(), ee)
}

/// Invert [`microstrip_static`] by 80 bisection steps between 0.05 h and 20 h.
pub(crate) fn microstrip_width_for_impedance(z: f64, h_m: f64, er: f64) -> Result<f64, String> {
    let mut lo = 0.05 * h_m;
    let mut hi = 20.0 * h_m;
    let (z_lo, _) = microstrip_static(lo, h_m, er);
    let (z_hi, _) = microstrip_static(hi, h_m, er);
    if z > z_lo || z < z_hi {
        return Err("requested line impedance is outside the admitted width range".into());
    }
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        let (zm, _) = microstrip_static(mid, h_m, er);
        if zm > z {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(0.5 * (lo + hi))
}

/// Dielectric plus smooth-conductor attenuation (Np/m), `planar_coupled` form.
#[allow(clippy::too_many_arguments)]
pub(crate) fn microstrip_attenuation(
    f: f64,
    width_m: f64,
    er: f64,
    ee: f64,
    z: f64,
    z_avg: f64,
    tan_d: f64,
    sigma: f64,
    conductor: bool,
) -> f64 {
    let mut alpha = PI * f / C0 * er / ee.sqrt() * (ee - 1.0) / (er - 1.0) * tan_d;
    if conductor {
        let rs = (PI * f * MU0 / sigma).sqrt();
        let ki = (-1.2 * (z_avg / ETA0).powf(0.7)).exp();
        alpha += rs * ki / (z * width_m);
    }
    alpha
}

pub(crate) struct Modal {
    pub ze: f64,
    pub zo: f64,
    pub eps_even: f64,
    pub eps_odd: f64,
}

/// Kirschning-Jansen even/odd modal values, `thickness_model="zero"` (the studio's model).
pub(crate) fn coupled_microstrip_modal(width_m: f64, gap_m: f64, h: f64, er: f64) -> Modal {
    let w = width_m;
    let gap = gap_m;
    let u = w / h;
    let g = gap / h;
    let ue = u;
    let uo = u;
    let v = ue * (20.0 + g * g) / (10.0 + g * g) + g * (-g).exp();
    let (_, ee) = microstrip_static(v * h, h, er);
    let (_, e_single) = microstrip_static(uo * h, h, er);
    let d = 0.593 + 0.694 * (-0.562 * uo).exp();
    let bo = 0.747 * er / (0.15 + er);
    let co = bo - (bo - 0.207) * (-0.414 * uo).exp();
    let ao = 0.7287 * (e_single - (er + 1.0) / 2.0) * (1.0 - (-0.179 * uo).exp());
    let eo = ((er + 1.0) / 2.0 + ao - e_single) * (-co * g.powf(d)).exp() + e_single;
    let (z_air, _) = microstrip_static(w, h, 1.0);
    let z_single = z_air / e_single.sqrt();
    let q1 = 0.8695 * ue.powf(0.194);
    let q2 = 1.0 + 0.7519 * g + 0.189 * g.powf(2.31);
    let q3 = 0.1975
        + (16.6 + (8.4 / g).powf(6.0)).powf(-0.387)
        + (g.powf(10.0) / (1.0 + (g / 3.4).powf(10.0))).ln() / 241.0;
    let q4 = 2.0 * q1 / q2 / ((-g).exp() * ue.powf(q3) + (2.0 - (-g).exp()) * ue.powf(-q3));
    let q5 = 1.794 + 1.14 * (1.0 + 0.638 / (g + 0.517 * g.powf(2.43))).ln();
    let q6 = 0.2305
        + (g.powf(10.0) / (1.0 + (g / 5.8).powf(10.0))).ln() / 281.3
        + (1.0 + 0.598 * g.powf(1.154)).ln() / 5.1;
    let q7 = (10.0 + 190.0 * g * g) / (1.0 + 82.3 * g.powf(3.0));
    let q8 = (-6.5 - 0.95 * g.ln() - (g / 0.15).powf(5.0)).exp();
    let q9 = q7.ln() * (q8 + 1.0 / 16.5);
    let q10 = (q2 * q4 - q5 * (uo.ln() * q6 * uo.powf(-q9)).exp()) / q2;
    let ze = (e_single / ee).sqrt() * z_single / (1.0 - z_single * e_single.sqrt() * q4 / ETA0);
    let zo = (e_single / eo).sqrt() * z_single / (1.0 - z_single * e_single.sqrt() * q10 / ETA0);
    Modal { ze, zo, eps_even: ee, eps_odd: eo }
}

/// Hammerstad open-end extension in metres.
pub(crate) fn open_end_extension_m(width_m: f64, h_m: f64, er: f64) -> f64 {
    let u = width_m / h_m;
    0.102 * h_m * (u + 0.106) / (u + 0.264) * (1.166 + (er + 1.0) / er * (0.9 + (u + 2.475).ln()))
}

/// sin and cos of `phase - j*attenuation` from real trigonometric parts (exact identities).
fn sin_cos(phase: f64, att: f64) -> (C64, C64) {
    let (sa, ca) = (phase.sin(), phase.cos());
    let (cb, sb) = (att.cosh(), att.sinh());
    (C64::new(sa * cb, -ca * sb), C64::new(ca * cb, sa * sb))
}

fn beta(f: f64, ee: f64) -> f64 {
    2.0 * PI * f / C0 * ee.sqrt()
}

fn line_terms(f: f64, width_m: f64, length_m: f64, sub: &Sub) -> (f64, C64, C64) {
    let (z, ee) = microstrip_static(width_m, sub.h_m(), sub.er);
    let alpha = microstrip_attenuation(f, width_m, sub.er, ee, z, z, sub.tan_d, sub.sigma, true);
    let (s, c) = sin_cos(beta(f, ee) * length_m, alpha * length_m);
    (z, s, c)
}

/// Lossy microstrip line ABCD.
pub(crate) fn line_abcd(f: f64, width_m: f64, length_m: f64, sub: &Sub) -> M2 {
    let (z, s, c) = line_terms(f, width_m, length_m, sub);
    M2 { a: c, b: (J * z) * s, c: (J * s) / z, d: c }
}

/// Lossy microstrip line admittance matrix (currents into both terminals).
pub(crate) fn line_y(f: f64, width_m: f64, length_m: f64, sub: &Sub) -> M2 {
    let (z, s, c) = line_terms(f, width_m, length_m, sub);
    let trans = J / (s * z);
    let diag = -c * trans;
    M2 { a: diag, b: trans, c: trans, d: diag }
}

fn coupled_modal_blocks(
    f: f64,
    width_m: f64,
    gap_m: f64,
    length_m: f64,
    sub: &Sub,
) -> Result<(C64, C64, C64, C64), String> {
    let m = coupled_microstrip_modal(width_m, gap_m, sub.h_m(), sub.er);
    let (ze, zo, ee, eo) = (m.ze, m.zo, m.eps_even, m.eps_odd);
    let admissible = ze.is_finite()
        && zo.is_finite()
        && ze > zo
        && zo > 0.0
        && ee > 1.0
        && eo > 1.0
        && ee < sub.er
        && eo < sub.er;
    if !admissible {
        return Err("coupled-line model returned inadmissible modal values".into());
    }
    let z_avg = (ze + zo) / 2.0;
    let ae = microstrip_attenuation(f, width_m, sub.er, ee, ze, z_avg, sub.tan_d, sub.sigma, true);
    let ao = microstrip_attenuation(f, width_m, sub.er, eo, zo, z_avg, sub.tan_d, sub.sigma, true);
    let (sin_e, cos_e) = sin_cos(beta(f, ee) * length_m, ae * length_m);
    let (sin_o, cos_o) = sin_cos(beta(f, eo) * length_m, ao * length_m);
    let yt_e = J / (sin_e * ze);
    let yt_o = J / (sin_o * zo);
    Ok((-cos_e * yt_e, yt_e, -cos_o * yt_o, yt_o))
}

/// Shunt admittance of the open-end fringing as a short lossy open stub.
pub(crate) fn open_end_admittance(f: f64, width_m: f64, sub: &Sub) -> C64 {
    let (zs, ee) = microstrip_static(width_m, sub.h_m(), sub.er);
    let alpha = microstrip_attenuation(f, width_m, sub.er, ee, zs, zs, sub.tan_d, sub.sigma, true);
    let extension = open_end_extension_m(width_m, sub.h_m(), sub.er);
    let x = 2.0 * alpha * extension;
    let y = 2.0 * beta(f, ee) * extension;
    let den = x.cosh() + y.cos();
    C64::new(x.sinh() / den, y.sin() / den) / zs
}

/// Two-port Y between diagonal terminals of a coupled section with open, fringing-loaded far ends.
pub(crate) fn coupled_section_y2(
    f: f64,
    width_m: f64,
    gap_m: f64,
    length_m: f64,
    sub: &Sub,
) -> Result<M2, String> {
    let (yd_e, yt_e, yd_o, yt_o) = coupled_modal_blocks(f, width_m, gap_m, length_m, sub)?;
    let s = (yd_e + yd_o) / 2.0;
    let p = (yt_e + yt_o) / 2.0;
    let q = (yd_e - yd_o) / 2.0;
    let r = (yt_e - yt_o) / 2.0;
    let yo = open_end_admittance(f, width_m, sub);
    let lam_plus = (s + r) - (p + q).square() / (s + yo + r);
    let lam_minus = (s - r) - (p - q).square() / (s + yo - r);
    let diag = (lam_plus + lam_minus) / 2.0;
    let off = (lam_plus - lam_minus) / 2.0;
    Ok(M2 { a: diag, b: off, c: off, d: diag })
}

pub(crate) fn y_to_abcd(y: &M2) -> M2 {
    let (y11, y12, y21, y22) = (y.a, y.b, y.c, y.d);
    M2 {
        a: -y22 / y21,
        b: C64::real(-1.0) / y21,
        c: -(y11 * y22 - y12 * y21) / y21,
        d: -y11 / y21,
    }
}

pub(crate) fn abcd_to_y(m: &M2) -> M2 {
    let (a, b, c, d) = (m.a, m.b, m.c, m.d);
    M2 { a: d / b, b: (b * c - a * d) / b, c: C64::real(-1.0) / b, d: a / b }
}

/// Left-to-right product of ABCD blocks.
pub(crate) fn cascade_abcd(blocks: &[M2]) -> M2 {
    let mut out = blocks[0];
    for block in &blocks[1..] {
        out = out.mul(block);
    }
    out
}

/// `(S11, S21)` of an ABCD two-port between `z0` terminations.
pub(crate) fn abcd_to_s11_s21(m: &M2, z0: f64) -> (C64, C64) {
    let (a, b, c, d) = (m.a, m.b, m.c, m.d);
    let den = a + b / z0 + c * z0 + d;
    ((a + b / z0 - c * z0 - d) / den, C64::real(2.0) / den)
}

/// Domain admission of `NodalNetwork.add_line` (conductor loss always on in the studio).
pub(crate) fn check_line_domain(width_m: f64, sub: &Sub, f_min: f64) -> Result<(), String> {
    let ratio = width_m / sub.h_m();
    if !ratio.is_finite() || ratio < 0.1 - 1e-12 || ratio > 10.0 + 1e-12 {
        return Err("microstrip model requires 0.1 <= width/h <= 10".into());
    }
    if sub.t_m() <= 0.0 {
        return Err("positive copper thickness is required for conductor loss".into());
    }
    if width_m <= 2.0 * sub.t_m() {
        return Err("microstrip model requires width > 2 t".into());
    }
    let skin = 1.0 / (PI * f_min * MU0 * sub.sigma).sqrt();
    if sub.t_m() <= 3.0 * skin {
        return Err("conductor attenuation requires thickness greater than three skin depths".into());
    }
    Ok(())
}

pub(crate) fn check_length(length_m: f64) -> Result<(), String> {
    if !length_m.is_finite() || length_m <= 0.0 {
        return Err("element lengths must be finite and positive".into());
    }
    Ok(())
}

/// Named-node admittance network with two resistive reference ports at one frequency.
pub(crate) struct Nodal {
    pub nodes: Vec<String>,
    pub elements: Vec<(String, Vec<usize>, Vec<Vec<C64>>)>,
}

impl Nodal {
    pub(crate) fn new() -> Self {
        Self { nodes: Vec::new(), elements: Vec::new() }
    }
    pub(crate) fn node(&mut self, name: &str) -> usize {
        if let Some(i) = self.nodes.iter().position(|n| n == name) {
            return i;
        }
        self.nodes.push(name.to_string());
        self.nodes.len() - 1
    }
    pub(crate) fn index(&self, name: &str) -> usize {
        self.nodes.iter().position(|n| n == name).expect("known node")
    }
    pub(crate) fn add2(&mut self, name: &str, a: &str, b: &str, y: &M2) {
        let ia = self.node(a);
        let ib = self.node(b);
        self.elements.push((name.to_string(), vec![ia, ib], vec![vec![y.a, y.b], vec![y.c, y.d]]));
    }
    pub(crate) fn element(&self, name: &str) -> &(String, Vec<usize>, Vec<Vec<C64>>) {
        self.elements.iter().find(|e| e.0 == name).expect("known element")
    }
    /// Terminated solve with a unit source at port 1 (`excite=(0,)`): node voltages.
    pub(crate) fn solve_port1(&self, z0: f64, p1: usize, p2: usize) -> Vec<C64> {
        let n = self.nodes.len();
        let mut y = vec![vec![ZERO; n]; n];
        for (_, idx, block) in &self.elements {
            for (i, &ni) in idx.iter().enumerate() {
                for (j, &nj) in idx.iter().enumerate() {
                    y[ni][nj] = y[ni][nj] + block[i][j];
                }
            }
        }
        let mut system: Vec<Vec<C64>> =
            y.iter().map(|row| row.iter().map(|v| C64::real(z0) * *v).collect()).collect();
        system[p1][p1] = system[p1][p1] + ONE;
        system[p2][p2] = system[p2][p2] + ONE;
        let mut rhs = vec![vec![ZERO]; n];
        rhs[p1][0] = ONE;
        solve(system, rhs).into_iter().map(|row| row[0]).collect()
    }
    /// Currents flowing into the element at each terminal.
    pub(crate) fn terminal_currents(&self, name: &str, v: &[C64]) -> Vec<C64> {
        let (_, idx, y) = self.element(name);
        (0..idx.len())
            .map(|i| {
                let mut acc = y[i][0] * v[idx[0]];
                for (j, &nj) in idx.iter().enumerate().skip(1) {
                    acc = acc + y[i][j] * v[nj];
                }
                acc
            })
            .collect()
    }
}
