//! Bounded CPU harmonic adapter for the HARP electric operators (`harmonic_executor`).
//!
//! The generic route uses a supplied normalized Yee curl and loss rate. The
//! antenna route reuses the native recursive CPML transfers at the staggered
//! clocks (`copper_frequency._stretched_curls`) and the copper edit operator
//! assembly as its explicit oracle. Application retains curls, diagonal loss
//! and low-rank ports, not the electric curl-curl matrix.
//!
//! Phasors use exp(+j omega t). `Continuous` is the semidiscrete Yee pencil;
//! `Discrete` is the exact leapfrog/trapezoidal symbol including the midpoint
//! port voltage. Continuous CPML/copper is unsupported. Zero frequency is
//! rejected; a lossless resonant singular system can still fail. The "ideal"
//! preconditioner is a tiny-test control, not a scalable preconditioner.
use super::C64;
use super::EditError;
use super::dense::Trans;
use super::factor::{Factor, SparseLu};
use super::operator::OperatorContext;
use super::sparse::{Csr, cdiv, norm2, rc, vdot};
use crate::Layout;

/// Native metric curl (antenna_yee.hpp): maps energy-normalized E to minus the H derivative, four entries per E.
pub fn native_curl(
    layout: &Layout,
    ie: &[f64],
    sh: &[f64],
    widths: &[f64],
) -> Result<Csr<f64>, EditError> {
    let l = &layout.v;
    let ne = layout.count(true);
    let nh = layout.count(false);
    if ie.len() != ne || sh.len() != nh {
        return Err(EditError::value(
            "native_curl: ie/sh lengths disagree with the layout",
        ));
    }
    let mut rows = Vec::with_capacity(4 * ne);
    let mut cols = Vec::with_capacity(4 * ne);
    let mut vals = Vec::with_capacity(4 * ne);
    for c in 0..3 {
        let shape = layout.dims(true, c);
        let count = shape[0] * shape[1] * shape[2];
        for local in 0..count {
            let mut g = [
                local / (shape[1] * shape[2]),
                (local / shape[2]) % shape[1],
                local % shape[2],
            ];
            for (a, v) in g.iter_mut().enumerate() {
                if a != c {
                    *v += 1;
                }
            }
            let e = l[13 + c] as usize + local;
            for a in 0..3 {
                if a == c {
                    continue;
                }
                let b = 3 - a - c;
                let sign = if c == (a + 2) % 3 { 1. } else { -1. };
                for (shift, orientation) in [(0isize, -1.), (-1isize, 1.)] {
                    let mut q = g;
                    q[b] = (q[b] as isize + shift) as usize;
                    let hd = layout.dims(false, a);
                    let h = l[25 + a] as usize + (q[0] * hd[1] + q[1]) * hd[2] + q[2];
                    rows.push(h);
                    cols.push(e);
                    vals.push(
                        ie[e] * sign * orientation * sh[h] / widths[l[28 + b] as usize + q[b]],
                    );
                }
            }
        }
    }
    Ok(Csr::from_triplets(nh, ne, &rows, &cols, &vals))
}

/// Stretched curls and history transfers at one frequency.
#[derive(Clone, Debug)]
pub struct StretchedCurls {
    pub ch: Csr<C64>,
    pub ce: Csr<C64>,
    pub hh: Csr<C64>,
    pub he: Csr<C64>,
}

/// Transfer of the native hist' = b hist + a d recurrence at the staggered clocks.
pub fn stretched_curls(
    layout: &Layout,
    curl: &Csr<f64>,
    profiles: &[f64],
    dt: f64,
    frequency: f64,
) -> Result<StretchedCurls, EditError> {
    let l = &layout.v;
    let ne = layout.count(true);
    let nh = layout.count(false);
    if profiles.len() != 3 * layout.profile_rows() {
        return Err(EditError::value(
            "stretched_curls: profile rows disagree with the layout",
        ));
    }
    let lens = [l[0] as usize + 1, l[1] as usize + 1, l[2] as usize + 1];
    let offsets = [0, 2 * lens[0] - 1, 2 * lens[0] - 1 + 2 * lens[1] - 1];
    let angle = -2. * core::f64::consts::PI * frequency * dt;
    let zinv = C64::new(angle.cos(), angle.sin());
    let factor = |row: usize| -> (C64, C64) {
        let p = &profiles[3 * row..3 * row + 3];
        let denominator = C64::new(1. - p[2] * zinv.re, -(p[2] * zinv.im));
        let memory = cdiv(C64::new(p[1], 0.), denominator);
        (C64::new(p[0] + memory.re, memory.im), memory)
    };
    let component = |t: usize, electric: bool| -> usize {
        let base = if electric { 13 } else { 25 };
        if t >= l[base + 2] as usize {
            2
        } else if t >= l[base + 1] as usize {
            1
        } else {
            0
        }
    };
    let nnz = curl.nnz();
    let (mut ch_v, mut ce_v, mut hh_v, mut he_v) = (
        Vec::with_capacity(nnz),
        Vec::with_capacity(nnz),
        Vec::with_capacity(nnz),
        Vec::with_capacity(nnz),
    );
    let (mut hrows, mut erows, mut hh_rows, mut he_rows) = (
        Vec::with_capacity(nnz),
        Vec::with_capacity(nnz),
        Vec::with_capacity(nnz),
        Vec::with_capacity(nnz),
    );
    for h in 0..curl.nrows {
        for p in curl.indptr[h]..curl.indptr[h + 1] {
            let e = curl.indices[p];
            let value = curl.data[p];
            let c = component(e, true);
            let a = component(h, false);
            if c == a {
                return Err(EditError::value("native curl couples equal components"));
            }
            let b = 3 - a - c;
            let ed = layout.dims(true, c);
            let elocal = e - l[13 + c] as usize;
            let ecoord = [
                elocal / (ed[1] * ed[2]),
                (elocal / ed[2]) % ed[1],
                elocal % ed[2],
            ];
            let hd = layout.dims(false, a);
            let hlocal = h - l[25 + a] as usize;
            let hcoord = [
                hlocal / (hd[1] * hd[2]),
                (hlocal / hd[2]) % hd[1],
                hlocal % hd[2],
            ];
            let eprofile = offsets[b] + ecoord[b] + 1;
            let hprofile = offsets[b] + lens[b] + hcoord[b];
            let others: Vec<usize> = (0..3).filter(|&v| v != c).collect();
            let eterm = others.iter().position(|&v| v == a).unwrap_or(0);
            let hterm = if c == (a + 2) % 3 { 0 } else { 1 };
            let (fh, mh) = factor(hprofile);
            let (fe, me) = factor(eprofile);
            hrows.push(h);
            erows.push(e);
            ch_v.push(rc(value, fh));
            ce_v.push(rc(value, fe));
            hh_rows.push(hterm * nh + h);
            hh_v.push(rc(value, mh));
            he_rows.push(eterm * ne + e);
            he_v.push(rc(value, me));
        }
    }
    Ok(StretchedCurls {
        ch: Csr::from_triplets(nh, ne, &hrows, &erows, &ch_v),
        ce: Csr::from_triplets(ne, nh, &erows, &hrows, &ce_v),
        hh: Csr::from_triplets(2 * nh, ne, &hh_rows, &erows, &hh_v),
        he: Csr::from_triplets(2 * ne, nh, &he_rows, &hrows, &he_v),
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HarmonicMode {
    Continuous,
    Discrete,
}

/// Antenna binding: the prepared Direct coefficients, lift and source projection of `from_antenna`.
#[derive(Clone, Debug)]
struct AntennaRoute {
    layout: Layout,
    curl: Csr<f64>,
    profiles: Vec<f64>,
    lift: Csr<f64>,
    lift_t: Csr<f64>,
    native_loss: Vec<f64>,
    dispersive: Option<crate::dispersive_scene::PreparedDispersion>,
    surface: Option<(Vec<usize>, Vec<f64>, Vec<f64>)>,
}

/// Matrix-free E-only operator in normalized sqrt(joule) coordinates.
#[derive(Clone, Debug)]
pub struct HarmonicExecutor {
    pub mode: HarmonicMode,
    pub dt_s: Option<f64>,
    pub dimension: usize,
    /// Power-conjugate port vectors G, row-major (dimension x ports).
    pub g: Vec<f64>,
    pub ports: usize,
    pub resistances: Vec<f64>,
    ch: Csr<C64>,
    ce: Csr<C64>,
    loss: Vec<f64>,
    antenna: Option<AntennaRoute>,
}

/// Coefficients at one omega: apply = ce (ch x) + local x + port_factor G R^-1 G^T x.
#[derive(Clone, Debug)]
pub struct HarmonicPencil {
    pub omega: f64,
    pub ch: Csr<C64>,
    pub ce: Csr<C64>,
    pub local: Vec<C64>,
    pub port_factor: C64,
    g: Vec<f64>,
    ports: usize,
    resistances: Vec<f64>,
}

impl HarmonicPencil {
    pub fn dimension(&self) -> usize {
        self.local.len()
    }

    pub fn apply(&self, x: &[C64]) -> Vec<C64> {
        let t = self.ch.matvec_c(x);
        let mut y = self.ce.matvec_c(&t);
        let n = self.dimension();
        let mut projected = vec![C64::new(0., 0.); self.ports];
        for i in 0..n {
            for (p, v) in projected.iter_mut().enumerate() {
                *v += rc(self.g[i * self.ports + p], x[i]);
            }
        }
        for (p, v) in projected.iter_mut().enumerate() {
            *v = C64::new(v.re / self.resistances[p], v.im / self.resistances[p]);
        }
        for i in 0..n {
            let mut port = C64::new(0., 0.);
            for (p, v) in projected.iter().enumerate() {
                port += rc(self.g[i * self.ports + p], *v);
            }
            y[i] += self.local[i] * x[i] + self.port_factor * port;
        }
        y
    }

    /// diag(Ce Ch) + local + port_factor sum_p g^2 / R.
    pub fn diagonal(&self) -> Vec<C64> {
        let n = self.dimension();
        let cht = self.ch.transpose();
        (0..n)
            .map(|i| {
                let (ec, ev) = self.ce.row(i);
                let (hc, hv) = cht.row(i);
                let mut s = C64::new(0., 0.);
                let (mut p, mut q) = (0, 0);
                while p < ec.len() && q < hc.len() {
                    if ec[p] == hc[q] {
                        s += ev[p] * hv[q];
                        p += 1;
                        q += 1;
                    } else if ec[p] < hc[q] {
                        p += 1;
                    } else {
                        q += 1;
                    }
                }
                let mut ports = 0.;
                for k in 0..self.ports {
                    let g = self.g[i * self.ports + k];
                    ports += g * g / self.resistances[k];
                }
                s + self.local[i] + self.port_factor * ports
            })
            .collect()
    }
}

/// GMRES outcome with acceptance from a freshly recomputed b - Ax.
#[derive(Clone, Debug)]
pub struct SolveOutcome {
    pub status: String,
    pub solution: Option<Vec<C64>>,
    pub true_absolute_residual: Option<f64>,
    pub true_relative_residual: Option<f64>,
    pub preconditioned_absolute_residual: Option<f64>,
    pub preconditioned_relative_residual: Option<f64>,
    pub iterations: usize,
    pub info: Option<usize>,
    pub message: String,
    pub preconditioned_residual_history: Vec<f64>,
    pub candidate: Option<Vec<C64>>,
}

impl SolveOutcome {
    pub fn converged(&self) -> bool {
        self.status == "converged"
    }
    fn failed(status: &str, message: String, history: Vec<f64>) -> Self {
        Self {
            status: status.into(),
            solution: None,
            true_absolute_residual: None,
            true_relative_residual: None,
            preconditioned_absolute_residual: None,
            preconditioned_relative_residual: None,
            iterations: history.len(),
            info: None,
            message,
            preconditioned_residual_history: history,
            candidate: None,
        }
    }
}

/// Preconditioner selection of `HarmonicExecutor.solve`.
pub enum Preconditioner<'a> {
    None,
    Jacobi,
    Ideal,
    Custom(&'a dyn Fn(&[C64]) -> Vec<C64>),
}

/// Solve controls (defaults equal the Python defaults).
#[derive(Clone, Debug)]
pub struct SolveOptions {
    pub rtol: f64,
    pub atol: f64,
    pub restart: usize,
    pub max_cycles: usize,
    pub max_dimension: usize,
}

impl Default for SolveOptions {
    fn default() -> Self {
        Self {
            rtol: 1e-10,
            atol: 0.,
            restart: 40,
            max_cycles: 30,
            max_dimension: 5000,
        }
    }
}

impl HarmonicExecutor {
    /// Generic Yee route from the normalized curl (nh x ne), loss rate and real port vectors.
    pub fn new(
        curl: &Csr<f64>,
        loss_rate: &[f64],
        dt_s: Option<f64>,
        mode: HarmonicMode,
        port_vectors: Option<(&[f64], usize)>,
        port_resistances: &[f64],
    ) -> Result<Self, EditError> {
        if let Some(dt) = dt_s
            && (!dt.is_finite() || dt <= 0.)
        {
            return Err(EditError::value("dt_s must be finite and positive"));
        }
        if mode == HarmonicMode::Discrete && dt_s.is_none() {
            return Err(EditError::value("discrete mode requires dt_s"));
        }
        let dimension = curl.ncols;
        if loss_rate.len() != dimension {
            return Err(EditError::value("loss rate length must equal ne"));
        }
        let (g, ports) = match port_vectors {
            None => (Vec::new(), 0),
            Some((values, ports)) => {
                if values.len() != dimension * ports || !values.iter().all(|v| v.is_finite()) {
                    return Err(EditError::value(
                        "finite port_vectors with shape (ne, ports) required",
                    ));
                }
                (values.to_vec(), ports)
            }
        };
        let resistances = broadcast_resistances(port_resistances, ports)?;
        let ch = curl.to_complex();
        let ce = curl.transpose().to_complex();
        Ok(Self {
            mode,
            dt_s,
            dimension,
            g,
            ports,
            resistances,
            ch,
            ce,
            loss: loss_rate.to_vec(),
            antenna: None,
        })
    }

    /// Prepared CPU FP64 Direct antenna coefficients (modal/legacy port only), discrete mode.
    pub fn from_context(context: &OperatorContext) -> Result<Self, EditError> {
        Self::from_context_bounded(context, 10000)
    }

    /// Opt-in allocation admission for composed-curl GPU point solves. The
    /// original adapter retains its 10000-state ceiling and identical algebra.
    /// This bound counts native E plus H states, before constrained lifting.
    pub fn from_context_bounded(
        context: &OperatorContext,
        max_total_states: usize,
    ) -> Result<Self, EditError> {
        if context.distributed_port.is_some() {
            return Err(EditError::value(
                "antenna adapter models the legacy/modal port only; use copper_edit_operator for distributed_edges",
            ));
        }
        let mesh = &context.mesh;
        mesh.validate()?;
        let ne = mesh.ne();
        if ne.checked_add(mesh.nh()).is_none_or(|n| n > max_total_states) {
            return Err(EditError::value(if max_total_states == 10000 {
                "antenna adapter is limited to 10000 E/H states".to_owned()
            } else {
                format!("antenna adapter exceeds the admitted {max_total_states} E/H states")
            }));
        }
        if !context.dt.is_finite() || context.dt <= 0. {
            return Err(EditError::value("finite positive antenna dt required"));
        }
        let (lift, _, _, _) = super::operator::constrained_lift(context)?;
        let mut native_g = vec![0.; ne];
        for (k, &i) in mesh.port_indices.iter().enumerate() {
            native_g[i] = context.g[k];
        }
        let lift_t = lift.transpose();
        let projected = lift_t.matvec_c(
            &native_g
                .iter()
                .map(|&v| C64::new(v, 0.))
                .collect::<Vec<_>>(),
        );
        let curl = native_curl(&mesh.layout, &mesh.ie, &mesh.sh, &mesh.widths)?;
        let surface = context.copper_surface.as_ref().map(|s| {
            (
                s.indices.clone(),
                s.poles_per_s.clone(),
                s.skin_coupling.clone(),
            )
        });
        Ok(Self {
            mode: HarmonicMode::Discrete,
            dt_s: Some(context.dt),
            dimension: lift.ncols,
            g: projected.iter().map(|v| v.re).collect(),
            ports: 1,
            resistances: vec![50.],
            ch: Csr::zeros(0, 0),
            ce: Csr::zeros(0, 0),
            loss: Vec::new(),
            antenna: Some(AntennaRoute {
                layout: mesh.layout,
                curl,
                profiles: context.profiles.clone(),
                lift,
                lift_t,
                native_loss: mesh.loss.clone(),
                dispersive: mesh.dispersive.clone(),
                surface,
            }),
        })
    }

    pub fn is_antenna(&self) -> bool {
        self.antenna.is_some()
    }

    /// (wd, cosine): the semidiscrete or exact discrete symbol of omega.
    pub fn symbols(&self, omega: f64) -> Result<(f64, f64), EditError> {
        if !omega.is_finite() || omega <= 0. {
            return Err(EditError::value(
                "finite positive omega required; zero-frequency gauge unsupported",
            ));
        }
        match self.mode {
            HarmonicMode::Continuous => Ok((omega, 1.)),
            HarmonicMode::Discrete => {
                let dt = self.dt_s.unwrap_or(f64::NAN);
                let theta = omega * dt;
                if !(0. < theta && theta < core::f64::consts::PI) {
                    return Err(EditError::value("discrete omega must be below Nyquist"));
                }
                Ok((2. * (theta / 2.).sin() / dt, (theta / 2.).cos()))
            }
        }
    }

    /// Coefficients at omega (Python `_coefficients`).
    pub fn pencil(&self, omega: f64) -> Result<HarmonicPencil, EditError> {
        let (wd, cosine) = self.symbols(omega)?;
        let (ch, ce, local, port_factor) = match &self.antenna {
            None => {
                let local = self
                    .loss
                    .iter()
                    .map(|&l| C64::new(-wd * wd, 0.) + C64::new(0., wd * cosine) * l)
                    .collect();
                (
                    self.ch.clone(),
                    self.ce.clone(),
                    local,
                    C64::new(0., wd * cosine),
                )
            }
            Some(route) => {
                let frequency = omega / (2. * core::f64::consts::PI);
                let dt = self.dt_s.unwrap_or(f64::NAN);
                let curls = stretched_curls(
                    &route.layout,
                    &route.curl,
                    &route.profiles,
                    dt,
                    frequency,
                )?;
                let lift_c = route.lift.to_complex();
                let ch = curls.ch.matmul(&lift_c);
                let ce = route.lift_t.to_complex().matmul(&curls.ce);
                let mut loss: Vec<C64> =
                    route.native_loss.iter().map(|&v| C64::new(v, 0.)).collect();
                if let Some(poles) = &route.dispersive {
                    super::operator::add_polarization_current(
                        &mut loss,
                        poles,
                        wd / cosine,
                        dt,
                    );
                }
                if let Some((indices, poles, coupling)) = &route.surface {
                    let q = poles.len();
                    let effective = C64::new(0., wd / cosine);
                    for (r, &i) in indices.iter().enumerate() {
                        let mut sum = C64::new(0., 0.);
                        for k in 0..q {
                            let s = coupling[r * q + k];
                            sum += cdiv(C64::new(s * s, 0.), C64::new(poles[k], 0.) + effective);
                        }
                        loss[i] += sum;
                    }
                }
                let squared = route.lift_t.squared();
                let lifted = squared.to_complex().matvec_c(&loss);
                let factor = cdiv(C64::new(0., cosine), C64::new(wd, 0.));
                let local = lifted
                    .iter()
                    .map(|v| C64::new(-1., 0.) + factor * v)
                    .collect();
                let inv = 1. / wd;
                (
                    ch.scale(C64::new(inv, 0.)),
                    ce.scale(C64::new(inv, 0.)),
                    local,
                    factor,
                )
            }
        };
        Ok(HarmonicPencil {
            omega,
            ch,
            ce,
            local,
            port_factor,
            g: self.g.clone(),
            ports: self.ports,
            resistances: self.resistances.clone(),
        })
    }

    pub fn apply(&self, omega: f64, x: &[C64]) -> Result<Vec<C64>, EditError> {
        self.check_vector(x)?;
        Ok(self.pencil(omega)?.apply(x))
    }

    pub fn diagonal(&self, omega: f64) -> Result<Vec<C64>, EditError> {
        Ok(self.pencil(omega)?.diagonal())
    }

    fn check_vector(&self, x: &[C64]) -> Result<(), EditError> {
        if x.len() != self.dimension || !x.iter().all(|v| v.re.is_finite() && v.im.is_finite()) {
            return Err(EditError::value(format!(
                "finite vector or columns with leading dimension {} required",
                self.dimension
            )));
        }
        Ok(())
    }

    /// Thevenin source: factor * G (V / R); factor = i wd (generic) or i / wd (antenna).
    pub fn source(&self, omega: f64, voltages: Option<&[C64]>) -> Result<Vec<C64>, EditError> {
        let (wd, _) = self.symbols(omega)?;
        let ports = self.ports;
        let identity: Vec<C64>;
        let v = match voltages {
            Some(v) => v,
            None if ports == 1 => {
                identity = vec![C64::new(1., 0.)];
                &identity
            }
            None => {
                return Err(EditError::value(
                    "source without voltages is the identity block; pass one voltage column per port",
                ));
            }
        };
        if v.len() != ports || !v.iter().all(|z| z.re.is_finite() && z.im.is_finite()) {
            return Err(EditError::value(
                "finite source voltages with leading port dimension required",
            ));
        }
        let factor = if self.antenna.is_none() {
            C64::new(0., wd)
        } else {
            cdiv(C64::new(0., 1.), C64::new(wd, 0.))
        };
        let scaled: Vec<C64> = v
            .iter()
            .zip(&self.resistances)
            .map(|(z, r)| cdiv(*z, C64::new(*r, 0.)))
            .collect();
        Ok((0..self.dimension)
            .map(|i| {
                let mut s = C64::new(0., 0.);
                for p in 0..ports {
                    s += rc(self.g[i * ports + p], scaled[p]);
                }
                factor * s
            })
            .collect())
    }

    /// cos(theta/2) G^T x.
    pub fn port_voltage(&self, omega: f64, x: &[C64]) -> Result<Vec<C64>, EditError> {
        let (_, cosine) = self.symbols(omega)?;
        self.check_vector(x)?;
        Ok((0..self.ports)
            .map(|p| {
                let mut s = C64::new(0., 0.);
                for i in 0..self.dimension {
                    s += rc(self.g[i * self.ports + p], x[i]);
                }
                rc(cosine, s)
            })
            .collect())
    }

    /// Explicit tiny-grid sparse oracle; never used by apply or Jacobi.
    pub fn assemble(&self, omega: f64, max_dimension: usize) -> Result<Csr<C64>, EditError> {
        if self.dimension == 0 || self.dimension > max_dimension {
            return Err(EditError::value(
                "explicit assembly dimension exceeds the declared tiny-grid limit",
            ));
        }
        let (wd, cosine) = self.symbols(omega)?;
        if self.antenna.is_some() {
            return Err(EditError::value(
                "antenna assembly is copper_edit_operator::assemble_operator on the same OperatorContext",
            ));
        }
        let curlcurl = self.ce.matmul(&self.ch);
        let local: Vec<C64> = self
            .loss
            .iter()
            .map(|&l| C64::new(-wd * wd, 0.) + C64::new(0., wd * cosine) * l)
            .collect();
        let mut matrix = curlcurl.add(&Csr::diag(&local));
        if self.ports > 0 {
            let n = self.dimension;
            let mut rows = Vec::new();
            let mut cols = Vec::new();
            let mut vals = Vec::new();
            let factor = C64::new(0., wd * cosine);
            for i in 0..n {
                for j in 0..n {
                    let mut s = 0.;
                    let mut any = false;
                    for p in 0..self.ports {
                        let (a, b) = (self.g[i * self.ports + p], self.g[j * self.ports + p]);
                        if a != 0. && b != 0. {
                            s += a * (1. / self.resistances[p]) * b;
                            any = true;
                        }
                    }
                    if any {
                        rows.push(i);
                        cols.push(j);
                        vals.push(factor * s);
                    }
                }
            }
            matrix = matrix.add(&Csr::from_triplets(n, n, &rows, &cols, &vals));
        }
        Ok(matrix)
    }

    /// GMRES (SciPy's restarted, left-preconditioned algorithm) with true-residual acceptance.
    pub fn solve(
        &self,
        omega: f64,
        b: &[C64],
        preconditioner: Preconditioner<'_>,
        options: &SolveOptions,
        x0: Option<&[C64]>,
    ) -> Result<SolveOutcome, EditError> {
        self.symbols(omega)?;
        self.check_vector(b)?;
        let SolveOptions {
            rtol,
            atol,
            restart,
            max_cycles,
            max_dimension,
        } = *options;
        if !rtol.is_finite()
            || !atol.is_finite()
            || !(0. < rtol && rtol < 1.)
            || atol < 0.
            || restart < 1
            || max_cycles < 1
        {
            return Err(EditError::value(
                "finite positive rtol, nonnegative atol and positive iteration controls required",
            ));
        }
        if let Some(x) = x0 {
            self.check_vector(x)?;
        }
        let pencil = self.pencil(omega)?;
        let apply_m: Option<Box<dyn Fn(&[C64]) -> Vec<C64> + '_>> = match preconditioner {
            Preconditioner::None => None,
            Preconditioner::Custom(f) => Some(Box::new(f)),
            Preconditioner::Jacobi => {
                let d = pencil.diagonal();
                if !d
                    .iter()
                    .all(|v| v.re.is_finite() && v.im.is_finite() && v.norm() > f64::MIN_POSITIVE)
                {
                    return Ok(SolveOutcome::failed(
                        "preconditioner_failed",
                        "Jacobi diagonal is singular or nonfinite".into(),
                        Vec::new(),
                    ));
                }
                Some(Box::new(move |x: &[C64]| {
                    x.iter().zip(&d).map(|(a, b)| cdiv(*a, *b)).collect()
                }))
            }
            Preconditioner::Ideal => {
                let factor = match self.assemble(omega, max_dimension).and_then(|assembled| {
                    SparseLu::factorize(&assembled, super::factor::DEFAULT_ORDERING)
                }) {
                    Ok(f) => f,
                    Err(error) => {
                        return Ok(SolveOutcome::failed(
                            "preconditioner_failed",
                            error.message,
                            Vec::new(),
                        ));
                    }
                };
                Some(Box::new(move |x: &[C64]| {
                    factor
                        .solve(x, Trans::N)
                        .unwrap_or_else(|_| vec![C64::new(f64::NAN, f64::NAN); x.len()])
                }))
            }
        };
        let apply = |x: &[C64]| pencil.apply(x);
        let psolve = |x: &[C64]| match &apply_m {
            Some(m) => m(x),
            None => x.to_vec(),
        };
        let mut history = Vec::new();
        let (candidate, info) = gmres(
            &apply,
            b,
            x0,
            rtol,
            atol,
            restart.min(self.dimension),
            max_cycles,
            &psolve,
            &mut |value| history.push(value),
        );
        let ax = pencil.apply(&candidate);
        let residual: Vec<C64> = b.iter().zip(&ax).map(|(a, c)| a - c).collect();
        let absolute = norm2(&residual);
        let bnorm = norm2(b);
        let relative = if bnorm != 0. {
            absolute / bnorm
        } else {
            absolute
        };
        let pre_abs = norm2(&psolve(&residual));
        let pre_b = norm2(&psolve(b));
        let pre_rel = if pre_b != 0. {
            pre_abs / pre_b
        } else {
            pre_abs
        };
        let finite = [absolute, relative, pre_abs, pre_rel]
            .iter()
            .all(|v| v.is_finite())
            && candidate
                .iter()
                .all(|v| v.re.is_finite() && v.im.is_finite());
        let accepted = finite && info == 0 && absolute <= atol.max(rtol * bnorm);
        let mut status = if accepted {
            "converged"
        } else if info > 0 {
            "iteration_limit"
        } else {
            "residual_failed"
        };
        if !accepted && history.len() >= 5 {
            let tail = &history[history.len() - 5..];
            if tail.iter().cloned().fold(f64::INFINITY, f64::min) >= 0.99 * tail[0] {
                status = "stagnated";
            }
        }
        let message = if accepted {
            "true residual accepted".to_string()
        } else {
            format!("GMRES info={info}; true residual did not meet acceptance")
        };
        Ok(SolveOutcome {
            status: status.into(),
            solution: if accepted {
                Some(candidate.clone())
            } else {
                None
            },
            true_absolute_residual: Some(absolute),
            true_relative_residual: Some(relative),
            preconditioned_absolute_residual: Some(pre_abs),
            preconditioned_relative_residual: Some(pre_rel),
            iterations: history.len(),
            info: Some(info),
            message,
            preconditioned_residual_history: history,
            candidate: if accepted { None } else { Some(candidate) },
        })
    }
}

fn broadcast_resistances(values: &[f64], ports: usize) -> Result<Vec<f64>, EditError> {
    let out = if values.len() == ports {
        values.to_vec()
    } else if values.len() == 1 {
        vec![values[0]; ports]
    } else {
        return Err(EditError::value(
            "finite positive port resistances required",
        ));
    };
    if !out.iter().all(|r| r.is_finite() && *r > 0.) {
        return Err(EditError::value(
            "finite positive port resistances required",
        ));
    }
    Ok(out)
}

/// LAPACK 3.10 zlartg: (c, s, r) with c real.
pub fn zlartg(f: C64, g: C64) -> (f64, C64, C64) {
    let safmin = f64::MIN_POSITIVE;
    let safmax = 1. / safmin;
    let rtmin = safmin.sqrt();
    let abssq = |z: C64| z.re * z.re + z.im * z.im;
    let div = |z: C64, d: f64| C64::new(z.re / d, z.im / d);
    let zero = C64::new(0., 0.);
    if g == zero {
        return (1., zero, f);
    }
    if f == zero {
        if g.re == 0. {
            let r = g.im.abs();
            return (0., div(g.conj(), r), C64::new(r, 0.));
        }
        if g.im == 0. {
            let r = g.re.abs();
            return (0., div(g.conj(), r), C64::new(r, 0.));
        }
        let g1 = g.re.abs().max(g.im.abs());
        let rtmax = (safmax / 2.).sqrt();
        if g1 > rtmin && g1 < rtmax {
            let d = abssq(g).sqrt();
            return (0., div(g.conj(), d), C64::new(d, 0.));
        }
        let u = safmax.min(safmin.max(g1));
        let gs = div(g, u);
        let d = abssq(gs).sqrt();
        return (0., div(gs.conj(), d), C64::new(d * u, 0.));
    }
    let f1 = f.re.abs().max(f.im.abs());
    let g1 = g.re.abs().max(g.im.abs());
    let mut rtmax = (safmax / 4.).sqrt();
    let core = |fs: C64, gs: C64, f2: f64, h2: f64, rtmax: f64| -> (f64, C64, C64) {
        if f2 >= h2 * safmin {
            let c = (f2 / h2).sqrt();
            let r = div(fs, c);
            let rtmax2 = rtmax * 2.;
            let s = if f2 > rtmin && h2 < rtmax2 {
                gs.conj() * div(fs, (f2 * h2).sqrt())
            } else {
                gs.conj() * div(r, h2)
            };
            (c, s, r)
        } else {
            let d = (f2 * h2).sqrt();
            let c = f2 / d;
            let r = if c >= safmin {
                div(fs, c)
            } else {
                fs * (h2 / d)
            };
            (c, gs.conj() * div(fs, d), r)
        }
    };
    if f1 > rtmin && f1 < rtmax && g1 > rtmin && g1 < rtmax {
        let f2 = abssq(f);
        let g2 = abssq(g);
        return core(f, g, f2, f2 + g2, rtmax);
    }
    let u = safmax.min(safmin.max(f1).max(g1));
    let gs = div(g, u);
    let g2 = abssq(gs);
    let (fs, f2, h2, w) = if f1 / u < rtmin {
        let v = safmax.min(safmin.max(f1));
        let w = v / u;
        let fs = div(f, v);
        let f2 = abssq(fs);
        (fs, f2, f2 * w * w + g2, w)
    } else {
        let fs = div(f, u);
        let f2 = abssq(fs);
        (fs, f2, f2 + g2, 1.)
    };
    rtmax = rtmax.max(0.);
    let (c, s, r) = core(fs, gs, f2, h2, rtmax);
    (c * w, s, r * u)
}

/// SciPy 1.17 `gmres` (left preconditioning, MGS, Givens), callback_type='pr_norm'. Returns (x, info).
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors the SciPy signature one to one"
)]
pub fn gmres(
    apply: &dyn Fn(&[C64]) -> Vec<C64>,
    b: &[C64],
    x0: Option<&[C64]>,
    rtol: f64,
    atol: f64,
    restart: usize,
    maxiter: usize,
    psolve: &dyn Fn(&[C64]) -> Vec<C64>,
    callback: &mut dyn FnMut(f64),
) -> (Vec<C64>, usize) {
    let n = b.len();
    let zero = C64::new(0., 0.);
    let mut x = x0.map(|v| v.to_vec()).unwrap_or_else(|| vec![zero; n]);
    let bnrm2 = norm2(b);
    let atol = atol.max(rtol * bnrm2);
    if bnrm2 == 0. {
        return (b.to_vec(), 0);
    }
    let eps = f64::EPSILON;
    let restart = restart.min(n).max(1);
    let mb_nrm2 = norm2(&psolve(b));
    let mut ptol_max_factor: f64 = 1.;
    let mut ptol = mb_nrm2 * ptol_max_factor.min(atol / bnrm2);
    let mut presid = 0.;
    let mut v = vec![vec![zero; n]; restart + 1];
    let mut h = vec![vec![zero; restart + 1]; restart];
    let mut givens = vec![(0f64, zero); restart];
    let mut r: Vec<C64> = Vec::new();
    let mut rnorm = f64::INFINITY;
    for iteration in 0..maxiter {
        if iteration == 0 {
            r = if x.iter().any(|z| *z != zero) {
                let ax = apply(&x);
                b.iter().zip(&ax).map(|(a, c)| a - c).collect()
            } else {
                b.to_vec()
            };
            if norm2(&r) < atol {
                return (x, 0);
            }
        }
        v[0] = psolve(&r);
        let tmp = norm2(&v[0]);
        let inv = 1. / tmp;
        for z in v[0].iter_mut() {
            *z = rc(inv, *z);
        }
        let mut s = vec![zero; restart + 1];
        s[0] = C64::new(tmp, 0.);
        let mut breakdown = false;
        let mut col = 0;
        for c in 0..restart {
            col = c;
            let av = apply(&v[c]);
            let mut w = psolve(&av);
            let h0 = norm2(&w);
            for k in 0..=c {
                let t = vdot(&v[k], &w);
                h[c][k] = t;
                for (wi, vi) in w.iter_mut().zip(&v[k]) {
                    *wi -= t * vi;
                }
            }
            let h1 = norm2(&w);
            h[c][c + 1] = C64::new(h1, 0.);
            v[c + 1] = w;
            if h1 <= eps * h0 {
                h[c][c + 1] = zero;
                breakdown = true;
            } else {
                let inv = 1. / h1;
                for z in v[c + 1].iter_mut() {
                    *z = rc(inv, *z);
                }
            }
            for k in 0..c {
                let (gc, gs) = givens[k];
                let (n0, n1) = (h[c][k], h[c][k + 1]);
                h[c][k] = rc(gc, n0) + gs * n1;
                h[c][k + 1] = -gs.conj() * n0 + rc(gc, n1);
            }
            let (gc, gs, mag) = zlartg(h[c][c], h[c][c + 1]);
            givens[c] = (gc, gs);
            h[c][c] = mag;
            h[c][c + 1] = zero;
            let t = -gs.conj() * s[c];
            s[c] = rc(gc, s[c]);
            s[c + 1] = t;
            presid = t.norm();
            callback(presid / bnrm2);
            if presid <= ptol || breakdown {
                break;
            }
        }
        if h[col][col] == zero {
            s[col] = zero;
        }
        let mut y: Vec<C64> = s[..=col].to_vec();
        for k in (1..=col).rev() {
            if y[k] != zero {
                y[k] = cdiv(y[k], h[k][k]);
                let t = y[k];
                for i in 0..k {
                    y[i] -= t * h[k][i];
                }
            }
        }
        if y[0] != zero {
            y[0] = cdiv(y[0], h[0][0]);
        }
        for (k, yk) in y.iter().enumerate() {
            for (xi, vi) in x.iter_mut().zip(&v[k]) {
                *xi += yk * vi;
            }
        }
        let ax = apply(&x);
        r = b.iter().zip(&ax).map(|(a, c)| a - c).collect();
        rnorm = norm2(&r);
        if rnorm <= atol || breakdown {
            break;
        } else if presid <= ptol {
            ptol_max_factor = eps.max(0.25 * ptol_max_factor);
        } else {
            ptol_max_factor = (1.5 * ptol_max_factor).min(1.);
        }
        ptol = presid * ptol_max_factor.min(atol / rnorm);
    }
    let info = if rnorm <= atol { 0 } else { maxiter };
    (x, info)
}
