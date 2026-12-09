//! Hydra-6 matrix-driven seed: `hydra_pcb.matrix_seed_rows` -> `circuit_targets` ->
//! `parallel_paths.synthesize_three_path` -> `branched.synthesize_topology`.
//!
//! The coupling matrix is fitted on the drawable three-path graph by the source's multi-start
//! least squares (`method='lm'`, analytic Jacobian, 241-point fit grid, dense 1001-point exactness
//! check < 1e-6), seeded with the retained exact matrix on the recorded graph or the folded
//! projection otherwise, then converted to physical dimensions through the engine's own relations.
//! The seed is a start point only; responses still come from the drawn-dimension network.
use super::lsq::least_squares_lm;
use super::rng::Generator;
use crate::filter::complex::{solve, C64, ONE, ZERO};
use crate::filter::context::{guided_wavelength_mm, tap_limit, Ctx, CLEARANCE_MM, SECTION_LENGTH_SCALE, TAP_SEGMENT_MAX_MM, TAP_SEGMENT_MIN_MM};
use crate::filter::hydra::omega_to_hz;
use crate::filter::network::{microstrip_static, microstrip_width_for_impedance};
use crate::filter::seed::sections_from_inverters;
use crate::filter::spec::{R, WIDTH_MAX_MM, WIDTH_MIN_MM};
use crate::filter::synthesis::{generalized_chebyshev, polyval, transversal_matrix, Synthesis};
use serde_json::{json, Value};
use std::f64::consts::PI;

pub(crate) const EXACT_TOL: f64 = 1e-6;
const SEED_BANDWIDTH_SCALES: [f64; 3] = [1.0, 1.15, 1.3];
const SEED_CROSS_WIDTH_MM: f64 = 0.3;
const NODE_LABELS: [&str; 8] = ["S", "Ax", "Ay", "Bx", "By", "Cx", "Cy", "L"];

/// `hydra_pcb._RETAINED_MATRIX`: circuit-exact N+2 matrix of the recorded response on the drawable
/// graph {Ay-By, Bx-Cy}, used by the source as start 0 of the fit on that graph.
const RETAINED_MATRIX: [[f64; 8]; 8] = [
    [0.0, 0.7257821198163183, 0.0, -0.5852344024663135, 0.0, -0.3458103487716704, 0.0, 0.0],
    [0.7257821198163183, 0.4833978477468734, 0.4090342443223931, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.4090342443223931, 0.1655132802632482, 0.0, -0.6102961790449968, 0.0, 0.0, -0.18357175906601986],
    [-0.5852344024663135, 0.0, 0.0, -0.814228125327847, 0.4384510169709189, 0.0, -0.03131959775477901, 0.0],
    [0.0, 0.0, -0.6102961790449968, 0.4384510169709189, 0.2934724120273634, 0.0, 0.0, -0.8695338680873648],
    [-0.3458103487716704, 0.0, 0.0, 0.0, 0.0, 0.16774081370223107, -1.1452176221196313, 0.0],
    [0.0, 0.0, 0.0, -0.03131959775477901, 0.0, -1.1452176221196313, -0.18494521434276168, -0.44615697922950665],
    [0.0, 0.0, -0.18357175906601986, 0.0, -0.8695338680873648, 0.0, -0.44615697922950665, 0.0],
];
/// `hydra_pcb.PHYSICAL_CROSS_COUPLINGS` as circuit edges (Ay-By, Bx-Cy).
const PHYSICAL_EDGES: [(usize, usize); 2] = [(2, 4), (3, 6)];

pub(crate) fn linspace(start: f64, stop: f64, n: usize) -> Vec<f64> {
    let step = (stop - start) / (n - 1) as f64;
    let mut out: Vec<f64> = (0..n).map(|i| i as f64 * step + start).collect();
    out[n - 1] = stop;
    out
}

/// `response.polys_sparams`: S11 = F/(eps_r E), S21 = P/(eps E) at s = j omega.
pub(crate) fn polys_sparams(s: &Synthesis, omega: &[f64]) -> (Vec<C64>, Vec<C64>) {
    let mut s11 = Vec::with_capacity(omega.len());
    let mut s21 = Vec::with_capacity(omega.len());
    for &w in omega {
        let sj = C64::new(0.0, 1.0) * w;
        let e = polyval(&s.e, sj);
        s11.push(polyval(&s.f, sj) / (e * s.eps_r));
        s21.push(polyval(&s.p, sj) / (e * s.eps));
    }
    (s11, s21)
}

/// `branched._solve_source_load_columns` for one frequency: columns 0 and n-1 of A^-1, pivoting on
/// the complex modulus and eliminating whole rows, as the source's batched routine.
fn solve_source_load_columns(mut u: Vec<Vec<C64>>) -> (Vec<C64>, Vec<C64>) {
    let n = u.len();
    let mut b = vec![[ZERO, ZERO]; n];
    b[0][0] = ONE;
    b[n - 1][1] = ONE;
    for c in 0..n - 1 {
        let mut piv = c;
        let mut best = u[c][c].abs();
        for (i, row) in u.iter().enumerate().skip(c + 1) {
            let v = row[c].abs();
            if best.is_nan() {
                break;
            }
            if v.is_nan() || v > best {
                best = v;
                piv = i;
            }
        }
        if piv != c {
            u.swap(c, piv);
            b.swap(c, piv);
        }
        let pivot = u[c][c];
        let (u_done, u_rest) = u.split_at_mut(c + 1);
        let (b_done, b_rest) = b.split_at_mut(c + 1);
        let (uc, bc) = (&u_done[c], &b_done[c]);
        for (ui, bi) in u_rest.iter_mut().zip(b_rest) {
            let fac = ui[c] / pivot;
            for (x, &p) in ui[c..n].iter_mut().zip(&uc[c..n]) {
                let t = fac * p;
                *x = *x - t;
            }
            for (x, &p) in bi.iter_mut().zip(bc) {
                let t = fac * p;
                *x = *x - t;
            }
        }
    }
    let mut x = vec![[ZERO, ZERO]; n];
    for c in (0..n).rev() {
        for k in 0..2 {
            let mut acc = b[c][k];
            if c < n - 1 {
                let mut sum = ZERO;
                for m in c + 1..n {
                    sum = sum + u[c][m] * x[m][k];
                }
                acc = acc - sum;
            }
            x[c][k] = acc / u[c][c];
        }
    }
    (x.iter().map(|r| r[0]).collect(), x.iter().map(|r| r[1]).collect())
}

/// `branched._make_problem` without fixed couplings: x = [free edge couplings..., M_11..M_NN].
struct Problem {
    n: usize,
    edges: Vec<(usize, usize)>,
    omega: Vec<f64>,
    t11: Vec<C64>,
    t21: Vec<C64>,
}

struct Solved {
    s11: Vec<C64>,
    s21: Vec<C64>,
    col0: Vec<Vec<C64>>,
    coll: Vec<Vec<C64>>,
}

impl Problem {
    fn order(&self) -> usize {
        self.n - 2
    }
    fn build_matrix(&self, x: &[f64]) -> Vec<Vec<f64>> {
        let mut m = vec![vec![0.0; self.n]; self.n];
        let ne = self.edges.len();
        for (k, &(i, j)) in self.edges.iter().enumerate() {
            m[i][j] = x[k];
            m[j][i] = x[k];
        }
        for d in 1..=self.order() {
            m[d][d] = x[ne + d - 1];
        }
        m
    }
    fn compute(&self, x: &[f64]) -> Solved {
        let m = self.build_matrix(x);
        let n = self.n;
        let mut out = Solved { s11: vec![], s21: vec![], col0: vec![], coll: vec![] };
        for &w in &self.omega {
            let mut a: Vec<Vec<C64>> = m.iter().map(|row| row.iter().map(|&v| C64::real(v)).collect()).collect();
            for (i, row) in a.iter_mut().enumerate().take(n - 1).skip(1) {
                row[i] = row[i] + w;
            }
            a[0][0] = a[0][0] - C64::new(0.0, 1.0);
            a[n - 1][n - 1] = a[n - 1][n - 1] - C64::new(0.0, 1.0);
            let (c0, cl) = solve_source_load_columns(a);
            out.s11.push(ONE + C64::new(0.0, 2.0) * c0[0]);
            out.s21.push(C64::new(-0.0, -2.0) * c0[n - 1]);
            out.col0.push(c0);
            out.coll.push(cl);
        }
        out
    }
    fn residual(&self, solved: &Solved) -> Vec<f64> {
        let r11: Vec<C64> = solved.s11.iter().zip(&self.t11).map(|(a, b)| *a - *b).collect();
        let r21: Vec<C64> = solved.s21.iter().zip(&self.t21).map(|(a, b)| *a - *b).collect();
        let mut out = Vec::with_capacity(4 * r11.len());
        out.extend(r11.iter().map(|v| 1.0 * v.re));
        out.extend(r11.iter().map(|v| 1.0 * v.im));
        out.extend(r21.iter().map(|v| 1.0 * v.re));
        out.extend(r21.iter().map(|v| 1.0 * v.im));
        out
    }
    fn jacobian(&self, solved: &Solved) -> Vec<Vec<f64>> {
        let order = self.order();
        let nw = self.omega.len();
        let mut d11: Vec<Vec<C64>> = Vec::with_capacity(nw);
        let mut d21: Vec<Vec<C64>> = Vec::with_capacity(nw);
        for k in 0..nw {
            let (x0, xl) = (&solved.col0[k], &solved.coll[k]);
            let mut row11 = Vec::new();
            let mut row21 = Vec::new();
            for &(i, j) in &self.edges {
                row11.push(C64::new(0.0, 2.0) * (x0[i].scale(-2.0) * x0[j]));
                row21.push(C64::new(-0.0, -2.0) * -(xl[i] * x0[j] + xl[j] * x0[i]));
            }
            for d in 1..=order {
                row11.push(C64::new(0.0, 2.0) * -(x0[d].square()));
                row21.push(C64::new(-0.0, -2.0) * -(xl[d] * x0[d]));
            }
            d11.push(row11);
            d21.push(row21);
        }
        let mut jac = Vec::with_capacity(4 * nw);
        jac.extend(d11.iter().map(|r| r.iter().map(|v| 1.0 * v.re).collect::<Vec<f64>>()));
        jac.extend(d11.iter().map(|r| r.iter().map(|v| 1.0 * v.im).collect::<Vec<f64>>()));
        jac.extend(d21.iter().map(|r| r.iter().map(|v| 1.0 * v.re).collect::<Vec<f64>>()));
        jac.extend(d21.iter().map(|r| r.iter().map(|v| 1.0 * v.im).collect::<Vec<f64>>()));
        jac
    }
}

/// `response.cm_sparams` S11 and S21 (no unloaded Q).
fn cm_sparams(m: &[Vec<f64>], omega: &[f64]) -> (Vec<C64>, Vec<C64>) {
    let n = m.len();
    let mut s11 = Vec::new();
    let mut s21 = Vec::new();
    for &w in omega {
        let a: Vec<Vec<C64>> = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| {
                        let resonator = i == j && i > 0 && i < n - 1;
                        let port = i == j && (i == 0 || i == n - 1);
                        C64::real(m[i][j]) + C64::real(if resonator { w } else { 0.0 })
                            - C64::new(0.0, if port { 1.0 } else { 0.0 })
                    })
                    .collect()
            })
            .collect();
        let mut rhs = vec![vec![ZERO]; n];
        rhs[0][0] = ONE;
        let col = solve(a, rhs);
        s11.push(ONE + C64::new(0.0, 2.0) * col[0][0]);
        s21.push(C64::new(-0.0, -2.0) * col[n - 1][0]);
    }
    (s11, s21)
}

/// `branched._max_sdiff`: max |S_cm + S_poly| over the grid (inf when not finite).
fn max_sdiff(m: &[Vec<f64>], s: &Synthesis, omega: &[f64]) -> f64 {
    let (p11, p21) = polys_sparams(s, omega);
    let (m11, m21) = cm_sparams(m, omega);
    let a = m11.iter().zip(&p11).map(|(x, y)| (*x + *y).abs()).fold(f64::NEG_INFINITY, |acc, v| if v.is_nan() || acc.is_nan() { f64::NAN } else { acc.max(v) });
    let b = m21.iter().zip(&p21).map(|(x, y)| (*x + *y).abs()).fold(f64::NEG_INFINITY, |acc, v| if v.is_nan() || acc.is_nan() { f64::NAN } else { acc.max(v) });
    let value = if a.is_nan() || b.is_nan() { f64::NAN } else { a.max(b) };
    if value.is_finite() { value } else { f64::INFINITY }
}

fn folded_template(n_order: usize) -> Vec<Vec<bool>> {
    let n = n_order + 2;
    let mut t = vec![vec![false; n]; n];
    for (i, row) in t.iter_mut().enumerate().take(n_order + 1).skip(1) {
        row[i] = true;
    }
    let mut couple = |i: usize, j: usize| {
        t[i][j] = true;
        t[j][i] = true;
    };
    for i in 0..n - 1 {
        couple(i, i + 1);
    }
    for i in 1..=n_order {
        for j in [n_order + 1 - i, n_order + 2 - i] {
            if (1..=n_order).contains(&j) && j >= i + 2 {
                couple(i, j);
            }
        }
    }
    t
}

fn vnorm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// `synthesis.rotate_to_folded`: two-sided Lanczos reduction of a transversal matrix.
pub(crate) fn rotate_to_folded(m: &[Vec<f64>]) -> R<Vec<Vec<f64>>> {
    let n = m.len();
    let order = n - 2;
    if order <= 1 {
        return Ok(m.to_vec());
    }
    let a: Vec<f64> = (1..=order).map(|k| m[0][k]).collect();
    let b: Vec<f64> = (1..=order).map(|k| m[k][order + 1]).collect();
    let core: Vec<Vec<f64>> = (1..=order).map(|i| (1..=order).map(|j| m[i][j]).collect()).collect();
    let mut q: Vec<Option<Vec<f64>>> = vec![None; order];
    let na = vnorm(&a);
    let nb = vnorm(&b);
    q[0] = Some(a.iter().map(|v| v / na).collect());
    q[order - 1] = Some(b.iter().map(|v| v / nb).collect());
    let mut built = vec![0, order - 1];
    let (mut lo, mut hi) = (0usize, order - 1);
    let mut from_front = true;
    while built.len() < order {
        let src = if from_front { lo } else { hi };
        let new = if from_front { lo + 1 } else { hi - 1 };
        if q[new].is_some() {
            from_front = !from_front;
            continue;
        }
        let qs = q[src].clone().unwrap_or_default();
        let mut v: Vec<f64> = core.iter().map(|row| row.iter().zip(&qs).map(|(x, y)| x * y).sum()).collect();
        for _ in 0..2 {
            for &idx in &built {
                let qi = q[idx].as_ref().expect("built vector");
                let proj: f64 = qi.iter().zip(&v).map(|(x, y)| x * y).sum();
                for (vk, qk) in v.iter_mut().zip(qi) {
                    *vk -= proj * qk;
                }
            }
        }
        let nv = vnorm(&v);
        if nv < 1e-12 {
            return Err("folded reduction breakdown (degenerate network)".into());
        }
        q[new] = Some(v.iter().map(|x| x / nv).collect());
        built.push(new);
        if from_front {
            lo += 1;
        } else {
            hi -= 1;
        }
        from_front = !from_front;
    }
    let qm: Vec<Vec<f64>> = q.into_iter().map(|c| c.unwrap_or_default()).collect(); // qm[col][row]
    let mut out = vec![vec![0.0; n]; n];
    for i in 0..order {
        for j in 0..order {
            let mut acc = 0.0;
            for r in 0..order {
                let mut inner = 0.0;
                for c in 0..order {
                    inner += core[r][c] * qm[j][c];
                }
                acc += qm[i][r] * inner;
            }
            out[1 + i][1 + j] = acc;
        }
        let sa: f64 = qm[i].iter().zip(&a).map(|(x, y)| x * y).sum();
        let sb: f64 = qm[i].iter().zip(&b).map(|(x, y)| x * y).sum();
        out[0][1 + i] = sa;
        out[1 + i][0] = sa;
        out[1 + i][order + 1] = sb;
        out[order + 1][1 + i] = sb;
    }
    out[0][order + 1] = m[0][order + 1];
    out[order + 1][0] = m[order + 1][0];
    for kk in 2..order {
        if out[kk - 1][kk] < 0.0 {
            for v in out[kk].iter_mut() {
                *v *= -1.0;
            }
            for row in out.iter_mut() {
                row[kk] *= -1.0;
            }
        }
    }
    let t = folded_template(order);
    for i in 0..n {
        for j in 0..n {
            if !t[i][j] && out[i][j].abs() < 1e-9 {
                out[i][j] = 0.0;
            }
        }
    }
    Ok(out)
}

/// Fitted coupling matrix on a topology (`branched.BranchedResult` essentials).
#[derive(Clone, Debug)]
pub(crate) struct TopologyFit {
    pub m: Vec<Vec<f64>>,
    pub residual: f64,
    pub exact: bool,
    pub starts_run: usize,
    pub starts_circuit_exact: usize,
    /// `diagnostics["start_diagnostics"]` of the source, one entry per attempted start.
    pub start_diagnostics: Vec<Value>,
}

/// `branched.synthesize_topology(synth, edges, n_starts, seed, stop_on_exact=True, initial_matrix)`
/// for an explicit edge set without fixed couplings.
pub(crate) fn synthesize_topology(
    synth: &Synthesis,
    edges: &[(usize, usize)],
    n_starts: usize,
    seed: u64,
    initial: Option<Vec<Vec<f64>>>,
) -> R<TopologyFit> {
    let order = synth.n;
    let n = order + 2;
    let mut edges = edges.to_vec();
    edges.sort();
    edges.dedup();
    if let Some(m) = &initial {
        if m.len() != n || m.iter().any(|r| r.len() != n) {
            return Err(format!("initial_matrix must have shape ({n}, {n})"));
        }
        if m.iter().flatten().any(|v| !v.is_finite()) {
            return Err("initial_matrix must contain finite real numbers".into());
        }
        let mut allowed = vec![vec![false; n]; n];
        for &(i, j) in &edges {
            allowed[i][j] = true;
            allowed[j][i] = true;
        }
        for (k, row) in allowed.iter_mut().enumerate().take(order + 1).skip(1) {
            row[k] = true;
        }
        let mut sym: f64 = 0.0;
        let mut leak: f64 = 0.0;
        for i in 0..n {
            for j in 0..n {
                sym = sym.max((m[i][j] - m[j][i]).abs());
                if !allowed[i][j] {
                    leak = leak.max(m[i][j].abs());
                }
            }
        }
        if sym > 1e-12 {
            return Err(format!("initial_matrix must be symmetric within 1e-12 (max error {sym:.3e})"));
        }
        if leak > 1e-12 {
            return Err(format!("initial_matrix has nonzero entries outside the selected topology (max leakage {leak:.3e})"));
        }
    }
    let omega = linspace(-3.0, 3.0, 241);
    let (p11, p21) = polys_sparams(synth, &omega);
    let problem = Problem {
        n,
        edges: edges.clone(),
        omega: omega.clone(),
        t11: p11.iter().map(|v| -*v).collect(),
        t21: p21.iter().map(|v| -*v).collect(),
    };
    let n_par = edges.len() + order;
    let mut rng = Generator::new(seed);
    let mt = transversal_matrix(synth)?;
    let mut transversal_edges: Vec<(usize, usize)> = (1..=order).map(|k| (0, k)).chain((1..=order).map(|k| (k, order + 1))).collect();
    transversal_edges.sort();
    let is_transversal = edges == transversal_edges;
    let provided = initial.is_some();
    let default_seed = if is_transversal { mt.clone() } else { rotate_to_folded(&mt).unwrap_or_else(|_| mt.clone()) };
    let seed_matrix = initial.unwrap_or(default_seed);
    let initializer = |k: usize| -> &'static str {
        if k == 0 {
            if provided {
                "provided_initial_matrix"
            } else if is_transversal {
                "transversal_closed_form"
            } else {
                "folded_projection"
            }
        } else if k % 2 == 1 {
            if provided { "perturbed_initial" } else { "perturbed_projection" }
        } else {
            "random_uniform"
        }
    };
    let mut start_diagnostics: Vec<Value> = Vec::new();
    let x_proj: Vec<f64> = edges.iter().map(|&(i, j)| seed_matrix[i][j]).chain((1..=order).map(|k| seed_matrix[k][k])).collect();
    let big: Vec<f64> = x_proj.iter().filter(|v| v.abs() > 1e-12).map(|v| v.abs()).collect();
    let scale = if big.is_empty() {
        1.0
    } else {
        0.5f64.max(crate::filter::candidate::pairwise_sum(&big) / big.len() as f64)
    };
    let check = linspace(-3.0, 3.0, 1001);
    let nw = omega.len();
    let (mut best_m, mut best_res) = (None::<Vec<Vec<f64>>>, f64::INFINITY);
    let (mut best_fit, mut best_fit_m) = (f64::INFINITY, None::<Vec<Vec<f64>>>);
    let (mut n_converged, mut n_run) = (0, 0);
    for k in 0..n_starts {
        let x0: Vec<f64> = if k == 0 {
            x_proj.clone()
        } else if k % 2 == 1 {
            let sig = scale * (0.1 + 0.5 * rng.random());
            x_proj.iter().map(|v| v + rng.normal(0.0, sig)).collect()
        } else {
            (0..n_par).map(|_| rng.uniform(-1.5 * scale, 1.5 * scale)).collect()
        };
        let mut fun = |x: &[f64]| -> Result<Vec<f64>, String> { Ok(problem.residual(&problem.compute(x))) };
        let mut jac = |x: &[f64]| -> Result<Vec<Vec<f64>>, String> { Ok(problem.jacobian(&problem.compute(x))) };
        // `least_squares(..., method="lm")` without x_scale: SciPy >= 1.16 default 'jac' (MINPACK mode 1).
        let sol = match least_squares_lm(&mut fun, &mut jac, &x0, 1e-14, 1e-14, 1e-14, 200 * n_par, true) {
            Ok(sol) => sol,
            Err(err) => {
                start_diagnostics.push(json!({"start": k, "initializer": initializer(k), "optimizer_success": false,
                                             "status": "numerical_failure", "message": err}));
                continue;
            }
        };
        n_run += 1;
        let mut fit_k = f64::NEG_INFINITY;
        for i in 0..nw {
            let r11 = C64::new(sol.fun[i], sol.fun[nw + i]).abs();
            let r21 = C64::new(sol.fun[2 * nw + i], sol.fun[3 * nw + i]).abs();
            fit_k = fit_k.max(r11).max(r21);
        }
        let candidate_m = problem.build_matrix(&sol.x);
        if fit_k < best_fit {
            best_fit = fit_k;
            best_fit_m = Some(candidate_m.clone());
        }
        let dense_k = max_sdiff(&candidate_m, synth, &check);
        start_diagnostics.push(json!({"start": k, "initializer": initializer(k), "optimizer_success": sol.status > 0,
                                     "status": sol.status, "nfev": sol.nfev, "fit_residual": fit_k,
                                     "verification_residual": dense_k, "circuit_exact": dense_k < EXACT_TOL}));
        if dense_k < best_res {
            best_res = dense_k;
            best_m = Some(candidate_m);
        }
        if dense_k < EXACT_TOL {
            n_converged += 1;
            break;
        }
    }
    let best_m = match (best_m, best_fit_m) {
        (Some(m), _) => m,
        (None, Some(m)) => m,
        (None, None) => {
            let mut fallback = x_proj.clone();
            for (k, v) in fallback.iter_mut().skip(edges.len()).enumerate() {
                *v += 10.0 + k as f64;
            }
            problem.build_matrix(&fallback)
        }
    };
    let residual = max_sdiff(&best_m, synth, &check);
    Ok(TopologyFit {
        m: best_m,
        residual,
        exact: residual < EXACT_TOL,
        starts_run: n_run,
        starts_circuit_exact: n_converged,
        start_diagnostics,
    })
}

fn node(path: usize, resonator: usize) -> usize {
    1 + 2 * path + resonator
}

/// `hydra_pcb._edges_from_cross`: sorted circuit edges of Studio cross couplings.
fn edges_from_cross(cross: &[(usize, usize, usize, usize)]) -> Vec<(usize, usize)> {
    let mut edges: Vec<(usize, usize)> = cross
        .iter()
        .map(|&(pa, ra, pb, rb)| {
            let (a, b) = (node(pa, ra), node(pb, rb));
            (a.min(b), a.max(b))
        })
        .collect();
    edges.sort();
    edges
}

/// `hydra_pcb.circuit_targets`: the six-mode three-path fit on the drawable interpath edges
/// (`synthesize_three_path(..., n_starts=6, seed=0, require_exact=False)`).
pub(crate) fn circuit_targets(f0: f64, bw: f64, rl: f64, zeros: &[f64], cross: &[(usize, usize, usize, usize)]) -> R<(TopologyFit, Vec<(usize, usize)>)> {
    if !(f0 > 0.0 && bw > 0.0 && bw < f0) {
        return Err("spec must satisfy 0 < bw_hz < f0_hz".into());
    }
    if rl <= 0.0 {
        return Err("spec.return_loss_db must be positive".into());
    }
    let cross_edges = edges_from_cross(cross);
    for w in cross_edges.windows(2) {
        if w[0] == w[1] {
            return Err(format!("duplicate undirected cross-coupling edge {:?}", w[0]));
        }
    }
    for &(a, b) in &cross_edges {
        if a < 1 || b > 6 {
            return Err(format!("cross-coupling edge ({a}, {b}) must join resonator nodes 1..6"));
        }
        if (a - 1) / 2 == (b - 1) / 2 {
            return Err(format!("cross-coupling edge ({a}, {b}) must join two different paths"));
        }
    }
    let mut edges: Vec<(usize, usize)> = vec![(0, 1), (1, 2), (2, 7), (0, 3), (3, 4), (4, 7), (0, 5), (5, 6), (6, 7)];
    edges.extend(cross_edges.iter().copied());
    let initial = if cross_edges == PHYSICAL_EDGES.to_vec() {
        Some(RETAINED_MATRIX.iter().map(|r| r.to_vec()).collect())
    } else {
        None
    };
    let synth = generalized_chebyshev(6, rl, zeros)?;
    let fit = synthesize_topology(&synth, &edges, 6, 0, initial)?;
    Ok((fit, cross_edges))
}

/// One path of `hydra_pcb_targets`.
#[derive(Clone, Debug)]
pub(crate) struct PathTarget {
    pub resonant_frequency_hz: [f64; 2],
    pub coupling_k: f64,
    pub external_q_in: f64,
    pub external_q_out: f64,
    pub source_power_share: f64,
    pub sign: i32,
}

/// One interpath coupling target: its two (path, resonator) ends, coupling magnitude and sign.
pub(crate) type CrossTarget = ((usize, usize), (usize, usize), f64, i32);

/// `hydra_pcb_targets`: per-path and interpath physical targets from the fitted matrix.
pub(crate) fn hydra_targets(m: &[Vec<f64>], f0: f64, bw: f64, cross_edges: &[(usize, usize)]) -> (Vec<PathTarget>, Vec<CrossTarget>) {
    let fbw = bw / f0;
    let load = m.len() - 1;
    let source_sq: Vec<f64> = (0..3).map(|p| m[0][node(p, 0)] * m[0][node(p, 0)]).collect();
    let total = source_sq.iter().fold(0.0, |a, b| a + b);
    let sign = |v: f64| -> i32 {
        if v > 0.0 {
            1
        } else if v < 0.0 {
            -1
        } else {
            1
        }
    };
    let paths = (0..3)
        .map(|p| {
            let (i, j) = (node(p, 0), node(p, 1));
            PathTarget {
                resonant_frequency_hz: [omega_to_hz(-m[i][i], f0, bw), omega_to_hz(-m[j][j], f0, bw)],
                coupling_k: fbw * m[i][j],
                external_q_in: 1.0 / (fbw * (m[0][i] * m[0][i])),
                external_q_out: 1.0 / (fbw * (m[j][load] * m[j][load])),
                source_power_share: source_sq[p] / total,
                sign: sign(m[0][i] * m[i][j] * m[j][load]),
            }
        })
        .collect();
    let cross = cross_edges
        .iter()
        .map(|&(a, b)| (((a - 1) / 2, (a - 1) % 2), ((b - 1) / 2, (b - 1) % 2), fbw * m[a][b], sign(m[a][b])))
        .collect();
    (paths, cross)
}

/// JSON view of `circuit_targets` + `hydra_pcb_targets` (matrix, exactness, per-path targets).
pub(crate) fn targets_json(fit: &TopologyFit, f0: f64, bw: f64, cross_edges: &[(usize, usize)]) -> Value {
    let (paths, cross) = hydra_targets(&fit.m, f0, bw, cross_edges);
    let fbw = bw / f0;
    json!({
        "f0_hz": f0, "bw_hz": bw, "fractional_bandwidth": fbw,
        "paths": paths.iter().enumerate().map(|(p, t)| json!({
            "path": p, "modes": [NODE_LABELS[node(p, 0)], NODE_LABELS[node(p, 1)]],
            "resonant_frequency_hz": t.resonant_frequency_hz, "coupling_k": t.coupling_k,
            "external_q_in": t.external_q_in, "external_q_out": t.external_q_out,
            "source_power_share": t.source_power_share, "sign": t.sign})).collect::<Vec<_>>(),
        "cross_couplings": cross.iter().map(|(a, b, k, s)| json!({
            "a": {"path": a.0, "resonator": a.1}, "b": {"path": b.0, "resonator": b.1},
            "coupling_k": k, "sign": s})).collect::<Vec<_>>(),
        "circuit_exact": fit.exact, "residual": fit.residual, "matrix": fit.m,
        "node_labels": NODE_LABELS, "starts_run": fit.starts_run, "starts_circuit_exact": fit.starts_circuit_exact,
        "start_diagnostics": fit.start_diagnostics
    })
}

fn set(ctx: &Ctx, x: &mut [f64], name: &str, value: f64) {
    x[ctx.index[name]] = value;
}

fn get(ctx: &Ctx, x: &[f64], name: &str) -> f64 {
    x[ctx.index[name]]
}

/// `hydra_pcb.matrix_seed_rows(ctx)`: physical rows (unclipped, cross lines at 5 mm) and groups.
pub(crate) fn matrix_seed_rows(ctx: &Ctx) -> R<(Vec<Vec<f64>>, Vec<usize>)> {
    let hint = match ctx.spec.get("seed") {
        Some(h) if h.is_object() => h,
        _ => return Ok((vec![], vec![])),
    };
    if hint["kind"] != crate::filter::hydra::SEED_KIND || ctx.cascade || ctx.paths != 3 || ctx.n != [2, 2, 2] {
        return Ok((vec![], vec![]));
    }
    let g = |k: &str| hint[k].as_f64().unwrap_or(0.0);
    let (f0, bw) = (g("f0_hz"), g("bw_hz"));
    let zeros: Vec<f64> = hint["tx_zeros"].as_array().into_iter().flatten().filter_map(Value::as_f64).collect();
    let (fit, cross_edges) = circuit_targets(f0, bw, g("return_loss_db"), &zeros, &ctx.cross)?;
    let (paths, cross) = hydra_targets(&fit.m, f0, bw, &cross_edges);
    let fbw0 = bw / f0;
    let (lmin, lmax) = (SECTION_LENGTH_SCALE.0 * ctx.lam_q, SECTION_LENGTH_SCALE.1 * ctx.lam_q);
    let mut rows = Vec::new();
    let mut groups = Vec::new();
    for (gi, scale) in SEED_BANDWIDTH_SCALES.into_iter().enumerate() {
        let fbw = fbw0 * scale;
        let mut x = vec![0.0; ctx.params.len()];
        for (p, path) in paths.iter().enumerate() {
            let share = path.source_power_share;
            let zb = if ctx.dmode == "free" {
                let z = ctx.z0 / share.max(1e-6).sqrt();
                let w = match microstrip_width_for_impedance(z, ctx.sub.h_m(), ctx.sub.er) {
                    Ok(w) => w * 1e3,
                    Err(_) => WIDTH_MIN_MM,
                };
                // A non-finite width stays on the lower bound.
                let wb = if w.is_nan() { WIDTH_MIN_MM } else { w.clamp(WIDTH_MIN_MM, WIDTH_MAX_MM) };
                set(ctx, &mut x, &format!("path{p}.branch_width_mm"), wb);
                let len = (guided_wavelength_mm(&ctx.sub, wb, ctx.f_center) / 4.0).max(lmin).min(lmax);
                set(ctx, &mut x, &format!("path{p}.branch_length_mm"), len);
                microstrip_static(wb * 1e-3, ctx.sub.h_m(), ctx.sub.er).0
            } else {
                let wb = ctx.fixed_branch_w.as_ref().map_or(0.0, |v| v[p]);
                microstrip_static(wb * 1e-3, ctx.sub.h_m(), ctx.sub.er).0
            };
            let qe_in = path.external_q_in / scale;
            let qe_out = path.external_q_out / scale;
            let k12 = path.coupling_k.abs() * scale;
            let j_in = ((PI / 2.0) * (zb / ctx.z0).powi(2) / qe_in).sqrt();
            let j_out = ((PI / 2.0) * (zb / ctx.z0).powi(2) / qe_out).sqrt();
            let j_mid = (PI / 2.0) * k12;
            let (w, gap, mut length) = sections_from_inverters(ctx, &[j_in, j_mid, j_out]);
            let ratio = [ctx.f_center / path.resonant_frequency_hz[0], ctx.f_center / path.resonant_frequency_hz[1]];
            length[0] = (length[0] + length[1]) * ratio[0] - length[1];
            length[2] = (length[1] + length[2]) * ratio[1] - length[1];
            for k in 0..3 {
                set(ctx, &mut x, &format!("path{p}.section{k}.width_mm"), w[k]);
                set(ctx, &mut x, &format!("path{p}.section{k}.gap_mm"), gap[k]);
                set(ctx, &mut x, &format!("path{p}.section{k}.length_mm"), length[k].max(lmin).min(lmax));
            }
            if ctx.pmode == "free" {
                set(ctx, &mut x, &format!("path{p}.phase_deg"), if path.sign < 0 { 180.0 } else { 0.0 });
            }
        }
        for (c, &(pa, ra, pb, rb)) in ctx.cross.iter().enumerate() {
            let key = if (pa, ra) <= (pb, rb) { ((pa, ra), (pb, rb)) } else { ((pb, rb), (pa, ra)) };
            let info = cross.iter().find(|(a, b, _, _)| (*a, *b) == key);
            let k_abs = info.map_or(0.0, |i| i.2.abs() * scale);
            let sign = info.map_or(1, |i| i.3);
            set(ctx, &mut x, &format!("cross{c}.line_width_mm"), SEED_CROSS_WIDTH_MM);
            set(ctx, &mut x, &format!("cross{c}.line_length_mm"), 5.0);
            for (end, (p, r)) in [(pa, ra), (pb, rb)].into_iter().enumerate() {
                let w_seg = (get(ctx, &x, &format!("path{p}.section{r}.width_mm")) + get(ctx, &x, &format!("path{p}.section{}.width_mm", r + 1))) / 2.0;
                let lam_seg = guided_wavelength_mm(&ctx.sub, w_seg, ctx.f_center);
                let ratio_k = (k_abs / fbw.max(1e-9)).min(1.0);
                let offset = ratio_k.sqrt().asin() * lam_seg / (2.0 * PI);
                // A non-finite segment stays on the lower bound.
                let seg = 2.0 * (offset + SEED_CROSS_WIDTH_MM / 2.0 + CLEARANCE_MM);
                let seg = if seg.is_nan() { TAP_SEGMENT_MIN_MM } else { seg.clamp(TAP_SEGMENT_MIN_MM, TAP_SEGMENT_MAX_MM) };
                set(ctx, &mut x, &format!("path{p}.resonator{r}.tap_segment_mm"), seg);
                let limit = tap_limit(seg, SEED_CROSS_WIDTH_MM);
                let frac = if limit > 0.0 { (offset / limit).min(1.0) } else { 0.0 };
                set(ctx, &mut x, &format!("path{p}.resonator{r}.tap_fraction"), if end == 0 { frac } else { f64::from(sign) * frac });
                for kk in [r, r + 1] {
                    let name = format!("path{p}.section{kk}.length_mm");
                    let v = (get(ctx, &x, &name) - seg / 2.0).max(lmin);
                    set(ctx, &mut x, &name, v);
                }
            }
        }
        rows.push(x);
        groups.push(gi);
    }
    Ok((rows, groups))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recorded_requirement_fit_is_circuit_exact_from_the_retained_start() {
        // TOPOLOGY_DECISION records the drawable graph {Ay-By, Bx-Cy} as circuit-exact with dense
        // residual 8.758653510864653e-14; the fit starting from the retained matrix must stay exact.
        let cross = [(0, 1, 1, 1), (1, 0, 2, 1)];
        let (fit, edges) = circuit_targets(2.44e9, 200e6, 20.0, &[-2.4, -1.35, 1.55, 2.8], &cross).unwrap();
        assert_eq!(edges, PHYSICAL_EDGES.to_vec());
        assert!(fit.exact && fit.residual < 1e-9, "{}", fit.residual);
        assert_eq!(fit.starts_run, 1);
        for i in 0..8 {
            for j in 0..8 {
                assert!((fit.m[i][j] - RETAINED_MATRIX[i][j]).abs() < 1e-8, "M[{i}][{j}]");
            }
        }
        let (paths, cross) = hydra_targets(&fit.m, 2.44e9, 200e6, &edges);
        let total: f64 = paths.iter().map(|p| p.source_power_share).sum();
        assert!((total - 1.0).abs() < 1e-12);
        assert_eq!(cross.len(), 2);
    }

    #[test]
    fn folded_reduction_keeps_the_response() {
        let synth = generalized_chebyshev(6, 20.0, &[-2.4, -1.35, 1.55, 2.8]).unwrap();
        let mt = transversal_matrix(&synth).unwrap();
        let folded = rotate_to_folded(&mt).unwrap();
        let omega = linspace(-3.0, 3.0, 101);
        assert!(max_sdiff(&mt, &synth, &omega) < 1e-9);
        assert!(max_sdiff(&folded, &synth, &omega) < 1e-9);
        let t = folded_template(6);
        for i in 0..8 {
            for j in 0..8 {
                if !t[i][j] && !(i == 0 && j == 7) && !(i == 7 && j == 0) {
                    assert_eq!(folded[i][j], 0.0, "({i}, {j})");
                }
            }
        }
    }
}
