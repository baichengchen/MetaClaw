//! Physical line-reference observer for HARP uniform-line standards (FIL-024).
//!
//! Port of `metaclaw_solvers/harp/line_reference.py`. Two independent
//! measurements of a uniform line's characteristic impedance on the executed
//! Yee discretization:
//!
//! 1. Field-integral V/I. `V = -int E.dl` along primal E edges (E clock) and
//!    `I = loop H.dl` on the dual loop around the strip (H clock), as windowed
//!    DFT phasors referenced to absolute time. The uniform-line model
//!    `V(x) = a+ exp(-gamma x) + a- exp(gamma x)`,
//!    `I(x) = (a+ exp(-gamma x) - a- exp(gamma x)) / Zc` is fitted; gamma
//!    comes from three equally spaced V planes,
//!    `cosh(gamma D) = (V(x-D) + V(x+D)) / (2 V(x))`.
//! 2. Native-grid capacitance per length from the discrete 2D Laplacian on the
//!    executed transverse node plane with `kappa = 1/(ie^2 l^2 dual_a)`.
//!    Neumann and grounded (Dirichlet) outer boundaries bracket the open-box
//!    value of this discrete energy. Marks-Williams `Zc = gamma/(j omega C)`.
//!
//! Nothing here runs a solve or changes a HARP default; a receipt is numerical
//! evidence for the executed line only, never port qualification.
use super::numeric::{
    C64, Csr, TINY, cabs, centres, lookup, lstsq_complex, native_duals, np_cdiv, np_max, np_min,
    pairwise_sum_by, pairwise_sum_complex_by, py_cdiv, py_max, solve_spd_envelope, widths,
};
use super::{ObserverError, check_mesh, native_coordinates, native_decode};
use crate::physical::PhysicalMesh;
use nalgebra::DMatrix;
use serde_json::{Value, json};

pub const SCHEMA: &str = "metaclaw.harp-field-line-reference/1";
pub const IMPLEMENTATION: &str = "harp-field-line-reference-observer/1";
/// Default coordinate coincidence tolerance of the Python observer.
pub const DEFAULT_TOLERANCE_M: f64 = 1e-12;
const RECEIPT_SCOPE: &str =
    "executed discretization of one uniform line; not continuum convergence or port qualification";
const CROSS_SECTION_SCOPE: &str =
    "native electric masses on one executed transverse node plane inside the CPML start";

/// Coordinates, component, SI scale (field = scale*state) and length per state.
///
/// For E the length is the primal edge length along its component; for H it
/// is the dual control length along its component (the loop segment).
#[derive(Clone, Debug, PartialEq)]
pub struct StateGeometry {
    pub coordinates: Vec<[f64; 3]>,
    pub components: Vec<usize>,
    pub scale: Vec<f64>,
    pub length: Vec<f64>,
}

/// Borrowed facts of a closed-PEC reference Yee mesh (`mesh.build_mesh`).
#[derive(Clone, Copy, Debug)]
pub struct ReferenceMesh<'a> {
    pub axes: [&'a [f64]; 3],
    pub electric_coordinates: &'a [[f64; 3]],
    pub electric_components: &'a [usize],
    pub electric_mass: &'a [f64],
    pub magnetic_coordinates: &'a [[f64; 3]],
    pub magnetic_components: &'a [usize],
    pub magnetic_mass: &'a [f64],
}

fn reference_duals(nodes: &[f64]) -> Vec<f64> {
    let w = widths(nodes);
    let mut d = Vec::with_capacity(w.len() + 1);
    d.push(w[0] / 2.0);
    d.extend(w.windows(2).map(|p| (p[0] + p[1]) / 2.0));
    d.push(w[w.len() - 1] / 2.0);
    d
}

/// E/H geometry of a closed-PEC reference Yee mesh.
pub fn reference_geometry(
    mesh: &ReferenceMesh<'_>,
) -> Result<(StateGeometry, StateGeometry), ObserverError> {
    let ne = mesh.electric_coordinates.len();
    let nh = mesh.magnetic_coordinates.len();
    if mesh.axes.iter().any(|a| a.len() < 2)
        || mesh.electric_components.len() != ne
        || mesh.electric_mass.len() != ne
        || mesh.magnetic_components.len() != nh
        || mesh.magnetic_mass.len() != nh
        || mesh
            .electric_components
            .iter()
            .chain(mesh.magnetic_components)
            .any(|&c| c > 2)
    {
        return Err(ObserverError::MeshShape);
    }
    let centre: [Vec<f64>; 3] = core::array::from_fn(|a| centres(mesh.axes[a]));
    let width: [Vec<f64>; 3] = core::array::from_fn(|a| widths(mesh.axes[a]));
    let dual: [Vec<f64>; 3] = core::array::from_fn(|a| reference_duals(mesh.axes[a]));
    let electric = StateGeometry {
        coordinates: mesh.electric_coordinates.to_vec(),
        components: mesh.electric_components.to_vec(),
        scale: mesh.electric_mass.iter().map(|m| 1.0 / m.sqrt()).collect(),
        length: (0..ne)
            .map(|t| {
                let c = mesh.electric_components[t];
                width[c][lookup(mesh.electric_coordinates[t][c], &centre[c])]
            })
            .collect(),
    };
    let magnetic = StateGeometry {
        coordinates: mesh.magnetic_coordinates.to_vec(),
        components: mesh.magnetic_components.to_vec(),
        scale: mesh.magnetic_mass.iter().map(|m| 1.0 / m.sqrt()).collect(),
        length: (0..nh)
            .map(|t| {
                let c = mesh.magnetic_components[t];
                dual[c][lookup(mesh.magnetic_coordinates[t][c], mesh.axes[c])]
            })
            .collect(),
    };
    Ok((electric, magnetic))
}

/// E/H geometry of a compiled native mesh, using its own metrics.
///
/// E scale is `ie`; H scale is `sh / V_H` (correct for any permeability).
pub fn native_geometry(
    mesh: &PhysicalMesh,
) -> Result<(StateGeometry, StateGeometry), ObserverError> {
    check_mesh(mesh)?;
    let width: [Vec<f64>; 3] = core::array::from_fn(|a| widths(&mesh.axes[a]));
    let dual: [Vec<f64>; 3] = core::array::from_fn(|a| native_duals(&mesh.axes[a]));
    let pick = |table: &[f64], g: usize| table[g.min(table.len() - 1)];
    let mut out = Vec::with_capacity(2);
    for magnetic in [false, true] {
        let total = mesh.layout.count(!magnetic);
        let mut components = Vec::with_capacity(total);
        let mut length = Vec::with_capacity(total);
        let mut scale = Vec::with_capacity(total);
        for t in 0..total {
            let (c, g) = native_decode(&mesh.layout, t, magnetic);
            components.push(c);
            length.push(pick(if magnetic { &dual[c] } else { &width[c] }, g[c]));
            scale.push(if magnetic {
                let mut volume = 1.0;
                for a in 0..3 {
                    let node = a == c;
                    volume *= pick(if node { &dual[a] } else { &width[a] }, g[a]);
                }
                mesh.sh[t] / volume
            } else {
                mesh.ie[t]
            });
        }
        out.push(StateGeometry {
            coordinates: native_coordinates(mesh, magnetic)?,
            components,
            scale,
            length,
        });
    }
    let magnetic = out.pop().expect("two geometries");
    let electric = out.pop().expect("two geometries");
    Ok((electric, magnetic))
}

fn near(value: f64, target: f64, tolerance: f64) -> bool {
    (value - target).abs() <= tolerance
}

/// One primal line for [`voltage_path`]: `V = -int_from^to E_vertical dl`.
#[derive(Clone, Copy, Debug)]
pub struct VoltageLine {
    pub propagation_axis: usize,
    pub plane_m: f64,
    pub vertical_axis: usize,
    pub transverse_m: f64,
    pub from_m: f64,
    pub to_m: f64,
    pub tolerance_m: f64,
}

/// One dual rectangle for [`current_loop`]; `bounds_m = (u0, u1, v0, v1)`.
#[derive(Clone, Copy, Debug)]
pub struct LoopRectangle {
    pub propagation_axis: usize,
    pub plane_m: f64,
    pub bounds_m: [f64; 4],
    pub tolerance_m: f64,
}

/// `V = weights . e[indices]` on energy-normalized E states.
#[derive(Clone, Debug, PartialEq)]
pub struct VoltagePath {
    pub indices: Vec<usize>,
    pub weights: Vec<f64>,
    pub length_m: f64,
    pub plane_m: f64,
}

/// `I = weights . h[indices]` on energy-normalized H states.
#[derive(Clone, Debug, PartialEq)]
pub struct CurrentLoop {
    pub indices: Vec<usize>,
    pub weights: Vec<f64>,
    pub plane_m: f64,
}

/// Weights with `V = w . e = -int_from^to E_vertical dl` on one primal line.
///
/// The path must lie on a primal node line and its stored edges must tile
/// `[from, to]` without gaps.
pub fn voltage_path(
    geometry: &StateGeometry,
    line: &VoltageLine,
) -> Result<VoltagePath, ObserverError> {
    let (a, v) = (line.propagation_axis, line.vertical_axis);
    if a == v || a >= 3 || v >= 3 {
        return Err(ObserverError::InvalidAxes);
    }
    let u = 3 - a - v;
    let (low, high) = if line.from_m <= line.to_m {
        (line.from_m, line.to_m)
    } else {
        (line.to_m, line.from_m)
    };
    let tol = line.tolerance_m;
    let rows: Vec<usize> = (0..geometry.components.len())
        .filter(|&t| {
            let x = geometry.coordinates[t];
            geometry.components[t] == v
                && near(x[a], line.plane_m, tol)
                && near(x[u], line.transverse_m, tol)
                && x[v] > low
                && x[v] < high
        })
        .collect();
    let covered = pairwise_sum_by(rows.len(), |k| geometry.length[rows[k]]);
    let span = high - low;
    let reference = if tol > span { tol } else { span };
    if rows.is_empty() || (covered - span).abs() > 1e-9 * reference {
        return Err(ObserverError::VoltagePathNotTiled);
    }
    let direction = if line.to_m > line.from_m { 1.0 } else { -1.0 };
    let weights = rows
        .iter()
        .map(|&t| -direction * geometry.length[t] * geometry.scale[t])
        .collect();
    Ok(VoltagePath {
        indices: rows,
        weights,
        length_m: covered,
        plane_m: line.plane_m,
    })
}

/// Weights with `I = w . h` = loop integral of H on a dual rectangle.
///
/// `(a, u, v)` is cyclic, so the counter-clockwise loop in `(u, v)` measures
/// current along `+a`. The bounds must lie on dual (cell-centre) lines.
pub fn current_loop(
    geometry: &StateGeometry,
    rect: &LoopRectangle,
) -> Result<CurrentLoop, ObserverError> {
    let a = rect.propagation_axis;
    if a >= 3 {
        return Err(ObserverError::InvalidAxes);
    }
    let (u, v) = ((a + 1) % 3, (a + 2) % 3);
    let [u0, u1, v0, v1] = rect.bounds_m;
    if !(u1 > u0 && v1 > v0) {
        return Err(ObserverError::LoopExtents);
    }
    let tol = rect.tolerance_m;
    let mut indices = Vec::new();
    let mut weights = Vec::new();
    for (axis, fixed_axis, fixed, lo, hi, sign) in [
        (u, v, v0, u0, u1, 1.0),
        (u, v, v1, u0, u1, -1.0),
        (v, u, u1, v0, v1, 1.0),
        (v, u, u0, v0, v1, -1.0),
    ] {
        let rows: Vec<usize> = (0..geometry.components.len())
            .filter(|&t| {
                let x = geometry.coordinates[t];
                near(x[a], rect.plane_m, tol)
                    && geometry.components[t] == axis
                    && near(x[fixed_axis], fixed, tol)
                    && x[axis] > lo
                    && x[axis] < hi
            })
            .collect();
        let covered = pairwise_sum_by(rows.len(), |k| geometry.length[rows[k]]);
        if rows.is_empty() || (covered - (hi - lo)).abs() > 1e-9 * (hi - lo) {
            return Err(ObserverError::LoopNotTiled);
        }
        weights.extend(
            rows.iter()
                .map(|&t| sign * geometry.length[t] * geometry.scale[t]),
        );
        indices.extend(rows);
    }
    Ok(CurrentLoop {
        indices,
        weights,
        plane_m: rect.plane_m,
    })
}

type GammaEstimate = (Option<C64>, Option<f64>);

fn gamma_from_triplets(
    positions: &[f64],
    values: &[Vec<C64>],
    beta_estimate: Option<f64>,
) -> Result<GammaEstimate, ObserverError> {
    let mut order: Vec<usize> = (0..positions.len()).collect();
    order.sort_by(|&i, &j| positions[i].total_cmp(&positions[j]));
    let x: Vec<f64> = order.iter().map(|&i| positions[i]).collect();
    if x.len() < 3 {
        return Ok((None, None));
    }
    let spacing = widths(&x);
    let s0 = spacing[0];
    if !spacing.iter().all(|&s| (s - s0).abs() <= 1e-9 * s0.abs()) {
        return Ok((None, None));
    }
    let delta = s0;
    let p = x.len();
    let inner = p - 2;
    let sorted = |e: usize, k: usize| values[e][order[k]];
    let count = values.len() * inner;
    let weight = pairwise_sum_by(count, |q| {
        let h = cabs(sorted(q / inner, q % inner + 1));
        h * h
    });
    if weight <= 0.0 {
        return Ok((None, Some(delta)));
    }
    let numerator = pairwise_sum_complex_by(count, |q| {
        let (e, k) = (q / inner, q % inner);
        sorted(e, k + 1).conj() * (sorted(e, k) + sorted(e, k + 2))
    });
    let cosh = np_cdiv(numerator, C64::new(2.0 * weight, 0.0));
    let root = cosh.acosh();
    let mut best: Option<(C64, f64)> = None;
    for sign in [1.0, -1.0] {
        for n in -3..=3 {
            let candidate = C64::new(
                sign * root.re,
                sign * root.im + core::f64::consts::TAU * f64::from(n),
            );
            if candidate.im <= 0.0 || candidate.im.is_nan() {
                continue;
            }
            let key = match beta_estimate {
                Some(beta) => (candidate.im - beta * delta).abs(),
                None => candidate.im,
            };
            if best.is_none_or(|(_, k)| key < k) {
                best = Some((candidate, key));
            }
        }
    }
    let (best, _) = best.ok_or(ObserverError::ZeroDivision)?;
    let gamma = py_cdiv(best, C64::new(delta, 0.0)).ok_or(ObserverError::ZeroDivision)?;
    Ok((Some(gamma), Some(delta)))
}

/// Options of [`fit_uniform_line`] (Python keyword arguments).
#[derive(Clone, Copy, Debug)]
pub struct FitOptions {
    pub gamma_per_m: Option<C64>,
    pub beta_estimate_per_m: Option<f64>,
    pub min_sinh: f64,
}

impl Default for FitOptions {
    fn default() -> Self {
        Self {
            gamma_per_m: None,
            beta_estimate_per_m: None,
            min_sinh: 0.05,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GammaSource {
    VoltagePlaneRecurrence,
    Supplied,
}

impl GammaSource {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::VoltagePlaneRecurrence => "voltage_plane_recurrence",
            Self::Supplied => "supplied",
        }
    }
}

/// One-mode telegrapher fit at one frequency.
#[derive(Clone, Debug, PartialEq)]
pub struct LineFit {
    pub gamma_per_m: C64,
    pub gamma_source: GammaSource,
    pub zc_ohm: C64,
    pub voltage_fit_relative_residual: f64,
    pub current_fit_relative_residual: f64,
    pub gamma_from_current_planes_per_m: Option<C64>,
    pub gamma_current_relative_difference: Option<f64>,
    /// `(a+, a-)` per excitation.
    pub wave_amplitudes: Vec<[C64; 2]>,
    pub voltage_positions_m: Vec<f64>,
    pub current_positions_m: Vec<f64>,
    /// Excitation by V plane.
    pub voltages: Vec<Vec<C64>>,
    /// Excitation by I plane.
    pub currents: Vec<Vec<C64>>,
}

/// Fit one-mode telegrapher data at one frequency; returns gamma and Zc.
///
/// `voltages`: excitations by V planes; `currents`: excitations by I planes.
/// Without a supplied gamma, at least three equally spaced V planes are
/// required. `min_sinh` refuses planes too close to a half-wavelength multiple.
pub fn fit_uniform_line(
    voltage_positions_m: &[f64],
    voltages: &[Vec<C64>],
    current_positions_m: &[f64],
    currents: &[Vec<C64>],
    options: FitOptions,
) -> Result<LineFit, ObserverError> {
    let (xv, xi) = (voltage_positions_m, current_positions_m);
    if voltages.is_empty()
        || voltages.len() != currents.len()
        || voltages.iter().any(|r| r.len() != xv.len())
        || currents.iter().any(|r| r.len() != xi.len())
        || xv.len() < 2
        || xi.is_empty()
    {
        return Err(ObserverError::PhasorAlignment);
    }
    if voltages
        .iter()
        .chain(currents)
        .flatten()
        .any(|z| !z.re.is_finite() || !z.im.is_finite())
    {
        return Err(ObserverError::NonFinitePhasors);
    }
    let (gamma_current, _) = gamma_from_triplets(xi, currents, options.beta_estimate_per_m)?;
    let (gamma, source, delta) = match options.gamma_per_m {
        None => match gamma_from_triplets(xv, voltages, options.beta_estimate_per_m)? {
            (Some(g), Some(d)) => (g, GammaSource::VoltagePlaneRecurrence, d),
            _ => return Err(ObserverError::GammaUnavailable),
        },
        Some(g) => {
            let mut sorted = xv.to_vec();
            sorted.sort_by(f64::total_cmp);
            let delta = np_min(&widths(&sorted)).ok_or(ObserverError::PhasorAlignment)?;
            (g, GammaSource::Supplied, delta)
        }
    };
    let scaled = C64::new(gamma.re * delta, gamma.im * delta);
    if cabs(scaled.sinh()) < options.min_sinh {
        return Err(ObserverError::HalfWavelength);
    }
    let forward = |x: f64| C64::new(-gamma.re * x, -gamma.im * x).exp();
    let backward = |x: f64| C64::new(gamma.re * x, gamma.im * x).exp();
    let (np_, ne) = (xv.len(), voltages.len());
    let basis = DMatrix::<C64>::from_fn(np_, 2, |p, k| {
        if k == 0 {
            forward(xv[p])
        } else {
            backward(xv[p])
        }
    });
    let rhs = DMatrix::<C64>::from_fn(np_, ne, |p, e| voltages[e][p]);
    let amplitudes = lstsq_complex(&basis, &rhs)?;
    let v_model: Vec<Vec<C64>> = (0..ne)
        .map(|e| {
            (0..np_)
                .map(|p| basis[(p, 0)] * amplitudes[(0, e)] + basis[(p, 1)] * amplitudes[(1, e)])
                .collect()
        })
        .collect();
    let ni = xi.len();
    let w: Vec<Vec<C64>> = (0..ne)
        .map(|e| {
            (0..ni)
                .map(|p| forward(xi[p]) * amplitudes[(0, e)] - backward(xi[p]) * amplitudes[(1, e)])
                .collect()
        })
        .collect();
    let numerator = pairwise_sum_complex_by(ne * ni, |q| {
        w[q / ni][q % ni].conj() * currents[q / ni][q % ni]
    });
    let denominator = pairwise_sum_by(ne * ni, |q| {
        let h = cabs(w[q / ni][q % ni]);
        h * h
    });
    let admittance = np_cdiv(numerator, C64::new(denominator, 0.0));
    let squared = |rows: &[Vec<C64>], model: &dyn Fn(usize, usize) -> C64, width: usize| {
        pairwise_sum_by(rows.len() * width, |q| {
            let h = cabs(rows[q / width][q % width] - model(q / width, q % width));
            h * h
        })
    };
    let zero = |_: usize, _: usize| C64::new(0.0, 0.0);
    let relative = |rows: &[Vec<C64>], model: &dyn Fn(usize, usize) -> C64, width: usize| {
        (squared(rows, model, width) / squared(rows, &zero, width)).sqrt()
    };
    let voltage_residual = relative(voltages, &|e, p| v_model[e][p], np_);
    let current_residual = relative(currents, &|e, p| admittance * w[e][p], ni);
    let zc = py_cdiv(C64::new(1.0, 0.0), admittance).ok_or(ObserverError::ZeroDivision)?;
    Ok(LineFit {
        gamma_per_m: gamma,
        gamma_source: source,
        zc_ohm: zc,
        voltage_fit_relative_residual: voltage_residual,
        current_fit_relative_residual: current_residual,
        gamma_from_current_planes_per_m: gamma_current,
        gamma_current_relative_difference: gamma_current.map(|g| cabs(g - gamma) / cabs(gamma)),
        wave_amplitudes: (0..ne)
            .map(|e| [amplitudes[(0, e)], amplitudes[(1, e)]])
            .collect(),
        voltage_positions_m: xv.to_vec(),
        current_positions_m: xi.to_vec(),
        voltages: voltages.to_vec(),
        currents: currents.to_vec(),
    })
}

/// Outer boundary of the electrostatic cross-section solve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Boundary {
    Neumann,
    Dirichlet,
}

impl Boundary {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Neumann => "neumann",
            Self::Dirichlet => "dirichlet",
        }
    }
}

/// Discrete per-length capacitance and the solved potential.
#[derive(Clone, Debug, PartialEq)]
pub struct Capacitance {
    pub capacitance_f_per_m: f64,
    pub charge_capacitance_f_per_m: f64,
    pub energy_charge_relative_difference: f64,
    pub relative_residual: f64,
    pub boundary: Boundary,
    pub nodes: usize,
    pub free_nodes: usize,
    pub potential: Vec<f64>,
}

fn unique(values: &[usize]) -> Vec<usize> {
    let mut v = values.to_vec();
    v.sort_unstable();
    v.dedup();
    v
}

/// Discrete per-length capacitance of strip (1 V) to ground (0 V).
///
/// `edges`: node pairs; `kappa`: eps*area/length per unit line length.
/// `Boundary::Dirichlet` also grounds the free `outer` nodes. Returns C from
/// stored energy and from strip charge; their agreement checks the solve.
/// The reduced system is solved by envelope Cholesky (SciPy uses SuperLU);
/// a free component with no path to a fixed node is refused as singular.
pub fn cross_section_capacitance(
    edges: &[[usize; 2]],
    kappa: &[f64],
    node_count: usize,
    strip: &[usize],
    ground: &[usize],
    outer: &[usize],
    boundary: Boundary,
) -> Result<Capacitance, ObserverError> {
    if kappa.len() != edges.len() || kappa.iter().any(|k| !(*k > 0.0) || !k.is_finite()) {
        return Err(ObserverError::InvalidKappa);
    }
    if edges
        .iter()
        .flatten()
        .chain(strip)
        .chain(ground)
        .chain(outer)
        .any(|&n| n >= node_count)
    {
        return Err(ObserverError::NodeIndex);
    }
    let (strip, ground) = (unique(strip), unique(ground));
    if strip.is_empty()
        || ground.is_empty()
        || strip.iter().any(|s| ground.binary_search(s).is_ok())
    {
        return Err(ObserverError::StripGroundSets);
    }
    let mut fixed = vec![f64::NAN; node_count];
    for &g in &ground {
        fixed[g] = 0.0;
    }
    if boundary == Boundary::Dirichlet {
        let outer: Vec<usize> = unique(outer)
            .into_iter()
            .filter(|o| strip.binary_search(o).is_err())
            .collect();
        if outer.is_empty() {
            return Err(ObserverError::DirichletOuter);
        }
        for &o in &outer {
            fixed[o] = 0.0;
        }
    }
    for &s in &strip {
        fixed[s] = 1.0;
    }
    let mut diagonal = vec![0.0; node_count];
    let mut neighbours: Vec<Vec<(usize, f64)>> = vec![Vec::new(); node_count];
    for (&[a, b], &k) in edges.iter().zip(kappa) {
        if a == b {
            continue;
        }
        diagonal[a] += k;
        diagonal[b] += k;
        neighbours[a].push((b, -k));
        neighbours[b].push((a, -k));
    }
    for row in &mut neighbours {
        row.sort_by_key(|&(c, _)| c);
        let mut merged: Vec<(usize, f64)> = Vec::with_capacity(row.len());
        for &(c, v) in row.iter() {
            match merged.last_mut() {
                Some((last, sum)) if *last == c => *sum += v,
                _ => merged.push((c, v)),
            }
        }
        *row = merged;
    }
    let laplacian = Csr::from_triplets(
        node_count,
        node_count,
        (0..node_count)
            .flat_map(|r| {
                core::iter::once((r, r, diagonal[r]))
                    .chain(neighbours[r].iter().map(move |&(c, v)| (r, c, v)))
            })
            .collect(),
    )?;
    let free: Vec<usize> = (0..node_count).filter(|&n| fixed[n].is_nan()).collect();
    let mut position = vec![usize::MAX; node_count];
    for (i, &n) in free.iter().enumerate() {
        position[n] = i;
    }
    let mut phi = fixed.clone();
    if !free.is_empty() {
        let mut lower: Vec<Vec<(usize, f64)>> = Vec::with_capacity(free.len());
        let mut rhs = Vec::with_capacity(free.len());
        for (i, &n) in free.iter().enumerate() {
            let mut row = vec![(i, diagonal[n])];
            let mut magnitude = diagonal[n].abs();
            let mut known = 0.0;
            for &(c, v) in &neighbours[n] {
                if position[c] != usize::MAX {
                    magnitude += v.abs();
                    if position[c] < i {
                        row.push((position[c], v));
                    }
                } else {
                    known += v * fixed[c];
                }
            }
            if magnitude == 0.0 {
                return Err(ObserverError::IsolatedFreeNodes);
            }
            lower.push(row);
            rhs.push(-known);
        }
        let solution = solve_spd_envelope(&lower, &rhs)?;
        for (i, &n) in free.iter().enumerate() {
            phi[n] = solution[i];
        }
    }
    let applied = laplacian.matvec(&phi);
    let residual_norm = pairwise_sum_by(free.len(), |i| applied[free[i]] * applied[free[i]]).sqrt();
    let applied_norm = pairwise_sum_by(node_count, |n| applied[n] * applied[n]).sqrt();
    let energy = pairwise_sum_by(edges.len(), |q| {
        let d = phi[edges[q][0]] - phi[edges[q][1]];
        kappa[q] * (d * d)
    });
    let charge = pairwise_sum_by(strip.len(), |i| applied[strip[i]]);
    Ok(Capacitance {
        capacitance_f_per_m: energy,
        charge_capacitance_f_per_m: charge,
        energy_charge_relative_difference: (energy - charge).abs() / energy,
        relative_residual: residual_norm
            / if applied_norm > TINY {
                applied_norm
            } else {
                TINY
            },
        boundary,
        nodes: node_count,
        free_nodes: free.len(),
        potential: phi,
    })
}

/// Transverse node graph of one executed native plane.
#[derive(Clone, Debug, PartialEq)]
pub struct CrossSection {
    /// Non-PEC transverse E edges as compact node pairs.
    pub edges: Vec<[usize; 2]>,
    pub kappa: Vec<f64>,
    pub node_count: usize,
    pub strip: Vec<usize>,
    pub ground: Vec<usize>,
    pub outer: Vec<usize>,
    pub plane_m: f64,
    /// `[(u_low, u_high), (v_low, v_high)]` at the CPML start.
    pub box_m: [[f64; 2]; 2],
    pub scope: &'static str,
}

fn root(parent: &mut [usize], mut i: usize) -> usize {
    while parent[i] != i {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    i
}

/// Transverse node graph of a compiled native mesh at a primal node plane.
///
/// `layers[axis] = [left, right]` CPML cell counts (zero on a PEC face), as
/// `antenna._face_cpml_layers`. Edges are the stored transverse E states on
/// the plane inside the CPML start; `kappa = 1/(ie^2 l^2 dual_a)` is
/// eps*area/l per unit length from the native electric mass. PEC-flagged edges
/// join conductor nodes; the strip and ground are the PEC components nearest
/// the declared points.
pub fn native_cross_section(
    mesh: &PhysicalMesh,
    layers: [[usize; 2]; 3],
    propagation_axis: usize,
    plane_m: f64,
    strip_point_m: [f64; 3],
    ground_point_m: [f64; 3],
    tolerance_m: f64,
) -> Result<CrossSection, ObserverError> {
    check_mesh(mesh)?;
    let a = propagation_axis;
    if a >= 3 {
        return Err(ObserverError::InvalidAxes);
    }
    let (u, v) = ((a + 1) % 3, (a + 2) % 3);
    let axes = &mesh.axes;
    let dual_a = native_duals(&axes[a]);
    let mut plane_index = 0;
    for (i, x) in axes[a].iter().enumerate() {
        if (x - plane_m).abs() < (axes[a][plane_index] - plane_m).abs() {
            plane_index = i;
        }
    }
    if !((axes[a][plane_index] - plane_m).abs() <= tolerance_m) {
        return Err(ObserverError::NotNodePlane);
    }
    let (egeo, _) = native_geometry(mesh)?;
    let mut box_m = [[0.0; 2]; 2];
    for (k, axis) in [u, v].into_iter().enumerate() {
        let [left, right] = layers[axis];
        let n = axes[axis].len();
        if left >= n || right >= n {
            return Err(ObserverError::CpmlLayers);
        }
        box_m[k] = [axes[axis][left], axes[axis][n - 1 - right]];
    }
    let nv = axes[v].len();
    let mut rows = Vec::new();
    let mut edges_raw: Vec<[usize; 2]> = Vec::new();
    for t in 0..egeo.components.len() {
        let c = egeo.components[t];
        if !((c == u || c == v) && near(egeo.coordinates[t][a], plane_m, tolerance_m)) {
            continue;
        }
        let half = egeo.length[t] / 2.0;
        let mut lo = egeo.coordinates[t];
        let mut hi = lo;
        lo[c] -= half;
        hi[c] += half;
        let inside = [u, v].into_iter().enumerate().all(|(k, axis)| {
            lo[axis] >= box_m[k][0] - tolerance_m && hi[axis] <= box_m[k][1] + tolerance_m
        });
        if !inside {
            continue;
        }
        let index = |p: [f64; 3]| lookup(p[u], &axes[u]) * nv + lookup(p[v], &axes[v]);
        rows.push(t);
        edges_raw.push([index(lo), index(hi)]);
    }
    let kappa: Vec<f64> = rows
        .iter()
        .map(|&t| {
            1.0 / (mesh.ie[t]
                * mesh.ie[t]
                * (egeo.length[t] * egeo.length[t])
                * dual_a[plane_index])
        })
        .collect();
    let pec: Vec<bool> = rows.iter().map(|&t| mesh.pec[t] != 0).collect();
    let used = unique(&edges_raw.iter().flatten().copied().collect::<Vec<_>>());
    let compact: Vec<[usize; 2]> = edges_raw
        .iter()
        .map(|e| e.map(|n| used.binary_search(&n).expect("node in used")))
        .collect();
    let count = used.len();
    let mut parent: Vec<usize> = (0..count).collect();
    let mut conductor = vec![false; count];
    for (e, &is_pec) in compact.iter().zip(&pec) {
        if is_pec {
            conductor[e[0]] = true;
            conductor[e[1]] = true;
            let (ra, rb) = (root(&mut parent, e[0]), root(&mut parent, e[1]));
            if ra != rb {
                parent[ra.max(rb)] = ra.min(rb);
            }
        }
    }
    let labels: Vec<usize> = (0..count).map(|i| root(&mut parent, i)).collect();
    let coords: Vec<[f64; 2]> = used
        .iter()
        .map(|&n| [axes[u][n / nv], axes[v][n % nv]])
        .collect();
    let component = |point: [f64; 3]| -> Result<Vec<usize>, ObserverError> {
        let target = [point[u], point[v]];
        let mut nearest: Option<(usize, f64)> = None;
        for i in (0..count).filter(|&i| conductor[i]) {
            let (dx, dy) = (coords[i][0] - target[0], coords[i][1] - target[1]);
            let d = -0.0 + dx * dx + dy * dy;
            if nearest.is_none_or(|(_, best)| d < best) {
                nearest = Some((i, d));
            }
        }
        let (nearest, _) = nearest.ok_or(ObserverError::NoConductor)?;
        Ok((0..count)
            .filter(|&i| conductor[i] && labels[i] == labels[nearest])
            .collect())
    };
    let strip = component(strip_point_m)?;
    let ground = component(ground_point_m)?;
    if strip.iter().any(|s| ground.binary_search(s).is_ok()) {
        return Err(ObserverError::ConnectedStripGround);
    }
    let outer: Vec<usize> = (0..count)
        .filter(|&i| {
            (coords[i][0] - box_m[0][0]).abs() <= tolerance_m
                || (coords[i][0] - box_m[0][1]).abs() <= tolerance_m
                || (coords[i][1] - box_m[1][0]).abs() <= tolerance_m
                || (coords[i][1] - box_m[1][1]).abs() <= tolerance_m
        })
        .collect();
    if (0..count).any(|i| {
        conductor[i] && strip.binary_search(&i).is_err() && ground.binary_search(&i).is_err()
    }) {
        return Err(ObserverError::FloatingConductor);
    }
    let keep: Vec<usize> = (0..rows.len()).filter(|&q| !pec[q]).collect();
    Ok(CrossSection {
        edges: keep.iter().map(|&q| compact[q]).collect(),
        kappa: keep.iter().map(|&q| kappa[q]).collect(),
        node_count: count,
        strip,
        ground,
        outer,
        plane_m: axes[a][plane_index],
        box_m,
        scope: CROSS_SECTION_SCOPE,
    })
}

/// `Zc = gamma / (j omega C)` for `exp(+j omega t)`, lossless dielectric.
pub fn marks_williams(
    frequencies_hz: &[f64],
    gamma_per_m: &[C64],
    capacitance_f_per_m: f64,
) -> Result<Vec<C64>, ObserverError> {
    if frequencies_hz.len() != gamma_per_m.len() {
        return Err(ObserverError::PhasorAlignment);
    }
    Ok(frequencies_hz
        .iter()
        .zip(gamma_per_m)
        .map(|(&f, &g)| {
            np_cdiv(
                g,
                C64::new(0.0, core::f64::consts::TAU * f * capacitance_f_per_m),
            )
        })
        .collect())
}

/// Raw V/I phasors of one frequency, retained so consumers re-fit them.
#[derive(Clone, Debug, PartialEq)]
pub struct RetainedPlanes {
    pub voltage_positions_m: Vec<f64>,
    pub current_positions_m: Vec<f64>,
    pub voltages: Vec<Vec<C64>>,
    pub currents: Vec<Vec<C64>>,
}

/// Receipt consumed by `harp_calibration.attach_field_line_reference`.
#[derive(Clone, Debug, PartialEq)]
pub struct LineReferenceReceipt {
    pub frequencies_hz: Vec<f64>,
    pub gamma_per_m: Vec<C64>,
    pub zc_field_integral_ohm: Vec<C64>,
    pub zc_marks_williams_ohm: Vec<C64>,
    pub capacitance_neumann_f_per_m: f64,
    pub capacitance_dirichlet_f_per_m: f64,
    pub capacitance_bracket_relative: f64,
    pub field_vs_capacitance_max_relative: f64,
    pub max_voltage_fit_residual: f64,
    pub max_current_fit_residual: f64,
    pub consistency_tolerance: f64,
    pub residual_tolerance: f64,
    pub planes: Vec<RetainedPlanes>,
    pub identity: Value,
    pub passed: bool,
    pub reasons: Vec<String>,
}

fn pairs(values: &[C64]) -> Value {
    Value::Array(values.iter().map(|z| json!([z.re, z.im])).collect())
}

impl LineReferenceReceipt {
    /// The `metaclaw.harp-field-line-reference/1` JSON document.
    pub fn to_json(&self) -> Value {
        json!({
            "schema": SCHEMA,
            "implementation": IMPLEMENTATION,
            "frequencies_hz": self.frequencies_hz,
            "gamma_per_m": pairs(&self.gamma_per_m),
            "zc_field_integral_ohm": pairs(&self.zc_field_integral_ohm),
            "zc_marks_williams_ohm": pairs(&self.zc_marks_williams_ohm),
            "capacitance_neumann_f_per_m": self.capacitance_neumann_f_per_m,
            "capacitance_dirichlet_f_per_m": self.capacitance_dirichlet_f_per_m,
            "capacitance_bracket_relative": self.capacitance_bracket_relative,
            "field_vs_capacitance_max_relative": self.field_vs_capacitance_max_relative,
            "max_voltage_fit_residual": self.max_voltage_fit_residual,
            "max_current_fit_residual": self.max_current_fit_residual,
            "consistency_tolerance": self.consistency_tolerance,
            "residual_tolerance": self.residual_tolerance,
            "planes": self.planes.iter().map(|p| json!({
                "voltage_positions_m": p.voltage_positions_m,
                "current_positions_m": p.current_positions_m,
                "voltages": p.voltages.iter().map(|r| pairs(r)).collect::<Vec<_>>(),
                "currents": p.currents.iter().map(|r| pairs(r)).collect::<Vec<_>>(),
            })).collect::<Vec<_>>(),
            "identity": self.identity,
            "passed": self.passed,
            "reasons": self.reasons,
            "scope": RECEIPT_SCOPE,
        })
    }
}

/// Assemble the line-reference receipt.
///
/// Gates (declared observer defaults, not FIL-024 tolerances): V and I fit
/// residuals, the Neumann/Dirichlet capacitance bracket, and
/// `|Z_VI/Z_MW - 1|` using the Neumann C. Failure is retained with reasons.
/// Python defaults: `consistency_tolerance = 0.01`, `residual_tolerance = 1e-3`.
pub fn line_reference_receipt(
    frequencies_hz: &[f64],
    fits: &[LineFit],
    capacitance: &Capacitance,
    capacitance_bracket: &Capacitance,
    identity: Value,
    consistency_tolerance: f64,
    residual_tolerance: f64,
) -> Result<LineReferenceReceipt, ObserverError> {
    use super::numeric::format_g;
    if fits.len() != frequencies_hz.len() || fits.is_empty() {
        return Err(ObserverError::FitCount);
    }
    let gamma: Vec<C64> = fits.iter().map(|f| f.gamma_per_m).collect();
    let z_vi: Vec<C64> = fits.iter().map(|f| f.zc_ohm).collect();
    let c_n = capacitance.capacitance_f_per_m;
    let c_d = capacitance_bracket.capacitance_f_per_m;
    if capacitance.boundary != Boundary::Neumann
        || capacitance_bracket.boundary != Boundary::Dirichlet
    {
        return Err(ObserverError::CapacitanceBoundaries);
    }
    if !identity.is_object() {
        return Err(ObserverError::Identity);
    }
    let z_mw = marks_williams(frequencies_hz, &gamma, c_n)?;
    let agreement: Vec<f64> = z_vi
        .iter()
        .zip(&z_mw)
        .map(|(&a, &b)| {
            let r = np_cdiv(a, b);
            cabs(C64::new(r.re - 1.0, r.im - 0.0))
        })
        .collect();
    let agreement_max = np_max(&agreement).expect("nonempty");
    let bracket = (c_d - c_n) / c_n;
    let mut reasons = Vec::new();
    let worst_v = py_max(fits.iter().map(|f| f.voltage_fit_relative_residual)).expect("nonempty");
    let worst_i = py_max(fits.iter().map(|f| f.current_fit_relative_residual)).expect("nonempty");
    if worst_v > residual_tolerance || worst_i > residual_tolerance {
        let worst = if worst_i > worst_v { worst_i } else { worst_v };
        reasons.push(format!(
            "Uniform-line V/I fit residual {} exceeds {}",
            format_g(worst, 3),
            format_g(residual_tolerance, 6)
        ));
    }
    if bracket < -1e-12 {
        reasons.push(
            "Dirichlet capacitance is below the Neumann value; the bracket is invalid".into(),
        );
    } else if bracket > consistency_tolerance {
        reasons.push(format!(
            "Outer-boundary capacitance bracket {} exceeds {}",
            format_g(bracket, 3),
            format_g(consistency_tolerance, 6)
        ));
    }
    if agreement_max > consistency_tolerance {
        reasons.push(format!(
            "Field-integral and Marks-Williams Zc differ by {}",
            format_g(agreement_max, 3)
        ));
    }
    if capacitance.energy_charge_relative_difference > 1e-9
        || capacitance_bracket.energy_charge_relative_difference > 1e-9
    {
        reasons.push("Electrostatic energy/charge check failed".into());
    }
    Ok(LineReferenceReceipt {
        frequencies_hz: frequencies_hz.to_vec(),
        gamma_per_m: gamma,
        zc_field_integral_ohm: z_vi,
        zc_marks_williams_ohm: z_mw,
        capacitance_neumann_f_per_m: c_n,
        capacitance_dirichlet_f_per_m: c_d,
        capacitance_bracket_relative: bracket,
        field_vs_capacitance_max_relative: agreement_max,
        max_voltage_fit_residual: worst_v,
        max_current_fit_residual: worst_i,
        consistency_tolerance,
        residual_tolerance,
        planes: fits
            .iter()
            .map(|f| RetainedPlanes {
                voltage_positions_m: f.voltage_positions_m.clone(),
                current_positions_m: f.current_positions_m.clone(),
                voltages: f.voltages.clone(),
                currents: f.currents.clone(),
            })
            .collect(),
        identity,
        passed: reasons.is_empty(),
        reasons,
    })
}
