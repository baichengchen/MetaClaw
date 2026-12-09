//! Original whole_device_constraints: separate native field, Gauss and
//! continuity diagnostics for projected models, using the actual nonuniform
//! Yee cochains and the PEC node quotient. A residual is never labelled an
//! S-parameter error bound or physical convergence. Persisting the per-point
//! evidence is the caller's responsibility; this module writes no files.
use super::{
    family_law::{CoefficientLaw, NativeOperator, format_g},
    preparation::AffineCoefficients,
    reference::frequencies_checked,
    response::{AccuracyPolicy, Complex64, Limits as ResponseLimits, OnlineSession, ResponseError},
};
use crate::grid::Layout;
use serde_json::{Map, Value, json};
use std::time::Instant;

pub const SCHEMA: &str = "metaclaw.harp-whole-device-constraints/1";
pub const DEFAULT_WIDTHS: [f64; 3] = [10., 10.5, 12.];
pub const DEFAULT_FREQUENCIES: [f64; 3] = [4e9, 6e9, 8e9];
pub const OPERATOR_TOLERANCE: f64 = 2e-12;
const LIMIT_NAMES: [&str; 3] = [
    "magnetic_gauss_relative",
    "electric_continuity_relative",
    "full_harmonic_relative_to_drive",
];

/// Canonical CSR: sorted column indices, duplicates summed, exact zeros removed
/// (the scipy coo->csr + eliminate_zeros result).
#[derive(Clone, Debug, PartialEq)]
pub struct Csr {
    pub rows: usize,
    pub columns: usize,
    pub offsets: Vec<usize>,
    pub indices: Vec<usize>,
    pub values: Vec<f64>,
}

impl Csr {
    pub fn from_triplets(rows: usize, columns: usize, mut t: Vec<(usize, usize, f64)>) -> Self {
        t.sort_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)));
        let mut merged: Vec<(usize, usize, f64)> = Vec::with_capacity(t.len());
        for (r, c, v) in t {
            match merged.last_mut() {
                Some(last) if last.0 == r && last.1 == c => last.2 += v,
                _ => merged.push((r, c, v)),
            }
        }
        merged.retain(|e| e.2 != 0.);
        let mut offsets = vec![0; rows + 1];
        for e in &merged {
            offsets[e.0 + 1] += 1;
        }
        for i in 0..rows {
            offsets[i + 1] += offsets[i];
        }
        Self {
            rows,
            columns,
            offsets,
            indices: merged.iter().map(|e| e.1).collect(),
            values: merged.iter().map(|e| e.2).collect(),
        }
    }
    fn from_operator(op: &NativeOperator<'_>) -> Self {
        Self {
            rows: op.nh,
            columns: op.ne,
            offsets: op.curl_offsets.to_vec(),
            indices: op.curl_columns.to_vec(),
            values: op.curl_values.to_vec(),
        }
    }
    /// y = f(A) x in CSR row order, with `f` applied to each stored value.
    fn apply<T>(&self, x: &[T], absolute: bool) -> Vec<T>
    where
        T: Copy + Default + core::ops::AddAssign + core::ops::Mul<f64, Output = T>,
    {
        let mut y = vec![T::default(); self.rows];
        for (r, out) in y.iter_mut().enumerate() {
            for p in self.offsets[r]..self.offsets[r + 1] {
                let a = if absolute {
                    self.values[p].abs()
                } else {
                    self.values[p]
                };
                *out += x[self.indices[p]] * a;
            }
        }
        y
    }
    /// y = f(A)^T x.
    fn apply_transpose<T>(&self, x: &[T], absolute: bool) -> Vec<T>
    where
        T: Copy + Default + core::ops::AddAssign + core::ops::Mul<f64, Output = T>,
    {
        let mut y = vec![T::default(); self.columns];
        for (r, &xr) in x.iter().enumerate().take(self.rows) {
            for p in self.offsets[r]..self.offsets[r + 1] {
                let a = if absolute {
                    self.values[p].abs()
                } else {
                    self.values[p]
                };
                y[self.indices[p]] += xr * a;
            }
        }
        y
    }
    pub fn matvec(&self, x: &[f64]) -> Vec<f64> {
        self.apply(x, false)
    }
    pub fn transpose_matvec(&self, x: &[f64]) -> Vec<f64> {
        self.apply_transpose(x, false)
    }
}

/// Native grid topology: layout, nonuniform node axes and the E-edge PEC mask.
#[derive(Clone, Copy)]
pub struct MeshTopology<'a> {
    pub layout: &'a Layout,
    pub axes: [&'a [f64]; 3],
    pub pec: &'a [u8],
}

pub struct NativeDivergence {
    /// Node-control charge rows from E energy coordinates (coulomb for D_e M_e e).
    pub electric: Csr,
    /// Cell flux rows from H energy coordinates (weber for D_h M_h h).
    pub magnetic: Csr,
    pub electric_control_groups: Vec<usize>,
    pub electric_group_node_counts: Vec<usize>,
    pub magnetic_cell_indices: Vec<usize>,
    pub metadata: Value,
}

fn node_shape(mesh: &MeshTopology<'_>) -> [usize; 3] {
    [mesh.axes[0].len(), mesh.axes[1].len(), mesh.axes[2].len()]
}

fn ravel(g: [usize; 3], shape: [usize; 3]) -> usize {
    (g[0] * shape[1] + g[1]) * shape[2] + g[2]
}

fn unravel(index: usize, shape: [usize; 3]) -> [usize; 3] {
    [
        index / (shape[1] * shape[2]),
        (index / shape[2]) % shape[1],
        index % shape[2],
    ]
}

/// Original `_edge_nodes`: start node, end node and primal length of E edges.
fn edge_nodes(
    indices: &[usize],
    mesh: &MeshTopology<'_>,
) -> Result<(Vec<usize>, Vec<usize>, Vec<f64>), String> {
    let shape = node_shape(mesh);
    let mut starts = Vec::with_capacity(indices.len());
    let mut ends = Vec::with_capacity(indices.len());
    let mut lengths = Vec::with_capacity(indices.len());
    for &index in indices {
        let mut found = false;
        for c in 0..3 {
            let dims = mesh.layout.dims(true, c);
            let first = mesh.layout.offset(true, c);
            if index < first || index >= first + dims[0] * dims[1] * dims[2] {
                continue;
            }
            let mut g = unravel(index - first, dims);
            for (a, value) in g.iter_mut().enumerate() {
                if a != c {
                    *value += 1;
                }
            }
            starts.push(ravel(g, shape));
            lengths.push(mesh.axes[c][g[c] + 1] - mesh.axes[c][g[c]]);
            g[c] += 1;
            ends.push(ravel(g, shape));
            found = true;
            break;
        }
        if !found {
            return Err("Electric index outside the native layout".into());
        }
    }
    Ok((starts, ends, lengths))
}

fn find(parent: &mut [usize], mut i: usize) -> usize {
    while parent[i] != i {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    i
}

/// Original `native_divergence`: PEC-connected nodes (including the implicit
/// outer tangential-E boundary) share one control, retaining conductor net
/// charge. M(w) is applied separately so material changes use D/B fields.
pub fn native_divergence(
    mesh: MeshTopology<'_>,
    electric_indices: &[usize],
    magnetic_indices: &[usize],
    reference_electric_mass: &[f64],
    reference_magnetic_sh: &[f64],
) -> Result<NativeDivergence, String> {
    let layout = mesh.layout;
    layout.validate().map_err(|_| "Invalid native layout")?;
    let ne_mesh = layout.count(true);
    let nh_mesh = layout.count(false);
    for a in 0..3 {
        if mesh.axes[a].len() != layout.v[a] as usize + 1 {
            return Err("Native axes disagree with layout".into());
        }
    }
    if mesh.pec.len() != ne_mesh
        || electric_indices.iter().any(|&e| e >= ne_mesh)
        || magnetic_indices.iter().any(|&h| h >= nh_mesh)
        || reference_electric_mass.len() != electric_indices.len()
        || reference_magnetic_sh.len() != magnetic_indices.len()
    {
        return Err("Native divergence maps disagree with the layout".into());
    }
    if electric_indices.iter().any(|&e| mesh.pec[e] != 0) {
        return Err("Projected electric map contains a PEC-constrained degree of freedom".into());
    }
    let shape = node_shape(&mesh);
    let node_count = shape[0] * shape[1] * shape[2];
    let pec: Vec<usize> = (0..ne_mesh).filter(|&e| mesh.pec[e] != 0).collect();
    let (ps, pe, _) = edge_nodes(&pec, &mesh)?;
    let mut outer = Vec::new();
    for i in 0..shape[0] {
        for j in 0..shape[1] {
            for k in 0..shape[2] {
                if i == 0
                    || j == 0
                    || k == 0
                    || i + 1 == shape[0]
                    || j + 1 == shape[1]
                    || k + 1 == shape[2]
                {
                    outer.push(ravel([i, j, k], shape));
                }
            }
        }
    }
    let mut parent: Vec<usize> = (0..node_count).collect();
    let union = |a: usize, b: usize, parent: &mut Vec<usize>| {
        let (ra, rb) = (find(parent, a), find(parent, b));
        if ra != rb {
            parent[ra.max(rb)] = ra.min(rb);
        }
    };
    for (&a, &b) in ps.iter().zip(&pe) {
        union(a, b, &mut parent);
    }
    for &node in outer.iter().skip(1) {
        union(outer[0], node, &mut parent);
    }
    // scipy connected_components labels components in order of first node.
    let mut label_of_root = vec![usize::MAX; node_count];
    let mut groups = vec![0; node_count];
    let mut labels = 0;
    for node in 0..node_count {
        let root = find(&mut parent, node);
        if label_of_root[root] == usize::MAX {
            label_of_root[root] = labels;
            labels += 1;
        }
        groups[node] = label_of_root[root];
    }
    let (start, end, length) = edge_nodes(electric_indices, &mesh)?;
    let mut active: Vec<usize> = start.iter().chain(&end).map(|&n| groups[n]).collect();
    active.sort_unstable();
    active.dedup();
    let position = |g: usize| active.binary_search(&g).unwrap();
    let mut triplets = Vec::with_capacity(2 * electric_indices.len());
    for column in 0..electric_indices.len() {
        let scale = reference_electric_mass[column].sqrt() / length[column];
        triplets.push((position(groups[start[column]]), column, scale));
        triplets.push((position(groups[end[column]]), column, -scale));
    }
    let electric = Csr::from_triplets(active.len(), electric_indices.len(), triplets);
    let mut node_counts = vec![0usize; labels];
    for &g in &groups {
        node_counts[g] += 1;
    }
    let group_counts: Vec<usize> = active.iter().map(|&g| node_counts[g]).collect();
    let mut conductor: Vec<usize> = ps
        .iter()
        .chain(&pe)
        .chain(&outer)
        .map(|&n| groups[n])
        .collect();
    conductor.sort_unstable();
    conductor.dedup();
    let counts = [
        layout.v[0] as usize,
        layout.v[1] as usize,
        layout.v[2] as usize,
    ];
    let mut cell_triplets = Vec::with_capacity(2 * magnetic_indices.len());
    for c in 0..3 {
        let dims = layout.dims(false, c);
        let first = layout.offset(false, c);
        for (local, &index) in magnetic_indices.iter().enumerate() {
            if index < first || index >= first + dims[0] * dims[1] * dims[2] {
                continue;
            }
            let grid = unravel(index - first, dims);
            let mut area = 1.;
            for a in 0..3 {
                if a != c {
                    area *= mesh.axes[a][grid[a] + 1] - mesh.axes[a][grid[a]];
                }
            }
            let scale = area / reference_magnetic_sh[local];
            for (shift, sign) in [(-1isize, 1.), (0, -1.)] {
                let cell = grid[c] as isize + shift;
                if cell < 0 || cell >= counts[c] as isize {
                    continue;
                }
                let mut cells = grid;
                cells[c] = cell as usize;
                cell_triplets.push((ravel(cells, counts), local, sign * scale));
            }
        }
    }
    let mut active_cells: Vec<usize> = cell_triplets.iter().map(|t| t.0).collect();
    active_cells.sort_unstable();
    active_cells.dedup();
    for t in &mut cell_triplets {
        t.0 = active_cells.binary_search(&t.0).unwrap();
    }
    let magnetic = Csr::from_triplets(active_cells.len(), magnetic_indices.len(), cell_triplets);
    let merged = active
        .iter()
        .filter(|g| conductor.binary_search(g).is_ok())
        .count();
    let metadata = json!({"schema":SCHEMA,"native_nodes":node_count,"electric_control_count":active.len(),
        "merged_pec_control_count":merged,"magnetic_cell_count":active_cells.len(),
        "electric_units":"coulomb for D_e M_e e","magnetic_units":"weber for D_h M_h h",
        "electric_pec_policy":"nodes connected by actual constrained PEC edges share a control; retain conductor net charge",
        "outer_pec_policy":"implicit outer tangential-E constraints included in node equivalence",
        "source_sign":"M zdot=Jz-Rz+b I; +bI is field-current injection; physical impressed J is its negative"});
    Ok(NativeDivergence {
        electric,
        magnetic,
        electric_control_groups: active,
        electric_group_node_counts: group_counts,
        magnetic_cell_indices: active_cells,
        metadata,
    })
}

fn norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}
fn cnorm(v: &[Complex64]) -> f64 {
    v.iter()
        .map(|z| z.re * z.re + z.im * z.im)
        .sum::<f64>()
        .sqrt()
}
fn relative(value: f64, scale: f64) -> f64 {
    value / scale.max(f64::MIN_POSITIVE)
}

/// Deterministic probe vectors (SplitMix64 + Box-Muller). The original seeds
/// NumPy's PCG64 generator with 61106; that exact sequence is not reproduced,
/// so callers needing identical probes pass them to `operator_identities`.
pub fn probe_vector(seed: u64, count: usize) -> Vec<f64> {
    let mut state = seed;
    let mut next = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    };
    (0..count)
        .map(|_| {
            let u = 1. - next();
            let v = next();
            (-2. * u.ln()).sqrt() * (core::f64::consts::TAU * v).cos()
        })
        .collect()
}

/// Original `operator_identities` with explicit probes e (ne), h (nh) and phi
/// (electric controls), scaled by absolute path sums.
pub fn operator_identities(
    op: &NativeOperator<'_>,
    divergence: &NativeDivergence,
    e: &[f64],
    h: &[f64],
    phi: &[f64],
) -> Result<Value, String> {
    op.validate()?;
    let (de, dh) = (&divergence.electric, &divergence.magnetic);
    if e.len() != op.ne
        || h.len() != op.nh
        || phi.len() != de.rows
        || de.columns != op.ne
        || dh.columns != op.nh
    {
        return Err("Operator identity probe dimensions disagree".into());
    }
    let c = Csr::from_operator(op);
    let abs = |v: &[f64]| v.iter().map(|x| x.abs()).collect::<Vec<_>>();
    let magnetic = relative(
        norm(&dh.apply(&c.apply(e, false), false)),
        norm(&dh.apply(&c.apply(&abs(e), true), true)),
    );
    let electric = relative(
        norm(&de.apply(&c.apply_transpose(h, false), false)),
        norm(&de.apply(&c.apply_transpose(&abs(h), true), true)),
    );
    let gradient = relative(
        norm(&c.apply(&de.apply_transpose(phi, false), false)),
        norm(&c.apply(&de.apply_transpose(&abs(phi), true), true)),
    );
    let source = de.matvec(&op.terminal[..op.ne]);
    let status = if magnetic.max(electric).max(gradient) <= OPERATOR_TOLERANCE {
        "pass"
    } else {
        "fail"
    };
    Ok(json!({"magnetic_divergence_of_curl_relative":magnetic,
        "electric_divergence_of_curl_relative":electric,
        "native_curl_of_pec_compatible_gradient_relative":gradient,
        "source_global_net_current_per_amp":source.iter().sum::<f64>(),
        "source_positive_terminal_current_per_amp":source.iter().filter(|x| **x > 0.).sum::<f64>(),
        "source_negative_terminal_current_per_amp":source.iter().filter(|x| **x < 0.).sum::<f64>(),
        "tolerance":OPERATOR_TOLERANCE,"status":status,
        "scope":"operator identities only; no field approximation or physical convergence claim"}))
}

/// Native data bound to one projected model for the field audit.
pub struct AuditInputs<'a> {
    pub model: &'a AffineCoefficients,
    /// The projected model's metadata (electric_rank, magnetic_rank,
    /// parameter_law.compatibility).
    pub model_metadata: &'a Value,
    /// The native family's metadata (compatibility).
    pub family_metadata: &'a Value,
    pub family_id: &'a str,
    pub op: NativeOperator<'a>,
    pub law: &'a dyn CoefficientLaw,
    pub mesh: MeshTopology<'a>,
    pub electric_indices: &'a [usize],
    pub magnetic_indices: &'a [usize],
    pub reference_electric_mass: &'a [f64],
    pub reference_magnetic_sh: &'a [f64],
    /// Row-major ne x re and nh x rh projection bases.
    pub electric_basis: &'a [f64],
    pub magnetic_basis: &'a [f64],
}

pub struct AuditOptions<'a> {
    pub widths_mm: &'a [f64],
    pub frequencies_hz: &'a [f64],
    /// Prospectively frozen indicator thresholds, not output error bounds.
    pub relative_limits: &'a [(&'a str, f64)],
    pub seconds: f64,
    pub host_bytes: usize,
    pub storage_bytes: usize,
    pub row_chunk: usize,
    /// Explicit (e, h, phi) identity probes; None uses `probe_vector`.
    pub probes: Option<(&'a [f64], &'a [f64], &'a [f64])>,
}
impl Default for AuditOptions<'static> {
    fn default() -> Self {
        Self {
            widths_mm: &DEFAULT_WIDTHS,
            frequencies_hz: &DEFAULT_FREQUENCIES,
            relative_limits: &[],
            seconds: 60.,
            host_bytes: 8 << 30,
            storage_bytes: 2 << 30,
            row_chunk: 8192,
            probes: None,
        }
    }
}

/// The arrays the original saves per point (the caller persists them).
pub struct FieldEvidence {
    pub width_mm: f64,
    pub frequency_hz: f64,
    pub evidence_file: String,
    pub displacement_charge_c: Vec<Complex64>,
    pub continuity_charge_c: Vec<Complex64>,
    pub magnetic_flux_divergence_wb: Vec<Complex64>,
    pub reduced_state: Vec<Complex64>,
    pub s11: Complex64,
    pub zin: Option<Complex64>,
}

pub struct Audit {
    pub record: Value,
    pub divergence: NativeDivergence,
    pub evidence: Vec<FieldEvidence>,
}

/// Failure receipt retained with the original status/error fields.
pub struct AuditFailure {
    pub record: Value,
    pub error: String,
}

fn basis_apply(basis: &[f64], rows: usize, k: usize, state: &[Complex64]) -> Vec<Complex64> {
    (0..rows)
        .map(|r| {
            let row = &basis[r * k..(r + 1) * k];
            let re: f64 = row.iter().zip(state).map(|(a, q)| a * q.re).sum();
            let im: f64 = row.iter().zip(state).map(|(a, q)| a * q.im).sum();
            Complex64::new(re, im)
        })
        .collect()
}

fn basis_transpose(basis: &[f64], rows: usize, k: usize, value: &[Complex64]) -> Vec<Complex64> {
    let mut out = vec![Complex64::new(0., 0.); k];
    for r in 0..rows {
        for j in 0..k {
            out[j].re += basis[r * k + j] * value[r].re;
            out[j].im += basis[r * k + j] * value[r].im;
        }
    }
    out
}

/// Original `audit_constraints`, without file persistence. Every failure is
/// returned with its receipt. Limits are indicator thresholds, not bounds.
pub fn audit_constraints(
    inputs: &AuditInputs<'_>,
    options: &AuditOptions<'_>,
    mut cancel: impl FnMut() -> bool,
) -> Result<Audit, AuditFailure> {
    let started = Instant::now();
    let limits: Map<String, Value> = options
        .relative_limits
        .iter()
        .map(|(k, v)| (k.to_string(), json!(v)))
        .collect();
    let mut record = json!({"schema":SCHEMA,"status":"running","family_id":inputs.model.family_id(),
        "widths_mm":options.widths_mm,"frequencies_hz":options.frequencies_hz,
        "relative_limits":limits,"rows":[],"physical_convergence":"unqualified",
        "pointwise_output_error_certificate":"unavailable",
        "electrical_charge_reference":"derived from native continuity, not an independent measured charge field",
        "ordinary_online_query":false,"full_grid_update_calls":0,"operational_reference_solves":0,
        "reconstructed_field_vectors":0});
    let mut evidence = Vec::new();
    let mut divergence_out = None;
    let result = audit_body(
        inputs,
        options,
        &mut record,
        &mut evidence,
        &mut divergence_out,
        started,
        &mut cancel,
    );
    match result {
        Ok(()) => Ok(Audit {
            record,
            divergence: divergence_out.expect("divergence is prepared before rows"),
            evidence,
        }),
        Err(error) => {
            let o = record.as_object_mut().unwrap();
            o.insert(
                "status".into(),
                json!(if error == "cancelled" {
                    "cancelled"
                } else {
                    "failed"
                }),
            );
            o.insert("error".into(), json!(error));
            o.insert("elapsed_s".into(), json!(started.elapsed().as_secs_f64()));
            Err(AuditFailure { record, error })
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn audit_body(
    inputs: &AuditInputs<'_>,
    options: &AuditOptions<'_>,
    record: &mut Value,
    evidence: &mut Vec<FieldEvidence>,
    divergence_out: &mut Option<NativeDivergence>,
    started: Instant,
    cancel: &mut dyn FnMut() -> bool,
) -> Result<(), String> {
    let seconds = options.seconds;
    let check = |cancel: &mut dyn FnMut() -> bool| -> Result<(), String> {
        if cancel() {
            return Err("cancelled".into());
        }
        if started.elapsed().as_secs_f64() > seconds {
            return Err("Native constraint audit exceeded declared offline deadline".into());
        }
        Ok(())
    };
    if !options.seconds.is_finite()
        || options.seconds <= 0.
        || options.host_bytes == 0
        || options.storage_bytes == 0
        || options.row_chunk == 0
    {
        return Err("Invalid offline constraint audit budget".into());
    }
    let model = inputs.model;
    if model.family_id() != inputs.family_id {
        return Err("Constraint audit requires the exact current model and native family".into());
    }
    let expected = &inputs.model_metadata["parameter_law"]["compatibility"];
    if *expected != inputs.family_metadata["compatibility"] {
        return Err("Constraint audit native coefficient/coordinate binding differs".into());
    }
    let op = &inputs.op;
    op.validate()?;
    let (ne, nh) = (op.ne, op.nh);
    let re = inputs.model_metadata["electric_rank"]
        .as_u64()
        .map(|v| v as usize);
    let rh = inputs.model_metadata["magnetic_rank"]
        .as_u64()
        .map(|v| v as usize);
    let (Some(re), Some(rh)) = (re, rh) else {
        return Err(
            "Constraint audit basis shape differs from the current native projection".into(),
        );
    };
    if ne.checked_mul(re) != Some(inputs.electric_basis.len())
        || nh.checked_mul(rh) != Some(inputs.magnetic_basis.len())
        || re + rh != model.rank()
        || inputs.electric_indices.len() != ne
        || inputs.magnetic_indices.len() != nh
    {
        return Err(
            "Constraint audit basis shape differs from the current native projection".into(),
        );
    }
    let widths = options.widths_mm;
    let f = options.frequencies_hz;
    frequencies_checked(f)?;
    if widths.is_empty() || widths.iter().any(|w| !w.is_finite()) {
        return Err("Constraint audit requires finite prepared widths".into());
    }
    let unique = |v: &[f64]| (0..v.len()).all(|i| !v[..i].contains(&v[i]));
    if !unique(widths) || !unique(f) {
        return Err("Constraint audit requires unique widths and frequencies".into());
    }
    let dimension = ne + nh;
    let estimate =
        8 * (inputs.electric_basis.len() + inputs.magnetic_basis.len()) + 512 * dimension;
    if estimate > options.host_bytes {
        return Err("Native field-constraint diagnostic exceeds its host-memory admission".into());
    }
    check(cancel)?;
    let divergence = native_divergence(
        inputs.mesh,
        inputs.electric_indices,
        inputs.magnetic_indices,
        inputs.reference_electric_mass,
        inputs.reference_magnetic_sh,
    )?;
    let storage = widths.len()
        * f.len()
        * 16
        * (2 * divergence.electric.rows + divergence.magnetic.rows + model.rank());
    if storage + (1 << 20) > options.storage_bytes {
        return Err(
            "Native charge/flux evidence exceeds its separate offline storage budget".into(),
        );
    }
    let generated;
    let (pe, ph, pphi) = match options.probes {
        Some(p) => p,
        None => {
            generated = (
                probe_vector(61106, ne),
                probe_vector(61107, nh),
                probe_vector(61108, divergence.electric.rows),
            );
            (&generated.0[..], &generated.1[..], &generated.2[..])
        }
    };
    let identities = operator_identities(op, &divergence, pe, ph, pphi)?;
    {
        let o = record.as_object_mut().unwrap();
        o.insert("memory_admission_bytes".into(), json!(estimate));
        o.insert("storage_admission_bytes".into(), json!(storage + (1 << 20)));
        o.insert("divergence".into(), divergence.metadata.clone());
        o.insert("operator_identities".into(), identities.clone());
    }
    if identities["status"] != "pass" {
        return Err("Actual native curl/divergence/PEC identities failed".into());
    }
    for (name, value) in options.relative_limits {
        if !LIMIT_NAMES.contains(name) || !value.is_finite() || *value < 0. {
            return Err("Unknown or invalid frozen field-indicator limit".into());
        }
    }
    let mut session = OnlineSession::new(model, ResponseLimits::default())
        .map_err(|e| format!("Reduced session admission failed: {e:?}"))?;
    let (de, dh) = (&divergence.electric, &divergence.magnetic);
    let c = Csr::from_operator(op);
    let b = op.terminal;
    let z0 = op.z0;
    let mut mass = vec![0.; dimension];
    let mut loss = vec![0.; dimension];
    let electric_position: std::collections::HashMap<usize, usize> = inputs
        .electric_indices
        .iter()
        .enumerate()
        .map(|(i, &e)| (e, i))
        .collect();
    let drive: Vec<f64> = b.iter().map(|x| x / z0).collect();
    let model_drive: Vec<f64> = model.terminal().iter().map(|x| x / model.z0()).collect();
    let (ve, vh) = (inputs.electric_basis, inputs.magnetic_basis);
    let mut rows = Vec::new();
    let mut vectors = 0usize;
    for &width in widths {
        check(cancel)?;
        inputs.law.coefficients_into(width, &mut mass, &mut loss)?;
        let spectrum = session
            .evaluate(
                model.family_id(),
                width,
                f,
                AccuracyPolicy::Diagnostic,
                true,
                &mut *cancel,
            )
            .map_err(|e| match e {
                ResponseError::Cancelled => "cancelled".to_string(),
                e => format!("Reduced response rejected: {e:?}"),
            })?;
        let states = spectrum.reduced_states.as_ref().unwrap();
        for (index, &frequency) in f.iter().enumerate() {
            check(cancel)?;
            let q: Vec<Complex64> = (0..model.rank())
                .map(|i| states[i * f.len() + index])
                .collect();
            let mut z = basis_apply(ve, ne, re, &q[..re]);
            z.extend(basis_apply(vh, nh, rh, &q[re..]));
            vectors += 1;
            let voltage = z
                .iter()
                .zip(b)
                .fold(Complex64::new(0., 0.), |a, (z, &bb)| a + *z * bb);
            let current = (Complex64::new(1., 0.) - voltage) / z0;
            let omega = core::f64::consts::TAU * frequency;
            let iomega = Complex64::new(0., omega);
            let displacement: Vec<Complex64> = z.iter().zip(&mass).map(|(z, m)| *z * *m).collect();
            let conduction: Vec<Complex64> = z.iter().zip(&loss).map(|(z, r)| *z * *r).collect();
            let mut coupling = c.apply_transpose(&z[ne..], false);
            coupling.extend(c.apply(&z[..ne], false).into_iter().map(|v| -v));
            let injection: Vec<Complex64> = b.iter().map(|&bb| current * bb).collect();
            let residual: Vec<Complex64> = (0..dimension)
                .map(|i| iomega * displacement[i] - coupling[i] + conduction[i] - injection[i])
                .collect();
            let charge = de.apply(&displacement[..ne], false);
            let conductive = de.apply(&conduction[..ne], false);
            let injected = de.apply(&injection[..ne], false);
            let charge_continuity: Vec<Complex64> = injected
                .iter()
                .zip(&conductive)
                .map(|(a, b)| (*a - *b) / iomega)
                .collect();
            let continuity: Vec<Complex64> = (0..charge.len())
                .map(|i| iomega * charge[i] + conductive[i] - injected[i])
                .collect();
            let flux = dh.apply(&displacement[ne..], false);
            let flux_abs: Vec<f64> = displacement[ne..].iter().map(|z| z.norm()).collect();
            let b_scale = dh.apply(&flux_abs, true);
            let e_scale: Vec<f64> = (0..charge.len())
                .map(|i| (iomega * charge[i]).norm() + conductive[i].norm() + injected[i].norm())
                .collect();
            let mut pec_max = 0f64;
            for (edge, &p) in inputs.mesh.pec.iter().enumerate() {
                if p != 0 {
                    if let Some(&i) = electric_position.get(&edge) {
                        let v = z[i] / inputs.reference_electric_mass[i].sqrt();
                        pec_max = pec_max.max(v.norm());
                    }
                }
            }
            let defect: Vec<Complex64> = charge
                .iter()
                .zip(&charge_continuity)
                .map(|(a, b)| *a - *b)
                .collect();
            let omega_displacement: Vec<Complex64> =
                displacement.iter().map(|d| *d * omega).collect();
            let mut galerkin = basis_transpose(ve, ne, re, &residual[..ne]);
            galerkin.extend(basis_transpose(vh, nh, rh, &residual[ne..]));
            let mut row = json!({"width_mm":width,"frequency_hz":frequency,
                "pec_electric_max_abs_v_per_m":pec_max,
                "pec_check_scope":"structural free-state mapping; no claim of normal-E clamping",
                "port_voltage_reconstruction_error":(voltage-spectrum.voltage[index]).norm(),
                "electric_charge_norm_c":cnorm(&charge),"continuity_charge_norm_c":cnorm(&charge_continuity),
                "electric_gauss_charge_defect_c":cnorm(&defect),
                "electric_continuity_defect_a":cnorm(&continuity),
                "electric_continuity_relative":relative(cnorm(&continuity),norm(&e_scale)),
                "magnetic_gauss_flux_defect_wb":cnorm(&flux),
                "magnetic_gauss_relative":relative(cnorm(&flux),norm(&b_scale)),
                "full_harmonic_residual_sqrt_j_per_s":cnorm(&residual),
                "full_harmonic_relative_to_drive":relative(cnorm(&residual),norm(&drive)),
                "full_harmonic_backward_relative":relative(cnorm(&residual),
                    cnorm(&omega_displacement)+cnorm(&coupling)+cnorm(&conduction)+cnorm(&injection)),
                "finite_port_current_a_real":current.re,"finite_port_current_a_imag":current.im,
                "galerkin_residual_relative_to_drive":relative(cnorm(&galerkin),norm(&model_drive))});
            if row
                .as_object()
                .unwrap()
                .values()
                .any(|v| v.is_number() && !v.as_f64().is_some_and(f64::is_finite))
                || [voltage, current]
                    .iter()
                    .any(|z| !z.re.is_finite() || !z.im.is_finite())
            {
                return Err("Nonfinite native reconstructed-field diagnostic".into());
            }
            let mut failures: Vec<String> = options
                .relative_limits
                .iter()
                .filter(|(name, limit)| row[*name].as_f64().unwrap() > *limit)
                .map(|(name, _)| name.to_string())
                .collect();
            if pec_max != 0. {
                failures.push("PEC tangential electric constraint".into());
            }
            let file = format!(
                "width-{}-frequency-{}.npz",
                format_g(width, 12),
                format_g(frequency, 12)
            );
            {
                let o = row.as_object_mut().unwrap();
                o.insert(
                    "status".into(),
                    json!(if failures.is_empty() {
                        "measured_unqualified"
                    } else {
                        "diagnostic_fail"
                    }),
                );
                o.insert("failed_checks".into(), json!(failures));
                o.insert("evidence_file".into(), json!(file));
            }
            evidence.push(FieldEvidence {
                width_mm: width,
                frequency_hz: frequency,
                evidence_file: file,
                displacement_charge_c: charge,
                continuity_charge_c: charge_continuity,
                magnetic_flux_divergence_wb: flux,
                reduced_state: q,
                s11: spectrum.s11[index],
                zin: spectrum.impedance[index],
            });
            rows.push(row);
            let o = record.as_object_mut().unwrap();
            o.insert("rows".into(), json!(rows));
            o.insert("reconstructed_field_vectors".into(), json!(vectors));
            o.insert("elapsed_s".into(), json!(started.elapsed().as_secs_f64()));
            o.insert(
                "fresh_solve_count".into(),
                json!(session.fresh_solve_count()),
            );
            check(cancel)?;
        }
    }
    let failed = rows
        .iter()
        .any(|r| r["failed_checks"].as_array().is_some_and(|a| !a.is_empty()));
    let o = record.as_object_mut().unwrap();
    o.insert(
        "status".into(),
        json!(if failed {
            "diagnostic_fail"
        } else {
            "measured_unqualified"
        }),
    );
    o.insert("elapsed_s".into(), json!(started.elapsed().as_secs_f64()));
    *divergence_out = Some(divergence);
    Ok(())
}
