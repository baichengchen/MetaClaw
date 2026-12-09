//! Frozen geometry-edit sequence and exact local-operator factor reuse
//! (`geometry_reuse.py` numerical core and the `cache.py` local factor cache).
//!
//! A generated lossy-strip coupon: axis-aligned conducting boxes are volume
//! averaged onto uniform Yee electric dual cells with an illustrative 0.2 S/m
//! material (not copper, not an RFIC stack). The caller supplies the compiled
//! base mesh fields (the `build_mesh` owner is separate); YAML/NPZ campaign
//! files, timing and the full-domain direct propagation are not reproduced.
//! Extracted-descriptor trajectories are independent diagnostics, not the
//! full domain's coupled dynamics.
use super::closed_pec::{Csr, geometry_local_descriptor};
use super::dense::{Dense, LocalError, LocalResult};
use super::descriptor::{LocalDescriptor, PreparedLocalStep};
use serde_json::{Value, json};

pub const PITCH_M: f64 = 1e-4;
pub const SHAPE: [usize; 3] = [8, 6, 6];
pub const TEST_CONDUCTIVITY_S_M: f64 = 0.2;
pub const EPSILON_R: f64 = 4.;
pub const EPS0: f64 = 8.8541878128e-12;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConductorBox {
    pub name: String,
    pub lower_pitch: [usize; 3],
    pub upper_pitch: [usize; 3],
}
impl ConductorBox {
    pub fn new(name: &str, lower: [usize; 3], upper: [usize; 3]) -> LocalResult<Self> {
        if name.is_empty() || (0..3).any(|a| !(lower[a] < upper[a] && upper[a] <= SHAPE[a])) {
            return Err(LocalError::Value(
                "box violates predeclared integral pitch/domain bounds",
            ));
        }
        Ok(Self {
            name: name.into(),
            lower_pitch: lower,
            upper_pitch: upper,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GeometryCandidate {
    pub identity: String,
    pub edit_class: String,
    pub conductors: Vec<ConductorBox>,
}
impl GeometryCandidate {
    pub fn record(&self) -> Value {
        json!({"id": self.identity, "edit_class": self.edit_class,
               "conductors": self.conductors.iter().map(|b| json!({
                   "name": b.name, "lower_pitch": b.lower_pitch, "upper_pitch": b.upper_pitch}))
                   .collect::<Vec<_>>()})
    }
}

type Edit = (
    &'static str,
    &'static str,
    &'static [(usize, [usize; 3], [usize; 3])],
);

/// Baseline plus 12 distinct predetermined dimension edits.
pub fn frozen_geometry_sequence() -> Vec<GeometryCandidate> {
    let seed = [
        ("input_strip", [1, 1, 4], [3, 2, 5]),
        ("output_strip", [5, 3, 4], [7, 4, 5]),
        ("shared_return", [1, 1, 1], [7, 5, 2]),
    ];
    let edits: [Edit; 12] = [
        ("input_wider", "input_region", &[(0, [1, 1, 4], [3, 3, 5])]),
        ("input_longer", "input_region", &[(0, [1, 1, 4], [4, 2, 5])]),
        (
            "input_shorter",
            "input_region",
            &[(0, [1, 1, 4], [2, 2, 5])],
        ),
        (
            "output_wider",
            "output_region",
            &[(1, [5, 2, 4], [7, 4, 5])],
        ),
        (
            "output_longer",
            "output_region",
            &[(1, [4, 3, 4], [7, 4, 5])],
        ),
        (
            "output_shorter",
            "output_region",
            &[(1, [6, 3, 4], [7, 4, 5])],
        ),
        (
            "joint_wider",
            "joint_change",
            &[(0, [1, 1, 4], [3, 3, 5]), (1, [5, 2, 4], [7, 4, 5])],
        ),
        (
            "joint_longer",
            "joint_change",
            &[(0, [1, 1, 4], [4, 2, 5]), (1, [4, 3, 4], [7, 4, 5])],
        ),
        (
            "joint_shorter",
            "joint_change",
            &[(0, [1, 1, 4], [2, 2, 5]), (1, [6, 3, 4], [7, 4, 5])],
        ),
        (
            "return_narrower",
            "broader_invalidation",
            &[(2, [1, 2, 1], [7, 5, 2])],
        ),
        (
            "return_shorter",
            "broader_invalidation",
            &[(2, [2, 1, 1], [6, 5, 2])],
        ),
        (
            "return_thicker",
            "broader_invalidation",
            &[(2, [1, 1, 1], [7, 5, 3])],
        ),
    ];
    let boxes = |changes: &[(usize, [usize; 3], [usize; 3])]| {
        seed.iter()
            .enumerate()
            .map(|(i, (name, lo, hi))| {
                let (lo, hi) = changes
                    .iter()
                    .find(|c| c.0 == i)
                    .map_or((*lo, *hi), |c| (c.1, c.2));
                ConductorBox::new(name, lo, hi).expect("frozen box")
            })
            .collect()
    };
    let mut out = vec![GeometryCandidate {
        identity: "baseline".into(),
        edit_class: "baseline".into(),
        conductors: boxes(&[]),
    }];
    for (identity, kind, changes) in edits {
        out.push(GeometryCandidate {
            identity: identity.into(),
            edit_class: kind.into(),
            conductors: boxes(changes),
        });
    }
    out
}

/// Electric coordinates/components of the base coupon mesh (`build_mesh`).
pub struct CouponBase<'a> {
    /// Row-major `(ne, 3)` electric sample coordinates in metres.
    pub electric_coordinates_m: &'a [f64],
    pub electric_components: &'a [u8],
}

pub struct CompiledCoupon {
    pub loss_rate: Vec<f64>,
    pub input: Vec<usize>,
    pub output: Vec<usize>,
    /// Row-major `(ne, 2)` prescribed-current positions.
    pub sources: Vec<f64>,
}

/// Volume-averaged conductor loss, frozen regions and source positions
/// (`compile_coupon`, given the base mesh).
pub fn compile_coupon(
    base: &CouponBase<'_>,
    candidate: &GeometryCandidate,
) -> LocalResult<CompiledCoupon> {
    let ne = base.electric_components.len();
    if base.electric_coordinates_m.len() != 3 * ne {
        return Err(LocalError::Value(
            "coupon coordinates disagree with components",
        ));
    }
    let xyz = |i: usize, a: usize| base.electric_coordinates_m[3 * i + a];
    let mut fractions = vec![0f64; ne];
    for b in &candidate.conductors {
        for (i, fraction) in fractions.iter_mut().enumerate() {
            let mut product = 1f64;
            for a in 0..3 {
                let low = xyz(i, a) - PITCH_M / 2.;
                let high = xyz(i, a) + PITCH_M / 2.;
                let side = 0f64.max(
                    high.min(b.upper_pitch[a] as f64 * PITCH_M)
                        - low.max(b.lower_pitch[a] as f64 * PITCH_M),
                );
                product = if a == 0 { side } else { product * side };
            }
            *fraction += product / PITCH_M.powf(3.);
        }
    }
    if fractions.iter().any(|f| *f > 1. + 1e-12) {
        return Err(LocalError::Value(
            "conductors overlap; coupon topology must be reviewed",
        ));
    }
    let loss_rate = fractions
        .iter()
        .map(|f| f * TEST_CONDUCTIVITY_S_M / (EPS0 * EPSILON_R))
        .collect();
    let scaled = |i: usize, a: usize| xyz(i, a) / PITCH_M;
    let inside = |i: usize, bounds: [(f64, f64); 3]| {
        base.electric_components[i] == 0
            && (0..3).all(|a| bounds[a].0 <= scaled(i, a) && scaled(i, a) <= bounds[a].1)
    };
    let input = (0..ne)
        .filter(|&i| inside(i, [(1., 4.), (1., 3.), (1., 5.)]))
        .collect();
    let output = (0..ne)
        .filter(|&i| inside(i, [(4., 7.), (2., 5.), (1., 5.)]))
        .collect();
    let mut sources = vec![0.; 2 * ne];
    for (lane, point) in [[1.5, 1., 4.], [6.5, 3., 4.]].into_iter().enumerate() {
        let mut best = None;
        for i in (0..ne).filter(|&i| base.electric_components[i] == 0) {
            let d = (0..3)
                .map(|a| (scaled(i, a) - point[a]).powi(2))
                .sum::<f64>()
                .sqrt();
            if best.is_none_or(|(_, b)| d < b) {
                best = Some((i, d));
            }
        }
        let (index, _) = best.ok_or(LocalError::Value(
            "coupon has no x-directed electric states",
        ))?;
        sources[2 * index + lane] = 1.;
    }
    Ok(CompiledCoupon {
        loss_rate,
        input,
        output,
        sources,
    })
}

/// Explicit compatibility revisions (`cache.OperatorKey`, FP64 only).
#[derive(Clone, Debug, PartialEq)]
pub struct OperatorKey {
    pub region_id: String,
    pub revisions: [String; 8],
    pub dt: f64,
}
impl OperatorKey {
    pub fn new(region_id: &str, revisions: [&str; 8], dt: f64) -> LocalResult<Self> {
        if region_id.is_empty() || revisions.iter().any(|r| r.is_empty()) {
            return Err(LocalError::Value(
                "all operator compatibility revisions must be explicit",
            ));
        }
        if !dt.is_finite() || dt <= 0. {
            return Err(LocalError::Value("unsupported timestep/precision"));
        }
        Ok(Self {
            region_id: region_id.into(),
            revisions: revisions.map(String::from),
            dt,
        })
    }
    pub fn geometry_revision(&self) -> &str {
        &self.revisions[0]
    }
}

/// Insertion-ordered bounded cache of prepared local factors (`LocalFactorCache`).
pub struct LocalFactorCache {
    memory_limit_bytes: usize,
    factors: Vec<(OperatorKey, PreparedLocalStep)>,
    pub reuse_count: usize,
    pub rebuild_count: usize,
    pub eviction_count: usize,
}
impl Default for LocalFactorCache {
    fn default() -> Self {
        Self::new(128 * 1024 * 1024).expect("positive default")
    }
}
fn item_bytes(step: &PreparedLocalStep) -> usize {
    let m = step.metadata();
    m.factor_storage_bytes + m.operator_storage_bytes
}
impl LocalFactorCache {
    pub fn new(memory_limit_bytes: usize) -> LocalResult<Self> {
        if memory_limit_bytes == 0 {
            return Err(LocalError::Value("cache memory limit must be positive"));
        }
        Ok(Self {
            memory_limit_bytes,
            factors: Vec::new(),
            reuse_count: 0,
            rebuild_count: 0,
            eviction_count: 0,
        })
    }
    pub fn resident_bytes(&self) -> usize {
        self.factors.iter().map(|(_, s)| item_bytes(s)).sum()
    }
    /// Exact matrices catch a caller reusing revisions after an edit.
    pub fn prepare(
        &mut self,
        key: &OperatorKey,
        descriptor: LocalDescriptor,
    ) -> LocalResult<&PreparedLocalStep> {
        if key.region_id != descriptor.region_id() {
            return Err(LocalError::Value(
                "cache key region differs from descriptor owner",
            ));
        }
        if let Some(index) = self.factors.iter().position(|(k, _)| k == key) {
            let cached = self.factors[index].1.descriptor();
            if cached.m() != descriptor.m()
                || cached.j() != descriptor.j()
                || cached.r() != descriptor.r()
                || cached.b() != descriptor.b()
                || cached.d_p() != descriptor.d_p()
            {
                return Err(LocalError::Value(
                    "operator changed without advancing compatibility revisions",
                ));
            }
            self.reuse_count += 1;
            return Ok(&self.factors[index].1);
        }
        let prepared = PreparedLocalStep::new(descriptor, key.dt)?;
        let size = item_bytes(&prepared);
        if size > self.memory_limit_bytes {
            return Err(LocalError::Value(
                "local factor exceeds cache resident memory admission",
            ));
        }
        while !self.factors.is_empty() && self.resident_bytes() + size > self.memory_limit_bytes {
            self.factors.remove(0);
            self.eviction_count += 1;
        }
        self.factors.push((key.clone(), prepared));
        self.rebuild_count += 1;
        Ok(&self.factors.last().expect("inserted").1)
    }
    pub fn fresh_state(&self, key: &OperatorKey) -> Option<Vec<f64>> {
        self.factors
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, s)| vec![0.; s.descriptor().state_count()])
    }
    pub fn invalidate_region(&mut self, region_id: &str) -> usize {
        let before = self.factors.len();
        self.factors.retain(|(k, _)| k.region_id != region_id);
        before - self.factors.len()
    }
}

/// Mesh fields consumed by one region's reuse decision.
pub struct RegionMesh<'a> {
    pub curl: &'a Csr<f64>,
    pub loss_rate: &'a [f64],
    pub electric_mass: &'a [f64],
    pub magnetic_mass: &'a [f64],
}

#[derive(Clone, Debug, PartialEq)]
pub struct ReuseRecord {
    pub region: String,
    pub action: &'static str,
    pub changed_since_previous_candidate: Vec<&'static str>,
    pub invalidated_by: Vec<&'static str>,
    pub effective_operator_revision: String,
    pub local_state_dimension: usize,
    pub interface_magnetic_dimension: usize,
}

#[derive(Clone, PartialEq)]
struct OperatorValues {
    dt: u64,
    electric: Vec<usize>,
    magnetic: Vec<usize>,
    indptr: Vec<usize>,
    indices: Vec<usize>,
    data: Vec<f64>,
    loss: Vec<f64>,
    electric_mass: Vec<f64>,
    magnetic_mass: Vec<f64>,
}
const NAMES: [&str; 9] = [
    "timestep",
    "electric_ordering",
    "magnetic_interface_ordering",
    "curl_row_structure",
    "curl_column_structure",
    "metric_curl_coefficients",
    "conductive_loss",
    "electric_metric",
    "magnetic_metric",
];
impl OperatorValues {
    fn changed(&self, other: &Self) -> Vec<&'static str> {
        let flags = [
            self.dt != other.dt,
            self.electric != other.electric,
            self.magnetic != other.magnetic,
            self.indptr != other.indptr,
            self.indices != other.indices,
            self.data != other.data,
            self.loss != other.loss,
            self.electric_mass != other.electric_mass,
            self.magnetic_mass != other.magnetic_mass,
        ];
        NAMES
            .iter()
            .zip(flags)
            .filter(|(_, f)| *f)
            .map(|(n, _)| *n)
            .collect()
    }
}

/// Compares actual local curl/metric/loss/order; no digests or result cache.
#[derive(Default)]
pub struct GeometryFactorReuse {
    pub factors: LocalFactorCache,
    previous: Vec<(String, OperatorValues)>,
    generations: Vec<(String, usize)>,
    retained: Vec<(String, OperatorValues, OperatorKey)>,
}
impl GeometryFactorReuse {
    pub fn prepare(
        &mut self,
        region_id: &str,
        mesh: &RegionMesh<'_>,
        indices: &[usize],
        dt: f64,
    ) -> LocalResult<(OperatorKey, ReuseRecord)> {
        let local = mesh.curl.select_columns(indices);
        let magnetic: Vec<usize> = (0..local.rows)
            .filter(|&r| (local.indptr[r]..local.indptr[r + 1]).any(|k| local.data[k] != 0.))
            .collect();
        let n = indices.len() + magnetic.len();
        let descriptor =
            geometry_local_descriptor(mesh.curl, mesh.loss_rate, indices, Some(&Dense::eye(n, 2)))?
                .with_region(region_id)?;
        let current = OperatorValues {
            dt: dt.to_bits(),
            electric: indices.to_vec(),
            magnetic: magnetic.clone(),
            indptr: local.indptr.clone(),
            indices: local.indices.clone(),
            data: local.data.clone(),
            loss: indices.iter().map(|&i| mesh.loss_rate[i]).collect(),
            electric_mass: indices.iter().map(|&i| mesh.electric_mass[i]).collect(),
            magnetic_mass: magnetic.iter().map(|&i| mesh.magnetic_mass[i]).collect(),
        };
        let changed = self
            .previous
            .iter()
            .find(|(r, _)| r == region_id)
            .map_or_else(
                || vec!["first_preparation"],
                |(_, old)| old.changed(&current),
            );
        let matching = self
            .retained
            .iter()
            .find(|(r, values, _)| r == region_id && *values == current)
            .map(|(_, _, key)| key.clone());
        let rebuilt = matching.is_none();
        let key = match matching {
            Some(key) => key,
            None => {
                let count = match self.generations.iter_mut().find(|(r, _)| r == region_id) {
                    Some((_, c)) => {
                        *c += 1;
                        *c
                    }
                    None => {
                        self.generations.push((region_id.into(), 1));
                        1
                    }
                };
                let generation = format!("{region_id}-effective-operator-{count}");
                let g = generation.as_str();
                let key = OperatorKey::new(
                    region_id,
                    [
                        g,
                        g,
                        g,
                        g,
                        g,
                        "instantaneous-passive-v1",
                        "harp-geometry-reuse-v1",
                        "configured-cpython311-scipy",
                    ],
                    dt,
                )?;
                self.retained
                    .push((region_id.into(), current.clone(), key.clone()));
                key
            }
        };
        self.factors.prepare(&key, descriptor)?;
        match self.previous.iter_mut().find(|(r, _)| r == region_id) {
            Some((_, old)) => *old = current,
            None => self.previous.push((region_id.into(), current)),
        }
        Ok((
            key.clone(),
            ReuseRecord {
                region: region_id.into(),
                action: if rebuilt { "rebuild" } else { "reuse" },
                invalidated_by: if rebuilt { changed.clone() } else { Vec::new() },
                changed_since_previous_candidate: changed,
                effective_operator_revision: key.geometry_revision().into(),
                local_state_dimension: n,
                interface_magnetic_dimension: magnetic.len(),
            },
        ))
    }
}

/// The 64-step independent local-descriptor energy diagnostic per region.
pub fn region_energy_diagnostic(factor: &PreparedLocalStep) -> LocalResult<(f64, f64)> {
    let mut state = vec![0.; factor.descriptor().state_count()];
    let (mut scale, mut residual) = (0f64, 0f64);
    for n in 0..64 {
        let n = n as f64;
        let envelope = (-((n - 16.) / 6.).powi(2)).exp();
        let result = factor.step(&state, &[envelope, envelope * (0.31 * n).cos()])?;
        state = result.state;
        scale += result.supplied_energy.abs() + result.dissipated_energy;
        residual += result.energy_residual.abs();
    }
    Ok((residual / scale.max(1e-30), super::dense::norm2(&state)))
}
