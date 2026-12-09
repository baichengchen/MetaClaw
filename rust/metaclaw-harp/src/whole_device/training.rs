//! Offline preparation support for the original native snapshot caller.
//! No propagation or implicit clock collocation occurs here. A caller owns the
//! actual native evaluator, resource admission, completion fence and artifacts.
use super::{
    native::{Descriptor, NativeError},
    pod::{PodError, Record, StreamingPod},
};
use crate::physical::{GEOMETRY_COINCIDENCE_M, PhysicalMesh};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrainingError {
    Shape,
    NonFinite,
    Budget,
    Terminal,
    Clock,
    Cancelled,
    Poisoned,
    Native(NativeError),
    Pod(PodError),
}
impl From<NativeError> for TrainingError {
    fn from(value: NativeError) -> Self {
        Self::Native(value)
    }
}
impl From<PodError> for TrainingError {
    fn from(value: PodError) -> Self {
        Self::Pod(value)
    }
}
fn check(cancel: &mut impl FnMut() -> bool) -> Result<(), TrainingError> {
    if cancel() {
        Err(TrainingError::Cancelled)
    } else {
        Ok(())
    }
}
/// Original -grad(phi), with the declared positive PEC conductor nodes at unit
/// potential and every other node at zero. The source caller must supply the
/// actual positive-terminal conductor bounds; they are never inferred from a
/// desired response. PEC, curl and unit-port checks retain the original gates.
pub fn port_gradient(
    descriptor: &Descriptor<'_>,
    positive_bounds: &[[f64; 6]],
    maximum_workspace_bytes: usize,
    mut cancel: impl FnMut() -> bool,
) -> Result<Vec<f64>, TrainingError> {
    check(&mut cancel)?;
    let mesh = descriptor.reference_mesh();
    let dims = mesh.axes.each_ref().map(|a| a.len());
    let nodes = dims
        .iter()
        .try_fold(1usize, |x, n| x.checked_mul(*n))
        .ok_or(TrainingError::Budget)?;
    let bytes = nodes
        .checked_mul(8)
        .and_then(|n| {
            descriptor
                .dimension()
                .checked_mul(16)
                .and_then(|m| n.checked_add(m))
        })
        .ok_or(TrainingError::Budget)?;
    if bytes > maximum_workspace_bytes {
        return Err(TrainingError::Budget);
    }
    if positive_bounds.is_empty() || positive_bounds.len() > 1024 {
        return Err(TrainingError::Shape);
    }
    let mut potential = vec![0f64; nodes];
    let offset = |g: [usize; 3]| (g[0] * dims[1] + g[1]) * dims[2] + g[2];
    for bounds in positive_bounds {
        check(&mut cancel)?;
        if bounds.iter().any(|x| !x.is_finite())
            || (0..3).any(|a| bounds[2 * a] > bounds[2 * a + 1])
        {
            return Err(TrainingError::Shape);
        }
        let ranges: [(usize, usize); 3] = core::array::from_fn(|a| {
            let axis = &mesh.axes[a];
            (
                axis.partition_point(|x| *x < bounds[2 * a] - GEOMETRY_COINCIDENCE_M),
                axis.partition_point(|x| *x <= bounds[2 * a + 1] + GEOMETRY_COINCIDENCE_M),
            )
        });
        if ranges.iter().any(|(lo, hi)| lo == hi) {
            return Err(TrainingError::Terminal);
        }
        for x in ranges[0].0..ranges[0].1 {
            check(&mut cancel)?;
            for y in ranges[1].0..ranges[1].1 {
                for z in ranges[2].0..ranges[2].1 {
                    potential[offset([x, y, z])] = 1.;
                }
            }
        }
    }
    let mut result = vec![0.; descriptor.dimension()];
    let mut retained = 0;
    for e in 0..mesh.mass.len() {
        if e % 128 == 0 {
            check(&mut cancel)?;
        }
        let (component, mut start) = mesh.layout.decode(e, true);
        for (a, g) in start.iter_mut().enumerate() {
            *g += usize::from(a != component);
        }
        let mut end = start;
        end[component] += 1;
        let value = (potential[offset(start)] - potential[offset(end)])
            / (mesh.axes[component][start[component] + 1] - mesh.axes[component][start[component]])
            * mesh.mass[e].sqrt();
        if !value.is_finite() {
            return Err(TrainingError::NonFinite);
        }
        if mesh.pec[e] != 0 && value != 0. {
            return Err(TrainingError::Terminal);
        }
        if descriptor.electric_indices().get(retained) == Some(&e) {
            result[retained] = value;
            retained += 1;
        }
    }
    let mut action = vec![0.; descriptor.dimension()];
    descriptor.j_action(&result, &mut action)?;
    let norm = |values: &[f64]| values.iter().fold(0f64, |n, x| n.hypot(*x));
    if norm(&action) > 1e-13 * norm(descriptor.curl_values()) * norm(&result) {
        return Err(TrainingError::Terminal);
    }
    let voltage = descriptor
        .terminal()
        .iter()
        .zip(&result)
        .map(|(b, z)| b * z)
        .sum::<f64>();
    if !voltage.is_finite() || (voltage - 1.).abs() > 1e-12 {
        return Err(TrainingError::Terminal);
    }
    check(&mut cancel)?;
    Ok(result)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SnapshotClock {
    pub completed_steps: usize,
    pub electric_s: f64,
    pub magnetic_s: f64,
}
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub maximum_workspace_bytes: usize,
    pub maximum_steps: usize,
    pub block_columns: usize,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            maximum_workspace_bytes: 256 * 1024 * 1024,
            maximum_steps: 10_000_000,
            block_columns: 8,
        }
    }
}
/// One immutable material/clock trajectory. Reuse the two external POD owners
/// across training widths; prepare a new batch when the native operator changes.
/// Only batch flush allocates (POD/partial packing); `append` reuses all storage.
pub struct SnapshotBatch<'a, 'm> {
    descriptor: &'a Descriptor<'m>,
    full_e: usize,
    full_h: usize,
    es: Vec<f64>,
    hs: Vec<f64>,
    electric: Vec<f64>,
    magnetic: Vec<f64>,
    clocks: Vec<SnapshotClock>,
    dt: f64,
    steps: usize,
    stride: usize,
    last: usize,
    columns: usize,
    capacity: usize,
    snapshots: u64,
    flushed: u64,
    poisoned: bool,
}
impl<'a, 'm> SnapshotBatch<'a, 'm> {
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        descriptor: &'a Descriptor<'m>,
        mesh: &PhysicalMesh,
        indices: &[usize],
        g: &[f64],
        dt: f64,
        steps: usize,
        highest_frequency_hz: f64,
        limits: Limits,
    ) -> Result<Self, TrainingError> {
        if !dt.is_finite()
            || dt <= 0.
            || !highest_frequency_hz.is_finite()
            || highest_frequency_hz <= 0.
        {
            return Err(TrainingError::NonFinite);
        }
        if steps == 0
            || steps > limits.maximum_steps
            || limits.maximum_steps > 10_000_000
            || limits.block_columns == 0
            || limits.block_columns > 1024
        {
            return Err(TrainingError::Budget);
        }
        let bytes = descriptor
            .dimension()
            .checked_mul(2 * limits.block_columns + 5)
            .and_then(|n| n.checked_mul(8))
            .and_then(|n| {
                limits
                    .block_columns
                    .checked_mul(core::mem::size_of::<SnapshotClock>())
                    .and_then(|m| n.checked_add(m))
            })
            .ok_or(TrainingError::Budget)?;
        if bytes > limits.maximum_workspace_bytes {
            return Err(TrainingError::Budget);
        }
        descriptor.coefficients(mesh, indices, g)?;
        let quarter_clock = 4. * highest_frequency_hz * dt;
        if !quarter_clock.is_finite() || quarter_clock <= 0. {
            return Err(TrainingError::Clock);
        }
        let stride_float = (1. / quarter_clock).floor().max(1.);
        if !stride_float.is_finite()
            || stride_float > usize::MAX as f64
            || !(dt * steps as f64).is_finite()
        {
            return Err(TrainingError::Clock);
        }
        let ne = descriptor.electric_indices().len();
        let nh = descriptor.magnetic_indices().len();
        let reference = descriptor.reference_mesh();
        let es = descriptor
            .electric_indices()
            .iter()
            .map(|&i| (reference.mass[i] / mesh.mass[i]).sqrt())
            .collect();
        let hs = descriptor
            .magnetic_indices()
            .iter()
            .map(|&i| mesh.sh[i] / reference.sh[i])
            .collect();
        Ok(Self {
            descriptor,
            full_e: mesh.mass.len(),
            full_h: mesh.sh.len(),
            es,
            hs,
            electric: vec![0.; ne * limits.block_columns],
            magnetic: vec![0.; nh * limits.block_columns],
            clocks: Vec::with_capacity(limits.block_columns),
            dt,
            steps,
            stride: stride_float as usize,
            last: 0,
            columns: 0,
            capacity: limits.block_columns,
            snapshots: 0,
            flushed: 0,
            poisoned: false,
        })
    }
    pub fn stride(&self) -> usize {
        self.stride
    }
    pub fn next_step(&self) -> Option<usize> {
        (self.last < self.steps).then(|| self.last.saturating_add(self.stride).min(self.steps))
    }
    pub fn columns(&self) -> usize {
        self.columns
    }
    pub fn clocks(&self) -> &[SnapshotClock] {
        &self.clocks
    }
    pub fn snapshots(&self) -> u64 {
        self.snapshots
    }
    pub fn complete(&self) -> bool {
        !self.poisoned
            && self.last == self.steps
            && self.columns == 0
            && self.flushed == self.snapshots
    }
    pub fn is_poisoned(&self) -> bool {
        self.poisoned
    }
    /// Copy one committed column for offline inspection/output. Caller storage
    /// is reused; unfinished or cancelled current columns cannot be observed.
    pub fn copy_column(
        &self,
        column: usize,
        electric: &mut [f64],
        magnetic: &mut [f64],
    ) -> Result<(), TrainingError> {
        if self.poisoned {
            return Err(TrainingError::Poisoned);
        }
        if column >= self.columns
            || electric.len() != self.es.len()
            || magnetic.len() != self.hs.len()
        {
            return Err(TrainingError::Shape);
        }
        for (output, input) in [(electric, &self.electric), (magnetic, &self.magnetic)] {
            for (row, value) in output.iter_mut().enumerate() {
                *value = input[row * self.capacity + column];
            }
        }
        Ok(())
    }
    /// Borrowed native FP32 arrays with explicit actual counters. The caller
    /// owns evaluator identity/fencing. A wrong step or port counter refuses.
    pub fn append(
        &mut self,
        electric: &[f32],
        magnetic: &[f32],
        completed_steps: usize,
        port_counter: f64,
        mut cancel: impl FnMut() -> bool,
    ) -> Result<SnapshotClock, TrainingError> {
        if self.poisoned {
            return Err(TrainingError::Poisoned);
        }
        check(&mut cancel)?;
        if electric.len() != self.full_e
            || magnetic.len() != self.full_h
            || self.columns == self.capacity
        {
            return Err(TrainingError::Shape);
        }
        if self.next_step() != Some(completed_steps) || port_counter != completed_steps as f64 {
            return Err(TrainingError::Clock);
        }
        for (indices, scale, input, output) in [
            (
                self.descriptor.electric_indices(),
                &self.es,
                electric,
                &mut self.electric,
            ),
            (
                self.descriptor.magnetic_indices(),
                &self.hs,
                magnetic,
                &mut self.magnetic,
            ),
        ] {
            for (row, (&i, &s)) in indices.iter().zip(scale).enumerate() {
                if row % 128 == 0 {
                    check(&mut cancel)?;
                }
                let v = input[i] as f64 * s;
                if !v.is_finite() {
                    return Err(TrainingError::NonFinite);
                }
                // An interrupted current column is private and remains beyond
                // `columns`; a retry overwrites every value before commit.
                output[row * self.capacity + self.columns] = v;
            }
        }
        check(&mut cancel)?;
        let clock = SnapshotClock {
            completed_steps,
            electric_s: completed_steps as f64 * self.dt,
            magnetic_s: (completed_steps as f64 - 0.5) * self.dt,
        };
        self.clocks.push(clock);
        self.columns += 1;
        self.last = completed_steps;
        self.snapshots += 1;
        Ok(clock)
    }
    /// The real E/H POD owners remain separate, preserving original staggered
    /// clocks. If one update fails, this trajectory is poisoned: its partially
    /// advanced POD owners must be discarded, never reused as complete training.
    pub fn flush_to(
        &mut self,
        electric: &mut StreamingPod,
        magnetic: &mut StreamingPod,
        mut cancel: impl FnMut() -> bool,
    ) -> Result<(Record, Record), TrainingError> {
        if self.poisoned {
            return Err(TrainingError::Poisoned);
        }
        if self.columns == 0 {
            return Err(TrainingError::Shape);
        }
        let pack = |x: &[f64]| -> Vec<f64> {
            x.chunks_exact(self.capacity)
                .flat_map(|r| r[..self.columns].iter().copied())
                .collect()
        };
        let e_partial;
        let h_partial;
        let (e, h) = if self.columns == self.capacity {
            (&self.electric[..], &self.magnetic[..])
        } else {
            e_partial = pack(&self.electric);
            h_partial = pack(&self.magnetic);
            (&e_partial[..], &h_partial[..])
        };
        let result = (|| {
            check(&mut cancel)?;
            let e = electric.add(e, self.columns, &mut cancel)?;
            let h = magnetic.add(h, self.columns, &mut cancel)?;
            Ok((e, h))
        })();
        if result.is_err() {
            self.poisoned = true;
            return result;
        }
        self.flushed += self.columns as u64;
        self.columns = 0;
        self.clocks.clear();
        result
    }
}
