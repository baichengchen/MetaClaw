//! Bounded native CPU training caller for the original closed-device family.
//! Every width gets fresh Direct fields. Only the separate E/H POD owners are
//! reused. No saved response, implicit clock collocation or accuracy claim.
use super::{
    pod::{Limits as PodLimits, Record, StreamingPod},
    training::{Limits as BatchLimits, SnapshotBatch, SnapshotClock, TrainingError, port_gradient},
    width::WidthFamily,
};
use crate::{direct::Direct, observe::Complex64, scene::PreparedScene};
use std::time::Instant;

#[derive(Clone, Copy, Debug)]
pub struct Limits<'a> {
    pub maximum_workspace_bytes: usize,
    pub maximum_basis_bytes: usize,
    pub maximum_steps: usize,
    pub seconds: f64,
    pub block_columns: usize,
    /// Frozen original production trials by default. Smaller explicit test
    /// budgets remain diagnostic; changing this roster is never qualification.
    pub rank_budgets: &'a [usize],
}
impl Default for Limits<'static> {
    fn default() -> Self {
        Self {
            maximum_workspace_bytes: 8 * 1024 * 1024 * 1024,
            maximum_basis_bytes: 2 * 1024 * 1024 * 1024,
            maximum_steps: 10_000_000,
            seconds: 180.,
            block_columns: 8,
            rank_budgets: &[32, 64, 96, 128, 192, 256],
        }
    }
}
#[derive(Debug, PartialEq)]
pub enum Error {
    Owner,
    Policy,
    Binding,
    Budget,
    Deadline,
    Cancelled,
    Poisoned,
    Complete,
    Numerical(crate::Error),
    Training(TrainingError),
    Output(String),
}
impl From<TrainingError> for Error {
    fn from(e: TrainingError) -> Self {
        Self::Training(e)
    }
}
#[derive(Clone, Debug, Default)]
pub struct Cost {
    pub preparation_s: f64,
    pub propagation_s: f64,
    pub snapshot_and_sink_s: f64,
    pub pod_s: f64,
    pub complete_s: f64,
    pub completed_steps: usize,
    pub snapshots: usize,
}
#[derive(Clone, Debug)]
pub struct WidthRecord {
    pub width_mm: f64,
    pub dt_s: f64,
    pub steps: usize,
    pub port_counter: f64,
    pub stride: usize,
    pub clocks: Vec<SnapshotClock>,
    pub electric: Record,
    pub magnetic: Record,
    pub cost: Cost,
}
pub struct WidthResult {
    pub record: WidthRecord,
    pub port: [f64; 5],
    pub port_dft: Vec<Complex64>,
    pub history: Vec<[f64; 3]>,
}
pub struct Snapshot<'a> {
    pub clock: SnapshotClock,
    pub electric_fixed: &'a [f64],
    pub magnetic_fixed: &'a [f64],
}
/// Consuming the completed owner produces exactly these trained bases. Before
/// completion, cancelled/partial training cannot expose an admitted basis.
pub struct Trained {
    pub electric: Vec<f64>,
    pub magnetic: Vec<f64>,
    pub electric_singular_values: Vec<f64>,
    pub magnetic_singular_values: Vec<f64>,
    pub electric_record: Record,
    pub magnetic_record: Record,
    pub records: Vec<WidthRecord>,
    pub preparation_s: f64,
    pub complete_s: f64,
    pub estimated_workspace_bytes: usize,
}
pub struct TrainingRun<'a, 'b, 'm, 'l> {
    family: &'a WidthFamily<'b, 'm>,
    reference: &'m PreparedScene,
    widths: Vec<f64>,
    electric: StreamingPod,
    magnetic: StreamingPod,
    limits: Limits<'l>,
    started: Instant,
    preparation_s: f64,
    estimated_workspace_bytes: usize,
    records: Vec<WidthRecord>,
    failure: Option<(String, Cost)>,
}
fn check(start: Instant, seconds: f64, cancel: &mut impl FnMut() -> bool) -> Result<(), Error> {
    if cancel() {
        Err(Error::Cancelled)
    } else if start.elapsed().as_secs_f64() > seconds {
        Err(Error::Deadline)
    } else {
        Ok(())
    }
}
fn same32(a: &[f64], b: &[f32]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| x.is_finite() && (*x as f32).to_bits() == y.to_bits())
}
fn near(a: &[f64], b: &[f64]) -> bool {
    let peak = b.iter().map(|x| x.abs()).fold(1f64, f64::max);
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| x.is_finite() && (*x - *y).abs() <= 3e-14 * peak)
}
impl<'a, 'b, 'm, 'l> TrainingRun<'a, 'b, 'm, 'l> {
    pub fn prepare(
        family: &'a WidthFamily<'b, 'm>,
        reference: &'m PreparedScene,
        positive_bounds: &[[f64; 6]],
        widths: &[f64],
        total_rank: usize,
        limits: Limits<'l>,
        mut cancel: impl FnMut() -> bool,
    ) -> Result<Self, Error> {
        let started = Instant::now();
        if !core::ptr::eq(family.descriptor().reference_mesh(), &reference.mesh) {
            return Err(Error::Owner);
        }
        if !limits.seconds.is_finite()
            || limits.seconds <= 0.
            || limits.block_columns == 0
            || limits.block_columns > 1024
            || limits.maximum_steps > 10_000_000
            || reference.pulse.is_empty()
            || reference.pulse.len() > limits.maximum_steps
            || widths.is_empty()
            || widths.len() > 128
            || widths
                .iter()
                .any(|w| !w.is_finite() || [10.5, 12.].contains(w))
            || widths
                .iter()
                .enumerate()
                .any(|(i, w)| widths[..i].contains(w))
            || limits.rank_budgets.is_empty()
            || limits.rank_budgets.iter().any(|r| *r < 2 || r % 2 != 0)
            || limits.rank_budgets.windows(2).any(|w| w[0] >= w[1])
            || !limits.rank_budgets.contains(&total_rank)
            || reference.frequencies.is_empty()
            || reference
                .frequencies
                .iter()
                .any(|f| !f.is_finite() || *f <= 0. || *f > 8e9)
        {
            return Err(Error::Policy);
        }
        check(started, limits.seconds, &mut cancel)?;
        let d = family.descriptor();
        let half = total_rank / 2;
        let dim = d.dimension();
        let basis = dim
            .checked_mul(half)
            .and_then(|n| n.checked_mul(8))
            .ok_or(Error::Budget)?;
        // Both old/new PODs, conservative QR/SVD workspace, batch/copies/scales,
        // full FP32 fields/dense histories, native port history, and clock list.
        // Caller-owned physical meshes and process RSS are separate admissions.
        let width = half
            .checked_add(limits.block_columns + 2)
            .ok_or(Error::Budget)?;
        let estimated = dim
            .checked_mul(width)
            .and_then(|n| n.checked_mul(256))
            .and_then(|n| {
                width
                    .checked_mul(width)
                    .and_then(|m| m.checked_mul(256))
                    .and_then(|m| n.checked_add(m))
            })
            .and_then(|n| {
                dim.checked_mul(16 * limits.block_columns + 96)
                    .and_then(|m| n.checked_add(m))
            })
            .and_then(|n| {
                reference
                    .mesh
                    .mass
                    .len()
                    .checked_add(reference.mesh.sh.len())
                    .and_then(|m| m.checked_mul(24))
                    .and_then(|m| n.checked_add(m))
            })
            .and_then(|n| {
                reference
                    .pulse
                    .len()
                    .checked_mul(64)
                    .and_then(|m| n.checked_add(m))
            })
            .ok_or(Error::Budget)?;
        if basis > limits.maximum_basis_bytes || estimated > limits.maximum_workspace_bytes {
            return Err(Error::Budget);
        }
        let mut m = vec![0.; dim];
        let mut r = m.clone();
        for &w in widths {
            family
                .coefficients_into(w, &mut m, &mut r)
                .map_err(TrainingError::from)?;
        }
        let gradient = port_gradient(
            d,
            positive_bounds,
            limits.maximum_workspace_bytes,
            &mut cancel,
        )?;
        let seed: Vec<_> = (0..d.electric_indices().len())
            .flat_map(|i| [d.terminal()[i], gradient[i]])
            .collect();
        let pl = PodLimits {
            maximum_workspace_bytes: limits.maximum_workspace_bytes,
            maximum_block_columns: limits.block_columns,
            ..PodLimits::default()
        };
        let electric = StreamingPod::prepare(
            d.electric_indices().len(),
            half,
            &seed,
            2,
            1e-12,
            pl,
            &mut cancel,
        )
        .map_err(TrainingError::from)?;
        let magnetic = StreamingPod::prepare(
            d.magnetic_indices().len(),
            half,
            &[],
            0,
            1e-12,
            pl,
            &mut cancel,
        )
        .map_err(TrainingError::from)?;
        check(started, limits.seconds, &mut cancel)?;
        Ok(Self {
            family,
            reference,
            widths: widths.to_vec(),
            electric,
            magnetic,
            limits,
            started,
            preparation_s: started.elapsed().as_secs_f64(),
            estimated_workspace_bytes: estimated,
            records: Vec::with_capacity(widths.len()),
            failure: None,
        })
    }
    pub fn records(&self) -> &[WidthRecord] {
        &self.records
    }
    pub fn failure(&self) -> Option<&(String, Cost)> {
        self.failure.as_ref()
    }
    pub fn estimated_workspace_bytes(&self) -> usize {
        self.estimated_workspace_bytes
    }
    pub fn complete(&self) -> bool {
        self.failure.is_none() && self.records.len() == self.widths.len()
    }
    fn bind(&self, width: f64, p: &PreparedScene) -> Result<(), Error> {
        let d = self.family.descriptor();
        if p.dt != self.reference.dt
            || p.pulse != self.reference.pulse
            || p.frequencies != self.reference.frequencies
            || p.profiles != self.reference.profiles
            || p.observer.is_some()
            || self.reference.observer.is_some()
            || !same32(&p.mesh.widths, &p.widths)
            || !same32(&p.mesh.ie, &p.ie)
            || !same32(&p.mesh.sh, &p.sh)
            || !same32(&p.g_geometry, &p.g)
        {
            return Err(Error::Binding);
        }
        let (m, r) = d
            .coefficients(&p.mesh, &p.indices, &p.g_geometry)
            .map_err(TrainingError::from)?;
        let mut expected_m = vec![0.; d.dimension()];
        let mut expected_r = expected_m.clone();
        self.family
            .coefficients_into(width, &mut expected_m, &mut expected_r)
            .map_err(TrainingError::from)?;
        if !near(&m, &expected_m) || !near(&r, &expected_r) {
            return Err(Error::Binding);
        }
        let (ca, cb) = crate::prepare::conduction_coefficients(p.dt, &p.mesh.loss)
            .map_err(Error::Numerical)?;
        if ca != p.ca || cb != p.cb {
            return Err(Error::Binding);
        }
        Ok(())
    }
    /// Executes one exact next width. Failure poisons this entire training owner;
    /// a retry requires fresh PODs as well as fresh fields. Sink partial files are
    /// caller-owned failed evidence and must never receive a completion marker.
    pub fn run_cpu(
        &mut self,
        width: f64,
        p: &PreparedScene,
        mut sink: impl FnMut(Snapshot<'_>) -> Result<(), String>,
        mut cancel: impl FnMut() -> bool,
    ) -> Result<WidthResult, Error> {
        if self.failure.is_some() {
            return Err(Error::Poisoned);
        }
        if self.complete() {
            return Err(Error::Complete);
        }
        let begin = Instant::now();
        let mut cost = Cost::default();
        let result = (|| {
            check(self.started, self.limits.seconds, &mut cancel)?;
            if self.widths[self.records.len()] != width {
                return Err(Error::Policy);
            }
            self.bind(width, p)?;
            let d = self.family.descriptor();
            let mut batch = SnapshotBatch::prepare(
                d,
                &p.mesh,
                &p.indices,
                &p.g_geometry,
                p.dt,
                p.pulse.len(),
                8e9,
                BatchLimits {
                    maximum_workspace_bytes: self.limits.maximum_workspace_bytes,
                    maximum_steps: self.limits.maximum_steps,
                    block_columns: self.limits.block_columns,
                },
            )?;
            let mut evaluator = Direct::new(p.config()).map_err(Error::Numerical)?;
            let mut e = vec![0.; d.electric_indices().len()];
            let mut h = vec![0.; d.magnetic_indices().len()];
            let mut clocks = Vec::with_capacity(p.pulse.len().div_ceil(batch.stride()));
            cost.preparation_s = begin.elapsed().as_secs_f64();
            while let Some(next) = batch.next_step() {
                check(self.started, self.limits.seconds, &mut cancel)?;
                let at = Instant::now();
                let advanced = evaluator.advance(next - evaluator.state().completed_steps);
                cost.propagation_s += at.elapsed().as_secs_f64();
                cost.completed_steps = evaluator.state().completed_steps;
                advanced.map_err(Error::Numerical)?;
                check(self.started, self.limits.seconds, &mut cancel)?;
                let at = Instant::now();
                let staged = (|| {
                    let s = evaluator.state();
                    let clock =
                        batch.append(&s.e, &s.h, s.completed_steps, s.port[4], &mut cancel)?;
                    batch.copy_column(batch.columns() - 1, &mut e, &mut h)?;
                    sink(Snapshot {
                        clock,
                        electric_fixed: &e,
                        magnetic_fixed: &h,
                    })
                    .map_err(Error::Output)?;
                    clocks.push(clock);
                    Ok::<_, Error>(())
                })();
                cost.snapshot_and_sink_s += at.elapsed().as_secs_f64();
                cost.snapshots = batch.snapshots() as usize;
                staged?;
                if batch.columns() == self.limits.block_columns || next == p.pulse.len() {
                    check(self.started, self.limits.seconds, &mut cancel)?;
                    let at = Instant::now();
                    let added = batch.flush_to(&mut self.electric, &mut self.magnetic, &mut cancel);
                    cost.pod_s += at.elapsed().as_secs_f64();
                    added?;
                }
            }
            check(self.started, self.limits.seconds, &mut cancel)?;
            let s = evaluator.into_state();
            if !batch.complete()
                || s.port[4] != p.pulse.len() as f64
                || s.completed_steps != p.pulse.len()
                || s.e.iter().chain(&s.h).any(|x| !x.is_finite())
                || s.port.iter().any(|x| !x.is_finite())
                || s.port_dft
                    .iter()
                    .any(|z| !z.re.is_finite() || !z.im.is_finite())
            {
                return Err(Error::Binding);
            }
            cost.complete_s = begin.elapsed().as_secs_f64();
            let record = WidthRecord {
                width_mm: width,
                dt_s: p.dt,
                steps: s.completed_steps,
                port_counter: s.port[4],
                stride: batch.stride(),
                clocks,
                electric: self.electric.record(),
                magnetic: self.magnetic.record(),
                cost: cost.clone(),
            };
            Ok(WidthResult {
                record,
                port: s.port,
                port_dft: s.port_dft,
                history: s.history,
            })
        })();
        match result {
            Ok(value) => {
                self.records.push(value.record.clone());
                Ok(value)
            }
            Err(e) => {
                cost.complete_s = begin.elapsed().as_secs_f64();
                self.failure = Some((format!("{e:?}"), cost));
                Err(e)
            }
        }
    }
    pub fn finish(self, mut cancel: impl FnMut() -> bool) -> Result<Trained, Error> {
        if self.failure.is_some() {
            return Err(Error::Poisoned);
        }
        if !self.complete() {
            return Err(Error::Complete);
        }
        check(self.started, self.limits.seconds, &mut cancel)?;
        let electric = self
            .electric
            .basis(None, &mut cancel)
            .map_err(TrainingError::from)?;
        let magnetic = self
            .magnetic
            .basis(None, &mut cancel)
            .map_err(TrainingError::from)?;
        check(self.started, self.limits.seconds, &mut cancel)?;
        Ok(Trained {
            electric,
            magnetic,
            electric_singular_values: self.electric.singular_values().to_vec(),
            magnetic_singular_values: self.magnetic.singular_values().to_vec(),
            electric_record: self.electric.record(),
            magnetic_record: self.magnetic.record(),
            records: self.records,
            preparation_s: self.preparation_s,
            complete_s: self.started.elapsed().as_secs_f64(),
            estimated_workspace_bytes: self.estimated_workspace_bytes,
        })
    }
}
