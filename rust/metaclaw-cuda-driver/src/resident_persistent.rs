//! Explicit opt-in fixed24/512/two-window leaf. Raw results carry no HARP authority.
//! No externally supplied image/arena; deadlines are cooperative, not preemption.
use crate::{
    canonical::{TileGpuStats64, TileInput, invalid},
    driver::{KernelArena, resource_probe},
    fixed_image::{CanonicalArchitecture, observation_image},
    resident::ResidentState64,
    temporal::TemporalOutput64,
};
use metaclaw_contracts::ApiError;
use std::time::Instant;

pub struct PersistentInput64<'a> {
    pub yee: TileInput<'a>,
    pub electric_indices: &'a [u64],
    pub magnetic_indices: &'a [u64],
    pub trace_indices: &'a [u64],
    pub divisors: &'a [f64],
    /// Opaque caller identity, not proof of a run binding or commit permission.
    pub source_identity: u64,
    pub first_output_step: u64,
}
#[derive(Clone, Copy, Debug)]
pub struct PersistentLimits64 {
    pub device_bytes: usize,
    pub reserve: usize,
    pub max_launches: u64,
    pub deadline_seconds: f64,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PersistentCosts64 {
    pub device_bytes: usize,
    pub host_bytes: usize,
    pub launches: u64,
    pub download_bytes: usize,
}
pub struct PersistentBatch64<'a> {
    pub source_identity: u64,
    pub batch_index: usize,
    pub source_input_start_step: u64,
    pub electric_values: &'a [f64],
    pub magnetic_values: &'a [f64],
    pub bases: &'a [[[f64; 3]; 2]; 8],
}
pub struct PersistentOutput64 {
    pub endpoint: TemporalOutput64,
    pub raw_sums: [Vec<[f64; 3]>; 2],
}
fn index_map(map: &[u64], len: usize) -> Result<(), ApiError> {
    if map.is_empty()
        || map.iter().any(|&i| i >= len as u64)
        || map.windows(2).any(|w| w[0] >= w[1])
    {
        return Err(invalid("persistent source map"));
    }
    Ok(())
}
impl PersistentInput64<'_> {
    pub fn validate(&self, l: PersistentLimits64) -> Result<PersistentCosts64, ApiError> {
        if self.yee.layout[..3] != [24; 3]
            || l.device_bytes == 0
            || l.device_bytes > 128 * 1024 * 1024
            || l.reserve < 1024 * 1024 * 1024
            || l.max_launches != 2560
            || !l.deadline_seconds.is_finite()
            || l.deadline_seconds <= 0.
            || l.deadline_seconds > 25.
            || self.first_output_step == 0
            || self
                .first_output_step
                .checked_add(511)
                .is_none_or(|n| n > (1u64 << 52))
        {
            return Err(invalid("persistent fixed profile"));
        }
        let base = self.yee.validate()?;
        index_map(self.electric_indices, self.yee.e.len())?;
        index_map(self.magnetic_indices, self.yee.h.len())?;
        let t = self.trace_indices.len();
        let fields = self.yee.e.len() + self.yee.h.len();
        if !(1..=83880).contains(&t)
            || self.divisors.len() != t
            || self.trace_indices.iter().any(|&i| i >= fields as u64)
            || self.divisors.iter().any(|&v| !v.is_finite() || v <= 0.)
        {
            return Err(invalid("persistent trace/divisor"));
        }
        let sources = self.electric_indices.len() + self.magnetic_indices.len();
        // Immutable maps8S + two eight-step source slots128S; source descriptors1536.
        // Trace map/divisors16T + two sum banks48T; basis slots768 + obs descriptors2304.
        let device_bytes = base.device_bytes + sources * 136 + 1536 + t * 64 + 768 + 2304;
        let endpoint = fields * 24;
        let download_bytes = endpoint + t * 48;
        let image_bytes = [CanonicalArchitecture::Sm86, CanonicalArchitecture::Sm89]
            .into_iter()
            .map(|a| observation_image(a).ptx.len())
            .max()
            .unwrap();
        // Complete simultaneous caller/encoded/zero copies; endpoint and both raw+
        // typed sum banks; additional caller fit/map allowance, image and metadata.
        let host_bytes = device_bytes
            .checked_mul(3)
            .and_then(|n| n.checked_add(endpoint * 2))
            .and_then(|n| n.checked_add(t * 96))
            .and_then(|n| n.checked_add(32 * 1024 * 1024))
            .and_then(|n| n.checked_add(image_bytes * 2))
            .and_then(|n| n.checked_add(self.yee.packet_bytes))
            .and_then(|n| n.checked_add(self.yee.owned.len().checked_mul(32)?))
            .and_then(|n| n.checked_add(65536))
            .ok_or_else(|| invalid("persistent host capacity overflow"))?;
        if device_bytes > l.device_bytes || host_bytes > self.yee.host_budget {
            return Err(invalid("persistent simultaneous host/device budget"));
        }
        Ok(PersistentCosts64 {
            device_bytes,
            host_bytes,
            launches: 2560,
            download_bytes,
        })
    }
}
fn validate_batch(
    b: &PersistentBatch64<'_>,
    identity: u64,
    first: u64,
    next: usize,
    counts: [usize; 2],
) -> Result<(), ApiError> {
    let expected = first
        .checked_sub(1)
        .and_then(|n| n.checked_add((next as u64).checked_mul(8)?));
    if next >= 64
        || b.batch_index != next
        || b.source_identity != identity
        || expected != Some(b.source_input_start_step)
        || counts[0].checked_mul(8) != Some(b.magnetic_values.len())
        || counts[1].checked_mul(8) != Some(b.electric_values.len())
        || b.magnetic_values
            .iter()
            .chain(b.electric_values)
            .any(|v| !v.is_finite())
        || b.bases
            .iter()
            .flatten()
            .any(|v| v[0] != 1. || v.iter().any(|x| !x.is_finite()))
    {
        return Err(invalid("persistent batch identity/clock/shape/finite gate"));
    }
    Ok(())
}
fn zero_bytes(n: usize) -> Result<Vec<u8>, ApiError> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|_| invalid("persistent zero allocation"))?;
    capacity_bytes(&v, n)?;
    v.resize(n, 0);
    Ok(v)
}
fn write_counted(
    arena: &KernelArena,
    stats: &mut TileGpuStats64,
    m: &mut PersistentMeasurements64,
    id: usize,
    data: &[u8],
) -> Result<(), ApiError> {
    let clock = Instant::now();
    let result = arena.write(id, data);
    m.source_upload_host_seconds += clock.elapsed().as_secs_f64();
    record_refill(result, data.len(), stats, m)
}
fn record_refill(
    result: Result<(), ApiError>,
    count: usize,
    stats: &mut TileGpuStats64,
    m: &mut PersistentMeasurements64,
) -> Result<(), ApiError> {
    result?;
    stats.uploaded_bytes += count as u64;
    m.uploaded_bytes += count as u64;
    Ok(())
}
struct Progress {
    state: ResidentState64,
    completed: usize,
    steps: usize,
    failure: Option<String>,
}
impl Progress {
    fn ready(&self, finishing: bool) -> Result<(), ApiError> {
        if self.state != ResidentState64::Ready
            || if finishing {
                self.completed != self.steps
            } else {
                self.completed >= self.steps
            }
        {
            return Err(invalid("persistent state/step order"));
        }
        Ok(())
    }
    fn poison(&mut self, error: &ApiError) {
        self.state = ResidentState64::Failed;
        if self.failure.is_none() {
            self.failure = Some(format!("{error:?}"));
        }
    }
}
/// Observed leaf metrics, not numerical qualification or pure kernel throughput.
/// Copy counters count successful calls only; a failed native copy can have an
/// uncertain outcome. Retained allocation bytes exclude context/module overhead.
#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub struct PersistentMeasurements64 {
    pub uploaded_bytes: u64,
    pub downloaded_bytes: u64,
    pub retained_allocation_peak_bytes: usize,
    pub source_upload_host_seconds: f64,
    pub yee_launch_host_seconds: f64,
    pub source_launch_host_seconds: f64,
    pub accumulation_launch_host_seconds: f64,
    pub sum_readback_host_seconds: f64,
    pub timing_start_fence_host_seconds: f64,
    /// Includes end-event recording, stream fence and elapsed-event query.
    pub completion_fence_host_seconds: f64,
    pub close_host_seconds: f64,
    /// GPU event interval includes host launch/inter-step gaps. Not pure kernel time.
    pub gpu_event_interval_seconds: Option<f64>,
}

/// Closed fault points available only in explicitly opted-in qualification builds.
#[cfg(feature = "resident-test-hooks")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PersistentFault64 {
    AfterMagneticRefill,
    AtSecondWindow,
    AfterAccumulation,
    AfterFirstSumReadback,
}
// Keep actual Vec capacities inside the already admitted logical allocation
// ledger. An allocator rounding upward is a refusal, never an implicit budget rise.
fn capacity_bytes<T>(values: &Vec<T>, admitted_elements: usize) -> Result<usize, ApiError> {
    let actual = values
        .capacity()
        .checked_mul(core::mem::size_of::<T>())
        .ok_or_else(|| invalid("persistent actual capacity overflow"))?;
    let admitted = admitted_elements
        .checked_mul(core::mem::size_of::<T>())
        .ok_or_else(|| invalid("persistent admitted capacity overflow"))?;
    if actual > admitted {
        return Err(invalid("persistent actual capacity exceeds precharge"));
    }
    Ok(actual)
}
fn encode<const N: usize>(
    n: usize,
    values: impl Iterator<Item = [u8; N]>,
) -> Result<Vec<u8>, ApiError> {
    let count = n
        .checked_mul(N)
        .ok_or_else(|| invalid("persistent encoding overflow"))?;
    let mut result = Vec::new();
    result
        .try_reserve_exact(count)
        .map_err(|_| invalid("persistent encoding allocation"))?;
    capacity_bytes(&result, count)?;
    for word in values {
        if result.len().checked_add(N).is_none_or(|end| end > count) {
            return Err(invalid("persistent encoding exceeds admitted length"));
        }
        result.extend_from_slice(&word);
    }
    if result.len() != count {
        return Err(invalid("persistent encoding length mismatch"));
    }
    Ok(result)
}
fn bytes(values: &[f64]) -> Result<Vec<u8>, ApiError> {
    encode(values.len(), values.iter().map(|v| v.to_ne_bytes()))
}
fn account_readback(
    result: Vec<f64>,
    stats: &mut TileGpuStats64,
    measurements: &mut PersistentMeasurements64,
) -> Result<Vec<f64>, ApiError> {
    // The device-to-host copy already succeeded, even if actual host capacity
    // subsequently refuses this output. Preserve that factual receipt first.
    let bytes = result.len() as u64 * 8;
    stats.downloaded_bytes += bytes;
    measurements.downloaded_bytes += bytes;
    capacity_bytes(&result, result.len())?;
    Ok(result)
}
fn upload_counted(
    arena: &mut KernelArena,
    stats: &mut TileGpuStats64,
    measurements: &mut PersistentMeasurements64,
    bytes: &[u8],
) -> Result<usize, ApiError> {
    let id = arena.upload(bytes)?;
    stats.uploaded_bytes += bytes.len() as u64;
    measurements.uploaded_bytes += bytes.len() as u64;
    // This owner never frees or rewrites a payload before close.
    measurements.retained_allocation_peak_bytes += bytes.len();
    stats.peak_payload_bytes = measurements.retained_allocation_peak_bytes;
    Ok(id)
}
fn read_counted(
    arena: &KernelArena,
    stats: &mut TileGpuStats64,
    measurements: &mut PersistentMeasurements64,
    id: usize,
) -> Result<Vec<f64>, ApiError> {
    let result = arena.read_f64(id)?;
    account_readback(result, stats, measurements)
}
fn observation_descriptor(words: [u64; 9]) -> [u8; 72] {
    let mut bytes = [0u8; 72];
    for (i, word) in words.into_iter().enumerate() {
        bytes[i * 8..(i + 1) * 8].copy_from_slice(&word.to_ne_bytes());
    }
    bytes
}
fn checked_sums(raw: Vec<f64>, traces: usize) -> Result<Vec<[f64; 3]>, ApiError> {
    if traces.checked_mul(3) != Some(raw.len()) || raw.iter().any(|v| !v.is_finite()) {
        return Err(invalid("persistent raw sums shape/finite refusal"));
    }
    let raw_bytes = capacity_bytes(&raw, raw.len())?;
    let mut sums = Vec::<[f64; 3]>::new();
    sums.try_reserve_exact(traces)
        .map_err(|_| invalid("persistent typed sums allocation"))?;
    let typed_bytes = capacity_bytes(&sums, traces)?;
    let admitted = traces
        .checked_mul(48)
        .ok_or_else(|| invalid("persistent sum overlap overflow"))?;
    if raw_bytes
        .checked_add(typed_bytes)
        .is_none_or(|actual| actual > admitted)
    {
        return Err(invalid("persistent actual sum overlap exceeds precharge"));
    }
    sums.extend_from_slice(raw.as_chunks::<3>().0);
    Ok(sums)
}
pub struct PersistentTileKernel64 {
    arena: Option<KernelArena>,
    module: usize,
    ids: [usize; 12],
    yee: usize,
    sources: [usize; 32],
    source_counts: [usize; 2],
    value_ids: [[usize; 2]; 2],
    basis_ids: [usize; 2],
    source_identity: u64,
    first_output_step: u64,
    lengths: [usize; 2],
    observations: [usize; 32],
    sum_ids: [usize; 2],
    traces: usize,
    progress: Progress,
    costs: PersistentCosts64,
    limits: PersistentLimits64,
    start: Instant,
    stats: TileGpuStats64,
    cleanup: Option<Result<(), String>>,
    measurements: PersistentMeasurements64,
    #[cfg(feature = "resident-test-hooks")]
    fault: Option<PersistentFault64>,
}
impl PersistentTileKernel64 {
    pub fn new(
        device: i32,
        input: &PersistentInput64<'_>,
        limits: PersistentLimits64,
        architecture: CanonicalArchitecture,
    ) -> Result<Self, ApiError> {
        let start = Instant::now();
        let costs = input.validate(limits)?;
        resource_probe(device)?.admit_allocation(
            costs.device_bytes,
            limits.device_bytes,
            limits.reserve,
        )?;
        let arena = KernelArena::create(device)?;
        let mut owner = Self {
            arena: Some(arena),
            module: 0,
            ids: [0; 12],
            yee: 0,
            sources: [0; 32],
            source_counts: [input.magnetic_indices.len(), input.electric_indices.len()],
            value_ids: [[0; 2]; 2],
            basis_ids: [0; 2],
            source_identity: input.source_identity,
            first_output_step: input.first_output_step,
            lengths: [input.yee.h.len(), input.yee.e.len()],
            observations: [0; 32],
            sum_ids: [0; 2],
            traces: input.trace_indices.len(),
            progress: Progress {
                state: ResidentState64::Ready,
                completed: 0,
                steps: 64,
                failure: None,
            },
            costs,
            limits,
            start,
            stats: TileGpuStats64::default(),
            cleanup: None,
            measurements: PersistentMeasurements64::default(),
            #[cfg(feature = "resident-test-hooks")]
            fault: None,
        };
        if let Err(error) = owner.initialize(input, architecture) {
            owner.progress.poison(&error);
            let cleanup = owner.close();
            return Err(ApiError::new(
                error.code,
                format!("persistent initialization: {error:?}; explicit cleanup: {cleanup:?}"),
            ));
        }
        Ok(owner)
    }
    fn deadline(&self) -> Result<(), ApiError> {
        if self.start.elapsed().as_secs_f64() > self.limits.deadline_seconds {
            return Err(invalid("persistent cooperative deadline"));
        }
        Ok(())
    }
    fn initialize(
        &mut self,
        input: &PersistentInput64<'_>,
        architecture: CanonicalArchitecture,
    ) -> Result<(), ApiError> {
        self.deadline()?;
        let selected = observation_image(architecture);
        let arena = self.arena.as_mut().expect("live owner");
        self.module = arena.load_fixed_ptx(selected.ptx)?;
        self.stats.image = Some(selected.provenance);
        self.stats.context_module_seconds = self.start.elapsed().as_secs_f64();
        arena.resource_snapshot()?.admit_allocation(
            self.costs.device_bytes,
            self.limits.device_bytes,
            self.limits.reserve,
        )?;
        let clock = Instant::now();
        let p = &input.yee;
        let payloads = [
            encode(p.layout.len(), p.layout.iter().map(|v| v.to_ne_bytes()))?,
            bytes(p.widths)?,
            bytes(p.sh)?,
            bytes(p.ie)?,
            bytes(p.ca)?,
            bytes(p.cb)?,
            bytes(p.profiles)?,
            encode(p.pec.len(), p.pec.iter().map(|&v| [v]))?,
            bytes(p.e)?,
            bytes(p.h)?,
            bytes(p.he)?,
            bytes(p.hh)?,
        ];
        let mut yee = [0u8; 104];
        for (i, payload) in payloads.iter().enumerate() {
            self.ids[i] = upload_counted(arena, &mut self.stats, &mut self.measurements, payload)?;
            yee[i * 8..(i + 1) * 8].copy_from_slice(&arena.pointer(self.ids[i])?.to_ne_bytes());
        }
        yee[96..].copy_from_slice(&p.dt.to_ne_bytes());
        self.yee = upload_counted(arena, &mut self.stats, &mut self.measurements, &yee)?;
        let mut index_ids = [0; 2];
        for (field, indices) in [input.magnetic_indices, input.electric_indices]
            .into_iter()
            .enumerate()
        {
            index_ids[field] = upload_counted(
                arena,
                &mut self.stats,
                &mut self.measurements,
                &encode(indices.len(), indices.iter().map(|v| v.to_ne_bytes()))?,
            )?;
        }
        for slot in 0..2 {
            for (field, &index_id) in index_ids.iter().enumerate() {
                self.value_ids[slot][field] = upload_counted(
                    arena,
                    &mut self.stats,
                    &mut self.measurements,
                    &zero_bytes(self.source_counts[field] * 8 * 8)?,
                )?;
                for sample in 0..8 {
                    let words = [
                        arena.pointer(self.ids[if field == 0 { 9 } else { 8 }])?,
                        arena.pointer(index_id)?,
                        arena.pointer(self.value_ids[slot][field])?,
                        self.source_counts[field] as u64,
                        (sample * self.source_counts[field]) as u64,
                        self.lengths[field] as u64,
                    ];
                    self.sources[slot * 16 + sample * 2 + field] = upload_counted(
                        arena,
                        &mut self.stats,
                        &mut self.measurements,
                        &encode(6, words.into_iter().map(|v| v.to_ne_bytes()))?,
                    )?;
                }
            }
            self.basis_ids[slot] = upload_counted(
                arena,
                &mut self.stats,
                &mut self.measurements,
                &zero_bytes(8 * 48)?,
            )?;
        }
        let trace_id = upload_counted(
            arena,
            &mut self.stats,
            &mut self.measurements,
            &encode(
                self.traces,
                input.trace_indices.iter().map(|v| v.to_ne_bytes()),
            )?,
        )?;
        let divisor_id = upload_counted(
            arena,
            &mut self.stats,
            &mut self.measurements,
            &bytes(input.divisors)?,
        )?;
        for bank in 0..2 {
            self.sum_ids[bank] = upload_counted(
                arena,
                &mut self.stats,
                &mut self.measurements,
                &zero_bytes(self.traces * 24)?,
            )?;
            for slot in 0..2 {
                for sample in 0..8 {
                    let basis = arena
                        .pointer(self.basis_ids[slot])?
                        .checked_add((sample * 48) as u64)
                        .ok_or_else(|| invalid("persistent basis pointer overflow"))?;
                    let d = observation_descriptor([
                        arena.pointer(self.ids[8])?,
                        arena.pointer(self.ids[9])?,
                        arena.pointer(trace_id)?,
                        arena.pointer(divisor_id)?,
                        arena.pointer(self.sum_ids[bank])?,
                        basis,
                        self.lengths[1] as u64,
                        self.lengths[0] as u64,
                        self.traces as u64,
                    ]);
                    self.observations[bank * 16 + slot * 8 + sample] =
                        upload_counted(arena, &mut self.stats, &mut self.measurements, &d)?;
                }
            }
        }
        if self.measurements.uploaded_bytes != self.costs.device_bytes as u64 {
            return Err(invalid("persistent initial allocation accounting"));
        }
        self.stats.peak_host_staging_bytes = self.costs.host_bytes;
        self.stats.upload_seconds = clock.elapsed().as_secs_f64();
        self.deadline()
    }
    pub fn costs(&self) -> PersistentCosts64 {
        self.costs
    }
    pub fn stats(&self) -> &TileGpuStats64 {
        &self.stats
    }
    pub fn measurements(&self) -> &PersistentMeasurements64 {
        &self.measurements
    }
    /// Arming does not launch or alter numerical data. Invalid arming is read-only.
    #[cfg(feature = "resident-test-hooks")]
    pub fn arm_fault(&mut self, fault: PersistentFault64) -> Result<(), ApiError> {
        self.progress.ready(false)?;
        if self.progress.completed != 0 || self.stats.launches != 0 || self.fault.is_some() {
            return Err(invalid("persistent fault arm state/source gate"));
        }
        self.fault = Some(fault);
        Ok(())
    }
    #[cfg(feature = "resident-test-hooks")]
    fn fault_after(&self, point: PersistentFault64) -> Result<(), ApiError> {
        if self.fault == Some(point) {
            return Err(invalid("injected persistent stage failure"));
        }
        Ok(())
    }
    pub fn state(&self) -> ResidentState64 {
        self.progress.state
    }
    pub fn last_error(&self) -> Option<&str> {
        self.progress.failure.as_deref()
    }
    pub fn cleanup_outcome(&self) -> Option<&Result<(), String>> {
        self.cleanup.as_ref()
    }
    /// Validates the complete next batch before any refill. No intermediate readback.
    pub fn execute_batch(&mut self, batch: &PersistentBatch64<'_>) -> Result<(), ApiError> {
        let result = self.execute_impl(batch);
        if let Err(error) = &result {
            self.progress.poison(error);
        }
        result
    }
    fn execute_impl(&mut self, batch: &PersistentBatch64<'_>) -> Result<(), ApiError> {
        self.progress.ready(false)?;
        self.deadline()?;
        validate_batch(
            batch,
            self.source_identity,
            self.first_output_step,
            self.progress.completed,
            self.source_counts,
        )?;
        // All temporary encodings are admitted and complete before the first write.
        let magnetic = bytes(batch.magnetic_values)?;
        let electric = bytes(batch.electric_values)?;
        let bases = encode(
            48,
            batch
                .bases
                .iter()
                .flatten()
                .flatten()
                .map(|v| v.to_ne_bytes()),
        )?;
        let slot = self.progress.completed % 2;
        let bank = self.progress.completed / 32;
        let arena = self.arena.as_ref().expect("live ready owner");
        write_counted(
            arena,
            &mut self.stats,
            &mut self.measurements,
            self.value_ids[slot][0],
            &magnetic,
        )?;
        #[cfg(feature = "resident-test-hooks")]
        if self.progress.completed == 0 {
            self.fault_after(PersistentFault64::AfterMagneticRefill)?;
        }
        write_counted(
            arena,
            &mut self.stats,
            &mut self.measurements,
            self.value_ids[slot][1],
            &electric,
        )?;
        write_counted(
            arena,
            &mut self.stats,
            &mut self.measurements,
            self.basis_ids[slot],
            &bases,
        )?;
        #[cfg(feature = "resident-test-hooks")]
        if self.progress.completed == 32 {
            self.fault_after(PersistentFault64::AtSecondWindow)?;
        }
        if self.progress.completed == 0 {
            let clock = Instant::now();
            let result = arena.begin_timing();
            self.measurements.timing_start_fence_host_seconds += clock.elapsed().as_secs_f64();
            result?;
        }
        for sample in 0..8 {
            for field in 0..2 {
                self.deadline()?;
                let clock = Instant::now();
                // SAFETY: Private fixed image, validated104B descriptor, complete
                // live allocations and H/source/E/source ordering on the owned stream.
                let result = unsafe {
                    arena.launch_descriptor(
                        self.module,
                        if field == 0 {
                            "harp_f64_h"
                        } else {
                            "harp_f64_e"
                        },
                        self.yee,
                        self.lengths[field],
                    )
                };
                self.measurements.yee_launch_host_seconds += clock.elapsed().as_secs_f64();
                result?;
                self.stats.launches += 1;
                self.deadline()?;
                let clock = Instant::now();
                // SAFETY: Checked48B immutable descriptor points to exact8-slice
                // slot, unique bounded indices and finite ordered refill values.
                let result = unsafe {
                    arena.launch_descriptor(
                        self.module,
                        "harp_temporal_f64_add",
                        self.sources[slot * 16 + sample * 2 + field],
                        self.source_counts[field],
                    )
                };
                self.measurements.source_launch_host_seconds += clock.elapsed().as_secs_f64();
                result?;
                self.stats.launches += 1;
            }
            self.deadline()?;
            let clock = Instant::now();
            // SAFETY: Checked72B descriptor selects private bank/window and slot.
            // Each trace owns3 sums; completion of E/source precedes observation.
            let result = unsafe {
                arena.launch_descriptor(
                    self.module,
                    "harp_resident_f64_observe",
                    self.observations[bank * 16 + slot * 8 + sample],
                    self.traces,
                )
            };
            self.measurements.accumulation_launch_host_seconds += clock.elapsed().as_secs_f64();
            result?;
            self.stats.launches += 1;
            #[cfg(feature = "resident-test-hooks")]
            if self.progress.completed == 0 && sample == 0 {
                self.fault_after(PersistentFault64::AfterAccumulation)?;
            }
        }
        self.deadline()?;
        self.progress.completed += 1;
        Ok(())
    }
    /// Single complete fenced endpoint. No certificate, physical validation or timing claim.
    pub fn finish(&mut self) -> Result<PersistentOutput64, ApiError> {
        match self.finish_impl() {
            Ok(output) => {
                self.progress.state = ResidentState64::Finished;
                Ok(output)
            }
            Err(error) => {
                self.progress.poison(&error);
                Err(error)
            }
        }
    }
    fn finish_impl(&mut self) -> Result<PersistentOutput64, ApiError> {
        self.progress.ready(true)?;
        if self.stats.launches != 2560 {
            return Err(invalid("persistent exact launch accounting"));
        }
        self.deadline()?;
        let arena = self.arena.as_ref().expect("live ready owner");
        let fence_clock = Instant::now();
        let interval = arena.finish_timing();
        self.measurements.completion_fence_host_seconds += fence_clock.elapsed().as_secs_f64();
        let interval = interval?;
        if !interval.is_finite() || interval < 0. {
            return Err(invalid("persistent invalid event interval"));
        }
        self.measurements.gpu_event_interval_seconds = Some(interval);
        // stats.kernel_seconds remains unmeasured: this interval includes host gaps.
        self.deadline()?;
        let readback = Instant::now();
        let output = TemporalOutput64 {
            electric: read_counted(arena, &mut self.stats, &mut self.measurements, self.ids[8])?,
            magnetic: read_counted(arena, &mut self.stats, &mut self.measurements, self.ids[9])?,
            electric_history: read_counted(
                arena,
                &mut self.stats,
                &mut self.measurements,
                self.ids[10],
            )?,
            magnetic_history: read_counted(
                arena,
                &mut self.stats,
                &mut self.measurements,
                self.ids[11],
            )?,
        };
        let clock = Instant::now();
        let raw0 = read_counted(
            arena,
            &mut self.stats,
            &mut self.measurements,
            self.sum_ids[0],
        );
        self.measurements.sum_readback_host_seconds += clock.elapsed().as_secs_f64();
        let raw0 = raw0?;
        #[cfg(feature = "resident-test-hooks")]
        self.fault_after(PersistentFault64::AfterFirstSumReadback)?;
        let first = checked_sums(raw0, self.traces)?;
        let clock = Instant::now();
        let raw1 = read_counted(
            arena,
            &mut self.stats,
            &mut self.measurements,
            self.sum_ids[1],
        );
        self.measurements.sum_readback_host_seconds += clock.elapsed().as_secs_f64();
        let second = checked_sums(raw1?, self.traces)?;
        let raw_sums = [first, second];
        if self.measurements.downloaded_bytes != self.costs.download_bytes as u64 {
            return Err(invalid("persistent observed readback/accounting mismatch"));
        }
        self.stats.staging_io = arena.staging_io_timing();
        self.stats.readback_scatter_pack_seconds = readback.elapsed().as_secs_f64();
        self.deadline()?;
        if [
            &output.electric,
            &output.magnetic,
            &output.electric_history,
            &output.magnetic_history,
        ]
        .iter()
        .any(|v| v.iter().any(|x| !x.is_finite()))
        {
            return Err(invalid("nonfinite persistent endpoint"));
        }
        Ok(PersistentOutput64 {
            endpoint: output,
            raw_sums,
        })
    }
    /// Explicitly release all resources; preserve the original cleanup outcome.
    /// A failed close is never represented as success, even if Drop later recovers.
    pub fn close(&mut self) -> Result<(), ApiError> {
        if let Some(outcome) = &self.cleanup {
            return outcome.clone().map_err(|s| invalid(&s));
        }
        let close_clock = Instant::now();
        let result = self.arena.take().expect("unclosed owner").close();
        self.measurements.close_host_seconds += close_clock.elapsed().as_secs_f64();
        self.cleanup = Some(result.as_ref().map(|_| ()).map_err(|e| format!("{e:?}")));
        match &result {
            Ok(()) => self.progress.state = ResidentState64::Closed,
            Err(error) => self.progress.poison(error),
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const BASES: [[[f64; 3]; 2]; 8] = [[[1., 0.5, -0.25], [1., -0.5, 0.25]]; 8];
    fn limits() -> PersistentLimits64 {
        PersistentLimits64 {
            device_bytes: 128 * 1024 * 1024,
            reserve: 1024 * 1024 * 1024,
            max_launches: 2560,
            deadline_seconds: 25.,
        }
    }
    struct Fixture {
        layout: [i32; 31],
        widths: Vec<f64>,
        e: Vec<f64>,
        h: Vec<f64>,
        he: Vec<f64>,
        hh: Vec<f64>,
        profiles: Vec<f64>,
        pec: Vec<u8>,
    }
    impl Fixture {
        fn new() -> Self {
            let mut layout = [0; 31];
            layout[..3].copy_from_slice(&[24; 3]);
            layout[28..].copy_from_slice(&[0, 24, 48]);
            let (mut ne, mut nh) = (0, 0);
            for c in 0..3 {
                layout[13 + c] = ne;
                layout[25 + c] = nh;
                let (mut ec, mut hc) = (1, 1);
                for a in 0..3 {
                    let ed = 24 - i32::from(a != c);
                    let hd = 24 + i32::from(a == c);
                    layout[4 + 3 * c + a] = ed;
                    layout[16 + 3 * c + a] = hd;
                    ec *= ed;
                    hc *= hd;
                }
                ne += ec;
                nh += hc;
            }
            Self {
                layout,
                widths: vec![1.; 72],
                e: vec![1.; ne as usize],
                h: vec![1.; nh as usize],
                he: vec![0.; 2 * ne as usize],
                hh: vec![0.; 2 * nh as usize],
                profiles: vec![0.; 441],
                pec: vec![0; ne as usize],
            }
        }
        fn input(&self) -> PersistentInput64<'_> {
            PersistentInput64 {
                yee: TileInput {
                    layout: &self.layout,
                    electric: true,
                    dt: 0.25e-12,
                    widths: &self.widths,
                    sh: &self.h,
                    ie: &self.e,
                    ca: &self.e,
                    cb: &self.e,
                    profiles: &self.profiles,
                    pec: &self.pec,
                    e: &self.e,
                    h: &self.h,
                    he: &self.he,
                    hh: &self.hh,
                    owned: &[],
                    packet_bytes: 12,
                    host_budget: 256 * 1024 * 1024,
                },
                electric_indices: &[0, 2],
                magnetic_indices: &[0],
                trace_indices: &[0, 38088, 0, 81287],
                divisors: &[1.; 4],
                source_identity: 7,
                first_output_step: 2,
            }
        }
    }
    fn batch(index: usize) -> PersistentBatch64<'static> {
        PersistentBatch64 {
            source_identity: 7,
            batch_index: index,
            source_input_start_step: 1 + index as u64 * 8,
            electric_values: &[0.; 16],
            magnetic_values: &[0.; 8],
            bases: &BASES,
        }
    }
    #[test]
    fn simultaneous_ledger_has_two_slots_two_banks_and_no_512_slice_storage() {
        let f = Fixture::new();
        let mut input = f.input();
        let c = input.validate(limits()).unwrap();
        let base = input.yee.validate().unwrap();
        assert_eq!(
            c.device_bytes,
            base.device_bytes + 3 * 136 + 1536 + 4 * 64 + 768 + 2304
        );
        assert_eq!(c.launches, 2560);
        assert_eq!(c.download_bytes, 81288 * 24 + 4 * 48);
        input.yee.host_budget = c.host_bytes;
        assert!(input.validate(limits()).is_ok());
        input.yee.host_budget -= 1;
        assert!(input.validate(limits()).is_err());
        let input = f.input();
        let mut l = limits();
        l.device_bytes = c.device_bytes;
        assert!(input.validate(l).is_ok());
        l.device_bytes -= 1;
        assert!(input.validate(l).is_err());
    }
    #[test]
    fn constructor_preflight_rejects_profile_maps_coefficients_and_limits() {
        let f = Fixture::new();
        let input = f.input();
        for cap in [0, 40, 2559, 2561] {
            let mut l = limits();
            l.max_launches = cap;
            assert!(input.validate(l).is_err());
        }
        for seconds in [0., -1., 25.01, f64::NAN] {
            let mut l = limits();
            l.deadline_seconds = seconds;
            assert!(input.validate(l).is_err());
        }
        let mut input = f.input();
        input.electric_indices = &[1, 1];
        assert!(input.validate(limits()).is_err());
        input = f.input();
        input.magnetic_indices = &[43200];
        assert!(input.validate(limits()).is_err());
        input = f.input();
        input.trace_indices = &[81288];
        input.divisors = &[1.];
        assert!(input.validate(limits()).is_err());
        input = f.input();
        input.first_output_step = u64::MAX;
        assert!(input.validate(limits()).is_err());
        input = f.input();
        input.yee.packet_bytes = usize::MAX;
        assert!(input.validate(limits()).is_err());
        let mut f = Fixture::new();
        f.layout[0] = 48;
        assert!(f.input().validate(limits()).is_err());
        let mut f = Fixture::new();
        f.e[0] = f64::NAN;
        assert!(f.input().validate(limits()).is_err());
    }
    #[test]
    fn every_batch_has_exact_immutable_identity_and_absolute_source_clock() {
        for next in 0..64 {
            assert!(validate_batch(&batch(next), 7, 2, next, [1, 2]).is_ok());
        }
        let mut b = batch(0);
        b.source_identity = 8;
        assert!(validate_batch(&b, 7, 2, 0, [1, 2]).is_err());
        b = batch(0);
        b.source_input_start_step = 2;
        assert!(validate_batch(&b, 7, 2, 0, [1, 2]).is_err());
        b = batch(0);
        assert!(validate_batch(&b, 7, 2, 1, [1, 2]).is_err());
        b = batch(64);
        assert!(validate_batch(&b, 7, 2, 64, [1, 2]).is_err());
        b = batch(0);
        b.electric_values = &[0.; 15];
        assert!(validate_batch(&b, 7, 2, 0, [1, 2]).is_err());
        b = batch(0);
        b.magnetic_values = &[f64::INFINITY; 8];
        assert!(validate_batch(&b, 7, 2, 0, [1, 2]).is_err());
        let mut bases = BASES;
        bases[7][1][2] = f64::NAN;
        b = batch(0);
        b.bases = &bases;
        assert!(validate_batch(&b, 7, 2, 0, [1, 2]).is_err());
    }
    fn terminal(state: ResidentState64) -> PersistentTileKernel64 {
        PersistentTileKernel64 {
            arena: None,
            module: 0,
            ids: [0; 12],
            yee: 0,
            sources: [0; 32],
            source_counts: [1, 2],
            value_ids: [[0; 2]; 2],
            basis_ids: [0; 2],
            source_identity: 7,
            first_output_step: 2,
            lengths: [43200, 38088],
            observations: [0; 32],
            sum_ids: [0; 2],
            traces: 4,
            progress: Progress {
                state,
                completed: 0,
                steps: 64,
                failure: None,
            },
            costs: PersistentCosts64 {
                device_bytes: 0,
                host_bytes: 0,
                launches: 2560,
                download_bytes: 0,
            },
            limits: limits(),
            start: Instant::now(),
            stats: TileGpuStats64::default(),
            cleanup: Some(Ok(())),
            measurements: PersistentMeasurements64::default(),
            #[cfg(feature = "resident-test-hooks")]
            fault: None,
        }
    }
    #[test]
    fn invalid_batch_poison_and_terminal_states_never_reach_native_access() {
        let mut p = terminal(ResidentState64::Ready);
        assert!(p.execute_batch(&batch(1)).is_err());
        assert_eq!(p.state(), ResidentState64::Failed);
        assert!(p.finish().is_err());
        assert!(p.execute_batch(&batch(0)).is_err());
        assert!(p.close().is_ok());
        for state in [
            ResidentState64::Failed,
            ResidentState64::Finished,
            ResidentState64::Closed,
        ] {
            let mut p = terminal(state);
            assert!(p.finish().is_err());
            assert!(p.execute_batch(&batch(0)).is_err());
            assert_eq!(p.stats().launches, 0);
            assert_eq!(p.measurements().downloaded_bytes, 0);
        }
    }
    #[test]
    fn actual_capacity_refusal_preserves_successful_copy_facts() {
        let mut stats = TileGpuStats64::default();
        let mut m = PersistentMeasurements64::default();
        record_refill(Ok(()), 64, &mut stats, &mut m).unwrap();
        assert!(
            record_refill(
                Err(invalid("injected transfer failure")),
                64,
                &mut stats,
                &mut m
            )
            .is_err()
        );
        assert_eq!(stats.uploaded_bytes, 64);
        assert_eq!(m.uploaded_bytes, 64);
        assert_eq!(m.retained_allocation_peak_bytes, 0);
        let mut v = Vec::with_capacity(32);
        v.extend_from_slice(&[1.; 6]);
        assert!(account_readback(v, &mut stats, &mut m).is_err());
        assert_eq!(m.downloaded_bytes, 48);
        let mut v = Vec::with_capacity(32);
        v.extend_from_slice(&[1.; 6]);
        assert!(checked_sums(v, 2).is_err());
        assert!(encode(1, [[0u8; 8]; 2].into_iter()).is_err());
        assert!(encode(2, [[0u8; 8]; 1].into_iter()).is_err());
    }
    #[cfg(feature = "resident-test-hooks")]
    #[test]
    fn refill_window_accumulation_and_partial_read_faults_are_closed_and_sticky() {
        for fault in [
            PersistentFault64::AfterMagneticRefill,
            PersistentFault64::AtSecondWindow,
            PersistentFault64::AfterAccumulation,
            PersistentFault64::AfterFirstSumReadback,
        ] {
            let mut p = terminal(ResidentState64::Ready);
            p.arm_fault(fault).unwrap();
            assert!(p.arm_fault(fault).is_err());
            let error = p.fault_after(fault).unwrap_err();
            p.progress.poison(&error);
            assert!(p.execute_batch(&batch(0)).is_err());
            assert!(p.finish().is_err());
            assert!(p.close().is_ok());
        }
        let mut p = terminal(ResidentState64::Ready);
        p.stats.launches = 1;
        assert!(p.arm_fault(PersistentFault64::AfterAccumulation).is_err());
        let mut p = terminal(ResidentState64::Failed);
        p.cleanup = Some(Err("failed fence".into()));
        assert!(p.close().is_err());
        assert!(p.close().is_err());
    }
}
