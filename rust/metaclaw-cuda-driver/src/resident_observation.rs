//! Distinct eight-sample, forty-launch fixed-image observational leaf. This raw endpoint is not a HARP certificate.
//! Deadlines are cooperative launch/readback gates, not cancellation of a CUDA call.
use crate::{
    canonical::{TileGpuStats64, invalid},
    driver::{KernelArena, resource_probe},
    fixed_image::{CanonicalArchitecture, observation_image},
    resident::{ResidentInput64, ResidentLimits64, ResidentState64},
    temporal::TemporalOutput64,
};
use metaclaw_contracts::ApiError;
use std::time::Instant;

pub struct ObservationInput64<'a> {
    pub resident: ResidentInput64<'a>,
    /// Concatenated E then H index domain; duplicates have independent sum slots.
    pub trace_indices: &'a [u64],
    pub divisors: &'a [f64],
    /// Chronological [sample][E/H][DC, cos, sin]. Host owns exact clocks and Gram tests.
    pub bases: &'a [[[f64; 3]; 2]; 8],
}
#[derive(Clone, Copy, Debug)]
pub struct ObservationLimits64 {
    pub device_bytes: usize,
    pub reserve: usize,
    pub max_launches: u64,
    pub deadline_seconds: f64,
}
impl ObservationLimits64 {
    fn resident(self) -> Result<ResidentLimits64, ApiError> {
        if self.max_launches != 40 {
            return Err(invalid("observation requires distinct forty-launch cap"));
        }
        Ok(ResidentLimits64 {
            device_bytes: self.device_bytes,
            reserve: self.reserve,
            max_launches: 32,
            deadline_seconds: self.deadline_seconds,
        })
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ObservationCosts64 {
    pub device_bytes: usize,
    pub host_bytes: usize,
    pub launches: u64,
    pub download_bytes: usize,
}
impl ObservationInput64<'_> {
    pub fn validate(&self, limits: ObservationLimits64) -> Result<ObservationCosts64, ApiError> {
        let r = &self.resident;
        if r.steps != 8 || r.electric_indices.is_empty() || r.magnetic_indices.is_empty() {
            return Err(invalid(
                "observation requires eight source-driven steps and both source maps",
            ));
        }
        let base = r.validate(limits.resident()?)?;
        let traces = self.trace_indices.len();
        if !(1..=83880).contains(&traces)
            || self.divisors.len() != traces
            || self
                .trace_indices
                .iter()
                .any(|&i| i >= (r.yee.e.len() + r.yee.h.len()) as u64)
            || self.divisors.iter().any(|v| !v.is_finite() || *v <= 0.)
            || self
                .bases
                .iter()
                .flatten()
                .any(|v| v[0] != 1. || v.iter().any(|x| !x.is_finite()))
        {
            return Err(invalid(
                "observation trace/index/divisor/basis shape/finite gate",
            ));
        }
        // Eight immutable 72B descriptors and eight six-scalar (48B) bases.
        let observation_bytes = traces * 40 + 8 * 48 + 8 * 72;
        let device_bytes = base
            .device_bytes
            .checked_add(observation_bytes)
            .ok_or_else(|| invalid("observation device bytes overflow"))?;
        let image_bytes = [CanonicalArchitecture::Sm89, CanonicalArchitecture::Sm86]
            .into_iter()
            .map(|a| observation_image(a).ptx.len())
            .max()
            .unwrap();
        // In addition to baseline caller/encoding/endpoint accounting, charge 32MiB
        // caller preparation/oracle allowance, map+encoded+zero upload overlap,
        // flat and typed raw-sum readbacks, and the complete observation image.
        let host_bytes = base
            .host_bytes
            .checked_add(32 * 1024 * 1024)
            .and_then(|n| n.checked_add(observation_bytes * 3))
            .and_then(|n| n.checked_add(traces * 48))
            .and_then(|n| n.checked_add(image_bytes * 2))
            .ok_or_else(|| invalid("observation host bytes overflow"))?;
        let download_bytes = base.download_bytes + traces * 24;
        if device_bytes > limits.device_bytes || host_bytes > r.yee.host_budget {
            return Err(invalid("observation simultaneous host/device budget"));
        }
        Ok(ObservationCosts64 {
            device_bytes,
            host_bytes,
            launches: 40,
            download_bytes,
        })
    }
}
/// Raw sums and endpoint only; these carry no HARP observer/source authority.
pub struct ObservationOutput64 {
    pub endpoint: TemporalOutput64,
    pub raw_sums: Vec<[f64; 3]>,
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
            return Err(invalid("observation state/step order"));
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
pub struct ObservationMeasurements64 {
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
pub enum ObservationFault64 {
    AfterAccumulation,
    DuringSumReadback,
}
// Keep actual Vec capacities inside the already admitted logical allocation
// ledger. An allocator rounding upward is a refusal, never an implicit budget rise.
fn capacity_bytes<T>(values: &Vec<T>, admitted_elements: usize) -> Result<usize, ApiError> {
    let actual = values
        .capacity()
        .checked_mul(core::mem::size_of::<T>())
        .ok_or_else(|| invalid("observation actual capacity overflow"))?;
    let admitted = admitted_elements
        .checked_mul(core::mem::size_of::<T>())
        .ok_or_else(|| invalid("observation admitted capacity overflow"))?;
    if actual > admitted {
        return Err(invalid("observation actual capacity exceeds precharge"));
    }
    Ok(actual)
}
fn encode<const N: usize>(
    n: usize,
    values: impl Iterator<Item = [u8; N]>,
) -> Result<Vec<u8>, ApiError> {
    let count = n
        .checked_mul(N)
        .ok_or_else(|| invalid("observation encoding overflow"))?;
    let mut result = Vec::new();
    result
        .try_reserve_exact(count)
        .map_err(|_| invalid("observation encoding allocation"))?;
    capacity_bytes(&result, count)?;
    for word in values {
        if result.len().checked_add(N).is_none_or(|end| end > count) {
            return Err(invalid("observation encoding exceeds admitted length"));
        }
        result.extend_from_slice(&word);
    }
    if result.len() != count {
        return Err(invalid("observation encoding length mismatch"));
    }
    Ok(result)
}
fn bytes(values: &[f64]) -> Result<Vec<u8>, ApiError> {
    encode(values.len(), values.iter().map(|v| v.to_ne_bytes()))
}
fn account_readback(
    result: Vec<f64>,
    stats: &mut TileGpuStats64,
    measurements: &mut ObservationMeasurements64,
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
    measurements: &mut ObservationMeasurements64,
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
    measurements: &mut ObservationMeasurements64,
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
        return Err(invalid("observation raw sums shape/finite refusal"));
    }
    let raw_bytes = capacity_bytes(&raw, raw.len())?;
    let mut sums = Vec::<[f64; 3]>::new();
    sums.try_reserve_exact(traces)
        .map_err(|_| invalid("observation typed sums allocation"))?;
    let typed_bytes = capacity_bytes(&sums, traces)?;
    let admitted = traces
        .checked_mul(48)
        .ok_or_else(|| invalid("observation sum overlap overflow"))?;
    if raw_bytes
        .checked_add(typed_bytes)
        .is_none_or(|actual| actual > admitted)
    {
        return Err(invalid("observation actual sum overlap exceeds precharge"));
    }
    sums.extend_from_slice(raw.as_chunks::<3>().0);
    Ok(sums)
}
pub struct ObservationTileKernel64 {
    arena: Option<KernelArena>,
    module: usize,
    ids: [usize; 12],
    yee: usize,
    sources: [Option<(usize, usize)>; 16],
    lengths: [usize; 2],
    observations: [usize; 8],
    sum_id: usize,
    traces: usize,
    progress: Progress,
    costs: ObservationCosts64,
    limits: ObservationLimits64,
    start: Instant,
    stats: TileGpuStats64,
    cleanup: Option<Result<(), String>>,
    measurements: ObservationMeasurements64,
    #[cfg(feature = "resident-test-hooks")]
    fault: Option<ObservationFault64>,
}
impl ObservationTileKernel64 {
    pub fn new(
        device: i32,
        input: &ObservationInput64<'_>,
        limits: ObservationLimits64,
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
            sources: [None; 16],
            lengths: [input.resident.yee.h.len(), input.resident.yee.e.len()],
            observations: [0; 8],
            sum_id: 0,
            traces: input.trace_indices.len(),
            progress: Progress {
                state: ResidentState64::Ready,
                completed: 0,
                steps: input.resident.steps,
                failure: None,
            },
            costs,
            limits,
            start,
            stats: TileGpuStats64::default(),
            cleanup: None,
            measurements: ObservationMeasurements64::default(),
            #[cfg(feature = "resident-test-hooks")]
            fault: None,
        };
        if let Err(error) = owner.initialize(input, architecture) {
            owner.progress.poison(&error);
            let cleanup = owner.close();
            return Err(ApiError::new(
                error.code,
                format!("observation initialization: {error:?}; explicit cleanup: {cleanup:?}"),
            ));
        }
        Ok(owner)
    }
    fn deadline(&self) -> Result<(), ApiError> {
        if self.start.elapsed().as_secs_f64() > self.limits.deadline_seconds {
            return Err(invalid("observation cooperative deadline"));
        }
        Ok(())
    }
    fn initialize(
        &mut self,
        input: &ObservationInput64<'_>,
        architecture: CanonicalArchitecture,
    ) -> Result<(), ApiError> {
        self.deadline()?;
        let selected = observation_image(architecture);
        let arena = self.arena.as_mut().expect("live owner");
        self.module = arena.load_fixed_ptx(selected.ptx)?;
        self.stats.image = Some(selected.provenance);
        self.stats.context_module_seconds = self.start.elapsed().as_secs_f64();
        // Context/module overhead can change available memory; admit complete payload again.
        arena.resource_snapshot()?.admit_allocation(
            self.costs.device_bytes,
            self.limits.device_bytes,
            self.limits.reserve,
        )?;
        let upload = Instant::now();
        let p = &input.resident.yee;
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
        let mut descriptor = [0u8; 104];
        for (i, payload) in payloads.iter().enumerate() {
            self.ids[i] = upload_counted(arena, &mut self.stats, &mut self.measurements, payload)?;
            descriptor[i * 8..(i + 1) * 8]
                .copy_from_slice(&arena.pointer(self.ids[i])?.to_ne_bytes());
        }
        descriptor[96..].copy_from_slice(&p.dt.to_ne_bytes());
        self.yee = upload_counted(arena, &mut self.stats, &mut self.measurements, &descriptor)?;
        let source_upload = Instant::now();
        let source_result = (|| -> Result<(), ApiError> {
            for (electric, indices, values) in [
                (
                    false,
                    input.resident.magnetic_indices,
                    input.resident.magnetic_values,
                ),
                (
                    true,
                    input.resident.electric_indices,
                    input.resident.electric_values,
                ),
            ] {
                if indices.is_empty() {
                    continue;
                }
                let index_id = upload_counted(
                    arena,
                    &mut self.stats,
                    &mut self.measurements,
                    &encode(indices.len(), indices.iter().map(|v| v.to_ne_bytes()))?,
                )?;
                let value_id = upload_counted(
                    arena,
                    &mut self.stats,
                    &mut self.measurements,
                    &bytes(values)?,
                )?;
                for step in 0..input.resident.steps {
                    let words = [
                        arena.pointer(self.ids[if electric { 8 } else { 9 }])?,
                        arena.pointer(index_id)?,
                        arena.pointer(value_id)?,
                        indices.len() as u64,
                        (step * indices.len()) as u64,
                        self.lengths[usize::from(electric)] as u64,
                    ];
                    let mut add = [0u8; 48];
                    for (i, word) in words.into_iter().enumerate() {
                        add[i * 8..(i + 1) * 8].copy_from_slice(&word.to_ne_bytes());
                    }
                    self.sources[2 * step + usize::from(electric)] = Some((
                        upload_counted(arena, &mut self.stats, &mut self.measurements, &add)?,
                        indices.len(),
                    ));
                }
            }
            Ok(())
        })();
        self.measurements.source_upload_host_seconds += source_upload.elapsed().as_secs_f64();
        source_result?;
        let index_id = upload_counted(
            arena,
            &mut self.stats,
            &mut self.measurements,
            &encode(
                input.trace_indices.len(),
                input.trace_indices.iter().map(|v| v.to_ne_bytes()),
            )?,
        )?;
        let divisor_id = upload_counted(
            arena,
            &mut self.stats,
            &mut self.measurements,
            &bytes(input.divisors)?,
        )?;
        let mut zeros = Vec::new();
        zeros
            .try_reserve_exact(self.traces * 24)
            .map_err(|_| invalid("observation zero sums allocation"))?;
        capacity_bytes(&zeros, self.traces * 24)?;
        zeros.resize(self.traces * 24, 0u8);
        self.sum_id = upload_counted(arena, &mut self.stats, &mut self.measurements, &zeros)?;
        let basis_id = upload_counted(
            arena,
            &mut self.stats,
            &mut self.measurements,
            &encode(
                48,
                input
                    .bases
                    .iter()
                    .flatten()
                    .flatten()
                    .map(|v| v.to_ne_bytes()),
            )?,
        )?;
        for step in 0..8 {
            let basis = arena
                .pointer(basis_id)?
                .checked_add((step * 48) as u64)
                .ok_or_else(|| invalid("observation basis pointer overflow"))?;
            let descriptor = observation_descriptor([
                arena.pointer(self.ids[8])?,
                arena.pointer(self.ids[9])?,
                arena.pointer(index_id)?,
                arena.pointer(divisor_id)?,
                arena.pointer(self.sum_id)?,
                basis,
                self.lengths[1] as u64,
                self.lengths[0] as u64,
                self.traces as u64,
            ]);
            self.observations[step] =
                upload_counted(arena, &mut self.stats, &mut self.measurements, &descriptor)?;
        }
        if self.measurements.uploaded_bytes != self.costs.device_bytes as u64 {
            return Err(invalid("observation observed upload/accounting mismatch"));
        }
        self.stats.peak_host_staging_bytes = self.costs.host_bytes;
        self.stats.upload_seconds = upload.elapsed().as_secs_f64();
        self.deadline()
    }
    pub fn costs(&self) -> ObservationCosts64 {
        self.costs
    }
    pub fn stats(&self) -> &TileGpuStats64 {
        &self.stats
    }
    pub fn measurements(&self) -> &ObservationMeasurements64 {
        &self.measurements
    }
    /// Arming does not launch or alter numerical data. Invalid arming is read-only.
    #[cfg(feature = "resident-test-hooks")]
    pub fn arm_fault(&mut self, fault: ObservationFault64) -> Result<(), ApiError> {
        self.progress.ready(false)?;
        if self.progress.completed != 0 || self.stats.launches != 0 || self.fault.is_some() {
            return Err(invalid("observation fault arm state/source gate"));
        }
        self.fault = Some(fault);
        Ok(())
    }
    #[cfg(feature = "resident-test-hooks")]
    fn fault_after(&self, point: ObservationFault64) -> Result<(), ApiError> {
        let at_point = match point {
            ObservationFault64::AfterAccumulation => self.progress.completed == 0,
            ObservationFault64::DuringSumReadback => self.progress.completed == 8,
        };
        if at_point && self.fault == Some(point) {
            return Err(invalid("injected observation stage failure"));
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
    /// No intermediate readback/allocation. Ordered H/source/E/source, then accumulation.
    pub fn advance_step(&mut self) -> Result<(), ApiError> {
        let result = self.advance_impl();
        if let Err(error) = &result {
            self.progress.poison(error);
        }
        result
    }
    fn advance_impl(&mut self) -> Result<(), ApiError> {
        self.progress.ready(false)?;
        self.deadline()?;
        if self.progress.completed == 0 {
            let clock = Instant::now();
            let result = self
                .arena
                .as_ref()
                .expect("live ready owner")
                .begin_timing();
            self.measurements.timing_start_fence_host_seconds += clock.elapsed().as_secs_f64();
            result?;
        }
        for electric in [false, true] {
            self.deadline()?;
            let stage = 2 * self.progress.completed + usize::from(electric);
            let arena = self.arena.as_ref().expect("live ready owner");
            let launch_clock = Instant::now();
            // SAFETY: Private fixed Temporal image, exact validated 104-byte ABI,
            // complete live buffers, bounded dimensions; exclusive owner orders
            // H then its correction then E then its correction on the same stream.
            let result = unsafe {
                arena.launch_descriptor(
                    self.module,
                    if electric { "harp_f64_e" } else { "harp_f64_h" },
                    self.yee,
                    self.lengths[usize::from(electric)],
                )
            };
            self.measurements.yee_launch_host_seconds += launch_clock.elapsed().as_secs_f64();
            result?;
            self.stats.launches += 1;
            if let Some((descriptor, count)) = self.sources[stage] {
                self.deadline()?;
                let launch_clock = Instant::now();
                // SAFETY: Exact 48-byte ABI, sorted unique in-range indices and
                // exact finite prevalidated batch; field and source allocations
                // remain exclusively owned and live through the completion fence.
                let result = unsafe {
                    arena.launch_descriptor(self.module, "harp_temporal_f64_add", descriptor, count)
                };
                self.measurements.source_launch_host_seconds +=
                    launch_clock.elapsed().as_secs_f64();
                result?;
                self.stats.launches += 1;
            }
        }
        self.deadline()?;
        let arena = self.arena.as_ref().expect("live ready owner");
        let clock = Instant::now();
        // SAFETY: Fixed observation image and checked 72B descriptor. One thread
        // owns one trace's independent three sums; maps/divisors/bases and complete
        // E/H arrays remain live. Ordered after the complete E source correction.
        let result = unsafe {
            arena.launch_descriptor(
                self.module,
                "harp_resident_f64_observe",
                self.observations[self.progress.completed],
                self.traces,
            )
        };
        self.measurements.accumulation_launch_host_seconds += clock.elapsed().as_secs_f64();
        result?;
        self.stats.launches += 1;
        #[cfg(feature = "resident-test-hooks")]
        self.fault_after(ObservationFault64::AfterAccumulation)?;
        self.deadline()?;
        self.progress.completed += 1;
        Ok(())
    }
    /// Single complete fenced endpoint. No certificate, physical validation or timing claim.
    pub fn finish(&mut self) -> Result<ObservationOutput64, ApiError> {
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
    fn finish_impl(&mut self) -> Result<ObservationOutput64, ApiError> {
        self.progress.ready(true)?;
        if self.stats.launches != 40 {
            return Err(invalid("observation exact launch accounting"));
        }
        self.deadline()?;
        let arena = self.arena.as_ref().expect("live ready owner");
        let fence_clock = Instant::now();
        let interval = arena.finish_timing();
        self.measurements.completion_fence_host_seconds += fence_clock.elapsed().as_secs_f64();
        let interval = interval?;
        if !interval.is_finite() || interval < 0. {
            return Err(invalid("observation invalid event interval"));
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
        let raw = read_counted(arena, &mut self.stats, &mut self.measurements, self.sum_id);
        self.measurements.sum_readback_host_seconds += clock.elapsed().as_secs_f64();
        let raw = raw?;
        #[cfg(feature = "resident-test-hooks")]
        self.fault_after(ObservationFault64::DuringSumReadback)?;
        let raw_sums = checked_sums(raw, self.traces)?;
        if self.measurements.downloaded_bytes != self.costs.download_bytes as u64 {
            return Err(invalid("observation observed readback/accounting mismatch"));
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
            return Err(invalid("nonfinite observation endpoint"));
        }
        Ok(ObservationOutput64 {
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
    use crate::canonical::TileInput;
    const BASES: [[[f64; 3]; 2]; 8] = [[[1., 0.5, -0.25], [1., -0.5, 0.25]]; 8];
    fn limits() -> ObservationLimits64 {
        ObservationLimits64 {
            device_bytes: 128 * 1024 * 1024,
            reserve: 1024 * 1024 * 1024,
            max_launches: 40,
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
            layout[..3].copy_from_slice(&[2; 3]);
            layout[28..].copy_from_slice(&[0, 2, 4]);
            for c in 0..3 {
                layout[13 + c] = (2 * c) as i32;
                layout[25 + c] = (12 * c) as i32;
                for a in 0..3 {
                    layout[4 + 3 * c + a] = 2 - i32::from(a != c);
                    layout[16 + 3 * c + a] = 2 + i32::from(a == c);
                }
            }
            Self {
                layout,
                widths: vec![1.; 6],
                e: vec![1.; 6],
                h: vec![1.; 36],
                he: vec![0.; 12],
                hh: vec![0.; 72],
                profiles: vec![0.; 45],
                pec: vec![0; 6],
            }
        }
        fn input(&self) -> ResidentInput64<'_> {
            ResidentInput64 {
                yee: TileInput {
                    layout: &self.layout,
                    electric: true,
                    dt: 0.01,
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
                    host_budget: 128 * 1024 * 1024,
                },
                steps: 2,
                electric_indices: &[0, 2],
                magnetic_indices: &[0],
                electric_values: &[0.; 4],
                magnetic_values: &[0.; 2],
            }
        }
    }

    fn observation(f: &Fixture) -> ObservationInput64<'_> {
        let mut resident = f.input();
        resident.steps = 8;
        resident.electric_values = &[0.; 16];
        resident.magnetic_values = &[0.; 8];
        ObservationInput64 {
            resident,
            trace_indices: &[0, 6, 0, 41],
            divisors: &[1., 2., 1., 3.],
            bases: &BASES,
        }
    }
    #[test]
    fn forty_launch_profile_is_distinct_and_capacity_is_complete() {
        let f = Fixture::new();
        let mut input = observation(&f);
        let c = input.validate(limits()).unwrap();
        let base = input
            .resident
            .validate(limits().resident().unwrap())
            .unwrap();
        assert_eq!(c.launches, 40);
        assert_eq!(c.device_bytes, base.device_bytes + 40 * 4 + 960);
        assert_eq!(c.download_bytes, base.download_bytes + 24 * 4);
        assert!(c.host_bytes >= base.host_bytes + 32 * 1024 * 1024 + (40 * 4 + 960) * 3 + 48 * 4);
        input.resident.yee.host_budget = c.host_bytes;
        assert!(input.validate(limits()).is_ok());
        input.resident.yee.host_budget -= 1;
        assert!(input.validate(limits()).is_err());
        let input = observation(&f);
        for cap in [0, 32, 39, 41] {
            let mut l = limits();
            l.max_launches = cap;
            assert!(input.validate(l).is_err());
        }
        let mut l = limits();
        l.device_bytes = c.device_bytes;
        assert!(input.validate(l).is_ok());
        l.device_bytes -= 1;
        assert!(input.validate(l).is_err());
        let mut old = limits().resident().unwrap();
        old.max_launches = 40;
        assert!(input.resident.validate(old).is_err());
    }
    #[test]
    fn traces_divisors_bases_and_step_counts_fail_before_native_calls() {
        let f = Fixture::new();
        let mut input = observation(&f);
        input.trace_indices = &[];
        input.divisors = &[];
        assert!(input.validate(limits()).is_err());
        input = observation(&f);
        input.trace_indices = &[42, 0, 0, 0];
        assert!(input.validate(limits()).is_err());
        for bad in [0., -1., f64::NAN, f64::INFINITY] {
            let divisors = [bad, 1., 1., 1.];
            input = observation(&f);
            input.divisors = &divisors;
            assert!(input.validate(limits()).is_err());
        }
        input = observation(&f);
        input.divisors = &[1.];
        assert!(input.validate(limits()).is_err());
        let mut bases = BASES;
        bases[3][1][2] = f64::NAN;
        input = observation(&f);
        input.bases = &bases;
        assert!(input.validate(limits()).is_err());
        let mut bases = BASES;
        bases[7][0][0] = 0.;
        input.bases = &bases;
        assert!(input.validate(limits()).is_err());
        input = observation(&f);
        input.resident.steps = 7;
        assert!(input.validate(limits()).is_err());
        input = observation(&f);
        input.resident.electric_indices = &[];
        input.resident.electric_values = &[];
        assert!(input.validate(limits()).is_err());
        let too_many = vec![0; 83881];
        let divisors = vec![1.; 83881];
        input = observation(&f);
        input.trace_indices = &too_many;
        input.divisors = &divisors;
        assert!(input.validate(limits()).is_err());
    }
    #[test]
    fn actual_capacities_refuse_oversized_encoding_zero_and_sum_storage() {
        let mut encoded = Vec::<u8>::with_capacity(128);
        encoded.extend_from_slice(&[1; 8]);
        assert!(capacity_bytes(&encoded, encoded.len()).is_err());
        let zero_reserve = Vec::<u8>::with_capacity(128);
        assert!(capacity_bytes(&zero_reserve, 24).is_err());
        assert!(capacity_bytes(&Vec::<f64>::new(), usize::MAX).is_err());
        let mut raw = Vec::<f64>::with_capacity(32);
        raw.extend_from_slice(&[0.; 6]);
        assert!(checked_sums(raw, 2).is_err());
        let typed = Vec::<[f64; 3]>::with_capacity(8);
        assert!(capacity_bytes(&typed, 2).is_err());
        assert_eq!(
            encode(2, [1u64.to_ne_bytes(), 2u64.to_ne_bytes()].into_iter())
                .unwrap()
                .capacity(),
            16
        );
        assert_eq!(bytes(&[1., 2.]).unwrap().capacity(), 16);
    }
    #[test]
    fn successful_readback_count_survives_actual_capacity_refusal() {
        let mut stats = TileGpuStats64::default();
        let mut measurements = ObservationMeasurements64::default();
        let mut oversized = Vec::<f64>::with_capacity(32);
        oversized.extend_from_slice(&[1.; 6]);
        assert!(account_readback(oversized, &mut stats, &mut measurements).is_err());
        assert_eq!(stats.downloaded_bytes, 48);
        assert_eq!(measurements.downloaded_bytes, 48);
        let exact = vec![1.; 6];
        assert!(account_readback(exact, &mut stats, &mut measurements).is_ok());
        assert_eq!(stats.downloaded_bytes, 96);
        assert_eq!(measurements.downloaded_bytes, 96);
    }
    #[test]
    fn descriptor_has_exact_nine_words_and_sum_output_is_complete_and_finite() {
        let words = [8, 16, 24, 32, 40, 48, 6, 36, 4];
        let bytes = observation_descriptor(words);
        assert_eq!(bytes.len(), 72);
        for (i, word) in words.into_iter().enumerate() {
            assert_eq!(&bytes[i * 8..(i + 1) * 8], &word.to_ne_bytes());
        }
        assert_eq!(
            checked_sums(vec![1., 2., 3., 4., 5., 6.], 2).unwrap(),
            vec![[1., 2., 3.], [4., 5., 6.]]
        );
        assert!(checked_sums(vec![0.; 5], 2).is_err());
        assert!(checked_sums(vec![f64::INFINITY; 6], 2).is_err());
        assert!(checked_sums(vec![], usize::MAX).is_err());
    }
    fn terminal(state: ResidentState64) -> ObservationTileKernel64 {
        ObservationTileKernel64 {
            arena: None,
            module: 0,
            ids: [0; 12],
            yee: 0,
            sources: [None; 16],
            lengths: [36, 6],
            observations: [0; 8],
            sum_id: 0,
            traces: 4,
            progress: Progress {
                state,
                completed: 0,
                steps: 8,
                failure: None,
            },
            costs: ObservationCosts64 {
                device_bytes: 0,
                host_bytes: 0,
                launches: 40,
                download_bytes: 0,
            },
            limits: limits(),
            start: Instant::now(),
            stats: TileGpuStats64::default(),
            cleanup: Some(Ok(())),
            measurements: ObservationMeasurements64::default(),
            #[cfg(feature = "resident-test-hooks")]
            fault: None,
        }
    }
    #[test]
    fn failed_and_terminal_owner_cannot_emit_sums_or_endpoint() {
        for state in [
            ResidentState64::Failed,
            ResidentState64::Finished,
            ResidentState64::Closed,
        ] {
            let mut owner = terminal(state);
            assert!(owner.finish().is_err());
            assert!(owner.advance_step().is_err());
            assert_eq!(owner.measurements().downloaded_bytes, 0);
            assert_eq!(owner.stats().launches, 0);
            assert!(owner.close().is_ok());
        }
        let mut owner = terminal(ResidentState64::Failed);
        owner.cleanup = Some(Err("fence failure".into()));
        assert!(owner.close().is_err());
        assert!(owner.close().is_err());
    }
    #[cfg(feature = "resident-test-hooks")]
    #[test]
    fn partial_accumulation_and_sum_readback_faults_poison_without_publication() {
        for fault in [
            ObservationFault64::AfterAccumulation,
            ObservationFault64::DuringSumReadback,
        ] {
            let mut owner = terminal(ResidentState64::Ready);
            owner.arm_fault(fault).unwrap();
            assert!(owner.arm_fault(fault).is_err());
            let completed = if fault == ObservationFault64::AfterAccumulation {
                0
            } else {
                8
            };
            owner.progress.completed = completed;
            owner.stats.launches = if completed == 0 { 5 } else { 40 };
            let error = owner.fault_after(fault).unwrap_err();
            owner.progress.poison(&error);
            assert_eq!(owner.state(), ResidentState64::Failed);
            assert!(owner.finish().is_err());
            assert!(owner.advance_step().is_err());
            assert!(owner.last_error().unwrap().contains("injected observation"));
            assert!(owner.close().is_ok());
        }
        let mut owner = terminal(ResidentState64::Ready);
        owner.stats.launches = 1;
        assert!(
            owner
                .arm_fault(ObservationFault64::AfterAccumulation)
                .is_err()
        );
    }
}
