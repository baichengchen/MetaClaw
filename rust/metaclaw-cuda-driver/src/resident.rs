//! Bounded fixed-image resident leaf. This raw endpoint is not a HARP certificate.
//! Deadlines are cooperative launch/readback gates, not cancellation of a CUDA call.
use crate::{
    canonical::{TileGpuStats64, TileInput, bytes, encode, invalid},
    driver::{KernelArena, resource_probe},
    fixed_image::{CanonicalArchitecture, KernelFamily, image},
    temporal::TemporalOutput64,
};
use metaclaw_contracts::ApiError;
use std::time::Instant;

pub struct ResidentInput64<'a> {
    pub yee: TileInput<'a>,
    pub steps: usize,
    pub electric_indices: &'a [u64],
    pub magnetic_indices: &'a [u64],
    /// Exactly `steps * electric_indices.len()` precomputed real corrections.
    pub electric_values: &'a [f64],
    /// Exactly `steps * magnetic_indices.len()` precomputed real corrections.
    pub magnetic_values: &'a [f64],
}
#[derive(Clone, Copy, Debug)]
pub struct ResidentLimits64 {
    pub device_bytes: usize,
    pub reserve: usize,
    pub max_launches: u64,
    pub deadline_seconds: f64,
}
impl ResidentLimits64 {
    fn validate(self) -> Result<(), ApiError> {
        if self.device_bytes == 0
            || self.device_bytes > 128 * 1024 * 1024
            || self.reserve < 1024 * 1024 * 1024
            || self.max_launches == 0
            || self.max_launches > 32
            || !self.deadline_seconds.is_finite()
            || self.deadline_seconds <= 0.
            || self.deadline_seconds > 25.
        {
            return Err(invalid("resident limits"));
        }
        Ok(())
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResidentCosts64 {
    pub device_bytes: usize,
    pub host_bytes: usize,
    pub launches: u64,
    pub download_bytes: usize,
}
fn source(indices: &[u64], values: &[f64], field_len: usize, steps: usize) -> Result<(), ApiError> {
    if indices.len().checked_mul(steps) != Some(values.len())
        || indices.iter().any(|&i| i >= field_len as u64)
        || indices.windows(2).any(|w| w[0] >= w[1])
        || values.iter().any(|v| !v.is_finite())
    {
        return Err(invalid("resident source shape/index/order/finite gate"));
    }
    Ok(())
}
impl ResidentInput64<'_> {
    /// Complete simultaneous capacity admission, before context or allocation.
    pub fn validate(&self, limits: ResidentLimits64) -> Result<ResidentCosts64, ApiError> {
        limits.validate()?;
        if !(1..=8).contains(&self.steps)
            || self.yee.layout[..3].iter().any(|&n| !(2..=24).contains(&n))
        {
            return Err(invalid("resident dimensions/step cap"));
        }
        let base = self.yee.validate()?;
        source(
            self.electric_indices,
            self.electric_values,
            self.yee.e.len(),
            self.steps,
        )?;
        source(
            self.magnetic_indices,
            self.magnetic_values,
            self.yee.h.len(),
            self.steps,
        )?;
        let count = self.electric_indices.len() + self.magnetic_indices.len();
        let families = usize::from(!self.electric_indices.is_empty())
            + usize::from(!self.magnetic_indices.is_empty());
        let launches = (self.steps * (2 + families)) as u64;
        // Validated dimensions and exact sorted index maps bound every product below.
        let device_bytes =
            base.device_bytes + count * 8 * (1 + self.steps) + families * self.steps * 48;
        let download_bytes = 24 * (self.yee.e.len() + self.yee.h.len());
        let image_bytes = [CanonicalArchitecture::Sm89, CanonicalArchitecture::Sm86]
            .into_iter()
            .map(|a| image(a, KernelFamily::Temporal).ptx.len())
            .max()
            .unwrap();
        // Charge borrowed caller arrays, encoded upload copies, a conservative third
        // payload copy, every endpoint plus raw readback scratch, source descriptors,
        // PTX/C-string staging, ownership tuples, packet and fixed driver metadata.
        let host_bytes = device_bytes
            .checked_mul(3)
            .and_then(|n| n.checked_add(download_bytes * 2))
            .and_then(|n| n.checked_add(image_bytes * 2))
            .and_then(|n| n.checked_add(self.yee.owned.len().checked_mul(32)?))
            .and_then(|n| n.checked_add(self.yee.packet_bytes))
            .and_then(|n| n.checked_add(65536))
            .ok_or_else(|| invalid("resident host accounting overflow"))?;
        if device_bytes > limits.device_bytes
            || launches > limits.max_launches
            || host_bytes > self.yee.host_budget
        {
            return Err(invalid("resident simultaneous host/device/launch budget"));
        }
        Ok(ResidentCosts64 {
            device_bytes,
            host_bytes,
            launches,
            download_bytes,
        })
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResidentState64 {
    Ready,
    Failed,
    Finished,
    Closed,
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
            return Err(invalid("resident state/step order"));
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
pub struct ResidentMeasurements64 {
    pub uploaded_bytes: u64,
    pub downloaded_bytes: u64,
    pub retained_allocation_peak_bytes: usize,
    pub source_upload_host_seconds: f64,
    pub yee_launch_host_seconds: f64,
    pub source_launch_host_seconds: f64,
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
pub enum ResidentFault64 {
    AfterMagneticYee,
    AfterMagneticSource,
    AfterElectricYee,
}
fn upload_counted(
    arena: &mut KernelArena,
    stats: &mut TileGpuStats64,
    measurements: &mut ResidentMeasurements64,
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
    measurements: &mut ResidentMeasurements64,
    id: usize,
) -> Result<Vec<f64>, ApiError> {
    let result = arena.read_f64(id)?;
    let bytes = result.len() as u64 * 8;
    stats.downloaded_bytes += bytes;
    measurements.downloaded_bytes += bytes;
    Ok(result)
}
pub struct ResidentTileKernel64 {
    arena: Option<KernelArena>,
    module: usize,
    ids: [usize; 12],
    yee: usize,
    sources: [Option<(usize, usize)>; 16],
    lengths: [usize; 2],
    progress: Progress,
    costs: ResidentCosts64,
    limits: ResidentLimits64,
    start: Instant,
    stats: TileGpuStats64,
    cleanup: Option<Result<(), String>>,
    measurements: ResidentMeasurements64,
    #[cfg(feature = "resident-test-hooks")]
    fault: Option<ResidentFault64>,
}
impl ResidentTileKernel64 {
    pub fn new(
        device: i32,
        input: &ResidentInput64<'_>,
        limits: ResidentLimits64,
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
            lengths: [input.yee.h.len(), input.yee.e.len()],
            progress: Progress {
                state: ResidentState64::Ready,
                completed: 0,
                steps: input.steps,
                failure: None,
            },
            costs,
            limits,
            start,
            stats: TileGpuStats64::default(),
            cleanup: None,
            measurements: ResidentMeasurements64::default(),
            #[cfg(feature = "resident-test-hooks")]
            fault: None,
        };
        if let Err(error) = owner.initialize(input, architecture) {
            owner.progress.poison(&error);
            let cleanup = owner.close();
            return Err(ApiError::new(
                error.code,
                format!("resident initialization: {error:?}; explicit cleanup: {cleanup:?}"),
            ));
        }
        Ok(owner)
    }
    fn deadline(&self) -> Result<(), ApiError> {
        if self.start.elapsed().as_secs_f64() > self.limits.deadline_seconds {
            return Err(invalid("resident cooperative deadline"));
        }
        Ok(())
    }
    fn initialize(
        &mut self,
        input: &ResidentInput64<'_>,
        architecture: CanonicalArchitecture,
    ) -> Result<(), ApiError> {
        self.deadline()?;
        let selected = image(architecture, KernelFamily::Temporal);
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
                (false, input.magnetic_indices, input.magnetic_values),
                (true, input.electric_indices, input.electric_values),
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
                for step in 0..input.steps {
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
        if self.measurements.uploaded_bytes != self.costs.device_bytes as u64 {
            return Err(invalid("resident observed upload/accounting mismatch"));
        }
        self.stats.peak_host_staging_bytes = self.costs.host_bytes;
        self.stats.upload_seconds = upload.elapsed().as_secs_f64();
        self.deadline()
    }
    pub fn costs(&self) -> ResidentCosts64 {
        self.costs
    }
    pub fn stats(&self) -> &TileGpuStats64 {
        &self.stats
    }
    pub fn measurements(&self) -> &ResidentMeasurements64 {
        &self.measurements
    }
    /// Arming does not launch or alter numerical data. Invalid arming is read-only.
    #[cfg(feature = "resident-test-hooks")]
    pub fn arm_fault(&mut self, fault: ResidentFault64) -> Result<(), ApiError> {
        self.progress.ready(false)?;
        if self.progress.completed != 0
            || self.stats.launches != 0
            || self.fault.is_some()
            || (fault == ResidentFault64::AfterMagneticSource && self.sources[0].is_none())
        {
            return Err(invalid("resident fault arm state/source gate"));
        }
        self.fault = Some(fault);
        Ok(())
    }
    #[cfg(feature = "resident-test-hooks")]
    fn fault_after(&self, point: ResidentFault64) -> Result<(), ApiError> {
        if self.progress.completed == 0 && self.fault == Some(point) {
            return Err(invalid("injected resident post-launch failure"));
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
    /// No intermediate field readback or allocation. One ordered H/source/E/source step.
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
            #[cfg(feature = "resident-test-hooks")]
            self.fault_after(if electric {
                ResidentFault64::AfterElectricYee
            } else {
                ResidentFault64::AfterMagneticYee
            })?;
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
                #[cfg(feature = "resident-test-hooks")]
                if !electric {
                    self.fault_after(ResidentFault64::AfterMagneticSource)?;
                }
            }
        }
        self.deadline()?;
        self.progress.completed += 1;
        Ok(())
    }
    /// Single complete fenced endpoint. No certificate, physical validation or timing claim.
    pub fn finish(&mut self) -> Result<TemporalOutput64, ApiError> {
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
    fn finish_impl(&mut self) -> Result<TemporalOutput64, ApiError> {
        self.progress.ready(true)?;
        self.deadline()?;
        let arena = self.arena.as_ref().expect("live ready owner");
        let fence_clock = Instant::now();
        let interval = arena.finish_timing();
        self.measurements.completion_fence_host_seconds += fence_clock.elapsed().as_secs_f64();
        let interval = interval?;
        if !interval.is_finite() || interval < 0. {
            return Err(invalid("resident invalid event interval"));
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
        if self.measurements.downloaded_bytes != self.costs.download_bytes as u64 {
            return Err(invalid("resident observed readback/accounting mismatch"));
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
            return Err(invalid("nonfinite resident endpoint"));
        }
        Ok(output)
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
    fn limits() -> ResidentLimits64 {
        ResidentLimits64 {
            device_bytes: 128 * 1024 * 1024,
            reserve: 1024 * 1024 * 1024,
            max_launches: 32,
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
    #[test]
    fn simultaneous_costs_include_all_sources_descriptors_and_endpoint() {
        let f = Fixture::new();
        let input = f.input();
        let c = input.validate(limits()).unwrap();
        assert_eq!(
            c.device_bytes,
            input.yee.validate().unwrap().device_bytes + 3 * 24 + 4 * 48
        );
        assert_eq!(c.launches, 8);
        assert_eq!(c.download_bytes, 24 * 42);
        assert!(c.host_bytes > 3 * c.device_bytes + 2 * c.download_bytes + 65536);
        let mut input = input;
        input.yee.host_budget = c.host_bytes;
        assert!(input.validate(limits()).is_ok());
        input.yee.host_budget -= 1;
        assert!(input.validate(limits()).is_err());
    }
    #[test]
    fn shape_step_and_resource_refusals_are_host_only() {
        let f = Fixture::new();
        let mut input = f.input();
        for steps in [0, 9, usize::MAX] {
            input.steps = steps;
            assert!(input.validate(limits()).is_err());
        }
        input.steps = 2;
        input.yee.hh = &[];
        assert!(input.validate(limits()).is_err());
        let mut f = Fixture::new();
        f.layout[0] = 25;
        assert!(f.input().validate(limits()).is_err());
        let f = Fixture::new();
        let input = f.input();
        let mut l = limits();
        l.device_bytes = 1;
        assert!(input.validate(l).is_err());
        l = limits();
        l.max_launches = 7;
        assert!(input.validate(l).is_err());
        for deadline in [0., -1., f64::NAN, f64::INFINITY, 25.01] {
            l = limits();
            l.deadline_seconds = deadline;
            assert!(input.validate(l).is_err());
        }
        l = limits();
        l.reserve = 0;
        assert!(input.validate(l).is_err());
        l = limits();
        l.max_launches = 33;
        assert!(input.validate(l).is_err());
        l = limits();
        l.device_bytes += 1;
        assert!(input.validate(l).is_err());
    }
    #[test]
    fn source_batches_require_exact_counts_and_unique_bounded_finite_values() {
        assert!(source(&[], &[], 1, 8).is_ok());
        assert!(source(&[0, 2], &[1.; 16], 3, 8).is_ok());
        for indices in [&[0, 0][..], &[2, 0], &[0, 3]] {
            assert!(source(indices, &[1.; 4], 3, 2).is_err());
        }
        assert!(source(&[0], &[1.], 1, 2).is_err());
        assert!(source(&[0], &[1., f64::NAN], 1, 2).is_err());
        let f = Fixture::new();
        let mut input = f.input();
        input.electric_values = &[0.];
        assert!(input.validate(limits()).is_err());
        input = f.input();
        input.magnetic_indices = &[36];
        assert!(input.validate(limits()).is_err());
    }
    #[test]
    fn empty_sources_do_not_charge_or_launch_add_kernels() {
        let f = Fixture::new();
        let mut input = f.input();
        input.steps = 8;
        input.electric_indices = &[];
        input.magnetic_indices = &[];
        input.electric_values = &[];
        input.magnetic_values = &[];
        let c = input.validate(limits()).unwrap();
        assert_eq!(c.launches, 16);
        assert_eq!(c.device_bytes, input.yee.validate().unwrap().device_bytes);
        input.yee.packet_bytes = usize::MAX;
        assert!(input.validate(limits()).is_err());
    }
    #[test]
    fn state_order_and_sticky_failure_refuse_endpoint_reuse() {
        let mut p = Progress {
            state: ResidentState64::Ready,
            completed: 0,
            steps: 2,
            failure: None,
        };
        assert!(p.ready(false).is_ok());
        assert!(p.ready(true).is_err());
        p.completed = 2;
        assert!(p.ready(false).is_err());
        assert!(p.ready(true).is_ok());
        p.poison(&invalid("first mutation failure"));
        p.poison(&invalid("second"));
        assert!(
            p.failure
                .as_ref()
                .unwrap()
                .contains("first mutation failure")
        );
        assert!(p.ready(false).is_err());
        assert!(p.ready(true).is_err());
        for state in [ResidentState64::Finished, ResidentState64::Closed] {
            p.state = state;
            assert!(p.ready(true).is_err());
            assert!(p.ready(false).is_err());
        }
    }
}

#[cfg(test)]
mod lifecycle_tests {
    use super::*;
    // A terminal owner has no native arena. These checks must reject before any
    // native access, proving terminal/poison paths cannot obtain an endpoint.
    fn terminal(
        state: ResidentState64,
        cleanup: Option<Result<(), String>>,
    ) -> ResidentTileKernel64 {
        ResidentTileKernel64 {
            arena: None,
            module: 0,
            ids: [0; 12],
            yee: 0,
            sources: [None; 16],
            lengths: [0; 2],
            progress: Progress {
                state,
                completed: 1,
                steps: 1,
                failure: Some("original failure".into()),
            },
            costs: ResidentCosts64 {
                device_bytes: 0,
                host_bytes: 0,
                launches: 0,
                download_bytes: 0,
            },
            limits: ResidentLimits64 {
                device_bytes: 1,
                reserve: 1024 * 1024 * 1024,
                max_launches: 1,
                deadline_seconds: 25.,
            },
            start: Instant::now(),
            stats: TileGpuStats64::default(),
            cleanup,
            measurements: ResidentMeasurements64::default(),
            #[cfg(feature = "resident-test-hooks")]
            fault: None,
        }
    }
    #[test]
    fn terminal_owner_never_reads_or_launches_and_failure_is_sticky() {
        for state in [
            ResidentState64::Failed,
            ResidentState64::Finished,
            ResidentState64::Closed,
        ] {
            let mut owner = terminal(state, Some(Ok(())));
            assert!(owner.finish().is_err());
            assert!(owner.advance_step().is_err());
            assert_eq!(owner.last_error(), Some("original failure"));
            assert_eq!(owner.stats().downloaded_bytes, 0);
            assert_eq!(owner.stats().launches, 0);
        }
    }
    #[cfg(feature = "resident-test-hooks")]
    #[test]
    fn faults_arm_only_once_before_first_step_and_require_the_named_source() {
        for state in [
            ResidentState64::Failed,
            ResidentState64::Finished,
            ResidentState64::Closed,
        ] {
            let mut owner = terminal(state, Some(Ok(())));
            owner.progress.completed = 0;
            assert!(owner.arm_fault(ResidentFault64::AfterMagneticYee).is_err());
            assert!(owner.fault.is_none());
        }
        let mut owner = terminal(ResidentState64::Ready, Some(Ok(())));
        owner.progress.completed = 0;
        assert!(
            owner
                .arm_fault(ResidentFault64::AfterMagneticSource)
                .is_err()
        );
        assert!(owner.fault.is_none());
        owner.sources[0] = Some((0, 1));
        assert!(
            owner
                .arm_fault(ResidentFault64::AfterMagneticSource)
                .is_ok()
        );
        assert!(owner.arm_fault(ResidentFault64::AfterElectricYee).is_err());
        assert_eq!(owner.fault, Some(ResidentFault64::AfterMagneticSource));
        let mut launched = terminal(ResidentState64::Ready, Some(Ok(())));
        launched.progress.completed = 0;
        launched.stats.launches = 1;
        assert!(
            launched
                .arm_fault(ResidentFault64::AfterElectricYee)
                .is_err()
        );
        launched.stats.launches = 0;
        launched.progress.steps = 2;
        launched.progress.completed = 1;
        assert!(
            launched
                .arm_fault(ResidentFault64::AfterElectricYee)
                .is_err()
        );
    }
    #[cfg(feature = "resident-test-hooks")]
    #[test]
    fn closed_fault_points_match_only_first_step_and_preserve_no_endpoint_on_poison() {
        let points = [
            ResidentFault64::AfterMagneticYee,
            ResidentFault64::AfterMagneticSource,
            ResidentFault64::AfterElectricYee,
        ];
        for armed in points {
            let mut owner = terminal(ResidentState64::Ready, Some(Ok(())));
            owner.progress.completed = 0;
            owner.progress.failure = None;
            owner.sources[0] = Some((0, 1));
            owner.arm_fault(armed).unwrap();
            for point in points {
                assert_eq!(owner.fault_after(point).is_err(), point == armed);
            }
            owner.progress.completed = 1;
            assert!(owner.fault_after(armed).is_ok());
            owner.progress.completed = 0;
            let error = owner.fault_after(armed).unwrap_err();
            // Same error-to-poison path as advance_step, with no native arena.
            owner.progress.poison(&error);
            assert_eq!(owner.state(), ResidentState64::Failed);
            assert!(owner.finish().is_err());
            assert!(owner.advance_step().is_err());
            assert_eq!(owner.measurements().downloaded_bytes, 0);
            assert_eq!(owner.measurements().gpu_event_interval_seconds, None);
            assert!(owner.close().is_ok());
        }
    }
    #[test]
    fn absent_measurements_are_not_reported_as_native_gpu_time() {
        let owner = terminal(ResidentState64::Closed, Some(Ok(())));
        let copy = *owner.measurements();
        assert_eq!(copy.gpu_event_interval_seconds, None);
        assert_eq!(copy.uploaded_bytes, 0);
        assert_eq!(copy.downloaded_bytes, 0);
        assert_eq!(copy.retained_allocation_peak_bytes, 0);
    }
    #[test]
    fn explicit_cleanup_outcome_is_retained_without_retry_or_false_success() {
        let mut owner = terminal(
            ResidentState64::Failed,
            Some(Err("failed completion fence".into())),
        );
        assert!(owner.close().is_err());
        assert!(owner.close().is_err());
        assert_eq!(
            owner.cleanup_outcome(),
            Some(&Err("failed completion fence".into()))
        );
        assert_eq!(owner.state(), ResidentState64::Failed);
        let mut closed = terminal(ResidentState64::Closed, Some(Ok(())));
        assert!(closed.close().is_ok());
        assert!(closed.close().is_ok());
        assert_eq!(closed.cleanup_outcome(), Some(&Ok(())));
    }
}
