//! Small fixed-image resident warmup only. No continuous harmonic observation.
//! Source-owned exclusive borrow prevents host sampling during device evolution.
use crate::{
    Error, Layout,
    cpml_storage64::CpmlHistory64,
    field_storage64::{FieldStorage64, TemporalFieldCommit64},
    source_transport64::DipoleTfsf64,
    streamed_tile64::StreamedTile64,
    tiled_grid::{Field, TilePlan64},
    yee_transport64::DielectricYee64,
};
#[cfg(test)]
std::thread_local! {pub(crate) static FAIL_BEFORE_DEVICE:std::cell::Cell<bool>=const {std::cell::Cell::new(false)};}
#[cfg(all(test, feature = "resident-test-hooks"))]
std::thread_local! {pub(crate) static NATIVE_FAULT:std::cell::Cell<Option<metaclaw_cuda_driver::resident::ResidentFault64>>=const {std::cell::Cell::new(None)};}
#[derive(Clone, Copy, Debug)]
pub struct ResidentBudget64 {
    pub total_bytes: u64,
    pub packet_bytes: u64,
    pub external_bytes: u64,
}
#[derive(Debug)]
pub struct ResidentReceipt64 {
    pub start_step: u64,
    pub end_step: u64,
    pub admitted_peak_bytes: u64,
    pub packet_bound_bytes: u64,
    pub backend_bound_bytes: u64,
    pub source_batch_bytes: u64,
    pub initial_and_output_bytes: u64,
    pub output_state_bytes: u64,
    pub actual_output_bytes: u64,
    pub device: i32,
    pub image: Option<metaclaw_cuda_driver::fixed_image::FixedImageProvenance>,
    pub context_host_reserve_bytes: u64,
    pub explicit_close_ok: bool,
    pub launches: u64,
    pub preflight_seconds: f64,
    pub gather_seconds: f64,
    pub source_preparation_seconds: f64,
    pub owner_setup_seconds: f64,
    pub evolution_readback_seconds: f64,
    pub import_seconds: f64,
    pub commit_seconds: f64,
    pub total_seconds: f64,
    pub device_payload_bytes: u64,
    pub backend_actual_bound_bytes: u64,
    pub measurements: metaclaw_cuda_driver::resident::ResidentMeasurements64,
    pub observation_measurements:
        Option<metaclaw_cuda_driver::resident_observation::ObservationMeasurements64>,
    /// Same measured quantities, separately labeled from the legacy eight-sample profile.
    pub persistent_measurements:
        Option<metaclaw_cuda_driver::resident_observation::ObservationMeasurements64>,
}
pub(crate) struct ResidentAdmission64 {
    token: (u64, u64, (u64, u64)),
    source: u64,
    profile: usize,
    steps: u8,
    budget: ResidentBudget64,
    permit: TemporalFieldCommit64,
    epoch: u64,
    receipt: ResidentReceipt64,
}
pub(crate) struct PendingResident64 {
    admission: ResidentAdmission64,
    e: FieldStorage64,
    h: FieldStorage64,
    he: CpmlHistory64,
    hh: CpmlHistory64,
}
fn sum(v: &[u64]) -> Result<u64, Error> {
    v.iter()
        .try_fold(0u64, |a, b| a.checked_add(*b).ok_or(Error::Overflow))
}
pub(crate) fn admit(
    run: &DielectricYee64<'_>,
    source: &DipoleTfsf64<'_>,
    steps: u8,
    budget: ResidentBudget64,
) -> Result<ResidentAdmission64, Error> {
    source.validate_resident_span(run, steps)?;
    let grid = run.sampler().layout();
    if !(2..=8).contains(&steps)
        || grid.cells().iter().any(|&n| n > 24)
        || budget.total_bytes > 256 * 1024 * 1024
        || budget.packet_bytes > 64 * 1024 * 1024
        || !run.source_is_current(source.identity())
    {
        return Err(Error::Shape);
    }
    let l = Layout::new(grid.cells().map(|v| v as usize))?;
    let ne = l.count(true) as u64;
    let nh = l.count(false) as u64;
    let packet = 97 * ne
        + 32 * nh
        + (grid.cells().iter().sum::<u64>() + 3 * l.profile_rows() as u64) * 8
        + core::mem::size_of::<StreamedTile64>() as u64;
    if packet > budget.packet_bytes {
        return Err(Error::Shape);
    }
    let count = (source.temporal_coefficients(Field::Electric).len()
        + source.temporal_coefficients(Field::Magnetic).len()) as u64;
    let batch = count
        .checked_mul(8 * (steps as u64 + 1))
        .and_then(|v| v.checked_add(512))
        .ok_or(Error::Overflow)?;
    let backend = sum(&[
        packet.checked_mul(6).ok_or(Error::Overflow)?,
        batch.checked_mul(4).ok_or(Error::Overflow)?,
        65536,
        steps as u64 * 96,
    ])?;
    let segment = run.transport.field(Field::Electric).segment_size();
    let state = DielectricYee64::required_state_bytes(grid, run.profiles(), segment)?;
    // Includes the live transport's retained halo, not just field/history arrays.
    let initial = sum(&[
        run.transport.field(Field::Electric).allocated_bytes(),
        run.transport.field(Field::Magnetic).allocated_bytes(),
        run.transport.halo_bytes(),
        run.history(Field::Electric).allocated_bytes(),
        run.history(Field::Magnetic).allocated_bytes(),
        core::mem::size_of::<DielectricYee64>() as u64,
    ])?;
    let states = sum(&[initial, state])?;
    let reserve = 64 * 1024 * 1024;
    let peak = sum(&[
        states,
        source.allocated_preparation_bytes(),
        packet,
        batch,
        backend,
        budget.external_bytes,
        reserve,
    ])?;
    if peak > budget.total_bytes {
        return Err(Error::Shape);
    }
    let (permit, epoch) = run.admit_resident_commit(steps)?;
    let start = run.transport.completed_steps();
    Ok(ResidentAdmission64 {
        token: run.state_token(),
        source: source.identity(),
        profile: run.profiles() as *const _ as usize,
        steps,
        budget,
        permit,
        epoch,
        receipt: ResidentReceipt64 {
            start_step: start,
            end_step: start.checked_add(steps as u64).ok_or(Error::Overflow)?,
            admitted_peak_bytes: peak,
            packet_bound_bytes: packet,
            backend_bound_bytes: backend,
            source_batch_bytes: batch,
            initial_and_output_bytes: states,
            output_state_bytes: state,
            actual_output_bytes: 0,
            device: -1,
            image: None,
            context_host_reserve_bytes: reserve,
            explicit_close_ok: false,
            launches: 0,
            preflight_seconds: 0.,
            gather_seconds: 0.,
            source_preparation_seconds: 0.,
            owner_setup_seconds: 0.,
            evolution_readback_seconds: 0.,
            import_seconds: 0.,
            commit_seconds: 0.,
            total_seconds: 0.,
            device_payload_bytes: 0,
            backend_actual_bound_bytes: 0,
            measurements: Default::default(),
            observation_measurements: None,
            persistent_measurements: None,
        },
    })
}
impl PendingResident64 {
    pub(crate) fn validate(&self, run: &DielectricYee64<'_>, source: u64) -> Result<(), Error> {
        let a = &self.admission;
        if a.token != run.state_token()
            || a.source != source
            || !run.source_is_current(source)
            || a.profile != run.profiles() as *const _ as usize
            || !self.he.same_mapping(run.history(Field::Electric))
            || !self.hh.same_mapping(run.history(Field::Magnetic))
            || !a.receipt.explicit_close_ok
        {
            return Err(Error::InvalidClock);
        }
        Ok(())
    }
    pub(crate) fn into_parts(
        self,
    ) -> (
        TemporalFieldCommit64,
        u64,
        FieldStorage64,
        FieldStorage64,
        CpmlHistory64,
        CpmlHistory64,
        ResidentReceipt64,
    ) {
        (
            self.admission.permit,
            self.admission.epoch,
            self.e,
            self.h,
            self.he,
            self.hh,
            self.admission.receipt,
        )
    }
}
// Only the concrete fixed-image producer below can construct PendingResident64.

#[derive(Debug)]
pub struct ResidentFailure64 {
    pub validation: Option<Error>,
    pub operation: Option<String>,
    pub cleanup: Option<String>,
    pub receipt: Option<ResidentReceipt64>,
}
impl From<Error> for ResidentFailure64 {
    fn from(e: Error) -> Self {
        Self {
            validation: Some(e),
            operation: None,
            cleanup: None,
            receipt: None,
        }
    }
}
#[allow(
    clippy::result_large_err,
    reason = "Retain the bounded failure receipt inline without a new failure-path allocation."
)]
pub(crate) fn produce(
    run: &DielectricYee64<'_>,
    source: &DipoleTfsf64<'_>,
    mut a: ResidentAdmission64,
    device: i32,
    architecture: metaclaw_cuda_driver::fixed_image::CanonicalArchitecture,
) -> Result<PendingResident64, ResidentFailure64> {
    use metaclaw_cuda_driver::{
        canonical::TileInput,
        resident::{ResidentInput64, ResidentLimits64, ResidentTileKernel64},
    };
    if a.token != run.state_token()
        || a.source != source.identity()
        || a.profile != run.profiles() as *const _ as usize
    {
        return Err(Error::InvalidClock.into());
    }
    let grid = run.sampler().layout();
    let plan = TilePlan64::new(grid, grid.cells())?;
    let gather_clock = std::time::Instant::now();
    let packet = StreamedTile64::gather_temporal(run, plan, 0, a.budget.packet_bytes)?;
    a.receipt.gather_seconds = gather_clock.elapsed().as_secs_f64();
    let source_clock = std::time::Instant::now();
    if packet.origin() != [0; 3] {
        return Err(Error::InvalidGrid.into());
    }
    let mut indices: [Vec<u64>; 2] = core::array::from_fn(|_| Vec::new());
    let mut values: [Vec<f64>; 2] = core::array::from_fn(|_| Vec::new());
    for (slot, f) in [Field::Electric, Field::Magnetic].into_iter().enumerate() {
        let coeff = source.temporal_coefficients(f);
        indices[slot]
            .try_reserve_exact(coeff.len())
            .map_err(|_| Error::Shape)?;
        values[slot]
            .try_reserve_exact(coeff.len() * a.steps as usize)
            .map_err(|_| Error::Shape)?;
        for (i, _) in coeff {
            indices[slot].push(*i);
        }
        for step in a.receipt.start_step..a.receipt.end_step {
            let phase = source.temporal_phase(f, step);
            for (_, c) in coeff {
                values[slot].push((*c * phase).re);
            }
        }
    }
    let actual_batch = (indices.iter().map(|v| v.capacity()).sum::<usize>()
        + values.iter().map(|v| v.capacity()).sum::<usize>()) as u64
        * 8
        + 512;
    if actual_batch > a.receipt.source_batch_bytes {
        return Err(Error::Shape.into());
    }
    a.receipt.source_preparation_seconds = source_clock.elapsed().as_secs_f64();
    let layout = packet.layout();
    let c = packet.coefficients();
    let (e, h) = packet.fields();
    let (he, hh) = packet.histories();
    let input = ResidentInput64 {
        yee: TileInput {
            layout: &layout.v,
            electric: true,
            dt: packet.dt(),
            widths: c.widths,
            sh: c.sh,
            ie: c.ie,
            ca: c.ca,
            cb: c.cb,
            profiles: c.profiles,
            pec: c.pec,
            e,
            h,
            he,
            hh,
            owned: &[],
            packet_bytes: (packet.staging_and_result_bytes() + actual_batch) as usize,
            host_budget: a.receipt.backend_bound_bytes as usize,
        },
        steps: a.steps as usize,
        electric_indices: &indices[0],
        magnetic_indices: &indices[1],
        electric_values: &values[0],
        magnetic_values: &values[1],
    };
    let limits = ResidentLimits64 {
        device_bytes: 128 * 1024 * 1024,
        reserve: 1024 * 1024 * 1024,
        max_launches: 32,
        deadline_seconds: 25.,
    };
    let costs = input.validate(limits).map_err(|e| ResidentFailure64 {
        validation: None,
        operation: Some(format!("resident preflight: {e:?}")),
        cleanup: None,
        receipt: None,
    })?;
    if costs.host_bytes as u64 > a.receipt.backend_bound_bytes {
        return Err(Error::Shape.into());
    }
    #[cfg(test)]
    if FAIL_BEFORE_DEVICE.with(|flag| flag.get()) {
        return Err(ResidentFailure64 {
            validation: None,
            operation: Some(
                "test-only failure after complete host preparation, before device creation".into(),
            ),
            cleanup: None,
            receipt: None,
        });
    }
    a.receipt.device_payload_bytes = costs.device_bytes as u64;
    a.receipt.backend_actual_bound_bytes = costs.host_bytes as u64;
    let setup_clock = std::time::Instant::now();
    let mut owner =
        ResidentTileKernel64::new(device, &input, limits, architecture).map_err(|e| {
            ResidentFailure64 {
                validation: None,
                operation: Some(format!("resident creation: {e:?}")),
                cleanup: None,
                receipt: None,
            }
        })?;
    a.receipt.owner_setup_seconds = setup_clock.elapsed().as_secs_f64();
    let evolution_clock = std::time::Instant::now();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        #[cfg(all(test, feature = "resident-test-hooks"))]
        if let Some(fault) = NATIVE_FAULT.with(|v| v.get()) {
            owner.arm_fault(fault)?;
        }
        for _ in 0..a.steps {
            owner.advance_step()?;
        }
        owner.finish()
    }));
    a.receipt.evolution_readback_seconds = evolution_clock.elapsed().as_secs_f64();
    a.receipt.launches = owner.stats().launches;
    a.receipt.device = device;
    a.receipt.image = owner.stats().image;
    let close = owner.close();
    a.receipt.measurements = *owner.measurements();
    a.receipt.explicit_close_ok = close.is_ok();
    let close_error = close.as_ref().err().map(|e| format!("{e:?}"));
    let output = match result {
        Ok(Ok(out)) if close.is_ok() => out,
        other => {
            return Err(ResidentFailure64 {
                validation: None,
                operation: match other {
                    Ok(Err(e)) => Some(format!("{e:?}")),
                    Err(_) => Some("panic during resident evolution/readback".into()),
                    _ => None,
                },
                cleanup: close_error,
                receipt: Some(a.receipt),
            });
        }
    };
    a.receipt.explicit_close_ok = true;
    import_endpoint(run, a, output)
}
#[allow(
    clippy::result_large_err,
    reason = "Retain the bounded failure receipt inline without a new failure-path allocation."
)]
fn import_endpoint(
    run: &DielectricYee64<'_>,
    mut a: ResidentAdmission64,
    output: metaclaw_cuda_driver::temporal::TemporalOutput64,
) -> Result<PendingResident64, ResidentFailure64> {
    let import_clock = std::time::Instant::now();
    let grid = run.sampler().layout();
    if output.electric.len() as u64 != grid.count(Field::Electric)
        || output.magnetic.len() as u64 != grid.count(Field::Magnetic)
        || output.electric_history.len() as u64 != 2 * grid.count(Field::Electric)
        || output.magnetic_history.len() as u64 != 2 * grid.count(Field::Magnetic)
    {
        return Err(Error::Shape.into());
    }
    let segment = run.transport.field(Field::Electric).segment_size();
    let mut remaining = a.receipt.output_state_bytes;
    let mut e = FieldStorage64::zeroed(grid.count(Field::Electric), segment, remaining)?;
    remaining = remaining
        .checked_sub(e.allocated_bytes())
        .ok_or(Error::Shape)?;
    let mut h = FieldStorage64::zeroed(grid.count(Field::Magnetic), segment, remaining)?;
    remaining = remaining
        .checked_sub(h.allocated_bytes())
        .ok_or(Error::Shape)?;
    e.copy_from_slice(0, &output.electric)?;
    h.copy_from_slice(0, &output.magnetic)?;
    let mut he = CpmlHistory64::new(grid, Field::Electric, run.profiles(), segment, remaining)?;
    remaining = remaining
        .checked_sub(he.allocated_bytes())
        .ok_or(Error::Shape)?;
    let mut hh = CpmlHistory64::new(grid, Field::Magnetic, run.profiles(), segment, remaining)?;
    remaining = remaining
        .checked_sub(hh.allocated_bytes())
        .ok_or(Error::Shape)?;
    a.receipt.actual_output_bytes = a.receipt.output_state_bytes - remaining;
    for (hist, values) in [
        (&mut he, &output.electric_history),
        (&mut hh, &output.magnetic_history),
    ] {
        for (i, &v) in values.iter().enumerate() {
            hist.set(i as u64, v)?;
        }
    }
    a.receipt.import_seconds = import_clock.elapsed().as_secs_f64();
    Ok(PendingResident64 {
        admission: a,
        e,
        h,
        he,
        hh,
    })
}

#[cfg(test)]
#[allow(
    clippy::result_large_err,
    reason = "Retain the bounded failure receipt inline without a new failure-path allocation."
)]
pub(crate) fn cpu_pending_for_test(
    run: &DielectricYee64<'_>,
    source: &DipoleTfsf64<'_>,
    mut a: ResidentAdmission64,
) -> Result<PendingResident64, ResidentFailure64> {
    let grid = run.sampler().layout();
    let plan = TilePlan64::new(grid, grid.cells())?;
    let mut packet = StreamedTile64::gather_temporal(run, plan, 0, a.budget.packet_bytes)?;
    for step in a.receipt.start_step..a.receipt.end_step {
        for f in [Field::Magnetic, Field::Electric] {
            let phase = source.temporal_phase(f, step);
            let coeff = source.temporal_coefficients(f);
            packet.temporal_half_step(f, grid, |i| {
                Ok(coeff
                    .binary_search_by_key(&i, |v| v.0)
                    .ok()
                    .map(|k| (coeff[k].1 * phase).re))
            })?;
        }
    }
    let (e, h) = packet.fields();
    let (he, hh) = packet.histories();
    let out = metaclaw_cuda_driver::temporal::TemporalOutput64 {
        electric: e.to_vec(),
        magnetic: h.to_vec(),
        electric_history: he.to_vec(),
        magnetic_history: hh.to_vec(),
    };
    // Test-only producer, never available in normal builds; no native cleanup claim.
    a.receipt.explicit_close_ok = true;
    import_endpoint(run, a, out)
}

impl ResidentReceipt64 {
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({"start_step":self.start_step,"end_step":self.end_step,"admitted_peak_bytes":self.admitted_peak_bytes,"packet_bound_bytes":self.packet_bound_bytes,"backend_bound_bytes":self.backend_bound_bytes,"source_batch_bytes":self.source_batch_bytes,"initial_and_output_bytes":self.initial_and_output_bytes,"output_state_bytes":self.output_state_bytes,"actual_output_bytes":self.actual_output_bytes,"device":self.device,"image":self.image,"context_host_reserve_bytes":self.context_host_reserve_bytes,"explicit_close_ok":self.explicit_close_ok,"launches":self.launches,"preflight_seconds":self.preflight_seconds,"gather_seconds":self.gather_seconds,"source_preparation_seconds":self.source_preparation_seconds,"owner_setup_seconds":self.owner_setup_seconds,"evolution_readback_seconds":self.evolution_readback_seconds,"import_seconds":self.import_seconds,"commit_seconds":self.commit_seconds,"total_seconds":self.total_seconds,"device_payload_bytes":self.device_payload_bytes,"backend_actual_bound_bytes":self.backend_actual_bound_bytes,"measurements":self.measurements,"observation_measurements":self.observation_measurements,"persistent_measurements":self.persistent_measurements,"gpu_interval_includes_launch_gaps":true,"continuous_gpu_harmonic_observation":false,"raw_eight_sample_observation_profile":self.observation_measurements.is_some(),"physical_observation_qualification":false})
    }
}

/// Host-only preparation ledger. Does not query a GPU, allocate a device, or mint a completion.
pub fn plan(
    run: &DielectricYee64<'_>,
    source: &DipoleTfsf64<'_>,
    steps: u8,
    budget: ResidentBudget64,
) -> Result<ResidentReceipt64, Error> {
    Ok(admit(run, source, steps, budget)?.receipt)
}

#[cfg(all(test, feature = "resident-observation"))]
std::thread_local! {pub(crate) static OBSERVATION_HOST_FAILURE:std::cell::Cell<u8>=const {std::cell::Cell::new(0)};}
#[cfg(all(
    test,
    feature = "resident-observation",
    feature = "resident-test-hooks"
))]
std::thread_local! {
    pub(crate) static NATIVE_OBSERVATION_FAULT:std::cell::Cell<Option<metaclaw_cuda_driver::resident_observation::ObservationFault64>>=const{std::cell::Cell::new(None)};
    pub(crate) static NATIVE_OBSERVATION_LATE_FIT:std::cell::Cell<bool>=const{std::cell::Cell::new(false)};
}
#[cfg(feature = "resident-observation")]
pub(crate) struct PendingObservation64 {
    endpoint: PendingResident64,
    fitted: Vec<[f64; 3]>,
}
// Neither public raw leaf output nor caller-authored metadata can construct this pair.
#[cfg(feature = "resident-observation")]
#[allow(
    clippy::result_large_err,
    reason = "Retain the bounded failure receipt inline without a new failure-path allocation."
)]
pub(crate) fn produce_observation(
    run: &DielectricYee64<'_>,
    source: &DipoleTfsf64<'_>,
    mut a: ResidentAdmission64,
    observation: crate::resident_observation64::ObservationPlan64,
    device: i32,
    architecture: metaclaw_cuda_driver::fixed_image::CanonicalArchitecture,
) -> Result<PendingObservation64, ResidentFailure64> {
    use metaclaw_cuda_driver::{
        canonical::TileInput,
        resident::ResidentInput64,
        resident_observation::{ObservationInput64, ObservationLimits64, ObservationTileKernel64},
    };
    if a.token != run.state_token()
        || a.source != source.identity()
        || a.profile != run.profiles() as *const _ as usize
    {
        return Err(Error::InvalidClock.into());
    }
    observation.validate_binding(run, source)?;
    #[cfg(test)]
    {
        let fault = OBSERVATION_HOST_FAILURE.with(|v| v.get());
        if fault == 4 {
            return cpu_observation_pending_for_test(run, source, a, observation);
        }
        if fault != 0 {
            // Host-only transactional fault simulation. No CUDA owner is created.
            let mut partial = Vec::new();
            partial
                .try_reserve_exact(observation.traces().len())
                .map_err(|_| Error::Shape)?;
            partial.resize(observation.traces().len(), [0.; 3]);
            let outcome = match fault {
                1 => {
                    partial[0] = [1., 2., 3.];
                    Err(Error::InvalidClock)
                }
                2 => {
                    partial.pop();
                    observation.finish_raw(partial)
                }
                3 => {
                    *partial.last_mut().ok_or(Error::Shape)? = [f64::MAX; 3];
                    observation.finish_raw(partial)
                }
                _ => Err(Error::Shape),
            };
            return Err(ResidentFailure64 {
                validation: Some(outcome.err().ok_or(Error::Shape)?),
                operation: Some(format!(
                    "host-only observation transaction fault {fault}; no device created"
                )),
                cleanup: None,
                receipt: Some(a.receipt),
            });
        }
    }
    let grid = run.sampler().layout();
    let plan = TilePlan64::new(grid, grid.cells())?;
    let gather_clock = std::time::Instant::now();
    let packet = StreamedTile64::gather_temporal(run, plan, 0, a.budget.packet_bytes)?;
    a.receipt.gather_seconds = gather_clock.elapsed().as_secs_f64();
    let source_clock = std::time::Instant::now();
    if packet.origin() != [0; 3] {
        return Err(Error::InvalidGrid.into());
    }
    let mut indices: [Vec<u64>; 2] = core::array::from_fn(|_| Vec::new());
    let mut values: [Vec<f64>; 2] = core::array::from_fn(|_| Vec::new());
    for (slot, f) in [Field::Electric, Field::Magnetic].into_iter().enumerate() {
        let coeff = source.temporal_coefficients(f);
        indices[slot]
            .try_reserve_exact(coeff.len())
            .map_err(|_| Error::Shape)?;
        values[slot]
            .try_reserve_exact(coeff.len() * a.steps as usize)
            .map_err(|_| Error::Shape)?;
        for (i, _) in coeff {
            indices[slot].push(*i);
        }
        for step in a.receipt.start_step..a.receipt.end_step {
            let phase = source.temporal_phase(f, step);
            for (_, c) in coeff {
                values[slot].push((*c * phase).re);
            }
        }
    }
    let actual_batch = (indices.iter().map(|v| v.capacity()).sum::<usize>()
        + values.iter().map(|v| v.capacity()).sum::<usize>()) as u64
        * 8
        + 512;
    if actual_batch > a.receipt.source_batch_bytes {
        return Err(Error::Shape.into());
    }
    a.receipt.source_preparation_seconds = source_clock.elapsed().as_secs_f64();
    let layout = packet.layout();
    let c = packet.coefficients();
    let (e, h) = packet.fields();
    let (he, hh) = packet.histories();
    let input = ResidentInput64 {
        yee: TileInput {
            layout: &layout.v,
            electric: true,
            dt: packet.dt(),
            widths: c.widths,
            sh: c.sh,
            ie: c.ie,
            ca: c.ca,
            cb: c.cb,
            profiles: c.profiles,
            pec: c.pec,
            e,
            h,
            he,
            hh,
            owned: &[],
            packet_bytes: (packet.staging_and_result_bytes() + actual_batch) as usize,
            host_budget: a.receipt.backend_bound_bytes as usize,
        },
        steps: a.steps as usize,
        electric_indices: &indices[0],
        magnetic_indices: &indices[1],
        electric_values: &values[0],
        magnetic_values: &values[1],
    };
    let mut trace_indices = Vec::new();
    let mut divisors = Vec::new();
    trace_indices
        .try_reserve_exact(observation.traces().len())
        .map_err(|_| Error::Shape)?;
    divisors
        .try_reserve_exact(observation.traces().len())
        .map_err(|_| Error::Shape)?;
    let metadata_bytes = (trace_indices.capacity() + divisors.capacity()) as u64 * 8;
    if metadata_bytes
        .checked_add(observation.owned_bytes())
        .ok_or(Error::Overflow)?
        > 24 * 1024 * 1024
    {
        return Err(Error::Shape.into());
    }
    for t in observation.traces() {
        trace_indices.push(
            (t.index as u64)
                .checked_add(if t.field == Field::Magnetic {
                    grid.count(Field::Electric)
                } else {
                    0
                })
                .ok_or(Error::Overflow)?,
        );
        divisors.push(t.divisor);
    }
    let input = ObservationInput64 {
        resident: input,
        trace_indices: &trace_indices,
        divisors: &divisors,
        bases: observation.bases(),
    };
    let limits = ObservationLimits64 {
        device_bytes: 128 * 1024 * 1024,
        reserve: 1024 * 1024 * 1024,
        max_launches: 40,
        deadline_seconds: 25.,
    };
    let costs = input.validate(limits).map_err(|e| ResidentFailure64 {
        validation: None,
        operation: Some(format!("resident preflight: {e:?}")),
        cleanup: None,
        receipt: None,
    })?;
    if costs.host_bytes as u64 > a.receipt.backend_bound_bytes {
        return Err(Error::Shape.into());
    }
    a.receipt.device_payload_bytes = costs.device_bytes as u64;
    a.receipt.backend_actual_bound_bytes = costs.host_bytes as u64;
    #[cfg(test)]
    if FAIL_BEFORE_DEVICE.with(|flag| flag.get()) {
        return Err(ResidentFailure64 {
            validation: None,
            operation: Some(
                "test-only failure after complete host preparation, before device creation".into(),
            ),
            cleanup: None,
            receipt: Some(a.receipt),
        });
    }
    a.receipt.device_payload_bytes = costs.device_bytes as u64;
    a.receipt.backend_actual_bound_bytes = costs.host_bytes as u64;
    let setup_clock = std::time::Instant::now();
    let mut owner =
        ObservationTileKernel64::new(device, &input, limits, architecture).map_err(|e| {
            ResidentFailure64 {
                validation: None,
                operation: Some(format!("resident creation: {e:?}")),
                cleanup: None,
                receipt: None,
            }
        })?;
    a.receipt.owner_setup_seconds = setup_clock.elapsed().as_secs_f64();
    let evolution_clock = std::time::Instant::now();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        #[cfg(all(test, feature = "resident-test-hooks"))]
        if let Some(fault) = NATIVE_OBSERVATION_FAULT.with(|v| v.get()) {
            owner.arm_fault(fault)?;
        }
        for _ in 0..a.steps {
            owner.advance_step()?;
        }
        owner.finish()
    }));
    a.receipt.evolution_readback_seconds = evolution_clock.elapsed().as_secs_f64();
    a.receipt.launches = owner.stats().launches;
    a.receipt.device = device;
    a.receipt.image = owner.stats().image;
    let close = owner.close();
    a.receipt.observation_measurements = Some(*owner.measurements());
    a.receipt.explicit_close_ok = close.is_ok();
    let close_error = close.as_ref().err().map(|e| format!("{e:?}"));
    let output = match result {
        Ok(Ok(out)) if close.is_ok() => out,
        other => {
            return Err(ResidentFailure64 {
                validation: None,
                operation: match other {
                    Ok(Err(e)) => Some(format!("{e:?}")),
                    Err(_) => Some("panic during resident evolution/readback".into()),
                    _ => None,
                },
                cleanup: close_error,
                receipt: Some(a.receipt),
            });
        }
    };
    a.receipt.explicit_close_ok = true;
    if let Err(error) = observation.validate_binding(run, source) {
        return Err(ResidentFailure64 {
            validation: Some(error),
            operation: None,
            cleanup: None,
            receipt: Some(a.receipt),
        });
    }
    #[cfg(all(test, feature = "resident-test-hooks"))]
    let output = {
        let mut output = output;
        if NATIVE_OBSERVATION_LATE_FIT.with(|v| v.get()) {
            *output.raw_sums.last_mut().ok_or(Error::Shape)? = [f64::MAX; 3];
        }
        output
    };
    // All fit transformations and finite checks precede even private endpoint import.
    let fitted = match observation.finish_raw(output.raw_sums) {
        Ok(fit) => fit,
        Err(error) => {
            return Err(ResidentFailure64 {
                validation: Some(error),
                operation: Some("post-close observation fit refused".into()),
                cleanup: None,
                receipt: Some(a.receipt),
            });
        }
    };
    let endpoint = import_endpoint(run, a, output.endpoint)?;
    Ok(PendingObservation64 { endpoint, fitted })
}
#[cfg(feature = "resident-observation")]
impl PendingObservation64 {
    pub(crate) fn into_parts(self) -> (PendingResident64, Vec<[f64; 3]>) {
        (self.endpoint, self.fitted)
    }
}
#[cfg(feature = "resident-observation")]
pub(crate) fn admit_observation(
    run: &DielectricYee64<'_>,
    source: &DipoleTfsf64<'_>,
    budget: ResidentBudget64,
) -> Result<ResidentAdmission64, Error> {
    // Reserve independent 24MiB HARP trace staging and 40MiB leaf observation copies/oracle.
    // Charged before allocating any observation map; never changes warmup admission.
    let expanded = ResidentBudget64 {
        external_bytes: budget
            .external_bytes
            .checked_add(64 * 1024 * 1024)
            .ok_or(Error::Overflow)?,
        ..budget
    };
    let mut a = admit(run, source, 8, expanded)?;
    a.receipt.backend_bound_bytes = a
        .receipt
        .backend_bound_bytes
        .checked_add(40 * 1024 * 1024)
        .ok_or(Error::Overflow)?;
    Ok(a)
}

#[cfg(all(test, feature = "resident-observation"))]
#[allow(
    clippy::result_large_err,
    reason = "Bounded test receipt, no failure allocation."
)]
fn cpu_observation_pending_for_test(
    run: &DielectricYee64<'_>,
    source: &DipoleTfsf64<'_>,
    mut a: ResidentAdmission64,
    observation: crate::resident_observation64::ObservationPlan64,
) -> Result<PendingObservation64, ResidentFailure64> {
    let grid = run.sampler().layout();
    let plan = TilePlan64::new(grid, grid.cells())?;
    let mut packet = StreamedTile64::gather_temporal(run, plan, 0, a.budget.packet_bytes)?;
    let mut sums = Vec::new();
    sums.try_reserve_exact(observation.traces().len())
        .map_err(|_| Error::Shape)?;
    sums.resize(observation.traces().len(), [0.; 3]);
    for (sample, step) in (a.receipt.start_step..a.receipt.end_step).enumerate() {
        for f in [Field::Magnetic, Field::Electric] {
            let phase = source.temporal_phase(f, step);
            let coefficients = source.temporal_coefficients(f);
            packet.temporal_half_step(f, grid, |i| {
                Ok(coefficients
                    .binary_search_by_key(&i, |v| v.0)
                    .ok()
                    .map(|k| (coefficients[k].1 * phase).re))
            })?;
        }
        let (e, h) = packet.fields();
        for (t, rhs) in observation.traces().iter().zip(&mut sums) {
            let slot = usize::from(t.field == Field::Magnetic);
            let value = if slot == 0 { e[t.index] } else { h[t.index] } / t.divisor;
            for (j, v) in rhs.iter_mut().enumerate() {
                *v += value * observation.bases()[sample][slot][j];
            }
        }
    }
    let fitted = observation.finish_raw(sums)?;
    let (e, h) = packet.fields();
    let (he, hh) = packet.histories();
    let output = metaclaw_cuda_driver::temporal::TemporalOutput64 {
        electric: e.to_vec(),
        magnetic: h.to_vec(),
        electric_history: he.to_vec(),
        magnetic_history: hh.to_vec(),
    };
    // Test-only private producer exercises import authority. No device exists and
    // image/device/measurement fields remain absent; this is not a cleanup receipt.
    a.receipt.explicit_close_ok = true;
    let endpoint = import_endpoint(run, a, output)?;
    Ok(PendingObservation64 { endpoint, fitted })
}

/// Host-only numerical reservation for the separate observation profile.
/// Does not create a device owner; constructor/process peak remains externally supervised.
#[cfg(feature = "resident-observation")]
pub fn observation_plan(
    run: &DielectricYee64<'_>,
    source: &DipoleTfsf64<'_>,
    budget: ResidentBudget64,
) -> Result<ResidentReceipt64, Error> {
    Ok(admit_observation(run, source, budget)?.receipt)
}
