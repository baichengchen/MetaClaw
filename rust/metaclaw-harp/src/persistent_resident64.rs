//! Separate fixed512 transaction. Concrete fixed-image producer only; no raw-result promotion.
use crate::{
    Error,
    cpml_storage64::CpmlHistory64,
    field_storage64::{FieldStorage64, PersistentFieldCommit64},
    persistent_window64::{PersistentFit64, PersistentWindow64},
    resident_observation64::ObservationPlan64,
    resident_warmup64::{ResidentBudget64, ResidentFailure64, ResidentReceipt64},
    source_transport64::DipoleTfsf64,
    streamed_tile64::StreamedTile64,
    tiled_grid::{Field, TilePlan64},
    yee_transport64::DielectricYee64,
};
#[cfg(test)]
std::thread_local! {pub(crate) static HOST_CONTROL:std::cell::Cell<u8>=const{std::cell::Cell::new(0)};}
/// Explicit qualification-only faults; never enabled in the ordinary feature.
#[cfg(feature = "resident-test-hooks")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PersistentFault64 {
    AtSecondWindow,
    AfterFirstSumReadback,
    LateFit,
}
#[cfg(feature = "resident-test-hooks")]
std::thread_local! {static NATIVE_FAULT:std::cell::Cell<Option<PersistentFault64>>=const{std::cell::Cell::new(None)};}
#[cfg(feature = "resident-test-hooks")]
pub fn set_persistent_fault64(fault: Option<PersistentFault64>) {
    NATIVE_FAULT.with(|f| f.set(fault));
}
pub struct PersistentResult64 {
    pub receipt: ResidentReceipt64,
    pub fit: PersistentFit64,
    pub profile: &'static str,
    pub measurements: metaclaw_cuda_driver::resident_persistent::PersistentMeasurements64,
}
enum CompletionWitness {
    NativeClosed,
    #[cfg(test)]
    HostControl,
}
pub(crate) struct Admission {
    witness: Option<CompletionWitness>,
    token: (u64, u64, (u64, u64)),
    source: u64,
    profile: usize,
    permit: PersistentFieldCommit64,
    epoch: u64,
    budget: ResidentBudget64,
    receipt: ResidentReceipt64,
    plan: ObservationPlan64,
    fit: Option<PersistentWindow64>,
    measurements: metaclaw_cuda_driver::resident_persistent::PersistentMeasurements64,
}
pub(crate) struct Pending {
    admission: Admission,
    e: FieldStorage64,
    h: FieldStorage64,
    he: CpmlHistory64,
    hh: CpmlHistory64,
    fit: PersistentFit64,
}
pub(crate) fn admit(
    run: &DielectricYee64<'_>,
    source: &DipoleTfsf64<'_>,
    surface: [[u64; 2]; 3],
    budget: ResidentBudget64,
) -> Result<Admission, Error> {
    source.validate_persistent_span(run)?;
    let extra = 16 * 1024 * 1024;
    let reduced = ResidentBudget64 {
        total_bytes: budget.total_bytes.checked_sub(extra).ok_or(Error::Shape)?,
        ..budget
    };
    let mut receipt = crate::resident_warmup64::observation_plan(run, source, reduced)?;
    receipt.admitted_peak_bytes = receipt
        .admitted_peak_bytes
        .checked_add(extra)
        .ok_or(Error::Overflow)?;
    receipt.backend_bound_bytes = receipt
        .backend_bound_bytes
        .checked_add(8 * 1024 * 1024)
        .ok_or(Error::Overflow)?;
    receipt.end_step = receipt.start_step.checked_add(512).ok_or(Error::Overflow)?;
    if budget.total_bytes > 256 * 1024 * 1024 || receipt.admitted_peak_bytes > budget.total_bytes {
        return Err(Error::Shape);
    }
    let plan = ObservationPlan64::new(run, source, surface, 24 * 1024 * 1024)?;
    let fit = PersistentWindow64::new(&plan, 64 * 1024 * 1024)?;
    if fit.allocated_bytes() as u64 > 8 * 1024 * 1024 {
        return Err(Error::Shape);
    }
    let (permit, epoch) = run.admit_persistent_commit()?;
    Ok(Admission {
        witness: None,
        token: run.state_token(),
        source: source.identity(),
        profile: run.profiles() as *const _ as usize,
        permit,
        epoch,
        budget,
        receipt,
        plan,
        fit: Some(fit),
        measurements: Default::default(),
    })
}
impl Pending {
    pub(crate) fn into_failure(self, error: Error) -> ResidentFailure64 {
        ResidentFailure64 {
            validation: Some(error),
            operation: Some("persistent pending commit refused".into()),
            cleanup: None,
            receipt: Some(self.admission.receipt),
        }
    }

    pub(crate) fn validate(&self, run: &DielectricYee64<'_>, source: u64) -> Result<(), Error> {
        let a = &self.admission;
        if a.token != run.state_token()
            || a.source != source
            || !run.source_is_current(source)
            || a.profile != run.profiles() as *const _ as usize
            || !self.he.same_mapping(run.history(Field::Electric))
            || !self.hh.same_mapping(run.history(Field::Magnetic))
            || a.witness.is_none()
        {
            return Err(Error::InvalidClock);
        }
        Ok(())
    }
    pub(crate) fn into_parts(
        self,
    ) -> (
        PersistentFieldCommit64,
        u64,
        FieldStorage64,
        FieldStorage64,
        CpmlHistory64,
        CpmlHistory64,
        PersistentResult64,
    ) {
        let a = self.admission;
        (
            a.permit,
            a.epoch,
            self.e,
            self.h,
            self.he,
            self.hh,
            PersistentResult64 {
                receipt: a.receipt,
                fit: self.fit,
                profile: "fixed512_two_window_diagnostic_not_settled",
                measurements: a.measurements,
            },
        )
    }
}
fn failure(message: impl Into<String>) -> ResidentFailure64 {
    ResidentFailure64 {
        validation: None,
        operation: Some(message.into()),
        cleanup: None,
        receipt: None,
    }
}
struct Prepared {
    packet: StreamedTile64,
    layout: crate::Layout,
    indices: [Vec<u64>; 2],
    values: [Vec<f64>; 2],
    trace_indices: Vec<u64>,
    divisors: Vec<f64>,
    actual_batch: u64,
}
impl Prepared {
    fn input<'a>(
        &'a self,
        a: &Admission,
    ) -> metaclaw_cuda_driver::resident_persistent::PersistentInput64<'a> {
        use metaclaw_cuda_driver::{canonical::TileInput, resident_persistent::PersistentInput64};
        let c = self.packet.coefficients();
        let (e, h) = self.packet.fields();
        let (he, hh) = self.packet.histories();
        PersistentInput64 {
            yee: TileInput {
                layout: &self.layout.v,
                electric: true,
                dt: self.packet.dt(),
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
                packet_bytes: (self.packet.staging_and_result_bytes() + self.actual_batch) as usize,
                host_budget: a.receipt.backend_bound_bytes as usize,
            },
            electric_indices: &self.indices[0],
            magnetic_indices: &self.indices[1],
            trace_indices: &self.trace_indices,
            divisors: &self.divisors,
            source_identity: a.source,
            first_output_step: a.receipt.start_step + 1,
        }
    }
}
fn limits() -> metaclaw_cuda_driver::resident_persistent::PersistentLimits64 {
    metaclaw_cuda_driver::resident_persistent::PersistentLimits64 {
        device_bytes: 128 * 1024 * 1024,
        reserve: 1024 * 1024 * 1024,
        max_launches: 2560,
        deadline_seconds: 25.,
    }
}
#[allow(clippy::result_large_err, reason = "retain bounded failure receipt")]
fn prepare(
    run: &DielectricYee64<'_>,
    source: &DipoleTfsf64<'_>,
    a: &mut Admission,
) -> Result<Prepared, ResidentFailure64> {
    let grid = run.sampler().layout();
    let clock = std::time::Instant::now();
    let packet = StreamedTile64::gather_temporal(
        run,
        TilePlan64::new(grid, grid.cells())?,
        0,
        a.budget.packet_bytes,
    )?;
    a.receipt.gather_seconds = clock.elapsed().as_secs_f64();
    let source_clock = std::time::Instant::now();
    let mut indices: [Vec<u64>; 2] = core::array::from_fn(|_| Vec::new());
    let mut values: [Vec<f64>; 2] = core::array::from_fn(|_| Vec::new());
    for (s, f) in [Field::Electric, Field::Magnetic].into_iter().enumerate() {
        let coeff = source.temporal_coefficients(f);
        indices[s]
            .try_reserve_exact(coeff.len())
            .map_err(|_| Error::Shape)?;
        values[s]
            .try_reserve_exact(8 * coeff.len())
            .map_err(|_| Error::Shape)?;
        indices[s].extend(coeff.iter().map(|c| c.0));
        values[s].resize(8 * coeff.len(), 0.);
    }
    let actual_batch = (indices.iter().map(|v| v.capacity()).sum::<usize>()
        + values.iter().map(|v| v.capacity()).sum::<usize>()) as u64
        * 8
        + 512;
    if actual_batch > a.receipt.source_batch_bytes {
        return Err(Error::Shape.into());
    }
    let mut trace_indices = Vec::new();
    let mut divisors = Vec::new();
    let t = a.plan.traces().len();
    trace_indices
        .try_reserve_exact(t)
        .map_err(|_| Error::Shape)?;
    divisors.try_reserve_exact(t).map_err(|_| Error::Shape)?;
    for tr in a.plan.traces() {
        trace_indices.push(
            tr.index as u64
                + if tr.field == Field::Magnetic {
                    grid.count(Field::Electric)
                } else {
                    0
                },
        );
        divisors.push(tr.divisor);
    }
    if (trace_indices.capacity() + divisors.capacity()) * 8 > t * 16 + 1024 * 1024 {
        return Err(Error::Shape.into());
    }
    a.receipt.source_preparation_seconds = source_clock.elapsed().as_secs_f64();
    let prepared = Prepared {
        layout: packet.layout(),
        packet,
        indices,
        values,
        trace_indices,
        divisors,
        actual_batch,
    };
    let costs = prepared
        .input(a)
        .validate(limits())
        .map_err(|e| failure(format!("persistent capacity: {e:?}")))?;
    a.receipt.backend_actual_bound_bytes = costs.host_bytes as u64;
    a.receipt.device_payload_bytes = costs.device_bytes as u64;
    Ok(prepared)
}
/// Host-only prepared-fixture ledger. Allocates bounded packing, but never creates a CUDA context,
/// mutates a run, arms a permit, or admits process RSS/constructor peaks.
#[allow(
    clippy::result_large_err,
    reason = "Retain the same detailed failure receipt as execution"
)]
pub fn prepared_plan(
    run: &DielectricYee64<'_>,
    source: &DipoleTfsf64<'_>,
    surface: [[u64; 2]; 3],
    budget: ResidentBudget64,
) -> Result<ResidentReceipt64, ResidentFailure64> {
    let mut a = admit(run, source, surface, budget)?;
    let _prepared = prepare(run, source, &mut a)?;
    Ok(a.receipt)
}

#[allow(clippy::result_large_err, reason = "retain bounded failure receipt")]
pub(crate) fn produce(
    run: &DielectricYee64<'_>,
    source: &DipoleTfsf64<'_>,
    mut a: Admission,
    device: i32,
    architecture: metaclaw_cuda_driver::fixed_image::CanonicalArchitecture,
    armed: &std::cell::Cell<bool>,
) -> Result<Pending, ResidentFailure64> {
    use metaclaw_cuda_driver::resident_persistent::{PersistentBatch64, PersistentTileKernel64};
    a.plan.validate_binding(run, source)?;
    if a.token != run.state_token() {
        return Err(Error::InvalidClock.into());
    }
    #[cfg(test)]
    match HOST_CONTROL.with(|v| v.get()) {
        1 => {
            armed.set(true);
            return Err(failure("host-only armed failure before device"));
        }
        2 | 3 => {
            armed.set(true);
            return cpu_pending(run, source, a);
        }
        4..=6 => {
            armed.set(true);
            return host_import_refusal(run, a, HOST_CONTROL.with(|v| v.get()));
        }
        _ => {}
    }
    let mut prepared = prepare(run, source, &mut a)?;
    let input = prepared.input(&a);
    let limits = limits();
    let clock = std::time::Instant::now();
    armed.set(true);
    let mut owner = match PersistentTileKernel64::new(device, &input, limits, architecture) {
        Ok(owner) => owner,
        Err(error) => {
            return Err(ResidentFailure64 {
                validation: None,
                operation: Some(format!(
                    "persistent owner on requested device {device}: {error:?}"
                )),
                cleanup: Some("constructor returned no owner; cleanup outcome is unknown".into()),
                receipt: Some(a.receipt),
            });
        }
    };
    a.receipt.owner_setup_seconds = clock.elapsed().as_secs_f64();
    let clock = std::time::Instant::now();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        #[cfg(feature = "resident-test-hooks")]
        if let Some(fault) = NATIVE_FAULT.with(|f| f.get()) {
            use metaclaw_cuda_driver::resident_persistent::PersistentFault64 as LeafFault;
            let leaf = match fault {
                PersistentFault64::AtSecondWindow => Some(LeafFault::AtSecondWindow),
                PersistentFault64::AfterFirstSumReadback => Some(LeafFault::AfterFirstSumReadback),
                PersistentFault64::LateFit => None,
            };
            if let Some(leaf) = leaf {
                owner
                    .arm_fault(leaf)
                    .map_err(|e| format!("fault arm {e:?}"))?;
            }
        }
        for b in 0..64 {
            let source_clock = std::time::Instant::now();
            let start = a.receipt.start_step + 8 * b as u64;
            for (s, f) in [Field::Electric, Field::Magnetic].into_iter().enumerate() {
                let coeff = source.temporal_coefficients(f);
                for k in 0..8 {
                    let phase = source.temporal_phase(f, start + k as u64);
                    for (i, (_, v)) in coeff.iter().enumerate() {
                        prepared.values[s][k * coeff.len() + i] = (*v * phase).re;
                    }
                }
            }
            a.receipt.source_preparation_seconds += source_clock.elapsed().as_secs_f64();
            let bases = a
                .fit
                .as_ref()
                .ok_or_else(|| "missing fit".to_string())?
                .batch_bases(b)
                .map_err(|e| format!("basis {e:?}"))?;
            owner
                .execute_batch(&PersistentBatch64 {
                    source_identity: a.source,
                    batch_index: b,
                    source_input_start_step: start,
                    electric_values: &prepared.values[0],
                    magnetic_values: &prepared.values[1],
                    bases: &bases,
                })
                .map_err(|e| format!("batch {e:?}"))?;
        }
        owner.finish().map_err(|e| format!("finish {e:?}"))
    }));
    a.receipt.evolution_readback_seconds = clock.elapsed().as_secs_f64();
    a.receipt.launches = owner.stats().launches;
    a.receipt.image = owner.stats().image;
    a.receipt.device = device;
    let close = owner.close();
    a.receipt.explicit_close_ok = close.is_ok();
    if close.is_ok() {
        a.witness = Some(CompletionWitness::NativeClosed);
    }
    a.measurements = *owner.measurements();
    let m = a.measurements;
    a.receipt.measurements = metaclaw_cuda_driver::resident::ResidentMeasurements64 {
        uploaded_bytes: m.uploaded_bytes,
        downloaded_bytes: m.downloaded_bytes,
        retained_allocation_peak_bytes: m.retained_allocation_peak_bytes,
        source_upload_host_seconds: m.source_upload_host_seconds,
        yee_launch_host_seconds: m.yee_launch_host_seconds,
        source_launch_host_seconds: m.source_launch_host_seconds,
        timing_start_fence_host_seconds: m.timing_start_fence_host_seconds,
        completion_fence_host_seconds: m.completion_fence_host_seconds,
        close_host_seconds: m.close_host_seconds,
        gpu_event_interval_seconds: m.gpu_event_interval_seconds,
    };
    a.receipt.persistent_measurements = Some(
        metaclaw_cuda_driver::resident_observation::ObservationMeasurements64 {
            uploaded_bytes: m.uploaded_bytes,
            downloaded_bytes: m.downloaded_bytes,
            retained_allocation_peak_bytes: m.retained_allocation_peak_bytes,
            source_upload_host_seconds: m.source_upload_host_seconds,
            yee_launch_host_seconds: m.yee_launch_host_seconds,
            source_launch_host_seconds: m.source_launch_host_seconds,
            accumulation_launch_host_seconds: m.accumulation_launch_host_seconds,
            sum_readback_host_seconds: m.sum_readback_host_seconds,
            timing_start_fence_host_seconds: m.timing_start_fence_host_seconds,
            completion_fence_host_seconds: m.completion_fence_host_seconds,
            close_host_seconds: m.close_host_seconds,
            gpu_event_interval_seconds: m.gpu_event_interval_seconds,
        },
    );
    let out = match result {
        Ok(Ok(out)) if close.is_ok() => out,
        other => {
            return Err(ResidentFailure64 {
                validation: None,
                operation: Some(match other {
                    Ok(Err(e)) => e,
                    Err(_) => "persistent panic".into(),
                    _ => "close refused".into(),
                }),
                cleanup: close.err().map(|e| format!("{e:?}")),
                receipt: Some(a.receipt),
            });
        }
    };
    #[cfg(feature = "resident-test-hooks")]
    let out = {
        let mut out = out;
        if NATIVE_FAULT.with(|f| f.get()) == Some(PersistentFault64::LateFit) {
            out.raw_sums[1][0][2] = f64::NAN;
        }
        out
    };
    import(run, a, out.endpoint, out.raw_sums)
}
#[allow(clippy::result_large_err, reason = "retain bounded failure receipt")]
fn import(
    run: &DielectricYee64<'_>,
    mut a: Admission,
    out: metaclaw_cuda_driver::temporal::TemporalOutput64,
    banks: [Vec<[f64; 3]>; 2],
) -> Result<Pending, ResidentFailure64> {
    let clock = std::time::Instant::now();
    let grid = run.sampler().layout();
    let prepared=(||->Result<(FieldStorage64,FieldStorage64,CpmlHistory64,CpmlHistory64,PersistentFit64,u64),Error>{
    if out.electric.len() as u64 != grid.count(Field::Electric)
        || out.magnetic.len() as u64 != grid.count(Field::Magnetic)
        || out.electric_history.len() as u64 != 2 * grid.count(Field::Electric)
        || out.magnetic_history.len() as u64 != 2 * grid.count(Field::Magnetic)
    {
        return Err(Error::Shape);
    }
    // Fit and complete finite validation precede any endpoint publication.
    let fit = a.fit.take().ok_or(Error::Shape)?.finish_raw_banks(banks)?;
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
    e.copy_from_slice(0, &out.electric)?;
    h.copy_from_slice(0, &out.magnetic)?;
    let mut he = CpmlHistory64::new(grid, Field::Electric, run.profiles(), segment, remaining)?;
    remaining = remaining
        .checked_sub(he.allocated_bytes())
        .ok_or(Error::Shape)?;
    let mut hh = CpmlHistory64::new(grid, Field::Magnetic, run.profiles(), segment, remaining)?;
    remaining = remaining
        .checked_sub(hh.allocated_bytes())
        .ok_or(Error::Shape)?;
    for (hist, values) in [
        (&mut he, &out.electric_history),
        (&mut hh, &out.magnetic_history),
    ] {
        for (i, &v) in values.iter().enumerate() {
            hist.set(i as u64, v)?;
        }
    }
        Ok((e,h,he,hh,fit,a.receipt.output_state_bytes-remaining))
    })();
    a.receipt.import_seconds = clock.elapsed().as_secs_f64();
    let (e, h, he, hh, fit, actual) = match prepared {
        Ok(parts) => parts,
        Err(error) => {
            return Err(ResidentFailure64 {
                validation: Some(error),
                operation: Some("persistent post-close fit/endpoint import refused".into()),
                cleanup: None,
                receipt: Some(a.receipt),
            });
        }
    };
    a.receipt.actual_output_bytes = actual;
    Ok(Pending {
        admission: a,
        e,
        h,
        he,
        hh,
        fit,
    })
}

#[cfg(test)]
#[allow(clippy::result_large_err, reason = "bounded host control")]
fn cpu_pending(
    run: &DielectricYee64<'_>,
    source: &DipoleTfsf64<'_>,
    mut a: Admission,
) -> Result<Pending, ResidentFailure64> {
    let grid = run.sampler().layout();
    let mut packet = StreamedTile64::gather_temporal(
        run,
        TilePlan64::new(grid, grid.cells())?,
        0,
        a.budget.packet_bytes,
    )?;
    let mut banks: [Vec<[f64; 3]>; 2] = core::array::from_fn(|_| Vec::new());
    for bank in &mut banks {
        bank.try_reserve_exact(a.plan.traces().len())
            .map_err(|_| Error::Shape)?;
        bank.resize(a.plan.traces().len(), [0.; 3]);
    }
    if banks.iter().map(|b| b.capacity() * 24).sum::<usize>() > 8 * 1024 * 1024 {
        return Err(Error::Shape.into());
    }
    let deadline = std::time::Instant::now();
    for b in 0..64 {
        if deadline.elapsed().as_secs() >= 120 {
            return Err(failure("bounded host pending work cap"));
        }
        let bases = a.fit.as_ref().ok_or(Error::Shape)?.batch_bases(b)?;
        for (k, basis) in bases.iter().enumerate() {
            let step = a.receipt.start_step + (b * 8 + k) as u64;
            for field in [Field::Magnetic, Field::Electric] {
                let phase = source.temporal_phase(field, step);
                let coeff = source.temporal_coefficients(field);
                packet.temporal_half_step(field, grid, |i| {
                    Ok(coeff
                        .binary_search_by_key(&i, |c| c.0)
                        .ok()
                        .map(|j| (coeff[j].1 * phase).re))
                })?;
            }
            let (e, h) = packet.fields();
            for (t, rhs) in a.plan.traces().iter().zip(&mut banks[b / 32]) {
                let slot = usize::from(t.field == Field::Magnetic);
                let value = if slot == 0 { e[t.index] } else { h[t.index] } / t.divisor;
                for j in 0..3 {
                    rhs[j] += value * basis[slot][j];
                }
            }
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
    // This test-only producer has no device; private validation witness is not a CUDA receipt.
    a.witness = Some(CompletionWitness::HostControl);
    if HOST_CONTROL.with(|v| v.get()) == 3 {
        banks[1][0] = [f64::NAN; 3];
    }
    import(run, a, out, banks)
}

#[cfg(test)]
#[allow(clippy::result_large_err, reason = "bounded test-only import failure")]
fn host_import_refusal(
    run: &DielectricYee64<'_>,
    mut a: Admission,
    mode: u8,
) -> Result<Pending, ResidentFailure64> {
    let grid = run.sampler().layout();
    let ne = grid.count(Field::Electric) as usize;
    let nh = grid.count(Field::Magnetic) as usize;
    let mut out = metaclaw_cuda_driver::temporal::TemporalOutput64 {
        electric: vec![0.; ne],
        magnetic: vec![0.; nh],
        electric_history: vec![0.; 2 * ne],
        magnetic_history: vec![0.; 2 * nh],
    };
    let banks = core::array::from_fn(|_| vec![[0.; 3]; a.plan.traces().len()]);
    a.witness = Some(CompletionWitness::HostControl);
    match mode {
        4 => out.electric[0] = f64::NAN,
        5 => {
            out.magnetic.pop();
        }
        6 => a.receipt.output_state_bytes = 1,
        _ => return Err(Error::Shape.into()),
    }
    import(run, a, out, banks)
}
