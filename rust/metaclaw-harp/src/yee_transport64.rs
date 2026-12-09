//! Experimental FP64 dielectric Yee execution with u64 addressing.
//! No legacy Layout or global metric arrays in execution. Physical material
//! metrics are sampled at each global Yee control volume; exterior CPML is
//! axis-global. This is a bounded CPU infrastructure route, not qualified
//! large-aperture production support. Copper/PEC/terminal models are excluded.
use crate::{
    Error,
    cpml_storage64::CpmlHistory64,
    field_storage64::{FieldStorage64, FieldTransport64},
    physical::sampler64::PhysicalSampler64,
    tiled_grid::{Field, TilePlan64},
};

/// Axis-global dense convolution profiles. E rows are physical node indices;
/// H rows are primary-cell indices. No internal tile boundaries are represented.
#[derive(PartialEq)]
pub struct AxisCpml64 {
    pub electric: [Vec<[f64; 3]>; 3],
    pub magnetic: [Vec<[f64; 3]>; 3],
}
impl AxisCpml64 {
    pub fn validate(&self, cells: [u64; 3]) -> Result<(), Error> {
        for (a, &n) in cells.iter().enumerate() {
            if self.electric[a].len() as u64 != n + 1 || self.magnetic[a].len() as u64 != n {
                return Err(Error::Shape);
            }
            for p in self.electric[a].iter().chain(&self.magnetic[a]) {
                if p.iter().any(|v| !v.is_finite())
                    || p[0] <= 0.
                    || p[1] > 0.
                    || p[2] < 0.
                    || p[2] > 1.
                {
                    return Err(Error::InvalidCoefficient);
                }
            }
        }
        Ok(())
    }
}
/// Diagnostic wall clocks only; these do not certify numerical state.
#[derive(Clone, Copy, Default, Debug)]
pub struct StreamedTiming64 {
    pub gather_seconds: f64,
    pub backend_seconds: f64,
    pub verification_seconds: f64,
    pub scatter_seconds: f64,
}
/// Full resident fields and histories, but no global material/metric arrays.
/// Resource budgets do not bypass physical or numerical convergence gates.
#[derive(Clone, Copy)]
#[cfg_attr(not(feature="resident-persistent"),allow(dead_code,reason="persistent variant is default-off"))]
enum PersistentCompletion { Fixed512 { token:(u64,u64,(u64,u64)), source:u64, end:u64 } }
pub struct DielectricYee64<'a> {
    identity: u64,
    state_epoch: u64,
    streamed_timing: StreamedTiming64,
    source_certificate: Option<(u64, u64, (u64, u64))>,
    source_completion_span: u8,
    persistent_completion: Option<PersistentCompletion>,
    sampler: PhysicalSampler64<'a>,
    axes: &'a [Vec<f64>; 3],
    profiles: &'a AxisCpml64,
    dt: f64,
    pub transport: FieldTransport64,
    electric_history: CpmlHistory64,
    magnetic_history: CpmlHistory64,
    parallel: Option<(usize, u64)>,
}
impl<'a> DielectricYee64<'a> {
    pub fn streamed_timing(&self) -> StreamedTiming64 {
        self.streamed_timing
    }
    pub(crate) fn state_token(&self) -> (u64, u64, (u64, u64)) {
        (
            self.identity,
            self.state_epoch,
            self.transport.provenance_token(),
        )
    }
    pub(crate) fn identity(&self) -> u64 {
        self.identity
    }
    pub(crate) fn certify_source(&mut self, source: u64) -> Result<(), Error> {
        self.certify_source_with_span(
            source,
            if self.transport.completed_steps() == 0 {
                0
            } else {
                1
            },
        )
    }
    pub(crate) fn certify_source_with_span(&mut self, source: u64, span: u8) -> Result<(), Error> {
        if span > 8 || (span == 0) != (self.transport.completed_steps() == 0) {
            return Err(Error::InvalidClock);
        }
        if !self.transport.at_full_step() {
            return Err(Error::InvalidClock);
        }
        self.source_completion_span = span;
        self.persistent_completion = None;
        self.source_certificate = Some((
            source,
            self.transport.completed_steps(),
            self.transport.provenance_token(),
        ));
        Ok(())
    }
    pub(crate) fn source_is_current(&self, source: u64) -> bool {
        self.transport.at_full_step()
            && self.persistent_completion.is_none_or(|PersistentCompletion::Fixed512{token,source:bound,end}| token==self.state_token() && bound==source && end==self.transport.completed_steps())
            && self.source_certificate
                == Some((
                    source,
                    self.transport.completed_steps(),
                    self.transport.provenance_token(),
                ))
    }
    pub(crate) fn source_initialization_is_pristine(&self) -> bool {
        self.state_epoch == 0
            && self.transport.completed_steps() == 0
            && self.transport.at_full_step()
    }
    pub(crate) fn source_completion_span(&self) -> Option<u8> {
        let source = self.source_certificate?.0;
        if self.persistent_completion.is_some(){return None}
        self.source_is_current(source)
            .then_some(self.source_completion_span)
    }
    #[cfg(feature = "canonical-cuda")]
    pub(crate) fn admit_temporal_commit(
        &self,
    ) -> Result<(crate::field_storage64::TemporalFieldCommit64, u64), Error> {
        Ok((
            self.transport.admit_temporal_commit()?,
            self.state_epoch.checked_add(1).ok_or(Error::Overflow)?,
        ))
    }
    #[cfg(feature = "canonical-cuda")]
    pub(crate) fn poison_temporal_transaction(&mut self) {
        self.source_certificate = None;
        self.persistent_completion = None;
        self.state_epoch = self.state_epoch.saturating_add(1);
        self.transport.invalidate();
    }
    #[cfg(feature = "canonical-cuda")]
    pub(crate) fn commit_temporal(
        &mut self,
        pending: crate::temporal_endpoint64::PendingTemporalCommit64,
        source: u64,
    ) -> Result<crate::temporal_endpoint64::TemporalReceipt64, Error> {
        pending.validate(self, source)?;
        let (permit, epoch, e, h, he, hh, receipt) = pending.into_parts();
        self.transport.commit_temporal_fields(permit, e, h)?;
        self.electric_history = he;
        self.magnetic_history = hh;
        self.state_epoch = epoch;
        self.source_certificate = None;
        self.persistent_completion = None;
        Ok(receipt)
    }
    #[cfg(feature = "canonical-cuda")]
    pub(crate) fn admit_resident_commit(
        &self,
        span: u8,
    ) -> Result<(crate::field_storage64::TemporalFieldCommit64, u64), Error> {
        Ok((
            self.transport.admit_resident_commit(span)?,
            self.state_epoch.checked_add(1).ok_or(Error::Overflow)?,
        ))
    }
    #[cfg(feature = "canonical-cuda")]
    pub(crate) fn commit_resident(
        &mut self,
        pending: crate::resident_warmup64::PendingResident64,
        source: u64,
    ) -> Result<crate::resident_warmup64::ResidentReceipt64, Error> {
        pending.validate(self, source)?;
        let (permit, epoch, e, h, he, hh, receipt) = pending.into_parts();
        self.transport.commit_temporal_fields(permit, e, h)?;
        self.electric_history = he;
        self.magnetic_history = hh;
        self.state_epoch = epoch;
        self.source_certificate = None;
        self.persistent_completion = None;
        Ok(receipt)
    }

    #[cfg(feature="resident-persistent")]
    pub(crate) fn admit_persistent_commit(&self)->Result<(crate::field_storage64::PersistentFieldCommit64,u64),Error>{
        Ok((self.transport.admit_persistent_commit()?,self.state_epoch.checked_add(1).ok_or(Error::Overflow)?))
    }
    #[cfg(feature="resident-persistent")]
    #[allow(clippy::result_large_err,reason="retain known bounded failure receipt without allocating on error")]
    pub(crate) fn commit_persistent(&mut self,pending:crate::persistent_resident64::Pending,source:u64)->Result<crate::persistent_resident64::PersistentResult64,crate::resident_warmup64::ResidentFailure64>{
        if let Err(error)=pending.validate(self,source){return Err(pending.into_failure(error))}
        let(permit,epoch,e,h,he,hh,result)=pending.into_parts();
        if let Err(error)=self.transport.commit_persistent_fields(permit,e,h){return Err(crate::resident_warmup64::ResidentFailure64{validation:Some(error),operation:Some("persistent field commit refused".into()),cleanup:None,receipt:Some(result.receipt)})}
        self.electric_history=he;self.magnetic_history=hh;self.state_epoch=epoch;
        let end=self.transport.completed_steps();
        self.source_certificate=Some((source,end,self.transport.provenance_token()));
        self.persistent_completion=Some(PersistentCompletion::Fixed512{token:self.state_token(),source,end});
        Ok(result)
    }
    pub fn sampler(&self) -> &PhysicalSampler64<'a> {
        &self.sampler
    }
    pub fn dt_s(&self) -> f64 {
        self.dt
    }
    pub fn profiles(&self) -> &AxisCpml64 {
        self.profiles
    }

    /// Dry-run field and active-CPML storage only. Excludes caller-owned axes,
    /// geometry/profiles, source/DFT state, halos and preparation transients.
    pub fn required_state_bytes(
        grid: crate::tiled_grid::GlobalYee64,
        profiles: &AxisCpml64,
        segment: u64,
    ) -> Result<u64, Error> {
        let mut total = 0u64;
        for field in [Field::Electric, Field::Magnetic] {
            total = total
                .checked_add(FieldStorage64::required_bytes(grid.count(field), segment)?)
                .ok_or(Error::Overflow)?;
            total = total
                .checked_add(CpmlHistory64::required_bytes(
                    grid, field, profiles, segment,
                )?)
                .ok_or(Error::Overflow)?;
        }
        Ok(total)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        sampler: PhysicalSampler64<'a>,
        axes: &'a [Vec<f64>; 3],
        profiles: &'a AxisCpml64,
        dt: f64,
        extent: [u64; 3],
        segment: u64,
        resident_budget: u64,
        halo_budget: u64,
    ) -> Result<Self, Error> {
        if !dt.is_finite() || dt <= 0. {
            return Err(Error::InvalidClock);
        }
        let g = sampler.layout();
        if sampler.axes() != axes || !sampler.vacuum_cfl_is_safe() {
            return Err(Error::InvalidCoefficient);
        }
        if axes.iter().enumerate().any(|(a, x)| {
            x.len() as u64 != g.cells()[a] + 1
                || x.iter().any(|v| !v.is_finite())
                || x.windows(2).any(|p| p[0] >= p[1])
        }) {
            return Err(Error::InvalidGrid);
        }
        // Vacuum CFL is conservative for the supported ordinary dielectric inputs.
        let inv2: f64 = axes
            .iter()
            .map(|x| {
                let d = x
                    .windows(2)
                    .map(|p| p[1] - p[0])
                    .fold(f64::INFINITY, f64::min);
                1. / (d * d)
            })
            .sum();
        if dt * 299_792_458. * inv2.sqrt() >= 1. {
            return Err(Error::InvalidClock);
        }
        profiles.validate(g.cells())?;
        let he = CpmlHistory64::required_bytes(g, Field::Electric, profiles, segment)?;
        let hh = CpmlHistory64::required_bytes(g, Field::Magnetic, profiles, segment)?;
        let field_budget = resident_budget
            .checked_sub(he)
            .and_then(|v| v.checked_sub(hh))
            .ok_or(Error::Shape)?;
        let transport = FieldTransport64::zeroed_with_metric_cache(
            TilePlan64::new(g, extent)?,
            segment,
            field_budget,
            halo_budget,
        )?;
        let used = transport
            .field(Field::Electric)
            .allocated_bytes()
            .checked_add(transport.field(Field::Magnetic).allocated_bytes())
            .ok_or(Error::Overflow)?;
        let electric_history = CpmlHistory64::new(
            g,
            Field::Electric,
            profiles,
            segment,
            resident_budget - used - hh,
        )?;
        let magnetic_history = CpmlHistory64::new(
            g,
            Field::Magnetic,
            profiles,
            segment,
            resident_budget - used - electric_history.allocated_bytes(),
        )?;
        Ok(Self {
            identity: crate::field_storage64::new_identity64()?,
            state_epoch: 0,
            streamed_timing: StreamedTiming64::default(),
            source_certificate: None,
            source_completion_span: 0,
            persistent_completion: None,
            sampler,
            axes,
            profiles,
            dt,
            transport,
            electric_history,
            magnetic_history,
            parallel: None,
        })
    }
    pub fn history(&self, field: Field) -> &CpmlHistory64 {
        match field {
            Field::Electric => &self.electric_history,
            Field::Magnetic => &self.magnetic_history,
        }
    }
    pub fn half_step(&mut self, field: Field) -> Result<(), Error> {
        let before = self.transport.provenance_token();
        let result = self.half_step_impl(field);
        // Histories belong to the run, not its publicly replaceable transport.
        // A later restoration of old fields must not restore certification.
        if result.is_ok()
            || self.transport.provenance_token() != before
            || self.transport.is_poisoned()
        {
            self.source_certificate = None;
        self.persistent_completion = None;
            let Some(epoch) = self.state_epoch.checked_add(1) else {
                self.transport.invalidate();
                return Err(Error::Overflow);
            };
            self.state_epoch = epoch;
        }
        result
    }
    fn half_step_impl(&mut self, field: Field) -> Result<(), Error> {
        if let Some((workers, budget)) = self.parallel {
            return self.parallel_half_step(field, workers, budget);
        }
        let g = self.sampler.layout();
        let sampler = &self.sampler;
        let axes = self.axes;
        let profiles = self.profiles;
        let dt = self.dt;
        let history = match field {
            Field::Electric => &mut self.electric_history,
            Field::Magnetic => &mut self.magnetic_history,
        };
        self.transport.half_step_with_metrics(
            field,
            |f, c, q| match f {
                Field::Electric => Ok(sampler.electric(c, q)?.ie),
                Field::Magnetic => sampler.magnetic(c, q),
            },
            |index, c, q, old, halo| {
                let reads = g.curl_sources(field, index).ok_or(Error::InvalidIndex)?;
                let mut sum = 0.;
                if field == Field::Magnetic {
                    let sh = sampler.magnetic(c, q)?;
                    for term in 0..2 {
                        let b = (c + 1 + term) % 3;
                        let v0 = match reads[2 * term] {
                            Some(s) => {
                                let [value, ie] = halo.get_with_metric(Some(s))?;
                                ie * value
                            }
                            None => 0.,
                        };
                        let v1 = match reads[2 * term + 1] {
                            Some(s) => {
                                let [value, ie] = halo.get_with_metric(Some(s))?;
                                ie * value
                            }
                            None => 0.,
                        };
                        let k = usize::try_from(q[b]).map_err(|_| Error::Overflow)?;
                        let mut d = (v1 - v0) * sh / (axes[b][k + 1] - axes[b][k]);
                        d *= if term == 0 { 1. } else { -1. };
                        let p = profiles.magnetic[b][k];
                        let hi = term as u64 * g.count(field) + index;
                        let next = p[2] * history.get(hi)? + p[1] * d;
                        history.set(hi, next)?;
                        sum += p[0] * d + next;
                    }
                    Ok(old - dt * sum)
                } else {
                    let metric = sampler.electric(c, q)?;
                    let mut term = 0;
                    for a in 0..3 {
                        if a == c {
                            continue;
                        }
                        let b = 3 - a - c;
                        let k = usize::try_from(q[b]).map_err(|_| Error::Overflow)?;
                        let sign = if c == (a + 2) % 3 { 1. } else { -1. };
                        let v0 = match reads[2 * term] {
                            Some(s) => {
                                ({
                                    let [value, sh] = halo.get_with_metric(Some(s))?;
                                    sh * value
                                }) / (axes[b][k + 1] - axes[b][k])
                            }
                            None => 0.,
                        };
                        let v1 = match reads[2 * term + 1] {
                            Some(s) => {
                                ({
                                    let [value, sh] = halo.get_with_metric(Some(s))?;
                                    sh * value
                                }) / (axes[b][k] - axes[b][k - 1])
                            }
                            None => 0.,
                        };
                        let d = metric.ie * sign * (v1 - v0);
                        let p = profiles.electric[b][k];
                        let hi = term as u64 * g.count(field) + index;
                        let next = p[2] * history.get(hi)? + p[1] * d;
                        history.set(hi, next)?;
                        sum += p[0] * d + next;
                        term += 1;
                    }
                    let ca = (1. - dt * metric.loss / 2.) / (1. + dt * metric.loss / 2.);
                    let cb = dt / (1. + dt * metric.loss / 2.);
                    Ok(ca * old + cb * sum)
                }
            },
        )
    }
    /// Explicit transient budget includes worker halos, stacks and view metadata.
    pub fn set_parallel_workers(
        &mut self,
        workers: usize,
        transient_budget: u64,
    ) -> Result<(), Error> {
        if !self.transport.at_full_step() {
            return Err(Error::InvalidClock);
        }
        self.transport.worker_strips(workers)?;
        if transient_budget < workers as u64 * (self.transport.halo_bytes() + 1024 * 1024 + 16384) {
            return Err(Error::Shape);
        }
        self.parallel = Some((workers, transient_budget));
        Ok(())
    }
    pub fn set_serial(&mut self) -> Result<(), Error> {
        if !self.transport.at_full_step() {
            return Err(Error::InvalidClock);
        }
        self.parallel = None;
        Ok(())
    }
    fn parallel_half_step(
        &mut self,
        field: Field,
        workers: usize,
        budget: u64,
    ) -> Result<(), Error> {
        let g = self.sampler.layout();
        let sampler = &self.sampler;
        let axes = self.axes;
        let profiles = self.profiles;
        let dt = self.dt;
        let strips = self.transport.worker_strips(workers)?;
        let history = match field {
            Field::Electric => &mut self.electric_history,
            Field::Magnetic => &mut self.magnetic_history,
        };
        let history_budget = budget / 4;
        let histories = history.split_x_workers(&strips, history_budget)?;
        let updates = histories
            .into_iter()
            .map(|mut history| {
                move |index: u64,
                      c: usize,
                      q: [u64; 3],
                      old: f64,
                      halo: &crate::field_storage64::Halo64|
                      -> Result<f64, Error> {
                    let reads = g.curl_sources(field, index).ok_or(Error::InvalidIndex)?;
                    let mut sum = 0.;
                    if field == Field::Magnetic {
                        let sh = sampler.magnetic(c, q)?;
                        for term in 0..2 {
                            let b = (c + 1 + term) % 3;
                            let v0 = match reads[2 * term] {
                                Some(s) => {
                                    let [value, ie] = halo.get_with_metric(Some(s))?;
                                    ie * value
                                }
                                None => 0.,
                            };
                            let v1 = match reads[2 * term + 1] {
                                Some(s) => {
                                    let [value, ie] = halo.get_with_metric(Some(s))?;
                                    ie * value
                                }
                                None => 0.,
                            };
                            let k = usize::try_from(q[b]).map_err(|_| Error::Overflow)?;
                            let mut d = (v1 - v0) * sh / (axes[b][k + 1] - axes[b][k]);
                            d *= if term == 0 { 1. } else { -1. };
                            let p = profiles.magnetic[b][k];
                            let hi = term as u64 * g.count(field) + index;
                            let next = p[2] * history.get(hi)? + p[1] * d;
                            history.set(hi, next)?;
                            sum += p[0] * d + next;
                        }
                        Ok(old - dt * sum)
                    } else {
                        let metric = sampler.electric(c, q)?;
                        let mut term = 0;
                        for a in 0..3 {
                            if a == c {
                                continue;
                            }
                            let b = 3 - a - c;
                            let k = usize::try_from(q[b]).map_err(|_| Error::Overflow)?;
                            let sign = if c == (a + 2) % 3 { 1. } else { -1. };
                            let v0 = match reads[2 * term] {
                                Some(s) => {
                                    ({
                                        let [value, sh] = halo.get_with_metric(Some(s))?;
                                        sh * value
                                    }) / (axes[b][k + 1] - axes[b][k])
                                }
                                None => 0.,
                            };
                            let v1 = match reads[2 * term + 1] {
                                Some(s) => {
                                    ({
                                        let [value, sh] = halo.get_with_metric(Some(s))?;
                                        sh * value
                                    }) / (axes[b][k] - axes[b][k - 1])
                                }
                                None => 0.,
                            };
                            let d = metric.ie * sign * (v1 - v0);
                            let p = profiles.electric[b][k];
                            let hi = term as u64 * g.count(field) + index;
                            let next = p[2] * history.get(hi)? + p[1] * d;
                            history.set(hi, next)?;
                            sum += p[0] * d + next;
                            term += 1;
                        }
                        let ca = (1. - dt * metric.loss / 2.) / (1. + dt * metric.loss / 2.);
                        let cb = dt / (1. + dt * metric.loss / 2.);
                        Ok(ca * old + cb * sum)
                    }
                }
            })
            .collect();
        self.transport.half_step_parallel(
            field,
            |f, c, q| match f {
                Field::Electric => Ok(sampler.electric(c, q)?.ie),
                Field::Magnetic => sampler.magnetic(c, q),
            },
            updates,
            budget - history_budget,
        )
    }
}
impl DielectricYee64<'_> {
    /// Global coupled half-step with bounded tile staging and owned scatter.
    /// Any failure after admission leaves the whole trajectory poisoned.
    pub fn streamed_half_step(
        &mut self,
        field: Field,
        extent: [u64; 3],
        staging_budget: u64,
        executor: &mut impl crate::streamed_tile64::TileExecutor64,
    ) -> Result<(), Error> {
        self.streamed_half_step_internal(field, extent, staging_budget, true, |p| {
            executor.execute(p)
        })
    }
    // Only this module may select the fixed canonical route without recomputation.
    fn streamed_half_step_internal(
        &mut self,
        field: Field,
        extent: [u64; 3],
        staging_budget: u64,
        verify: bool,
        mut execute: impl FnMut(
            &crate::streamed_tile64::StreamedTile64,
        ) -> Result<Vec<(u64, crate::float64::CellUpdate)>, Error>,
    ) -> Result<(), Error> {
        use crate::streamed_tile64::StreamedTile64;
        let plan = TilePlan64::new(self.sampler.layout(), extent)?;
        if StreamedTile64::required_upper_bound(plan, field)? > staging_budget {
            return Err(Error::Shape);
        }
        self.transport.begin_streamed(field)?;
        self.source_certificate = None;
        self.persistent_completion = None;
        self.state_epoch = self.state_epoch.checked_add(1).ok_or(Error::Overflow)?;
        for tile in 0..plan.count() {
            let clock = std::time::Instant::now();
            let packet =
                StreamedTile64::gather_in_progress(self, plan, tile, field, staging_budget);
            self.streamed_timing.gather_seconds += clock.elapsed().as_secs_f64();
            let packet = packet?;
            let clock = std::time::Instant::now();
            let result = execute(&packet);
            self.streamed_timing.backend_seconds += clock.elapsed().as_secs_f64();
            let result = result?;
            let clock = std::time::Instant::now();
            if verify {
                let reference = packet.evaluate_owned()?;
                if result.len() != reference.len()
                    || result.iter().zip(&reference).any(|((i, a), (j, b))| {
                        i != j
                            || a.value.to_bits() != b.value.to_bits()
                            || a.history
                                .iter()
                                .zip(b.history)
                                .any(|(a, b)| a.to_bits() != b.to_bits())
                    })
                {
                    return Err(Error::InvalidCoefficient);
                }
            }
            self.streamed_timing.verification_seconds += clock.elapsed().as_secs_f64();
            let clock = std::time::Instant::now();
            if result.len() != packet.ownership().len() {
                return Err(Error::Shape);
            }
            for ((index, value), (expected, _)) in result.iter().zip(packet.ownership()) {
                if index != expected
                    || !value.value.is_finite()
                    || value.history.iter().any(|v| !v.is_finite())
                {
                    return Err(Error::InvalidCoefficient);
                }
            }
            let count = self.sampler.layout().count(field);
            let history = match field {
                Field::Electric => &mut self.electric_history,
                Field::Magnetic => &mut self.magnetic_history,
            };
            for (index, value) in result {
                self.transport.write_streamed(field, index, value.value)?;
                for term in 0..2 {
                    history.set(term as u64 * count + index, value.history[term])?;
                }
            }
            self.streamed_timing.scatter_seconds += clock.elapsed().as_secs_f64();
        }
        self.transport.finish_streamed(field)
    }
}

#[cfg(feature = "canonical-cuda")]
impl DielectricYee64<'_> {
    /// Fixed embedded canonical CUDA path. The generic executor remains verified.
    /// No image/module/result injection or public unchecked commit is available.
    pub fn canonical_cuda_half_step(
        &mut self,
        field: Field,
        extent: [u64; 3],
        host_budget: u64,
        kernel: &mut metaclaw_cuda_driver::canonical::CanonicalTileKernel,
    ) -> Result<(), Error> {
        let plan = TilePlan64::new(self.sampler.layout(), extent)?;
        let packet_bound =
            crate::streamed_tile64::StreamedTile64::required_upper_bound(plan, field)?;
        // Conservative simultaneous packet + encoded copies + raw/decoded readbacks
        // + both leaf/HARP results + descriptor/driver scratch. No volume allocation.
        let peak = packet_bound
            .checked_mul(6)
            .and_then(|v| v.checked_add(65536))
            .ok_or(Error::Overflow)?;
        if peak > host_budget {
            return Err(Error::Shape);
        }
        let host_budget = usize::try_from(host_budget).map_err(|_| Error::Overflow)?;
        self.streamed_half_step_internal(field, extent, packet_bound, false, |p| {
            let c = p.coefficients();
            let l = p.layout();
            let (e, h) = p.fields();
            let (he, hh) = p.histories();
            let input = metaclaw_cuda_driver::canonical::TileInput {
                layout: &l.v,
                electric: field == Field::Electric,
                dt: p.dt(),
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
                owned: p.ownership(),
                packet_bytes: usize::try_from(packet_bound).map_err(|_| Error::Overflow)?,
                host_budget,
            };
            let result = kernel
                .execute(&input)
                .map_err(|_| Error::InvalidCoefficient)?;
            let mut out = Vec::new();
            out.try_reserve_exact(result.len())
                .map_err(|_| Error::Shape)?;
            out.extend(result.into_iter().map(|(i, v)| {
                (
                    i,
                    crate::float64::CellUpdate {
                        value: v.value,
                        history: v.history,
                    },
                )
            }));
            Ok(out)
        })
    }
}
#[cfg(all(test, feature = "canonical-cuda"))]
mod temporal_epoch_tests {
    #[test]
    fn overflow_admission_is_read_only_and_poisoning_remains_infallible() {
        crate::source_transport64::temporal_transaction_tests::fixture(|source, run, _| {
            run.state_epoch = u64::MAX;
            let token = run.state_token();
            assert!(run.admit_temporal_commit().is_err());
            assert_eq!(run.state_token(), token);
            assert!(!run.transport.is_poisoned());
            run.poison_temporal_transaction();
            assert!(run.transport.is_poisoned());
            assert!(run.source_certificate.is_none());
            assert!(!source.matches_run(run));
            assert_eq!(run.state_epoch, u64::MAX);
        });
    }
}
