//! Budgeted global64 closed-box ideal-dipole TFSF adapter.
//! No global incident arrays, legacy Layout, volume forcing, or tile sources.
//! Continuous dipole samples retain discretization residual: this adapter's
//! implementation parity does not replace source/exterior/mesh convergence.
use crate::{
    Error,
    incident_field::Dipole,
    physical::{MU0, sampler64::PhysicalSampler64},
    tiled_grid::{Bounds64, Field, GlobalYee64},
    yee_transport64::{AxisCpml64, DielectricYee64},
};
use rustfft::num_complex::Complex64 as C;
#[derive(Clone, Copy)]
pub struct SourceBudget64 {
    pub max_candidates: u64,
    pub max_bytes: u64,
    pub max_steps: u64,
}
/// Conservative capacity accounting for this implemented source assembler.
/// No source samples or volume arrays are allocated by this dry-run function.
#[derive(Clone, Copy, Debug)]
pub struct SourceMemory64 {
    pub candidate_capacity: u64,
    pub candidate_bytes: u64,
    pub electric_correction_bytes: u64,
    pub magnetic_correction_bytes: u64,
    pub real_injection_scratch_bytes: u64,
    pub coordinate_bytes: u64,
    pub slab_bytes: u64,
    pub resident_bytes: u64,
    pub preparation_peak_bytes: u64,
}
impl SourceMemory64 {
    pub fn for_node_bounds(grid: GlobalYee64, limits: [[u64; 2]; 3]) -> Result<Self, Error> {
        if (0..3).any(|a| {
            limits[a][0] < 1
                || limits[a][0] >= limits[a][1]
                || limits[a][1].saturating_add(2) > grid.cells()[a]
        }) {
            return Err(Error::InvalidGrid);
        }
        let mut cap = 0u64;
        for axis in 0..3 {
            let n = (0..3).try_fold(18u64, |n, a| {
                if a == axis {
                    Ok(n)
                } else {
                    n.checked_mul(limits[a][1] - limits[a][0] + 3)
                        .ok_or(Error::Overflow)
                }
            })?;
            cap = cap.checked_add(n).ok_or(Error::Overflow)?;
        }
        let candidate_bytes = cap.checked_mul(8).ok_or(Error::Overflow)?;
        let electric_correction_bytes = cap.checked_mul(24).ok_or(Error::Overflow)?;
        let magnetic_correction_bytes = electric_correction_bytes;
        let real_injection_scratch_bytes = cap.checked_mul(16).ok_or(Error::Overflow)?;
        let coordinate_bytes = grid.cells().iter().try_fold(0u64, |n, &a| {
            a.checked_add(1)
                .and_then(|v| v.checked_mul(8))
                .and_then(|v| n.checked_add(v))
                .ok_or(Error::Overflow)
        })?;
        let slab_bytes = 6 * core::mem::size_of::<Bounds64>() as u64;
        let resident_bytes = electric_correction_bytes
            .checked_add(magnetic_correction_bytes)
            .and_then(|n| n.checked_add(real_injection_scratch_bytes))
            .and_then(|n| n.checked_add(coordinate_bytes))
            .ok_or(Error::Overflow)?;
        let preparation_peak_bytes = resident_bytes
            .checked_add(candidate_bytes)
            .and_then(|n| n.checked_add(slab_bytes))
            .ok_or(Error::Overflow)?;
        Ok(Self {
            candidate_capacity: cap,
            candidate_bytes,
            electric_correction_bytes,
            magnetic_correction_bytes,
            real_injection_scratch_bytes,
            coordinate_bytes,
            slab_bytes,
            resident_bytes,
            preparation_peak_bytes,
        })
    }
}
pub struct DipoleTfsf64<'a> {
    identity: u64,
    run_identity: Option<u64>,
    axes: &'a [Vec<f64>; 3],
    grid: GlobalYee64,
    nodes: [Vec<f64>; 3],
    profiles: &'a AxisCpml64,
    dipole: Dipole,
    bounds: [[f64; 2]; 3],
    dt: f64,
    electric: Vec<(u64, C)>,
    magnetic: Vec<(u64, C)>,
    scratch: Vec<(u64, f64)>,
    initialized: bool,
    steps: u64,
    max_steps: u64,
    allocated: u64,
}
fn each(b: Bounds64, mut f: impl FnMut([u64; 3]) -> Result<(), Error>) -> Result<(), Error> {
    for x in b.start[0]..b.end[0] {
        for y in b.start[1]..b.end[1] {
            for z in b.start[2]..b.end[2] {
                f([x, y, z])?;
            }
        }
    }
    Ok(())
}
impl<'a> DipoleTfsf64<'a> {
    /// Read-only qualification clock; does not grant source or commit authority.
    #[cfg(feature = "resident-test-hooks")]
    pub fn persistent_test_steps(&self) -> u64 {
        self.steps
    }
    pub(crate) fn identity(&self) -> u64 {
        self.identity
    }
    pub(crate) fn matches_run(&self, run: &DielectricYee64<'_>) -> bool {
        self.run_identity == Some(run.identity()) && run.source_is_current(self.identity)
    }
    pub fn dipole(&self) -> &Dipole {
        &self.dipole
    }
    pub fn bounds(&self) -> [[f64; 2]; 3] {
        self.bounds
    }

    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        axes: &'a [Vec<f64>; 3],
        sampler: &PhysicalSampler64<'_>,
        profiles: &'a AxisCpml64,
        dt: f64,
        dipole: Dipole,
        bounds: [[f64; 2]; 3],
        budget: SourceBudget64,
    ) -> Result<Self, Error> {
        let grid = sampler.layout();
        if sampler.axes() != axes
            || !sampler.vacuum_cfl_is_safe()
            || !dt.is_finite()
            || dt <= 0.
            || budget.max_steps == 0
            || budget.max_steps > 1_000_000
        {
            return Err(Error::InvalidCoefficient);
        }
        profiles.validate(grid.cells())?;
        let dx = axes[0][1] - axes[0][0];
        if axes.iter().any(|a| {
            a.windows(2)
                .any(|w| ((w[1] - w[0]) / dx - 1.).abs() > 1e-10)
        }) {
            return Err(Error::InvalidGrid);
        }
        let omega = 2. * core::f64::consts::PI * dipole.frequency_hz();
        let c0 = 1. / (crate::physical::EPS0 * MU0).sqrt();
        if ((omega * dt / 2.).sin() * dx / (c0 * dt)).abs() >= 1. {
            return Err(Error::InvalidClock);
        }
        if omega * dt >= core::f64::consts::PI || dt * 299_792_458. * 3f64.sqrt() >= dx {
            return Err(Error::InvalidClock);
        }
        if (0..3).all(|a| {
            dipole.position_m()[a] >= axes[a][0]
                && dipole.position_m()[a] <= axes[a][axes[a].len() - 1]
        }) {
            return Err(Error::InvalidCoefficient);
        }
        if !sampler.supports_inside(bounds, 2. * dx) {
            return Err(Error::InvalidCoefficient);
        }
        let mut limits = [[0u64; 2]; 3];
        for a in 0..3 {
            for side in 0..2 {
                let ids: Vec<_> = axes[a]
                    .iter()
                    .enumerate()
                    .filter(|(_, v)| (**v - bounds[a][side]).abs() <= 1e-14)
                    .map(|(i, _)| i)
                    .collect();
                if ids.len() != 1 {
                    return Err(Error::InvalidGrid);
                }
                limits[a][side] = ids[0] as u64;
            }
            let [lo, hi] = limits[a];
            if lo < 3 || hi + 3 > grid.cells()[a] || lo >= hi {
                return Err(Error::InvalidGrid);
            }
            // Entire two-cell exterior collar must have identity CPML metrics.
            for q in lo - 2..=hi + 2 {
                for p in [
                    profiles.electric[a][q as usize],
                    profiles.magnetic[a][q as usize],
                ] {
                    if p[0] != 1. || p[1] != 0. {
                        return Err(Error::InvalidCoefficient);
                    }
                }
            }
        }
        // Surface slabs only. Cross-sections include one-cell edge/corner halo.
        let mut slabs = Vec::new();
        slabs.try_reserve_exact(6).map_err(|_| Error::Shape)?;
        let mut cap = 0u64;
        for axis in 0..3 {
            for side in 0..2 {
                let mut b = Bounds64 {
                    start: limits.map(|v| v[0] - 1),
                    end: limits.map(|v| v[1] + 2),
                };
                b.start[axis] = limits[axis][side] - 1;
                b.end[axis] = limits[axis][side] + 2;
                cap = cap
                    .checked_add(b.count()?.checked_mul(3).ok_or(Error::Overflow)?)
                    .ok_or(Error::Overflow)?;
                slabs.push(b);
            }
        }
        // Includes candidates, both complex correction arrays and real scratch.
        let estimate = SourceMemory64::for_node_bounds(grid, limits)?;
        if cap != estimate.candidate_capacity
            || cap > budget.max_candidates
            || estimate.preparation_peak_bytes > budget.max_bytes
        {
            return Err(Error::Shape);
        }
        let cap = usize::try_from(cap).map_err(|_| Error::Overflow)?;
        let mut candidates = Vec::new();
        candidates
            .try_reserve_exact(cap)
            .map_err(|_| Error::Shape)?;
        let mut electric = Vec::new();
        electric.try_reserve_exact(cap).map_err(|_| Error::Shape)?;
        let mut magnetic = Vec::new();
        magnetic.try_reserve_exact(cap).map_err(|_| Error::Shape)?;
        let mut scratch = Vec::new();
        scratch.try_reserve_exact(cap).map_err(|_| Error::Shape)?;
        let mut nodes: [Vec<f64>; 3] = core::array::from_fn(|_| Vec::new());
        for a in 0..3 {
            nodes[a]
                .try_reserve_exact(axes[a].len())
                .map_err(|_| Error::Shape)?;
            nodes[a].push(0.);
            for w in axes[a].windows(2) {
                let last = *nodes[a].last().unwrap();
                nodes[a].push(last + (w[1] - w[0]));
            }
        }
        let allocated = nodes.iter().map(|a| a.capacity() as u64 * 8).sum::<u64>()
            + (candidates.capacity() as u64) * 8
            + (electric.capacity() as u64 + magnetic.capacity() as u64) * 24
            + (scratch.capacity() as u64) * 16
            + (slabs.capacity() * core::mem::size_of::<Bounds64>()) as u64;
        if allocated > budget.max_bytes {
            return Err(Error::Shape);
        }
        let mut out = Self {
            identity: crate::field_storage64::new_identity64()?,
            run_identity: None,
            axes,
            grid,
            nodes,
            profiles,
            dipole,
            bounds,
            dt,
            electric,
            magnetic,
            scratch,
            initialized: false,
            steps: 0,
            max_steps: budget.max_steps,
            allocated,
        };
        let vacuum = PhysicalSampler64::new(axes, &[], &[], &[], false)?;
        for field in [Field::Electric, Field::Magnetic] {
            candidates.clear();
            for c in 0..3 {
                for b in &slabs {
                    each(*b, |q| {
                        if let Some(i) = grid.index(field, c, q) {
                            candidates.push(i);
                        }
                        Ok(())
                    })?;
                }
            }
            candidates.sort_unstable();
            candidates.dedup();
            for &i in &candidates {
                let (c, q) = grid.decode(field, i).ok_or(Error::InvalidIndex)?;
                let mask = if out.inside(out.position(field, c, q)) {
                    1.
                } else {
                    0.
                };
                let mut reim = [0.; 2];
                for (part, result) in reim.iter_mut().enumerate() {
                    *result = mask * out.vacuum_update(&vacuum, field, i, part, false)?
                        - out.vacuum_update(&vacuum, field, i, part, true)?;
                }
                if reim.iter().any(|v| !v.is_finite()) {
                    return Err(Error::NonFinite);
                }
                if reim[0] != 0. || reim[1] != 0. {
                    let entry = (i, C::new(reim[0], reim[1]));
                    if field == Field::Electric {
                        out.electric.push(entry);
                    } else {
                        out.magnetic.push(entry);
                    }
                }
            }
        }
        Ok(out)
    }
    fn position(&self, field: Field, c: usize, q: [u64; 3]) -> [f64; 3] {
        core::array::from_fn(|a| {
            let k = q[a] as usize;
            if (field == Field::Electric) == (a == c) {
                self.nodes[a][k] + (self.axes[a][k + 1] - self.axes[a][k]) / 2. + self.axes[a][0]
            } else {
                self.nodes[a][k] + 0. + self.axes[a][0]
            }
        })
    }
    fn inside(&self, p: [f64; 3]) -> bool {
        (0..3).all(|a| p[a] >= self.bounds[a][0] && p[a] <= self.bounds[a][1])
    }
    fn sample(
        &self,
        vacuum: &PhysicalSampler64<'_>,
        field: Field,
        c: usize,
        q: [u64; 3],
        masked: bool,
    ) -> Result<C, Error> {
        let p = self.position(field, c, q);
        if masked && !self.inside(p) {
            return Ok(C::new(0., 0.));
        }
        let f = self.dipole.field(p).map_err(|_| Error::NonFinite)?;
        Ok(if field == Field::Electric {
            f.e[c] * vacuum.electric(c, q)?.mass.sqrt()
        } else {
            f.h[c] * (MU0 * vacuum.magnetic(c, q)?)
        })
    }
    fn vacuum_update(
        &self,
        vacuum: &PhysicalSampler64<'_>,
        field: Field,
        index: u64,
        part: usize,
        masked: bool,
    ) -> Result<f64, Error> {
        let (c, q) = self.grid.decode(field, index).ok_or(Error::InvalidIndex)?;
        let reads = self
            .grid
            .curl_sources(field, index)
            .ok_or(Error::InvalidIndex)?;
        let mut values = [0.; 4];
        for j in 0..4 {
            if let Some(s) = reads[j] {
                let z = self.sample(vacuum, field.opposite(), s.component, s.point, masked)?;
                values[j] = if part == 0 { z.re } else { z.im };
            }
        }
        let mut sum = 0.;
        if field == Field::Magnetic {
            let sh = vacuum.magnetic(c, q)?;
            for term in 0..2 {
                let b = (c + 1 + term) % 3;
                let k = q[b] as usize;
                let v0 = reads[2 * term]
                    .map(|s| {
                        vacuum
                            .electric(s.component, s.point)
                            .map(|m| m.ie * values[2 * term])
                    })
                    .transpose()?
                    .unwrap_or(0.);
                let v1 = reads[2 * term + 1]
                    .map(|s| {
                        vacuum
                            .electric(s.component, s.point)
                            .map(|m| m.ie * values[2 * term + 1])
                    })
                    .transpose()?
                    .unwrap_or(0.);
                let mut d = (v1 - v0) * sh / (self.axes[b][k + 1] - self.axes[b][k]);
                d *= if term == 0 { 1. } else { -1. };
                sum += d + 0.;
            }
            Ok(0. - self.dt * sum)
        } else {
            let ie = vacuum.electric(c, q)?.ie;
            let mut term = 0;
            for a in 0..3 {
                if a == c {
                    continue;
                }
                let b = 3 - a - c;
                let k = q[b] as usize;
                let sign = if c == (a + 2) % 3 { 1. } else { -1. };
                let v0 = reads[2 * term]
                    .map(|s| {
                        vacuum.magnetic(s.component, s.point).map(|sh| {
                            sh * values[2 * term] / (self.axes[b][k + 1] - self.axes[b][k])
                        })
                    })
                    .transpose()?
                    .unwrap_or(0.);
                let v1 = reads[2 * term + 1]
                    .map(|s| {
                        vacuum.magnetic(s.component, s.point).map(|sh| {
                            sh * values[2 * term + 1] / (self.axes[b][k] - self.axes[b][k - 1])
                        })
                    })
                    .transpose()?
                    .unwrap_or(0.);
                sum += ie * sign * (v1 - v0) + 0.;
                term += 1;
            }
            Ok(0. + self.dt * sum)
        }
    }
    pub fn allocated_preparation_bytes(&self) -> u64 {
        self.allocated
    }
    pub fn correction_counts(&self) -> [usize; 2] {
        [self.electric.len(), self.magnetic.len()]
    }
    pub fn initialize(&mut self, run: &mut DielectricYee64<'_>) -> Result<(), Error> {
        if self.initialized
            || !run.source_initialization_is_pristine()
            || run.sampler().layout() != self.grid
            || run.dt_s() != self.dt
            || run.sampler().axes() != self.axes
            || run.profiles() != self.profiles
            || !run
                .sampler()
                .supports_inside(self.bounds, 2. * (self.axes[0][1] - self.axes[0][0]))
        {
            return Err(Error::InvalidClock);
        }
        let vacuum = PhysicalSampler64::new(self.axes, &[], &[], &[], false)?;
        let phase = C::from_polar(
            1.,
            2. * core::f64::consts::PI * self.dipole.frequency_hz() * self.dt / 2.,
        );
        let result = (|| {
            for f in [Field::Electric, Field::Magnetic] {
                for i in 0..self.grid.count(f) {
                    let (c, q) = self.grid.decode(f, i).ok_or(Error::InvalidIndex)?;
                    let z = self.sample(&vacuum, f, c, q, true)?;
                    let value = if f == Field::Electric {
                        z.re
                    } else {
                        (z * phase).re
                    };
                    run.transport.initialize(f, i, value)?;
                }
            }
            Ok(())
        })();
        if result.is_err() {
            run.transport.invalidate();
        } else {
            run.certify_source(self.identity)?;
            self.run_identity = Some(run.identity());
            self.initialized = true;
        }
        result
    }
    pub fn advance(&mut self, run: &mut DielectricYee64<'_>) -> Result<(), Error> {
        self.advance_using(run, |run, field| run.half_step(field))
    }
    pub fn advance_streamed(
        &mut self,
        run: &mut DielectricYee64<'_>,
        extent: [u64; 3],
        staging_budget: u64,
        executor: &mut impl crate::streamed_tile64::TileExecutor64,
    ) -> Result<(), Error> {
        self.advance_using(run, |run, field| {
            run.streamed_half_step(field, extent, staging_budget, executor)
        })
    }
    #[cfg(feature = "canonical-cuda")]
    pub fn advance_canonical_cuda(
        &mut self,
        run: &mut DielectricYee64<'_>,
        extent: [u64; 3],
        host_budget: u64,
        kernel: &mut metaclaw_cuda_driver::canonical::CanonicalTileKernel,
    ) -> Result<(), Error> {
        self.advance_using(run, |run, field| {
            run.canonical_cuda_half_step(field, extent, host_budget, kernel)
        })
    }
    /// Opt-in bounded contiguous two-step advance through the existing source authority.
    /// Every-step observers refuse this span; resume ordinary steps for observation windows.
    #[cfg(feature = "canonical-cuda")]
    pub fn advance_two_steps_canonical_cuda(
        &mut self,
        run: &mut DielectricYee64<'_>,
        extent: [u64; 3],
        budget: crate::temporal_endpoint64::TemporalBudget64,
        kernel: &mut metaclaw_cuda_driver::temporal::TemporalTileKernel64,
        proof: &crate::temporal_endpoint64::TemporalTopology64,
    ) -> Result<crate::temporal_endpoint64::TemporalReceipt64, Error> {
        let clock = std::time::Instant::now();
        let admission = crate::temporal_endpoint64::admit_canonical_block(
            run, self, extent, budget, kernel, proof,
        )?;
        let end = self.steps.checked_add(2).ok_or(Error::Overflow)?;
        let preflight = clock.elapsed().as_secs_f64();
        let mut guard = CanonicalBlockGuard {
            run,
            committed: false,
        };
        let pending = crate::temporal_endpoint64::produce_canonical_pending(
            guard.run, self, kernel, proof, admission,
        )?;
        let commit = std::time::Instant::now();
        let mut receipt = guard.run.commit_temporal(pending, self.identity)?;
        self.steps = end;
        guard.run.certify_source_with_span(self.identity, 2)?;
        receipt.commit_seconds = commit.elapsed().as_secs_f64();
        receipt.preflight_seconds = preflight;
        receipt.total_seconds = clock.elapsed().as_secs_f64();
        guard.committed = true;
        Ok(receipt)
    }
    /// Small opt-in resident warmup. No intermediate host state or observer samples are published.
    #[cfg(feature = "canonical-cuda")]
    #[allow(
        clippy::result_large_err,
        reason = "Preserve bounded failure evidence without a new failure-path allocation."
    )]
    pub fn advance_resident_warmup(
        &mut self,
        run: &mut DielectricYee64<'_>,
        steps: u8,
        budget: crate::resident_warmup64::ResidentBudget64,
        device: i32,
        architecture: metaclaw_cuda_driver::fixed_image::CanonicalArchitecture,
    ) -> Result<
        crate::resident_warmup64::ResidentReceipt64,
        crate::resident_warmup64::ResidentFailure64,
    > {
        let clock = std::time::Instant::now();
        self.validate_resident_span(run, steps)?;
        let admission = crate::resident_warmup64::admit(run, self, steps, budget)?;
        let end = self
            .steps
            .checked_add(steps as u64)
            .ok_or(Error::Overflow)?;
        let preflight = clock.elapsed().as_secs_f64();
        let mut guard = CanonicalBlockGuard {
            run,
            committed: false,
        };
        let pending = match crate::resident_warmup64::produce(
            guard.run,
            self,
            admission,
            device,
            architecture,
        ) {
            Ok(p) => p,
            Err(mut error) => {
                if let Some(r) = &mut error.receipt {
                    r.preflight_seconds = preflight;
                    r.total_seconds = clock.elapsed().as_secs_f64();
                }
                return Err(error);
            }
        };
        let commit = std::time::Instant::now();
        let mut receipt = guard.run.commit_resident(pending, self.identity)?;
        self.steps = end;
        guard.run.certify_source_with_span(self.identity, steps)?;
        receipt.preflight_seconds = preflight;
        receipt.commit_seconds = commit.elapsed().as_secs_f64();
        receipt.total_seconds = clock.elapsed().as_secs_f64();
        guard.committed = true;
        Ok(receipt)
    }

    /// Distinct opt-in 40-launch observation profile. Raw fitted data is not an ordinary observer window.
    #[cfg(feature = "resident-observation")]
    #[allow(
        clippy::result_large_err,
        reason = "Retain bounded failure evidence inline."
    )]
    pub fn advance_resident_observation(
        &mut self,
        run: &mut DielectricYee64<'_>,
        surface: [[u64; 2]; 3],
        budget: crate::resident_warmup64::ResidentBudget64,
        device: i32,
        architecture: metaclaw_cuda_driver::fixed_image::CanonicalArchitecture,
    ) -> Result<
        crate::resident_observation64::ObservationResult64,
        crate::resident_warmup64::ResidentFailure64,
    > {
        let clock = std::time::Instant::now();
        self.validate_resident_span(run, 8)?;
        let admission = crate::resident_warmup64::admit_observation(run, self, budget)?;
        let observation = crate::resident_observation64::ObservationPlan64::new(
            run,
            self,
            surface,
            24 * 1024 * 1024,
        )?;
        let first = observation.first_step();
        let conditions = observation.conditions();
        let metadata = observation.metadata();
        let end = self.steps.checked_add(8).ok_or(Error::Overflow)?;
        let preflight = clock.elapsed().as_secs_f64();
        let mut guard = CanonicalBlockGuard {
            run,
            committed: false,
        };
        let pending = match crate::resident_warmup64::produce_observation(
            guard.run,
            self,
            admission,
            observation,
            device,
            architecture,
        ) {
            Ok(p) => p,
            Err(mut error) => {
                if let Some(r) = &mut error.receipt {
                    r.preflight_seconds = preflight;
                    r.total_seconds = clock.elapsed().as_secs_f64();
                }
                return Err(error);
            }
        };
        let (endpoint, fitted) = pending.into_parts();
        let commit = std::time::Instant::now();
        let mut receipt = guard.run.commit_resident(endpoint, self.identity)?;
        self.steps = end;
        guard.run.certify_source_with_span(self.identity, 8)?;
        receipt.commit_seconds = commit.elapsed().as_secs_f64();
        receipt.preflight_seconds = preflight;
        receipt.total_seconds = clock.elapsed().as_secs_f64();
        guard.committed = true;
        Ok(crate::resident_observation64::ObservationResult64 {
            trajectory: receipt,
            metadata,
            fitted,
            first_step: first,
            last_step: end,
            samples: 8,
            surface_limits: surface,
            gram_conditions: conditions,
            trace_order: "all E, all H, authoritative face-local surface duplicates; each in native global order; [DC,Re,Im] exp(+i omega t)",
        })
    }

    #[cfg(feature = "resident-persistent")]
    pub(crate) fn validate_persistent_span(&self, run: &DielectricYee64<'_>) -> Result<(), Error> {
        self.temporal_two_step_source(run)?;
        if self.steps.checked_add(512).ok_or(Error::Overflow)? > self.max_steps {
            return Err(Error::InvalidClock);
        }
        Ok(())
    }
    /// Separate fixed512 profile. No intermediate physical observer certificate is issued.
    #[cfg(feature = "resident-persistent")]
    #[allow(clippy::result_large_err, reason = "retain bounded failure evidence")]
    pub fn advance_resident_persistent(
        &mut self,
        run: &mut DielectricYee64<'_>,
        surface: [[u64; 2]; 3],
        budget: crate::resident_warmup64::ResidentBudget64,
        device: i32,
        architecture: metaclaw_cuda_driver::fixed_image::CanonicalArchitecture,
    ) -> Result<
        crate::persistent_resident64::PersistentResult64,
        crate::resident_warmup64::ResidentFailure64,
    > {
        let clock = std::time::Instant::now();
        let admission = crate::persistent_resident64::admit(run, self, surface, budget)?;
        let end = self.steps.checked_add(512).ok_or(Error::Overflow)?;
        let preflight = clock.elapsed().as_secs_f64();
        let armed = std::cell::Cell::new(false);
        let mut guard = PersistentBlockGuard {
            run,
            armed: &armed,
            committed: false,
        };
        let pending = match crate::persistent_resident64::produce(
            guard.run,
            self,
            admission,
            device,
            architecture,
            &armed,
        ) {
            Ok(p) => p,
            Err(mut error) => {
                if let Some(r) = &mut error.receipt {
                    r.preflight_seconds = preflight;
                    r.total_seconds = clock.elapsed().as_secs_f64();
                }
                return Err(error);
            }
        };
        let commit = std::time::Instant::now();
        let mut result = match guard.run.commit_persistent(pending, self.identity) {
            Ok(r) => r,
            Err(mut error) => {
                if let Some(r) = &mut error.receipt {
                    r.preflight_seconds = preflight;
                    r.total_seconds = clock.elapsed().as_secs_f64();
                }
                return Err(error);
            }
        };
        self.steps = end;
        guard.committed = true;
        result.receipt.preflight_seconds = preflight;
        result.receipt.commit_seconds = commit.elapsed().as_secs_f64();
        result.receipt.total_seconds = clock.elapsed().as_secs_f64();
        Ok(result)
    }
    /// Shared admission of the resident warmup and observation profiles; both exist only with `canonical-cuda`.
    #[cfg(feature = "canonical-cuda")]
    pub(crate) fn validate_resident_span(
        &self,
        run: &DielectricYee64<'_>,
        steps: u8,
    ) -> Result<(), Error> {
        self.temporal_two_step_source(run)?;
        if !(2..=8).contains(&steps)
            || self
                .steps
                .checked_add(steps as u64)
                .ok_or(Error::Overflow)?
                > self.max_steps
        {
            return Err(Error::InvalidClock);
        }
        Ok(())
    }
    pub(crate) fn temporal_two_step_source(&self, run: &DielectricYee64<'_>) -> Result<(), Error> {
        if !self.initialized
            || !self.matches_run(run)
            || self.steps != run.transport.completed_steps()
            || run.dt_s() != self.dt
            || run.sampler().layout() != self.grid
            || run.sampler().axes() != self.axes
            || run.profiles() != self.profiles
            || self.steps.checked_add(2).ok_or(Error::Overflow)? > self.max_steps
        {
            return Err(Error::InvalidClock);
        }
        Ok(())
    }
    pub(crate) fn temporal_phase(&self, field: Field, step: u64) -> C {
        let omega = 2. * core::f64::consts::PI * self.dipole.frequency_hz();
        C::from_polar(
            1.,
            -omega * (step as f64 + if field == Field::Magnetic { 0. } else { 0.5 }) * self.dt,
        )
    }
    pub(crate) fn temporal_coefficients(&self, field: Field) -> &[(u64, C)] {
        if field == Field::Magnetic {
            &self.magnetic
        } else {
            &self.electric
        }
    }
    fn advance_using(
        &mut self,
        run: &mut DielectricYee64<'_>,
        mut advance: impl FnMut(&mut DielectricYee64<'_>, Field) -> Result<(), Error>,
    ) -> Result<(), Error> {
        if !self.initialized
            || !self.matches_run(run)
            || run.dt_s() != self.dt
            || run.sampler().layout() != self.grid
            || run.sampler().axes() != self.axes
            || run.profiles() != self.profiles
            || self.steps != run.transport.completed_steps()
            || self.steps >= self.max_steps
        {
            return Err(Error::InvalidClock);
        }
        let omega = 2. * core::f64::consts::PI * self.dipole.frequency_hz();
        for field in [Field::Magnetic, Field::Electric] {
            advance(run, field)?;
            let expected = self.steps + u64::from(field == Field::Electric);
            if run.transport.completed_steps() != expected || run.transport.is_poisoned() {
                run.transport.invalidate();
                return Err(Error::InvalidClock);
            }
            let phase = C::from_polar(
                1.,
                -omega
                    * (self.steps as f64 + if field == Field::Magnetic { 0. } else { 0.5 })
                    * self.dt,
            );
            self.scratch.clear();
            let source = if field == Field::Magnetic {
                &self.magnetic
            } else {
                &self.electric
            };
            for &(i, z) in source {
                self.scratch.push((i, (z * phase).re));
            }
            if let Err(e) = run.transport.add_after_half_step(field, &self.scratch) {
                run.transport.invalidate();
                return Err(e);
            }
        }
        self.steps += 1;
        run.certify_source(self.identity)?;
        Ok(())
    }
}

/// Raw point-only source context. Deliberately cannot expose its inner adapter,
/// initialize a production run, issue an identity, or mint a source certificate.
/// Between-sample masks are allowed only here; production prepare is unchanged.
pub(crate) struct RawDipolePoints64<'a> {
    inner: DipoleTfsf64<'a>,
}
impl<'a> RawDipolePoints64<'a> {
    // Retains the immutable production-prepared source, without initializing a
    // production transport or issuing any trajectory/observer certificate.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn production_prepared(
        axes: &'a [Vec<f64>; 3],
        sampler: &PhysicalSampler64<'_>,
        profiles: &'a AxisCpml64,
        dt: f64,
        dipole: Dipole,
        bounds: [[f64; 2]; 3],
        budget: SourceBudget64,
    ) -> Result<Self, Error> {
        let out = Self {
            inner: DipoleTfsf64::prepare(axes, sampler, profiles, dt, dipole, bounds, budget)?,
        };
        // Position is separable and inside() is the conjunction of axis masks.
        // Prove each staggered axis classifier using this retained source's
        // actual coordinate evaluation, without a full-volume scan.
        for f in [Field::Electric, Field::Magnetic] {
            for c in 0..3 {
                let b = out.inner.grid.bounds(f, c).ok_or(Error::InvalidIndex)?;
                for a in 0..2 {
                    for v in b.start[a]..b.end[a] {
                        let mut q = b.start;
                        q[a] = v;
                        let mut r = q;
                        r[a] = out.inner.grid.cells()[a]
                            - v
                            - u64::from((f == Field::Electric) == (a == c));
                        out.inner.grid.index(f, c, r).ok_or(Error::InvalidIndex)?;
                        let x = out.inner.position(f, c, q)[a];
                        let y = out.inner.position(f, c, r)[a];
                        let inside = |v| v >= out.inner.bounds[a][0] && v <= out.inner.bounds[a][1];
                        if x != -y || inside(x) != inside(y) {
                            return Err(Error::InvalidGrid);
                        }
                    }
                }
            }
        }
        Ok(out)
    }
    pub(crate) fn production_prepared_identity(&self) -> Option<u64> {
        (self.inner.identity != 0).then_some(self.inner.identity)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        axes: &'a [Vec<f64>; 3],
        sampler: &PhysicalSampler64<'_>,
        profiles: &'a AxisCpml64,
        dt: f64,
        dipole: Dipole,
        bounds: [[f64; 2]; 3],
        budget: u64,
    ) -> Result<Self, Error> {
        let grid = sampler.layout();
        profiles.validate(grid.cells())?;
        if sampler.axes() != axes || !sampler.vacuum_cfl_is_safe() || !dt.is_finite() || dt <= 0. {
            return Err(Error::InvalidCoefficient);
        }
        let dx = axes[0][1] - axes[0][0];
        if axes.iter().any(|a| {
            a.windows(2)
                .any(|w| ((w[1] - w[0]) / dx - 1.).abs() > 1e-10)
        }) {
            return Err(Error::InvalidGrid);
        }
        let omega = 2. * core::f64::consts::PI * dipole.frequency_hz();
        let c0 = 1. / (crate::physical::EPS0 * MU0).sqrt();
        if ((omega * dt / 2.).sin() * dx / (c0 * dt)).abs() >= 1.
            || omega * dt >= core::f64::consts::PI
            || dt * 299_792_458. * 3f64.sqrt() >= dx
        {
            return Err(Error::InvalidClock);
        }
        if (0..3).all(|a| {
            dipole.position_m()[a] >= axes[a][0]
                && dipole.position_m()[a] <= axes[a][axes[a].len() - 1]
        }) || !sampler.supports_inside(bounds, 2. * dx)
        {
            return Err(Error::InvalidCoefficient);
        }
        for a in 0..3 {
            let [lo, hi] = bounds[a];
            if !lo.is_finite()
                || !hi.is_finite()
                || lo >= hi
                || lo < axes[a][0] + 3. * dx
                || hi > axes[a][axes[a].len() - 1] - 3. * dx
            {
                return Err(Error::InvalidGrid);
            }
            // Physical collar, independent of whether mask faces hit a node.
            for (q, &position) in axes[a].iter().enumerate() {
                if position >= lo - 2. * dx && position <= hi + 2. * dx {
                    let p = profiles.electric[a][q];
                    if p[0] != 1. || p[1] != 0. {
                        return Err(Error::InvalidCoefficient);
                    }
                }
                // H profiles live at cell midpoints. Conservatively require
                // identity on every cell intersecting the physical collar.
                if q < profiles.magnetic[a].len()
                    && axes[a][q + 1] >= lo - 2. * dx
                    && position <= hi + 2. * dx
                {
                    let p = profiles.magnetic[a][q];
                    if p[0] != 1. || p[1] != 0. {
                        return Err(Error::InvalidCoefficient);
                    }
                }
            }
        }
        let planned = axes.iter().try_fold(
            core::mem::size_of::<Self>() as u64 + dipole.heap_bytes() as u64,
            |n, a| {
                n.checked_add((a.len() as u64).checked_mul(8).ok_or(Error::Overflow)?)
                    .ok_or(Error::Overflow)
            },
        )?;
        if planned > budget {
            return Err(Error::Shape);
        }
        let mut nodes: [Vec<f64>; 3] = core::array::from_fn(|_| Vec::new());
        for a in 0..3 {
            nodes[a]
                .try_reserve_exact(axes[a].len())
                .map_err(|_| Error::Shape)?;
            nodes[a].push(0.);
            for w in axes[a].windows(2) {
                let last = *nodes[a].last().unwrap();
                nodes[a].push(last + (w[1] - w[0]));
            }
        }
        let inner = DipoleTfsf64 {
            identity: 0,
            run_identity: None,
            axes,
            grid,
            nodes,
            profiles,
            dipole,
            bounds,
            dt,
            electric: Vec::new(),
            magnetic: Vec::new(),
            scratch: Vec::new(),
            initialized: false,
            steps: 0,
            max_steps: 0,
            allocated: 0,
        };
        let out = Self { inner };
        if out
            .heap_bytes()?
            .checked_add(core::mem::size_of::<Self>() as u64)
            .ok_or(Error::Overflow)?
            > budget
        {
            return Err(Error::Shape);
        }
        Ok(out)
    }
    pub(crate) fn heap_bytes(&self) -> Result<u64, Error> {
        let arrays = (self.inner.electric.capacity() as u64)
            .checked_add(self.inner.magnetic.capacity() as u64)
            .and_then(|v| v.checked_mul(24))
            .and_then(|v| v.checked_add((self.inner.scratch.capacity() as u64).checked_mul(16)?))
            .ok_or(Error::Overflow)?;
        self.inner.nodes.iter().try_fold(
            arrays
                .checked_add(self.inner.dipole.heap_bytes() as u64)
                .ok_or(Error::Overflow)?,
            |n, a| {
                n.checked_add(
                    (a.capacity() as u64)
                        .checked_mul(8)
                        .ok_or(Error::Overflow)?,
                )
                .ok_or(Error::Overflow)
            },
        )
    }
    pub(crate) fn masked(&self, f: Field, c: usize, q: [u64; 3]) -> Result<bool, Error> {
        self.inner.grid.index(f, c, q).ok_or(Error::InvalidIndex)?;
        Ok(self.inner.inside(self.inner.position(f, c, q)))
    }
    pub(crate) fn initial(&self, f: Field, c: usize, q: [u64; 3]) -> Result<f64, Error> {
        self.inner.grid.index(f, c, q).ok_or(Error::InvalidIndex)?;
        let vacuum = PhysicalSampler64::new(self.inner.axes, &[], &[], &[], false)?;
        let z = self.inner.sample(&vacuum, f, c, q, true)?;
        let value = if f == Field::Electric {
            z.re
        } else {
            (z * C::from_polar(
                1.,
                2. * core::f64::consts::PI * self.inner.dipole.frequency_hz() * self.inner.dt / 2.,
            ))
            .re
        };
        if !value.is_finite() {
            return Err(Error::NonFinite);
        }
        Ok(value)
    }
    pub(crate) fn correction(&self, f: Field, c: usize, q: [u64; 3]) -> Result<C, Error> {
        let i = self.inner.grid.index(f, c, q).ok_or(Error::InvalidIndex)?;
        if self.inner.identity != 0 {
            // Use the retained production assembler's exact immutable corrections.
            let entries = if f == Field::Electric {
                &self.inner.electric
            } else {
                &self.inner.magnetic
            };
            return Ok(entries
                .binary_search_by_key(&i, |v| v.0)
                .map(|j| entries[j].1)
                .unwrap_or(C::new(0., 0.)));
        }
        let mask = self.masked(f, c, q)?;
        // A constant mask commutes exactly with this linear local curl.
        // Skip it without sampling the analytic field or allocating arrays.
        let reads = self
            .inner
            .grid
            .curl_sources(f, i)
            .ok_or(Error::InvalidIndex)?;
        let mut same = true;
        for r in reads.into_iter().flatten() {
            if self.masked(f.opposite(), r.component, r.point)? != mask {
                same = false;
                break;
            }
        }
        if same {
            return Ok(C::new(0., 0.));
        }
        let vacuum = PhysicalSampler64::new(self.inner.axes, &[], &[], &[], false)?;
        let mut reim = [0.; 2];
        for (part, v) in reim.iter_mut().enumerate() {
            *v = (if mask { 1. } else { 0. })
                * self.inner.vacuum_update(&vacuum, f, i, part, false)?
                - self.inner.vacuum_update(&vacuum, f, i, part, true)?;
        }
        if reim.iter().any(|v| !v.is_finite()) {
            return Err(Error::NonFinite);
        }
        Ok(C::new(reim[0], reim[1]))
    }
}

#[cfg(feature = "canonical-cuda")]
struct CanonicalBlockGuard<'r, 'a> {
    run: &'r mut DielectricYee64<'a>,
    committed: bool,
}
#[cfg(feature = "canonical-cuda")]
impl Drop for CanonicalBlockGuard<'_, '_> {
    fn drop(&mut self) {
        if !self.committed {
            self.run.poison_temporal_transaction();
        }
    }
}
#[cfg(all(test, feature = "canonical-cuda"))]
pub(crate) mod temporal_transaction_tests {
    use super::*;
    use crate::{
        physical::{CpmlSettings, boundary64::exterior_cpml},
        surface_capture_exec64::{CaptureBudget64, SurfaceCapture64},
        target_stream64::TargetStream64,
    };
    pub(crate) fn fixture(
        test: impl FnOnce(&mut DipoleTfsf64<'_>, &mut DielectricYee64<'_>, &[Vec<f64>; 3]),
    ) {
        let axes: [Vec<f64>; 3] =
            core::array::from_fn(|_| (0..=24).map(|i| i as f64 * 0.00025).collect());
        let dt = 0.25e-12;
        let profiles = exterior_cpml(
            &axes,
            dt,
            [[2, 2]; 3],
            CpmlSettings {
                reflection: 1e-8,
                kappa: 3.,
                alpha_rate: 0.,
                grading_order: 3.,
            },
        )
        .unwrap();
        let sampler = PhysicalSampler64::new(&axes, &[], &[], &[], false).unwrap();
        let dipole = Dipole::new(
            [0.003, 0.003, -5.],
            60e9,
            [1e-12.into(), 0.0.into(), 0.0.into()],
            "bounded transaction test",
        )
        .unwrap();
        let mut source = DipoleTfsf64::prepare(
            &axes,
            &sampler,
            &profiles,
            dt,
            dipole,
            [[0.00125, 0.00475]; 3],
            SourceBudget64 {
                max_candidates: 1_000_000,
                max_bytes: 10_000_000,
                max_steps: 20,
            },
        )
        .unwrap();
        let mut run = DielectricYee64::new(
            sampler,
            &axes,
            &profiles,
            dt,
            [12; 3],
            101,
            64 * 1024 * 1024,
            4 * 1024 * 1024,
        )
        .unwrap();
        source.initialize(&mut run).unwrap();
        test(&mut source, &mut run, &axes);
    }
    #[cfg(feature = "resident-test-hooks")]
    fn resident_native_failure(
        fault: metaclaw_cuda_driver::resident::ResidentFault64,
        launches: u64,
    ) {
        assert_eq!(
            std::env::var("METACLAW_STREAMED_TILE_LOCAL_5090")
                .ok()
                .as_deref(),
            Some("1")
        );
        let resource = metaclaw_cuda_driver::driver::resource_probe(0).unwrap();
        assert_eq!(resource.device_name, "NVIDIA GeForce RTX 5090");
        resource
            .admit_allocation(128 * 1024 * 1024, 128 * 1024 * 1024, 1024 * 1024 * 1024)
            .unwrap();
        fixture(|source, run, _| {
            use crate::resident_warmup64::{NATIVE_FAULT, ResidentBudget64};
            struct Reset;
            impl Drop for Reset {
                fn drop(&mut self) {
                    NATIVE_FAULT.with(|v| v.set(None));
                }
            }
            let _reset = Reset;
            let snapshot = |r: &DielectricYee64<'_>| {
                let mut v = Vec::new();
                for f in [Field::Electric, Field::Magnetic] {
                    for i in 0..r.sampler().layout().count(f) {
                        v.push(r.transport.field(f).get(i).unwrap().to_bits());
                    }
                    for i in 0..2 * r.sampler().layout().count(f) {
                        v.push(r.history(f).get(i).unwrap().to_bits());
                    }
                }
                v
            };
            let before = snapshot(run);
            let token = run.state_token();
            NATIVE_FAULT.with(|v| v.set(Some(fault)));
            let error = source
                .advance_resident_warmup(
                    run,
                    8,
                    ResidentBudget64 {
                        total_bytes: 256 * 1024 * 1024,
                        packet_bytes: 64 * 1024 * 1024,
                        external_bytes: 16 * 1024 * 1024,
                    },
                    0,
                    metaclaw_cuda_driver::fixed_image::CanonicalArchitecture::Sm89,
                )
                .unwrap_err();
            let receipt = error.receipt.as_ref().expect("native failure receipt");
            assert_eq!(receipt.launches, launches);
            assert!(receipt.explicit_close_ok);
            assert_eq!(receipt.actual_output_bytes, 0);
            assert!(error.cleanup.is_none());
            assert!(error.operation.is_some());
            assert_eq!(snapshot(run), before);
            assert_eq!(source.steps, 0);
            assert_eq!(run.transport.completed_steps(), 0);
            assert_ne!(run.state_token(), token);
            assert!(run.transport.is_poisoned());
            assert!(source.advance(run).is_err());
            println!(
                "RESIDENT_NATIVE_FAILURE {}",
                serde_json::json!({"fault":format!("{fault:?}"),"expected_launches":launches,"receipt":receipt.to_json(),"operation":error.operation,"all_initial_state_bits_unchanged":true,"both_clocks_unchanged":true,"poisoned":true,"continuation_refused":true})
            );
        });
    }
    #[cfg(feature = "resident-test-hooks")]
    #[test]
    #[ignore = "native resident qualification requires separate approval and30s/512MiB supervisor"]
    fn resident_native_failure_after_h() {
        resident_native_failure(
            metaclaw_cuda_driver::resident::ResidentFault64::AfterMagneticYee,
            1,
        );
    }
    #[cfg(feature = "resident-test-hooks")]
    #[test]
    #[ignore = "native resident qualification requires separate approval and30s/512MiB supervisor"]
    fn resident_native_failure_after_source() {
        resident_native_failure(
            metaclaw_cuda_driver::resident::ResidentFault64::AfterMagneticSource,
            2,
        );
    }
    #[cfg(feature = "resident-test-hooks")]
    #[test]
    #[ignore = "native resident qualification requires separate approval and30s/512MiB supervisor"]
    fn resident_native_failure_after_e() {
        resident_native_failure(
            metaclaw_cuda_driver::resident::ResidentFault64::AfterElectricYee,
            3,
        );
    }

    #[cfg(all(feature = "resident-observation", feature = "resident-test-hooks"))]
    fn observation_native_failure(mode: u8) {
        use crate::resident_warmup64::{
            NATIVE_OBSERVATION_FAULT, NATIVE_OBSERVATION_LATE_FIT, ResidentBudget64,
        };
        use metaclaw_cuda_driver::resident_observation::ObservationFault64;
        assert_eq!(
            std::env::var("METACLAW_STREAMED_TILE_LOCAL_5090")
                .ok()
                .as_deref(),
            Some("1")
        );
        let resource = metaclaw_cuda_driver::driver::resource_probe(0).unwrap();
        assert_eq!(resource.device_name, "NVIDIA GeForce RTX 5090");
        resource
            .admit_allocation(128 * 1024 * 1024, 128 * 1024 * 1024, 1024 * 1024 * 1024)
            .unwrap();
        fixture(|source, run, _| {
            struct Reset;
            impl Drop for Reset {
                fn drop(&mut self) {
                    NATIVE_OBSERVATION_FAULT.with(|v| v.set(None));
                    NATIVE_OBSERVATION_LATE_FIT.with(|v| v.set(false));
                }
            }
            let _reset = Reset;
            let snapshot = |r: &DielectricYee64<'_>| {
                let mut v = Vec::new();
                for f in [Field::Electric, Field::Magnetic] {
                    for i in 0..r.sampler().layout().count(f) {
                        v.push(r.transport.field(f).get(i).unwrap().to_bits());
                    }
                    for i in 0..2 * r.sampler().layout().count(f) {
                        v.push(r.history(f).get(i).unwrap().to_bits());
                    }
                }
                v
            };
            let before = snapshot(run);
            let token = run.state_token();
            match mode {
                1 => NATIVE_OBSERVATION_FAULT
                    .with(|v| v.set(Some(ObservationFault64::AfterAccumulation))),
                2 => NATIVE_OBSERVATION_FAULT
                    .with(|v| v.set(Some(ObservationFault64::DuringSumReadback))),
                3 => NATIVE_OBSERVATION_LATE_FIT.with(|v| v.set(true)),
                _ => panic!("invalid frozen mode"),
            }
            let error = source
                .advance_resident_observation(
                    run,
                    [[8, 16]; 3],
                    ResidentBudget64 {
                        total_bytes: 256 * 1024 * 1024,
                        packet_bytes: 64 * 1024 * 1024,
                        external_bytes: 16 * 1024 * 1024,
                    },
                    0,
                    metaclaw_cuda_driver::fixed_image::CanonicalArchitecture::Sm89,
                )
                .unwrap_err();
            let receipt = error
                .receipt
                .as_ref()
                .expect("complete native failure receipt");
            let expected_launches = if mode == 1 { 5 } else { 40 };
            assert_eq!(receipt.launches, expected_launches);
            assert!(receipt.explicit_close_ok);
            assert_eq!(receipt.actual_output_bytes, 0);
            assert!(error.cleanup.is_none());
            assert!(error.operation.is_some());
            let measured = receipt.observation_measurements.as_ref().unwrap();
            assert_eq!(
                measured.downloaded_bytes,
                if mode == 1 { 0 } else { 3_964_032 }
            );
            assert_eq!(snapshot(run), before);
            assert_eq!(source.steps, 0);
            assert_eq!(run.transport.completed_steps(), 0);
            assert_ne!(run.state_token(), token);
            assert!(run.transport.is_poisoned());
            assert!(source.advance(run).is_err());
            println!(
                "OBSERVATION_NATIVE_FAILURE {}",
                serde_json::json!({"mode":mode,"expected_launches":expected_launches,"receipt":receipt.to_json(),"operation":error.operation,"all_initial_state_bits_unchanged":true,"state_values":before.len(),"both_clocks_unchanged":true,"poisoned":true,"continuation_refused":true,"device_uuid":resource.device_uuid,"full_array_admitted":false})
            );
        });
    }
    #[cfg(all(feature = "resident-observation", feature = "resident-test-hooks"))]
    #[test]
    #[ignore = "native observation qualification needs separate reviewed supervisor and approval"]
    fn observation_native_failure_after_accumulation() {
        observation_native_failure(1);
    }
    #[cfg(all(feature = "resident-observation", feature = "resident-test-hooks"))]
    #[test]
    #[ignore = "native observation qualification needs separate reviewed supervisor and approval"]
    fn observation_native_failure_during_readback() {
        observation_native_failure(2);
    }
    #[cfg(all(feature = "resident-observation", feature = "resident-test-hooks"))]
    #[test]
    #[ignore = "native observation qualification needs separate reviewed supervisor and approval"]
    fn observation_native_failure_late_fit() {
        observation_native_failure(3);
    }
    #[test]
    fn resident_prepared_host_failure_poisons_without_device_or_clock_advance() {
        use crate::resident_warmup64::{FAIL_BEFORE_DEVICE, ResidentBudget64};
        fixture(|source, run, _| {
            let token = run.state_token();
            let snapshot = |run: &DielectricYee64<'_>| {
                let mut v = Vec::new();
                for f in [Field::Electric, Field::Magnetic] {
                    for i in 0..run.sampler().layout().count(f) {
                        v.push(run.transport.field(f).get(i).unwrap().to_bits());
                    }
                    for i in 0..2 * run.sampler().layout().count(f) {
                        v.push(run.history(f).get(i).unwrap().to_bits());
                    }
                }
                v
            };
            let before = snapshot(run);
            FAIL_BEFORE_DEVICE.with(|v| v.set(true));
            let result = source.advance_resident_warmup(
                run,
                8,
                ResidentBudget64 {
                    total_bytes: 256 * 1024 * 1024,
                    packet_bytes: 64 * 1024 * 1024,
                    external_bytes: 16 * 1024 * 1024,
                },
                0,
                metaclaw_cuda_driver::fixed_image::CanonicalArchitecture::Sm89,
            );
            FAIL_BEFORE_DEVICE.with(|v| v.set(false));
            let error = result.unwrap_err();
            assert!(
                error
                    .operation
                    .as_deref()
                    .is_some_and(|s| s.starts_with("test-only failure"))
            );
            assert!(run.transport.is_poisoned());
            assert_ne!(run.state_token(), token);
            assert_eq!(source.steps, 0);
            assert_eq!(run.transport.completed_steps(), 0);
            assert_eq!(snapshot(run), before);
            assert!(source.advance(run).is_err());
        });
    }
    #[test]
    fn resident_preflight_and_cpu_endpoint_import_preserve_authority() {
        use crate::resident_warmup64::{ResidentBudget64, admit, cpu_pending_for_test};
        let budget = ResidentBudget64 {
            total_bytes: 256 * 1024 * 1024,
            packet_bytes: 64 * 1024 * 1024,
            external_bytes: 16 * 1024 * 1024,
        };
        let mut expected = Vec::new();
        let mut expected_target = (0, 0, 0);
        fixture(|source, run, axes| {
            for _ in 0..8 {
                source.advance(run).unwrap();
            }
            for f in [Field::Electric, Field::Magnetic] {
                for i in 0..run.sampler().layout().count(f) {
                    expected.push(run.transport.field(f).get(i).unwrap().to_bits());
                }
                for i in 0..2 * run.sampler().layout().count(f) {
                    expected.push(run.history(f).get(i).unwrap().to_bits());
                }
            }
            let mut target = TargetStream64::new(
                axes,
                run,
                source,
                [[axes[0][8], axes[0][16]]; 3],
                [0.003, 0.003, 3000.],
                0,
                1000,
                20,
            )
            .unwrap();
            for _ in 0..6 {
                source.advance(run).unwrap();
                target.push(run).unwrap();
            }
            let reading = target.reading().unwrap();
            expected_target = (
                reading.total_e.re.to_bits(),
                reading.total_e.im.to_bits(),
                reading.samples,
            );
        });
        fixture(|source, run, axes| {
            let token = run.state_token();
            assert!(
                admit(
                    run,
                    source,
                    8,
                    ResidentBudget64 {
                        total_bytes: 0,
                        ..budget
                    }
                )
                .is_err()
            );
            assert!(admit(run, source, 9, budget).is_err());
            assert_eq!(run.state_token(), token);
            assert!(source.matches_run(run));
            let a = admit(run, source, 8, budget).unwrap();
            let pending = cpu_pending_for_test(run, source, a).unwrap();
            run.commit_resident(pending, source.identity).unwrap();
            source.steps = 8;
            run.certify_source_with_span(source.identity, 8).unwrap();
            let mut actual = Vec::new();
            for f in [Field::Electric, Field::Magnetic] {
                for i in 0..run.sampler().layout().count(f) {
                    actual.push(run.transport.field(f).get(i).unwrap().to_bits());
                }
                for i in 0..2 * run.sampler().layout().count(f) {
                    actual.push(run.history(f).get(i).unwrap().to_bits());
                }
            }
            assert_eq!(actual, expected);
            let mut target = TargetStream64::new(
                axes,
                run,
                source,
                [[axes[0][8], axes[0][16]]; 3],
                [0.003, 0.003, 3000.],
                0,
                1000,
                20,
            )
            .unwrap();
            assert!(target.push(run).is_err());
            assert!(target.reading().is_err());
            for _ in 0..6 {
                source.advance(run).unwrap();
                assert_eq!(run.source_completion_span(), Some(1));
                target.push(run).unwrap();
            }
            let reading = target.reading().unwrap();
            assert_eq!(
                (
                    reading.total_e.re.to_bits(),
                    reading.total_e.im.to_bits(),
                    reading.samples
                ),
                expected_target
            );
            let a = admit(run, source, 2, budget).unwrap();
            let pending = cpu_pending_for_test(run, source, a).unwrap();
            source.advance(run).unwrap();
            assert!(run.commit_resident(pending, source.identity).is_err());
            assert!(source.matches_run(run));
        });
    }
    #[test]
    fn armed_unwind_poisons_without_modifying_initial_numeric_generation() {
        fixture(|source, run, _| {
            let before = run
                .transport
                .field(Field::Electric)
                .get(0)
                .unwrap()
                .to_bits();
            let token = run.state_token();
            let step = source.steps;
            let failure = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _guard = CanonicalBlockGuard {
                    run,
                    committed: false,
                };
                panic!("injected failure after arming");
            }));
            assert!(failure.is_err());
            assert!(run.transport.is_poisoned());
            assert!(!source.matches_run(run));
            assert_eq!(source.steps, step);
            assert_eq!(run.transport.completed_steps(), step);
            assert_eq!(
                run.transport
                    .field(Field::Electric)
                    .get(0)
                    .unwrap()
                    .to_bits(),
                before
            );
            assert_ne!(run.state_token(), token);
            assert!(source.advance(run).is_err());
        });
    }
    #[test]
    fn span_two_refuses_existing_fresh_and_reset_observers_without_breaking_source_current() {
        fixture(|source, run, axes| {
            let bounds = [[axes[0][8], axes[0][16]]; 3];
            let mut target = TargetStream64::new(
                axes,
                run,
                source,
                bounds,
                [0.003, 0.003, 3000.],
                0,
                1000,
                20,
            )
            .unwrap();
            let budget = CaptureBudget64 {
                max_traces: 10000,
                max_samples: 20,
                segment: 101,
                max_bytes: 10_000_000,
            };
            let mut capture = SurfaceCapture64::new(run, source, [[8, 16]; 3], budget).unwrap();
            for _ in 0..6 {
                source.advance(run).unwrap();
                target.push(run).unwrap();
                capture.push(run).unwrap();
            }
            capture.finish_window(run).unwrap();
            let before = capture.manifest().unwrap();
            let reading = target.reading().unwrap();
            // Metadata-only unit control. Actual K2 clock transitions are tested by native parity.
            run.certify_source_with_span(source.identity, 2).unwrap();
            assert!(source.matches_run(run));
            assert!(target.push(run).is_err());
            assert_eq!(target.reading().unwrap().samples, reading.samples);
            assert_eq!(
                target.reading().unwrap().total_e.re.to_bits(),
                reading.total_e.re.to_bits()
            );
            assert!(capture.begin_next_window(run).is_err());
            assert_eq!(capture.manifest().unwrap(), before);
            let mut fresh = TargetStream64::new(
                axes,
                run,
                source,
                bounds,
                [0.003, 0.003, 3000.],
                0,
                1000,
                20,
            )
            .unwrap();
            assert!(fresh.push(run).is_err());
            assert!(fresh.reading().is_err());
            let mut fresh_capture =
                SurfaceCapture64::new(run, source, [[8, 16]; 3], budget).unwrap();
            assert!(fresh_capture.push(run).is_err());
            source.advance(run).unwrap();
            assert_eq!(run.source_completion_span(), Some(1));
            assert!(source.matches_run(run));
            fresh.push(run).unwrap();
            fresh_capture.push(run).unwrap();
        });
    }
    #[test]
    fn fresh_transport_cannot_reinitialize_evolved_run_owned_histories() {
        fixture(|source, run, _| {
            source.advance(run).unwrap();
            assert!(!run.source_initialization_is_pristine());
            let plan = crate::tiled_grid::TilePlan64::new(run.sampler().layout(), [12; 3]).unwrap();
            run.transport = crate::field_storage64::FieldTransport64::zeroed(
                plan,
                101,
                64 * 1024 * 1024,
                4 * 1024 * 1024,
            )
            .unwrap();
            assert!(run.transport.at_full_step());
            assert_eq!(run.transport.completed_steps(), 0);
            let mut fresh = DipoleTfsf64::prepare(
                source.axes,
                run.sampler(),
                source.profiles,
                source.dt,
                source.dipole.clone(),
                source.bounds,
                SourceBudget64 {
                    max_candidates: 1_000_000,
                    max_bytes: 10_000_000,
                    max_steps: 20,
                },
            )
            .unwrap();
            let token = run.state_token();
            assert!(fresh.initialize(run).is_err());
            assert_eq!(run.state_token(), token);
            assert!(!fresh.initialized);
            assert!(!fresh.matches_run(run));
            assert_eq!(run.transport.field(Field::Electric).get(0).unwrap(), 0.);
        });
    }
    #[test]
    #[ignore = "requires explicit local5090 opt-in and external watchdog"]
    #[allow(
        clippy::assertions_on_constants,
        reason = "Ignored native control retains runtime platform refusal on non-Windows builds."
    )]
    fn native_failure_after_first_tile_discards_pending_and_poisons_run() {
        native_failure_control(metaclaw_cuda_driver::fixed_image::CanonicalArchitecture::Sm89);
    }
    #[test]
    #[ignore = "requires explicit local5090 sm86 approval and external30s/512MiB watchdog"]
    #[allow(
        clippy::assertions_on_constants,
        reason = "Ignored native control must retain its runtime platform guard."
    )]
    fn native_sm86_failure_after_first_tile_discards_pending_and_poisons_run() {
        assert!(cfg!(windows));
        native_failure_control(metaclaw_cuda_driver::fixed_image::CanonicalArchitecture::Sm86);
    }
    // Private test helper only. Full block admission remains64 launches; injection
    // before tile2 guarantees exactly8 executed. No production fault hook is added.
    fn native_failure_control(
        architecture: metaclaw_cuda_driver::fixed_image::CanonicalArchitecture,
    ) {
        use metaclaw_cuda_driver::{driver::resource_probe, temporal::TemporalTileKernel64};
        assert_eq!(
            std::env::var("METACLAW_STREAMED_TILE_LOCAL_5090")
                .ok()
                .as_deref(),
            Some("1")
        );
        let resource = resource_probe(0).unwrap();
        assert_eq!(resource.device_name, "NVIDIA GeForce RTX 5090");
        let mut kernel = TemporalTileKernel64::new_for_architecture(
            0,
            128 * 1024 * 1024,
            1024 * 1024 * 1024,
            64,
            25.,
            architecture,
        )
        .unwrap();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            fixture(|source, run, _| {
                let proof = crate::temporal_endpoint64::TemporalTopology64::new(
                    run.sampler().layout(),
                    [12; 3],
                    1_000_000,
                    10_000_000,
                )
                .unwrap();
                let b = crate::temporal_endpoint64::TemporalBudget64 {
                    total_bytes: 128 * 1024 * 1024,
                    tile_bytes: 64 * 1024 * 1024,
                    dependency_bytes: 1_000_000,
                    max_updates: 5_000_000,
                    max_dependency_visits: 10_000_000,
                    external_bytes: 10_000_000,
                };
                let before: [Vec<u64>; 2] = core::array::from_fn(|slot| {
                    let f = if slot == 0 {
                        Field::Electric
                    } else {
                        Field::Magnetic
                    };
                    (0..run.sampler().layout().count(f))
                        .map(|i| run.transport.field(f).get(i).unwrap().to_bits())
                        .collect()
                });
                let histories: [Vec<u64>; 2] = core::array::from_fn(|slot| {
                    let f = if slot == 0 {
                        Field::Electric
                    } else {
                        Field::Magnetic
                    };
                    (0..2 * run.sampler().layout().count(f))
                        .map(|i| run.history(f).get(i).unwrap().to_bits())
                        .collect()
                });
                let token = run.state_token();
                crate::temporal_endpoint64::set_failure_tile_for_test(Some(1));
                let error =
                    source.advance_two_steps_canonical_cuda(run, [12; 3], b, &mut kernel, &proof);
                crate::temporal_endpoint64::set_failure_tile_for_test(None);
                assert!(error.is_err());
                assert!(run.transport.is_poisoned());
                assert!(!source.matches_run(run));
                assert_ne!(run.state_token(), token);
                assert_eq!(run.transport.completed_steps(), 0);
                assert_eq!(source.steps, 0);
                for (slot, f) in [Field::Electric, Field::Magnetic].into_iter().enumerate() {
                    for (i, &v) in before[slot].iter().enumerate() {
                        assert_eq!(run.transport.field(f).get(i as u64).unwrap().to_bits(), v);
                    }
                }
                for (slot, f) in [Field::Electric, Field::Magnetic].into_iter().enumerate() {
                    for (i, &v) in histories[slot].iter().enumerate() {
                        assert_eq!(run.history(f).get(i as u64).unwrap().to_bits(), v);
                    }
                }
                assert_eq!(kernel.stats().launches, 8);
                assert!(source.advance(run).is_err());
            })
        }));
        let launches = kernel.stats().launches;
        let image = kernel.stats().image;
        let close = kernel.close();
        println!(
            "NATIVE_K2_FAILURE {}",
            serde_json::json!({"operation_assertions_ok":result.is_ok(),"launches":launches,"admitted_launch_limit":64,"expected_executed_launches":8,"device":resource,"image":image,"a6000_hardware_validated":false,"device_cap_bytes":128*1024*1024,"required_external_process_bytes":512*1024*1024,"required_external_wall_seconds":30,"explicit_close":format!("{close:?}"),"injection":"test-only before second tile; no partial endpoint publication"})
        );
        assert!(result.is_ok());
        assert!(close.is_ok());
    }
}

#[cfg(feature = "resident-persistent")]
struct PersistentBlockGuard<'r, 'a, 'c> {
    run: &'r mut DielectricYee64<'a>,
    armed: &'c std::cell::Cell<bool>,
    committed: bool,
}
#[cfg(feature = "resident-persistent")]
impl Drop for PersistentBlockGuard<'_, '_, '_> {
    fn drop(&mut self) {
        if self.armed.get() && !self.committed {
            self.run.poison_temporal_transaction();
        }
    }
}
