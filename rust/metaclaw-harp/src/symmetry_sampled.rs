//! Experimental sampled quotient. No full-volume metrics, fields or native preparation.
//! Constant-size staging reuses the unchanged native FP64 cell kernels.
pub use crate::symmetry_templates::TemplateReport;
use crate::{
    Error,
    copper_edit::C64,
    incident_field::Dipole,
    physical::sampler64::PhysicalSampler64,
    source_transport64::{RawDipolePoints64, SourceBudget64, SourceMemory64},
    symmetry_point_stencil::PointStencil,
    symmetry_storage64::{SymmetryPlan64, SymmetryStorage64},
    tiled_grid::Field,
};
#[derive(Clone, Copy, Debug)]
pub struct SampledSymmetryMemory {
    pub planned_payload_peak: u64,
    pub owned_heap_bytes: u64,
    pub inline_bytes: u64,
    pub borrowed_input_bytes: u64,
    pub accounted_live_bytes: u64,
    pub source_entries: [usize; 2],
}
pub struct RawSampledSymmetryRun<'p, 'a> {
    plan: &'p SymmetryPlan64<'a>,
    state: SymmetryStorage64<'p, 'a>,
    sampler: PhysicalSampler64<'p>,
    source: RawDipolePoints64<'p>,
    corrections: [Vec<(u64, C64)>; 2],
    scratch: PointStencil,
    dt: f64,
    step: usize,
    max_steps: usize,
    failed: bool,
    #[cfg(test)]
    injected_updates_remaining: Option<usize>,
    memory: SampledSymmetryMemory,
    tiles: Option<crate::symmetry_tiled::PreparedTiles>,
    templates: Option<crate::symmetry_templates::TemplateTiles>,
    streamed: Option<crate::symmetry_streamed::StreamedTiles>,
    temporal_started: Option<std::time::Instant>,
    vacuum48: bool,
    bulk: Option<crate::symmetry_bulk::BulkTiles>,
}
fn slot(f: Field) -> usize {
    usize::from(f == Field::Magnetic)
}
fn axis(f: Field, c: usize, t: usize) -> usize {
    if f == Field::Magnetic {
        (c + 1 + t) % 3
    } else {
        3 - (0..3).filter(|&a| a != c).nth(t).unwrap() - c
    }
}
fn add(a: u64, b: u64) -> Result<u64, Error> {
    a.checked_add(b).ok_or(Error::Overflow)
}
impl<'p, 'a> RawSampledSymmetryRun<'p, 'a> {
    pub fn new(
        plan: &'p SymmetryPlan64<'a>,
        dt: f64,
        max_steps: usize,
        budget: u64,
    ) -> Result<Self, Error> {
        Self::build(plan, dt, max_steps, budget, 0)
    }
    fn build(
        plan: &'p SymmetryPlan64<'a>,
        dt: f64,
        max_steps: usize,
        budget: u64,
        admission: u8,
    ) -> Result<Self, Error> {
        let grid = plan.grid();
        let cells = grid
            .cells()
            .into_iter()
            .try_fold(1u64, |n, x| n.checked_mul(x).ok_or(Error::Overflow))?;
        let cell_cap = match admission {
            0 => 16_000,
            1 => 13_824,
            2 => 110_592,
            _ => return Err(Error::Shape),
        };
        let step_cap = match admission {
            0 => 120,
            1 => 2048,
            _ => 4096,
        };
        if cells > cell_cap
            || max_steps == 0
            || max_steps > step_cap
            || !dt.is_finite()
            || dt <= 0.
            || (admission != 0 && !plan.exact_node_source())
        {
            return Err(Error::Shape);
        }
        let input = plan.input();
        let sampler = PhysicalSampler64::new(
            input.axes,
            std::slice::from_ref(input.material),
            &[],
            std::slice::from_ref(input.height),
            true,
        )?;
        let dipole = Dipole::new(
            input.source_position_m,
            input.frequency_hz,
            [
                C64::new(input.moment_x_re_im[0], input.moment_x_re_im[1]),
                C64::new(0., 0.),
                C64::new(0., 0.),
            ],
            "raw sampled quotient",
        )
        .map_err(|_| Error::Shape)?;
        let sb = plan.bytes(1024, 1)?;
        let limits = grid.cells().map(|n| [1, n - 2]);
        let cap = SourceMemory64::for_node_bounds(grid, limits)?.candidate_capacity;
        let correction_bytes = cap
            .checked_mul(2 * core::mem::size_of::<(u64, C64)>() as u64)
            .ok_or(Error::Overflow)?;
        let source_heap = input
            .axes
            .iter()
            .try_fold(dipole.heap_bytes() as u64, |n, a| {
                add(n, (a.len() as u64).checked_mul(8).ok_or(Error::Overflow)?)
            })?;
        let inline = core::mem::size_of::<Self>() as u64;
        // Production preparation retains full sparse surface corrections/scratch;
        // candidates and slab metadata exist simultaneously during preparation.
        let production_extra = if plan.exact_node_source() {
            cap.checked_mul(72)
                .and_then(|v| {
                    v.checked_add(6 * core::mem::size_of::<crate::tiled_grid::Bounds64>() as u64)
                })
                .ok_or(Error::Overflow)?
        } else {
            0
        };
        let planned = add(
            production_extra,
            add(
                add(
                    add(add(sb.fields, sb.histories)?, correction_bytes)?,
                    source_heap,
                )?,
                add(inline, sb.borrowed_inputs)?,
            )?,
        )?;
        let budget = budget.min(256 << 20);
        if planned > budget {
            return Err(Error::Shape);
        }
        let source = if plan.exact_node_source() {
            RawDipolePoints64::production_prepared(
                input.axes,
                &sampler,
                input.profiles,
                dt,
                dipole,
                input.mask_bounds,
                SourceBudget64 {
                    max_candidates: cap,
                    max_bytes: budget,
                    max_steps: max_steps as u64,
                },
            )?
        } else {
            RawDipolePoints64::new(
                input.axes,
                &sampler,
                input.profiles,
                dt,
                dipole,
                input.mask_bounds,
                budget,
            )?
        };
        let mut corrections: [Vec<(u64, C64)>; 2] = [Vec::new(), Vec::new()];
        for list in &mut corrections {
            list.try_reserve_exact(usize::try_from(cap).map_err(|_| Error::Overflow)?)
                .map_err(|_| Error::Shape)?;
        }
        let mut state = SymmetryStorage64::zeroed(plan, 1024, budget)?;
        let mut actual_heap = add(state.owned_heap_bytes()?, source.heap_bytes()?)?;
        for list in &corrections {
            actual_heap = add(
                actual_heap,
                (list.capacity() as u64)
                    .checked_mul(core::mem::size_of::<(u64, C64)>() as u64)
                    .ok_or(Error::Overflow)?,
            )?;
        }
        let accounted = add(add(actual_heap, inline)?, sb.borrowed_inputs)?;
        if accounted > budget {
            return Err(Error::Shape);
        }
        // Actual point-mask/source/metric symmetry, not geometric bounds alone.
        for f in [Field::Electric, Field::Magnetic] {
            for component in 0..3 {
                let (mut error, mut scale, mut se, mut ss) = (0f64, 0f64, 0f64, 0f64);
                plan.for_each_orbit_point(f, component, |q| {
                    let c = component;
                    let actual = source.initial(f, c, q)?;
                    let current = source.correction(f, c, q)?;
                    let (expected, expected_current) =
                        if let Some(r) = plan.representative(f, c, q)? {
                            if source.masked(f, c, q)? != source.masked(f, c, r.point)? {
                                return Err(Error::InvalidCoefficient);
                            }
                            let same = |a: f64, b: f64| {
                                if (a - b).abs() > 1e-12 * a.abs().max(b.abs()).max(1e-300) {
                                    Err(Error::InvalidCoefficient)
                                } else {
                                    Ok(())
                                }
                            };
                            if f == Field::Electric {
                                let a = sampler.electric(c, q)?;
                                let b = sampler.electric(c, r.point)?;
                                same(a.ie, b.ie)?;
                                same(a.loss, b.loss)?;
                                same(a.mass, b.mass)?;
                            } else {
                                same(sampler.magnetic(c, q)?, sampler.magnetic(c, r.point)?)?;
                            }
                            (
                                r.sign * source.initial(f, c, r.point)?,
                                source.correction(f, c, r.point)? * r.sign,
                            )
                        } else {
                            (0., C64::new(0., 0.))
                        };
                    error = error.max((actual - expected).abs());
                    scale = scale.max(actual.abs());
                    se = se.max((current - expected_current).norm());
                    ss = ss.max(current.norm());
                    Ok(())
                })?;
                if [error, scale, se, ss].iter().any(|v| !v.is_finite())
                    || error > 1e-11 * scale.max(1e-300)
                    || se > 1e-11 * ss.max(1e-300)
                {
                    return Err(Error::InvalidCoefficient);
                }
            }
            for r in 0..plan.count(f) {
                let (c, q) = plan.decode(f, r)?;
                state.set(f, c, q, source.initial(f, c, q)?)?;
                let v = source.correction(f, c, q)?;
                if v != C64::new(0., 0.) {
                    let list = &mut corrections[slot(f)];
                    if list.len() as u64 >= cap {
                        return Err(Error::Shape);
                    }
                    list.push((grid.index(f, c, q).ok_or(Error::InvalidIndex)?, v));
                }
            }
        }
        let memory = SampledSymmetryMemory {
            planned_payload_peak: planned,
            owned_heap_bytes: actual_heap,
            inline_bytes: inline,
            borrowed_input_bytes: sb.borrowed_inputs,
            accounted_live_bytes: accounted,
            source_entries: corrections.each_ref().map(|v| v.len()),
        };
        Ok(Self {
            plan,
            state,
            sampler,
            source,
            corrections,
            scratch: PointStencil::new()?,
            dt,
            step: 0,
            max_steps,
            failed: false,
            #[cfg(test)]
            injected_updates_remaining: None,
            memory,
            tiles: None,
            templates: None,
            streamed: None,
            temporal_started: None,
            vacuum48: false,
            bulk: None,
        })
    }
    pub(crate) fn plan(&self) -> &SymmetryPlan64<'a> {
        self.plan
    }
    pub(crate) fn dt(&self) -> f64 {
        self.dt
    }
    /// Bounded experimental cached tile path. Additional cache is fully charged.
    pub fn new_tiled(
        plan: &'p SymmetryPlan64<'a>,
        dt: f64,
        max_steps: usize,
        tile_size: usize,
        budget: u64,
    ) -> Result<Self, Error> {
        let cache = crate::symmetry_tiled::PreparedTiles::planned(plan, tile_size)?;
        let budget = budget.min(256 << 20);
        let mut out = Self::new(
            plan,
            dt,
            max_steps,
            budget.checked_sub(cache).ok_or(Error::Shape)?,
        )?;
        let tiles =
            crate::symmetry_tiled::PreparedTiles::new(plan, &out.sampler, dt, tile_size, cache)?;
        let actual = tiles.heap_bytes()?;
        out.memory.owned_heap_bytes = add(out.memory.owned_heap_bytes, actual)?;
        out.memory.accounted_live_bytes = add(out.memory.accounted_live_bytes, actual)?;
        out.memory.planned_payload_peak = add(out.memory.planned_payload_peak, cache)?;
        if out.memory.accounted_live_bytes > budget {
            return Err(Error::Shape);
        }
        out.tiles = Some(tiles);
        Ok(out)
    }
    /// Exact templates with a bounded regenerated signed halo. No large admission.
    pub fn new_templates(
        plan: &'p SymmetryPlan64<'a>,
        dt: f64,
        max_steps: usize,
        tile_size: usize,
        template_limit: usize,
        budget: u64,
    ) -> Result<Self, Error> {
        let reserve =
            crate::symmetry_templates::TemplateTiles::planned(plan, tile_size, template_limit)?;
        let budget = budget.min(256 << 20);
        let mut out = Self::new(
            plan,
            dt,
            max_steps,
            budget.checked_sub(reserve).ok_or(Error::Shape)?,
        )?;
        let templates = crate::symmetry_templates::TemplateTiles::new(
            plan,
            &out.sampler,
            dt,
            tile_size,
            template_limit,
            reserve,
        )?;
        let report = templates.report();
        out.memory.owned_heap_bytes = add(out.memory.owned_heap_bytes, report.retained_bytes)?;
        out.memory.accounted_live_bytes =
            add(out.memory.accounted_live_bytes, report.retained_bytes)?;
        out.memory.planned_payload_peak = add(out.memory.planned_payload_peak, reserve)?;
        if out.memory.accounted_live_bytes > budget {
            return Err(Error::Shape);
        }
        out.templates = Some(templates);
        Ok(out)
    }
    pub fn template_report(&self) -> Option<TemplateReport> {
        self.templates.as_ref().map(|v| v.report())
    }
    /// Explicit high-diversity backend; never selected silently by template failure.
    pub fn new_streamed_exact(
        plan: &'p SymmetryPlan64<'a>,
        dt: f64,
        max_steps: usize,
        tile_size: usize,
        budget: u64,
    ) -> Result<Self, Error> {
        let reserve = crate::symmetry_streamed::StreamedTiles::planned(tile_size)?;
        let budget = budget.min(256 << 20);
        let mut out = Self::new(
            plan,
            dt,
            max_steps,
            budget.checked_sub(reserve).ok_or(Error::Shape)?,
        )?;
        let streamed = crate::symmetry_streamed::StreamedTiles::new(tile_size, reserve)?;
        let actual = streamed.heap_bytes()?;
        out.memory.owned_heap_bytes = add(out.memory.owned_heap_bytes, actual)?;
        out.memory.accounted_live_bytes = add(out.memory.accounted_live_bytes, actual)?;
        out.memory.planned_payload_peak = add(out.memory.planned_payload_peak, reserve)?;
        if out.memory.accounted_live_bytes > budget {
            return Err(Error::Shape);
        }
        out.streamed = Some(streamed);
        Ok(out)
    }
    pub fn backend_mode(&self) -> &'static str {
        if self.bulk.is_some() {
            "exact-shared-tile-scratch"
        } else if self.streamed.is_some() {
            "exact-per-tile-regeneration"
        } else if self.templates.is_some() {
            "exact-template-table"
        } else if self.tiles.is_some() {
            "full-representative-cache"
        } else {
            "sampled-reference"
        }
    }
    /// Explicit bounded shared-tile native-kernel scratch. Defaults remain 120 steps.
    pub fn new_bulk_exact(
        plan: &'p SymmetryPlan64<'a>,
        dt: f64,
        max_steps: usize,
        extent: usize,
        budget: u64,
    ) -> Result<Self, Error> {
        let reserve = crate::symmetry_bulk::BulkTiles::planned(extent)?;
        let budget = budget.min(256 << 20);
        let mut out = Self::new(
            plan,
            dt,
            max_steps,
            budget.checked_sub(reserve).ok_or(Error::Shape)?,
        )?;
        let bulk = crate::symmetry_bulk::BulkTiles::new(extent, reserve)?;
        let actual = bulk.heap_bytes()?;
        out.memory.owned_heap_bytes = add(out.memory.owned_heap_bytes, actual)?;
        out.memory.accounted_live_bytes = add(out.memory.accounted_live_bytes, actual)?;
        out.memory.planned_payload_peak = add(out.memory.planned_payload_peak, reserve)?;
        if out.memory.accounted_live_bytes > budget {
            return Err(Error::Shape);
        }
        out.bulk = Some(bulk);
        Ok(out)
    }
    /// Explicit bounded temporal experiment. No production/observer certificate.
    /// Requires a proved exact-node source, <=13,824 cells, <=2,048 steps,
    /// <=256 MiB payload, and a cooperative 600-second lifetime guard.
    /// Callers must also enforce a process RSS/time watchdog.
    pub fn new_temporal_validation(
        plan: &'p SymmetryPlan64<'a>,
        dt: f64,
        max_steps: usize,
        tile_size: usize,
        budget: u64,
    ) -> Result<Self, Error> {
        let started = std::time::Instant::now();
        let cache = crate::symmetry_tiled::PreparedTiles::planned(plan, tile_size)?;
        let budget = budget.min(256 << 20);
        let mut out = Self::build(
            plan,
            dt,
            max_steps,
            budget.checked_sub(cache).ok_or(Error::Shape)?,
            1,
        )?;
        let tiles =
            crate::symmetry_tiled::PreparedTiles::new(plan, &out.sampler, dt, tile_size, cache)?;
        let actual = tiles.heap_bytes()?;
        out.memory.owned_heap_bytes = add(out.memory.owned_heap_bytes, actual)?;
        out.memory.accounted_live_bytes = add(out.memory.accounted_live_bytes, actual)?;
        out.memory.planned_payload_peak = add(out.memory.planned_payload_peak, cache)?;
        if out.memory.accounted_live_bytes > budget {
            return Err(Error::Shape);
        }
        out.tiles = Some(tiles);
        out.temporal_started = Some(started);
        out.check_temporal_deadline()?;
        Ok(out)
    }
    fn validate_vacuum48(plan: &SymmetryPlan64<'_>, dt: f64) -> Result<(), Error> {
        let i = plan.input();
        let base = 5. * 2f64.powi(-13);
        let dx = base / 2.;
        if plan.grid().cells() != [48; 3]
            || !plan.exact_node_source()
            || dt != 0.7 * dx / (299792458. * 3f64.sqrt())
            || i.material.epsilon_r != [1.; 3]
            || i.material.mu_r != [1.; 3]
            || i.material.sigma_s_m != 0.
            || i.frequency_hz != 60e9
            || i.source_position_m != [0., 0., -5.]
            || i.moment_x_re_im != [1e-15, 0.3e-15]
            || i.height.material != 0
            || i.height.shape != [4; 2]
            || i.height.origin_m != [-base, -base, 0.]
            || i.height.pitch_m != [base / 2.; 2]
            || i.height.heights_m.len() != 16
        {
            return Err(Error::Shape);
        }
        for a in 0..3 {
            if i.axes[a].len() != 49
                || i.axes[a]
                    .iter()
                    .enumerate()
                    .any(|(q, &v)| v != (q as f64 - 24.) * dx)
                || i.mask_bounds[a] != [-7. * base, 7. * base]
            {
                return Err(Error::InvalidGrid);
            }
        }
        for (q, &v) in i.height.heights_m.iter().enumerate() {
            let x = (q % 4).min(3 - q % 4);
            let y = (q / 4).min(3 - q / 4);
            if v != base * [0.25, 0.5, 0.75, 1.][2 * y + x] {
                return Err(Error::Shape);
            }
        }
        let expected = crate::physical::boundary64::exterior_cpml(
            i.axes,
            dt,
            [[4; 2]; 3],
            crate::physical::CpmlSettings {
                reflection: 1e-8,
                kappa: 3.,
                alpha_rate: 0.,
                grading_order: 3.,
            },
        )?;
        if expected.electric != i.profiles.electric || expected.magnetic != i.profiles.magnetic {
            return Err(Error::InvalidCoefficient);
        }
        Ok(())
    }
    /// Separate frozen 48-cubed vacuum refinement; no propagation authorization.
    pub fn new_vacuum48_validation(
        plan: &'p SymmetryPlan64<'a>,
        dt: f64,
        max_steps: usize,
        tile_size: usize,
        budget: u64,
    ) -> Result<Self, Error> {
        let started = std::time::Instant::now();
        // Frozen profile regeneration temporarily owns a 291-row flat buffer
        // plus six Vec<[f64;3]> buffers (capacity <=64 each on this path).
        // 32 KiB also covers their inline metadata. It is dropped before state
        // preparation, whose admitted peak is required to dominate this scratch.
        const VALIDATION_SCRATCH: u64 = 32 << 10;
        if max_steps == 0
            || max_steps > 4096
            || !dt.is_finite()
            || dt <= 0.
            || budget < VALIDATION_SCRATCH
        {
            return Err(Error::Shape);
        }
        Self::validate_vacuum48(plan, dt)?;
        let cache = crate::symmetry_tiled::PreparedTiles::planned(plan, tile_size)?;
        let budget = budget.min(160 << 20);
        let mut out = Self::build(
            plan,
            dt,
            max_steps,
            budget.checked_sub(cache).ok_or(Error::Shape)?,
            2,
        )?;
        let tiles =
            crate::symmetry_tiled::PreparedTiles::new(plan, &out.sampler, dt, tile_size, cache)?;
        let actual = tiles.heap_bytes()?;
        out.memory.owned_heap_bytes = add(out.memory.owned_heap_bytes, actual)?;
        out.memory.accounted_live_bytes = add(out.memory.accounted_live_bytes, actual)?;
        out.memory.planned_payload_peak = add(out.memory.planned_payload_peak, cache)?;
        if out.memory.accounted_live_bytes > budget {
            return Err(Error::Shape);
        }
        out.memory.planned_payload_peak = out.memory.planned_payload_peak.max(VALIDATION_SCRATCH);
        if out.memory.planned_payload_peak > budget {
            return Err(Error::Shape);
        }
        out.tiles = Some(tiles);
        out.vacuum48 = true;
        out.temporal_started = Some(started);
        out.check_temporal_deadline()?;
        Ok(out)
    }
    pub(crate) fn vacuum48_validation_admission(&self) -> Option<usize> {
        if self.failed() || !self.vacuum48 {
            None
        } else {
            self.temporal_started.map(|_| self.max_steps)
        }
    }
    pub(crate) fn temporal_validation_admission(&self) -> Option<usize> {
        if self.failed() || self.vacuum48 {
            None
        } else {
            self.temporal_started.map(|_| self.max_steps)
        }
    }
    fn check_temporal_deadline(&mut self) -> Result<(), Error> {
        if self
            .temporal_started
            .is_some_and(|t| t.elapsed() > std::time::Duration::from_secs(600))
        {
            self.failed = true;
            return Err(Error::InvalidClock);
        }
        Ok(())
    }
    /// Initial incident field at the native E0 / H(-1/2) clock, not an observation certificate.
    pub fn initial_source_sample(&self, f: Field, c: usize, q: [u64; 3]) -> Result<f64, Error> {
        self.source.initial(f, c, q)
    }
    /// Immutable preparation provenance only. This does not certify this raw
    /// trajectory or make it eligible for production observers.
    pub fn production_prepared_source_identity(&self) -> Option<u64> {
        self.source.production_prepared_identity()
    }
    pub fn memory(&self) -> SampledSymmetryMemory {
        self.memory
    }
    pub fn get(&self, f: Field, c: usize, q: [u64; 3]) -> Result<f64, Error> {
        self.state.get(f, c, q)
    }
    pub fn history(&self, f: Field, c: usize, a: usize, q: [u64; 3]) -> Result<f64, Error> {
        self.state.history(f, c, a, q)
    }
    pub fn correction(&self, f: Field, c: usize, q: [u64; 3]) -> Result<C64, Error> {
        match self.plan.representative(f, c, q)? {
            None => Ok(C64::new(0., 0.)),
            Some(r) => {
                let i = self
                    .plan
                    .grid()
                    .index(f, c, r.point)
                    .ok_or(Error::InvalidIndex)?;
                let list = &self.corrections[slot(f)];
                Ok(list
                    .binary_search_by_key(&i, |v| v.0)
                    .map_or(C64::new(0., 0.), |k| list[k].1 * r.sign))
            }
        }
    }
    pub fn completed_steps(&self) -> usize {
        self.step
    }
    pub fn failed(&self) -> bool {
        self.failed
            || self
                .temporal_started
                .is_some_and(|t| t.elapsed() > std::time::Duration::from_secs(600))
    }
    pub fn advance(&mut self, steps: usize) -> Result<(), Error> {
        if self.failed || steps > self.max_steps - self.step {
            return Err(Error::Shape);
        }
        self.check_temporal_deadline()?;
        self.failed = true;
        for _ in 0..steps {
            self.check_temporal_deadline()?;
            for f in [Field::Magnetic, Field::Electric] {
                if let Some(bulk) = &mut self.bulk {
                    bulk.half_step(
                        self.plan,
                        &self.sampler,
                        f,
                        self.dt,
                        &mut self.state,
                        || {
                            #[cfg(test)]
                            if let Some(left) = self.injected_updates_remaining.as_mut() {
                                *left -= 1;
                                if *left == 0 {
                                    return Err(Error::NonFinite);
                                }
                            }
                            Ok(())
                        },
                    )?;
                } else if let Some(streamed) = &mut self.streamed {
                    streamed.half_step(
                        self.plan,
                        &self.sampler,
                        f,
                        self.dt,
                        &mut self.state,
                        &mut self.scratch,
                        || {
                            #[cfg(test)]
                            if let Some(left) = self.injected_updates_remaining.as_mut() {
                                *left -= 1;
                                if *left == 0 {
                                    return Err(Error::NonFinite);
                                }
                            }
                            Ok(())
                        },
                    )?;
                } else if let Some(templates) = &mut self.templates {
                    templates.half_step(
                        self.plan,
                        f,
                        self.dt,
                        &mut self.state,
                        &mut self.scratch,
                        || {
                            #[cfg(test)]
                            if let Some(left) = self.injected_updates_remaining.as_mut() {
                                *left -= 1;
                                if *left == 0 {
                                    return Err(Error::NonFinite);
                                }
                            }
                            Ok(())
                        },
                    )?;
                } else if let Some(tiles) = &mut self.tiles {
                    tiles.half_step(f, self.dt, &mut self.state, &mut self.scratch, || {
                        #[cfg(test)]
                        if let Some(left) = self.injected_updates_remaining.as_mut() {
                            *left -= 1;
                            if *left == 0 {
                                return Err(Error::NonFinite);
                            }
                        }
                        Ok(())
                    })?;
                } else {
                    for i in 0..self.plan.count(f) {
                        let (c, q) = self.plan.decode(f, i)?;
                        let history = [
                            self.state.history(f, c, axis(f, c, 0), q)?,
                            self.state.history(f, c, axis(f, c, 1), q)?,
                        ];
                        let state = &self.state;
                        let result = self.scratch.update(
                            &self.sampler,
                            self.plan.input().profiles,
                            self.dt,
                            f,
                            c,
                            q,
                            state.get(f, c, q)?,
                            history,
                            |f, c, q| state.get(f, c, q),
                        )?;
                        for (term, v) in result.history.into_iter().enumerate() {
                            self.state.set_history(f, c, axis(f, c, term), q, v)?;
                        }
                        self.state.set(f, c, q, result.value)?;
                        #[cfg(test)]
                        if let Some(left) = self.injected_updates_remaining.as_mut() {
                            *left -= 1;
                            if *left == 0 {
                                return Err(Error::NonFinite);
                            }
                        }
                    }
                }
                let clock = self.step as f64 + if f == Field::Electric { 0.5 } else { 0. };
                let phase = C64::from_polar(
                    1.,
                    -std::f64::consts::TAU * self.plan.input().frequency_hz * clock * self.dt,
                );
                for &(i, v) in &self.corrections[slot(f)] {
                    let (c, q) = self.plan.grid().decode(f, i).ok_or(Error::InvalidIndex)?;
                    self.state
                        .set(f, c, q, self.state.get(f, c, q)? + (v * phase).re)?;
                }
                self.check_temporal_deadline()?;
            }
            self.step += 1;
        }
        self.failed = false;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::physical::{CpmlSettings, HeightField, Material, boundary64::exterior_cpml};
    #[test]
    fn refuses_active_half_cell_cpml_inside_fractional_source_collar() {
        let dx = 299792458. / 60e9 / 8.;
        let axes = core::array::from_fn(|a| {
            (0..=22)
                .map(|i| (i as f64 - 11.) * dx + if a == 2 { 0.00125 } else { 0. })
                .collect::<Vec<_>>()
        });
        let dt = 0.7 * dx / (299792458. * 3f64.sqrt());
        let mut profiles = exterior_cpml(
            &axes,
            dt,
            [[2; 2]; 3],
            CpmlSettings {
                reflection: 1e-8,
                kappa: 3.,
                alpha_rate: 0.,
                grading_order: 3.,
            },
        )
        .unwrap();
        let material = [Material {
            id: "collar PLA".into(),
            epsilon_r: [2.57; 3],
            mu_r: [1.; 3],
            sigma_s_m: 0.15,
        }];
        let height = [HeightField {
            id: "collar steps".into(),
            material: 0,
            origin_m: [-4. * dx, -4. * dx, 0.],
            pitch_m: [2. * dx; 2],
            shape: [4; 2],
            heights_m: vec![0.001; 16],
        }];
        let bounds = core::array::from_fn(|a| [axes[a][4] + 0.25 * dx, axes[a][18] - 0.25 * dx]);
        let sampler = PhysicalSampler64::new(&axes, &material, &[], &height, true).unwrap();
        let dipole = Dipole::new(
            [0., 0., -5.],
            60e9,
            [C64::new(1e-15, 0.), C64::new(0., 0.), C64::new(0., 0.)],
            "raw collar control",
        )
        .unwrap();
        assert!(
            RawDipolePoints64::new(
                &axes,
                &sampler,
                &profiles,
                dt,
                dipole.clone(),
                bounds,
                64 << 20
            )
            .is_ok()
        );
        // Deliberately asymmetric profile tests the raw wrapper independently.
        // SymmetryPlan64 would reject this earlier, providing another defense.
        profiles.magnetic[0][2] = [0.9, -0.1, 0.9];
        assert!(axes[0][2] < bounds[0][0] - 2. * dx);
        assert!(0.5 * (axes[0][2] + axes[0][3]) > bounds[0][0] - 2. * dx);
        // The prior node-selected checker misses exactly this half-cell.
        for a in 0..3 {
            for (q, &x) in axes[a].iter().enumerate() {
                if x >= bounds[a][0] - 2. * dx && x <= bounds[a][1] + 2. * dx {
                    assert_eq!(profiles.electric[a][q][0], 1.);
                    assert_eq!(profiles.electric[a][q][1], 0.);
                    if q < profiles.magnetic[a].len() {
                        assert_eq!(profiles.magnetic[a][q][0], 1.);
                        assert_eq!(profiles.magnetic[a][q][1], 0.);
                    }
                }
            }
        }
        assert!(matches!(
            RawDipolePoints64::new(&axes, &sampler, &profiles, dt, dipole, bounds, 64 << 20),
            Err(Error::InvalidCoefficient)
        ));
    }
    #[test]
    fn injected_mid_half_step_failure_poison_is_permanent() {
        poison_control(false, false, false);
    }
    #[test]
    fn exact_template_dyadic_partial_failure_poison_is_permanent() {
        poison_control(true, false, false);
    }
    #[test]
    fn streamed_nondyadic_matches_native_full_fields_and_histories() {
        poison_control(false, true, false);
    }
    #[test]
    fn bulk_nondyadic_stepped_geometry_matches_native() {
        poison_control(false, true, true);
    }
    fn poison_control(dyadic: bool, compare_streamed: bool, stepped: bool) {
        let n = 22usize;
        let dx = if dyadic {
            5. * 2f64.powi(-13)
        } else {
            299792458. / 60e9 / 8.
        };
        let axes = core::array::from_fn(|a| {
            (0..=n)
                .map(|i| {
                    (i as f64 - 11.) * dx
                        + if a == 2 {
                            if dyadic { 2f64.powi(-10) } else { 0.00125 }
                        } else {
                            0.
                        }
                })
                .collect::<Vec<_>>()
        });
        let dt = 0.7 * dx / (299792458. * 3f64.sqrt());
        let profiles = exterior_cpml(
            &axes,
            dt,
            [[2; 2]; 3],
            CpmlSettings {
                reflection: 1e-8,
                kappa: 3.,
                alpha_rate: 0.,
                grading_order: 3.,
            },
        )
        .unwrap();
        let material = Material {
            id: "poison control".into(),
            epsilon_r: [2.57; 3],
            mu_r: [1.; 3],
            sigma_s_m: 0.15,
        };
        let height = HeightField {
            id: "symmetric steps".into(),
            material: 0,
            origin_m: [-4. * dx, -4. * dx, 0.],
            pitch_m: [2. * dx; 2],
            shape: [4; 2],
            heights_m: if stepped {
                (0..16)
                    .map(|i| {
                        let x = (i % 4usize).min(3 - i % 4);
                        let y = (i / 4usize).min(3 - i / 4);
                        [0.00113, 0.00147, 0.00181, 0.00229][2 * y + x]
                    })
                    .collect()
            } else {
                vec![0.001; 16]
            },
        };
        let bounds = core::array::from_fn(|a| [axes[a][4] + 0.25 * dx, axes[a][18] - 0.25 * dx]);
        let plan = SymmetryPlan64::new(crate::symmetry_storage64::SymmetryInput {
            axes: &axes,
            profiles: &profiles,
            height: &height,
            material: &material,
            source_position_m: [0., 0., -5.],
            moment_x_re_im: [1e-15, 0.],
            frequency_hz: 60e9,
            mask_bounds: bounds,
        })
        .unwrap();
        // Orbit enumeration includes every full-grid degree exactly once,
        // including odd-plane zeros, without a full-index decoding pass.
        for f in [Field::Electric, Field::Magnetic] {
            let mut seen = std::collections::BTreeSet::new();
            for c in 0..3 {
                plan.for_each_orbit_point(f, c, |q| {
                    assert!(seen.insert(plan.grid().index(f, c, q).unwrap()));
                    Ok(())
                })
                .unwrap();
            }
            assert_eq!(seen.len() as u64, plan.grid().count(f));
        }
        if !dyadic {
            assert!(
                matches!(
                    RawSampledSymmetryRun::new_templates(&plan, dt, 120, 31, 4096, 128 << 20),
                    Err(Error::Shape)
                ),
                "non-dyadic exact template diversity must retain its cap refusal"
            );
        }
        if compare_streamed {
            streamed_control(&plan, dt);
            return;
        }
        for mode in if dyadic { vec![2] } else { vec![0, 1, 3, 4] } {
            let mut run = if mode == 4 {
                RawSampledSymmetryRun::new_bulk_exact(&plan, dt, 120, 6, 128 << 20)
            } else if mode == 3 {
                RawSampledSymmetryRun::new_streamed_exact(&plan, dt, 120, 31, 128 << 20)
            } else if mode == 2 {
                RawSampledSymmetryRun::new_templates(&plan, dt, 120, 31, 4096, 128 << 20)
            } else if mode == 1 {
                RawSampledSymmetryRun::new_tiled(&plan, dt, 120, 31, 128 << 20)
            } else {
                RawSampledSymmetryRun::new(&plan, dt, 120, 128 << 20)
            }
            .unwrap();
            run.advance(1).unwrap();
            let before = (0..plan.count(Field::Magnetic))
                .map(|i| {
                    let (c, q) = plan.decode(Field::Magnetic, i).unwrap();
                    run.get(Field::Magnetic, c, q).unwrap()
                })
                .collect::<Vec<_>>();
            run.injected_updates_remaining = Some(16);
            assert!(matches!(run.advance(1), Err(Error::NonFinite)));
            assert!(run.failed());
            assert_eq!(run.completed_steps(), 1);
            assert!(matches!(
                crate::symmetry_surface64::ExperimentalSurfaceView64::new(
                    &run,
                    [[7, 15]; 3],
                    100_000
                ),
                Err(Error::InvalidClock)
            ));
            let after = (0..plan.count(Field::Magnetic))
                .map(|i| {
                    let (c, q) = plan.decode(Field::Magnetic, i).unwrap();
                    run.get(Field::Magnetic, c, q).unwrap()
                })
                .collect::<Vec<_>>();
            assert!(
                before.iter().zip(&after).any(|(a, b)| a != b),
                "failure must follow actual partial mutation"
            );
            assert!(run.advance(1).is_err());
            assert!(run.advance(0).is_err());
            assert!(run.failed());
            for (i, &v) in after.iter().enumerate() {
                let (c, q) = plan.decode(Field::Magnetic, i as u64).unwrap();
                assert_eq!(run.get(Field::Magnetic, c, q).unwrap(), v);
            }
        }
    }
    fn streamed_control(plan: &SymmetryPlan64<'_>, dt: f64) {
        use crate::{incident_direct::Budget, incident_direct::TfsfDirect, physical::PhysicalMesh};
        let wall = std::time::Instant::now();
        let steps = 20usize;
        let input = plan.input();
        let preparation = std::time::Instant::now();
        let mut streamed =
            RawSampledSymmetryRun::new_streamed_exact(plan, dt, steps, 31, 128 << 20).unwrap();
        let preparation_seconds = preparation.elapsed().as_secs_f64();
        let bulk_start = std::time::Instant::now();
        let mut bulk =
            RawSampledSymmetryRun::new_bulk_exact(plan, dt, steps, 6, 128 << 20).unwrap();
        let bulk_preparation = bulk_start.elapsed().as_secs_f64();
        let mut bulk_seconds = 0.;
        assert!(
            RawSampledSymmetryRun::new_bulk_exact(
                plan,
                dt,
                steps,
                6,
                bulk.memory().planned_payload_peak - 1
            )
            .is_err()
        );
        assert!(RawSampledSymmetryRun::new_bulk_exact(plan, dt, steps, 1, 128 << 20).is_err());
        assert!(RawSampledSymmetryRun::new_bulk_exact(plan, dt, steps, 9, 128 << 20).is_err());
        assert_eq!(streamed.backend_mode(), "exact-per-tile-regeneration");
        assert!(
            RawSampledSymmetryRun::new_streamed_exact(
                plan,
                dt,
                steps,
                31,
                streamed.memory().planned_payload_peak - 1
            )
            .is_err()
        );
        assert!(RawSampledSymmetryRun::new_streamed_exact(plan, dt, steps, 0, 128 << 20).is_err());
        assert!(streamed.advance(steps + 1).is_err());
        assert!(!streamed.failed());
        let mut reference = RawSampledSymmetryRun::new(plan, dt, steps, 128 << 20).unwrap();
        let mesh = PhysicalMesh::compile_with_height_fields(
            input.axes.clone(),
            std::slice::from_ref(input.material),
            &[],
            &[],
            std::slice::from_ref(input.height),
            true,
        )
        .unwrap();
        let dipole = Dipole::new(
            input.source_position_m,
            input.frequency_hz,
            [
                C64::new(input.moment_x_re_im[0], input.moment_x_re_im[1]),
                C64::new(0., 0.),
                C64::new(0., 0.),
            ],
            "nondyadic exact streamed control",
        )
        .unwrap();
        let mut native = TfsfDirect::new_ideal_dipole(
            &mesh,
            dt,
            2,
            &dipole,
            input.mask_bounds,
            Budget {
                max_cells: 16000,
                max_steps: steps,
                max_bytes: 128 << 20,
            },
        )
        .unwrap();
        native.set_threads(1).unwrap();
        let (mut streamed_seconds, mut reference_seconds, mut native_seconds) = (0., 0., 0.);
        let mut maximum = 0f64;
        let mut active = [false; 2];
        for step in 0..=steps {
            assert!(wall.elapsed().as_secs_f64() < 120.);
            if step > 0 {
                let t = std::time::Instant::now();
                streamed.advance(1).unwrap();
                streamed_seconds += t.elapsed().as_secs_f64();
                let t = std::time::Instant::now();
                bulk.advance(1).unwrap();
                bulk_seconds += t.elapsed().as_secs_f64();
                let t = std::time::Instant::now();
                reference.advance(1).unwrap();
                reference_seconds += t.elapsed().as_secs_f64();
                let t = std::time::Instant::now();
                native.advance(1).unwrap();
                native_seconds += t.elapsed().as_secs_f64();
            }
            for (f, values, histories) in [
                (
                    Field::Electric,
                    native.electric(),
                    native.electric_history(),
                ),
                (
                    Field::Magnetic,
                    native.magnetic(),
                    native.magnetic_history(),
                ),
            ] {
                let scale = values.iter().fold(0f64, |m, v| m.max(v.abs())).max(1e-300);
                let hs = histories
                    .iter()
                    .flatten()
                    .fold(0f64, |m, v| m.max(v.abs()))
                    .max(1e-300);
                for (i, &v) in values.iter().enumerate() {
                    let (c, q) = plan.grid().decode(f, i as u64).unwrap();
                    let got = streamed.get(f, c, q).unwrap();
                    assert_eq!(got.to_bits(), reference.get(f, c, q).unwrap().to_bits());
                    assert_eq!(
                        bulk.get(f, c, q).unwrap().to_bits(),
                        got.to_bits(),
                        "shared-tile field parity"
                    );
                    maximum = maximum.max((got - v).abs() / scale);
                    assert!((got - v).abs() <= 1e-11 * scale);
                    for (term, &h) in histories[i].iter().enumerate() {
                        let a = axis(f, c, term);
                        let got = streamed.history(f, c, a, q).unwrap();
                        assert_eq!(
                            got.to_bits(),
                            reference.history(f, c, a, q).unwrap().to_bits()
                        );
                        assert_eq!(
                            bulk.history(f, c, a, q).unwrap().to_bits(),
                            got.to_bits(),
                            "shared-tile history parity"
                        );
                        maximum = maximum.max((got - h).abs() / hs);
                        assert!((got - h).abs() <= 1e-11 * hs);
                        active[usize::from(f == Field::Magnetic)] |= h != 0.;
                    }
                }
            }
        }
        assert_eq!(active, [true, true]);
        println!(
            "bulk exact extent6 preparation={bulk_preparation}s, complete20steps={bulk_seconds}s, memory {:?}",
            bulk.memory()
        );
        let additional = plan.bytes(1024, 1).unwrap();
        println!(
            "explicit backend={}, preparation_seconds={preparation_seconds}, memory={:?}, additional second state generation bytes={}",
            streamed.backend_mode(),
            streamed.memory(),
            additional.fields + additional.histories + additional.state_metadata
        );
        println!(
            "nondyadic22^3 {steps}steps: streamed_seconds={streamed_seconds}, reference_seconds={reference_seconds}, native_seconds={native_seconds}, max_relative_native_error={maximum}, bitwise_sampled=true, physical_CPML_nonzero={active:?}, wall_seconds={}",
            wall.elapsed().as_secs_f64()
        );
    }
    #[test]
    fn temporal_validation_constructor_preflight_only() {
        let dx = 5. * 2f64.powi(-13);
        let dt = 0.7 * dx / (299792458. * 3f64.sqrt());
        for nz in [24usize, 25] {
            let axes = core::array::from_fn(|a| {
                (0..=if a == 2 { nz } else { 24 })
                    .map(|i| (i as f64 - 12.) * dx + if a == 2 { 2f64.powi(-10) } else { 0. })
                    .collect::<Vec<_>>()
            });
            let profiles = exterior_cpml(
                &axes,
                dt,
                [[2; 2]; 3],
                CpmlSettings {
                    reflection: 1e-8,
                    kappa: 3.,
                    alpha_rate: 0.,
                    grading_order: 3.,
                },
            )
            .unwrap();
            let material = Material {
                id: "temporal admission PLA".into(),
                epsilon_r: [2.57; 3],
                mu_r: [1.; 3],
                sigma_s_m: 0.15,
            };
            let height = HeightField {
                id: "temporal admission geometry".into(),
                material: 0,
                origin_m: [-4. * dx, -4. * dx, 0.],
                pitch_m: [2. * dx; 2],
                shape: [4; 2],
                heights_m: vec![0.001; 16],
            };
            let bounds = core::array::from_fn(|a| [axes[a][5], axes[a][19]]);
            let plan =
                SymmetryPlan64::new_exact_node_source(crate::symmetry_storage64::SymmetryInput {
                    axes: &axes,
                    profiles: &profiles,
                    height: &height,
                    material: &material,
                    source_position_m: [0., 0., -5.],
                    moment_x_re_im: [1e-15, 0.],
                    frequency_hz: 60e9,
                    mask_bounds: bounds,
                })
                .unwrap();
            let between = SymmetryPlan64::new(crate::symmetry_storage64::SymmetryInput {
                axes: &axes,
                profiles: &profiles,
                height: &height,
                material: &material,
                source_position_m: [0., 0., -5.],
                moment_x_re_im: [1e-15, 0.],
                frequency_hz: 60e9,
                mask_bounds: bounds.map(|v| [v[0] + 0.25 * dx, v[1] - 0.25 * dx]),
            })
            .unwrap();
            assert!(
                RawSampledSymmetryRun::new_temporal_validation(&between, dt, 2048, 127, 128 << 20)
                    .is_err()
            );
            assert!(RawSampledSymmetryRun::new(&plan, dt, 121, 128 << 20).is_err());
            assert!(RawSampledSymmetryRun::new_tiled(&plan, dt, 121, 127, 128 << 20).is_err());
            assert!(
                RawSampledSymmetryRun::new_templates(&plan, dt, 121, 127, 4096, 128 << 20).is_err()
            );
            assert!(
                RawSampledSymmetryRun::new_streamed_exact(&plan, dt, 121, 127, 128 << 20).is_err()
            );
            assert!(
                RawSampledSymmetryRun::new_temporal_validation(&plan, dt, 2049, 127, 128 << 20)
                    .is_err()
            );
            assert!(
                RawSampledSymmetryRun::new_temporal_validation(
                    &plan,
                    f64::NAN,
                    2048,
                    127,
                    128 << 20
                )
                .is_err()
            );
            assert!(
                RawSampledSymmetryRun::new_temporal_validation(&plan, 0., 2048, 127, 128 << 20)
                    .is_err()
            );
            assert!(
                RawSampledSymmetryRun::new_temporal_validation(&plan, dt, 2048, 127, 0).is_err()
            );
            if nz == 25 {
                assert!(
                    RawSampledSymmetryRun::new_temporal_validation(&plan, dt, 2048, 127, 128 << 20)
                        .is_err()
                );
                continue;
            }
            let baseline =
                RawSampledSymmetryRun::new_tiled(&plan, dt, 120, 127, 128 << 20).unwrap();
            assert_eq!(baseline.temporal_validation_admission(), None);
            let mut admitted =
                RawSampledSymmetryRun::new_temporal_validation(&plan, dt, 2048, 127, 128 << 20)
                    .unwrap();
            assert_eq!(admitted.temporal_validation_admission(), Some(2048));
            assert_eq!(admitted.completed_steps(), 0);
            assert!(admitted.production_prepared_source_identity().is_some());
            assert!(
                RawSampledSymmetryRun::new_temporal_validation(
                    &plan,
                    dt,
                    2048,
                    127,
                    admitted.memory().planned_payload_peak - 1
                )
                .is_err()
            );
            assert!(admitted.advance(2049).is_err());
            assert!(!admitted.failed());
            for f in [Field::Electric, Field::Magnetic] {
                for i in 0..plan.count(f) {
                    let (c, q) = plan.decode(f, i).unwrap();
                    assert_eq!(
                        admitted.get(f, c, q).unwrap().to_bits(),
                        baseline.get(f, c, q).unwrap().to_bits()
                    );
                }
            }
            // Expired admission refuses even advance(0); no propagation occurs.
            admitted.temporal_started = Some(
                std::time::Instant::now()
                    .checked_sub(std::time::Duration::from_secs(601))
                    .unwrap(),
            );
            assert!(admitted.failed());
            assert_eq!(admitted.temporal_validation_admission(), None);
            assert!(matches!(
                crate::symmetry_surface64::ExperimentalSurfaceView64::new(
                    &admitted,
                    [[7, 17]; 3],
                    100000
                ),
                Err(Error::InvalidClock)
            ));
            assert!(matches!(admitted.advance(0), Err(Error::InvalidClock)));
            assert!(admitted.failed);
            assert_eq!(admitted.completed_steps(), 0);
            assert!(admitted.advance(1).is_err());
            println!(
                "temporal constructor only: caps13824cells/2048steps/600s/256MiB, zero propagated steps, memory {:?}",
                baseline.memory()
            );
        }
    }
    #[test]
    fn vacuum48_constructor_preflight_only() {
        use crate::physical::{CpmlSettings, HeightField, Material, boundary64::exterior_cpml};
        use crate::symmetry_storage64::SymmetryInput;
        let base = 5. * 2f64.powi(-13);
        let dx = base / 2.;
        let axes =
            core::array::from_fn(|_| (0..=48).map(|q| (q as f64 - 24.) * dx).collect::<Vec<_>>());
        let dt = 0.7 * dx / (299792458. * 3f64.sqrt());
        let profiles = exterior_cpml(
            &axes,
            dt,
            [[4; 2]; 3],
            CpmlSettings {
                reflection: 1e-8,
                kappa: 3.,
                alpha_rate: 0.,
                grading_order: 3.,
            },
        )
        .unwrap();
        let material = Material {
            id: "fixed vacuum".into(),
            epsilon_r: [1.; 3],
            mu_r: [1.; 3],
            sigma_s_m: 0.,
        };
        let height = HeightField {
            id: "unchanged temporal coupon".into(),
            material: 0,
            origin_m: [-base, -base, 0.],
            pitch_m: [base / 2.; 2],
            shape: [4; 2],
            heights_m: (0..16)
                .map(|q| {
                    let x = (q % 4usize).min(3 - q % 4);
                    let y = (q / 4usize).min(3 - q / 4);
                    base * [0.25, 0.5, 0.75, 1.][2 * y + x]
                })
                .collect(),
        };
        let plan = SymmetryPlan64::new_exact_node_source(SymmetryInput {
            axes: &axes,
            profiles: &profiles,
            material: &material,
            height: &height,
            source_position_m: [0., 0., -5.],
            moment_x_re_im: [1e-15, 0.3e-15],
            frequency_hz: 60e9,
            mask_bounds: [[-7. * base, 7. * base]; 3],
        })
        .unwrap();
        assert!(RawSampledSymmetryRun::new(&plan, dt, 120, 160 << 20).is_err());
        assert!(
            RawSampledSymmetryRun::new_temporal_validation(&plan, dt, 2048, 127, 160 << 20)
                .is_err()
        );
        for steps in [0, 4097] {
            assert!(
                RawSampledSymmetryRun::new_vacuum48_validation(&plan, dt, steps, 127, 160 << 20)
                    .is_err()
            );
        }
        assert!(
            RawSampledSymmetryRun::new_vacuum48_validation(&plan, dt * 1.01, 4096, 127, 160 << 20)
                .is_err()
        );
        assert!(RawSampledSymmetryRun::new_vacuum48_validation(&plan, dt, 4096, 127, 0).is_err());
        let mut run =
            RawSampledSymmetryRun::new_vacuum48_validation(&plan, dt, 4096, 127, 160 << 20)
                .unwrap();
        assert_eq!(run.vacuum48_validation_admission(), Some(4096));
        assert_eq!(run.temporal_validation_admission(), None);
        assert_eq!(run.completed_steps(), 0);
        assert!(run.production_prepared_source_identity().is_some());
        println!("vacuum48 zero-step constructor memory {:?}", run.memory());
        assert!(
            RawSampledSymmetryRun::new_vacuum48_validation(
                &plan,
                dt,
                4096,
                127,
                run.memory().planned_payload_peak - 1
            )
            .is_err()
        );
        assert!(run.advance(4097).is_err());
        assert!(!run.failed());
        run.temporal_started = Some(
            std::time::Instant::now()
                .checked_sub(std::time::Duration::from_secs(601))
                .unwrap(),
        );
        assert!(run.failed());
        assert_eq!(run.vacuum48_validation_admission(), None);
        assert!(run.advance(0).is_err());
        assert!(run.advance(1).is_err());
        assert_eq!(run.completed_steps(), 0);
    }
}
