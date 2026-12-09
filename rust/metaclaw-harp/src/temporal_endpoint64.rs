//! Bounded raw two-step endpoint controls, with host and optional fixed-image CUDA execution.
//! Public raw APIs do not mutate runs or certify outputs; the private fixed-image producer
//! is committed only through the existing source authority. No block observer is provided.
use crate::{
    Error, Layout,
    cpml_storage64::CpmlHistory64,
    field_storage64::FieldStorage64,
    source_transport64::DipoleTfsf64,
    streamed_tile64::StreamedTile64,
    tiled_grid::{Field, GlobalYee64, TilePlan64},
    yee_transport64::DielectricYee64,
};
use std::time::Instant;
#[cfg(all(test, feature = "canonical-cuda"))]
std::thread_local! { static TEST_FAIL_TILE:std::cell::Cell<Option<u64>>=const {std::cell::Cell::new(None)}; }
#[cfg(all(test, feature = "canonical-cuda"))]
pub(crate) fn set_failure_tile_for_test(tile: Option<u64>) {
    TEST_FAIL_TILE.with(|v| v.set(tile));
}

#[derive(Clone, Copy, PartialEq)]
pub struct TemporalBudget64 {
    pub total_bytes: u64,
    pub tile_bytes: u64,
    pub dependency_bytes: u64,
    pub max_updates: u64,
    pub max_dependency_visits: u64,
    /// Caller-owned geometry/axes and optional monolithic comparison state. Source storage is charged separately.
    /// This remains explicit caller accounting, not full-array resource admission.
    pub external_bytes: u64,
}
#[derive(Debug)]
pub struct TemporalReceipt64 {
    pub initial_state_bytes: u64,
    pub endpoint_state_bytes: u64,
    pub tile_bound_bytes: u64,
    pub dependency_bytes: u64,
    pub backend_extra_bytes: u64,
    pub source_preparation_seconds: f64,
    pub external_bytes: u64,
    pub source_bytes: u64,
    pub admitted_peak_bytes: u64,
    pub native_updates: u64,
    pub tiles: u64,
    pub padding: u64,
    pub dependency_seconds: f64,
    pub gather_seconds: f64,
    pub evolution_seconds: f64,
    pub scatter_seconds: f64,
    pub total_seconds: f64,
    pub preflight_seconds: f64,
    pub commit_seconds: f64,
}
/// Raw unqualified snapshot. It cannot be used as a DielectricYee64 or source certificate.
pub struct TemporalEndpoint64 {
    e: FieldStorage64,
    h: FieldStorage64,
    he: CpmlHistory64,
    hh: CpmlHistory64,
    pub start_step: u64,
    pub end_step: u64,
    pub receipt: TemporalReceipt64,
}
impl TemporalEndpoint64 {
    pub fn field(&self, f: Field) -> &FieldStorage64 {
        if f == Field::Electric {
            &self.e
        } else {
            &self.h
        }
    }
    pub fn history(&self, f: Field) -> &CpmlHistory64 {
        if f == Field::Electric {
            &self.he
        } else {
            &self.hh
        }
    }
}
fn flags(n: u64) -> Result<Vec<u8>, Error> {
    let n = usize::try_from(n).map_err(|_| Error::Overflow)?;
    let mut out = Vec::new();
    out.try_reserve_exact(n).map_err(|_| Error::Shape)?;
    out.resize(n, 0);
    Ok(out)
}
/// Immutable topology-only proof. No run, material, field, history or source payload is cached.
pub struct TemporalTopology64 {
    grid: GlobalYee64,
    extent: [u64; 3],
    construction_seconds: f64,
    construction_peak_bytes: u64,
}
impl TemporalTopology64 {
    pub fn new(
        grid: GlobalYee64,
        extent: [u64; 3],
        scratch_bytes: u64,
        max_visits: u64,
    ) -> Result<Self, Error> {
        let started = Instant::now();
        if grid.cells().iter().any(|&n| n > 48) {
            return Err(Error::InvalidGrid);
        }
        let plan = TilePlan64::new(grid, extent)?;
        let flags = grid
            .count(Field::Electric)
            .checked_add(grid.count(Field::Magnetic))
            .ok_or(Error::Overflow)?;
        let visits = flags
            .checked_mul(4)
            .and_then(|n| n.checked_mul(plan.count()))
            .ok_or(Error::Overflow)?;
        if flags > scratch_bytes || visits > max_visits || visits > 32_000_000 {
            return Err(Error::Shape);
        }
        for tile in 0..plan.count() {
            if !dependency_covers_internal(grid, plan, tile, 5, scratch_bytes, 48)? {
                return Err(Error::InvalidGrid);
            }
        }
        Ok(Self {
            grid,
            extent,
            construction_seconds: started.elapsed().as_secs_f64(),
            construction_peak_bytes: flags + core::mem::size_of::<Self>() as u64,
        })
    }
    pub fn construction_seconds(&self) -> f64 {
        self.construction_seconds
    }
    pub fn construction_peak_bytes(&self) -> u64 {
        self.construction_peak_bytes
    }
    pub fn retained_bytes(&self) -> u64 {
        core::mem::size_of::<Self>() as u64
    }
    fn matches(&self, grid: GlobalYee64, extent: [u64; 3]) -> bool {
        self.grid == grid && self.extent == extent
    }
}
/// Exact backward native dependency walk. No field arithmetic or source qualification.
pub fn dependency_covers(
    grid: GlobalYee64,
    plan: TilePlan64,
    tile: u64,
    padding: u64,
    budget: u64,
) -> Result<bool, Error> {
    dependency_covers_internal(grid, plan, tile, padding, budget, 24)
}
fn dependency_covers_internal(
    grid: GlobalYee64,
    plan: TilePlan64,
    tile: u64,
    padding: u64,
    budget: u64,
    limit: u64,
) -> Result<bool, Error> {
    if grid != plan.grid() || grid.cells().iter().any(|&v| v > limit) {
        return Err(Error::InvalidGrid);
    }
    let n = grid
        .count(Field::Electric)
        .checked_add(grid.count(Field::Magnetic))
        .ok_or(Error::Overflow)?;
    if n > budget {
        return Err(Error::Shape);
    }
    let primary = plan.tile(tile).ok_or(Error::InvalidIndex)?.cells;
    let origin = primary.start.map(|v| v.saturating_sub(padding));
    let end = core::array::from_fn::<_, 3, _>(|a| {
        primary.end[a].saturating_add(padding).min(grid.cells()[a])
    });
    let dims = core::array::from_fn::<_, 3, _>(|a| end[a] - origin[a]);
    if dims.iter().any(|&v| v < 2) {
        return Ok(false);
    }
    let local = GlobalYee64::new(dims)?;
    let mut needed = [
        flags(grid.count(Field::Electric))?,
        flags(grid.count(Field::Magnetic))?,
    ];
    if needed.iter().map(|v| v.capacity() as u64).sum::<u64>() > budget {
        return Err(Error::Shape);
    }
    let present = |f, i| -> bool {
        let Some((c, q)) = grid.decode(f, i) else {
            return false;
        };
        let mut point = [0; 3];
        for a in 0..3 {
            let Some(v) = q[a].checked_sub(origin[a]) else {
                return false;
            };
            point[a] = v;
        }
        local.index(f, c, point).is_some()
    };
    for (slot, f) in [Field::Electric, Field::Magnetic].into_iter().enumerate() {
        for c in 0..3 {
            let b = plan.owned(tile, f, c).ok_or(Error::InvalidIndex)?;
            for x in b.start[0]..b.end[0] {
                for y in b.start[1]..b.end[1] {
                    for z in b.start[2]..b.end[2] {
                        needed[slot]
                            [grid.index(f, c, [x, y, z]).ok_or(Error::InvalidIndex)? as usize] = 1;
                    }
                }
            }
        }
    }
    for f in [
        Field::Electric,
        Field::Magnetic,
        Field::Electric,
        Field::Magnetic,
    ] {
        let slot = usize::from(f == Field::Magnetic);
        let (active, other) = if slot == 0 {
            let (a, b) = needed.split_at_mut(1);
            (&a[0], &mut b[0])
        } else {
            let (a, b) = needed.split_at_mut(1);
            (&b[0], &mut a[0])
        };
        for (i, &required) in active.iter().enumerate() {
            if required == 0 {
                continue;
            }
            if !present(f, i as u64) {
                return Ok(false);
            }
            for source in grid
                .curl_sources(f, i as u64)
                .ok_or(Error::InvalidIndex)?
                .into_iter()
                .flatten()
            {
                if !present(f.opposite(), source.index) {
                    return Ok(false);
                }
                other[source.index as usize] = 1;
            }
        }
    }
    Ok(needed.iter().enumerate().all(|(slot, v)| {
        v.iter().enumerate().all(|(i, &r)| {
            r == 0
                || present(
                    if slot == 0 {
                        Field::Electric
                    } else {
                        Field::Magnetic
                    },
                    i as u64,
                )
        })
    }))
}
fn state_bytes(run: &DielectricYee64<'_>) -> Result<u64, Error> {
    [
        run.transport.field(Field::Electric).allocated_bytes(),
        run.transport.field(Field::Magnetic).allocated_bytes(),
        run.history(Field::Electric).allocated_bytes(),
        run.history(Field::Magnetic).allocated_bytes(),
        run.transport.halo_bytes(),
        core::mem::size_of::<DielectricYee64<'_>>() as u64,
    ]
    .into_iter()
    .try_fold(0u64, |a, b| a.checked_add(b).ok_or(Error::Overflow))
}
pub fn evaluate_two_steps(
    run: &DielectricYee64<'_>,
    source: Option<&DipoleTfsf64<'_>>,
    extent: [u64; 3],
    budget: TemporalBudget64,
) -> Result<TemporalEndpoint64, Error> {
    evaluate_impl(run, source, extent, budget, None)
}
fn evaluate_impl(
    run: &DielectricYee64<'_>,
    source: Option<&DipoleTfsf64<'_>>,
    extent: [u64; 3],
    budget: TemporalBudget64,
    fail_tile: Option<u64>,
) -> Result<TemporalEndpoint64, Error> {
    evaluate_cpu(run, source, extent, budget, fail_tile, None)
}
pub fn evaluate_two_steps_planned(
    run: &DielectricYee64<'_>,
    source: Option<&DipoleTfsf64<'_>>,
    extent: [u64; 3],
    budget: TemporalBudget64,
    proof: &TemporalTopology64,
) -> Result<TemporalEndpoint64, Error> {
    evaluate_cpu(run, source, extent, budget, None, Some(proof))
}
fn evaluate_cpu(
    run: &DielectricYee64<'_>,
    source: Option<&DipoleTfsf64<'_>>,
    extent: [u64; 3],
    budget: TemporalBudget64,
    fail_tile: Option<u64>,
    proof: Option<&TemporalTopology64>,
) -> Result<TemporalEndpoint64, Error> {
    evaluate_with(
        run,
        source,
        extent,
        budget,
        fail_tile,
        0,
        proof,
        None,
        |packet, receipt| {
            let grid = run.sampler().layout();
            for step in run.transport.completed_steps()..run.transport.completed_steps() + 2 {
                for f in [Field::Magnetic, Field::Electric] {
                    let phase = source.map(|s| s.temporal_phase(f, step));
                    packet.temporal_half_step(f, grid, |index| {
                        if let (Some(source), Some(phase)) = (source, phase) {
                            let c = source.temporal_coefficients(f);
                            Ok(c.binary_search_by_key(&index, |v| v.0)
                                .ok()
                                .map(|i| (c[i].1 * phase).re))
                        } else {
                            Ok(None)
                        }
                    })?;
                    receipt.native_updates += packet.layout().count(f == Field::Electric) as u64;
                }
            }
            Ok(())
        },
    )
}
#[derive(Clone, Copy)]
struct EndpointAdmission64 {
    token: (u64, u64, (u64, u64)),
    source: Option<u64>,
    extent: [u64; 3],
    budget: TemporalBudget64,
    backend_extra_bytes: u64,
    grid: GlobalYee64,
    start_step: u64,
    end_step: u64,
    plan: TilePlan64,
    dependency_bytes: u64,
    tile_bytes: u64,
    segment: u64,
    endpoint_bytes: u64,
    initial_bytes: u64,
    source_bytes: u64,
    peak: u64,
}
fn admit_endpoint(
    run: &DielectricYee64<'_>,
    source: Option<&DipoleTfsf64<'_>>,
    extent: [u64; 3],
    budget: TemporalBudget64,
    backend_extra_bytes: u64,
    proof: Option<&TemporalTopology64>,
) -> Result<EndpointAdmission64, Error> {
    let grid = run.sampler().layout();
    if proof.is_some_and(|p| !p.matches(grid, extent)) {
        return Err(Error::InvalidGrid);
    }
    if !run.transport.at_full_step()
        || grid
            .cells()
            .iter()
            .any(|&n| n > if proof.is_some() { 48 } else { 24 })
        || budget.total_bytes > 512 * 1024 * 1024
    {
        return Err(Error::InvalidGrid);
    }
    if let Some(source) = source {
        source.temporal_two_step_source(run)?;
    }
    let start_step = run.transport.completed_steps();
    let end_step = start_step.checked_add(2).ok_or(Error::Overflow)?;
    let plan = TilePlan64::new(grid, extent)?;
    let dependency_bytes = grid
        .count(Field::Electric)
        .checked_add(grid.count(Field::Magnetic))
        .ok_or(Error::Overflow)?;
    let visits = dependency_bytes
        .checked_mul(4)
        .and_then(|n| n.checked_mul(plan.count()))
        .ok_or(Error::Overflow)?;
    if visits > budget.max_dependency_visits
        || visits
            > if proof.is_some() {
                32_000_000
            } else {
                10_000_000
            }
        || dependency_bytes > budget.dependency_bytes
    {
        return Err(Error::Shape);
    }
    let dims = core::array::from_fn::<_, 3, _>(|a| {
        grid.cells()[a].min(extent[a].saturating_add(10)) as usize
    });
    let l = Layout::new(dims)?;
    let ne = l.count(true) as u64;
    let nh = l.count(false) as u64;
    let updates = 2 * (ne + nh) * plan.count();
    if updates > budget.max_updates || updates > 5_000_000 {
        return Err(Error::Shape);
    }
    let tile_bytes = 97 * ne
        + 32 * nh
        + (dims.iter().sum::<usize>() + 3 * l.profile_rows()) as u64 * 8
        + core::mem::size_of::<StreamedTile64>() as u64;
    if tile_bytes
        .checked_add(backend_extra_bytes)
        .ok_or(Error::Overflow)?
        > budget.tile_bytes
    {
        return Err(Error::Shape);
    }
    let segment = run.transport.field(Field::Electric).segment_size();
    let endpoint_bytes = DielectricYee64::required_state_bytes(grid, run.profiles(), segment)?;
    let initial_bytes = state_bytes(run)?;
    let source_bytes = source.map_or(0, |s| s.allocated_preparation_bytes());
    let peak = [
        source_bytes,
        backend_extra_bytes,
        proof.map_or(0, |p| p.retained_bytes()),
        initial_bytes,
        endpoint_bytes,
        tile_bytes,
        dependency_bytes,
        budget.external_bytes,
        65536,
    ]
    .into_iter()
    .try_fold(0u64, |a, b| a.checked_add(b).ok_or(Error::Overflow))?;
    if peak > budget.total_bytes {
        return Err(Error::Shape);
    }
    Ok(EndpointAdmission64 {
        token: run.state_token(),
        source: source.map(|s| s.identity()),
        extent,
        budget,
        backend_extra_bytes,
        grid,
        start_step,
        end_step,
        plan,
        dependency_bytes,
        tile_bytes,
        segment,
        endpoint_bytes,
        initial_bytes,
        source_bytes,
        peak,
    })
}
#[allow(clippy::too_many_arguments)]
fn evaluate_with(
    run: &DielectricYee64<'_>,
    source: Option<&DipoleTfsf64<'_>>,
    extent: [u64; 3],
    budget: TemporalBudget64,
    fail_tile: Option<u64>,
    backend_extra_bytes: u64,
    proof: Option<&TemporalTopology64>,
    admitted: Option<EndpointAdmission64>,
    mut evolve: impl FnMut(&mut StreamedTile64, &mut TemporalReceipt64) -> Result<(), Error>,
) -> Result<TemporalEndpoint64, Error> {
    let started = Instant::now();
    let admission = match admitted {
        Some(a) => a,
        None => admit_endpoint(run, source, extent, budget, backend_extra_bytes, proof)?,
    };
    if admission.token != run.state_token()
        || admission.source != source.map(|s| s.identity())
        || admission.extent != extent
        || admission.budget != budget
        || admission.backend_extra_bytes != backend_extra_bytes
        || proof.is_some_and(|p| !p.matches(run.sampler().layout(), extent))
    {
        return Err(Error::InvalidClock);
    }
    let EndpointAdmission64 {
        grid,
        start_step,
        end_step,
        plan,
        dependency_bytes,
        tile_bytes,
        segment,
        endpoint_bytes,
        initial_bytes,
        source_bytes,
        peak,
        ..
    } = admission;
    // All resource/work gates precede endpoint allocation. Input remains immutable.
    let mut out = TemporalEndpoint64 {
        e: FieldStorage64::zeroed(
            grid.count(Field::Electric),
            segment,
            FieldStorage64::required_bytes(grid.count(Field::Electric), segment)?,
        )?,
        h: FieldStorage64::zeroed(
            grid.count(Field::Magnetic),
            segment,
            FieldStorage64::required_bytes(grid.count(Field::Magnetic), segment)?,
        )?,
        he: CpmlHistory64::new(
            grid,
            Field::Electric,
            run.profiles(),
            segment,
            CpmlHistory64::required_bytes(grid, Field::Electric, run.profiles(), segment)?,
        )?,
        hh: CpmlHistory64::new(
            grid,
            Field::Magnetic,
            run.profiles(),
            segment,
            CpmlHistory64::required_bytes(grid, Field::Magnetic, run.profiles(), segment)?,
        )?,
        start_step,
        end_step,
        receipt: TemporalReceipt64 {
            initial_state_bytes: initial_bytes,
            endpoint_state_bytes: endpoint_bytes,
            tile_bound_bytes: tile_bytes,
            dependency_bytes,
            backend_extra_bytes,
            source_preparation_seconds: 0.,
            external_bytes: budget.external_bytes,
            source_bytes,
            admitted_peak_bytes: peak,
            native_updates: 0,
            tiles: plan.count(),
            padding: 5,
            dependency_seconds: 0.,
            gather_seconds: 0.,
            evolution_seconds: 0.,
            scatter_seconds: 0.,
            total_seconds: 0.,
            preflight_seconds: 0.,
            commit_seconds: 0.,
        },
    };
    let mut written = [0u64; 2];
    for tile in 0..plan.count() {
        if fail_tile == Some(tile) {
            return Err(Error::InvalidCoefficient);
        }
        let clock = Instant::now();
        if proof.is_none() && !dependency_covers(grid, plan, tile, 5, budget.dependency_bytes)? {
            return Err(Error::InvalidGrid);
        }
        out.receipt.dependency_seconds += clock.elapsed().as_secs_f64();
        let clock = Instant::now();
        let mut packet = StreamedTile64::gather_temporal(run, plan, tile, tile_bytes)?;
        out.receipt.gather_seconds += clock.elapsed().as_secs_f64();
        let clock = Instant::now();
        evolve(&mut packet, &mut out.receipt)?;
        out.receipt.evolution_seconds += clock.elapsed().as_secs_f64();
        let clock = Instant::now();
        let layout = packet.layout();
        let local = GlobalYee64::new([layout.v[0] as u64, layout.v[1] as u64, layout.v[2] as u64])?;
        let origin = packet.origin();
        let (e, h) = packet.fields();
        let (he, hh) = packet.histories();
        let bulk_fields = crate::streamed_tile64::bulk_fields_enabled();
        for (slot, f) in [Field::Electric, Field::Magnetic].into_iter().enumerate() {
            let (values, hist, field_out, hist_out) = if f == Field::Electric {
                (e, he, &mut out.e, &mut out.he)
            } else {
                (h, hh, &mut out.h, &mut out.hh)
            };
            for c in 0..3 {
                let b = plan.owned(tile, f, c).ok_or(Error::InvalidIndex)?;
                for x in b.start[0]..b.end[0] {
                    for y in b.start[1]..b.end[1] {
                        if b.start[2] == b.end[2] {
                            continue;
                        }
                        if bulk_fields {
                            let start = [x, y, b.start[2]];
                            let end = [x, y, b.end[2] - 1];
                            let gi = grid.index(f, c, start).ok_or(Error::InvalidIndex)?;
                            let li = local
                                .index(f, c, core::array::from_fn(|a| start[a] - origin[a]))
                                .ok_or(Error::InvalidIndex)?;
                            let count = b.end[2] - b.start[2];
                            if grid.index(f, c, end)
                                != Some(gi.checked_add(count - 1).ok_or(Error::Overflow)?)
                                || local.index(f, c, core::array::from_fn(|a| end[a] - origin[a]))
                                    != Some(li.checked_add(count - 1).ok_or(Error::Overflow)?)
                            {
                                return Err(Error::InvalidIndex);
                            }
                            let begin = usize::try_from(li).map_err(|_| Error::Overflow)?;
                            let finish = begin
                                .checked_add(usize::try_from(count).map_err(|_| Error::Overflow)?)
                                .ok_or(Error::Overflow)?;
                            field_out.copy_from_slice(
                                gi,
                                values.get(begin..finish).ok_or(Error::InvalidIndex)?,
                            )?;
                        }
                        for z in b.start[2]..b.end[2] {
                            let q = [x, y, z];
                            let gi = grid.index(f, c, q).ok_or(Error::InvalidIndex)?;
                            let li = local
                                .index(f, c, core::array::from_fn(|a| q[a] - origin[a]))
                                .ok_or(Error::InvalidIndex)?
                                as usize;
                            #[cfg(test)]
                            if !bulk_fields {
                                field_out.set(gi, values[li])?;
                            }
                            for term in 0..2 {
                                hist_out.set(
                                    term as u64 * grid.count(f) + gi,
                                    hist[term * values.len() + li],
                                )?;
                            }
                            written[slot] += 1;
                        }
                    }
                }
            }
        }
        out.receipt.scatter_seconds += clock.elapsed().as_secs_f64();
    }
    if written != [grid.count(Field::Electric), grid.count(Field::Magnetic)] {
        return Err(Error::Shape);
    }
    out.receipt.total_seconds = started.elapsed().as_secs_f64();
    Ok(out)
}

/// Experimental raw endpoint only. No production run mutation or source/observer certification.
#[cfg(feature = "canonical-cuda")]
pub fn evaluate_two_steps_cuda(
    run: &DielectricYee64<'_>,
    source: Option<&DipoleTfsf64<'_>>,
    extent: [u64; 3],
    budget: TemporalBudget64,
    kernel: &mut metaclaw_cuda_driver::temporal::TemporalTileKernel64,
) -> Result<TemporalEndpoint64, Error> {
    evaluate_cuda(run, source, extent, budget, kernel, None, None)
}
#[cfg(feature = "canonical-cuda")]
pub fn evaluate_two_steps_cuda_planned(
    run: &DielectricYee64<'_>,
    source: Option<&DipoleTfsf64<'_>>,
    extent: [u64; 3],
    budget: TemporalBudget64,
    kernel: &mut metaclaw_cuda_driver::temporal::TemporalTileKernel64,
    proof: &TemporalTopology64,
) -> Result<TemporalEndpoint64, Error> {
    evaluate_cuda(run, source, extent, budget, kernel, Some(proof), None)
}
/// Immutable host-only resource report. This does not admit a device, reserve
/// launches, construct an endpoint, or confer a source/observer certificate.
#[cfg(feature = "canonical-cuda")]
pub fn planned_cuda_resource_report(
    run: &DielectricYee64<'_>,
    source: &DipoleTfsf64<'_>,
    extent: [u64; 3],
    budget: TemporalBudget64,
    proof: &TemporalTopology64,
) -> Result<serde_json::Value, Error> {
    let (extra, device) = cuda_bounds(run, Some(source), extent, Some(proof))?;
    let a = admit_endpoint(run, Some(source), extent, budget, extra, Some(proof))?;
    Ok(serde_json::json!({
        "host_accounting_passed":true,"device_admitted":false,"native_launches":0,
        "initial_generation_bytes":a.initial_bytes,"output_generation_bytes":a.endpoint_bytes,
        "source_preparation_bytes":a.source_bytes,"tile_packet_bound_bytes":a.tile_bytes,
        "backend_staging_bound_bytes":extra,"device_payload_bound_bytes":device,
        "dependency_flags_bytes":a.dependency_bytes,"proof_retained_bytes":proof.retained_bytes(),
        "proof_construction_peak_bytes":proof.construction_peak_bytes,
        "external_bytes":budget.external_bytes,"admitted_numeric_peak_bytes":a.peak,
        "tile_count":a.plan.count(),"workers":1,"max_launches_per_block":8*a.plan.count(),
        "note":"Conservative simultaneous bounds include unchanged encoded upload copies and typed readback outputs. No GPU query or allocation."
    }))
}

#[cfg(feature = "canonical-cuda")]
fn cuda_bounds(
    run: &DielectricYee64<'_>,
    source: Option<&DipoleTfsf64<'_>>,
    extent: [u64; 3],
    proof: Option<&TemporalTopology64>,
) -> Result<(u64, u64), Error> {
    let grid = run.sampler().layout();
    if proof.is_some_and(|p| !p.matches(grid, extent))
        || grid
            .cells()
            .iter()
            .any(|&v| v > if proof.is_some() { 48 } else { 24 })
    {
        return Err(Error::InvalidGrid);
    }
    let dims = core::array::from_fn::<_, 3, _>(|a| {
        grid.cells()[a].min(extent[a].saturating_add(10)) as usize
    });
    let l = Layout::new(dims)?;
    let ne = l.count(true) as u64;
    let nh = l.count(false) as u64;
    let base = 97 * ne
        + 32 * nh
        + (dims.iter().sum::<usize>() + 3 * l.profile_rows()) as u64 * 8
        + core::mem::size_of::<StreamedTile64>() as u64;
    let count = source.map_or(0, |s| {
        s.temporal_coefficients(Field::Electric).len()
            + s.temporal_coefficients(Field::Magnetic).len()
    }) as u64;
    let extra = 5 * base + 72 * count + 65536 + 192;
    let device = 49 * ne
        + 32 * nh
        + (dims.iter().sum::<usize>() + 3 * l.profile_rows()) as u64 * 8
        + 124
        + 104
        + 24 * count
        + 192;
    Ok((extra, device))
}
#[cfg(feature = "canonical-cuda")]
fn evaluate_cuda(
    run: &DielectricYee64<'_>,
    source: Option<&DipoleTfsf64<'_>>,
    extent: [u64; 3],
    budget: TemporalBudget64,
    kernel: &mut metaclaw_cuda_driver::temporal::TemporalTileKernel64,
    proof: Option<&TemporalTopology64>,
    admitted: Option<EndpointAdmission64>,
) -> Result<TemporalEndpoint64, Error> {
    use metaclaw_cuda_driver::{canonical::TileInput, temporal::TemporalInput64};
    let count = source.map_or(0, |s| {
        s.temporal_coefficients(Field::Electric).len()
            + s.temporal_coefficients(Field::Magnetic).len()
    }) as u64;
    let grid = run.sampler().layout();
    let (extra, device) = cuda_bounds(run, source, extent, proof)?;
    kernel
        .admit_device_bytes(usize::try_from(device).map_err(|_| Error::Overflow)?)
        .map_err(|_| Error::Shape)?;
    #[cfg(test)]
    let failure_tile = TEST_FAIL_TILE.with(|v| v.get());
    #[cfg(not(test))]
    let failure_tile = None;
    evaluate_with(
        run,
        source,
        extent,
        budget,
        failure_tile,
        extra,
        proof,
        admitted,
        |packet, receipt| {
            let clock = Instant::now();
            let l = packet.layout();
            let local = GlobalYee64::new([l.v[0] as u64, l.v[1] as u64, l.v[2] as u64])?;
            let origin = packet.origin();
            let mut indices = [Vec::<u64>::new(), Vec::<u64>::new()];
            let mut values = [Vec::<f64>::new(), Vec::<f64>::new()];
            for (slot, f) in [Field::Electric, Field::Magnetic].into_iter().enumerate() {
                if let Some(source) = source {
                    let coefficients = source.temporal_coefficients(f);
                    let map = |gi| -> Option<u64> {
                        let (c, q) = grid.decode(f, gi)?;
                        let q = [
                            q[0].checked_sub(origin[0])?,
                            q[1].checked_sub(origin[1])?,
                            q[2].checked_sub(origin[2])?,
                        ];
                        local.index(f, c, q)
                    };
                    let n = coefficients
                        .iter()
                        .filter(|(i, _)| map(*i).is_some())
                        .count();
                    indices[slot]
                        .try_reserve_exact(n)
                        .map_err(|_| Error::Shape)?;
                    values[slot]
                        .try_reserve_exact(2 * n)
                        .map_err(|_| Error::Shape)?;
                    for (i, _) in coefficients {
                        if let Some(li) = map(*i) {
                            indices[slot].push(li);
                        }
                    }
                    for step in run.transport.completed_steps()..run.transport.completed_steps() + 2
                    {
                        let phase = source.temporal_phase(f, step);
                        for (i, c) in coefficients {
                            if map(*i).is_some() {
                                values[slot].push((*c * phase).re);
                            }
                        }
                    }
                }
            }
            let source_bytes = (indices.iter().map(|v| v.capacity()).sum::<usize>()
                + values.iter().map(|v| v.capacity()).sum::<usize>())
                * 8;
            if source_bytes as u64 > 24 * count {
                return Err(Error::Shape);
            }
            receipt.source_preparation_seconds += clock.elapsed().as_secs_f64();
            let c = packet.coefficients();
            let (e, h) = packet.fields();
            let (he, hh) = packet.histories();
            let input = TemporalInput64 {
                yee: TileInput {
                    layout: &l.v,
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
                    packet_bytes: usize::try_from(packet.staging_and_result_bytes())
                        .map_err(|_| Error::Overflow)?
                        .checked_add(source_bytes)
                        .ok_or(Error::Overflow)?,
                    host_budget: usize::try_from(budget.tile_bytes).map_err(|_| Error::Overflow)?,
                },
                electric_indices: &indices[0],
                magnetic_indices: &indices[1],
                electric_values: &values[0],
                magnetic_values: &values[1],
            };
            let output = kernel
                .execute(&input)
                .map_err(|_| Error::InvalidCoefficient)?;
            packet.replace_temporal_endpoint(output)?;
            receipt.native_updates += 2 * (l.count(true) + l.count(false)) as u64;
            Ok(())
        },
    )
}

#[cfg(feature = "canonical-cuda")]
pub(crate) struct CanonicalBlockAdmission64 {
    admission: EndpointAdmission64,
    permit: crate::field_storage64::TemporalFieldCommit64,
    next_epoch: u64,
    profile_identity: usize,
    source: u64,
}
/// Only the concrete producer below can construct this type. Raw endpoints cannot be promoted.
#[cfg(feature = "canonical-cuda")]
pub(crate) struct PendingTemporalCommit64 {
    admission: CanonicalBlockAdmission64,
    endpoint: TemporalEndpoint64,
}
#[cfg(feature = "canonical-cuda")]
pub(crate) fn admit_canonical_block(
    run: &DielectricYee64<'_>,
    source: &DipoleTfsf64<'_>,
    extent: [u64; 3],
    budget: TemporalBudget64,
    kernel: &metaclaw_cuda_driver::temporal::TemporalTileKernel64,
    proof: &TemporalTopology64,
) -> Result<CanonicalBlockAdmission64, Error> {
    let (extra, device) = cuda_bounds(run, Some(source), extent, Some(proof))?;
    let admission = admit_endpoint(run, Some(source), extent, budget, extra, Some(proof))?;
    let (permit, next_epoch) = run.admit_temporal_commit()?;
    let launches = admission
        .plan
        .count()
        .checked_mul(8)
        .ok_or(Error::Overflow)?;
    kernel
        .admit_block(
            usize::try_from(device).map_err(|_| Error::Overflow)?,
            launches,
        )
        .map_err(|_| Error::Shape)?;
    Ok(CanonicalBlockAdmission64 {
        admission,
        permit,
        next_epoch,
        profile_identity: run.profiles() as *const _ as usize,
        source: source.identity(),
    })
}
#[cfg(feature = "canonical-cuda")]
pub(crate) fn produce_canonical_pending(
    run: &DielectricYee64<'_>,
    source: &DipoleTfsf64<'_>,
    kernel: &mut metaclaw_cuda_driver::temporal::TemporalTileKernel64,
    proof: &TemporalTopology64,
    admission: CanonicalBlockAdmission64,
) -> Result<PendingTemporalCommit64, Error> {
    let a = admission.admission;
    let endpoint = evaluate_cuda(
        run,
        Some(source),
        a.extent,
        a.budget,
        kernel,
        Some(proof),
        Some(a),
    )?;
    Ok(PendingTemporalCommit64 {
        admission,
        endpoint,
    })
}
#[cfg(feature = "canonical-cuda")]
impl PendingTemporalCommit64 {
    pub(crate) fn validate(&self, run: &DielectricYee64<'_>, source: u64) -> Result<(), Error> {
        let a = &self.admission;
        if a.admission.token != run.state_token()
            || a.source != source
            || !run.source_is_current(source)
            || a.profile_identity != run.profiles() as *const _ as usize
            || self.endpoint.start_step != run.transport.completed_steps()
            || self.endpoint.end_step
                != self
                    .endpoint
                    .start_step
                    .checked_add(2)
                    .ok_or(Error::Overflow)?
            || !self.endpoint.he.same_mapping(run.history(Field::Electric))
            || !self.endpoint.hh.same_mapping(run.history(Field::Magnetic))
        {
            return Err(Error::InvalidClock);
        }
        Ok(())
    }
    pub(crate) fn into_parts(
        self,
    ) -> (
        crate::field_storage64::TemporalFieldCommit64,
        u64,
        FieldStorage64,
        FieldStorage64,
        CpmlHistory64,
        CpmlHistory64,
        TemporalReceipt64,
    ) {
        (
            self.admission.permit,
            self.admission.next_epoch,
            self.endpoint.e,
            self.endpoint.h,
            self.endpoint.he,
            self.endpoint.hh,
            self.endpoint.receipt,
        )
    }
}

#[cfg(test)]
mod failure_tests {
    use super::*;
    #[test]
    fn partial_endpoint_failure_cannot_mutate_or_return_the_initial_generation() {
        use crate::physical::{
            CpmlSettings, boundary64::exterior_cpml, sampler64::PhysicalSampler64,
        };
        let axes: [Vec<f64>; 3] =
            core::array::from_fn(|_| (0..=4).map(|i| i as f64 * 0.001).collect());
        let dt = 1e-13;
        let p = exterior_cpml(
            &axes,
            dt,
            [[1, 1]; 3],
            CpmlSettings {
                reflection: 1e-8,
                kappa: 3.,
                alpha_rate: 0.,
                grading_order: 3.,
            },
        )
        .unwrap();
        let sampler = PhysicalSampler64::new(&axes, &[], &[], &[], false).unwrap();
        let mut run =
            DielectricYee64::new(sampler, &axes, &p, dt, [2; 3], 7, 1_000_000, 100_000).unwrap();
        run.transport.initialize(Field::Electric, 0, 0.125).unwrap();
        let b = TemporalBudget64 {
            total_bytes: 2_000_000,
            tile_bytes: 1_000_000,
            dependency_bytes: 10_000,
            max_updates: 1_000_000,
            max_dependency_visits: 1_000_000,
            external_bytes: 10_000,
        };
        assert!(matches!(
            evaluate_impl(&run, None, [2; 3], b, Some(1)),
            Err(Error::InvalidCoefficient)
        ));
        assert_eq!(run.transport.completed_steps(), 0);
        assert!(!run.transport.is_poisoned());
        assert_eq!(run.transport.field(Field::Electric).get(0).unwrap(), 0.125);
        let grid = run.sampler().layout();
        assert!(TemporalTopology64::new(grid, [2; 3], 0, 1_000_000).is_err());
        assert!(TemporalTopology64::new(grid, [2; 3], 10_000, 0).is_err());
        let proof = TemporalTopology64::new(grid, [2; 3], 10_000, 1_000_000).unwrap();
        assert!(evaluate_two_steps_planned(&run, None, [3; 3], b, &proof).is_err());
        let other =
            TemporalTopology64::new(GlobalYee64::new([3; 3]).unwrap(), [2; 3], 10_000, 1_000_000)
                .unwrap();
        assert!(evaluate_two_steps_planned(&run, None, [2; 3], b, &other).is_err());
        for value in [0.125, -0.75] {
            run.transport.initialize(Field::Electric, 0, value).unwrap();
            let a = evaluate_two_steps(&run, None, [2; 3], b).unwrap();
            let c = evaluate_two_steps_planned(&run, None, [2; 3], b, &proof).unwrap();
            for f in [Field::Electric, Field::Magnetic] {
                for i in 0..grid.count(f) {
                    assert_eq!(
                        a.field(f).get(i).unwrap().to_bits(),
                        c.field(f).get(i).unwrap().to_bits()
                    );
                    for term in 0..2 {
                        let j = term * grid.count(f) + i;
                        assert_eq!(
                            a.history(f).get(j).unwrap().to_bits(),
                            c.history(f).get(j).unwrap().to_bits()
                        );
                    }
                }
            }
        }
    }
}

#[cfg(all(test, feature = "canonical-cuda"))]
mod pending_identity_tests {
    use super::*;
    #[test]
    fn private_pending_rejects_foreign_profile_and_stale_generation() {
        crate::source_transport64::temporal_transaction_tests::fixture(|source, run, _| {
            let proof =
                TemporalTopology64::new(run.sampler().layout(), [12; 3], 1_000_000, 10_000_000)
                    .unwrap();
            let budget = TemporalBudget64 {
                total_bytes: 128 * 1024 * 1024,
                tile_bytes: 64 * 1024 * 1024,
                dependency_bytes: 1_000_000,
                max_updates: 5_000_000,
                max_dependency_visits: 10_000_000,
                external_bytes: 10_000_000,
            };
            // Test-only construction checks the private commit gate without a device.
            // No production factory accepts this CPU/raw endpoint.
            let a = admit_endpoint(run, Some(source), [12; 3], budget, 0, Some(&proof)).unwrap();
            let (permit, next_epoch) = run.admit_temporal_commit().unwrap();
            let mut pending = PendingTemporalCommit64 {
                admission: CanonicalBlockAdmission64 {
                    admission: a,
                    permit,
                    next_epoch,
                    profile_identity: run.profiles() as *const _ as usize,
                    source: source.identity(),
                },
                endpoint: evaluate_two_steps_planned(run, Some(source), [12; 3], budget, &proof)
                    .unwrap(),
            };
            assert!(pending.validate(run, source.identity()).is_ok());
            assert!(pending.validate(run, source.identity() + 1).is_err());
            pending.admission.profile_identity ^= 1;
            assert!(pending.validate(run, source.identity()).is_err());
            pending.admission.profile_identity ^= 1;
            run.transport.initialize(Field::Electric, 0, 0.125).unwrap();
            let token = run.state_token();
            assert!(pending.validate(run, source.identity()).is_err());
            assert!(run.commit_temporal(pending, source.identity()).is_err());
            assert_eq!(run.state_token(), token);
            assert_eq!(run.transport.completed_steps(), 0);
            assert_eq!(run.transport.field(Field::Electric).get(0).unwrap(), 0.125);
        });
    }
}

#[cfg(all(test, feature = "canonical-cuda"))]
mod paired_staging_tests {
    use super::*;
    use crate::{
        incident_field::Dipole,
        physical::{
            CpmlSettings, HeightField, Material, boundary64::exterior_cpml,
            sampler64::PhysicalSampler64,
        },
        source_transport64::SourceBudget64,
    };
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            crate::streamed_tile64::SCALAR_STAGING_TEST.with(|v| v.set(false));
        }
    }
    fn stage(
        run: &DielectricYee64<'_>,
        source: &DipoleTfsf64<'_>,
        extent: [u64; 3],
        budget: TemporalBudget64,
        proof: &TemporalTopology64,
        scalar: bool,
    ) -> TemporalEndpoint64 {
        crate::streamed_tile64::SCALAR_STAGING_TEST.with(|v| v.set(scalar));
        let _reset = Reset;
        // Identity staging control only: no Yee evolution, GPU, commit or clock claim.
        evaluate_with(
            run,
            Some(source),
            extent,
            budget,
            None,
            0,
            Some(proof),
            None,
            |_, _| Ok(()),
        )
        .unwrap()
    }
    fn summary(v: &[f64]) -> serde_json::Value {
        let mut x = v.to_vec();
        x.sort_by(f64::total_cmp);
        serde_json::json!({"median":x[x.len()/2],"min":x[0],"max":x[x.len()-1]})
    }
    #[test]
    #[ignore = "explicit optimized host-only profiling with external watchdog"]
    #[allow(
        clippy::assertions_on_constants,
        reason = "Ignored profiling test compiles in debug suites but requires release when executed."
    )]
    fn paired_actual_payloads_24_and_48() {
        run_cases(0);
    }
    #[test]
    #[ignore = "explicit optimized host-only component attribution with external watchdog"]
    fn attributed_actual_payloads_24_and_48() {
        run_cases(1);
    }
    #[test]
    #[ignore = "explicit optimized host-only previous-tile coefficient control"]
    fn previous_coefficients_24_and_48() {
        run_cases(2);
    }
    #[test]
    #[ignore = "explicit optimized host-only compact CPML row control"]
    fn cpml_rows_24_and_48() {
        run_cases(3);
    }
    #[allow(
        clippy::assertions_on_constants,
        reason = "Ignored profiling test compiles in debug suites but requires release when executed."
    )]
    fn run_cases(mode: u8) {
        assert_eq!(
            std::env::var("METACLAW_HOST_ROWPAIR").ok().as_deref(),
            Some("1")
        );
        assert!(!cfg!(debug_assertions), "optimized build required");
        let entire = Instant::now();
        for n in [24u64, 48] {
            let setup = Instant::now();
            let dx = 0.00025;
            let dt = 0.25e-12;
            let center = n as f64 / 2.;
            let axes: [Vec<f64>; 3] =
                core::array::from_fn(|_| (0..=n).map(|i| i as f64 * dx).collect());
            let mats = vec![Material {
                id: "PLA paired staging".into(),
                epsilon_r: [2.75; 3],
                mu_r: [1.; 3],
                sigma_s_m: 0.10097,
            }];
            let heights = vec![HeightField {
                id: "steps".into(),
                material: 0,
                origin_m: [(center - 1.) * dx; 3],
                pitch_m: [dx; 2],
                shape: [2, 2],
                heights_m: vec![dx, 2. * dx, 2. * dx, dx],
            }];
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
            let sampler = PhysicalSampler64::new(&axes, &mats, &[], &heights, false).unwrap();
            let dipole = Dipole::new(
                [center * dx, center * dx, -5.],
                60e9,
                [1e-12.into(), 0.0.into(), 0.0.into()],
                "paired staging diagnostic",
            )
            .unwrap();
            let mut source = DipoleTfsf64::prepare(
                &axes,
                &sampler,
                &profiles,
                dt,
                dipole,
                [[5. * dx, (n - 5) as f64 * dx]; 3],
                SourceBudget64 {
                    max_candidates: 1_000_000,
                    max_bytes: 100_000_000,
                    max_steps: 4,
                },
            )
            .unwrap();
            let extent = [n / 2; 3];
            let mut run = DielectricYee64::new(
                sampler,
                &axes,
                &profiles,
                dt,
                extent,
                101,
                64 * 1024 * 1024,
                4 * 1024 * 1024,
            )
            .unwrap();
            source.initialize(&mut run).unwrap();
            source.advance(&mut run).unwrap();
            let grid = run.sampler().layout();
            if mode == 3 {
                use crate::streamed_tile64::CPML_ROWS_TEST;
                struct ResetRows;
                impl Drop for ResetRows {
                    fn drop(&mut self) {
                        CPML_ROWS_TEST.with(|v| v.set(None));
                    }
                }
                let _reset = ResetRows;
                let plan = TilePlan64::new(grid, extent).unwrap();
                let bound = state_bytes(&run)
                    .unwrap()
                    .checked_add(source.allocated_preparation_bytes())
                    .unwrap()
                    .checked_add(64 * 1024 * 1024)
                    .unwrap()
                    .checked_add(1024 * 1024)
                    .unwrap();
                assert!(bound <= 128 * 1024 * 1024);
                let mut samples: [Vec<f64>; 2] = core::array::from_fn(|_| Vec::new());
                let mut compared = 0u64;
                for repeat in 0..6 {
                    let mut times = [0.; 2];
                    for tile in 0..plan.count() {
                        assert!(entire.elapsed().as_secs_f64() < 25.);
                        let mut packets = [None, None];
                        for shift in 0..2 {
                            let which = (shift + repeat + tile as usize) % 2;
                            CPML_ROWS_TEST.with(|v| v.set(Some(which == 1)));
                            let start = Instant::now();
                            packets[which] = Some(
                                StreamedTile64::gather_temporal(&run, plan, tile, 32 * 1024 * 1024)
                                    .unwrap(),
                            );
                            times[which] += start.elapsed().as_secs_f64();
                        }
                        compared += packets[0]
                            .as_ref()
                            .unwrap()
                            .assert_packet_equal(packets[1].as_ref().unwrap());
                    }
                    if repeat > 0 {
                        for (v, t) in samples.iter_mut().zip(times) {
                            v.push(t);
                        }
                    }
                }
                println!(
                    "CPML_ROWS {}",
                    serde_json::json!({"grid":n,"extent":n/2,"scalar":summary(&samples[0]),"rows":summary(&samples[1]),"samples":samples,"compared_values":compared,"preallocation_bound_bytes":bound,"new_heap_scratch_bytes":0,"coefficient_cache_enabled":false,"gpu_accessed":false,"clock_unchanged":run.transport.completed_steps()==1,"scope":"Whole gather; equal packet teardown excluded; no evolution or aperture speed inference"})
                );
                continue;
            }
            if mode == 2 {
                use crate::streamed_tile64::PreviousTileGather;
                let plan = TilePlan64::new(grid, extent).unwrap();
                // Two simultaneously retained packet caps include old coefficients plus new packet.
                let bound = state_bytes(&run)
                    .unwrap()
                    .checked_add(source.allocated_preparation_bytes())
                    .unwrap()
                    .checked_add(64 * 1024 * 1024)
                    .unwrap()
                    .checked_add(1024 * 1024)
                    .unwrap();
                assert!(bound <= 128 * 1024 * 1024);
                let mut baseline = Vec::new();
                let mut candidate = Vec::new();
                let mut compared = 0u64;
                let mut peak_cache = 0u64;
                let mut counters = Vec::new();
                for repeat in 0..6 {
                    let mut cache = PreviousTileGather::new(&run);
                    let mut oldtime = 0.;
                    let mut newtime = 0.;
                    assert!(cache.gather(plan, 0, 0).is_err());
                    assert_eq!(cache.hits, 0);
                    for tile in 0..plan.count() {
                        assert!(entire.elapsed().as_secs_f64() < 25.);
                        let old;
                        let new;
                        if (repeat + tile) % 2 == 0 {
                            let t = Instant::now();
                            old =
                                StreamedTile64::gather_temporal(&run, plan, tile, 32 * 1024 * 1024)
                                    .unwrap();
                            oldtime += t.elapsed().as_secs_f64();
                            let t = Instant::now();
                            new = cache.gather(plan, tile, 32 * 1024 * 1024).unwrap();
                            newtime += t.elapsed().as_secs_f64();
                        } else {
                            let t = Instant::now();
                            new = cache.gather(plan, tile, 32 * 1024 * 1024).unwrap();
                            newtime += t.elapsed().as_secs_f64();
                            let t = Instant::now();
                            old =
                                StreamedTile64::gather_temporal(&run, plan, tile, 32 * 1024 * 1024)
                                    .unwrap();
                            oldtime += t.elapsed().as_secs_f64();
                        }
                        compared += new.assert_packet_equal(&old);
                        drop(old);
                        let t = Instant::now();
                        cache.retain(new).unwrap();
                        newtime += t.elapsed().as_secs_f64();
                        if tile == 0 {
                            assert_eq!(cache.hits, 0);
                        }
                        peak_cache = peak_cache.max(cache.retained_bytes());
                    }
                    counters.push((cache.hits, cache.attempts));
                    if repeat > 0 {
                        baseline.push(oldtime);
                        candidate.push(newtime);
                    }
                }
                println!(
                    "PREVIOUS_COEFFICIENTS {}",
                    serde_json::json!({"grid":n,"extent":n/2,"baseline":summary(&baseline),"candidate_with_retention":summary(&candidate),"baseline_samples":baseline,"candidate_samples":candidate,"hits_attempts":counters,"compared_values":compared,"retained_cache_peak_bytes":peak_cache,"preallocation_bound_bytes":bound,"cold_cache_each_block":true,"gpu_accessed":false,"clock_unchanged":run.transport.completed_steps()==1,"note":"One previous tile only; overlap fraction decreases for larger tile interiors. No trajectory or aperture speed claim."})
                );
                continue;
            }
            if mode == 1 {
                let plan = TilePlan64::new(grid, extent).unwrap();
                let preflight_bound = state_bytes(&run)
                    .unwrap()
                    .checked_add(source.allocated_preparation_bytes())
                    .unwrap()
                    .checked_add(32 * 1024 * 1024)
                    .unwrap()
                    .checked_add(1024 * 1024)
                    .unwrap();
                assert!(preflight_bound <= 128 * 1024 * 1024);
                let mut samples: [Vec<f64>; 8] = core::array::from_fn(|_| Vec::new());
                let mut compared = 0u64;
                let mut peak = 0u64;
                for repeat in 0..6 {
                    let mut times = [0.; 8];
                    for tile in 0..plan.count() {
                        assert!(entire.elapsed().as_secs_f64() < 25.);
                        let clock = Instant::now();
                        let packet =
                            StreamedTile64::gather_temporal(&run, plan, tile, 32 * 1024 * 1024)
                                .unwrap();
                        times[7] += clock.elapsed().as_secs_f64();
                        let bound = state_bytes(&run)
                            .unwrap()
                            .checked_add(source.allocated_preparation_bytes())
                            .unwrap()
                            .checked_add(packet.staging_and_result_bytes())
                            .unwrap()
                            .checked_add(1024 * 1024)
                            .unwrap();
                        assert!(bound <= 128 * 1024 * 1024);
                        peak = peak.max(bound);
                        for shift in 0..7 {
                            let mode = (shift + repeat + tile as usize) % 7;
                            let (elapsed, checks) = packet.profile_component_replay(&run, mode);
                            times[mode] += elapsed;
                            compared += checks;
                        }
                    }
                    if repeat > 0 {
                        for (out, value) in samples.iter_mut().zip(times) {
                            out.push(value);
                        }
                    }
                }
                let names = [
                    "traversal",
                    "cached_coefficients",
                    "sampled_coefficients",
                    "packed_history",
                    "compact_history",
                    "packed_fields",
                    "segmented_fields",
                    "full_gather",
                ];
                let mut stats = serde_json::Map::new();
                for (name, values) in names.into_iter().zip(&samples) {
                    stats.insert(name.into(), summary(values));
                }
                println!(
                    "ATTRIBUTED_STAGING {}",
                    serde_json::json!({"grid":n,"extent":n/2,"repeats":5,"warmup_repeats":1,"rotated_component_order":true,"stats":stats,"samples":samples,"compared_values":compared,"numeric_payload_bound_bytes":peak,"preallocation_payload_bound_bytes":preflight_bound,"gpu_accessed":false,"yee_evolution_executed":false,"clock_unchanged":run.transport.completed_steps()==1,"timings_not_additive":true,"warning":"Each independent pass shares coordinate traversal, matching and verification overhead and different cache behavior. Do not sum or naively subtract as an exact gather decomposition."})
                );
                continue;
            }
            let proof = TemporalTopology64::new(grid, extent, 1_000_000, 32_000_000).unwrap();
            let retained = DielectricYee64::required_state_bytes(grid, &profiles, 101).unwrap();
            let budget = TemporalBudget64 {
                total_bytes: 128 * 1024 * 1024,
                tile_bytes: 32 * 1024 * 1024,
                dependency_bytes: 1_000_000,
                max_updates: 5_000_000,
                max_dependency_visits: 32_000_000,
                external_bytes: 1024 * 1024 + retained,
            };
            let setup_seconds = setup.elapsed().as_secs_f64();
            let mut old = [Vec::new(), Vec::new(), Vec::new()];
            let mut new = [Vec::new(), Vec::new(), Vec::new()];
            let mut compared = 0u64;
            let mut peak = 0;
            for pair in 0..6 {
                assert!(entire.elapsed().as_secs_f64() < 25.);
                let first_scalar = pair % 2 == 0;
                let a = stage(&run, &source, extent, budget, &proof, first_scalar);
                let b = stage(&run, &source, extent, budget, &proof, !first_scalar);
                for f in [Field::Electric, Field::Magnetic] {
                    for i in 0..grid.count(f) {
                        let input = run.transport.field(f).get(i).unwrap().to_bits();
                        assert_eq!(a.field(f).get(i).unwrap().to_bits(), input);
                        assert_eq!(b.field(f).get(i).unwrap().to_bits(), input);
                        compared += 2;
                    }
                    for i in 0..2 * grid.count(f) {
                        let input = run.history(f).get(i).unwrap().to_bits();
                        assert_eq!(a.history(f).get(i).unwrap().to_bits(), input);
                        assert_eq!(b.history(f).get(i).unwrap().to_bits(), input);
                        compared += 2;
                    }
                }
                peak = peak
                    .max(a.receipt.admitted_peak_bytes)
                    .max(b.receipt.admitted_peak_bytes);
                if pair > 0 {
                    for (out, scalar) in [(&a, first_scalar), (&b, !first_scalar)] {
                        let dest = if scalar { &mut old } else { &mut new };
                        dest[0].push(out.receipt.gather_seconds);
                        dest[1].push(out.receipt.scatter_seconds);
                        dest[2].push(out.receipt.total_seconds);
                    }
                }
            }
            assert_eq!(run.transport.completed_steps(), 1);
            println!(
                "PAIRED_STAGING {}",
                serde_json::json!({"grid":n,"extent":n/2,"pairs":5,"warmup_pairs":1,"alternating_order":true,"setup_seconds":setup_seconds,"scalar_gather":summary(&old[0]),"bulk_gather":summary(&new[0]),"scalar_scatter":summary(&old[1]),"bulk_scatter":summary(&new[1]),"scalar_total":summary(&old[2]),"bulk_total":summary(&new[2]),"scalar_gather_share":old[0].iter().sum::<f64>()/old[2].iter().sum::<f64>(),"bulk_gather_share":new[0].iter().sum::<f64>()/new[2].iter().sum::<f64>(),"scalar_samples":old,"bulk_samples":new,"compared_values":compared,"admitted_peak_bytes_including_retained_pair":peak,"retained_other_endpoint_bytes":retained,"gpu_accessed":false,"yee_evolution_executed":false,"clock_unchanged":true,"metric_cpml_work_unchanged":true})
            );
        }
    }
}
