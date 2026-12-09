//! Bounded exact host staging for existing canonical FP64 device kernels.
//! Global ownership stays u64; the checked local Layout includes one-cell halos.
//! This module does not launch a GPU or commit a global half-step.
use crate::{
    Error, Layout,
    float64::{CellUpdate, Coefficients, update_e_cell, update_h_cell},
    tiled_grid::{Field, GlobalYee64, TilePlan64},
    yee_transport64::DielectricYee64,
};
#[cfg(test)]
std::thread_local! { pub(crate) static SCALAR_STAGING_TEST:std::cell::Cell<bool>=const {std::cell::Cell::new(false)}; }
#[cfg(test)]
std::thread_local! {pub(crate) static CPML_ROWS_TEST:std::cell::Cell<Option<bool>>=const {std::cell::Cell::new(None)};}
#[inline]
pub(crate) fn bulk_fields_enabled() -> bool {
    #[cfg(test)]
    {
        !SCALAR_STAGING_TEST.with(|v| v.get())
    }
    #[cfg(not(test))]
    {
        true
    }
}
// Coefficients only. Construction is restricted to the host qualification owner.
struct PreviousCoefficients {
    grid: GlobalYee64,
    origin: [u64; 3],
    ie: Vec<f64>,
    ca: Vec<f64>,
    cb: Vec<f64>,
    sh: Vec<f64>,
}
impl PreviousCoefficients {
    fn index(&self, f: Field, c: usize, q: [u64; 3]) -> Option<usize> {
        let local = [
            q[0].checked_sub(self.origin[0])?,
            q[1].checked_sub(self.origin[1])?,
            q[2].checked_sub(self.origin[2])?,
        ];
        usize::try_from(self.grid.index(f, c, local)?).ok()
    }
    #[cfg(test)]
    fn bytes(&self) -> u64 {
        core::mem::size_of::<Self>() as u64
            + [&self.ie, &self.ca, &self.cb, &self.sh]
                .iter()
                .map(|v| v.capacity() as u64 * 8)
                .sum::<u64>()
    }
}
/// Host-only qualification: immutable borrow binds geometry, dt and input generation.
#[cfg(test)]
pub(crate) struct PreviousTileGather<'a, 'b> {
    run: &'a DielectricYee64<'b>,
    previous: Option<PreviousCoefficients>,
    pub hits: u64,
    pub attempts: u64,
}
#[cfg(test)]
impl<'a, 'b> PreviousTileGather<'a, 'b> {
    pub fn new(run: &'a DielectricYee64<'b>) -> Self {
        Self {
            run,
            previous: None,
            hits: 0,
            attempts: 0,
        }
    }
    pub fn retained_bytes(&self) -> u64 {
        core::mem::size_of::<Self>() as u64
            + self
                .previous
                .as_ref()
                .map_or(0, PreviousCoefficients::bytes)
    }
    pub fn gather(
        &self,
        plan: TilePlan64,
        tile: u64,
        budget: u64,
    ) -> Result<StreamedTile64, Error> {
        let available = budget
            .checked_sub(self.retained_bytes())
            .ok_or(Error::Shape)?;
        StreamedTile64::gather_impl(
            self.run,
            plan,
            tile,
            Field::Electric,
            available,
            false,
            5,
            self.previous.as_ref(),
        )
    }
    pub fn retain(&mut self, packet: StreamedTile64) -> Result<(), Error> {
        if !packet.is_current_for(self.run) || packet.dt.to_bits() != self.run.dt_s().to_bits() {
            return Err(Error::InvalidGrid);
        }
        // Drop the old vectors before moving the new ones; never clone payloads.
        self.previous = None;
        self.hits += packet.cache_hits;
        self.attempts += packet.ie.len() as u64 + packet.sh.len() as u64;
        self.previous = Some(PreviousCoefficients {
            grid: GlobalYee64::new(core::array::from_fn(|a| packet.layout.v[a] as u64))?,
            origin: packet.origin,
            ie: packet.ie,
            ca: packet.ca,
            cb: packet.cb,
            sh: packet.sh,
        });
        Ok(())
    }
}
pub struct StreamedTile64 {
    layout: Layout,
    origin: [u64; 3],
    field: Field,
    token: (u64, u64, (u64, u64)),
    dt: f64,
    widths: Vec<f64>,
    sh: Vec<f64>,
    ie: Vec<f64>,
    ca: Vec<f64>,
    cb: Vec<f64>,
    profiles: Vec<f64>,
    pec: Vec<u8>,
    e: Vec<f64>,
    h: Vec<f64>,
    he: Vec<f64>,
    hh: Vec<f64>,
    owned: Vec<(u64, usize)>,
    bytes: u64,
    #[cfg(test)]
    cache_hits: u64,
}
fn zeros(n: usize) -> Result<Vec<f64>, Error> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| Error::Shape)?;
    v.resize(n, 0.);
    Ok(v)
}
impl StreamedTile64 {
    pub fn gather(
        run: &DielectricYee64<'_>,
        plan: TilePlan64,
        tile: u64,
        field: Field,
        budget: u64,
    ) -> Result<Self, Error> {
        Self::gather_impl(run, plan, tile, field, budget, false, 1, None)
    }
    pub(crate) fn gather_in_progress(
        run: &DielectricYee64<'_>,
        plan: TilePlan64,
        tile: u64,
        field: Field,
        budget: u64,
    ) -> Result<Self, Error> {
        Self::gather_impl(run, plan, tile, field, budget, true, 1, None)
    }
    #[cfg(feature = "canonical-cuda")]
    pub(crate) fn replace_temporal_endpoint(
        &mut self,
        out: metaclaw_cuda_driver::temporal::TemporalOutput64,
    ) -> Result<(), Error> {
        if out.electric.len() != self.e.len()
            || out.magnetic.len() != self.h.len()
            || out.electric_history.len() != self.he.len()
            || out.magnetic_history.len() != self.hh.len()
            || [
                &out.electric,
                &out.magnetic,
                &out.electric_history,
                &out.magnetic_history,
            ]
            .iter()
            .any(|v| v.iter().any(|x| !x.is_finite()))
        {
            return Err(Error::Shape);
        }
        self.token.0 = 0;
        self.e = out.electric;
        self.h = out.magnetic;
        self.he = out.electric_history;
        self.hh = out.magnetic_history;
        Ok(())
    }
    pub(crate) fn gather_temporal(
        run: &DielectricYee64<'_>,
        plan: TilePlan64,
        tile: u64,
        budget: u64,
    ) -> Result<Self, Error> {
        Self::gather_impl(run, plan, tile, Field::Electric, budget, false, 5, None)
    }
    #[allow(clippy::too_many_arguments)]
    fn gather_impl(
        run: &DielectricYee64<'_>,
        plan: TilePlan64,
        tile: u64,
        field: Field,
        budget: u64,
        in_progress: bool,
        padding: u64,
        previous: Option<&PreviousCoefficients>,
    ) -> Result<Self, Error> {
        let global = run.sampler().layout();
        if plan.grid() != global || (run.transport.is_poisoned() && !in_progress) {
            return Err(Error::InvalidGrid);
        }
        let primary = plan.tile(tile).ok_or(Error::InvalidIndex)?.cells;
        let origin = primary.start.map(|x| x.saturating_sub(padding));
        let end = core::array::from_fn::<_, 3, _>(|a| {
            primary.end[a]
                .saturating_add(padding)
                .min(global.cells()[a])
        });
        let dims = core::array::from_fn::<_, 3, _>(|a| end[a] - origin[a]);
        let local = GlobalYee64::new(dims)?;
        let layout = Layout::new(dims.map(|x| x as usize))?;
        let ne = layout.count(true);
        let nh = layout.count(false);
        let nw = dims.iter().sum::<u64>() as usize;
        let np = 3 * layout.profile_rows();
        let mut count = 0u64;
        for c in 0..3 {
            count = count
                .checked_add(
                    plan.owned(tile, field, c)
                        .ok_or(Error::InvalidIndex)?
                        .count()?,
                )
                .ok_or(Error::Overflow)?;
        }
        let required = (ne as u64)
            .checked_mul(49)
            .and_then(|v| v.checked_add(nh as u64 * 32))
            .and_then(|v| v.checked_add((nw + np) as u64 * 8))
            .and_then(|v| v.checked_add(count * 48))
            .and_then(|v| v.checked_add(core::mem::size_of::<Self>() as u64))
            .ok_or(Error::Overflow)?;
        if required > budget {
            return Err(Error::Shape);
        }
        let mut pec = Vec::new();
        pec.try_reserve_exact(ne).map_err(|_| Error::Shape)?;
        pec.resize(ne, 0);
        let mut owned = Vec::new();
        owned
            .try_reserve_exact(usize::try_from(count).map_err(|_| Error::Overflow)?)
            .map_err(|_| Error::Shape)?;
        let mut out = Self {
            layout,
            origin,
            field,
            token: run.state_token(),
            dt: run.dt_s(),
            widths: zeros(nw)?,
            sh: zeros(nh)?,
            ie: zeros(ne)?,
            ca: zeros(ne)?,
            cb: zeros(ne)?,
            profiles: zeros(np)?,
            pec,
            e: zeros(ne)?,
            h: zeros(nh)?,
            he: zeros(2 * ne)?,
            hh: zeros(2 * nh)?,
            owned,
            bytes: 0,
            #[cfg(test)]
            cache_hits: 0,
        };
        out.bytes = core::mem::size_of::<Self>() as u64
            + out.pec.capacity() as u64
            + out.owned.capacity() as u64 * 16
            + count * 32;
        for v in [
            &out.widths,
            &out.sh,
            &out.ie,
            &out.ca,
            &out.cb,
            &out.profiles,
            &out.e,
            &out.h,
            &out.he,
            &out.hh,
        ] {
            out.bytes = out
                .bytes
                .checked_add(v.capacity() as u64 * 8)
                .ok_or(Error::Overflow)?;
        }
        if out.bytes > budget {
            return Err(Error::Shape);
        }
        let axes = run.sampler().axes();
        let mut wi = 0;
        for a in 0..3 {
            for q in origin[a]..end[a] {
                out.widths[wi] = axes[a][q as usize + 1] - axes[a][q as usize];
                wi += 1;
            }
            for electric in [true, false] {
                let limit = dims[a] + u64::from(electric);
                for q in 0..limit {
                    let profile = if electric {
                        run.profiles().electric[a][(origin[a] + q) as usize]
                    } else {
                        run.profiles().magnetic[a][(origin[a] + q) as usize]
                    };
                    let row = layout.profile_row(a, q as usize, electric);
                    out.profiles[3 * row..3 * row + 3].copy_from_slice(&profile);
                }
            }
        }
        let bulk_fields = bulk_fields_enabled();
        #[cfg(test)]
        let history_rows = CPML_ROWS_TEST.with(|v| v.get()).unwrap_or(padding == 5);
        #[cfg(not(test))]
        let history_rows = padding == 5;
        for f in [Field::Electric, Field::Magnetic] {
            let mut i = 0u64;
            for c in 0..3 {
                let bounds = local.bounds(f, c).ok_or(Error::InvalidIndex)?;
                let owned = if f == field {
                    Some(plan.owned(tile, field, c).ok_or(Error::InvalidIndex)?)
                } else {
                    None
                };
                for x in bounds.start[0]..bounds.end[0] {
                    for y in bounds.start[1]..bounds.end[1] {
                        let start = [x + origin[0], y + origin[1], bounds.start[2] + origin[2]];
                        let base = global.index(f, c, start).ok_or(Error::InvalidIndex)?;
                        let row_length = bounds.end[2] - bounds.start[2];
                        let end_index = base.checked_add(row_length - 1).ok_or(Error::Overflow)?;
                        let end = [start[0], start[1], bounds.end[2] - 1 + origin[2]];
                        if global.index(f, c, end) != Some(end_index) {
                            return Err(Error::InvalidIndex);
                        }
                        if bulk_fields {
                            let begin = usize::try_from(i).map_err(|_| Error::Overflow)?;
                            let finish = begin
                                .checked_add(
                                    usize::try_from(row_length).map_err(|_| Error::Overflow)?,
                                )
                                .ok_or(Error::Overflow)?;
                            let values = if f == Field::Electric {
                                &mut out.e
                            } else {
                                &mut out.h
                            };
                            run.transport.field(f).copy_to_slice(
                                base,
                                values.get_mut(begin..finish).ok_or(Error::InvalidIndex)?,
                            )?;
                        }
                        if history_rows {
                            let hist = if f == Field::Electric {
                                &mut out.he
                            } else {
                                &mut out.hh
                            };
                            let count = if f == Field::Electric { ne } else { nh };
                            for term in 0..2 {
                                let lo = term * count + i as usize;
                                run.history(f).copy_z_row(
                                    c,
                                    term,
                                    start,
                                    &mut hist[lo..lo + row_length as usize],
                                )?;
                            }
                        }
                        for z in bounds.start[2]..bounds.end[2] {
                            let q = [start[0], start[1], z + origin[2]];
                            let gi = base + z - bounds.start[2];
                            #[cfg(test)]
                            let scalar_value = if bulk_fields {
                                0.
                            } else {
                                run.transport.field(f).get(gi)?
                            };
                            if f == Field::Electric {
                                let cached =
                                    previous.and_then(|p| p.index(f, c, q).map(|j| (p, j)));
                                if let Some((p, j)) = cached {
                                    out.ie[i as usize] = p.ie[j];
                                    out.ca[i as usize] = p.ca[j];
                                    out.cb[i as usize] = p.cb[j];
                                    #[cfg(test)]
                                    {
                                        out.cache_hits += 1;
                                    }
                                } else {
                                    let m = run.sampler().electric(c, q)?;
                                    out.ie[i as usize] = m.ie;
                                    out.ca[i as usize] =
                                        (1. - out.dt * m.loss / 2.) / (1. + out.dt * m.loss / 2.);
                                    out.cb[i as usize] = out.dt / (1. + out.dt * m.loss / 2.);
                                }
                                #[cfg(test)]
                                if !bulk_fields {
                                    out.e[i as usize] = scalar_value;
                                }
                                if !history_rows {
                                    for term in 0..2 {
                                        out.he[term * ne + i as usize] = run
                                            .history(f)
                                            .get(term as u64 * global.count(f) + gi)?;
                                    }
                                }
                            } else {
                                #[cfg(test)]
                                if !bulk_fields {
                                    out.h[i as usize] = scalar_value;
                                }
                                if let Some((p, j)) =
                                    previous.and_then(|p| p.index(f, c, q).map(|j| (p, j)))
                                {
                                    out.sh[i as usize] = p.sh[j];
                                    #[cfg(test)]
                                    {
                                        out.cache_hits += 1;
                                    }
                                } else {
                                    out.sh[i as usize] = run.sampler().magnetic(c, q)?;
                                }
                                if !history_rows {
                                    for term in 0..2 {
                                        out.hh[term * nh + i as usize] = run
                                            .history(f)
                                            .get(term as u64 * global.count(f) + gi)?;
                                    }
                                }
                            }
                            if owned.is_some_and(|bounds| bounds.contains(q)) {
                                out.owned.push((gi, i as usize));
                            }
                            i += 1;
                        }
                    }
                }
            }
            if i != local.count(f) {
                return Err(Error::Shape);
            }
        }
        if out.owned.len() as u64 != count {
            return Err(Error::Shape);
        }
        out.coefficients().validate(&layout)?;
        Ok(out)
    }
    #[cfg(test)]
    pub(crate) fn assert_packet_equal(&self, other: &Self) -> u64 {
        assert_eq!(self.layout, other.layout);
        assert_eq!(self.origin, other.origin);
        assert_eq!(self.owned, other.owned);
        assert_eq!(self.pec, other.pec);
        let mut count = 0;
        for (a, b) in [
            &self.widths,
            &self.sh,
            &self.ie,
            &self.ca,
            &self.cb,
            &self.profiles,
            &self.e,
            &self.h,
            &self.he,
            &self.hh,
        ]
        .into_iter()
        .zip([
            &other.widths,
            &other.sh,
            &other.ie,
            &other.ca,
            &other.cb,
            &other.profiles,
            &other.e,
            &other.h,
            &other.he,
            &other.hh,
        ]) {
            assert_eq!(a.len(), b.len());
            for (x, y) in a.iter().zip(b) {
                assert_eq!(x.to_bits(), y.to_bits());
                count += 1;
            }
        }
        count
    }
    pub fn coefficients(&self) -> Coefficients<'_> {
        Coefficients {
            widths: &self.widths,
            sh: &self.sh,
            ie: &self.ie,
            ca: &self.ca,
            cb: &self.cb,
            profiles: &self.profiles,
            pec: &self.pec,
        }
    }
    pub fn layout(&self) -> Layout {
        self.layout
    }
    pub fn origin(&self) -> [u64; 3] {
        self.origin
    }
    pub fn field(&self) -> Field {
        self.field
    }
    pub fn dt(&self) -> f64 {
        self.dt
    }
    pub fn fields(&self) -> (&[f64], &[f64]) {
        (&self.e, &self.h)
    }
    pub fn histories(&self) -> (&[f64], &[f64]) {
        (&self.he, &self.hh)
    }
    pub fn ownership(&self) -> &[(u64, usize)] {
        &self.owned
    }
    pub fn staging_and_result_bytes(&self) -> u64 {
        self.bytes
    }
    pub fn is_current_for(&self, run: &DielectricYee64<'_>) -> bool {
        run.state_token() == self.token && !run.transport.is_poisoned()
    }
    /// Canonical CPU oracle for the same single-stage device tile launch.
    pub fn evaluate_owned(&self) -> Result<Vec<(u64, CellUpdate)>, Error> {
        let mut result = Vec::new();
        result
            .try_reserve_exact(self.owned.len())
            .map_err(|_| Error::Shape)?;
        let c = self.coefficients();
        let ne = self.e.len();
        let nh = self.h.len();
        for &(global, i) in &self.owned {
            let v = if self.field == Field::Electric {
                update_e_cell(
                    i,
                    &self.layout,
                    &c,
                    &self.h,
                    self.e[i],
                    [self.he[i], self.he[ne + i]],
                )
            } else {
                update_h_cell(
                    i,
                    &self.layout,
                    self.dt,
                    &c,
                    &self.e,
                    self.h[i],
                    [self.hh[i], self.hh[nh + i]],
                )
            };
            if !v.value.is_finite() || v.history.iter().any(|v| !v.is_finite()) {
                return Err(Error::NonFinite);
            }
            result.push((global, v));
        }
        Ok(result)
    }
}
/// Numerical backend interface for source-certified streamed updates.
/// Returned results are untrusted until the global controller verifies them
/// bitwise against canonical CPU updates before scatter/certification.
/// Implementations must return canonical FP64 updates for the supplied immutable
/// packet only, with exactly its ordered ownership indices, and must fence all
/// device work before returning. No reduced model, stale result or partial result
/// may be returned as success. Device/resource admission is the backend's duty.
pub trait TileExecutor64 {
    fn execute(&mut self, packet: &StreamedTile64) -> Result<Vec<(u64, CellUpdate)>, Error>;
}
pub struct CpuTileExecutor64;
// Executes the validated canonical scalar kernels without asynchronous work.
impl TileExecutor64 for CpuTileExecutor64 {
    fn execute(&mut self, packet: &StreamedTile64) -> Result<Vec<(u64, CellUpdate)>, Error> {
        packet.evaluate_owned()
    }
}
impl StreamedTile64 {
    pub fn required_upper_bound(plan: TilePlan64, field: Field) -> Result<u64, Error> {
        let g = plan.grid();
        let first = plan.tile(0).ok_or(Error::InvalidGrid)?.cells;
        let dims =
            core::array::from_fn(|a| g.cells()[a].min(first.end[a] - first.start[a] + 2) as usize);
        let l = Layout::new(dims)?;
        let ne = l.count(true) as u64;
        let nh = l.count(false) as u64;
        ne.checked_mul(49)
            .and_then(|v| v.checked_add(nh * 32))
            .and_then(|v| {
                v.checked_add((dims.iter().sum::<usize>() + 3 * l.profile_rows()) as u64 * 8)
            })
            .and_then(|v| v.checked_add(l.count(field == Field::Electric) as u64 * 80))
            .and_then(|v| v.checked_add(core::mem::size_of::<Self>() as u64))
            .ok_or(Error::Overflow)
    }
}

impl StreamedTile64 {
    // Unqualified endpoint prototype only. No global commit or certificate.
    pub(crate) fn temporal_half_step(
        &mut self,
        field: Field,
        global: GlobalYee64,
        mut source: impl FnMut(u64) -> Result<Option<f64>, Error>,
    ) -> Result<(), Error> {
        let c = Coefficients {
            widths: &self.widths,
            sh: &self.sh,
            ie: &self.ie,
            ca: &self.ca,
            cb: &self.cb,
            profiles: &self.profiles,
            pec: &self.pec,
        };
        let ne = self.e.len();
        let nh = self.h.len();
        for i in 0..self.layout.count(field == Field::Electric) {
            if field == Field::Electric {
                let u = update_e_cell(
                    i,
                    &self.layout,
                    &c,
                    &self.h,
                    self.e[i],
                    [self.he[i], self.he[ne + i]],
                );
                if !u.value.is_finite() || u.history.iter().any(|v| !v.is_finite()) {
                    return Err(Error::NonFinite);
                }
                self.e[i] = u.value;
                self.he[i] = u.history[0];
                self.he[ne + i] = u.history[1];
            } else {
                let u = update_h_cell(
                    i,
                    &self.layout,
                    self.dt,
                    &c,
                    &self.e,
                    self.h[i],
                    [self.hh[i], self.hh[nh + i]],
                );
                if !u.value.is_finite() || u.history.iter().any(|v| !v.is_finite()) {
                    return Err(Error::NonFinite);
                }
                self.h[i] = u.value;
                self.hh[i] = u.history[0];
                self.hh[nh + i] = u.history[1];
            }
        }
        let local = GlobalYee64::new([
            self.layout.v[0] as u64,
            self.layout.v[1] as u64,
            self.layout.v[2] as u64,
        ])?;
        for i in 0..local.count(field) {
            let (c, q) = local.decode(field, i).ok_or(Error::InvalidIndex)?;
            let q = core::array::from_fn(|a| q[a] + self.origin[a]);
            let gi = global.index(field, c, q).ok_or(Error::InvalidIndex)?;
            if let Some(value) = source(gi)? {
                let target = if field == Field::Electric {
                    &mut self.e[i as usize]
                } else {
                    &mut self.h[i as usize]
                };
                *target += value;
                if !target.is_finite() {
                    return Err(Error::NonFinite);
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
impl StreamedTile64 {
    /// Independent component replay. Timings overlap traversal/verification and must not be summed.
    #[cfg(feature = "canonical-cuda")]
    pub(crate) fn profile_component_replay(
        &self,
        run: &DielectricYee64<'_>,
        mode: usize,
    ) -> (f64, u64) {
        assert!(mode < 7);
        let local = GlobalYee64::new([
            self.layout.v[0] as u64,
            self.layout.v[1] as u64,
            self.layout.v[2] as u64,
        ])
        .unwrap();
        let global = run.sampler().layout();
        let start = std::time::Instant::now();
        let mut checked = 0u64;
        for f in [Field::Electric, Field::Magnetic] {
            let mut i = 0usize;
            let (field, hist) = if f == Field::Electric {
                (&self.e, &self.he)
            } else {
                (&self.h, &self.hh)
            };
            for c in 0..3 {
                let bounds = local.bounds(f, c).unwrap();
                for x in bounds.start[0]..bounds.end[0] {
                    for y in bounds.start[1]..bounds.end[1] {
                        let row = [
                            x + self.origin[0],
                            y + self.origin[1],
                            bounds.start[2] + self.origin[2],
                        ];
                        let base = global.index(f, c, row).unwrap();
                        let end = [row[0], row[1], bounds.end[2] - 1 + self.origin[2]];
                        assert_eq!(
                            global.index(f, c, end),
                            Some(base + bounds.end[2] - bounds.start[2] - 1)
                        );
                        for z in bounds.start[2]..bounds.end[2] {
                            let q = [row[0], row[1], z + self.origin[2]];
                            let gi = base + z - bounds.start[2];
                            match mode {
                                0 => {
                                    std::hint::black_box((c, q, gi, i));
                                }
                                1 | 2 => {
                                    if f == Field::Electric {
                                        let expected = [self.ie[i], self.ca[i], self.cb[i]];
                                        let actual = if mode == 1 {
                                            std::hint::black_box(expected)
                                        } else {
                                            let m = run.sampler().electric(c, q).unwrap();
                                            [
                                                m.ie,
                                                (1. - self.dt * m.loss / 2.)
                                                    / (1. + self.dt * m.loss / 2.),
                                                self.dt / (1. + self.dt * m.loss / 2.),
                                            ]
                                        };
                                        for (a, b) in actual.into_iter().zip(expected) {
                                            assert_eq!(
                                                std::hint::black_box(a).to_bits(),
                                                b.to_bits()
                                            );
                                            checked += 1;
                                        }
                                    } else {
                                        let a = if mode == 1 {
                                            std::hint::black_box(self.sh[i])
                                        } else {
                                            run.sampler().magnetic(c, q).unwrap()
                                        };
                                        assert_eq!(
                                            std::hint::black_box(a).to_bits(),
                                            self.sh[i].to_bits()
                                        );
                                        checked += 1;
                                    }
                                }
                                3 | 4 => {
                                    for term in 0..2 {
                                        let expected = hist[term * field.len() + i];
                                        let actual = if mode == 3 {
                                            std::hint::black_box(expected)
                                        } else {
                                            run.history(f)
                                                .get(term as u64 * global.count(f) + gi)
                                                .unwrap()
                                        };
                                        assert_eq!(
                                            std::hint::black_box(actual).to_bits(),
                                            expected.to_bits()
                                        );
                                        checked += 1;
                                    }
                                }
                                5 | 6 => {
                                    let actual = if mode == 5 {
                                        std::hint::black_box(field[i])
                                    } else {
                                        run.transport.field(f).get(gi).unwrap()
                                    };
                                    assert_eq!(
                                        std::hint::black_box(actual).to_bits(),
                                        field[i].to_bits()
                                    );
                                    checked += 1;
                                }
                                _ => unreachable!(),
                            }
                            i += 1;
                        }
                    }
                }
            }
            assert_eq!(i, field.len());
        }
        (start.elapsed().as_secs_f64(), checked)
    }
}

#[cfg(test)]
mod previous_cache_tests {
    use super::*;
    use crate::physical::{
        CpmlSettings, HeightField, Material, boundary64::exterior_cpml,
        sampler64::PhysicalSampler64,
    };
    #[test]
    fn nonuniform_partial_lossy_packets_and_binding_refusals() {
        let axes: [Vec<f64>; 3] = core::array::from_fn(|a| {
            (0..=13)
                .map(|i| 0.0003 * (i as f64 + 0.001 * (a + 1) as f64 * (i * i) as f64))
                .collect()
        });
        let materials = vec![Material {
            id: "anisotropic".into(),
            epsilon_r: [2.7, 2.8, 2.9],
            mu_r: [1.; 3],
            sigma_s_m: 0.1,
        }];
        let heights = vec![HeightField {
            id: "steps".into(),
            material: 0,
            origin_m: [0.001; 3],
            pitch_m: [0.0003; 2],
            shape: [2, 2],
            heights_m: vec![0.0002, 0.0004, 0.0005, 0.0003],
        }];
        let dt = 0.2e-12;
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
        let make = |dt| {
            DielectricYee64::new(
                PhysicalSampler64::new(&axes, &materials, &[], &heights, true).unwrap(),
                &axes,
                &profiles,
                dt,
                [5, 6, 7],
                7,
                32 * 1024 * 1024,
                1024 * 1024,
            )
            .unwrap()
        };
        let run = make(dt);
        let foreign = make(dt / 2.);
        let plan = TilePlan64::new(run.sampler().layout(), [5, 6, 7]).unwrap();
        let mut cache = PreviousTileGather::new(&run);
        assert!(cache.gather(plan, 0, 0).is_err());
        for tile in 0..plan.count() {
            let packet = cache.gather(plan, tile, 8 * 1024 * 1024).unwrap();
            CPML_ROWS_TEST.with(|v| v.set(Some(false)));
            let plain = StreamedTile64::gather_temporal(&run, plan, tile, 8 * 1024 * 1024).unwrap();
            assert!(packet.assert_packet_equal(&plain) > 0);
            CPML_ROWS_TEST.with(|v| v.set(Some(true)));
            let rows = StreamedTile64::gather_temporal(&run, plan, tile, 8 * 1024 * 1024);
            CPML_ROWS_TEST.with(|v| v.set(None));
            assert!(rows.unwrap().assert_packet_equal(&plain) > 0);
            cache.retain(packet).unwrap();
        }
        assert!(cache.hits > 0 && cache.hits < cache.attempts);
        let before = (cache.hits, cache.attempts, cache.retained_bytes());
        assert!(
            cache
                .retain(
                    StreamedTile64::gather_temporal(&foreign, plan, 0, 8 * 1024 * 1024).unwrap()
                )
                .is_err()
        );
        assert_eq!(before, (cache.hits, cache.attempts, cache.retained_bytes()));
        assert!(cache.gather(plan, 0, cache.retained_bytes()).is_err());
        assert_eq!(before, (cache.hits, cache.attempts, cache.retained_bytes()));
        drop(cache);
        assert_eq!(PreviousTileGather::new(&run).hits, 0);
    }
}

