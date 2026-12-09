use super::*;
use metaclaw_harp::float64::executor::Terminal;
use metaclaw_harp_device::float64::{LocalView, PhysicsView, StepView, YeeView};
use metaclaw_harp_device::dispersive::DispersionView64;
pub(super) fn invalid(s: impl Into<String>) -> ApiError {
    ApiError::new(ErrorCode::InvalidInput, s)
}
/// Extents of the optional Direct physics bound by [`Mode::Physical`].
#[derive(Clone, Copy)]
struct Extent {
    physical: bool,
    nc: usize,
    nk: usize,
    uniform: bool,
    np: usize,
    nz: usize,
    nm: usize,
}
impl Extent {
    fn of(mode: &Mode<'_>) -> Self {
        let c = mode.config();
        let p = mode.physics();
        let (uniform, nz) = match p.terminal {
            Terminal::Uniform(m) => (true, m.zero_indices.len()),
            _ => (false, 0),
        };
        Self {
            physical: matches!(mode, Mode::Physical(..) | Mode::Dispersive(..)),
            nc: p.copper.map_or(0, |s| s.indices.len()),
            nk: p.copper.map_or(0, |s| s.alpha.len()),
            uniform,
            np: if uniform { c.indices.len() } else { 0 },
            nz,
            nm: p.surface.map_or(0, |s| s.indices.len()),
        }
    }
    /// Exact allocation terms in builder order, after overflow checks.
    fn terms(&self, steps: usize, nf: usize) -> Result<Vec<(usize, usize)>, ApiError> {
        if !self.physical {
            return Ok(vec![]);
        }
        let mul = |a: usize, b: usize| {
            a.checked_mul(b)
                .ok_or_else(|| invalid("FP64 physics count overflow"))
        };
        let states = mul(self.nc, self.nk)?;
        let lanes = if self.uniform { 256 } else { 0 };
        let phase = if self.nm > 0 { mul(steps, nf)? } else { 0 };
        let monitors = mul(self.nm, nf)?;
        Ok(vec![
            (self.nc, 8),
            (self.nk, 8),
            (self.nk, 8),
            (states, 8),
            (states, 8),
            (self.nc, 8),
            (self.np, 8),
            (self.nz, 8),
            (self.np, 8),
            (self.nz, 8),
            (lanes, 8),
            (self.nm, 8),
            (self.nm, 1),
            (self.nm, 8),
            (phase, 16),
            (phase, 16),
            (monitors, 16),
            (1, std::mem::size_of::<PhysicsView>()),
        ])
    }
    /// Nonempty dynamic physics buffers, each with one finite descriptor.
    fn finite(&self, nf: usize) -> usize {
        if !self.physical {
            return 0;
        }
        [
            self.nc * self.nk,
            self.nc,
            self.np,
            self.nz,
            usize::from(self.uniform),
            self.nm * nf,
        ]
        .iter()
        .filter(|&&n| n > 0)
        .count()
    }
}
fn f64s(v: &[f64]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_ne_bytes()).collect()
}
fn words(v: &[u64]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_ne_bytes()).collect()
}
fn ids(v: &[usize]) -> Vec<u8> {
    v.iter().flat_map(|x| (*x as u64).to_ne_bytes()).collect()
}
fn decode(v: Vec<u8>) -> Vec<f64> {
    v.as_chunks::<8>()
        .0
        .iter()
        .map(|x| f64::from_ne_bytes(*x))
        .collect()
}
fn complex(v: Vec<u8>) -> Vec<Complex64> {
    decode(v)
        .as_chunks::<2>()
        .0
        .iter()
        .map(|x| Complex64 { re: x[0], im: x[1] })
        .collect()
}

/// CPU/Python-host canonical clock: form time before multiplying by -tau*f.
/// Device stages consume these host-computed values without any trigonometry.
fn canonical_phase_angle(frequency: f64, step: usize, offset: f64, dt: f64) -> f64 {
    (-std::f64::consts::TAU * frequency) * ((step as f64 + offset) * dt)
}

pub(super) fn admit(mode: &Mode<'_>, cap: usize) -> Result<(), ApiError> {
    let c = mode.config();
    let physics = mode.physics();
    crate::harp::dispersive::validate_lumped_combination(
        mode.dispersion().is_some_and(|d| !d.indices.is_empty()),
        !physics.lumped_elements.is_empty())?;
    physics
        .validate(&c)
        .map_err(|e| invalid(format!("FP64 config {e:?}")))?;
    if let Some(d) = mode.dispersion() {
        crate::harp::dispersive::validate_support(d, &c.layout, c.coefficients.pec,
            c.coefficients.profiles, physics.copper.is_some())?;
        if d.indices.len() > u32::MAX as usize {
            return Err(invalid("FP64 dispersive count exceeds CUDA launch limit"));
        }
    }
    if let Terminal::Distributed(_) = physics.terminal {
        return Err(invalid(
            "FP64 GPU route does not bind the distributed_edges terminal",
        ));
    }
    if cap == 0 || std::mem::size_of::<usize>() != 8 || !cfg!(target_endian = "little") {
        return Err(invalid("FP64 device ABI/allocation cap"));
    }
    if c.observer.is_some_and(|o| o.frequencies != c.frequencies) {
        return Err(invalid("FP64 GPU observer frequency roster differs"));
    }
    if c.pulse.len() > (1u64 << 53) as usize {
        return Err(invalid("FP64 step counter precision"));
    }
    if let Mode::LocalResponse(p, m) = mode
        && !m.belongs_to(p.operator())
    {
        return Err(invalid("FP64 maps belong to another operator"));
    }
    // Overflow checks precede the context and temporary phase allocation.
    let phase = c
        .pulse
        .len()
        .checked_mul(c.frequencies.len())
        .and_then(|v| v.checked_mul(16))
        .ok_or_else(|| invalid("FP64 phase overflow"))?;
    if phase > cap
        || c.workspace_bytes()
            .map_err(|e| invalid(format!("FP64 size {e:?}")))?
            > cap
    {
        return Err(invalid("FP64 allocation cap too small"));
    }
    if allocation_bytes(mode)? > cap {
        return Err(invalid("complete FP64 allocation roster exceeds cap"));
    }
    let x = Extent::of(mode);
    for count in [
        c.layout.count(true),
        c.layout.count(false),
        c.frequencies.len(),
        c.observer
            .map_or(0, |o| o.magnetic.len())
            .checked_mul(c.frequencies.len())
            .ok_or_else(|| invalid("observer count overflow"))?,
        x.nc.saturating_mul(x.nk),
        x.nm.saturating_mul(c.frequencies.len()),
        x.np,
        x.nz,
    ] {
        if count > u32::MAX as usize {
            return Err(invalid("FP64 kernel count exceeds uint32"));
        }
    }
    Ok(())
}
pub(super) fn allocation_bytes(mode: &Mode<'_>) -> Result<usize, ApiError> {
    let c = mode.config();
    crate::harp::dispersive::validate_lumped_combination(
        mode.dispersion().is_some_and(|d| !d.indices.is_empty()),
        !mode.physics().lumped_elements.is_empty())?;
    mode.physics()
        .validate(&c)
        .map_err(|e| invalid(format!("FP64 config {e:?}")))?;
    if let Some(d) = mode.dispersion() {
        crate::harp::dispersive::validate_support(d, &c.layout, c.coefficients.pec,
            c.coefficients.profiles, mode.physics().copper.is_some())?;
    }
    let (ne, nh, nf, steps) = (
        c.layout.count(true),
        c.layout.count(false),
        c.frequencies.len(),
        c.pulse.len(),
    );
    let no = c.observer.map_or(0, |o| o.magnetic.len());
    let phase = steps
        .checked_mul(nf)
        .ok_or_else(|| invalid("phase count overflow"))?;
    let mut terms = vec![
        (31, 4),
        (c.coefficients.widths.len(), 8),
        (nh, 8),
        (ne, 8),
        (ne, 8),
        (ne, 8),
        (c.coefficients.profiles.len(), 8),
        (ne, 1),
        (ne, 8),
        (nh, 8),
        (ne, 16),
        (nh, 16),
        (1, std::mem::size_of::<YeeView>()),
        (c.indices.len(), 8),
        (c.g.len(), 8),
        (steps, 8),
        (5, 8),
        (nf, 48),
        (steps, 24),
        (
            no.checked_mul(nf)
                .ok_or_else(|| invalid("observer count overflow"))?,
            16,
        ),
        (no, 8),
        (phase, 16),
        (1, std::mem::size_of::<StepView>()),
        (1, 4),
    ];
    if let Some(o) = c.observer {
        terms.extend([
            (o.offsets.len(), 8),
            (o.indices.len(), 8),
            (o.coefficients.len(), 8),
            (o.magnetic.len(), 1),
        ]);
    } else {
        terms.extend([(0, 1); 4]);
    }
    if no > 0 {
        terms.extend([(phase, 16); 2]);
    }
    let x = Extent::of(mode);
    terms.extend(x.terms(steps, nf)?);
    let mut finite = 7 + usize::from(no > 0) + x.finite(nf);
    if let Some(d) = mode.dispersion() {
        terms.extend([
            (d.indices.len(), 8), (d.offsets.len(), 8),
            (d.a.len(), 8), (d.b.len(), 8), (d.inverse_denominator.len(), 8),
            (d.a.len(), 8), (d.indices.len(), 8),
            (1, core::mem::size_of::<DispersionView64>()),
        ]);
        finite += 2;
    }
    let elements = mode.physics().lumped_elements;
    if !elements.is_empty() {
        let edges = elements.iter().try_fold(0usize, |n, e| n.checked_add(e.indices.len()))
            .ok_or_else(|| invalid("lumped edge count overflow"))?;
        let spectra = elements.len().checked_mul(nf).ok_or_else(|| invalid("lumped DFT overflow"))?;
        terms.extend([(elements.len() + 1, 8), (edges, 8), (edges, 8), (edges, 8),
            (elements.len(), 64), (elements.len(), 16), (elements.len(), 16), (elements.len(), 8),
            (spectra, 64), (elements.len(), 32),
            (1, std::mem::size_of::<metaclaw_harp_device::lumped::View>())]);
        finite += 4;
    }
    if let Mode::Hybrid(p) | Mode::LocalResponse(p, _) = mode {
        let n = p.electric_indices().len();
        let h = p.magnetic_indices().len();
        let r = if let Mode::LocalResponse(_, m) = mode {
            m.rank()
        } else {
            n
        };
        terms.extend([
            (n, 8),
            (h, 8),
            (n * h, 8),
            (n, 8),
            (r * r, 8),
            (r * h, 8),
            (r, 8),
            (n * r, 8),
            (n, 8),
            (h, 8),
            (r, 8),
            (r, 8),
            (n, 8),
            (1, std::mem::size_of::<LocalView>()),
        ]);
        finite += 5;
    }
    terms.push((finite, 32));
    terms.into_iter().try_fold(0usize, |sum, (n, width)| {
        sum.checked_add(
            n.checked_mul(width)
                .ok_or_else(|| invalid("allocation overflow"))?
                .max(1),
        )
        .ok_or_else(|| invalid("allocation overflow"))
    })
}
struct Builder<'a> {
    arena: &'a mut KernelArena,
    used: usize,
    cap: usize,
}
impl Builder<'_> {
    fn put(&mut self, bytes: &[u8]) -> Result<usize, ApiError> {
        let n = self
            .used
            .checked_add(bytes.len().max(1))
            .ok_or_else(|| invalid("device size overflow"))?;
        if n > self.cap {
            return Err(invalid("FP64 device allocation cap exceeded"));
        }
        let id = self.arena.upload(bytes)?;
        self.used = n;
        Ok(id)
    }
    fn ptr(&self, id: usize) -> Result<u64, ApiError> {
        self.arena.pointer(id)
    }
    fn zeros(&mut self, n: usize) -> Result<usize, ApiError> {
        if n > self.cap.saturating_sub(self.used) {
            return Err(invalid("FP64 zero allocation cap"));
        }
        self.put(&vec![0; n])
    }
    fn phase(&mut self, c: Config<'_>, offset: f64) -> Result<usize, ApiError> {
        let bytes = c.pulse.len() * c.frequencies.len() * 16;
        if bytes > self.cap.saturating_sub(self.used) {
            return Err(invalid("FP64 phase allocation cap"));
        }
        let mut data = Vec::with_capacity(c.pulse.len() * c.frequencies.len() * 16);
        for n in 0..c.pulse.len() {
            for &f in c.frequencies {
                // The shared CPU executor is the canonical phase owner for
                // both port and field observations, including the clock order.
                let a = canonical_phase_angle(f, n, offset, c.dt);
                if !a.is_finite() {
                    return Err(invalid("nonfinite FP64 observer phase"));
                }
                // Separate calls and phase*dt order match the CPU owner.
                data.extend((a.cos() * c.dt).to_ne_bytes());
                data.extend((a.sin() * c.dt).to_ne_bytes());
            }
        }
        self.put(&data)
    }
    /// Unscaled CPU-canonical monitor phase; device accumulation retains
    /// `(value * phase) * dt`, exactly as the CPU power monitor does.
    fn surface_phase(&mut self, c: Config<'_>, offset: f64) -> Result<usize, ApiError> {
        let bytes = c.pulse.len() * c.frequencies.len() * 16;
        if bytes > self.cap.saturating_sub(self.used) {
            return Err(invalid("FP64 surface phase allocation cap"));
        }
        let mut data = Vec::with_capacity(bytes);
        for n in 0..c.pulse.len() {
            for &f in c.frequencies {
                let a = canonical_phase_angle(f, n, offset, c.dt);
                if !a.is_finite() {
                    return Err(invalid("nonfinite FP64 surface phase"));
                }
                data.extend(a.cos().to_ne_bytes());
                data.extend(a.sin().to_ne_bytes());
            }
        }
        self.put(&data)
    }
}
pub(super) struct Buffers {
    pub bytes: usize,
    pub dynamic: Vec<usize>,
    pub finite_flag: usize,
    pub finite: Vec<(usize, usize)>,
    pub stages: Vec<(&'static str, usize, usize)>,
    ids: [usize; 9],
    z: Option<usize>,
    copper_state: Option<usize>,
    surface_dft: Option<usize>,
    lumped: Option<crate::harp::lumped::Allocation>,
}
type RawOutputs = (
    [f64; 5],
    Vec<Complex64>,
    Vec<[f64; 3]>,
    Vec<Complex64>,
    Vec<u64>,
);
impl Buffers {
    pub(super) fn device_id(&self, slot: usize) -> usize {
        self.ids[slot]
    }
    pub(super) fn field_ids(&self) -> [usize; 4] {
        self.ids[..4].try_into().expect("four field buffers")
    }
    pub fn new(arena: &mut KernelArena, mode: &Mode<'_>, cap: usize) -> Result<Self, ApiError> {
        let c = mode.config();
        let ne = c.layout.count(true);
        let nh = c.layout.count(false);
        let nf = c.frequencies.len();
        let no = c.observer.map_or(0, |o| o.magnetic.len());
        let local = matches!(mode, Mode::Hybrid(_) | Mode::LocalResponse(..));
        let mut b = Builder {
            arena,
            used: 0,
            cap,
        };
        let mut dynamic = vec![];
        let mut array = [0; 9];
        let mut y = vec![];
        let l = b.put(
            &c.layout
                .v
                .iter()
                .flat_map(|x| x.to_ne_bytes())
                .collect::<Vec<_>>(),
        )?;
        y.push(b.ptr(l)?);
        for v in [
            c.coefficients.widths,
            c.coefficients.sh,
            c.coefficients.ie,
            c.coefficients.ca,
            c.coefficients.cb,
            c.coefficients.profiles,
        ] {
            let i = b.put(&f64s(v))?;
            y.push(b.ptr(i)?);
        }
        let p = b.put(c.coefficients.pec)?;
        y.push(b.ptr(p)?);
        for (i, n) in [ne, nh, 2 * ne, 2 * nh].into_iter().enumerate() {
            let id = b.zeros(8 * n)?;
            array[i] = id;
            dynamic.push(id);
            y.push(b.ptr(id)?);
        }
        y.push(c.dt.to_bits());
        if y.len() * 8 != std::mem::size_of::<YeeView>() {
            return Err(invalid("YeeView ABI"));
        }
        let yee = b.put(&words(&y))?;
        let indices = b.put(&ids(c.indices))?;
        let g = b.put(&f64s(c.g))?;
        let pulse = b.put(&f64s(c.pulse))?;
        for (i, n) in [
            (4, 40),
            (5, 48 * nf),
            (6, 24 * c.pulse.len()),
            (7, 16 * no * nf),
            (8, 8 * no),
        ] {
            array[i] = b.zeros(n)?;
            dynamic.push(array[i]);
        }
        let port_phase = b.phase(c, if local { 0. } else { 0.5 })?;
        let (ephase, hphase) = if no > 0 {
            let e = b.phase(c, 1.)?;
            let h = b.phase(c, 0.5)?;
            (e, h)
        } else {
            (port_phase, port_phase)
        };
        let (offsets, oi, oc, om) = if let Some(o) = c.observer {
            (
                b.put(&ids(o.offsets))?,
                b.put(&ids(o.indices))?,
                b.put(&f64s(o.coefficients))?,
                b.put(&o.magnetic.iter().map(|v| u8::from(*v)).collect::<Vec<_>>())?,
            )
        } else {
            (b.put(&[])?, b.put(&[])?, b.put(&[])?, b.put(&[])?)
        };
        let s = [
            b.ptr(yee)?,
            b.ptr(indices)?,
            b.ptr(g)?,
            c.indices.len() as u64,
            b.ptr(pulse)?,
            c.pulse.len() as u64,
            c.resistance.to_bits(),
            b.ptr(array[4])?,
            nf as u64,
            b.ptr(port_phase)?,
            b.ptr(ephase)?,
            b.ptr(hphase)?,
            b.ptr(array[5])?,
            b.ptr(array[6])?,
            no as u64,
            b.ptr(offsets)?,
            b.ptr(oi)?,
            b.ptr(oc)?,
            b.ptr(om)?,
            b.ptr(array[7])?,
            b.ptr(array[8])?,
        ];
        if s.len() * 8 != std::mem::size_of::<StepView>() {
            return Err(invalid("StepView ABI"));
        }
        let step = b.put(&words(&s))?;
        let x = Extent::of(mode);
        let mut copper_state = None;
        let mut surface_dft = None;
        let physics = if x.physical {
            let p = mode.physics();
            let cu = p.copper;
            let ci = b.put(&ids(cu.map_or(&[], |s| s.indices)))?;
            let alpha = b.put(&f64s(cu.map_or(&[], |s| s.alpha)))?;
            let beta = b.put(&f64s(cu.map_or(&[], |s| s.beta)))?;
            let coupling = b.put(&f64s(cu.map_or(&[], |s| s.coupling)))?;
            let state = b.zeros(8 * x.nc * x.nk)?;
            let old_copper = b.zeros(8 * x.nc)?;
            let (u, metric, zero): (&[f64], f64, &[usize]) = match p.terminal {
                Terminal::Uniform(m) => (m.u, m.metric, m.zero_indices),
                _ => (&[], 0., &[]),
            };
            let port_u = b.put(&f64s(u))?;
            let zi = b.put(&ids(zero))?;
            let old_port = b.zeros(8 * x.np)?;
            let old_zero = b.zeros(8 * x.nz)?;
            let partial = b.zeros(if x.uniform { 8 * 256 } else { 0 })?;
            let sm = p.surface;
            let si = b.put(&ids(sm.map_or(&[], |s| s.indices)))?;
            let magnetic: Vec<u8> = sm
                .map_or(&[][..], |s| s.magnetic)
                .iter()
                .map(|v| u8::from(*v))
                .collect();
            let smag = b.put(&magnetic)?;
            let scales = b.put(&f64s(sm.map_or(&[], |s| s.scales)))?;
            let (pe, ph) = if x.nm > 0 {
                (b.surface_phase(c, 1.)?, b.surface_phase(c, 0.5)?)
            } else {
                (b.put(&[])?, b.put(&[])?)
            };
            let sdft = b.zeros(16 * x.nm * nf)?;
            dynamic.extend([state, old_copper, old_port, old_zero, partial, sdft]);
            if x.nc * x.nk > 0 {
                copper_state = Some(state);
            }
            if x.nm > 0 {
                surface_dft = Some(sdft);
            }
            let kind = if x.uniform {
                metaclaw_harp_device::PORT_UNIFORM
            } else {
                metaclaw_harp_device::PORT_RANK_ONE
            };
            let w = [
                b.ptr(step)?,
                b.ptr(ci)?,
                b.ptr(alpha)?,
                b.ptr(beta)?,
                b.ptr(coupling)?,
                b.ptr(state)?,
                b.ptr(old_copper)?,
                x.nc as u64,
                x.nk as u64,
                kind as u64,
                b.ptr(port_u)?,
                metric.to_bits(),
                b.ptr(zi)?,
                x.nz as u64,
                b.ptr(old_port)?,
                b.ptr(old_zero)?,
                b.ptr(partial)?,
                b.ptr(si)?,
                b.ptr(smag)?,
                b.ptr(scales)?,
                b.ptr(pe)?,
                b.ptr(ph)?,
                b.ptr(sdft)?,
                x.nm as u64,
            ];
            if w.len() * 8 != std::mem::size_of::<PhysicsView>() {
                return Err(invalid("PhysicsView ABI"));
            }
            Some(b.put(&words(&w))?)
        } else {
            None
        };
        let mut lumped = None;
        let elements = mode.physics().lumped_elements;
        if !elements.is_empty() {
            if local { return Err(invalid("Lumped elements require the Direct CUDA route.")); }
            let mut words_l = vec![y[8]];
            for bytes in crate::harp::lumped::encode(elements) {
                let id = b.put(&bytes)?;
                words_l.push(b.ptr(id)?);
            }
            let mut state_ids = Vec::with_capacity(2);
            for size in [16 * elements.len(), 8 * elements.len()] {
                let id = b.zeros(size)?;
                state_ids.push(id);
                dynamic.push(id);
                words_l.push(b.ptr(id)?);
            }
            let dft = b.zeros(64 * elements.len() * nf)?;
            dynamic.push(dft);
            let sample = b.zeros(32 * elements.len())?;
            dynamic.push(sample);
            words_l.extend([b.ptr(dft)?, b.ptr(array[4])?, b.ptr(port_phase)?,
                elements.len() as u64, nf as u64, 1f64.to_bits(), b.ptr(sample)?]);
            if words_l.len() * 8 != std::mem::size_of::<metaclaw_harp_device::lumped::View>() {
                return Err(invalid("lumped FP64 descriptor ABI"));
            }
            let descriptor = b.put(&words(&words_l))?;
            lumped = Some(crate::harp::lumped::Allocation { descriptor, dft,
                state: state_ids[0], old_voltage: state_ids[1], count: elements.len(), frequencies: nf });
        }
        let mut z = None;
        let mut stages = vec![];
        if local {
            let (p, m, compact) = match mode {
                Mode::Hybrid(p) => (*p, None, false),
                Mode::LocalResponse(p, m) => (*p, Some(*m), true),
                _ => unreachable!(),
            };
            let n = p.electric_indices().len();
            let nhl = p.magnetic_indices().len();
            let identity: Vec<_> = if m.is_none() {
                (0..n * n).map(|k| f64::from(k / n == k % n)).collect()
            } else {
                vec![]
            };
            let full = if m.is_none() {
                Some(
                    p.project(&identity, n)
                        .map_err(|e| invalid(format!("full CUDA maps {e:?}")))?,
                )
            } else {
                None
            };
            let m = m.unwrap_or_else(|| full.as_ref().expect("full maps"));
            let r = m.rank();
            let mut w = vec![
                b.ptr(step)?,
                n as u64,
                nhl as u64,
                r as u64,
                u64::from(compact),
            ];
            for v in [p.electric_indices(), p.magnetic_indices()] {
                let id = b.put(&ids(v))?;
                w.push(b.ptr(id)?);
            }
            for v in [
                p.operator().curl(),
                p.operator().source_geometry(),
                m.old_map(),
                m.magnetic_map(),
                m.source_map(),
                m.basis(),
            ] {
                let id = b.put(&f64s(v))?;
                w.push(b.ptr(id)?);
            }
            for (j, n) in [n, nhl, r, r, n].into_iter().enumerate() {
                let id = b.zeros(n * 8)?;
                dynamic.push(id);
                w.push(b.ptr(id)?);
                if j == 2 && compact {
                    z = Some(id);
                }
            }
            if w.len() * 8 != std::mem::size_of::<LocalView>() {
                return Err(invalid("LocalView ABI"));
            }
            let local = b.put(&words(&w))?;
            stages.extend([
                ("harp_f64_local_snapshot", local, n.max(nhl)),
                ("harp_f64_h", yee, nh),
                ("harp_f64_local_apply", local, r),
                ("harp_f64_local_reconstruct", local, n),
                ("harp_f64_local_h", local, nhl),
                ("harp_f64_e", yee, ne),
                ("harp_f64_local_commit", local, n.max(r)),
                ("harp_f64_local_port", local, 1),
            ]);
        } else if let Some(phys) = physics {
            // Original Direct graph order with both conditional copper stages.
            let snapshot = x.nc.max(x.np).max(x.nz);
            if snapshot > 0 {
                stages.push(("harp_f64_snapshot", phys, snapshot));
            }
            stages.extend([("harp_f64_h", yee, nh), ("harp_f64_e", yee, ne)]);
            if x.nc > 0 {
                stages.push(("harp_f64_copper_correct", phys, x.nc));
            }
            stages.push(if x.uniform {
                ("harp_f64_port_mode", phys, 256)
            } else {
                ("harp_f64_port", step, 1)
            });
            if x.nc * x.nk > 0 {
                stages.push(("harp_f64_copper_update", phys, x.nc * x.nk));
            }
        } else {
            stages.extend([
                ("harp_f64_h", yee, nh),
                ("harp_f64_e", yee, ne),
                ("harp_f64_port", step, 1),
            ]);
        }
        if let Some(d) = mode.dispersion() {
            let mut pointers = vec![b.ptr(array[0])?];
            for bytes in [ids(&d.indices), ids(&d.offsets), f64s(&d.a), f64s(&d.b), f64s(&d.inverse_denominator)] {
                let id = b.put(&bytes)?;
                pointers.push(b.ptr(id)?);
            }
            let state = b.zeros(8 * d.a.len())?;
            let old_e = b.zeros(8 * d.indices.len())?;
            dynamic.extend([state, old_e]);
            pointers.extend([b.ptr(state)?, b.ptr(old_e)?, d.indices.len() as u64]);
            let bytes = words(&pointers);
            if bytes.len() != core::mem::size_of::<DispersionView64>() {
                return Err(invalid("FP64 dispersive descriptor ABI"));
            }
            let descriptor = b.put(&bytes)?;
            stages.insert(0, ("harp_dispersion_snapshot64", descriptor, d.indices.len()));
            let after_e = stages.iter().position(|s| s.0 == "harp_f64_e")
                .ok_or_else(|| invalid("dispersive Direct E stage missing"))? + 1;
            stages.insert(after_e, ("harp_dispersion_correct64", descriptor, d.indices.len()));
            stages.push(("harp_dispersion_update64", descriptor, d.indices.len()));
        }
        if let Some(v) = &lumped {
            stages.push(("harp_lumped_f64", v.descriptor, v.count * 256));
        }
        stages.push(("harp_f64_observe", step, nf.max(no * nf).max(3)));
        if let Some(phys) = physics
            && x.nm > 0
        {
            stages.push(("harp_f64_surface", phys, x.nm * nf));
        }
        let finite_flag = b.zeros(4)?;
        let mut finite = vec![];
        for &id in &dynamic {
            if id == array[8] {
                continue;
            }
            let count = b.arena.bytes(id)? / 8;
            if count > 0 {
                let d = b.put(&words(&[b.ptr(id)?, count as u64, 8, b.ptr(finite_flag)?]))?;
                finite.push((d, count));
            }
        }
        if b.used != allocation_bytes(mode)? {
            return Err(invalid("FP64 allocation roster implementation drift"));
        }
        Ok(Self {
            bytes: b.used,
            dynamic,
            finite_flag,
            finite,
            stages,
            ids: array,
            z,
            copper_state,
            surface_dft,
            lumped,
        })
    }
    /// Copper auxiliary state and closed-surface DFT; empty when not bound.
    pub fn physics_outputs(&self, a: &KernelArena) -> Result<(Vec<f64>, Vec<Complex64>), ApiError> {
        let copper = match self.copper_state {
            Some(id) => decode(a.read(id)?),
            None => vec![],
        };
        let surface = match self.surface_dft {
            Some(id) => complex(a.read(id)?),
            None => vec![],
        };
        Ok((copper, surface))
    }
    pub fn read64(&self, a: &KernelArena, i: usize) -> Result<Vec<f64>, ApiError> {
        Ok(decode(a.read(self.ids[i])?))
    }
    pub fn lumped_outputs(&self, a: &KernelArena) -> Result<Vec<Complex64>, ApiError> {
        match &self.lumped {
            Some(v) => Ok(complex(a.read(v.dft)?)),
            None => Ok(Vec::new()),
        }
    }
    pub fn lumped_runtime(&self, a: &KernelArena) -> Result<metaclaw_harp::lumped_runtime::Runtime, ApiError> {
        let Some(v) = &self.lumped else { return Ok(Default::default()); };
        Ok(metaclaw_harp::lumped_runtime::Runtime {
            states: decode(a.read(v.state)?).as_chunks::<2>().0.iter().map(|s|
                metaclaw_harp::lumped::State { inductor_current_a: s[0], capacitor_voltage_v: s[1] }).collect(),
            old_voltage: decode(a.read(v.old_voltage)?),
            dft: complex(a.read(v.dft)?),
        })
    }
    pub(super) fn write_probe_field(&self, a: &KernelArena, i: usize, values: &[f64]) -> Result<(), ApiError> {
        a.write(self.ids[i], &f64s(values))
    }
    pub fn outputs(&self, a: &KernelArena) -> Result<RawOutputs, ApiError> {
        Ok((
            self.read64(a, 4)?
                .try_into()
                .map_err(|_| invalid("FP64 port shape"))?,
            complex(a.read(self.ids[5])?),
            self.read64(a, 6)?.as_chunks::<3>().0.to_vec(),
            complex(a.read(self.ids[7])?),
            a.read(self.ids[8])?
                .as_chunks::<8>()
                .0
                .iter()
                .map(|x| u64::from_ne_bytes(*x))
                .collect(),
        ))
    }
    pub fn reduced_state(&self, a: &KernelArena) -> Result<Vec<f64>, ApiError> {
        self.z
            .map_or_else(|| Ok(vec![]), |id| Ok(decode(a.read(id)?)))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fp64_phase_clock_matches_cpu_and_exercises_the_old_order_difference() {
        let mut saw_old_order_difference = false;
        for frequency in [1.123_456_789e9, 2.4e9, 60e9] {
            for dt in [
                1e-14,
                3.283_519_375_405_003_5e-14,
                7.703_332_806_185_879e-13,
            ] {
                for step in [0usize, 1, 7, 17, 160, 182_730] {
                    for (offset, magnetic) in [(0.5, true), (1., false)] {
                        let expected =
                            metaclaw_harp::observe::phase_angle(frequency, step, dt, magnetic);
                        let actual = canonical_phase_angle(frequency, step, offset, dt);
                        assert_eq!(actual.to_bits(), expected.to_bits());
                        let old =
                            ((-std::f64::consts::TAU * frequency) * (step as f64 + offset)) * dt;
                        saw_old_order_difference |= old.to_bits() != expected.to_bits();
                    }
                    if step > 0 {
                        // Hybrid's integer port clock is the prior E clock.
                        let expected =
                            metaclaw_harp::observe::phase_angle(frequency, step - 1, dt, false);
                        assert_eq!(
                            canonical_phase_angle(frequency, step, 0., dt).to_bits(),
                            expected.to_bits()
                        );
                    }
                }
            }
        }
        assert!(saw_old_order_difference);
    }
    #[test]
    fn descriptors_match_exact_64bit_device_abi() {
        assert_eq!(std::mem::size_of::<YeeView>(), 13 * 8);
        assert_eq!(std::mem::size_of::<StepView>(), 21 * 8);
        assert_eq!(std::mem::size_of::<LocalView>(), 18 * 8);
        assert_eq!(std::mem::size_of::<PhysicsView>(), 24 * 8);
    }
    #[test]
    fn refusal_precedes_native_context_for_cap_and_observer_roster() {
        use metaclaw_harp::{Layout, direct::Observer, float64::Coefficients};
        let layout = Layout::new([3, 3, 3]).unwrap();
        let (ne, nh) = (layout.count(true), layout.count(false));
        let widths = vec![1.; 9];
        let sh = vec![1.; nh];
        let ie = vec![1.; ne];
        let ca = vec![1.; ne];
        let cb = vec![0.01; ne];
        let pec = vec![0; ne];
        let profiles = vec![1.; 3 * layout.profile_rows()];
        let mut c = Config {
            layout,
            coefficients: Coefficients {
                widths: &widths,
                sh: &sh,
                ie: &ie,
                ca: &ca,
                cb: &cb,
                profiles: &profiles,
                pec: &pec,
            },
            dt: 0.01,
            pulse: &[1., 0.],
            frequencies: &[1.],
            resistance: 50.,
            indices: &[0],
            g: &[1.],
            observer: None,
        };
        assert!(admit(&Mode::Direct(&c), 1 << 20).is_ok());
        assert!(CudaNative::new(Mode::Direct(&c), "invalid PTX never loaded", 0, 0).is_err());
        assert!(CudaNative::new(Mode::Direct(&c), "invalid PTX never loaded", 0, 16).is_err());
        c.observer = Some(Observer {
            offsets: &[0, 1],
            indices: &[0],
            coefficients: &[1.],
            magnetic: &[false],
            frequencies: &[2.],
        });
        assert!(c.validate().is_ok());
        assert!(CudaNative::new(Mode::Direct(&c), "invalid PTX never loaded", 0, 1 << 20).is_err());
    }
    #[test]
    fn physical_roster_charges_copper_mode_and_monitor_and_refuses_distributed() {
        use metaclaw_harp::{
            Layout,
            float64::{
                Coefficients,
                executor::{Copper, Distributed, ModalReduction, Physics, SurfaceMonitor, Uniform},
            },
        };
        let layout = Layout::new([3, 3, 3]).unwrap();
        let (ne, nh) = (layout.count(true), layout.count(false));
        let widths = vec![1.; 9];
        let sh = vec![1.; nh];
        let ie = vec![1.; ne];
        let ca = vec![1.; ne];
        let cb = vec![0.01; ne];
        let pec = vec![0; ne];
        let profiles = vec![1.; 3 * layout.profile_rows()];
        let config = |g: &'static [f64]| Config {
            layout,
            coefficients: Coefficients {
                widths: &widths,
                sh: &sh,
                ie: &ie,
                ca: &ca,
                cb: &cb,
                profiles: &profiles,
                pec: &pec,
            },
            dt: 0.01,
            pulse: &[1., 0.],
            frequencies: &[1., 2.],
            resistance: 50.,
            indices: &[0, 3],
            g,
            observer: None,
        };
        let (plain, modal) = (config(&[1., 1.]), config(&[]));
        let copper = Some(Copper {
            indices: &[5, 6, 7],
            alpha: &[0.5, 0.25],
            beta: &[1e-3, 2e-3],
            coupling: &[1.; 6],
        });
        let surface = Some(SurfaceMonitor {
            indices: &[1, 2],
            magnetic: &[false, true],
            scales: &[1., -1.],
        });
        let uniform = Physics {
            terminal: Terminal::Uniform(Uniform {
                u: &[1., 2.],
                metric: 3.,
                zero_indices: &[9],
                reduction: ModalReduction::Cuda256,
            }),
            copper,
            surface,
            lumped_elements: &[],
        };
        let rank = Physics {
            terminal: Terminal::RankOne,
            copper,
            surface,
            lumped_elements: &[],
        };
        assert!(admit(&Mode::Physical(&modal, &uniform), 1 << 20).is_ok());
        assert!(admit(&Mode::Physical(&plain, &rank), 1 << 20).is_ok());
        // The uniform terminal needs an empty g; rank-one needs a full one.
        assert!(admit(&Mode::Physical(&plain, &uniform), 1 << 20).is_err());
        assert!(admit(&Mode::Physical(&modal, &rank), 1 << 20).is_err());
        let direct = allocation_bytes(&Mode::Direct(&plain)).unwrap();
        let physical = allocation_bytes(&Mode::Physical(&plain, &rank)).unwrap();
        // Copper (indices, alpha, beta, coupling, state, old E), empty mode
        // sentinels, monitor arrays, two phase tables, DFT, descriptor and
        // three finite descriptors (state, old copper E, monitor DFT).
        let extra = 24 + 16 + 16 + 48 + 48 + 24 + 5 + 16 + 2 + 16 + 64 + 64 + 64 + 192 + 3 * 32;
        assert_eq!(physical - direct, extra);
        let d = Physics {
            terminal: Terminal::Distributed(Distributed {
                rate: &[1., 1.],
                drive: &[1., 1.],
                voltage: &[1., 1.],
                loop_indices: &[0],
                loop_weights: &[1.],
            }),
            copper: None,
            surface: None,
            lumped_elements: &[],
        };
        assert!(d.validate(&modal).is_ok());
        assert!(admit(&Mode::Physical(&modal, &d), 1 << 20).is_err());
        let flat_profiles: Vec<_> = (0..layout.profile_rows()).flat_map(|_| [1.,0.,0.]).collect();
        let lumped_config = Config { coefficients: Coefficients {
            profiles: &flat_profiles, ..plain.coefficients }, ..plain };
        let element = metaclaw_harp::lumped_scene::PreparedElement::from_pattern(
            "load",vec![4],vec![1.],
            metaclaw_harp::lumped::Coefficients::new(metaclaw_harp::lumped::Topology::Series,
                Some(50.),None,None,lumped_config.dt).unwrap(),&[cb[4]]).unwrap();
        let elements = [element];
        let empty = Physics::default();
        let loaded = Physics { lumped_elements: &elements, ..Physics::default() };
        let before = allocation_bytes(&Mode::Physical(&lumped_config,&empty)).unwrap();
        let after = allocation_bytes(&Mode::Physical(&lumped_config,&loaded)).unwrap();
        // One edge, two frequencies: ten compact arrays, 128-byte descriptor,
        // four finite-check descriptors. No cell-sized allocation is added.
        assert_eq!(after-before,16+8+8+8+64+16+16+8+128+32+128+4*32);
    }
}
