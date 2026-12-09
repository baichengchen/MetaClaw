//! Binary64 Yee time stepper with z CPML, a soft current-sheet source and
//! running DFT observers.
//!
//! Threads own contiguous x slabs. Each step is one fused sweep per thread
//! (E of slab i, then H of slab i-1, so both slabs are still in cache) followed
//! by the H update of each thread's last slab, which needs the first E slab of
//! the next thread. Every value is computed by the same expression from the
//! same inputs for any thread count, so results are bitwise thread invariant.
//!
//! The stepping threads are spawned once per run inside one
//! `std::thread::scope` and meet at a [`Gate`] before each of the two phases
//! of a step; the slab partition and the per-slab arithmetic do not depend on
//! how the phases are scheduled.
use super::layout::{Cpml, Layout, MU0, Materials, Profile, gauss, try_vec};
use super::request::{Polarization, Request};
use rustfft::num_complex::Complex64;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{
    Condvar, Mutex, MutexGuard, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard,
};
use std::time::Instant;

/// Complex DFT components per column, plane and frequency for E (Ex, Ey).
pub const PLANE_E: usize = 2;
/// Complex DFT components per column, plane and frequency for H (Hx, Hy),
/// each the mean of the two half planes adjacent to the node plane.
pub const PLANE_H: usize = 2;
/// Observed planes, in order: exit, reflection, base.
pub const PLANES: usize = 3;

/// Why the time loop stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Termination {
    Decayed,
    MaxTime,
    Fixed,
}

/// Everything a run returns.
pub struct RunOutput {
    pub steps: usize,
    pub termination: Termination,
    pub energy_ratio: f64,
    pub stepping_seconds: f64,
    /// Threads that stepped (the request's count clamped to `1..=nx`).
    pub threads: usize,
    /// Thread count asked for.
    pub requested_threads: usize,
    /// Six field arrays, four CPML psi arrays and the DFT accumulators.
    pub state_bytes: usize,
    /// The DFT accumulators alone (they outlive the field arrays).
    pub accumulator_bytes: usize,
    /// Coefficient profiles, column index and CPML profiles of this run.
    pub coefficient_bytes: usize,
    /// `[column][plane][frequency][Ex, Ey]`.
    pub planes_e: Vec<Complex64>,
    /// `[column][plane][frequency][Hx, Hy]`.
    pub planes_h: Vec<Complex64>,
    /// `[column][frequency][slot]`, slot = Ex planes, Ey planes, Ez half planes.
    pub volume: Vec<Complex64>,
    pub volume_slots: usize,
}

/// What to observe and how long to run.
pub struct RunSpec<'a> {
    pub request: &'a Request,
    pub layout: &'a Layout,
    pub materials: &'a Materials,
    pub nx: usize,
    pub ny: usize,
    pub threads: usize,
    /// `Some(n)`: advance exactly `n` steps; `None`: use the energy stop rule.
    pub fixed_steps: Option<usize>,
    pub volume: bool,
    /// Volume DFT accumulates every `volume_stride` steps with weight
    /// `volume_stride * dt` (exact for band-limited fields; see README).
    pub volume_stride: usize,
}

fn alloc<T: Clone>(n: usize, value: T, what: &str) -> Result<Vec<T>, String> {
    try_vec(n, value, what)
}

struct Ctx<'a> {
    l: &'a Layout,
    m: &'a Materials,
    vac: [&'a Profile; 3],
    cp: &'a Cpml,
    ny: usize,
    nz: usize,
    nzp: usize,
    cpml: usize,
    idx: f64,
    idy: f64,
    idz: f64,
    dth: f64,
    nf: usize,
    planes_k: [usize; PLANES],
    vs: usize,
    source_x: bool,
    /// Node range `[lo, hi)` where material profiles can differ from vacuum.
    mat_lo: usize,
    mat_hi: usize,
}

struct Step<'a> {
    src: f64,
    we: &'a [Complex64],
    wh: &'a [Complex64],
    wv: Option<&'a [Complex64]>,
    energy: bool,
}

/// Read-only view of one x slab of three field arrays.
#[derive(Clone, Copy)]
struct Slab<'a> {
    x: &'a [f64],
    y: &'a [f64],
    z: &'a [f64],
}

fn chunks<'a, T>(v: &'a mut [T], bounds: &[usize], per_i: usize) -> Vec<&'a mut [T]> {
    let mut out = Vec::with_capacity(bounds.len() - 1);
    let mut rest = v;
    for t in 0..bounds.len() - 1 {
        let (a, b) = rest.split_at_mut((bounds[t + 1] - bounds[t]) * per_i);
        out.push(a);
        rest = b;
    }
    out
}

/// Split each thread chunk into (all slabs but the last, last slab).
fn body_last<'a, T>(
    v: &'a mut [T],
    bounds: &[usize],
    per_i: usize,
) -> Vec<(&'a mut [T], &'a mut [T])> {
    chunks(v, bounds, per_i)
        .into_iter()
        .enumerate()
        .map(|(t, c)| c.split_at_mut((bounds[t + 1] - bounds[t] - 1) * per_i))
        .collect()
}

#[inline]
fn update_ex(
    e: &mut [f64],
    ca: &[f64],
    cb: &[f64],
    hz: &[f64],
    hz_jm: &[f64],
    hy: &[f64],
    ikz: &[f64],
    idy: f64,
    lo: usize,
    hi: usize,
) {
    let n = hi - lo;
    let e = &mut e[lo..hi];
    let (ca, cb, ikz) = (&ca[lo..hi], &cb[lo..hi], &ikz[lo..hi]);
    let (hz, hz_jm) = (&hz[lo..hi], &hz_jm[lo..hi]);
    let (hy1, hy0) = (&hy[lo..hi], &hy[lo - 1..hi - 1]);
    for k in 0..n {
        e[k] = ca[k] * e[k] + cb[k] * ((hz[k] - hz_jm[k]) * idy - (hy1[k] - hy0[k]) * ikz[k]);
    }
}

#[inline]
fn update_ey(
    e: &mut [f64],
    ca: &[f64],
    cb: &[f64],
    hx: &[f64],
    hz: &[f64],
    hz_im: &[f64],
    ikz: &[f64],
    idx: f64,
    lo: usize,
    hi: usize,
) {
    let n = hi - lo;
    let e = &mut e[lo..hi];
    let (ca, cb, ikz) = (&ca[lo..hi], &cb[lo..hi], &ikz[lo..hi]);
    let (hz, hz_im) = (&hz[lo..hi], &hz_im[lo..hi]);
    let (hx1, hx0) = (&hx[lo..hi], &hx[lo - 1..hi - 1]);
    for k in 0..n {
        e[k] = ca[k] * e[k] + cb[k] * ((hx1[k] - hx0[k]) * ikz[k] - (hz[k] - hz_im[k]) * idx);
    }
}

#[inline]
fn update_ez(
    e: &mut [f64],
    ca: &[f64],
    cb: &[f64],
    hy: &[f64],
    hy_im: &[f64],
    hx: &[f64],
    hx_jm: &[f64],
    idx: f64,
    idy: f64,
    lo: usize,
    hi: usize,
) {
    let n = hi - lo;
    let e = &mut e[lo..hi];
    let (ca, cb) = (&ca[lo..hi], &cb[lo..hi]);
    let (hy, hy_im, hx, hx_jm) = (&hy[lo..hi], &hy_im[lo..hi], &hx[lo..hi], &hx_jm[lo..hi]);
    for k in 0..n {
        e[k] = ca[k] * e[k] + cb[k] * ((hy[k] - hy_im[k]) * idx - (hx[k] - hx_jm[k]) * idy);
    }
}

/// Hx, Hy over half planes `0..nz`; Hz over node planes `0..=nz`.
#[inline]
fn update_h(
    hx: &mut [f64],
    hy: &mut [f64],
    hz: &mut [f64],
    e: Slab,
    e_jp: Slab,
    e_ip: Slab,
    ikz: &[f64],
    idx: f64,
    idy: f64,
    dth: f64,
    nz: usize,
) {
    let (hx, hy) = (&mut hx[..nz], &mut hy[..nz]);
    let (ex0, ex1, ey0, ey1) = (&e.x[..nz], &e.x[1..=nz], &e.y[..nz], &e.y[1..=nz]);
    let (ez, ez_jp, ez_ip, ikz) = (&e.z[..nz], &e_jp.z[..nz], &e_ip.z[..nz], &ikz[..nz]);
    for k in 0..nz {
        hx[k] -= dth * ((ez_jp[k] - ez[k]) * idy - (ey1[k] - ey0[k]) * ikz[k]);
        hy[k] -= dth * ((ex1[k] - ex0[k]) * ikz[k] - (ez_ip[k] - ez[k]) * idx);
    }
    let nzp = nz + 1;
    let hz = &mut hz[..nzp];
    let (ex, ex_jp, ey, ey_ip) = (&e.x[..nzp], &e_jp.x[..nzp], &e.y[..nzp], &e_ip.y[..nzp]);
    for k in 0..nzp {
        hz[k] -= dth * ((ey_ip[k] - ey[k]) * idx - (ex_jp[k] - ex[k]) * idy);
    }
}

#[inline]
fn accumulate(acc: &mut [Complex64], values: &[f64], w: Complex64) {
    for (a, &v) in acc.iter_mut().zip(values) {
        a.re += w.re * v;
        a.im += w.im * v;
    }
}

fn col(s: &[f64], j: usize, nzp: usize) -> &[f64] {
    &s[j * nzp..(j + 1) * nzp]
}

fn col3(s: Slab, j: usize, nzp: usize) -> Slab {
    Slab {
        x: col(s.x, j, nzp),
        y: col(s.y, j, nzp),
        z: col(s.z, j, nzp),
    }
}

/// E update of slab `i` from H slab `i` (`h`) and H slab `i-1` (`hm`).
/// Returns the slab's energy sum when requested.
#[allow(clippy::too_many_arguments)]
fn e_slab(
    c: &Ctx,
    i: usize,
    ex: &mut [f64],
    ey: &mut [f64],
    ez: &mut [f64],
    pex: &mut [f64],
    pey: &mut [f64],
    planes: &mut [Complex64],
    volume: &mut [Complex64],
    h: Slab,
    hm: Slab,
    s: &Step,
) -> f64 {
    let (ny, nz, nzp, cpml, nf) = (c.ny, c.nz, c.nzp, c.cpml, c.nf);
    let ps = 2 * cpml;
    let cp = c.cp;
    let k_src = c.l.k_source;
    let kb = c.l.k_base;
    let sz = c.l.structure_cells_z;
    let (lo, hi) = (c.mat_lo, c.mat_hi);
    let per_plane = PLANES * nf * PLANE_E;
    let mut esum = 0.0;
    for j in 0..ny {
        let jm = (j + ny - 1) % ny;
        let column = i * ny + j;
        let px = &c.m.profiles[0][c.m.index[0][column] as usize];
        let py = &c.m.profiles[1][c.m.index[1][column] as usize];
        let pz = &c.m.profiles[2][c.m.index[2][column] as usize];
        let [vx, vy, vz] = c.vac;
        let exc = &mut ex[j * nzp..(j + 1) * nzp];
        let eyc = &mut ey[j * nzp..(j + 1) * nzp];
        let ezc = &mut ez[j * nzp..(j + 1) * nzp];
        let hc = col3(h, j, nzp);
        let hjm = col3(h, jm, nzp);
        let him = col3(hm, j, nzp);
        // Vacuum below, material range, vacuum above. Vacuum coefficients come
        // from one shared (cache-resident) profile.
        // Ex/Ey nodes 0 and nz are PEC; Ez half planes start at 0.
        for (pa, pb, pc, a, az, b) in [
            (vx, vy, vz, 1, 0, lo),
            (px, py, pz, lo, lo, hi),
            (vx, vy, vz, hi, hi, nz),
        ] {
            update_ex(
                exc, &pa.ca, &pa.cb, hc.z, hjm.z, hc.y, &cp.ikz_e, c.idy, a, b,
            );
            update_ey(
                eyc, &pb.ca, &pb.cb, hc.x, hc.z, him.z, &cp.ikz_e, c.idx, a, b,
            );
            update_ez(
                ezc, &pc.ca, &pc.cb, hc.y, him.y, hc.x, hjm.x, c.idx, c.idy, az, b,
            );
        }
        if c.source_x {
            exc[k_src] += s.src;
        } else {
            eyc[k_src] += s.src;
        }
        // CPML psi recursions for the z derivatives of Hy (Ex) and Hx (Ey).
        let pexc = &mut pex[j * ps..(j + 1) * ps];
        let peyc = &mut pey[j * ps..(j + 1) * ps];
        for slot in 0..ps {
            let k = if slot < cpml {
                slot
            } else {
                nz - cpml + (slot - cpml)
            };
            if k == 0 || k == nz - cpml {
                continue;
            }
            let (b, cc) = (cp.b_e[k], cp.c_e[k]);
            pexc[slot] = b * pexc[slot] + cc * (hc.y[k] - hc.y[k - 1]) * c.idz;
            exc[k] -= vx.cb[k] * pexc[slot];
            peyc[slot] = b * peyc[slot] + cc * (hc.x[k] - hc.x[k - 1]) * c.idz;
            eyc[k] += vy.cb[k] * peyc[slot];
        }
        let pl = &mut planes[j * per_plane..(j + 1) * per_plane];
        for (p, &k) in c.planes_k.iter().enumerate() {
            let (ax, ay) = (exc[k], eyc[k]);
            for f in 0..nf {
                let w = s.we[f];
                let a = &mut pl[(p * nf + f) * PLANE_E..];
                a[0].re += w.re * ax;
                a[0].im += w.im * ax;
                a[1].re += w.re * ay;
                a[1].im += w.im * ay;
            }
        }
        if let Some(wv) = s.wv {
            let vc = &mut volume[j * nf * c.vs..(j + 1) * nf * c.vs];
            for f in 0..nf {
                let a = &mut vc[f * c.vs..(f + 1) * c.vs];
                let (ax, rest) = a.split_at_mut(sz + 1);
                let (ay, az) = rest.split_at_mut(sz + 1);
                accumulate(ax, &exc[kb..=kb + sz], wv[f]);
                accumulate(ay, &eyc[kb..=kb + sz], wv[f]);
                accumulate(az, &ezc[kb..kb + sz], wv[f]);
            }
        }
        if s.energy {
            let mut sum = 0.0;
            for k in 0..nzp {
                sum += px.eps[k] * exc[k] * exc[k];
            }
            for k in 0..nzp {
                sum += py.eps[k] * eyc[k] * eyc[k];
            }
            for k in 0..nz {
                sum += pz.eps[k] * ezc[k] * ezc[k];
            }
            esum += sum;
        }
    }
    esum
}

/// H update of slab `i` from E slab `i` (`e`) and E slab `i+1` (`ep`).
#[allow(clippy::too_many_arguments)]
fn h_slab(
    c: &Ctx,
    hx: &mut [f64],
    hy: &mut [f64],
    hz: &mut [f64],
    phx: &mut [f64],
    phy: &mut [f64],
    planes: &mut [Complex64],
    e: Slab,
    ep: Slab,
    w: &[Complex64],
) {
    let (ny, nz, nzp, cpml, nf) = (c.ny, c.nz, c.nzp, c.cpml, c.nf);
    let ps = 2 * cpml;
    let cp = c.cp;
    let per_plane = PLANES * nf * PLANE_H;
    for j in 0..ny {
        let jp = (j + 1) % ny;
        let ec = col3(e, j, nzp);
        let ejp = col3(e, jp, nzp);
        let eip = col3(ep, j, nzp);
        let hxc = &mut hx[j * nzp..(j + 1) * nzp];
        let hyc = &mut hy[j * nzp..(j + 1) * nzp];
        let hzc = &mut hz[j * nzp..(j + 1) * nzp];
        update_h(
            hxc, hyc, hzc, ec, ejp, eip, &cp.ikz_h, c.idx, c.idy, c.dth, nz,
        );
        let phxc = &mut phx[j * ps..(j + 1) * ps];
        let phyc = &mut phy[j * ps..(j + 1) * ps];
        for slot in 0..ps {
            let k = if slot < cpml {
                slot
            } else {
                nz - cpml + (slot - cpml)
            };
            let (b, cc) = (cp.b_h[k], cp.c_h[k]);
            phxc[slot] = b * phxc[slot] + cc * (ec.y[k + 1] - ec.y[k]) * c.idz;
            hxc[k] += c.dth * phxc[slot];
            phyc[slot] = b * phyc[slot] + cc * (ec.x[k + 1] - ec.x[k]) * c.idz;
            hyc[k] -= c.dth * phyc[slot];
        }
        let pl = &mut planes[j * per_plane..(j + 1) * per_plane];
        for (p, &k) in c.planes_k.iter().enumerate() {
            let ax = 0.5 * (hxc[k - 1] + hxc[k]);
            let ay = 0.5 * (hyc[k - 1] + hyc[k]);
            for f in 0..nf {
                let wf = w[f];
                let a = &mut pl[(p * nf + f) * PLANE_H..];
                a[0].re += wf.re * ax;
                a[0].im += wf.im * ax;
                a[1].re += wf.re * ay;
                a[1].im += wf.im * ay;
            }
        }
    }
}

/// Mutable state of one thread's E slabs.
struct EChunk<'a> {
    x: &'a mut [f64],
    y: &'a mut [f64],
    z: &'a mut [f64],
    px: &'a mut [f64],
    py: &'a mut [f64],
    planes: &'a mut [Complex64],
    volume: &'a mut [Complex64],
    energy: &'a mut [f64],
}

/// Mutable state of H slabs (a thread's body or its last slab).
struct HChunk<'a> {
    x: &'a mut [f64],
    y: &'a mut [f64],
    z: &'a mut [f64],
    px: &'a mut [f64],
    py: &'a mut [f64],
    planes: &'a mut [Complex64],
}

struct Sizes {
    field: usize,
    psi: usize,
    pe: usize,
    ph: usize,
    vol: usize,
}

fn slab_of<'a>(s: &Sizes, x: &'a [f64], y: &'a [f64], z: &'a [f64], q: usize) -> Slab<'a> {
    Slab {
        x: &x[q * s.field..(q + 1) * s.field],
        y: &y[q * s.field..(q + 1) * s.field],
        z: &z[q * s.field..(q + 1) * s.field],
    }
}

/// Fused sweep of slabs `i0..i1`: E(i0), then E(i), H(i-1) for i > i0.
fn sweep(
    c: &Ctx,
    sz: &Sizes,
    i0: usize,
    i1: usize,
    e: &mut EChunk,
    h: &mut HChunk,
    own_last: Slab,
    left_last: Slab,
    s: &Step,
) {
    let n = i1 - i0;
    let fs = sz.field;
    let (ex, ey, ez) = (&mut *e.x, &mut *e.y, &mut *e.z);
    let (pex, pey) = (&mut *e.px, &mut *e.py);
    let (ple, volume, energy) = (&mut *e.planes, &mut *e.volume, &mut *e.energy);
    let (hx, hy, hz) = (&mut *h.x, &mut *h.y, &mut *h.z);
    let (phx, phy, plh) = (&mut *h.px, &mut *h.py, &mut *h.planes);
    for q in 0..n {
        let i = i0 + q;
        {
            let hcur = if q == n - 1 {
                own_last
            } else {
                slab_of(sz, hx, hy, hz, q)
            };
            let hprev = if q == 0 {
                left_last
            } else {
                slab_of(sz, hx, hy, hz, q - 1)
            };
            let r = q * fs..(q + 1) * fs;
            energy[q] = e_slab(
                c,
                i,
                &mut ex[r.clone()],
                &mut ey[r.clone()],
                &mut ez[r],
                &mut pex[q * sz.psi..(q + 1) * sz.psi],
                &mut pey[q * sz.psi..(q + 1) * sz.psi],
                &mut ple[q * sz.pe..(q + 1) * sz.pe],
                &mut volume[q * sz.vol..(q + 1) * sz.vol],
                hcur,
                hprev,
                s,
            );
        }
        if q > 0 {
            let p = q - 1;
            let r = p * fs..(p + 1) * fs;
            h_slab(
                c,
                &mut hx[r.clone()],
                &mut hy[r.clone()],
                &mut hz[r],
                &mut phx[p * sz.psi..(p + 1) * sz.psi],
                &mut phy[p * sz.psi..(p + 1) * sz.psi],
                &mut plh[p * sz.ph..(p + 1) * sz.ph],
                slab_of(sz, ex, ey, ez, p),
                slab_of(sz, ex, ey, ez, q),
                s.wh,
            );
        }
    }
}

/// Spin iterations a thread waits at a [`Gate`] before it blocks. Slabs are
/// balanced, so the other threads usually arrive within microseconds.
const GATE_SPINS: u32 = 256;

struct GateState {
    waiting: usize,
    generation: u64,
    closed: bool,
}

/// Reusable rendezvous of `n` threads (a `std::sync::Barrier` that can be
/// closed, so a failure on one thread releases the others instead of leaving
/// them blocked).
struct Gate {
    n: usize,
    state: Mutex<GateState>,
    wake: Condvar,
    /// Bumped on every release and on close; lets waiters spin briefly.
    ticks: AtomicU64,
}

impl Gate {
    fn new(n: usize) -> Self {
        Self {
            n,
            state: Mutex::new(GateState {
                waiting: 0,
                generation: 0,
                closed: false,
            }),
            wake: Condvar::new(),
            ticks: AtomicU64::new(0),
        }
    }

    fn lock(&self) -> MutexGuard<'_, GateState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Block until all `n` threads have arrived. Returns `false` when the
    /// gate was closed before this rendezvous completed.
    fn wait(&self) -> bool {
        let (generation, ticks) = {
            let mut s = self.lock();
            if s.closed {
                return false;
            }
            s.waiting += 1;
            if s.waiting == self.n {
                s.waiting = 0;
                s.generation += 1;
                self.ticks.fetch_add(1, Ordering::Release);
                drop(s);
                self.wake.notify_all();
                return true;
            }
            (s.generation, self.ticks.load(Ordering::Acquire))
        };
        for _ in 0..GATE_SPINS {
            if self.ticks.load(Ordering::Acquire) != ticks {
                break;
            }
            std::hint::spin_loop();
        }
        let mut s = self.lock();
        while s.generation == generation && !s.closed {
            s = self.wake.wait(s).unwrap_or_else(PoisonError::into_inner);
        }
        s.generation != generation
    }

    /// Release every waiter and refuse later rendezvous.
    fn close(&self) {
        let mut s = self.lock();
        s.closed = true;
        self.ticks.fetch_add(1, Ordering::Release);
        drop(s);
        self.wake.notify_all();
    }
}

/// Closes the gate when the stepping loop leaves for any reason (normal end,
/// error return or unwinding), so worker threads always terminate.
struct CloseOnDrop<'a>(&'a Gate);

impl Drop for CloseOnDrop<'_> {
    fn drop(&mut self) {
        self.0.close();
    }
}

/// Per-step inputs published by the coordinating thread.
struct Shared {
    src: f64,
    we: Vec<Complex64>,
    wh: Vec<Complex64>,
    wv: Vec<Complex64>,
    volume: bool,
    energy: bool,
}

/// State shared by the stepping threads of one run. Thread `t` owns x slabs
/// `bounds[t]..bounds[t+1]`. The locks are never contended: phase A writes a
/// thread's own E chunk and reads last H slabs, phase B writes a thread's own
/// last H slab and reads E chunks, and the gate separates the phases.
struct Team<'a> {
    e: Vec<RwLock<EChunk<'a>>>,
    last: Vec<RwLock<HChunk<'a>>>,
    shared: RwLock<Shared>,
    gate: Gate,
    failed: AtomicBool,
}

fn read<T>(lock: &RwLock<T>) -> RwLockReadGuard<'_, T> {
    lock.read().unwrap_or_else(PoisonError::into_inner)
}

fn write<T>(lock: &RwLock<T>) -> RwLockWriteGuard<'_, T> {
    lock.write().unwrap_or_else(PoisonError::into_inner)
}

fn last_slab<'a>(h: &'a HChunk) -> Slab<'a> {
    Slab {
        x: &*h.x,
        y: &*h.y,
        z: &*h.z,
    }
}

/// Run one phase, recording a panic instead of unwinding past the gate.
fn guarded(failed: &AtomicBool, phase: impl FnOnce()) {
    if std::panic::catch_unwind(std::panic::AssertUnwindSafe(phase)).is_err() {
        failed.store(true, Ordering::Release);
    }
}

struct Stepper<'a, 'b> {
    ctx: &'b Ctx<'b>,
    sizes: &'b Sizes,
    bounds: &'b [usize],
    team: &'b Team<'a>,
    nx: usize,
}

impl Stepper<'_, '_> {
    /// Phase A: fused sweep of thread `t`. It reads its own and its left
    /// neighbour's last H slab (old values) and writes neither.
    fn phase_a(&self, t: usize, body: &mut HChunk, shared: &Shared) {
        let threads = self.team.e.len();
        let left_t = (t + threads - 1) % threads;
        let own = read(&self.team.last[t]);
        let left_guard = (left_t != t).then(|| read(&self.team.last[left_t]));
        let left: &HChunk = left_guard.as_deref().unwrap_or(&own);
        let mut e = write(&self.team.e[t]);
        let step = Step {
            src: shared.src,
            we: &shared.we,
            wh: &shared.wh,
            wv: shared.volume.then_some(&shared.wv[..]),
            energy: shared.energy,
        };
        sweep(
            self.ctx,
            self.sizes,
            self.bounds[t],
            self.bounds[t + 1],
            &mut e,
            body,
            last_slab(&own),
            last_slab(left),
            &step,
        );
    }

    /// Phase B: H of thread `t`'s last slab, which needs the first E slab of
    /// the next thread.
    fn phase_b(&self, t: usize, shared: &Shared) {
        let threads = self.team.e.len();
        let next_t = (t + 1) % threads;
        let mut h = write(&self.team.last[t]);
        let h = &mut *h;
        let own = read(&self.team.e[t]);
        let next_guard = (next_t != t).then(|| read(&self.team.e[next_t]));
        let next: &EChunk = next_guard.as_deref().unwrap_or(&own);
        // Global slab i = bounds[t+1] - 1 is the last slab of the own chunk;
        // slab (i + 1) % nx is the first slab of the next thread's chunk.
        let i = self.bounds[t + 1] - 1;
        debug_assert_eq!((i + 1) % self.nx, self.bounds[next_t] % self.nx);
        h_slab(
            self.ctx,
            h.x,
            h.y,
            h.z,
            h.px,
            h.py,
            h.planes,
            slab_of(self.sizes, &*own.x, &*own.y, &*own.z, i - self.bounds[t]),
            slab_of(self.sizes, &*next.x, &*next.y, &*next.z, 0),
            &shared.wh,
        );
    }

    /// Worker loop of a spawned thread: one rendezvous before each phase.
    fn work(&self, t: usize, mut body: HChunk) {
        let team = self.team;
        loop {
            if !team.gate.wait() {
                break;
            }
            // Held until phase B ends: the coordinator's next write waits for it.
            let shared = read(&team.shared);
            guarded(&team.failed, || self.phase_a(t, &mut body, &shared));
            if !team.gate.wait() {
                break;
            }
            guarded(&team.failed, || self.phase_b(t, &shared));
        }
    }
}

/// Advance one run (structure or reference) and return its observers.
pub fn run(spec: &RunSpec, progress: &mut dyn FnMut(&str)) -> Result<RunOutput, String> {
    let r = spec.request;
    let l = spec.layout;
    let (nx, ny) = (spec.nx, spec.ny);
    let nzp = l.nzp();
    let overflow = || "grid: state size overflows the platform's index range".to_string();
    let ncol = nx.checked_mul(ny).ok_or_else(overflow)?;
    let nf = r.frequencies_hz.len();
    let cpml = l.cpml;
    let sz = l.structure_cells_z;
    let vs = sz
        .checked_mul(3)
        .and_then(|n| n.checked_add(2))
        .ok_or_else(overflow)?;
    let cp = Cpml::new(l)?;
    let vacuum = Materials::new(r, l, 1, 1, &|_, _| 0.0)?;
    let threads = spec.threads.clamp(1, nx);
    let stride = spec.volume_stride.max(1);
    let field_n = ncol.checked_mul(nzp).ok_or_else(overflow)?;
    let mut ex = alloc(field_n, 0.0f64, "Ex")?;
    let mut ey = alloc(field_n, 0.0f64, "Ey")?;
    let mut ez = alloc(field_n, 0.0f64, "Ez")?;
    let mut hx = alloc(field_n, 0.0f64, "Hx")?;
    let mut hy = alloc(field_n, 0.0f64, "Hy")?;
    let mut hz = alloc(field_n, 0.0f64, "Hz")?;
    let ps = 2 * cpml;
    let psi_n = ncol.checked_mul(ps).ok_or_else(overflow)?;
    let mut pex = alloc(psi_n, 0.0f64, "CPML psi")?;
    let mut pey = alloc(psi_n, 0.0f64, "CPML psi")?;
    let mut phx = alloc(psi_n, 0.0f64, "CPML psi")?;
    let mut phy = alloc(psi_n, 0.0f64, "CPML psi")?;
    let zero = Complex64::new(0.0, 0.0);
    let plane_e_n = ncol
        .checked_mul(PLANES * nf * PLANE_E)
        .ok_or_else(overflow)?;
    let plane_h_n = ncol
        .checked_mul(PLANES * nf * PLANE_H)
        .ok_or_else(overflow)?;
    let mut planes_e = alloc(plane_e_n, zero, "plane DFT")?;
    let mut planes_h = alloc(plane_h_n, zero, "plane DFT")?;
    let per_vol = if spec.volume {
        nf.checked_mul(vs).ok_or_else(overflow)?
    } else {
        0
    };
    let volume_n = ncol.checked_mul(per_vol).ok_or_else(overflow)?;
    let mut volume = alloc(volume_n, zero, "volume DFT")?;
    let mut energy = alloc(nx, 0.0f64, "energy partials")?;
    let state_bytes =
        6 * field_n * 8 + 4 * ncol * ps * 8 + (planes_e.len() + planes_h.len() + volume.len()) * 16;
    let accumulator_bytes = (planes_e.len() + planes_h.len() + volume.len()) * 16;
    let coefficient_bytes = cp.bytes() + vacuum.bytes() + spec.materials.bytes();

    let ctx = Ctx {
        l,
        m: spec.materials,
        vac: [
            &vacuum.profiles[0][0],
            &vacuum.profiles[1][0],
            &vacuum.profiles[2][0],
        ],
        cp: &cp,
        ny,
        nz: l.nz,
        nzp,
        cpml,
        idx: 1.0 / l.dx,
        idy: 1.0 / l.dy,
        idz: 1.0 / l.dz,
        dth: l.dt / MU0,
        nf,
        planes_k: [l.k_exit, l.k_reflection, l.k_base],
        vs,
        source_x: r.polarization == Polarization::X,
        // Ex/Ey nodes k_base..=k_top and Ez half planes k_base..k_top can hold
        // material; one node of margin on each side.
        mat_lo: l.k_base.saturating_sub(1).max(1),
        mat_hi: (l.k_base + sz + 2).min(l.nz),
    };
    let sizes = Sizes {
        field: ny * nzp,
        psi: ny * ps,
        pe: ny * PLANES * nf * PLANE_E,
        ph: ny * PLANES * nf * PLANE_H,
        vol: ny * per_vol,
    };
    let bounds: Vec<usize> = (0..=threads).map(|t| t * nx / threads).collect();
    let omegas: Vec<f64> = r
        .frequencies_hz
        .iter()
        .map(|f| 2.0 * std::f64::consts::PI * f)
        .collect();
    let dt = l.dt;
    let start = Instant::now();

    // The partition is fixed for the whole run: thread t owns x slabs
    // bounds[t]..bounds[t+1]. Its H slabs are split into the body (all but
    // the last slab; touched by that thread only) and the last slab.
    let (steps, termination, ratio) = {
        let mut bodies = Vec::with_capacity(threads);
        let mut lasts = Vec::with_capacity(threads);
        for (((((hx_t, hy_t), hz_t), phx_t), phy_t), plh_t) in
            body_last(&mut hx, &bounds, sizes.field)
                .into_iter()
                .zip(body_last(&mut hy, &bounds, sizes.field))
                .zip(body_last(&mut hz, &bounds, sizes.field))
                .zip(body_last(&mut phx, &bounds, sizes.psi))
                .zip(body_last(&mut phy, &bounds, sizes.psi))
                .zip(body_last(&mut planes_h, &bounds, sizes.ph))
        {
            bodies.push(HChunk {
                x: hx_t.0,
                y: hy_t.0,
                z: hz_t.0,
                px: phx_t.0,
                py: phy_t.0,
                planes: plh_t.0,
            });
            lasts.push(RwLock::new(HChunk {
                x: hx_t.1,
                y: hy_t.1,
                z: hz_t.1,
                px: phx_t.1,
                py: phy_t.1,
                planes: plh_t.1,
            }));
        }
        let mut e_chunks = Vec::with_capacity(threads);
        for (((((((x, y), z), px), py), planes), vol), en) in chunks(&mut ex, &bounds, sizes.field)
            .into_iter()
            .zip(chunks(&mut ey, &bounds, sizes.field))
            .zip(chunks(&mut ez, &bounds, sizes.field))
            .zip(chunks(&mut pex, &bounds, sizes.psi))
            .zip(chunks(&mut pey, &bounds, sizes.psi))
            .zip(chunks(&mut planes_e, &bounds, sizes.pe))
            .zip(chunks(&mut volume, &bounds, sizes.vol))
            .zip(chunks(&mut energy, &bounds, 1))
        {
            e_chunks.push(RwLock::new(EChunk {
                x,
                y,
                z,
                px,
                py,
                planes,
                volume: vol,
                energy: en,
            }));
        }
        let team = Team {
            e: e_chunks,
            last: lasts,
            shared: RwLock::new(Shared {
                src: 0.0,
                we: vec![zero; nf],
                wh: vec![zero; nf],
                wv: vec![zero; nf],
                volume: false,
                energy: false,
            }),
            gate: Gate::new(threads),
            failed: AtomicBool::new(false),
        };
        let stepper = Stepper {
            ctx: &ctx,
            sizes: &sizes,
            bounds: &bounds,
            team: &team,
            nx,
        };
        let outcome = std::thread::scope(|scope| -> Result<(usize, Termination, f64), String> {
            // Declared first so it is dropped (closing the gate) before the
            // scope joins the workers, whatever way this closure is left.
            let _close = CloseOnDrop(&team.gate);
            let mut bodies = bodies.into_iter();
            for t in 0..threads - 1 {
                let body = bodies.next().ok_or("internal error: missing H chunk")?;
                let stepper = &stepper;
                std::thread::Builder::new()
                    .name(format!("periodic-cell-{t}"))
                    .spawn_scoped(scope, move || stepper.work(t, body))
                    .map_err(|e| format!("cannot spawn stepping thread {t} of {threads}: {e}"))?;
            }
            // The coordinating thread steps the last chunk itself.
            let own_t = threads - 1;
            let mut body = bodies.next().ok_or("internal error: missing H chunk")?;
            let mut w_max = 0.0_f64;
            let mut ratio = 1.0;
            let mut n = 0usize;
            loop {
                n += 1;
                let t_e = n as f64 * dt;
                let t_h = (n as f64 + 0.5) * dt;
                let check = spec.fixed_steps.is_none()
                    && (n.is_multiple_of(r.check_interval_steps) || t_e >= r.max_time_s);
                {
                    // Waits until every worker has finished the previous step.
                    let mut s = write(&team.shared);
                    for f in 0..nf {
                        s.we[f] = Complex64::from_polar(dt, -omegas[f] * t_e);
                        s.wh[f] = Complex64::from_polar(dt, -omegas[f] * t_h);
                        s.wv[f] = Complex64::from_polar(dt * stride as f64, -omegas[f] * t_e);
                    }
                    s.src = gauss(r, (n as f64 - 0.5) * dt);
                    s.volume = spec.volume && n.is_multiple_of(stride);
                    s.energy = check;
                }
                {
                    let shared = read(&team.shared);
                    let mut together = team.gate.wait();
                    guarded(&team.failed, || stepper.phase_a(own_t, &mut body, &shared));
                    together &= team.gate.wait();
                    guarded(&team.failed, || stepper.phase_b(own_t, &shared));
                    if !together || team.failed.load(Ordering::Acquire) {
                        return Err(format!(
                            "internal error: a stepping thread failed at step {n}"
                        ));
                    }
                }
                if let Some(fixed) = spec.fixed_steps {
                    if n >= fixed {
                        break Ok((n, Termination::Fixed, ratio));
                    }
                    continue;
                }
                if check {
                    // E (and the energy partials) were last written in phase
                    // A; phase B only reads them. Fixed slab order.
                    let mut w = 0.0;
                    for chunk in &team.e {
                        for &e in read(chunk).energy.iter() {
                            w += e;
                        }
                    }
                    if !w.is_finite() {
                        return Err(format!("field energy became non-finite at step {n}"));
                    }
                    w_max = w_max.max(w);
                    ratio = if w_max > 0.0 { w / w_max } else { 0.0 };
                    let elapsed = start.elapsed().as_secs_f64();
                    progress(&format!(
                        "periodic-cell step {n} t={t_e:.4e} s energy={w:.6e} ratio={ratio:.3e} wall={elapsed:.1} s"
                    ));
                    if t_e >= r.min_time_s && w <= r.decay_threshold * w_max {
                        break Ok((n, Termination::Decayed, ratio));
                    }
                    if t_e >= r.max_time_s {
                        break Ok((n, Termination::MaxTime, ratio));
                    }
                    if elapsed > r.max_wall_seconds {
                        return Err(format!(
                            "limits.max_wall_seconds: {elapsed:.1} s exceeded {} s at step {n}",
                            r.max_wall_seconds
                        ));
                    }
                }
            }
        });
        // All workers have been joined: a failure in the final phase B of a
        // worker is visible here.
        let outcome = outcome?;
        if team.failed.load(Ordering::Acquire) {
            return Err("internal error: a stepping thread failed in the final step".into());
        }
        outcome
    };
    Ok(RunOutput {
        steps,
        termination,
        energy_ratio: ratio,
        stepping_seconds: start.elapsed().as_secs_f64(),
        threads,
        requested_threads: spec.threads,
        state_bytes,
        accumulator_bytes,
        coefficient_bytes,
        planes_e,
        planes_h,
        volume,
        volume_slots: vs,
    })
}
