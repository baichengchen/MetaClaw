//! HARP-034 by-value Direct graph stages.
//!
//! Each kernel here receives its complete immutable descriptor as one `.param`
//! struct. Layout words, compact-CPML descriptor words and array addresses are
//! read from kernel parameter space (pointers loaded from a by-value kernel
//! parameter are global addresses), instead of being chased through a global
//! descriptor per thread. Host admission validates every extent once, so the
//! hot loops read raw pointers without per-element bounds checks.
//!
//! The arithmetic is the shared [`stencil`], in exactly the operation order of
//! `metaclaw_harp::update_h_cell`/`update_e_cell` (host tests below, which run
//! the complete kernel bodies on host pointers) and of `port::rank_one`
//! ([`rank_one`]). No fast math, contraction or reassociation is introduced.

use metaclaw_harp::{CellUpdate, Layout, YeeCoefficients};

/// Element reads of the shared Yee stencil.
pub trait YeeRead {
    fn width(&self, i: usize) -> f32;
    fn sh(&self, i: usize) -> f32;
    fn ie(&self, i: usize) -> f32;
    fn ca(&self, i: usize) -> f32;
    fn cb(&self, i: usize) -> f32;
    fn profile(&self, i: usize) -> f32;
    fn pec(&self, i: usize) -> u8;
    /// The opposite field: E for an H update, H for an E update.
    fn field(&self, i: usize) -> f32;
}

/// Bounds-checked reader over borrowed coefficients and one field.
pub struct Checked<'a, 'b> {
    pub c: &'b YeeCoefficients<'a>,
    pub field: &'b [f32],
}

impl YeeRead for Checked<'_, '_> {
    #[inline(always)]
    fn width(&self, i: usize) -> f32 {
        self.c.widths[i]
    }
    #[inline(always)]
    fn sh(&self, i: usize) -> f32 {
        self.c.sh[i]
    }
    #[inline(always)]
    fn ie(&self, i: usize) -> f32 {
        self.c.ie[i]
    }
    #[inline(always)]
    fn ca(&self, i: usize) -> f32 {
        self.c.ca[i]
    }
    #[inline(always)]
    fn cb(&self, i: usize) -> f32 {
        self.c.cb[i]
    }
    #[inline(always)]
    fn profile(&self, i: usize) -> f32 {
        self.c.profiles[i]
    }
    #[inline(always)]
    fn pec(&self, i: usize) -> u8 {
        self.c.pec[i]
    }
    #[inline(always)]
    fn field(&self, i: usize) -> f32 {
        self.field[i]
    }
}

/// Scalar-coordinate Yee arithmetic, generic over the element reader. This is
/// the single specialization of the shared cell updates used by every Rust
/// Direct kernel; the generic `update_*_cell` entrypoints remain the oracle.
pub mod stencil {
    use super::{CellUpdate, Layout, YeeRead};

    /// Total electric or magnetic unknowns, `Layout::count`.
    #[inline(always)]
    pub fn cells(l: &Layout, electric: bool) -> usize {
        let (o, d) = if electric { (15, 10) } else { (27, 22) };
        l.v[o] as usize + l.v[d] as usize * l.v[d + 1] as usize * l.v[d + 2] as usize
    }

    #[inline(always)]
    fn pick(axis: usize, x: i32, y: i32, z: i32) -> i32 {
        if axis == 0 {
            x
        } else if axis == 1 {
            y
        } else {
            z
        }
    }

    #[inline(always)]
    fn index(
        l: &Layout,
        c: usize,
        mut x: i32,
        mut y: i32,
        mut z: i32,
        electric: bool,
    ) -> Option<usize> {
        if electric {
            if c == 0 {
                if x < 0 || x >= l.v[0] {
                    return None;
                }
            } else {
                if x <= 0 || x >= l.v[0] {
                    return None;
                }
                x -= 1;
            }
            if c == 1 {
                if y < 0 || y >= l.v[1] {
                    return None;
                }
            } else {
                if y <= 0 || y >= l.v[1] {
                    return None;
                }
                y -= 1;
            }
            if c == 2 {
                if z < 0 || z >= l.v[2] {
                    return None;
                }
            } else {
                if z <= 0 || z >= l.v[2] {
                    return None;
                }
                z -= 1;
            }
        } else if x < 0
            || x >= l.v[16 + 3 * c]
            || y < 0
            || y >= l.v[17 + 3 * c]
            || z < 0
            || z >= l.v[18 + 3 * c]
        {
            return None;
        }
        let base = if electric { 4 } else { 16 };
        let offset = l.v[if electric { 13 + c } else { 25 + c }];
        // Layout admission bounds both complete fields below i32::MAX/2.
        Some((offset + (x * l.v[base + 3 * c + 1] + y) * l.v[base + 3 * c + 2] + z) as usize)
    }

    #[inline(always)]
    fn convolution<R: YeeRead>(
        d: f32,
        old: f32,
        r: &R,
        l: &Layout,
        axis: usize,
        coordinate: i32,
        electric: bool,
    ) -> (f32, f32) {
        let mut row = coordinate;
        if axis > 0 {
            row += 2 * l.v[0] + 1;
        }
        if axis > 1 {
            row += 2 * l.v[1] + 1;
        }
        if !electric {
            row += l.v[axis] + 1;
        }
        let row = 3 * row as usize;
        let next = r.profile(row + 2) * old + r.profile(row + 1) * d;
        (r.profile(row) * d + next, next)
    }

    /// Zero-based storage coordinates of magnetic cell `t` of component `A`.
    #[inline(always)]
    pub fn h_coordinates<const A: usize>(t: usize, l: &Layout) -> [i32; 3] {
        let local = t as i32 - l.v[25 + A];
        let d2 = l.v[18 + 3 * A];
        let d1 = l.v[17 + 3 * A];
        let z = local % d2;
        let yz = local / d2;
        [yz / d1, yz % d1, z]
    }

    /// Zero-based storage coordinates of electric cell `t` of component `C`.
    #[inline(always)]
    pub fn e_coordinates<const C: usize>(t: usize, l: &Layout) -> [i32; 3] {
        let local = t as i32 - l.v[13 + C];
        let d2 = l.v[6 + 3 * C];
        let d1 = l.v[5 + 3 * C];
        let z = local % d2;
        let yz = local / d2;
        [yz / d1, yz % d1, z]
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn h_term<const A: usize, const TERM: usize, R: YeeRead>(
        t: usize,
        l: &Layout,
        r: &R,
        x: i32,
        y: i32,
        z: i32,
        old: f32,
    ) -> (f32, f32) {
        let b = (A + 1 + TERM) % 3;
        let component = (A + 2 - TERM) % 3;
        let v0 = index(l, component, x, y, z, true).map_or(0., |i| r.ie(i) * r.field(i));
        let v1 = index(
            l,
            component,
            x + i32::from(b == 0),
            y + i32::from(b == 1),
            z + i32::from(b == 2),
            true,
        )
        .map_or(0., |i| r.ie(i) * r.field(i));
        let coordinate = pick(b, x, y, z);
        let mut d = (v1 - v0) * r.sh(t) / r.width((l.v[28 + b] + coordinate) as usize);
        d *= if TERM == 0 { 1. } else { -1. };
        convolution(d, old, r, l, b, coordinate, false)
    }

    /// Magnetic cell `t` of component `A` at storage coordinates `q`.
    #[inline(always)]
    pub fn h_at<const A: usize, R: YeeRead>(
        t: usize,
        q: [i32; 3],
        l: &Layout,
        dt: f32,
        r: &R,
        old: f32,
        history: [f32; 2],
    ) -> CellUpdate {
        let [x, y, z] = q;
        let (v0, h0) = h_term::<A, 0, R>(t, l, r, x, y, z, history[0]);
        let (v1, h1) = h_term::<A, 1, R>(t, l, r, x, y, z, history[1]);
        let mut sum = 0f32;
        sum += v0;
        sum += v1;
        CellUpdate {
            value: old - dt * sum,
            history: [h0, h1],
        }
    }

    /// Magnetic cell `t`, a component-`A` unknown.
    #[inline(always)]
    pub fn h<const A: usize, R: YeeRead>(
        t: usize,
        l: &Layout,
        dt: f32,
        r: &R,
        old: f32,
        history: [f32; 2],
    ) -> CellUpdate {
        h_at::<A, R>(t, h_coordinates::<A>(t, l), l, dt, r, old, history)
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn e_term<const C: usize, const TERM: usize, R: YeeRead>(
        t: usize,
        l: &Layout,
        r: &R,
        x: i32,
        y: i32,
        z: i32,
        old: f32,
    ) -> (f32, f32) {
        let a = if TERM == 0 {
            if C == 0 { 1 } else { 0 }
        } else if C == 2 {
            1
        } else {
            2
        };
        let b = 3 - a - C;
        let sign = if C == (a + 2) % 3 { 1. } else { -1. };
        let coordinate = pick(b, x, y, z);
        let width = (l.v[28 + b] + coordinate) as usize;
        let v0 = index(l, a, x, y, z, false).map_or(0., |i| r.sh(i) * r.field(i) / r.width(width));
        let v1 = index(
            l,
            a,
            x - i32::from(b == 0),
            y - i32::from(b == 1),
            z - i32::from(b == 2),
            false,
        )
        .map_or(0., |i| r.sh(i) * r.field(i) / r.width(width - 1));
        let d = r.ie(t) * sign * (v1 - v0);
        convolution(d, old, r, l, b, coordinate, true)
    }

    /// Electric cell `t` of component `C` at storage coordinates `q`.
    #[inline(always)]
    pub fn e_at<const C: usize, R: YeeRead>(
        t: usize,
        q: [i32; 3],
        l: &Layout,
        r: &R,
        old: f32,
        history: [f32; 2],
    ) -> CellUpdate {
        let x = q[0] + i32::from(C != 0);
        let y = q[1] + i32::from(C != 1);
        let z = q[2] + i32::from(C != 2);
        let (v0, h0) = e_term::<C, 0, R>(t, l, r, x, y, z, history[0]);
        let (v1, h1) = e_term::<C, 1, R>(t, l, r, x, y, z, history[1]);
        let mut sum = 0f32;
        sum += v0;
        sum += v1;
        CellUpdate {
            value: if r.pec(t) != 0 {
                0.
            } else {
                r.ca(t) * old + r.cb(t) * sum
            },
            history: [h0, h1],
        }
    }

    /// Electric cell `t`, a component-`C` unknown.
    #[inline(always)]
    pub fn e<const C: usize, R: YeeRead>(
        t: usize,
        l: &Layout,
        r: &R,
        old: f32,
        history: [f32; 2],
    ) -> CellUpdate {
        e_at::<C, R>(t, e_coordinates::<C>(t, l), l, r, old, history)
    }

    /// `PackedCpml::slot` for field kind `E`, component `C` and derivative
    /// term `T` at storage coordinates `q`: `-1` for an omitted history.
    /// `rank` reads the canonical rank table and `word` the 24 descriptor words.
    #[inline(always)]
    pub fn packed_slot_at<const C: usize, const T: usize, const E: bool>(
        l: &Layout,
        q: [i32; 3],
        rank: impl Fn(usize) -> i32,
        word: impl Fn(usize) -> i32,
    ) -> i32 {
        let a = if T == 0 {
            if C == 0 { 1 } else { 0 }
        } else if C == 2 {
            1
        } else {
            2
        };
        let b = if E { 3 - a - C } else { (C + 1 + T) % 3 };
        let base = if E { 4 } else { 16 };
        let d1 = l.v[base + 3 * C + 1];
        let d2 = l.v[base + 3 * C + 2];
        let [x, y, z] = q;
        let coordinate = pick(b, x, y, z);
        let mut row = coordinate + i32::from(E);
        if b > 0 {
            row += 2 * l.v[0] + 1;
        }
        if b > 1 {
            row += 2 * l.v[1] + 1;
        }
        if !E {
            row += l.v[b] + 1;
        }
        let r = rank(row as usize);
        if r < 0 {
            return -1;
        }
        let k = if E { 2 * C + T } else { 6 + 2 * C + T };
        let extent = word(2 * k + 1);
        let q0 = if b == 0 { r } else { x };
        let q1 = if b == 1 { r } else { y };
        let q2 = if b == 2 { r } else { z };
        let qd1 = if b == 1 { extent } else { d1 };
        let qd2 = if b == 2 { extent } else { d2 };
        word(2 * k) + (q0 * qd1 + q1) * qd2 + q2
    }
}

pub use metaclaw_harp::packed_yee::YeeParams;

/// Previous-E gather for the port, zero-port and copper edges. Read-only on E;
/// every output item has one writer. Empty sets use zero counts.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SnapshotParams {
    pub e: *const f32,
    pub copper_indices: *const usize,
    pub port_indices: *const usize,
    pub zero_indices: *const usize,
    pub old_copper: *mut f64,
    pub old_port: *mut f64,
    pub old_zero: *mut f64,
    pub copper_count: usize,
    pub port_count: usize,
    pub zero_count: usize,
}

/// H stage with the previous-E gather folded in (the H stage reads E but
/// never writes it). Zero snapshot counts give the plain H stage.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MagneticParams {
    pub yee: YeeParams,
    pub snapshot: SnapshotParams,
}

/// Rank-one (`kind == PORT_RANK_ONE`) or modal uniform (`PORT_UNIFORM`) port.
/// `partial` holds at least `2*count` f64 of rank-one product scratch (the uniform
/// reduction uses block shared memory).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PortParams {
    pub e: *mut f32,
    pub cb: *const f32,
    pub indices: *const usize,
    pub g: *const f32,
    pub u: *const f64,
    pub zero_indices: *const usize,
    pub old_port: *const f64,
    pub old_zero: *const f64,
    pub partial: *mut f64,
    pub state: *mut f64,
    pub pulse: *const f64,
    pub count: usize,
    pub zero_count: usize,
    pub steps: usize,
    pub kind: usize,
    pub resistance: f64,
    pub metric: f64,
}

/// Block width of [`PortParams`] launches (the modal reduction tree).
pub const PORT_BLOCK: usize = 256;

/// Global-space element access for the by-value kernels. Pointers inside a
/// by-value parameter are global addresses, but LLVM only sees integers cast to
/// generic pointers; explicit `ld.global`/`st.global` keep the accesses on the
/// global path, with `.nc` for arrays no thread writes during the kernel. Host
/// builds (tests) read and write plainly. Values and bits are unchanged.
mod global {
    /// # Safety
    /// `p` is a valid, aligned global address that no thread writes during
    /// the kernel.
    #[inline(always)]
    pub unsafe fn constant_f32(p: *const f32) -> f32 {
        #[cfg(target_arch = "nvptx64")]
        {
            let bits: u32;
            // SAFETY: Caller contract; read-only non-coherent global load.
            unsafe {
                core::arch::asm!("ld.global.nc.b32 {v}, [{p}];", v = out(reg32) bits,
                    p = in(reg64) p as u64, options(pure, readonly, nostack, preserves_flags));
            }
            f32::from_bits(bits)
        }
        #[cfg(not(target_arch = "nvptx64"))]
        // SAFETY: Caller contract.
        unsafe {
            *p
        }
    }

    /// # Safety
    /// As [`constant_f32`].
    #[inline(always)]
    pub unsafe fn constant_i32(p: *const i32) -> i32 {
        #[cfg(target_arch = "nvptx64")]
        {
            let bits: u32;
            // SAFETY: Caller contract; read-only non-coherent global load.
            unsafe {
                core::arch::asm!("ld.global.nc.b32 {v}, [{p}];", v = out(reg32) bits,
                    p = in(reg64) p as u64, options(pure, readonly, nostack, preserves_flags));
            }
            bits as i32
        }
        #[cfg(not(target_arch = "nvptx64"))]
        // SAFETY: Caller contract.
        unsafe {
            *p
        }
    }

    /// # Safety
    /// As [`constant_f32`].
    #[inline(always)]
    pub unsafe fn constant_u8(p: *const u8) -> u8 {
        #[cfg(target_arch = "nvptx64")]
        {
            let value: u16;
            // SAFETY: Caller contract; read-only non-coherent global load.
            unsafe {
                core::arch::asm!("ld.global.nc.u8 {v}, [{p}];", v = out(reg16) value,
                    p = in(reg64) p as u64, options(pure, readonly, nostack, preserves_flags));
            }
            value as u8
        }
        #[cfg(not(target_arch = "nvptx64"))]
        // SAFETY: Caller contract.
        unsafe {
            *p
        }
    }

    /// # Safety
    /// `p` is a valid, aligned global address owned by the calling thread.
    #[inline(always)]
    pub unsafe fn load_f32(p: *const f32) -> f32 {
        #[cfg(target_arch = "nvptx64")]
        {
            let bits: u32;
            // SAFETY: Caller contract; coherent global load.
            unsafe {
                core::arch::asm!("ld.global.b32 {v}, [{p}];", v = out(reg32) bits,
                    p = in(reg64) p as u64, options(readonly, nostack, preserves_flags));
            }
            f32::from_bits(bits)
        }
        #[cfg(not(target_arch = "nvptx64"))]
        // SAFETY: Caller contract.
        unsafe {
            *p
        }
    }

    /// # Safety
    /// As [`load_f32`]; the calling thread is the only writer of `p`.
    #[inline(always)]
    pub unsafe fn store_f32(p: *mut f32, value: f32) {
        #[cfg(target_arch = "nvptx64")]
        // SAFETY: Caller contract; coherent global store.
        unsafe {
            core::arch::asm!("st.global.b32 [{p}], {v};", p = in(reg64) p as u64,
                v = in(reg32) value.to_bits(), options(nostack, preserves_flags));
        }
        #[cfg(not(target_arch = "nvptx64"))]
        // SAFETY: Caller contract.
        unsafe {
            *p = value
        }
    }
}

/// Raw reader over one admitted by-value descriptor.
#[derive(Clone, Copy)]
struct Unchecked {
    widths: *const f32,
    sh: *const f32,
    ie: *const f32,
    ca: *const f32,
    cb: *const f32,
    profiles: *const f32,
    pec: *const u8,
    field: *const f32,
}

impl Unchecked {
    /// # Safety
    /// `p` is host-validated: every stencil index of its layout is in range
    /// of each coefficient array and of `field`, which no thread writes while
    /// this reader is live.
    #[inline(always)]
    unsafe fn new(p: &YeeParams, field: *const f32) -> Self {
        Self {
            widths: p.widths,
            sh: p.sh,
            ie: p.ie,
            ca: p.ca,
            cb: p.cb,
            profiles: p.profiles,
            pec: p.pec,
            field,
        }
    }
}

impl YeeRead for Unchecked {
    #[inline(always)]
    fn width(&self, i: usize) -> f32 {
        // SAFETY: Constructor contract: every stencil index is in range.
        unsafe { global::constant_f32(self.widths.add(i)) }
    }
    #[inline(always)]
    fn sh(&self, i: usize) -> f32 {
        // SAFETY: Constructor contract: every stencil index is in range.
        unsafe { global::constant_f32(self.sh.add(i)) }
    }
    #[inline(always)]
    fn ie(&self, i: usize) -> f32 {
        // SAFETY: Constructor contract: every stencil index is in range.
        unsafe { global::constant_f32(self.ie.add(i)) }
    }
    #[inline(always)]
    fn ca(&self, i: usize) -> f32 {
        // SAFETY: Constructor contract: every stencil index is in range.
        unsafe { global::constant_f32(self.ca.add(i)) }
    }
    #[inline(always)]
    fn cb(&self, i: usize) -> f32 {
        // SAFETY: Constructor contract: every stencil index is in range.
        unsafe { global::constant_f32(self.cb.add(i)) }
    }
    #[inline(always)]
    fn profile(&self, i: usize) -> f32 {
        // SAFETY: Constructor contract: every stencil index is in range.
        unsafe { global::constant_f32(self.profiles.add(i)) }
    }
    #[inline(always)]
    fn pec(&self, i: usize) -> u8 {
        // SAFETY: Constructor contract: every stencil index is in range.
        unsafe { global::constant_u8(self.pec.add(i)) }
    }
    #[inline(always)]
    fn field(&self, i: usize) -> f32 {
        // SAFETY: Constructor contract: every stencil index is in range.
        unsafe { global::constant_f32(self.field.add(i)) }
    }
}

/// History slots of cell `t`: compact (`-1` omitted) or dense term-major.
///
/// # Safety
/// Packed descriptors require a valid canonical rank table of `layout`.
#[inline(always)]
unsafe fn slots<const C: usize, const PACKED: bool, const E: bool>(
    p: &YeeParams,
    t: usize,
    q: [i32; 3],
) -> [i32; 2] {
    if PACKED {
        // SAFETY: Every computed profile row is inside the validated rank table.
        let rank = |row: usize| unsafe { global::constant_i32(p.rank.add(row)) };
        let word = |k: usize| p.descriptors[k];
        [
            stencil::packed_slot_at::<C, 0, E>(&p.layout, q, rank, word),
            stencil::packed_slot_at::<C, 1, E>(&p.layout, q, rank, word),
        ]
    } else {
        // Dense admission bounds both history extents below i32::MAX.
        let n = stencil::cells(&p.layout, E) as i32;
        [t as i32, n + t as i32]
    }
}

/// # Safety
/// `slot` is `-1` or a valid index of `values`.
#[inline(always)]
unsafe fn read(values: *const f32, slot: i32) -> f32 {
    if slot < 0 {
        0.
    } else {
        // SAFETY: Caller contract.
        unsafe { global::load_f32(values.add(slot as usize)) }
    }
}

/// # Safety
/// `slot` is `-1` or a valid index of `values` owned by the calling thread.
#[inline(always)]
unsafe fn write(values: *mut f32, slot: i32, value: f32) {
    if slot >= 0 {
        // SAFETY: Caller contract; one writer per history slot.
        unsafe { global::store_f32(values.add(slot as usize), value) }
    }
}

#[inline(always)]
unsafe fn magnetic<const A: usize, const PACKED: bool>(p: &YeeParams, t: usize) {
    let l = &p.layout;
    let q = p.coordinates::<A, false>(t);
    // SAFETY: `magnetic_cell` contract: admitted descriptor, unique H cell and
    // history slots, E read-only during the H stage.
    unsafe {
        let r = Unchecked::new(p, p.e);
        let s = slots::<A, PACKED, false>(p, t, q);
        let old = [read(p.h_history, s[0]), read(p.h_history, s[1])];
        let next = stencil::h_at::<A, _>(t, q, l, p.dt, &r, global::load_f32(p.h.add(t)), old);
        global::store_f32(p.h.add(t), next.value);
        write(p.h_history, s[0], next.history[0]);
        write(p.h_history, s[1], next.history[1]);
    }
}

#[inline(always)]
unsafe fn electric<const C: usize, const PACKED: bool>(p: &YeeParams, t: usize) {
    let l = &p.layout;
    let q = p.coordinates::<C, true>(t);
    // SAFETY: `electric_cell` contract: admitted descriptor, unique E cell and
    // history slots, H read-only during the E stage.
    unsafe {
        let r = Unchecked::new(p, p.h);
        let s = slots::<C, PACKED, true>(p, t, q);
        let old = [read(p.e_history, s[0]), read(p.e_history, s[1])];
        let next = stencil::e_at::<C, _>(t, q, l, &r, global::load_f32(p.e.add(t)), old);
        global::store_f32(p.e.add(t), next.value);
        write(p.e_history, s[0], next.history[0]);
        write(p.e_history, s[1], next.history[1]);
    }
}

/// One magnetic cell of an admitted descriptor.
///
/// # Safety
/// `p` is host-validated (layout, coefficient extents and, for `PACKED`, the
/// canonical rank table and descriptor words; dense histories hold `2*nh`).
/// `t < nh`. No other thread writes this cell or its history slots, and no
/// thread writes E during the stage.
#[inline(always)]
pub unsafe fn magnetic_cell<const PACKED: bool>(p: &YeeParams, t: usize) {
    let l = &p.layout;
    // SAFETY: Forwarded contract; the component follows the layout offsets.
    unsafe {
        if t >= l.v[27] as usize {
            magnetic::<2, PACKED>(p, t);
        } else if t >= l.v[26] as usize {
            magnetic::<1, PACKED>(p, t);
        } else {
            magnetic::<0, PACKED>(p, t);
        }
    }
}

/// One electric cell of an admitted descriptor.
///
/// # Safety
/// As [`magnetic_cell`] for E: `t < ne`, unique cell/history ownership and no
/// thread writes H during the stage.
#[inline(always)]
pub unsafe fn electric_cell<const PACKED: bool>(p: &YeeParams, t: usize) {
    let l = &p.layout;
    // SAFETY: Forwarded contract; the component follows the layout offsets.
    unsafe {
        if t >= l.v[15] as usize {
            electric::<2, PACKED>(p, t);
        } else if t >= l.v[14] as usize {
            electric::<1, PACKED>(p, t);
        } else {
            electric::<0, PACKED>(p, t);
        }
    }
}

/// Item `t` of the previous-E gather (no-op past every count).
///
/// # Safety
/// Index arrays hold their counts of valid E indices; outputs have one writer.
#[inline(always)]
pub unsafe fn snapshot_item(s: &SnapshotParams, t: usize) {
    // SAFETY: Caller contract; E is read-only during the gather.
    unsafe {
        if t < s.copper_count {
            *s.old_copper.add(t) = f64::from(*s.e.add(*s.copper_indices.add(t)));
        }
        if t < s.port_count {
            *s.old_port.add(t) = f64::from(*s.e.add(*s.port_indices.add(t)));
        }
        if t < s.zero_count {
            *s.old_zero.add(t) = f64::from(*s.e.add(*s.zero_indices.add(t)));
        }
    }
}

/// `port::rank_one` split into lane-parallel per-edge products and ordered
/// sequential sums. Port indices are unique (Direct admission), so each edge
/// reads only its own E value, exactly as the sequential loops do.
pub mod rank_one {
    /// First loop terms of edge j: `(g*e, (cb*g)*g)`.
    #[inline(always)]
    pub fn terms(g: f32, e: f32, cb: f32) -> (f64, f64) {
        let g = f64::from(g);
        (g * f64::from(e), f64::from(cb) * g * g)
    }

    /// Resistor current from the ordered sums of [`terms`].
    #[inline(always)]
    pub fn current(source: f64, resistance: f64, state0: f64, free: f64, beta: f64) -> f64 {
        (source - 0.5 * (state0 + free)) / (resistance + 0.5 * beta)
    }

    /// Second loop: updated E of edge j and its voltage term `g*e_new`.
    #[inline(always)]
    pub fn commit(g: f32, e: f32, cb: f32, current: f64) -> (f32, f64) {
        let g = f64::from(g);
        let next = e + (f64::from(cb) * g * current) as f32;
        (next, g * f64::from(next))
    }

    /// Final state from the ordered sum of [`commit`] voltage terms.
    #[inline(always)]
    pub fn finish(state: &mut [f64; 5], voltage: f64, current: f64, source: f64) {
        state[1] = 0.5 * (voltage + state[0]);
        state[2] = current;
        state[0] = voltage;
        state[3] = source;
        state[4] += 1.;
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use metaclaw_harp::port;

    #[test]
    fn parameter_images_are_padding_free_and_pointer_aligned() {
        use core::mem::{offset_of, size_of};
        assert_eq!(offset_of!(YeeParams, dt), 124);
        assert_eq!(offset_of!(YeeParams, widths), 128);
        assert_eq!(offset_of!(YeeParams, rank), 216);
        assert_eq!(offset_of!(YeeParams, descriptors), 224);
        assert_eq!(offset_of!(YeeParams, coordinate_divisors), 320);
        assert_eq!(size_of::<YeeParams>(), 416);
        assert_eq!(size_of::<SnapshotParams>(), 80);
        assert_eq!(offset_of!(MagneticParams, snapshot), 416);
        assert_eq!(size_of::<MagneticParams>(), 496);
        assert_eq!(offset_of!(PortParams, count), 88);
        assert_eq!(offset_of!(PortParams, metric), 128);
        assert_eq!(size_of::<PortParams>(), 136);
    }

    #[test]
    fn previous_e_gather_items_are_exact() {
        let e = [0.5f32, -1.25, 3.75, 9.0, -0.125];
        let (copper, ports, zero) = ([4usize, 1], [0usize, 2, 3], [1usize]);
        let (mut a, mut b, mut c) = ([0f64; 2], [0f64; 3], [0f64; 1]);
        let s = SnapshotParams {
            e: e.as_ptr(),
            copper_indices: copper.as_ptr(),
            port_indices: ports.as_ptr(),
            zero_indices: zero.as_ptr(),
            old_copper: a.as_mut_ptr(),
            old_port: b.as_mut_ptr(),
            old_zero: c.as_mut_ptr(),
            copper_count: 2,
            port_count: 3,
            zero_count: 1,
        };
        for t in 0..5 {
            // SAFETY: Host arrays hold their counts of valid indices.
            unsafe { snapshot_item(&s, t) };
        }
        assert_eq!(a, [-0.125, -1.25]);
        assert_eq!(b, [0.5, 3.75, 9.0]);
        assert_eq!(c, [-1.25]);
    }

    /// Lane-parallel products with ordered sequential sums reproduce the
    /// sequential `port::rank_one` loops bit for bit.
    #[test]
    fn split_rank_one_matches_sequential_resistor_bits() {
        for seed in 0..200u64 {
            let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
            let mut next = || {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                ((x >> 11) as f64 / (1u64 << 53) as f64) * 2. - 1.
            };
            let ne = 64;
            let n = 1 + (seed as usize % 40);
            let mut indices: Vec<usize> = (0..ne).collect();
            for k in (1..ne).rev() {
                let j = ((next() + 1.) * 0.5 * (k + 1) as f64) as usize % (k + 1);
                indices.swap(k, j);
            }
            indices.truncate(n);
            let g: Vec<f32> = (0..n).map(|_| (next() * 3.) as f32).collect();
            let cb: Vec<f32> = (0..ne).map(|_| (next().abs() * 1e-3) as f32).collect();
            let e0: Vec<f32> = (0..ne).map(|_| (next() * 7.) as f32).collect();
            let state0 = [next(), next(), next(), next(), seed as f64];
            let (resistance, source) = (50. + next(), next() * 2.);
            let mut expected_e = e0.clone();
            let mut expected = state0;
            port::rank_one(
                &indices,
                &g,
                &cb,
                &mut expected_e,
                resistance,
                source,
                &mut expected,
            );
            let mut e = e0.clone();
            let mut state = state0;
            let terms: Vec<_> = (0..n)
                .map(|j| rank_one::terms(g[j], e[indices[j]], cb[indices[j]]))
                .collect();
            let (mut free, mut beta) = (0., 0.);
            for (f, b) in &terms {
                free += *f;
                beta += *b;
            }
            let current = rank_one::current(source, resistance, state[0], free, beta);
            let mut voltages = vec![0.; n];
            for j in 0..n {
                let i = indices[j];
                let (value, v) = rank_one::commit(g[j], e[i], cb[i], current);
                e[i] = value;
                voltages[j] = v;
            }
            let mut voltage = 0.;
            for v in &voltages {
                voltage += *v;
            }
            rank_one::finish(&mut state, voltage, current, source);
            assert_eq!(
                e.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                expected_e.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(state.map(f64::to_bits), expected.map(f64::to_bits));
        }
    }
}
