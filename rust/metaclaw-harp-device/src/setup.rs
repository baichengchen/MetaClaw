//! Separately loaded scene assembly kernels (HARP-029).
//!
//! Compact one-dimensional factors use the CPU/Python operation order. Each
//! FP64 arithmetic instruction has explicit round-to-nearest semantics and
//! cannot contract into FMA. Default propagation builds expose only this ABI;
//! setup entrypoints require `setup-kernels` and the standalone example target.

/// Padding-free by-value assembly image. Null output pointers omit arrays.
/// `minimum` names two initialized positive-double bit minima (epsilon, mu);
/// `invalid` names a zeroed atomic u32. Offsets are component-major: three
/// volume offsets then three offsets per box. Electric scalars are
/// `(epsilon_r-1,sigma)` per component/box, magnetic scalars `1/mu_r-1`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct AssemblyParams {
    pub layout: [i32; 32],
    pub ne: usize,
    pub nh: usize,
    pub electric_boxes: usize,
    pub magnetic_boxes: usize,
    pub factors: *const f64,
    pub electric_offsets: *const i32,
    pub magnetic_offsets: *const i32,
    pub electric_scalars: *const f64,
    pub magnetic_scalars: *const f64,
    pub copper_flags: *const i32,
    pub mass: *mut f64,
    pub ie: *mut f64,
    pub loss: *mut f64,
    pub copper_loss: *mut f64,
    pub dielectric_loss: *mut f64,
    pub sh: *mut f64,
    pub ca64: *mut f64,
    pub cb64: *mut f64,
    pub ie32: *mut f32,
    pub sh32: *mut f32,
    pub ca32: *mut f32,
    pub cb32: *mut f32,
    pub dt: f64,
    pub minimum: *mut u64,
    pub invalid: *mut u32,
}
impl Default for AssemblyParams {
    fn default() -> Self {
        Self {
            layout: [0; 32],
            ne: 0,
            nh: 0,
            electric_boxes: 0,
            magnetic_boxes: 0,
            factors: core::ptr::null(),
            electric_offsets: core::ptr::null(),
            magnetic_offsets: core::ptr::null(),
            electric_scalars: core::ptr::null(),
            magnetic_scalars: core::ptr::null(),
            copper_flags: core::ptr::null(),
            mass: core::ptr::null_mut(),
            ie: core::ptr::null_mut(),
            loss: core::ptr::null_mut(),
            copper_loss: core::ptr::null_mut(),
            dielectric_loss: core::ptr::null_mut(),
            sh: core::ptr::null_mut(),
            ca64: core::ptr::null_mut(),
            cb64: core::ptr::null_mut(),
            ie32: core::ptr::null_mut(),
            sh32: core::ptr::null_mut(),
            ca32: core::ptr::null_mut(),
            cb32: core::ptr::null_mut(),
            dt: 0.,
            minimum: core::ptr::null_mut(),
            invalid: core::ptr::null_mut(),
        }
    }
}

/// Unique sparse PEC indices, applied after the target is zeroed. The clear
/// kernel instead uses `count` as the complete PEC length and ignores indices.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PecParams {
    pub count: usize,
    pub indices: *const usize,
    pub pec: *mut u8,
}

/// Sparse tangential magnetic states on dual-plane perfect magnetic walls.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MagneticWallParams {
    pub count: usize,
    pub indices: *const usize,
    pub sh: *mut f64,
    pub sh32: *mut f32,
}

/// Zero coupling implements the exact odd magnetic image in existing curls.
/// # Safety
/// Every sparse index is unique and in bounds for each nonnull output.
pub unsafe fn magnetic_wall_item(p: &MagneticWallParams, t: usize) {
    // SAFETY: The caller admits sparse indices and optional output extents.
    unsafe {
        let i = *p.indices.add(t);
        if !p.sh.is_null() { *p.sh.add(i) = 0.; }
        if !p.sh32.is_null() { *p.sh32.add(i) = 0.; }
    }
}

/// Unique sparse corrections. Electric correction requires mass and writes
/// optional ie/ie32; magnetic correction requires sh and writes optional sh32.
/// `invalid` is an optional zeroed atomic flag, set on derived metric failure.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SparseParams {
    pub count: usize,
    pub indices: *const usize,
    pub gamma: *const f64,
    pub mass: *mut f64,
    pub ie: *mut f64,
    pub sh: *mut f64,
    pub ie32: *mut f32,
    pub sh32: *mut f32,
    pub invalid: *mut u32,
}

/// Certified curl-bound workspace: nh rows, optional ne columns, zeroed atomic
/// maximum and optional zeroed invalid flag. Host finishes with
/// `sqrt(f64::from_bits(maximum)).next_up()`, with all-PEC handled as zero.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BoundParams {
    pub layout: [i32; 32],
    pub ne: usize,
    pub nh: usize,
    pub ie: *const f64,
    pub sh: *const f64,
    pub widths: *const f64,
    pub pec: *const u8,
    pub rows: *mut f64,
    pub columns: *mut f64,
    pub maximum: *mut u64,
    pub invalid: *mut u32,
}

macro_rules! binary {
    ($name:ident, $instruction:literal, $op:tt) => {
        #[inline(always)]
        fn $name(a: f64, b: f64) -> f64 {
            #[cfg(target_arch = "nvptx64")]
            {
                let bits: u64;
                // SAFETY: Register-only IEEE arithmetic with no memory access.
                unsafe {
                    core::arch::asm!(
                        concat!("{{ .reg .f64 x,y,r; mov.b64 x,{a}; mov.b64 y,{b}; ",
                                $instruction, " r,x,y; mov.b64 {out},r; }}"),
                        a = in(reg64) a.to_bits(), b = in(reg64) b.to_bits(),
                        out = out(reg64) bits, options(pure, nomem, nostack)
                    );
                }
                f64::from_bits(bits)
            }
            #[cfg(not(target_arch = "nvptx64"))]
            { a $op b }
        }
    };
}
binary!(add, "add.rn.f64", +);
binary!(sub, "sub.rn.f64", -);
binary!(mul, "mul.rn.f64", *);
binary!(div, "div.rn.f64", /);

#[inline(always)]
fn sqrt(x: f64) -> f64 {
    #[cfg(target_arch = "nvptx64")]
    {
        let bits: u64;
        // SAFETY: Register-only correctly rounded binary64 square root.
        unsafe {
            core::arch::asm!(
                "{{ .reg .f64 x,r; mov.b64 x,{x}; sqrt.rn.f64 r,x; mov.b64 {out},r; }}",
                x = in(reg64) x.to_bits(), out = out(reg64) bits,
                options(pure, nomem, nostack)
            );
        }
        f64::from_bits(bits)
    }
    #[cfg(not(target_arch = "nvptx64"))]
    {
        x.sqrt()
    }
}

#[inline(always)]
fn up(x: f64) -> f64 {
    // Certificate operands are nonnegative: exactly nextafter(x,+inf),
    // including zero and every subnormal rounded accumulation step.
    if x == 0. {
        f64::from_bits(1)
    } else if positive(x) {
        f64::from_bits(x.to_bits() + 1)
    } else {
        x
    }
}

#[inline(always)]
fn positive(x: f64) -> bool {
    x.is_finite() && x > 0.
}

#[inline(always)]
fn valid32(x: f64, output: *mut f32) -> bool {
    output.is_null() || ((x as f32).is_finite() && (x as f32) > 0.)
}

#[inline(always)]
fn component(l: &[i32; 32], t: usize, electric: bool) -> usize {
    let offsets = if electric {
        [l[13], l[14], l[15]]
    } else {
        [l[25], l[26], l[27]]
    };
    if t >= offsets[2] as usize {
        2
    } else if t >= offsets[1] as usize {
        1
    } else {
        0
    }
}

#[inline(always)]
fn dims(l: &[i32; 32], c: usize, electric: bool) -> [usize; 3] {
    // Fixed indices avoid materializing the full parameter layout in local
    // memory when the component is selected dynamically on the GPU.
    let v = match (electric, c) {
        (true, 0) => [l[4], l[5], l[6]],
        (true, 1) => [l[7], l[8], l[9]],
        (true, _) => [l[10], l[11], l[12]],
        (false, 0) => [l[16], l[17], l[18]],
        (false, 1) => [l[19], l[20], l[21]],
        (false, _) => [l[22], l[23], l[24]],
    };
    [v[0] as usize, v[1] as usize, v[2] as usize]
}

#[inline(always)]
fn offset(l: &[i32; 32], c: usize, electric: bool) -> usize {
    match (electric, c) {
        (true, 0) => l[13] as usize,
        (true, 1) => l[14] as usize,
        (true, _) => l[15] as usize,
        (false, 0) => l[25] as usize,
        (false, 1) => l[26] as usize,
        (false, _) => l[27] as usize,
    }
}

#[inline(always)]
fn width_offset(l: &[i32; 32], a: usize) -> usize {
    match a {
        0 => l[28] as usize,
        1 => l[29] as usize,
        _ => l[30] as usize,
    }
}

#[inline(always)]
fn coordinates(l: &[i32; 32], t: usize, c: usize, electric: bool) -> [usize; 3] {
    let t = t - offset(l, c, electric);
    let d = dims(l, c, electric);
    [t / (d[1] * d[2]), (t / d[2]) % d[1], t % d[2]]
}

#[inline(always)]
fn state(l: &[i32; 32], c: usize, q: [usize; 3], electric: bool) -> usize {
    let d = dims(l, c, electric);
    offset(l, c, electric) + (q[0] * d[1] + q[1]) * d[2] + q[2]
}

#[inline(always)]
unsafe fn product(f: *const f64, o: *const i32, q: [usize; 3]) -> f64 {
    // SAFETY: Host admitted all 1D offsets and component coordinate extents.
    unsafe {
        mul(
            mul(
                *f.add(*o as usize + q[0]),
                *f.add(*o.add(1) as usize + q[1]),
            ),
            *f.add(*o.add(2) as usize + q[2]),
        )
    }
}

#[inline(always)]
unsafe fn store<T>(out: *mut T, i: usize, value: T) {
    if !out.is_null() {
        // SAFETY: Caller admits the nonnull output extent and unique writer.
        unsafe {
            *out.add(i) = value;
        }
    }
}

#[inline(always)]
unsafe fn coefficient_output(p: &AssemblyParams, e: usize, loss: f64) -> bool {
    if p.ca64.is_null() && p.cb64.is_null() && p.ca32.is_null() && p.cb32.is_null() {
        return true;
    }
    let x = div(mul(p.dt, loss), 2.);
    let denom = add(1., x);
    let ca = div(sub(1., x), denom);
    let cb = div(p.dt, denom);
    // SAFETY: The caller admitted optional coefficient outputs with ne extent.
    unsafe {
        store(p.ca64, e, ca);
        store(p.cb64, e, cb);
        store(p.ca32, e, ca as f32);
        store(p.cb32, e, cb as f32);
    }
    ca.is_finite()
        && positive(cb)
        && (p.ca32.is_null() || (ca as f32).is_finite())
        && valid32(cb, p.cb32)
}

/// One electric state, returning epsilon or NaN on invalid derived metrics.
///
/// # Safety
/// `e < p.ne`; all input tables and nonnull outputs have admitted extents.
/// Outputs are disjoint from inputs and each other, with one writer per state.
#[inline(always)]
pub unsafe fn electric_item(p: &AssemblyParams, e: usize) -> f64 {
    // SAFETY: The function contract supplies all pointer extents and writers.
    unsafe {
        let c = component(&p.layout, e, true);
        let q = coordinates(&p.layout, e, c, true);
        let o = p.electric_offsets.add(c * 3 * (1 + p.electric_boxes));
        let volume = product(p.factors, o, q);
        let mut eps = 1.;
        let mut sigma = 0.;
        let mut copper = 0.;
        for b in 0..p.electric_boxes {
            let fraction = product(p.factors, o.add(3 + 3 * b), q);
            let s = p.electric_scalars.add(2 * (c * p.electric_boxes + b));
            eps = add(eps, mul(*s, fraction));
            let contribution = mul(*s.add(1), fraction);
            if *p.copper_flags.add(b) == 0 {
                sigma = add(sigma, contribution);
            } else {
                copper = add(copper, contribution);
            }
        }
        let scaled = mul(8.854_187_812_8e-12, eps);
        let mass = mul(scaled, volume);
        let ie = div(1., sqrt(mass));
        let loss = div(add(sigma, copper), scaled);
        store(p.mass, e, mass);
        store(p.ie, e, ie);
        store(p.ie32, e, ie as f32);
        store(p.loss, e, loss);
        store(p.copper_loss, e, div(copper, scaled));
        store(p.dielectric_loss, e, div(sigma, scaled));
        let coefficients_valid = coefficient_output(p, e, loss);
        if positive(eps)
            && positive(mass)
            && positive(ie)
            && valid32(ie, p.ie32)
            && loss.is_finite()
            && loss >= 0.
            && coefficients_valid
        {
            eps
        } else {
            f64::NAN
        }
    }
}

/// One magnetic state, returning mu or NaN on invalid derived metrics.
///
/// # Safety
/// `h < p.nh`; input tables and nonnull magnetic outputs have admitted extents,
/// disjoint arrays and one writer per magnetic state.
#[inline(always)]
pub unsafe fn magnetic_item(p: &AssemblyParams, h: usize) -> f64 {
    // SAFETY: The function contract supplies every pointer extent and writer.
    unsafe {
        let c = component(&p.layout, h, false);
        let q = coordinates(&p.layout, h, c, false);
        let o = p.magnetic_offsets.add(c * 3 * (1 + p.magnetic_boxes));
        let volume = product(p.factors, o, q);
        let mut inverse_mu = 1.;
        for b in 0..p.magnetic_boxes {
            inverse_mu = add(
                inverse_mu,
                mul(
                    *p.magnetic_scalars.add(c * p.magnetic_boxes + b),
                    product(p.factors, o.add(3 + 3 * b), q),
                ),
            );
        }
        let mu = div(1., inverse_mu);
        let sh = sqrt(div(volume, mul(1.256_637_062_12e-6, mu)));
        store(p.sh, h, sh);
        store(p.sh32, h, sh as f32);
        if positive(mu) && positive(sh) && valid32(sh, p.sh32) {
            mu
        } else {
            f64::NAN
        }
    }
}

/// Apply one sparse electric correction, returning derived metric validity.
///
/// # Safety
/// `t < count`; indices are unique/in bounds, gamma positive finite, and mass
/// plus each nonnull ie/ie32 output has an admitted, disjoint extent.
#[inline(always)]
pub unsafe fn correct_electric_item(p: &SparseParams, t: usize) -> bool {
    // SAFETY: The function contract admits unique in-bounds sparse writers.
    unsafe {
        let e = *p.indices.add(t);
        let mass = mul(*p.mass.add(e), *p.gamma.add(t));
        let ie = div(1., sqrt(mass));
        *p.mass.add(e) = mass;
        store(p.ie, e, ie);
        store(p.ie32, e, ie as f32);
        positive(mass) && positive(ie) && valid32(ie, p.ie32)
    }
}

/// Apply one sparse magnetic correction, returning derived metric validity.
///
/// # Safety
/// `t < count`; indices are unique/in bounds, gamma positive finite, and sh
/// plus the optional sh32 output have admitted, disjoint extents.
#[inline(always)]
pub unsafe fn correct_magnetic_item(p: &SparseParams, t: usize) -> bool {
    // SAFETY: The function contract admits unique in-bounds sparse writers.
    unsafe {
        let h = *p.indices.add(t);
        let sh = mul(*p.sh.add(h), sqrt(*p.gamma.add(t)));
        *p.sh.add(h) = sh;
        store(p.sh32, h, sh as f32);
        positive(sh) && valid32(sh, p.sh32)
    }
}

#[inline(always)]
unsafe fn bound_coefficient(p: &BoundParams, e: usize, h: usize, w: usize) -> f64 {
    // SAFETY: Bound stencil addresses lie within the admitted layout arrays.
    unsafe {
        let value = up(div(up(mul(*p.ie.add(e), *p.sh.add(h))), *p.widths.add(w)));
        if *p.pec.add(e) != 0 { 0. } else { value }
    }
}

/// Magnetic gather of `abs(C_free) @ 1`, in the CPU scatter's operation order.
///
/// # Safety
/// `h < p.nh`; layout, positive finite metrics and PEC extents are admitted.
#[inline(always)]
pub unsafe fn bound_row_item(p: &BoundParams, h: usize) -> f64 {
    // SAFETY: The contract admits every derived E and width stencil address.
    unsafe {
        let a = component(&p.layout, h, false);
        let j = coordinates(&p.layout, h, a, false);
        let hd = dims(&p.layout, a, false);
        let mut sum = 0.;
        if j[a] >= 1 && j[a] + 1 < hd[a] {
            for c in 0..3 {
                if c == a {
                    continue;
                }
                let b = 3 - a - c;
                let ed = dims(&p.layout, c, true);
                for shift in 0..2 {
                    if shift == 0 && j[b] == 0 {
                        continue;
                    }
                    let mut i = j;
                    i[a] -= 1;
                    i[b] = if shift == 0 { j[b] - 1 } else { j[b] };
                    if i[b] >= ed[b] {
                        continue;
                    }
                    let e = state(&p.layout, c, i, true);
                    let w = width_offset(&p.layout, b) + j[b];
                    sum = up(add(sum, bound_coefficient(p, e, h, w)));
                }
            }
        }
        sum
    }
}

/// Electric column of `abs(C_free).T @ rows`, ascending H component then shift.
///
/// # Safety
/// `e < p.ne`; layout, positive finite metrics, PEC and completed nh rows are
/// admitted. This routine returns a scalar without writing output pointers.
#[inline(always)]
pub unsafe fn bound_column_item(p: &BoundParams, e: usize) -> f64 {
    // SAFETY: The contract admits every derived H and width stencil address.
    unsafe {
        let c = component(&p.layout, e, true);
        let i = coordinates(&p.layout, e, c, true);
        let mut sum = 0.;
        for a in 0..3 {
            if a == c {
                continue;
            }
            let b = 3 - a - c;
            for shift in 0..2 {
                let mut j = i;
                j[a] += 1;
                j[b] += usize::from(shift == 0);
                let h = state(&p.layout, a, j, false);
                let w = width_offset(&p.layout, b) + j[b];
                sum = up(add(
                    sum,
                    up(mul(bound_coefficient(p, e, h, w), *p.rows.add(h))),
                ));
            }
        }
        sum
    }
}

#[cfg(all(target_arch = "nvptx64", feature = "setup-kernels"))]
mod kernels {
    use super::*;
    use core::arch::nvptx::{_block_dim_x, _block_idx_x, _thread_idx_x};
    #[inline(always)]
    fn thread() -> usize {
        // SAFETY: Read-only kernel special registers.
        unsafe { _block_idx_x() as usize * _block_dim_x() as usize + _thread_idx_x() as usize }
    }
    #[inline(always)]
    fn shuffle_down(value: u64, offset: u32) -> u64 {
        let lo: u32;
        let hi: u32;
        // SAFETY: Every lane of a full warp executes these register shuffles.
        unsafe {
            core::arch::asm!(
                "shfl.sync.down.b32 {lo}, {x}, {offset}, 31, -1;",
                "shfl.sync.down.b32 {hi}, {y}, {offset}, 31, -1;",
                x = in(reg32) value as u32, y = in(reg32) (value >> 32) as u32,
                offset = in(reg32) offset, lo = out(reg32) lo, hi = out(reg32) hi,
                options(pure, nomem, nostack)
            );
        }
        u64::from(lo) | (u64::from(hi) << 32)
    }
    #[inline(always)]
    fn reduce_step<const MAX: bool>(value: u64, shift: u32) -> u64 {
        let other = shuffle_down(value, shift);
        if MAX {
            value.max(other)
        } else {
            value.min(other)
        }
    }
    #[inline(always)]
    unsafe fn reduce<const MAX: bool>(mut value: u64, output: *mut u64) {
        // Fixed shifts avoid LLVM lowering an array iterator to a per-thread
        // local-memory table. All lanes execute all five exact integer steps.
        value = reduce_step::<MAX>(value, 16);
        value = reduce_step::<MAX>(value, 8);
        value = reduce_step::<MAX>(value, 4);
        value = reduce_step::<MAX>(value, 2);
        value = reduce_step::<MAX>(value, 1);
        // SAFETY: Full warps participate. Lane zero accesses one aligned
        // initialized device atomic; its monotone relaxed read only filters
        // redundant updates and cannot suppress a necessary min/max update.
        unsafe {
            if !output.is_null() && _thread_idx_x() & 31 == 0 {
                let current: u64;
                core::arch::asm!(
                    "ld.relaxed.gpu.global.u64 {current}, [{address}];",
                    address = in(reg64) output as u64, current = out(reg64) current,
                    options(nostack)
                );
                if MAX && value > current {
                    core::arch::asm!(
                        "{{ .reg .u64 old; atom.global.max.u64 old,[{address}],{value}; }}",
                        address = in(reg64) output as u64, value = in(reg64) value,
                        options(nostack)
                    );
                } else if !MAX && value < current {
                    core::arch::asm!(
                        "{{ .reg .u64 old; atom.global.min.u64 old,[{address}],{value}; }}",
                        address = in(reg64) output as u64, value = in(reg64) value,
                        options(nostack)
                    );
                }
            }
        }
    }
    #[inline(always)]
    unsafe fn invalid(output: *mut u32) {
        if !output.is_null() {
            // SAFETY: Host supplies one aligned initialized device atomic flag.
            unsafe {
                core::arch::asm!(
                    "{{ .reg .b32 old; atom.global.or.b32 old,[{address}],1; }}",
                    address = in(reg64) output as u64, options(nostack)
                );
            }
        }
    }

    /// # Safety
    /// Admitted assembly, unique outputs, full warps (block width multiple32).
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_setup_electric(p: AssemblyParams) {
        let e = thread();
        let mut key = f64::INFINITY.to_bits();
        // SAFETY: Contract admits pointers; all lanes, including tail lanes,
        // participate in the reduction with neutral +infinity.
        unsafe {
            if e < p.ne {
                let epsilon = electric_item(&p, e);
                if positive(epsilon) {
                    key = epsilon.to_bits();
                } else {
                    invalid(p.invalid);
                }
            }
            reduce::<false>(key, p.minimum);
        }
    }
    /// # Safety
    /// Admitted magnetic assembly and full warps, with unique output elements.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_setup_magnetic(p: AssemblyParams) {
        let h = thread();
        let mut key = f64::INFINITY.to_bits();
        // SAFETY: Contract admits pointers and neutral tail-lane reduction.
        unsafe {
            if h < p.nh {
                let mu = magnetic_item(&p, h);
                if positive(mu) {
                    key = mu.to_bits();
                } else {
                    invalid(p.invalid);
                }
            }
            let minimum = if p.minimum.is_null() {
                p.minimum
            } else {
                p.minimum.add(1)
            };
            reduce::<false>(key, minimum);
        }
    }
    /// # Safety
    /// Resident ne loss entries and each optional coefficient output admitted.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_setup_coefficients(p: AssemblyParams) {
        let e = thread();
        // SAFETY: Each admitted coefficient output element has one writer.
        unsafe {
            if e < p.ne {
                let loss = *p.loss.add(e);
                if !coefficient_output(&p, e, loss) || !loss.is_finite() || loss < 0. {
                    invalid(p.invalid);
                }
                if !p.ie.is_null() {
                    let ie = *p.ie.add(e);
                    store(p.ie32, e, ie as f32);
                    if !positive(ie) || !valid32(ie, p.ie32) {
                        invalid(p.invalid);
                    }
                }
            }
        }
    }
    /// # Safety
    /// Admitted nh FP64 sh values and optional FP32 output.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_setup_cast_magnetic(p: AssemblyParams) {
        let h = thread();
        // SAFETY: Each output below nh has one uniquely owned writer.
        unsafe {
            if h < p.nh {
                let sh = *p.sh.add(h);
                store(p.sh32, h, sh as f32);
                if !positive(sh) || !valid32(sh, p.sh32) {
                    invalid(p.invalid);
                }
            }
        }
    }
    /// # Safety
    /// One count-byte PEC allocation, no other concurrent writer.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_setup_clear_pec(p: PecParams) {
        let t = thread();
        // SAFETY: Each t below count names a unique admitted PEC byte.
        unsafe {
            if t < p.count {
                *p.pec.add(t) = 0;
            }
        }
    }
    /// # Safety
    /// Unique, in-bounds sparse indices and an already zeroed PEC allocation.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_setup_pec(p: PecParams) {
        let t = thread();
        // SAFETY: Each sparse index names one uniquely owned admitted byte.
        unsafe {
            if t < p.count {
                *p.pec.add(*p.indices.add(t)) = 1;
            }
        }
    }
    /// # Safety
    /// Unique in-bounds wall indices and admitted optional magnetic arrays.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_setup_magnetic_wall(p: MagneticWallParams) {
        let t = thread();
        if t < p.count {
            // SAFETY: Host validates every sparse writer before dispatch.
            unsafe { magnetic_wall_item(&p, t) };
        }
    }
    /// # Safety
    /// Admitted unique sparse electric indices, positive gamma and metrics.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_setup_correct_electric(p: SparseParams) {
        let t = thread();
        // SAFETY: Contract admits each sparse writer; derived overflow is flagged.
        unsafe {
            if t < p.count && !correct_electric_item(&p, t) {
                invalid(p.invalid);
            }
        }
    }
    /// # Safety
    /// Admitted unique sparse magnetic indices, positive gamma and metrics.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_setup_correct_magnetic(p: SparseParams) {
        let t = thread();
        // SAFETY: Contract admits each sparse writer; derived overflow is flagged.
        unsafe {
            if t < p.count && !correct_magnetic_item(&p, t) {
                invalid(p.invalid);
            }
        }
    }
    /// # Safety
    /// Admitted bound inputs and unique nh rows, completed before columns launch.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_setup_bound_rows(p: BoundParams) {
        let h = thread();
        // SAFETY: Each h below nh owns one admitted magnetic row output.
        unsafe {
            if h < p.nh {
                let row = bound_row_item(&p, h);
                *p.rows.add(h) = row;
                if !row.is_finite() {
                    invalid(p.invalid);
                }
            }
        }
    }
    /// # Safety
    /// Completed rows, zeroed maximum, optional columns and full 32-lane warps.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_setup_bound_columns(p: BoundParams) {
        let e = thread();
        let mut bits = 0;
        // SAFETY: Each column has one writer; all tail lanes contribute neutral0.
        unsafe {
            if e < p.ne {
                let column = bound_column_item(&p, e);
                store(p.columns, e, column);
                bits = column.to_bits();
                if !column.is_finite() {
                    invalid(p.invalid);
                }
            }
            reduce::<true>(bits, p.maximum);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn parameter_images_have_no_padding_and_match_the_device_word_abi() {
        assert_eq!(core::mem::size_of::<usize>(), 8);
        assert_eq!(core::mem::align_of::<AssemblyParams>(), 8);
        assert_eq!(core::mem::size_of::<AssemblyParams>(), 328);
        assert_eq!(core::mem::offset_of!(AssemblyParams, ne), 128);
        assert_eq!(core::mem::offset_of!(AssemblyParams, factors), 160);
        assert_eq!(core::mem::offset_of!(AssemblyParams, invalid), 320);
        assert_eq!(core::mem::size_of::<SparseParams>(), 72);
        assert_eq!(core::mem::offset_of!(SparseParams, invalid), 64);
        assert_eq!(core::mem::size_of::<PecParams>(), 24);
        assert_eq!(core::mem::size_of::<BoundParams>(), 208);
        assert_eq!(core::mem::offset_of!(BoundParams, invalid), 200);
    }

    #[test]
    fn every_gathered_bound_column_matches_the_cpu_scatter_on_nonuniform_pec_grid() {
        let l = metaclaw_harp::Layout::new([4, 5, 6]).unwrap();
        let ne = l.count(true);
        let nh = l.count(false);
        let ie: Vec<_> = (0..ne).map(|i| 0.17 + (i % 19) as f64 * 0.1234).collect();
        let sh: Vec<_> = (0..nh).map(|i| 0.23 + (i % 23) as f64 * 0.0987).collect();
        let widths: Vec<_> = (0..15)
            .map(|i| 0.00037 + (i + 1) as f64 * 0.00029)
            .collect();
        let pec: Vec<_> = (0..ne)
            .map(|i| u8::from(i % 7 == 0 || i % 13 == 4))
            .collect();
        let mut expected = vec![0.; ne];
        let bound = metaclaw_harp::edge_hodge::curl_norm_bound_with_columns(
            &l,
            &ie,
            &sh,
            &widths,
            &pec,
            &mut expected,
        )
        .unwrap();
        let mut rows = vec![0.; nh];
        let mut layout = [0; 32];
        layout[..31].copy_from_slice(&l.v);
        let p = BoundParams {
            layout,
            ne,
            nh,
            ie: ie.as_ptr(),
            sh: sh.as_ptr(),
            widths: widths.as_ptr(),
            pec: pec.as_ptr(),
            rows: rows.as_mut_ptr(),
            columns: core::ptr::null_mut(),
            maximum: core::ptr::null_mut(),
            invalid: core::ptr::null_mut(),
        };
        for h in 0..nh {
            // SAFETY: Admitted layout and exact metric/row extents; each row is
            // unique. Use the same raw allocation tag for writes and later reads.
            unsafe { *p.rows.add(h) = bound_row_item(&p, h) };
        }
        let mut largest = 0f64;
        for (e, reference) in expected.iter().enumerate() {
            // SAFETY: Every row is complete and every input extent matches layout.
            let column = unsafe { bound_column_item(&p, e) };
            assert_eq!(reference.to_bits(), column.to_bits(), "column {e}");
            largest = largest.max(column);
        }
        assert_eq!(bound.to_bits(), largest.sqrt().next_up().to_bits());
    }

    #[test]
    fn sparse_derived_overflow_and_float32_overflow_refuse() {
        let indices = [0usize];
        let gamma = [1e300];
        let mut mass = [1e300];
        let mut sh = [1e300];
        let mut ie = [0.];
        let mut ie32 = [0.];
        let p = SparseParams {
            count: 1,
            indices: indices.as_ptr(),
            gamma: gamma.as_ptr(),
            mass: mass.as_mut_ptr(),
            ie: ie.as_mut_ptr(),
            sh: sh.as_mut_ptr(),
            ie32: ie32.as_mut_ptr(),
            sh32: core::ptr::null_mut(),
            invalid: core::ptr::null_mut(),
        };
        // SAFETY: One unique in-bounds sparse index and valid pointer extents.
        assert!(!unsafe { correct_electric_item(&p, 0) });
        // SAFETY: Same exact extents, this time testing magnetic derived overflow.
        assert!(!unsafe { correct_magnetic_item(&p, 0) });
        // SAFETY: Reuse the admitted raw writer without creating an overlapping
        // mutable reference while the descriptor remains live.
        unsafe { *p.mass = 1e-100 };
        let gamma = [1.];
        let p = SparseParams {
            gamma: gamma.as_ptr(),
            ..p
        };
        // SAFETY: Same unique exact extents; finite FP64 ie exceeds FP32 range.
        assert!(!unsafe { correct_electric_item(&p, 0) });
        assert!(ie[0].is_finite());
        assert!(ie32[0].is_infinite());
    }
}
