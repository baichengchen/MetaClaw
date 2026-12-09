//! Unit-cell kernels: binary64 Yee update of one laterally periodic cell with
//! general per-edge E coefficients (PEC edges have `ca = cb = 0`), x/y wrap,
//! z CPML (optional at the bottom, PEC wall otherwise), a uniform soft source
//! plane, plane-mean observation series and the stop-rule energy.
//!
//! The same cell functions run on the host (CPU executor, tests) and as
//! NVPTX kernels. Each function writes only words owned by its own thread
//! index, so any partition of the index range is race free: the E stage
//! writes E and E-side psi and reads H; the H stage is the mirror image; the
//! observation and energy stages only read fields.
//! A completed update is not a convergence or scientific result.
use metaclaw_harp::unit_cell::abi::{
    CellDescriptor, PARTIAL_RING, SERIES_WORDS, flag, ptr, z_slot,
};

#[inline(always)]
unsafe fn rd(base: u64, index: usize) -> f64 {
    // SAFETY: the caller guarantees `base` names a live f64 array longer than `index`.
    unsafe { *(base as *const f64).add(index) }
}

#[inline(always)]
unsafe fn wr(base: u64, index: usize, value: f64) {
    // SAFETY: the caller guarantees `base` names a live f64 array longer than
    // `index` and that this thread is the only writer of that word.
    unsafe { *(base as *mut f64).add(index) = value }
}

/// One CPML memory update: returns the new psi and stores it.
#[inline(always)]
unsafe fn psi(base: u64, index: usize, b: f64, c: f64, difference: f64) -> f64 {
    // SAFETY: as `rd` and `wr`.
    unsafe {
        let value = b * rd(base, index) + c * difference;
        wr(base, index, value);
        value
    }
}

/// Lateral neighbours of mesh column `col = i * ny + j` with periodic wrap.
#[derive(Clone, Copy)]
struct Columns {
    im: usize,
    ip: usize,
    jm: usize,
    jp: usize,
}

#[inline(always)]
fn columns(col: usize, nx: usize, ny: usize) -> Columns {
    let i = col / ny;
    let j = col - i * ny;
    Columns {
        im: if i == 0 {
            col + (nx - 1) * ny
        } else {
            col - ny
        },
        ip: if i == nx - 1 { j } else { col + ny },
        jm: if j == 0 { col + ny - 1 } else { col - 1 },
        jp: if j == ny - 1 { col + 1 - ny } else { col + 1 },
    }
}

/// E update of field index `index` at step row `row`.
///
/// # Safety
/// `d` must describe live arrays of the documented extents (`abi`), and
/// `row` must be inside the pulse table. `index` is the only writer of its
/// E and psi words; no H word is written during this stage.
pub unsafe fn e_cell(d: &CellDescriptor, row: u64, index: u64) {
    let (nx, ny, nz) = (d.nx as usize, d.ny as usize, d.nz as usize);
    let nzp = nz + 1;
    if index >= (nx * ny * nzp) as u64 {
        return;
    }
    let index = index as usize;
    let col = index / nzp;
    let k = index - col * nzp;
    let n = columns(col, nx, ny);
    let (lo, hi) = (d.pz_lo as usize, d.pz_hi as usize);
    let np = lo + hi;
    let (mat_lo, mat_hi) = (d.mat_lo as usize, d.mat_hi as usize);
    let stored = k >= mat_lo && k < mat_hi;
    let m = if stored {
        col * (mat_hi - mat_lo) + (k - mat_lo)
    } else {
        0
    };
    let c = index;
    let c_im = n.im * nzp + k;
    let c_jm = n.jm * nzp + k;
    let p = &d.ptr;
    // SAFETY: the caller's descriptor contract covers every index used here.
    unsafe {
        let hx_c = rd(p[ptr::HX], c);
        let hy_c = rd(p[ptr::HY], c);
        let hz_c = rd(p[ptr::HZ], c);
        let source = k == d.k_src as usize;
        let source_y = d.flags & flag::SOURCE_Y != 0;
        let slot = z_slot(k, nz, lo, hi);
        if k > 0 && k < nz {
            // Ex at (i+1/2, j, k).
            let dhz = hz_c - rd(p[ptr::HZ], c_jm);
            let dhy = hy_c - rd(p[ptr::HY], c - 1);
            let mut curl = dhz * d.idy - dhy * rd(p[ptr::IK_E], k);
            if let Some(s) = slot {
                curl -= psi(
                    p[ptr::PSI_EX_Z],
                    col * np + s,
                    rd(p[ptr::B_E], k),
                    rd(p[ptr::C_E], k),
                    dhy * d.idz,
                );
            }
            let (ca, cb) = if stored {
                (rd(p[ptr::CAX], m), rd(p[ptr::CBX], m))
            } else {
                (1.0, d.cb0)
            };
            let mut e = ca * rd(p[ptr::EX], c) + cb * curl;
            if source && !source_y {
                e += rd(p[ptr::PULSE], row as usize);
            }
            wr(p[ptr::EX], c, e);
            // Ey at (i, j+1/2, k).
            let dhx = hx_c - rd(p[ptr::HX], c - 1);
            let dhz = hz_c - rd(p[ptr::HZ], c_im);
            let mut curl = dhx * rd(p[ptr::IK_E], k) - dhz * d.idx;
            if let Some(s) = slot {
                curl += psi(
                    p[ptr::PSI_EY_Z],
                    col * np + s,
                    rd(p[ptr::B_E], k),
                    rd(p[ptr::C_E], k),
                    dhx * d.idz,
                );
            }
            let (ca, cb) = if stored {
                (rd(p[ptr::CAY], m), rd(p[ptr::CBY], m))
            } else {
                (1.0, d.cb0)
            };
            let mut e = ca * rd(p[ptr::EY], c) + cb * curl;
            if source && source_y {
                e += rd(p[ptr::PULSE], row as usize);
            }
            wr(p[ptr::EY], c, e);
        }
        // Ez at (i, j, k+1/2).
        if k < nz {
            let dhy = hy_c - rd(p[ptr::HY], c_im);
            let dhx = hx_c - rd(p[ptr::HX], c_jm);
            let curl = dhy * d.idx - dhx * d.idy;
            let (ca, cb) = if stored {
                (rd(p[ptr::CAZ], m), rd(p[ptr::CBZ], m))
            } else {
                (1.0, d.cb0)
            };
            wr(p[ptr::EZ], c, ca * rd(p[ptr::EZ], c) + cb * curl);
        }
    }
}

/// H update of field index `index`.
///
/// # Safety
/// As [`e_cell`], with E and H exchanged.
pub unsafe fn h_cell(d: &CellDescriptor, index: u64) {
    let (nx, ny, nz) = (d.nx as usize, d.ny as usize, d.nz as usize);
    let nzp = nz + 1;
    if index >= (nx * ny * nzp) as u64 {
        return;
    }
    let index = index as usize;
    let col = index / nzp;
    let k = index - col * nzp;
    let n = columns(col, nx, ny);
    let (lo, hi) = (d.pz_lo as usize, d.pz_hi as usize);
    let np = lo + hi;
    let c = index;
    let c_ip = n.ip * nzp + k;
    let c_jp = n.jp * nzp + k;
    let p = &d.ptr;
    // SAFETY: the caller's descriptor contract covers every index used here.
    unsafe {
        let ex_c = rd(p[ptr::EX], c);
        let ey_c = rd(p[ptr::EY], c);
        let ez_c = rd(p[ptr::EZ], c);
        if k < nz {
            let slot = z_slot(k, nz, lo, hi);
            // Hx at (i, j+1/2, k+1/2).
            let dez = rd(p[ptr::EZ], c_jp) - ez_c;
            let dey = rd(p[ptr::EY], c + 1) - ey_c;
            let mut curl = dez * d.idy - dey * rd(p[ptr::IK_H], k);
            if let Some(s) = slot {
                curl -= psi(
                    p[ptr::PSI_HX_Z],
                    col * np + s,
                    rd(p[ptr::B_H], k),
                    rd(p[ptr::C_H], k),
                    dey * d.idz,
                );
            }
            wr(p[ptr::HX], c, rd(p[ptr::HX], c) - d.dth * curl);
            // Hy at (i+1/2, j, k+1/2).
            let dex = rd(p[ptr::EX], c + 1) - ex_c;
            let dez = rd(p[ptr::EZ], c_ip) - ez_c;
            let mut curl = dex * rd(p[ptr::IK_H], k) - dez * d.idx;
            if let Some(s) = slot {
                curl += psi(
                    p[ptr::PSI_HY_Z],
                    col * np + s,
                    rd(p[ptr::B_H], k),
                    rd(p[ptr::C_H], k),
                    dex * d.idz,
                );
            }
            wr(p[ptr::HY], c, rd(p[ptr::HY], c) - d.dth * curl);
        }
        // Hz at (i+1/2, j+1/2, k).
        let dey = rd(p[ptr::EY], c_ip) - ey_c;
        let dex = rd(p[ptr::EX], c_jp) - ex_c;
        let curl = dey * d.idx - dex * d.idy;
        wr(p[ptr::HZ], c, rd(p[ptr::HZ], c) - d.dth * curl);
    }
}

/// Sums over `j` of Ex and Ey on the reflection and transmission planes for
/// mesh row `i`, stored in ring slot `row % PARTIAL_RING`.
///
/// # Safety
/// As [`e_cell`]; PARTIAL has `PARTIAL_RING * nx * SERIES_WORDS` words; no
/// E word is written meanwhile.
pub unsafe fn rows(d: &CellDescriptor, row: u64, i: u64) {
    let (nx, ny) = (d.nx as usize, d.ny as usize);
    if i >= nx as u64 {
        return;
    }
    let i = i as usize;
    let nzp = d.nz as usize + 1;
    let (kr, kt) = (d.k_refl as usize, d.k_trans as usize);
    let p = &d.ptr;
    // SAFETY: the caller's descriptor contract covers every index used here.
    unsafe {
        let mut s = [0.0f64; SERIES_WORDS];
        let mut j = 0;
        while j < ny {
            let base = (i * ny + j) * nzp;
            s[0] += rd(p[ptr::EX], base + kr);
            s[1] += rd(p[ptr::EY], base + kr);
            s[2] += rd(p[ptr::EX], base + kt);
            s[3] += rd(p[ptr::EY], base + kt);
            j += 1;
        }
        let slot = row as usize % PARTIAL_RING;
        let o = (slot * nx + i) * SERIES_WORDS;
        let mut w = 0;
        while w < SERIES_WORDS {
            wr(p[ptr::PARTIAL], o + w, s[w]);
            w += 1;
        }
    }
}

/// Fold the ring rows `first..first + count` into the series: thread `t`
/// writes word `t % SERIES_WORDS` of step `first + t / SERIES_WORDS`.
///
/// # Safety
/// As [`rows`]; `count <= PARTIAL_RING`, every folded row was written by
/// [`rows`] since its slot was last folded, and SERIES holds the row.
pub unsafe fn series(d: &CellDescriptor, first: u64, count: u64, t: u64) {
    if t >= count * SERIES_WORDS as u64 {
        return;
    }
    let nx = d.nx as usize;
    let r = first as usize + t as usize / SERIES_WORDS;
    let w = t as usize % SERIES_WORDS;
    let slot = r % PARTIAL_RING;
    let p = &d.ptr;
    // SAFETY: the caller's descriptor contract covers every index used here.
    unsafe {
        let mut sum = 0.0;
        let mut i = 0;
        while i < nx {
            sum += rd(p[ptr::PARTIAL], (slot * nx + i) * SERIES_WORDS + w);
            i += 1;
        }
        wr(p[ptr::SERIES], r * SERIES_WORDS + w, sum * d.inv_columns);
    }
}

/// Stop-rule energy of one mesh column: `sum_k |E|^2 + eta0^2 |H|^2`.
///
/// # Safety
/// As [`e_cell`]; ENERGY has one word per column; no field word is written
/// meanwhile.
pub unsafe fn energy_column(d: &CellDescriptor, col: u64) {
    let nzp = d.nz as usize + 1;
    if col >= d.nx * d.ny {
        return;
    }
    let col = col as usize;
    let p = &d.ptr;
    // SAFETY: the caller's descriptor contract covers every index used here.
    unsafe {
        let (mut e2, mut h2) = (0.0, 0.0);
        let mut k = 0;
        while k < nzp {
            let c = col * nzp + k;
            let (ex, ey, ez) = (rd(p[ptr::EX], c), rd(p[ptr::EY], c), rd(p[ptr::EZ], c));
            let (hx, hy, hz) = (rd(p[ptr::HX], c), rd(p[ptr::HY], c), rd(p[ptr::HZ], c));
            e2 += ex * ex + ey * ey + ez * ez;
            h2 += hx * hx + hy * hy + hz * hz;
            k += 1;
        }
        wr(p[ptr::ENERGY], col, e2 + d.eta0_sq * h2);
    }
}

/// Completed steps held in the STEP word (graph-driven stepping).
///
/// # Safety
/// `d.ptr[STEP]` names a live one-word array.
#[inline(always)]
pub unsafe fn step_counter(d: &CellDescriptor) -> u64 {
    // SAFETY: the caller's descriptor contract covers the STEP word.
    unsafe { rd(d.ptr[ptr::STEP], 0) as u64 }
}

/// Advance the STEP word by one (thread 0 only).
///
/// # Safety
/// As [`step_counter`]; no other stage reads STEP while this runs.
pub unsafe fn advance(d: &CellDescriptor, t: u64) {
    if t == 0 {
        // SAFETY: the caller's descriptor contract covers the STEP word.
        unsafe { wr(d.ptr[ptr::STEP], 0, rd(d.ptr[ptr::STEP], 0) + 1.0) }
    }
}

#[cfg(target_arch = "nvptx64")]
mod entry {
    use super::*;
    use core::arch::nvptx::{_block_dim_x, _block_idx_x, _thread_idx_x};

    #[inline(always)]
    unsafe fn thread() -> u64 {
        // SAFETY: special registers are readable inside an NVPTX kernel.
        unsafe { _block_idx_x() as u64 * _block_dim_x() as u64 + _thread_idx_x() as u64 }
    }

    /// # Safety
    /// Host-validated descriptor and step row; one thread per field index.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_unit_cell_e(view: *const CellDescriptor, row: u64) {
        // SAFETY: the host owns the validated descriptor for this launch.
        unsafe { e_cell(&*view, row, thread()) }
    }

    /// # Safety
    /// Host-validated descriptor; one thread per field index.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_unit_cell_h(view: *const CellDescriptor) {
        // SAFETY: the host owns the validated descriptor for this launch.
        unsafe { h_cell(&*view, thread()) }
    }

    /// # Safety
    /// Host-validated descriptor and step row; one thread per mesh row `i`.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_unit_cell_rows(view: *const CellDescriptor, row: u64) {
        // SAFETY: the host owns the validated descriptor for this launch.
        unsafe { rows(&*view, row, thread()) }
    }

    /// # Safety
    /// Host-validated descriptor and ring rows; `SERIES_WORDS` threads per row.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_unit_cell_series(
        view: *const CellDescriptor,
        first: u64,
        count: u64,
    ) {
        // SAFETY: the host owns the validated descriptor for this launch.
        unsafe { series(&*view, first, count, thread()) }
    }

    /// # Safety
    /// Host-validated descriptor; one thread per mesh column.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_unit_cell_energy(view: *const CellDescriptor) {
        // SAFETY: the host owns the validated descriptor for this launch.
        unsafe { energy_column(&*view, thread()) }
    }

    /// E update at the step row held in the STEP word.
    ///
    /// # Safety
    /// As `harp_unit_cell_e`; the STEP word is inside the pulse table.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_unit_cell_e_counted(view: *const CellDescriptor) {
        // SAFETY: the host owns the validated descriptor for this launch.
        unsafe { e_cell(&*view, step_counter(&*view), thread()) }
    }

    /// Row sums at the step row held in the STEP word.
    ///
    /// # Safety
    /// As `harp_unit_cell_rows`.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_unit_cell_rows_counted(view: *const CellDescriptor) {
        // SAFETY: the host owns the validated descriptor for this launch.
        unsafe { rows(&*view, step_counter(&*view), thread()) }
    }

    /// Advance the STEP word; one thread.
    ///
    /// # Safety
    /// Host-validated descriptor.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_unit_cell_advance(view: *const CellDescriptor) {
        // SAFETY: the host owns the validated descriptor for this launch.
        unsafe { advance(&*view, thread()) }
    }

    /// Fold the last `PARTIAL_RING` rows (the STEP word is a multiple of it).
    ///
    /// # Safety
    /// As `harp_unit_cell_series`.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_unit_cell_series_counted(view: *const CellDescriptor) {
        // SAFETY: the host owns the validated descriptor for this launch.
        unsafe {
            let ring = PARTIAL_RING as u64;
            series(&*view, step_counter(&*view) - ring, ring, thread())
        }
    }
}
