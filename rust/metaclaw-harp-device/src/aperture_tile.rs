//! Aperture-tile kernels: binary64 Yee update of one height-field tile with
//! CPML on z and, per lateral axis, either periodic wrap or a PEC wall backed
//! by CPML; complex sheet sources; exit-plane and top-cell DFT accumulators.
//!
//! The same cell functions run on the host (CPU executor, tests) and as NVPTX
//! kernels. Each function writes only words owned by its own thread index, so
//! any partition of the index range is race free: the E stage writes E, E-side
//! psi and E accumulators and reads H; the H stage is the mirror image.
//! A completed update is not a convergence or scientific result.
use metaclaw_harp::aperture_tiles::abi::{
    ACC_E_WORDS, ACC_G_WORDS, ACC_H_WORDS, CELL_EDGES, KT_WORDS, STEP_WORDS, TileDescriptor, flag,
    ptr, slab_slot, step,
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

#[inline(always)]
unsafe fn add(base: u64, index: usize, value: f64) {
    // SAFETY: as `rd` and `wr`.
    unsafe { wr(base, index, rd(base, index) + value) }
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

/// Fill fraction of cell layer `k` in a column of height `h` (in cells above
/// `k_base`). Same snapping as the periodic-cell solver.
#[inline(always)]
fn fill(h: f64, k: i64, k_base: i64, nz: i64) -> f64 {
    if h <= 0.0 || k < k_base || k >= nz {
        return 0.0;
    }
    let f = (h - (k - k_base) as f64).clamp(0.0, 1.0);
    if f < 1e-9 {
        0.0
    } else if f > 1.0 - 1e-9 {
        1.0
    } else {
        f
    }
}

/// Lateral neighbours of mesh column `(i, j)` with periodic wrap.
#[derive(Clone, Copy)]
struct Columns {
    c: usize,
    im: usize,
    ip: usize,
    jm: usize,
    jp: usize,
    i: usize,
    j: usize,
}

#[inline(always)]
fn columns(col: usize, nx: usize, ny: usize) -> Columns {
    let i = col / ny;
    let j = col - i * ny;
    Columns {
        c: col,
        im: if i == 0 {
            col + (nx - 1) * ny
        } else {
            col - ny
        },
        ip: if i == nx - 1 { j } else { col + ny },
        jm: if j == 0 { col + ny - 1 } else { col - 1 },
        jp: if j == ny - 1 { col + 1 - ny } else { col + 1 },
        i,
        j,
    }
}

/// E update coefficients of one stored node plane of one column.
///
/// # Safety
/// `d` must describe live arrays of the documented extents (HEIGHT: columns;
/// CAX..CBZ: columns * (mat_hi - mat_lo)). `index` is the only writer of its
/// six words.
pub unsafe fn material_cell(d: &TileDescriptor, index: u64) {
    let (nx, ny) = (d.nx as usize, d.ny as usize);
    let planes = (d.mat_hi - d.mat_lo) as usize;
    if index >= (nx * ny * planes) as u64 {
        return;
    }
    let index = index as usize;
    let col = index / planes;
    let k = (d.mat_lo as usize + (index - col * planes)) as i64;
    let n = columns(col, nx, ny);
    let (kb, nz) = (d.k_base as i64, d.nz as i64);
    let heights = d.ptr[ptr::HEIGHT];
    // SAFETY: the caller's descriptor contract covers every index used here.
    unsafe {
        let h = rd(heights, n.c);
        let h_im = rd(heights, n.im);
        let h_jm = rd(heights, n.jm);
        let h_imjm = rd(heights, columns(n.im, nx, ny).jm);
        // Four cells around each edge, in the periodic-cell solver's order.
        let sets = [
            [
                fill(h_jm, k - 1, kb, nz),
                fill(h, k - 1, kb, nz),
                fill(h_jm, k, kb, nz),
                fill(h, k, kb, nz),
            ],
            [
                fill(h_im, k - 1, kb, nz),
                fill(h, k - 1, kb, nz),
                fill(h_im, k, kb, nz),
                fill(h, k, kb, nz),
            ],
            [
                fill(h_imjm, k, kb, nz),
                fill(h_jm, k, kb, nz),
                fill(h_im, k, kb, nz),
                fill(h, k, kb, nz),
            ],
        ];
        let slots = [
            (ptr::CAX, ptr::CBX),
            (ptr::CAY, ptr::CBY),
            (ptr::CAZ, ptr::CBZ),
        ];
        let mut comp = 0;
        while comp < 3 {
            let f = sets[comp];
            let eps_r = ((1.0 + d.chi * f[0])
                + (1.0 + d.chi * f[1])
                + (1.0 + d.chi * f[2])
                + (1.0 + d.chi * f[3]))
                / 4.0;
            let sig = (d.sigma * f[0] + d.sigma * f[1] + d.sigma * f[2] + d.sigma * f[3]) / 4.0;
            let eps = d.eps0 * eps_r;
            let s = sig * d.dt / (2.0 * eps);
            wr(d.ptr[slots[comp].0], index, (1.0 - s) / (1.0 + s));
            wr(d.ptr[slots[comp].1], index, (d.dt / eps) / (1.0 + s));
            comp += 1;
        }
    }
}

/// E update of field index `index` at step-table row `row`.
///
/// # Safety
/// `d` must describe live arrays of the documented extents and `row` must be
/// inside the step table. `index` is the only writer of its E, psi and
/// accumulator words; no H word is written during this stage.
pub unsafe fn e_cell(d: &TileDescriptor, row: u64, index: u64) {
    let (nx, ny, nz) = (d.nx as usize, d.ny as usize, d.nz as usize);
    let nzp = nz + 1;
    if index >= (nx * ny * nzp) as u64 {
        return;
    }
    let index = index as usize;
    let col = index / nzp;
    let k = index - col * nzp;
    let n = columns(col, nx, ny);
    let (px, py, pz) = (d.px as usize, d.py as usize, d.pz as usize);
    let wall_x = d.flags & flag::WALL_X != 0 && n.i == 0;
    let wall_y = d.flags & flag::WALL_Y != 0 && n.j == 0;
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
    let (ax, ay, az) = (ptr::AXIS_X, ptr::AXIS_Y, ptr::AXIS_Z);
    // SAFETY: the caller's descriptor contract covers every index used here.
    unsafe {
        let steps = p[ptr::STEPS];
        let s = row as usize * STEP_WORDS;
        let hx_c = rd(p[ptr::HX], c);
        let hy_c = rd(p[ptr::HY], c);
        let hz_c = rd(p[ptr::HZ], c);
        let electric = d.flags & flag::ELECTRIC != 0 && k == d.k_je as usize;
        let observed = k == d.k_exit as usize;
        let interior_k = k > 0 && k < nz;
        // Ex at (i+1/2, j, k).
        if interior_k && !wall_y {
            let dhz = hz_c - rd(p[ptr::HZ], c_jm);
            let dhy = hy_c - rd(p[ptr::HY], c - 1);
            let mut curl = dhz * rd(p[ay + ptr::IK_E], n.j) - dhy * rd(p[az + ptr::IK_E], k);
            if let Some(slot) = slab_slot(n.j, ny, py) {
                curl += psi(
                    p[ptr::PSI_EX_Y],
                    (n.i * 2 * py + slot) * nzp + k,
                    rd(p[ay + ptr::B_E], n.j),
                    rd(p[ay + ptr::C_E], n.j),
                    dhz * d.idy,
                );
            }
            if let Some(slot) = slab_slot(k, nz, pz) {
                curl -= psi(
                    p[ptr::PSI_EX_Z],
                    col * 2 * pz + slot,
                    rd(p[az + ptr::B_E], k),
                    rd(p[az + ptr::C_E], k),
                    dhy * d.idz,
                );
            }
            let (ca, cb) = if stored {
                (rd(p[ptr::CAX], m), rd(p[ptr::CBX], m))
            } else {
                (1.0, d.cb0)
            };
            let mut e = ca * rd(p[ptr::EX], c) + cb * curl;
            if electric {
                e += rd(p[ptr::JX], 2 * col) * rd(steps, s + step::PR)
                    - rd(p[ptr::JX], 2 * col + 1) * rd(steps, s + step::PI);
            }
            wr(p[ptr::EX], c, e);
            if observed {
                add(
                    p[ptr::ACC_E],
                    col * ACC_E_WORDS,
                    rd(steps, s + step::WE_R) * e,
                );
                add(
                    p[ptr::ACC_E],
                    col * ACC_E_WORDS + 1,
                    rd(steps, s + step::WE_I) * e,
                );
            }
        }
        // Ey at (i, j+1/2, k).
        if interior_k && !wall_x {
            let dhx = hx_c - rd(p[ptr::HX], c - 1);
            let dhz = hz_c - rd(p[ptr::HZ], c_im);
            let mut curl = dhx * rd(p[az + ptr::IK_E], k) - dhz * rd(p[ax + ptr::IK_E], n.i);
            if let Some(slot) = slab_slot(k, nz, pz) {
                curl += psi(
                    p[ptr::PSI_EY_Z],
                    col * 2 * pz + slot,
                    rd(p[az + ptr::B_E], k),
                    rd(p[az + ptr::C_E], k),
                    dhx * d.idz,
                );
            }
            if let Some(slot) = slab_slot(n.i, nx, px) {
                curl -= psi(
                    p[ptr::PSI_EY_X],
                    (slot * ny + n.j) * nzp + k,
                    rd(p[ax + ptr::B_E], n.i),
                    rd(p[ax + ptr::C_E], n.i),
                    dhz * d.idx,
                );
            }
            let (ca, cb) = if stored {
                (rd(p[ptr::CAY], m), rd(p[ptr::CBY], m))
            } else {
                (1.0, d.cb0)
            };
            let mut e = ca * rd(p[ptr::EY], c) + cb * curl;
            if electric {
                e += rd(p[ptr::JY], 2 * col) * rd(steps, s + step::PR)
                    - rd(p[ptr::JY], 2 * col + 1) * rd(steps, s + step::PI);
            }
            wr(p[ptr::EY], c, e);
            if observed {
                add(
                    p[ptr::ACC_E],
                    col * ACC_E_WORDS + 2,
                    rd(steps, s + step::WE_R) * e,
                );
                add(
                    p[ptr::ACC_E],
                    col * ACC_E_WORDS + 3,
                    rd(steps, s + step::WE_I) * e,
                );
            }
        }
        // Ez at (i, j, k+1/2).
        if k < nz && !wall_x && !wall_y {
            let dhy = hy_c - rd(p[ptr::HY], c_im);
            let dhx = hx_c - rd(p[ptr::HX], c_jm);
            let mut curl = dhy * rd(p[ax + ptr::IK_E], n.i) - dhx * rd(p[ay + ptr::IK_E], n.j);
            if let Some(slot) = slab_slot(n.i, nx, px) {
                curl += psi(
                    p[ptr::PSI_EZ_X],
                    (slot * ny + n.j) * nzp + k,
                    rd(p[ax + ptr::B_E], n.i),
                    rd(p[ax + ptr::C_E], n.i),
                    dhy * d.idx,
                );
            }
            if let Some(slot) = slab_slot(n.j, ny, py) {
                curl -= psi(
                    p[ptr::PSI_EZ_Y],
                    (n.i * 2 * py + slot) * nzp + k,
                    rd(p[ay + ptr::B_E], n.j),
                    rd(p[ay + ptr::C_E], n.j),
                    dhx * d.idy,
                );
            }
            let (ca, cb) = if stored {
                (rd(p[ptr::CAZ], m), rd(p[ptr::CBZ], m))
            } else {
                (1.0, d.cb0)
            };
            wr(p[ptr::EZ], c, ca * rd(p[ptr::EZ], c) + cb * curl);
        }
    }
}

/// H update of field index `index` at step-table row `row`.
///
/// # Safety
/// As [`e_cell`], with E and H exchanged.
pub unsafe fn h_cell(d: &TileDescriptor, row: u64, index: u64) {
    let (nx, ny, nz) = (d.nx as usize, d.ny as usize, d.nz as usize);
    let nzp = nz + 1;
    if index >= (nx * ny * nzp) as u64 {
        return;
    }
    let index = index as usize;
    let col = index / nzp;
    let k = index - col * nzp;
    let n = columns(col, nx, ny);
    let (px, py, pz) = (d.px as usize, d.py as usize, d.pz as usize);
    let c = index;
    let c_ip = n.ip * nzp + k;
    let c_jp = n.jp * nzp + k;
    let p = &d.ptr;
    let (ax, ay, az) = (ptr::AXIS_X, ptr::AXIS_Y, ptr::AXIS_Z);
    // SAFETY: the caller's descriptor contract covers every index used here.
    unsafe {
        let steps = p[ptr::STEPS];
        let s = row as usize * STEP_WORDS;
        let ex_c = rd(p[ptr::EX], c);
        let ey_c = rd(p[ptr::EY], c);
        let ez_c = rd(p[ptr::EZ], c);
        let k_m = d.k_m as usize;
        let k_exit = d.k_exit as usize;
        let magnetic = d.flags & flag::MAGNETIC != 0 && (k + 1 == k_m || k == k_m);
        let slot_x = slab_slot(n.i, nx, px);
        let slot_y = slab_slot(n.j, ny, py);
        if k < nz {
            let slot_z = slab_slot(k, nz, pz);
            // Hx at (i, j+1/2, k+1/2).
            let dez = rd(p[ptr::EZ], c_jp) - ez_c;
            let dey = rd(p[ptr::EY], c + 1) - ey_c;
            let mut curl = dez * rd(p[ay + ptr::IK_H], n.j) - dey * rd(p[az + ptr::IK_H], k);
            if let Some(slot) = slot_y {
                curl += psi(
                    p[ptr::PSI_HX_Y],
                    (n.i * 2 * py + slot) * nzp + k,
                    rd(p[ay + ptr::B_H], n.j),
                    rd(p[ay + ptr::C_H], n.j),
                    dez * d.idy,
                );
            }
            if let Some(slot) = slot_z {
                curl -= psi(
                    p[ptr::PSI_HX_Z],
                    col * 2 * pz + slot,
                    rd(p[az + ptr::B_H], k),
                    rd(p[az + ptr::C_H], k),
                    dey * d.idz,
                );
            }
            let mut hx = rd(p[ptr::HX], c) - d.dth * curl;
            if magnetic {
                hx += rd(p[ptr::MX], 2 * col) * rd(steps, s + step::QR)
                    - rd(p[ptr::MX], 2 * col + 1) * rd(steps, s + step::QI);
            }
            wr(p[ptr::HX], c, hx);
            // Hy at (i+1/2, j, k+1/2).
            let dex = rd(p[ptr::EX], c + 1) - ex_c;
            let dez = rd(p[ptr::EZ], c_ip) - ez_c;
            let mut curl = dex * rd(p[az + ptr::IK_H], k) - dez * rd(p[ax + ptr::IK_H], n.i);
            if let Some(slot) = slot_z {
                curl += psi(
                    p[ptr::PSI_HY_Z],
                    col * 2 * pz + slot,
                    rd(p[az + ptr::B_H], k),
                    rd(p[az + ptr::C_H], k),
                    dex * d.idz,
                );
            }
            if let Some(slot) = slot_x {
                curl -= psi(
                    p[ptr::PSI_HY_X],
                    (slot * ny + n.j) * nzp + k,
                    rd(p[ax + ptr::B_H], n.i),
                    rd(p[ax + ptr::C_H], n.i),
                    dez * d.idx,
                );
            }
            let mut hy = rd(p[ptr::HY], c) - d.dth * curl;
            if magnetic {
                hy += rd(p[ptr::MY], 2 * col) * rd(steps, s + step::QR)
                    - rd(p[ptr::MY], 2 * col + 1) * rd(steps, s + step::QI);
            }
            wr(p[ptr::HY], c, hy);
            // Exit-plane H: the half plane below (k_exit - 1) and above (k_exit).
            if k + 1 == k_exit || k == k_exit {
                let o = col * ACC_H_WORDS + if k == k_exit { 4 } else { 0 };
                let (wr_, wi) = (rd(steps, s + step::WH_R), rd(steps, s + step::WH_I));
                add(p[ptr::ACC_H], o, wr_ * hx);
                add(p[ptr::ACC_H], o + 1, wi * hx);
                add(p[ptr::ACC_H], o + 2, wr_ * hy);
                add(p[ptr::ACC_H], o + 3, wi * hy);
            }
        }
        // Hz at (i+1/2, j+1/2, k).
        let dey = rd(p[ptr::EY], c_ip) - ey_c;
        let dex = rd(p[ptr::EX], c_jp) - ex_c;
        let mut curl = dey * rd(p[ax + ptr::IK_H], n.i) - dex * rd(p[ay + ptr::IK_H], n.j);
        if let Some(slot) = slot_x {
            curl += psi(
                p[ptr::PSI_HZ_X],
                (slot * ny + n.j) * nzp + k,
                rd(p[ax + ptr::B_H], n.i),
                rd(p[ax + ptr::C_H], n.i),
                dey * d.idx,
            );
        }
        if let Some(slot) = slot_y {
            curl -= psi(
                p[ptr::PSI_HZ_Y],
                (n.i * 2 * py + slot) * nzp + k,
                rd(p[ay + ptr::B_H], n.j),
                rd(p[ay + ptr::C_H], n.j),
                dex * d.idy,
            );
        }
        wr(p[ptr::HZ], c, rd(p[ptr::HZ], c) - d.dth * curl);
    }
}

/// Field index of each of the 12 edges of Yee cell `(col, k)`: Ex, Ey, Ez
/// arrays in that order, four edges each.
#[inline(always)]
fn cell_edges(col: usize, k: usize, nx: usize, ny: usize, nzp: usize) -> [usize; CELL_EDGES] {
    let n = columns(col, nx, ny);
    let ipjp = columns(n.ip, nx, ny).jp;
    [
        n.c * nzp + k,
        n.jp * nzp + k,
        n.c * nzp + k + 1,
        n.jp * nzp + k + 1,
        n.c * nzp + k,
        n.ip * nzp + k,
        n.c * nzp + k + 1,
        n.ip * nzp + k + 1,
        n.c * nzp + k,
        n.ip * nzp + k,
        n.jp * nzp + k,
        ipjp * nzp + k,
    ]
}

/// Accumulate the DFT of E on the 12 edges of the two gather cells of one
/// mesh column.
///
/// # Safety
/// As [`e_cell`]; KT holds valid cell indices `< nz` for every column and
/// ACC_G has `ACC_G_WORDS` words per column. No E word is written meanwhile.
pub unsafe fn gather_column(d: &TileDescriptor, row: u64, col: u64) {
    let (nx, ny) = (d.nx as usize, d.ny as usize);
    let nzp = d.nz as usize + 1;
    if col >= (nx * ny) as u64 {
        return;
    }
    let col = col as usize;
    let p = &d.ptr;
    // SAFETY: the caller's descriptor contract covers every index used here.
    unsafe {
        let s = row as usize * STEP_WORDS;
        let (wr_, wi) = (
            rd(p[ptr::STEPS], s + step::GW_R),
            rd(p[ptr::STEPS], s + step::GW_I),
        );
        let mut which = 0;
        while which < KT_WORDS {
            let k = rd(p[ptr::KT], col * KT_WORDS + which) as usize;
            let edges = cell_edges(col, k, nx, ny, nzp);
            let base = col * ACC_G_WORDS + which * CELL_EDGES * 2;
            let mut e = 0;
            while e < CELL_EDGES {
                let field = p[ptr::EX + e / 4];
                let value = rd(field, edges[e]);
                add(p[ptr::ACC_G], base + 2 * e, wr_ * value);
                add(p[ptr::ACC_G], base + 2 * e + 1, wi * value);
                e += 1;
            }
            which += 1;
        }
    }
}

/// Stop-rule energy of one mesh column: `sum_k |E|^2 + eta0^2 |H|^2`.
///
/// # Safety
/// As [`e_cell`]; ENERGY has one word per column; no field word is written
/// meanwhile.
pub unsafe fn energy_column(d: &TileDescriptor, col: u64) {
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
    /// Host-validated descriptor; one thread per stored coefficient plane word.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_aperture_tile_material(view: *const TileDescriptor) {
        // SAFETY: the host owns the validated descriptor for this launch.
        unsafe { material_cell(&*view, thread()) }
    }

    /// # Safety
    /// Host-validated descriptor and step row; one thread per field index.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_aperture_tile_e(view: *const TileDescriptor, row: u64) {
        // SAFETY: the host owns the validated descriptor for this launch.
        unsafe { e_cell(&*view, row, thread()) }
    }

    /// # Safety
    /// Host-validated descriptor and step row; one thread per field index.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_aperture_tile_h(view: *const TileDescriptor, row: u64) {
        // SAFETY: the host owns the validated descriptor for this launch.
        unsafe { h_cell(&*view, row, thread()) }
    }

    /// # Safety
    /// Host-validated descriptor and step row; one thread per mesh column.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_aperture_tile_gather(
        view: *const TileDescriptor,
        row: u64,
    ) {
        // SAFETY: the host owns the validated descriptor for this launch.
        unsafe { gather_column(&*view, row, thread()) }
    }

    /// # Safety
    /// Host-validated descriptor; one thread per mesh column.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn harp_aperture_tile_energy(view: *const TileDescriptor) {
        // SAFETY: the host owns the validated descriptor for this launch.
        unsafe { energy_column(&*view, thread()) }
    }
}
