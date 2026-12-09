//! z layout, time step, CPML profiles and per-edge material profiles.
use super::request::Request;
use std::collections::HashMap;

/// Speed of light in vacuum (m/s).
pub const C0: f64 = 299_792_458.0;
/// Vacuum permeability (CODATA 2018, H/m).
pub const MU0: f64 = 1.256_637_062_12e-6;
/// Vacuum permittivity (F/m), `1/(mu0 c0^2)`.
pub const EPS0: f64 = 1.0 / (MU0 * C0 * C0);
/// Vacuum wave impedance (ohm).
pub const ETA0: f64 = MU0 * C0;

/// Minimum spacing (cells) between observation/source planes and a CPML.
pub const MIN_PLANE_GAP: usize = 4;
/// Minimum spacing (cells) between the exit plane and the upper CPML.
pub const MIN_EXIT_CPML_GAP: usize = 8;

/// Discrete grid and plane indices. Node planes are `k = 0..=nz`.
#[derive(Clone, Debug, PartialEq)]
pub struct Layout {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub dx: f64,
    pub dy: f64,
    pub dz: f64,
    pub dt: f64,
    pub cpml: usize,
    pub k_source: usize,
    pub k_reflection: usize,
    pub k_base: usize,
    pub k_exit: usize,
    /// Whole cells spanned by the tallest column (rounded up).
    pub structure_cells_z: usize,
}

/// Largest cell count accepted along z for any single length (2^40).
pub const MAX_AXIS_CELLS: u64 = 1 << 40;

/// Fallibly allocate `n` copies of `value`; a failure names `what`.
pub(crate) fn try_vec<T: Clone>(n: usize, value: T, what: &str) -> Result<Vec<T>, String> {
    let mut v = try_with_capacity(n, what)?;
    v.resize(n, value);
    Ok(v)
}

/// Fallibly allocate an empty vector with room for exactly `n` entries.
pub(crate) fn try_with_capacity<T>(n: usize, what: &str) -> Result<Vec<T>, String> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|e| format!("allocation of {what} ({n} entries) failed: {e}"))?;
    Ok(v)
}

/// Whole cells of size `dz` in `length` (rounded to nearest). Refuses counts
/// that are not finite or exceed [`MAX_AXIS_CELLS`], naming `mesh.dz_m`.
fn cells(what: &str, length: f64, dz: f64) -> Result<usize, String> {
    let n = (length / dz).round().max(0.0);
    checked_cells(what, length, dz, n)
}

fn checked_cells(what: &str, length: f64, dz: f64, n: f64) -> Result<usize, String> {
    if !n.is_finite() || n > MAX_AXIS_CELLS as f64 {
        return Err(format!(
            "mesh.dz_m: {dz:e} m divides {what} = {length:e} m into {n:e} cells (limit 2^40 = {MAX_AXIS_CELLS})"
        ));
    }
    usize::try_from(n as u64).map_err(|_| {
        format!(
            "mesh.dz_m: {dz:e} m divides {what} = {length:e} m into {n:e} cells, beyond this platform's index range"
        )
    })
}

/// `a + b` for plane indices; an overflow is a refusal naming `mesh.dz_m`.
fn plane_add(a: usize, b: usize) -> Result<usize, String> {
    a.checked_add(b)
        .ok_or_else(|| "mesh.dz_m: plane index overflows the platform's index range".to_string())
}

impl Layout {
    /// Lay out the z axis and the lateral mesh for `request`. Refuses geometry
    /// that cannot keep every plane [`MIN_PLANE_GAP`] cells apart.
    pub fn new(r: &Request) -> Result<Self, String> {
        let nx = r
            .cells_x
            .checked_mul(r.per_pitch_x)
            .ok_or("lattice: nx overflows")?;
        let ny = r
            .cells_y
            .checked_mul(r.per_pitch_y)
            .ok_or("lattice: ny overflows")?;
        let dx = r.pitch_x_m / r.per_pitch_x as f64;
        let dy = r.pitch_y_m / r.per_pitch_y as f64;
        let dz = r.dz_m;
        let cpml = r.cpml_cells;
        let n_below = cells("domain.air_below_m", r.air_below_m, dz)?;
        let k_base = plane_add(cpml, n_below)?;
        let k_source = plane_add(cpml, (n_below as f64 / 3.0).round() as usize)?;
        let n_refl = cells(
            "observation.reflection_clearance_m",
            r.reflection_clearance_m,
            dz,
        )?;
        if n_refl > k_base {
            return Err("observation.reflection_clearance_m: exceeds domain.air_below_m".into());
        }
        let k_reflection = k_base - n_refl;
        if k_source < cpml + MIN_PLANE_GAP {
            return Err(format!(
                "domain.air_below_m: source plane only {} cells above the lower CPML (need {MIN_PLANE_GAP})",
                k_source - cpml
            ));
        }
        if k_reflection < k_source + MIN_PLANE_GAP {
            return Err(format!(
                "observation.reflection_clearance_m: reflection plane k={k_reflection} is less than {MIN_PLANE_GAP} cells above the source plane k={k_source}"
            ));
        }
        if k_base < k_reflection + MIN_PLANE_GAP {
            return Err(format!(
                "observation.reflection_clearance_m: reflection plane is {} cells below the base plane (need {MIN_PLANE_GAP})",
                k_base - k_reflection
            ));
        }
        let h_max = r.heights_m.iter().copied().fold(0.0_f64, f64::max);
        let structure_cells_z = if h_max > 0.0 {
            let n = (h_max / dz - 1e-9).ceil().max(1.0);
            checked_cells("the tallest column height", h_max, dz, n)?
        } else {
            0
        };
        let k_top = plane_add(k_base, structure_cells_z)?;
        let k_clear = plane_add(
            k_top,
            cells("observation.exit_clearance_m", r.exit_clearance_m, dz)?,
        )?;
        let k_exit = match r.exit_height_m {
            None => k_clear,
            Some(h) => plane_add(k_base, cells("observation.exit_height_m", h, dz)?)?,
        };
        if k_exit < plane_add(k_top, MIN_PLANE_GAP)? {
            let what = if r.exit_height_m.is_some() {
                "observation.exit_height_m"
            } else {
                "observation.exit_clearance_m"
            };
            return Err(format!(
                "{what}: exit plane k={k_exit} is less than {MIN_PLANE_GAP} cells above the tallest column top k={k_top}"
            ));
        }
        let n_above = cells("domain.air_above_m", r.air_above_m, dz)?;
        // `domain.air_above_m` is measured from the tallest column top, except
        // when `exit_height_m` places the exit plane above the clearance plane:
        // then it is measured from the exit plane (see README).
        let k_cpml_top = if r.exit_height_m.is_some() && k_exit > k_clear {
            plane_add(k_exit, n_above)?
        } else {
            plane_add(k_top, n_above)?
        };
        if k_cpml_top < plane_add(k_exit, MIN_EXIT_CPML_GAP)? {
            return Err(format!(
                "domain.air_above_m: exit plane is {} cells below the upper CPML (need {MIN_EXIT_CPML_GAP})",
                k_cpml_top.saturating_sub(k_exit)
            ));
        }
        let nz = plane_add(k_cpml_top, cpml)?;
        // Node planes are 0..=nz, so nz + 1 must be representable too.
        plane_add(nz, 1)?;
        let dt = r.cfl / (C0 * (1.0 / (dx * dx) + 1.0 / (dy * dy) + 1.0 / (dz * dz)).sqrt());
        let total = (nx as u128) * (ny as u128) * (nz as u128);
        if total > r.max_yee_cells as u128 {
            return Err(format!(
                "limits.max_yee_cells: grid {nx} x {ny} x {nz} = {total} Yee cells exceeds {}",
                r.max_yee_cells
            ));
        }
        Ok(Self {
            nx,
            ny,
            nz,
            dx,
            dy,
            dz,
            dt,
            cpml,
            k_source,
            k_reflection,
            k_base,
            k_exit,
            structure_cells_z,
        })
    }

    /// Node-plane stride of every field column.
    pub fn nzp(&self) -> usize {
        self.nz + 1
    }

    /// Yee cells in the structure run.
    pub fn yee_cells(&self) -> u64 {
        self.nx as u64 * self.ny as u64 * self.nz as u64
    }

    /// First node plane of the upper CPML.
    pub fn k_upper_cpml(&self) -> usize {
        self.nz - self.cpml
    }
}

/// Source waveform `exp(-(t-d)^2/(2 s^2)) sin(2 pi fc (t-d))`.
pub fn gauss(r: &Request, t: f64) -> f64 {
    let u = t - r.delay_s;
    (-(u * u) / (2.0 * r.sigma_s * r.sigma_s)).exp()
        * (2.0 * std::f64::consts::PI * r.carrier_hz * u).sin()
}

/// Magnitude of the continuous source spectrum up to a constant factor.
fn spectrum(r: &Request, f: f64) -> f64 {
    let a = 2.0 * std::f64::consts::PI.powi(2) * r.sigma_s * r.sigma_s;
    ((-a * (f - r.carrier_hz).powi(2)).exp() - (-a * (f + r.carrier_hz).powi(2)).exp()).abs()
}

/// Source spectrum at each requested frequency relative to its peak over
/// `f >= 0`. Refuses any frequency below `1e-3` of the peak.
pub fn source_spectrum_relative(r: &Request) -> Result<Vec<f64>, String> {
    let width = 1.0 / (2.0 * std::f64::consts::PI * r.sigma_s);
    let f_hi = r.carrier_hz + 12.0 * width;
    let samples = 20_000;
    let (mut best_f, mut best) = (0.0, 0.0);
    for n in 0..=samples {
        let f = f_hi * n as f64 / samples as f64;
        let s = spectrum(r, f);
        if s > best {
            (best_f, best) = (f, s);
        }
    }
    let step = f_hi / samples as f64;
    let (mut lo, mut hi) = ((best_f - step).max(0.0), best_f + step);
    for _ in 0..200 {
        let m1 = lo + (hi - lo) / 3.0;
        let m2 = hi - (hi - lo) / 3.0;
        if spectrum(r, m1) < spectrum(r, m2) {
            lo = m1;
        } else {
            hi = m2;
        }
    }
    let peak = spectrum(r, 0.5 * (lo + hi)).max(best);
    if peak <= 0.0 || !peak.is_finite() {
        return Err("source: spectrum has no positive peak".into());
    }
    let mut out = Vec::with_capacity(r.frequencies_hz.len());
    for (n, &f) in r.frequencies_hz.iter().enumerate() {
        let rel = spectrum(r, f) / peak;
        if rel.is_nan() || rel < 1e-3 {
            return Err(format!(
                "frequencies_hz[{n}]: {f:e} Hz has normalised source spectrum {rel:e} < 1e-3"
            ));
        }
        out.push(rel);
    }
    Ok(out)
}

/// One CPML axis (z only). Arrays are indexed by node plane `k` for E and by
/// half plane `k` (position `k+1/2`) for H.
pub struct Cpml {
    /// `1/(kappa dz)` at E node planes.
    pub ikz_e: Vec<f64>,
    /// `1/(kappa dz)` at H half planes.
    pub ikz_h: Vec<f64>,
    pub b_e: Vec<f64>,
    pub c_e: Vec<f64>,
    pub b_h: Vec<f64>,
    pub c_h: Vec<f64>,
}

impl Cpml {
    pub const ORDER: i32 = 3;
    pub const KAPPA_MAX: f64 = 3.0;
    pub const ALPHA_MAX: f64 = 0.05;

    pub fn new(l: &Layout) -> Result<Self, String> {
        let nzp = l.nzp();
        let sigma_max = 0.8 * (Self::ORDER as f64 + 1.0) / (ETA0 * l.dz);
        let depth = l.cpml as f64;
        let lower_top = l.cpml as f64;
        let upper_bottom = (l.nz - l.cpml) as f64;
        let d_of = |z: f64| -> f64 {
            if z < lower_top {
                (lower_top - z) / depth
            } else if z > upper_bottom {
                (z - upper_bottom) / depth
            } else {
                0.0
            }
        };
        let coef = |d: f64| -> (f64, f64, f64) {
            if d <= 0.0 {
                return (1.0 / l.dz, 1.0, 0.0);
            }
            let g = d.powi(Self::ORDER);
            let sigma = sigma_max * g;
            let kappa = 1.0 + (Self::KAPPA_MAX - 1.0) * g;
            let alpha = Self::ALPHA_MAX * (1.0 - d);
            let b = (-(sigma / kappa + alpha) * l.dt / EPS0).exp();
            let c = sigma / (sigma * kappa + kappa * kappa * alpha) * (b - 1.0);
            (1.0 / (kappa * l.dz), b, c)
        };
        let mut s = Self {
            ikz_e: try_vec(nzp, 1.0 / l.dz, "CPML profile")?,
            ikz_h: try_vec(nzp, 1.0 / l.dz, "CPML profile")?,
            b_e: try_vec(nzp, 1.0, "CPML profile")?,
            c_e: try_vec(nzp, 0.0, "CPML profile")?,
            b_h: try_vec(nzp, 1.0, "CPML profile")?,
            c_h: try_vec(nzp, 0.0, "CPML profile")?,
        };
        for k in 0..nzp {
            let (i, b, c) = coef(d_of(k as f64));
            s.ikz_e[k] = i;
            s.b_e[k] = b;
            s.c_e[k] = c;
            let (i, b, c) = coef(d_of(k as f64 + 0.5));
            s.ikz_h[k] = i;
            s.b_h[k] = b;
            s.c_h[k] = c;
        }
        Ok(s)
    }

    /// Heap bytes of the six profile arrays.
    pub fn bytes(&self) -> usize {
        6 * self.ikz_e.len() * std::mem::size_of::<f64>()
    }
}

/// Coefficients of one E component along one column (indexed by `k`).
pub struct Profile {
    pub ca: Vec<f64>,
    pub cb: Vec<f64>,
    /// Absolute permittivity (F/m).
    pub eps: Vec<f64>,
    /// Conductivity (S/m).
    pub sigma: Vec<f64>,
}

/// Deduplicated column profiles for Ex, Ey, Ez and the profile index of
/// every mesh column `c = i*ny + j`.
pub struct Materials {
    pub profiles: [Vec<Profile>; 3],
    pub index: [Vec<u32>; 3],
    /// Bulk conductivity reproducing the loss tangent at the reference frequency.
    pub conductivity: f64,
}

/// `sigma = 2 pi f_ref eps0 eps_r tan(delta)`.
pub fn conductivity(r: &Request) -> f64 {
    2.0 * std::f64::consts::PI * r.loss_reference_hz * EPS0 * r.epsilon_r * r.loss_tangent
}

impl Materials {
    /// Build profiles for a lattice whose mesh column `(i, j)` has height
    /// `height(i, j)`; `nx`, `ny` are the lateral mesh sizes of that run.
    pub fn new(
        r: &Request,
        l: &Layout,
        nx: usize,
        ny: usize,
        height: &dyn Fn(usize, usize) -> f64,
    ) -> Result<Self, String> {
        let sigma = conductivity(r);
        let columns = nx
            .checked_mul(ny)
            .ok_or("lattice: nx*ny overflows the platform's index range")?;
        let mut profiles: [Vec<Profile>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut index: [Vec<u32>; 3] = [
            try_with_capacity(columns, "material profile index")?,
            try_with_capacity(columns, "material profile index")?,
            try_with_capacity(columns, "material profile index")?,
        ];
        // Keys are the ordered adjacent column heights (bit patterns); the
        // unused slots of the two-height keys hold a fixed filler.
        let mut keys: [HashMap<[u64; 4], u32>; 3] =
            [HashMap::new(), HashMap::new(), HashMap::new()];
        let grow = |e: std::collections::TryReserveError| {
            format!("allocation of the material profile table failed: {e}")
        };
        for i in 0..nx {
            let im = (i + nx - 1) % nx;
            for j in 0..ny {
                let jm = (j + ny - 1) % ny;
                let two_x = [height(i, jm), height(i, j)];
                let two_y = [height(im, j), height(i, j)];
                let four = [height(im, jm), height(i, jm), height(im, j), height(i, j)];
                let hs: [&[f64]; 3] = [&two_x, &two_y, &four];
                for comp in 0..3 {
                    let mut key = [u64::MAX; 4];
                    for (slot, h) in key.iter_mut().zip(hs[comp]) {
                        *slot = h.to_bits();
                    }
                    let next = profiles[comp].len();
                    let id = match keys[comp].get(&key) {
                        Some(&id) => id,
                        None => {
                            let id = u32::try_from(next).map_err(|_| {
                                "heights_m: more than 2^32 distinct column profiles".to_string()
                            })?;
                            keys[comp].try_reserve(1).map_err(grow)?;
                            profiles[comp].try_reserve(1).map_err(grow)?;
                            keys[comp].insert(key, id);
                            profiles[comp].push(profile(r, l, comp, hs[comp], sigma)?);
                            id
                        }
                    };
                    index[comp].push(id);
                }
            }
        }
        Ok(Self {
            profiles,
            index,
            conductivity: sigma,
        })
    }

    /// Heap bytes of the coefficient profiles and the column index.
    pub fn bytes(&self) -> usize {
        let mut total = 0;
        for comp in 0..3 {
            for p in &self.profiles[comp] {
                total += (p.ca.len() + p.cb.len() + p.eps.len() + p.sigma.len())
                    * std::mem::size_of::<f64>();
            }
            total += self.index[comp].len() * std::mem::size_of::<u32>();
        }
        total
    }
}

/// Fill fraction of cell `k` in a column of height `h`.
fn fill(l: &Layout, h: f64, k: isize) -> f64 {
    if h <= 0.0 || k < l.k_base as isize || k >= l.nz as isize {
        return 0.0;
    }
    let f = (h / l.dz - (k - l.k_base as isize) as f64).clamp(0.0, 1.0);
    if f < 1e-9 {
        0.0
    } else if f > 1.0 - 1e-9 {
        1.0
    } else {
        f
    }
}

fn profile(
    r: &Request,
    l: &Layout,
    comp: usize,
    hs: &[f64],
    sigma: f64,
) -> Result<Profile, String> {
    let nzp = l.nzp();
    let mut p = Profile {
        ca: try_vec(nzp, 0.0, "material profile")?,
        cb: try_vec(nzp, 0.0, "material profile")?,
        eps: try_vec(nzp, EPS0, "material profile")?,
        sigma: try_vec(nzp, 0.0, "material profile")?,
    };
    let cell = |h: f64, k: isize| -> (f64, f64) {
        let f = fill(l, h, k);
        (1.0 + (r.epsilon_r - 1.0) * f, sigma * f)
    };
    for k in 0..nzp {
        let ki = k as isize;
        let samples: [(f64, f64); 4] = if comp < 2 {
            [
                cell(hs[0], ki - 1),
                cell(hs[1], ki - 1),
                cell(hs[0], ki),
                cell(hs[1], ki),
            ]
        } else {
            [
                cell(hs[0], ki),
                cell(hs[1], ki),
                cell(hs[2], ki),
                cell(hs[3], ki),
            ]
        };
        let eps_r = (samples[0].0 + samples[1].0 + samples[2].0 + samples[3].0) / 4.0;
        let mut sig = (samples[0].1 + samples[1].1 + samples[2].1 + samples[3].1) / 4.0;
        if comp < 2 && (k == 0 || k == l.nz) {
            sig = 0.0;
        }
        let eps = EPS0 * eps_r;
        let s = sig * l.dt / (2.0 * eps);
        p.ca[k] = (1.0 - s) / (1.0 + s);
        p.cb[k] = (l.dt / eps) / (1.0 + s);
        p.eps[k] = eps;
        p.sigma[k] = sig;
    }
    Ok(p)
}
