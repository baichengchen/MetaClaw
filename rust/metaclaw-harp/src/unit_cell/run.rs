//! One time-domain run family of one grid and the executor interface.
//!
//! The host prepares a [`RunSpec`]; an executor (CPU or CUDA) allocates the
//! buffers listed by [`buffers`] once, and for each polarisation fills a
//! [`CellDescriptor`] with their addresses, steps E, row sums and H, folds
//! the row sums into the plane-mean series every [`PARTIAL_RING`] steps,
//! checks the energy every `check_interval` steps and returns the series.
use super::abi::{CellDescriptor, PARTIAL_RING, POINTERS, SERIES_WORDS, flag, ptr};
use super::mesh::Grid;
use super::request::Polarization;
use crate::aperture_tiles::grid::{CPML_ALPHA_MAX, CPML_KAPPA_MAX, CPML_ORDER};
use crate::periodic_cell::layout::{EPS0, ETA0, MU0};

/// Six z profiles (`nz + 1` entries each): `1/(kappa dz)`, `b`, `c` at node
/// planes `k`, then at half planes `k + 1/2`. The lower PML spans
/// `[0, lo]`, the upper `[nz - hi, nz]`. With `lo == hi` this is exactly the
/// periodic-cell (and aperture-tile) profile.
pub fn z_profiles(nz: usize, lo: usize, hi: usize, dz: f64, dt: f64) -> [Vec<f64>; 6] {
    let len = nz + 1;
    let mut out = [
        vec![1.0 / dz; len],
        vec![1.0; len],
        vec![0.0; len],
        vec![1.0 / dz; len],
        vec![1.0; len],
        vec![0.0; len],
    ];
    let sigma_max = 0.8 * (CPML_ORDER as f64 + 1.0) / (ETA0 * dz);
    let lower_top = lo as f64;
    let upper_bottom = (nz - hi) as f64;
    let d_of = |x: f64| -> f64 {
        if lo > 0 && x < lower_top {
            (lower_top - x) / lo as f64
        } else if hi > 0 && x > upper_bottom {
            (x - upper_bottom) / hi as f64
        } else {
            0.0
        }
    };
    let coef = |depth: f64| -> (f64, f64, f64) {
        if depth <= 0.0 {
            return (1.0 / dz, 1.0, 0.0);
        }
        let g = depth.powi(CPML_ORDER);
        let sigma = sigma_max * g;
        let kappa = 1.0 + (CPML_KAPPA_MAX - 1.0) * g;
        let alpha = CPML_ALPHA_MAX * (1.0 - depth);
        let b = (-(sigma / kappa + alpha) * dt / EPS0).exp();
        let c = sigma / (sigma * kappa + kappa * kappa * alpha) * (b - 1.0);
        (1.0 / (kappa * dz), b, c)
    };
    for n in 0..len {
        let (i, b, c) = coef(d_of(n as f64));
        out[0][n] = i;
        out[1][n] = b;
        out[2][n] = c;
        let (i, b, c) = coef(d_of(n as f64 + 0.5));
        out[3][n] = i;
        out[4][n] = b;
        out[5][n] = c;
    }
    out
}

/// Time horizon of a run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stop {
    /// Never stop on decay before this step.
    pub min_steps: usize,
    pub check_interval: usize,
    /// Stop when the energy falls to this fraction of its peak.
    pub decay_ratio: f64,
    /// Hard cap (and, when `fixed`, the exact step count).
    pub max_steps: usize,
    /// Run exactly `max_steps` steps (the incident reference).
    pub fixed: bool,
    /// Abort when the stepping wall time exceeds this.
    pub max_wall_seconds: f64,
}

/// Inputs of one run family: one grid, its coefficients, the pulse table and
/// the time horizon. Polarisations share everything but the source component.
#[derive(Clone, Copy, Debug)]
pub struct RunSpec<'a> {
    pub grid: &'a Grid,
    /// CAX, CBX, CAY, CBY, CAZ, CBZ; empty when `grid.planes() == 0`.
    pub coefficients: &'a [Vec<f64>; 6],
    /// One source amplitude per step row (`max_steps` entries).
    pub pulse: &'a [f64],
    pub stop: Stop,
}

/// Outputs of one polarisation.
#[derive(Clone, Debug, PartialEq)]
pub struct RunOutput {
    pub polarization: Polarization,
    pub steps: usize,
    pub decayed: bool,
    /// Last checked energy over the largest checked energy.
    pub energy_ratio: f64,
    /// `SERIES_WORDS` plane means per step, `steps` rows.
    pub series: Vec<f64>,
    pub stepping_seconds: f64,
}

/// Progress callback: polarisation index, step, energy ratio.
pub type Progress<'a> = dyn FnMut(usize, usize, f64) + 'a;

/// Runs cells. Implementations own their device resources and may keep them
/// between calls.
pub trait CellExecutor {
    /// `cuda-fp64` or `cpu-fp64`.
    fn engine(&self) -> &'static str;
    /// Device memory available to one run, when known.
    fn memory_limit(&self) -> Option<u64>;
    fn run(
        &mut self,
        spec: &RunSpec<'_>,
        polarizations: &[Polarization],
        progress: &mut Progress<'_>,
    ) -> Result<Vec<RunOutput>, String>;
}

/// One device array: zero filled unless `data` is given. `mutable` arrays
/// are re-zeroed between polarisations.
#[derive(Clone, Debug, PartialEq)]
pub struct Buffer {
    pub slot: usize,
    pub words: usize,
    pub data: Option<Vec<f64>>,
    pub mutable: bool,
}

/// Validate a run against its grid. Executors call this before allocating.
pub fn validate(spec: &RunSpec<'_>) -> Result<(), String> {
    let g = spec.grid;
    let z = &g.z;
    let stored = g.columns() * g.planes();
    if spec.coefficients.iter().any(|c| c.len() != stored) {
        return Err("run: coefficient arrays do not match the grid".into());
    }
    if z.pz_lo + z.pz_hi + 2 > z.nz
        || z.k_src <= z.pz_lo
        || z.k_src + z.pz_hi >= z.nz
        || z.k_refl > z.nz
        || z.k_trans > z.nz
        || z.mat_hi > z.nz + 1
        || z.mat_lo > z.mat_hi
    {
        return Err("run: z plan is inconsistent".into());
    }
    if z.k_src >= z.mat_lo && z.k_src < z.mat_hi {
        return Err("run: the source plane touches the material range".into());
    }
    if spec.stop.max_steps == 0 || spec.pulse.len() < spec.stop.max_steps {
        return Err("run: pulse table shorter than the step cap".into());
    }
    if spec.stop.check_interval == 0
        || !(spec.stop.decay_ratio > 0.0 && spec.stop.decay_ratio < 1.0)
    {
        return Err("run: stop rule out of range".into());
    }
    Ok(())
}

/// Every array of a run family, in a fixed order.
pub fn buffers(spec: &RunSpec<'_>) -> Vec<Buffer> {
    let g = spec.grid;
    let field = g.field_words();
    let columns = g.columns();
    let zero = |slot: usize, words: usize, mutable: bool| Buffer {
        slot,
        words: words.max(1),
        data: None,
        mutable,
    };
    let data = |slot: usize, values: Vec<f64>| Buffer {
        slot,
        words: values.len().max(1),
        data: Some(values),
        mutable: false,
    };
    let mut out = Vec::with_capacity(POINTERS);
    for slot in [ptr::EX, ptr::EY, ptr::EZ, ptr::HX, ptr::HY, ptr::HZ] {
        out.push(zero(slot, field, true));
    }
    let coefficient_slots = [ptr::CAX, ptr::CBX, ptr::CAY, ptr::CBY, ptr::CAZ, ptr::CBZ];
    for (slot, values) in coefficient_slots.into_iter().zip(spec.coefficients) {
        if values.is_empty() {
            out.push(zero(slot, 1, false));
        } else {
            out.push(data(slot, values.clone()));
        }
    }
    let profiles = z_profiles(g.z.nz, g.z.pz_lo, g.z.pz_hi, g.dz, g.dt);
    let profile_slots = [ptr::IK_E, ptr::B_E, ptr::C_E, ptr::IK_H, ptr::B_H, ptr::C_H];
    for (slot, values) in profile_slots.into_iter().zip(profiles) {
        out.push(data(slot, values));
    }
    let psi = columns * (g.z.pz_lo + g.z.pz_hi);
    for slot in [ptr::PSI_EX_Z, ptr::PSI_EY_Z, ptr::PSI_HX_Z, ptr::PSI_HY_Z] {
        out.push(zero(slot, psi, true));
    }
    out.push(data(ptr::PULSE, spec.pulse[..spec.stop.max_steps].to_vec()));
    out.push(zero(ptr::PARTIAL, PARTIAL_RING * g.nx * SERIES_WORDS, true));
    out.push(zero(ptr::SERIES, spec.stop.max_steps * SERIES_WORDS, true));
    out.push(zero(ptr::ENERGY, columns, true));
    out.push(zero(ptr::STEP, 1, true));
    out
}

/// Bytes of every array of a run family.
pub fn device_bytes(spec: &RunSpec<'_>) -> u64 {
    let g = spec.grid;
    let field = g.field_words() as u64;
    let stored = (g.columns() * g.planes()) as u64;
    let psi = (g.columns() * (g.z.pz_lo + g.z.pz_hi)) as u64;
    let steps = spec.stop.max_steps as u64;
    8 * (6 * field
        + 6 * stored
        + 6 * (g.z.nz as u64 + 1)
        + 4 * psi
        + steps * (1 + SERIES_WORDS as u64)
        + (PARTIAL_RING * g.nx * SERIES_WORDS) as u64
        + g.columns() as u64
        + 1)
}

/// Descriptor of a run whose buffers live at `pointers` (by slot).
pub fn descriptor(
    spec: &RunSpec<'_>,
    pointers: &[u64; POINTERS],
    polarization: Polarization,
) -> CellDescriptor {
    let g = spec.grid;
    CellDescriptor {
        nx: g.nx as u64,
        ny: g.ny as u64,
        nz: g.z.nz as u64,
        flags: match polarization {
            Polarization::X => 0,
            Polarization::Y => flag::SOURCE_Y,
        },
        mat_lo: g.z.mat_lo as u64,
        mat_hi: g.z.mat_hi as u64,
        pz_lo: g.z.pz_lo as u64,
        pz_hi: g.z.pz_hi as u64,
        k_src: g.z.k_src as u64,
        k_refl: g.z.k_refl as u64,
        k_trans: g.z.k_trans as u64,
        dth: g.dt / MU0,
        cb0: g.dt / EPS0,
        idx: 1.0 / g.dx,
        idy: 1.0 / g.dy,
        idz: 1.0 / g.dz,
        eta0_sq: ETA0 * ETA0,
        inv_columns: 1.0 / g.columns() as f64,
        ptr: *pointers,
    }
}

/// Stop-rule bookkeeping shared by executors.
#[derive(Clone, Copy, Debug)]
pub struct Decay {
    pub largest: f64,
    pub ratio: f64,
}

impl Default for Decay {
    fn default() -> Self {
        Self::new()
    }
}

impl Decay {
    pub fn new() -> Self {
        Self {
            largest: 0.0,
            ratio: 1.0,
        }
    }

    /// Record an energy sample after `step` steps; `Ok(true)` stops the run.
    pub fn check(&mut self, stop: &Stop, step: usize, energy: f64) -> Result<bool, String> {
        if !energy.is_finite() {
            return Err(format!("the field energy became non-finite at step {step}"));
        }
        self.largest = self.largest.max(energy);
        self.ratio = if self.largest > 0.0 {
            energy / self.largest
        } else {
            0.0
        };
        Ok(!stop.fixed && step >= stop.min_steps && energy <= stop.decay_ratio * self.largest)
    }
}

/// Whether the energy is checked after step `n`.
pub fn check_due(stop: &Stop, n: usize) -> bool {
    n.is_multiple_of(stop.check_interval) || n == stop.max_steps
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aperture_tiles::grid::axis_profiles;

    #[test]
    fn symmetric_z_profiles_equal_the_shared_profiles() {
        let mine = z_profiles(120, 16, 16, 1.0e-4, 2.0e-13);
        let shared = axis_profiles(120, 121, 16, 1.0e-4, 2.0e-13);
        assert_eq!(mine, shared);
    }

    #[test]
    fn pec_bottom_profile_has_no_lower_layer() {
        let p = z_profiles(60, 0, 12, 1.0e-4, 2.0e-13);
        assert_eq!(p[1][0], 1.0);
        assert_eq!(p[2][0], 0.0);
        assert!(p[1][60] < 1.0);
        assert_eq!(p[1][48], 1.0);
        assert!(p[4][48] < 1.0);
    }
}
