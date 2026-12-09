//! Tile grid: z plane layout, time step and CPML axis profiles.
use crate::periodic_cell::layout::{C0, EPS0, ETA0, Layout};

/// Minimum spacing (cells) between a plane and the next plane or CPML.
pub const MIN_PLANE_GAP: usize = 4;
/// Minimum spacing (cells) between the exit plane and the upper CPML.
pub const MIN_EXIT_CPML_GAP: usize = 8;

/// z layout shared by every tile of a pass. Node planes are `0..=nz`.
#[derive(Clone, Debug, PartialEq)]
pub struct ZLayout {
    pub nz: usize,
    /// CPML cells on each z end.
    pub cpml: usize,
    /// Node plane of the incident-field sheet.
    pub k_source: usize,
    /// Base node plane of the height field.
    pub k_base: usize,
    /// Exit (observation) node plane.
    pub k_exit: usize,
    /// Cell layers above the base that may hold material.
    pub structure_cells: usize,
}

fn cells(what: &str, length: f64, dz: f64) -> Result<usize, String> {
    let n = (length / dz).round();
    if !n.is_finite() || !(0.0..=1.0e9).contains(&n) {
        return Err(format!(
            "{what}: {length:e} m is not a usable number of dz = {dz:e} m cells"
        ));
    }
    Ok(n as usize)
}

impl ZLayout {
    /// Lay out z for columns up to `structure_height_m`. One spare empty
    /// layer above the tallest admitted column keeps the cell that gains
    /// material (height derivative) inside the stored range.
    pub fn new(
        dz: f64,
        air_below_m: f64,
        structure_height_m: f64,
        exit_height_m: f64,
        air_above_exit_m: f64,
        cpml: usize,
    ) -> Result<Self, String> {
        if !(dz.is_finite() && dz > 0.0) {
            return Err("mesh.dz_m: must be positive and finite".into());
        }
        if cpml < 4 {
            return Err("domain.cpml_cells_z: need at least 4".into());
        }
        let n_below = cells("domain.air_below_m", air_below_m, dz)?;
        let k_base = cpml + n_below;
        let k_source = cpml + (n_below as f64 / 3.0).round() as usize;
        if k_source < cpml + MIN_PLANE_GAP || k_base < k_source + MIN_PLANE_GAP {
            return Err(format!(
                "domain.air_below_m: {n_below} cells leave less than {MIN_PLANE_GAP} cells around the source plane"
            ));
        }
        let top = (structure_height_m / dz - 1e-9).ceil().max(0.0);
        if !top.is_finite() || top > 1.0e9 {
            return Err("domain.structure_height_m: out of range".into());
        }
        let structure_cells = top as usize + 1;
        let k_exit = k_base + cells("domain.exit_height_m", exit_height_m, dz)?;
        if k_exit < k_base + top as usize + MIN_PLANE_GAP {
            return Err(format!(
                "domain.exit_height_m: exit plane is less than {MIN_PLANE_GAP} cells above the tallest admitted column"
            ));
        }
        let n_above = cells("domain.air_above_exit_m", air_above_exit_m, dz)?;
        if n_above < MIN_EXIT_CPML_GAP {
            return Err(format!(
                "domain.air_above_exit_m: need at least {MIN_EXIT_CPML_GAP} cells"
            ));
        }
        Ok(Self {
            nz: k_exit + n_above + cpml,
            cpml,
            k_source,
            k_base,
            k_exit,
            structure_cells,
        })
    }

    /// The z layout of a periodic-cell run (parity tests).
    pub fn from_periodic(l: &Layout) -> Self {
        Self {
            nz: l.nz,
            cpml: l.cpml,
            k_source: l.k_source,
            k_base: l.k_base,
            k_exit: l.k_exit,
            structure_cells: l.structure_cells_z,
        }
    }

    /// Node planes `lo..hi` whose E coefficients are stored per edge.
    pub fn material_range(&self) -> (usize, usize) {
        (self.k_base, self.k_base + self.structure_cells + 1)
    }
}

/// Mesh of one tile (or of the one-column reference).
#[derive(Clone, Debug, PartialEq)]
pub struct TileGrid {
    pub nx: usize,
    pub ny: usize,
    pub dx: f64,
    pub dy: f64,
    pub dz: f64,
    pub dt: f64,
    /// CPML mesh cells on each x side; 0 means x is periodic.
    pub px: usize,
    /// CPML mesh cells on each y side; 0 means y is periodic.
    pub py: usize,
    pub z: ZLayout,
}

impl TileGrid {
    pub fn new(
        nx: usize,
        ny: usize,
        dx: f64,
        dy: f64,
        dz: f64,
        cfl: f64,
        px: usize,
        py: usize,
        z: ZLayout,
    ) -> Result<Self, String> {
        if nx == 0 || ny == 0 {
            return Err("tile: empty lateral mesh".into());
        }
        if (px > 0 && nx < 2 * px + 2) || (py > 0 && ny < 2 * py + 2) {
            return Err("tile: lateral mesh is smaller than its CPML".into());
        }
        if !(cfl > 0.0 && cfl <= 1.0) {
            return Err("time.cfl: must be in (0, 1]".into());
        }
        let words = (nx as u128) * (ny as u128) * (z.nz as u128 + 1);
        if words > u32::MAX as u128 {
            return Err(format!(
                "tile: {nx} x {ny} x {} field words exceed the kernel index range 2^32",
                z.nz + 1
            ));
        }
        let dt = cfl / (C0 * (1.0 / (dx * dx) + 1.0 / (dy * dy) + 1.0 / (dz * dz)).sqrt());
        Ok(Self {
            nx,
            ny,
            dx,
            dy,
            dz,
            dt,
            px,
            py,
            z,
        })
    }

    pub fn columns(&self) -> usize {
        self.nx * self.ny
    }

    pub fn nzp(&self) -> usize {
        self.z.nz + 1
    }

    pub fn field_words(&self) -> usize {
        self.columns() * self.nzp()
    }

    pub fn yee_cells(&self) -> u64 {
        self.columns() as u64 * self.z.nz as u64
    }
}

/// CPML polynomial order, as the periodic-cell solver.
pub const CPML_ORDER: i32 = 3;
pub const CPML_KAPPA_MAX: f64 = 3.0;
pub const CPML_ALPHA_MAX: f64 = 0.05;

/// Six profiles of one axis: `1/(kappa d)`, `b`, `c` at E positions `n`, then
/// at H positions `n + 1/2`, for `n` in `0..len`. The lower PML spans
/// `[0, pml]`, the upper `[cells - pml, cells]`; `pml == 0` is no PML.
pub fn axis_profiles(cells: usize, len: usize, pml: usize, d: f64, dt: f64) -> [Vec<f64>; 6] {
    let mut out = [
        vec![1.0 / d; len],
        vec![1.0; len],
        vec![0.0; len],
        vec![1.0 / d; len],
        vec![1.0; len],
        vec![0.0; len],
    ];
    if pml == 0 {
        return out;
    }
    let sigma_max = 0.8 * (CPML_ORDER as f64 + 1.0) / (ETA0 * d);
    let depth = pml as f64;
    let lower_top = pml as f64;
    let upper_bottom = (cells - pml) as f64;
    let d_of = |x: f64| -> f64 {
        if x < lower_top {
            (lower_top - x) / depth
        } else if x > upper_bottom {
            (x - upper_bottom) / depth
        } else {
            0.0
        }
    };
    let coef = |depth_fraction: f64| -> (f64, f64, f64) {
        if depth_fraction <= 0.0 {
            return (1.0 / d, 1.0, 0.0);
        }
        let g = depth_fraction.powi(CPML_ORDER);
        let sigma = sigma_max * g;
        let kappa = 1.0 + (CPML_KAPPA_MAX - 1.0) * g;
        let alpha = CPML_ALPHA_MAX * (1.0 - depth_fraction);
        let b = (-(sigma / kappa + alpha) * dt / EPS0).exp();
        let c = sigma / (sigma * kappa + kappa * kappa * alpha) * (b - 1.0);
        (1.0 / (kappa * d), b, c)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::periodic_cell::layout::Cpml;

    #[test]
    fn z_profiles_equal_the_periodic_cell_profiles() {
        let l = Layout {
            nx: 4,
            ny: 4,
            nz: 120,
            dx: 1.5e-4,
            dy: 1.5e-4,
            dz: 1.0e-4,
            dt: 2.0e-13,
            cpml: 16,
            k_source: 26,
            k_reflection: 31,
            k_base: 46,
            k_exit: 80,
            structure_cells_z: 20,
        };
        let reference = Cpml::new(&l).unwrap();
        let mine = axis_profiles(l.nz, l.nz + 1, l.cpml, l.dz, l.dt);
        assert_eq!(mine[0], reference.ikz_e);
        assert_eq!(mine[1], reference.b_e);
        assert_eq!(mine[2], reference.c_e);
        assert_eq!(mine[3], reference.ikz_h);
        assert_eq!(mine[4], reference.b_h);
        assert_eq!(mine[5], reference.c_h);
    }

    #[test]
    fn layout_keeps_a_spare_layer_and_plane_gaps() {
        let z = ZLayout::new(1.0e-4, 3.0e-3, 9.0e-3, 10.0e-3, 3.0e-3, 16).unwrap();
        assert_eq!(z.k_base, 46);
        assert_eq!(z.k_source, 26);
        assert_eq!(z.structure_cells, 91);
        assert_eq!(z.k_exit, 146);
        assert_eq!(z.nz, 146 + 30 + 16);
        assert_eq!(z.material_range(), (46, 138));
        assert!(ZLayout::new(1.0e-4, 3.0e-3, 9.0e-3, 9.2e-3, 3.0e-3, 16).is_err());
        assert!(ZLayout::new(1.0e-4, 3.0e-4, 9.0e-3, 10.0e-3, 3.0e-3, 16).is_err());
    }
}
