//! Material as the only physical input: height range, level table and mesh
//! follow from the relative permittivity and loss tangent, and the exact
//! slab transmission is the control for uniform tiles.
use crate::periodic_cell::layout::{C0, EPS0};
use rustfft::num_complex::Complex64;

/// Homogeneous lossy dielectric.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Material {
    pub epsilon_r: f64,
    pub loss_tangent: f64,
}

impl Material {
    pub fn new(epsilon_r: f64, loss_tangent: f64) -> Result<Self, String> {
        if !(epsilon_r.is_finite() && epsilon_r > 1.0 && epsilon_r <= 100.0) {
            return Err("material.epsilon_r: must be in (1, 100]".into());
        }
        if !(loss_tangent.is_finite() && (0.0..=1.0).contains(&loss_tangent)) {
            return Err("material.loss_tangent: must be in [0, 1]".into());
        }
        Ok(Self {
            epsilon_r,
            loss_tangent,
        })
    }

    /// Real refractive index.
    pub fn index(&self) -> f64 {
        self.epsilon_r.sqrt()
    }

    /// Constant conductivity that reproduces the loss tangent at `frequency_hz`.
    pub fn conductivity(&self, frequency_hz: f64) -> f64 {
        2.0 * std::f64::consts::PI * frequency_hz * EPS0 * self.epsilon_r * self.loss_tangent
    }

    /// Complex relative permittivity at the loss reference frequency.
    pub fn epsilon_complex(&self) -> Complex64 {
        Complex64::new(self.epsilon_r, -self.epsilon_r * self.loss_tangent)
    }
}

/// Rules that turn a material into a height range, levels and a mesh. The
/// defaults reproduce the LENS-008 PLA study: 0.4 to 9.0 mm in 87 levels of
/// 0.1 mm, 4 mesh cells per pitch and dz 0.1 mm (search), 8 and 0.05 mm
/// (production).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlanRules {
    /// Unit cells per free-space wavelength (pitch = wavelength / this).
    pub cells_per_wavelength: f64,
    /// Thinnest column (mechanical base), m.
    pub base_thickness_m: f64,
    /// Height quantum of the level table, m.
    pub level_step_m: f64,
    /// Levels kept beyond the first 2 pi of phase.
    pub spare_levels: usize,
    /// Smallest admitted number of lateral mesh cells per wavelength in the material.
    pub lateral_cells_per_wavelength: f64,
    /// Smallest admitted number of dz cells per wavelength in the material.
    pub vertical_cells_per_wavelength: f64,
    /// Exit plane height above the tallest level, m.
    pub exit_clearance_m: f64,
}

impl PlanRules {
    /// Search mesh (ranking and gradients).
    pub fn search() -> Self {
        Self {
            cells_per_wavelength: 8.0,
            base_thickness_m: 0.4e-3,
            level_step_m: 0.1e-3,
            spare_levels: 3,
            lateral_cells_per_wavelength: 19.5,
            vertical_cells_per_wavelength: 30.0,
            exit_clearance_m: 1.0e-3,
        }
    }

    /// Production mesh (reported values): twice the search resolution.
    pub fn production() -> Self {
        Self {
            lateral_cells_per_wavelength: 39.0,
            vertical_cells_per_wavelength: 60.0,
            ..Self::search()
        }
    }
}

/// Everything the solver needs that follows from the material.
#[derive(Clone, Debug, PartialEq)]
pub struct MaterialPlan {
    pub material: Material,
    pub frequency_hz: f64,
    pub wavelength_m: f64,
    pub pitch_m: f64,
    pub index: f64,
    /// Height that adds 2 pi of phase relative to air: `wavelength / (n - 1)`.
    pub two_pi_height_m: f64,
    pub min_height_m: f64,
    pub max_height_m: f64,
    pub level_step_m: f64,
    /// Number of levels, `min_height + level_step * (0..levels)`.
    pub levels: usize,
    /// Levels inside the first 2 pi.
    pub principal_levels: usize,
    /// Lateral mesh cells per unit cell.
    pub per_pitch: usize,
    pub dz_m: f64,
    pub exit_height_m: f64,
    pub conductivity_s_per_m: f64,
}

impl MaterialPlan {
    pub fn new(material: Material, frequency_hz: f64, rules: &PlanRules) -> Result<Self, String> {
        if !(frequency_hz.is_finite() && frequency_hz > 0.0) {
            return Err("frequency_hz: must be positive and finite".into());
        }
        for (name, value) in [
            ("cells_per_wavelength", rules.cells_per_wavelength),
            ("level_step_m", rules.level_step_m),
            (
                "lateral_cells_per_wavelength",
                rules.lateral_cells_per_wavelength,
            ),
            (
                "vertical_cells_per_wavelength",
                rules.vertical_cells_per_wavelength,
            ),
        ] {
            if !(value.is_finite() && value > 0.0) {
                return Err(format!("rules.{name}: must be positive and finite"));
            }
        }
        if !(rules.base_thickness_m.is_finite() && rules.base_thickness_m >= 0.0) {
            return Err("rules.base_thickness_m: must be non-negative".into());
        }
        let wavelength = C0 / frequency_hz;
        let n = material.index();
        let in_material = wavelength / n;
        let pitch = wavelength / rules.cells_per_wavelength;
        let two_pi = wavelength / (n - 1.0);
        let principal = (two_pi / rules.level_step_m - 1e-9).ceil() as usize;
        let levels = principal + rules.spare_levels + 1;
        let per_pitch = (rules.lateral_cells_per_wavelength * pitch / in_material - 1e-9)
            .ceil()
            .max(1.0) as usize;
        let split = (rules.vertical_cells_per_wavelength * rules.level_step_m / in_material - 1e-9)
            .ceil()
            .max(1.0);
        let max_height = rules.base_thickness_m + rules.level_step_m * (levels - 1) as f64;
        Ok(Self {
            material,
            frequency_hz,
            wavelength_m: wavelength,
            pitch_m: pitch,
            index: n,
            two_pi_height_m: two_pi,
            min_height_m: rules.base_thickness_m,
            max_height_m: max_height,
            level_step_m: rules.level_step_m,
            levels,
            principal_levels: principal,
            per_pitch,
            dz_m: rules.level_step_m / split,
            exit_height_m: max_height + rules.exit_clearance_m,
            conductivity_s_per_m: material.conductivity(frequency_hz),
        })
    }

    /// The plan as a JSON document (`metaclaw.harp-aperture-material-plan/1`).
    pub fn json(&self) -> serde_json::Value {
        serde_json::json!({
            "schema": "metaclaw.harp-aperture-material-plan/1",
            "material": {
                "epsilon_r": self.material.epsilon_r,
                "loss_tangent": self.material.loss_tangent,
                "refractive_index": self.index,
                "conductivity_s_per_m": self.conductivity_s_per_m,
            },
            "frequency_hz": self.frequency_hz,
            "wavelength_m": self.wavelength_m,
            "pitch_m": self.pitch_m,
            "two_pi_height_m": self.two_pi_height_m,
            "min_height_m": self.min_height_m,
            "max_height_m": self.max_height_m,
            "level_step_m": self.level_step_m,
            "levels": self.levels,
            "principal_levels": self.principal_levels,
            "per_pitch": self.per_pitch,
            "dz_m": self.dz_m,
            "exit_height_m": self.exit_height_m,
            "lateral_cells_per_wavelength_in_material":
                self.per_pitch as f64 * self.wavelength_m / (self.index * self.pitch_m),
            "vertical_cells_per_wavelength_in_material":
                self.wavelength_m / (self.index * self.dz_m),
        })
    }

    /// Height of level `level`.
    pub fn level_height(&self, level: usize) -> f64 {
        self.min_height_m + self.level_step_m * level as f64
    }

    /// Unit-cell phase delay of level `level` relative to level 0, in the
    /// thin-slab estimate `k0 (n - 1) dh` (no Fabry-Perot ripple).
    pub fn level_delay_rad(&self, level: usize) -> f64 {
        2.0 * std::f64::consts::PI * self.level_step_m * level as f64 / self.two_pi_height_m
    }
}

/// Linear polarisation relative to the plane of incidence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlabPolarization {
    /// E normal to the plane of incidence (s).
    Te,
    /// E in the plane of incidence (p).
    Tm,
}

/// Exact air/slab/air response at incidence angle `theta` (rad): the
/// transmission relative to the same air path (E amplitude of the transmitted
/// wave over that of the incident wave, both referred to the entry face and
/// propagated through air), and the reflection referred to the entry face.
pub fn slab_response(
    material: &Material,
    wavelength_m: f64,
    height_m: f64,
    theta: f64,
    polarization: SlabPolarization,
) -> (Complex64, Complex64) {
    let k0 = 2.0 * std::f64::consts::PI / wavelength_m;
    let eps = material.epsilon_complex();
    let (s, c) = theta.sin_cos();
    let kz0 = Complex64::new(k0 * c, 0.0);
    // Decaying branch for exp(+j omega t): Im(kz1) <= 0.
    let mut root = (eps - s * s).sqrt();
    if root.im > 0.0 {
        root = -root;
    }
    let kz1 = root * k0;
    let rho = match polarization {
        SlabPolarization::Te => (kz0 - kz1) / (kz0 + kz1),
        SlabPolarization::Tm => (eps * kz0 - kz1) / (eps * kz0 + kz1),
    };
    let travel = (Complex64::new(0.0, -1.0) * kz1 * height_m).exp();
    let den = Complex64::new(1.0, 0.0) - rho * rho * travel * travel;
    let t = (Complex64::new(1.0, 0.0) - rho * rho) * travel / den
        * (Complex64::new(0.0, 1.0) * kz0 * height_m).exp();
    let r = rho * (Complex64::new(1.0, 0.0) - travel * travel) / den;
    (t, r)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pla_plan_reproduces_the_lens_008_table() {
        let pla = Material::new(2.57, 0.015).unwrap();
        let search = MaterialPlan::new(pla, 60.0e9, &PlanRules::search()).unwrap();
        assert_eq!(search.levels, 87);
        assert_eq!(search.principal_levels, 83);
        assert_eq!(search.per_pitch, 4);
        assert!((search.dz_m - 1.0e-4).abs() < 1e-18);
        assert!((search.min_height_m - 0.4e-3).abs() < 1e-18);
        assert!((search.max_height_m - 9.0e-3).abs() < 1e-15);
        assert!((search.exit_height_m - 10.0e-3).abs() < 1e-15);
        assert!((search.pitch_m - 0.624_567_620_8e-3).abs() < 1e-12);
        assert!((search.two_pi_height_m - 8.28447e-3).abs() < 1e-7);
        let production = MaterialPlan::new(pla, 60.0e9, &PlanRules::production()).unwrap();
        assert_eq!(production.per_pitch, 8);
        assert!((production.dz_m - 0.5e-4).abs() < 1e-18);
    }

    #[test]
    fn a_denser_material_shortens_the_range_and_refines_the_mesh() {
        let dense = Material::new(4.4, 0.004).unwrap();
        let plan = MaterialPlan::new(dense, 60.0e9, &PlanRules::search()).unwrap();
        assert!((plan.two_pi_height_m - 4.55217e-3).abs() < 1e-7);
        assert_eq!(plan.principal_levels, 46);
        assert_eq!(plan.levels, 50);
        assert_eq!(plan.per_pitch, 6);
        assert!((plan.dz_m - 0.5e-4).abs() < 1e-18);
        assert!((plan.max_height_m - 5.3e-3).abs() < 1e-15);
    }

    #[test]
    fn slab_response_matches_the_normal_incidence_closed_form() {
        let pla = Material::new(2.57, 0.015).unwrap();
        let lam = C0 / 60.0e9;
        let k0 = 2.0 * std::f64::consts::PI / lam;
        let n = pla.epsilon_complex().sqrt();
        for h in [0.4e-3, 2.0e-3, 5.0e-3, 8.7e-3] {
            let travel = (Complex64::new(0.0, -1.0) * n * k0 * h).exp();
            let den = (n + 1.0) * (n + 1.0) - (n - 1.0) * (n - 1.0) * travel * travel;
            let t = n * 4.0 * travel / den * Complex64::new(0.0, k0 * h).exp();
            let r = (Complex64::new(1.0, 0.0) - n * n)
                * (Complex64::new(1.0, 0.0) - travel * travel)
                / den;
            for pol in [SlabPolarization::Te, SlabPolarization::Tm] {
                let (t2, r2) = slab_response(&pla, lam, h, 0.0, pol);
                assert!((t - t2).norm() < 1e-13, "{h} {pol:?}");
                // TM reflection has the opposite sign convention for E at normal incidence.
                let sign = if pol == SlabPolarization::Te {
                    1.0
                } else {
                    -1.0
                };
                assert!((r - r2 * sign).norm() < 1e-13, "{h} {pol:?}");
            }
        }
    }

    #[test]
    fn lossless_slab_conserves_power_at_oblique_incidence() {
        let glass = Material::new(3.0, 0.0).unwrap();
        for theta in [0.0, 0.4, 0.9] {
            for pol in [SlabPolarization::Te, SlabPolarization::Tm] {
                let (t, r) = slab_response(&glass, 5.0e-3, 2.3e-3, theta, pol);
                assert!((t.norm_sqr() + r.norm_sqr() - 1.0).abs() < 1e-12);
            }
        }
    }
}
