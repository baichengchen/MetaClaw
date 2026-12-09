//! Physical incident-source definitions, separate from the lumped-port path.
//!
//! Convention: exp(-i omega t), outgoing exp(+i k r), peak SI phasors.
//! This module evaluates the exact vacuum Hertzian electric dipole, including
//! reactive near fields. It does NOT describe a measured radar antenna and is
//! NOT yet a discrete Yee/TFSF injection backend. Love-equivalence samples need
//! a separately qualified, staggered-grid integration before native propagation.
use rustfft::num_complex::Complex64 as C;
use serde_json::Value;
use std::f64::consts::PI;

pub const C0: f64 = 299_792_458.;
pub const MU0: f64 = 1.256_637_062_12e-6;
pub const EPS0: f64 = 1. / (MU0 * C0 * C0);
pub type ComplexVector = [C; 3];
pub type Result<T> = std::result::Result<T, String>;

#[derive(Clone, Debug)]
pub struct Dipole {
    position_m: [f64; 3],
    frequency_hz: f64,
    moment_cm: ComplexVector,
    provenance: String,
}
#[derive(Clone, Copy, Debug)]
pub struct Fields {
    /// Peak electric-field phasor, V/m.
    pub e: ComplexVector,
    /// Peak magnetic-field phasor, A/m.
    pub h: ComplexVector,
}
impl Fields {
    /// Explicit conversion to HARP native DFT convention exp(+i omega t).
    /// A silent pass-through would reverse spatial phase and reactive power.
    pub fn to_native_positive_time(
        self,
    ) -> (
        [crate::observe::Complex64; 3],
        [crate::observe::Complex64; 3],
    ) {
        let convert = |v: ComplexVector| {
            v.map(|z| crate::observe::Complex64 {
                re: z.re,
                im: -z.im,
            })
        };
        (convert(self.e), convert(self.h))
    }
}
/// Exact homogeneous-vacuum plane wave, useful as an independent finite-body
/// validation excitation. It is not substituted for the specified radar feed.
#[derive(Clone, Debug)]
pub struct PlaneWave {
    frequency_hz: f64,
    direction: [f64; 3],
    phase_origin_m: [f64; 3],
    electric_v_m: ComplexVector,
    provenance: String,
}
impl PlaneWave {
    pub fn new(
        frequency_hz: f64,
        direction: [f64; 3],
        phase_origin_m: [f64; 3],
        electric_v_m: ComplexVector,
        provenance: impl Into<String>,
    ) -> Result<Self> {
        let provenance = provenance.into();
        let length = direction.iter().map(|x| x * x).sum::<f64>();
        let amplitude = norm2(electric_v_m);
        let longitudinal = (0..3)
            .map(|i| electric_v_m[i] * direction[i])
            .sum::<C>()
            .norm();
        if !frequency_hz.is_finite()
            || frequency_hz <= 0.
            || !length.is_finite()
            || (length - 1.).abs() > 1e-12
            || !phase_origin_m.iter().all(|v| v.is_finite())
            || !finite(electric_v_m)
            || !amplitude.is_finite()
            || amplitude <= 0.
            || longitudinal > 1e-12 * amplitude.sqrt()
            || provenance.trim().is_empty()
            || provenance.len() > 4096
        {
            return Err("Plane wave requires positive frequency, unit direction, transverse finite peak E, SI origin and provenance".into());
        }
        Ok(Self {
            frequency_hz,
            direction,
            phase_origin_m,
            electric_v_m,
            provenance,
        })
    }
    pub fn frequency_hz(&self) -> f64 {
        self.frequency_hz
    }
    pub fn provenance(&self) -> &str {
        &self.provenance
    }
    pub fn field(&self, position_m: [f64; 3]) -> Result<Fields> {
        if !position_m.iter().all(|x| x.is_finite()) {
            return Err("Nonfinite plane-wave sample position".into());
        }
        let distance = (0..3)
            .map(|i| self.direction[i] * (position_m[i] - self.phase_origin_m[i]))
            .sum::<f64>();
        let phase = C::from_polar(1., 2. * PI * self.frequency_hz / C0 * distance);
        let e = self.electric_v_m.map(|z| z * phase);
        let h = cross(self.direction, e).map(|z| z / (MU0 / EPS0).sqrt());
        if !finite(e) || !finite(h) {
            return Err("Plane-wave sample overflow".into());
        }
        Ok(Fields { e, h })
    }
    pub fn intensity_w_m2(&self) -> f64 {
        norm2(self.electric_v_m) / (2. * (MU0 / EPS0).sqrt())
    }
}

/// Native exp(+i omega t) incident phasors in vacuum energy coordinates.
/// These are samples, NOT a source applied to a propagation state.
#[derive(Clone, Debug)]
pub struct NativeIncidentSamples {
    pub frequency_hz: f64,
    pub electric: Vec<crate::observe::Complex64>,
    pub magnetic: Vec<crate::observe::Complex64>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reproduce {
    /// Reproduce source-free incident fields inside; fields outside are zero.
    Interior,
    /// Reproduce radiated fields outside; fields inside are zero.
    Exterior,
}
#[derive(Clone, Copy, Debug)]
pub struct SurfaceSample {
    pub position_m: [f64; 3],
    pub outward_normal: [f64; 3],
    pub area_m2: f64,
    /// Electric sheet-current phasor, A/m (NOT area integrated).
    pub electric_current: ComplexVector,
    /// Magnetic sheet-current phasor, V/m (NOT area integrated).
    pub magnetic_current: ComplexVector,
}
fn norm2(v: ComplexVector) -> f64 {
    v.iter().map(|x| x.norm_sqr()).sum()
}
fn cross(n: [f64; 3], v: ComplexVector) -> ComplexVector {
    [
        v[2] * n[1] - v[1] * n[2],
        v[0] * n[2] - v[2] * n[0],
        v[1] * n[0] - v[0] * n[1],
    ]
}
fn finite(v: ComplexVector) -> bool {
    v.iter().all(|x| x.re.is_finite() && x.im.is_finite())
}
fn real3(v: &Value, name: &str) -> Result<[f64; 3]> {
    let a = v
        .as_array()
        .filter(|a| a.len() == 3)
        .ok_or_else(|| format!("{name}: expected three SI values"))?;
    let mut out = [0.; 3];
    for i in 0..3 {
        out[i] = a[i]
            .as_f64()
            .filter(|x| x.is_finite())
            .ok_or_else(|| format!("{name}: finite values required"))?;
    }
    Ok(out)
}
impl Dipole {
    /// Exact ideal vacuum source. A nonzero finite complex dipole moment is
    /// specified in coulomb metres. Arbitrary complex polarization is allowed.
    pub fn new(
        position_m: [f64; 3],
        frequency_hz: f64,
        moment_cm: ComplexVector,
        provenance: impl Into<String>,
    ) -> Result<Self> {
        let provenance = provenance.into();
        if !position_m.iter().all(|v| v.is_finite())
            || !frequency_hz.is_finite()
            || frequency_hz <= 0.
            || !finite(moment_cm)
            || !norm2(moment_cm).is_finite()
            || norm2(moment_cm) <= 0.
            || provenance.trim().is_empty()
            || provenance.len() > 4096
        {
            return Err("Dipole requires finite SI position, positive frequency, nonzero finite moment and explicit provenance".into());
        }
        let source = Self {
            position_m,
            frequency_hz,
            moment_cm,
            provenance,
        };
        if !source.radiated_power_w().is_finite() || source.radiated_power_w() <= 0. {
            return Err("Dipole power overflows or underflows".into());
        }
        Ok(source)
    }
    /// Explicit peak-phasor, ideal-dipole power normalization. This does not
    /// infer antenna gain or a measured feed pattern from radar transmit power.
    pub fn from_power(
        position_m: [f64; 3],
        frequency_hz: f64,
        power_w: f64,
        polarization: ComplexVector,
        provenance: impl Into<String>,
    ) -> Result<Self> {
        let n = norm2(polarization);
        if !power_w.is_finite()
            || power_w <= 0.
            || !frequency_hz.is_finite()
            || frequency_hz <= 0.
            || !finite(polarization)
            || !n.is_finite()
            || n <= 0.
        {
            return Err("Invalid ideal-dipole power, frequency or polarization".into());
        }
        let k = 2. * PI * frequency_hz / C0;
        let scale = (power_w * 12. * PI * EPS0 / (C0 * k.powi(4) * n)).sqrt();
        Self::new(
            position_m,
            frequency_hz,
            polarization.map(|x| x * scale),
            provenance,
        )
    }
    /// Versioned JSON contract; unknown keys fail closed. `polarization` is
    /// three [real,imag] components, normalized by this constructor.
    pub fn from_json(value: &Value) -> Result<Self> {
        let object = value
            .as_object()
            .ok_or("Incident source must be an object")?;
        let keys = [
            "schema",
            "model",
            "position_m",
            "frequency_hz",
            "radiated_power_w",
            "polarization",
            "provenance",
            "phasor_convention",
        ];
        if object.keys().any(|key| !keys.contains(&key.as_str()))
            || value["schema"] != "metaclaw.harp.incident-dipole/1"
            || value["model"] != "ideal_vacuum_hertzian_electric_dipole"
            || value["phasor_convention"] != "exp(-i omega t)"
        {
            return Err("Unsupported incident model/schema or unknown source key".into());
        }
        let position = real3(&value["position_m"], "position_m")?;
        let frequency = value["frequency_hz"]
            .as_f64()
            .ok_or("frequency_hz missing")?;
        let power = value["radiated_power_w"]
            .as_f64()
            .ok_or("radiated_power_w missing")?;
        let pol = value["polarization"]
            .as_array()
            .filter(|v| v.len() == 3)
            .ok_or("polarization requires three complex components")?;
        let mut polarization = [C::new(0., 0.); 3];
        for i in 0..3 {
            let pair = pol[i]
                .as_array()
                .filter(|v| v.len() == 2)
                .ok_or("polarization component requires [real,imag]")?;
            polarization[i] = C::new(
                pair[0].as_f64().ok_or("invalid polarization real")?,
                pair[1].as_f64().ok_or("invalid polarization imaginary")?,
            );
        }
        Self::from_power(
            position,
            frequency,
            power,
            polarization,
            value["provenance"].as_str().ok_or("provenance missing")?,
        )
    }
    /// Sample the existing HARP staggered vacuum lattice, preserving native
    /// energy-coordinate normalization and explicit positive-time convention.
    /// No material-weighted incident field or unbounded allocation is admitted.
    pub fn sample_native_vacuum_lattice(
        &self,
        lattice: &crate::near_to_far::YeeLattice,
        max_values: usize,
    ) -> Result<NativeIncidentSamples> {
        let count = lattice
            .electric
            .coordinates
            .len()
            .checked_add(lattice.magnetic.coordinates.len())
            .ok_or("Incident sample count overflow")?;
        if count > max_values {
            return Err("Incident sample allocation exceeds declared value budget".into());
        }
        let sample = |field: &crate::near_to_far::LatticeField,
                      electric: bool|
         -> Result<Vec<crate::observe::Complex64>> {
            let len = field.coordinates.len();
            if [
                field.components.len(),
                field.volume.len(),
                field.mass.len(),
                field.sqrt_mass.len(),
            ]
            .iter()
            .any(|&n| n != len)
            {
                return Err("Inconsistent native incident lattice".into());
            }
            let constitutive = if electric {
                crate::physical::EPS0
            } else {
                crate::physical::MU0
            };
            let mut output = Vec::with_capacity(len);
            for i in 0..len {
                let mass = field.mass[i];
                let volume = field.volume[i];
                let scale = field.sqrt_mass[i];
                if field.components[i] > 2
                    || !mass.is_finite()
                    || mass <= 0.
                    || !volume.is_finite()
                    || volume <= 0.
                    || !scale.is_finite()
                    || scale <= 0.
                    || (mass / (constitutive * volume) - 1.).abs() > 1e-12
                    || (scale * scale / mass - 1.).abs() > 1e-12
                {
                    return Err(
                        "Incident lattice must have finite vacuum mass and exact state-to-SI scale"
                            .into(),
                    );
                }
                let f = self.field(field.coordinates[i])?;
                let (e, h) = f.to_native_positive_time();
                let z = if electric { e } else { h }[field.components[i] as usize];
                let value = crate::observe::Complex64 {
                    re: z.re * scale,
                    im: z.im * scale,
                };
                if !value.re.is_finite() || !value.im.is_finite() {
                    return Err("Incident native sample overflow".into());
                }
                output.push(value);
            }
            Ok(output)
        };
        Ok(NativeIncidentSamples {
            frequency_hz: self.frequency_hz,
            electric: sample(&lattice.electric, true)?,
            magnetic: sample(&lattice.magnetic, false)?,
        })
    }
    /// Owned provenance allocation only, excluding inline source metadata.
    pub(crate) fn heap_bytes(&self) -> usize { self.provenance.capacity() }
    pub fn moment_c_m(&self) -> ComplexVector {
        self.moment_cm
    }
    pub fn position_m(&self) -> [f64; 3] {
        self.position_m
    }
    pub fn frequency_hz(&self) -> f64 {
        self.frequency_hz
    }
    pub fn provenance(&self) -> &str {
        &self.provenance
    }
    pub fn radiated_power_w(&self) -> f64 {
        let k = 2. * PI * self.frequency_hz / C0;
        C0 * k.powi(4) * norm2(self.moment_cm) / (12. * PI * EPS0)
    }
    pub fn field(&self, position_m: [f64; 3]) -> Result<Fields> {
        if !position_m.iter().all(|x| x.is_finite()) {
            return Err("Nonfinite field position".into());
        }
        let d = std::array::from_fn::<_, 3, _>(|i| position_m[i] - self.position_m[i]);
        let r = d.iter().map(|x| x * x).sum::<f64>().sqrt();
        if !r.is_finite() || r <= 0. {
            return Err("Field at dipole singularity or invalid distance".into());
        }
        let n = d.map(|x| x / r);
        let k = 2. * PI * self.frequency_hz / C0;
        let omega = k * C0;
        let np = (0..3).map(|i| self.moment_cm[i] * n[i]).sum::<C>();
        let phase = C::from_polar(1., k * r);
        let near = C::new(1. / r.powi(3), -k / r.powi(2));
        let e = std::array::from_fn(|i| {
            phase / (4. * PI * EPS0)
                * (k * k / r * (self.moment_cm[i] - np * n[i])
                    + near * (3. * np * n[i] - self.moment_cm[i]))
        });
        let h =
            cross(n, self.moment_cm).map(|x| phase * omega / (4. * PI * r) * C::new(k, 1. / r) * x);
        if !finite(e) || !finite(h) {
            return Err("Incident field overflow".into());
        }
        Ok(Fields { e, h })
    }
    /// Midpoint quadrature samples on a closed axis-aligned box, outward
    /// normals. No implicit sheet-current discretization/injection is claimed.
    /// Source must lie outside for Interior and inside for Exterior reproduction.
    pub fn sample_box(
        &self,
        min: [f64; 3],
        max: [f64; 3],
        panels_per_axis: usize,
        reproduce: Reproduce,
    ) -> Result<Vec<SurfaceSample>> {
        if panels_per_axis == 0
            || panels_per_axis > 128
            || !(0..3).all(|i| min[i].is_finite() && max[i].is_finite() && min[i] < max[i])
        {
            return Err("Invalid box or sample budget (1..128 panels per axis)".into());
        }
        let inside = (0..3).all(|i| self.position_m[i] > min[i] && self.position_m[i] < max[i]);
        let on_boundary =
            (0..3).all(|i| self.position_m[i] >= min[i] && self.position_m[i] <= max[i]) && !inside;
        if on_boundary || inside != (reproduce == Reproduce::Exterior) {
            return Err("Source location incompatible with source-free equivalent region".into());
        }
        let n = panels_per_axis;
        let mut samples = Vec::with_capacity(6 * n * n);
        for axis in 0..3 {
            let a = (axis + 1) % 3;
            let b = (axis + 2) % 3;
            let da = (max[a] - min[a]) / n as f64;
            let db = (max[b] - min[b]) / n as f64;
            for upper in [false, true] {
                for i in 0..n {
                    for j in 0..n {
                        let mut p = min;
                        p[axis] = if upper { max[axis] } else { min[axis] };
                        p[a] += (i as f64 + 0.5) * da;
                        p[b] += (j as f64 + 0.5) * db;
                        let mut normal = [0.; 3];
                        normal[axis] = if upper { 1. } else { -1. };
                        let fields = self.field(p)?;
                        let (electric_current, magnetic_current) =
                            equivalent_currents(fields, normal, reproduce)?;
                        samples.push(SurfaceSample {
                            position_m: p,
                            outward_normal: normal,
                            area_m2: da * db,
                            electric_current,
                            magnetic_current,
                        });
                    }
                }
            }
        }
        Ok(samples)
    }
}
/// Maxwell jump conditions for a surface with normal directed from interior
/// to exterior: n×(Hout-Hin)=J, n×(Eout-Ein)=-M.
pub fn equivalent_currents(
    fields: Fields,
    outward_normal: [f64; 3],
    reproduce: Reproduce,
) -> Result<(ComplexVector, ComplexVector)> {
    let n2 = outward_normal.iter().map(|x| x * x).sum::<f64>();
    if !finite(fields.e) || !finite(fields.h) || !n2.is_finite() || (n2 - 1.).abs() > 1e-12 {
        return Err("Finite fields and unit outward normal required".into());
    }
    let sign = if reproduce == Reproduce::Exterior {
        1.
    } else {
        -1.
    };
    Ok((
        cross(outward_normal, fields.h).map(|x| x * sign),
        cross(outward_normal, fields.e).map(|x| -x * sign),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn source() -> Dipole {
        Dipole::from_power(
            [0.; 3],
            2e9,
            1.,
            [C::new(0., 0.), C::new(0., 0.), C::new(1., 0.)],
            "Ideal dipole verification, not a measured radar",
        )
        .unwrap()
    }
    fn relative(a: ComplexVector, b: ComplexVector) -> f64 {
        (norm2(std::array::from_fn(|i| a[i] - b[i])) / norm2(b)).sqrt()
    }
    #[test]
    fn sphere_flux_matches_independent_dipole_power_at_near_and_far_radii() {
        let s = source();
        assert!((s.radiated_power_w() - 1.).abs() < 1e-14);
        for radius in [0.002, 0.05, 5.] {
            let mut power = 0.;
            let count = 256;
            for i in 0..count {
                let mu = -1. + 2. * (i as f64 + 0.5) / count as f64;
                let n = [(1. - mu * mu).sqrt(), 0., mu];
                let f = s.field(n.map(|x| x * radius)).unwrap();
                let h = f.h.map(|z| z.conj());
                let flux = [
                    f.e[1] * h[2] - f.e[2] * h[1],
                    f.e[2] * h[0] - f.e[0] * h[2],
                    f.e[0] * h[1] - f.e[1] * h[0],
                ];
                power += 0.5
                    * (0..3).map(|a| flux[a].re * n[a]).sum::<f64>()
                    * radius
                    * radius
                    * 4.
                    * PI
                    / count as f64;
            }
            assert!((power - 1.).abs() < 8e-6, "r={radius}, P={power}");
        }
    }
    fn curl(s: &Dipole, p: [f64; 3], electric: bool) -> ComplexVector {
        let h = 1e-6;
        let mut derivative = [[C::new(0., 0.); 3]; 3];
        for axis in 0..3 {
            let mut plus = p;
            let mut minus = p;
            plus[axis] += h;
            minus[axis] -= h;
            let a = s.field(plus).unwrap();
            let b = s.field(minus).unwrap();
            let (a, b) = if electric { (a.e, b.e) } else { (a.h, b.h) };
            for c in 0..3 {
                derivative[axis][c] = (a[c] - b[c]) / (2. * h);
            }
        }
        [
            derivative[1][2] - derivative[2][1],
            derivative[2][0] - derivative[0][2],
            derivative[0][1] - derivative[1][0],
        ]
    }
    #[test]
    fn independent_spatial_curls_satisfy_both_maxwell_equations() {
        let s = source();
        let omega = 2. * PI * s.frequency_hz();
        for p in [[0.02, 0.03, 0.04], [0.4, 0.2, 0.7]] {
            let f = s.field(p).unwrap();
            assert!(relative(curl(&s, p, true), f.h.map(|x| C::new(0., omega * MU0) * x)) < 1e-7);
            assert!(
                relative(
                    curl(&s, p, false),
                    f.e.map(|x| C::new(0., -omega * EPS0) * x)
                ) < 1e-7
            );
        }
    }
    #[test]
    fn far_field_is_transverse_and_has_vacuum_impedance() {
        let s = source();
        let f = s.field([1000., 0., 0.]).unwrap();
        assert!(f.e[0].norm() < 1e-20);
        assert!(f.h[0].norm() < 1e-20);
        assert!((f.e[2].norm() / f.h[1].norm() - (MU0 / EPS0).sqrt()).abs() < 1e-5);
        // Positive outward energy flow for exp(-iwt), outgoing exp(+ikr).
        assert!((-f.e[2] * f.h[1].conj()).re > 0.);
    }
    #[test]
    fn sheet_current_signs_match_maxwell_jump_conditions() {
        let f = source().field([0.1, 0.2, 0.3]).unwrap();
        let n = [0., 0., 1.];
        let (j, m) = equivalent_currents(f, n, Reproduce::Exterior).unwrap();
        let (ji, mi) = equivalent_currents(f, n, Reproduce::Interior).unwrap();
        assert_eq!(j, cross(n, f.h));
        assert_eq!(m, cross(n, f.e).map(|x| -x));
        assert_eq!(ji, j.map(|x| -x));
        assert_eq!(mi, m.map(|x| -x));
        assert!(equivalent_currents(f, [0., 0., 2.], Reproduce::Interior).is_err());
    }
    #[test]
    fn closed_box_contract_enforces_source_free_reproduction_region() {
        let s = source();
        let samples = s
            .sample_box([-0.1; 3], [0.1; 3], 4, Reproduce::Exterior)
            .unwrap();
        assert_eq!(samples.len(), 96);
        assert!((samples.iter().map(|p| p.area_m2).sum::<f64>() - 0.24).abs() < 1e-14);
        assert!(
            s.sample_box([-0.1; 3], [0.1; 3], 4, Reproduce::Interior)
                .is_err()
        );
        assert!(
            s.sample_box([1.; 3], [2.; 3], 4, Reproduce::Interior)
                .is_ok()
        );
        assert!(
            s.sample_box([1.; 3], [2.; 3], 4, Reproduce::Exterior)
                .is_err()
        );
    }
    #[test]
    fn versioned_contract_rejects_ambiguous_or_nonfinite_sources() {
        let mut v = serde_json::json!({"schema":"metaclaw.harp.incident-dipole/1","model":"ideal_vacuum_hertzian_electric_dipole","phasor_convention":"exp(-i omega t)","position_m":[0.,0.,-5.],"frequency_hz":60e9,"radiated_power_w":1.,"polarization":[[1.,0.],[0.,0.],[0.,0.]],"provenance":"Assumed ideal x-directed electric dipole; not measured radar"});
        let s = Dipole::from_json(&v).unwrap();
        assert_eq!(s.position_m(), [0., 0., -5.]);
        assert!(s.field([0.; 3]).is_ok());
        v["unknown"] = Value::Bool(true);
        assert!(Dipole::from_json(&v).is_err());
        assert!(source().field([0.; 3]).is_err());
        assert!(source().field([f64::NAN, 0., 0.]).is_err());
        assert!(Dipole::from_power([0.; 3], 60e9, 1., [C::new(0., 0.); 3], "test").is_err());
    }
    #[test]
    fn native_huygens_power_and_phase_match_exact_dipole_after_explicit_conversion() {
        use crate::near_to_far::{
            HomogeneousMedium, SurfaceFields, angular_grid, rectangular_box, transform,
        };
        let s = source();
        let b = rectangular_box([[-0.04, 0.04]; 3], [3; 3], 6).unwrap();
        let mut e = Vec::new();
        let mut h = Vec::new();
        for &point in b.points_m() {
            let (ei, hi) = s.field(point).unwrap().to_native_positive_time();
            e.push(ei);
            h.push(hi);
        }
        let fields = SurfaceFields::new(&b, e, h, HomogeneousMedium::default()).unwrap();
        let angular = angular_grid(12, 24).unwrap();
        let far = transform(&fields, s.frequency_hz(), &angular).unwrap();
        assert!((far.radiated_power_w() - s.radiated_power_w()).abs() < 2e-6);
        // Far coefficients of the real z-directed dipole must have the correct
        // signed real theta component, not merely matching magnitude/power.
        assert!(far.e_theta().iter().all(|z| z.re < 0.));
        assert!(far.e_theta().iter().map(|z| z.im.abs()).fold(0., f64::max) < 2e-6);
    }
    #[test]
    fn native_lattice_sampling_preserves_staggering_energy_units_and_budget() {
        use crate::near_to_far::YeeLattice;
        let s = Dipole::from_power(
            [0., 0., -5.],
            60e9,
            1.,
            [C::new(1., 0.), C::new(0., 0.), C::new(0., 0.)],
            "Ideal feed model",
        )
        .unwrap();
        let widths = [0.001, 0.0015, 0.0007];
        let mut lattice = YeeLattice::from_widths([&widths; 3], [-0.001; 3], 1., 1.).unwrap();
        let total = lattice.electric.len() + lattice.magnetic.len();
        assert!(s.sample_native_vacuum_lattice(&lattice, total - 1).is_err());
        let samples = s.sample_native_vacuum_lattice(&lattice, total).unwrap();
        for (field, values, electric) in [
            (&lattice.electric, &samples.electric, true),
            (&lattice.magnetic, &samples.magnetic, false),
        ] {
            for (i, value) in values.iter().enumerate() {
                let f = s.field(field.coordinates[i]).unwrap();
                let expected =
                    if electric { f.e } else { f.h }[field.components[i] as usize].conj();
                assert!((value.re / field.sqrt_mass[i] - expected.re).abs() < 1e-14);
                assert!((value.im / field.sqrt_mass[i] - expected.im).abs() < 1e-14);
            }
        }
        lattice.electric.mass[0] *= 2.;
        assert!(s.sample_native_vacuum_lattice(&lattice, total).is_err());
    }
    #[test]
    fn exact_plane_wave_matches_unit_ex_reference_phase_and_power() {
        let p = PlaneWave::new(
            60e9,
            [0., 0., 1.],
            [0.; 3],
            [C::new(1., 0.), C::new(0., 0.), C::new(0., 0.)],
            "Finite2x2 reference; not radar feed",
        )
        .unwrap();
        let at_origin = p.field([0.; 3]).unwrap();
        assert_eq!(at_origin.e[0], C::new(1., 0.));
        assert!(at_origin.h[1].re > 0.);
        let quarter = p.field([0., 0., C0 / 60e9 / 4.]).unwrap();
        assert!(quarter.e[0].re.abs() < 1e-14);
        assert!((quarter.e[0].im - 1.).abs() < 1e-14);
        let (native, _) = quarter.to_native_positive_time();
        assert!((native[0].im + 1.).abs() < 1e-14);
        assert!((p.intensity_w_m2() - 0.5 * at_origin.h[1].re).abs() < 1e-15);
        assert!(
            PlaneWave::new(
                60e9,
                [0., 0., 1.],
                [0.; 3],
                [C::new(0., 0.), C::new(0., 0.), C::new(1., 0.)],
                "invalid longitudinal"
            )
            .is_err()
        );
    }
}

/// Exact vacuum reciprocity projection of outgoing Love sheet currents to a
/// finite exterior target. SI peak phasors use exp(-i omega t). The supplied
/// quadrature must cover the complete enclosing surface with Exterior signs.
/// This computes the enclosed-source/scattered contribution only: an incident
/// radar outside the surface must be added separately. This is NOT a material
/// adjoint or a derivative with respect to cell heights.
pub fn project_exterior_electric(
    samples: &[SurfaceSample],
    frequency_hz: f64,
    target_m: [f64; 3],
    min: [f64; 3],
    max: [f64; 3],
) -> Result<ComplexVector> {
    if samples.is_empty()
        || samples.len() > 6 * 128 * 128
        || !frequency_hz.is_finite()
        || frequency_hz <= 0.
        || !(0..3).all(|q| {
            min[q].is_finite() && max[q].is_finite() && min[q] < max[q] && target_m[q].is_finite()
        })
        || (0..3).all(|q| target_m[q] >= min[q] && target_m[q] <= max[q])
    {
        return Err("Invalid bounded exterior reciprocity projection".into());
    }
    let mut area = [0.; 6];
    for s in samples {
        if !s.area_m2.is_finite()
            || s.area_m2 <= 0.
            || !finite(s.electric_current)
            || !finite(s.magnetic_current)
        {
            return Err("Invalid surface quadrature/current".into());
        }
        let face = (0..6).find(|&f| {
            let a = f / 2;
            let sign = if f % 2 == 0 { -1. } else { 1. };
            (0..3).all(|q| (s.outward_normal[q] - if q == a { sign } else { 0. }).abs() < 1e-12)
                && (s.position_m[a] - if f % 2 == 0 { min[a] } else { max[a] }).abs()
                    < 1e-12 * (max[a] - min[a]).max(1.)
                && (0..3).all(|q| {
                    s.position_m[q].is_finite()
                        && s.position_m[q] >= min[q]
                        && s.position_m[q] <= max[q]
                })
        });
        area[face.ok_or("Surface sample is not on its outward box face")?] += s.area_m2;
    }
    for (f, &a) in area.iter().enumerate() {
        let axis = f / 2;
        let expected = (max[(axis + 1) % 3] - min[(axis + 1) % 3])
            * (max[(axis + 2) % 3] - min[(axis + 2) % 3]);
        if (a / expected - 1.).abs() > 1e-9 {
            return Err("Incomplete closed-box quadrature area".into());
        }
    }
    let mut out = [C::new(0., 0.); 3];
    for (component, value) in out.iter_mut().enumerate() {
        let mut moment = [C::new(0., 0.); 3];
        moment[component] = C::new(1., 0.);
        let reciprocal = Dipole::new(
            target_m,
            frequency_hz,
            moment,
            "unit C m reciprocal vacuum test source",
        )?;
        let mut sum = C::new(0., 0.);
        for s in samples {
            let test = reciprocal.field(s.position_m)?;
            sum += (0..3)
                .map(|q| s.electric_current[q] * test.e[q] - s.magnetic_current[q] * test.h[q])
                .sum::<C>()
                * s.area_m2;
        }
        *value = sum / C::new(0., -2. * PI * frequency_hz);
    }
    if !finite(out) {
        return Err("Nonfinite reciprocity projection".into());
    }
    Ok(out)
}
#[cfg(test)]
mod reciprocity_tests {
    use super::*;
    #[test]
    fn finite_three_km_projection_converges_to_independent_exact_dipole() {
        let source = Dipole::from_power(
            [0.0002, -0.0001, 0.],
            60e9,
            1.,
            [C::new(1., 0.), C::new(0., 0.3), C::new(0., 0.)],
            "analytic projection check",
        )
        .unwrap();
        let target = [1., 2., 3000.];
        let min = [-0.003; 3];
        let max = [0.003; 3];
        let exact = source.field(target).unwrap().e;
        let mut errors = Vec::new();
        for n in [12, 24, 48] {
            let samples = source.sample_box(min, max, n, Reproduce::Exterior).unwrap();
            let projected = project_exterior_electric(&samples, 60e9, target, min, max).unwrap();
            errors.push(
                (norm2(std::array::from_fn(|q| projected[q] - exact[q])) / norm2(exact)).sqrt(),
            );
        }
        eprintln!("3km reciprocal projection errors={errors:?}");
        assert!(errors[1] < errors[0] && errors[2] < errors[1]);
        assert!(errors[2] < 0.001);
    }
    #[test]
    fn external_incident_source_does_not_become_enclosed_radiation() {
        let source = Dipole::from_power(
            [0., 0., -5.],
            60e9,
            1.,
            [C::new(1., 0.), C::new(0., 0.), C::new(0., 0.)],
            "external feed cancellation",
        )
        .unwrap();
        let min = [-0.003; 3];
        let max = [0.003; 3];
        let mut samples = source
            .sample_box(min, max, 48, Reproduce::Interior)
            .unwrap();
        // Interior factory guarantees an external source; reverse to outgoing Love signs.
        for s in &mut samples {
            for q in 0..3 {
                s.electric_current[q] = -s.electric_current[q];
                s.magnetic_current[q] = -s.magnetic_current[q];
            }
        }
        let target = [0., 0., 3000.];
        let projected = project_exterior_electric(&samples, 60e9, target, min, max).unwrap();
        let direct = source.field(target).unwrap().e;
        let residual = (norm2(projected) / norm2(direct)).sqrt();
        eprintln!("external-source projection cancellation={residual}");
        assert!(residual < 0.001);
        samples.pop();
        assert!(project_exterior_electric(&samples, 60e9, target, min, max).is_err());
    }
}

/// Linear finite-target electric-component functional on local surface E/H.
/// Returns weights ordered Ex,Ey,Ez,Hx,Hy,Hz, including quadrature area.
/// No conjugation is used in the dot product for exp(-i omega t) fields.
/// Conjugate these weights when applying them to native exp(+i omega t) fields.
/// Caller must validate a complete vacuum enclosing surface and exterior target.
pub fn reciprocal_electric_weights(
    frequency_hz: f64,
    target_m: [f64; 3],
    position_m: [f64; 3],
    outward_normal: [f64; 3],
    area_m2: f64,
    component: usize,
) -> Result<[C; 6]> {
    ReciprocalElectricTarget::new(frequency_hz, target_m, component)?.weights(
        position_m,
        outward_normal,
        area_m2,
    )
}
/// Reusable exact vacuum test source; avoids per-quadrature provenance allocation.
#[derive(Clone, Debug)]
pub struct ReciprocalElectricTarget {
    dipole: Dipole,
    scale: C,
}
impl ReciprocalElectricTarget {
    /// Owned dynamic storage excluding the inline struct size.
    pub fn heap_bytes(&self) -> usize {
        self.dipole.provenance.capacity()
    }
    pub fn new(frequency_hz: f64, target_m: [f64; 3], component: usize) -> Result<Self> {
        if component >= 3 {
            return Err("Invalid reciprocal target component".into());
        }
        let mut moment = [C::new(0., 0.); 3];
        moment[component] = C::new(1., 0.);
        Ok(Self {
            dipole: Dipole::new(
                target_m,
                frequency_hz,
                moment,
                "unit reciprocal test source",
            )?,
            scale: C::new(0., 2. * PI * frequency_hz),
        })
    }
    pub fn weights(
        &self,
        position_m: [f64; 3],
        outward_normal: [f64; 3],
        area_m2: f64,
    ) -> Result<[C; 6]> {
        if !area_m2.is_finite()
            || area_m2 <= 0.
            || outward_normal.iter().any(|x| !x.is_finite())
            || (outward_normal.iter().map(|x| x * x).sum::<f64>() - 1.).abs() > 1e-10
        {
            return Err("Invalid reciprocal quadrature".into());
        }
        let test = self.dipole.field(position_m)?;
        let e = cross(outward_normal, test.h);
        let h = cross(outward_normal, test.e);
        Ok(std::array::from_fn(|q| {
            if q < 3 {
                e[q] * area_m2 / self.scale
            } else {
                h[q - 3] * area_m2 / self.scale
            }
        }))
    }
}

#[cfg(test)]
mod reciprocal_weight_tests {
    use super::*;
    #[test]
    fn linear_weights_match_checked_closed_current_projection() {
        let source = Dipole::from_power(
            [0.; 3],
            60e9,
            1.,
            [C::new(1., 0.), C::new(0., 0.3), C::new(0., 0.)],
            "weight test",
        )
        .unwrap();
        let min = [-0.003; 3];
        let max = [0.003; 3];
        let target = [1., 2., 3000.];
        let samples = source
            .sample_box(min, max, 12, Reproduce::Exterior)
            .unwrap();
        let exact = project_exterior_electric(&samples, 60e9, target, min, max).unwrap();
        let mut via_weights = [C::new(0., 0.); 3];
        for s in &samples {
            let fields = source.field(s.position_m).unwrap();
            let values = [
                fields.e[0],
                fields.e[1],
                fields.e[2],
                fields.h[0],
                fields.h[1],
                fields.h[2],
            ];
            for (c, out) in via_weights.iter_mut().enumerate() {
                let weights = reciprocal_electric_weights(
                    60e9,
                    target,
                    s.position_m,
                    s.outward_normal,
                    s.area_m2,
                    c,
                )
                .unwrap();
                *out += (0..6).map(|q| weights[q] * values[q]).sum::<C>();
            }
        }
        assert!(
            (norm2(std::array::from_fn(|c| via_weights[c] - exact[c])) / norm2(exact)).sqrt()
                < 2e-12
        );
    }
}

/// Version2 continuum power observer: scattered power plus incident/scattered
/// interference. All inputs are coherent peak-SI phasors (either convention).
/// `sampled_incident` must pass through exactly the same linear sampling operator
/// as `sampled_total`; `exact_incident` is evaluated at the physical quadrature
/// point. A source-free analytic incident field has zero CLOSED-surface flux.
/// This is not fitted subtraction or a solver energy correction. Complete closed
/// vacuum surfaces, numerical convergence and independent balance remain required.
pub fn scattered_interference_power_sample(
    sampled_total: Fields,
    sampled_incident: Fields,
    exact_incident: Fields,
    outward_normal: [f64; 3],
    area_m2: f64,
) -> Result<f64> {
    if !area_m2.is_finite()
        || area_m2 <= 0.
        || outward_normal.iter().any(|x| !x.is_finite())
        || (outward_normal.iter().map(|x| x * x).sum::<f64>() - 1.).abs() > 1e-10
        || [sampled_total, sampled_incident, exact_incident]
            .iter()
            .any(|f| !finite(f.e) || !finite(f.h))
    {
        return Err("Invalid coherent flux sample".into());
    }
    let es: ComplexVector = std::array::from_fn(|q| sampled_total.e[q] - sampled_incident.e[q]);
    let hs: ComplexVector = std::array::from_fn(|q| sampled_total.h[q] - sampled_incident.h[q]);
    let mut power = 0.;
    for (a, &normal) in outward_normal.iter().enumerate() {
        let b = (a + 1) % 3;
        let c = (a + 2) % 3;
        let value = es[b] * hs[c].conj() - es[c] * hs[b].conj()
            + exact_incident.e[b] * hs[c].conj()
            - exact_incident.e[c] * hs[b].conj()
            + es[b] * exact_incident.h[c].conj()
            - es[c] * exact_incident.h[b].conj();
        power += 0.5 * normal * area_m2 * value.re;
    }
    if !power.is_finite() {
        return Err("Nonfinite flux sample".into());
    }
    Ok(power)
}
#[cfg(test)]
mod flux_observer_v2_tests {
    use super::*;
    #[test]
    fn vacuum_cancellation_and_independent_dipole_power_converge() {
        let source = Dipole::from_power(
            [0.; 3],
            60e9,
            1.,
            [C::new(1., 0.), C::new(0., 0.), C::new(0., 0.)],
            "known radiated power test",
        )
        .unwrap();
        let plane = PlaneWave::new(
            60e9,
            [0., 0., 1.],
            [0.; 3],
            [C::new(100., 0.), C::new(0., 0.), C::new(0., 0.)],
            "known source-free plane",
        )
        .unwrap();
        let mut errors = Vec::new();
        for n in [12, 24, 48] {
            let samples = source
                .sample_box([-0.003; 3], [0.003; 3], n, Reproduce::Exterior)
                .unwrap();
            let mut sum = 0.;
            for q in samples {
                let incident = plane.field(q.position_m).unwrap();
                let distortion = C::from_polar(0.91, 0.12);
                let sampled = Fields {
                    e: incident.e.map(|x| x * distortion),
                    h: incident.h.map(|x| x * distortion),
                };
                assert_eq!(
                    scattered_interference_power_sample(
                        sampled,
                        sampled,
                        incident,
                        q.outward_normal,
                        q.area_m2
                    )
                    .unwrap(),
                    0.
                );
                let scatter = source.field(q.position_m).unwrap();
                let total = Fields {
                    e: std::array::from_fn(|i| sampled.e[i] + scatter.e[i]),
                    h: std::array::from_fn(|i| sampled.h[i] + scatter.h[i]),
                };
                sum += scattered_interference_power_sample(
                    total,
                    sampled,
                    incident,
                    q.outward_normal,
                    q.area_m2,
                )
                .unwrap();
            }
            errors.push((sum - 1.).abs());
        }
        eprintln!("flux v2 independent dipole power errors={errors:?}");
        assert!(errors[1] < errors[0] && errors[2] < errors[1]);
        assert!(errors[2] < 0.001);
    }
}
