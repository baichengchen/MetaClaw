//! Incident fields and target waves.
//!
//! Coordinates: x, y along the aperture with the origin at the corner of unit
//! cell (0, 0); z = 0 on the base plane of the height field, +z toward the
//! exit side. Phasors use exp(+j omega t). `eta0 H` is carried instead of H.
use rustfft::num_complex::Complex64;

/// Nominal linear polarisation: the transverse field is the projection of
/// this axis onto the plane normal to the propagation direction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Polarization {
    X,
    Y,
}

impl Polarization {
    pub fn name(self) -> &'static str {
        match self {
            Self::X => "x",
            Self::Y => "y",
        }
    }
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Unit E and `eta0 H` directions of a plane wave travelling along the unit
/// vector `s` with nominal polarisation `pol`: `e = normalise(p - (p.s) s)`,
/// `h = s x e`.
pub fn transverse(s: [f64; 3], pol: Polarization) -> ([f64; 3], [f64; 3]) {
    let p = match pol {
        Polarization::X => [1.0, 0.0, 0.0],
        Polarization::Y => [0.0, 1.0, 0.0],
    };
    let dot = p[0] * s[0] + p[1] * s[1] + p[2] * s[2];
    let raw = [p[0] - dot * s[0], p[1] - dot * s[1], p[2] - dot * s[2]];
    let norm = (raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2]).sqrt();
    let e = [raw[0] / norm, raw[1] / norm, raw[2] / norm];
    (e, cross(s, e))
}

/// Direction with `sz > 0` from its lateral direction cosines.
pub fn direction(sx: f64, sy: f64) -> Result<[f64; 3], String> {
    let lateral = sx * sx + sy * sy;
    if !(lateral.is_finite() && lateral < 0.999) {
        return Err("direction: lateral direction cosines must satisfy sx^2 + sy^2 < 0.999".into());
    }
    Ok([sx, sy, (1.0 - lateral).sqrt()])
}

/// The real source.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Incident {
    /// Unit plane wave along `(sx, sy, sz)`, zero phase at the origin.
    PlaneWave { sx: f64, sy: f64 },
    /// Isotropic point source at `position_m` (z < 0): spherical wave with
    /// unit amplitude and zero phase at its foot point on the base plane.
    Point { position_m: [f64; 3] },
}

/// Incident wave at one point: direction, amplitude and phasors.
#[derive(Clone, Copy, Debug)]
pub struct IncidentSample {
    pub direction: [f64; 3],
    pub amplitude: f64,
    pub e: [Complex64; 3],
    pub eta_h: [Complex64; 3],
}

impl Incident {
    pub fn admit(&self) -> Result<(), String> {
        match *self {
            Self::PlaneWave { sx, sy } => direction(sx, sy).map(|_| ()),
            Self::Point { position_m } => {
                if position_m.iter().all(|v| v.is_finite()) && position_m[2] < 0.0 {
                    Ok(())
                } else {
                    Err(
                        "source.position_m: must be finite with z < 0 (below the base plane)"
                            .into(),
                    )
                }
            }
        }
    }

    /// Sample at `r` (metres) for wavenumber `k0`.
    pub fn sample(&self, k0: f64, pol: Polarization, r: [f64; 3]) -> IncidentSample {
        let (s, amplitude, phase) = match *self {
            Self::PlaneWave { sx, sy } => {
                let s = [sx, sy, (1.0 - sx * sx - sy * sy).sqrt()];
                (s, 1.0, -k0 * (s[0] * r[0] + s[1] * r[1] + s[2] * r[2]))
            }
            Self::Point { position_m } => {
                let d = [
                    r[0] - position_m[0],
                    r[1] - position_m[1],
                    r[2] - position_m[2],
                ];
                let range = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                let reference = -position_m[2];
                (
                    [d[0] / range, d[1] / range, d[2] / range],
                    reference / range,
                    -k0 * (range - reference),
                )
            }
        };
        let (e, h) = transverse(s, pol);
        let value = Complex64::from_polar(amplitude, phase);
        IncidentSample {
            direction: s,
            amplitude,
            e: [value * e[0], value * e[1], value * e[2]],
            eta_h: [value * h[0], value * h[1], value * h[2]],
        }
    }
}

/// Target wave of one unit cell: direction cosines, commanded phase and the
/// real weight of the cell in the coherent sum.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TargetCell {
    pub sx: f64,
    pub sy: f64,
    pub phase_rad: f64,
    pub weight: f64,
}

impl TargetCell {
    pub fn admit(&self) -> Result<(), String> {
        direction(self.sx, self.sy)?;
        if self.phase_rad.is_finite() && self.weight.is_finite() {
            Ok(())
        } else {
            Err("target: non-finite phase or weight".into())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transverse_vectors_match_the_strip_definitions() {
        let theta: f64 = 0.6;
        let s = [-theta.sin(), 0.0, theta.cos()];
        let (e, h) = transverse(s, Polarization::X);
        assert!((e[0] - theta.cos()).abs() < 1e-15 && (e[2] - theta.sin()).abs() < 1e-15);
        assert!(h[0].abs() < 1e-15 && (h[1] - 1.0).abs() < 1e-15 && h[2].abs() < 1e-15);
        let (e, h) = transverse(s, Polarization::Y);
        assert_eq!(e, [0.0, 1.0, 0.0]);
        assert!((h[0] + theta.cos()).abs() < 1e-15 && (h[2] + theta.sin()).abs() < 1e-15);
    }

    #[test]
    fn point_source_is_a_unit_wave_at_its_foot_point() {
        let source = Incident::Point {
            position_m: [0.1, 0.2, -0.5],
        };
        let k0 = 1257.0;
        let foot = source.sample(k0, Polarization::X, [0.1, 0.2, 0.0]);
        assert!((foot.e[0] - Complex64::new(1.0, 0.0)).norm() < 1e-12);
        assert!((foot.eta_h[1] - Complex64::new(1.0, 0.0)).norm() < 1e-12);
        let off = source.sample(k0, Polarization::X, [0.4, 0.2, 0.0]);
        let range = (0.3f64 * 0.3 + 0.25).sqrt();
        assert!((off.amplitude - 0.5 / range).abs() < 1e-15);
        assert!((off.direction[0] - 0.3 / range).abs() < 1e-15);
        // E, H and the direction are mutually orthogonal.
        let dot: Complex64 = (0..3).map(|n| off.e[n] * off.direction[n]).sum();
        assert!(dot.norm() < 1e-15);
    }

    #[test]
    fn grazing_directions_are_refused() {
        assert!(direction(0.9, 0.5).is_err());
        assert!(direction(0.3, 0.4).is_ok());
    }
}
