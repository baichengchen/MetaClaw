//! Closed-surface flux monitors and the near-to-far-field transform, ported from the Python solver.
//!
//! Python reference (retained read-only until archival):
//! `python/metaclaw_solvers/harp/flux_surface.py`, `near_to_far.py` and the
//! monitor parts of `antenna.py` (`energy_box_fractions`,
//! `radiation_request_token`, `Evaluator._prepare_surface` and the power part
//! of `collect_observables`), plus the record shape of
//! `metaclaw_core.antenna_power_response`.
//!
//! * [`flux`]: declared radiation-box requests, exact-plane selection, the
//!   closed Yee face quadrature registered as one [`crate::direct::SurfaceMonitor`]
//!   (so the existing Direct executor accumulates it), and extraction of the
//!   radiated, accepted, incident and volume-loss spectra.
//! * [`huygens`]: homogeneous-medium Huygens boxes, angular quadrature, the
//!   surface-equivalence transform, IEEE 145 metrics and embedded patterns.
//! * [`sampler`]: trilinear co-location of staggered Yee DFT samples onto a
//!   Huygens box, bound to the same surface-monitor accumulator.
//!
//! Phasors are peak SI with `exp(+j omega t)`; the native
//! `dt*sum(x(t) exp(-j omega t))` DFT already has that convention. Raw
//! finite-window DFT values carry a caller-declared normalization before any
//! absolute watt is claimed. Nothing here qualifies convergence, monitor
//! placement or scientific accuracy.

pub mod flux;
pub mod huygens;
mod numeric;
mod pyjson;
pub mod sampler;

pub use crate::observe::Complex64;
pub use flux::{
    DeclaredRequest, MaterialLossRates, MonitorTail, PowerSpectra, PreparedBox, RadiationMonitors, SceneBounds,
    Selection, SelectionKind, declared, energy_box_fractions, radiation_request_token, scene_axes,
    select, select_declared, validate_bounds, validate_boxes,
};
pub use huygens::{
    AngularGrid, EmbeddedPatterns, FarField, FarFieldMetrics, HomogeneousMedium, HuygensBox,
    SurfaceFields, angular_grid, rectangular_box, transform,
};
pub use sampler::{
    LatticeField, PhasorConvention, SampleClock, SamplerSupport, SparseRows, YeeLattice,
    YeeSurfaceSampler,
};

/// Failure classes of the Python reference.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SurfaceError {
    /// Python `ValueError`: a request or input is malformed or inconsistent.
    Invalid(String),
    /// Python `UnsupportedSurfaceError`: the homogeneous closed-surface
    /// equivalence assumptions are not met.
    Unsupported(String),
}

impl SurfaceError {
    pub fn message(&self) -> &str {
        match self {
            Self::Invalid(m) | Self::Unsupported(m) => m,
        }
    }
}

impl core::fmt::Display for SurfaceError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.message())
    }
}

impl std::error::Error for SurfaceError {}

pub type Result<T> = core::result::Result<T, SurfaceError>;

pub(crate) fn invalid<T>(message: impl Into<String>) -> Result<T> {
    Err(SurfaceError::Invalid(message.into()))
}

pub(crate) fn unsupported<T>(message: impl Into<String>) -> Result<T> {
    Err(SurfaceError::Unsupported(message.into()))
}

/// Python `_positive`: a positive finite float or a named `ValueError`.
pub(crate) fn positive(value: f64, name: &str) -> Result<f64> {
    if value.is_finite() && value > 0. {
        Ok(value)
    } else {
        invalid(format!("{name} must be positive and finite"))
    }
}

/// Plain complex arithmetic; no fused multiply-add is requested.
pub(crate) mod cx {
    use super::Complex64 as C;

    pub const ZERO: C = C { re: 0., im: 0. };

    #[inline]
    pub fn new(re: f64, im: f64) -> C {
        C { re, im }
    }
    #[inline]
    pub fn add(a: C, b: C) -> C {
        C {
            re: a.re + b.re,
            im: a.im + b.im,
        }
    }
    #[inline]
    pub fn sub(a: C, b: C) -> C {
        C {
            re: a.re - b.re,
            im: a.im - b.im,
        }
    }
    #[inline]
    pub fn mul(a: C, b: C) -> C {
        C {
            re: a.re * b.re - a.im * b.im,
            im: a.re * b.im + a.im * b.re,
        }
    }
    #[inline]
    pub fn scale(a: C, s: f64) -> C {
        C {
            re: a.re * s,
            im: a.im * s,
        }
    }
    #[inline]
    pub fn neg(a: C) -> C {
        C {
            re: -a.re,
            im: -a.im,
        }
    }
    #[inline]
    pub fn conj(a: C) -> C {
        C {
            re: a.re,
            im: -a.im,
        }
    }
    /// `Re(a * conj(b))`.
    #[inline]
    pub fn re_mul_conj(a: C, b: C) -> f64 {
        a.re * b.re + a.im * b.im
    }
    /// `abs(a)**2` with the magnitude formed as a hypotenuse first.
    #[inline]
    pub fn abs2(a: C) -> f64 {
        let m = a.re.hypot(a.im);
        m * m
    }
    #[inline]
    pub fn finite(a: C) -> bool {
        a.re.is_finite() && a.im.is_finite()
    }
    /// `exp(j angle)`.
    #[inline]
    pub fn cis(angle: f64) -> C {
        C {
            re: angle.cos(),
            im: angle.sin(),
        }
    }
    /// Smith division; `None` for a zero or non-finite quotient.
    pub fn div(a: C, b: C) -> Option<C> {
        let out = if b.re.abs() >= b.im.abs() {
            if b.re == 0. {
                return None;
            }
            let r = b.im / b.re;
            let d = b.re + b.im * r;
            C {
                re: (a.re + a.im * r) / d,
                im: (a.im - a.re * r) / d,
            }
        } else {
            let r = b.re / b.im;
            let d = b.im + b.re * r;
            C {
                re: (a.re * r + a.im) / d,
                im: (a.im * r - a.re) / d,
            }
        };
        finite(out).then_some(out)
    }
    /// Real vector `r` crossed with complex vector `b`.
    #[inline]
    pub fn cross_real(r: &[f64; 3], b: &[C; 3]) -> [C; 3] {
        [
            sub(scale(b[2], r[1]), scale(b[1], r[2])),
            sub(scale(b[0], r[2]), scale(b[2], r[0])),
            sub(scale(b[1], r[0]), scale(b[0], r[1])),
        ]
    }
    /// Sequential `sum_j a_j * r_j` for a real direction vector.
    #[inline]
    pub fn dot_real(a: &[C; 3], r: &[f64; 3]) -> C {
        add(add(scale(a[0], r[0]), scale(a[1], r[1])), scale(a[2], r[2]))
    }
}
