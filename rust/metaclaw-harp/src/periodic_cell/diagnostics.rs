//! Analytic hazard indicators: diffraction-order cutoff ratios, lattice
//! periods close to an integer number of wavelengths and order cut-on
//! frequencies inside the source band. Nothing here touches the fields; it
//! only labels conditions under which the time-stepped outputs are known not
//! to be time-converged or to depend on the CPML depth and air gaps.
use super::layout::C0;

/// An order is reported `near_cutoff` when `|q - 1|` is below this value.
pub const NEAR_CUTOFF_BAND: f64 = 0.08;
/// A lattice period is reported as an integer number of wavelengths when
/// `|m lambda / L - 1|` is at most this value for the nearest order `m >= 1`.
pub const INTEGER_WAVELENGTH_BAND: f64 = 0.02;
/// A reported non-propagating order carrying more than this fraction of the
/// incident power raises a warning.
pub const NONPROPAGATING_POWER_WARNING: f64 = 1.0e-3;
/// Half width, in spectral standard deviations `1/(2 pi sigma_s)`, of the
/// carrier band searched for order cut-on frequencies.
pub const SOURCE_BAND_SIGMAS: f64 = 3.0;

/// Analytic cutoff ratio `q = (m lambda/Lx)^2 + (n lambda/Ly)^2`; an order
/// propagates in vacuum when `q < 1`.
pub fn cutoff_ratio(m: i64, n: i64, lambda: f64, lx: f64, ly: f64) -> f64 {
    (m as f64 * lambda / lx).powi(2) + (n as f64 * lambda / ly).powi(2)
}

/// `|q - 1| < NEAR_CUTOFF_BAND`.
pub fn near_cutoff(q: f64) -> bool {
    (q - 1.0).abs() < NEAR_CUTOFF_BAND
}

/// True when order `m` along an axis of `n` mesh cells lies beyond the
/// lateral mesh Nyquist limit `|m| <= (n - 1) / 2` and is therefore an alias
/// of a lower order (for even `n`, `|m| = n/2` aliases onto itself).
pub fn aliased(m: i64, n: usize) -> bool {
    m.unsigned_abs() > ((n - 1) / 2) as u64
}

/// One lattice axis measured in wavelengths.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AxisPeriod {
    /// `L / lambda`.
    pub wavelengths: f64,
    /// Nearest order `m = max(1, round(L / lambda))`.
    pub nearest_order: u64,
    /// `m lambda / L` for that order (1 exactly at grazing).
    pub order_ratio: f64,
    /// `|m lambda / L - 1| <= INTEGER_WAVELENGTH_BAND`.
    pub near_integer: bool,
}

/// Compare the period `length` with whole wavelengths.
pub fn axis_period(length: f64, lambda: f64) -> AxisPeriod {
    let wavelengths = length / lambda;
    let nearest = wavelengths.round().max(1.0);
    let order_ratio = nearest * lambda / length;
    AxisPeriod {
        wavelengths,
        nearest_order: nearest as u64,
        order_ratio,
        near_integer: (order_ratio - 1.0).abs() <= INTEGER_WAVELENGTH_BAND,
    }
}

/// The order `(m, n) != (0, 0)` with `m, n >= 0` whose cutoff ratio is
/// closest to 1, searched over every order the lateral mesh can represent
/// (`m <= nx/2`, `n <= ny/2`), not only the reported range.
pub fn nearest_cutoff_order(
    lambda: f64,
    lx: f64,
    ly: f64,
    nx: usize,
    ny: usize,
) -> Option<(i64, i64, f64)> {
    let (m_max, n_max) = ((nx / 2) as i64, (ny / 2) as i64);
    let mut best: Option<(i64, i64, f64)> = None;
    for m in 0..=m_max {
        let a = (m as f64 * lambda / lx).powi(2);
        if let Some((_, _, q)) = best
            && a - 1.0 > (q - 1.0).abs()
        {
            break;
        }
        let n_exact = (1.0 - a).max(0.0).sqrt() * ly / lambda;
        for n in [n_exact.floor() as i64, n_exact.ceil() as i64] {
            let n = n.clamp(0, n_max);
            if m == 0 && n == 0 {
                continue;
            }
            let q = cutoff_ratio(m, n, lambda, lx, ly);
            if best.is_none_or(|(_, _, b)| (q - 1.0).abs() < (b - 1.0).abs()) {
                best = Some((m, n, q));
            }
        }
    }
    best
}

/// Number of analytically propagating orders (`q < 1`, all signs, including
/// the zero order) that the lateral mesh can represent.
pub fn propagating_order_count(lambda: f64, lx: f64, ly: f64, nx: usize, ny: usize) -> u64 {
    let (m_max, n_max) = (((nx - 1) / 2) as i64, ((ny - 1) / 2) as i64);
    let mut count = 0u64;
    for m in 0..=m_max {
        if cutoff_ratio(m, 0, lambda, lx, ly) >= 1.0 {
            break;
        }
        let mut n_top = 0i64;
        while n_top < n_max && cutoff_ratio(m, n_top + 1, lambda, lx, ly) < 1.0 {
            n_top += 1;
        }
        let along_n = 2 * n_top as u64 + 1;
        count += if m == 0 { along_n } else { 2 * along_n };
    }
    count
}

/// Order cut-on frequencies `c sqrt((m/Lx)^2 + (n/Ly)^2)` inside the band
/// `carrier +- SOURCE_BAND_SIGMAS / (2 pi sigma_s)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SourceBand {
    /// Spectral standard deviation `1/(2 pi sigma_s)` in Hz.
    pub spectral_sigma_hz: f64,
    /// Distinct `(|m|, |n|)` pairs with a cut-on frequency inside the band.
    pub cutoffs_in_band: u64,
    /// The cut-on frequency closest to the carrier and its `(|m|, |n|)`.
    pub nearest: Option<(i64, i64, f64)>,
}

/// Search the orders the lateral mesh can represent for cut-on frequencies
/// near the carrier.
pub fn source_band(
    carrier_hz: f64,
    sigma_s: f64,
    lx: f64,
    ly: f64,
    nx: usize,
    ny: usize,
) -> SourceBand {
    let spectral_sigma_hz = 1.0 / (2.0 * std::f64::consts::PI * sigma_s);
    let lo = (carrier_hz - SOURCE_BAND_SIGMAS * spectral_sigma_hz).max(0.0);
    let hi = carrier_hz + SOURCE_BAND_SIGMAS * spectral_sigma_hz;
    let (m_max, n_max) = ((nx / 2) as i64, (ny / 2) as i64);
    let cut_on = |m: i64, n: i64| C0 * ((m as f64 / lx).powi(2) + (n as f64 / ly).powi(2)).sqrt();
    let mut out = SourceBand {
        spectral_sigma_hz,
        cutoffs_in_band: 0,
        nearest: None,
    };
    for m in 0..=m_max {
        if cut_on(m, 0) > hi {
            break;
        }
        // Orders along n with cut-on in [lo, hi]: bracket by arithmetic, then
        // settle the two ends with the exact expression.
        let below = ((lo / C0).powi(2) - (m as f64 / lx).powi(2)).max(0.0);
        let mut n = ((below.sqrt() * ly).floor() as i64 - 1).clamp(0, n_max);
        while n <= n_max {
            let f = cut_on(m, n);
            if f > hi {
                break;
            }
            if f >= lo && (m, n) != (0, 0) {
                out.cutoffs_in_band += 1;
                if out
                    .nearest
                    .is_none_or(|(_, _, b)| (f - carrier_hz).abs() < (b - carrier_hz).abs())
                {
                    out.nearest = Some((m, n, f));
                }
            }
            n += 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const LAMBDA: f64 = C0 / 6.0e10;

    #[test]
    fn integer_wavelength_periods_are_detected() {
        // Pitch lambda/8: 16 cells are exactly two wavelengths.
        let pitch = LAMBDA / 8.0;
        let a = axis_period(16.0 * pitch, LAMBDA);
        assert_eq!(a.nearest_order, 2);
        assert!(a.near_integer);
        let b = axis_period(12.0 * pitch, LAMBDA);
        assert!(!b.near_integer, "{b:?}");
        let unit = axis_period(pitch, LAMBDA);
        assert_eq!(unit.nearest_order, 1);
        assert!(!unit.near_integer);
        // The 1732-cell strip always has an order within 2 percent of grazing.
        assert!(axis_period(1732.0 * pitch, LAMBDA).near_integer);
    }

    #[test]
    fn cutoff_and_alias_classification() {
        let pitch = LAMBDA / 8.0;
        let (lx, ly) = (15.0 * pitch, pitch);
        let q = cutoff_ratio(2, 0, LAMBDA, lx, ly);
        assert!((q - 1.137_777_777).abs() < 1e-6, "{q}");
        assert!(!near_cutoff(q));
        assert!(near_cutoff(cutoff_ratio(2, 0, LAMBDA, 16.0 * pitch, ly)));
        assert!(aliased(1, 1) && aliased(1, 2) && !aliased(1, 3) && !aliased(0, 1));
        assert!(aliased(2, 4) && !aliased(1, 4));
        // 40 x 40 cells: order (3, 4) is exactly at grazing.
        let l = 40.0 * pitch;
        let (m, n, q) = nearest_cutoff_order(LAMBDA, l, l, 160, 160).unwrap();
        assert!(
            matches!((m, n), (3, 4) | (4, 3) | (5, 0) | (0, 5)),
            "{m} {n}"
        );
        assert!((q - 1.0).abs() < 1e-12);
        // Period 1.5 lambda, one mesh cell in y: orders -1, 0, +1 propagate.
        assert_eq!(
            propagating_order_count(LAMBDA, 12.0 * pitch, pitch, 48, 1),
            3
        );
        assert_eq!(propagating_order_count(LAMBDA, pitch, pitch, 8, 8), 1);
    }

    #[test]
    fn cut_on_frequencies_inside_the_source_band() {
        let pitch = LAMBDA / 8.0;
        // Period 9 cells: Rayleigh frequency 53.33 GHz, 1.26 spectral sigma
        // below a 60 GHz carrier with sigma_s = 30 ps.
        let band = source_band(6.0e10, 3.0e-11, 9.0 * pitch, pitch, 72, 1);
        assert_eq!(band.cutoffs_in_band, 1);
        let (m, n, f) = band.nearest.unwrap();
        assert_eq!((m, n), (1, 0));
        assert!((f - 5.333_333e10).abs() < 1e5, "{f}");
        // Period 12 cells: 40 and 80 GHz are both outside 60 +- 15.9 GHz.
        let clean = source_band(6.0e10, 3.0e-11, 12.0 * pitch, pitch, 96, 1);
        assert_eq!(clean.cutoffs_in_band, 0);
        // A unit cell has no cut-on below 480 GHz.
        assert_eq!(
            source_band(6.0e10, 3.0e-11, pitch, pitch, 8, 8).cutoffs_in_band,
            0
        );
    }
}
