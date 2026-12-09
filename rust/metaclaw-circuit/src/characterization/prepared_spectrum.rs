//! Immutable lookup view over an already validated retained spectrum.
//! The physical coefficient arithmetic is identical to physical_coefficients;
//! only repeated lattice construction/full-spectrum validation is removed.
use super::*;

pub(super) struct PreparedSpectrum<'a> {
    spectrum: &'a hb::Spectrum,
    scales: &'a [f64],
    pub(super) modes: Vec<Vec<i32>>,
    pub(super) frequencies: Vec<f64>,
    index: BTreeMap<Vec<i32>, usize>,
}
fn mode_index(modes: &[Vec<i32>]) -> Result<BTreeMap<Vec<i32>, usize>> {
    let mut index = BTreeMap::new();
    for (position, mode) in modes.iter().enumerate() {
        if index.insert(mode.clone(), position).is_some() {
            return Err(Error::InvalidInput(
                "duplicate prepared spectral mode".into(),
            ));
        }
    }
    Ok(index)
}
impl<'a> PreparedSpectrum<'a> {
    pub(super) fn new(
        spectrum: &'a hb::Spectrum,
        lattice: &hb::Lattice,
        scales: &'a [f64],
        limits: &hb::AcceleratedLimits,
    ) -> Result<Self> {
        if scales.len() != spectrum.dimension {
            return Err(Error::Dimension);
        }
        let modes = lattice.modes_accelerated(limits)?;
        let frequencies = lattice.frequencies_accelerated(limits)?;
        // Reuse the original checked accessor ONCE: this checks all coefficient
        // counts/finite values/conjugate pairs and every original resource cap.
        // The immutable spectrum/scales borrows prevent stale mutable data.
        spectrum.get_accelerated(lattice, limits, 0, modes.first().ok_or(Error::Dimension)?)?;
        let index = mode_index(&modes)?;
        Ok(Self {
            spectrum,
            scales,
            modes,
            frequencies,
            index,
        })
    }
    pub(super) fn contains(&self, mode: &[i32]) -> bool {
        self.index.contains_key(mode)
    }
    pub(super) fn physical(&self, mode: &[i32]) -> Result<Vec<Complex64>> {
        let position = *self
            .index
            .get(mode)
            .ok_or_else(|| Error::InvalidInput("retained accelerated HB mode".into()))?;
        let h = self.modes.len();
        // Keep the same state order, multiplication and subsequent Port::phasor
        // subtraction/finite-overflow check as the old checked-accessor loop.
        Ok((0..self.spectrum.dimension)
            .map(|state| {
                Complex64::from(self.spectrum.coefficients[state * h + position])
                    * self.scales[state]
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn compare(fundamentals: Vec<f64>, orders: Vec<usize>) {
        let limits = hb::AcceleratedLimits::default();
        let lattice = hb::Lattice::new_accelerated(fundamentals, orders, 4, &limits).unwrap();
        let mut spectrum = hb::Spectrum::zeros_accelerated(3, &lattice, &limits).unwrap();
        let modes = lattice.modes_accelerated(&limits).unwrap();
        for (k, mode) in modes.iter().enumerate() {
            if k < modes.len() / 2 {
                continue;
            }
            for state in 0..3 {
                spectrum
                    .set_accelerated(
                        &lattice,
                        &limits,
                        state,
                        mode,
                        hb::Fourier {
                            re: (state as f64 + 1.) * 0.123 / (k + 1) as f64,
                            im: if mode.iter().all(|k| *k == 0) {
                                0.
                            } else {
                                -0.09 / (k + 1) as f64
                            },
                        },
                    )
                    .unwrap();
            }
        }
        let scales = [1., 0.05, 25.];
        let prepared = PreparedSpectrum::new(&spectrum, &lattice, &scales, &limits).unwrap();
        for mode in modes {
            let original =
                physical_coefficients(&spectrum, &lattice, &mode, &scales, &limits).unwrap();
            let actual = prepared.physical(&mode).unwrap();
            for (a, b) in original.iter().zip(&actual) {
                assert_eq!(a.re.to_bits(), b.re.to_bits());
                assert_eq!(a.im.to_bits(), b.im.to_bits());
            }
        }
        assert!(prepared.physical(&[987]).is_err());
    }
    #[test]
    fn prepared_lookup_is_bit_exact_on_single_and_multitone_full_state_vectors() {
        compare(vec![1e6], vec![4]);
        compare(vec![1e6, 1.234567e6], vec![2, 1]);
    }
    #[test]
    fn malformed_shape_nonfinite_conjugacy_budget_and_duplicate_modes_refuse() {
        let limits = hb::AcceleratedLimits::default();
        let lattice = hb::Lattice::new(vec![1e6], vec![2], 4).unwrap();
        let good = hb::Spectrum::zeros(2, &lattice).unwrap();
        assert!(PreparedSpectrum::new(&good, &lattice, &[1.], &limits).is_err());
        for mutation in 0..4 {
            let mut bad = good.clone();
            match mutation {
                0 => {
                    bad.coefficients.pop();
                }
                1 => bad.coefficients[0].re = f64::NAN,
                2 => bad.coefficients[0].re = f64::INFINITY,
                _ => bad.coefficients[0].im = 1.,
            }
            assert!(PreparedSpectrum::new(&bad, &lattice, &[1., 1.], &limits).is_err());
        }
        let constrained = hb::AcceleratedLimits {
            maximum_unknowns: 1,
            ..limits.clone()
        };
        assert!(PreparedSpectrum::new(&good, &lattice, &[1., 1.], &constrained).is_err());
        let overflow = hb::Lattice {
            fundamentals_hz: vec![1e6],
            orders: vec![usize::MAX],
            oversample: 4,
        };
        assert!(PreparedSpectrum::new(&good, &overflow, &[1., 1.], &limits).is_err());
        assert!(mode_index(&[vec![1], vec![1]]).is_err());
    }
    #[test]
    fn observed_physical_overflow_uses_the_same_port_refusal() {
        let limits = hb::AcceleratedLimits::default();
        let lattice = hb::Lattice::new(vec![1e6], vec![1], 2).unwrap();
        let mut spectrum = hb::Spectrum::zeros(2, &lattice).unwrap();
        spectrum
            .set(&lattice, 0, &[1], hb::Fourier { re: 1e300, im: 0. })
            .unwrap();
        let scales = [1e300, 1.];
        let port = Port {
            positive: 0,
            negative: Some(1),
        };
        let prepared = PreparedSpectrum::new(&spectrum, &lattice, &scales, &limits).unwrap();
        assert_eq!(
            port.phasor(&prepared.physical(&[1]).unwrap()).unwrap_err(),
            Error::NonFinite
        );
        assert_eq!(
            port.phasor(
                &physical_coefficients(&spectrum, &lattice, &[1], &scales, &limits).unwrap()
            )
            .unwrap_err(),
            Error::NonFinite
        );
    }
}
