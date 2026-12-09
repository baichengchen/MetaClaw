use super::*;

fn covariance(scale: f64) -> Vec<Vec<Complex64>> {
    vec![
        vec![Complex64::new(scale, 0.), Complex64::new(0., 0.5 * scale)],
        vec![Complex64::new(0., -0.5 * scale), Complex64::new(scale, 0.)],
    ]
}

struct SignedNoise {
    scale: f64,
    bad_spectrum: bool,
    bad_coupling: bool,
}
impl NoiseModel for SignedNoise {
    fn channel_names(&self) -> Vec<String> {
        vec!["independent-1".into(), "independent-2".into()]
    }
    fn stationary_covariance(&self, f: f64) -> Result<Vec<Vec<Complex64>>> {
        let mut c = covariance(self.scale);
        if f < 0. && !self.bad_spectrum {
            for z in c.iter_mut().flatten() {
                *z = z.conj();
            }
        }
        Ok(c)
    }
    fn coupling(&self, _: f64, state: &[f64], f: f64) -> Result<Vec<Vec<Complex64>>> {
        let sign = if f < 0. && self.bad_coupling { -1. } else { 1. };
        Ok(vec![
            vec![
                Complex64::new(sign * self.scale, 0.),
                Complex64::new(sign * 0.5 * self.scale, 0.)
            ];
            state.len()
        ])
    }
}

#[test]
fn finite_large_nonhermitian_csd_cannot_hide_behind_overflowed_norm_sum() {
    let mut c = covariance(1e308);
    c[1][0] = c[0][1];
    let c = DMatrix::from_fn(2, 2, |i, j| c[i][j]);
    assert!(matrix_norm(&c).is_finite());
    assert!(validate_psd(&c).is_err());
}

#[test]
fn finite_large_signed_frequency_csd_mismatch_is_refused() {
    let source = SignedNoise {
        scale: 1e308,
        bad_spectrum: true,
        bad_coupling: false,
    };
    assert!(spectrum(&source, 1., 2).is_err());
}

#[test]
fn finite_large_signed_frequency_injection_mismatch_is_refused() {
    let source = SignedNoise {
        scale: 1e308,
        bad_spectrum: false,
        bad_coupling: true,
    };
    assert!(coupling(&source, 0., &[0.], 1., 2).is_err());
}

#[test]
fn valid_tiny_ordinary_and_huge_complex_noise_keep_their_real_process_contract() {
    for scale in [1e-300, 1., 1e308] {
        let source = SignedNoise {
            scale,
            bad_spectrum: false,
            bad_coupling: false,
        };
        spectrum(&source, 1., 2).unwrap();
        coupling(&source, 0., &[0.], 1., 2).unwrap();
    }
}

#[test]
fn representable_comparisons_preserve_original_bits_and_invalid_inputs_refuse() {
    for scale in [1e-200, 1., 1e150] {
        let a = DMatrix::from_row_slice(
            1,
            2,
            &[
                Complex64::new(scale, -0.25 * scale),
                Complex64::new(0.5 * scale, 0.),
            ],
        );
        let b = DMatrix::from_row_slice(
            1,
            2,
            &[
                Complex64::new(0.8 * scale, -0.1 * scale),
                Complex64::new(-0.75 * scale, 0.5 * scale),
            ],
        );
        let original =
            matrix_norm(&(&a - &b)) / (matrix_norm(&a) + matrix_norm(&b)).max(f64::from_bits(1));
        assert_eq!(
            relative_matrix_error(&a, &b).unwrap().to_bits(),
            original.to_bits()
        );
    }
    let zero = DMatrix::<Complex64>::zeros(1, 1);
    assert_eq!(relative_matrix_error(&zero, &zero).unwrap(), 0.);
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let bad = DMatrix::from_element(1, 1, Complex64::new(value, 0.));
        assert!(relative_matrix_error(&bad, &zero).is_err());
    }
    assert!(relative_matrix_error(&zero, &DMatrix::zeros(2, 1)).is_err());
}
