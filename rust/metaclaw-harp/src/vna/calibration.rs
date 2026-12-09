//! Matched-line port extension, scattering-transfer fixture removal and one-port SOL calibration.
use crate::incident_field::C0;
use crate::network::{
    Complex64, Matrix, Network, Result, WaveConvention, checked_right_solve, finite, invert_matrix,
};
use std::f64::consts::TAU;

/// A positive one-way delay removes that length of matched feed from the measurement.
#[derive(Clone, Copy, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PortExtension {
    /// One-based instrument port number.
    pub port: usize,
    pub delay_ps: Option<f64>,
    pub length_mm: Option<f64>,
    #[serde(default = "vacuum_velocity_factor")]
    pub velocity_factor: f64,
    #[serde(default)]
    pub loss_db_per_m: f64,
}

fn vacuum_velocity_factor() -> f64 {
    1.
}

/// Apply D S D where D_ii = exp(alpha L + j 2 pi f delay). Signed distances
/// also permit re-embedding a matched section. Loss is one-way amplitude dB/m.
pub fn extend_ports(input: &Network, extensions: &[PortExtension]) -> Result<Network> {
    input.validate()?;
    let mut parameters = vec![None; input.ports];
    for ext in extensions {
        if ext.port == 0 || ext.port > input.ports || parameters[ext.port - 1].is_some() {
            return Err("Port extensions require distinct one-based port numbers".into());
        }
        if input.reference_impedances[ext.port - 1].im != 0. {
            return Err(
                "Matched port extension requires a real reference on the extended port".into(),
            );
        }
        if !(0. < ext.velocity_factor && ext.velocity_factor <= 1.)
            || !ext.loss_db_per_m.is_finite()
            || ext.loss_db_per_m < 0.
        {
            return Err("Port extension requires a velocity factor in (0,1] and finite nonnegative loss_db_per_m".into());
        }
        let velocity = C0 * ext.velocity_factor;
        let (delay_s, length_m) = match (ext.delay_ps, ext.length_mm) {
            (Some(ps), None) => (ps * 1e-12, (ps * 1e-12) * velocity),
            (None, Some(mm)) => ((mm * 1e-3) / velocity, mm * 1e-3),
            _ => {
                return Err(
                    "Specify exactly one of delay_ps or length_mm per port extension".into(),
                );
            }
        };
        let amplitude = 10f64.powf((ext.loss_db_per_m / 20.) * length_m);
        if !delay_s.is_finite()
            || !length_m.is_finite()
            || !amplitude.is_finite()
            || amplitude == 0.
        {
            return Err(
                "Port extension delay, distance or loss compensation is unrepresentable".into(),
            );
        }
        parameters[ext.port - 1] = Some((delay_s, amplitude));
    }

    let mut output = input.clone();
    if extensions.is_empty() {
        return Ok(output);
    }
    let mut factors = vec![Complex64::ONE; input.ports];
    for (&frequency, matrix) in input.frequencies_hz.iter().zip(&mut output.s) {
        for (factor, entry) in factors.iter_mut().zip(&parameters) {
            if let Some((delay, amplitude)) = entry {
                *factor = Complex64::from_polar(*amplitude, TAU * (frequency * delay));
            }
        }
        for (column, mut values) in matrix.column_iter_mut().enumerate() {
            for (row, value) in values.iter_mut().enumerate() {
                *value = factors[row] * *value * factors[column];
                if !finite(*value) {
                    return Err("Port extension produced a nonfinite response".into());
                }
            }
        }
    }
    Ok(output)
}

// [b1, a1]^T = T [a2, b2]^T. Connections then compose from left to right.
fn scattering_to_transfer(s: &Matrix) -> Result<Matrix> {
    let (s11, s12, s21, s22) = (s[(0, 0)], s[(0, 1)], s[(1, 0)], s[(1, 1)]);
    if s21 == Complex64::ZERO {
        return Err("Scattering transfer requires nonzero forward transmission S21".into());
    }
    let t12 = s11.fdiv(s21);
    let t = Matrix::from_row_slice(2, 2, &[s12 - t12 * s22, t12, -s22.fdiv(s21), s21.finv()]);
    if t.iter().any(|&z| !finite(z)) {
        return Err("Scattering transfer exceeds finite precision".into());
    }
    Ok(t)
}

fn transfer_to_scattering(
    t: &Matrix,
    measured: &Matrix,
    left: &Matrix,
    right: &Matrix,
) -> Result<Matrix> {
    let t22 = t[(1, 1)];
    if t22 == Complex64::ZERO {
        return Err("DUT transfer matrix has a pole in scattering coordinates".into());
    }
    let s21 = t22.finv();
    // det(T) = S12/S21 and determinants multiply across the cascade. Keeping
    // this invariant avoids subtracting two large, nearly identical terms
    // to recover weak reverse transmission in a highly reflective stopband.
    let s12 = measured[(0, 1)]
        * s21.fdiv(measured[(1, 0)])
        * left[(1, 0)].fdiv(left[(0, 1)])
        * right[(1, 0)].fdiv(right[(0, 1)]);
    let s = Matrix::from_row_slice(2, 2, &[t[(0, 1)].fdiv(t22), s12, s21, -t[(1, 0)].fdiv(t22)]);
    if s.iter().any(|&z| !finite(z)) {
        return Err("De-embedded scattering matrix exceeds finite precision".into());
    }
    Ok(s)
}

/// The left fixture is oriented instrument-to-DUT, the right DUT-to-instrument.
/// Fixture port references are real and may differ. Renormalize the measured
/// outer planes to the fixture exteriors, then return the DUT at the two
/// interior reference impedances. Every fixture must cover the exact grid.
pub fn deembed_fixtures(measured: &Network, left: &Network, right: &Network) -> Result<Network> {
    measured.validate()?;
    if measured.ports != 2 {
        return Err("Cascade fixture removal requires a two-port measurement".into());
    }
    for fixture in [left, right] {
        fixture.validate()?;
        if fixture.ports != 2 || fixture.frequencies_hz != measured.frequencies_hz {
            return Err("Both fixtures must be two-port networks on the measurement grid".into());
        }
        if fixture.reference_impedances.iter().any(|z| z.im != 0.) {
            return Err("Fixture scattering transfer requires real port references".into());
        }
    }
    let exterior = [left.reference_impedances[0], right.reference_impedances[1]];
    let mut dut = measured.renormalize(&exterior, WaveConvention::Power)?;
    for ((matrix, l), r) in dut.s.iter_mut().zip(&left.s).zip(&right.s) {
        let left_inverse = invert_matrix(&scattering_to_transfer(l)?, "Left fixture transfer")?;
        let intermediate = left_inverse * scattering_to_transfer(matrix)?;
        let t = checked_right_solve(
            &scattering_to_transfer(r)?,
            &intermediate,
            "Right fixture transfer",
        )?;
        *matrix = transfer_to_scattering(&t, matrix, l, r)?;
    }
    dut.reference_impedances = vec![left.reference_impedances[1], right.reference_impedances[0]];
    Ok(dut)
}

/// Directivity, source match and reflection tracking at the calibration plane.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolTerms {
    pub e00: Complex64,
    pub e11: Complex64,
    pub e10e01: Complex64,
}

impl SolTerms {
    fn validate(self) -> Result<()> {
        if !finite(self.e00)
            || !finite(self.e11)
            || !finite(self.e10e01)
            || self.e10e01 == Complex64::ZERO
        {
            return Err("SOL terms must be finite with nonzero reflection tracking".into());
        }
        Ok(())
    }
}

/// Solve three measured standards with ideal true reflections +1, -1 and 0.
pub fn solve_ideal_sol(open: Complex64, short: Complex64, load: Complex64) -> Result<SolTerms> {
    let o = open - load;
    let s = short - load;
    if open == short || o == Complex64::ZERO || s == Complex64::ZERO {
        return Err("Ideal SOL calibration requires three distinct measured standards".into());
    }
    let e11 = (o + s).fdiv(o - s);
    let terms = SolTerms {
        e00: load,
        e11,
        e10e01: o * (Complex64::ONE - e11),
    };
    terms.validate()?;
    Ok(terms)
}

/// Invert m = e00 + e10e01 * gamma / (1 - e11 * gamma).
/// Supply a single constant triplet or one per measured frequency.
pub fn calibrate_one_port(measured: &Network, terms: &[SolTerms]) -> Result<Network> {
    measured.validate()?;
    if measured.ports != 1 || !(terms.len() == 1 || terms.len() == measured.s.len()) {
        return Err("One-port SOL requires one triplet or one per measured frequency".into());
    }
    let mut dut = measured.clone();
    for (n, sample) in dut.s.iter_mut().enumerate() {
        let term = if terms.len() == 1 { terms[0] } else { terms[n] };
        term.validate()?;
        let delta = sample[(0, 0)] - term.e00;
        let denominator = term.e10e01 + term.e11 * delta;
        if !finite(denominator) || denominator == Complex64::ZERO {
            return Err("One-port SOL correction is singular or exceeds finite precision".into());
        }
        let gamma = delta.fdiv(denominator);
        if !finite(gamma) {
            return Err("One-port SOL correction produced a nonfinite reflection".into());
        }
        sample[(0, 0)] = gamma;
    }
    Ok(dut)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::network::touchstone::{self, Format, FrequencyUnit};

    fn network(ports: usize, f: impl Fn(usize, usize, usize) -> Complex64) -> Network {
        Network {
            ports,
            frequencies_hz: vec![0.5e9, 1e9, 3.5e9],
            reference_impedances: vec![50.0.into(); ports],
            convention: WaveConvention::Power,
            s: (0..3)
                .map(|k| Matrix::from_fn(ports, ports, |r, c| f(k, r, c)))
                .collect(),
        }
    }

    // Distinct entries expose transposed traces and swapped fixture orientation.
    fn sample(k: usize, row: usize, col: usize) -> Complex64 {
        Complex64::new(
            (1 + k + 5 * row + 3 * col) as f64 / 40.,
            (1 + 2 * k + row + 4 * col) as f64 / -60.,
        )
    }

    #[test]
    fn touchstone_all_four_port_counts_formats_units_and_reference() {
        for n in 1..=4 {
            let mut original = network(n, sample);
            original.reference_impedances.fill(37.5.into());
            for format in [Format::Ri, Format::Ma, Format::Db] {
                for (unit, label, factor) in [
                    (FrequencyUnit::Hz, "Hz", 1.),
                    (FrequencyUnit::KHz, "kHz", 1e3),
                    (FrequencyUnit::MHz, "MHz", 1e6),
                    (FrequencyUnit::GHz, "GHz", 1e9),
                ] {
                    let encoded = touchstone::write_with_unit(&original, format, unit).unwrap();
                    assert!(encoded.contains(&format!("# {label} S ")));
                    let first_row = encoded
                        .lines()
                        .find(|line| !line.starts_with(['!', '#']))
                        .unwrap();
                    let number = first_row
                        .split_whitespace()
                        .next()
                        .unwrap()
                        .parse::<f64>()
                        .unwrap();
                    assert_eq!(number, original.frequencies_hz[0] / factor);
                    let result = touchstone::read(&encoded, Some(n)).unwrap();
                    assert_eq!(result.reference_impedances, original.reference_impedances);
                    assert_eq!(result.frequencies_hz, original.frequencies_hz);
                    for (actual, expected) in result.s.iter().zip(&original.s) {
                        assert!((actual - expected).norm() < 1e-14);
                    }
                }
            }
        }
    }

    #[test]
    fn renormalize_physical_load_and_general_round_trip() {
        let open = network(1, |_, _, _| Complex64::ONE);
        let refs = [Complex64::from(75.)];
        assert!(
            (open.renormalize(&refs, WaveConvention::Power).unwrap().s[0][(0, 0)] - 1.).norm()
                < 1e-14
        );
        let load = network(1, |_, _, _| (1. / 3.).into()); // 100 ohm load at 50 ohms
        assert!(
            (load.renormalize(&refs, WaveConvention::Power).unwrap().s[0][(0, 0)] - 1. / 7.).norm()
                < 1e-14
        );
        for n in 1..=4 {
            let original = network(n, sample);
            let refs = (0..n)
                .map(|p| Complex64::new(60. + p as f64, 2. * p as f64))
                .collect::<Vec<_>>();
            let restored = original
                .renormalize(&refs, WaveConvention::Power)
                .unwrap()
                .renormalize(&original.reference_impedances, original.convention)
                .unwrap();
            for (actual, expected) in restored.s.iter().zip(&original.s) {
                assert!((actual - expected).norm() < 1e-13);
            }
        }
    }

    #[test]
    fn delay_or_length_extension_recovers_zero_line_phase_and_reflection() {
        let ext = [
            PortExtension {
                port: 1,
                delay_ps: Some(90.),
                length_mm: None,
                velocity_factor: 1.,
                loss_db_per_m: 0.,
            },
            PortExtension {
                port: 2,
                delay_ps: None,
                length_mm: Some(20.),
                velocity_factor: 0.8,
                loss_db_per_m: 0.,
            },
        ];
        let one_way = [90e-12, 0.020 / (0.8 * C0)];
        let measured = network(2, |k, r, c| {
            let f = [0.5e9, 1e9, 3.5e9][k];
            Complex64::from_polar(
                if r == c { 0.17 } else { 1. },
                -TAU * f * (one_way[r] + one_way[c]),
            )
        });
        let recovered = extend_ports(&measured, &ext).unwrap();
        for matrix in recovered.s {
            for c in 0..2 {
                for r in 0..2 {
                    let z = matrix[(r, c)];
                    assert!(z.arg().to_degrees().abs() < 1e-12);
                    assert!((z.re - if r == c { 0.17 } else { 1. }).abs() < 1e-14);
                }
            }
        }
    }

    #[test]
    fn extension_compensates_loss_twice_for_return_trip() {
        let ext: PortExtension =
            serde_json::from_str(r#"{"port":1,"length_mm":250,"loss_db_per_m":12}"#).unwrap();
        let measured = network(1, |k, _, _| {
            let f = [0.5e9, 1e9, 3.5e9][k];
            Complex64::from_polar(10f64.powf(-6. / 20.), -TAU * f * 0.5 / C0)
        });
        let result = extend_ports(&measured, &[ext]).unwrap();
        assert!(
            result
                .s
                .iter()
                .all(|m| (m[(0, 0)] - Complex64::ONE).norm() < 1e-14)
        );
        let signed = PortExtension {
            length_mm: Some(-250.),
            ..ext
        };
        let reembedded = extend_ports(&result, &[signed]).unwrap();
        for (a, b) in measured.s.iter().zip(reembedded.s) {
            assert!((a - &b).norm() < 1e-14);
        }
    }

    // Independent scattering-domain cascade from the two coupled port equations.
    fn cascade(a: &Matrix, b: &Matrix) -> Matrix {
        let d = Complex64::ONE - a[(1, 1)] * b[(0, 0)];
        Matrix::from_row_slice(
            2,
            2,
            &[
                a[(0, 0)] + a[(0, 1)] * b[(0, 0)] * a[(1, 0)] / d,
                a[(0, 1)] * b[(0, 1)] / d,
                b[(1, 0)] * a[(1, 0)] / d,
                b[(1, 1)] + b[(1, 0)] * a[(1, 1)] * b[(0, 1)] / d,
            ],
        )
    }

    #[test]
    fn two_sided_transfer_deembedding_recovers_an_asymmetric_mismatched_dut() {
        let mut dut = network(2, |k, r, c| sample(k, r, c) + if r != c { 0.6 } else { 0. });
        let mut left = network(2, |k, r, c| {
            sample(k + 2, r, c) + if r != c { 0.4 } else { 0. }
        });
        let mut right = network(2, |k, r, c| {
            sample(k + 1, c, r) + if r != c { 0.5 } else { 0. }
        });
        left.reference_impedances = vec![60.0.into(), 72.0.into()];
        dut.reference_impedances = vec![72.0.into(), 35.0.into()];
        right.reference_impedances = vec![35.0.into(), 58.0.into()];
        let mut measured = dut.clone();
        measured.reference_impedances = vec![60.0.into(), 58.0.into()];
        for (k, s) in measured.s.iter_mut().enumerate() {
            *s = cascade(&cascade(&left.s[k], &dut.s[k]), &right.s[k]);
        }
        let measured = measured
            .renormalize(&[50.0.into(); 2], WaveConvention::Power)
            .unwrap();
        let recovered = deembed_fixtures(&measured, &left, &right).unwrap();
        assert_eq!(recovered.reference_impedances, dut.reference_impedances);
        for (actual, expected) in recovered.s.iter().zip(dut.s) {
            assert!((actual - &expected).norm() < 1e-12);
        }
    }

    #[test]
    fn fixture_grid_and_singular_transfer_refusals() {
        let dut = network(2, |_, r, c| {
            if r == c {
                Complex64::ZERO
            } else {
                Complex64::ONE
            }
        });
        let mut fixture = dut.clone();
        fixture.frequencies_hz[0] += 1.;
        assert!(deembed_fixtures(&dut, &fixture, &dut).is_err());
        for (r, c) in [(0, 1), (1, 0)] {
            let mut singular = dut.clone();
            singular.s[1][(r, c)] = Complex64::ZERO;
            assert!(deembed_fixtures(&dut, &singular, &dut).is_err());
            assert!(deembed_fixtures(&dut, &dut, &singular).is_err());
        }
    }

    #[test]
    fn reflective_stopband_preserves_weak_nonreciprocal_reverse_transmission() {
        let dut = network(2, |_, r, c| match (r, c) {
            (0, 1) => Complex64::new(-2e-10, 1e-11),
            (1, 0) => Complex64::new(5e-10, -7e-10),
            _ => Complex64::new(0.51, -0.02),
        });
        let fixture = network(2, |_, r, c| {
            if r == c {
                Complex64::ZERO
            } else {
                Complex64::new(0.8, -0.2)
            }
        });
        let mut measured = dut.clone();
        for (k, s) in measured.s.iter_mut().enumerate() {
            *s = cascade(&cascade(&fixture.s[k], &dut.s[k]), &fixture.s[k]);
        }
        let result = deembed_fixtures(&measured, &fixture, &fixture).unwrap();
        for (actual, expected) in result.s.iter().zip(dut.s) {
            for (a, b) in actual.iter().zip(expected.iter()) {
                assert!((*a - *b).norm() < 1e-12 * b.norm());
            }
        }
    }

    #[test]
    fn sol_standards_recover_all_terms_and_independent_complex_load() {
        let dut = network(1, |k, _, _| Complex64::new(-0.27 * k as f64, 0.35));
        let mut measured = dut.clone();
        let mut terms = Vec::new();
        for (k, m) in measured.s.iter_mut().enumerate() {
            let known = SolTerms {
                e00: Complex64::new(0.017, -0.013),
                e11: Complex64::new(-0.14 + 0.03 * k as f64, 0.05),
                e10e01: Complex64::new(0.85, 0.2 - 0.01 * k as f64),
            };
            let measure =
                |gamma| known.e00 + known.e10e01 * gamma / (Complex64::ONE - known.e11 * gamma);
            let solved = solve_ideal_sol(
                measure(Complex64::ONE),
                measure(-Complex64::ONE),
                measure(Complex64::ZERO),
            )
            .unwrap();
            assert!((solved.e00 - known.e00).norm() < 1e-14);
            assert!((solved.e11 - known.e11).norm() < 1e-14);
            assert!((solved.e10e01 - known.e10e01).norm() < 1e-14);
            terms.push(solved);
            m[(0, 0)] = measure(dut.s[k][(0, 0)]);
        }
        let result = calibrate_one_port(&measured, &terms).unwrap();
        for (a, b) in result.s.iter().zip(dut.s) {
            assert!((a - &b).norm() < 1e-14);
        }
    }

    #[test]
    fn invalid_extensions_and_unidentifiable_sol_are_refused() {
        let dut = network(1, |_, _, _| Complex64::ONE);
        let ext: PortExtension = serde_json::from_str(r#"{"port":1,"delay_ps":25}"#).unwrap();
        for invalid in [
            PortExtension { port: 0, ..ext },
            PortExtension {
                length_mm: Some(1.),
                ..ext
            },
            PortExtension {
                velocity_factor: 0.,
                ..ext
            },
            PortExtension {
                loss_db_per_m: -1.,
                ..ext
            },
            PortExtension {
                delay_ps: Some(f64::NAN),
                ..ext
            },
        ] {
            assert!(extend_ports(&dut, &[invalid]).is_err());
        }
        assert!(extend_ports(&dut, &[ext, ext]).is_err());
        assert!(solve_ideal_sol(1.0.into(), 1.0.into(), 0.0.into()).is_err());
        let pole = SolTerms {
            e00: 0.0.into(),
            e11: (-1.).into(),
            e10e01: 1.0.into(),
        };
        assert!(calibrate_one_port(&dut, &[pole]).is_err());
        assert!(calibrate_one_port(&dut, &[]).is_err());
        assert!(
            calibrate_one_port(
                &dut,
                &[SolTerms {
                    e10e01: Complex64::ZERO,
                    ..pole
                }]
            )
            .is_err()
        );
    }
}
