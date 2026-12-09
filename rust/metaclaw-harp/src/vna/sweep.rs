//! Desktop VNA stimulus sampling and removal of one analyzer-facing fixture.
use super::calibration::{SolTerms, calibrate_one_port, deembed_fixtures};
use crate::network::{Complex64, Matrix, Network, Result, WaveConvention};
use serde::Deserialize;

pub const MAX_S_ENTRIES: usize = 131_072;

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Stimulus {
    pub start_hz: f64,
    pub stop_hz: f64,
    pub points: usize,
}

// Both callers provide finite, strictly ascending grids.
fn interpolate(net: &Network, grid: Vec<f64>) -> Result<Network> {
    let source = &net.frequencies_hz;
    if grid[0] < source[0] || grid[grid.len() - 1] > source[source.len() - 1] {
        return Err("Fixture or sweep data does not cover the requested frequency range".into());
    }
    if grid.len() > MAX_S_ENTRIES / (net.ports * net.ports) {
        return Err("Resampled VNA network exceeds 131072 complex S entries".into());
    }
    let matrices = grid
        .iter()
        .map(|&f| {
            let hi = source.partition_point(|&hz| hz < f);
            if source[hi] == f {
                return net.s[hi].clone();
            }
            let lo = hi - 1;
            let t = (f - source[lo]) / (source[hi] - source[lo]);
            Matrix::from_fn(net.ports, net.ports, |r, c| {
                net.s[lo][(r, c)] * (1. - t) + net.s[hi][(r, c)] * t
            })
        })
        .collect();
    let result = Network {
        ports: net.ports,
        reference_impedances: net.reference_impedances.clone(),
        convention: net.convention,
        frequencies_hz: grid,
        s: matrices,
    };
    result.validate()?;
    Ok(result)
}

/// A linear sweep across the intersection of the requested and acquired spans.
/// Interpolation is linear on real and imaginary parts of each scattering term.
pub fn resample(net: &Network, stimulus: &Stimulus) -> Result<Network> {
    net.validate()?;
    if !stimulus.start_hz.is_finite()
        || !stimulus.stop_hz.is_finite()
        || !(2..=20_001).contains(&stimulus.points)
        || stimulus.points > MAX_S_ENTRIES / (net.ports * net.ports)
    {
        return Err("Stimulus requires finite endpoints, 2..20001 points and at most 131072 complex S entries".into());
    }
    let lo = stimulus.start_hz.max(net.frequencies_hz[0]);
    let hi = stimulus.stop_hz.min(*net.frequencies_hz.last().unwrap());
    if hi <= lo {
        return Err("Stimulus and acquired data have no overlapping span".into());
    }
    let last = stimulus.points - 1;
    let grid = (0..=last)
        .map(|k| {
            if k == last {
                hi
            } else {
                (hi - lo).mul_add(k as f64 / last as f64, lo)
            }
        })
        .collect();
    interpolate(net, grid)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FixtureSide {
    Port1,
    Port2,
    Both,
}

/// Port 1 of the supplied two-port fixture always faces the instrument.
/// For a two-port measurement, mirror it at port 2. For a one-port, the
/// fixture terminates in the unknown reflection at its device-facing port.
pub fn remove_fixture(measured: &Network, fixture: &Network, side: FixtureSide) -> Result<Network> {
    measured.validate()?;
    fixture.validate()?;
    if fixture.ports != 2
        || !(1..=2).contains(&measured.ports)
        || measured.reference_impedances.iter().any(|z| z.im != 0.)
    {
        return Err("Fixture removal needs a two-port fixture and a real-reference one- or two-port measurement".into());
    }
    let aligned = |reference| {
        let normalized = fixture.renormalize(&[reference; 2], WaveConvention::Power)?;
        interpolate(&normalized, measured.frequencies_hz.clone())
    };
    let reference1 = measured.reference_impedances[0];
    if measured.ports == 1 {
        let input = aligned(reference1)?;
        let terms: Vec<_> = input
            .s
            .iter()
            .map(|m| SolTerms {
                e00: m[(0, 0)],
                e11: m[(1, 1)],
                e10e01: m[(0, 1)] * m[(1, 0)],
            })
            .collect();
        return calibrate_one_port(measured, &terms);
    }
    let through = |reference| Network {
        ports: 2,
        frequencies_hz: measured.frequencies_hz.clone(),
        reference_impedances: vec![reference; 2],
        convention: WaveConvention::Power,
        s: vec![
            Matrix::from_row_slice(
                2,
                2,
                &[
                    Complex64::ZERO,
                    Complex64::ONE,
                    Complex64::ONE,
                    Complex64::ZERO
                ]
            );
            measured.s.len()
        ],
    };
    let reference2 = measured.reference_impedances[1];
    let left = if side == FixtureSide::Port2 {
        through(reference1)
    } else {
        aligned(reference1)?
    };
    let right = if side == FixtureSide::Port1 {
        through(reference2)
    } else {
        let mut mirrored = if side == FixtureSide::Both && reference1 == reference2 {
            left.clone()
        } else {
            aligned(reference2)?
        };
        for m in &mut mirrored.s {
            m.swap_rows(0, 1);
            m.swap_columns(0, 1);
        }
        mirrored
    };
    deembed_fixtures(measured, &left, &right)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn net(
        points: &[f64],
        ports: usize,
        sample: impl Fn(f64, usize, usize) -> Complex64,
    ) -> Network {
        Network {
            ports,
            reference_impedances: vec![50.0.into(); ports],
            convention: WaveConvention::Power,
            frequencies_hz: points.to_vec(),
            s: points
                .iter()
                .map(|&f| Matrix::from_fn(ports, ports, |r, c| sample(f, r, c)))
                .collect(),
        }
    }

    #[test]
    fn stimulus_interpolates_cartesian_samples_and_clips_to_acquired_band() {
        let data = net(&[1., 2., 4.], 2, |f, r, c| {
            Complex64::new(f * (r + 1) as f64, -f * (c + 2) as f64)
        });
        let result = resample(
            &data,
            &Stimulus {
                start_hz: -1.,
                stop_hz: 3.,
                points: 5,
            },
        )
        .unwrap();
        assert_eq!(result.frequencies_hz, vec![1., 1.5, 2., 2.5, 3.]);
        assert_eq!(result.s[2], data.s[1]);
        assert_eq!(result.s[3][(1, 0)], Complex64::new(5., -5.));
        let invalid = Stimulus {
            start_hz: 4.,
            stop_hz: 10.,
            points: 3,
        };
        assert!(resample(&data, &invalid).is_err());
        let big = net(&[0., 1.], 4, |_, _, _| Complex64::ONE);
        assert!(
            resample(
                &big,
                &Stimulus {
                    start_hz: 0.,
                    stop_hz: 1.,
                    points: 8193
                }
            )
            .is_err()
        );
    }

    #[test]
    fn one_port_fixture_inverts_the_terminated_error_box_on_interpolated_grid() {
        let response = |f: f64, r, c| match (r, c) {
            (0, 0) => Complex64::new(0.1, -0.01 * f),
            (1, 1) => Complex64::new(0.02 * f, 0.07),
            (1, 0) => Complex64::new(0.9, -0.06 * f),
            _ => Complex64::new(0.67, -0.05 * f),
        };
        let fixture = net(&[1., 3.], 2, response);
        let gamma = Complex64::new(-0.15, 0.47);
        let measured = net(&[1., 1.5, 2.25, 3.], 1, |f, _, _| {
            response(f, 0, 0)
                + response(f, 0, 1) * response(f, 1, 0) * gamma
                    / (Complex64::ONE - response(f, 1, 1) * gamma)
        });
        for side in [FixtureSide::Port1, FixtureSide::Port2, FixtureSide::Both] {
            let result = remove_fixture(&measured, &fixture, side).unwrap();
            assert!(result.s.iter().all(|m| (m[(0, 0)] - gamma).norm() < 1e-13));
        }
        let short = net(&[1., 2.], 2, response);
        assert!(remove_fixture(&measured, &short, FixtureSide::Port1).is_err());
    }

    #[test]
    fn matched_asymmetric_fixture_is_mirrored_on_the_right() {
        // Independent matched line cascade: transmission products change order
        // when a directional fixture is attached to the far end of the DUT.
        let fixture = net(&[1., 3.], 2, |f, r, c| {
            if r == c {
                Complex64::ZERO
            } else if r == 1 {
                Complex64::new(0.8, f * 0.03)
            } else {
                Complex64::new(0.55, -f * 0.05)
            }
        });
        for side in [FixtureSide::Port1, FixtureSide::Port2, FixtureSide::Both] {
            let measured = net(&[1., 2., 3.], 2, |f, r, c| {
                if r == c {
                    return Complex64::ZERO;
                }
                let forward = Complex64::new(0.8, f * 0.03);
                let reverse = Complex64::new(0.55, -f * 0.05);
                let dut = Complex64::new(0.42, 0.025);
                let mut value = dut;
                if side != FixtureSide::Port2 {
                    value *= if r == 1 { forward } else { reverse };
                }
                if side != FixtureSide::Port1 {
                    value *= if r == 0 { forward } else { reverse };
                }
                value
            });
            let corrected = remove_fixture(&measured, &fixture, side).unwrap();
            for matrix in corrected.s {
                for (r, c) in [(0, 1), (1, 0)] {
                    assert!((matrix[(r, c)] - Complex64::new(0.42, 0.025)).norm() < 1e-13);
                }
            }
        }
    }
}
