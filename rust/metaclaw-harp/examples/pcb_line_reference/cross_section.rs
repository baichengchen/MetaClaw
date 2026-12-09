use super::grid::{Grid2, Region};
use super::input::Fixture;
use super::operator::{Limits, System};
use super::{C, EPS0, Result, require};
use serde_json::{Value, json};
#[derive(Clone, Copy)]
pub enum Law {
    Static,
    Air,
    Leakage,
    Complex(f64),
}
pub fn admittance(
    f: Fixture,
    g: &Grid2,
    law: Law,
    outer_dirichlet: bool,
    limits: &Limits,
) -> Result<Value> {
    let coefficient = |r: Region| match law {
        Law::Static => C::new(
            EPS0 * if r == Region::Dielectric {
                f.epsilon_r
            } else {
                1.
            },
            0.,
        ),
        Law::Air => C::new(EPS0, 0.),
        Law::Leakage => C::new(
            if r == Region::Dielectric {
                f.dielectric_sigma
            } else {
                0.
            },
            0.,
        ),
        Law::Complex(freq) => C::new(
            if r == Region::Dielectric {
                f.dielectric_sigma
            } else {
                0.
            },
            std::f64::consts::TAU
                * freq
                * EPS0
                * if r == Region::Dielectric {
                    f.epsilon_r
                } else {
                    1.
                },
        ),
    };
    if let Law::Complex(freq) = law {
        require(
            freq.is_finite() && (freq == 1e8 || freq == 1e9 || freq == 2e9),
            "unfrozen cross-section frequency",
        )?;
    }
    let ny = g.ny();
    limits.record("cross-section-grid",&json!({"y_m":g.y,"z_m":g.z,"frequency_hz":if let Law::Complex(f)=law{Some(f)}else{None},"outer_dirichlet":outer_dirichlet,"coefficient":"sigma+jomegaepsilon, raw graph retained","terminal_order":["signal","ground","outer"]}))?;
    let nz = g.nz();
    let mut map = vec![usize::MAX; ny * nz];
    let mut n = 0;
    for (i, r) in g.material.iter().enumerate() {
        if !matches!(r, Region::Signal | Region::Ground) && coefficient(*r).norm() > 0. {
            map[i] = n;
            n += 1;
        }
    }
    let mut a = System::new(n);
    for iz in 0..nz {
        limits.check()?;
        for iy in 0..ny {
            let i = iz * ny + iy;
            let id = map[i];
            if id == usize::MAX {
                continue;
            }
            let widths = [g.y[iy + 1] - g.y[iy], g.z[iz + 1] - g.z[iz]];
            let k = coefficient(g.material[i]);
            for (axis, sign) in [(0, -1), (0, 1), (1, -1), (1, 1)] {
                let j = match (axis, sign) {
                    (0, -1) if iy > 0 => Some(i - 1),
                    (0, 1) if iy + 1 < ny => Some(i + 1),
                    (1, -1) if iz > 0 => Some(i - ny),
                    (1, 1) if iz + 1 < nz => Some(i + ny),
                    _ => None,
                };
                let area = widths[1 - axis];
                if let Some(j) = j {
                    let electrode = match g.material[j] {
                        Region::Signal => Some(0),
                        Region::Ground => Some(1),
                        _ => None,
                    };
                    if let Some(terminal) = electrode {
                        a.boundary(id, terminal, k * (2. * area / widths[axis]))?;
                    } else if j > i && map[j] != usize::MAX {
                        let other = if axis == 0 {
                            g.y[j % ny + 1] - g.y[j % ny]
                        } else {
                            g.z[j / ny + 1] - g.z[j / ny]
                        };
                        let right = coefficient(g.material[j]);
                        let conductance = area
                            / (C::new(widths[axis] / 2., 0.) / k + C::new(other / 2., 0.) / right);
                        a.edge(id, map[j], conductance)?;
                    }
                } else if outer_dirichlet {
                    a.boundary(id, 2, k * (2. * area / widths[axis]))?;
                }
            }
        }
    }
    let voltage = [C::new(1., 0.), C::default(), C::default()];
    limits.voltage(&voltage);
    let solution = a.solve(&a.rhs(&voltage), limits)?;
    let currents = a.currents(&solution.x, &voltage);
    let energy = a.energy(&solution.x, &voltage);
    let error = (currents[0] - energy).norm() / energy.norm().max(1e-30);
    require(
        error <= 1e-8,
        "cross-section independent complex energy failed",
    )?;
    require(
        currents.iter().copied().sum::<C>().norm() <= 1e-10 * currents[0].norm().max(1e-30),
        "cross-section KCL failed",
    )?;
    let (conductance, capacitance) = match law {
        Law::Complex(freq) => (
            Some(currents[0].re),
            Some(currents[0].im / (std::f64::consts::TAU * freq)),
        ),
        Law::Leakage => (Some(currents[0].re), None),
        _ => (None, Some(currents[0].re)),
    };
    require(
        currents[0].re >= 0. && currents[0].im >= 0.,
        "negative transverse admittance",
    )?;
    Ok(
        json!({"unknowns":n,"Y_or_static_C":[currents[0].re,currents[0].im],"G_S_per_m":conductance,"C_F_per_m":capacitance,"outer_current":[currents[2].re,currents[2].im],"relative_flux_energy":error,"iterations":solution.iterations,"equation_unit":if matches!(law,Law::Static|Law::Air){"C/m"}else{"A/m"},"fresh_residual":solution.fresh.json(),"physical_qualified":false}),
    )
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn homogeneous_plate_has_independent_g_and_c() {
        let f = Fixture {
            length: 1.,
            width: 2.,
            trace: 2.,
            height: 1.,
            thickness: 1.,
            copper_sigma: 2.,
            dielectric_sigma: 0.02,
            epsilon_r: 3.66,
        };
        let g = Grid2 {
            y: vec![-1., 0., 1.],
            z: vec![-1., 0., 0.5, 1., 2.],
            material: vec![
                Region::Ground,
                Region::Ground,
                Region::Dielectric,
                Region::Dielectric,
                Region::Dielectric,
                Region::Dielectric,
                Region::Signal,
                Region::Signal,
            ],
        };
        for law in [Law::Static, Law::Leakage, Law::Complex(1e8)] {
            let v = admittance(f, &g, law, false, &Limits::new(2.).unwrap()).unwrap();
            if let Some(c) = v["C_F_per_m"].as_f64() {
                assert!((c / (2. * EPS0 * 3.66) - 1.).abs() < 1e-10);
            }
            if let Some(g) = v["G_S_per_m"].as_f64() {
                assert!((g / 0.04 - 1.).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn serial_dielectric_air_interface_uses_complex_flux_not_capacitance_scaling() {
        let f = Fixture {
            length: 1.,
            width: 2.,
            trace: 2.,
            height: 1.,
            thickness: 1.,
            copper_sigma: 2.,
            dielectric_sigma: 0.02,
            epsilon_r: 3.66,
        };
        let g = Grid2 {
            y: vec![-1., 0., 1.],
            z: vec![-1., 0., 0.5, 1., 2.],
            material: vec![
                Region::Ground,
                Region::Ground,
                Region::Dielectric,
                Region::Dielectric,
                Region::Air,
                Region::Air,
                Region::Signal,
                Region::Signal,
            ],
        };
        let frequency = 1e8;
        let omega = std::f64::consts::TAU * frequency;
        let kd = C::new(f.dielectric_sigma, omega * EPS0 * f.epsilon_r);
        let ka = C::new(0., omega * EPS0);
        let expected = 2. / (0.5 / kd + 0.5 / ka);
        let v = admittance(
            f,
            &g,
            Law::Complex(frequency),
            false,
            &Limits::new(2.).unwrap(),
        )
        .unwrap();
        let measured = C::new(
            v["Y_or_static_C"][0].as_f64().unwrap(),
            v["Y_or_static_C"][1].as_f64().unwrap(),
        );
        assert!((measured / expected - 1.).norm() < 1e-10);
        assert!(measured.re > 0. && measured.im > 0.);
    }
}
