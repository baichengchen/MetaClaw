//! Volume current diffusion, retaining finite ground, skin and proximity.
use super::grid::{Grid2, Region};
use super::input::Fixture;
use super::operator::{Limits, System};
use super::{C, MU0, Result, finite, require};
use serde_json::{Value, json};
pub fn slab_surface_impedance(frequency: f64, sigma: f64, thickness: f64) -> Result<C> {
    require(
        frequency.is_finite()
            && frequency >= 0.
            && sigma.is_finite()
            && sigma > 0.
            && thickness.is_finite()
            && thickness > 0.,
        "invalid slab law",
    )?;
    if frequency == 0. {
        return Ok(C::new(1. / (sigma * thickness), 0.));
    }
    let k = C::new(0., std::f64::consts::TAU * frequency * MU0 * sigma).sqrt();
    let result = k / (sigma * (k * thickness).tanh());
    require(finite(result), "slab overflow")?;
    Ok(result)
}
pub fn solve(
    f: Fixture,
    g: &Grid2,
    frequency: f64,
    outer_dirichlet: bool,
    limits: &Limits,
) -> Result<Value> {
    require(
        [0., 1e8, 1e9, 2e9].contains(&frequency) && f.copper_sigma > 0.,
        "unfrozen MQS frequency/material",
    )?;
    let ny = g.ny();
    limits.record("mqs-grid",&json!({"y_m":g.y,"z_m":g.z,"frequency_hz":frequency,"outer_dirichlet":outer_dirichlet,"sigma_copper":f.copper_sigma,"mu0":MU0,"currents_A":[1.,-1.]}))?;
    let nz = g.nz();
    let n = ny * nz;
    let omega = std::f64::consts::TAU * frequency;
    let mut physical = System::new(n);
    let mut b = [vec![C::default(); n], vec![C::default(); n]];
    for iz in 0..nz {
        limits.check()?;
        for iy in 0..ny {
            let i = iz * ny + iy;
            let dy = g.y[iy + 1] - g.y[iy];
            let dz = g.z[iz + 1] - g.z[iz];
            let area = dy * dz;
            if iy + 1 < ny {
                let right = g.y[iy + 2] - g.y[iy + 1];
                physical.edge(i, i + 1, C::new(2. * dz / (MU0 * (dy + right)), 0.))?;
            }
            if iz + 1 < nz {
                let top = g.z[iz + 2] - g.z[iz + 1];
                physical.edge(i, i + ny, C::new(2. * dy / (MU0 * (dz + top)), 0.))?;
            }
            let conductor = match g.material[i] {
                Region::Signal => Some(0),
                Region::Ground => Some(1),
                _ => None,
            };
            if let Some(c) = conductor {
                physical.mass(i, C::new(0., omega * f.copper_sigma * area))?;
                b[c][i] = C::new(f.copper_sigma * area, 0.);
            }
            if outer_dirichlet {
                if iy == 0 || iy + 1 == ny {
                    physical.boundary(i, 0, C::new(2. * dz / (MU0 * dy), 0.))?;
                }
                if iz == 0 || iz + 1 == nz {
                    physical.boundary(i, 0, C::new(2. * dy / (MU0 * dz), 0.))?;
                }
            }
        }
    }
    // Neumann family: pin one A gauge, then independently check the replaced
    // physical row after enforcing the exactly balanced conductor currents.
    let a = if outer_dirichlet {
        physical.clone()
    } else {
        physical.pin_zero(0)?
    };
    if !outer_dirichlet {
        limits.record("original-gauge-row",&json!({"pin":0,"original_diagonal":[physical.diagonal[0].re,physical.diagonal[0].im],"incident_edges":physical.edges.iter().filter(|e|e.a==0||e.b==0).map(|e|(e.a,e.b,e.g.re,e.g.im)).collect::<Vec<_>>()}))?;
    }
    limits.voltage(&[C::default()]);
    let mut fields = Vec::new();
    let mut receipts = Vec::new();
    for source in &b {
        let mut rhs = source.clone();
        if !outer_dirichlet {
            rhs[0] = C::default();
        }
        let sol = a.solve(&rhs, limits)?;
        receipts.push(json!({"iterations":sol.iterations,"equation_unit":"A","fresh_residual":sol.fresh.json()}));
        fields.push(sol.x);
    }
    let mut y = [[C::default(); 2]; 2];
    for c in 0..2 {
        for (i, potential) in fields[c].iter().enumerate() {
            if let Some(r) = match g.material[i] {
                Region::Signal => Some(0),
                Region::Ground => Some(1),
                _ => None,
            } {
                let e = if r == c { C::new(1., 0.) } else { C::default() };
                y[r][c] += f.copper_sigma * (e - C::new(0., omega) * potential) * g.area(i);
            }
        }
    }
    let determinant = y[0][0] * y[1][1] - y[0][1] * y[1][0];
    require(
        finite(determinant) && determinant.norm() > 1e-13 * (y[0][0] * y[1][1]).norm(),
        "MQS current constraint singular",
    )?;
    let e = [
        (y[1][1] + y[0][1]) / determinant,
        (-y[0][0] - y[1][0]) / determinant,
    ];
    let field = (0..n)
        .map(|i| fields[0][i] * e[0] + fields[1][i] * e[1])
        .collect::<Vec<_>>();
    let rhs = (0..n)
        .map(|i| b[0][i] * e[0] + b[1][i] * e[1])
        .collect::<Vec<_>>();
    let fresh = physical.residual(&field, &rhs);
    limits.record("mqs-current-constraint",&json!({"Ec_V_per_m":e.map(|v|[v.re,v.im]),"equation_unit":"A","fresh_residual":fresh.json()}))?;
    limits.field("mqs-combined-field", &field)?;
    limits.field("mqs-combined-RHS", &rhs)?;
    require(fresh.passed(), "MQS physical/gauge row residual failed")?;
    let mut currents = [C::default(); 2];
    let mut copper_power = 0.;
    for (i, potential) in field.iter().enumerate() {
        if let Some(c) = match g.material[i] {
            Region::Signal => Some(0),
            Region::Ground => Some(1),
            _ => None,
        } {
            let j = f.copper_sigma * (e[c] - C::new(0., omega) * potential);
            currents[c] += j * g.area(i);
            copper_power += j.norm_sqr() * g.area(i) / f.copper_sigma;
        }
    }
    require(
        (currents[0] - 1.).norm() <= 1e-10 && (currents[1] + 1.).norm() <= 1e-10,
        "MQS balanced current constraints failed",
    )?;
    // Graph energy excludes the imaginary conductor mass. It includes the
    // actual outer condition, rather than silently assigning infinite space.
    let magnetic = physical.energy(&field, &[C::default()]).re;
    let z = e[0] - e[1];
    require(
        z.re > 0. && magnetic > 0. && (z.re - copper_power).abs() <= 1e-8 * copper_power,
        "MQS independent Joule power failed",
    )?;
    if frequency > 0. {
        require(
            (z.im - omega * magnetic).abs() <= 1e-8 * (omega * magnetic).abs().max(1e-15),
            "MQS independent magnetic energy failed",
        )?;
    }
    let slab = slab_surface_impedance(frequency, f.copper_sigma, f.thickness)?;
    Ok(
        json!({"frequency_hz":frequency,"unknowns":n,"Z_ohm_per_m":[z.re,z.im],"R_ohm_per_m":z.re,"L_H_per_m":magnetic,"Joule_W_per_m":copper_power,"current_A":currents.map(|v|[v.re,v.im]),"Ec_V_per_m":e.map(|v|[v.re,v.im]),"flat_slab_diagnostic_not_strip_truth":[slab.re,slab.im],"physical_equation_unit":"A","full_physical_fresh_residual":fresh.json(),"solves":receipts,"physical_qualified":false}),
    )
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn finite_slab_dc_internal_l_and_skin_limits() {
        let sigma = 58e6;
        let t = 35e-6;
        let dc = slab_surface_impedance(0., sigma, t).unwrap();
        assert!((dc.re * sigma * t - 1.).abs() < 1e-14);
        let low = slab_surface_impedance(1., sigma, t).unwrap();
        assert!((low.im / (std::f64::consts::TAU * MU0 * t / 3.) - 1.).abs() < 1e-7);
        let hi = slab_surface_impedance(2e9, sigma, t).unwrap();
        let rs = (std::f64::consts::TAU * 2e9 * MU0 / (2. * sigma)).sqrt();
        assert!((hi / C::new(rs, rs) - 1.).norm() < 1e-10);
        assert!(slab_surface_impedance(-1., sigma, t).is_err());
    }
    #[test]
    fn two_finite_conductors_dc_and_rf_current_power() {
        let f = Fixture {
            length: 1.,
            width: 2.,
            trace: 1.,
            height: 1.,
            thickness: 0.5,
            copper_sigma: 2.,
            dielectric_sigma: 0.02,
            epsilon_r: 3.66,
        };
        let g = Grid2 {
            y: vec![-2., -1., 0., 1., 2.],
            z: vec![-1., -0.5, 0., 0.5, 1., 1.5, 2.],
            material: (0..24)
                .map(|i| {
                    if i / 4 == 1 && (i % 4 == 1 || i % 4 == 2) {
                        Region::Ground
                    } else if i / 4 == 4 && i % 4 == 1 {
                        Region::Signal
                    } else {
                        Region::Air
                    }
                })
                .collect(),
        };
        let dc = solve(f, &g, 0., true, &Limits::new(3.).unwrap()).unwrap();
        assert!((dc["R_ohm_per_m"].as_f64().unwrap() - 1.5).abs() < 1e-10);
        let rf = solve(f, &g, 1e8, true, &Limits::new(3.).unwrap()).unwrap();
        assert!(rf["R_ohm_per_m"].as_f64().unwrap() >= 1.5 - 1e-10);
        let neumann = solve(f, &g, 0., false, &Limits::new(3.).unwrap()).unwrap();
        assert!((neumann["R_ohm_per_m"].as_f64().unwrap() - 1.5).abs() < 1e-10);
    }

    #[test]
    fn diffusion_operator_matches_independent_sinh_profile_and_refines() {
        let t = 35e-6;
        let sigma = 58e6;
        // k*t=1+j: independent analytic solution, not a fitted DUT point.
        let omega = 2. / (MU0 * sigma * t * t);
        let k = C::new(0., omega * MU0 * sigma).sqrt();
        let mut errors = Vec::new();
        for n in [16, 32] {
            let h = t / n as f64;
            let mut a = System::new(n);
            for i in 0..n - 1 {
                a.edge(i, i + 1, C::new(1. / h, 0.)).unwrap();
            }
            for i in 0..n {
                a.mass(i, C::new(0., omega * MU0 * sigma * h)).unwrap();
            }
            a.boundary(0, 0, C::new(2. / h, 0.)).unwrap();
            a.boundary(n - 1, 1, C::new(2. / h, 0.)).unwrap();
            let b = a.rhs(&[C::new(1., 0.), C::default()]);
            let sol = a.solve(&b, &Limits::new(3.).unwrap()).unwrap();
            let error = (0..n)
                .map(|i| {
                    let z = (i as f64 + 0.5) * h;
                    let exact = (k * (t - z)).sinh() / (k * t).sinh();
                    (sol.x[i] - exact).norm_sqr()
                })
                .sum::<f64>()
                .sqrt()
                / (n as f64).sqrt();
            errors.push(error);
        }
        assert!(errors[1] < 0.001);
        assert!(errors[0] / errors[1] > 3.5);
    }
}
