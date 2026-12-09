//! Observation arithmetic only. This module contains no PDE or circuit solve.
pub mod matrix_refinement;
use metaclaw_circuit::{coupling::coax::CoherentLossDrive, hb::Fourier};
use num_complex::Complex64 as C;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
pub const COUNTS: [usize; 4] = [64, 128, 256, 512];
pub const FREQUENCIES: [f64; 10] = [1e8, 1e9, 2e9, 4e9, 6e9, 8e9, 10e9, 12e9, 14e9, 14.01e9];
fn require(ok: bool, message: &str) -> Result<()> {
    if ok { Ok(()) } else { Err(message.into()) }
}
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Geometry {
    pub aperture_scale: f64,
    pub exterior_scale: f64,
}
impl Geometry {
    pub fn validate(self) -> Result<()> {
        require(
            [(1., 8.), (1.5, 8.), (2., 8.), (2., 4.), (2., 6.)]
                .contains(&(self.aperture_scale, self.exterior_scale)),
            "closed PCBv2 pair required",
        )
    }
    fn bounds(scale: f64) -> [f64; 4] {
        [
            -0.003048 * scale,
            -0.000035 - 0.003048 * (scale - 1.),
            0.003048 * scale,
            0.003048 * scale,
        ]
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Sample {
    pub point_m: [f64; 3],
    pub weight: [f64; 3],
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Group {
    pub count: usize,
    pub kind: String,
    pub port: usize,
    pub start: usize,
    pub end: usize,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Roster {
    pub points_m: Vec<[f64; 3]>,
    pub samples: Vec<Sample>,
    pub groups: Vec<Group>,
}
impl Roster {
    fn group(&mut self, count: usize, kind: &str, port: usize, rows: Vec<Sample>) {
        let start = self.samples.len();
        self.points_m.extend(rows.iter().map(|v| v.point_m));
        self.samples.extend(rows);
        self.groups.push(Group {
            count,
            kind: kind.into(),
            port,
            start,
            end: self.samples.len(),
        });
    }
}
fn line(a: [f64; 3], b: [f64; 3], n: usize) -> Vec<Sample> {
    (0..n)
        .map(|i| {
            let t = (i as f64 + 0.5) / n as f64;
            Sample {
                point_m: std::array::from_fn(|k| a[k] + (b[k] - a[k]) * t),
                weight: std::array::from_fn(|k| (b[k] - a[k]) / n as f64),
            }
        })
        .collect()
}
fn surface(bounds: [f64; 6], normal: usize, sign: f64, n: usize) -> Vec<Sample> {
    let axes: Vec<_> = (0..3).filter(|v| *v != normal).collect();
    let ny = if n == 64 {
        8
    } else if n <= 256 {
        16
    } else {
        32
    };
    let nz = n / ny;
    let mut out = Vec::with_capacity(n);
    for i in 0..ny {
        for j in 0..nz {
            let mut p: [f64; 3] = bounds[..3].try_into().expect("three axes");
            for (axis, index, total) in [(axes[0], i, ny), (axes[1], j, nz)] {
                p[axis] = bounds[axis]
                    + (bounds[axis + 3] - bounds[axis]) * (index as f64 + 0.5) / total as f64;
            }
            let mut weight = [0.; 3];
            weight[normal] = sign
                * (bounds[axes[0] + 3] - bounds[axes[0]])
                * (bounds[axes[1] + 3] - bounds[axes[1]])
                / n as f64;
            out.push(Sample { point_m: p, weight });
        }
    }
    out
}
pub fn roster(g: Geometry) -> Result<Roster> {
    roster_level(g, None)
}
pub fn roster_level(g: Geometry, count: Option<usize>) -> Result<Roster> {
    require(
        count.is_none_or(|n| COUNTS.contains(&n)),
        "frozen quadrature level required",
    )?;
    g.validate()?;
    let mut r = Roster {
        points_m: vec![],
        samples: vec![],
        groups: vec![],
    };
    for n in COUNTS {
        if count.is_some_and(|count| count != n) {
            continue;
        }
        for (port, x, sign) in [(0, -0.001524, 1.), (1, 0.001524, -1.)] {
            r.group(n, "voltage", port, line([x, 0., 0.000762], [x, 0., 0.], n));
            let y = 0.001143;
            let lo = 0.000381;
            let hi = 0.001178;
            // Right-hand contour for +x; P2 current entering the DUT is -x.
            let corners = [
                [x, -y, lo],
                [x, y, lo],
                [x, y, hi],
                [x, -y, hi],
                [x, -y, lo],
            ];
            let rows = corners
                .windows(2)
                .flat_map(|p| line(p[0], p[1], n))
                .map(|mut v| {
                    v.weight = v.weight.map(|w| w * sign);
                    v
                })
                .collect();
            r.group(n, "ampere_total", port, rows);
            // Subtract displacement flux through the contour, split exactly
            // at the substrate/air interface. No conductor-volume surrogate.
            for (z0, z1, er) in [(lo, 0.000762, 3.66), (0.000797, hi, 1.)] {
                let mut rows = surface([x, -y, z0, x, y, z1], 0, sign, n);
                for row in &mut rows {
                    row.weight[0] *= 8.854_187_812_8e-12 * er;
                }
                r.group(
                    n,
                    if er > 1. {
                        "substrate_displacement"
                    } else {
                        "displacement"
                    },
                    port,
                    rows,
                );
            }
            // Air on either side of the trace between h and h+t.
            for (y0, y1) in [(-y, -0.000762), (0.000762, y)] {
                let mut rows = surface([x, y0, 0.000762, x, y1, 0.000797], 0, sign, n);
                for row in &mut rows {
                    row.weight[0] *= 8.854_187_812_8e-12;
                }
                r.group(n, "displacement", port, rows);
            }
        }
        // All four lateral surfaces of each IBC conductor. End faces lie on
        // the wave-port reference planes, and are not dissipative IBC faces.
        for (kind, b) in [
            (
                "signal_loss",
                [-0.001524, -0.000762, 0.000762, 0.001524, 0.000762, 0.000797],
            ),
            (
                "ground_loss",
                [-0.001524, -0.003048, -0.000035, 0.001524, 0.003048, 0.],
            ),
        ] {
            for axis in [1, 2] {
                for (side, sign) in [(0, 1.), (3, -1.)] {
                    let mut face = b;
                    face[axis] = b[axis + side];
                    face[axis + 3] = face[axis];
                    r.group(n, kind, 0, surface(face, axis, sign, n));
                }
            }
        }
        // Midpoint positive volume quadrature of sigma*|E_peak|²/2.
        let dims = match n {
            64 => [4, 4, 4],
            128 => [8, 4, 4],
            256 => [8, 8, 4],
            _ => [8, 8, 8],
        };
        let b = [-0.001524, -0.003048, 0., 0.001524, 0.003048, 0.000762];
        let mut rows = vec![];
        for i in 0..dims[0] {
            for j in 0..dims[1] {
                for k in 0..dims[2] {
                    let ids = [i, j, k];
                    let p = std::array::from_fn(|a| {
                        b[a] + (b[a + 3] - b[a]) * (ids[a] as f64 + 0.5) / dims[a] as f64
                    });
                    rows.push(Sample {
                        point_m: p,
                        weight: [
                            0.5 * 0.02 * (b[3] - b[0]) * (b[4] - b[1]) * (b[5] - b[2]) / n as f64,
                            0.,
                            0.,
                        ],
                    });
                }
            }
        }
        r.group(n, "substrate_loss", 0, rows);
        let [y0, z0, y1, z1] = Geometry::bounds(g.exterior_scale);
        let [ay0, az0, ay1, az1] = Geometry::bounds(g.aperture_scale);
        let b = [-0.001524, y0, z0, 0.001524, y1, z1];
        for axis in [1, 2] {
            for (side, sign) in [(0, -1.), (3, 1.)] {
                let mut face = b;
                face[axis] = b[axis + side];
                face[axis + 3] = face[axis];
                r.group(n, "radiation", 0, surface(face, axis, sign, n));
            }
        }
        for (x, sign) in [(-0.001524, -1.), (0.001524, 1.)] {
            for face in [
                [x, y0, z0, x, ay0, z1],
                [x, ay1, z0, x, y1, z1],
                [x, ay0, z0, x, ay1, az0],
                [x, ay0, az1, x, ay1, z1],
            ] {
                r.group(n, "radiation", 0, surface(face, 0, sign, n));
            }
        }
    }
    require(r.points_m.len() < 65536, "bounded PCB observation roster")?;
    Ok(r)
}
fn dot(a: [C; 3], b: [f64; 3]) -> C {
    a.into_iter().zip(b).map(|(x, y)| x * y).sum()
}
fn flux(e: [C; 3], h: [C; 3], normal: [f64; 3]) -> f64 {
    let p = [
        e[1] * h[2].conj() - e[2] * h[1].conj(),
        e[2] * h[0].conj() - e[0] * h[2].conj(),
        e[0] * h[1].conj() - e[1] * h[0].conj(),
    ];
    dot(p, normal).re * 0.5
}
pub fn integrate(
    g: Geometry,
    f: f64,
    drive: &CoherentLossDrive,
    s: &[Fourier; 4],
    fields: (&[[C; 3]], &[[C; 3]]),
    loss: [f64; 3],
    count: Option<usize>,
) -> Result<Value> {
    let (e, h) = fields;
    let r = roster_level(g, count)?;
    require(
        FREQUENCIES.contains(&f) && e.len() == r.points_m.len() && h.len() == e.len(),
        "complete exact frequency/field roster",
    )?;
    require(
        e.iter()
            .chain(h)
            .flatten()
            .all(|v| v.re.is_finite() && v.im.is_finite())
            && loss.iter().all(|v| v.is_finite() && *v >= 0.),
        "finite fields and nonnegative material watts",
    )?;
    let a = drive.incident_wave_sqrt_w.map(C::from);
    let incident = a.iter().map(C::norm_sqr).sum::<f64>();
    require(
        incident.is_finite() && incident > 0. && incident <= 1. + 64. * f64::EPSILON,
        "bounded physical incident wave",
    )?;
    require(
        drive.port_powers_w.iter().zip(a).all(|(p, z)| {
            p.is_finite()
                && (0. ..=1.).contains(p)
                && (*p - z.norm_sqr()).abs() < 128. * f64::EPSILON
        }) && drive.port_phases_deg.iter().enumerate().all(|(i, phase)| {
            phase.is_finite()
                && (C::from_polar(drive.port_powers_w[i].sqrt(), phase.to_radians()) - a[i]).norm()
                    < 128. * f64::EPSILON
        }) && s.iter().all(|v| v.re.is_finite() && v.im.is_finite()),
        "consistent source power and finite S",
    )?;
    let b = [
        C::from(s[0]) * a[0] + C::from(s[1]) * a[1],
        C::from(s[2]) * a[0] + C::from(s[3]) * a[1],
    ];
    let expected_v = std::array::from_fn::<_, 2, _>(|i| (a[i] + b[i]) * 50_f64.sqrt());
    let expected_i = std::array::from_fn::<_, 2, _>(|i| (a[i] - b[i]) / 50_f64.sqrt());
    let expected_power = incident - b.iter().map(C::norm_sqr).sum::<f64>();
    let mut levels = vec![];
    for n in COUNTS {
        if count.is_some_and(|count| count != n) {
            continue;
        }
        let mut v = [C::default(); 2];
        let mut current = v;
        let mut material = [0.; 3];
        let mut radiation = 0.;
        for group in r.groups.iter().filter(|g| g.count == n) {
            for k in group.start..group.end {
                let sample = &r.samples[k];
                match group.kind.as_str() {
                    "voltage" => v[group.port] += dot(e[k], sample.weight),
                    "ampere_total" => current[group.port] += dot(h[k], sample.weight),
                    "displacement" => {
                        current[group.port] -=
                            C::i() * std::f64::consts::TAU * f * dot(e[k], sample.weight)
                    }
                    "substrate_displacement" => {
                        current[group.port] -= C::new(
                            0.02 / (8.854_187_812_8e-12 * 3.66),
                            std::f64::consts::TAU * f,
                        ) * dot(e[k], sample.weight)
                    }
                    "signal_loss" => material[0] += flux(e[k], h[k], sample.weight),
                    "ground_loss" => material[1] += flux(e[k], h[k], sample.weight),
                    "substrate_loss" => {
                        material[2] += sample.weight[0] * e[k].iter().map(C::norm_sqr).sum::<f64>()
                    }
                    "radiation" => radiation += flux(e[k], h[k], sample.weight),
                    _ => return Err("unknown quadrature group".into()),
                }
            }
        }
        v = v.map(|z| z / std::f64::consts::SQRT_2);
        current = current.map(|z| z / std::f64::consts::SQRT_2);
        let verr = v
            .iter()
            .zip(expected_v)
            .map(|(x, y)| (*x - y).norm())
            .fold(0., f64::max)
            / (50. * incident).sqrt();
        let ierr = current
            .iter()
            .zip(expected_i)
            .map(|(x, y)| (*x - y).norm())
            .fold(0., f64::max)
            / (incident / 50.).sqrt();
        let power = v
            .iter()
            .zip(current)
            .map(|(x, y)| (*x * y.conj()).re)
            .sum::<f64>();
        let closure = (loss.iter().sum::<f64>() + radiation - expected_power) / incident;
        let loss_errors: Vec<_> = material
            .iter()
            .zip(loss)
            .map(|(x, y)| {
                if y > 0. {
                    (x - y).abs() / y
                } else if *x == 0. {
                    0.
                } else {
                    f64::INFINITY
                }
            })
            .collect();
        require(
            [verr, ierr, power, radiation, closure]
                .iter()
                .chain(material.iter())
                .chain(loss_errors.iter())
                .all(|v| v.is_finite()),
            "representable observation intermediates",
        )?;
        levels.push(json!({"count":n,"voltage_rms_v":v.map(Fourier::from),"entering_current_rms_a":current.map(Fourier::from),
            "material_quadrature_w":material,"copper_quadrature_w":material[0]+material[1],"substrate_quadrature_w":material[2],"native_material_w":loss,"material_relative_error":loss_errors,
            "radiated_power_w":radiation,"field_net_entering_power_w":power,"scattering_net_entering_power_w":expected_power,
            "voltage_error":verr,"current_error":ierr,"power_closure_residual":closure,
            "vi_gate":verr<=0.003&&ierr<=0.003,"power_gate":closure.abs()<=0.001&&(power-expected_power).abs()/incident<=0.001}));
        if verr > 0.003
            || ierr > 0.003
            || closure.abs() > 0.001
            || (power - expected_power).abs() / incident > 0.001
        {
            return Ok(
                json!({"levels":levels,"local_observation_gates_accepted":false,
                "stopped_at_count":n,"higher_arithmetic_levels_unrun":COUNTS.into_iter().filter(|v|*v>n).collect::<Vec<_>>(),
                "raw_acquisition_all_levels_retained":true,"physical_qualified":false}),
            );
        }
    }
    let mut adjacent = vec![];
    for pair in levels.windows(2) {
        let x = pair[0]["material_quadrature_w"]
            .as_array()
            .ok_or("material array")?;
        let y = pair[1]["material_quadrature_w"]
            .as_array()
            .ok_or("material array")?;
        let errors: Vec<_> = x
            .iter()
            .zip(y)
            .map(|(a, b)| {
                let a = a.as_f64().unwrap_or(f64::NAN);
                let b = b.as_f64().unwrap_or(f64::NAN);
                if b > 0. {
                    (a - b).abs() / b
                } else {
                    f64::INFINITY
                }
            })
            .collect();
        require(
            errors.iter().all(|v| v.is_finite()),
            "resolved positive quadrature losses required",
        )?;
        adjacent.push(json!({"coarse":pair[0]["count"],"fine":pair[1]["count"],"relative_errors":errors,"accepted":errors.iter().all(|v|*v<=0.01)}));
    }
    let accepted = levels
        .iter()
        .all(|v| v["vi_gate"] == true && v["power_gate"] == true)
        && adjacent.iter().skip(1).all(|v| v["accepted"] == true)
        && levels.iter().skip(2).all(|v| {
            v["material_relative_error"]
                .as_array()
                .is_some_and(|v| v.iter().all(|v| v.as_f64().is_some_and(|v| v <= 0.01)))
        });
    Ok(
        json!({"levels":levels,"adjacent_loss_quadrature":adjacent,"local_observation_gates_accepted":accepted,
        "all_four_levels_present":count.is_none(),
        "native_real50_authority_requires_independent_VI":true,"physical_qualified":false}),
    )
}

pub fn reduce_baths(
    material: &metaclaw_circuit::coupling::coax::BalancedLossMeasurements,
    radiation: &metaclaw_circuit::coupling::coax::BalancedLossMeasurements,
    basis: &[Fourier],
    temperature: f64,
) -> Result<Value> {
    use metaclaw_circuit::coupling::coax::balanced_loss_sources;
    use nalgebra::{DMatrix, linalg::SymmetricEigen};
    require(
        temperature == 300.15
            && basis.len() == 4
            && basis.iter().all(|v| v.re.is_finite() && v.im.is_finite()),
        "exact300.15K finite RMS basis",
    )?;
    let design = balanced_loss_sources(
        material.common_w,
        material.differential_w,
        64. * f64::EPSILON * material.common_w.max(material.differential_w),
    )?;
    let v = DMatrix::from_row_slice(
        2,
        2,
        &basis.iter().copied().map(C::from).collect::<Vec<_>>(),
    );
    let sv = v.clone().svd(false, false).singular_values;
    require(
        sv.min() > 0. && sv.max() / sv.min() <= 1e8,
        "bounded independent voltage basis",
    )?;
    let inv = v
        .clone()
        .try_inverse()
        .ok_or("singular measured voltage basis")?;
    let factor = (1. + design.beta * design.beta) / (4. * design.beta);
    let mut matrices = vec![];
    let mut rows = vec![];
    for (name, m) in [("material", material), ("radiation", radiation)] {
        let values = [
            m.common_w,
            m.differential_w,
            m.real_plus_w,
            m.real_minus_w,
            m.imaginary_plus_w,
            m.imaginary_minus_w,
        ];
        require(
            values.iter().all(|v| v.is_finite() && *v >= 0. && *v <= 1.),
            "finite nonnegative measured bath watts",
        )?;
        let mut cross = C::new(
            (m.real_plus_w - m.real_minus_w) * factor,
            (m.imaginary_minus_w - m.imaginary_plus_w) * factor,
        );
        if design.weaker_common_differential_index == 1 {
            cross = cross.conj();
        }
        let q = DMatrix::from_row_slice(
            2,
            2,
            &[
                C::new(m.common_w, 0.),
                cross,
                cross.conj(),
                C::new(m.differential_w, 0.),
            ],
        );
        let q_vector = [q[(0, 0)], q[(0, 1)], q[(1, 0)], q[(1, 1)]].map(Fourier::from);
        let six = metaclaw_circuit::coupling::coax::coherent_power_consistency(
            &q_vector,
            m,
            &design.drives,
        )?;
        require(
            SymmetricEigen::new(q.clone())
                .eigenvalues
                .iter()
                .all(|v| v.is_finite() && *v >= 0.),
            "bath measured Gram is not PSD; no clipping",
        )?;
        let g = inv.adjoint() * &q * &inv;
        require(
            g.iter().all(|v| v.re.is_finite() && v.im.is_finite()),
            "finite full-complex bath operator",
        )?;
        let residual = (&v.adjoint() * &g * &v - &q).norm();
        require(
            if q.norm() > 0. {
                residual / q.norm() <= 1e-10
            } else {
                residual == 0.
            },
            "bath congruence residual",
        )?;
        let row = |a: &DMatrix<C>| [a[(0, 0)], a[(0, 1)], a[(1, 0)], a[(1, 1)]].map(Fourier::from);
        let resolved = SymmetricEigen::new(g.clone())
            .eigenvalues
            .iter()
            .all(|v| *v > 0.);
        rows.push(json!({"bath":name,"six_power_consistency":six,"native_null_authority":false,
            "resolution":if resolved{"positive; full original floor/condition checks still required"}else{"unresolved zero/rankdef; no source-null authority"},
            "q_w":row(&q),"loss_admittance_s":row(&g),
            "thermal_csd_a2_hz":row(&(&g*C::new(2.*1.380649e-23*temperature,0.))),"temperature_k":temperature}));
        matrices.push(g);
    }
    let total = &matrices[0] + &matrices[1];
    let mut eig = SymmetricEigen::new(total.clone())
        .eigenvalues
        .as_slice()
        .to_vec();
    eig.sort_by(f64::total_cmp);
    let row = |a: &DMatrix<C>| [a[(0, 0)], a[(0, 1)], a[(1, 0)], a[(1, 1)]].map(Fourier::from);
    Ok(
        json!({"baths":rows,"total_loss_admittance_s":row(&total),"total_loss_eigenvalues_s":eig,
        "total_thermal_csd_a2_hz":row(&(&total*C::new(2.*1.380649e-23*temperature,0.))),
        "temperature_k":temperature,"psd_convention":"classical-two-sided-per-Hz","distributed_electrothermal":false,"physical_qualified":false}),
    )
}

/// Fixed gates. Signed weak channels and the complete complex operator are
/// checked independently; matching a strong eigenvalue cannot conceal weak loss.
pub fn compare_operators(
    left_s: [Fourier; 4],
    right_s: [Fourier; 4],
    field_g: [Fourier; 4],
    model_g: [Fourier; 4],
) -> Result<Value> {
    use nalgebra::{DMatrix, linalg::SymmetricEigen};
    let matrix = |v: [Fourier; 4]| DMatrix::from_row_slice(2, 2, &v.map(C::from));
    let ls = matrix(left_s);
    let rs = matrix(right_s);
    let fg = matrix(field_g);
    let mg = matrix(model_g);
    require(
        [&ls, &rs, &fg, &mg]
            .iter()
            .all(|m| m.iter().all(|z| z.re.is_finite() && z.im.is_finite())),
        "finite full complex operators",
    )?;
    let ly =
        metaclaw_circuit::coupling::scattering_to_admittance(&left_s.map(C::from), &[50., 50.])?;
    let ry =
        metaclaw_circuit::coupling::scattering_to_admittance(&right_s.map(C::from), &[50., 50.])?;
    let ly = DMatrix::from_row_slice(2, 2, &ly);
    let ry = DMatrix::from_row_slice(2, 2, &ry);
    let snorm = (&ls - &rs).svd(false, false).singular_values.max();
    let ynorm = (&ly - &ry).svd(false, false).singular_values.max() / 0.02;
    for m in [&fg, &mg] {
        require(
            (m - m.adjoint()).norm() <= 64. * f64::EPSILON * m.norm(),
            "Hermitian loss operators required",
        )?;
    }
    let model = SymmetricEigen::new(mg.clone());
    let mut me = model.eigenvalues.as_slice().to_vec();
    let mut fe = SymmetricEigen::new(fg.clone())
        .eigenvalues
        .as_slice()
        .to_vec();
    me.sort_by(f64::total_cmp);
    fe.sort_by(f64::total_cmp);
    require(
        me.iter().chain(&fe).all(|v| v.is_finite() && *v > 0.),
        "both resolved positive loss eigenchannels required; no clamping",
    )?;
    let weak = (fe[0] - me[0]).abs() / me[0];
    let strong = (fe[1] - me[1]).abs() / me[1];
    let inv = DMatrix::from_diagonal(&model.eigenvalues.map(|v| C::new(1. / v.sqrt(), 0.)));
    let delta = model.eigenvectors.adjoint() * (&fg - &mg) * &model.eigenvectors;
    let whitened = (&inv * delta * &inv)
        .svd(false, false)
        .singular_values
        .max();
    require(
        [snorm, ynorm, weak, strong, whitened]
            .iter()
            .all(|v| v.is_finite()),
        "representable comparison errors",
    )?;
    Ok(
        json!({"s_operator_error":snorm,"complex_y_operator_error":ynorm,"y_characteristic_s":0.02,
        "weak_relative":weak,"strong_relative":strong,"full_loss_whitened_error":whitened,
        "accepted":snorm<=0.001&&ynorm<=0.001&&weak<=0.03&&strong<=0.03&&whitened<=0.03,"physical_qualified":false}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn complex_baths_keep_imaginary_sign_zero_radiation_and_exact_temperature() {
        use metaclaw_circuit::coupling::coax::BalancedLossMeasurements as M;
        let beta = 0.5_f64.sqrt();
        let normal = 1.5;
        let m = M {
            common_w: 0.1,
            differential_w: 0.2,
            real_plus_w: 0.2 / normal,
            real_minus_w: 0.2 / normal,
            imaginary_plus_w: (0.2 - 2. * beta * 0.02) / normal,
            imaginary_minus_w: (0.2 + 2. * beta * 0.02) / normal,
        };
        let mut r = M {
            common_w: 0.,
            differential_w: 0.,
            real_plus_w: 0.,
            real_minus_w: 0.,
            imaginary_plus_w: 0.,
            imaginary_minus_w: 0.,
        };
        let basis = [
            Fourier { re: 1., im: 0. },
            Fourier::default(),
            Fourier::default(),
            Fourier { re: 1., im: 0. },
        ];
        let result = reduce_baths(&m, &r, &basis, 300.15).unwrap();
        assert!(
            (result["total_loss_admittance_s"][1]["im"].as_f64().unwrap() - 0.02).abs() < 1e-15
        );
        assert_eq!(result["baths"][1]["thermal_csd_a2_hz"][0]["re"], 0.);
        assert!(reduce_baths(&m, &r, &basis, 300.).is_err());
        r.real_plus_w = -1e-10;
        assert!(reduce_baths(&m, &r, &basis, 300.15).is_err());
    }
    #[test]
    fn weak_loss_failure_cannot_hide_in_strong_channel_or_equal_scattering() {
        let s = [Fourier::default(); 4];
        let model = [
            Fourier { re: 1e-8, im: 0. },
            Fourier::default(),
            Fourier::default(),
            Fourier { re: 1., im: 0. },
        ];
        let mut field = model;
        field[0].re *= 0.75;
        assert_eq!(
            compare_operators(s, s, field, model).unwrap()["accepted"],
            false
        );
        field[0].re = 0.99e-8;
        assert_eq!(
            compare_operators(s, s, field, model).unwrap()["accepted"],
            true
        );
        field[0].re = 0.;
        assert!(compare_operators(s, s, field, model).is_err());
        field[0].re = f64::NAN;
        assert!(compare_operators(s, s, field, model).is_err());
    }
    #[test]
    fn exact_positive_roster_covers_all_levels_and_signed_holes() {
        for (a, e) in [(1., 8.), (1.5, 8.), (2., 8.), (2., 4.), (2., 6.)] {
            let r = roster(Geometry {
                aperture_scale: a,
                exterior_scale: e,
            })
            .unwrap();
            assert_eq!(r.samples.len(), r.points_m.len());
            assert!(r.points_m.len() < 65536);
            for n in COUNTS {
                assert_eq!(
                    r.groups
                        .iter()
                        .filter(|g| g.count == n && g.kind == "radiation")
                        .count(),
                    12
                );
                let substrate: f64 = r
                    .groups
                    .iter()
                    .filter(|g| g.count == n && g.kind == "substrate_loss")
                    .flat_map(|g| r.samples[g.start..g.end].iter())
                    .map(|v| v.weight[0])
                    .sum();
                let expected = 0.5 * 0.02 * 0.003048 * 0.006096 * 0.000762;
                assert!((substrate - expected).abs() < 4096. * f64::EPSILON * expected);
                for port in 0..2 {
                    let v: f64 = r
                        .groups
                        .iter()
                        .filter(|g| g.count == n && g.kind == "voltage" && g.port == port)
                        .flat_map(|g| r.samples[g.start..g.end].iter())
                        .map(|v| v.weight[2])
                        .sum();
                    assert!((v + 0.000762).abs() < 1e-16);
                }
            }
        }
        assert!(
            roster(Geometry {
                aperture_scale: 1.,
                exterior_scale: 4.
            })
            .is_err()
        );
        assert!(
            roster(Geometry {
                aperture_scale: f64::NAN,
                exterior_scale: 8.
            })
            .is_err()
        );
    }
    #[test]
    fn peak_to_average_poynting_sign_is_exact() {
        let e = [C::new(0., 0.), C::new(2., 0.), C::new(0., 0.)];
        let h = [C::default(), C::default(), C::new(3., 0.)];
        assert_eq!(flux(e, h, [1., 0., 0.]), 3.);
        assert_eq!(flux(e, h, [-1., 0., 0.]), -3.);
        assert_eq!(flux(e, h.map(|v| v * C::i()), [1., 0., 0.]), 0.);
    }
    #[test]
    fn manufactured_complex_fields_verify_units_displacement_and_all_loss_partitions() {
        let geometry = Geometry {
            aperture_scale: 2.,
            exterior_scale: 8.,
        };
        let r = roster(geometry).unwrap();
        let drive = CoherentLossDrive {
            role: "P1_only".into(),
            incident_wave_sqrt_w: [Fourier { re: 1., im: 0. }, Fourier::default()],
            port_powers_w: [1., 0.],
            port_phases_deg: [0., 0.],
        };
        let mut e = vec![[C::default(); 3]; r.points_m.len()];
        let mut h = e.clone();
        let omega = std::f64::consts::TAU * 1e8;
        for n in COUNTS {
            let mut correction = [C::default(); 2];
            for g in r
                .groups
                .iter()
                .filter(|g| g.count == n && g.kind.ends_with("displacement"))
            {
                for k in g.start..g.end {
                    e[k][0] = C::new(0.2, 0.3);
                    let y = if g.kind == "substrate_displacement" {
                        C::new(0.02 / (8.854_187_812_8e-12 * 3.66), omega)
                    } else {
                        C::new(0., omega)
                    };
                    correction[g.port] += y * e[k][0] * r.samples[k].weight[0];
                }
            }
            for g in r.groups.iter().filter(|g| g.count == n) {
                if g.kind == "voltage" && g.port == 0 {
                    for row in &mut e[g.start..g.end] {
                        row[2] = C::new(-10. / 0.000762, 0.);
                    }
                }
                if g.kind == "ampere_total" {
                    let perimeter = r.samples[g.start..g.end]
                        .iter()
                        .map(|s| s.weight.iter().map(|v| v.abs()).sum::<f64>())
                        .sum::<f64>();
                    let current = correction[g.port]
                        + if g.port == 0 {
                            C::new((2_f64 / 50.).sqrt(), 0.)
                        } else {
                            C::default()
                        };
                    for k in g.start..g.end {
                        for a in 0..3 {
                            if r.samples[k].weight[a] != 0. {
                                h[k][a] = current * r.samples[k].weight[a].signum() / perimeter;
                            }
                        }
                    }
                }
                if g.kind == "substrate_loss" {
                    let weight = r.samples[g.start..g.end]
                        .iter()
                        .map(|s| s.weight[0])
                        .sum::<f64>();
                    for row in &mut e[g.start..g.end] {
                        row[2] = C::new((0.3 / weight).sqrt(), 0.);
                    }
                }
                if ["signal_loss", "ground_loss", "radiation"].contains(&g.kind.as_str()) {
                    let area = r
                        .groups
                        .iter()
                        .filter(|other| other.count == n && other.kind == g.kind)
                        .flat_map(|other| r.samples[other.start..other.end].iter())
                        .map(|s| s.weight.iter().map(|v| v.abs()).sum::<f64>())
                        .sum::<f64>();
                    let loss = match g.kind.as_str() {
                        "signal_loss" => 0.1,
                        "ground_loss" => 0.2,
                        _ => 0.4,
                    };
                    for k in g.start..g.end {
                        let axis = r.samples[k].weight.iter().position(|w| *w != 0.).unwrap();
                        e[k][(axis + 1) % 3] = C::new(1., 0.);
                        h[k][(axis + 2) % 3] =
                            C::new(2. * loss / area * r.samples[k].weight[axis].signum(), 0.);
                    }
                }
            }
        }
        let result = integrate(
            geometry,
            1e8,
            &drive,
            &[Fourier::default(); 4],
            (&e, &h),
            [0.1, 0.2, 0.3],
            None,
        )
        .unwrap();
        assert_eq!(result["local_observation_gates_accepted"], true);
        for level in result["levels"].as_array().unwrap() {
            assert!(level["current_error"].as_f64().unwrap() < 1e-12);
            assert!(level["power_closure_residual"].as_f64().unwrap().abs() < 1e-12);
        }
        for g in r.groups.iter().filter(|g| g.kind == "voltage") {
            for v in &mut e[g.start..g.end] {
                v[2] *= std::f64::consts::SQRT_2;
            }
        }
        let bad = integrate(
            geometry,
            1e8,
            &drive,
            &[Fourier::default(); 4],
            (&e, &h),
            [0.1, 0.2, 0.3],
            None,
        )
        .unwrap();
        assert_eq!(bad["local_observation_gates_accepted"], false);
        e[0][0] = C::new(f64::NAN, 0.);
        assert!(
            integrate(
                geometry,
                1e8,
                &drive,
                &[Fourier::default(); 4],
                (&e, &h),
                [0.1, 0.2, 0.3],
                None
            )
            .is_err()
        );
    }
}
