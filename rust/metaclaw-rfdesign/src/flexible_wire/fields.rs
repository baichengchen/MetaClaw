use super::{C, EPSILON_0, Error, FREQUENCY_HZ, MU_0, Result, cancel, mesh::Mesh, numeric::*};
use serde::Serialize;

pub struct Samples {
    pub points: Vec<[f64; 3]>,
    pub current: Vec<[C; 3]>,
    pub weighted_charge: Vec<C>,
}
pub fn current_samples(mesh: &Mesh, coeff: &[C], frequency: f64, order: usize) -> Result<Samples> {
    if coeff.len() + 2 != mesh.nodes_m.len() || coeff.iter().any(|c| !c.finite()) {
        return Err(Error::domain(
            "Wire coefficient vector differs from its basis",
        ));
    }
    if frequency != FREQUENCY_HZ {
        return Err(Error::domain("ideal_wire_v1 is fixed at 2.400 GHz"));
    }
    let (xi, w) = gauss(order)?;
    let mut nodal = vec![C::ZERO];
    nodal.extend_from_slice(coeff);
    nodal.push(C::ZERO);
    let mut out = Samples {
        points: Vec::new(),
        current: Vec::new(),
        weighted_charge: Vec::new(),
    };
    for (i, &length) in mesh.lengths_m.iter().enumerate() {
        let charge =
            -(nodal[i + 1] - nodal[i]) / (C::J * (2. * std::f64::consts::PI * frequency * length));
        for (&u, &weight) in xi.iter().zip(&w) {
            let current = nodal[i] * (1. - u) + nodal[i + 1] * u;
            let scale = length * weight;
            out.points
                .push(point(mesh.nodes_m[i], mesh.nodes_m[i + 1], u));
            out.current
                .push(mesh.tangents[i].map(|t| current * (t * scale)));
            out.weighted_charge.push(charge * scale);
        }
    }
    Ok(out)
}
#[derive(Serialize)]
pub struct Fields {
    pub e_v_per_m: Vec<[C; 3]>,
    pub h_a_per_m: Vec<[C; 3]>,
    pub valid: Vec<bool>,
    pub exclusion_code: Vec<u8>,
}
pub fn evaluate(
    mesh: &Mesh,
    coeff: &[C],
    points: &[[f64; 3]],
    frequency: f64,
    clearance: f64,
    order: usize,
    cancelled: &dyn Fn() -> bool,
) -> Result<Fields> {
    if points.len() > 200000
        || points.iter().flatten().any(|x| !x.is_finite())
        || !clearance.is_finite()
        || clearance < 5.
    {
        return Err(Error::domain(
            "Observation count, coordinates or clearance exceed bounded policy",
        ));
    }
    let samples = current_samples(mesh, coeff, frequency, order)?;
    let omega = 2. * std::f64::consts::PI * frequency;
    let k = omega * (MU_0 * EPSILON_0).sqrt();
    let mut out = Fields {
        e_v_per_m: Vec::with_capacity(points.len()),
        h_a_per_m: Vec::with_capacity(points.len()),
        valid: Vec::with_capacity(points.len()),
        exclusion_code: Vec::with_capacity(points.len()),
    };
    for &p in points {
        cancel(cancelled)?;
        let good = mesh
            .nodes_m
            .windows(2)
            .all(|s| distance_segment(p, s[0], s[1]) > clearance * mesh.radius_m);
        out.valid.push(good);
        out.exclusion_code.push(u8::from(!good));
        if !good {
            out.e_v_per_m.push([C(f64::NAN, f64::NAN); 3]);
            out.h_a_per_m.push([C(f64::NAN, f64::NAN); 3]);
            continue;
        }
        let mut vector = [C::ZERO; 3];
        let mut scalar = [C::ZERO; 3];
        let mut h = [C::ZERO; 3];
        for ((&source, current), charge) in samples
            .points
            .iter()
            .zip(&samples.current)
            .zip(&samples.weighted_charge)
        {
            let d = sub(p, source);
            let r = norm(d);
            let green = C::cis(-k * r) / (4. * std::f64::consts::PI * r);
            let gradient = d.map(|d| green * C(-1. / r, -k) / r * d);
            for j in 0..3 {
                vector[j] = vector[j] + green * current[j];
                scalar[j] = scalar[j] + gradient[j] * (*charge);
            }
            h[0] = h[0] + gradient[1] * current[2] - gradient[2] * current[1];
            h[1] = h[1] + gradient[2] * current[0] - gradient[0] * current[2];
            h[2] = h[2] + gradient[0] * current[1] - gradient[1] * current[0];
        }
        let e = std::array::from_fn(|j| -C::J * (omega * MU_0) * vector[j] - scalar[j] / EPSILON_0);
        if e.iter().chain(&h).any(|x| !x.finite()) {
            return Err(Error::numerical(
                "Nonfinite reconstructed field at valid observation point",
            ));
        }
        out.e_v_per_m.push(e);
        out.h_a_per_m.push(h);
    }
    Ok(out)
}
pub fn far_field(
    mesh: &Mesh,
    coeff: &[C],
    directions: &[[f64; 3]],
    frequency: f64,
    order: usize,
    cancelled: &dyn Fn() -> bool,
) -> Result<Vec<[C; 3]>> {
    if directions.len() > 200000
        || directions
            .iter()
            .any(|v| v.iter().any(|x| !x.is_finite()) || (norm(*v) - 1.).abs() > 1e-12)
    {
        return Err(Error::domain(
            "Far-field directions must be finite unit vectors",
        ));
    }
    let samples = current_samples(mesh, coeff, frequency, order)?;
    let omega = 2. * std::f64::consts::PI * frequency;
    let k = omega * (MU_0 * EPSILON_0).sqrt();
    let mut out = Vec::with_capacity(directions.len());
    for &n in directions {
        cancel(cancelled)?;
        let mut f = [C::ZERO; 3];
        for (source, current) in samples.points.iter().zip(&samples.current) {
            let phase = C::cis(k * dot(n, *source));
            for j in 0..3 {
                f[j] = f[j] + phase * current[j];
            }
        }
        let radial = f[0] * n[0] + f[1] * n[1] + f[2] * n[2];
        let e = std::array::from_fn(|i| {
            -C::J * (omega * MU_0 / (4. * std::f64::consts::PI)) * (f[i] - radial * n[i])
        });
        if e.iter().any(|v| !v.finite()) {
            return Err(Error::numerical("Nonfinite radiated wire field"));
        }
        out.push(e);
    }
    Ok(out)
}
pub fn sphere(n_z: usize, n_phi: usize) -> Result<(Vec<[f64; 3]>, Vec<f64>)> {
    if !(1..=512).contains(&n_phi) {
        return Err(Error::domain("Sphere azimuth count outside bounded policy"));
    }
    let (z, w) = gauss(n_z)?;
    let mut directions = Vec::new();
    let mut weights = Vec::new();
    for (z, w) in z.iter().zip(w) {
        let z = 2. * z - 1.;
        for p in 0..n_phi {
            let phi = p as f64 * 2. * std::f64::consts::PI / n_phi as f64;
            directions.push([
                (1. - z * z).sqrt() * phi.cos(),
                (1. - z * z).sqrt() * phi.sin(),
                z,
            ]);
            weights.push(w * 2. * 2. * std::f64::consts::PI / n_phi as f64);
        }
    }
    Ok((directions, weights))
}
#[derive(Serialize)]
pub struct FarField {
    pub directions: Vec<[f64; 3]>,
    pub solid_angle_weights_sr: Vec<f64>,
    pub electric_far_v: Vec<[C; 3]>,
    pub eta_ohm: f64,
    pub angular_order: usize,
    pub source_quadrature_order: usize,
    pub radiated_power_w: f64,
}
pub struct Radiation {
    pub data: FarField,
    pub angular_refinement_relative_error: f64,
}
pub fn radiation(
    mesh: &Mesh,
    coeff: &[C],
    frequency: f64,
    cancelled: &dyn Fn() -> bool,
) -> Result<Radiation> {
    let eta = (MU_0 / EPSILON_0).sqrt();
    let mut prior = 0.;
    let mut final_data = None;
    for (n_z, n_phi) in [(10, 20), (16, 32)] {
        let (directions, weights) = sphere(n_z, n_phi)?;
        let far = far_field(mesh, coeff, &directions, frequency, 16, cancelled)?;
        let power = far
            .iter()
            .zip(&weights)
            .map(|(e, w)| e.iter().map(|e| e.abs().powi(2)).sum::<f64>() / (2. * eta) * w)
            .sum::<f64>();
        if !power.is_finite() || power <= 0. {
            return Err(Error::numerical("Unresolved positive radiated power"));
        }
        if n_z == 10 {
            prior = power;
        } else {
            final_data = Some(FarField {
                directions,
                solid_angle_weights_sr: weights,
                electric_far_v: far,
                eta_ohm: eta,
                angular_order: 16,
                source_quadrature_order: 16,
                radiated_power_w: power,
            });
        }
    }
    let data = final_data.ok_or_else(|| Error::numerical("Missing final sphere integration"))?;
    let error = (data.radiated_power_w - prior).abs() / data.radiated_power_w;
    Ok(Radiation {
        data,
        angular_refinement_relative_error: error,
    })
}
