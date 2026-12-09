//! Optional saved far-field self-consistency, never independent authentication.
use super::*;
use std::f64::consts::PI;
fn keys(v: &Value, names: &[&str]) -> Result<()> {
    require(
        v.as_object()
            .is_some_and(|m| m.len() == names.len() && names.iter().all(|k| m.contains_key(*k))),
        "Saved far-field fields differ",
    )
}
pub fn admit(frame: &Value) -> Result<()> {
    let Some(f) = frame.get("far_field") else {
        return Ok(());
    };
    keys(
        f,
        &[
            "schema",
            "identity",
            "conventions",
            "quadrature",
            "arrays",
            "eta_ohm",
            "radiated_power_w",
            "source_quadrature_order",
            "current_coherence",
        ],
    )?;
    require(
        f["schema"] == "metaclaw.flexible-far-field/1",
        "Invalid far-field schema",
    )?;
    let mut identity = serde_json::Map::new();
    for k in [
        "run_id",
        "solution_id",
        "geometry_solution_id",
        "field_solution_id",
        "backend_id",
        "model_id",
        "state_index",
        "curvature_m_inv",
    ] {
        identity.insert(k.into(), frame[k].clone());
    }
    identity.insert(
        "frequency_hz".into(),
        frame["project"]["frequency_hz"].clone(),
    );
    identity.insert(
        "current_basis_kind".into(),
        frame["current_basis"]["kind"].clone(),
    );
    identity.insert(
        "coefficient_count".into(),
        frame["current_basis"]["coefficient_count"].clone(),
    );
    let convention = json!({"phasor":"exp(+j*omega*t);peak","radial_dependence":"E(r*n)=exp(-j*k*r)*F_E(n)/r+O(r^-2)","coordinate_frame":"world_cartesian_xyz","phase_origin_m":[0,0,0],"exterior":"homogeneous_free_space","incident_power_w":1,"incident_phase_rad":0,"complex_layout":"interleaved_real_imag_little_endian_float64","direction_order":"ascending_gauss_legendre_z_then_uniform_phi_from_zero"});
    require(
        same_data(&f["identity"], &Value::Object(identity))
            && same_data(&f["conventions"], &convention),
        "Far-field physical identity or conventions differ",
    )?;
    let q = &f["quadrature"];
    keys(q, &["kind", "z_order", "phi_count", "point_count"])?;
    let order = integer(&q["z_order"], 64)?;
    let n = integer(&q["point_count"], 8192)?;
    require(
        q["kind"] == "gauss_legendre_z_uniform_phi"
            && order >= 2
            && integer(&q["phi_count"], 128)? == 2 * order
            && n == 2 * order * order
            && integer(&f["source_quadrature_order"], 64)? >= 1,
        "Far-field quadrature exceeds bounded policy",
    )?;
    let eta = number(&f["eta_ohm"])?;
    require(
        (eta - 376.730313668).abs() <= 1e-6,
        "Far-field free-space impedance differs",
    )?;
    let names = [
        "directions",
        "solid_angle_weights",
        "electric_far_amplitude",
        "magnetic_far_amplitude",
        "radiation_intensity",
    ];
    keys(&f["arrays"], &names)?;
    let mut arrays = Vec::new();
    for (name, units, layout, width) in [
        (names[0], "1", "real_xyz", 3),
        (names[1], "sr", "real_scalar", 1),
        (names[2], "V", "complex_xyz", 6),
        (names[3], "A", "complex_xyz", 6),
        (names[4], "W/sr", "real_scalar", 1),
    ] {
        let a = &f["arrays"][name];
        keys(a, &["units", "layout", "byte_length", "values"])?;
        keys(&a["values"], &["dtype", "shape", "data_base64"])?;
        require(
            a["units"] == units
                && a["layout"] == layout
                && integer(&a["byte_length"], 8192 * 6 * 8)? == n * width * 8,
            "Far-field array units or length differ",
        )?;
        let shape = if width == 6 {
            vec![n, 3, 2]
        } else if width == 3 {
            vec![n, 3]
        } else {
            vec![n]
        };
        arrays.push(floats(&a["values"], Some(&shape), true)?);
    }
    let d = &arrays[0];
    let w = &arrays[1];
    let e = &arrays[2];
    let h = &arrays[3];
    let u = &arrays[4];
    require(
        w.iter().all(|x| *x > 0.) && (w.iter().sum::<f64>() - 4. * PI).abs() <= 1e-10,
        "Far-field weights do not integrate complete sphere",
    )?;
    let mut last_z = -2.;
    for row in 0..order {
        let z = d[3 * row * 2 * order + 2];
        require(
            z > -1. && z < 1. && z > last_z,
            "Invalid ordered spherical nodes",
        )?;
        last_z = z;
        let mut p0 = 1.;
        let mut p1 = z;
        for degree in 2..=order {
            let next =
                ((2 * degree - 1) as f64 * z * p1 - (degree - 1) as f64 * p0) / degree as f64;
            p0 = p1;
            p1 = next;
        }
        let derivative = order as f64 * (z * p1 - p0) / (z * z - 1.);
        let weight = 2. / ((1. - z * z) * derivative * derivative) * PI / order as f64;
        require(p1.abs() <= 1e-10, "Spherical nodes differ from Gauss order")?;
        let r = (1. - z * z).sqrt();
        for phi in 0..2 * order {
            let i = row * 2 * order + phi;
            let angle = PI * phi as f64 / order as f64;
            let expected = [r * angle.cos(), r * angle.sin(), z];
            require(
                (0..3).all(|k| (d[3 * i + k] - expected[k]).abs() <= 1e-10)
                    && (w[i] - weight).abs() <= 1e-10,
                "Far-field directions or weights differ from quadrature",
            )?;
        }
    }
    let mut power = 0.;
    for i in 0..n {
        let norm = e[6 * i..6 * i + 6].iter().map(|x| x * x).sum::<f64>();
        require(norm.is_finite(), "Far-field norm overflow")?;
        let mut transverse = 0.;
        let mut magnetic_error = 0.;
        let mut magnetic_norm = 0.;
        for part in 0..2 {
            let mut dot = 0.;
            for axis in 0..3 {
                dot += d[3 * i + axis] * e[6 * i + 2 * axis + part];
                let b = (axis + 1) % 3;
                let c = (axis + 2) % 3;
                let expected = (d[3 * i + b] * e[6 * i + 2 * c + part]
                    - d[3 * i + c] * e[6 * i + 2 * b + part])
                    / eta;
                magnetic_error += (h[6 * i + 2 * axis + part] - expected).powi(2);
                magnetic_norm += expected * expected;
            }
            transverse += dot * dot;
        }
        require(
            transverse.sqrt() <= 1e-10 * norm.sqrt().max(1e-20)
                && magnetic_error <= 1e-20 * magnetic_norm.max(1e-40),
            "Far-field transverse or outgoing magnetic relation fails",
        )?;
        let intensity = norm / (2. * eta);
        require(
            u[i] >= 0. && (u[i] - intensity).abs() <= 1e-10 * intensity.max(1e-20),
            "Far radiation intensity differs from peak vector amplitude",
        )?;
        power += w[i] * u[i];
    }
    for v in [&f["radiated_power_w"], &frame["port"]["radiated_power_w"]] {
        let expected = number(v)?;
        require(
            power.is_finite()
                && expected > 0.
                && (power - expected).abs() <= 1e-8 * power.max(expected),
            "Far-field power differs from solved integral",
        )?;
    }
    let c = &f["current_coherence"];
    keys(
        c,
        &[
            "method",
            "sample_indices",
            "electric_relative_error",
            "magnetic_relative_error",
            "independent_reference_comparison",
        ],
    )?;
    let count = n.min(17);
    let samples: Vec<usize> = (0..count).map(|i| i * (n - 1) / (count - 1)).collect();
    require(
        c["method"] == "saved_current_far_field_reconstruction"
            && c["sample_indices"] == json!(samples)
            && c["independent_reference_comparison"] == false,
        "Far-field bounded current check missing",
    )?;
    for key in ["electric_relative_error", "magnetic_relative_error"] {
        require(
            (0.0..=1e-8).contains(&number(&c[key])?),
            "Far-field current reconstruction failed",
        )?;
    }
    Ok(())
}
