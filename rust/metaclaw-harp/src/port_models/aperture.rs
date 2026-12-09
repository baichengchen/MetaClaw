//! Analytic finite-aperture current projection onto Cartesian Yee edge fields
//! (`aperture_ports`). A component's electric interpolant is constant along
//! its primal edge and linear transversely; it is integrated against a
//! normalized, separable, truncated Gaussian current density.
use super::{
    PortError, Result, fail,
    numeric::{argmin_abs, erf, erfc, pairwise_sum, sequential_dot},
};
use crate::Error;
use serde_json::{Value, json};

#[derive(Clone, Debug, PartialEq)]
pub struct GaussianAperturePort {
    pub name: String,
    pub axis: usize,
    pub aperture_bounds_m: [[f64; 2]; 2],
    pub center_m: [f64; 2],
    pub sigma_m: [f64; 2],
    pub path_bounds_m: [f64; 2],
    pub orientation: i32,
}

impl GaussianAperturePort {
    /// `GaussianAperturePort(...)` with its `__post_init__` admission.
    pub fn new(
        name: impl Into<String>,
        axis: usize,
        aperture_bounds_m: [[f64; 2]; 2],
        center_m: [f64; 2],
        sigma_m: [f64; 2],
        path_bounds_m: [f64; 2],
        orientation: i32,
    ) -> Result<Self> {
        if axis > 2 || (orientation != -1 && orientation != 1) {
            return fail(
                Error::InvalidGrid,
                "Cartesian port axis and signed orientation required",
            );
        }
        let finite = aperture_bounds_m
            .iter()
            .flatten()
            .chain(&center_m)
            .chain(&sigma_m)
            .chain(&path_bounds_m)
            .all(|x| x.is_finite());
        if !finite
            || aperture_bounds_m.iter().any(|b| b[1] <= b[0])
            || path_bounds_m[1] <= path_bounds_m[0]
            || sigma_m.iter().any(|s| *s <= 0.)
            || (0..2).any(|j| {
                center_m[j] <= aperture_bounds_m[j][0] || center_m[j] >= aperture_bounds_m[j][1]
            })
        {
            return fail(
                Error::InvalidCoefficient,
                "finite ordered aperture/path, positive widths and an interior Gaussian center required",
            );
        }
        Ok(Self {
            name: name.into(),
            axis,
            aperture_bounds_m,
            center_m,
            sigma_m,
            path_bounds_m,
            orientation,
        })
    }

    /// Read a port from its record form (`name`, `axis`, ... `orientation`).
    pub fn from_value(value: &Value) -> Result<Self> {
        let shape = || {
            PortError::new(
                Error::Shape,
                "two transverse aperture coordinates and one longitudinal path required",
            )
        };
        let pair = |v: Option<&Value>| super::number_array::<2>(v).ok_or_else(shape);
        let bounds = value
            .get("aperture_bounds_m")
            .and_then(Value::as_array)
            .filter(|b| b.len() == 2)
            .ok_or_else(shape)?;
        let axis = value.get("axis").and_then(Value::as_u64).ok_or_else(|| {
            PortError::new(
                Error::InvalidGrid,
                "Cartesian port axis and signed orientation required",
            )
        })?;
        let orientation = match value.get("orientation") {
            None => -1,
            Some(v) => v.as_i64().ok_or_else(|| {
                PortError::new(
                    Error::InvalidGrid,
                    "Cartesian port axis and signed orientation required",
                )
            })?,
        };
        Self::new(
            value
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or_default(),
            usize::try_from(axis).unwrap_or(usize::MAX),
            [pair(bounds.first())?, pair(bounds.get(1))?],
            pair(value.get("center_m"))?,
            pair(value.get("sigma_m"))?,
            pair(value.get("path_bounds_m"))?,
            i32::try_from(orientation).unwrap_or(0),
        )
    }

    fn record(&self) -> serde_json::Map<String, Value> {
        let value = json!({
            "name": self.name,
            "axis": self.axis,
            "orientation": self.orientation,
            "aperture_bounds_m": self.aperture_bounds_m,
            "center_m": self.center_m,
            "sigma_m": self.sigma_m,
            "path_bounds_m": self.path_bounds_m,
        });
        match value {
            Value::Object(map) => map,
            _ => unreachable!(),
        }
    }

    /// The constructor fields as a JSON object.
    pub fn to_value(&self) -> Value {
        Value::Object(self.record())
    }
}

/// `_moments`: integrals of the Gaussian and of (x-center)*Gaussian over
/// `[a, b]`, with complementary error functions in the tails.
pub fn moments(a: f64, b: f64, center: f64, sigma: f64) -> (f64, f64) {
    let scale = sigma * 2f64.sqrt();
    let lo = (a - center) / scale;
    let hi = (b - center) / scale;
    let mut mass = if lo >= 0. {
        erfc(lo) - erfc(hi)
    } else if hi <= 0. {
        erfc(-hi) - erfc(-lo)
    } else {
        erf(hi) - erf(lo)
    };
    mass *= sigma * (core::f64::consts::PI / 2.).sqrt();
    let first_centered = sigma * sigma * ((-lo * lo).exp() - (-hi * hi).exp());
    (mass, first_centered)
}

/// `gaussian_hat_integrals`: exact normalized integral of each nodal hat
/// over one finite aperture.
pub fn gaussian_hat_integrals(
    nodes: &[f64],
    bounds: [f64; 2],
    center: f64,
    sigma: f64,
) -> Result<Vec<f64>> {
    let n = nodes.len();
    if n < 3
        || nodes.iter().any(|x| !x.is_finite())
        || nodes.windows(2).any(|w| w[1] - w[0] <= 0.)
        || !bounds
            .iter()
            .chain([&center, &sigma])
            .all(|x| x.is_finite())
        || sigma <= 0.
        || !(nodes[0] <= bounds[0]
            && bounds[0] < center
            && center < bounds[1]
            && bounds[1] <= nodes[n - 1])
    {
        return fail(
            Error::InvalidGrid,
            "admitted finite Gaussian aperture and strictly increasing nodes required",
        );
    }
    let normalization = moments(bounds[0], bounds[1], center, sigma).0;
    if normalization <= 0. {
        return fail(
            Error::InvalidCoefficient,
            "Gaussian normalization is numerically singular",
        );
    }
    let mut integrals = vec![0.; n];
    for i in 0..n {
        let node = nodes[i];
        if i > 0 {
            let (a, b) = (bounds[0].max(nodes[i - 1]), bounds[1].min(node));
            if b > a {
                let (mass, moment) = moments(a, b, center, sigma);
                integrals[i] += ((center - nodes[i - 1]) * mass + moment) / (node - nodes[i - 1]);
            }
        }
        if i + 1 < n {
            let (a, b) = (bounds[0].max(node), bounds[1].min(nodes[i + 1]));
            if b > a {
                let (mass, moment) = moments(a, b, center, sigma);
                integrals[i] += ((nodes[i + 1] - center) * mass - moment) / (nodes[i + 1] - node);
            }
        }
    }
    let mut weights: Vec<f64> = integrals.iter().map(|x| x / normalization).collect();
    let minimum = weights.iter().copied().fold(f64::INFINITY, f64::min);
    if minimum < -1e-14 || (pairwise_sum(&weights) - 1.).abs() > 1e-11 {
        return fail(
            Error::InvalidCoefficient,
            "analytic aperture projection lost positivity or partition of unity",
        );
    }
    // Only tiny analytic integration cancellation is removed; no field is clipped.
    for w in &mut weights {
        if *w < 0. {
            *w = 0.;
        }
    }
    Ok(weights)
}

/// The `YeeMesh` facts the projection reads.
#[derive(Clone, Copy, Debug)]
pub struct ApertureMesh<'a> {
    /// `mesh.boundary == "pec"`.
    pub closed_pec: bool,
    pub axes: [&'a [f64]; 3],
    /// Cartesian component of every electric state.
    pub components: &'a [u8],
    /// Edge-centre coordinates of every electric state.
    pub coordinates: &'a [[f64; 3]],
    /// Electric energy mass of every electric state.
    pub mass: &'a [f64],
}

/// Projected patterns `(ne, ports)` row-major and the reference receipt.
#[derive(Clone, Debug, PartialEq)]
pub struct ApertureProjection {
    pub patterns: Vec<f64>,
    pub port_count: usize,
    pub metadata: Value,
}

/// `project_aperture_ports(mesh, ports)`.
pub fn project_aperture_ports(
    mesh: &ApertureMesh<'_>,
    ports: &[GaussianAperturePort],
) -> Result<ApertureProjection> {
    if !mesh.closed_pec {
        return fail(
            Error::InvalidGrid,
            "finite-aperture projection currently admits a closed Cartesian PEC mesh",
        );
    }
    if ports.is_empty() || ports.len() > 16 {
        return fail(Error::Shape, "one to sixteen finite apertures required");
    }
    let ne = mesh.components.len();
    if mesh.coordinates.len() != ne || mesh.mass.len() != ne {
        return fail(
            Error::Shape,
            "aperture mesh arrays do not share one electric length",
        );
    }
    let count = ports.len();
    let mut patterns = vec![0.; ne * count];
    let mut records = Vec::with_capacity(count);
    for (column, port) in ports.iter().enumerate() {
        let transverse: Vec<usize> = (0..3).filter(|&a| a != port.axis).collect();
        let mut hats = Vec::with_capacity(2);
        for (j, &axis) in transverse.iter().enumerate() {
            let nodes = mesh.axes[axis];
            let bounds = port.aperture_bounds_m[j];
            if nodes.len() < 3 || bounds[0] < nodes[1] || bounds[1] > nodes[nodes.len() - 2] {
                return fail(
                    Error::InvalidGrid,
                    "aperture is too close to an excluded tangential PEC wall support",
                );
            }
            hats.push(gaussian_hat_integrals(
                nodes,
                bounds,
                port.center_m[j],
                port.sigma_m[j],
            )?);
        }
        let longitudinal = mesh.axes[port.axis];
        let path = port.path_bounds_m;
        if path[0] < longitudinal[0] || path[1] > longitudinal[longitudinal.len() - 1] {
            return fail(Error::InvalidGrid, "terminal path leaves the mesh");
        }
        let edge_lengths: Vec<f64> = longitudinal
            .windows(2)
            .map(|w| 0f64.max(w[1].min(path[1]) - w[0].max(path[0])))
            .collect();
        let centers: Vec<f64> = longitudinal
            .windows(2)
            .map(|w| 0.5 * (w[0] + w[1]))
            .collect();
        let orientation = f64::from(port.orientation);
        let mut products = Vec::new();
        for i in (0..ne).filter(|&i| usize::from(mesh.components[i]) == port.axis) {
            let xyz = mesh.coordinates[i];
            let m0 = argmin_abs(mesh.axes[transverse[0]], xyz[transverse[0]]);
            let m1 = argmin_abs(mesh.axes[transverse[1]], xyz[transverse[1]]);
            let zi = argmin_abs(&centers, xyz[port.axis]);
            let weight = hats[0][m0] * hats[1][m1];
            let root = mesh.mass[i].sqrt();
            let value = orientation * edge_lengths[zi] * weight / root;
            patterns[i * count + column] = value;
            products.push(value * root);
        }
        let measured_length = pairwise_sum(&products) / orientation;
        let expected_length = path[1] - path[0];
        if (measured_length / expected_length - 1.).abs() > 1e-11 {
            return fail(
                Error::InvalidCoefficient,
                "physical path/current normalization was lost",
            );
        }
        let mut record = port.record();
        record.insert(
            "projected_electric_dofs".into(),
            json!(
                (0..ne)
                    .filter(|&i| patterns[i * count + column] != 0.)
                    .count()
            ),
        );
        record.insert("path_integral_m".into(), json!(measured_length));
        record.insert(
            "transverse_partition".into(),
            json!(hats.iter().map(|h| pairwise_sum(h)).collect::<Vec<_>>()),
        );
        // `h @ axes` is a BLAS dot product; agreement is to rounding.
        record.insert(
            "transverse_linear_moments_m".into(),
            json!(
                hats.iter()
                    .zip(&transverse)
                    .map(|(h, &a)| sequential_dot(h, mesh.axes[a]))
                    .collect::<Vec<_>>()
            ),
        );
        record.insert(
            "transverse_normalization_m".into(),
            json!(
                (0..2)
                    .map(|j| moments(
                        port.aperture_bounds_m[j][0],
                        port.aperture_bounds_m[j][1],
                        port.center_m[j],
                        port.sigma_m[j]
                    )
                    .0)
                    .collect::<Vec<_>>()
            ),
        );
        records.push(Value::Object(record));
    }
    Ok(ApertureProjection {
        patterns,
        port_count: count,
        metadata: json!({
            "schema": "metahz.harp-aperture-projection/1",
            "method": "analytic Gaussian integration against tensor transverse nodal hats and longitudinal edge overlap",
            "power_conjugate_voltage": "patterns.T @ electric_energy_state",
            "fixed_continuous_aperture": true,
            "renormalized_sample_weights": false,
            "basis_scope": "mass-lumped Cartesian edge-field interpolant; not admitted physical RFIC contacts",
            "ports": records,
        }),
    })
}

/// `ports_from_case(config)`: one z-directed port per `source.x_centers_mm`.
pub fn ports_from_case(config: &Value) -> Result<Vec<GaussianAperturePort>> {
    let missing = || PortError::new(Error::Shape, "aperture source configuration is incomplete");
    let source = config.get("source").ok_or_else(missing)?;
    let number = |key: &str| source.get(key).and_then(Value::as_f64).ok_or_else(missing);
    let pair = |key: &str| super::number_array::<2>(source.get(key)).ok_or_else(missing);
    let half_width = number("patch_half_width_mm")?;
    let y = pair("y_bounds_mm")?;
    let path = pair("path_z_mm")?;
    let (x_sigma, y_sigma) = (number("x_sigma_mm")?, number("y_sigma_mm")?);
    let centers = source
        .get("x_centers_mm")
        .and_then(Value::as_array)
        .ok_or_else(missing)?;
    centers
        .iter()
        .enumerate()
        .map(|(j, center)| {
            let center = center.as_f64().ok_or_else(missing)?;
            GaussianAperturePort::new(
                format!("port_{j}"),
                2,
                [
                    [1e-3 * (center - half_width), 1e-3 * (center + half_width)],
                    [1e-3 * y[0], 1e-3 * y[1]],
                ],
                [center * 1e-3, 0.5e-3 * (y[0] + y[1])],
                [x_sigma * 1e-3, y_sigma * 1e-3],
                [1e-3 * path[0], 1e-3 * path[1]],
                -1,
            )
        })
        .collect()
}
