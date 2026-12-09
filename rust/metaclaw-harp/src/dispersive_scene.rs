//! Compact electric-edge Debye preparation shared by scene and future board routes.
//! Fields and polarization are in the existing square-root-mass normalization.
use crate::{
    Error,
    dispersive::DebyeMaterial,
    physical::{EPS0, PhysicalMesh, Solid},
};

#[derive(Clone, Debug, PartialEq)]
pub struct PreparedDispersion {
    pub indices: Vec<usize>,
    pub offsets: Vec<usize>,
    pub a: Vec<f64>,
    pub b: Vec<f64>,
    pub inverse_denominator: Vec<f64>,
}

impl PreparedDispersion {
    /// Compile overlap-weighted poles, including interface control volumes.
    /// Conductivity remains in mesh.loss; epsilon in mesh.mass must be epsilon-infinity.
    pub fn from_materials(
        mesh: &PhysicalMesh,
        materials: &[Option<DebyeMaterial>],
        solids: &[Solid],
        dt: f64,
        layers: [[usize; 2]; 3],
    ) -> Result<Self, String> {
        if !dt.is_finite()
            || dt <= 0.
            || (0..3).any(|a| layers[a].iter().any(|&n| n >= mesh.axes[a].len()))
        {
            return Err(
                "dispersive preparation requires a positive clock and valid absorber extents"
                    .into(),
            );
        }
        if solids.iter().any(|s| s.material >= materials.len()) {
            return Err("dispersive solid references an unknown material".into());
        }
        for material in materials.iter().flatten() {
            material.validate()?;
        }
        let mut out = Self {
            indices: Vec::new(),
            offsets: vec![0],
            a: Vec::new(),
            b: Vec::new(),
            inverse_denominator: Vec::new(),
        };
        for i in 0..mesh.layout.count(true) {
            if mesh.pec[i] != 0 {
                continue;
            }
            let control = mesh.control(i, false);
            let volume = (0..3)
                .map(|a| control[2 * a + 1] - control[2 * a])
                .product::<f64>();
            let epsilon = mesh.mass[i] / (EPS0 * volume);
            let start = out.a.len();
            for solid in solids {
                let Some(material) = materials.get(solid.material).and_then(Option::as_ref) else {
                    continue;
                };
                let fraction = (0..3)
                    .map(|a| {
                        (control[2 * a + 1].min(solid.bounds[2 * a + 1])
                            - control[2 * a].max(solid.bounds[2 * a]))
                        .max(0.)
                            / (control[2 * a + 1] - control[2 * a])
                    })
                    .product::<f64>();
                if fraction == 0. {
                    continue;
                }
                for pole in &material.poles {
                    if pole.delta_epsilon == 0. {
                        continue;
                    }
                    let c = pole.coefficients(dt).map_err(str::to_owned)?;
                    out.a.push(c.a);
                    out.b.push(c.b * fraction / epsilon);
                }
            }
            if out.a.len() == start {
                continue;
            }
            // CPML stretches the curl, not the constitutive law. These same
            // polarization equations therefore apply inside its support:
            // ca/cb multiply the already stretched curl, then old P is added.
            out.indices.push(i);
            out.offsets.push(out.a.len());
            out.inverse_denominator
                .push(1. / (1. + dt * mesh.loss[i] / 2. + out.b[start..].iter().sum::<f64>()));
        }
        out.validate(mesh.layout.count(true))
            .map_err(|e| format!("dispersive preparation: {e:?}"))?;
        Ok(out)
    }
    pub fn validate(&self, ne: usize) -> Result<(), Error> {
        if self.offsets.len() != self.indices.len() + 1
            || self.offsets.first() != Some(&0)
            || self.offsets.last() != Some(&self.a.len())
            || self.a.len() != self.b.len()
            || self.inverse_denominator.len() != self.indices.len()
            || self.offsets.windows(2).any(|w| w[0] >= w[1])
        {
            return Err(Error::Shape);
        }
        if self.indices.iter().any(|&i| i >= ne) || self.indices.windows(2).any(|w| w[0] >= w[1]) {
            return Err(Error::InvalidIndex);
        }
        if self.a.iter().any(|v| !v.is_finite() || v.abs() > 1.)
            || self.b.iter().any(|v| !v.is_finite() || *v < 0.)
            || self
                .inverse_denominator
                .iter()
                .any(|v| !v.is_finite() || *v <= 0. || *v > 1.)
        {
            return Err(Error::InvalidCoefficient);
        }
        Ok(())
    }
    /// Native FP32 state cannot carry overflowing pole weights or zeroed inverses.
    pub fn validate_f32(&self, ne: usize) -> Result<(), Error> {
        self.validate(ne)?;
        if self.a.iter().chain(&self.b).any(|&v| !(v as f32).is_finite())
            || self.inverse_denominator.iter().any(|&v| !(v as f32).is_finite() || v as f32 <= 0.) {
            return Err(Error::InvalidCoefficient);
        }
        Ok(())
    }
    pub fn install_f64(&self, ca: &mut [f64], cb: &mut [f64], dt: f64, loss: &[f64]) {
        for (m, &i) in self.indices.iter().enumerate() {
            let sum: f64 = self.b[self.offsets[m]..self.offsets[m + 1]].iter().sum();
            ca[i] = (1. - dt * loss[i] / 2. - sum) * self.inverse_denominator[m];
            cb[i] = dt * self.inverse_denominator[m];
        }
    }
    pub fn install_f32(&self, ca: &mut [f32], cb: &mut [f32], dt: f64, loss: &[f64]) {
        for (m, &i) in self.indices.iter().enumerate() {
            let sum: f64 = self.b[self.offsets[m]..self.offsets[m + 1]].iter().sum();
            ca[i] = ((1. - dt * loss[i] / 2. - sum) * self.inverse_denominator[m]) as f32;
            cb[i] = (dt * self.inverse_denominator[m]) as f32;
        }
    }
    /// Owned coefficient bytes, plus native history and old-E scratch. No dense-grid state.
    pub fn owned_bytes(&self, scalar_bytes: usize) -> usize {
        (self.indices.len() + self.offsets.len()) * core::mem::size_of::<usize>()
            + (2 * self.a.len() + self.indices.len()) * 8
            + (self.a.len() + self.indices.len()) * scalar_bytes
    }
}

/// Runtime state uses the same precision as E. Coefficients are cast once.
pub(crate) struct State32 {
    pub prepared: PreparedDispersion,
    a: Vec<f32>,
    b: Vec<f32>,
    inverse: Vec<f32>,
    p: Vec<f32>,
    old: Vec<f32>,
}
impl State32 {
    pub fn new(p: &PreparedDispersion) -> Self {
        Self {
            prepared: p.clone(),
            a: p.a.iter().map(|&v| v as f32).collect(),
            b: p.b.iter().map(|&v| v as f32).collect(),
            inverse: p.inverse_denominator.iter().map(|&v| v as f32).collect(),
            p: vec![0.; p.a.len()],
            old: vec![0.; p.indices.len()],
        }
    }
    pub fn capture(&mut self, e: &[f32]) {
        for (m, &i) in self.prepared.indices.iter().enumerate() {
            self.old[m] = e[i];
        }
    }
    pub fn correct(&self, e: &mut [f32]) {
        for (m, &i) in self.prepared.indices.iter().enumerate() {
            let mut sum = 0.;
            for q in self.prepared.offsets[m]..self.prepared.offsets[m + 1] {
                sum += (1. - self.a[q]) * self.p[q];
            }
            e[i] += self.inverse[m] * sum;
        }
    }
    pub fn advance(&mut self, e: &[f32]) {
        for (m, &i) in self.prepared.indices.iter().enumerate() {
            for q in self.prepared.offsets[m]..self.prepared.offsets[m + 1] {
                self.p[q] = self.a[q] * self.p[q] + self.b[q] * (e[i] + self.old[m]);
            }
        }
    }
    pub fn reset(&mut self) {
        self.p.fill(0.);
        self.old.fill(0.);
    }
    pub fn is_finite(&self) -> bool {
        self.p.iter().chain(&self.old).all(|v| v.is_finite())
    }
    /// Positive Debye storage in the same energy normalization as 0.5*E^2.
    pub fn stored_energy(&self) -> f64 {
        self.p.iter().enumerate().filter_map(|(q, &p)| {
            let b = self.prepared.b[q];
            (b > 0.).then(|| 0.5 * f64::from(p).powi(2) * (1. - self.prepared.a[q]) / (2. * b))
        }).sum()
    }
}
pub(crate) struct State64 {
    pub prepared: PreparedDispersion,
    p: Vec<f64>,
    old: Vec<f64>,
}
impl State64 {
    pub fn new(p: &PreparedDispersion) -> Self {
        Self {
            prepared: p.clone(),
            p: vec![0.; p.a.len()],
            old: vec![0.; p.indices.len()],
        }
    }
    pub fn capture(&mut self, e: &[f64]) {
        for (m, &i) in self.prepared.indices.iter().enumerate() {
            self.old[m] = e[i];
        }
    }
    pub fn correct(&self, e: &mut [f64]) {
        for (m, &i) in self.prepared.indices.iter().enumerate() {
            let mut sum = 0.;
            for q in self.prepared.offsets[m]..self.prepared.offsets[m + 1] {
                sum += (1. - self.prepared.a[q]) * self.p[q];
            }
            e[i] += self.prepared.inverse_denominator[m] * sum;
        }
    }
    pub fn advance(&mut self, e: &[f64]) {
        for (m, &i) in self.prepared.indices.iter().enumerate() {
            for q in self.prepared.offsets[m]..self.prepared.offsets[m + 1] {
                self.p[q] =
                    self.prepared.a[q] * self.p[q] + self.prepared.b[q] * (e[i] + self.old[m]);
            }
        }
    }
    pub fn reset(&mut self) {
        self.p.fill(0.);
        self.old.fill(0.);
    }
    pub fn is_finite(&self) -> bool {
        self.p.iter().chain(&self.old).all(|v| v.is_finite())
    }
    /// Positive Debye storage in the same energy normalization as 0.5*E^2.
    pub fn stored_energy(&self) -> f64 {
        self.p.iter().enumerate().filter_map(|(q, &p)| {
            let b = self.prepared.b[q];
            (b > 0.).then(|| 0.5 * p.powi(2) * (1. - self.prepared.a[q]) / (2. * b))
        }).sum()
    }
}
