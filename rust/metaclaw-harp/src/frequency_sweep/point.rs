//! Exact discrete-frequency point preparation for the opt-in CUDA polisher.
//! The native harmonic executor remains the only coefficient implementation.
use crate::copper_edit::{
    C64, EditError,
    harmonic::{HarmonicExecutor, HarmonicMode},
    operator::{LEGACY, OperatorContext},
    scene_context::{compiled_mesh, port_mode},
    sparse::Csr,
};
use crate::scene::float64::PreparedScene64;
use serde_json::{Value, json};

/// Two sparse curls, never an assembled curl-curl matrix. Owns immutable
/// frequency coefficients; reuse this object for every excitation at a point.
#[derive(Clone, Debug)]
pub struct PreparedPoint {
    pub frequency_hz: f64,
    pub omega: f64,
    pub cosine: f64,
    pub free: Vec<usize>,
    pub rhs: Vec<C64>,
    native_dimension: usize,
    pub ch: Csr<C64>,
    pub ce: Csr<C64>,
    pub local: Vec<C64>,
    pub inverse_diagonal: Vec<C64>,
    pub port: Vec<f64>,
    pub port_factor: C64,
}
impl PreparedPoint {
    /// Bind the same coefficient arrays consumed by the FP64 transient.
    pub fn scene_context(
        case: &Value,
        prepared: &PreparedScene64,
    ) -> Result<OperatorContext, EditError> {
        let scene = &case["scene"];
        let ports = scene["ports"]
            .as_array()
            .filter(|p| p.len() == 1)
            .ok_or_else(|| {
                EditError::value("Frequency sweep supports exactly one lumped resistive port.")
            })?;
        if ports[0]["type"] != "lumped" || ports[0]["reference_ohm"].as_f64() != Some(50.0) {
            return Err(EditError::value(
                "Frequency sweep supports exactly one lumped resistive port.",
            ));
        }
        if prepared.distributed.is_some() {
            return Err(EditError::value(
                "Frequency sweep does not support the distributed_edges port.",
            ));
        }
        if prepared.copper.is_some()
            || scene["conductors"].as_array().is_some_and(|a| {
                a.iter()
                    .any(|c| c["constitutive_model"] == "finite_conductivity")
            })
        {
            return Err(EditError::value(
                "Frequency polish does not support finite_conductor.",
            ));
        }
        if prepared.dispersive.is_some() {
            return Err(EditError::value(
                "Frequency polish does not support dispersive materials.",
            ));
        }
        if !prepared.lumped_elements.is_empty() {
            return Err(EditError::value(
                "Frequency polish does not support lumped elements.",
            ));
        }
        if scene.get("symmetry").is_some()
            || scene["boundary"]["faces"]
                .as_object()
                .is_some_and(|faces| faces.values().any(|face| face == "pmc"))
        {
            return Err(EditError::value(
                "Frequency polish does not support symmetry planes or magnetic walls.",
            ));
        }
        if !case["settings"]["thin_conductor_edges"].is_null() {
            return Err(EditError::value(
                "Frequency polish does not support thin_edges.",
            ));
        }
        if let Some(materials) = scene["materials"].as_array() {
            if materials
                .iter()
                .any(|m| m["loss"]["kind"] == "loss_tangent")
            {
                return Err(EditError::value(
                    "Frequency polish does not support loss tangent materials.",
                ));
            }
            if materials
                .iter()
                .any(|m| !m["epsilon_r_diagonal"].is_null() || !m["mu_r_diagonal"].is_null())
            {
                return Err(EditError::value(
                    "Frequency polish supports isotropic materials only.",
                ));
            }
        }
        if port_mode(scene, prepared, &[])
            .map_err(EditError::value)?
            .is_some()
            || ports[0]["representation"].as_str().unwrap_or(LEGACY) != LEGACY
        {
            return Err(EditError::value(
                "Frequency polish supports only the rank-one lumped port.",
            ));
        }
        Ok(OperatorContext {
            case: case.clone(),
            mesh: compiled_mesh(prepared),
            dt: prepared.dt,
            frequency: prepared.frequencies.first().copied().unwrap_or_default(),
            profiles: prepared.profiles.clone(),
            g: prepared.g.clone(),
            port_mode: None,
            copper_surface: None,
            distributed_port: None,
            cpml: Value::Null,
            source: "prepared FP64 Direct".into(),
            material_law: json!({"kind":"native_conductivity"}),
            surface: None,
            field_plan: None,
            timings: Default::default(),
        })
    }
    pub fn from_context(
        context: &OperatorContext,
        frequency_hz: f64,
        max_states: usize,
    ) -> Result<Self, EditError> {
        if context.mesh.ne().saturating_add(context.mesh.nh()) > 40_000_000 {
            return Err(EditError::value(
                "Frequency polish exceeds the admitted 40000000 E/H states.",
            ));
        }
        if context.distributed_port.is_some() {
            return Err(EditError::value(
                "Frequency sweep does not support the distributed_edges port.",
            ));
        }
        if context.port_mode.is_some() || context.declared_representation() != LEGACY {
            return Err(EditError::value(
                "Frequency polish supports only the rank-one lumped port.",
            ));
        }
        if context.copper_surface.is_some() {
            return Err(EditError::value(
                "Frequency polish does not support finite_conductor.",
            ));
        }
        context.mesh.validate()?;
        if context.g.len() != context.mesh.port_indices.len()
            || context.g.is_empty()
            || context.g.iter().any(|v| !v.is_finite())
            || context
                .mesh
                .port_indices
                .iter()
                .any(|&i| context.mesh.pec[i] != 0)
        {
            return Err(EditError::value(
                "Frequency polish requires a valid free rank-one port.",
            ));
        }
        let executor = HarmonicExecutor::from_context_bounded(context, max_states.min(40_000_000))?;
        let mut point = Self::from_executor(&executor, frequency_hz)?;
        point.free = context
            .mesh
            .pec
            .iter()
            .enumerate()
            .filter_map(|(i, &p)| (p == 0).then_some(i))
            .collect();
        point.native_dimension = context.mesh.ne();
        Ok(point)
    }
    pub fn from_executor(
        executor: &HarmonicExecutor,
        frequency_hz: f64,
    ) -> Result<Self, EditError> {
        if executor.mode != HarmonicMode::Discrete {
            return Err(EditError::value(
                "Frequency polish requires the native discrete-time operator.",
            ));
        }
        if executor.ports > 1 {
            return Err(EditError::value(
                "Frequency polish currently supports at most one resistive port.",
            ));
        }
        if !frequency_hz.is_finite() || frequency_hz <= 0. {
            return Err(EditError::value(
                "Frequency polish requires a finite positive frequency.",
            ));
        }
        let omega = core::f64::consts::TAU * frequency_hz;
        let (_, cosine) = executor.symbols(omega)?;
        let pencil = executor.pencil(omega)?;
        let diagonal = pencil.diagonal();
        if diagonal
            .iter()
            .any(|z| !z.re.is_finite() || !z.im.is_finite() || z.norm() == 0.)
        {
            return Err(EditError::value(
                "Frequency polish has a nonfinite or singular Jacobi diagonal.",
            ));
        }
        let port = if executor.ports == 0 {
            vec![0.; executor.dimension]
        } else {
            executor.g.clone()
        };
        let port_factor = if executor.ports == 0 {
            C64::new(0., 0.)
        } else {
            pencil.port_factor / executor.resistances[0]
        };
        Ok(Self {
            frequency_hz,
            omega,
            cosine,
            free: (0..executor.dimension).collect(),
            rhs: if executor.ports == 1 {
                executor.source(omega, None)?
            } else {
                Vec::new()
            },
            native_dimension: executor.dimension,
            ch: pencil.ch,
            ce: pencil.ce,
            local: pencil.local,
            inverse_diagonal: diagonal.iter().map(|z| C64::new(1., 0.) / z).collect(),
            port,
            port_factor,
        })
    }
    pub fn dimension(&self) -> usize {
        self.local.len()
    }
    pub fn reduced_from_native(&self, native: &[C64], source: C64) -> Result<Vec<C64>, EditError> {
        if native.len() != self.native_dimension
            || !source.re.is_finite()
            || !source.im.is_finite()
            || source.norm() == 0.0
        {
            return Err(EditError::value(
                "Frequency polish needs a complete native DFT with nonzero incident source.",
            ));
        }
        let reduced: Vec<_> = self.free.iter().map(|&i| native[i] / source).collect();
        if reduced
            .iter()
            .any(|z| !z.re.is_finite() || !z.im.is_finite())
        {
            return Err(EditError::value(
                "Frequency polish native DFT must be finite.",
            ));
        }
        Ok(reduced)
    }
    pub fn s11(&self, x: &[C64]) -> Result<C64, EditError> {
        if self.rhs.is_empty()
            || x.len() != self.dimension()
            || x.iter().any(|z| !z.re.is_finite() || !z.im.is_finite())
        {
            return Err(EditError::value(
                "Frequency polish S11 requires a finite one-port solution.",
            ));
        }
        Ok(2.0 * self.cosine * x.iter().zip(&self.port).map(|(&x, &g)| x * g).sum::<C64>() - 1.0)
    }
    pub fn relative_residual(&self, rhs: &[C64], x: &[C64]) -> Result<f64, EditError> {
        if rhs.len() != self.dimension() {
            return Err(EditError::value("Frequency polish RHS shape differs."));
        }
        let mut h = vec![C64::default(); self.ch.nrows];
        let mut ax = vec![C64::default(); self.dimension()];
        self.apply(x, &mut h, &mut ax)?;
        let norm = rhs.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
        let residual = rhs
            .iter()
            .zip(ax)
            .map(|(&b, a)| (b - a).norm_sqr())
            .sum::<f64>()
            .sqrt()
            / norm;
        if !residual.is_finite() {
            return Err(EditError::arithmetic(
                "Frequency polish residual is not finite.",
            ));
        }
        Ok(residual)
    }
    /// CPU arithmetic oracle only. No iteration allocation; caller owns both workspaces.
    pub fn apply(&self, x: &[C64], h: &mut [C64], y: &mut [C64]) -> Result<(), EditError> {
        if x.len() != self.dimension() || y.len() != x.len() || h.len() != self.ch.nrows {
            return Err(EditError::value(
                "Frequency polish vector dimensions disagree.",
            ));
        }
        for (i, v) in h.iter_mut().enumerate() {
            *v = C64::new(0., 0.);
            for p in self.ch.indptr[i]..self.ch.indptr[i + 1] {
                *v += self.ch.data[p] * x[self.ch.indices[p]];
            }
        }
        let projected = x
            .iter()
            .zip(&self.port)
            .fold(C64::new(0., 0.), |s, (z, g)| s + *z * *g);
        for (i, v) in y.iter_mut().enumerate() {
            *v = self.local[i] * x[i] + self.port_factor * projected * self.port[i];
            for p in self.ce.indptr[i]..self.ce.indptr[i + 1] {
                *v += self.ce.data[p] * h[self.ce.indices[p]];
            }
        }
        if y.iter().any(|z| !z.re.is_finite() || !z.im.is_finite()) {
            return Err(EditError::arithmetic(
                "Frequency polish operator produced a nonfinite value.",
            ));
        }
        Ok(())
    }
    pub fn coefficient_bytes(&self) -> usize {
        (self.ch.indptr.len()
            + self.ce.indptr.len()
            + self.ch.indices.len()
            + self.ce.indices.len())
            * core::mem::size_of::<usize>()
            + (self.ch.data.len()
                + self.ce.data.len()
                + self.local.len()
                + self.inverse_diagonal.len())
                * 16
            + self.port.len() * 8
    }
}

/// Frozen solve controls. Recurrences and acceptance use FP64; a true residual
/// is recomputed independently after every device batch, including the last.
#[derive(Clone, Copy, Debug)]
pub struct PointControls {
    pub relative_tolerance: f64,
    pub max_iterations: usize,
    pub batch_iterations: usize,
}
impl Default for PointControls {
    fn default() -> Self {
        Self {
            relative_tolerance: 1e-8,
            max_iterations: 50000,
            batch_iterations: 16,
        }
    }
}
impl PointControls {
    pub fn validate(self) -> Result<Self, EditError> {
        if !self.relative_tolerance.is_finite()
            || !(1e-14..=1e-2).contains(&self.relative_tolerance)
            || self.max_iterations == 0
            || self.max_iterations > 100000
            || self.batch_iterations == 0
            || self.batch_iterations > 128
        {
            return Err(EditError::value(
                "Frequency polish controls are outside the admitted range.",
            ));
        }
        Ok(self)
    }
}

#[derive(Clone, Debug)]
pub struct PointReceipt {
    pub converged: bool,
    pub reason: &'static str,
    pub iterations: usize,
    pub operator_applications: usize,
    pub true_relative_residual: f64,
    pub owned_device_bytes: usize,
    pub wall_seconds: f64,
    pub used_recycled_initial_guess: bool,
    pub restarts: usize,
    pub recycled_vectors: usize,
    pub initial_relative_residual: f64,
    pub true_relative_residual_cpu: f64,
    pub host_to_device_bytes: usize,
    pub device_to_host_bytes: usize,
}

/// Solve the at-most-five dimensional minimum-residual normal equations.
pub fn recycle_coefficients(gram: &[C64], projected: &[C64]) -> Result<Vec<C64>, EditError> {
    let n = projected.len();
    if !(1..=5).contains(&n)
        || gram.len() != n * n
        || gram
            .iter()
            .chain(projected)
            .any(|z| !z.re.is_finite() || !z.im.is_finite())
    {
        return Err(EditError::value(
            "Frequency recycling requires a finite Gram system of order 1 to 5.",
        ));
    }
    let a = nalgebra::DMatrix::from_row_slice(n, n, gram);
    let b = nalgebra::DVector::from_column_slice(projected);
    let svd = nalgebra::SVD::try_new(a, true, true, f64::EPSILON, 4096)
        .ok_or_else(|| EditError::arithmetic("Frequency recycling SVD did not converge."))?;
    let cutoff = 1e-10 * svd.singular_values[0];
    let solution = svd.solve(&b, cutoff).map_err(EditError::arithmetic)?;
    Ok(solution.as_slice().to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mr_projection_exact_when_solution_in_basis() {
        let a = [C64::new(2.0, 1.0), C64::new(0.125, -0.5)];
        let b = [C64::new(0.5, 0.2), C64::new(3.0, -1.0)];
        let columns = [a, b];
        let target = [a[0] * 0.5 - b[0], a[1] * 0.5 - b[1]];
        let dot = |x: &[C64], y: &[C64]| x.iter().zip(y).map(|(&x, &y)| x.conj() * y).sum::<C64>();
        let gram: Vec<_> = columns
            .iter()
            .flat_map(|x| columns.iter().map(move |y| dot(x, y)))
            .collect();
        let projected: Vec<_> = columns.iter().map(|x| dot(x, &target)).collect();
        let c = recycle_coefficients(&gram, &projected).unwrap();
        for i in 0..2 {
            assert!((a[i] * c[0] + b[i] * c[1] - target[i]).norm() < 1e-12);
        }
    }
    #[test]
    fn composed_operator_matches_native_pencil_with_port() {
        let c = Csr::from_triplets(2, 3, &[0, 0, 1, 1], &[0, 1, 1, 2], &[2., -1., 3., -2.]);
        let e = HarmonicExecutor::new(
            &c,
            &[0.1, 0.2, 0.3],
            Some(0.01),
            HarmonicMode::Discrete,
            Some((&[0.2, 0., 0.3], 1)),
            &[50.],
        )
        .unwrap();
        let p = PreparedPoint::from_executor(&e, 2.).unwrap();
        let x = [C64::new(1., 2.), C64::new(-1., 0.2), C64::new(0.4, -0.3)];
        let expected = e.apply(core::f64::consts::TAU * 2., &x).unwrap();
        let mut y = vec![C64::new(0., 0.); 3];
        let mut h = vec![C64::new(0., 0.); 2];
        p.apply(&x, &mut h, &mut y).unwrap();
        for (a, b) in y.iter().zip(expected) {
            assert!((*a - b).norm() < 1e-13);
        }
    }
    #[test]
    fn continuous_and_multiport_are_refused() {
        let c = Csr::from_triplets(1, 1, &[0], &[0], &[1.]);
        let e =
            HarmonicExecutor::new(&c, &[0.], None, HarmonicMode::Continuous, None, &[]).unwrap();
        assert!(PreparedPoint::from_executor(&e, 1.).is_err());
        let e = HarmonicExecutor::new(
            &c,
            &[0.],
            Some(0.01),
            HarmonicMode::Discrete,
            Some((&[1., 1.], 2)),
            &[50.],
        )
        .unwrap();
        assert!(PreparedPoint::from_executor(&e, 1.).is_err());
        assert!(
            PointControls {
                relative_tolerance: f64::NAN,
                ..PointControls::default()
            }
            .validate()
            .is_err()
        );
    }
}
