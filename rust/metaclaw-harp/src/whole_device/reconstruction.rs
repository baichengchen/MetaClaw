//! Typed offline projected family and original physical-field reconstruction.
//! The online matrices are minted from this exact borrowed native family/basis;
//! arbitrary saved matrices cannot be paired with a dimensions-only basis.
//! Persisted artifact admission is a separate, still-required outer boundary.
use super::{
    native::NativeError,
    offline::{Projection, ProjectionError},
    preparation::{AffineCoefficients, Limits as ModelLimits},
    response::{
        AccuracyPolicy, Complex64, Limits as ResponseLimits, OnlineSession, ResponseError, Spectrum,
    },
    width::WidthFamily,
};
use std::time::Instant;

#[derive(Debug, PartialEq)]
pub enum ReconstructionError {
    Owner,
    Shape,
    Budget,
    NonFinite,
    Cancelled,
    Native(NativeError),
    Projection(ProjectionError),
    Response(ResponseError),
    Output(String),
}
impl From<ProjectionError> for ReconstructionError {
    fn from(e: ProjectionError) -> Self {
        Self::Projection(e)
    }
}
impl From<NativeError> for ReconstructionError {
    fn from(e: NativeError) -> Self {
        Self::Native(e)
    }
}
impl From<ResponseError> for ReconstructionError {
    fn from(e: ResponseError) -> Self {
        Self::Response(e)
    }
}
fn check(cancel: &mut impl FnMut() -> bool) -> Result<(), ReconstructionError> {
    if cancel() {
        Err(ReconstructionError::Cancelled)
    } else {
        Ok(())
    }
}

pub struct ProjectedFamily<'a, 'b, 'm> {
    projection: &'a Projection<'b, 'm>,
    model: AffineCoefficients,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FieldKind {
    Electric,
    Magnetic,
}
/// Row-major complex SI fields in the exact retained native-index order.
/// E is V/m, H is A/m; the harmonic phasor convention is exp(+i omega t).
pub struct FieldBlock<'a> {
    pub kind: FieldKind,
    pub row_start: usize,
    pub native_indices: &'a [usize],
    pub frequencies_hz: &'a [f64],
    pub values: &'a [Complex64],
}
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub row_chunk: usize,
    pub maximum_output_bytes: usize,
    pub maximum_workspace_bytes: usize,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            row_chunk: 8192,
            maximum_output_bytes: 2 * 1024 * 1024 * 1024,
            maximum_workspace_bytes: 256 * 1024 * 1024,
        }
    }
}
pub struct Reconstructed {
    pub spectrum: Spectrum,
    pub field_blocks: usize,
    pub field_values: usize,
    pub estimated_output_bytes: usize,
    pub reduced_solve_s: f64,
    /// Includes time in the caller's output sink.
    pub reconstruction_and_sink_s: f64,
    pub complete_s: f64,
}
impl<'a, 'b, 'm> ProjectedFamily<'a, 'b, 'm> {
    /// Exact width-law endpoint projection, created once offline. This API
    /// admits no independently supplied model or alternate reconstruction map.
    pub fn prepare(
        projection: &'a Projection<'b, 'm>,
        width: &WidthFamily<'_, 'm>,
        family_id: &str,
        band: [f64; 2],
        maximum_workspace_bytes: usize,
        model_limits: ModelLimits,
        mut cancel: impl FnMut() -> bool,
    ) -> Result<Self, ReconstructionError> {
        check(&mut cancel)?;
        if !core::ptr::eq(projection.descriptor(), width.descriptor()) {
            return Err(ReconstructionError::Owner);
        }
        let n = projection.rank();
        let dimension = projection.descriptor().dimension();
        let knots = width.knots();
        let square = n.checked_mul(n).ok_or(ReconstructionError::Budget)?;
        let endpoint_count = knots
            .len()
            .checked_mul(square)
            .ok_or(ReconstructionError::Budget)?;
        // Two full vectors, staging plus copied endpoint owner, decomposition
        // workspace and small projected endpoint scratch. Basis is borrowed.
        let bytes = endpoint_count
            .checked_mul(32)
            .and_then(|x| dimension.checked_mul(16).and_then(|y| x.checked_add(y)))
            .and_then(|x| square.checked_mul(512).and_then(|y| x.checked_add(y)))
            .ok_or(ReconstructionError::Budget)?;
        if bytes > maximum_workspace_bytes {
            return Err(ReconstructionError::Budget);
        }
        let mut masses = vec![0.; endpoint_count];
        let mut losses = masses.clone();
        let mut mass = vec![0.; dimension];
        let mut loss = mass.clone();
        for (k, &w) in knots.iter().enumerate() {
            check(&mut cancel)?;
            width.coefficients_into(w, &mut mass, &mut loss)?;
            projection.endpoint_into(
                &mass,
                &loss,
                &mut masses[k * square..(k + 1) * square],
                &mut losses[k * square..(k + 1) * square],
                &mut cancel,
            )?;
        }
        let model = projection.admit_exact_piecewise_affine(
            knots,
            &masses,
            &losses,
            family_id,
            band,
            model_limits,
        )?;
        check(&mut cancel)?;
        Ok(Self { projection, model })
    }
    pub fn model(&self) -> &AffineCoefficients {
        &self.model
    }
    pub(super) fn into_model(self) -> AffineCoefficients {
        self.model
    }
    pub fn electric_rank(&self) -> usize {
        self.projection.electric_basis().1
    }
    pub fn magnetic_rank(&self) -> usize {
        self.projection.magnetic_basis().1
    }
    pub fn projection(&self) -> &Projection<'b, 'm> {
        self.projection
    }
    /// Fresh harmonic solve and separately requested, streamed physical fields.
    /// A sink failure can leave partial external data; caller must retain it as
    /// incomplete and may publish a completion marker only after this returns.
    pub fn evaluate_fields(
        &self,
        width: f64,
        frequencies: &[f64],
        limits: Limits,
        response_limits: ResponseLimits,
        mut sink: impl FnMut(FieldBlock<'_>) -> Result<(), ReconstructionError>,
        mut cancel: impl FnMut() -> bool,
    ) -> Result<Reconstructed, ReconstructionError> {
        let started = Instant::now();
        check(&mut cancel)?;
        self.model
            .check_query(self.model.family_id(), width, frequencies)
            .map_err(|e| ReconstructionError::Response(ResponseError::Preparation(e)))?;
        if limits.row_chunk == 0 || limits.row_chunk > 1_000_000 {
            return Err(ReconstructionError::Shape);
        }
        let d = self.projection.descriptor();
        let nf = frequencies.len();
        let estimate = (d.dimension() + self.model.rank())
            .checked_mul(nf)
            .and_then(|n| n.checked_mul(16))
            .and_then(|n| nf.checked_mul(152).and_then(|m| n.checked_add(m)))
            .ok_or(ReconstructionError::Budget)?;
        // Numeric output only. The caller separately charges coordinate maps,
        // serialized metadata, durable writes and any transport overhead.
        if estimate > limits.maximum_output_bytes {
            return Err(ReconstructionError::Budget);
        }
        let rows = limits
            .row_chunk
            .min(d.electric_indices().len().max(d.magnetic_indices().len()));
        let workspace = rows
            .checked_mul(nf)
            .and_then(|n| n.checked_mul(16))
            .ok_or(ReconstructionError::Budget)?;
        if workspace > limits.maximum_workspace_bytes {
            return Err(ReconstructionError::Budget);
        }
        let mut response_limits = response_limits;
        response_limits.maximum_workspace_bytes = response_limits
            .maximum_workspace_bytes
            .min(limits.maximum_workspace_bytes - workspace);
        let mut block = vec![Complex64::default(); rows * nf];
        let mut session = OnlineSession::new(&self.model, response_limits)?;
        let result = (|| {
            let spectrum = session.evaluate(
                self.model.family_id(),
                width,
                frequencies,
                AccuracyPolicy::Diagnostic,
                true,
                &mut cancel,
            )?;
            let solved = Instant::now();
            let q = spectrum
                .reduced_states
                .as_deref()
                .ok_or(ReconstructionError::Shape)?;
            let (ve, re) = self.projection.electric_basis();
            let (vh, rh) = self.projection.magnetic_basis();
            let mesh = d.reference_mesh();
            let mut blocks = 0;
            let mut values = 0;
            for (kind, indices, basis, rank, offset) in [
                (FieldKind::Electric, d.electric_indices(), ve, re, 0),
                (FieldKind::Magnetic, d.magnetic_indices(), vh, rh, re),
            ] {
                for start in (0..indices.len()).step_by(rows) {
                    check(&mut cancel)?;
                    let end = (start + rows).min(indices.len());
                    for row in start..end {
                        if row % 128 == 0 {
                            check(&mut cancel)?;
                        }
                        let native = indices[row];
                        let scale = match kind {
                            FieldKind::Electric => mesh.mass[native].sqrt(),
                            FieldKind::Magnetic => {
                                let bounds = mesh.control(native, true);
                                let volume = (bounds[1] - bounds[0])
                                    * (bounds[3] - bounds[2])
                                    * (bounds[5] - bounds[4]);
                                mesh.sh[native] / volume
                            }
                        };
                        for f in 0..nf {
                            let fixed = (0..rank).fold(Complex64::default(), |s, k| {
                                s + basis[row * rank + k] * q[(offset + k) * nf + f]
                            });
                            let value = match kind {
                                FieldKind::Electric => fixed / scale,
                                FieldKind::Magnetic => fixed * scale,
                            };
                            if !value.re.is_finite() || !value.im.is_finite() {
                                return Err(ReconstructionError::NonFinite);
                            }
                            block[(row - start) * nf + f] = value;
                        }
                    }
                    check(&mut cancel)?;
                    sink(FieldBlock {
                        kind,
                        row_start: start,
                        native_indices: &indices[start..end],
                        frequencies_hz: frequencies,
                        values: &block[..(end - start) * nf],
                    })?;
                    blocks += 1;
                    values += (end - start) * nf;
                }
            }
            check(&mut cancel)?;
            Ok(Reconstructed {
                spectrum,
                field_blocks: blocks,
                field_values: values,
                estimated_output_bytes: estimate,
                reduced_solve_s: solved.duration_since(started).as_secs_f64(),
                reconstruction_and_sink_s: solved.elapsed().as_secs_f64(),
                complete_s: started.elapsed().as_secs_f64(),
            })
        })();
        session.close();
        result
    }
}
