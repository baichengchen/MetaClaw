//! Exact invariant-storage wrapper for the existing Direct CUDA executor.
//!
//! This candidate requires the explicit qualification-only worker flag. The
//! physical request/grid remain unchanged. Only a proven uniform control may
//! use an internal 1x1xNz storage descriptor with its original dx/dy/dz/dt.
//! Every observation is expanded into the original physical XY layout before
//! canonical Fourier extraction/flux, and volume power keeps original weights.
use super::super::uniform_loss::UniformLossPlan;
use super::super::{BACKEND, CudaFloquet, DiagnosticOutputs, error, f64_at};
use super::UniformControlPlan;
use metaclaw_harp::floquet::{
    modal::C,
    observe::PlaneDft,
    solver::{self, Plan},
    worker::{ColumnEngine, ColumnObservations},
};
use serde_json::{Value, json};
use std::{path::Path, time::Instant};

#[cfg(test)]
#[path = "uniform_control_native_tests.rs"]
mod native_tests;

#[cfg(test)]
#[path = "uniform_control_source_grid_tests.rs"]
mod source_grid_tests;

/// Preparation is entirely CPU-side and creates no CUDA ownership or context.
pub struct PreparedUniformControl {
    pub invariant: UniformControlPlan,
    pub compact: Plan,
    pub original_loss: Option<UniformLossPlan>,
    original_binding: Value,
}

fn typed_binding(plan: &Plan) -> Value {
    let r = &plan.request;
    let g = &r.grid;
    let e = &r.exterior;
    let scalars = [
        r.geometry.hole_mm,
        r.geometry.pitch_mm,
        r.geometry.lx_mm,
        r.geometry.ly_mm,
        r.geometry.thickness_mm,
        g.dx,
        g.dy,
        g.dz,
        g.z_min,
        r.mesh_max_mm,
        r.cfl,
        r.dt_s,
        r.pulse_sigma_s,
        r.pulse_delay_s,
        r.pulse_carrier_hz,
        r.port_offset_m[0],
        r.port_offset_m[1],
        r.measurement_z_m[0],
        r.measurement_z_m[1],
        r.reference_z_m[0],
        r.reference_z_m[1],
        e.source_gap_m,
        e.source_to_cpml_gap_m,
        e.cpml_target_reflection,
        e.cpml_kappa_max,
        e.cpml_alpha_max_per_s,
        e.cpml_thickness_m,
        e.cpml_inner_z_m[0],
        e.cpml_inner_z_m[1],
        e.cpml_outer_z_m[0],
        e.cpml_outer_z_m[1],
        r.resources.max_wall_seconds,
    ];
    json!({"raw":r.raw,"case_id":r.case_id,"control_id":r.control.control_id(),"storage_dimensions":[g.nx,g.ny,g.nz],
        "typed_scalar_bits":scalars.map(f64::to_bits),"frequency_bits":r.frequencies_hz.iter().map(|v|v.to_bits()).collect::<Vec<_>>(),
        "mode_roster":r.modes.iter().map(|m|json!([m.m,m.n,m.polarization.as_str()])).collect::<Vec<_>>(),
        "steps":r.steps,"cpml_cells":e.cpml_cells,"cpml_order":e.cpml_order,
        "max_memory_bytes":r.resources.max_memory_bytes,"frequency_chunk_size":r.resources.frequency_chunk_size,
        "monitor_k":plan.monitor_k,"source_k":plan.source_k})
}

impl PreparedUniformControl {
    pub fn new(physical: &Plan) -> Result<Self, String> {
        let invariant = UniformControlPlan::from_plan(physical)?;
        if physical.request.raw["backend"].as_str() != Some(BACKEND) {
            return Err(
                "uniform Direct invariant storage requires the explicit FP64 CUDA backend".into(),
            );
        }
        let mut request = physical.request.clone();
        // Internal storage extents only. The admitted physical request/raw JSON,
        // geometry, actual cell widths, dt, modes, source and exterior stay exact.
        request.grid.nx = 1;
        request.grid.ny = 1;
        let compact = Plan::new(request)?;
        let (ca, cb, kinds) = physical.coefficient_arrays();
        let (compact_ca, compact_cb, compact_kinds) = compact.coefficient_arrays();
        for (full, small) in [(ca, compact_ca), (cb, compact_cb)] {
            if full
                .chunks_exact(invariant.nxy)
                .map(|v| v[0].to_bits())
                .ne(small.iter().map(|v| v.to_bits()))
            {
                return Err(
                    "uniform Direct compact coefficients differ from original representatives"
                        .into(),
                );
            }
        }
        if kinds != compact_kinds
            || physical.monitor_k != compact.monitor_k
            || physical.source_k != compact.source_k
        {
            return Err("uniform Direct compact Z/material/source coordinates differ".into());
        }
        let profile_bits = |p: &Plan| {
            let (e, h) = p.profiles();
            e.iter()
                .chain(h)
                .flat_map(|v| [v.inv_kappa.to_bits(), v.b.to_bits(), v.c.to_bits()])
                .collect::<Vec<_>>()
        };
        if profile_bits(physical) != profile_bits(&compact) {
            return Err("uniform Direct compact CPML profiles differ".into());
        }
        let original_loss = UniformLossPlan::from_plan(physical)?;
        let compact_loss = UniformLossPlan::from_plan(&compact)?;
        if original_loss.as_ref().map(|p| {
            p.groups
                .iter()
                .map(|g| (g.component, g.z_index))
                .collect::<Vec<_>>()
        }) != compact_loss.as_ref().map(|p| {
            p.groups
                .iter()
                .map(|g| (g.component, g.z_index))
                .collect::<Vec<_>>()
        }) {
            return Err("uniform Direct compact conductive support order differs".into());
        }
        Ok(Self {
            invariant,
            compact,
            original_loss,
            original_binding: typed_binding(physical),
        })
    }

    fn check_binding(&self, physical: &Plan) -> Result<(), String> {
        let g = &physical.request.grid;
        if typed_binding(physical) != self.original_binding
            || [g.nx, g.ny, g.nz] != [self.invariant.nx, self.invariant.ny, self.invariant.nz]
            || physical.monitor_k != self.compact.monitor_k
            || physical.source_k != self.compact.source_k
            || [
                g.dx.to_bits(),
                g.dy.to_bits(),
                g.dz.to_bits(),
                physical.request.dt_s.to_bits(),
            ] != [
                self.compact.request.grid.dx.to_bits(),
                self.compact.request.grid.dy.to_bits(),
                self.compact.request.grid.dz.to_bits(),
                self.compact.request.dt_s.to_bits(),
            ]
            || physical.request.steps != self.compact.request.steps
            || physical.request.control != self.compact.request.control
        {
            return Err("uniform Direct immutable physical input binding changed".into());
        }
        Ok(())
    }

    fn expand_planes(
        &self,
        values: &[C],
        physical: &Plan,
        mut guard: impl FnMut() -> Result<(), String>,
    ) -> Result<Vec<Vec<C>>, String> {
        let expected = physical
            .request
            .frequencies_hz
            .len()
            .checked_mul(12)
            .ok_or("uniform Direct plane extent overflow")?;
        let spectral_bytes = expected
            .checked_mul(self.invariant.nxy)
            .and_then(|v| v.checked_mul(16))
            .and_then(|v| v.checked_add(self.invariant.nx.max(self.invariant.ny).checked_mul(128)?))
            .ok_or("uniform Direct expanded plane allocation overflow")?;
        if values.len() != expected
            || spectral_bytes as u64 > physical.request.resources.max_memory_bytes
        {
            return Err(
                "uniform Direct expanded physical plane exceeds its original shape or memory cap"
                    .into(),
            );
        }
        let mut result = Vec::new();
        result
            .try_reserve_exact(expected)
            .map_err(|e| format!("uniform Direct plane roster allocation: {e}"))?;
        for &value in values {
            guard()?;
            if !value.re.is_finite() || !value.im.is_finite() {
                return Err("nonfinite uniform Direct plane integral".into());
            }
            let mut plane = Vec::new();
            plane
                .try_reserve_exact(self.invariant.nxy)
                .map_err(|e| format!("uniform Direct plane allocation: {e}"))?;
            plane.resize(self.invariant.nxy, value);
            result.push(plane);
        }
        Ok(result)
    }
}

pub struct UniformControlEngine {
    prepared: PreparedUniformControl,
    inner: CudaFloquet,
    failed: bool,
    expansion_timings: Vec<Value>,
}

impl UniformControlEngine {
    pub fn new(
        physical: &Plan,
        image: &Path,
        device: i32,
        reserve_bytes: usize,
        start: Instant,
        out: &Path,
    ) -> Result<Self, String> {
        solver::guard(start, physical, out)?;
        let prepared = PreparedUniformControl::new(physical)?;
        require_qualified_policy(|name| std::env::var(name).ok())?;
        let inner = CudaFloquet::new(&prepared.compact, image, device, reserve_bytes, start, out)?;
        Ok(Self {
            prepared,
            inner,
            failed: false,
            expansion_timings: Vec::new(),
        })
    }

    fn read_complex(&self, id: usize) -> Result<Vec<C>, String> {
        let arena = self
            .inner
            .arena
            .as_ref()
            .ok_or("uniform Direct owner already closed")?;
        let bytes = arena.read(id).map_err(error)?;
        if bytes.len() % 16 != 0 {
            return Err("uniform Direct complex readback shape".into());
        }
        Ok(bytes
            .as_chunks::<16>()
            .0
            .iter()
            .map(|v| C::new(f64_at(v, 0), f64_at(v, 8)))
            .collect())
    }

    fn run(
        &mut self,
        physical: &Plan,
        column: usize,
        start: Instant,
        out: &Path,
    ) -> Result<ColumnObservations, String> {
        if self.failed {
            return Err("uniform Direct owner previously failed".into());
        }
        self.prepared.check_binding(physical)?;
        let observation = self
            .inner
            .run_column(&self.prepared.compact, column, start, out)?;
        // Inner run owns reset/clock/check/fence semantics. Its 1x1 FFT/power
        // is deliberately discarded; physical extraction uses original XY.
        let expansion_started = Instant::now();
        let values = self.read_complex(self.inner.plane)?;
        let planes = self
            .prepared
            .expand_planes(&values, physical, || solver::guard(start, physical, out))?;
        let r = &physical.request;
        let g = &r.grid;
        let spectra = PlaneDft::from_integrals(
            r.frequencies_hz.clone(),
            g.nx,
            g.ny,
            physical.monitor_k,
            0,
            r.steps,
            r.dt_s,
            observation.completed_steps,
            planes,
            r.resources.max_memory_bytes,
        )?
        .finalize(g.dx, g.dy)?;
        let loss_spectral_watts = if let Some(loss) = &self.prepared.original_loss {
            let compact_loss = self.read_complex(self.inner.loss)?;
            loss.spectral_watts_bounded(&compact_loss, r.frequencies_hz.len(), || {
                solver::guard(start, physical, out)
            })?
        } else {
            vec![0.; r.frequencies_hz.len()]
        };
        solver::guard(start, physical, out)?;
        self.expansion_timings.push(json!({"source_column":column,
            "physical_plane_expansion_fft_and_original_volume_reduce_wall_seconds":expansion_started.elapsed().as_secs_f64(),
            "physical_xy_samples_per_plane":self.prepared.invariant.nxy,
            "executed_xy_states_per_z_plane":1,"all_original_sigma_dv_weights_reduced_in_original_order":true}));
        Ok(ColumnObservations {
            spectra,
            loss_spectral_watts,
            ..observation
        })
    }

    /// Bounded numerical qualification only; never a partial physical result.
    pub fn diagnostic_advance(
        &mut self,
        physical: &Plan,
        column: usize,
        count: usize,
        start: Instant,
        out: &Path,
        max_expanded_entries: usize,
    ) -> Result<DiagnosticOutputs, String> {
        if self.failed || self.inner.failed {
            return Err(
                "uniform Direct diagnostic owner previously failed; close it and use a fresh owner"
                    .into(),
            );
        }
        let result = self.diagnostic(physical, column, count, start, out, max_expanded_entries);
        if result.is_err() {
            self.failed = true;
            self.inner.failed = true;
        }
        result
    }

    fn diagnostic(
        &mut self,
        physical: &Plan,
        column: usize,
        count: usize,
        start: Instant,
        out: &Path,
        max_expanded_entries: usize,
    ) -> Result<DiagnosticOutputs, String> {
        self.prepared.check_binding(physical)?;
        let required = self
            .prepared
            .invariant
            .cells
            .checked_mul(10)
            .ok_or("uniform Direct diagnostic field overflow")?;
        if required > max_expanded_entries {
            return Err("uniform Direct diagnostic expansion exceeds explicit bound".into());
        }
        let compact =
            self.inner
                .diagnostic_advance(&self.prepared.compact, column, count, start, out)?;
        let mut fields: [Vec<f64>; 10] = core::array::from_fn(|_| Vec::new());
        for (c, destination) in fields.iter_mut().enumerate() {
            if compact.fields[c].len() != self.prepared.invariant.nz {
                return Err("uniform Direct diagnostic storage field shape".into());
            }
            destination
                .try_reserve_exact(self.prepared.invariant.cells)
                .map_err(|e| format!("uniform Direct diagnostic allocation: {e}"))?;
            for &v in &compact.fields[c] {
                destination.extend(std::iter::repeat_n(v, self.prepared.invariant.nxy));
            }
        }
        let plane_integrals = self
            .prepared
            .expand_planes(&compact.plane_integrals, physical, || {
                solver::guard(start, physical, out)
            })?
            .into_iter()
            .flatten()
            .collect();
        let loss_integrals = if let Some(loss) = &self.prepared.original_loss {
            loss.expand_for_diagnostic(
                &compact.loss_integrals,
                physical.request.frequencies_hz.len(),
                max_expanded_entries,
            )?
        } else {
            compact.loss_integrals
        };
        Ok(DiagnosticOutputs {
            fields,
            plane_integrals,
            loss_integrals,
            completed_steps: compact.completed_steps,
        })
    }
}

fn require_qualified_policy(mut read: impl FnMut(&str) -> Option<String>) -> Result<(), String> {
    for suffix in [
        "F64_BATCHED",
        "INDEXED",
        "INDEXED_DFT",
        "UNIFORM_SLAB_LOSS",
        "CORRECT_DIV",
    ] {
        let name = format!("METACLAW_FLOQUET_CUDA_{suffix}");
        if read(&name).as_deref() != Some("1") {
            return Err(format!(
                "uniform Direct invariant candidate requires the explicit qualified04 policy {suffix}=1"
            ));
        }
    }
    if read("METACLAW_FLOQUET_CUDA_RECIPROCAL").as_deref() != Some("0") {
        return Err("uniform Direct invariant candidate requires explicit RECIPROCAL=0".into());
    }
    Ok(())
}

/// Explicit, fail-closed worker selection, evaluated before any CUDA creation.
pub fn selected(
    flag: Option<&str>,
    control: metaclaw_harp::floquet::contract::ModelKind,
) -> Result<bool, String> {
    match flag {
        None|Some("0")=>Ok(false),
        Some("1")=>if control==metaclaw_harp::floquet::contract::ModelKind::Screen {
            Err("uniform Direct invariant candidate explicitly refuses the perforated screen before CUDA creation; no full-grid fallback".into())
        }else{Ok(true)},
        _=>Err("METACLAW_FLOQUET_CUDA_UNIFORM_CONTROL must be absent,0,or1; no CUDA allocation was created".into()),
    }
}

impl ColumnEngine for UniformControlEngine {
    fn run_column(
        &mut self,
        p: &Plan,
        column: usize,
        start: Instant,
        out: &Path,
    ) -> Result<ColumnObservations, String> {
        let result = self.run(p, column, start, out);
        if result.is_err() {
            self.failed = true;
            self.inner.failed = true;
        }
        result
    }
    fn close(&mut self) -> Result<Value, String> {
        self.inner.close()
    }
    fn identity(&self) -> Value {
        let mut value = self.inner.identity();
        value["executor"] = json!(
            "native Rust full-vector Yee Direct under an exact transverse-uniform invariant; explicit 1x1xNz storage, original physical mesh/metrics and four sources; canonical full-period modal extraction; no terminal"
        );
        value["execution_policy"]["transverse_uniform_invariant_storage"] = json!(true);
        value["uniform_control_qualification"] = json!({"candidate_qualification_only":true,"physical_acceptance":false,
            "external_admission_required":"frozen compact native policy; array,actual-mesh control,completed large-long reference,normal/source regression,lifecycle and measured performance evidence"});
        value["uniform_control_invariant"] = json!({"physical_grid":[self.prepared.invariant.nx,self.prepared.invariant.ny,self.prepared.invariant.nz],
            "executed_storage_grid":[1,1,self.prepared.invariant.nz],
            "physical_dx_dy_dz_dt_unchanged":true,"coefficient_xy_comparison":"finite exact bits, including signed zero, every original coefficient",
            "state_initialization":"independent canonical positive-zero reset of all six fields/four CPML histories/source clock/DFTs for each of four columns",
            "source_profile":"existing auxiliary Yee line, original physical dt/dz and exact Z coordinates; same source applied to every virtual XY state",
            "plane_integrals":"exact constant-value expansion to original XY samples, followed by unchanged full-period FFT/flux; no imposed modal zeros",
            "volume_power":"original canonical component/cell support order and each original sigma*dV weight",
            "inner_guard_scope":"executed compact supports, not independently computed physical XY copies",
            "physical_conductive_supports":self.prepared.original_loss.as_ref().map_or(0,|p|p.original_indices.len()),
            "physical_finalization_timings":self.expansion_timings});
        value
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use metaclaw_harp::floquet::{contract::ModelKind, solver::incident_waveforms};

    fn physical(kind: ModelKind) -> Plan {
        let mut request = super::super::tests::request(kind, [4, 6, 64]);
        request.raw = json!({"backend":BACKEND,"test_scope":"internal arithmetic fixture, never a native physical request"});
        Plan::new(request).unwrap()
    }

    #[test]
    fn preparation_keeps_original_metrics_sources_profiles_and_physical_binding() {
        for kind in [
            ModelKind::Empty,
            ModelKind::SolidPec,
            ModelKind::SolidLossySlab,
        ] {
            let mut physical = physical(kind);
            let prepared = PreparedUniformControl::new(&physical).unwrap();
            assert_eq!([physical.request.grid.nx, physical.request.grid.ny], [4, 6]);
            assert_eq!(
                [
                    prepared.compact.request.grid.nx,
                    prepared.compact.request.grid.ny
                ],
                [1, 1]
            );
            assert_eq!(prepared.compact.request.raw, physical.request.raw);
            for port in 0..2 {
                let full = incident_waveforms(&physical, port).unwrap();
                let compact = incident_waveforms(&prepared.compact, port).unwrap();
                assert_eq!(
                    full.0
                        .iter()
                        .chain(&full.1)
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    compact
                        .0
                        .iter()
                        .chain(&compact.1)
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>()
                );
            }
            prepared.check_binding(&physical).unwrap();
            physical.request.pulse_carrier_hz = 77e9;
            assert!(prepared.check_binding(&physical).is_err());
            physical.request.pulse_carrier_hz = 81e9;
            prepared.check_binding(&physical).unwrap();
            physical.request.resources.max_wall_seconds += 1.;
            assert!(prepared.check_binding(&physical).is_err());
        }
        assert!(PreparedUniformControl::new(&physical(ModelKind::Screen)).is_err());
        let mut bad = physical(ModelKind::Empty);
        bad.request.raw["backend"] = json!("rust-harp-direct-yee-f32-cuda");
        assert!(PreparedUniformControl::new(&bad).is_err());
    }

    #[test]
    fn candidate_requires_complete_explicit_arithmetic_policy_before_gpu_creation() {
        let expected = |name: &str| {
            Some(
                if name.ends_with("RECIPROCAL") {
                    "0"
                } else {
                    "1"
                }
                .to_owned(),
            )
        };
        require_qualified_policy(expected).unwrap();
        for missing in [
            "F64_BATCHED",
            "INDEXED",
            "INDEXED_DFT",
            "UNIFORM_SLAB_LOSS",
            "CORRECT_DIV",
            "RECIPROCAL",
        ] {
            assert!(
                require_qualified_policy(|name| {
                    if name == format!("METACLAW_FLOQUET_CUDA_{missing}") {
                        None
                    } else {
                        expected(name)
                    }
                })
                .is_err()
            );
        }
        assert!(require_qualified_policy(|_| Some("unqualified".into())).is_err());
    }

    #[test]
    fn explicit_selection_preserves_normal_route_and_refuses_screen_or_invalid_flag() {
        for kind in [
            ModelKind::Empty,
            ModelKind::SolidPec,
            ModelKind::SolidLossySlab,
            ModelKind::Screen,
        ] {
            assert!(!selected(None, kind).unwrap());
            assert!(!selected(Some("0"), kind).unwrap());
            assert_eq!(selected(Some("1"), kind).is_ok(), kind != ModelKind::Screen);
            for flag in ["", "true", "01", "2", "1 "] {
                assert!(selected(Some(flag), kind).is_err());
            }
        }
    }

    #[test]
    fn plane_replay_uses_original_coordinates_flux_and_every_fourier_order() {
        let mut physical = physical(ModelKind::Empty);
        let prepared = PreparedUniformControl::new(&physical).unwrap();
        let nf = physical.request.frequencies_hz.len();
        let compact: Vec<C> = (0..12 * nf)
            .map(|q| C::new(0.27 + q as f64 * 0.13, -0.32 - q as f64 * 0.17))
            .collect();
        let mut calls = 0;
        let expanded = prepared
            .expand_planes(&compact, &physical, || {
                calls += 1;
                Ok(())
            })
            .unwrap();
        assert_eq!(calls, 12 * nf);
        let original: Vec<Vec<C>> = compact
            .iter()
            .map(|&v| (0..4 * 6).map(|_| v).collect())
            .collect();
        let finalize = |data| {
            let r = &physical.request;
            let g = &r.grid;
            PlaneDft::from_integrals(
                r.frequencies_hz.clone(),
                g.nx,
                g.ny,
                physical.monitor_k,
                0,
                r.steps,
                r.dt_s,
                r.steps,
                data,
                r.resources.max_memory_bytes,
            )
            .unwrap()
            .finalize(g.dx, g.dy)
            .unwrap()
        };
        let expected = finalize(original);
        let actual = finalize(expanded);
        assert_eq!(
            expected
                .independent_flux
                .iter()
                .flatten()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            actual
                .independent_flux
                .iter()
                .flatten()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            expected.normalization_factor.to_bits(),
            actual.normalization_factor.to_bits()
        );
        assert_eq!(expected.e_window_s, actual.e_window_s);
        assert_eq!(expected.h_window_s, actual.h_window_s);
        for fi in 0..nf {
            for port in 0..2 {
                for m in -1..=1 {
                    for n in -2..=2 {
                        let a = expected.coefficients(fi, port, m, n);
                        let b = actual.coefficients(fi, port, m, n);
                        for (a, b) in [a.ex, a.ey, a.hx, a.hy]
                            .into_iter()
                            .zip([b.ex, b.ey, b.hx, b.hy])
                        {
                            assert_eq!(
                                (a.re.to_bits(), a.im.to_bits()),
                                (b.re.to_bits(), b.im.to_bits())
                            );
                        }
                    }
                }
            }
        }
        assert!(
            prepared
                .expand_planes(&compact[..compact.len() - 1], &physical, || Ok(()))
                .is_err()
        );
        let mut nonfinite = compact.clone();
        nonfinite[0].re = f64::NAN;
        assert!(
            prepared
                .expand_planes(&nonfinite, &physical, || Ok(()))
                .is_err()
        );
        assert!(
            prepared
                .expand_planes(&compact, &physical, || Err("cancelled fixture".into()))
                .is_err()
        );
        physical.request.resources.max_memory_bytes = 1;
        assert!(
            prepared
                .expand_planes(&compact, &physical, || Ok(()))
                .is_err()
        );
    }
}
