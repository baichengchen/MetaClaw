//! Shared full-grid local graph, under the same resident owner as Direct.
//! Admission callers own physical and complete-trajectory proof. No scheduler
//! or diagnostic can import a serialized receipt as an execution authorization.
use super::{
    Outputs,
    stages::Stage,
    storage::{self, ResidentStorage, invalid},
};
use metaclaw_contracts::ApiError;
use metaclaw_harp::{
    direct::State,
    local_coupling::{
        ReducedMaps,
        hybrid::{InitialFields, Plan},
    },
    observe::Complex64,
};
mod checkpoint;
#[path = "../../../metaclaw-harp/tools/hybrid_gpu_device.rs"]
mod hybrid_device;
#[path = "../../../metaclaw-harp/tools/local_coupling_device.rs"]
mod local_device;
use checkpoint::StaticMap;
pub use checkpoint::{GpuCheckpoint, NativeMapReadback};
use std::{cell::Cell, sync::Arc};

pub struct Ptx<'a> {
    pub fields: &'a str,
    pub local: &'a str,
    pub hybrid: &'a str,
}
pub struct DiagnosticState {
    pub fields: State,
    pub reduced_state: Vec<f64>,
}

/// Owned local graph used by diagnostics and fresh GPU qualification.
pub(super) struct LocalGraph {
    storage: ResidentStorage,
    rank: usize,
    reduced: bool,
    z: usize,
    owner: Arc<()>,
    failed: Cell<bool>,
    static_maps: Vec<StaticMap>,
    invariant_residuals: Option<[f64; 7]>,
    restore_count: u64,
    total_advanced_steps: u64,
}

impl LocalGraph {
    pub(super) fn resource_snapshot(&self) -> Result<crate::driver::DeviceResources, ApiError> {
        self.storage.arena.resource_snapshot()
    }

    pub(super) fn new<'a>(
        plan: &'a Plan<'a>,
        maps: Option<&'a ReducedMaps<'a>>,
        ptx: Ptx<'_>,
        device: i32,
        allocation_cap: Option<usize>,
    ) -> Result<Self, ApiError> {
        plan.validate_maps(maps)
            .map_err(|e| invalid(format!("local factors: {e:?}")))?;
        let storage = ResidentStorage::prepare(plan.config(), ptx.fields, device, allocation_cap)?;
        Self::from_storage(plan, maps, ptx, storage)
    }

    /// Bind local factors to the fenced common storage of this request.
    pub(super) fn from_storage<'a>(
        plan: &'a Plan<'a>,
        maps: Option<&'a ReducedMaps<'a>>,
        ptx: Ptx<'_>,
        mut storage: ResidentStorage,
    ) -> Result<Self, ApiError> {
        plan.validate_maps(maps)
            .map_err(|e| invalid(format!("local factors: {e:?}")))?;
        let config = plan.config();
        if config
            .observer
            .is_some_and(|o| o.frequencies != config.frequencies)
        {
            return Err(invalid("GPU observers require the same frequency vector"));
        }
        let n = plan.electric_indices().len();
        let rank = maps.map_or(n, ReducedMaps::rank);
        let reduced = maps.is_some();
        let nh = plan.magnetic_indices().len();
        let identity: Vec<f64> = (0..n * n).map(|q| f64::from(q / n == q % n)).collect();
        let full_maps;
        let maps = match maps {
            Some(v) => v,
            None => {
                full_maps = plan
                    .project(&identity, n)
                    .map_err(|e| invalid(format!("full local maps: {e:?}")))?;
                &full_maps
            }
        };
        let fields = storage.field_stages;
        let nf = config.frequencies.len();
        let no = config.observer.map_or(0, |o| o.magnetic.len());
        // Copper and field/surface observers retain the general ordered graph.
        let fused = fields.copper == 0 && no == 0 && fields.surface == 0;
        let (local_module, hybrid_module) = if fused {
            (fields.module, fields.module)
        } else {
            (
                storage.load_module(ptx.local)?,
                storage.load_module(ptx.hybrid)?,
            )
        };
        let common = storage.pointers;
        let e = storage.arena.pointer(storage.ids[0])?;
        let h = storage.arena.pointer(storage.ids[1])?;
        let mut static_maps = Vec::new();
        let mut put = |bytes: Vec<u8>, dynamic: bool| -> Result<(usize, u64), ApiError> {
            let id = storage.upload(&bytes, dynamic.then_some(8))?;
            if !dynamic {
                static_maps.push(StaticMap { id, bytes });
            }
            Ok((id, storage.arena.pointer(id)?))
        };
        let (_, ei) = put(storage::usize_bytes(plan.electric_indices()), false)?;
        let (_, hi) = put(storage::usize_bytes(plan.magnetic_indices()), false)?;
        let (_, curl) = put(storage::f64s(plan.curl()), false)?;
        let (_, old_map) = put(storage::f64s(maps.old_map()), false)?;
        let (_, h_map) = put(storage::f64s(maps.magnetic_map()), false)?;
        let (_, source_map) = put(storage::f64s(maps.source_map()), false)?;
        let (_, basis) = put(storage::f64s(maps.basis()), false)?;
        let metaclaw_harp::direct::Port::RankOne { indices, g } = config.port else {
            return Err(invalid("rank-one port required"));
        };
        let local_g: Vec<_> = plan
            .electric_indices()
            .iter()
            .map(|i| indices.iter().position(|q| q == i).map_or(0., |q| g[q]))
            .collect();
        let (_, gp) = put(storage::f32s(&local_g), false)?;
        let (_, source) = put(vec![0; 8], true)?;
        let (_, old_e) = put(vec![0; 8 * n], true)?;
        let (_, h_sum) = put(vec![0; 8 * nh], true)?;
        let (_, new_z) = put(vec![0; 8 * rank], true)?;
        let (_, new_e) = put(vec![0; 8 * n], true)?;
        let (z, zp) = put(vec![0; 8 * rank], true)?;
        let phase: Vec<_> = (0..config.pulse.len())
            .flat_map(|step| {
                config.frequencies.iter().map(move |&f| {
                    let angle = -std::f64::consts::TAU * f * step as f64 * config.dt;
                    Complex64 {
                        re: angle.cos(),
                        im: angle.sin(),
                    }
                })
            })
            .collect();
        let (_, phase_port) = put(storage::complex_bytes(&phase), false)?;
        let ownership = if fused {
            let mut owned_h = vec![0; fields.nh];
            for &q in plan.magnetic_indices() {
                owned_h[q] = 1;
            }
            let mut owned_e = vec![-1; fields.ne];
            for (j, &q) in plan.electric_indices().iter().enumerate() {
                owned_e[q] =
                    i32::try_from(j).map_err(|_| invalid("local support exceeds int32"))?;
            }
            // Only the physical layout changes. Each output consumes the same
            // coefficients in the original serial summation order, while
            // adjacent output lanes now load adjacent immutable coefficients.
            let transpose = |values: &[f64], rows: usize, columns: usize| {
                (0..columns)
                    .flat_map(|column| (0..rows).map(move |row| values[row * columns + column]))
                    .collect::<Vec<_>>()
            };
            Some((
                put(owned_h, false)?.1,
                put(storage::i32s(&owned_e), false)?.1,
                put(storage::f64s(&transpose(plan.curl(), nh, n)), false)?.1,
                put(
                    storage::f64s(&transpose(
                        maps.old_map(),
                        rank,
                        if reduced { rank } else { n },
                    )),
                    false,
                )?
                .1,
                put(
                    storage::f64s(&transpose(maps.magnetic_map(), rank, nh)),
                    false,
                )?
                .1,
                put(storage::f64s(&transpose(maps.basis(), n, rank)), false)?.1,
            ))
        } else {
            None
        };
        let local_words = [
            n as u64,
            nh as u64,
            rank as u64,
            u64::from(reduced),
            config.dt.to_bits(),
            ei,
            hi,
            e,
            h,
            h,
            curl,
            old_map,
            h_map,
            source_map,
            basis,
            gp,
            source,
            old_e,
            h_sum,
            new_z,
            new_e,
            zp,
            common.port,
        ];
        if std::mem::size_of_val(&local_words) != std::mem::size_of::<local_device::LocalView>() {
            return Err(invalid("local descriptor ABI"));
        }
        let ld = storage.upload_image(local_words.to_vec())?;
        let hybrid_words = [
            n as u64,
            nh as u64,
            rank as u64,
            config.dt.to_bits(),
            ei,
            hi,
            e,
            h,
            curl,
            old_e,
            h_sum,
            new_e,
            new_z,
            zp,
            common.pulse,
            source,
            common.port,
            nf as u64,
            no as u64,
            phase_port,
            common.phase_e,
            common.phase_h,
            common.offsets,
            common.indices,
            common.coefficients,
            common.magnetic,
            common.port_dft,
            common.history,
            common.observer_dft,
            common.samples,
            config.surface.map_or(0, |s| s.indices.len()) as u64,
            common.surface_indices,
            common.surface_magnetic,
            common.surface_scales,
            common.surface_dft,
        ];
        if std::mem::size_of_val(&hybrid_words) != std::mem::size_of::<hybrid_device::HybridView>()
        {
            return Err(invalid("hybrid descriptor ABI"));
        }
        let hd = storage.upload_image(hybrid_words.to_vec())?;
        let local = |entry, count| Stage {
            module: local_module,
            entry,
            descriptor: ld,
            count,
        };
        let hybrid = |entry, count| Stage {
            module: hybrid_module,
            entry,
            descriptor: hd,
            count,
        };
        let mut stages = vec![
            fields.snapshot(),
            hybrid("hybrid_begin_byval", n.max(nh)),
            fields.magnetic(),
            hybrid("hybrid_sum_byval", nh),
            local("local_apply_maps_byval", rank),
            local("local_reconstruct_byval", n),
            hybrid("hybrid_correct_h_byval", nh),
            fields.electric(),
        ];
        stages.extend(fields.copper_correct());
        stages.push(hybrid("hybrid_commit_e_byval", n.max(rank)));
        stages.push(local("local_port_byval", 1));
        stages.extend(fields.copper_update());
        stages.push(hybrid(
            "hybrid_observe_byval",
            nf * no.max(fields.surface).max(1),
        ));
        if let Some((owned_h, owned_e, fused_curl, fused_old, fused_h, fused_basis)) = ownership {
            let mut image = storage.parameter_image(fields.magnetic_snapshot)?.to_vec();
            image.extend([
                n as u64,
                nh as u64,
                rank as u64,
                u64::from(reduced),
                config.dt.to_bits(),
                ei,
                hi,
                fused_curl,
                fused_old,
                fused_h,
                source_map,
                fused_basis,
                gp,
                common.pulse,
                source,
                old_e,
                h_sum,
                new_z,
                new_e,
                zp,
                common.port,
                phase_port,
                common.port_dft,
                common.history,
                nf as u64,
                owned_h,
                owned_e,
            ]);
            if image.len() * 8 != std::mem::size_of::<metaclaw_harp_device::local::FusedParams>() {
                return Err(invalid("fused local parameter ABI"));
            }
            let descriptor = storage.upload_image(image)?;
            let (h_entry, e_entry) = if fields.packed {
                (
                    "harp_rust_h_local_packed_byval",
                    "harp_rust_e_local_packed_byval",
                )
            } else {
                (
                    "harp_rust_h_local_dense_byval",
                    "harp_rust_e_local_dense_byval",
                )
            };
            let count = fields.nh.max(fields.port).max(fields.zero_port).max(1)
                + metaclaw_harp_device::local::LOCAL_BLOCK;
            stages = vec![
                Stage {
                    module: fields.module,
                    entry: h_entry,
                    descriptor,
                    count,
                },
                Stage {
                    module: fields.module,
                    entry: e_entry,
                    descriptor,
                    count: fields.ne,
                },
            ];
        }
        // SAFETY: CPU Plan binds sorted unique supports, coefficients and modes.
        // All descriptors name only this owner; explicit stages order writes.
        unsafe {
            storage.install_direct_stages(&stages)?;
        }
        Ok(Self {
            storage,
            rank,
            reduced,
            z,
            owner: Arc::new(()),
            failed: Cell::new(false),
            static_maps,
            invariant_residuals: maps
                .certify_host_invariance()
                .ok()
                .map(|p| p.residuals().values()),
            restore_count: 0,
            total_advanced_steps: 0,
        })
    }
    pub fn allocated_bytes(&self) -> usize {
        self.storage.allocated_bytes()
    }
    pub(super) fn initialization_timing(&self) -> crate::driver::InitializationTiming {
        self.storage.arena.initialization_timing()
    }
    pub(super) fn kernel_loads(&self) -> &[crate::driver::KernelLoad] {
        self.storage.arena.kernel_loads()
    }
    pub fn reset(&mut self) -> Result<(), ApiError> {
        self.failed.set(true);
        self.storage.reset()?;
        self.storage.verify_finite()?;
        self.failed.set(false);
        Ok(())
    }
    pub fn initialize_fields(&mut self, initial: InitialFields<'_>) -> Result<(), ApiError> {
        self.require_valid()?;
        if self.storage.steps != 0 {
            return Err(invalid("cannot initialize advanced evaluator"));
        }
        if initial.reduced.len() != if self.reduced { self.rank } else { 0 }
            || initial.reduced.iter().any(|x| !x.is_finite())
        {
            return Err(invalid("initial reduced state shape or nonfinite"));
        }
        self.failed.set(true);
        self.storage.initialize_fields(
            initial.e,
            initial.h,
            initial.he,
            initial.hh,
            initial.copper,
        )?;
        if self.reduced {
            self.storage
                .arena
                .write(self.z, &storage::f64s(initial.reduced))?;
        }
        self.failed.set(false);
        Ok(())
    }
    pub fn advance(&mut self, count: usize) -> Result<(), ApiError> {
        self.require_valid()?;
        if count == 0
            || self
                .storage
                .steps
                .checked_add(count)
                .is_none_or(|s| s > self.storage.total_steps)
        {
            return Err(invalid("step range"));
        }
        let total = self
            .total_advanced_steps
            .checked_add(count as u64)
            .ok_or_else(|| invalid("advanced step counter overflow"))?;
        self.failed.set(true);
        self.storage.advance(count)?;
        self.total_advanced_steps = total;
        self.failed.set(false);
        Ok(())
    }
    pub fn verify_finite(&self) -> Result<(), ApiError> {
        self.require_valid()?;
        self.driver_result(self.storage.verify_finite())
    }
    pub fn outputs(&self) -> Result<Outputs, ApiError> {
        self.require_valid()?;
        self.driver_result(self.storage.outputs())
    }
    pub fn diagnostic_state(&self) -> Result<DiagnosticState, ApiError> {
        self.require_valid()?;
        self.driver_result((|| {
            Ok(DiagnosticState {
                fields: self.storage.diagnostic_state()?,
                reduced_state: storage::decode64(self.storage.arena.read(self.z)?),
            })
        })())
    }
    pub fn close(self) -> Result<(), ApiError> {
        self.storage.close()
    }

    pub(super) fn take_common_preparation_s(&mut self) -> f64 {
        self.storage.take_common_preparation_s()
    }

    pub(super) fn into_storage(self) -> Result<ResidentStorage, ApiError> {
        self.require_valid()?;
        let mut storage = self.storage;
        storage.retire_stages()?;
        Ok(storage)
    }
}
