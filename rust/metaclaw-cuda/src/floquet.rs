//! Owned, precision-explicit CUDA executor for the admitted HARP Floquet experiment.
//!
//! Geometry, auxiliary incident line, modal extraction and numerical acceptance
//! remain in metaclaw-harp. This module replaces only the same Direct Yee time
//! stepping and streaming sums. There is no terminal or alternate solver.

use crate::driver::KernelArena;
use metaclaw_harp::floquet::{
    contract::ModelKind,
    modal::{C, EPS0, MU0},
    observe::PlaneDft,
    solver::{self, Plan},
    worker::{ColumnEngine, ColumnObservations},
};
use metaclaw_harp_device::floquet::{CheckView, FloquetView, LossDftView, PlaneDftView};
use metaclaw_harp_device::floquet_fast::FloquetFastView;
use metaclaw_harp_device::floquet_indexed::FloquetIndexedView;
use metaclaw_harp_device::floquet32::FloquetView32;
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

pub mod blocked_dft;
#[cfg(test)]
mod blocked_dft_native_tests;
#[cfg(test)]
mod native_guard_tests;
pub mod uniform_control;
use blocked_dft::{BlockedDftMode, Layout as Block8Layout};
pub mod uniform_loss;
use uniform_loss::UniformLossPlan;

struct UniformGuardBuffers {
    parameters: [u64; 10],
    invalid: usize,
    first_bad: usize,
    groups: usize,
}

struct Block8Buffers {
    plane_parameters: [u64; 13],
    loss_parameters: Option<[u64; 9]>,
    commit_view: usize,
    flushed_steps: usize,
    invalid: usize,
    flush_graph: usize,
    layout: Block8Layout,
}

fn dispatch_block8_flush(
    arena: &KernelArena,
    module: usize,
    blocked: &Block8Buffers,
    plane_entries: usize,
    loss_entries: usize,
) -> Result<(), String> {
    // SAFETY: Checked descriptors bind owned live rings and original unique
    // complex outputs. The single commit runs only after both observer stages.
    unsafe {
        arena
            .launch_value(
                module,
                "harp_floquet_plane_flush8",
                &blocked.plane_parameters,
                plane_entries,
                256,
            )
            .map_err(error)?;
        if let Some(parameters) = &blocked.loss_parameters {
            arena
                .launch_value(
                    module,
                    "harp_floquet_loss_flush8",
                    parameters,
                    loss_entries,
                    256,
                )
                .map_err(error)?;
        }
        arena
            .launch_descriptor(module, "harp_floquet_dft_commit8", blocked.commit_view, 1)
            .map_err(error)?;
    }
    Ok(())
}

pub const BACKEND: &str = "rust-harp-direct-yee-f64-cuda";
pub const BACKEND32: &str = "rust-harp-direct-yee-f32-cuda";

#[derive(Clone, Copy, PartialEq, Eq)]
enum Precision {
    F64,
    F32,
}
impl Precision {
    fn bytes(self) -> usize {
        if self == Self::F64 { 8 } else { 4 }
    }
    fn backend(self) -> &'static str {
        if self == Self::F64 {
            BACKEND
        } else {
            BACKEND32
        }
    }
    fn kernel_prefix(self) -> &'static str {
        if self == Self::F64 {
            "harp_floquet_"
        } else {
            "harp_floquet32_"
        }
    }
    fn encode(self, values: &[f64]) -> Vec<u8> {
        if self == Self::F64 {
            doubles(values)
        } else {
            values
                .iter()
                .flat_map(|v| (*v as f32).to_ne_bytes())
                .collect()
        }
    }
}

pub struct DiagnosticOutputs {
    pub fields: [Vec<f64>; 10],
    pub plane_integrals: Vec<C>,
    pub loss_integrals: Vec<C>,
    pub completed_steps: usize,
}

fn words(values: &[u64]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_ne_bytes()).collect()
}
fn doubles(values: &[f64]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_ne_bytes()).collect()
}
fn f64_at(bytes: &[u8], at: usize) -> f64 {
    f64::from_ne_bytes(
        bytes[at..at + 8]
            .try_into()
            .expect("admitted binary64 readback"),
    )
}
fn checked_product(values: &[usize]) -> Result<usize, String> {
    values
        .iter()
        .try_fold(1usize, |a, b| a.checked_mul(*b))
        .ok_or_else(|| "CUDA allocation size overflow".into())
}
fn bind_source_column(
    view: &mut [u64],
    source_e: [u64; 2],
    source_h: [u64; 2],
    source_k: [usize; 2],
    column: usize,
) -> Result<(), String> {
    if view.len() < 31 || column >= 4 || source_k[1] == 0 {
        return Err("invalid Floquet source descriptor binding".into());
    }
    let port = column / 2;
    view[22] = source_e[port];
    view[23] = source_h[port];
    view[26] = source_k[port] as u64;
    view[27] = (if port == 0 {
        source_k[port]
    } else {
        source_k[port] - 1
    }) as u64;
    view[28] = (column % 2) as u64;
    view[29] = (if port == 0 { -1.0f64 } else { 1.0f64 }).to_bits();
    Ok(())
}
fn error(e: metaclaw_contracts::ApiError) -> String {
    format!("CUDA Floquet {e:?}")
}

struct Builder<'a> {
    arena: &'a mut KernelArena,
    used: usize,
    cap: usize,
}
impl Builder<'_> {
    fn charge(&mut self, bytes: usize) -> Result<(), String> {
        let next = self
            .used
            .checked_add(bytes.max(1))
            .ok_or("CUDA allocation accounting overflow")?;
        if next > self.cap {
            return Err(format!(
                "CUDA resource refusal: {next} bytes exceeds admitted {}",
                self.cap
            ));
        }
        self.used = next;
        Ok(())
    }
    fn put(&mut self, bytes: &[u8]) -> Result<usize, String> {
        self.charge(bytes.len())?;
        self.arena.upload(bytes).map_err(error)
    }
    fn zeros(&mut self, bytes: usize) -> Result<usize, String> {
        self.charge(bytes)?;
        self.arena.allocate_zeroed(bytes).map_err(error)
    }
    fn pointer(&self, id: usize) -> Result<u64, String> {
        self.arena.pointer(id).map_err(error)
    }
}

pub struct CudaFloquet {
    precision: Precision,
    arena: Option<KernelArena>,
    module: usize,
    graph: usize,
    block_graph: Option<usize>,
    /// Indexed by-value descriptors capture each RHS separately. All pairs
    /// share the same explicitly reset field/history/DFT/clock allocations.
    rhs_graphs: Option<[(usize, Option<usize>); 4]>,
    checker_entry: &'static str,
    view: usize,
    view_words: Vec<u64>,
    source_e: [u64; 2],
    source_h: [u64; 2],
    dynamic: Vec<usize>,
    clock: usize,
    plane: usize,
    loss: usize,
    peaks: usize,
    invalid: usize,
    check_view: usize,
    groups: usize,
    fields: [usize; 10],
    loss_weights: Vec<f64>,
    uniform_loss: Option<UniformLossPlan>,
    uniform_guard: Option<UniformGuardBuffers>,
    blocked_dft: Option<Block8Buffers>,
    identity: Value,
    failed: bool,
}

impl CudaFloquet {
    pub fn new(
        plan: &Plan,
        image_path: &Path,
        device: i32,
        reserve_bytes: usize,
        start: Instant,
        out: &Path,
    ) -> Result<Self, String> {
        Self::new_with_dft_mode(
            plan,
            image_path,
            device,
            reserve_bytes,
            start,
            out,
            BlockedDftMode::from_environment()?,
        )
    }

    /// Typed observer choice for same-process old/new qualification pairs.
    /// This avoids mutating process-global environment while owners exist.
    pub fn new_with_dft_mode(
        plan: &Plan,
        image_path: &Path,
        device: i32,
        reserve_bytes: usize,
        start: Instant,
        out: &Path,
        dft_mode: BlockedDftMode,
    ) -> Result<Self, String> {
        let constructor_started = Instant::now();
        if std::mem::size_of::<usize>() != 8
            || std::mem::size_of::<FloquetView>() != 248
            || std::mem::size_of::<PlaneDftView>() != 72
            || std::mem::size_of::<LossDftView>() != 48
            || std::mem::size_of::<CheckView>() != 40
            || std::mem::size_of::<FloquetView32>() != 256
            || std::mem::size_of::<FloquetFastView>() != 288
        {
            return Err("CUDA Floquet descriptor ABI is not the admitted 64-bit layout".into());
        }
        solver::guard(start, plan, out)?;
        let metadata = fs::metadata(image_path).map_err(|e| format!("CUDA kernel image: {e}"))?;
        if !image_path.is_absolute() || metadata.len() == 0 || metadata.len() > 64 * 1024 * 1024 {
            return Err("CUDA requires an absolute nonempty kernel image of at most 64 MiB".into());
        }
        let image = fs::read(image_path).map_err(|e| e.to_string())?;
        let r = &plan.request;
        let precision = match r.raw["backend"].as_str() {
            Some(BACKEND) => Precision::F64,
            Some(BACKEND32) => Precision::F32,
            _ => return Err("CUDA requires an explicit supported backend/precision".into()),
        };
        let f64_batched = match std::env::var("METACLAW_FLOQUET_CUDA_F64_BATCHED")
            .ok()
            .as_deref()
        {
            None | Some("0") => false,
            Some("1") => true,
            _ => return Err("METACLAW_FLOQUET_CUDA_F64_BATCHED must be 0 or 1".into()),
        };
        let batched = precision == Precision::F32 || f64_batched;
        let reciprocal = match std::env::var("METACLAW_FLOQUET_CUDA_RECIPROCAL")
            .ok()
            .as_deref()
        {
            None | Some("0") => false,
            Some("1") => true,
            _ => return Err("METACLAW_FLOQUET_CUDA_RECIPROCAL must be 0 or 1".into()),
        };
        let indexed = match std::env::var("METACLAW_FLOQUET_CUDA_INDEXED")
            .ok()
            .as_deref()
        {
            None | Some("0") => false,
            Some("1") => true,
            _ => return Err("METACLAW_FLOQUET_CUDA_INDEXED must be 0 or 1".into()),
        };
        if indexed && (precision != Precision::F64 || reciprocal) {
            return Err("exact indexed execution requires canonical binary64 arithmetic".into());
        }
        if indexed && std::mem::size_of::<FloquetIndexedView>() != 264 {
            return Err("indexed Floquet parameter ABI is not the admitted 264 bytes".into());
        }
        let indexed_dft = match std::env::var("METACLAW_FLOQUET_CUDA_INDEXED_DFT")
            .ok()
            .as_deref()
        {
            None | Some("0") => false,
            Some("1") => true,
            _ => return Err("METACLAW_FLOQUET_CUDA_INDEXED_DFT must be 0 or 1".into()),
        };
        if indexed_dft && !indexed {
            return Err("indexed observers require exact indexed binary64 field execution".into());
        }
        let uniform_enabled = match std::env::var("METACLAW_FLOQUET_CUDA_UNIFORM_SLAB_LOSS")
            .ok()
            .as_deref()
        {
            None | Some("0") => false,
            Some("1") => true,
            _ => return Err("METACLAW_FLOQUET_CUDA_UNIFORM_SLAB_LOSS must be 0 or 1".into()),
        };
        if uniform_enabled && !(indexed && indexed_dft) {
            return Err(
                "guarded lossless slab storage requires the exact indexed field and observer image"
                    .into(),
            );
        }
        let correct_div = match std::env::var("METACLAW_FLOQUET_CUDA_CORRECT_DIV")
            .ok()
            .as_deref()
        {
            None | Some("0") => false,
            Some("1") => true,
            _ => return Err("METACLAW_FLOQUET_CUDA_CORRECT_DIV must be 0 or 1".into()),
        };
        if correct_div && !(indexed && indexed_dft && uniform_enabled) {
            return Err("correctly rounded division requires the reviewed complete indexed/guarded image policy".into());
        }
        if reciprocal && precision != Precision::F64 {
            return Err("reciprocal execution is admitted only as an explicit binary64 diagnostic/candidate".into());
        }
        dft_mode.require_policy([
            precision == Precision::F64,
            batched,
            indexed,
            indexed_dft,
            uniform_enabled,
            correct_div,
            !reciprocal,
        ])?;
        let checker_entry = if precision == Precision::F32 {
            "harp_floquet32_check"
        } else if batched {
            "harp_floquet_check_accum"
        } else {
            "harp_floquet_check"
        };
        let g = &r.grid;
        if reciprocal
            && !metaclaw_harp_device::floquet_fast::supports_u32_coordinates(g.nx, g.ny, g.nz)
        {
            return Err("CUDA resource refusal: reciprocal kernel coordinate extents exceed exact u32 bounds".into());
        }
        let cells = g.cells();
        let nxy = g.nx * g.ny;
        let nf = r.frequencies_hz.len();
        let uniform_loss = if uniform_enabled {
            UniformLossPlan::from_plan(plan)?
        } else {
            None
        };
        let loss_count = uniform_loss
            .as_ref()
            .map_or(plan.loss_indices.len(), |p| p.representative_indices.len());
        let block8_layout = if dft_mode == BlockedDftMode::Eight {
            Some(Block8Layout::checked(nxy, loss_count)?)
        } else {
            None
        };
        let groups = cells.div_ceil(256);
        let phase_entries = checked_product(&[r.steps, nf])?;
        let plane_entries = checked_product(&[12, nxy, nf])?;
        let loss_entries = checked_product(&[loss_count, nf])?;
        if [cells, nxy, plane_entries, loss_entries.max(1), groups]
            .iter()
            .any(|n| *n > u32::MAX as usize)
        {
            return Err(
                "CUDA resource refusal: one kernel launch exceeds 32-bit thread indexing".into(),
            );
        }
        let uniform_bytes = if let Some(p) = &uniform_loss {
            checked_product(&[p.original_indices.len(), 12])?
                .checked_add(checked_product(&[p.guard_groups, 12])?)
                .and_then(|v| v.checked_add(80))
                .ok_or("uniform loss guard memory overflow")?
        } else {
            0
        };
        let required = checked_product(&[cells, 10, precision.bytes()])?
            .checked_add(checked_product(&[nxy, 18, precision.bytes()])?)
            .and_then(|x| x.checked_add(checked_product(&[g.nz, 6 * precision.bytes() + 3]).ok()?))
            .and_then(|x| x.checked_add(checked_product(&[r.steps, 4, precision.bytes()]).ok()?))
            .and_then(|x| x.checked_add(checked_product(&[phase_entries, 32]).ok()?))
            .and_then(|x| x.checked_add(checked_product(&[plane_entries, 16]).ok()?))
            .and_then(|x| x.checked_add(checked_product(&[loss_entries, 16]).ok()?))
            .and_then(|x| x.checked_add(checked_product(&[loss_count, 8]).ok()?))
            .and_then(|x| {
                x.checked_add(checked_product(&[groups, if batched { 20 } else { 12 }]).ok()?)
            })
            .and_then(|x| x.checked_add(4096))
            .and_then(|x| x.checked_add(uniform_bytes))
            .and_then(|x| x.checked_add(block8_layout.map_or(0, |p| p.additional_device_bytes)))
            .ok_or("CUDA memory estimate overflow")?;
        let mut arena = KernelArena::create(device).map_err(error)?;
        let setup = (|| -> Result<Self, String> {
            let resource = arena.resource_snapshot().map_err(error)?;
            let cap = resource
                .admit_allocation(
                    required,
                    usize::try_from(r.resources.max_memory_bytes)
                        .map_err(|_| "CUDA memory cap address range")?,
                    reserve_bytes,
                )
                .map_err(error)?;
            let module = arena.load_image(&image).map_err(error)?;
            let kernel_route = arena.module_load_route(module).map_err(error)?;
            let mut b = Builder {
                arena: &mut arena,
                used: 0,
                cap,
            };
            let mut dynamic = Vec::new();
            let mut fields = [0; 10];
            for field in &mut fields {
                *field = b.zeros(checked_product(&[cells, precision.bytes()])?)?;
                dynamic.push(*field);
            }
            let (ca, cb) = plan.electric_coefficients();
            let ca = b.put(&precision.encode(ca))?;
            let cb = b.put(&precision.encode(cb))?;
            let (pe, ph) = plan.profiles();
            let profile = |values: &[solver::Profile]| {
                values
                    .iter()
                    .flat_map(|p| [p.inv_kappa, p.b, p.c])
                    .collect::<Vec<_>>()
            };
            let pe = b.put(&precision.encode(&profile(pe)))?;
            let ph = b.put(&precision.encode(&profile(ph)))?;
            let kinds: Vec<u8> = plan
                .z_kinds()
                .iter()
                .flat_map(|v| v.iter().map(|x| *x as u8))
                .collect();
            let kinds = b.put(&kinds)?;
            let mut source_e = [0; 2];
            let mut source_h = [0; 2];
            for port in 0..2 {
                let (e, h) = if precision == Precision::F64 {
                    let (e, h) = if reciprocal {
                        solver::incident_waveforms_reciprocal_bounded(plan, port, start, out)?
                    } else {
                        solver::incident_waveforms_bounded(plan, port, start, out)?
                    };
                    (doubles(&e), doubles(&h))
                } else {
                    let (e, h) = solver::incident_waveforms_f32_bounded(plan, port, start, out)?;
                    (
                        e.iter().flat_map(|v| v.to_ne_bytes()).collect::<Vec<_>>(),
                        h.iter().flat_map(|v| v.to_ne_bytes()).collect::<Vec<_>>(),
                    )
                };
                if e.len() != r.steps * precision.bytes() || h.len() != r.steps * precision.bytes()
                {
                    return Err("auxiliary source clock coverage mismatch".into());
                }
                let e_id = b.put(&e)?;
                let h_id = b.put(&h)?;
                source_e[port] = b.pointer(e_id)?;
                source_h[port] = b.pointer(h_id)?;
            }
            let clock = b.zeros(8)?;
            dynamic.push(clock);
            let mut view_words = vec![
                g.nx as u64,
                g.ny as u64,
                g.nz as u64,
                g.dx.to_bits(),
                g.dy.to_bits(),
                g.dz.to_bits(),
                r.dt_s.to_bits(),
            ];
            for id in fields {
                view_words.push(b.pointer(id)?);
            }
            view_words.extend([
                b.pointer(ca)?,
                b.pointer(cb)?,
                b.pointer(pe)?,
                b.pointer(ph)?,
                b.pointer(kinds)?,
                source_e[0],
                source_h[0],
                b.pointer(clock)?,
                r.steps as u64,
                plan.source_k[0] as u64,
                plan.source_k[0] as u64,
                0,
                (-1.0f64).to_bits(),
                u64::from(r.control == ModelKind::SolidPec),
            ]);
            if view_words.len() != 31 {
                return Err("FloquetView word layout".into());
            }
            if precision == Precision::F32 {
                let h = ((r.dt_s / MU0) as f32).to_bits();
                let e = ((r.dt_s / EPS0) as f32).to_bits();
                view_words.push(u64::from(h) | (u64::from(e) << 32));
            }
            if reciprocal {
                view_words.extend([
                    g.dx.recip().to_bits(),
                    g.dy.recip().to_bits(),
                    g.dz.recip().to_bits(),
                    (r.dt_s / MU0).to_bits(),
                    (r.dt_s / EPS0).to_bits(),
                ]);
            }
            let view = b.put(&words(&view_words))?;
            let mut ephase = Vec::with_capacity(phase_entries * 16);
            let mut hphase = Vec::with_capacity(phase_entries * 16);
            for step in 0..r.steps {
                if step % 256 == 0 {
                    solver::guard(start, plan, out)?;
                }
                for &f in &r.frequencies_hz {
                    for (magnetic, destination) in [(false, &mut ephase), (true, &mut hphase)] {
                        let value = metaclaw_harp::observe::phase(f, step, r.dt_s, magnetic);
                        destination.extend((value.re * r.dt_s).to_ne_bytes());
                        destination.extend((value.im * r.dt_s).to_ne_bytes());
                    }
                }
            }
            let ephase = b.put(&ephase)?;
            let hphase = b.put(&hphase)?;
            let plane = b.zeros(checked_product(&[plane_entries, 16])?)?;
            dynamic.push(plane);
            let plane_words = [
                b.pointer(view)?,
                plan.monitor_k[0] as u64,
                plan.monitor_k[1] as u64,
                b.pointer(ephase)?,
                b.pointer(hphase)?,
                b.pointer(plane)?,
                nf as u64,
                0,
                r.steps as u64,
            ];
            let plane_view = b.put(&words(&plane_words))?;
            let plane_parameters = if indexed_dft {
                Some(
                    metaclaw_harp_device::floquet_spectral_indexed::plane_parameter_words(
                        &plane_words,
                        nxy,
                    )
                    .map_err(|e| e.to_string())?,
                )
            } else {
                None
            };
            let indices: Vec<u64> = if let Some(p) = &uniform_loss {
                p.representative_indices.clone()
            } else {
                plan.loss_indices
                    .iter()
                    .map(|&(c, q, _)| (c * cells + q) as u64)
                    .collect()
            };
            let indices = b.put(&words(&indices))?;
            let loss = b.zeros(checked_product(&[loss_entries, 16])?)?;
            dynamic.push(loss);
            let loss_words = [
                b.pointer(view)?,
                b.pointer(indices)?,
                b.pointer(ephase)?,
                b.pointer(loss)?,
                loss_count as u64,
                nf as u64,
            ];
            let loss_view = b.put(&words(&loss_words))?;
            let loss_parameters = if indexed_dft && loss_entries > 0 {
                Some(
                    metaclaw_harp_device::floquet_spectral_indexed::loss_parameter_words(
                        &loss_words,
                    )
                    .map_err(|e| e.to_string())?,
                )
            } else {
                None
            };
            let mut blocked_dft = if let Some(layout) = block8_layout {
                let history = b.zeros(layout.plane_history_bytes)?;
                let flushed_steps = b.zeros(8)?;
                let invalid = b.zeros(4)?;
                dynamic.extend([history, flushed_steps, invalid]);
                let plane_parameters =
                    metaclaw_harp_device::floquet_blocked_dft::plane_parameter_words(
                        &plane_words,
                        nxy,
                        b.pointer(history)?,
                        b.pointer(flushed_steps)?,
                    )
                    .map_err(|e| e.to_string())?;
                let loss_parameters = if loss_count != 0 {
                    let history = b.zeros(layout.loss_history_bytes)?;
                    dynamic.push(history);
                    Some(
                        metaclaw_harp_device::floquet_blocked_dft::loss_parameter_words(
                            &loss_words,
                            b.pointer(history)?,
                            b.pointer(flushed_steps)?,
                        )
                        .map_err(|e| e.to_string())?,
                    )
                } else {
                    None
                };
                let commit_view = b.put(&words(&[
                    b.pointer(view)?,
                    b.pointer(flushed_steps)?,
                    b.pointer(invalid)?,
                ]))?;
                Some(Block8Buffers {
                    plane_parameters,
                    loss_parameters,
                    commit_view,
                    flushed_steps,
                    invalid,
                    flush_graph: 0,
                    layout,
                })
            } else {
                None
            };
            let uniform_guard = if let Some(p) = &uniform_loss {
                let original = b.put(&words(&p.original_indices))?;
                let mapping = b.put(
                    &p.support_group
                        .iter()
                        .flat_map(|v| v.to_ne_bytes())
                        .collect::<Vec<_>>(),
                )?;
                let invalid = b.zeros(checked_product(&[p.guard_groups, 4])?)?;
                let first_bad = b.zeros(checked_product(&[p.guard_groups, 8])?)?;
                dynamic.extend([invalid, first_bad]);
                let parameters = metaclaw_harp_device::floquet_uniform_loss::parameter_words(&[
                    b.pointer(view)?,
                    b.pointer(original)?,
                    b.pointer(indices)?,
                    b.pointer(mapping)?,
                    b.pointer(invalid)?,
                    b.pointer(first_bad)?,
                    p.original_indices.len() as u64,
                    p.guard_groups as u64,
                    0,
                    r.steps as u64,
                ])
                .map_err(|e| e.to_string())?;
                Some(UniformGuardBuffers {
                    parameters,
                    invalid,
                    first_bad,
                    groups: p.guard_groups,
                })
            } else {
                None
            };
            let peaks = b.zeros(checked_product(&[groups, 8, if batched { 2 } else { 1 }])?)?;
            let invalid = b.zeros(checked_product(&[groups, 4])?)?;
            dynamic.extend([peaks, invalid]);
            let check_view = b.put(&words(&[
                b.pointer(view)?,
                b.pointer(peaks)?,
                b.pointer(invalid)?,
                groups as u64,
                (MU0 / EPS0).sqrt().to_bits(),
            ]))?;
            if let Some(blocked) = &mut blocked_dft {
                b.arena.begin_capture().map_err(error)?;
                dispatch_block8_flush(b.arena, module, blocked, plane_entries, loss_entries)?;
                blocked.flush_graph = b.arena.end_capture().map_err(error)?;
            }
            let used = b.used;
            let h_entry = if correct_div {
                "harp_floquet_h_correct_div".into()
            } else if indexed {
                "harp_floquet_h_indexed".into()
            } else if reciprocal {
                "harp_floquet_h_fast".into()
            } else {
                format!("{}h", precision.kernel_prefix())
            };
            let e_entry = if correct_div {
                "harp_floquet_e_correct_div".into()
            } else if indexed {
                "harp_floquet_e_indexed".into()
            } else if reciprocal {
                "harp_floquet_e_fast".into()
            } else {
                format!("{}e", precision.kernel_prefix())
            };
            // SAFETY: Each descriptor has the exact checked repr(C) word ABI,
            // all pointers name this arena's live allocations of admitted sizes,
            // and ordered stages have disjoint per-cell writers. Only clock is
            // shared across stages, read before the final one-thread increment.
            let dispatch =
                |arena: &KernelArena, parameters: Option<&[u64]>| -> Result<(), String> {
                    // SAFETY: The checked descriptors above bind this arena's live
                    // arrays and ordered, uniquely written field/DFT destinations.
                    unsafe {
                        if let Some(parameters) = parameters {
                            arena
                                .launch_value(module, &h_entry, parameters, cells, 256)
                                .map_err(error)?;
                            arena
                                .launch_value(module, &e_entry, parameters, cells, 256)
                                .map_err(error)?;
                        } else {
                            arena
                                .launch_descriptor(module, &h_entry, view, cells)
                                .map_err(error)?;
                            arena
                                .launch_descriptor(module, &e_entry, view, cells)
                                .map_err(error)?;
                        }
                        if let Some(blocked) = &blocked_dft {
                            arena
                                .launch_value(
                                    module,
                                    "harp_floquet_plane_copy8",
                                    &blocked.plane_parameters,
                                    blocked.layout.plane_samples,
                                    256,
                                )
                                .map_err(error)?;
                        } else if let Some(parameters) = &plane_parameters {
                            arena
                                .launch_value(
                                    module,
                                    "harp_floquet_plane_dft_indexed",
                                    parameters,
                                    plane_entries,
                                    256,
                                )
                                .map_err(error)?;
                        } else {
                            arena
                                .launch_descriptor(
                                    module,
                                    &format!("{}plane_dft", precision.kernel_prefix()),
                                    plane_view,
                                    plane_entries,
                                )
                                .map_err(error)?;
                        }
                        if loss_entries > 0 {
                            if let Some(guard) = &uniform_guard {
                                arena
                                    .launch_value(
                                        module,
                                        "harp_floquet_uniform_loss_guard",
                                        &guard.parameters,
                                        guard.groups,
                                        256,
                                    )
                                    .map_err(error)?;
                            }
                            if let Some(blocked) = &blocked_dft {
                                arena
                                    .launch_value(
                                        module,
                                        "harp_floquet_loss_copy8",
                                        blocked
                                            .loss_parameters
                                            .as_ref()
                                            .ok_or("block8 missing loss descriptor")?,
                                        loss_count,
                                        256,
                                    )
                                    .map_err(error)?;
                            } else if let Some(parameters) = &loss_parameters {
                                arena
                                    .launch_value(
                                        module,
                                        "harp_floquet_loss_dft_indexed",
                                        parameters,
                                        loss_entries,
                                        256,
                                    )
                                    .map_err(error)?;
                            } else {
                                arena
                                    .launch_descriptor(
                                        module,
                                        &format!("{}loss_dft", precision.kernel_prefix()),
                                        loss_view,
                                        loss_entries,
                                    )
                                    .map_err(error)?;
                            }
                        }
                        arena
                            .launch_descriptor(
                                module,
                                &format!("{}step", precision.kernel_prefix()),
                                view,
                                1,
                            )
                            .map_err(error)?;
                    }
                    Ok(())
                };
            let capture = |arena: &mut KernelArena,
                           parameters: Option<&[u64]>|
             -> Result<(usize, Option<usize>), String> {
                arena.begin_capture().map_err(error)?;
                dispatch(arena, parameters)?;
                let graph = arena.end_capture().map_err(error)?;
                let block_graph = if batched {
                    arena.begin_capture().map_err(error)?;
                    for step in 0..128 {
                        dispatch(arena, parameters)?;
                        if let Some(blocked) = &blocked_dft
                            && blocked_dft::tail_flush_due(step + 1)
                        {
                            dispatch_block8_flush(
                                arena,
                                module,
                                blocked,
                                plane_entries,
                                loss_entries,
                            )?;
                        }
                        if (step + 1) % 32 == 0 {
                            // SAFETY: The same admitted checker has independent
                            // outputs per group; resident peak/flags accumulate
                            // after complete ordered steps on this owned stream.
                            unsafe {
                                arena
                                    .launch_descriptor(module, checker_entry, check_view, groups)
                                    .map_err(error)?;
                            }
                        }
                    }
                    Some(arena.end_capture().map_err(error)?)
                } else {
                    None
                };
                Ok((graph, block_graph))
            };
            let rhs_graphs: Option<[(usize, Option<usize>); 4]> = if indexed {
                let mut pairs = Vec::with_capacity(4);
                for column in 0..4 {
                    let mut column_view = view_words.clone();
                    bind_source_column(
                        &mut column_view,
                        source_e,
                        source_h,
                        plan.source_k,
                        column,
                    )?;
                    let indexed_parameters =
                        metaclaw_harp_device::floquet_indexed::parameter_words(&column_view)
                            .map_err(|e| e.to_string())?;
                    let parameters = if correct_div {
                        metaclaw_harp_device::floquet_correct_div::correct_parameter_words(
                            &indexed_parameters,
                        )
                        .map_err(|e| e.to_string())?
                        .to_vec()
                    } else {
                        indexed_parameters.to_vec()
                    };
                    pairs.push(capture(b.arena, Some(&parameters))?);
                }
                Some(pairs.try_into().map_err(|_| "indexed RHS graph roster")?)
            } else {
                None
            };
            let (graph, block_graph) = if let Some(pairs) = &rhs_graphs {
                pairs[0]
            } else {
                capture(b.arena, None)?
            };
            let identity = json!({"backend":precision.backend(),"executor":"native Rust-authored CUDA SI Cartesian Yee Direct, periodic XY/Z-only CPML, no terminal", "device_ordinal":device,"device_name":resource.device_name,"image_path":image_path,"image_bytes":metadata.len(),"kernel_load_route":kernel_route,"precision":if precision==Precision::F64 {"float64 fields/histories, complex128 DFTs"}else{"float32 fields/histories, complex128 DFTs"},"arithmetic":"separate round-to-nearest operations; no FMA", "gpu_resources":{"completion_fenced":false,"owned_allocations_freed":false,"peak_allocated_bytes":used,"admitted_cap_bytes":cap,"reserve_device_bytes":reserve_bytes,"free_bytes_before_allocations":resource.free_bytes},"source_waveforms":"precision-matched bounded CPU auxiliary Yee incident line, independent per port; same source for each global polarization"});
            let mut identity = identity;
            identity["execution_policy"] = json!({"batched_fences":batched,"resident_checker":checker_entry,"physical_steps_per_graph":if batched {128}else{1},"resident_check_interval_steps":32,"maximum_fence_batch_steps":if batched {4096}else{32},"target_fence_batch_wall_s":if batched {Some(2.0)}else{None}});
            identity["execution_policy"]["reciprocal_metrics"] = json!(reciprocal);
            identity["execution_policy"]["exact_integer_indexing"] = json!(indexed);
            identity["execution_policy"]["exact_integer_observer_indexing"] = json!(indexed_dft);
            identity["execution_policy"]["guarded_lossless_slab_spectra"] =
                json!(uniform_loss.is_some());
            identity["execution_policy"]["correctly_rounded_division"] = json!(correct_div);
            if correct_div {
                identity["arithmetic"] = json!(
                    "IEEE round-to-nearest binary64 division: precomputed RN reciprocal plus residual/correction FMA only inside the proven normal domain; canonical div.rn outside; every other field/CPML/source operation unchanged and uncontracted"
                );
                identity["division_method_reference"] = json!(
                    "Brisebarre, Muller, Raina, IEEE Transactions on Computers 53(8), 2004, Theorem1/Algorithm1; bounded-domain proof retained with executor"
                );
            }
            if let Some(p) = &uniform_loss {
                identity["volume_observer"] = json!({"storage":"guarded lossless (component,z) electric DFT deduplication; full 3D fields and full XY plane DFTs unchanged", "original_supports":p.original_indices.len(),"representative_supports":p.representative_indices.len(),"guard_groups":p.guard_groups,"guard_interval_steps":1,"guard_comparison":"finite f64 bit equality at every original conductive E support and sampled clock; sticky rejection", "power_quadrature":"virtual expansion in exact original support and sigma*dV weight order; no extra normalization", "automatic_fallback":false});
            }
            identity["execution_policy"]["independent_rhs_graphs"] =
                json!(if indexed { 4 } else { 1 });
            identity["execution_policy"]["field_kernels"] = json!([h_entry, e_entry]);
            if reciprocal {
                identity["arithmetic"] = json!(
                    "binary64 delta*reciprocal-spacing and precomputed dt/mu,dt/eps; exact u32 coordinate bounds; separate RN operations, no FMA; operator rounding requires frozen qualification"
                );
            }
            if let Some(blocked) = &blocked_dft {
                identity["blocked_dft"] = json!({"schema":"metaclaw.harp-exact-block8-observer/1",
                    "candidate_qualification_only":true,"physical_acceptance":false,"block_samples":8,
                    "plane_samples":blocked.layout.plane_samples,"actual_loss_supports":loss_count,
                    "plane_history_bytes":blocked.layout.plane_history_bytes,
                    "loss_history_bytes":blocked.layout.loss_history_bytes,
                    "additional_device_bytes":blocked.layout.additional_device_bytes,
                    "plane_descriptor_bytes":104,"loss_descriptor_bytes":72,"commit_descriptor_bytes":24,
                    "accumulation":"unchanged chronological separate binary64 mul.rn/add.rn terms; E(n+1), H(n+1/2), original phase table",
                    "schedule":"raw COPY before original increment; FLUSH after each eight increments and before final/prefix readback; ordered COMMIT",
                    "all_rhs_reset":true,"automatic_fallback":false});
            }
            identity["constructor_wall_seconds"] =
                json!(constructor_started.elapsed().as_secs_f64());
            // The owner is moved out below, after the setup closure's mutable
            // borrow has ended. This placeholder is never executed or returned.
            Ok(Self {
                precision,
                arena: None,
                module,
                graph,
                block_graph,
                rhs_graphs,
                checker_entry,
                view,
                view_words,
                source_e,
                source_h,
                dynamic,
                clock,
                plane,
                loss,
                peaks,
                invalid,
                check_view,
                groups,
                fields,
                loss_weights: if uniform_loss.is_none() {
                    plan.loss_indices.iter().map(|x| x.2).collect()
                } else {
                    Vec::new()
                },
                uniform_loss,
                uniform_guard,
                blocked_dft,
                identity,
                failed: false,
            })
        })();
        match setup {
            Ok(mut value) => {
                value.arena = Some(arena);
                Ok(value)
            }
            Err(reason) => match arena.close() {
                Ok(()) => Err(format!("{reason}; partial CUDA owner explicitly closed")),
                Err(cleanup) => Err(format!(
                    "{reason}; partial CUDA cleanup failed: {cleanup:?}"
                )),
            },
        }
    }

    fn flush_block8(&self, arena: &KernelArena) -> Result<(), String> {
        if let Some(blocked) = &self.blocked_dft {
            arena.replay(blocked.flush_graph).map_err(error)?;
        }
        Ok(())
    }

    fn check_block8(&self, arena: &KernelArena, completed: usize) -> Result<(), String> {
        if let Some(blocked) = &self.blocked_dft {
            let invalid = arena.read(blocked.invalid).map_err(error)?;
            let marker = arena.read(blocked.flushed_steps).map_err(error)?;
            if invalid.as_slice() != [0, 0, 0, 0] {
                return Err("block8 DFT pending-range guard failed; no fallback".into());
            }
            let marker = u64::from_ne_bytes(
                marker
                    .as_slice()
                    .try_into()
                    .map_err(|_| "block8 marker shape")?,
            );
            let clock = arena.read(self.clock).map_err(error)?;
            let clock = u64::from_ne_bytes(
                clock
                    .as_slice()
                    .try_into()
                    .map_err(|_| "block8 field clock shape")?,
            );
            if marker != clock || clock != completed as u64 {
                return Err(
                    "block8 DFT final/prefix marker did not cover the exact field clock".into(),
                );
            }
        }
        Ok(())
    }

    /// Explicit diagnostic only; production never reads full-volume histories.
    pub fn diagnostic_fields(&self) -> Result<[Vec<f64>; 10], String> {
        let arena = self.arena.as_ref().ok_or("CUDA owner already closed")?;
        let mut arrays = Vec::with_capacity(10);
        for id in self.fields {
            let bytes = arena.read(id).map_err(error)?;
            arrays.push(if self.precision == Precision::F64 {
                bytes
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|x| f64::from_ne_bytes(*x))
                    .collect()
            } else {
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|v| f64::from(f32::from_ne_bytes(*v)))
                    .collect()
            });
        }
        arrays
            .try_into()
            .map_err(|_| "diagnostic field roster".into())
    }

    fn check_uniform_guard(&self, arena: &KernelArena) -> Result<(), String> {
        if let Some(guard) = &self.uniform_guard {
            let flags = arena.read(guard.invalid).map_err(error)?;
            if flags
                .as_chunks::<4>()
                .0
                .iter()
                .any(|v| u32::from_ne_bytes(*v) != 0)
            {
                let samples = arena.read(guard.first_bad).map_err(error)?;
                let first = samples
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|v| u64::from_ne_bytes(*v))
                    .filter(|v| *v != 0)
                    .min();
                return Err(format!(
                    "guarded lossless slab observer rejected nonfinite/nonuniform support at E sample {first:?}; no in-run fallback"
                ));
            }
        }
        Ok(())
    }

    /// Native parity diagnostic only. This resets and advances an explicitly
    /// bounded prefix of the admitted experiment, then fences and returns its
    /// actual state and raw DFTs. Incomplete prefixes never become physical
    /// results and never pass through production finalization.
    pub fn diagnostic_advance(
        &mut self,
        p: &Plan,
        column: usize,
        count: usize,
        start: Instant,
        out: &Path,
    ) -> Result<DiagnosticOutputs, String> {
        let result = self.diagnostic_advance_inner(p, column, count, start, out);
        if result.is_err() && self.blocked_dft.is_some() {
            self.failed = true;
        }
        result
    }

    fn diagnostic_advance_inner(
        &mut self,
        p: &Plan,
        column: usize,
        count: usize,
        start: Instant,
        out: &Path,
    ) -> Result<DiagnosticOutputs, String> {
        if self.failed || column >= 4 || count == 0 || count > p.request.steps {
            return Err("invalid CUDA parity prefix or failed owner".into());
        }
        solver::guard(start, p, out)?;
        let arena = self.arena.as_ref().ok_or("CUDA owner already closed")?;
        arena.synchronize().map_err(error)?;
        for &id in &self.dynamic {
            arena.zero(id).map_err(error)?;
        }
        bind_source_column(
            &mut self.view_words,
            self.source_e,
            self.source_h,
            p.source_k,
            column,
        )?;
        let (graph, block_graph) = self
            .rhs_graphs
            .as_ref()
            .map(|pairs| pairs[column])
            .unwrap_or((self.graph, self.block_graph));
        arena
            .write(self.view, &words(&self.view_words))
            .map_err(error)?;
        let mut done = 0;
        while done < count {
            if done % 128 == 0 {
                arena.synchronize().map_err(error)?;
                solver::guard(start, p, out)?;
            }
            if let Some(block) = block_graph.filter(|_| count - done >= 128) {
                arena.replay(block).map_err(error)?;
                done += 128;
            } else {
                arena.replay(graph).map_err(error)?;
                done += 1;
                if blocked_dft::tail_flush_due(done) {
                    self.flush_block8(arena)?;
                }
            }
        }
        self.flush_block8(arena)?;
        arena.synchronize().map_err(error)?;
        self.check_uniform_guard(arena)?;
        self.check_block8(arena, count)?;
        let raw_clock = arena.read(self.clock).map_err(error)?;
        let actual = u64::from_ne_bytes(
            raw_clock
                .as_slice()
                .try_into()
                .map_err(|_| "diagnostic GPU clock shape")?,
        ) as usize;
        if actual != count {
            return Err("diagnostic GPU clock did not cover prefix".into());
        }
        let read_complex = |id| -> Result<Vec<C>, String> {
            let bytes = arena.read(id).map_err(error)?;
            Ok(bytes
                .as_chunks::<16>()
                .0
                .iter()
                .map(|x| C::new(f64_at(x, 0), f64_at(x, 8)))
                .collect())
        };
        let compact_loss = read_complex(self.loss)?;
        let loss_integrals = if let Some(uniform) = &self.uniform_loss {
            uniform.expand_for_diagnostic(
                &compact_loss,
                p.request.frequencies_hz.len(),
                16_777_216,
            )?
        } else {
            compact_loss
        };
        Ok(DiagnosticOutputs {
            fields: self.diagnostic_fields()?,
            plane_integrals: read_complex(self.plane)?,
            loss_integrals,
            completed_steps: actual,
        })
    }

    fn run(
        &mut self,
        p: &Plan,
        column: usize,
        start: Instant,
        out: &Path,
    ) -> Result<ColumnObservations, String> {
        if self.failed || column >= 4 {
            return Err("CUDA owner failed or invalid source column".into());
        }
        solver::guard(start, p, out)?;
        let reset_started = Instant::now();
        let arena = self.arena.as_ref().ok_or("CUDA owner already closed")?;
        arena.synchronize().map_err(error)?;
        for &id in &self.dynamic {
            arena.zero(id).map_err(error)?;
        }
        bind_source_column(
            &mut self.view_words,
            self.source_e,
            self.source_h,
            p.source_k,
            column,
        )?;
        let (graph, block_graph) = self
            .rhs_graphs
            .as_ref()
            .map(|pairs| pairs[column])
            .unwrap_or((self.graph, self.block_graph));
        arena
            .write(self.view, &words(&self.view_words))
            .map_err(error)?;
        arena.synchronize().map_err(error)?;
        let r = &p.request;
        let reset_wall_s = reset_started.elapsed().as_secs_f64();
        let g = &r.grid;
        let mut completed = 0;
        let mut peak = 0.0f64;
        let mut late = 0.0f64;
        let mut progress = Instant::now();
        let mut batch_steps = if block_graph.is_some() { 128 } else { 32 };
        let mut batches = 0usize;
        let mut enqueued_graphs = 0usize;
        let mut submit_s = 0.0;
        let mut fence_s = 0.0;
        let mut readback_s = 0.0;
        while completed < r.steps {
            solver::guard(start, p, out)?;
            let batch_started = Instant::now();
            let end = (completed + batch_steps).min(r.steps);
            let batch_count = end - completed;
            let submitted = Instant::now();
            let mut queued = completed;
            if let Some(block) = block_graph {
                while end - queued >= 128 {
                    arena.replay(block).map_err(error)?;
                    queued += 128;
                    enqueued_graphs += 1;
                }
            }
            for step in queued..end {
                arena.replay(graph).map_err(error)?;
                enqueued_graphs += 1;
                if blocked_dft::tail_flush_due(step + 1) {
                    self.flush_block8(arena)?;
                }
                if block_graph.is_some() && ((step + 1) % 32 == 0 || step + 1 == r.steps) {
                    // SAFETY: Independent resident group outputs follow a
                    // completed ordered step; no field/source/DFT writes occur.
                    unsafe {
                        arena
                            .launch_descriptor(
                                self.module,
                                self.checker_entry,
                                self.check_view,
                                self.groups,
                            )
                            .map_err(error)?;
                    }
                }
            }
            // SAFETY: CheckView references the same admitted fields and one
            // independent peak/flag output for each 256-cell scan group.
            if block_graph.is_none() {
                // SAFETY: The validated F64 CheckView references live fields
                // and one independent output pair for each admitted group.
                unsafe {
                    arena
                        .launch_descriptor(
                            self.module,
                            self.checker_entry,
                            self.check_view,
                            self.groups,
                        )
                        .map_err(error)?;
                }
            }
            // A final partial ring is committed before this batch's fenced
            // diagnostics/readback. Aligned full blocks make this idempotent.
            self.flush_block8(arena)?;
            submit_s += submitted.elapsed().as_secs_f64();
            let waited = Instant::now();
            arena.synchronize().map_err(error)?;
            fence_s += waited.elapsed().as_secs_f64();
            let read_started = Instant::now();
            self.check_uniform_guard(arena)?;
            self.check_block8(arena, end)?;
            let invalid = arena.read(self.invalid).map_err(error)?;
            if invalid
                .as_chunks::<4>()
                .0
                .iter()
                .any(|x| u32::from_ne_bytes(*x) != 0)
            {
                return Err("CUDA nonfinite field / instability".into());
            }
            let peaks = arena.read(self.peaks).map_err(error)?;
            readback_s += read_started.elapsed().as_secs_f64();
            let current = peaks[..self.groups * 8]
                .as_chunks::<8>()
                .0
                .iter()
                .map(|x| f64::from_ne_bytes(*x))
                .fold(0.0f64, f64::max);
            if !current.is_finite() || current > 1e10 {
                return Err("CUDA field growth exceeds stability guard".into());
            }
            peak = peak.max(current);
            completed = end;
            if block_graph.is_some() {
                late = peaks[self.groups * 8..]
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|v| f64::from_ne_bytes(*v))
                    .fold(0.0f64, f64::max);
                let elapsed = batch_started.elapsed().as_secs_f64().max(1e-6);
                // Batch duration includes readback/driver overhead; this is a
                // conservative wall-time estimate, not a device speed claim.
                let target = ((batch_count as f64 / elapsed * 2.0 / 128.0).floor() as usize)
                    .clamp(1, 32)
                    * 128;
                batch_steps = target.min(4096);
            } else if completed > r.steps * 9 / 10 {
                late = late.max(current);
            }
            batches += 1;
            solver::guard(start, p, out)?;
            if progress.elapsed().as_secs_f64() > 5.0 || completed == r.steps {
                let record = json!({"status":"running","backend":self.precision.backend(),"case_id":r.case_id,"control_id":r.control.control_id(),"source_id":metaclaw_harp::floquet::contract::SOURCE_COLUMNS[column],"completed_steps":completed,"requested_steps":r.steps,"peak_field":peak,"wall_seconds":start.elapsed().as_secs_f64()});
                metaclaw_harp::floquet::worker::atomic_json(&out.join("state.json"), &record)?;
                eprintln!("{record}");
                progress = Instant::now();
            }
        }
        let clock = arena.read(self.clock).map_err(error)?;
        if u64::from_ne_bytes(
            clock
                .as_slice()
                .try_into()
                .map_err(|_| "GPU source clock shape")?,
        ) != r.steps as u64
        {
            return Err("GPU source clock did not complete admitted steps".into());
        }
        let plane_started = Instant::now();
        let plane_bytes = arena.read(self.plane).map_err(error)?;
        let nxy = g.nx * g.ny;
        let mut integrals = Vec::with_capacity(r.frequencies_hz.len() * 12);
        for field in plane_bytes.chunks_exact(nxy * 16) {
            integrals.push(
                field
                    .as_chunks::<16>()
                    .0
                    .iter()
                    .map(|x| C::new(f64_at(x, 0), f64_at(x, 8)))
                    .collect(),
            );
        }
        drop(plane_bytes);
        let spectra = PlaneDft::from_integrals(
            r.frequencies_hz.clone(),
            g.nx,
            g.ny,
            p.monitor_k,
            0,
            r.steps,
            r.dt_s,
            completed,
            integrals,
            r.resources.max_memory_bytes,
        )?
        .finalize(g.dx, g.dy)?;
        let plane_finalize_s = plane_started.elapsed().as_secs_f64();
        solver::guard(start, p, out)?;
        let loss_started = Instant::now();
        let loss = arena.read(self.loss).map_err(error)?;
        let loss_spectral_watts = if let Some(uniform) = &self.uniform_loss {
            let compact: Vec<C> = loss
                .as_chunks::<16>()
                .0
                .iter()
                .map(|v| C::new(f64_at(v, 0), f64_at(v, 8)))
                .collect();
            uniform.spectral_watts_bounded(&compact, r.frequencies_hz.len(), || {
                solver::guard(start, p, out)
            })?
        } else {
            let count = self.loss_weights.len();
            let mut watts_by_frequency = vec![0.0; r.frequencies_hz.len()];
            for (fi, watts) in watts_by_frequency.iter_mut().enumerate() {
                solver::guard(start, p, out)?;
                for (q, &weight) in self.loss_weights.iter().enumerate() {
                    let at = (fi * count + q) * 16;
                    let re = f64_at(&loss, at);
                    let im = f64_at(&loss, at + 8);
                    if !re.is_finite() || !im.is_finite() {
                        return Err("nonfinite CUDA conductive spectra".into());
                    }
                    *watts += 0.5 * weight * (re * re + im * im);
                }
            }
            watts_by_frequency
        };
        if let Some(uniform) = &self.uniform_loss {
            if self.identity.get("volume_guard_columns").is_none() {
                self.identity["volume_guard_columns"] = json!([]);
            }
            self.identity["volume_guard_columns"].as_array_mut().expect("guard column records").push(json!({
                "source_column":column,"completed_e_samples":completed,"original_supports_per_sample":uniform.original_indices.len(),
                "every_sample_bitwise_guard_passed":true,"sticky_flags_clear":true,"first_bad_sample":null,
                "expanded_dft_convention":"same value and summation recurrence as every original conductive support; original power-quadrature order preserved"
            }));
        }
        self.identity["gpu_resources"]["completion_fenced"] = json!(true);
        let phase_record = json!({"source_column":column,"reset_and_upload_wall_s":reset_wall_s,"graph_enqueue_wall_s":submit_s,"explicit_completion_wait_wall_s":fence_s,"diagnostic_readback_with_internal_fences_wall_s":readback_s,"plane_readback_and_cpu_fft_flux_wall_s":plane_finalize_s,"loss_readback_and_cpu_reduce_wall_s":loss_started.elapsed().as_secs_f64(),"completion_batches":batches,"graph_replays":enqueued_graphs,"synchronization_calls_including_readback_fences":3*batches+6,"resident_check_interval_steps":32,"initial_fence_steps":if self.block_graph.is_some() {128}else{32},"maximum_fence_steps":if self.block_graph.is_some() {4096}else{32},"adaptive_fence_target_wall_s":if self.block_graph.is_some() {Some(2.0)}else{None},"actual_completed_steps":completed});
        if self.identity.get("column_phase_timings").is_none() {
            self.identity["column_phase_timings"] = json!([]);
        }
        self.identity["column_phase_timings"]
            .as_array_mut()
            .expect("timing array")
            .push(phase_record);
        Ok(ColumnObservations {
            spectra,
            loss_spectral_watts,
            completed_steps: completed,
            peak_field: peak,
            late_time_residual: if peak > 0.0 {
                late / peak
            } else {
                f64::INFINITY
            },
        })
    }
}

impl ColumnEngine for CudaFloquet {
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
        }
        result
    }
    fn close(&mut self) -> Result<Value, String> {
        let close_started = Instant::now();
        let Some(arena) = self.arena.take() else {
            return Ok(
                json!({"already_closed":true,"gpu_resources":self.identity["gpu_resources"]}),
            );
        };
        match arena.close() {
            Ok(()) => {
                self.identity["explicit_close_wall_seconds"] =
                    json!(close_started.elapsed().as_secs_f64());
                self.identity["gpu_resources"]["completion_fenced"] = json!(true);
                self.identity["gpu_resources"]["owned_allocations_freed"] = json!(true);
                Ok(json!({"explicit_close":true,"gpu_resources":self.identity["gpu_resources"]}))
            }
            Err(e) => {
                self.identity["explicit_close_wall_seconds"] =
                    json!(close_started.elapsed().as_secs_f64());
                self.failed = true;
                self.identity["gpu_resources"]["completion_fenced"] = json!(false);
                self.identity["gpu_resources"]["owned_allocations_freed"] = json!(false);
                Err(format!(
                    "CUDA Floquet explicit close failed, resources may be quarantined: {e:?}"
                ))
            }
        }
    }
    fn identity(&self) -> Value {
        self.identity.clone()
    }
}

/// The normal worker arguments remain REQUEST.json NEW_OUTPUT_DIRECTORY.
/// CUDA image/device/headroom are explicit launch environment inputs, retained
/// in executor identity. A CUDA failure never dispatches a CPU substitute.
pub fn main_entry(args: Vec<String>) -> Result<(), String> {
    if args.len() != 2 {
        return Err("usage: metaclaw-floquet-cuda-worker REQUEST.json NEW_OUTPUT_DIRECTORY".into());
    }
    let metadata = fs::metadata(&args[0]).map_err(|e| e.to_string())?;
    if metadata.len() > 16 * 1024 * 1024 {
        return Err("native request exceeds 16 MiB".into());
    }
    let request: Value = serde_json::from_slice(&fs::read(&args[0]).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    let backend = match request["backend"].as_str() {
        Some(BACKEND) => BACKEND,
        Some(BACKEND32) => BACKEND32,
        _ => {
            return Err(
                "CUDA worker requires explicit f64-cuda or f32-cuda backend; no fallback".into(),
            );
        }
    };
    let image = PathBuf::from(std::env::var_os("METACLAW_FLOQUET_CUDA_IMAGE").ok_or(
        "set METACLAW_FLOQUET_CUDA_IMAGE to the absolute reviewed Floquet PTX/cubin path",
    )?);
    let device = std::env::var("METACLAW_FLOQUET_CUDA_DEVICE")
        .unwrap_or_else(|_| "0".into())
        .parse::<i32>()
        .map_err(|_| "invalid Floquet CUDA device ordinal")?;
    if device < 0 {
        return Err("CUDA device ordinal must be nonnegative".into());
    }
    let reserve = std::env::var("METACLAW_FLOQUET_CUDA_RESERVE_BYTES")
        .unwrap_or_else(|_| (1usize << 30).to_string())
        .parse::<usize>()
        .map_err(|_| "invalid CUDA reserve bytes")?;
    metaclaw_harp::floquet::worker::main_with_engine(args, backend, move |plan, start, out| {
        if backend == BACKEND32 {
            return Err("unqualified-backend: FP32 Direct failed the frozen late-field/CPML precision gate; physical execution is unavailable. The explicit ignored native parity test remains software-diagnostic only. No CUDA allocation was created.".into());
        }
        if std::env::var("METACLAW_FLOQUET_CUDA_RECIPROCAL")
            .ok()
            .as_deref()
            == Some("1")
        {
            return Err("unqualified-arithmetic: reciprocal Direct failed the frozen CPML-history parity gate; physical execution is unavailable. Canonical binary64 with explicit batching remains available. The ignored native test remains diagnostic only. No CUDA allocation was created.".into());
        }
        let uniform_control_flag=match std::env::var("METACLAW_FLOQUET_CUDA_UNIFORM_CONTROL") {
            Ok(value)=>Some(value),
            Err(std::env::VarError::NotPresent)=>None,
            Err(_)=>return Err("METACLAW_FLOQUET_CUDA_UNIFORM_CONTROL must be valid Unicode absent,0,or1; no CUDA allocation was created".into()),
        };
        BlockedDftMode::from_environment()?
            .require_independent_control(uniform_control_flag.as_deref())?;
        if uniform_control::engine::selected(uniform_control_flag.as_deref(), plan.request.control)?
        {
            return Ok(Box::new(
                uniform_control::engine::UniformControlEngine::new(
                    plan, &image, device, reserve, start, out,
                )?,
            ));
        }
        Ok(Box::new(CudaFloquet::new(
            plan, &image, device, reserve, start, out,
        )?))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn descriptor_layout_and_checked_resources_are_explicit() {
        assert_eq!(std::mem::size_of::<FloquetView>(), 31 * 8);
        assert_eq!(std::mem::size_of::<PlaneDftView>(), 9 * 8);
        assert_eq!(std::mem::size_of::<LossDftView>(), 6 * 8);
        assert_eq!(std::mem::size_of::<CheckView>(), 5 * 8);
        assert!(checked_product(&[usize::MAX, 16]).is_err());
        assert_eq!(checked_product(&[12, 22, 81]).unwrap(), 21384);
    }

    #[test]
    fn four_captured_source_bindings_preserve_the_global_polarization_contract() {
        let original: Vec<u64> = (0..31).collect();
        for column in 0..4 {
            let mut view = original.clone();
            bind_source_column(&mut view, [101, 102], [201, 202], [100, 30], column).unwrap();
            let port = column / 2;
            assert_eq!(view[22], [101, 102][port]);
            assert_eq!(view[23], [201, 202][port]);
            assert_eq!(view[26], [100, 30][port]);
            assert_eq!(view[27], [100, 29][port]);
            assert_eq!(view[28], (column % 2) as u64);
            assert_eq!(f64::from_bits(view[29]), if port == 0 { -1.0 } else { 1.0 });
            for q in (0..22).chain(24..26).chain(30..31) {
                assert_eq!(view[q], original[q]);
            }
        }
        assert!(bind_source_column(&mut [0; 30], [1; 2], [1; 2], [1; 2], 0).is_err());
        assert!(bind_source_column(&mut [0; 31], [1; 2], [1; 2], [1, 0], 2).is_err());
        assert!(bind_source_column(&mut [0; 31], [1; 2], [1; 2], [1; 2], 4).is_err());
    }
}
