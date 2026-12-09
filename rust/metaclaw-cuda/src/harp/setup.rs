//! Exact scene setup in a separately loaded PTX module. Propagation never
//! loads these entrypoints. Full-grid readback is diagnostic-only.
use crate::driver::KernelArena;
use metaclaw_contracts::{ApiError, ErrorCode};
use metaclaw_harp::scene::SceneDeviceForward;
use metaclaw_harp_device::setup::{AssemblyParams, BoundParams, MagneticWallParams, PecParams, SparseParams};
use serde_json::{Value, json};
use std::{collections::BTreeMap, time::Instant};

fn invalid(message: impl Into<String>) -> ApiError {
    ApiError::new(ErrorCode::InvalidInput, message)
}
fn bytes32(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_ne_bytes()).collect()
}
fn bytes64(values: &[f64]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_ne_bytes()).collect()
}
fn words(values: &[usize]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|v| (*v as u64).to_ne_bytes())
        .collect()
}
fn image<T: Copy>(value: &T) -> Vec<u64> {
    let size = std::mem::size_of::<T>();
    assert!(size.is_multiple_of(8) && std::mem::align_of::<T>() <= 8);
    let mut out = vec![0u64; size / 8];
    // SAFETY: Only the padding-free repr(C) setup descriptors are used here;
    // ABI sizes/offsets are tested in metaclaw-harp-device::setup.
    unsafe {
        std::ptr::copy_nonoverlapping(
            (value as *const T).cast::<u8>(),
            out.as_mut_ptr().cast::<u8>(),
            size,
        );
    }
    out
}

/// The retained allocation IDs use Direct's original coefficient order:
/// layout, widths, sh, ie, ca, cb, profiles, PEC.
pub struct ResidentSetup {
    pub coefficient_ids: [usize; 8],
    pub retained_bytes: usize,
    pub peak_bytes: usize,
    pub timings: Value,
    pub module: usize,
}

/// Explicit test-only readback of all prepared metrics in their native types.
pub struct DiagnosticSetup {
    pub resident: ResidentSetup,
    pub arrays: BTreeMap<String, Vec<u8>>,
}

struct Allocator<'a> {
    arena: &'a mut KernelArena,
    current: usize,
    peak: usize,
    cap: Option<usize>,
}
impl<'a> Allocator<'a> {
    fn new(arena: &'a mut KernelArena, cap: Option<usize>) -> Result<Self, ApiError> {
        let mut current = 0usize;
        for i in 0..arena.allocation_count() {
            current = current
                .checked_add(arena.bytes(i)?.max(1))
                .ok_or_else(|| invalid("setup allocation overflow"))?;
        }
        Ok(Self {
            arena,
            current,
            peak: current,
            cap,
        })
    }
    fn reserve(&mut self, bytes: usize) -> Result<(), ApiError> {
        let next = self
            .current
            .checked_add(bytes.max(1))
            .ok_or_else(|| invalid("setup allocation overflow"))?;
        if self.cap.is_some_and(|cap| next > cap) {
            return Err(invalid(format!(
                "GPU setup peak allocation {next} exceeds explicit cap"
            )));
        }
        self.current = next;
        self.peak = self.peak.max(next);
        Ok(())
    }
    fn upload(&mut self, bytes: &[u8]) -> Result<usize, ApiError> {
        self.reserve(bytes.len())?;
        self.arena.upload(bytes)
    }
    fn zero(&mut self, count: usize, width: usize) -> Result<usize, ApiError> {
        let bytes = count
            .checked_mul(width)
            .ok_or_else(|| invalid("setup array overflow"))?;
        self.reserve(bytes)?;
        self.arena.allocate_zeroed(bytes)
    }
    fn pointer<T>(&self, id: usize) -> Result<*mut T, ApiError> {
        Ok(std::ptr::without_provenance_mut(
            self.arena.pointer(id)? as usize
        ))
    }
    fn optional<T>(&self, id: Option<usize>) -> Result<*mut T, ApiError> {
        id.map_or(Ok(std::ptr::null_mut()), |id| self.pointer(id))
    }
    fn launch<T: Copy>(
        &self,
        module: usize,
        name: &str,
        descriptor: &T,
        count: usize,
    ) -> Result<(), ApiError> {
        if count != 0 {
            // SAFETY: Validated plan offsets and owned allocations cover the
            // full dispatched shape; setup ABI descriptors contain no padding.
            unsafe {
                self.arena
                    .launch_value(module, name, &image(descriptor), count, 256)?;
            }
        }
        Ok(())
    }
}

/// Assemble a fresh set of resident FP32 coefficients without full host grids.
pub fn prepare_in_arena(
    arena: &mut KernelArena,
    prepared: &SceneDeviceForward,
    setup_ptx: &[u8],
    allocation_cap: Option<usize>,
) -> Result<ResidentSetup, ApiError> {
    prepare_in_arena_with_ptx_fallback(arena, prepared, setup_ptx, None, allocation_cap)
}

/// Assemble with an optional exact companion PTX retry for native-image rejection.
pub fn prepare_in_arena_with_ptx_fallback(
    arena: &mut KernelArena,
    prepared: &SceneDeviceForward,
    setup_image: &[u8],
    fallback: Option<&str>,
    allocation_cap: Option<usize>,
) -> Result<ResidentSetup, ApiError> {
    Ok(assemble(
        arena,
        prepared,
        setup_image,
        fallback,
        allocation_cap,
        None,
        None,
        false,
    )?
    .resident)
}

/// Reassemble in the exact existing coefficient allocations. Setup scratch is
/// never referenced by a propagation graph and is fenced before retirement.
pub(crate) fn rewrite_in_arena(
    arena: &mut KernelArena,
    prepared: &SceneDeviceForward,
    module: usize,
    coefficient_ids: [usize; 8],
    allocation_cap: Option<usize>,
) -> Result<ResidentSetup, ApiError> {
    Ok(assemble(
        arena,
        prepared,
        b"",
        None,
        allocation_cap,
        Some((coefficient_ids, module)),
        None,
        false,
    )?
    .resident)
}

/// Allocate a new grid in a fenced recycled arena with the same setup image.
pub(crate) fn prepare_with_loaded_module(
    arena: &mut KernelArena,
    prepared: &SceneDeviceForward,
    module: usize,
    allocation_cap: Option<usize>,
) -> Result<ResidentSetup, ApiError> {
    Ok(assemble(arena, prepared, b"", None, allocation_cap, None, Some(module), false)?.resident)
}

pub fn diagnose_in_arena(
    arena: &mut KernelArena,
    prepared: &SceneDeviceForward,
    setup_ptx: &[u8],
    allocation_cap: Option<usize>,
) -> Result<DiagnosticSetup, ApiError> {
    assemble(arena, prepared, setup_ptx, None, allocation_cap, None, None, true)
}

fn validate(prepared: &SceneDeviceForward) -> Result<(), ApiError> {
    prepared
        .physical
        .validate()
        .map_err(|e| invalid(format!("setup physical plan: {e:?}")))?;
    let l = &prepared.physical.layout;
    let ne = l.count(true);
    let nh = l.count(false);
    if prepared.thin_edges.is_some() != prepared.correction.is_some()
        || prepared
            .thin_edges
            .is_some_and(|radius| !radius.is_finite() || radius <= 0.)
    {
        return Err(invalid("inconsistent thin-edge setup declaration"));
    }
    if !(prepared.dt.is_finite()
        && prepared.dt > 0.
        && (prepared.dt as f32).is_finite()
        && prepared.dt as f32 > 0.)
        || prepared.widths.len() != prepared.physical.widths.len()
        || prepared.widths.iter().any(|v| !v.is_finite() || *v <= 0.)
        || prepared.profiles.len() != l.profile_rows() * 3
        || prepared.profiles.iter().any(|v| !v.is_finite())
        || prepared.indices.len() != prepared.g.len()
        || prepared.indices.len() != prepared.g_geometry.len()
        || prepared.indices.iter().any(|i| *i >= ne)
        || prepared
            .indices
            .iter()
            .copied()
            .collect::<std::collections::BTreeSet<_>>()
            .len()
            != prepared.indices.len()
        || prepared.g.iter().any(|v| !v.is_finite())
        || prepared.g_geometry.iter().any(|v| !v.is_finite())
        || prepared.pec_indices.iter().any(|i| *i >= ne)
        || !prepared.pec_indices.windows(2).all(|w| w[0] < w[1])
        || prepared.magnetic_wall_indices.iter().any(|&i| i >= nh)
        || !prepared.magnetic_wall_indices.windows(2).all(|w| w[0] < w[1])
        || prepared
            .indices
            .iter()
            .any(|i| prepared.pec_indices.binary_search(i).is_ok())
    {
        return Err(invalid("invalid compact setup metadata"));
    }
    for (&a, &b) in prepared.widths.iter().zip(&prepared.physical.widths) {
        if a.to_bits() != (b as f32).to_bits() {
            return Err(invalid("setup width cast mismatch"));
        }
    }
    if let Some(c) = &prepared.correction {
        for (indices, gamma, count) in [
            (&c.electric_index, &c.electric_gamma, ne),
            (&c.magnetic_index, &c.magnetic_gamma, nh),
        ] {
            if indices.len() != gamma.len()
                || indices.iter().any(|i| *i >= count)
                || !indices.windows(2).all(|w| w[0] < w[1])
                || gamma.iter().any(|v| !v.is_finite() || *v <= 0.)
            {
                return Err(invalid("invalid sparse setup correction"));
            }
        }
        if c.electric_index
            .iter()
            .any(|i| prepared.pec_indices.binary_search(i).is_ok() || prepared.indices.contains(i))
        {
            return Err(invalid("setup correction overlaps PEC or source"));
        }
    }
    Ok(())
}

fn assemble(
    arena: &mut KernelArena,
    p: &SceneDeviceForward,
    ptx: &[u8],
    fallback: Option<&str>,
    cap: Option<usize>,
    reuse: Option<([usize; 8], usize)>,
    loaded_module: Option<usize>,
    diagnostic: bool,
) -> Result<DiagnosticSetup, ApiError> {
    let start = Instant::now();
    validate(p)?;
    let validation_s = start.elapsed().as_secs_f64();
    let plan = &p.physical;
    let l = &plan.layout;
    let (ne, nh) = (l.count(true), l.count(false));
    let mut a = Allocator::new(arena, cap)?;
    let coefficient_started = Instant::now();
    let layout_bytes: Vec<_> = l.v.iter().flat_map(|v| v.to_ne_bytes()).collect();
    let sizes = [
        layout_bytes.len(),
        p.widths.len() * 4,
        nh * 4,
        ne * 4,
        ne * 4,
        ne * 4,
        p.profiles.len() * 4,
        ne,
    ];
    let ids = if let Some((ids, _)) = reuse {
        for (&id, &bytes) in ids.iter().zip(&sizes) {
            if a.arena.bytes(id)? != bytes {
                return Err(invalid("resident setup coefficient shape changed"));
            }
        }
        // The resident caller admitted exact layout, widths and CPML profile
        // bytes before entering this coefficient-only rewrite.
        a.arena.zero(ids[7])?;
        ids
    } else {
        [
            a.upload(&layout_bytes)?,
            a.upload(&bytes32(&p.widths))?,
            a.zero(nh, 4)?,
            a.zero(ne, 4)?,
            a.zero(ne, 4)?,
            a.zero(ne, 4)?,
            a.upload(&bytes32(&p.profiles))?,
            a.zero(ne, 1)?,
        ]
    };
    let keep = a.arena.allocation_count();
    let retained_bytes = a.current;
    let coefficient_allocation_s = coefficient_started.elapsed().as_secs_f64();
    let loaded = Instant::now();
    let module = match reuse.map(|(_, module)| module).or(loaded_module) {
        Some(module) => module,
        None => a.arena.load_image_with_ptx_fallback(ptx, fallback)?,
    };
    let module_load_s = loaded.elapsed().as_secs_f64();
    let upload_started = Instant::now();
    let thin = p.correction.is_some();
    let need_metrics = thin || diagnostic;
    let mass = if need_metrics {
        Some(a.zero(ne, 8)?)
    } else {
        None
    };
    let ie = if need_metrics {
        Some(a.zero(ne, 8)?)
    } else {
        None
    };
    let sh = if need_metrics {
        Some(a.zero(nh, 8)?)
    } else {
        None
    };
    let mut extra = BTreeMap::new();
    if diagnostic {
        for name in ["loss", "copper_loss", "dielectric_loss", "ca64", "cb64"] {
            extra.insert(name, a.zero(ne, 8)?);
        }
    }
    let factors = a.upload(&bytes64(&plan.factors))?;
    let ints = |v: &[i32]| v.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<_>>();
    let eo = a.upload(&ints(&plan.electric_offsets))?;
    let ho = a.upload(&ints(&plan.magnetic_offsets))?;
    let es = a.upload(&bytes64(&plan.electric_scalars))?;
    let hs = a.upload(&bytes64(&plan.magnetic_scalars))?;
    let flags = a.upload(&ints(&plan.copper_flags))?;
    let minimum = a.upload(&bytes64(&[f64::INFINITY; 2]))?;
    let bad = a.zero(1, 4)?;
    let workspace_and_plan_upload_s = upload_started.elapsed().as_secs_f64();
    let mut layout = [0i32; 32];
    layout[..l.v.len()].copy_from_slice(&l.v);
    let params = AssemblyParams {
        layout,
        ne,
        nh,
        electric_boxes: plan.electric_boxes,
        magnetic_boxes: plan.magnetic_boxes,
        factors: a.pointer(factors)?,
        electric_offsets: a.pointer(eo)?,
        magnetic_offsets: a.pointer(ho)?,
        electric_scalars: a.pointer(es)?,
        magnetic_scalars: a.pointer(hs)?,
        copper_flags: a.pointer(flags)?,
        mass: a.optional(mass)?,
        ie: a.optional(ie)?,
        sh: a.optional(sh)?,
        loss: a.optional(extra.get("loss").copied())?,
        copper_loss: a.optional(extra.get("copper_loss").copied())?,
        dielectric_loss: a.optional(extra.get("dielectric_loss").copied())?,
        ca64: a.optional(extra.get("ca64").copied())?,
        cb64: a.optional(extra.get("cb64").copied())?,
        ie32: a.pointer(ids[3])?,
        sh32: a.pointer(ids[2])?,
        ca32: a.pointer(ids[4])?,
        cb32: a.pointer(ids[5])?,
        dt: p.dt,
        minimum: a.pointer(minimum)?,
        invalid: a.pointer(bad)?,
    };
    let assembly = Instant::now();
    a.launch(module, "harp_setup_electric", &params, ne)?;
    a.launch(module, "harp_setup_magnetic", &params, nh)?;
    let selected = a.upload(&words(&p.pec_indices))?;
    a.launch(
        module,
        "harp_setup_pec",
        &PecParams {
            count: p.pec_indices.len(),
            indices: a.pointer(selected)?,
            pec: a.pointer(ids[7])?,
        },
        p.pec_indices.len(),
    )?;
    if !p.magnetic_wall_indices.is_empty() {
        let selected = a.upload(&words(&p.magnetic_wall_indices))?;
        a.launch(module, "harp_setup_magnetic_wall", &MagneticWallParams {
            count: p.magnetic_wall_indices.len(),
            indices: a.pointer(selected)?,
            sh: a.optional(sh)?,
            sh32: a.pointer(ids[2])?,
        }, p.magnetic_wall_indices.len())?;
    }
    a.arena.synchronize()?;
    let device_assembly_s = assembly.elapsed().as_secs_f64();
    let minima = a.arena.read(minimum)?;
    let min_e = f64::from_ne_bytes(minima[..8].try_into().expect("two minima"));
    let min_h = f64::from_ne_bytes(minima[8..16].try_into().expect("two minima"));
    let debug = std::env::var_os("METACLAW_HARP_SETUP_DEBUG").is_some();
    if debug {
        let flag = a.arena.read(bad)?;
        eprintln!("GPU setup assembly invalid flag: {flag:?}");
        if flag.iter().any(|v| *v != 0) {
            return Err(invalid("GPU setup assembly derived metrics invalid"));
        }
    }
    if !(min_e.is_finite()
        && min_e > 0.
        && min_h.is_finite()
        && min_h > 0.
        && p.dt < plan.cfl_limit(min_e, min_h))
    {
        return Err(invalid("GPU setup material CFL or minima invalid"));
    }
    let corrected = Instant::now();
    if let Some(c) = &p.correction {
        for (electric, indices, gamma) in [
            (true, &c.electric_index, &c.electric_gamma),
            (false, &c.magnetic_index, &c.magnetic_gamma),
        ] {
            let index = a.upload(&words(indices))?;
            let gam = a.upload(&bytes64(gamma))?;
            let sparse = SparseParams {
                count: indices.len(),
                indices: a.pointer(index)?,
                gamma: a.pointer(gam)?,
                mass: a.optional(mass)?,
                ie: a.optional(ie)?,
                sh: a.optional(sh)?,
                ie32: a.pointer(ids[3])?,
                sh32: a.pointer(ids[2])?,
                invalid: a.pointer(bad)?,
            };
            a.launch(
                module,
                if electric {
                    "harp_setup_correct_electric"
                } else {
                    "harp_setup_correct_magnetic"
                },
                &sparse,
                indices.len(),
            )?;
        }
    }
    a.arena.synchronize()?;
    let edge_correction_s = corrected.elapsed().as_secs_f64();
    if debug {
        let flag = a.arena.read(bad)?;
        eprintln!("GPU setup correction invalid flag: {flag:?}");
        if flag.iter().any(|v| *v != 0) {
            return Err(invalid("GPU setup correction derived metrics invalid"));
        }
    }
    let bound_started = Instant::now();
    let mut omega_max_dt = None;
    if thin {
        let widths = a.upload(&bytes64(&plan.widths))?;
        let rows = a.zero(nh, 8)?;
        let maximum = a.zero(1, 8)?;
        let bound = BoundParams {
            layout,
            ne,
            nh,
            ie: a.optional(ie)?,
            sh: a.optional(sh)?,
            widths: a.pointer(widths)?,
            pec: a.pointer(ids[7])?,
            rows: a.pointer(rows)?,
            columns: std::ptr::null_mut(),
            maximum: a.pointer(maximum)?,
            invalid: a.pointer(bad)?,
        };
        a.launch(module, "harp_setup_bound_rows", &bound, nh)?;
        a.launch(module, "harp_setup_bound_columns", &bound, ne)?;
        let maximum = a.arena.read(maximum)?;
        let largest = f64::from_ne_bytes(maximum[..8].try_into().expect("bound scalar"));
        let bound = if p.pec_indices.len() == ne {
            0.
        } else {
            largest.sqrt().next_up()
        };
        let product = bound * p.dt;
        if !product.is_finite() || product >= metaclaw_harp::edge_hodge::STABILITY_LIMIT {
            return Err(invalid(format!(
                "thin_conductor_edges: GPU corrected omega_max*dt={product} is unstable"
            )));
        }
        omega_max_dt = Some(product);
    }
    a.arena.synchronize()?;
    let stability_bound_s = bound_started.elapsed().as_secs_f64();
    if a.arena.read(bad)?.iter().any(|v| *v != 0) {
        return Err(invalid("GPU setup derived metrics invalid"));
    }
    let setup_wall_s = start.elapsed().as_secs_f64();
    let mut arrays = BTreeMap::new();
    if diagnostic {
        for (name, id) in [
            ("layout", ids[0]),
            ("widths32", ids[1]),
            ("sh32", ids[2]),
            ("ie32", ids[3]),
            ("ca32", ids[4]),
            ("cb32", ids[5]),
            ("profiles32", ids[6]),
            ("pec", ids[7]),
        ] {
            arrays.insert(name.into(), a.arena.read(id)?);
        }
        for (name, id) in [("mass", mass), ("ie", ie), ("sh", sh)] {
            arrays.insert(name.into(), a.arena.read(id.expect("diagnostic metric"))?);
        }
        for (name, id) in extra {
            arrays.insert(name.into(), a.arena.read(id)?);
        }
        arrays.insert("widths".into(), bytes64(&plan.widths));
        arrays.insert("port_indices".into(), words(&p.indices));
        arrays.insert("port_g".into(), bytes64(&p.g_geometry));
    }
    let peak_bytes = a.peak;
    // SAFETY: Retained Direct descriptors/graphs reference only coefficient
    // IDs (and pre-existing allocations on rewrite), never setup scratch.
    unsafe {
        a.arena.release_setup_transient(keep)?;
    }
    let timings = json!({"validation_s":validation_s,"coefficient_allocation_s":coefficient_allocation_s,"module_load_s":module_load_s,"workspace_and_plan_upload_s":workspace_and_plan_upload_s,"device_assembly_s":device_assembly_s,"edge_correction_s":edge_correction_s,"stability_bound_s":stability_bound_s,"setup_wall_s":setup_wall_s,"omega_max_dt":omega_max_dt,"minimum_epsilon":min_e,"minimum_mu":min_h,"peak_bytes":peak_bytes,"retained_bytes":retained_bytes,"diagnostic_readback":diagnostic});
    Ok(DiagnosticSetup {
        resident: ResidentSetup {
            coefficient_ids: ids,
            retained_bytes,
            peak_bytes,
            timings,
            module,
        },
        arrays,
    })
}
