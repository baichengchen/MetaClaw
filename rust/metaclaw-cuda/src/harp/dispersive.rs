//! Resident compact storage for the opt-in Debye constitutive update.
use super::{
    stages::Stage,
    storage::{AllocationBudget, f32s, f64s, invalid, usize_bytes},
};
use crate::driver::KernelArena;
use metaclaw_contracts::ApiError;
use metaclaw_harp::dispersive_scene::PreparedDispersion;
use metaclaw_harp_device::dispersive::DispersionView32;

/// Circuit companions and ADE polarization need a joint constitutive solve.
/// Reject this unqualified combination before any device work or state change.
pub(crate) fn validate_lumped_combination(
    dispersion_present: bool,
    lumped_present: bool,
) -> Result<(), ApiError> {
    if dispersion_present && lumped_present {
        return Err(invalid("Lumped elements with dispersive materials are not supported."));
    }
    Ok(())
}

/// Validate unsupported low-level interactions even when a caller bypasses
/// ScenePlan. CPML stretches the curl before the constitutive denominator;
/// compact polarization therefore advances inside and outside its support.
pub(crate) fn validate_support<T: Copy + Into<f64>>(
    d: &PreparedDispersion,
    layout: &metaclaw_harp::Layout,
    pec: &[u8],
    _profiles: &[T],
    surface_copper: bool,
) -> Result<(), ApiError> {
    d.validate(layout.count(true))
        .map_err(|e| invalid(format!("dispersive material: {e:?}")))?;
    if surface_copper && !d.indices.is_empty() {
        return Err(invalid(
            "dispersive dielectric with surface copper is unsupported",
        ));
    }
    for &i in &d.indices {
        if pec[i] != 0 {
            return Err(invalid("dispersive dielectric overlaps PEC"));
        }
    }
    Ok(())
}

pub(super) fn binding(d: &PreparedDispersion) -> Vec<u8> {
    let mut bytes = usize_bytes(&[d.indices.len(), d.offsets.len(), d.a.len()]);
    bytes.extend(usize_bytes(&d.indices));
    bytes.extend(usize_bytes(&d.offsets));
    bytes.extend(f64s(&d.a));
    bytes.extend(f64s(&d.b));
    bytes.extend(f64s(&d.inverse_denominator));
    bytes
}

pub(super) struct GpuDispersion {
    pub descriptor: usize,
    pub count: usize,
    pub state: usize,
    pub old_e: usize,
    pub binding: Vec<u8>,
    /// Read-only passive storage weights, uploaded only if duration sampling
    /// is requested. There is no extra propagation-stage allocation.
    pub energy_weights: Vec<f64>,
}
impl GpuDispersion {
    pub fn upload(
        arena: &mut KernelArena,
        budget: &mut AllocationBudget,
        d: &PreparedDispersion,
        ne: usize,
        electric_pointer: u64,
    ) -> Result<Self, ApiError> {
        d.validate_f32(ne)
            .map_err(|e| invalid(format!("dispersive material: {e:?}")))?;
        if d.indices.len() > u32::MAX as usize {
            return Err(invalid("dispersive edge count exceeds CUDA launch limit"));
        }
        let narrow = |values: &[f64]| -> Result<Vec<f32>, ApiError> {
            values
                .iter()
                .map(|&x| {
                    let y = x as f32;
                    if y.is_finite() {
                        Ok(y)
                    } else {
                        Err(invalid("dispersive coefficient exceeds FP32"))
                    }
                })
                .collect()
        };
        let mut pointers = vec![electric_pointer];
        for bytes in [
            usize_bytes(&d.indices),
            usize_bytes(&d.offsets),
            f32s(&narrow(&d.a)?),
            f32s(&narrow(&d.b)?),
            f32s(&narrow(&d.inverse_denominator)?),
        ] {
            let id = budget.upload(arena, &bytes)?;
            pointers.push(arena.pointer(id)?);
        }
        let state = budget.zeroed(arena, 4 * d.a.len())?;
        let old_e = budget.zeroed(arena, 4 * d.indices.len())?;
        pointers.extend([
            arena.pointer(state)?,
            arena.pointer(old_e)?,
            d.indices.len() as u64,
        ]);
        let bytes = pointers
            .iter()
            .flat_map(|x| x.to_ne_bytes())
            .collect::<Vec<_>>();
        if bytes.len() != core::mem::size_of::<DispersionView32>() {
            return Err(invalid("dispersive descriptor ABI"));
        }
        let descriptor = budget.upload(arena, &bytes)?;
        Ok(Self {
            descriptor,
            count: d.indices.len(),
            state,
            old_e,
            binding: binding(d),
            energy_weights: d.a.iter().zip(&d.b).map(|(&a, &b)| {
                if b == 0. { 0. } else { (1. - a) / (2. * b) }
            }).collect(),
        })
    }
    pub fn stage(&self, module: usize, entry: &'static str) -> Stage {
        Stage {
            module,
            entry,
            descriptor: self.descriptor,
            count: self.count,
        }
    }
}
