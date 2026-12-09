//! Separate fixed-image, raw K=2 endpoint backend. Never a certified single-step executor.
use crate::{
    canonical::{TileGpuStats64, TileInput, bytes, encode, invalid},
    driver::{KernelArena, resource_probe},
};
use metaclaw_contracts::ApiError;
use std::time::Instant;
pub struct TemporalInput64<'a> {
    pub yee: TileInput<'a>,
    pub electric_indices: &'a [u64],
    pub magnetic_indices: &'a [u64],
    /// Two exact real correction slices, in chronological order.
    pub electric_values: &'a [f64],
    pub magnetic_values: &'a [f64],
}
pub struct TemporalOutput64 {
    pub electric: Vec<f64>,
    pub magnetic: Vec<f64>,
    pub electric_history: Vec<f64>,
    pub magnetic_history: Vec<f64>,
}
#[derive(Debug)]
pub struct TemporalCosts64 {
    pub device_bytes: usize,
    pub host_bytes: usize,
    pub launches: u64,
}
fn validate_source(indices: &[u64], values: &[f64], field_len: usize) -> Result<(), ApiError> {
    if values.len()
        != indices
            .len()
            .checked_mul(2)
            .ok_or_else(|| invalid("source length overflow"))?
        || indices.iter().any(|&i| i >= field_len as u64)
        || indices.windows(2).any(|w| w[0] >= w[1])
        || values.iter().any(|v| !v.is_finite())
    {
        return Err(invalid("invalid temporal source indices/count/values"));
    }
    Ok(())
}
impl TemporalInput64<'_> {
    pub fn validate(&self) -> Result<TemporalCosts64, ApiError> {
        let y = self.yee.validate()?;
        validate_source(
            self.electric_indices,
            self.electric_values,
            self.yee.e.len(),
        )?;
        validate_source(
            self.magnetic_indices,
            self.magnetic_values,
            self.yee.h.len(),
        )?;
        let sources = self
            .electric_indices
            .len()
            .checked_add(self.magnetic_indices.len())
            .ok_or_else(|| invalid("source count overflow"))?;
        let fields = usize::from(!self.electric_indices.is_empty())
            + usize::from(!self.magnetic_indices.is_empty());
        let device_bytes = y
            .device_bytes
            .checked_add(sources * 24)
            .and_then(|n| n.checked_add(fields * 96))
            .ok_or_else(|| invalid("temporal device bytes"))?;
        let host_bytes = device_bytes
            .checked_add((self.yee.e.len() + self.yee.h.len()) * 48)
            .and_then(|n| n.checked_add(self.yee.packet_bytes))
            .and_then(|n| n.checked_add(65536))
            .ok_or_else(|| invalid("temporal host bytes"))?;
        if host_bytes > self.yee.host_budget {
            return Err(invalid("temporal simultaneous host budget"));
        }
        Ok(TemporalCosts64 {
            device_bytes,
            host_bytes,
            launches: 4 + 2 * fields as u64,
        })
    }
}
pub struct TemporalTileKernel64 {
    arena: KernelArena,
    module: usize,
    cap: usize,
    reserve: usize,
    max_launches: u64,
    deadline: f64,
    start: Instant,
    stats: TileGpuStats64,
    failed: Option<String>,
}
impl TemporalTileKernel64 {
    pub fn new(
        device: i32,
        cap: usize,
        reserve: usize,
        max_launches: u64,
        deadline: f64,
    ) -> Result<Self, ApiError> {
        Self::new_for_architecture(
            device,
            cap,
            reserve,
            max_launches,
            deadline,
            crate::fixed_image::CanonicalArchitecture::Sm89,
        )
    }
    /// Select only a fixed repository image. This does not grant device admission
    /// or establish native parity; existing resource and deadline gates still apply.
    pub fn new_for_architecture(
        device: i32,
        cap: usize,
        reserve: usize,
        max_launches: u64,
        deadline: f64,
        architecture: crate::fixed_image::CanonicalArchitecture,
    ) -> Result<Self, ApiError> {
        if cap == 0
            || cap > 128 * 1024 * 1024
            || reserve < 1024 * 1024 * 1024
            || max_launches == 0
            || max_launches > 4096
            || !deadline.is_finite()
            || deadline <= 0.
            || deadline > 25.
        {
            return Err(invalid("temporal backend gate"));
        }
        resource_probe(device)?.admit_allocation(1, cap, reserve)?;
        let start = Instant::now();
        let mut arena = KernelArena::create(device)?;
        let selected =
            crate::fixed_image::image(architecture, crate::fixed_image::KernelFamily::Temporal);
        let module = arena.load_fixed_ptx(selected.ptx)?;
        let stats = TileGpuStats64 {
            image: Some(selected.provenance),
            context_module_seconds: start.elapsed().as_secs_f64(),
            ..Default::default()
        };
        Ok(Self {
            arena,
            module,
            cap,
            reserve,
            max_launches,
            deadline,
            start,
            stats,
            failed: None,
        })
    }
    pub fn stats(&self) -> &TileGpuStats64 {
        &self.stats
    }
    pub fn last_error(&self) -> Option<&str> {
        self.failed.as_deref()
    }
    pub fn admit_device_bytes(&self, bytes: usize) -> Result<(), ApiError> {
        self.arena
            .resource_snapshot()?
            .admit_allocation(bytes, self.cap, self.reserve)
            .map(|_| ())
    }
    /// Read-only whole-block admission. Does not consume launch allowance or poison state.
    pub fn admit_block(&self, bytes: usize, launches: u64) -> Result<(), ApiError> {
        if self.failed.is_some()
            || self.start.elapsed().as_secs_f64() > self.deadline
            || self
                .stats
                .launches
                .checked_add(launches)
                .is_none_or(|n| n > self.max_launches)
        {
            return Err(invalid("temporal block readiness/deadline/launch gate"));
        }
        self.admit_device_bytes(bytes)
    }
    pub fn close(self) -> Result<(), ApiError> {
        self.arena.close()
    }
    pub fn execute(&mut self, input: &TemporalInput64<'_>) -> Result<TemporalOutput64, ApiError> {
        match self.execute_impl(input) {
            Ok(v) => Ok(v),
            Err(e) => {
                self.failed = Some(format!("{e:?}"));
                Err(e)
            }
        }
    }
    fn execute_impl(&mut self, input: &TemporalInput64<'_>) -> Result<TemporalOutput64, ApiError> {
        let costs = input.validate()?;
        if self.failed.is_some()
            || self.start.elapsed().as_secs_f64() > self.deadline
            || self
                .stats
                .launches
                .checked_add(costs.launches)
                .is_none_or(|n| n > self.max_launches)
        {
            return Err(invalid("temporal deadline/launch/poison gate"));
        }
        self.admit_device_bytes(costs.device_bytes)?;
        self.stats.peak_payload_bytes = self.stats.peak_payload_bytes.max(costs.device_bytes);
        self.stats.peak_host_staging_bytes =
            self.stats.peak_host_staging_bytes.max(costs.host_bytes);
        let p = &input.yee;
        let payloads = [
            encode(p.layout.len(), p.layout.iter().map(|v| v.to_ne_bytes()))?,
            bytes(p.widths)?,
            bytes(p.sh)?,
            bytes(p.ie)?,
            bytes(p.ca)?,
            bytes(p.cb)?,
            bytes(p.profiles)?,
            encode(p.pec.len(), p.pec.iter().map(|&v| [v]))?,
            bytes(p.e)?,
            bytes(p.h)?,
            bytes(p.he)?,
            bytes(p.hh)?,
        ];
        let keep = self.arena.allocation_count();
        let upload = Instant::now();
        let mut ids = [0usize; 12];
        let mut descriptor = Vec::new();
        descriptor
            .try_reserve_exact(104)
            .map_err(|_| invalid("Yee descriptor allocation"))?;
        for i in 0..12 {
            ids[i] = self.arena.upload(&payloads[i])?;
            descriptor.extend(self.arena.pointer(ids[i])?.to_ne_bytes());
        }
        descriptor.extend(p.dt.to_ne_bytes());
        if descriptor.len() != 104 {
            return Err(invalid("Yee descriptor shape"));
        }
        let yee = self.arena.upload(&descriptor)?;
        let mut add = [None; 4];
        // Upload each index map and its two real correction slices once. Empty
        // sources allocate nothing and produce no zero-count kernel launch.
        for (electric, indices, values) in [
            (false, input.magnetic_indices, input.magnetic_values),
            (true, input.electric_indices, input.electric_values),
        ] {
            if indices.is_empty() {
                continue;
            }
            let index_bytes = encode(indices.len(), indices.iter().map(|v| v.to_ne_bytes()))?;
            let value_bytes = bytes(values)?;
            let index_id = self.arena.upload(&index_bytes)?;
            let value_id = self.arena.upload(&value_bytes)?;
            let field_id = ids[if electric { 8 } else { 9 }];
            let field_len = if electric { p.e.len() } else { p.h.len() };
            for substep in 0..2 {
                let mut d = Vec::new();
                d.try_reserve_exact(48)
                    .map_err(|_| invalid("source descriptor allocation"))?;
                for word in [
                    self.arena.pointer(field_id)?,
                    self.arena.pointer(index_id)?,
                    self.arena.pointer(value_id)?,
                    indices.len() as u64,
                    (substep * indices.len()) as u64,
                    field_len as u64,
                ] {
                    d.extend(word.to_ne_bytes());
                }
                if d.len() != 48 {
                    return Err(invalid("source descriptor shape"));
                }
                add[2 * substep + usize::from(electric)] =
                    Some((self.arena.upload(&d)?, indices.len()));
            }
        }
        self.stats.uploaded_bytes += costs.device_bytes as u64;
        self.stats.upload_seconds += upload.elapsed().as_secs_f64();
        self.arena.begin_timing()?;
        for (stage, source) in add.into_iter().enumerate() {
            if self.start.elapsed().as_secs_f64() > self.deadline {
                return Err(invalid("temporal stage deadline"));
            }
            let electric = stage % 2 == 1;
            // SAFETY: Exact fixed Yee image, validated layout/arrays and exclusive
            // field/history targets; all stages are ordered on this owned stream.
            unsafe {
                self.arena.launch_descriptor(
                    self.module,
                    if electric { "harp_f64_e" } else { "harp_f64_h" },
                    yee,
                    if electric { p.e.len() } else { p.h.len() },
                )?;
            }
            self.stats.launches += 1;
            if let Some((descriptor, count)) = source {
                // SAFETY: Sorted unique bounded local indices, finite two-slice
                // source values and exact48B descriptor checked before upload.
                unsafe {
                    self.arena.launch_descriptor(
                        self.module,
                        "harp_temporal_f64_add",
                        descriptor,
                        count,
                    )?;
                }
                self.stats.launches += 1;
            }
        }
        self.stats.kernel_seconds += self.arena.finish_timing()?;
        let readback = Instant::now();
        let electric = self.arena.read_f64(ids[8])?;
        let magnetic = self.arena.read_f64(ids[9])?;
        let electric_history = self.arena.read_f64(ids[10])?;
        let magnetic_history = self.arena.read_f64(ids[11])?;
        self.stats.downloaded_bytes += 24 * (p.e.len() + p.h.len()) as u64;
        if [&electric, &magnetic, &electric_history, &magnetic_history]
            .iter()
            .any(|v| v.iter().any(|x| !x.is_finite()))
        {
            return Err(invalid("nonfinite temporal endpoint"));
        }
        self.arena.release_transient(keep)?;
        self.stats.staging_io = self.arena.staging_io_timing();
        self.stats.readback_scatter_pack_seconds += readback.elapsed().as_secs_f64();
        Ok(TemporalOutput64 {
            electric,
            magnetic,
            electric_history,
            magnetic_history,
        })
    }
}
#[cfg(test)]
mod tests {
    #[test]
    fn sources_require_unique_in_bounds_indices_and_two_finite_slices() {
        use super::validate_source as v;
        assert!(v(&[], &[], 1).is_ok());
        assert!(v(&[0, 2], &[1., 2., 3., 4.], 3).is_ok());
        assert!(v(&[0, 0], &[1.; 4], 3).is_err());
        assert!(v(&[3], &[1.; 2], 3).is_err());
        assert!(v(&[1], &[1.], 3).is_err());
        assert!(v(&[1], &[1., f64::NAN], 3).is_err());
    }
}
