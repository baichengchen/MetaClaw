//! Task-owned bounded canonical FP64 tile executor. Existing resident paths unchanged.
use crate::driver::{KernelArena, resource_probe};
use metaclaw_contracts::{ApiError, ErrorCode};
use metaclaw_harp::{
    Error,
    float64::CellUpdate,
    streamed_tile64::{StreamedTile64, TileExecutor64},
    tiled_grid::Field,
};
use serde::Serialize;
use std::time::Instant;
#[derive(Default, Serialize)]
pub struct TileGpuStats64 {
    pub launches: u64,
    pub uploaded_bytes: u64,
    pub downloaded_bytes: u64,
    pub peak_payload_bytes: usize,
    pub context_module_seconds: f64,
    pub upload_seconds: f64,
    pub kernel_seconds: f64,
    pub readback_scatter_pack_seconds: f64,
}
pub struct CudaTileExecutor64 {
    arena: KernelArena,
    module: usize,
    cap: usize,
    reserve: usize,
    max_launches: u64,
    deadline_seconds: f64,
    start: Instant,
    stats: TileGpuStats64,
    last_error: Option<String>,
}
fn invalid(s: &str) -> ApiError {
    ApiError::new(ErrorCode::InvalidInput, s)
}
fn bytes(v: &[f64]) -> Vec<u8> {
    v.iter().flat_map(|v| v.to_ne_bytes()).collect()
}
fn decode(v: Vec<u8>) -> Vec<f64> {
    v.as_chunks::<8>()
        .0
        .iter()
        .map(|v| f64::from_ne_bytes(*v))
        .collect()
}
impl CudaTileExecutor64 {
    pub fn new(
        ptx: &str,
        device: i32,
        cap: usize,
        reserve: usize,
        max_launches: u64,
        deadline_seconds: f64,
    ) -> Result<Self, ApiError> {
        if cap == 0
            || cap > 128 * 1024 * 1024
            || reserve < 1024 * 1024 * 1024
            || max_launches == 0
            || max_launches > 4096
            || !deadline_seconds.is_finite()
            || deadline_seconds <= 0.
            || deadline_seconds > 25.
            || ptx.len() > 64 * 1024 * 1024
        {
            return Err(invalid("bounded tile executor admission"));
        }
        resource_probe(device)?.admit_allocation(1, cap, reserve)?;
        let start = Instant::now();
        let mut arena = KernelArena::create(device)?;
        let module = arena.load_ptx(ptx)?;
        let stats = TileGpuStats64 {
            context_module_seconds: start.elapsed().as_secs_f64(),
            ..Default::default()
        };
        Ok(Self {
            arena,
            module,
            cap,
            reserve,
            max_launches,
            deadline_seconds,
            start,
            stats,
            last_error: None,
        })
    }
    pub fn stats(&self) -> &TileGpuStats64 {
        &self.stats
    }
    pub fn last_error(&self) -> Option<&str> {
        self.last_error.as_deref()
    }
    pub fn close(self) -> Result<(), ApiError> {
        self.arena.close()
    }
    fn packet(&mut self, p: &StreamedTile64) -> Result<Vec<(u64, CellUpdate)>, ApiError> {
        if self.last_error.is_some()
            || self.stats.launches >= self.max_launches
            || self.start.elapsed().as_secs_f64() > self.deadline_seconds
        {
            return Err(invalid("tile executor deadline/launch/poison gate"));
        }
        let l = p.layout();
        let c = p.coefficients();
        c.validate(&l).map_err(|_| invalid("tile coefficients"))?;
        let (e, h) = p.fields();
        let (he, hh) = p.histories();
        let payloads = [
            l.v.iter().flat_map(|v| v.to_ne_bytes()).collect::<Vec<_>>(),
            bytes(c.widths),
            bytes(c.sh),
            bytes(c.ie),
            bytes(c.ca),
            bytes(c.cb),
            bytes(c.profiles),
            c.pec.to_vec(),
            bytes(e),
            bytes(h),
            bytes(he),
            bytes(hh),
        ];
        let required = payloads.iter().map(Vec::len).sum::<usize>()
            + core::mem::size_of::<metaclaw_harp_device::float64::YeeView>();
        self.arena
            .resource_snapshot()?
            .admit_allocation(required, self.cap, self.reserve)?;
        self.stats.peak_payload_bytes = self.stats.peak_payload_bytes.max(required);
        let keep = self.arena.allocation_count();
        let t = Instant::now();
        let mut ids = Vec::new();
        let mut descriptor = Vec::new();
        for payload in &payloads {
            let id = self.arena.upload(payload)?;
            ids.push(id);
            descriptor.extend(self.arena.pointer(id)?.to_ne_bytes());
        }
        descriptor.extend(p.dt().to_ne_bytes());
        if descriptor.len() != core::mem::size_of::<metaclaw_harp_device::float64::YeeView>() {
            return Err(invalid("tile ABI mismatch"));
        }
        let descriptor = self.arena.upload(&descriptor)?;
        self.stats.uploaded_bytes += required as u64;
        self.stats.upload_seconds += t.elapsed().as_secs_f64();
        self.arena.begin_timing()?;
        // SAFETY: Validated canonical FP64 ABI, checked local Layout/array lengths,
        // arena-owned nonaliasing allocations, immutable opposite fields, unique
        // field/history writes, and explicit completion before readback/release.
        unsafe {
            self.arena.launch_descriptor(
                self.module,
                if p.field() == Field::Electric {
                    "harp_f64_e"
                } else {
                    "harp_f64_h"
                },
                descriptor,
                l.count(p.field() == Field::Electric),
            )?;
        }
        self.stats.kernel_seconds += self.arena.finish_timing()?;
        self.stats.launches += 1;
        let t = Instant::now();
        let vi = if p.field() == Field::Electric { 8 } else { 9 };
        let hi = if p.field() == Field::Electric { 10 } else { 11 };
        let values = self.arena.read(ids[vi])?;
        let history = self.arena.read(ids[hi])?;
        self.stats.downloaded_bytes += (values.len() + history.len()) as u64;
        let values = decode(values);
        let history = decode(history);
        let mut result = Vec::new();
        result
            .try_reserve_exact(p.ownership().len())
            .map_err(|_| invalid("tile result allocation"))?;
        for &(global, local) in p.ownership() {
            let v = CellUpdate {
                value: values[local],
                history: [history[local], history[values.len() + local]],
            };
            if !v.value.is_finite() || v.history.iter().any(|v| !v.is_finite()) {
                return Err(invalid("nonfinite GPU owned output"));
            }
            result.push((global, v));
        }
        self.arena.release_transient(keep)?;
        self.stats.readback_scatter_pack_seconds += t.elapsed().as_secs_f64();
        Ok(result)
    }
}
impl TileExecutor64 for CudaTileExecutor64 {
    fn execute(&mut self, p: &StreamedTile64) -> Result<Vec<(u64, CellUpdate)>, Error> {
        match self.packet(p) {
            Ok(v) => Ok(v),
            Err(e) => {
                self.last_error = Some(format!("{e:?}"));
                Err(Error::InvalidCoefficient)
            }
        }
    }
}
