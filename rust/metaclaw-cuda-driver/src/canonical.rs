//! Fixed embedded Rust-authored FP64 kernel. No user-supplied image or arena.
//! Default image remains sm_89; explicit sm_86 selection requires separate qualification.
#[derive(Clone, Copy, Debug)]
pub struct TileUpdate {
    pub value: f64,
    pub history: [f64; 2],
}
/// Borrowed inputs are fully shape/ABI checked before any upload allocation.
pub struct TileInput<'a> {
    pub layout: &'a [i32; 31],
    pub electric: bool,
    pub dt: f64,
    pub widths: &'a [f64],
    pub sh: &'a [f64],
    pub ie: &'a [f64],
    pub ca: &'a [f64],
    pub cb: &'a [f64],
    pub profiles: &'a [f64],
    pub pec: &'a [u8],
    pub e: &'a [f64],
    pub h: &'a [f64],
    pub he: &'a [f64],
    pub hh: &'a [f64],
    pub owned: &'a [(u64, usize)],
    pub packet_bytes: usize,
    pub host_budget: usize,
}
#[derive(Debug)]
pub struct TileCosts {
    pub device_bytes: usize,
    pub host_bytes: usize,
    pub output_count: usize,
}
impl TileInput<'_> {
    pub fn validate(&self) -> Result<TileCosts, ApiError> {
        if !cfg!(target_endian = "little") || core::mem::size_of::<usize>() != 8 {
            return Err(invalid(
                "canonical CUDA ABI requires little-endian 64-bit host",
            ));
        }
        let n = [self.layout[0], self.layout[1], self.layout[2]];
        if n.iter().any(|&v| !(2..i32::MAX).contains(&v)) {
            return Err(invalid("tile dimensions"));
        }
        let mut expected = [0i32; 31];
        let (mut ne, mut nh, mut nw) = (0usize, 0usize, 0usize);
        for a in 0..3 {
            expected[a] = n[a];
            expected[28 + a] = i32::try_from(nw).map_err(|_| invalid("width overflow"))?;
            nw = nw
                .checked_add(n[a] as usize)
                .ok_or_else(|| invalid("width overflow"))?;
        }
        for c in 0..3 {
            expected[13 + c] = i32::try_from(ne).map_err(|_| invalid("E overflow"))?;
            expected[25 + c] = i32::try_from(nh).map_err(|_| invalid("H overflow"))?;
            let (mut ec, mut hc) = (1usize, 1usize);
            for a in 0..3 {
                let ed = n[a] as usize - usize::from(a != c);
                let hd = n[a] as usize + usize::from(a == c);
                expected[4 + 3 * c + a] = ed as i32;
                expected[16 + 3 * c + a] = hd as i32;
                ec = ec.checked_mul(ed).ok_or_else(|| invalid("E product"))?;
                hc = hc.checked_mul(hd).ok_or_else(|| invalid("H product"))?;
            }
            ne = ne.checked_add(ec).ok_or_else(|| invalid("E sum"))?;
            nh = nh.checked_add(hc).ok_or_else(|| invalid("H sum"))?;
        }
        if ne > i32::MAX as usize / 2
            || nh > i32::MAX as usize / 2
            || nw > (i32::MAX as usize - 3) / 2
            || expected != *self.layout
        {
            return Err(invalid("canonical layout mismatch"));
        }
        let np = 3 * (2 * nw + 3);
        if self.widths.len() != nw
            || self.sh.len() != nh
            || self.ie.len() != ne
            || self.ca.len() != ne
            || self.cb.len() != ne
            || self.profiles.len() != np
            || self.pec.len() != ne
            || self.e.len() != ne
            || self.h.len() != nh
            || self.he.len() != 2 * ne
            || self.hh.len() != 2 * nh
        {
            return Err(invalid("tile array shape"));
        }
        for v in [
            self.widths,
            self.sh,
            self.ie,
            self.ca,
            self.cb,
            self.profiles,
            self.e,
            self.h,
            self.he,
            self.hh,
        ] {
            if v.iter().any(|v| !v.is_finite()) {
                return Err(invalid("nonfinite tile"));
            }
        }
        if !self.dt.is_finite()
            || self.dt <= 0.
            || self.widths.iter().any(|&v| v <= 0.)
            || self.ie.iter().any(|&v| v <= 0.)
            || self.sh.iter().any(|&v| v < 0.)
            || self.cb.iter().any(|&v| v <= 0.)
            || self.pec.iter().any(|&v| v > 1)
        {
            return Err(invalid("tile coefficients"));
        }
        let output_count = if self.electric { ne } else { nh };
        if self.owned.iter().any(|&(_, i)| i >= output_count)
            || self.owned.windows(2).any(|w| w[0].0 >= w[1].0)
        {
            return Err(invalid("tile ownership"));
        }
        let scalars = nw + np + 6 * ne + 4 * nh;
        let device_bytes = scalars
            .checked_mul(8)
            .and_then(|v| v.checked_add(ne + 124 + 104))
            .ok_or_else(|| invalid("device bytes"))?;
        // Simultaneous encoded upload copies, raw and decoded readbacks, returned
        // owned tuples, descriptor/vector metadata and conservative driver scratch.
        let host_bytes = device_bytes
            .checked_add(output_count * 48)
            .and_then(|v| v.checked_add(self.owned.len() * 32))
            .and_then(|v| v.checked_add(65536))
            .ok_or_else(|| invalid("host bytes"))?;
        Ok(TileCosts {
            device_bytes,
            host_bytes,
            output_count,
        })
    }
}
use crate::driver::{KernelArena, resource_probe};
use metaclaw_contracts::{ApiError, ErrorCode};
use serde::Serialize;
use std::time::Instant;
#[derive(Default, Serialize)]
pub struct TileGpuStats64 {
    pub image: Option<crate::fixed_image::FixedImageProvenance>,
    pub launches: u64,
    pub staging_io: crate::driver::StagingIoTiming,
    pub uploaded_bytes: u64,
    pub downloaded_bytes: u64,
    pub peak_payload_bytes: usize,
    pub peak_host_staging_bytes: usize,
    pub context_module_seconds: f64,
    pub upload_seconds: f64,
    pub kernel_seconds: f64,
    pub readback_scatter_pack_seconds: f64,
}
pub struct CanonicalTileKernel {
    arena: KernelArena,
    module: usize,
    cap: usize,
    reserve: usize,
    max_launches: u64,
    deadline_seconds: f64,
    start: Instant,
    stats: TileGpuStats64,
    last_error: Option<String>,
    reuse: bool,
    buffer_ids: Option<[usize; 13]>,
    capacities: [usize; 13],
}
pub(crate) fn invalid(s: &str) -> ApiError {
    ApiError::new(ErrorCode::InvalidInput, s)
}
pub(crate) fn encode<const N: usize>(
    n: usize,
    values: impl Iterator<Item = [u8; N]>,
) -> Result<Vec<u8>, ApiError> {
    let count = n
        .checked_mul(N)
        .ok_or_else(|| invalid("encoding byte overflow"))?;
    let mut out = Vec::new();
    out.try_reserve_exact(count)
        .map_err(|_| invalid("encoding allocation"))?;
    for bytes in values {
        out.extend_from_slice(&bytes);
    }
    if out.len() != count {
        return Err(invalid("encoding length"));
    }
    Ok(out)
}
pub(crate) fn bytes(v: &[f64]) -> Result<Vec<u8>, ApiError> {
    encode(v.len(), v.iter().map(|v| v.to_ne_bytes()))
}
pub(crate) fn decode(v: Vec<u8>) -> Result<Vec<f64>, ApiError> {
    if !v.len().is_multiple_of(8) {
        return Err(invalid("readback byte shape"));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(v.len() / 8)
        .map_err(|_| invalid("decode allocation"))?;
    out.extend(v.as_chunks::<8>().0.iter().map(|v| f64::from_ne_bytes(*v)));
    Ok(out)
}
impl CanonicalTileKernel {
    pub fn new(
        device: i32,
        cap: usize,
        reserve: usize,
        max_launches: u64,
        deadline_seconds: f64,
    ) -> Result<Self, ApiError> {
        Self::new_for_architecture(
            device,
            cap,
            reserve,
            max_launches,
            deadline_seconds,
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
        deadline_seconds: f64,
        architecture: crate::fixed_image::CanonicalArchitecture,
    ) -> Result<Self, ApiError> {
        if cap == 0
            || cap > 128 * 1024 * 1024
            || reserve < 1024 * 1024 * 1024
            || max_launches == 0
            || max_launches > 4096
            || !deadline_seconds.is_finite()
            || deadline_seconds <= 0.
            || deadline_seconds > 25.
        {
            return Err(invalid("bounded tile executor admission"));
        }
        resource_probe(device)?.admit_allocation(1, cap, reserve)?;
        let start = Instant::now();
        let mut arena = KernelArena::create(device)?;
        let selected =
            crate::fixed_image::image(architecture, crate::fixed_image::KernelFamily::Yee);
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
            deadline_seconds,
            start,
            stats,
            last_error: None,
            reuse: false,
            buffer_ids: None,
            capacities: [0; 13],
        })
    }
    /// Held experimental buffer path. Native qualification has not been run.
    /// Refuse activation while the work is deferred; default execution is unchanged.
    pub fn enable_buffer_reuse(&mut self) -> Result<(), ApiError> {
        Err(invalid("buffer reuse is held pending native qualification"))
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
    fn packet(&mut self, p: &TileInput<'_>) -> Result<Vec<(u64, TileUpdate)>, ApiError> {
        if self.last_error.is_some()
            || self.stats.launches >= self.max_launches
            || self.start.elapsed().as_secs_f64() > self.deadline_seconds
        {
            return Err(invalid("tile executor deadline/launch/poison gate"));
        }
        let counts = p.validate()?;
        let required = counts.device_bytes;
        let host_required = counts
            .host_bytes
            .checked_add(p.packet_bytes)
            .ok_or_else(|| invalid("host byte overflow"))?;
        if host_required > p.host_budget {
            return Err(invalid("simultaneous host staging budget"));
        }
        self.stats.peak_host_staging_bytes = self.stats.peak_host_staging_bytes.max(host_required);
        self.arena
            .resource_snapshot()?
            .admit_allocation(required, self.cap, self.reserve)?;
        let l = p.layout;
        let c = p;
        let (e, h, he, hh) = (p.e, p.h, p.he, p.hh);
        let payloads = [
            encode(l.len(), l.iter().map(|v| v.to_ne_bytes()))?,
            bytes(c.widths)?,
            bytes(c.sh)?,
            bytes(c.ie)?,
            bytes(c.ca)?,
            bytes(c.cb)?,
            bytes(c.profiles)?,
            encode(c.pec.len(), c.pec.iter().map(|&v| [v]))?,
            bytes(e)?,
            bytes(h)?,
            bytes(he)?,
            bytes(hh)?,
        ];
        let required = payloads.iter().map(Vec::len).sum::<usize>() + 104;
        self.arena
            .resource_snapshot()?
            .admit_allocation(required, self.cap, self.reserve)?;
        self.stats.peak_payload_bytes = self.stats.peak_payload_bytes.max(required);
        let keep = self.arena.allocation_count();
        let t = Instant::now();
        let mut ids = [0usize; 13];
        if self.reuse {
            let wanted =
                core::array::from_fn::<_, 13, _>(|i| if i == 12 { 104 } else { payloads[i].len() });
            let capacities =
                core::array::from_fn::<_, 13, _>(|i| wanted[i].max(self.capacities[i]));
            let resident = capacities
                .iter()
                .try_fold(0usize, |sum, &v| sum.checked_add(v))
                .ok_or_else(|| invalid("resident tile capacity overflow"))?;
            if resident > self.cap {
                return Err(invalid("resident tile capacity exceeds device cap"));
            }
            if self.buffer_ids.is_none() || capacities != self.capacities {
                // Every previous readback is fenced. Retire before growth: old and
                // new device sets never coexist. Any failure poisons this executor.
                self.arena.release_transient(0)?;
                self.buffer_ids = None;
                self.arena.resource_snapshot()?.admit_allocation(
                    resident,
                    self.cap,
                    self.reserve,
                )?;
                for i in 0..13 {
                    ids[i] = self.arena.allocate_zeroed(capacities[i])?;
                }
                self.buffer_ids = Some(ids);
                self.capacities = capacities;
            } else {
                ids = self
                    .buffer_ids
                    .ok_or_else(|| invalid("missing reusable tile set"))?;
            }
            for i in 0..12 {
                self.arena.write_prefix(ids[i], &payloads[i])?;
            }
            self.stats.peak_payload_bytes = self.stats.peak_payload_bytes.max(resident);
        } else {
            for i in 0..12 {
                ids[i] = self.arena.upload(&payloads[i])?;
            }
        }
        let mut descriptor = Vec::new();
        descriptor
            .try_reserve_exact(104)
            .map_err(|_| invalid("descriptor allocation"))?;
        for &id in &ids[..12] {
            descriptor.extend(self.arena.pointer(id)?.to_ne_bytes());
        }
        descriptor.extend(p.dt.to_ne_bytes());
        if descriptor.len() != 104 {
            return Err(invalid("tile ABI mismatch"));
        }
        if self.reuse {
            self.arena.write_prefix(ids[12], &descriptor)?;
        } else {
            ids[12] = self.arena.upload(&descriptor)?;
        }
        let descriptor = ids[12];
        self.stats.uploaded_bytes += required as u64;
        self.stats.upload_seconds += t.elapsed().as_secs_f64();
        self.arena.begin_timing()?;
        // SAFETY: Validated canonical FP64 ABI, checked local Layout/array lengths,
        // arena-owned nonaliasing allocations, immutable opposite fields, unique
        // field/history writes, and explicit completion before readback/release.
        unsafe {
            self.arena.launch_descriptor(
                self.module,
                if p.electric {
                    "harp_f64_e"
                } else {
                    "harp_f64_h"
                },
                descriptor,
                counts.output_count,
            )?;
        }
        self.stats.kernel_seconds += self.arena.finish_timing()?;
        self.stats.launches += 1;
        let t = Instant::now();
        let vi = if p.electric { 8 } else { 9 };
        let hi = if p.electric { 10 } else { 11 };
        let values = if self.reuse {
            self.arena.read_prefix(ids[vi], payloads[vi].len())?
        } else {
            self.arena.read(ids[vi])?
        };
        let history = if self.reuse {
            self.arena.read_prefix(ids[hi], payloads[hi].len())?
        } else {
            self.arena.read(ids[hi])?
        };
        self.stats.downloaded_bytes += (values.len() + history.len()) as u64;
        let values = decode(values)?;
        let history = decode(history)?;
        let mut result = Vec::new();
        result
            .try_reserve_exact(p.owned.len())
            .map_err(|_| invalid("tile result allocation"))?;
        for &(global, local) in p.owned {
            let v = TileUpdate {
                value: values[local],
                history: [history[local], history[values.len() + local]],
            };
            if !v.value.is_finite() || v.history.iter().any(|v| !v.is_finite()) {
                return Err(invalid("nonfinite GPU owned output"));
            }
            result.push((global, v));
        }
        if !self.reuse {
            self.arena.release_transient(keep)?;
        }
        self.stats.staging_io = self.arena.staging_io_timing();
        self.stats.readback_scatter_pack_seconds += t.elapsed().as_secs_f64();
        Ok(result)
    }
}
impl CanonicalTileKernel {
    pub fn execute(&mut self, p: &TileInput<'_>) -> Result<Vec<(u64, TileUpdate)>, ApiError> {
        match self.packet(p) {
            Ok(v) => Ok(v),
            Err(e) => {
                self.last_error = Some(format!("{e:?}"));
                Err(e)
            }
        }
    }
}
