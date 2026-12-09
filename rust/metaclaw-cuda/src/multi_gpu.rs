//! Explicit opt-in, thread-owned CUDA slabs. Legacy scene routes are unchanged.
//!
//! Copies preserve field bits; a complete rank-one port stays on one owner.
//! No arithmetic reduction is reordered by the decomposition.
use crate::driver::{KernelArena, PinnedUploadBuffer};
use metaclaw_contracts::{ApiError, ErrorCode};
use metaclaw_harp::{
    multi_gpu::{
        plan::SlabPlan,
        staging::{PreparedDomain, Real, SlabPacket},
    },
    observe::Complex64,
    tiled_grid::{Bounds64, Field},
};
use serde::Serialize;
use std::sync::{
    Arc, Barrier, Mutex,
    atomic::{AtomicBool, Ordering},
};
use std::time::Instant;

mod out_of_core;
pub mod scene;
pub use out_of_core::run_out_of_core;

pub(crate) fn invalid(message: impl Into<String>) -> ApiError {
    ApiError::new(ErrorCode::InvalidInput, message)
}
fn mapped(error: metaclaw_harp::Error) -> ApiError {
    invalid(format!("slab admission: {error:?}"))
}

/// Sealed by the canonical field/ABI implementations below.
mod private {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
}
pub trait Scalar: Real + private::Sealed {
    fn encode(self, out: &mut Vec<u8>);
    fn decode(bytes: &[u8]) -> Self;
}
impl Scalar for f32 {
    fn encode(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_ne_bytes());
    }
    fn decode(b: &[u8]) -> Self {
        Self::from_ne_bytes(b.try_into().expect("f32 width"))
    }
}
impl Scalar for f64 {
    fn encode(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_ne_bytes());
    }
    fn decode(b: &[u8]) -> Self {
        Self::from_ne_bytes(b.try_into().expect("f64 width"))
    }
}
fn bytes<T: Scalar>(v: &[T]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * T::BYTES);
    for &x in v {
        x.encode(&mut out);
    }
    out
}
fn words(v: &[usize]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_ne_bytes()).collect()
}
fn append_pointer(out: &mut Vec<u8>, arena: &KernelArena, id: usize) -> Result<(), ApiError> {
    out.extend_from_slice(&arena.pointer(id)?.to_ne_bytes());
    Ok(())
}
fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

#[derive(Clone, Debug)]
pub struct RankOne<T: Scalar> {
    pub indices: Vec<usize>,
    pub g: Vec<T>,
    pub pulse: Vec<f64>,
    pub frequencies: Vec<f64>,
    pub dt: f64,
    pub resistance: f64,
}
impl<T: Scalar> RankOne<T> {
    fn validate(&self, domain: &PreparedDomain<T>, steps: usize) -> Result<(), ApiError> {
        if self.indices.is_empty()
            || self.indices.len() != self.g.len()
            || self.pulse.len() < steps
            || self.frequencies.is_empty()
            || !self.dt.is_finite()
            || self.dt <= 0.
            || !self.resistance.is_finite()
            || self.resistance <= 0.
            || !T::from_f64(self.dt).bit_equal(domain.dt)
            || self
                .indices
                .iter()
                .any(|&i| i >= domain.e.len() || domain.pec[i] != 0)
            || self.g.iter().any(|x| !x.finite())
            || self
                .pulse
                .iter()
                .chain(&self.frequencies)
                .any(|x| !x.is_finite())
        {
            return Err(invalid(
                "Rank-one port arrays, clock, and resistance must be finite and valid.",
            ));
        }
        let mut indices = self.indices.clone();
        indices.sort_unstable();
        if indices.windows(2).any(|w| w[0] == w[1]) {
            return Err(invalid("Rank-one port indices must be unique."));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct Statistics {
    pub devices: Vec<usize>,
    pub steps: usize,
    pub cells: u64,
    pub setup_seconds: f64,
    pub propagation_seconds: f64,
    pub readback_seconds: f64,
    pub halo_bytes_per_step: u64,
    pub transferred_bytes: u64,
    pub transfer_seconds: f64,
    pub resident_device_bytes: u64,
    pub temporal_steps: usize,
    pub blocks: usize,
    pub explicit_closes: usize,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub block_io: Vec<BlockIo>,
}
#[derive(Clone, Debug, Serialize)]
pub struct BlockIo {
    pub endpoint_step: usize,
    pub uploaded_bytes: u64,
    pub downloaded_bytes: u64,
    pub transfer_seconds: f64,
}
pub struct ResultState<T: Scalar> {
    pub domain: PreparedDomain<T>,
    pub port: [f64; 5],
    pub port_dft: Vec<Complex64>,
    pub port_history: Vec<[f64; 3]>,
    pub statistics: Statistics,
}

struct Link {
    from: usize,
    to: usize,
    component: usize,
    field: Field,
    bounds: Bounds64,
    data: Mutex<Vec<u8>>,
}
struct Transfer {
    link: usize,
    field: Field,
    incoming: bool,
    descriptor: usize,
    device: usize,
    count: usize,
    pinned: PinnedUploadBuffer,
}
struct PortBuffers {
    state: usize,
    dft: usize,
    history: usize,
    descriptor: usize,
    frequencies: usize,
    steps: usize,
}

struct DeviceSlab<T: Scalar> {
    arena: KernelArena,
    module: usize,
    packet: SlabPacket<T>,
    descriptor: usize,
    dynamic: [usize; 4],
    port: Option<PortBuffers>,
    transfers: Vec<Transfer>,
    advance: [usize; 2],
    receive: [Option<usize>; 2],
    allocated: u64,
    transfer_seconds: f64,
}
pub(crate) fn slot(field: Field) -> usize {
    usize::from(field == Field::Electric)
}

impl<T: Scalar> DeviceSlab<T> {
    fn new(
        ptx: &str,
        device: usize,
        packet: SlabPacket<T>,
        source: Option<&RankOne<T>>,
        links: &[Link],
        slab: usize,
        reserve: u64,
    ) -> Result<Self, ApiError> {
        let d = &packet.domain;
        let mut arena = KernelArena::create(
            i32::try_from(device).map_err(|_| invalid("Device ordinal overflow."))?,
        )?;
        let extra = links
            .iter()
            .filter(|l| l.from == slab || l.to == slab)
            .map(|l| lock(&l.data).len() as u64 * (1 + 8 / T::BYTES as u64))
            .sum::<u64>();
        let source_bytes = source.map_or(0, |s| {
            ((s.pulse.len() * (32 + s.frequencies.len() * 16))
                + s.indices.len() * (8 + T::BYTES)
                + s.frequencies.len() * 48
                + 160) as u64
        });
        let maps = if T::BYTES == 4 {
            (d.e.len() + d.h.len()) as u64 * 8
        } else {
            0
        };
        let needed = d.bytes().map_err(mapped)? as u64 + extra + source_bytes + maps + 4096;
        arena.resource_snapshot()?.admit_allocation(
            needed as usize,
            usize::MAX,
            reserve as usize,
        )?;
        let module = arena.load_ptx(ptx)?;
        let layout = arena.upload(
            &d.layout
                .v
                .iter()
                .flat_map(|x| x.to_ne_bytes())
                .collect::<Vec<_>>(),
        )?;
        let arrays = [&d.widths, &d.sh, &d.ie, &d.ca, &d.cb, &d.profiles];
        let mut ids = Vec::new();
        for a in arrays {
            ids.push(arena.upload(&bytes(a))?);
        }
        let pec = arena.upload(&d.pec)?;
        let mut dynamic = [0; 4];
        for (dst, a) in dynamic.iter_mut().zip([&d.e, &d.h, &d.he, &d.hh]) {
            *dst = arena.upload(&bytes(a))?;
        }
        let mut descriptor = Vec::new();
        append_pointer(&mut descriptor, &arena, layout)?;
        for &id in &ids {
            append_pointer(&mut descriptor, &arena, id)?;
        }
        append_pointer(&mut descriptor, &arena, pec)?;
        append_pointer(&mut descriptor, &arena, dynamic[0])?;
        append_pointer(&mut descriptor, &arena, dynamic[1])?;
        if T::BYTES == 4 {
            for n in [d.e.len(), d.h.len()] {
                if 2 * n > i32::MAX as usize {
                    return Err(invalid("Dense CPML map exceeds i32 addressing."));
                }
                let map: Vec<u8> = (0..n)
                    .flat_map(|i| [i as i32, (n + i) as i32])
                    .flat_map(i32::to_ne_bytes)
                    .collect();
                let id = arena.upload(&map)?;
                append_pointer(&mut descriptor, &arena, id)?;
            }
        }
        append_pointer(&mut descriptor, &arena, dynamic[2])?;
        append_pointer(&mut descriptor, &arena, dynamic[3])?;
        if T::BYTES == 4 {
            descriptor.extend_from_slice(&(d.dt.as_f64() as f32).to_ne_bytes());
            descriptor.extend_from_slice(&[0; 4]);
        } else {
            descriptor.extend_from_slice(&d.dt.as_f64().to_ne_bytes());
        }
        let expected = if T::BYTES == 4 {
            core::mem::size_of::<metaclaw_harp_device::YeeDeviceView>()
        } else {
            core::mem::size_of::<metaclaw_harp_device::float64::YeeView>()
        };
        if descriptor.len() != expected {
            return Err(invalid("Canonical Yee descriptor ABI differs."));
        }
        let descriptor = arena.upload(&descriptor)?;
        let port = if let Some(source) = source {
            Some(Self::prepare_port(
                &mut arena, &packet, &dynamic, ids[4], source,
            )?)
        } else {
            None
        };
        let mut transfers = Vec::new();
        for (link_id, link) in links.iter().enumerate() {
            if link.from != slab && link.to != slab {
                continue;
            }
            let mut indices = Vec::new();
            for x in link.bounds.start[0]..link.bounds.end[0] {
                for y in link.bounds.start[1]..link.bounds.end[1] {
                    for z in link.bounds.start[2]..link.bounds.end[2] {
                        let global = packet
                            .global_grid()
                            .index(link.field, link.component, [x, y, z])
                            .ok_or_else(|| invalid("Global halo index is missing."))?;
                        indices.push(
                            packet
                                .global_to_local(link.field, global)
                                .ok_or_else(|| invalid("Local halo index is missing."))?,
                        );
                    }
                }
            }
            let count = indices.len();
            let map = arena.upload(&words(&indices))?;
            let packed = arena.allocate_zeroed(count * T::BYTES)?;
            let mut raw = Vec::new();
            append_pointer(
                &mut raw,
                &arena,
                dynamic[usize::from(link.field == Field::Magnetic)],
            )?;
            append_pointer(&mut raw, &arena, map)?;
            append_pointer(&mut raw, &arena, packed)?;
            raw.extend_from_slice(&count.to_ne_bytes());
            raw.extend_from_slice(&T::BYTES.to_ne_bytes());
            let desc = arena.upload(&raw)?;
            let pinned = arena.pinned_upload_buffer(count * T::BYTES)?;
            transfers.push(Transfer {
                link: link_id,
                field: link.field,
                incoming: link.to == slab,
                descriptor: desc,
                device: packed,
                count,
                pinned,
            });
        }
        let mut out = Self {
            arena,
            module,
            packet,
            descriptor,
            dynamic,
            port,
            transfers,
            advance: [0; 2],
            receive: [None; 2],
            allocated: needed,
            transfer_seconds: 0.,
        };
        for field in [Field::Magnetic, Field::Electric] {
            out.arena.begin_capture()?;
            out.launch_half(field)?;
            for tr in out
                .transfers
                .iter()
                .filter(|t| t.field == field && !t.incoming)
            {
                out.launch_transfer(tr, false)?;
            }
            out.advance[slot(field)] = out.arena.end_capture()?;
            if out.transfers.iter().any(|t| t.field == field && t.incoming) {
                out.arena.begin_capture()?;
                for tr in out
                    .transfers
                    .iter()
                    .filter(|t| t.field == field && t.incoming)
                {
                    out.launch_transfer(tr, true)?;
                }
                out.receive[slot(field)] = Some(out.arena.end_capture()?);
            }
        }
        Ok(out)
    }

    fn prepare_port(
        arena: &mut KernelArena,
        packet: &SlabPacket<T>,
        dynamic: &[usize; 4],
        cb: usize,
        s: &RankOne<T>,
    ) -> Result<PortBuffers, ApiError> {
        let indices = s
            .indices
            .iter()
            .map(|&i| {
                packet
                    .global_to_local(Field::Electric, i as u64)
                    .ok_or_else(|| invalid("Rank-one port does not fit this slab."))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let map = arena.upload(&words(&indices))?;
        let g = arena.upload(&bytes(&s.g))?;
        let pulse = arena.upload(&bytes(&s.pulse))?;
        let mut phases = Vec::with_capacity(s.pulse.len() * s.frequencies.len() * 16);
        for step in 0..s.pulse.len() {
            for &frequency in &s.frequencies {
                let angle = -core::f64::consts::TAU * frequency * ((step as f64 + 0.5) * s.dt);
                phases.extend_from_slice(&(angle.cos() * s.dt).to_ne_bytes());
                phases.extend_from_slice(&(angle.sin() * s.dt).to_ne_bytes());
            }
        }
        let phase = arena.upload(&phases)?;
        let state = arena.allocate_zeroed(5 * 8)?;
        let dft = arena.allocate_zeroed(3 * s.frequencies.len() * 16)?;
        let history = arena.allocate_zeroed(s.pulse.len() * 3 * 8)?;
        let mut raw = Vec::new();
        for id in [dynamic[0], cb, g, map] {
            append_pointer(&mut raw, arena, id)?;
        }
        raw.extend_from_slice(&packet.domain.e.len().to_ne_bytes());
        raw.extend_from_slice(&indices.len().to_ne_bytes());
        append_pointer(&mut raw, arena, pulse)?;
        raw.extend_from_slice(&s.pulse.len().to_ne_bytes());
        append_pointer(&mut raw, arena, state)?;
        raw.extend_from_slice(&s.frequencies.len().to_ne_bytes());
        for id in [phase, dft] {
            append_pointer(&mut raw, arena, id)?;
        }
        raw.extend_from_slice(&s.resistance.to_ne_bytes());
        raw.extend_from_slice(&T::BYTES.to_ne_bytes());
        append_pointer(&mut raw, arena, history)?;
        if raw.len() != 120 {
            return Err(invalid("Rank-one source descriptor ABI differs."));
        }
        let descriptor = arena.upload(&raw)?;
        Ok(PortBuffers {
            state,
            dft,
            history,
            descriptor,
            frequencies: s.frequencies.len(),
            steps: s.pulse.len(),
        })
    }

    fn launch_half(&self, field: Field) -> Result<(), ApiError> {
        let name = match (T::BYTES, field) {
            (4, Field::Electric) => "harp_rust_e",
            (4, _) => "harp_rust_h",
            (_, Field::Electric) => "harp_f64_e",
            _ => "harp_f64_h",
        };
        // SAFETY: Exact canonical ABI and checked local Layout, disjoint output
        // samples, immutable opposite fields, all allocations owned by arena.
        unsafe {
            self.arena.launch_descriptor(
                self.module,
                name,
                self.descriptor,
                self.packet.domain.layout.count(field == Field::Electric),
            )?;
        }
        if field == Field::Electric {
            if let Some(port) = &self.port {
                // SAFETY: Entire ordered source support belongs to this slab;
                // descriptor arrays and precomputed phase horizon are validated.
                unsafe {
                    self.arena.launch_descriptor(
                        self.module,
                        if T::BYTES == 4 {
                            "harp_mgpu_port32"
                        } else {
                            "harp_mgpu_port64"
                        },
                        port.descriptor,
                        1,
                    )?;
                }
            }
        }
        Ok(())
    }
    fn launch_transfer(&self, tr: &Transfer, incoming: bool) -> Result<(), ApiError> {
        // SAFETY: Checked unique local indices and exact scalar byte widths;
        // each receive owns disjoint ghost samples, copies do not do arithmetic.
        unsafe {
            self.arena.launch_descriptor(
                self.module,
                if incoming {
                    "harp_mgpu_unpack"
                } else {
                    "harp_mgpu_pack"
                },
                tr.descriptor,
                tr.count,
            )
        }
    }
    fn send(&mut self, field: Field, links: &[Link]) -> Result<(), ApiError> {
        let started = Instant::now();
        self.arena.replay(self.advance[slot(field)])?;
        for tr in self
            .transfers
            .iter_mut()
            .filter(|t| t.field == field && !t.incoming)
        {
            self.arena
                .read_pinned(tr.device, &mut tr.pinned, tr.count * T::BYTES)?;
            lock(&links[tr.link].data).copy_from_slice(tr.pinned.bytes()?);
        }
        self.arena.synchronize()?;
        self.transfer_seconds += started.elapsed().as_secs_f64();
        Ok(())
    }
    fn receive(&mut self, field: Field, links: &[Link]) -> Result<(), ApiError> {
        let started = Instant::now();
        for tr in self
            .transfers
            .iter_mut()
            .filter(|t| t.field == field && t.incoming)
        {
            tr.pinned
                .bytes_mut()?
                .copy_from_slice(&lock(&links[tr.link].data));
            self.arena
                .write_pinned(tr.device, 0, &tr.pinned, tr.count * T::BYTES)?;
        }
        if let Some(graph) = self.receive[slot(field)] {
            self.arena.replay(graph)?;
        }
        self.arena.synchronize()?;
        self.transfer_seconds += started.elapsed().as_secs_f64();
        Ok(())
    }
    fn readback(
        mut self,
    ) -> Result<
        (
            SlabPacket<T>,
            [f64; 5],
            Vec<Complex64>,
            Vec<[f64; 3]>,
            u64,
            f64,
        ),
        ApiError,
    > {
        for (id, target) in self.dynamic.iter().zip([
            &mut self.packet.domain.e,
            &mut self.packet.domain.h,
            &mut self.packet.domain.he,
            &mut self.packet.domain.hh,
        ]) {
            let raw = self.arena.read(*id)?;
            for (dst, b) in target.iter_mut().zip(raw.chunks_exact(T::BYTES)) {
                *dst = T::decode(b);
            }
        }
        let mut port = [0.; 5];
        let mut dft = Vec::new();
        let mut history = Vec::new();
        if let Some(p) = &self.port {
            let raw = self.arena.read(p.state)?;
            for (d, b) in port.iter_mut().zip(raw.chunks_exact(8)) {
                *d = f64::decode(b);
            }
            let raw = self.arena.read(p.dft)?;
            dft = raw
                .chunks_exact(16)
                .map(|b| Complex64 {
                    re: f64::decode(&b[..8]),
                    im: f64::decode(&b[8..]),
                })
                .collect();
            let raw = self.arena.read(p.history)?;
            history = raw
                .chunks_exact(24)
                .map(|b| {
                    [
                        f64::decode(&b[..8]),
                        f64::decode(&b[8..16]),
                        f64::decode(&b[16..]),
                    ]
                })
                .collect();
            debug_assert_eq!(dft.len(), 3 * p.frequencies);
            debug_assert_eq!(history.len(), p.steps);
        }
        if self
            .packet
            .domain
            .e
            .iter()
            .chain(&self.packet.domain.h)
            .chain(&self.packet.domain.he)
            .chain(&self.packet.domain.hh)
            .any(|x| !x.finite())
        {
            self.close()?;
            return Err(invalid(
                "CUDA slab produced a nonfinite field or CPML history.",
            ));
        }
        let allocated = self.allocated;
        let transfer = self.transfer_seconds;
        for tr in self.transfers {
            tr.pinned.close()?;
        }
        self.arena.close()?;
        Ok((self.packet, port, dft, history, allocated, transfer))
    }
    fn close(self) -> Result<(), ApiError> {
        for tr in self.transfers {
            tr.pinned.close()?;
        }
        self.arena.close()
    }
}

/// Execute a single globally coupled job with one context/thread per slab.
/// Repeating an ordinal deliberately requests the one-GPU two-context diagnostic.
pub fn run_resident<T: Scalar>(
    ptx: &str,
    domain: PreparedDomain<T>,
    devices: &[usize],
    source: Option<&RankOne<T>>,
    steps: usize,
    reserve_bytes: u64,
) -> Result<ResultState<T>, ApiError> {
    domain.validate().map_err(mapped)?;
    if steps == 0 || reserve_bytes < 64 * 1024 * 1024 {
        return Err(invalid(
            "Positive steps and at least 64 MiB device headroom are required.",
        ));
    }
    if let Some(s) = source {
        s.validate(&domain, steps)?;
    }
    let plan = SlabPlan::new(domain.grid().map_err(mapped)?.cells(), devices).map_err(mapped)?;
    let owner = source.map(|s| {
        plan.owner(Field::Electric, s.indices[0] as u64)
            .expect("validated source")
    });
    if let Some(s) = source {
        if s.indices
            .iter()
            .any(|&i| plan.owner(Field::Electric, i as u64) != owner)
        {
            return Err(invalid(
                "A rank-one port crossing slab owners is unsupported.",
            ));
        }
    }
    let mut links = Vec::new();
    let mut per_step = 0u64;
    for field in [Field::Magnetic, Field::Electric] {
        for e in plan.required_exchanges(field).map_err(mapped)? {
            let n = e.bytes(T::BYTES as u64).map_err(mapped)?;
            per_step = per_step
                .checked_add(n)
                .ok_or_else(|| invalid("Halo byte count overflow."))?;
            links.push(Link {
                from: e.from,
                to: e.to,
                component: e.component,
                field,
                bounds: e.bounds,
                data: Mutex::new(vec![0; n as usize]),
            });
        }
    }
    let setup_start = Instant::now();
    let barrier = Arc::new(Barrier::new(devices.len()));
    let failed = AtomicBool::new(false);
    let results = std::thread::scope(|scope| {
        let mut workers = Vec::new();
        for slab in plan.slabs() {
            let barrier = Arc::clone(&barrier);
            let links = &links;
            let domain = &domain;
            let failed = &failed;
            workers.push(scope.spawn(move || {
                let mut error = None;
                let prepared = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let packet = SlabPacket::gather(domain, slab.cells, 1).map_err(mapped)?;
                    DeviceSlab::new(
                        ptx,
                        slab.device,
                        packet,
                        if owner == Some(slab.slot) {
                            source
                        } else {
                            None
                        },
                        links,
                        slab.slot,
                        reserve_bytes,
                    )
                }));
                let mut gpu = match prepared {
                    Ok(Ok(gpu)) => Some(gpu),
                    Ok(Err(e)) => {
                        error = Some(e);
                        None
                    }
                    Err(_) => {
                        error = Some(invalid("CUDA slab setup panicked."));
                        None
                    }
                };
                if gpu.is_none() {
                    failed.store(true, Ordering::Release);
                }
                barrier.wait();
                let setup = setup_start.elapsed().as_secs_f64();
                let start = Instant::now();
                for _ in 0..steps {
                    for field in [Field::Magnetic, Field::Electric] {
                        for receive in [false, true] {
                            if !failed.load(Ordering::Acquire) {
                                let action =
                                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                        let g = gpu.as_mut().expect("prepared slab");
                                        if receive {
                                            g.receive(field, links)
                                        } else {
                                            g.send(field, links)
                                        }
                                    }));
                                match action {
                                    Ok(Ok(())) => {}
                                    Ok(Err(e)) => {
                                        error = Some(e);
                                        failed.store(true, Ordering::Release);
                                    }
                                    Err(_) => {
                                        error = Some(invalid("CUDA slab execution panicked."));
                                        failed.store(true, Ordering::Release);
                                    }
                                }
                            }
                            barrier.wait();
                        }
                    }
                }
                let elapsed = start.elapsed().as_secs_f64();
                if failed.load(Ordering::Acquire) {
                    if let Some(g) = gpu {
                        if let Err(e) = g.close() {
                            error = Some(e);
                        }
                    }
                    return Err(error.unwrap_or_else(|| {
                        invalid("Another CUDA slab failed; the coupled job was cancelled.")
                    }));
                }
                let t = Instant::now();
                let result = gpu.expect("prepared slab").readback()?;
                Ok((result, setup, elapsed, t.elapsed().as_secs_f64()))
            }));
        }
        workers
            .into_iter()
            .map(|w| {
                w.join()
                    .unwrap_or_else(|_| Err(invalid("CUDA slab worker panicked during cleanup.")))
            })
            .collect::<Vec<_>>()
    });
    let mut out = ResultState {
        domain,
        port: [0.; 5],
        port_dft: Vec::new(),
        port_history: Vec::new(),
        statistics: Statistics {
            devices: devices.to_vec(),
            steps,
            cells: plan.grid().cells().iter().product(),
            halo_bytes_per_step: per_step,
            transferred_bytes: per_step * 2 * steps as u64,
            explicit_closes: 0,
            ..Default::default()
        },
    };
    // Keep deterministic slab order. No floating point result is reduced here.
    for result in results {
        let ((packet, port, dft, history, allocated, transfer), setup, elapsed, readback) = result?;
        packet
            .scatter(&mut out.domain, Field::Magnetic)
            .map_err(mapped)?;
        packet
            .scatter(&mut out.domain, Field::Electric)
            .map_err(mapped)?;
        if !dft.is_empty() {
            out.port = port;
            out.port_dft = dft;
            out.port_history = history.into_iter().take(steps).collect();
        }
        out.statistics.setup_seconds = out.statistics.setup_seconds.max(setup);
        out.statistics.propagation_seconds = out.statistics.propagation_seconds.max(elapsed);
        out.statistics.readback_seconds = out.statistics.readback_seconds.max(readback);
        out.statistics.resident_device_bytes += allocated;
        out.statistics.transfer_seconds = out.statistics.transfer_seconds.max(transfer);
        out.statistics.explicit_closes += 1;
    }
    Ok(out)
}
