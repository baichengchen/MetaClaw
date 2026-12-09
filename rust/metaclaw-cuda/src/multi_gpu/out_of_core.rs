//! Host-resident temporal slabs using one reusable CUDA allocation set.
//!
//! Each sweep reads one immutable global time endpoint. Only owned samples are
//! committed, after every slab has completed. Canonical Layout needs k+1 guard
//! cells for k complete H/E steps because transverse E boundary nodes are absent.
use super::*;

struct Endpoint<T: Scalar> {
    e: Vec<T>,
    h: Vec<T>,
    he: Vec<T>,
    hh: Vec<T>,
}
impl<T: Scalar> Endpoint<T> {
    fn new(domain: &PreparedDomain<T>) -> Self {
        Self {
            e: vec![T::default(); domain.e.len()],
            h: vec![T::default(); domain.h.len()],
            he: vec![T::default(); domain.he.len()],
            hh: vec![T::default(); domain.hh.len()],
        }
    }
    fn scatter(&mut self, packet: &SlabPacket<T>) {
        for field in [Field::Magnetic, Field::Electric] {
            let (values, history) = if field == Field::Electric {
                (&mut self.e, &mut self.he)
            } else {
                (&mut self.h, &mut self.hh)
            };
            let gn = values.len();
            let ln = packet.domain.field(field).len();
            packet.owned_runs(field, |global, local, n| {
                values[global..global + n]
                    .copy_from_slice(&packet.domain.field(field)[local..local + n]);
                for term in 0..2 {
                    let (g, l) = (term * gn + global, term * ln + local);
                    history[g..g + n].copy_from_slice(&packet.domain.history(field)[l..l + n]);
                }
            });
        }
    }
    fn commit(&mut self, domain: &mut PreparedDomain<T>) {
        std::mem::swap(&mut self.e, &mut domain.e);
        std::mem::swap(&mut self.h, &mut domain.h);
        std::mem::swap(&mut self.he, &mut domain.he);
        std::mem::swap(&mut self.hh, &mut domain.hh);
    }
}

/// A conservative source admission, preserving the global rank-one reduction.
/// The source must occur only in its owning packet, outside all other packets'
/// guard layers; otherwise a nonlocal source could couple an artificial face
/// error directly into the owned region before the temporal dependency cone.
fn source_owner<T: Scalar>(
    source: Option<&RankOne<T>>,
    plan: &SlabPlan,
    packets: &[SlabPacket<T>],
    padding: u64,
) -> Result<Option<usize>, ApiError> {
    let Some(source) = source else {
        return Ok(None);
    };
    let owner = plan
        .owner(Field::Electric, source.indices[0] as u64)
        .ok_or_else(|| invalid("Out-of-core source owner is missing."))?;
    if source.indices.iter().any(|&i| {
        plan.owner(Field::Electric, i as u64) != Some(owner)
            || plan
                .grid()
                .decode(Field::Electric, i as u64)
                .is_none_or(|(_, p)| plan.cuts().any(|c| c.abs_diff(p[plan.axis()]) <= padding))
            || packets[owner]
                .global_to_local(Field::Electric, i as u64)
                .is_none()
    }) {
        return Err(invalid(
            "The port lies within k+1 cells of a slab cut; move it or change the block length.",
        ));
    }
    for (slot, packet) in packets.iter().enumerate() {
        if slot != owner
            && source
                .indices
                .iter()
                .any(|&i| packet.global_to_local(Field::Electric, i as u64).is_some())
        {
            return Err(invalid(
                "The port lies within k+1 cells of a slab cut; move it or change the block length.",
            ));
        }
    }
    Ok(Some(owner))
}

fn auto_slabs<T: Scalar>(
    cells: [u64; 3],
    padding: u64,
    cap: u64,
    source: Option<&RankOne<T>>,
) -> Result<usize, ApiError> {
    let axis = metaclaw_harp::multi_gpu::plan::longest_axis(cells);
    let span = cells[axis] as usize;
    let source_bytes = source.map_or(0u128, |s| {
        let n = s.pulse.len() as u128;
        let f = s.frequencies.len() as u128;
        n * (32 + 16 * f) + 48 * f + (8 + T::BYTES as u128) * s.indices.len() as u128 + 160
    });
    for n in 1..=span {
        let mut largest = cells;
        // The two guard planes are present on interior slabs. The bound is
        // exact except where a remainder assigns the wider slab to an end.
        let extra = if n > 2 {
            2 * padding
        } else if n == 2 {
            padding
        } else {
            0
        };
        largest[axis] = (span.div_ceil(n) as u64 + extra).min(cells[axis]);
        let l = metaclaw_harp::Layout::new(largest.map(|x| x as usize)).map_err(mapped)?;
        let (ne, nh) = (l.count(true) as u128, l.count(false) as u128);
        let scalar =
            6 * ne + 4 * nh + largest.iter().sum::<u64>() as u128 + 3 * l.profile_rows() as u128;
        let maps = if T::BYTES == 4 { 8 * (ne + nh) } else { 0 };
        let bytes = scalar * T::BYTES as u128
            + ne
            + maps
            + 124
            + descriptor_bytes::<T>() as u128
            + source_bytes;
        if bytes <= u128::from(cap) {
            return Ok(n);
        }
    }
    Err(invalid(
        "One padded slab does not fit device memory at this block length.",
    ))
}

struct Pool<T: Scalar> {
    arena: KernelArena,
    module: usize,
    layout: usize,
    coefficients: [usize; 6],
    pec: usize,
    dynamic: [usize; 4],
    maps: Option<[usize; 2]>,
    descriptor: usize,
    staging: PinnedUploadBuffer,
    full_graphs: Vec<usize>,
    tail_graphs: Vec<usize>,
    port: Option<PortBuffers>,
    owner: Option<usize>,
    allocated: u64,
    uploaded: u64,
    downloaded: u64,
    transfer_seconds: f64,
    _scalar: std::marker::PhantomData<T>,
}

fn checked_bytes(count: usize, width: usize) -> Result<usize, ApiError> {
    count
        .checked_mul(width)
        .ok_or_else(|| invalid("Out-of-core byte count overflow."))
}
fn descriptor_bytes<T: Scalar>() -> usize {
    if T::BYTES == 4 {
        core::mem::size_of::<metaclaw_harp_device::YeeDeviceView>()
    } else {
        core::mem::size_of::<metaclaw_harp_device::float64::YeeView>()
    }
}
fn put_scalar<T: Scalar>(target: &mut [u8], value: T) {
    if T::BYTES == 4 {
        target.copy_from_slice(&(value.as_f64() as f32).to_ne_bytes());
    } else {
        target.copy_from_slice(&value.as_f64().to_ne_bytes());
    }
}

impl<T: Scalar> Pool<T> {
    fn new(
        ptx: &str,
        device: usize,
        packets: &[SlabPacket<T>],
        source: Option<&RankOne<T>>,
        owner: Option<usize>,
        temporal: usize,
        tail: usize,
        reserve: u64,
        cap: u64,
    ) -> Result<Self, ApiError> {
        let mut coeff_len = [0usize; 6];
        let mut state_len = [0usize; 4];
        let mut pec_len = 0usize;
        for packet in packets {
            let d = &packet.domain;
            for (maximum, data) in
                coeff_len
                    .iter_mut()
                    .zip([&d.widths, &d.sh, &d.ie, &d.ca, &d.cb, &d.profiles])
            {
                *maximum = (*maximum).max(data.len());
            }
            for (maximum, data) in state_len.iter_mut().zip([&d.e, &d.h, &d.he, &d.hh]) {
                *maximum = (*maximum).max(data.len());
            }
            pec_len = pec_len.max(d.pec.len());
        }
        let maps_bytes = if T::BYTES == 4 {
            checked_bytes(
                state_len[0]
                    .checked_add(state_len[1])
                    .ok_or_else(|| invalid("Map count overflow."))?,
                8,
            )?
        } else {
            0
        };
        if T::BYTES == 4 && state_len[..2].iter().any(|&n| n > i32::MAX as usize / 2) {
            return Err(invalid(
                "Out-of-core dense CPML maps exceed i32 addressing.",
            ));
        }
        let mut needed = 124usize + descriptor_bytes::<T>();
        for count in coeff_len.iter().chain(&state_len) {
            needed = needed
                .checked_add(checked_bytes(*count, T::BYTES)?)
                .ok_or_else(|| invalid("Device pool size overflow."))?;
        }
        needed = needed
            .checked_add(pec_len)
            .and_then(|v| v.checked_add(maps_bytes))
            .ok_or_else(|| invalid("Device pool size overflow."))?;
        if let Some(s) = source {
            let phase_count = s
                .pulse
                .len()
                .checked_mul(s.frequencies.len())
                .ok_or_else(|| invalid("Phase table size overflow."))?;
            let source_bytes = checked_bytes(s.indices.len(), 8 + T::BYTES)?
                .checked_add(checked_bytes(s.pulse.len(), 8 + 24)?)
                .and_then(|v| v.checked_add(phase_count.checked_mul(16)?))
                .and_then(|v| v.checked_add(s.frequencies.len().checked_mul(48)?))
                .and_then(|v| v.checked_add(160))
                .ok_or_else(|| invalid("Source pool size overflow."))?;
            needed = needed
                .checked_add(source_bytes)
                .ok_or_else(|| invalid("Device pool size overflow."))?;
        }
        let mut arena = KernelArena::create(
            i32::try_from(device).map_err(|_| invalid("Device ordinal overflow."))?,
        )?;
        let budget = usize::try_from(cap).map_err(|_| invalid("Device budget overflow."))?;
        let reserve = usize::try_from(reserve).map_err(|_| invalid("Device reserve overflow."))?;
        if arena
            .resource_snapshot()?
            .admit_allocation(needed, budget, reserve)
            .is_err()
        {
            arena.close()?;
            return Err(invalid(
                "One padded slab does not fit device memory at this block length.",
            ));
        }
        let module = arena.load_ptx(ptx)?;
        let layout = arena.allocate_zeroed(124)?;
        let mut coefficients = [0usize; 6];
        for (id, &count) in coefficients.iter_mut().zip(&coeff_len) {
            *id = arena.allocate_zeroed(checked_bytes(count, T::BYTES)?)?;
        }
        let pec = arena.allocate_zeroed(pec_len)?;
        let mut dynamic = [0usize; 4];
        for (id, &count) in dynamic.iter_mut().zip(&state_len) {
            *id = arena.allocate_zeroed(checked_bytes(count, T::BYTES)?)?;
        }
        let maps = if T::BYTES == 4 {
            Some([
                arena.allocate_zeroed(checked_bytes(state_len[0], 8)?)?,
                arena.allocate_zeroed(checked_bytes(state_len[1], 8)?)?,
            ])
        } else {
            None
        };
        let descriptor = arena.allocate_zeroed(descriptor_bytes::<T>())?;
        // Map arrays and the largest dense history each need the same capacity.
        let staging_bytes = coeff_len
            .iter()
            .chain(&state_len)
            .copied()
            .max()
            .unwrap()
            .checked_mul(T::BYTES)
            .ok_or_else(|| invalid("Pinned staging size overflow."))?
            .max(pec_len)
            .max(124)
            .max(if T::BYTES == 4 {
                state_len[0].max(state_len[1]) * 8
            } else {
                0
            })
            .min(32 * 1024 * 1024);
        let staging = arena.pinned_upload_buffer(staging_bytes)?;
        let port = match (source, owner) {
            (Some(s), Some(slot)) => Some(DeviceSlab::prepare_port(
                &mut arena,
                &packets[slot],
                &dynamic,
                coefficients[4],
                s,
            )?),
            _ => None,
        };
        let mut pool = Self {
            arena,
            module,
            layout,
            coefficients,
            pec,
            dynamic,
            maps,
            descriptor,
            staging,
            full_graphs: Vec::with_capacity(packets.len()),
            tail_graphs: Vec::with_capacity(packets.len()),
            port,
            owner,
            allocated: needed as u64,
            uploaded: 0,
            downloaded: 0,
            transfer_seconds: 0.,
            _scalar: std::marker::PhantomData,
        };
        // Only Layout contents change between packets. All pointer bases and
        // the clock remain fixed for the entire pool lifetime.
        pool.bind_descriptor(&packets[0])?;
        for (slot, packet) in packets.iter().enumerate() {
            let full = pool.capture(packet, slot, temporal)?;
            pool.full_graphs.push(full);
            let last = if tail == 0 || tail == temporal {
                full
            } else {
                pool.capture(packet, slot, tail)?
            };
            pool.tail_graphs.push(last);
        }
        Ok(pool)
    }

    fn bind_descriptor(&mut self, packet: &SlabPacket<T>) -> Result<(), ApiError> {
        let mut raw = Vec::with_capacity(descriptor_bytes::<T>());
        append_pointer(&mut raw, &self.arena, self.layout)?;
        for &id in &self.coefficients {
            append_pointer(&mut raw, &self.arena, id)?;
        }
        append_pointer(&mut raw, &self.arena, self.pec)?;
        for &id in &self.dynamic[..2] {
            append_pointer(&mut raw, &self.arena, id)?;
        }
        if let Some(maps) = self.maps {
            for id in maps {
                append_pointer(&mut raw, &self.arena, id)?;
            }
        }
        for &id in &self.dynamic[2..] {
            append_pointer(&mut raw, &self.arena, id)?;
        }
        if T::BYTES == 4 {
            raw.extend_from_slice(&(packet.domain.dt.as_f64() as f32).to_ne_bytes());
            raw.extend_from_slice(&[0; 4]);
        } else {
            raw.extend_from_slice(&packet.domain.dt.as_f64().to_ne_bytes());
        }
        self.arena.write(self.descriptor, &raw)
    }
    fn capture(
        &mut self,
        packet: &SlabPacket<T>,
        slot: usize,
        steps: usize,
    ) -> Result<usize, ApiError> {
        self.arena.begin_capture()?;
        for _ in 0..steps {
            for field in [Field::Magnetic, Field::Electric] {
                let name = match (T::BYTES, field) {
                    (4, Field::Magnetic) => "harp_rust_h",
                    (4, Field::Electric) => "harp_rust_e",
                    (_, Field::Magnetic) => "harp_f64_h",
                    (_, Field::Electric) => "harp_f64_e",
                };
                // SAFETY: Preallocated canonical descriptor; all local extents
                // validated by SlabPacket, one output per canonical thread.
                unsafe {
                    self.arena.launch_descriptor(
                        self.module,
                        name,
                        self.descriptor,
                        packet.domain.layout.count(field == Field::Electric),
                    )?;
                }
                if field == Field::Electric && self.owner == Some(slot) {
                    if let Some(port) = &self.port {
                        // SAFETY: Port support belongs to this exact packet;
                        // its resident clock never advances on another packet.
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
            }
        }
        self.arena.end_capture()
    }
    fn upload_scalars(&mut self, id: usize, values: &[T]) -> Result<(), ApiError> {
        let chunk = self.staging.byte_len() / T::BYTES;
        for (i, values) in values.chunks(chunk).enumerate() {
            let used = checked_bytes(values.len(), T::BYTES)?;
            for (target, &value) in self.staging.bytes_mut()?[..used]
                .chunks_exact_mut(T::BYTES)
                .zip(values)
            {
                put_scalar(target, value);
            }
            self.arena
                .write_pinned(id, i * chunk * T::BYTES, &self.staging, used)?;
            self.uploaded += used as u64;
        }
        Ok(())
    }
    fn upload(&mut self, packet: &SlabPacket<T>) -> Result<(), ApiError> {
        let start = Instant::now();
        let d = &packet.domain;
        let raw = self.staging.bytes_mut()?;
        for (target, value) in raw[..124].chunks_exact_mut(4).zip(d.layout.v) {
            target.copy_from_slice(&value.to_ne_bytes());
        }
        self.arena
            .write_pinned(self.layout, 0, &self.staging, 124)?;
        self.uploaded += 124;
        for (id, values) in
            self.coefficients
                .into_iter()
                .zip([&d.widths, &d.sh, &d.ie, &d.ca, &d.cb, &d.profiles])
        {
            self.upload_scalars(id, values)?;
        }
        let chunk = self.staging.byte_len();
        for (i, values) in d.pec.chunks(chunk).enumerate() {
            self.staging.bytes_mut()?[..values.len()].copy_from_slice(values);
            self.arena
                .write_pinned(self.pec, i * chunk, &self.staging, values.len())?;
            self.uploaded += values.len() as u64;
        }
        for (id, values) in self.dynamic.into_iter().zip([&d.e, &d.h, &d.he, &d.hh]) {
            self.upload_scalars(id, values)?;
        }
        if let Some(maps) = self.maps {
            for (id, n) in maps.into_iter().zip([d.e.len(), d.h.len()]) {
                let chunk = self.staging.byte_len() / 8;
                for start in (0..n).step_by(chunk) {
                    let used = checked_bytes(chunk.min(n - start), 8)?;
                    for (i, pair) in
                        (start..n).zip(self.staging.bytes_mut()?[..used].chunks_exact_mut(8))
                    {
                        pair[..4].copy_from_slice(&(i as i32).to_ne_bytes());
                        pair[4..].copy_from_slice(&((n + i) as i32).to_ne_bytes());
                    }
                    self.arena
                        .write_pinned(id, start * 8, &self.staging, used)?;
                    self.uploaded += used as u64;
                }
            }
        }
        self.transfer_seconds += start.elapsed().as_secs_f64();
        Ok(())
    }
    fn readback(
        &mut self,
        packet: &mut SlabPacket<T>,
        ranges: &[Vec<(usize, usize)>; 4],
    ) -> Result<(), ApiError> {
        let start = Instant::now();
        for ((id, values), runs) in self
            .dynamic
            .into_iter()
            .zip([
                &mut packet.domain.e,
                &mut packet.domain.h,
                &mut packet.domain.he,
                &mut packet.domain.hh,
            ])
            .zip(ranges)
        {
            let chunk = self.staging.byte_len() / T::BYTES;
            for &(start, len) in runs {
                for (i, values) in values[start..start + len].chunks_mut(chunk).enumerate() {
                    let used = checked_bytes(values.len(), T::BYTES)?;
                    self.arena.read_pinned_at(
                        id,
                        (start + i * chunk) * T::BYTES,
                        &mut self.staging,
                        used,
                    )?;
                    for (target, raw) in values
                        .iter_mut()
                        .zip(self.staging.bytes()?[..used].chunks_exact(T::BYTES))
                    {
                        *target = T::decode(raw);
                        if !target.finite() {
                            return Err(invalid("Out-of-core CUDA slab produced nonfinite state."));
                        }
                    }
                    self.downloaded += used as u64;
                }
            }
        }
        self.transfer_seconds += start.elapsed().as_secs_f64();
        Ok(())
    }
    fn port_output(&self) -> Result<([f64; 5], Vec<Complex64>, Vec<[f64; 3]>), ApiError> {
        let Some(port) = &self.port else {
            return Ok(([0.; 5], Vec::new(), Vec::new()));
        };
        let raw = self.arena.read(port.state)?;
        let mut state = [0.; 5];
        for (value, b) in state.iter_mut().zip(raw.chunks_exact(8)) {
            *value = f64::decode(b);
        }
        let raw = self.arena.read(port.dft)?;
        let dft = raw
            .chunks_exact(16)
            .map(|b| Complex64 {
                re: f64::decode(&b[..8]),
                im: f64::decode(&b[8..]),
            })
            .collect();
        let raw = self.arena.read(port.history)?;
        let history = raw
            .chunks_exact(24)
            .map(|b| {
                [
                    f64::decode(&b[..8]),
                    f64::decode(&b[8..16]),
                    f64::decode(&b[16..]),
                ]
            })
            .collect();
        Ok((state, dft, history))
    }
    fn close(self) -> Result<(), ApiError> {
        // Close even if releasing the host pin fails, retaining failure evidence.
        let pin = self.staging.close();
        let device = self.arena.close();
        pin.and(device)
    }
}

/// One-GPU host-resident sweep. `device_budget_bytes` is a hard allocation cap;
/// it can be smaller than physical VRAM for repeatable arithmetic qualification.
/// The full grid and two dynamic time endpoints stay in host RAM. A successful
/// call establishes native completion, not physical/convergence qualification.
#[allow(clippy::too_many_arguments)]
pub fn run_out_of_core<T: Scalar>(
    ptx: &str,
    mut domain: PreparedDomain<T>,
    device: usize,
    slab_count: usize,
    temporal_steps: usize,
    source: Option<&RankOne<T>>,
    steps: usize,
    reserve_bytes: u64,
    device_budget_bytes: u64,
) -> Result<ResultState<T>, ApiError> {
    domain
        .layout
        .validate()
        .map_err(|_| invalid("The global grid exceeds the native 32-bit field offsets."))?;
    domain.validate().map_err(mapped)?;
    if steps == 0
        || temporal_steps == 0
        || temporal_steps > 64
        || reserve_bytes < 64 * 1024 * 1024
        || device_budget_bytes == 0
    {
        return Err(invalid(
            "Out-of-core requires positive steps, 1..64 temporal steps, a device budget, and at least 64 MiB headroom.",
        ));
    }
    if let Some(source) = source {
        source.validate(&domain, steps)?;
        if !T::from_f64(source.dt).bit_equal(domain.dt) {
            return Err(invalid("Out-of-core source and field clocks differ."));
        }
    }
    let started = Instant::now();
    let cells = domain.grid().map_err(mapped)?.cells();
    let padding =
        u64::try_from(temporal_steps).map_err(|_| invalid("Temporal padding overflow."))? + 1;
    let slab_count = if slab_count == 0 {
        let ordinal = i32::try_from(device).map_err(|_| invalid("Device ordinal overflow."))?;
        let free = crate::driver::resource_probe(ordinal)?.free_bytes as u64;
        let budget = device_budget_bytes.min(free.saturating_sub(reserve_bytes) / 5 * 4);
        auto_slabs::<T>(cells, padding, budget, source)?
    } else {
        slab_count
    };
    if slab_count > cells[metaclaw_harp::multi_gpu::plan::longest_axis(cells)] as usize {
        return Err(invalid(
            "The requested slab count exceeds the decomposition axis.",
        ));
    }
    let devices = vec![device; slab_count];
    let plan = SlabPlan::new(cells, &devices).map_err(mapped)?;
    let mut packets = plan
        .slabs()
        .iter()
        .map(|slab| SlabPacket::gather(&domain, slab.cells, padding).map_err(mapped))
        .collect::<Result<Vec<_>, _>>()?;
    let owner = source_owner(source, &plan, &packets, padding)?;
    let ranges = packets
        .iter()
        .map(|p| {
            let mut r: [Vec<(usize, usize)>; 4] = core::array::from_fn(|_| Vec::new());
            for (i, f) in [Field::Electric, Field::Magnetic].into_iter().enumerate() {
                let len = p.domain.field(f).len();
                p.owned_runs(f, |_, l, n| r[i].push((l, n)));
                for term in 0..2 {
                    for j in 0..r[i].len() {
                        let (l, n) = r[i][j];
                        r[i + 2].push((l + term * len, n));
                    }
                }
            }
            r
        })
        .collect::<Vec<_>>();
    let mut endpoint = Endpoint::new(&domain);
    let mut pool = Pool::new(
        ptx,
        device,
        &packets,
        source,
        owner,
        temporal_steps,
        steps % temporal_steps,
        reserve_bytes,
        device_budget_bytes,
    )?;
    let setup_seconds = started.elapsed().as_secs_f64();
    let operation = (|| {
        let mut propagation_seconds = 0.;
        let mut readback_seconds = 0.;
        let mut completed = 0usize;
        let mut blocks = 0usize;
        let mut block_io = Vec::with_capacity(steps.div_ceil(temporal_steps));
        while completed < steps {
            let count = temporal_steps.min(steps - completed);
            let (up, down, transfer) = (pool.uploaded, pool.downloaded, pool.transfer_seconds);
            for (slot, packet) in packets.iter_mut().enumerate() {
                packet.gather_into(&domain).map_err(mapped)?;
                pool.upload(packet)?;
                let graph = if count == temporal_steps {
                    pool.full_graphs[slot]
                } else {
                    pool.tail_graphs[slot]
                };
                let launch = Instant::now();
                pool.arena.replay(graph)?;
                pool.arena.synchronize()?;
                propagation_seconds += launch.elapsed().as_secs_f64();
                let read = Instant::now();
                pool.readback(packet, &ranges[slot])?;
                endpoint.scatter(packet);
                readback_seconds += read.elapsed().as_secs_f64();
            }
            // No slab ever reads a newly computed neighbor endpoint above.
            endpoint.commit(&mut domain);
            completed += count;
            blocks += 1;
            block_io.push(BlockIo {
                endpoint_step: completed,
                uploaded_bytes: pool.uploaded - up,
                downloaded_bytes: pool.downloaded - down,
                transfer_seconds: pool.transfer_seconds - transfer,
            });
        }
        let (port, port_dft, mut port_history) = pool.port_output()?;
        port_history.truncate(steps);
        Ok((
            port,
            port_dft,
            port_history,
            propagation_seconds,
            readback_seconds,
            blocks,
            block_io,
        ))
    })();
    let allocated = pool.allocated;
    let transferred_bytes = pool.uploaded + pool.downloaded;
    let transfer_seconds = pool.transfer_seconds;
    let cleanup = pool.close();
    let (port, port_dft, port_history, propagation_seconds, readback_seconds, blocks, block_io) =
        match (operation, cleanup) {
            (_, Err(error)) => return Err(error),
            (Err(error), Ok(())) => return Err(error),
            (Ok(value), Ok(())) => value,
        };
    Ok(ResultState {
        domain,
        port,
        port_dft,
        port_history,
        statistics: Statistics {
            devices: vec![device],
            steps,
            cells: plan.grid().cells().iter().product(),
            setup_seconds,
            propagation_seconds,
            readback_seconds,
            transferred_bytes,
            transfer_seconds,
            resident_device_bytes: allocated,
            temporal_steps,
            blocks,
            explicit_closes: 1,
            block_io,
            ..Default::default()
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> PreparedDomain<f64> {
        let layout = metaclaw_harp::Layout::new([40, 5, 4]).unwrap();
        let ne = layout.count(true);
        let nh = layout.count(false);
        PreparedDomain {
            layout,
            dt: 0.01,
            widths: vec![1.; 49],
            sh: vec![1.; nh],
            ie: vec![1.; ne],
            ca: vec![1.; ne],
            cb: vec![0.01; ne],
            profiles: (0..layout.profile_rows())
                .flat_map(|_| [1., 0., 1.])
                .collect(),
            pec: vec![0; ne],
            e: vec![0.; ne],
            h: vec![0.; nh],
            he: vec![0.; 2 * ne],
            hh: vec![0.; 2 * nh],
        }
    }
    #[test]
    fn source_refuses_temporal_guard_and_cross_slab_support() {
        let domain = fixture();
        let plan = SlabPlan::new([40, 5, 4], &[0, 0]).unwrap();
        let packets: Vec<_> = plan
            .slabs()
            .iter()
            .map(|s| SlabPacket::gather(&domain, s.cells, 3).unwrap())
            .collect();
        let index = |x| {
            domain
                .grid()
                .unwrap()
                .index(Field::Electric, 0, [x, 2, 2])
                .unwrap() as usize
        };
        let mut source = RankOne {
            indices: vec![index(8)],
            g: vec![1.],
            pulse: vec![0.; 4],
            frequencies: vec![1.],
            dt: 0.01,
            resistance: 50.,
        };
        assert_eq!(
            source_owner(Some(&source), &plan, &packets, 3).unwrap(),
            Some(0)
        );
        source.indices[0] = index(19);
        assert!(source_owner(Some(&source), &plan, &packets, 3).is_err());
        source.indices.push(index(20));
        source.g.push(1.);
        assert!(source_owner(Some(&source), &plan, &packets, 3).is_err());
    }
    #[test]
    fn scalar_staging_preserves_finite_bits() {
        for value in [0.0f64, -0.0, f64::MIN_POSITIVE, -3.25, f64::MAX] {
            let mut raw = [0u8; 8];
            put_scalar(&mut raw, value);
            assert_eq!(f64::decode(&raw).to_bits(), value.to_bits());
        }
        for value in [0.0f32, -0.0, f32::MIN_POSITIVE, -3.25, f32::MAX] {
            let mut raw = [0u8; 4];
            put_scalar(&mut raw, value);
            assert_eq!(f32::decode(&raw).to_bits(), value.to_bits());
        }
    }
}
