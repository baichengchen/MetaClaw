//! Thread-confined Direct slab owners, ordered by global sample ownership.
use super::{invalid, mapped, words};
use crate::{
    driver::{KernelArena, PinnedUploadBuffer, resource_probe},
    float64::slab::SlabOwner64,
    harp::slab::SlabOwner32,
};
use metaclaw_contracts::ApiError;
use metaclaw_harp::{
    direct,
    float64::executor,
    multi_gpu::{
        plan::{HaloExchange, SlabPlan},
        scene_slab::{self, SlabMap},
    },
    observe::Complex64,
    tiled_grid::Field,
};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    sync::{
        Arc, Barrier, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread,
    time::Instant,
};

pub(crate) struct Links(Vec<(Field, HaloExchange, Mutex<Vec<u8>>)>);
pub(crate) struct LinkPayload {
    pub field: usize,
    pub indices: Vec<u8>,
    pub bytes: usize,
    incoming: bool,
    link: usize,
    count: usize,
}
pub(crate) struct LinkEnd {
    pub field: usize,
    pub incoming: bool,
    pub descriptor: usize,
    pub count: usize,
    link: usize,
    device: usize,
    pinned: PinnedUploadBuffer,
}
impl LinkPayload {
    pub(crate) fn descriptor(
        &self,
        a: &KernelArena,
        field: usize,
        index: usize,
        buffer: usize,
        width: usize,
    ) -> Result<Vec<u8>, ApiError> {
        let mut bytes = Vec::new();
        for i in [field, index, buffer] {
            super::append_pointer(&mut bytes, a, i)?;
        }
        bytes.extend(words(&[self.count, width]));
        Ok(bytes)
    }
    pub(crate) fn finish(
        self,
        a: &KernelArena,
        device: usize,
        descriptor: usize,
    ) -> Result<LinkEnd, ApiError> {
        Ok(LinkEnd {
            field: self.field,
            incoming: self.incoming,
            descriptor,
            count: self.count,
            link: self.link,
            device,
            pinned: a.pinned_upload_buffer(self.bytes)?,
        })
    }
}
pub(crate) fn link_payloads(
    map: &SlabMap,
    links: &Links,
    slot: usize,
    width: usize,
) -> Result<Vec<LinkPayload>, ApiError> {
    let mut out = Vec::new();
    for (link, (field, e, _)) in links.0.iter().enumerate() {
        if e.from != slot && e.to != slot {
            continue;
        }
        let mut indices = Vec::new();
        for x in e.bounds.start[0]..e.bounds.end[0] {
            for y in e.bounds.start[1]..e.bounds.end[1] {
                for z in e.bounds.start[2]..e.bounds.end[2] {
                    let global = map
                        .global
                        .index(*field, e.component, [x, y, z])
                        .ok_or_else(|| invalid("Invalid global halo."))?;
                    indices.push(
                        map.to_local(*field, global as usize)
                            .ok_or_else(|| invalid("Invalid local halo."))?,
                    );
                }
            }
        }
        let count = indices.len();
        out.push(LinkPayload {
            field: super::slot(*field),
            indices: words(&indices),
            bytes: count * width,
            incoming: e.to == slot,
            link,
            count,
        });
    }
    Ok(out)
}
pub(crate) fn capture_descriptors(
    arena: &mut KernelArena,
    module: usize,
    ends: &[LinkEnd],
) -> Result<[Option<usize>; 2], ApiError> {
    let mut graphs = [None; 2];
    for (i, graph) in graphs.iter_mut().enumerate() {
        let incoming = || ends.iter().filter(move |e| e.incoming && e.field == i);
        if incoming().next().is_none() {
            continue;
        }
        arena.begin_capture()?;
        let result = incoming().try_for_each(|e| {
            // SAFETY: This descriptor covers a unique set of checked ghost
            // destinations and has been bound to this arena's live buffers.
            unsafe { arena.launch_descriptor(module, "harp_mgpu_unpack", e.descriptor, e.count) }
        });
        let captured = arena.end_capture();
        result?;
        *graph = Some(captured?);
    }
    Ok(graphs)
}
pub(crate) struct Halo {
    ends: Vec<LinkEnd>,
    receive: [Option<usize>; 2],
    seconds: f64,
}
impl Halo {
    pub(crate) fn new(ends: Vec<LinkEnd>, receive: [Option<usize>; 2]) -> Self {
        Self {
            ends,
            receive,
            seconds: 0.,
        }
    }
    pub(crate) fn send(
        &mut self,
        arena: &KernelArena,
        field: usize,
        links: &Links,
    ) -> Result<(), ApiError> {
        let start = Instant::now();
        for e in self
            .ends
            .iter_mut()
            .filter(|e| e.field == field && !e.incoming)
        {
            let mut dst = super::lock(&links.0[e.link].2);
            arena.read_pinned(e.device, &mut e.pinned, dst.len())?;
            dst.copy_from_slice(e.pinned.bytes()?);
        }
        self.seconds += start.elapsed().as_secs_f64();
        Ok(())
    }
    pub(crate) fn receive(
        &mut self,
        arena: &KernelArena,
        field: usize,
        links: &Links,
    ) -> Result<(), ApiError> {
        let start = Instant::now();
        for e in self
            .ends
            .iter_mut()
            .filter(|e| e.field == field && e.incoming)
        {
            let src = super::lock(&links.0[e.link].2);
            e.pinned.bytes_mut()?.copy_from_slice(&src);
            arena.write_pinned(e.device, 0, &e.pinned, src.len())?;
        }
        if let Some(g) = self.receive[field] {
            arena.replay(g)?;
        }
        self.seconds += start.elapsed().as_secs_f64();
        Ok(())
    }
    pub(crate) fn seconds(&self) -> f64 {
        self.seconds
    }
    pub(crate) fn reset_clock(&mut self) {
        self.seconds = 0.;
    }
    pub(crate) fn close(self) -> Result<(), ApiError> {
        let mut result = Ok(());
        for e in self.ends {
            let close = e.pinned.close();
            result = result.and(close);
        }
        result
    }
}

pub(crate) struct Compact {
    pub port: [f64; 5],
    pub port_dft: Vec<Complex64>,
    pub history: Vec<[f64; 3]>,
    pub observer_dft: Vec<Complex64>,
    pub observer_samples: Vec<u64>,
    pub port_electric_endpoint: Vec<f64>,
    pub completed_steps: usize,
}
pub struct FieldArrays<T> {
    pub e: Vec<T>,
    pub h: Vec<T>,
}
pub(crate) trait LocalOwner<T> {
    fn send(&mut self, field: Field, links: &Links) -> Result<(), ApiError>;
    fn receive(&mut self, field: Field, links: &Links) -> Result<(), ApiError>;
    fn fence(&self) -> Result<(), ApiError>;
    fn outputs(&self) -> Result<Compact, ApiError>;
    fn fields(&self) -> Result<FieldArrays<T>, ApiError>;
    fn reset(&mut self) -> Result<(), ApiError>;
    fn exchange_seconds(&self) -> f64;
    fn allocated_bytes(&self) -> usize;
    fn close(self) -> Result<(), ApiError>;
}
#[derive(Clone, Copy)]
enum Command {
    Advance(usize),
    Outputs,
    Fields,
    Reset,
    Close,
}
enum Reply<T> {
    Done(f64),
    Ready(usize),
    Outputs(Compact),
    Fields(FieldArrays<T>),
}
struct Worker<T> {
    send: mpsc::Sender<Command>,
    recv: mpsc::Receiver<Result<Reply<T>, ApiError>>,
    join: thread::JoinHandle<()>,
}
struct SyncState {
    barrier: Barrier,
    failed: AtomicBool,
}
fn phase(
    result: &mut Result<(), ApiError>,
    shared: &SyncState,
    work: impl FnOnce() -> Result<(), ApiError>,
) {
    if !shared.failed.load(Ordering::Acquire) {
        *result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(work))
            .unwrap_or_else(|_| Err(invalid("A slab panicked during propagation.")));
        if result.is_err() {
            shared.failed.store(true, Ordering::Release);
        }
    }
}
fn advance<T>(
    owner: &mut impl LocalOwner<T>,
    n: usize,
    links: &Links,
    shared: &SyncState,
) -> Result<(), ApiError> {
    let mut status = Ok(());
    for _ in 0..n {
        for f in [Field::Magnetic, Field::Electric] {
            phase(&mut status, shared, || owner.send(f, links));
            shared.barrier.wait();
            phase(&mut status, shared, || owner.receive(f, links));
        }
        // Every worker sees the same failure before leaving the loop. The next
        // iteration's H send barrier prevents reusing the previous E link.
        // Continue the fixed barrier schedule even after an error.
    }
    let fence = owner.fence();
    status.and(fence)
}
fn start<T: Send + 'static, O: LocalOwner<T>>(
    setup: impl FnOnce() -> Result<O, ApiError> + Send + 'static,
    links: Arc<Links>,
    shared: Arc<SyncState>,
) -> Worker<T> {
    let (send, cmd) = mpsc::channel();
    let (reply, recv) = mpsc::channel();
    let join = thread::spawn(move || {
        let mut owner = match setup() {
            Ok(o) => o,
            Err(e) => {
                let _ = reply.send(Err(e));
                return;
            }
        };
        if reply
            .send(Ok(Reply::Ready(owner.allocated_bytes())))
            .is_ok()
        {
            while let Ok(c) = cmd.recv() {
                let result = match c {
                    Command::Advance(n) => advance(&mut owner, n, &links, &shared)
                        .map(|()| Reply::Done(owner.exchange_seconds())),
                    Command::Outputs => owner.outputs().map(Reply::Outputs),
                    Command::Fields => owner.fields().map(Reply::Fields),
                    Command::Reset => owner.reset().map(|()| Reply::Done(0.)),
                    Command::Close => {
                        let _ = reply.send(owner.close().map(|()| Reply::Done(0.)));
                        return;
                    }
                };
                if reply.send(result).is_err() {
                    break;
                }
            }
        }
        let _ = owner.close();
    });
    Worker { send, recv, join }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PlanOptions {
    pub axis: Option<usize>,
    pub max_cut_shift_cells: Option<u64>,
}
struct Slot {
    map: SlabMap,
    port: bool,
    observers: Vec<usize>,
}
struct Coordinator<T> {
    workers: Vec<Worker<T>>,
    slots: Vec<Slot>,
    plan: SlabPlan,
    shared: Arc<SyncState>,
    steps: usize,
    total: usize,
    obs_count: usize,
    obs_frequencies: usize,
    count: u64,
    exchange_wall: f64,
    propagation_wall: f64,
    bytes: usize,
    halo_bytes: u64,
}
impl<T> Drop for Coordinator<T> {
    fn drop(&mut self) {
        let _ = Self::join_all(&mut self.workers);
    }
}
impl<T> Coordinator<T> {
    fn join_all(workers: &mut Vec<Worker<T>>) -> Result<(), ApiError> {
        let mut result = Ok(());
        for w in workers.drain(..) {
            if w.send.send(Command::Close).is_ok() {
                let close = w
                    .recv
                    .recv()
                    .map_err(|_| disconnected())
                    .and_then(|r| r)
                    .map(|_| ());
                result = result.and(close);
            }
            result = result.and(w.join.join().map_err(|_| disconnected()));
        }
        result
    }
}
fn disconnected() -> ApiError {
    invalid("A coupled slab worker disconnected.")
}
impl<T: Send + 'static + Copy + Default> Coordinator<T> {
    fn new<C: Send + 'static, O: LocalOwner<T> + 'static>(
        plan: SlabPlan,
        configs: Vec<C>,
        slots: Vec<Slot>,
        ptx: &str,
        width: usize,
        total: usize,
        obs_count: usize,
        obs_frequencies: usize,
        cap: usize,
        estimate: usize,
        setup: fn(&C, &str, i32, usize, &Links, usize) -> Result<O, ApiError>,
    ) -> Result<Self, ApiError> {
        let links = Arc::new(Links(
            [Field::Magnetic, Field::Electric]
                .into_iter()
                .map(|f| {
                    plan.required_exchanges(f)
                        .map(|ex| ex.into_iter().map(move |e| (f, e)))
                })
                .collect::<Result<Vec<_>, _>>()
                .map_err(mapped)?
                .into_iter()
                .flatten()
                .map(|(f, e)| {
                    let len = e.bytes(width as u64).map_err(mapped)? as usize;
                    Ok((f, e, Mutex::new(vec![0; len])))
                })
                .collect::<Result<Vec<_>, ApiError>>()?,
        ));
        let halo_bytes = plan.exchange_bytes_per_step(width as u64).map_err(mapped)?;
        let mut needs = BTreeMap::<usize, usize>::new();
        let span = plan.grid().cells()[plan.axis()] as usize;
        for s in plan.slabs() {
            let extra = links
                .0
                .iter()
                .filter(|(_, e, _)| e.from == s.slot || e.to == s.slot)
                .map(|(_, _, buffer)| super::lock(buffer).len() * (1 + 8 / width) + 40)
                .sum::<usize>();
            let n = slots[s.slot].map.local.cells()[plan.axis()] as usize;
            let slab_bytes = estimate
                .saturating_mul(n)
                .div_ceil(span)
                .saturating_add(extra)
                .saturating_add(64 << 20);
            let set = needs.entry(s.device).or_default();
            *set = set
                .checked_add(slab_bytes)
                .ok_or_else(|| invalid("Slab memory estimate overflow."))?;
        }
        let mut limits = BTreeMap::new();
        for (device, need) in needs {
            let device_i32 =
                i32::try_from(device).map_err(|_| invalid("CUDA ordinal exceeds i32."))?;
            let r = resource_probe(device_i32)?;
            let admitted = cap.min(r.free_bytes.saturating_sub(64 << 20) as usize);
            if need > admitted {
                return Err(invalid(format!(
                    "Device {device} cannot hold its slab: needs {need} bytes, admits {admitted}."
                )));
            }
            limits.insert(device, admitted);
        }
        let shared = Arc::new(SyncState {
            barrier: Barrier::new(slots.len()),
            failed: AtomicBool::new(false),
        });
        let ptx: Arc<str> = ptx.into();
        let mut workers = Vec::new();
        let mut bytes = 0;
        let mut failure = None;
        // Admit all sharing contexts, then build sequentially to avoid transient
        // constructor peaks on the same physical device.
        for (slab, c) in plan.slabs().iter().zip(configs) {
            let (slot, device) = (slab.slot, slab.device as i32);
            let cap = limits[&slab.device];
            let ptx = ptx.clone();
            let conn = links.clone();
            let worker = start(
                move || setup(&c, &ptx, device, cap, &conn, slot),
                links.clone(),
                shared.clone(),
            );
            match worker
                .recv
                .recv()
                .map_err(|_| disconnected())
                .and_then(|r| r)
            {
                Ok(Reply::Ready(n)) => bytes += n,
                Ok(_) => failure = Some(disconnected()),
                Err(e) => failure = Some(e),
            }
            workers.push(worker);
            if failure.is_some() {
                break;
            }
        }
        let out = Self {
            workers,
            slots,
            plan,
            shared,
            steps: 0,
            total,
            obs_count,
            obs_frequencies,
            count: 0,
            exchange_wall: 0.,
            propagation_wall: 0.,
            bytes,
            halo_bytes,
        };
        if let Some(e) = failure {
            let _ = out.close();
            return Err(e);
        }
        Ok(out)
    }
    fn command(&self, cmd: Command) -> Result<Vec<Reply<T>>, ApiError> {
        for w in &self.workers {
            w.send.send(cmd).map_err(|_| disconnected())?;
        }
        self.workers
            .iter()
            .map(|w| w.recv.recv().map_err(|_| disconnected()).and_then(|r| r))
            .collect::<Vec<_>>()
            .into_iter()
            .collect()
    }
    fn advance(&mut self, n: usize) -> Result<(), ApiError> {
        if self.shared.failed.load(Ordering::Acquire) || n == 0 || n > self.total - self.steps {
            return Err(invalid("Invalid coupled slab clock."));
        }
        let start = Instant::now();
        let replies = self.command(Command::Advance(n))?;
        if self.shared.failed.load(Ordering::Acquire) {
            return Err(invalid("A coupled slab failed during propagation."));
        }
        for reply in replies {
            if let Reply::Done(t) = reply {
                self.exchange_wall = self.exchange_wall.max(t);
            }
        }
        self.propagation_wall += start.elapsed().as_secs_f64();
        let before = self.steps;
        self.steps += n;
        if before < self.total && self.steps == self.total {
            self.count += 1;
        }
        Ok(())
    }
    fn outputs(&self) -> Result<Compact, ApiError> {
        if self.shared.failed.load(Ordering::Acquire) {
            return Err(invalid("Coupled slab owner is poisoned."));
        }
        let mut all = self.command(Command::Outputs)?;
        let mut dft = vec![Complex64::default(); self.obs_count * self.obs_frequencies];
        let mut samples = vec![0; self.obs_count];
        let mut owner = None;
        for (s, r) in self.slots.iter().zip(&all) {
            let Reply::Outputs(r) = r else {
                return Err(disconnected());
            };
            if r.completed_steps != self.steps
                || r.observer_samples.len() != s.observers.len()
                || r.observer_dft.len() != s.observers.len() * self.obs_frequencies
            {
                return Err(invalid("Coupled slab result roster differs."));
            }
            for (i, &global) in s.observers.iter().enumerate() {
                let f = self.obs_frequencies;
                dft[global * f..(global + 1) * f]
                    .copy_from_slice(&r.observer_dft[i * f..(i + 1) * f]);
                samples[global] = r.observer_samples[i];
            }
        }
        for (i, s) in self.slots.iter().enumerate() {
            if s.port {
                owner = Some(i);
                break;
            }
        }
        let Reply::Outputs(mut out) = all.swap_remove(owner.ok_or_else(disconnected)?) else {
            return Err(disconnected());
        };
        out.observer_dft = dft;
        out.observer_samples = samples;
        Ok(out)
    }
    fn fields(&self) -> Result<FieldArrays<T>, ApiError> {
        if self.shared.failed.load(Ordering::Acquire) {
            return Err(invalid("Coupled slab owner is poisoned."));
        }
        let grid = self.plan.grid();
        let mut e = vec![T::default(); grid.count(Field::Electric) as usize];
        let mut h = vec![T::default(); grid.count(Field::Magnetic) as usize];
        for (r, s) in self.command(Command::Fields)?.into_iter().zip(&self.slots) {
            let Reply::Fields(r) = r else {
                return Err(disconnected());
            };
            for (field, dst, src) in [
                (Field::Electric, &mut e, r.e),
                (Field::Magnetic, &mut h, r.h),
            ] {
                for (g, l) in s.map.owned_indices(field) {
                    dst[g] = src[l];
                }
            }
        }
        Ok(FieldArrays { e, h })
    }
    fn reset(&mut self) -> Result<(), ApiError> {
        if self.shared.failed.load(Ordering::Acquire) {
            return Err(invalid("Coupled slab owner is poisoned."));
        }
        self.command(Command::Reset)?;
        self.steps = 0;
        self.exchange_wall = 0.;
        self.propagation_wall = 0.;
        Ok(())
    }
    fn report(&self) -> Value {
        let dev = self
            .plan
            .slabs()
            .iter()
            .map(|s| s.device)
            .collect::<Vec<_>>();
        let unique = dev.iter().collect::<std::collections::BTreeSet<_>>();
        json!({"devices":dev,"axis":(["x","y","z"][self.plan.axis()]),"cuts":self.plan.cuts().collect::<Vec<_>>(),
            "slab_cells":self.plan.slabs().iter().map(|s|s.cells.count().unwrap_or_default()).collect::<Vec<_>>(),
            "halo_bytes_per_step":self.halo_bytes,"exchange_wall_s":self.exchange_wall,
            "propagation_wall_s":self.propagation_wall,"shared_device":unique.len()!=dev.len()})
    }
    fn close(mut self) -> Result<(), ApiError> {
        Self::join_all(&mut self.workers)
    }
}

pub struct SlabDirect32(Coordinator<f32>);
impl SlabDirect32 {
    pub fn new(
        c: direct::Config<'_>,
        options: PlanOptions,
        ptx: &str,
        devices: &[usize],
        cap: usize,
    ) -> Result<Self, ApiError> {
        let plan = scene_slab::choose_plan(
            c.layout,
            devices,
            options.axis,
            options.max_cut_shift_cells.unwrap_or(16),
            c.port.indices(),
            c.observer,
        )
        .map_err(invalid)?;
        let cfg = scene_slab::split32(&c, &plan).map_err(invalid)?;
        let slots = cfg
            .iter()
            .map(|c| Slot {
                map: c.map,
                port: c.owns_port,
                observers: c.obs_global.clone(),
            })
            .collect();
        let (nm, nf) = c
            .observer
            .map_or((0, 0), |o| (o.magnetic.len(), o.frequencies.len()));
        let estimate = crate::harp::slab::estimate(&c)?;
        Ok(Self(Coordinator::new(
            plan,
            cfg,
            slots,
            ptx,
            4,
            c.pulse.len(),
            nm,
            nf,
            cap,
            estimate,
            SlabOwner32::new,
        )?))
    }
    pub fn outputs(&self) -> Result<crate::harp::Outputs, ApiError> {
        let c = self.0.outputs()?;
        Ok(crate::harp::Outputs {
            port: c.port,
            port_dft: c.port_dft,
            history: c.history,
            observer_dft: c.observer_dft,
            observer_samples: c.observer_samples,
            port_electric_endpoint: c.port_electric_endpoint,
            surface_dft: Vec::new(),
            lumped_dft: Vec::new(),
            copper_state: Vec::new(),
            copper_electric_endpoint: Vec::new(),
            zero_electric_endpoint: Vec::new(),
            completed_steps: c.completed_steps,
            solve_counter: self.0.count,
            propagation_wall_s: self.0.propagation_wall,
            propagation_gpu_s: 0.,
        })
    }
}
pub struct SlabDirect64(Coordinator<f64>);
impl SlabDirect64 {
    pub fn new(
        c: executor::Config<'_>,
        options: PlanOptions,
        ptx: &str,
        devices: &[usize],
        cap: usize,
    ) -> Result<Self, ApiError> {
        let plan = scene_slab::choose_plan(
            c.layout,
            devices,
            options.axis,
            options.max_cut_shift_cells.unwrap_or(16),
            c.indices,
            c.observer,
        )
        .map_err(invalid)?;
        let cfg = scene_slab::split64(&c, &plan).map_err(invalid)?;
        let slots = cfg
            .iter()
            .map(|c| Slot {
                map: c.map,
                port: c.owns_port,
                observers: c.obs_global.clone(),
            })
            .collect();
        let (nm, nf) = c
            .observer
            .map_or((0, 0), |o| (o.magnetic.len(), o.frequencies.len()));
        let estimate = crate::float64::Mode::Direct(&c).allocation_bytes()?;
        Ok(Self(Coordinator::new(
            plan,
            cfg,
            slots,
            ptx,
            8,
            c.pulse.len(),
            nm,
            nf,
            cap,
            estimate,
            SlabOwner64::new,
        )?))
    }
    pub fn outputs(&self) -> Result<crate::float64::Outputs, ApiError> {
        let c = self.0.outputs()?;
        Ok(crate::float64::Outputs {
            port: c.port,
            port_dft: c.port_dft,
            history: c.history,
            observer_dft: c.observer_dft,
            observer_samples: c.observer_samples,
            surface_dft: Vec::new(),
            lumped_dft: Vec::new(),
            copper_state: Vec::new(),
            completed_steps: c.completed_steps,
            solve_counter: self.0.count,
            propagation_wall_s: self.0.propagation_wall,
            propagation_gpu_s: 0.,
        })
    }
}
macro_rules! methods {
    ($ty:ty,$scalar:ty) => {
        impl $ty {
            pub fn advance(&mut self, n: usize) -> Result<(), ApiError> {
                self.0.advance(n)
            }
            pub fn diagnostic_state(&self) -> Result<FieldArrays<$scalar>, ApiError> {
                self.0.fields()
            }
            pub fn reset(&mut self) -> Result<(), ApiError> {
                self.0.reset()
            }
            pub fn report(&self) -> Value {
                self.0.report()
            }
            pub fn allocated_bytes(&self) -> usize {
                self.0.bytes
            }
            pub fn close(self) -> Result<(), ApiError> {
                self.0.close()
            }
        }
    };
}
methods!(SlabDirect32, f32);
methods!(SlabDirect64, f64);

#[cfg(test)]
mod tests {
    use super::*;
    struct Mock {
        fail: bool,
        step: usize,
    }
    impl LocalOwner<f32> for Mock {
        fn send(&mut self, f: Field, _: &Links) -> Result<(), ApiError> {
            if f == Field::Magnetic && self.step == 3 && self.fail {
                return Err(invalid("injected slab failure"));
            }
            Ok(())
        }
        fn receive(&mut self, f: Field, _: &Links) -> Result<(), ApiError> {
            if f == Field::Electric {
                self.step += 1;
            }
            Ok(())
        }
        fn fence(&self) -> Result<(), ApiError> {
            Ok(())
        }
        fn outputs(&self) -> Result<Compact, ApiError> {
            unreachable!()
        }
        fn fields(&self) -> Result<FieldArrays<f32>, ApiError> {
            unreachable!()
        }
        fn reset(&mut self) -> Result<(), ApiError> {
            self.step = 0;
            Ok(())
        }
        fn exchange_seconds(&self) -> f64 {
            0.
        }
        fn allocated_bytes(&self) -> usize {
            0
        }
        fn close(self) -> Result<(), ApiError> {
            Ok(())
        }
    }
    #[test]
    fn failure_releases_barriers() {
        let links = Arc::new(Links(Vec::new()));
        let shared = Arc::new(SyncState {
            barrier: Barrier::new(3),
            failed: AtomicBool::new(false),
        });
        let workers = (0..3)
            .map(|i| {
                start(
                    move || {
                        Ok(Mock {
                            fail: i == 1,
                            step: 0,
                        })
                    },
                    links.clone(),
                    shared.clone(),
                )
            })
            .collect::<Vec<_>>();
        let timeout = std::time::Duration::from_secs(5);
        for w in &workers {
            assert!(matches!(
                w.recv.recv_timeout(timeout).unwrap(),
                Ok(Reply::Ready(0))
            ));
            w.send.send(Command::Advance(10)).unwrap();
        }
        for (i, w) in workers.into_iter().enumerate() {
            let reply = w.recv.recv_timeout(timeout).unwrap();
            if i == 1 {
                assert_eq!(reply.err().unwrap().message, "injected slab failure");
            }
            w.send.send(Command::Close).unwrap();
            assert!(w.recv.recv_timeout(timeout).unwrap().is_ok());
            w.join.join().unwrap();
        }
    }
}
