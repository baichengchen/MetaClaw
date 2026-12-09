//! Resident scene N-port CUDA owner. This is a scene-side adaptation of
//! `two_port/cuda_owner.rs`, preserving its FP64 kernel ABI and explicit fencing.
//! The shared two-port source is intentionally untouched. Only sparse terminal
//! pulses and the dynamic state reset between independent excitations.
use super::scene_driver::KernelArena;
use metaclaw_harp::two_port::{
    CUDA_CONTEXT_RESERVE_BYTES, FieldCoefficients, MultiTerminalConfig, Real, TwoPortError,
};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex, OnceLock, RwLock},
    time::{Duration, Instant},
};

const PTX: &str = include_str!("../../../../metaclaw-cuda-driver/assets/harp_fp64_sm86.ptx");
const CLOSED_PTX: &str =
    include_str!("../../../../metaclaw-cuda-driver/assets/harp_closed_fp64_sm86.ptx");
const CONTEXT_RESERVE: usize = CUDA_CONTEXT_RESERVE_BYTES;
const FENCE_STEPS: usize = 64;
// Intentionally below the measured FP64 throughput, including contention with
// other processes. This is a hang deadline, not a performance target.
const FENCE_CELL_STEPS_PER_SECOND: u128 = 1_000_000;

fn fence_timeout(cells: usize, steps: usize, contexts: usize) -> Duration {
    let work = (cells as u128)
        .saturating_mul(steps.max(1) as u128)
        .saturating_mul(contexts.max(1) as u128);
    let seconds = work.div_ceil(FENCE_CELL_STEPS_PER_SECOND).max(60);
    Duration::from_secs(seconds.min(u64::MAX as u128) as u64)
}

// A reader spans each fence. Existing owners may fence concurrently, but a
// newly created context cannot increase contention beyond the count used by
// an in-progress fence. No registry lock is held during native calls.
type ContextCounts = Mutex<BTreeMap<usize, Arc<RwLock<usize>>>>;
static CONTEXTS: OnceLock<ContextCounts> = OnceLock::new();

struct DeviceAdmission {
    count: Arc<RwLock<usize>>,
}
impl DeviceAdmission {
    fn acquire(device: usize) -> Result<Self, TwoPortError> {
        let count = CONTEXTS
            .get_or_init(|| Mutex::new(BTreeMap::new()))
            .lock()
            .map_err(|_| native("CUDA context registry poisoned"))?
            .entry(device)
            .or_insert_with(|| Arc::new(RwLock::new(0)))
            .clone();
        {
            let mut live = count
                .write()
                .map_err(|_| native("CUDA context count poisoned"))?;
            *live = live
                .checked_add(1)
                .ok_or_else(|| native("CUDA context count overflow"))?;
        }
        Ok(Self { count })
    }

    fn synchronize(
        &self,
        arena: &KernelArena,
        cells: usize,
        steps: usize,
    ) -> Result<Duration, TwoPortError> {
        let live = self
            .count
            .read()
            .map_err(|_| native("CUDA context count poisoned"))?;
        let timeout = fence_timeout(cells, steps, *live);
        let actual_timeout = super::scene_driver::synchronize(arena, timeout).map_err(|error| {
            native(format!(
                "work fence timeout={timeout:?}, admitted_contexts={}; {error:?}",
                *live
            ))
        })?;
        Ok(actual_timeout)
    }
}
impl Drop for DeviceAdmission {
    fn drop(&mut self) {
        let mut live = self.count.write().unwrap_or_else(|e| e.into_inner());
        *live = live.saturating_sub(1);
    }
}

fn native(error: impl core::fmt::Debug) -> TwoPortError {
    TwoPortError::Arithmetic(format!("CUDA scene multiport operation failed: {error:?}"))
}
fn setup_closed(error: TwoPortError) -> TwoPortError {
    let message = format!(
        "{}; explicit CUDA setup completion_fence=completed, context_closed=true",
        error.message()
    );
    match error {
        TwoPortError::Rejected(_) => TwoPortError::Rejected(message),
        TwoPortError::Unsupported(_) => TwoPortError::Unsupported(message),
        TwoPortError::Cancelled(_) => TwoPortError::Cancelled(message),
        TwoPortError::Timeout(_) => TwoPortError::Timeout(message),
        TwoPortError::Memory(_) => TwoPortError::Memory(message),
        TwoPortError::Arithmetic(_) => TwoPortError::Arithmetic(message),
        TwoPortError::Io(_) => TwoPortError::Io(message),
    }
}
fn words(values: &[u64]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_ne_bytes()).collect()
}
fn doubles(values: &[f64]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_ne_bytes()).collect()
}
fn decode(bytes: Vec<u8>) -> Result<Vec<f64>, TwoPortError> {
    if !bytes.len().is_multiple_of(8) {
        return Err(native("FP64 readback size"));
    }
    Ok(bytes
        .chunks_exact(8)
        .map(|b| f64::from_ne_bytes(b.try_into().unwrap()))
        .collect())
}

// The dense CPML trajectory starts with zero histories. They stay exactly
// zero for these rows even when the (finite) history decay differs from one.
fn closed_cavity(c: &FieldCoefficients<'_, f64>) -> bool {
    c.profiles
        .chunks_exact(3)
        .all(|p| p[0] == 1. && p[1] == 0.)
        && c.widths.iter().all(|w| w.recip().is_finite())
}

struct ClosedLoss {
    pec: Vec<u8>,
    tags_id: usize,
    exceptions: usize,
}

/// A majority vote selects the uniform interior pair regardless of where
/// terminal edges occur. Any other free edge retains its own coefficients;
/// mixtures with no majority still represent every coefficient exactly.
fn loss_tags(pec: &[u8], ca: &[f64], cb: &[f64]) -> ([f64; 2], Vec<u8>, usize) {
    let mut bulk = [1f64.to_bits(); 2];
    let mut votes = 0usize;
    for (i, &blocked) in pec.iter().enumerate() {
        if blocked != 0 {
            continue;
        }
        let pair = [ca[i].to_bits(), cb[i].to_bits()];
        if votes == 0 {
            bulk = pair;
        }
        if pair == bulk {
            votes += 1;
        } else {
            votes -= 1;
        }
    }
    let mut exceptions = 0;
    let tags = pec.iter().enumerate().map(|(i, &blocked)| {
        if blocked != 0 {
            return 1;
        }
        if [ca[i].to_bits(), cb[i].to_bits()] == bulk {
            return 0;
        }
        exceptions += 1;
        2
    }).collect();
    (bulk.map(f64::from_bits), tags, exceptions)
}

fn loss_bytes(values: &[f64], bulk: Option<f64>) -> Vec<u8> {
    let mut bytes = doubles(values);
    if let Some(bulk) = bulk {
        bytes.extend(bulk.to_ne_bytes());
    }
    bytes
}

#[cfg(test)]
mod closed_tests {
    use super::*;

    #[test]
    fn closed_requires_identity_rows_and_representable_reciprocals() {
        let mut c = FieldCoefficients {
            widths: &[0.003], profiles: &[1., 0., 0.5, 1., 0., 1.],
            sh: &[], ie: &[], ca: &[], cb: &[], pec: &[],
        };
        assert!(closed_cavity(&c));
        c.profiles = &[1., -0.01, 0.5];
        assert!(!closed_cavity(&c));
        c.profiles = &[0.999, 0., 1.];
        assert!(!closed_cavity(&c));
        c.profiles = &[1., 0., 1.];
        let subnormal_width = [f64::from_bits(1)];
        c.widths = &subnormal_width;
        assert!(!closed_cavity(&c));
    }

    #[test]
    fn loss_tags_follow_rebound_conduction_and_preserve_exception_values() {
        let pec = [0, 1, 0, 0, 0, 0];
        let cb = [2.; 6];
        let (bulk, mask, count) = loss_tags(&pec, &[1., 0., 0.8, 0.8, 0.8, 0.8], &cb);
        assert_eq!((bulk, mask, count), ([0.8, 2.], vec![2, 1, 0, 0, 0, 0], 1));
        let ca = [0., 1., 0., -0., 0., 0.];
        let (bulk, mask, count) = loss_tags(&pec, &ca, &cb);
        assert_eq!((bulk, mask, count), ([0., 2.], vec![0, 1, 0, 2, 0, 0], 1));
        let cb = [1., 2., 3., 4., 5., 6.];
        let (bulk, tags, _) = loss_tags(&pec, &ca, &cb);
        for i in [0, 2, 3, 4, 5] {
            let pair = if tags[i] == 0 { bulk } else { [ca[i], cb[i]] };
            assert_eq!(pair.map(f64::to_bits), [ca[i].to_bits(), cb[i].to_bits()]);
        }
    }
}

struct Builder<'a> {
    arena: &'a mut KernelArena,
    bytes: usize,
    cap: usize,
    retained_slots: std::ops::Range<usize>,
}
impl Builder<'_> {
    fn put(&mut self, bytes: &[u8]) -> Result<usize, TwoPortError> {
        let n = bytes.len().max(1);
        self.admit(n)?;
        let id = if let Some(id) = self.reused(n)? {
            self.arena.write(id, bytes).map_err(native)?;
            id
        } else {
            self.arena.upload(bytes).map_err(|e| {
                TwoPortError::Memory(format!("CUDA device allocation/upload failed: {e:?}"))
            })?
        };
        self.bytes += n;
        Ok(id)
    }
    fn zero(&mut self, bytes: usize) -> Result<usize, TwoPortError> {
        let n = bytes.max(1);
        self.admit(n)?;
        let id = if let Some(id) = self.reused(n)? {
            id
        } else {
            self.arena.allocate_zeroed(n).map_err(|e| {
                TwoPortError::Memory(format!(
                    "CUDA device allocation/initialization failed: {e:?}"
                ))
            })?
        };
        self.bytes += n;
        Ok(id)
    }
    fn admit(&self, bytes: usize) -> Result<(), TwoPortError> {
        if bytes > self.cap.saturating_sub(self.bytes) {
            return Err(TwoPortError::Memory(
                "CUDA payload exceeds admitted allocation cap".into(),
            ));
        }
        Ok(())
    }
    fn pointer(&self, id: usize) -> Result<u64, TwoPortError> {
        self.arena.pointer(id).map_err(native)
    }
    fn reused(&mut self, bytes: usize) -> Result<Option<usize>, TwoPortError> {
        let Some(id) = self.retained_slots.next() else { return Ok(None) };
        if self.arena.bytes(id).map_err(native)? != bytes {
            return Err(native("resident CUDA allocation roster changed"));
        }
        Ok(Some(id))
    }
}

#[path = "packed.rs"]
pub(super) mod packed;
#[path = "../../../../metaclaw-harp-device/src/tiled_abi.rs"]
mod tiled_abi;
#[path = "tiled_prepare.rs"]
mod tiled_prepare;
#[path = "tiled_schedule.rs"]
mod tiled_schedule;
#[path = "tiled.rs"]
mod tiled;

fn tiled_requested() -> bool {
    match std::env::var_os("METACLAW_HARP_TILED_TWO_PORT") {
        None => packed::enabled(),
        Some(v) => v == "1",
    }
}

// The integrated runtime calls the selector directly. The standalone worker
// also uses this query and planned_precision for its describe/plan commands.
#[allow(dead_code)]
pub fn mixed_requested() -> bool {
    packed::enabled() || tiled_requested()
}

enum Selection {
    Exact,
    Packed,
    Tiled(tiled_prepare::Prepared),
}

impl Selection {
    fn new(c: &MultiTerminalConfig<'_, f64>, allowed: bool) -> Result<Self, TwoPortError> {
        if allowed && tiled_requested() {
            validate(c)?;
            if let Some(p) = tiled_prepare::Prepared::from_valid(c) {
                return Ok(Self::Tiled(p));
            }
        }
        if packed::enabled() && packed::validate_scope(c.terminals.len(), c.coefficients.profiles).is_ok() {
            Ok(Self::Packed)
        } else {
            Ok(Self::Exact)
        }
    }

    fn create(self, c: MultiTerminalConfig<'_, f64>, device: usize, cap: usize, previous: &mut Option<SceneCudaOwner>) -> Result<SceneCudaOwner, TwoPortError> {
        match self {
            Self::Exact => create(c, device, cap, previous),
            Self::Packed => packed::create(c, device, cap),
            Self::Tiled(prepared) => tiled::create(c, prepared, device, cap),
        }
    }
}

#[allow(dead_code)]
pub fn planned_precision(c: &MultiTerminalConfig<'_, f64>, allowed: bool) -> Result<&'static str, TwoPortError> {
    Ok(match Selection::new(c, allowed)? {
        Selection::Exact => "float64",
        _ => "float32",
    })
}

pub fn executor_for_precision(precision: &str) -> &'static str {
    match precision {
        "float32" => "metaclaw-harp-scene-multiport-cuda-mixed/1",
        _ => "metaclaw-harp-scene-multiport-cuda-fp64/1",
    }
}

#[path = "resident.rs"]
mod resident;
#[allow(unused_imports)]
pub use resident::Resident;

/// One static scene operator with resident buffers shared by all excitations.
/// The rank-one supports are disjoint, so their within-step order commutes.
pub struct SceneCudaOwner {
    arena: Option<KernelArena>,
    admission: Option<DeviceAdmission>,
    cells: usize,
    pending_steps: usize,
    largest_fence_timeout: Duration,
    fence_count: usize,
    fence_seconds: f64,
    module: usize,
    closed_module: Option<usize>,
    closed_loss: Option<ClosedLoss>,
    packed: Option<packed::Packed>,
    tiled: Option<tiled::Tiled>,
    graph: usize,
    fields: Vec<usize>,
    pulses: Vec<usize>,
    coefficient_ids: [usize; 6],
    pulse: Vec<u8>,
    driven: usize,
    states: Vec<usize>,
    histories: Vec<usize>,
    finite_flag: usize,
    finite: Vec<(usize, usize)>,
    count: usize,
    total: usize,
    state: Vec<[f64; 5]>,
    history: Vec<Vec<[f64; 3]>>,
    energy: (f64, f64),
    sampled: bool,
    excitation_count: usize,
    poisoned: bool,
    close_failure: Option<String>,
    receipt: Value,
    shape: resident::Shape,
    grid_slots: usize,
    grid_payload: usize,
}

fn validate(c: &MultiTerminalConfig<'_, f64>) -> Result<(), TwoPortError> {
    <f64 as Real>::validate(&c.coefficients, &c.layout).map_err(native)?;
    if !cfg!(target_endian = "little")
        || core::mem::size_of::<usize>() != 8
        || !c.dt.is_finite()
        || c.dt <= 0.
        || c.terminals.is_empty()
        || c.terminals.len() > 16
        || c.terminals.len() != c.resistances.len()
        || c.driven >= c.terminals.len()
        || c.resistances.iter().any(|r| !r.is_finite() || *r <= 0.)
        || c.pulse.is_empty()
        || c.pulse.iter().any(|v| !v.is_finite())
    {
        return Err(TwoPortError::Rejected(
            "CUDA FP64 ABI, clock, pulse or resistance is invalid".into(),
        ));
    }
    let ne = c.layout.count(true);
    let mut occupied = std::collections::HashSet::new();
    for t in c.terminals {
        if t.indices.is_empty()
            || t.indices.len() != t.g.len()
            || t.g.iter().any(|v| !v.is_finite())
        {
            return Err(TwoPortError::Rejected(
                "CUDA terminal support shape/weights are invalid".into(),
            ));
        }
        for &i in t.indices {
            if i >= ne || c.coefficients.pec[i] != 0 || !occupied.insert(i) {
                return Err(TwoPortError::Rejected(
                    "CUDA terminal supports overlap, repeat, touch PEC or exceed field".into(),
                ));
            }
        }
    }
    Ok(())
}

fn payload_bytes(c: &MultiTerminalConfig<'_, f64>) -> Result<usize, TwoPortError> {
    let FieldCoefficients {
        widths, profiles, ..
    } = c.coefficients;
    let ne = c.layout.count(true);
    let nh = c.layout.count(false);
    let support = c.terminals.iter().map(|t| t.indices.len()).sum::<usize>();
    // Layout + Yee descriptor + two terminal descriptors/states + sentinel,
    // finite flag and six finite descriptors; all allocations are nonempty.
    let n = c.terminals.len();
    let closed = closed_cavity(&c.coefficients);
    let field_count = if closed { 2 } else { 4 };
    let fixed = 124usize + 104 + n * (168 + 40) + 1 + 4 + (field_count + n) * 32
        + if closed { 16 } else { 0 };
    let terms = [
        (widths.len(), 8),
        (profiles.len(), 8),
        (ne, if closed { 33 } else { 49 }),
        (nh, if closed { 16 } else { 32 }),
        (support, 16),
        (
            c.pulse.len(),
            n.checked_mul(32)
                .ok_or_else(|| TwoPortError::Memory("CUDA port history overflow".into()))?,
        ),
        (fixed, 1),
    ];
    terms.into_iter().try_fold(0usize, |sum, (n, width)| {
        n.checked_mul(width)
            .and_then(|v| sum.checked_add(v))
            .ok_or_else(|| TwoPortError::Memory("CUDA allocation size overflow".into()))
    })
}

fn create(
    c: MultiTerminalConfig<'_, f64>,
    device: usize,
    cap: usize,
    previous: &mut Option<SceneCudaOwner>,
) -> Result<SceneCudaOwner, TwoPortError> {
    validate(&c)?;
    let ordinal = i32::try_from(device)
        .map_err(|_| TwoPortError::Rejected("CUDA device ordinal overflow".into()))?;
    let payload = payload_bytes(&c)?;
    let required = payload
        .checked_add(CONTEXT_RESERVE)
        .ok_or_else(|| TwoPortError::Memory("CUDA context reserve overflow".into()))?;
    if required > cap {
        return Err(TwoPortError::Memory(format!(
            "CUDA requires {payload} payload bytes plus {CONTEXT_RESERVE} context reserve; device budget is {cap}"
        )));
    }
    let cells = c.layout.v[..3].iter().try_fold(1usize, |n, &v| {
        n.checked_mul(v as usize)
            .ok_or_else(|| native("CUDA cell count overflow"))
    })?;
    let shape = resident::Shape::new(&c);
    let closed = closed_cavity(&c.coefficients);
    let (mut arena, admission, prior_module, prior_closed_module, prior_graph, keep, retained_payload) = if let Some(mut owner) = previous.take() {
        let graph = (owner.shape == shape).then_some(owner.graph);
        let arena = owner.arena.take().expect("live resident arena");
        let (keep, retained_payload) = if graph.is_some() {
            (arena.allocation_count(), payload)
        } else if owner.shape.same_grid(&shape) {
            (owner.grid_slots, owner.grid_payload)
        } else {
            (0, 0)
        };
        (
            arena,
            owner.admission.take().expect("live resident admission"),
            Some(owner.module),
            owner.closed_module,
            graph,
            keep,
            retained_payload,
        )
    } else {
        // Count before context creation to bound the contention of existing fences.
        let admission = DeviceAdmission::acquire(device)?;
        let arena = KernelArena::create(ordinal).map_err(|e| {
            TwoPortError::Unsupported(format!(
                "Requested CUDA device {device} is unavailable: {e:?}"
            ))
        })?;
        (arena, admission, None, None, None, 0, 0)
    };
    let setup = (|| {
        let before = arena.resource_snapshot().map_err(native)?;
        let module = if let Some(module) = prior_module {
            if prior_graph.is_none() {
                arena.release_transient(keep).map_err(native)?;
            }
            module
        } else {
            before.admit_allocation(required, cap, 0).map_err(|e| {
                TwoPortError::Memory(format!(
                    "CUDA {device} allocation admission failed: required={required}, free={}, {e:?}",
                    before.free_bytes
                ))
            })?;
            arena.load_ptx(PTX).map_err(|e| {
                TwoPortError::Unsupported(format!(
                    "Requested CUDA device {device} cannot load the existing sm86 FP64 image: {e:?}"
                ))
            })?
        };
        let closed_module = match (closed, prior_closed_module) {
            (true, None) => Some(arena.load_ptx(CLOSED_PTX).map_err(native)?),
            (_, loaded) => loaded,
        };
        if prior_graph.is_none() {
            arena
                .resource_snapshot()
                .map_err(native)?
                .admit_allocation(payload - retained_payload, cap, CONTEXT_RESERVE)
                .map_err(|e| {
                    TwoPortError::Memory(format!(
                        "CUDA {device} post-module allocation admission failed: {e:?}"
                    ))
                })?;
        }
        let mut b = Builder {
            arena: &mut arena,
            bytes: 0,
            cap: payload,
            retained_slots: 0..keep,
        };
        let l = b.put(
            &c.layout
                .v
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect::<Vec<_>>(),
        )?;
        let mut y = vec![b.pointer(l)?];
        let mut coefficient_ids = [0; 6];
        let loss = closed.then(|| {
            loss_tags(c.coefficients.pec, c.coefficients.ca, c.coefficients.cb)
        });
        for (slot, a) in [
            c.coefficients.widths,
            c.coefficients.sh,
            c.coefficients.ie,
            c.coefficients.ca,
            c.coefficients.cb,
            c.coefficients.profiles,
        ]
        .into_iter()
        .enumerate()
        {
            let bytes = match slot {
                0 if closed => a.iter().flat_map(|w| w.recip().to_ne_bytes()).collect(),
                3 | 4 if closed => loss_bytes(a, loss.as_ref().map(|(bulk, _, _)| bulk[slot - 3])),
                _ => doubles(a),
            };
            let id = b.put(&bytes)?;
            coefficient_ids[slot] = id;
            y.push(b.pointer(id)?);
        }
        let pec = b.put(loss.as_ref()
            .map_or(c.coefficients.pec, |(_, tags, _)| tags.as_slice()))?;
        let closed_loss = loss.map(|(_, _, exceptions)| ClosedLoss {
            pec: c.coefficients.pec.to_vec(),
            tags_id: pec,
            exceptions,
        });
        y.push(b.pointer(pec)?);
        let ne = c.layout.count(true);
        let nh = c.layout.count(false);
        let field_sizes = [ne, nh, 2 * ne, 2 * nh];
        let field_sizes = &field_sizes[..if closed { 2 } else { 4 }];
        let mut fields = Vec::with_capacity(field_sizes.len());
        for &n in field_sizes {
            let id = b.zero(n * 8)?;
            fields.push(id);
            y.push(b.pointer(id)?);
        }
        if closed {
            y.extend([0, 0]);
        }
        y.push(c.dt.to_bits());
        let yee = b.put(&words(&y))?;
        let sentinel = b.zero(1)?;
        let grid_slots = sentinel + 1;
        let grid_payload = b.bytes;
        let null = b.pointer(sentinel)?;
        let mut states = vec![0; c.terminals.len()];
        let mut histories = vec![0; c.terminals.len()];
        let mut terminals = vec![0; c.terminals.len()];
        let mut pulses = vec![0; c.terminals.len()];
        for (k, t) in c.terminals.iter().enumerate() {
            let indices = b.put(&words(
                &t.indices.iter().map(|&i| i as u64).collect::<Vec<_>>(),
            ))?;
            let g = b.put(&doubles(t.g))?;
            let pulse = if k == c.driven {
                b.put(&doubles(c.pulse))?
            } else {
                b.zero(c.pulse.len() * 8)?
            };
            pulses[k] = pulse;
            states[k] = b.zero(40)?;
            histories[k] = b.zero(c.pulse.len() * 24)?;
            // Exact StepView ABI from metaclaw-harp-device/src/float64.rs.
            // nf=no=0 disables DFT and field-observer pointers; history still
            // writes three FP64 values per completed step.
            let mut step = vec![
                b.pointer(yee)?,
                b.pointer(indices)?,
                b.pointer(g)?,
                t.indices.len() as u64,
                b.pointer(pulse)?,
                c.pulse.len() as u64,
                c.resistances[k].to_bits(),
                b.pointer(states[k])?,
                0,
                null,
                null,
                null,
                null,
                b.pointer(histories[k])?,
                0,
            ];
            step.extend([null; 6]);
            terminals[k] = b.put(&words(&step))?;
        }
        let finite_flag = b.zero(4)?;
        let mut finite = Vec::new();
        for (id, count) in fields.iter().copied()
            .zip(field_sizes.iter().copied())
            .chain(states.iter().copied().map(|id| (id, 5)))
        {
            let descriptor = b.put(&words(&[
                b.pointer(id)?,
                count as u64,
                8,
                b.pointer(finite_flag)?,
            ]))?;
            finite.push((descriptor, count));
        }
        if b.bytes != payload || !b.retained_slots.is_empty() {
            return Err(native(format!(
                "CUDA allocation roster drift: {} != {payload}",
                b.bytes
            )));
        }
        let graph = if let Some(graph) = prior_graph {
            graph
        } else {
            b.arena.begin_capture().map_err(native)?;
            // All terminal supports are disjoint. One fixed order is valid for
            // every driven column; source changes never recapture this graph.
            let ordered = (0..c.terminals.len()).collect::<Vec<_>>();
            let (field_module, h, e) = if closed {
                (closed_module.expect("closed module loaded"), "harp_f64_h_closed", "harp_f64_e_closed")
            } else {
                (module, "harp_f64_h", "harp_f64_e")
            };
            let mut launches = vec![(field_module, h, yee, nh), (field_module, e, yee, ne)];
            launches.extend(ordered.iter().map(|&p| (module, "harp_f64_port", terminals[p], 1)));
            launches.extend(
                ordered
                    .iter()
                    .map(|&p| (module, "harp_f64_observe", terminals[p], 3)),
            );
            for (stage_module, name, descriptor, count) in launches {
                // SAFETY: unchanged fixed-image YeeView/StepView ABI, disjoint
                // supports; fixed port order on one ordered stream.
                unsafe {
                    b.arena
                        .launch_descriptor(stage_module, name, descriptor, count)
                        .map_err(native)?;
                }
            }
            b.arena.end_capture().map_err(native)?
        };
        admission.synchronize(b.arena, cells, 1)?;
        Ok((
            module,
            closed_module,
            closed_loss,
            graph,
            fields,
            states,
            histories,
            pulses,
            coefficient_ids,
            finite_flag,
            finite,
            before,
            grid_slots,
            grid_payload,
        ))
    })();
    let (
        module,
        closed_module,
        closed_loss,
        graph,
        fields,
        states,
        histories,
        pulses,
        coefficient_ids,
        finite_flag,
        finite,
        before,
        grid_slots,
        grid_payload,
    ) = match setup {
        Ok(v) => v,
        Err(e) => {
            return match arena.close() {
                Ok(()) => Err(setup_closed(e)),
                Err(close) => {
                    // The driver quarantines a failed close; keep its context
                    // represented in subsequent contention estimates as well.
                    std::mem::forget(admission);
                    Err(native(format!(
                        "{e}; explicit CUDA setup close failed: {close:?}"
                    )))
                }
            };
        }
    };
    Ok(SceneCudaOwner {
        arena: Some(arena),
        admission: Some(admission),
        cells,
        pending_steps: 0,
        largest_fence_timeout: Duration::from_secs(60),
        fence_count: 0,
        fence_seconds: 0.,
        module,
        closed_module,
        closed_loss,
        graph,
        fields,
        pulses,
        coefficient_ids,
        packed: None,
        tiled: None,
        pulse: doubles(c.pulse),
        driven: c.driven,
        states,
        histories,
        finite_flag,
        finite,
        count: 0,
        total: c.pulse.len(),
        state: vec![[0.; 5]; c.terminals.len()],
        // The row allocation roster is static across all excitation columns.
        history: vec![vec![[0.; 3]; c.terminals.len()]; c.pulse.len()],
        energy: (0., 0.),
        poisoned: false,
        close_failure: None,
        sampled: false,
        excitation_count: 0,
        shape,
        grid_slots,
        grid_payload,
        receipt: json!({"device_ordinal":device,"device_name":before.device_name,
            "device_free_bytes_at_admission":before.free_bytes,"device_payload_bytes":payload,
            "device_context_reserve_bytes":CONTEXT_RESERVE,"device_peak_bytes":payload,
            "device_admitted_bytes":required,
            "device_peak_scope":"exact peak owned device allocations; context/module/graph overhead is reserved separately",
            "field_precision":"float64","kernel_image":"harp_fp64_sm86.ptx",
            "yee_operator":if closed { "closed_fp64" } else { "dense_cpml_fp64" },
            "yee_kernel_image":if closed { "harp_closed_fp64_sm86.ptx" } else { "harp_fp64_sm86.ptx" },
            "cuda_graph_resident":true,"completion_fence":false,"context_closed":false}),
    })
}

impl SceneCudaOwner {
    fn arena(&self) -> Result<&KernelArena, TwoPortError> {
        self.arena
            .as_ref()
            .ok_or_else(|| native("CUDA owner is closed"))
    }
    fn synchronize_pending(&mut self) -> Result<(), TwoPortError> {
        let wait = Instant::now();
        let timeout = self
            .admission
            .as_ref()
            .ok_or_else(|| native("CUDA context admission is closed"))?
            .synchronize(self.arena()?, self.cells, self.pending_steps)?;
        self.fence_seconds += wait.elapsed().as_secs_f64();
        self.fence_count += 1;
        self.largest_fence_timeout = self.largest_fence_timeout.max(timeout);
        self.pending_steps = 0;
        Ok(())
    }

    fn sample(&mut self) -> Result<(), TwoPortError> {
        self.synchronize_pending()?;
        let a = self.arena()?;
        a.zero(self.finite_flag).map_err(native)?;
        for &(descriptor, count) in &self.finite {
            // SAFETY: Each descriptor names one whole live FP64 allocation and
            // the shared four-byte atomic flag. These are the existing fixed
            // finite kernel's exact pointer/count/element-width/flag fields.
            unsafe {
                a.launch_descriptor(self.module, "harp_rust_finite", descriptor, count)
                    .map_err(native)?;
            }
        }
        // The finite scans also scale with the complete field. Fence them
        // before read(), whose internal legacy fence therefore has no work.
        self.pending_steps = 1;
        self.synchronize_pending()?;
        let a = self.arena()?;
        // SAFETY: The finite-scan fence above completed every write; the
        // remaining endpoint performs only synchronous reads until return.
        let read = |id| unsafe { a.read_completed(id) };
        if read(self.finite_flag).map_err(native)? != [0; 4] {
            return Err(native("nonfinite CUDA field, CPML or terminal state"));
        }
        let energy = if let Some(tiled) = &self.tiled {
            tiled.energy(a, &self.fields)?
        } else if let Some(packed) = &self.packed {
            packed.energy(a, &self.fields)?
        } else {
            let e = decode(read(self.fields[0]).map_err(native)?)?;
            let h = decode(read(self.fields[1]).map_err(native)?)?;
            (
                e.iter().map(|v| v * v).sum::<f64>() / 2.,
                h.iter().map(|v| v * v).sum::<f64>() / 2.,
            )
        };
        let state = self
            .states
            .iter()
            .map(|&id| {
                decode(read(id).map_err(native)?)?
                    .try_into()
                    .map_err(|_| native("CUDA state shape"))
            })
            .collect::<Result<Vec<[f64; 5]>, TwoPortError>>()?;
        if state.iter().any(|s| s[4] != self.count as f64 || s.iter().any(|x| !x.is_finite())) {
            return Err(native("CUDA host/device completion count mismatch"));
        }
        let raw = self
            .histories
            .iter()
            .map(|&id| decode(read(id).map_err(native)?))
            .collect::<Result<Vec<_>, _>>()?;
        for (n, row) in self.history.iter_mut().take(self.count).enumerate() {
            for (port, values) in raw.iter().enumerate() {
                row[port].copy_from_slice(&values[n * 3..n * 3 + 3]);
            }
            if row.iter().flatten().any(|v| !v.is_finite()) {
                return Err(native("nonfinite CUDA terminal history"));
            }
        }
        if !energy.0.is_finite() || !energy.1.is_finite() {
            return Err(native("nonfinite CUDA field energy"));
        }
        self.energy = energy;
        self.state = state;
        self.sampled = true;
        Ok(())
    }
}

impl SceneCudaOwner {
    // Native clients with a prepared closed operator use this entry point.
    #[allow(dead_code)]
    pub fn new(
        c: MultiTerminalConfig<'_, f64>,
        device: usize,
        cap: usize,
    ) -> Result<Self, TwoPortError> {
        Self::new_with_tiling(c, device, cap, true)
    }

    pub fn new_with_tiling(
        c: MultiTerminalConfig<'_, f64>, device: usize, cap: usize, allowed: bool,
    ) -> Result<Self, TwoPortError> {
        Selection::new(&c, allowed)?.create(c, device, cap, &mut None)
    }

    fn zero_dynamic_buffers(&self) -> Result<(), TwoPortError> {
        let arena = self.arena()?;
        for &id in self
            .fields
            .iter()
            .chain(&self.states)
            .chain(&self.histories)
            .chain(&self.pulses)
            .chain(self.packed.iter().flat_map(|p| &p.edge_states))
            .chain(self.tiled.iter().flat_map(|p| &p.edge_states))
        {
            arena.zero(id).map_err(native)?;
        }
        arena.zero(self.finite_flag).map_err(native)
    }

    /// Changes only source selection and clears dynamics. All allocations,
    /// coefficients, CPML, module and graph remain resident.
    pub fn reset_and_drive(&mut self, driven: usize) -> Result<(), TwoPortError> {
        if self.poisoned || driven >= self.states.len() {
            return Err(native("invalid or poisoned scene excitation reset"));
        }
        self.synchronize_pending()?;
        let result = self.zero_dynamic_buffers().and_then(|()| {
            self.arena()?.write(self.pulses[driven], &self.pulse).map_err(native)
        });
        if result.is_err() {
            self.poisoned = true;
        }
        result?;
        self.driven = driven;
        self.count = 0;
        self.state.fill([0.; 5]);
        self.energy = (0., 0.);
        self.sampled = false;
        self.excitation_count += 1;
        Ok(())
    }

    /// Frequency-specific conductivity updates reuse both field and CPML
    /// preparation. Caller supplies the same validated electric length.
    pub fn update_conduction(&mut self, ca: &[f64], cb: &[f64]) -> Result<(), TwoPortError> {
        if self.poisoned
            || ca.len() != cb.len()
            || ca.iter().any(|x| !x.is_finite() || x.abs() > 1.)
            || cb.iter().any(|x| !x.is_finite() || *x <= 0.)
        {
            return Err(native("invalid scene conductivity update"));
        }
        self.synchronize_pending()?;
        let a = self.arena()?;
        if self.tiled.is_some() {
            return Err(TwoPortError::Unsupported("Tiled two-port requires a static conduction operator".into()));
        }
        if let Some(packed) = &self.packed {
            let result = packed.update(a, &self.coefficient_ids, ca, cb);
            if result.is_err() { self.poisoned = true; }
            return result;
        }
        let stored = ca.len().checked_add(usize::from(self.closed_loss.is_some()))
            .and_then(|n| n.checked_mul(8));
        if stored != Some(a.bytes(self.coefficient_ids[3]).map_err(native)?) {
            return Err(native("scene conductivity update length mismatch"));
        }
        let loss = self.closed_loss.as_ref().map(|state| loss_tags(&state.pec, ca, cb));
        let result = (|| {
            for (slot, values) in [ca, cb].into_iter().enumerate() {
                let bulk = loss.as_ref().map(|(bulk, _, _)| bulk[slot]);
                a.write(self.coefficient_ids[slot + 3], &loss_bytes(values, bulk)).map_err(native)?;
            }
            if let (Some(state), Some((_, tags, _))) = (&self.closed_loss, &loss) {
                a.write(state.tags_id, tags).map_err(native)?;
            }
            Ok(())
        })();
        if result.is_err() {
            self.poisoned = true;
        } else if let (Some(state), Some((_, _, exceptions))) = (&mut self.closed_loss, loss) {
            state.exceptions = exceptions;
        }
        result
    }

    /// No per-step readback or allocation. Fences occur once per 64 launches.
    pub fn advance(&mut self, count: usize) -> Result<(), TwoPortError> {
        if self.poisoned || count == 0 || count > self.total.saturating_sub(self.count) {
            return Err(native("CUDA scene trajectory clock/poison gate"));
        }
        let run: Result<(), TwoPortError> = (|| {
            let end = self.count + count;
            while self.count < end {
                let remaining = end - self.count;
                let (graph, steps) = if let Some(tiled) = &self.tiled {
                    tiled.graph(self.graph, remaining)
                } else if let Some(p) = &self.packed && remaining >= packed::BATCH {
                    (p.batch_graph, packed::BATCH)
                } else { (self.graph, 1) };
                self.arena()?.replay(graph).map_err(native)?;
                self.count += steps;
                self.pending_steps += steps;
                let fence_steps = if self.tiled.is_some() { 16 * tiled_schedule::BATCH } else { FENCE_STEPS };
                if self.pending_steps >= fence_steps {
                    self.synchronize_pending()?;
                }
            }
            Ok(())
        })();
        if run.is_err() {
            self.poisoned = true;
        }
        run
    }

    /// Fences the last partial batch without any field or terminal readback.
    pub fn fence(&mut self) -> Result<(), TwoPortError> {
        if self.poisoned {
            return Err(native("CUDA scene owner is poisoned"));
        }
        let result = self.synchronize_pending();
        if result.is_err() {
            self.poisoned = true;
        }
        result
    }

    /// One readback at each excitation endpoint, never within a step.
    pub fn finish(&mut self) -> Result<(), TwoPortError> {
        if self.poisoned || self.count != self.total || self.sampled {
            return Err(native(
                "CUDA scene endpoint is incomplete, poisoned or already sampled",
            ));
        }
        let result = self.sample();
        if result.is_err() {
            self.poisoned = true;
        }
        result
    }
    pub fn fence_totals(&self) -> (usize, f64) {
        (self.fence_count, self.fence_seconds)
    }
    pub fn completed_steps(&self) -> usize {
        self.count
    }
    pub fn history(&self) -> &[Vec<[f64; 3]>] {
        if self.sampled {
            &self.history[..self.count]
        } else {
            &[]
        }
    }
    pub fn states(&self) -> &[[f64; 5]] {
        &self.state
    }
    pub fn field_energy(&self) -> Result<(f64, f64), TwoPortError> {
        if self.poisoned || !self.sampled {
            Err(native("CUDA scene endpoint has not been sampled"))
        } else {
            Ok(self.energy)
        }
    }
    pub fn receipt(&self) -> Value {
        let mut r = self.receipt.clone();
        if let Some(loss) = &self.closed_loss {
            r["loss_exception_edges"] = json!(loss.exceptions);
            r["cpml_history_bytes"] = json!(0);
        }
        r["static_preparation_count"] = json!(1);
        r["fence_wait_count"] = json!(self.fence_count);
        r["fence_wait_s"] = json!(self.fence_seconds);
        r["teardown_strategy"] = json!("fenced_owned_context");
        r["excitation_count"] = json!(self.excitation_count);
        r["completed_steps"] = json!(self.count);
        r["driven_port_index"] = json!(self.driven);
        r["dynamic_state_reset"] = json!(self.count == 0);
        r
    }
    pub fn close(&mut self) -> Result<Value, TwoPortError> {
        if let Some(error) = &self.close_failure {
            return Err(native(error));
        }
        if self.arena.is_some() {
            let fence = self.synchronize_pending();
            let a = self.arena.take().expect("owned arena");
            let close = a.close_owned_context();
            if close.is_ok() {
                self.admission.take();
            } else if let Some(admission) = self.admission.take() {
                std::mem::forget(admission);
            }
            self.receipt["largest_fence_timeout_seconds"] =
                json!(self.largest_fence_timeout.as_secs());
            self.receipt["fence_cell_steps_per_second_floor"] =
                json!(FENCE_CELL_STEPS_PER_SECOND as u64);
            self.receipt["completion_fence"] = json!(fence.is_ok());
            self.receipt["context_closed"] = json!(close.is_ok());
            self.receipt["completed_steps"] = json!(self.count);
            self.receipt["wait_receipt"] =
                json!(if fence.is_ok() { "completed" } else { "failed" });
            self.receipt["close_receipt"] = json!(if close.is_ok() { "closed" } else { "failed" });
            if fence.is_err() || close.is_err() {
                let message = format!("CUDA explicit wait={fence:?}, close={close:?}");
                self.close_failure = Some(message.clone());
                return Err(native(message));
            }
        }
        Ok(self.receipt())
    }
}

impl Drop for SceneCudaOwner {
    fn drop(&mut self) {
        // Fallback only; successful runs require the explicit close receipt.
        if self.arena.is_some() {
            let _ = self.synchronize_pending();
            let a = self.arena.take().expect("owned arena");
            if a.close().is_err() {
                if let Some(admission) = self.admission.take() {
                    std::mem::forget(admission);
                }
            }
        }
    }
}
