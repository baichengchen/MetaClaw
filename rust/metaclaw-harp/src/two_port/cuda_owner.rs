//! Binary-owned CUDA adapter. Include this module from the worker or native
//! integration test, never from the `metaclaw-harp` library: that library keeps
//! its `forbid(unsafe_code)` boundary. All CUDA FFI/ownership stays in the
//! existing `metaclaw-cuda-driver`; this module binds its fixed FP64 kernels.
use metaclaw_cuda_driver::driver::KernelArena;
use metaclaw_harp::observe::Complex64;
use metaclaw_harp::two_port::{
    CUDA_CONTEXT_RESERVE_BYTES, CudaExecutor, FieldCoefficients, MultiTerminalConfig, Real,
    TwoPortError, UniformTerminal, register_cuda_factory,
};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex, OnceLock, RwLock},
    time::{Duration, Instant},
};

const PTX: &str = include_str!("../../../metaclaw-cuda-driver/assets/harp_fp64_sm86.ptx");
const UNIFORM_IMAGE: &str = "metaclaw_harp_device.ptx";
const UNIFORM_SNAPSHOT: &str = "harp_f64_terminal_snapshot";
const UNIFORM_UPDATE: &str = "harp_f64_terminal_uniform";
const UNIFORM_LANES: usize = 256;
const PHYSICS_VIEW_BYTES: usize = 24 * 8;
const SNAPSHOT_VIEW_BYTES: usize = 4 * 8;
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
        arena.synchronize_with_timeout(timeout).map_err(|error| {
            native(format!(
                "work fence timeout={timeout:?}, admitted_contexts={}; {error:?}",
                *live
            ))
        })?;
        Ok(timeout)
    }
}
impl Drop for DeviceAdmission {
    fn drop(&mut self) {
        let mut live = self.count.write().unwrap_or_else(|e| e.into_inner());
        *live = live.saturating_sub(1);
    }
}

pub fn register() -> Result<(), TwoPortError> {
    register_cuda_factory(create)
}

fn native(error: impl core::fmt::Debug) -> TwoPortError {
    TwoPortError::Arithmetic(format!("CUDA two-port operation failed: {error:?}"))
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

/// Original DFT convention at the E update clock; H receives its explicit
/// half-step correction only in the line-mode extraction layer.
fn line_phases(frequencies_hz: &[f64], steps: usize, dt: f64) -> Vec<f64> {
    let mut phase = Vec::with_capacity(steps * frequencies_hz.len() * 2);
    for step in 0..steps {
        let time = (step + 1) as f64 * dt;
        for &frequency in frequencies_hz {
            let (sin, cos) = (-std::f64::consts::TAU * frequency * time).sin_cos();
            phase.extend([cos * dt, sin * dt]);
        }
    }
    phase
}

fn line_spectra_values(
    raw: &[f64],
    counts: &[u8],
    channels: usize,
    frequencies: usize,
    samples: usize,
) -> Result<Vec<Vec<Complex64>>, TwoPortError> {
    if raw.len() != channels * frequencies * 2
        || raw.iter().any(|v| !v.is_finite())
        || counts.len() != channels * 8
        || counts
            .chunks_exact(8)
            .any(|b| u64::from_ne_bytes(b.try_into().unwrap()) != samples as u64)
    {
        return Err(native(
            "Line-mode DFT finite value or sample-count mismatch",
        ));
    }
    Ok((0..frequencies)
        .map(|f| {
            (0..channels)
                .map(|c| {
                    let i = 2 * (c * frequencies + f);
                    Complex64 {
                        re: raw[i],
                        im: raw[i + 1],
                    }
                })
                .collect()
        })
        .collect())
}

struct Builder<'a> {
    arena: &'a mut KernelArena,
    bytes: usize,
    cap: usize,
}
impl Builder<'_> {
    fn put(&mut self, bytes: &[u8]) -> Result<usize, TwoPortError> {
        let n = bytes.len().max(1);
        self.admit(n)?;
        let id = self.arena.upload(bytes).map_err(|e| {
            TwoPortError::Memory(format!("CUDA device allocation/upload failed: {e:?}"))
        })?;
        self.bytes += n;
        Ok(id)
    }
    fn zero(&mut self, bytes: usize) -> Result<usize, TwoPortError> {
        let n = bytes.max(1);
        self.admit(n)?;
        let id = self.arena.allocate_zeroed(n).map_err(|e| {
            TwoPortError::Memory(format!(
                "CUDA device allocation/initialization failed: {e:?}"
            ))
        })?;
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
}

/// A pure gather bound to the existing local-snapshot kernel. The dynamic
/// buffers contain only one requested component plane, never a whole field.
struct PlaneCapture {
    electric: bool,
    indices: Vec<usize>,
    scales: Vec<f64>,
    descriptor: usize,
    output: usize,
}

struct LineCapture {
    dft: usize,
    sample_counts: usize,
    frequencies: usize,
    channels: usize,
    short: Option<(Vec<Vec<Complex64>>, usize)>,
}

/// Opt-in device-side sampling: two 256-lane FP64 energy reductions with the
/// existing read-only `harp_rust_energy` kernel, outside the step graph.
#[derive(Clone, Copy)]
struct DeviceSampling {
    descriptors: [usize; 2],
    partials: [usize; 2],
}
const ENERGY_KERNEL: &str = "harp_rust_energy";
const LEAN_STAGES: [(&str, &str); 2] = [
    ("harp_f64_h", "harp_f64_h_lean"),
    ("harp_f64_e", "harp_f64_e_lean"),
];
const ENERGY_LANES: usize = 256;

struct Owner {
    sampling: Option<DeviceSampling>,
    energy_kernel: bool,
    lean_available: bool,
    lean: bool,
    /// Yee descriptor and its words, and the cell widths, for the lean stages.
    yee: usize,
    yee_words: Vec<u64>,
    widths: Vec<f64>,
    arena: Option<KernelArena>,
    admission: Option<DeviceAdmission>,
    cells: usize,
    pending_steps: usize,
    largest_fence_timeout: Duration,
    module: usize,
    graph: usize,
    fields: [usize; 4],
    step_descriptor: usize,
    graph_launches: Vec<(&'static str, usize, usize)>,
    propagation_seconds: f64,
    device_cap: usize,
    device_payload: usize,
    capture: Option<PlaneCapture>,
    line_capture: Option<LineCapture>,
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
    poisoned: bool,
    close_failure: Option<String>,
    receipt: Value,
}

fn validate(
    c: &MultiTerminalConfig<'_, f64>,
    modes: &[UniformTerminal<'_>],
) -> Result<(), TwoPortError> {
    <f64 as Real>::validate(&c.coefficients, &c.layout).map_err(native)?;
    if !cfg!(target_endian = "little")
        || core::mem::size_of::<usize>() != 8
        || !c.dt.is_finite()
        || c.dt <= 0.
        || c.terminals.is_empty()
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
    if !modes.is_empty() && (modes.len() != c.terminals.len()
        || modes.iter().zip(c.terminals).any(|(m, t)| {
            m.u.len() != t.indices.len() || m.u.iter().any(|v| !v.is_finite())
                || !m.metric.is_finite() || m.metric <= 0.
                || t.indices.iter().any(|&i| c.coefficients.cb[i] <= 0.)
        }))
    {
        return Err(TwoPortError::Rejected("CUDA uniform electric terminal roster is invalid".into()));
    }
    Ok(())
}

fn payload_bytes(c: &MultiTerminalConfig<'_, f64>, uniform: bool) -> Result<usize, TwoPortError> {
    let FieldCoefficients {
        widths, profiles, ..
    } = c.coefficients;
    let ne = c.layout.count(true);
    let nh = c.layout.count(false);
    let support = c.terminals.iter().map(|t| t.indices.len()).sum::<usize>();
    // Layout + Yee descriptor + two terminal descriptors/states + sentinel,
    // finite flag and six finite descriptors; all allocations are nonempty.
    let n = c.terminals.len();
    let uniform_fixed = if uniform {
        SNAPSHOT_VIEW_BYTES + 8 * UNIFORM_LANES + n * PHYSICS_VIEW_BYTES
    } else {
        0
    };
    let fixed = 124usize + 104 + n * (168 + 40) + 1 + 4 + (4 + n) * 32 + uniform_fixed;
    let terms = [
        (widths.len(), 8),
        (profiles.len(), 8),
        (ne, 49),
        (nh, 32),
        (support, if uniform { 32 } else { 16 }),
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

/// Where the FP64 device image is looked for without `METACLAW_HARP_PTX`:
/// beside the worker, then in the suite layout `<package>/bin/<worker>` with
/// `<package>/kernels/metaclaw_harp_device.ptx`.
fn uniform_image_candidates(exe: &std::path::Path) -> Vec<std::path::PathBuf> {
    let mut candidates = vec![exe.with_file_name(UNIFORM_IMAGE)];
    if let Some(package) = exe.parent().and_then(std::path::Path::parent) {
        candidates.push(package.join("kernels").join(UNIFORM_IMAGE));
    }
    candidates
}

fn uniform_image() -> Result<String, TwoPortError> {
    let path = if let Some(path) = std::env::var_os("METACLAW_HARP_PTX") {
        std::path::PathBuf::from(path)
    } else {
        let exe = std::env::current_exe().map_err(native)?;
        uniform_image_candidates(&exe)
            .into_iter()
            .find(|path| path.is_file())
            .unwrap_or_else(|| exe.with_file_name(UNIFORM_IMAGE))
    };
    let ptx = std::fs::read_to_string(&path).map_err(|error| TwoPortError::Unsupported(
        format!("Uniform electric board ports require the rebuilt FP64 device PTX at {}: {error}", path.display()),
    ))?;
    if !ptx.contains(UNIFORM_SNAPSHOT) || !ptx.contains(UNIFORM_UPDATE) {
        return Err(TwoPortError::Unsupported(
            "Uniform electric board ports require the rebuilt FP64 snapshot and terminal kernels".into(),
        ));
    }
    Ok(ptx)
}

fn create<'a>(
    c: MultiTerminalConfig<'a, f64>,
    modes: &[UniformTerminal<'a>],
    device: usize,
    cap: usize,
) -> Result<Box<dyn CudaExecutor + 'a>, TwoPortError> {
    validate(&c, modes)?;
    let uniform = !modes.is_empty();
    let ordinal = i32::try_from(device)
        .map_err(|_| TwoPortError::Rejected("CUDA device ordinal overflow".into()))?;
    let payload = payload_bytes(&c, uniform)?;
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
    let uniform_ptx = uniform.then(uniform_image).transpose()?;
    let energy_kernel = uniform_ptx.as_deref().unwrap_or(PTX).contains(ENERGY_KERNEL);
    let lean_available = LEAN_STAGES
        .iter()
        .all(|(_, lean)| uniform_ptx.as_deref().unwrap_or(PTX).contains(&format!(".entry {lean}")));
    // Count before context creation so an existing fence bounds all admission
    // work that could contend with it. Failed setup releases this RAII lease.
    let admission = DeviceAdmission::acquire(device)?;
    let mut arena = KernelArena::create(ordinal).map_err(|e| {
        TwoPortError::Unsupported(format!(
            "Requested CUDA device {device} is unavailable: {e:?}"
        ))
    })?;
    let setup = (|| {
        let before = arena.resource_snapshot().map_err(native)?;
        before.admit_allocation(required, cap, 0).map_err(|e| {
            TwoPortError::Memory(format!(
                "CUDA {device} allocation admission failed: required={required}, free={}, {e:?}",
                before.free_bytes
            ))
        })?;
        let module = arena.load_ptx(uniform_ptx.as_deref().unwrap_or(PTX)).map_err(|e| {
            let image = if uniform { "the rebuilt two-port FP64 image" } else { "the existing sm86 FP64 image" };
            TwoPortError::Unsupported(format!(
                "Requested CUDA device {device} cannot load {image}: {e:?}"
            ))
        })?;
        // Repeat admission after the context and JIT module are resident.
        arena
            .resource_snapshot()
            .map_err(native)?
            .admit_allocation(payload, cap, CONTEXT_RESERVE)
            .map_err(|e| {
                TwoPortError::Memory(format!(
                    "CUDA {device} post-module allocation admission failed: {e:?}"
                ))
            })?;
        let mut b = Builder {
            arena: &mut arena,
            bytes: 0,
            cap: payload,
        };
        let l = b.put(
            &c.layout
                .v
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect::<Vec<_>>(),
        )?;
        let mut y = vec![b.pointer(l)?];
        for a in [
            c.coefficients.widths,
            c.coefficients.sh,
            c.coefficients.ie,
            c.coefficients.ca,
            c.coefficients.cb,
            c.coefficients.profiles,
        ] {
            let id = b.put(&doubles(a))?;
            y.push(b.pointer(id)?);
        }
        let pec = b.put(c.coefficients.pec)?;
        y.push(b.pointer(pec)?);
        let ne = c.layout.count(true);
        let nh = c.layout.count(false);
        let mut fields = [0; 4];
        for (i, n) in [ne, nh, 2 * ne, 2 * nh].into_iter().enumerate() {
            fields[i] = b.zero(n * 8)?;
            y.push(b.pointer(fields[i])?);
        }
        y.push(c.dt.to_bits());
        let yee = b.put(&words(&y))?;
        let yee_words = y.clone();
        let sentinel = b.zero(1)?;
        let null = b.pointer(sentinel)?;
        let mut states = vec![0; c.terminals.len()];
        let mut histories = vec![0; c.terminals.len()];
        let mut terminals = vec![0; c.terminals.len()];
        let mut uniform_views = Vec::with_capacity(modes.len());
        let mut offset = 0;
        let snapshot = if uniform {
            let roster: Vec<_> = c.terminals.iter().flat_map(|t| t.indices.iter()).map(|&i| i as u64).collect();
            let indices = b.put(&words(&roster))?;
            let old = b.zero(roster.len() * 8)?;
            let partial = b.zero(UNIFORM_LANES * 8)?;
            let descriptor = b.put(&words(&[
                b.pointer(fields[0])?, b.pointer(indices)?, b.pointer(old)?, roster.len() as u64,
            ]))?;
            Some((b.pointer(indices)?, b.pointer(old)?, b.pointer(partial)?, descriptor, roster.len()))
        } else {
            None
        };
        for (k, t) in c.terminals.iter().enumerate() {
            let indices = if let Some((indices, _, _, _, _)) = snapshot {
                indices + offset
            } else {
                let id = b.put(&words(&t.indices.iter().map(|&i| i as u64).collect::<Vec<_>>()))?;
                b.pointer(id)?
            };
            let g = b.put(&doubles(t.g))?;
            let pulse = if k == c.driven {
                b.put(&doubles(c.pulse))?
            } else {
                b.zero(c.pulse.len() * 8)?
            };
            states[k] = b.zero(40)?;
            histories[k] = b.zero(c.pulse.len() * 24)?;
            // Exact StepView ABI from metaclaw-harp-device/src/float64.rs.
            // nf=no=0 disables DFT and field-observer pointers; history still
            // writes three FP64 values per completed step.
            let mut step = vec![
                b.pointer(yee)?,
                indices,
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
            if let Some((_, old, partial, _, _)) = snapshot {
                let mode = modes[k];
                let u = b.put(&doubles(mode.u))?;
                // PhysicsView reuses the one-port FP64 mode ABI. The board
                // supplies no skin, transverse-zero or surface-monitor roster.
                let physics = [
                    b.pointer(terminals[k])?, null, null, null, null, null, null,
                    0, 0, 1, b.pointer(u)?, mode.metric.to_bits(), null, 0,
                    old + offset, null, partial, null, null, null, null, null, null, 0,
                ];
                uniform_views.push(b.put(&words(&physics))?);
                offset += t.indices.len() as u64 * 8;
            }
        }
        let finite_flag = b.zero(4)?;
        let mut finite = Vec::new();
        for (id, count) in fields
            .into_iter()
            .zip([ne, nh, 2 * ne, 2 * nh])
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
        if b.bytes != payload {
            return Err(native(format!(
                "CUDA allocation roster drift: {} != {payload}",
                b.bytes
            )));
        }
        b.arena.begin_capture().map_err(native)?;
        let ordered = std::iter::once(c.driven)
            .chain((0..c.terminals.len()).filter(|&p| p != c.driven))
            .collect::<Vec<_>>();
        let mut launches = vec![("harp_f64_h", yee, nh)];
        if let Some((_, _, _, descriptor, count)) = snapshot {
            launches.push((UNIFORM_SNAPSHOT, descriptor, count));
        }
        launches.push(("harp_f64_e", yee, ne));
        if uniform {
            launches.extend(ordered.iter().map(|&p| (UNIFORM_UPDATE, uniform_views[p], UNIFORM_LANES)));
        } else {
            launches.extend(ordered.iter().map(|&p| ("harp_f64_port", terminals[p], 1)));
        }
        launches.extend(
            ordered
                .iter()
                .map(|&p| ("harp_f64_observe", terminals[p], 3)),
        );
        for &(name, descriptor, count) in &launches {
            // SAFETY: unchanged fixed-image YeeView/StepView ABI, disjoint
            // supports; driven then passive updates on one ordered stream.
            unsafe {
                b.arena
                    .launch_descriptor(module, name, descriptor, count)
                    .map_err(native)?;
            }
        }
        let graph = b.arena.end_capture().map_err(native)?;
        admission.synchronize(b.arena, cells, 1)?;
        Ok((
            module,
            graph,
            fields,
            states,
            histories,
            terminals[c.driven],
            finite_flag,
            finite,
            before,
            launches,
            yee,
            yee_words,
        ))
    })();
    let (
        module,
        graph,
        fields,
        states,
        histories,
        step_descriptor,
        finite_flag,
        finite,
        before,
        graph_launches,
        yee,
        yee_words,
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
    Ok(Box::new(Owner {
        sampling: None,
        energy_kernel,
        lean_available,
        lean: false,
        yee,
        yee_words,
        widths: c.coefficients.widths.to_vec(),
        arena: Some(arena),
        admission: Some(admission),
        cells,
        pending_steps: 0,
        largest_fence_timeout: Duration::from_secs(60),
        module,
        graph,
        fields,
        step_descriptor,
        graph_launches,
        propagation_seconds: 0.,
        device_cap: cap,
        device_payload: payload,
        capture: None,
        line_capture: None,
        driven: c.driven,
        states,
        histories,
        finite_flag,
        finite,
        count: 0,
        total: c.pulse.len(),
        state: vec![[0.; 5]; c.terminals.len()],
        history: Vec::new(),
        energy: (0., 0.),
        poisoned: false,
        close_failure: None,
        receipt: json!({"device_ordinal":device,"device_name":before.device_name,
            "device_free_bytes_at_admission":before.free_bytes,"device_payload_bytes":payload,
            "device_context_reserve_bytes":CONTEXT_RESERVE,"device_peak_bytes":payload,
            "device_admitted_bytes":required,
            "device_peak_scope":"exact peak owned device allocations; context/module/graph overhead is reserved separately",
            "field_precision":"float64","kernel_image":if uniform { UNIFORM_IMAGE } else { "existing harp_fp64_sm86.ptx" },
            "cuda_graph_resident":true,"completion_fence":false,"context_closed":false}),
    }))
}

impl Owner {
    fn arena(&self) -> Result<&KernelArena, TwoPortError> {
        self.arena
            .as_ref()
            .ok_or_else(|| native("CUDA owner is closed"))
    }
    fn synchronize_pending(&mut self) -> Result<(), TwoPortError> {
        let timeout = self
            .admission
            .as_ref()
            .ok_or_else(|| native("CUDA context admission is closed"))?
            .synchronize(self.arena()?, self.cells, self.pending_steps)?;
        self.largest_fence_timeout = self.largest_fence_timeout.max(timeout);
        self.pending_steps = 0;
        Ok(())
    }

    /// Scan all device state, but transfer only a flag and the two terminal
    /// states. Capture stepping never calls sample(), which reads full fields
    /// for the legacy S-parameter energy monitor.
    fn capture_health(&mut self) -> Result<(), TwoPortError> {
        self.synchronize_pending()?;
        let a = self.arena()?;
        a.zero(self.finite_flag).map_err(native)?;
        for &(descriptor, count) in &self.finite {
            // SAFETY: Same live allocation descriptors as sample(); no host
            // field copy is involved in the finite-state scan.
            unsafe {
                a.launch_descriptor(self.module, "harp_rust_finite", descriptor, count)
                    .map_err(native)?;
            }
        }
        self.pending_steps = 1;
        self.synchronize_pending()?;
        let a = self.arena()?;
        if a.read(self.finite_flag).map_err(native)? != [0; 4] {
            return Err(native("nonfinite CUDA field, CPML or terminal state"));
        }
        let states = self
            .states
            .iter()
            .map(|&id| {
                decode(a.read(id).map_err(native)?)?
                    .try_into()
                    .map_err(|_| native("CUDA state shape"))
            })
            .collect::<Result<Vec<[f64; 5]>, TwoPortError>>()?;
        if states.iter().any(|s| s[4] != self.count as f64) {
            return Err(native("CUDA host/device completion count mismatch"));
        }
        self.state = states;
        Ok(())
    }

    fn read_line_spectra(&mut self) -> Result<Vec<Vec<Complex64>>, TwoPortError> {
        self.synchronize_pending()?;
        let probes = self
            .line_capture
            .as_ref()
            .ok_or_else(|| native("Missing line-mode DFT"))?;
        let raw = decode(self.arena()?.read(probes.dft).map_err(native)?)?;
        let counts = self.arena()?.read(probes.sample_counts).map_err(native)?;
        line_spectra_values(
            &raw,
            &counts,
            probes.channels,
            probes.frequencies,
            self.count,
        )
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
        let sampling = self.sampling;
        if let Some(sampling) = sampling {
            for descriptor in sampling.descriptors {
                // SAFETY: Each descriptor names one whole live FP64 field and
                // 256 distinct writable lane sums owned by this arena. The
                // kernel is read-only on the field and runs after the finite
                // scans on the same ordered stream.
                unsafe {
                    a.launch_descriptor(self.module, ENERGY_KERNEL, descriptor, ENERGY_LANES)
                        .map_err(native)?;
                }
            }
        }
        // The finite scans also scale with the complete field. Fence them
        // before read(), whose internal legacy fence therefore has no work.
        self.pending_steps = 1;
        self.synchronize_pending()?;
        let a = self.arena()?;
        if a.read(self.finite_flag).map_err(native)? != [0; 4] {
            return Err(native("nonfinite CUDA field, CPML or terminal state"));
        }
        let energy = if let Some(sampling) = sampling {
            let mut sums = [0.; 2];
            for (sum, id) in sums.iter_mut().zip(sampling.partials) {
                let lanes = decode(a.read(id).map_err(native)?)?;
                if lanes.len() != ENERGY_LANES {
                    return Err(native("CUDA energy lane shape"));
                }
                *sum = lanes.iter().sum::<f64>() / 2.;
            }
            (sums[0], sums[1])
        } else {
            let e = decode(a.read(self.fields[0]).map_err(native)?)?;
            let h = decode(a.read(self.fields[1]).map_err(native)?)?;
            (
                e.iter().map(|v| v * v).sum::<f64>() / 2.,
                h.iter().map(|v| v * v).sum::<f64>() / 2.,
            )
        };
        let state = self
            .states
            .iter()
            .map(|&id| {
                decode(a.read(id).map_err(native)?)?
                    .try_into()
                    .map_err(|_| native("CUDA state shape"))
            })
            .collect::<Result<Vec<[f64; 5]>, TwoPortError>>()?;
        if state.iter().any(|s| s[4] != self.count as f64) {
            return Err(native("CUDA host/device completion count mismatch"));
        }
        // Device sampling keeps the rows already decoded and reads only the
        // used prefix; the legacy path rebuilds the complete history.
        let first = if sampling.is_some() {
            self.history.len()
        } else {
            0
        };
        if first > self.count {
            return Err(native("CUDA terminal history is ahead of the step count"));
        }
        let raw = self
            .histories
            .iter()
            .map(|&id| {
                decode(if sampling.is_some() {
                    a.read_prefix(id, self.count * 24).map_err(native)?
                } else {
                    a.read(id).map_err(native)?
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        if raw.iter().any(|values| values.len() < self.count * 3) {
            return Err(native("CUDA terminal history shape"));
        }
        let mut history = if sampling.is_some() {
            std::mem::take(&mut self.history)
        } else {
            Vec::with_capacity(self.count)
        };
        for n in first..self.count {
            let row = raw
                .iter()
                .map(|values| core::array::from_fn(|q| values[n * 3 + q]))
                .collect::<Vec<[f64; 3]>>();
            if row.iter().flatten().any(|v: &f64| !v.is_finite()) {
                return Err(native("nonfinite CUDA terminal history"));
            }
            history.push(row);
        }
        self.energy = energy;
        self.state = state;
        self.history = history;
        Ok(())
    }
}

impl CudaExecutor for Owner {
    fn advance(&mut self, count: usize) -> Result<(), TwoPortError> {
        if self.poisoned || count == 0 || count > self.total.saturating_sub(self.count) {
            return Err(native("CUDA trajectory clock/poison gate"));
        }
        let started = (self.line_capture.is_some() || cfg!(test)).then(Instant::now);
        let run = (|| {
            for _ in 0..count {
                self.arena()?.replay(self.graph).map_err(native)?;
                self.count += 1;
                self.pending_steps += 1;
                if self.pending_steps >= FENCE_STEPS {
                    self.synchronize_pending()?;
                }
            }
            self.sample()
        })();
        if let Some(started) = started {
            self.propagation_seconds += started.elapsed().as_secs_f64();
        }
        if run.is_err() {
            self.poisoned = true;
        }
        run
    }
    fn prepare_lean_kernels(&mut self) -> Result<(), TwoPortError> {
        if self.poisoned || self.count != 0 || self.lean || self.line_capture.is_some() {
            return Err(native(
                "CUDA lean kernels must be prepared once before propagation and line probes",
            ));
        }
        if !self.lean_available {
            return Err(TwoPortError::Unsupported(
                "kernels lean_v1 requires harp_f64_h_lean and harp_f64_e_lean in the loaded FP64 device image".into(),
            ));
        }
        // The lean stages read `1 / width` behind the widths. Bind a doubled
        // table to the Yee descriptor; all other stages read the first half.
        let mut table = self.widths.clone();
        table.extend(self.widths.iter().map(|w| 1. / w));
        let extra = table.len() * 8;
        let remaining = self
            .device_cap
            .saturating_sub(CONTEXT_RESERVE)
            .saturating_sub(self.device_payload);
        self.arena()?
            .resource_snapshot()
            .map_err(native)?
            .admit_allocation(extra, remaining, CONTEXT_RESERVE)
            .map_err(|e| {
                TwoPortError::Memory(format!("CUDA reciprocal width admission failed: {e:?}"))
            })?;
        for launch in &mut self.graph_launches {
            if let Some((_, lean)) = LEAN_STAGES.iter().find(|(name, _)| *name == launch.0) {
                launch.0 = lean;
            }
        }
        self.pending_steps = 1;
        self.synchronize_pending()?;
        let module = self.module;
        let launches = self.graph_launches.clone();
        let yee = self.yee;
        let mut yee_words = self.yee_words.clone();
        let arena = self
            .arena
            .as_mut()
            .ok_or_else(|| native("CUDA owner is closed"))?;
        let id = arena.upload(&doubles(&table)).map_err(|e| {
            TwoPortError::Memory(format!("CUDA reciprocal width upload failed: {e:?}"))
        })?;
        yee_words[1] = arena.pointer(id).map_err(native)?;
        arena.write(yee, &words(&yee_words)).map_err(native)?;
        arena.begin_capture().map_err(native)?;
        for (name, descriptor, count) in launches {
            // SAFETY: The descriptors, counts and stage order of the original
            // graph are unchanged. The lean stages have the YeeView ABI and the
            // writer sets of the stages they replace, minus history writes
            // that store an unchanged zero.
            unsafe {
                arena
                    .launch_descriptor(module, name, descriptor, count)
                    .map_err(native)?;
            }
        }
        self.graph = arena.end_capture().map_err(native)?;
        self.pending_steps = 1;
        self.synchronize_pending()?;
        self.lean = true;
        self.yee_words = yee_words;
        self.device_payload += extra;
        self.receipt["device_payload_bytes"] = json!(self.device_payload);
        self.receipt["device_peak_bytes"] = json!(self.device_payload);
        self.receipt["device_admitted_bytes"] = json!(self.device_payload + CONTEXT_RESERVE);
        self.receipt["kernels"] = json!({
            "mode": "lean_v1", "stages": ["harp_f64_h_lean", "harp_f64_e_lean"],
            "rule": "reciprocal cell widths (no FP64 division); cells with two identity CPML rows skip their CPML history read and write; 32-bit index decode",
        });
        Ok(())
    }
    fn prepare_device_sampling(&mut self) -> Result<(), TwoPortError> {
        if self.poisoned || self.count != 0 || self.sampling.is_some() {
            return Err(native(
                "CUDA device sampling must be prepared once before propagation",
            ));
        }
        if !self.energy_kernel {
            return Err(TwoPortError::Unsupported(format!(
                "sampling device_energy_v1 requires {ENERGY_KERNEL} in the loaded FP64 device image"
            )));
        }
        let extra = 2 * (ENERGY_LANES * 8 + 4 * 8);
        let remaining = self
            .device_cap
            .saturating_sub(CONTEXT_RESERVE)
            .saturating_sub(self.device_payload);
        self.arena()?
            .resource_snapshot()
            .map_err(native)?
            .admit_allocation(extra, remaining, CONTEXT_RESERVE)
            .map_err(|e| {
                TwoPortError::Memory(format!("CUDA energy lane admission failed: {e:?}"))
            })?;
        let fields = [self.fields[0], self.fields[1]];
        let arena = self
            .arena
            .as_mut()
            .ok_or_else(|| native("CUDA owner is closed"))?;
        let mut b = Builder {
            arena,
            bytes: 0,
            cap: extra,
        };
        let mut descriptors = [0; 2];
        let mut partials = [0; 2];
        for k in 0..2 {
            let count = b.arena.bytes(fields[k]).map_err(native)? / 8;
            partials[k] = b.zero(ENERGY_LANES * 8)?;
            // EnergyDeviceView: values, count, element width, partials.
            descriptors[k] = b.put(&words(&[
                b.pointer(fields[k])?,
                count as u64,
                8,
                b.pointer(partials[k])?,
            ]))?;
        }
        if b.bytes != extra {
            return Err(native("CUDA energy lane allocation roster drift"));
        }
        self.pending_steps = 1;
        self.synchronize_pending()?;
        self.sampling = Some(DeviceSampling {
            descriptors,
            partials,
        });
        self.device_payload += extra;
        self.receipt["device_payload_bytes"] = json!(self.device_payload);
        self.receipt["device_peak_bytes"] = json!(self.device_payload);
        self.receipt["device_admitted_bytes"] = json!(self.device_payload + CONTEXT_RESERVE);
        self.receipt["sampling"] = json!({
            "mode": "device_energy_v1", "kernel": ENERGY_KERNEL, "lanes": ENERGY_LANES,
            "readback": "two 256-lane FP64 sums, finite flag, terminal states, used history prefix",
            "whole_field_host_copies": 0,
        });
        Ok(())
    }
    fn prepare_capture(
        &mut self,
        electric: bool,
        indices: &[usize],
        scales: &[f64],
    ) -> Result<(), TwoPortError> {
        if self.poisoned
            || self.count != 0
            || self.capture.is_some()
            || indices.is_empty()
            || indices.len() != scales.len()
            || scales.iter().any(|v| !v.is_finite())
        {
            return Err(native(
                "CUDA capture preparation requires one finite plane before propagation",
            ));
        }
        let field_count = self
            .arena()?
            .bytes(self.fields[usize::from(!electric)])
            .map_err(native)?
            / 8;
        if indices.iter().any(|&i| i >= field_count) {
            return Err(native("CUDA capture index exceeds the selected field"));
        }
        let extra = indices
            .len()
            .checked_mul(16)
            .and_then(|n| n.checked_add(18 * 8))
            .ok_or_else(|| TwoPortError::Memory("CUDA capture allocation overflow".into()))?;
        let remaining = self
            .device_cap
            .saturating_sub(CONTEXT_RESERVE)
            .saturating_sub(self.device_payload);
        self.arena()?
            .resource_snapshot()
            .map_err(native)?
            .admit_allocation(extra, remaining, CONTEXT_RESERVE)
            .map_err(|e| {
                TwoPortError::Memory(format!("CUDA capture plane admission failed: {e:?}"))
            })?;
        let step_descriptor = self.step_descriptor;
        let arena = self
            .arena
            .as_mut()
            .ok_or_else(|| native("CUDA owner is closed"))?;
        let mut b = Builder {
            arena,
            bytes: 0,
            cap: extra,
        };
        let selected = b.put(&words(
            &indices.iter().map(|&i| i as u64).collect::<Vec<_>>(),
        ))?;
        let output = b.zero(indices.len() * 8)?;
        let output_pointer = b.pointer(output)?;
        let mut local = vec![output_pointer; 18];
        local[0] = b.pointer(step_descriptor)?;
        local[1] = if electric { indices.len() as u64 } else { 0 };
        local[2] = if electric { 0 } else { indices.len() as u64 };
        local[3] = 0;
        local[4] = 0;
        local[5] = b.pointer(selected)?;
        local[6] = b.pointer(selected)?;
        local[13] = output_pointer;
        local[14] = output_pointer;
        let descriptor = b.put(&words(&local))?;
        if b.bytes != extra {
            return Err(native("CUDA capture allocation roster drift"));
        }
        self.pending_steps = 1;
        self.synchronize_pending()?;
        self.capture = Some(PlaneCapture {
            electric,
            indices: indices.to_vec(),
            scales: scales.to_vec(),
            descriptor,
            output,
        });
        self.device_payload += extra;
        self.receipt["device_payload_bytes"] = json!(self.device_payload);
        self.receipt["device_peak_bytes"] = json!(self.device_payload);
        self.receipt["device_admitted_bytes"] = json!(self.device_payload + CONTEXT_RESERVE);
        self.receipt["capture_plane_values"] = json!(indices.len());
        self.receipt["capture_gather_kernel"] = json!("existing harp_f64_local_snapshot");
        self.receipt["capture_readback"] =
            json!("selected plane only, FP64; finite flag and terminal counters");
        Ok(())
    }

    fn advance_capture(&mut self, count: usize) -> Result<(), TwoPortError> {
        if self.poisoned
            || self.capture.is_none()
            || count == 0
            || count > self.total.saturating_sub(self.count)
        {
            return Err(native("CUDA capture trajectory clock/poison gate"));
        }
        let run = (|| {
            for _ in 0..count {
                self.arena()?.replay(self.graph).map_err(native)?;
                self.count += 1;
                self.pending_steps += 1;
                if self.pending_steps >= FENCE_STEPS {
                    self.synchronize_pending()?;
                }
            }
            self.capture_health()
        })();
        if run.is_err() {
            self.poisoned = true;
        }
        run
    }

    fn capture_values(
        &mut self,
        electric: bool,
        indices: &[usize],
        scales: &[f64],
    ) -> Result<Vec<f32>, TwoPortError> {
        if self.poisoned || self.count == 0 {
            return Err(native("CUDA capture requires completed propagation"));
        }
        let capture = self
            .capture
            .as_ref()
            .ok_or_else(|| native("CUDA capture is not prepared"))?;
        if capture.electric != electric
            || capture.indices != indices
            || capture.scales.len() != scales.len()
            || capture
                .scales
                .iter()
                .zip(scales)
                .any(|(a, b)| a.to_bits() != b.to_bits())
        {
            return Err(native(
                "CUDA capture plane differs from its admitted definition",
            ));
        }
        let (descriptor, output) = (capture.descriptor, capture.output);
        let run: Result<Vec<f32>, TwoPortError> = (|| {
            self.synchronize_pending()?;
            // SAFETY: Exact 18-word LocalView ABI. One selected E or H index per
            // output value, validated against the live field count. This pure
            // existing gather kernel reads fields and writes only the owned
            // plane; all unused pointer fields are valid owned sentinels.
            unsafe {
                self.arena()?
                    .launch_descriptor(
                        self.module,
                        "harp_f64_local_snapshot",
                        descriptor,
                        indices.len(),
                    )
                    .map_err(native)?;
            }
            self.pending_steps = 1;
            self.synchronize_pending()?;
            let values = decode(self.arena()?.read(output).map_err(native)?)?;
            values
                .into_iter()
                .zip(scales)
                .map(|(value, scale)| {
                    let physical = value * scale;
                    let rounded = physical as f32;
                    if !physical.is_finite() || !rounded.is_finite() {
                        Err(native("nonfinite CUDA captured physical field"))
                    } else {
                        Ok(rounded)
                    }
                })
                .collect()
        })();
        if run.is_err() {
            self.poisoned = true;
        }
        run
    }

    fn prepare_line_probes(
        &mut self,
        channels: &[Vec<(bool, usize, f64)>],
        frequencies_hz: &[f64],
        dt: f64,
    ) -> Result<(), TwoPortError> {
        if self.count != 0
            || self.line_capture.is_some()
            || self.capture.is_some()
            || channels.is_empty()
            || frequencies_hz.is_empty()
            || !dt.is_finite()
            || dt <= 0.
            || frequencies_hz.iter().any(|f| !f.is_finite() || *f <= 0.)
        {
            return Err(native(
                "Line-mode DFT requires fresh finite probes, frequencies and clock",
            ));
        }
        let nf = frequencies_hz.len();
        let mut offsets = vec![0u64];
        let mut indices = Vec::new();
        let mut weights = Vec::new();
        let mut magnetic = Vec::new();
        for row in channels {
            let Some(&(electric, _, _)) = row.first() else {
                return Err(native("Empty line-mode probe"));
            };
            let field_count = self
                .arena()?
                .bytes(self.fields[usize::from(!electric)])
                .map_err(native)?
                / 8;
            if row
                .iter()
                .any(|&(e, i, w)| e != electric || i >= field_count || !w.is_finite())
            {
                return Err(native(
                    "Line-mode DFT channel mixes fields or has invalid support",
                ));
            }
            for &(_, index, weight) in row {
                indices.push(index as u64);
                weights.push(weight);
            }
            offsets.push(indices.len() as u64);
            magnetic.push(u8::from(!electric));
        }
        let phase_count = self
            .total
            .checked_mul(nf)
            .ok_or_else(|| native("Line-mode phase size overflow"))?;
        let spectra_count = channels
            .len()
            .checked_mul(nf)
            .ok_or_else(|| native("Line-mode spectra size overflow"))?;
        let extra = phase_count
            .checked_mul(16)
            .and_then(|n| indices.len().checked_mul(16).and_then(|m| n.checked_add(m)))
            .and_then(|n| n.checked_add(offsets.len() * 8 + magnetic.len()))
            .and_then(|n| n.checked_add((spectra_count + 3 * nf) * 16 + channels.len() * 8))
            .ok_or_else(|| native("Line-mode DFT allocation overflow"))?;
        let remaining = self
            .device_cap
            .saturating_sub(CONTEXT_RESERVE)
            .saturating_sub(self.device_payload);
        self.arena()?
            .resource_snapshot()
            .map_err(native)?
            .admit_allocation(extra, remaining, CONTEXT_RESERVE)
            .map_err(|e| native(format!("Line-mode DFT memory admission: {e:?}")))?;
        let phase = line_phases(frequencies_hz, self.total, dt);
        let step_descriptor = self.step_descriptor;
        let mut step = self
            .arena()?
            .read(step_descriptor)
            .map_err(native)?
            .chunks_exact(8)
            .map(|b| u64::from_ne_bytes(b.try_into().unwrap()))
            .collect::<Vec<_>>();
        if step.len() != 21 {
            return Err(native("Unexpected StepView ABI"));
        }
        let arena = self
            .arena
            .as_mut()
            .ok_or_else(|| native("CUDA owner is closed"))?;
        let mut b = Builder {
            arena,
            bytes: 0,
            cap: extra,
        };
        let phases = b.put(&doubles(&phase))?;
        let offset_id = b.put(&words(&offsets))?;
        let index_id = b.put(&words(&indices))?;
        let weight_id = b.put(&doubles(&weights))?;
        let magnetic_id = b.put(&magnetic)?;
        let dft = b.zero(spectra_count * 16)?;
        let terminal_dft = b.zero(3 * nf * 16)?;
        let sample_counts = b.zero(channels.len() * 8)?;
        step[8] = nf as u64;
        step[9] = b.pointer(phases)?;
        step[10] = b.pointer(phases)?;
        step[11] = b.pointer(phases)?;
        step[12] = b.pointer(terminal_dft)?;
        step[14] = channels.len() as u64;
        step[15] = b.pointer(offset_id)?;
        step[16] = b.pointer(index_id)?;
        step[17] = b.pointer(weight_id)?;
        step[18] = b.pointer(magnetic_id)?;
        step[19] = b.pointer(dft)?;
        step[20] = b.pointer(sample_counts)?;
        if b.bytes != extra {
            return Err(native("Line-mode DFT allocation roster drift"));
        }
        b.arena
            .write(step_descriptor, &words(&step))
            .map_err(native)?;
        b.arena.begin_capture().map_err(native)?;
        for &(name, descriptor, count) in &self.graph_launches {
            let count = if name == "harp_f64_observe" && descriptor == step_descriptor {
                spectra_count.max(3)
            } else {
                count
            };
            // SAFETY: The original graph descriptors are unchanged except for
            // the driven observer's validated CSR/phase/DFT pointers above.
            // One thread owns each channel/frequency accumulation and the
            // existing terminal history keeps its original three writers.
            unsafe {
                b.arena
                    .launch_descriptor(self.module, name, descriptor, count)
                    .map_err(native)?;
            }
        }
        self.graph = b.arena.end_capture().map_err(native)?;
        self.line_capture = Some(LineCapture {
            dft,
            sample_counts,
            frequencies: nf,
            channels: channels.len(),
            short: None,
        });
        self.device_payload += extra;
        self.receipt["device_payload_bytes"] = json!(self.device_payload);
        self.receipt["device_peak_bytes"] = json!(self.device_payload);
        self.receipt["device_admitted_bytes"] = json!(self.device_payload + CONTEXT_RESERVE);
        self.receipt["line_mode_observer"] = json!({
            "kernel":"existing harp_f64_observe", "method":"device running DFT inside unchanged step graph",
            "physical_integrals_per_step":channels.len(), "frequencies":nf,
            "extra_kernel_launches_per_step":0, "extra_step_fences":0,
            "readback":"one short-window checkpoint plus final spectra; no raw field history",
            "time_sampling":"E clock (n+1)dt for every channel; H corrected by caller"
        });
        Ok(())
    }
    fn line_probe_checkpoint(&mut self) -> Result<(), TwoPortError> {
        if self.line_capture.is_none() {
            return Ok(());
        }
        if self.count != self.total * 3 / 4 || self.line_capture.as_ref().unwrap().short.is_some() {
            return Err(native("Line-mode DFT checkpoint clock mismatch"));
        }
        let spectra = self.read_line_spectra()?;
        self.line_capture.as_mut().unwrap().short = Some((spectra, self.count));
        self.receipt["line_mode_observer"]["checkpoint_samples"] = json!(self.count);
        Ok(())
    }
    fn line_probe_spectra(
        &mut self,
    ) -> Result<Option<metaclaw_harp::two_port::LineProbeSpectra>, TwoPortError> {
        if self.line_capture.is_none() {
            return Ok(None);
        }
        if self.count != self.total {
            return Err(native("Line-mode DFT requires completed trajectory"));
        }
        let full = self.read_line_spectra()?;
        let (short, short_samples) = self
            .line_capture
            .as_ref()
            .unwrap()
            .short
            .clone()
            .ok_or_else(|| native("Line-mode DFT short-window checkpoint is missing"))?;
        self.receipt["line_mode_observer"]["completed_samples"] = json!(self.count);
        self.receipt["line_mode_observer"]["spectral_readbacks"] = json!(2);
        Ok(Some((full, short, self.count, short_samples)))
    }
    fn completed_steps(&self) -> usize {
        self.count
    }
    fn field_energy(&self) -> Result<(f64, f64), TwoPortError> {
        if self.poisoned {
            Err(native("CUDA owner is poisoned"))
        } else {
            Ok(self.energy)
        }
    }
    fn history(&self) -> &[Vec<[f64; 3]>] {
        &self.history
    }
    fn states(&self) -> &[[f64; 5]] {
        &self.state
    }
    fn driven_state(&self) -> &[f64; 5] {
        &self.state[self.driven]
    }
    fn passive_state(&self) -> &[f64; 5] {
        // A one-terminal probe has no passive terminal; report the driven one.
        self.state
            .get(usize::from(self.driven == 0))
            .unwrap_or(&self.state[self.driven])
    }
    fn read_fields(&mut self) -> Result<(Vec<f64>, Vec<f64>), TwoPortError> {
        if self.poisoned {
            return Err(native("CUDA owner is poisoned"));
        }
        self.synchronize_pending()?;
        let a = self.arena()?;
        let electric = decode(a.read(self.fields[0]).map_err(native)?)?;
        let magnetic = decode(a.read(self.fields[1]).map_err(native)?)?;
        if electric.iter().chain(&magnetic).any(|v| !v.is_finite()) {
            return Err(native("nonfinite CUDA field readback"));
        }
        Ok((electric, magnetic))
    }
    fn close(&mut self) -> Result<Value, TwoPortError> {
        if let Some(error) = &self.close_failure {
            return Err(native(error));
        }
        if self.arena.is_some() {
            let fence = self.synchronize_pending();
            let a = self.arena.take().expect("owned arena");
            let close = a.close();
            if close.is_ok() {
                self.admission.take();
            } else if let Some(admission) = self.admission.take() {
                std::mem::forget(admission);
            }
            // Keep ordinary worker receipts compatible. The timing test uses
            // the same instrumentation on both sides of its comparison.
            if self.line_capture.is_some() || cfg!(test) {
                self.receipt["propagation_seconds"] = json!(self.propagation_seconds);
                self.receipt["seconds_per_step"] = json!(if self.count > 0 {
                    self.propagation_seconds / self.count as f64
                } else {
                    0.
                });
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
        Ok(self.receipt.clone())
    }
}

impl Drop for Owner {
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

#[cfg(test)]
mod fence_tests {
    use super::*;

    #[test]
    fn deadline_has_floor_and_grows_with_cells_steps_and_contexts() {
        assert_eq!(fence_timeout(1, 1, 1), Duration::from_secs(60));
        let base = fence_timeout(2_000_000, 64, 1);
        assert_eq!(base, Duration::from_secs(128));
        assert!(fence_timeout(4_000_000, 64, 1) > base);
        assert!(fence_timeout(2_000_000, 128, 1) > base);
        assert!(fence_timeout(2_000_000, 64, 2) > base);
        assert!(fence_timeout(usize::MAX, usize::MAX, usize::MAX) >= base);
    }

    #[test]
    fn context_admission_counts_setup_and_releases_by_device() {
        let device = usize::MAX;
        let first = DeviceAdmission::acquire(device).unwrap();
        let second = DeviceAdmission::acquire(device).unwrap();
        assert_eq!(*first.count.read().unwrap(), 2);
        let other = DeviceAdmission::acquire(device - 1).unwrap();
        assert_eq!(*other.count.read().unwrap(), 1);
        drop(second);
        assert_eq!(*first.count.read().unwrap(), 1);
        let count = first.count.clone();
        drop(first);
        assert_eq!(*count.read().unwrap(), 0);
    }
}

#[cfg(test)]
mod line_observer_tests {
    use super::*;

    #[test]
    fn device_image_is_looked_for_beside_the_worker_then_in_the_suite_kernels_folder() {
        let exe = std::path::Path::new("root").join("package").join("bin").join("worker.exe");
        let found = uniform_image_candidates(&exe);
        assert_eq!(
            found,
            vec![
                std::path::Path::new("root").join("package").join("bin").join(UNIFORM_IMAGE),
                std::path::Path::new("root").join("package").join("kernels").join(UNIFORM_IMAGE),
            ]
        );
        // A bare file name has no package folder: only the place beside it.
        assert_eq!(
            uniform_image_candidates(std::path::Path::new("worker.exe")),
            vec![std::path::PathBuf::from(UNIFORM_IMAGE)]
        );
    }

    #[test]
    fn line_dft_uses_e_clock_and_negative_fourier_phase() {
        // A quarter-cycle per sample yields -i, -1, +i, +1, each weighted by dt.
        let phase = line_phases(&[1.], 4, 0.25);
        for (actual, expected) in phase.iter().zip([0., -0.25, -0.25, 0., 0., 0.25, 0.25, 0.]) {
            assert!((actual - expected).abs() < 1e-15);
        }
        // The transform of cos(2pi*t) over one complete cycle is one half.
        let cosine = [0., -1., 0., 1.];
        let real: f64 = cosine
            .iter()
            .zip(phase.chunks_exact(2))
            .map(|(v, p)| v * p[0])
            .sum();
        let imag: f64 = cosine
            .iter()
            .zip(phase.chunks_exact(2))
            .map(|(v, p)| v * p[1])
            .sum();
        assert!((real - 0.5).abs() < 1e-15 && imag.abs() < 1e-15);
    }

    #[test]
    fn line_dft_readback_preserves_channel_frequency_order_and_requires_counts() {
        let raw = [1., 2., 3., 4., 5., 6., 7., 8.];
        let counts = words(&[9, 9]);
        let result = line_spectra_values(&raw, &counts, 2, 2, 9).unwrap();
        assert_eq!(result[0][0], Complex64 { re: 1., im: 2. });
        assert_eq!(result[0][1], Complex64 { re: 5., im: 6. });
        assert_eq!(result[1][0], Complex64 { re: 3., im: 4. });
        assert!(line_spectra_values(&raw, &words(&[9, 8]), 2, 2, 9).is_err());
        let mut invalid = raw;
        invalid[3] = f64::NAN;
        assert!(line_spectra_values(&invalid, &counts, 2, 2, 9).is_err());
    }
}

#[cfg(test)]
mod one_terminal_tests {
    use super::*;
    use metaclaw_harp::two_port::{Terminal, admit, construct};

    #[test]
    fn validate_admits_one_terminal_and_refuses_an_empty_roster() {
        let fixture: Value = serde_json::from_str(include_str!(
            "../../tests/fixtures/two_port/lossy_line_f64.json"
        ))
        .unwrap();
        let admitted = admit(&fixture["compiled"]).unwrap();
        let problem = construct(&admitted).unwrap();
        let owned = problem.coefficients::<f64>();
        let coefficients = FieldCoefficients {
            widths: &owned.widths,
            sh: &owned.sh,
            ie: &owned.ie,
            ca: &owned.ca,
            cb: &owned.cb,
            profiles: &owned.profiles,
            pec: &problem.mesh.pec,
        };
        let g = problem.ports[0].g_native::<f64>();
        let terminals = [Terminal {
            indices: &problem.ports[0].indices,
            g: &g,
        }];
        let config = |terminals, resistances| MultiTerminalConfig {
            layout: problem.mesh.layout,
            coefficients,
            dt: problem.dt,
            pulse: &problem.pulses[0],
            terminals,
            resistances,
            driven: 0,
            threads: 1,
        };
        assert!(validate(&config(&terminals, &problem.reference_ohms[..1]), &[]).is_ok());
        assert!(validate(&config(&[], &[]), &[]).is_err());
    }
}
