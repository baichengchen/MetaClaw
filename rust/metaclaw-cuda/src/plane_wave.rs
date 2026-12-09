//! Opt-in resident FP64 Yee/TFSF owner. Existing terminal routes are unchanged.
//! Sources and both phase clocks are immutable device arrays. The captured
//! step reuses production FP64 Yee kernels and adds two sparse modal kernels.
use crate::driver::KernelArena;
use metaclaw_contracts::{ApiError, ErrorCode};
use metaclaw_harp::plane_wave_tfsf::{InitialState, ModalCorrections, PreparedTfsf};
use metaclaw_harp_device::{
    FiniteDeviceView,
    float64::{StepView, YeeView},
    plane_wave::{LeakageView, ModalView, SurfaceView},
};
use std::collections::BTreeSet;
use std::time::Instant;

fn invalid(message: impl Into<String>) -> ApiError {
    ApiError::new(ErrorCode::InvalidInput, message)
}
fn f64s(values: &[f64]) -> Vec<u8> {
    values.iter().flat_map(|x| x.to_ne_bytes()).collect()
}
fn words(values: &[u64]) -> Vec<u8> {
    values.iter().flat_map(|x| x.to_ne_bytes()).collect()
}
fn decode(values: Vec<u8>) -> Vec<f64> {
    values
        .as_chunks::<8>()
        .0
        .iter()
        .map(|x| f64::from_ne_bytes(*x))
        .collect()
}
fn checked_bytes(count: usize, width: usize) -> Result<usize, ApiError> {
    count
        .checked_mul(width)
        .ok_or_else(|| invalid("Plane-wave device size overflow"))
}
fn corrections(c: &ModalCorrections, modes: usize, length: usize) -> Result<(), ApiError> {
    let n = c
        .indices
        .len()
        .checked_mul(modes)
        .ok_or_else(|| invalid("Plane-wave source size overflow"))?;
    if c.real.len() != n
        || c.imag.len() != n
        || c.real.iter().chain(&c.imag).any(|v| !v.is_finite())
        || c.indices.iter().any(|&i| i >= length as u64)
        || c.indices.windows(2).any(|p| p[0] >= p[1])
    {
        return Err(invalid(
            "Plane-wave sparse source shape, indices or finite-value admission failed",
        ));
    }
    Ok(())
}

/// Checked device payload, excluding driver context/module/graph overhead.
pub fn allocation_bytes(p: &PreparedTfsf, steps: usize) -> Result<usize, ApiError> {
    let modes = p.omega_dt.len();
    let ne = p.layout.count(true);
    let nh = p.layout.count(false);
    if steps == 0
        || steps > 1_000_000
        || modes == 0
        || modes > 513
        || ne > u32::MAX as usize
        || nh > u32::MAX as usize
        || !p.dt_s.is_finite()
        || p.dt_s <= 0.
        || p.omega_dt
            .iter()
            .any(|w| !w.is_finite() || *w <= 0. || *w >= std::f64::consts::PI)
        || p.initial_e.len()
            != if p.initial == InitialState::Zero {
                0
            } else {
                ne
            }
        || p.initial_h.len()
            != if p.initial == InitialState::Zero {
                0
            } else {
                nh
            }
        || p.initial_e
            .iter()
            .chain(&p.initial_h)
            .any(|v| !v.is_finite())
    {
        return Err(invalid(
            "Plane-wave clock, initial field or mode admission failed",
        ));
    }
    metaclaw_harp::float64::Coefficients {
        widths: &p.widths,
        sh: &p.sh,
        ie: &p.ie,
        ca: &p.ca,
        cb: &p.cb,
        profiles: &p.profiles,
        pec: &p.pec,
    }
    .validate(&p.layout)
    .map_err(|e| invalid(format!("Plane-wave coefficients: {e:?}")))?;
    corrections(&p.electric, modes, ne)?;
    corrections(&p.magnetic, modes, nh)?;
    if let Some(scale) = &p.leakage_scale {
        if scale.len() != ne || scale.iter().any(|s| !s.is_finite() || *s < 0.) {
            return Err(invalid("Plane-wave leakage monitor scale is invalid"));
        }
    }
    let mut support = BTreeSet::new();
    let mut names = BTreeSet::new();
    if p.receivers.len() > 256
        || (!p.receivers.is_empty() && p.frequencies_hz.is_empty())
        || p.frequencies_hz.len() > 4096
        || p.frequencies_hz
            .iter()
            .any(|f| !f.is_finite() || *f <= 0. || *f * p.dt_s >= 0.5)
    {
        return Err(invalid(
            "Plane-wave receiver count or frequency roster is invalid",
        ));
    }
    for receiver in &p.receivers {
        if receiver.id.is_empty()
            || !names.insert(&receiver.id)
            || receiver.indices.is_empty()
            || receiver.indices.len() != receiver.g.len()
            || !receiver.resistance_ohm.is_finite()
            || receiver.resistance_ohm <= 0.
            || receiver.g.iter().any(|g| !g.is_finite())
            || receiver.g.iter().all(|g| *g == 0.)
            || receiver
                .drive_v
                .as_ref()
                .is_some_and(|v| v.len() != steps || v.iter().any(|x| !x.is_finite()))
            || p.admit_receive_port(receiver).is_err()
            || receiver.indices.iter().any(|&i| {
                i >= ne || !support.insert(i) || p.pec[i] != 0 || p.mask_e.get(i) != Some(&true)
            })
        {
            return Err(invalid(
                "Plane-wave receiver loads require finite, disjoint, non-PEC support",
            ));
        }
        let initial_voltage = receiver
            .indices
            .iter()
            .zip(&receiver.g)
            .map(|(&i, g)| g * p.initial_e.get(i).copied().unwrap_or(0.))
            .sum::<f64>();
        if !initial_voltage.is_finite() {
            return Err(invalid("Plane-wave receiver initial voltage is nonfinite"));
        }
    }
    if let Some(surface) = &p.surface {
        if surface.indices.is_empty()
            || surface.indices.len() != surface.magnetic.len()
            || surface.indices.len() != surface.scales.len()
            || p.frequencies_hz.is_empty()
            || surface.scales.iter().any(|s| !s.is_finite())
            || surface
                .indices
                .len()
                .checked_mul(p.frequencies_hz.len())
                .is_none_or(|n| n > u32::MAX as usize)
            || surface
                .indices
                .iter()
                .zip(&surface.magnetic)
                .any(|(&i, &magnetic)| {
                    if magnetic {
                        i >= nh || p.mask_h.get(i) != Some(&false)
                    } else {
                        i >= ne || p.mask_e.get(i) != Some(&false)
                    }
                })
        {
            return Err(invalid(
                "Plane-wave surface monitor requires finite, scattered-field support",
            ));
        }
    }
    let phase_values = steps
        .checked_mul(modes)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| invalid("Plane-wave phase size overflow"))?;
    let mut sizes = vec![
        124,
        checked_bytes(p.widths.len(), 8)?,
        checked_bytes(nh, 8)?,
        checked_bytes(ne, 8)?,
        checked_bytes(ne, 8)?,
        checked_bytes(ne, 8)?,
        checked_bytes(p.profiles.len(), 8)?,
        ne,
        checked_bytes(ne, 8)?,
        checked_bytes(nh, 8)?,
        checked_bytes(ne, 16)?,
        checked_bytes(nh, 16)?,
        std::mem::size_of::<YeeView>(),
        8,
        4,
        checked_bytes(phase_values, 8)?,
        checked_bytes(phase_values, 8)?,
        2 * std::mem::size_of::<ModalView>(),
        4 * std::mem::size_of::<FiniteDeviceView>(),
    ];
    for c in [&p.electric, &p.magnetic] {
        sizes.extend([
            checked_bytes(c.indices.len(), 8)?,
            checked_bytes(c.real.len(), 8)?,
            checked_bytes(c.imag.len(), 8)?,
        ]);
    }
    if !p.receivers.is_empty() {
        let nf = p.frequencies_hz.len();
        sizes.extend([
            checked_bytes(steps, 8)?,
            checked_bytes(
                steps
                    .checked_mul(nf)
                    .ok_or_else(|| invalid("Receiver phase overflow"))?,
                16,
            )?,
            1,
        ]);
        for receiver in &p.receivers {
            if receiver.drive_v.is_some() {
                sizes.push(checked_bytes(steps, 8)?);
            }
            sizes.extend([
                checked_bytes(receiver.indices.len(), 8)?,
                checked_bytes(receiver.g.len(), 8)?,
                40,
                checked_bytes(nf, 48)?,
                checked_bytes(steps, 24)?,
                std::mem::size_of::<StepView>(),
                3 * std::mem::size_of::<FiniteDeviceView>(),
            ]);
        }
    }
    if p.leakage_scale.is_some() {
        sizes.extend([
            checked_bytes(ne, 8)?,
            checked_bytes(ne, 8)?,
            std::mem::size_of::<LeakageView>(),
            std::mem::size_of::<FiniteDeviceView>(),
        ]);
    }
    if let Some(surface) = &p.surface {
        let count = surface.indices.len();
        let nf = p.frequencies_hz.len();
        sizes.extend([
            checked_bytes(count, 8)?,
            count,
            checked_bytes(count, 8)?,
            checked_bytes(
                steps
                    .checked_mul(nf)
                    .ok_or_else(|| invalid("Surface phase overflow"))?,
                32,
            )?,
            checked_bytes(
                count
                    .checked_mul(nf)
                    .ok_or_else(|| invalid("Surface DFT overflow"))?,
                16,
            )?,
            std::mem::size_of::<SurfaceView>(),
            std::mem::size_of::<FiniteDeviceView>(),
        ]);
    }
    sizes.into_iter().try_fold(0usize, |sum, n| {
        sum.checked_add(n.max(1))
            .ok_or_else(|| invalid("Plane-wave total size overflow"))
    })
}

struct PortBuffers {
    id: String,
    resistance: f64,
    state: usize,
    initial: Vec<u8>,
    dft: usize,
    history: usize,
}

/// Raw finite-window DFTs use exp(-i omega t), including dt, on midpoint clocks.
/// Current is positive into the passive reference load (opposite source current).
pub struct ReceivedOutput {
    pub id: String,
    pub reference_ohms: f64,
    pub voltage_dft: Vec<[f64; 2]>,
    pub current_into_load_dft: Vec<[f64; 2]>,
    pub history_vi: Vec<[f64; 2]>,
}

struct Builder<'a> {
    arena: &'a mut KernelArena,
    bytes: usize,
    cap: usize,
}
impl Builder<'_> {
    fn put(&mut self, bytes: &[u8]) -> Result<usize, ApiError> {
        self.charge(bytes.len())?;
        self.arena.upload(bytes)
    }
    fn zero(&mut self, bytes: usize) -> Result<usize, ApiError> {
        self.charge(bytes)?;
        self.arena.allocate_zeroed(bytes)
    }
    fn charge(&mut self, bytes: usize) -> Result<(), ApiError> {
        self.bytes = self
            .bytes
            .checked_add(bytes.max(1))
            .ok_or_else(|| invalid("Plane-wave allocation overflow"))?;
        if self.bytes > self.cap {
            return Err(invalid("Plane-wave device allocation cap exceeded"));
        }
        Ok(())
    }
    fn pointer(&self, id: usize) -> Result<u64, ApiError> {
        self.arena.pointer(id)
    }
    fn modal(
        &mut self,
        c: &ModalCorrections,
        field: usize,
        phase: usize,
        clock: usize,
        modes: usize,
        steps: usize,
    ) -> Result<usize, ApiError> {
        let indices = self.put(&words(&c.indices))?;
        let real = self.put(&f64s(&c.real))?;
        let imag = self.put(&f64s(&c.imag))?;
        self.put(&words(&[
            self.pointer(field)?,
            self.pointer(indices)?,
            self.pointer(real)?,
            self.pointer(imag)?,
            self.pointer(phase)?,
            self.pointer(clock)?,
            modes as u64,
            c.indices.len() as u64,
            steps as u64,
        ]))
    }
}

pub struct CudaPlane {
    arena: KernelArena,
    module: usize,
    graph: usize,
    fields: [usize; 4],
    initial: [Vec<u8>; 2],
    clock: usize,
    finite_flag: usize,
    finite: Vec<(usize, usize)>,
    completed: usize,
    steps: usize,
    bytes: usize,
    failed: bool,
    wall_s: f64,
    gpu_s: f64,
    receivers: Vec<PortBuffers>,
    leakage: Option<usize>,
    leakage_initial: Option<Vec<u8>>,
    surface: Option<usize>,
}
impl CudaPlane {
    pub fn new(
        p: &PreparedTfsf,
        steps: usize,
        ptx: &str,
        device: i32,
        cap: usize,
    ) -> Result<Self, ApiError> {
        let required = allocation_bytes(p, steps)?;
        if required > cap {
            return Err(invalid("Plane-wave complete device payload exceeds cap"));
        }
        let mut arena = KernelArena::create(device)?;
        let setup = (|| {
            let module = arena.load_ptx(ptx)?;
            let mut b = Builder {
                arena: &mut arena,
                bytes: 0,
                cap,
            };
            let layout = b.put(
                &p.layout
                    .v
                    .iter()
                    .flat_map(|x| x.to_ne_bytes())
                    .collect::<Vec<_>>(),
            )?;
            let mut y = vec![b.pointer(layout)?];
            for v in [&p.widths, &p.sh, &p.ie, &p.ca, &p.cb, &p.profiles] {
                let id = b.put(&f64s(v))?;
                y.push(b.pointer(id)?);
            }
            let pec = b.put(&p.pec)?;
            y.push(b.pointer(pec)?);
            let ne = p.layout.count(true);
            let nh = p.layout.count(false);
            let initial = [f64s(&p.initial_e), f64s(&p.initial_h)];
            let e = if initial[0].is_empty() {
                b.zero(8 * ne)?
            } else {
                b.put(&initial[0])?
            };
            let h = if initial[1].is_empty() {
                b.zero(8 * nh)?
            } else {
                b.put(&initial[1])?
            };
            let he = b.zero(16 * ne)?;
            let hh = b.zero(16 * nh)?;
            let fields = [e, h, he, hh];
            for id in fields {
                y.push(b.pointer(id)?);
            }
            y.push(p.dt_s.to_bits());
            if y.len() * 8 != std::mem::size_of::<YeeView>() {
                return Err(invalid("Plane-wave Yee ABI mismatch"));
            }
            let yee = b.put(&words(&y))?;
            let clock = b.zero(8)?;
            let finite_flag = b.zero(4)?;
            let mut finite = Vec::new();
            for (id, n) in [(e, ne), (h, nh), (he, 2 * ne), (hh, 2 * nh)] {
                let view = b.put(&words(&[
                    b.pointer(id)?,
                    n as u64,
                    8,
                    b.pointer(finite_flag)?,
                ]))?;
                finite.push((view, n));
            }
            let mut phases = Vec::with_capacity(2);
            for offset in [0., 0.5] {
                let mut phase = Vec::with_capacity(16 * steps * p.omega_dt.len());
                for step in 0..steps {
                    for &w in &p.omega_dt {
                        let angle = w * (step as f64 + offset);
                        phase.extend_from_slice(&angle.cos().to_ne_bytes());
                        phase.extend_from_slice(&angle.sin().to_ne_bytes());
                    }
                }
                phases.push(b.put(&phase)?);
            }
            let magnetic = b.modal(&p.magnetic, h, phases[0], clock, p.omega_dt.len(), steps)?;
            let electric = b.modal(&p.electric, e, phases[1], clock, p.omega_dt.len(), steps)?;
            let mut receivers = Vec::new();
            let mut receiver_stages = Vec::new();
            if !p.receivers.is_empty() {
                let zero_pulse = b.zero(8 * steps)?;
                let sentinel = b.put(&[])?;
                let nf = p.frequencies_hz.len();
                let mut phases = Vec::with_capacity(16 * steps * nf);
                for n in 0..steps {
                    for &f in &p.frequencies_hz {
                        let angle = -std::f64::consts::TAU * f * ((n as f64 + 0.5) * p.dt_s);
                        phases.extend_from_slice(&(angle.cos() * p.dt_s).to_ne_bytes());
                        phases.extend_from_slice(&(angle.sin() * p.dt_s).to_ne_bytes());
                    }
                }
                let phase = b.put(&phases)?;
                for receiver in &p.receivers {
                    let indices = b.put(&words(
                        &receiver
                            .indices
                            .iter()
                            .map(|&i| i as u64)
                            .collect::<Vec<_>>(),
                    ))?;
                    let g = b.put(&f64s(&receiver.g))?;
                    let pulse_buffer = match &receiver.drive_v {
                        Some(v) => b.put(&f64s(v))?,
                        None => zero_pulse,
                    };
                    let initial_voltage = receiver
                        .indices
                        .iter()
                        .zip(&receiver.g)
                        .map(|(&i, g)| g * p.initial_e.get(i).copied().unwrap_or(0.))
                        .sum::<f64>();
                    let initial = f64s(&[initial_voltage, 0., 0., 0., 0.]);
                    let state = b.put(&initial)?;
                    let dft = b.zero(48 * nf)?;
                    let history = b.zero(24 * steps)?;
                    let view = [
                        b.pointer(yee)?,
                        b.pointer(indices)?,
                        b.pointer(g)?,
                        receiver.indices.len() as u64,
                        b.pointer(pulse_buffer)?,
                        steps as u64,
                        receiver.resistance_ohm.to_bits(),
                        b.pointer(state)?,
                        nf as u64,
                        b.pointer(phase)?,
                        b.pointer(phase)?,
                        b.pointer(phase)?,
                        b.pointer(dft)?,
                        b.pointer(history)?,
                        0,
                        b.pointer(sentinel)?,
                        b.pointer(sentinel)?,
                        b.pointer(sentinel)?,
                        b.pointer(sentinel)?,
                        b.pointer(sentinel)?,
                        b.pointer(sentinel)?,
                    ];
                    if view.len() * 8 != std::mem::size_of::<StepView>() {
                        return Err(invalid("Plane-wave receiver ABI mismatch"));
                    }
                    let descriptor = b.put(&words(&view))?;
                    receiver_stages.push(descriptor);
                    for (id, count) in [(state, 5), (dft, 6 * nf), (history, 3 * steps)] {
                        let descriptor = b.put(&words(&[
                            b.pointer(id)?,
                            count as u64,
                            8,
                            b.pointer(finite_flag)?,
                        ]))?;
                        finite.push((descriptor, count));
                    }
                    receivers.push(PortBuffers {
                        id: receiver.id.clone(),
                        resistance: receiver.resistance_ohm,
                        state,
                        initial,
                        dft,
                        history,
                    });
                }
            }
            let mut leakage = None;
            let mut leakage_initial = None;
            let mut leakage_stage = None;
            if let Some(scales) = &p.leakage_scale {
                let scale = b.put(&f64s(scales))?;
                let initial = f64s(
                    &p.initial_e
                        .iter()
                        .zip(scales)
                        .map(|(&e, &s)| (e * s).abs())
                        .collect::<Vec<_>>(),
                );
                let peak = if initial.is_empty() {
                    b.zero(8 * ne)?
                } else {
                    b.put(&initial)?
                };
                leakage_stage = Some(b.put(&words(&[
                    b.pointer(e)?,
                    b.pointer(scale)?,
                    b.pointer(peak)?,
                    ne as u64,
                ]))?);
                let finite_view = b.put(&words(&[
                    b.pointer(peak)?,
                    ne as u64,
                    8,
                    b.pointer(finite_flag)?,
                ]))?;
                finite.push((finite_view, ne));
                leakage = Some(peak);
                leakage_initial = Some(initial);
            }
            let mut surface = None;
            let mut surface_stage = None;
            if let Some(support) = &p.surface {
                let count = support.indices.len();
                let nf = p.frequencies_hz.len();
                let indices = b.put(&words(
                    &support
                        .indices
                        .iter()
                        .map(|&i| i as u64)
                        .collect::<Vec<_>>(),
                ))?;
                let is_magnetic = b.put(
                    &support
                        .magnetic
                        .iter()
                        .map(|&m| u8::from(m))
                        .collect::<Vec<_>>(),
                )?;
                let scales = b.put(&f64s(&support.scales))?;
                let mut phases = Vec::with_capacity(2);
                for offset in [1., 0.5] {
                    let mut phase = Vec::with_capacity(16 * steps * nf);
                    for step in 0..steps {
                        for &frequency in &p.frequencies_hz {
                            let angle = -std::f64::consts::TAU
                                * frequency
                                * p.dt_s
                                * (step as f64 + offset);
                            phase.extend_from_slice(&(angle.cos() * p.dt_s).to_ne_bytes());
                            phase.extend_from_slice(&(angle.sin() * p.dt_s).to_ne_bytes());
                        }
                    }
                    phases.push(b.put(&phase)?);
                }
                let dft = b.zero(16 * count * nf)?;
                let descriptor = [
                    b.pointer(e)?,
                    b.pointer(h)?,
                    b.pointer(indices)?,
                    b.pointer(is_magnetic)?,
                    b.pointer(scales)?,
                    b.pointer(phases[0])?,
                    b.pointer(phases[1])?,
                    b.pointer(clock)?,
                    b.pointer(dft)?,
                    count as u64,
                    nf as u64,
                    steps as u64,
                ];
                if descriptor.len() * 8 != std::mem::size_of::<SurfaceView>() {
                    return Err(invalid("Plane-wave surface ABI mismatch"));
                }
                surface_stage = Some((b.put(&words(&descriptor))?, count * nf));
                let finite_view = b.put(&words(&[
                    b.pointer(dft)?,
                    (2 * count * nf) as u64,
                    8,
                    b.pointer(finite_flag)?,
                ]))?;
                finite.push((finite_view, 2 * count * nf));
                surface = Some(dft);
            }
            let bytes = b.bytes;
            b.arena.begin_capture()?;
            // SAFETY: The preparation and ABI admission above bind complete
            // arrays. Unique sparse rows own their writes after each Yee stage.
            unsafe {
                b.arena.launch_descriptor(module, "harp_f64_h", yee, nh)?;
                if !p.magnetic.indices.is_empty() {
                    b.arena.launch_descriptor(
                        module,
                        "harp_plane_modal",
                        magnetic,
                        p.magnetic.indices.len(),
                    )?;
                }
                b.arena.launch_descriptor(module, "harp_f64_e", yee, ne)?;
                if !p.electric.indices.is_empty() {
                    b.arena.launch_descriptor(
                        module,
                        "harp_plane_modal",
                        electric,
                        p.electric.indices.len(),
                    )?;
                }
                for &descriptor in &receiver_stages {
                    b.arena
                        .launch_descriptor(module, "harp_f64_port", descriptor, 1)?;
                    b.arena.launch_descriptor(
                        module,
                        "harp_f64_observe",
                        descriptor,
                        p.frequencies_hz.len().max(3),
                    )?;
                }
                if let Some(descriptor) = leakage_stage {
                    b.arena
                        .launch_descriptor(module, "harp_plane_leakage", descriptor, ne)?;
                }
                if let Some((descriptor, count)) = surface_stage {
                    b.arena
                        .launch_descriptor(module, "harp_plane_surface", descriptor, count)?;
                }
                b.arena
                    .launch_descriptor(module, "harp_plane_clock", electric, 1)?;
            }
            let graph = b.arena.end_capture()?;
            Ok((
                module,
                graph,
                fields,
                initial,
                clock,
                finite_flag,
                finite,
                bytes,
                receivers,
                leakage,
                leakage_initial,
                surface,
            ))
        })();
        let (
            module,
            graph,
            fields,
            initial,
            clock,
            finite_flag,
            finite,
            bytes,
            receivers,
            leakage,
            leakage_initial,
            surface,
        ) = match setup {
            Ok(v) => v,
            Err(e) => {
                return match arena.close() {
                    Ok(()) => Err(e),
                    Err(cleanup) => Err(ApiError::new(
                        ErrorCode::CleanupFailed,
                        format!("Plane-wave setup {e:?}; cleanup {cleanup:?}"),
                    )),
                };
            }
        };
        Ok(Self {
            arena,
            module,
            graph,
            fields,
            initial,
            clock,
            finite_flag,
            finite,
            completed: 0,
            steps,
            bytes,
            failed: false,
            wall_s: 0.,
            gpu_s: 0.,
            receivers,
            leakage,
            leakage_initial,
            surface,
        })
    }
    pub fn allocated_bytes(&self) -> usize {
        self.bytes
    }
    pub fn completed_steps(&self) -> usize {
        self.completed
    }
    pub fn timings_s(&self) -> (f64, f64) {
        (self.wall_s, self.gpu_s)
    }
    pub fn advance(
        &mut self,
        count: usize,
        mut cancel: impl FnMut() -> bool,
    ) -> Result<usize, ApiError> {
        if self.failed || count > self.steps.saturating_sub(self.completed) {
            return Err(invalid("Plane-wave trajectory clock is invalid"));
        }
        let start = Instant::now();
        let before = self.completed;
        let outcome = (|| {
            self.arena.begin_timing()?;
            for _ in 0..count {
                if cancel() {
                    break;
                }
                self.arena.replay(self.graph)?;
                self.completed += 1;
                if self.completed.is_multiple_of(64) {
                    self.arena.synchronize()?;
                }
            }
            self.arena.synchronize()?;
            self.gpu_s += self.arena.finish_timing()?;
            self.verify_finite()?;
            Ok(self.completed - before)
        })();
        self.wall_s += start.elapsed().as_secs_f64();
        if outcome.is_err() {
            self.failed = true;
        }
        outcome
    }
    pub fn verify_finite(&self) -> Result<(), ApiError> {
        self.arena.zero(self.finite_flag)?;
        for &(descriptor, count) in &self.finite {
            // SAFETY: Host-built descriptors cover only owned FP64 allocations.
            unsafe {
                self.arena
                    .launch_descriptor(self.module, "harp_rust_finite", descriptor, count)?;
            }
        }
        self.arena.synchronize()?;
        if self.arena.read(self.finite_flag)? != [0; 4] {
            return Err(invalid("Plane-wave GPU state is nonfinite"));
        }
        Ok(())
    }
    pub fn fields(&self) -> Result<(Vec<f64>, Vec<f64>), ApiError> {
        if self.failed {
            return Err(invalid("Plane-wave GPU owner is poisoned"));
        }
        self.verify_finite()?;
        Ok((
            decode(self.arena.read(self.fields[0])?),
            decode(self.arena.read(self.fields[1])?),
        ))
    }
    pub fn received(&self) -> Result<Vec<ReceivedOutput>, ApiError> {
        if self.failed {
            return Err(invalid("Plane-wave GPU owner is poisoned"));
        }
        self.verify_finite()?;
        self.receivers
            .iter()
            .map(|receiver| {
                let dft = decode(self.arena.read(receiver.dft)?);
                let history = decode(self.arena.read(receiver.history)?);
                Ok(ReceivedOutput {
                    id: receiver.id.clone(),
                    reference_ohms: receiver.resistance,
                    voltage_dft: dft.chunks_exact(6).map(|row| [row[0], row[1]]).collect(),
                    current_into_load_dft: dft
                        .chunks_exact(6)
                        .map(|row| [-row[2], -row[3]])
                        .collect(),
                    history_vi: history
                        .chunks_exact(3)
                        .take(self.completed)
                        .map(|row| [row[0], -row[1]])
                        .collect(),
                })
            })
            .collect()
    }
    /// Largest monitored scattered electric component in SI V/m over t=0 and
    /// every completed electric half-step. Diagnostic is absent unless bound.
    pub fn leakage_peak(&self) -> Result<Option<f64>, ApiError> {
        if self.failed {
            return Err(invalid("Plane-wave GPU owner is poisoned"));
        }
        self.verify_finite()?;
        self.leakage
            .map(|id| {
                self.arena
                    .read(id)
                    .map(|v| decode(v).into_iter().fold(0., f64::max))
            })
            .transpose()
    }
    /// Raw dt-weighted DFTs, support-major then frequency, at native E/H clocks.
    pub fn surface_dft(&self) -> Result<Option<Vec<metaclaw_harp::observe::Complex64>>, ApiError> {
        if self.failed {
            return Err(invalid("Plane-wave GPU owner is poisoned"));
        }
        self.verify_finite()?;
        self.surface
            .map(|id| {
                self.arena.read(id).map(|v| {
                    decode(v)
                        .chunks_exact(2)
                        .map(|z| metaclaw_harp::observe::Complex64 { re: z[0], im: z[1] })
                        .collect()
                })
            })
            .transpose()
    }
    pub fn reset(&mut self) -> Result<(), ApiError> {
        self.arena.synchronize()?;
        if self.initial[0].is_empty() {
            self.arena.zero(self.fields[0])?;
        } else {
            self.arena.write(self.fields[0], &self.initial[0])?;
        }
        if self.initial[1].is_empty() {
            self.arena.zero(self.fields[1])?;
        } else {
            self.arena.write(self.fields[1], &self.initial[1])?;
        }
        self.arena.zero(self.fields[2])?;
        self.arena.zero(self.fields[3])?;
        self.arena.zero(self.clock)?;
        for receiver in &self.receivers {
            self.arena.write(receiver.state, &receiver.initial)?;
            self.arena.zero(receiver.dft)?;
            self.arena.zero(receiver.history)?;
        }
        if let (Some(id), Some(initial)) = (self.leakage, &self.leakage_initial) {
            if initial.is_empty() {
                self.arena.zero(id)?;
            } else {
                self.arena.write(id, initial)?;
            }
        }
        if let Some(id) = self.surface {
            self.arena.zero(id)?;
        }
        self.arena.synchronize()?;
        self.completed = 0;
        self.failed = false;
        self.wall_s = 0.;
        self.gpu_s = 0.;
        Ok(())
    }
    pub fn close(self) -> Result<(), ApiError> {
        self.arena.close()
    }
}
