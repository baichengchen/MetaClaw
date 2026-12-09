//! Broadband antenna wave-port execution on the resident FP64 Yee kernels.
use crate::{
    driver::KernelArena,
    wave_port_device::{FieldBuffer, ModalDevice, Precision, Upload, decode},
};
use metaclaw_contracts::ApiError;
use metaclaw_harp::{
    network::Complex64 as C,
    physical::PhysicalMesh,
    wave_port::{
        broadband::{BroadbandSource, ChannelKind, RecordPlan},
        cpu::conduction,
        observe::ModalAmplitude,
        post,
        scene::WaveScenePlan,
    },
};
use serde_json::{Value, json};
use std::{
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};

type Result<T> = std::result::Result<T, String>;
fn fail(e: impl std::fmt::Display) -> String {
    e.to_string()
}
fn interrupted(cancel: &AtomicBool, deadline: Instant) -> bool {
    cancel.load(Ordering::Acquire) || Instant::now() >= deadline
}

struct Gpu {
    arena: KernelArena,
    modal: ModalDevice,
    graphs: Vec<usize>,
    fields: [usize; 4],
    steps: usize,
    allocated: usize,
}
impl Gpu {
    #[allow(clippy::too_many_arguments)]
    fn bind(
        mesh: &PhysicalMesh,
        dt: f64,
        profiles: &[f64],
        sources: &[BroadbandSource],
        record: &RecordPlan,
        ptx: &str,
        device: i32,
        cap: usize,
    ) -> Result<Self> {
        for required in [
            "harp_wave_record64",
            "harp_wave_inject64",
            "harp_wave_clock",
            "harp_f64_e",
            "harp_f64_h",
        ] {
            if !ptx.contains(required) {
                return Err(format!("Wave scene PTX image is missing {required}."));
            }
        }
        let steps = sources
            .first()
            .ok_or("Wave solve has no excitations.")?
            .aux
            .vinc
            .len();
        if sources.iter().any(|s| s.aux.dt.to_bits() != dt.to_bits()) {
            return Err("Wave auxiliary and Yee clocks differ.".into());
        }
        let ne = mesh.layout.count(true);
        let nh = mesh.layout.count(false);
        let mut arena = KernelArena::create(device).map_err(fail)?;
        let setup = (|| -> std::result::Result<_, ApiError> {
            let module = arena.load_ptx(ptx)?;
            let mut load = Upload {
                arena: &mut arena,
                used: 0,
                cap,
            };
            let lc: Vec<_> = mesh.layout.v.iter().flat_map(|x| x.to_le_bytes()).collect();
            let layout = load.bytes(&lc)?;
            let width = load.doubles(&mesh.widths)?;
            let sh = load.doubles(&mesh.sh)?;
            let ie = load.doubles(&mesh.ie)?;
            let (ca, cb) = conduction(mesh, dt);
            let ca = load.doubles(&ca)?;
            let cb = load.doubles(&cb)?;
            let profile = load.doubles(profiles)?;
            let pec = load.bytes(&mesh.pec)?;
            let e = load.zero(8 * ne)?;
            let h = load.zero(8 * nh)?;
            let he = load.zero(16 * ne)?;
            let hh = load.zero(16 * nh)?;
            let mut words = [layout, width, sh, ie, ca, cb, profile, pec, e, h, he, hh]
                .map(|id| load.pointer(id))
                .into_iter()
                .collect::<std::result::Result<Vec<_>, _>>()?;
            words.push(dt.to_bits());
            let yee = load.words(words)?;
            // SAFETY: allocation lengths and native descriptor order are
            // checked here. Only reviewed wave/FP64 kernels are captured.
            let modal = unsafe {
                ModalDevice::bind(
                    &mut load,
                    module,
                    Precision::Float64,
                    FieldBuffer {
                        allocation: e,
                        elements: ne,
                    },
                    FieldBuffer {
                        allocation: h,
                        elements: nh,
                    },
                    record,
                    sources,
                    steps,
                )?
            };
            let allocated = load.used;
            let mut graphs = Vec::new();
            for source in 0..sources.len() {
                arena.begin_capture()?;
                // SAFETY: Same YeeView ABI as the production FP64 owner.
                unsafe {
                    arena.launch_descriptor(module, "harp_f64_h", yee, nh)?;
                }
                modal.inject_magnetic(&arena, source)?;
                // SAFETY: H update and sparse H source precede this E stage.
                unsafe {
                    arena.launch_descriptor(module, "harp_f64_e", yee, ne)?;
                }
                modal.inject_electric(&arena, source)?;
                modal.record(&arena)?;
                modal.clock(&arena)?;
                graphs.push(arena.end_capture()?);
            }
            Ok((modal, graphs, [e, h, he, hh], allocated))
        })();
        match setup {
            Ok((modal, graphs, fields, allocated)) => Ok(Self {
                arena,
                modal,
                graphs,
                fields,
                steps,
                allocated,
            }),
            Err(err) => match arena.close() {
                Ok(()) => Err(err.to_string()),
                Err(close) => Err(format!(
                    "Wave CUDA explicit cleanup failed: {close}; setup: {err}"
                )),
            },
        }
    }

    fn excitation(
        &self,
        index: usize,
        cancel: &AtomicBool,
        deadline: Instant,
        mut on_fence: impl FnMut(usize),
    ) -> Result<(Vec<f64>, f64)> {
        if interrupted(cancel, deadline) {
            return Err("Wave scene was cancelled or exceeded its aggregate deadline.".into());
        }
        for &id in &self.fields {
            self.arena.zero(id).map_err(fail)?;
        }
        self.modal.reset(&self.arena).map_err(fail)?;
        self.arena.synchronize().map_err(fail)?;
        let started = Instant::now();
        for step in 0..self.steps {
            self.arena.replay(self.graphs[index]).map_err(fail)?;
            if step % 256 == 255 {
                self.arena.synchronize().map_err(fail)?;
                on_fence(step + 1);
                if interrupted(cancel, deadline) {
                    return Err(
                        "Wave scene was cancelled or exceeded its aggregate deadline.".into(),
                    );
                }
            }
        }
        self.arena.synchronize().map_err(fail)?;
        on_fence(self.steps);
        let elapsed = started.elapsed().as_secs_f64();
        Ok((
            self.modal.read(&self.arena, self.steps).map_err(fail)?,
            elapsed,
        ))
    }

    fn close<T>(self, result: Result<T>) -> Result<T> {
        match self.arena.close() {
            Ok(()) => result,
            Err(close) => Err(format!(
                "Wave CUDA explicit cleanup failed: {close}; operation: {}",
                result.err().unwrap_or_default()
            )),
        }
    }
}

pub struct RunOutput {
    pub result: Value,
    pub scattering: Vec<C>,
    pub channels: Vec<String>,
    pub frequencies_hz: Vec<f64>,
}

pub fn run(plan: &WaveScenePlan, ptx: &str, device: i32, cancel: &AtomicBool) -> Result<RunOutput> {
    let deadline = Instant::now()
        .checked_add(Duration::from_secs_f64(plan.seconds))
        .ok_or("Wave deadline overflow.")?;
    run_until(
        plan,
        ptx,
        device,
        cancel,
        deadline,
        plan.device_cap_bytes,
        &mut 0,
    )
}

pub fn run_until(
    plan: &WaveScenePlan,
    ptx: &str,
    device: i32,
    cancel: &AtomicBool,
    deadline: Instant,
    device_cap: usize,
    completed_steps: &mut usize,
) -> Result<RunOutput> {
    let now = Instant::now();
    if interrupted(cancel, deadline) {
        return Err("Wave scene was cancelled or exceeded its aggregate deadline.".into());
    }
    let gpu = Gpu::bind(
        &plan.mesh,
        plan.dt_s,
        &plan.profiles,
        &plan.sources,
        &plan.record,
        ptx,
        device,
        device_cap,
    )?;
    let completed = (|| -> Result<RunOutput> {
        let nf = plan.frequencies_hz.len();
        let count = plan.sources.len();
        let cells = plan
            .mesh
            .axes
            .iter()
            .map(|a| a.len() - 1)
            .product::<usize>();
        let channels: Vec<String> = plan
            .modal_metadata
            .iter()
            .map(|m| {
                format!(
                    "{}:{}",
                    m["port"].as_str().unwrap_or(""),
                    m["label"].as_str().unwrap_or("")
                )
            })
            .collect();
        let mut fitted = vec![vec![Vec::<ModalAmplitude>::new(); count]; nf];
        let mut receipts = Vec::new();
        let mut probes = Vec::new();
        let mut line_data = Vec::new();
        let mut total_propagation_s = 0.;
        for (x, src) in plan.sources.iter().enumerate() {
            let (record, propagation_s) = gpu.excitation(x, cancel, deadline, |steps| {
                *completed_steps = x * plan.steps + steps;
            })?;
            total_propagation_s += propagation_s;
            let ratio = post::settle_ratio(&record, plan.record.channels.len())?;
            eprintln!(
                "Wave excitation {x}: settled_ratio={ratio:.17e}, propagation_s={propagation_s:.6}"
            );
            if ratio > plan.settle_relative {
                return Err(post::SETTLE_REFUSAL.into());
            }
            let data = post::transform(&plan.record, &record, &plan.frequencies_hz, plan.dt_s)?;
            let mut leak_db = Vec::new();
            let mut beta_series = Vec::new();
            let mut zc_series = Vec::new();
            for f in 0..nf {
                let mut source_incident = 0.;
                let mut backward_leak = 0.;
                let mut beta_samples = Vec::new();
                for (j, channel) in plan.record.channels.iter().enumerate() {
                    let value = data[j * nf + f];
                    let mode = &plan.modes[channel.port][f][channel.mode];
                    let owner = &plan.ports[channel.port];
                    match channel.kind {
                        ChannelKind::Mode => {
                            let split = post::split(value);
                            if channel.port == src.port && channel.mode == src.mode {
                                source_incident = split.forward.norm();
                            }
                            let shifted =
                                split.shifted(C::new(0., 1.) * mode.beta_per_m, owner.deembed_m)?;
                            fitted[f][x].push(shifted);
                        }
                        ChannelKind::Leak
                            if channel.port == src.port && channel.mode == src.mode =>
                        {
                            backward_leak = post::split(value).backward.norm();
                        }
                        ChannelKind::Beta
                            if channel.port == src.port && channel.mode == src.mode =>
                        {
                            beta_samples.push(value[0]);
                        }
                        ChannelKind::Line if channel.port == src.port => {
                            let correction = 2. * (0.5 * src.aux.delta * mode.beta_per_m.re).cos();
                            let z = correction * value[0] / value[1];
                            if !z.re.is_finite() || !z.im.is_finite() {
                                return Err(
                                    "Wave line impedance has no finite current reference.".into()
                                );
                            }
                            zc_series.push(z);
                        }
                        _ => {}
                    }
                }
                if source_incident <= f64::MIN_POSITIVE {
                    return Err("Wave excitation has no positive incident spectrum.".into());
                }
                leak_db.push(20. * (backward_leak / source_incident).max(1e-300).log10());
                if !beta_samples.is_empty() {
                    beta_series.push(post::probe_beta(&beta_samples, src.aux.delta)?);
                }
            }
            if !beta_series.is_empty() {
                probes.push(json!({"port":plan.ports[src.port].id,"mode":src.mode,"beta_measured":beta_series}));
            }
            if !zc_series.is_empty() {
                line_data.push(json!({"port":plan.ports[src.port].id,"zc_3d_re":zc_series.iter().map(|z|z.re).collect::<Vec<_>>(),"zc_3d_im":zc_series.iter().map(|z|z.im).collect::<Vec<_>>() }));
            }
            let injection_terms = src.e.len() + src.h.len();
            let record_terms = plan.record.e_indices.len() + plan.record.h_indices.len();
            let record_channels = plan.record.channels.len();
            receipts.push(json!({"excitation":channels[x],"steps":plan.steps,"settled_ratio":ratio,"backward_leak_db":leak_db,"propagation_s":propagation_s,"cell_steps_per_s":(cells*plan.steps) as f64/propagation_s,"cost":{"source_terms":injection_terms,"record_terms":record_terms,"record_channels":record_channels,"nominal_bytes_per_step":32*injection_terms+24*record_terms+48*record_channels,"flops_per_step":2*(injection_terms+record_terms)}}));
        }
        let mut flat = Vec::new();
        let mut s_re = Vec::new();
        let mut s_im = Vec::new();
        for f in fitted {
            let s = post::solve_scattering(&f)?;
            s_re.push(
                (0..count)
                    .map(|r| (0..count).map(|c| s[(r, c)].re).collect::<Vec<_>>())
                    .collect::<Vec<_>>(),
            );
            s_im.push(
                (0..count)
                    .map(|r| (0..count).map(|c| s[(r, c)].im).collect::<Vec<_>>())
                    .collect::<Vec<_>>(),
            );
            for r in 0..count {
                for c in 0..count {
                    flat.push(s[(r, c)]);
                }
            }
        }
        let result = json!({"schema":"metaclaw.harp-wave-scene-result/1","status":"completed","device":"cuda","precision":"float64","channels":channels,"frequencies_hz":plan.frequencies_hz,"dt_s":plan.dt_s,"s_re":s_re,"s_im":s_im,"modes":plan.modal_metadata,"beta_probe":probes,"line_observer":line_data,"forwards":receipts,"completed_steps_total":count*plan.steps,"propagation_s":total_propagation_s,"elapsed_s":now.elapsed().as_secs_f64(),"allocated_bytes":gpu.allocated,"evidence_layer":"native_execution","gpu_cleanup_verified":true});
        Ok(RunOutput {
            result,
            scattering: flat,
            channels,
            frequencies_hz: plan.frequencies_hz.clone(),
        })
    })();
    gpu.close(completed)
}

/// Small diagnostic capture for the device-versus-CPU arithmetic check.
#[allow(clippy::too_many_arguments)]
pub fn arithmetic(
    mesh: &PhysicalMesh,
    src: &BroadbandSource,
    record: &RecordPlan,
    profiles: &[f64],
    ptx: &str,
) -> Result<(f64, f64, bool)> {
    let cpu = metaclaw_harp::wave_port::cpu::run(mesh, src.aux.dt, profiles, src, record)?;
    let gpu = Gpu::bind(
        mesh,
        src.aux.dt,
        profiles,
        std::slice::from_ref(src),
        record,
        ptx,
        0,
        64 * 1024 * 1024,
    )?;
    let result = (|| -> Result<_> {
        let no_cancel = AtomicBool::new(false);
        let end = Instant::now() + Duration::from_secs(120);
        let first = gpu.excitation(0, &no_cancel, end, |_| {})?.0;
        let e = decode(gpu.arena.read(gpu.fields[0]).map_err(fail)?).map_err(fail)?;
        let h = decode(gpu.arena.read(gpu.fields[1]).map_err(fail)?).map_err(fail)?;
        let second = gpu.excitation(0, &no_cancel, end, |_| {})?.0;
        let second_e = decode(gpu.arena.read(gpu.fields[0]).map_err(fail)?).map_err(fail)?;
        let second_h = decode(gpu.arena.read(gpu.fields[1]).map_err(fail)?).map_err(fail)?;
        let err = |a: &[f64], b: &[f64]| {
            let scale = b.iter().map(|v| v.abs()).fold(f64::MIN_POSITIVE, f64::max);
            a.iter()
                .zip(b)
                .map(|(a, b)| (a - b).abs() / scale)
                .fold(0., f64::max)
        };
        let equal = |a: &[f64], b: &[f64]| {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits())
        };
        Ok((
            err(&e, &cpu.electric).max(err(&h, &cpu.magnetic)),
            err(&first, &cpu.record),
            equal(&first, &second) && equal(&e, &second_e) && equal(&h, &second_h),
        ))
    })();
    gpu.close(result)
}

/// Compare the FP32 source and projection arithmetic on explicitly given field arrays.
pub fn arithmetic_fp32(ptx: &str, model: &BroadbandSource) -> Result<f64> {
    use metaclaw_harp::wave_port::broadband::Channel;
    let steps = 128;
    let mut src = model.clone();
    src.e = vec![(0, 0.125), (2, -0.875)];
    src.h = vec![(1, 0.5), (2, 0.0625)];
    src.aux.vinc = (0..steps).map(|j| (0.2 * j as f64).sin()).collect();
    src.aux.iinc = (0..steps).map(|j| (0.31 * j as f64).cos()).collect();
    let mut plan = RecordPlan::default();
    plan.push(
        Channel {
            kind: ChannelKind::Mode,
            port: 0,
            mode: 0,
            plane: 0,
        },
        &[(0, 0.83), (2, -1.3)],
        &[(1, 0.67), (2, 1.2)],
    );
    let mut arena = KernelArena::create(0).map_err(fail)?;
    let attempt = (|| -> Result<f64> {
        let module = arena.load_ptx(ptx).map_err(fail)?;
        let mut u = Upload {
            arena: &mut arena,
            used: 0,
            cap: 16 * 1024 * 1024,
        };
        let e = u.zero(12).map_err(fail)?;
        let h = u.zero(12).map_err(fail)?;
        // SAFETY: Three independent FP32 cells per field and 128 ordered
        // steps, with reviewed FP32 injection and record kernels.
        let device = unsafe {
            ModalDevice::bind(
                &mut u,
                module,
                Precision::Float32,
                FieldBuffer {
                    allocation: e,
                    elements: 3,
                },
                FieldBuffer {
                    allocation: h,
                    elements: 3,
                },
                &plan,
                std::slice::from_ref(&src),
                steps,
            )
        }
        .map_err(fail)?;
        arena.begin_capture().map_err(fail)?;
        device.inject_magnetic(&arena, 0).map_err(fail)?;
        device.inject_electric(&arena, 0).map_err(fail)?;
        device.record(&arena).map_err(fail)?;
        device.clock(&arena).map_err(fail)?;
        let graph = arena.end_capture().map_err(fail)?;
        let (mut ef, mut hf) = ([0f64; 3], [0f64; 3]);
        let mut expected = vec![0.; steps * 2];
        for j in 0..steps {
            arena.replay(graph).map_err(fail)?;
            for &(i, w) in &src.h {
                let q = &mut hf[i as usize];
                *q = (*q + w * src.aux.vinc[j]) as f32 as f64;
            }
            for &(i, w) in &src.e {
                let q = &mut ef[i as usize];
                *q = (*q + w * src.aux.iinc[j]) as f32 as f64;
            }
            plan.record(&ef, &hf, &mut expected[2 * j..2 * j + 2]);
        }
        arena.synchronize().map_err(fail)?;
        let actual = device.read(&arena, steps).map_err(fail)?;
        let scale = expected
            .iter()
            .map(|x| x.abs())
            .fold(f64::MIN_POSITIVE, f64::max);
        Ok(actual
            .iter()
            .zip(expected)
            .map(|(a, b)| (a - b).abs() / scale)
            .fold(0., f64::max))
    })();
    match arena.close() {
        Ok(()) => attempt,
        Err(e) => Err(format!("Wave CUDA explicit cleanup failed: {e}")),
    }
}
