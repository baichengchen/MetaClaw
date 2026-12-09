//! Worker-owned CUDA implementation; include from an executable, not the safe
//! HARP library. The canonical FP64 Yee kernels are reused unchanged.
use metaclaw_cuda_driver::driver::KernelArena;
use metaclaw_harp::{
    eigenmode::cuda::{self, Config, Drive, Executor, Output},
    observe::Complex64,
};
use serde_json::{Value, json};
use std::time::{Duration, Instant};

const YEE: &str = include_str!("../../../metaclaw-cuda-driver/assets/harp_fp64_sm86.ptx");
const OBSERVE: &str = include_str!("kernels.ptx");
const RESERVE: usize = 1024 * 1024 * 1024;
const BATCH: usize = 64;

fn err(e: impl core::fmt::Debug) -> String {
    format!("Eigenmode CUDA operation failed: {e:?}.")
}
fn words(v: &[u64]) -> Vec<u8> {
    v.iter().flat_map(|v| v.to_ne_bytes()).collect()
}
fn doubles(v: &[f64]) -> Vec<u8> {
    v.iter().flat_map(|v| v.to_ne_bytes()).collect()
}
fn values(v: Vec<u8>) -> Result<Vec<f64>, String> {
    if v.len() % 8 != 0 {
        return Err("Invalid eigenmode CUDA readback length.".into());
    }
    let out = v
        .chunks_exact(8)
        .map(|x| f64::from_ne_bytes(x.try_into().unwrap()))
        .collect::<Vec<_>>();
    if out.iter().any(|v| !v.is_finite()) {
        return Err("Nonfinite eigenmode CUDA output.".into());
    }
    Ok(out)
}
fn complex(v: Vec<u8>) -> Result<Vec<Complex64>, String> {
    Ok(values(v)?
        .chunks_exact(2)
        .map(|z| Complex64 { re: z[0], im: z[1] })
        .collect())
}

struct Builder<'a> {
    arena: &'a mut KernelArena,
    used: usize,
    cap: usize,
}
impl Builder<'_> {
    fn put(&mut self, bytes: &[u8]) -> Result<usize, String> {
        self.admit(bytes.len())?;
        self.arena.upload(bytes).map_err(err)
    }
    fn zero(&mut self, n: usize) -> Result<usize, String> {
        self.admit(n)?;
        self.arena.allocate_zeroed(n).map_err(err)
    }
    fn admit(&mut self, n: usize) -> Result<(), String> {
        self.used = self
            .used
            .checked_add(n)
            .ok_or("Eigenmode CUDA allocation overflows.")?;
        if self.used > self.cap {
            return Err("Eigenmode CUDA allocation exceeds the memory budget.".into());
        }
        Ok(())
    }
    fn pointer(&self, id: usize) -> Result<u64, String> {
        self.arena.pointer(id).map_err(err)
    }
    fn descriptor(&mut self, v: &[u64]) -> Result<usize, String> {
        self.put(&words(v))
    }
}

pub fn register() -> Result<(), String> {
    cuda::register_factory(create)
}

struct Owner {
    arena: Option<KernelArena>,
    graphs: [[usize; 2]; 2],
    reset: Vec<usize>,
    pulse: usize,
    weights: usize,
    phases: usize,
    dft_descriptor: usize,
    dft_words: Vec<u64>,
    history: usize,
    edft: usize,
    hdft: usize,
    clock: usize,
    finite_flag: usize,
    finite: Vec<(usize, usize)>,
    yee_module: usize,
    steps: usize,
    stride: usize,
    probes: usize,
    sources: usize,
    dt: f64,
    cells: usize,
    payload: usize,
    device_name: String,
    closed: Option<Value>,
    poisoned: bool,
}

fn create(c: Config<'_>) -> Result<Box<dyn Executor>, String> {
    cuda::validate(&c)?;
    let (ne, nh) = (c.layout.count(true), c.layout.count(false));
    let rows = c.steps.div_ceil(c.sample_stride);
    let estimate = (|| {
        65usize
            .checked_mul(ne)?
            .checked_add(48usize.checked_mul(nh)?)?
            .checked_add(c.steps.checked_mul(40)?)?
            .checked_add(rows.checked_mul(c.probe_indices.len())?.checked_mul(8)?)?
            .checked_add(
                (c.source_indices
                    .len()
                    .checked_mul(2)?
                    .checked_add(c.probe_indices.len())?)
                .checked_mul(8)?,
            )?
            .checked_add(
                c.coefficients
                    .widths
                    .len()
                    .checked_add(c.coefficients.profiles.len())?
                    .checked_mul(8)?,
            )?
            .checked_add(16384)?
            .checked_add(RESERVE)
    })()
    .ok_or("Eigenmode CUDA allocation estimate overflows.")?;
    if estimate > c.memory_limit_bytes {
        return Err(format!(
            "Eigenmode CUDA requires at most {estimate} bytes including its context reserve."
        ));
    }
    let ordinal = i32::try_from(c.device).map_err(|_| "Invalid eigenmode CUDA ordinal.")?;
    let mut arena = KernelArena::create(ordinal).map_err(err)?;
    let setup: Result<_, String> = (|| {
        let resource = arena.resource_snapshot().map_err(err)?;
        resource
            .admit_allocation(estimate, c.memory_limit_bytes, 0)
            .map_err(err)?;
        let device_name = resource.device_name;
        let ym = arena.load_ptx(YEE).map_err(err)?;
        let om = arena.load_ptx(OBSERVE).map_err(err)?;
        let mut b = Builder {
            arena: &mut arena,
            used: 0,
            cap: c.memory_limit_bytes - RESERVE,
        };
        let layout = b.put(
            &c.layout
                .v
                .iter()
                .flat_map(|x| x.to_ne_bytes())
                .collect::<Vec<_>>(),
        )?;
        let mut y = vec![b.pointer(layout)?];
        for coefficients in [
            c.coefficients.widths,
            c.coefficients.sh,
            c.coefficients.ie,
            c.coefficients.ca,
            c.coefficients.cb,
            c.coefficients.profiles,
        ] {
            let id = b.put(&doubles(coefficients))?;
            y.push(b.pointer(id)?);
        }
        let pec = b.put(c.coefficients.pec)?;
        y.push(b.pointer(pec)?);
        let mut reset = Vec::new();
        let mut fields = Vec::new();
        for n in [ne, nh, 2 * ne, 2 * nh] {
            let id = b.zero(n * 8)?;
            reset.push(id);
            fields.push(id);
            y.push(b.pointer(id)?);
        }
        y.push(c.dt_s.to_bits());
        let yd = b.descriptor(&y)?;
        let pulse = b.zero(c.steps * 8)?;
        let weights = b.zero(c.source_indices.len() * 8)?;
        let phases = b.zero(c.steps * 32)?;
        let source_indices = b.put(&words(
            &c.source_indices
                .iter()
                .map(|&i| i as u64)
                .collect::<Vec<_>>(),
        ))?;
        let probe_indices = b.put(&words(
            &c.probe_indices
                .iter()
                .map(|&i| i as u64)
                .collect::<Vec<_>>(),
        ))?;
        let clock = b.zero(8)?;
        reset.push(clock);
        let history = b.zero(rows * c.probe_indices.len() * 8)?;
        reset.push(history);
        let edft = b.zero(ne * 16)?;
        reset.push(edft);
        let hdft = b.zero(nh * 16)?;
        reset.push(hdft);
        let source = b.descriptor(&[
            b.pointer(fields[0])?,
            b.pointer(source_indices)?,
            b.pointer(weights)?,
            b.pointer(pulse)?,
            b.pointer(clock)?,
            c.source_indices.len() as u64,
            c.steps as u64,
        ])?;
        let probe = b.descriptor(&[
            b.pointer(fields[0])?,
            b.pointer(probe_indices)?,
            b.pointer(history)?,
            b.pointer(clock)?,
            c.probe_indices.len() as u64,
            c.sample_stride as u64,
        ])?;
        let dft_words = vec![
            b.pointer(fields[0])?,
            b.pointer(fields[1])?,
            b.pointer(edft)?,
            b.pointer(hdft)?,
            b.pointer(phases)?,
            b.pointer(clock)?,
            ne as u64,
            nh as u64,
            0,
        ];
        let dft_descriptor = b.descriptor(&dft_words)?;
        let clock_descriptor = b.descriptor(&[b.pointer(clock)?])?;
        let finite_flag = b.zero(4)?;
        let mut finite = Vec::new();
        for (id, count) in fields.into_iter().zip([ne, nh, 2 * ne, 2 * nh]) {
            let descriptor =
                b.descriptor(&[b.pointer(id)?, count as u64, 8, b.pointer(finite_flag)?])?;
            finite.push((descriptor, count));
        }
        let mut graphs = [[0; 2]; 2];
        for capture in 0..2 {
            for (slot, repeats) in [1, BATCH].into_iter().enumerate() {
                b.arena.begin_capture().map_err(err)?;
                for _ in 0..repeats {
                    let mut sequence = vec![
                        (ym, "harp_f64_h", yd, nh),
                        (ym, "harp_f64_e", yd, ne),
                        (om, "eigen_source", source, c.source_indices.len()),
                        (om, "eigen_probe", probe, c.probe_indices.len()),
                    ];
                    if capture == 1 {
                        sequence.push((om, "eigen_dft", dft_descriptor, ne.max(nh)));
                    }
                    sequence.push((om, "eigen_clock", clock_descriptor, 1));
                    for (module, name, descriptor, count) in sequence {
                        // SAFETY: Exact fixed descriptor ABIs and owned allocations;
                        // distinct source indices and one stream provide unique writes.
                        unsafe {
                            b.arena
                                .launch_descriptor(module, name, descriptor, count)
                                .map_err(err)?;
                        }
                    }
                }
                graphs[capture][slot] = b.arena.end_capture().map_err(err)?;
            }
        }
        b.arena
            .synchronize_with_timeout(Duration::from_secs(60))
            .map_err(err)?;
        Ok((
            graphs,
            reset,
            pulse,
            weights,
            phases,
            dft_descriptor,
            dft_words,
            history,
            edft,
            hdft,
            clock,
            finite_flag,
            finite,
            ym,
            b.used,
            device_name,
        ))
    })();
    let (
        graphs,
        reset,
        pulse,
        weights,
        phases,
        dft_descriptor,
        dft_words,
        history,
        edft,
        hdft,
        clock,
        finite_flag,
        finite,
        yee_module,
        payload,
        device_name,
    ) = match setup {
        Ok(v) => v,
        Err(e) => {
            return match arena.close() {
                Ok(()) => Err(format!("{e} CUDA setup context closed.")),
                Err(close) => Err(format!("{e} CUDA setup close failed: {close:?}.")),
            };
        }
    };
    Ok(Box::new(Owner {
        arena: Some(arena),
        graphs,
        reset,
        pulse,
        weights,
        phases,
        dft_descriptor,
        dft_words,
        history,
        edft,
        hdft,
        clock,
        finite_flag,
        finite,
        yee_module,
        steps: c.steps,
        stride: c.sample_stride,
        probes: c.probe_indices.len(),
        sources: c.source_indices.len(),
        dt: c.dt_s,
        cells: c.layout.v[..3].iter().map(|&x| x as usize).product(),
        payload,
        device_name,
        closed: None,
        poisoned: false,
    }))
}

impl Owner {
    fn execute(&mut self, d: Drive<'_>) -> Result<Output, String> {
        if self.poisoned || self.closed.is_some() {
            return Err("Eigenmode CUDA owner is closed or failed.".into());
        }
        if d.steps == 0
            || d.steps > self.steps
            || d.pulse.len() != d.steps
            || d.weights.len() != self.sources
            || d.pulse.iter().chain(d.weights).any(|x| !x.is_finite())
        {
            return Err("Eigenmode drive lengths or values are invalid.".into());
        }
        if d.capture_frequency_hz
            .is_some_and(|f| !f.is_finite() || f <= 0. || f >= 0.5 / self.dt)
            || (d.capture_frequency_hz.is_some() && d.capture_start_step >= d.steps)
        {
            return Err("Eigenmode capture frequency or window is invalid.".into());
        }
        let a = self
            .arena
            .as_ref()
            .ok_or("Eigenmode CUDA owner is closed.")?;
        let start = Instant::now();
        for &id in &self.reset {
            a.zero(id).map_err(err)?;
        }
        a.write_prefix(self.pulse, &doubles(d.pulse)).map_err(err)?;
        a.write(self.weights, &doubles(d.weights)).map_err(err)?;
        let capture = usize::from(d.capture_frequency_hz.is_some());
        if let Some(f) = d.capture_frequency_hz {
            let mut phase = vec![0.; d.capture_start_step * 4];
            for n in d.capture_start_step..d.steps {
                for h in [false, true] {
                    let p = metaclaw_harp::observe::phase(f, n, self.dt, h);
                    phase.extend([p.re * self.dt, p.im * self.dt]);
                }
            }
            a.write_prefix(self.phases, &doubles(&phase)).map_err(err)?;
            self.dft_words[8] = d.capture_start_step as u64;
            a.write(self.dft_descriptor, &words(&self.dft_words))
                .map_err(err)?;
        }
        let timeout = Duration::from_secs(
            ((self.cells as u128 * d.steps as u128).div_ceil(1_000_000) as u64).max(60),
        );
        for _ in 0..d.steps / BATCH {
            a.replay(self.graphs[capture][1]).map_err(err)?;
        }
        for _ in 0..d.steps % BATCH {
            a.replay(self.graphs[capture][0]).map_err(err)?;
        }
        a.synchronize_with_timeout(timeout).map_err(err)?;
        let clock = a.read(self.clock).map_err(err)?;
        if u64::from_ne_bytes(clock.as_slice().try_into().map_err(err)?) != d.steps as u64 {
            return Err("Eigenmode CUDA clock does not prove the requested trajectory.".into());
        }
        a.zero(self.finite_flag).map_err(err)?;
        for &(descriptor, count) in &self.finite {
            // SAFETY: Fixed read-only finite-check ABI and validated dense fields.
            unsafe {
                a.launch_descriptor(self.yee_module, "harp_rust_finite", descriptor, count)
                    .map_err(err)?;
            }
        }
        a.synchronize_with_timeout(Duration::from_secs(60))
            .map_err(err)?;
        if a.read(self.finite_flag)
            .map_err(err)?
            .iter()
            .any(|&x| x != 0)
        {
            return Err("Nonfinite eigenmode CUDA field or history.".into());
        }
        let flat = values(
            a.read_prefix(
                self.history,
                d.steps.div_ceil(self.stride) * self.probes * 8,
            )
            .map_err(err)?,
        )?;
        let rows = d.steps.div_ceil(self.stride);
        let probes = (0..self.probes)
            .map(|p| (0..rows).map(|n| flat[n * self.probes + p]).collect())
            .collect();
        let (electric_dft, magnetic_dft) = if capture == 1 {
            (
                complex(a.read(self.edft).map_err(err)?)?,
                complex(a.read(self.hdft).map_err(err)?)?,
            )
        } else {
            (Vec::new(), Vec::new())
        };
        Ok(Output {
            probes,
            electric_dft,
            magnetic_dft,
            steps: d.steps,
            elapsed_s: start.elapsed().as_secs_f64(),
        })
    }
}
impl Executor for Owner {
    fn run(&mut self, d: Drive<'_>) -> Result<Output, String> {
        let result = self.execute(d);
        if result.is_err() {
            self.poisoned = true;
        }
        result
    }
    fn close(&mut self) -> Result<Value, String> {
        if let Some(v) = &self.closed {
            return Ok(v.clone());
        }
        let a = self
            .arena
            .take()
            .ok_or("Eigenmode CUDA close state is unknown.")?;
        let fenced = a
            .synchronize_with_timeout(Duration::from_secs(60))
            .map_err(err);
        let closed = a.close().map_err(err);
        fenced?;
        closed?;
        let receipt = json!({"completion_fence":"completed", "context_closed":true, "device_name":self.device_name, "field_precision":"float64", "device_payload_bytes":self.payload, "context_reserve_bytes":RESERVE, "resident_graph_steps":BATCH, "allocations_reused":true});
        self.closed = Some(receipt.clone());
        Ok(receipt)
    }
}
