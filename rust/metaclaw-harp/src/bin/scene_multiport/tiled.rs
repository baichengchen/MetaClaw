//! Device allocation, graph capture and normalized-energy readback for the
//! closed physical-field two-port operator.
use super::{
    tiled_abi::{TiledMetric, TiledParams, TiledPort},
    tiled_prepare::{Mesh, Prepared},
    tiled_schedule::{self, BATCH, Schedule},
    *,
};
use metaclaw_harp::{
    packed_yee::Divider,
    physical::{EPS0, MU0},
};

const IMAGE_NAME: &str = "harp_tiled_two_port_sm86.ptx";
const IMAGE: &str =
    include_str!("../../../../metaclaw-cuda-driver/assets/harp_tiled_two_port_sm86.ptx");
const THREADS: usize = 256;

pub(super) struct Tiled {
    schedule: Schedule,
    batch_graph: usize,
    sweep_graph: usize,
    pub edge_states: [usize; 2],
    metrics: [Vec<TiledMetric>; 2],
    mesh: Mesh,
}

impl Tiled {
    pub fn graph(&self, one: usize, available: usize) -> (usize, usize) {
        let n = self.schedule.graph_steps(available);
        (
            if n == BATCH {
                self.batch_graph
            } else if n > 1 {
                self.sweep_graph
            } else {
                one
            },
            n,
        )
    }

    pub fn energy(&self, arena: &KernelArena, ids: &[usize]) -> Result<(f64, f64), TwoPortError> {
        let [nx, ny, nz] = self.mesh.dims;
        let halo = ny * nz;
        let mut sums = [0.; 2];
        let mut sparse = Vec::new();
        for (metrics, &state) in self.metrics.iter().zip(&self.edge_states) {
            // SAFETY: called only after the owner's completed endpoint fence.
            let edges = decode(unsafe { arena.read_completed(state) }.map_err(native)?)?;
            for (m, e) in metrics.iter().zip(edges) {
                sparse.push((m.index as usize, m.ie, e));
            }
        }
        sparse.sort_unstable_by_key(|edge| edge.0);
        let mut edges = sparse.into_iter().peekable();
        for (field, &id) in ids.iter().enumerate() {
            let electric = field < 3;
            let c = field % 3;
            // SAFETY: same completed fence, each field includes two zero x halos.
            let bytes = unsafe { arena.read_completed(id) }.map_err(native)?;
            for (i, bytes) in bytes.chunks_exact(4).enumerate() {
                let value = f32::from_ne_bytes(bytes.try_into().unwrap());
                if !value.is_finite() {
                    return Err(native("nonfinite tiled field"));
                }
                if i < halo || i >= (nx + 1) * halo {
                    if value != 0. {
                        return Err(native("tiled field halo modified"));
                    }
                    continue;
                }
                let n = i - halo;
                if field == 0
                    && let Some((_, ie, e)) = edges.next_if(|m| m.0 == n)
                {
                    if !e.is_finite() || value != (ie * e) as f32 {
                        return Err(native("invalid tiled FP64 terminal projection"));
                    }
                    sums[0] += e * e;
                } else {
                    let q = [n / halo, n / nz % ny, n % nz];
                    let mass = if electric { EPS0 } else { MU0 } * self.mesh.volume(electric, c, q);
                    sums[usize::from(!electric)] += mass * f64::from(value).powi(2);
                }
            }
        }
        Ok((0.5 * sums[0], 0.5 * sums[1]))
    }
}

fn capture(
    arena: &mut KernelArena,
    module: usize,
    mut p: TiledParams,
    nx: usize,
    spans: &[[usize; 2]; 2],
    cuts: &[usize],
    depth: usize,
    repeats: usize,
) -> Result<usize, TwoPortError> {
    let blocks = (p.ny as usize * p.nz as usize).div_ceil(THREADS);
    arena.begin_capture().map_err(native)?;
    for _ in 0..repeats {
        for (_, slab) in tiled_schedule::sweep(nx, spans, cuts, depth) {
            p.first = slab.first as u32;
            p.port_mask = slab.port_mask;
            let image = p.words();
            let bulk = blocks * slab.count;
            // SAFETY: prepare checked thread-count limits. Each slab indexes only
            // its physical x columns and bounded halos. The masks reserve all
            // terminal writes for disjoint leading electric CTAs.
            unsafe {
                arena
                    .launch_value(
                        module,
                        "harp_tiled_h_v1",
                        &image,
                        bulk * THREADS,
                        THREADS as u32,
                    )
                    .map_err(native)?;
                arena
                    .launch_value(
                        module,
                        "harp_tiled_e_v1",
                        &image,
                        (bulk + slab.port_mask.count_ones() as usize) * THREADS,
                        THREADS as u32,
                    )
                    .map_err(native)?;
            }
        }
    }
    arena.end_capture().map_err(native)
}

pub(super) fn create(
    c: MultiTerminalConfig<'_, f64>,
    prepared: Prepared,
    device: usize,
    cap: usize,
) -> Result<SceneCudaOwner, TwoPortError> {
    let [nx, ny, nz] = prepared.mesh.dims;
    let halo = ny * nz;
    let cells = nx * halo;
    let steps = c.pulse.len();
    let support = prepared.metrics.iter().map(Vec::len).sum::<usize>();
    let field_bytes = 24 * (cells + 2 * halo) + cells + 8 * (nx + ny + nz);
    let payload = steps
        .checked_mul(64)
        .and_then(|n| n.checked_add(field_bytes))
        .and_then(|n| n.checked_add(48 * support + 2 * (64 + 40) + 4))
        .ok_or_else(|| TwoPortError::Memory("Tiled two-port allocation overflow".into()))?;
    let required = payload
        .checked_add(CONTEXT_RESERVE)
        .filter(|&n| n <= cap)
        .ok_or_else(|| TwoPortError::Memory("Tiled two-port exceeds device budget".into()))?;
    let ordinal = i32::try_from(device).map_err(|_| native("invalid CUDA ordinal"))?;
    let admission = DeviceAdmission::acquire(device)?;
    let mut arena = KernelArena::create(ordinal).map_err(native)?;
    let depth_override = std::env::var_os("METACLAW_HARP_TILED_DEPTH");
    let setup = (|| {
        let before = arena.resource_snapshot().map_err(native)?;
        before.admit_allocation(required, cap, 0).map_err(native)?;
        let l2_cache_bytes = arena.l2_cache_bytes().map_err(native)?;
        let schedule = Schedule::select(field_bytes, l2_cache_bytes, depth_override.as_deref())
            .map_err(native)?;
        let cuts = schedule.bounds(nx, &prepared.spans);
        let depth = schedule.depth();
        let module = arena.load_ptx(IMAGE).map_err(native)?;
        arena
            .resource_snapshot()
            .map_err(native)?
            .admit_allocation(payload, cap, CONTEXT_RESERVE)
            .map_err(native)?;
        let mut b = Builder {
            arena: &mut arena,
            bytes: 0,
            cap: payload,
            retained_slots: 0..0,
        };
        let mut fields = Vec::with_capacity(6);
        let mut pointers = [0; 6];
        for pointer in &mut pointers {
            let id = b.zero(4 * (cells + 2 * halo))?;
            fields.push(id);
            *pointer = b.pointer(id)? + (4 * halo) as u64;
        }
        let material = b.put(&prepared.material)?;
        let mut axes = [[0; 3]; 2];
        for (ptrs, tables) in axes.iter_mut().zip([&prepared.h_axis, &prepared.e_axis]) {
            for (ptr, table) in ptrs.iter_mut().zip(tables) {
                let bytes: Vec<u8> = table.iter().flat_map(|v| v.to_ne_bytes()).collect();
                let id = b.put(&bytes)?;
                *ptr = b.pointer(id)?;
            }
        }
        let mut edge_states = [0; 2];
        let (mut pulses, mut states, mut histories) = (Vec::new(), Vec::new(), Vec::new());
        let mut descriptors = Vec::new();
        for (k, metrics) in prepared.metrics.iter().enumerate() {
            let image: Vec<_> = metrics.iter().flat_map(|m| m.words()).collect();
            let metric_id = b.put(&words(&image))?;
            edge_states[k] = b.zero(8 * metrics.len())?;
            pulses.push(if k == c.driven {
                b.put(&doubles(c.pulse))?
            } else {
                b.zero(8 * steps)?
            });
            states.push(b.zero(40)?);
            histories.push(b.zero(24 * steps)?);
            descriptors.extend(
                TiledPort {
                    metrics: b.pointer(metric_id)?,
                    edges: b.pointer(edge_states[k])?,
                    pulse: b.pointer(pulses[k])?,
                    state: b.pointer(states[k])?,
                    history: b.pointer(histories[k])?,
                    resistance: c.resistances[k],
                    beta: prepared.beta[k],
                    count: metrics.len() as u32,
                    steps: steps as u32,
                }
                .words(),
            );
        }
        let ports = b.put(&words(&descriptors))?;
        let finite_flag = b.zero(4)?;
        if b.bytes != payload {
            return Err(native("tiled allocation roster mismatch"));
        }
        let p = TiledParams {
            e: pointers[..3].try_into().unwrap(),
            h: pointers[3..].try_into().unwrap(),
            material: b.pointer(material)?,
            h_axis: axes[0],
            e_axis: axes[1],
            ports: b.pointer(ports)?,
            dt: c.dt,
            damping: prepared.damping,
            ny: ny as u32,
            nz: nz as u32,
            first: 0,
            port_mask: 0,
            reserved: 0,
            block_divider: Divider::new(halo.div_ceil(THREADS) as u32).unwrap(),
            z_divider: Divider::new(nz as u32).unwrap(),
        };
        let one = capture(b.arena, module, p, nx, &prepared.spans, &[0, nx], 1, 1)?;
        let sweep = if depth > 1 && steps >= depth {
            capture(b.arena, module, p, nx, &prepared.spans, &cuts, depth, 1)?
        } else {
            one
        };
        let batch = if steps >= BATCH {
            capture(
                b.arena,
                module,
                p,
                nx,
                &prepared.spans,
                &cuts,
                depth,
                BATCH / depth,
            )?
        } else {
            sweep
        };
        admission.synchronize(b.arena, cells, 1)?;
        Ok((
            before,
            l2_cache_bytes,
            schedule,
            cuts,
            module,
            fields,
            edge_states,
            pulses,
            states,
            histories,
            finite_flag,
            one,
            sweep,
            batch,
        ))
    })();
    let (
        before,
        l2_cache_bytes,
        schedule,
        cuts,
        module,
        fields,
        edge_states,
        pulses,
        states,
        histories,
        finite_flag,
        graph,
        sweep_graph,
        batch_graph,
    ) = match setup {
        Ok(result) => result,
        Err(error) => {
            return match arena.close() {
                Ok(()) => Err(setup_closed(error)),
                Err(close) => {
                    std::mem::forget(admission);
                    Err(native(format!(
                        "{error}; tiled setup close failed: {close:?}"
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
        graph,
        fields,
        pulses,
        coefficient_ids: [0; 6],
        pulse: doubles(c.pulse),
        driven: c.driven,
        states,
        histories,
        finite_flag,
        finite: vec![],
        count: 0,
        total: steps,
        state: vec![[0.; 5]; 2],
        history: vec![vec![[0.; 3]; 2]; steps],
        energy: (0., 0.),
        sampled: false,
        excitation_count: 0,
        poisoned: false,
        close_failure: None,
        closed_loss: None,
        closed_module: None,
        packed: None,
        tiled: Some(Tiled {
            schedule,
            batch_graph,
            sweep_graph,
            edge_states,
            mesh: prepared.mesh,
            metrics: prepared.metrics,
        }),
        shape: resident::Shape::new(&c),
        grid_slots: 0,
        grid_payload: 0,
        receipt: json!({"device_ordinal":device,"device_name":before.device_name,
            "device_free_bytes_at_admission":before.free_bytes,"device_payload_bytes":payload,
            "device_context_reserve_bytes":CONTEXT_RESERVE,"device_peak_bytes":payload,
            "device_admitted_bytes":required,"yee_working_set_bytes":field_bytes,
            "field_precision":"float32","terminal_edge_precision":"float64","fp64_terminal_edges":support,
            "kernel_image":IMAGE_NAME,"yee_kernel_image":IMAGE_NAME,"yee_operator":"tiled_fp32_two_port",
            "device_l2_cache_bytes":l2_cache_bytes,
            "tile_depth_source":if depth_override.is_some() { "override" } else { "auto_l2" },
            "graph_batch_steps":schedule.graph_steps(steps),"tile_width":schedule.width(nx),"tile_depth":schedule.depth(),"tile_bounds":cuts,
            "interval_bytes":25,"standalone_port_launches":0,"cpml_history_bytes":0,
            "cuda_graph_resident":true,"completion_fence":false,"context_closed":false}),
    })
}
