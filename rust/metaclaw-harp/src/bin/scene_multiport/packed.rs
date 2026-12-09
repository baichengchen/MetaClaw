//! Mixed-precision scene setup. The FP64 sparse state owns the terminal E
//! coordinates. The FP32 field is its projection for the next magnetic sweep.
use super::*;
use metaclaw_harp::packed_yee::YeeParams;

const IMAGE: &str =
    include_str!("../../../../metaclaw-cuda-driver/assets/harp_packed_two_port_sm86.ptx");
pub(super) const BATCH: usize = 128;

pub fn enabled() -> bool {
    std::env::var_os("METACLAW_HARP_PACKED_TWO_PORT").as_deref() == Some(std::ffi::OsStr::new("1"))
}

pub(super) struct Packed {
    pub batch_graph: usize,
    pub indices: [Vec<usize>; 2],
    pub edge_states: [usize; 2],
    ca_cb: [usize; 2],
}

fn as_f32(v: f64) -> Result<f32, TwoPortError> {
    let rounded = v as f32;
    if !rounded.is_finite() || (v != 0. && rounded == 0.) {
        return Err(TwoPortError::Rejected(
            "Coefficient outside packed FP32 range".into(),
        ));
    }
    Ok(rounded)
}

fn floats(v: &[f64]) -> Result<Vec<f32>, TwoPortError> {
    v.iter().copied().map(as_f32).collect()
}

fn float_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_ne_bytes()).collect()
}

fn checked_terminal_edge(field: f64, edge: f64) -> Result<f64, TwoPortError> {
    if field.is_finite() && field == f64::from(edge as f32) {
        Ok(edge)
    } else {
        Err(native("invalid packed terminal projection"))
    }
}

impl Packed {
    fn conduction(
        &self,
        ca: &[f64],
        cb: &[f64],
    ) -> Result<(Vec<f32>, Vec<f32>, [Vec<u8>; 2]), TwoPortError> {
        let mut a = Vec::with_capacity(ca.len());
        let mut b = Vec::with_capacity(cb.len());
        let mut sorted: Vec<_> = self.indices.iter().flatten().copied().collect();
        sorted.sort_unstable();
        let mut edges = sorted.into_iter().peekable();
        for (i, (&a64, &b64)) in ca.iter().zip(cb).enumerate() {
            if edges.next_if_eq(&i).is_some() {
                a.push(0.);
                b.push(1.);
            } else {
                a.push(as_f32(a64)?);
                b.push(as_f32(b64)?);
            }
        }
        let mut sparse = [Vec::new(), Vec::new()];
        for (indices, coefficients) in self.indices.iter().zip(&mut sparse) {
            for &i in indices {
                coefficients.extend_from_slice(&ca[i].to_ne_bytes());
                coefficients.extend_from_slice(&cb[i].to_ne_bytes());
            }
        }
        Ok((a, b, sparse))
    }

    pub fn update(
        &self,
        arena: &KernelArena,
        ids: &[usize; 6],
        ca: &[f64],
        cb: &[f64],
    ) -> Result<(), TwoPortError> {
        if ca.len().checked_mul(4) != Some(arena.bytes(ids[3]).map_err(native)?) {
            return Err(native("packed conductivity length mismatch"));
        }
        let (a, b, sparse) = self.conduction(ca, cb)?;
        arena.write(ids[3], &float_bytes(&a)).map_err(native)?;
        arena.write(ids[4], &float_bytes(&b)).map_err(native)?;
        for (id, values) in self.ca_cb.iter().zip(sparse) {
            arena.write(*id, &values).map_err(native)?;
        }
        Ok(())
    }

    pub fn energy(
        &self,
        arena: &KernelArena,
        fields: &[usize],
    ) -> Result<(f64, f64), TwoPortError> {
        let mut energies = [0.; 2];
        for (axis, &id) in fields[..2].iter().enumerate() {
            // SAFETY: sample() fenced every graph and issued no intervening writes.
            let bytes = unsafe { arena.read_completed(id) }.map_err(native)?;
            let mut values: Vec<f64> = bytes
                .chunks_exact(4)
                .map(|b| f64::from(f32::from_ne_bytes(b.try_into().unwrap())))
                .collect();
            if axis == 0 {
                for (indices, &id) in self.indices.iter().zip(&self.edge_states) {
                    // SAFETY: same completion fence, each edge value is FP64.
                    let edges = decode(unsafe { arena.read_completed(id) }.map_err(native)?)?;
                    for (&i, value) in indices.iter().zip(edges) {
                        values[i] = checked_terminal_edge(values[i], value)?;
                    }
                }
            }
            energies[axis] = values.iter().map(|x| x * x).sum::<f64>() / 2.;
        }
        Ok((energies[0], energies[1]))
    }
}

pub fn validate_scope(ports: usize, profiles: &[f64]) -> Result<(), TwoPortError> {
    if ports != 2 || profiles.chunks_exact(3).any(|p| p[0] != 1. || p[1] != 0.) {
        Err(TwoPortError::Unsupported(
            "Packed two-port requires two rank-one terminals and identity CPML".into(),
        ))
    } else {
        Ok(())
    }
}

pub(super) fn create(
    c: MultiTerminalConfig<'_, f64>,
    device: usize,
    cap: usize,
) -> Result<SceneCudaOwner, TwoPortError> {
    validate(&c)?;
    validate_scope(c.terminals.len(), c.coefficients.profiles)?;
    let dt = as_f32(c.dt)?;
    let f = &c.coefficients;
    let ne = c.layout.count(true);
    let nh = c.layout.count(false);
    let steps = c.pulse.len();
    let cells = c.layout.v[..3].iter().map(|&x| x as usize).product();
    let support = c.terminals.iter().map(|t| t.indices.len()).sum::<usize>();
    let rows = c.layout.profile_rows();
    // 17E + 8H (fields, dense FP32 coefficient tables, PEC bytes), widths,
    // profiles/ranks, then each support's index, weight, Ca/Cb and edge E.
    let field_bytes = 17 * ne + 8 * nh + 4 * f.widths.len() + 16 * rows;
    let payload = steps
        .checked_mul(64)
        .and_then(|n| n.checked_add(field_bytes))
        .and_then(|n| n.checked_add(40 * support + 2 * (40 + 88) + 4))
        .ok_or_else(|| TwoPortError::Memory("Packed two-port payload overflow".into()))?;
    let required = payload
        .checked_add(CONTEXT_RESERVE)
        .filter(|&n| n <= cap)
        .ok_or_else(|| TwoPortError::Memory("Packed two-port exceeds device budget".into()))?;
    let ordinal = i32::try_from(device).map_err(|_| native("invalid CUDA device"))?;
    let admission = DeviceAdmission::acquire(device)?;
    let mut arena = KernelArena::create(ordinal).map_err(native)?;
    let setup = (|| {
        let before = arena.resource_snapshot().map_err(native)?;
        before.admit_allocation(required, cap, 0).map_err(native)?;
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
        let mut packed = Packed {
            batch_graph: 0,
            indices: std::array::from_fn(|k| c.terminals[k].indices.to_vec()),
            edge_states: [0; 2],
            ca_cb: [0; 2],
        };
        let (ca, cb, sparse) = packed.conduction(f.ca, f.cb)?;
        let mut coefficient_ids = [0; 6];
        for (k, vals) in [f.widths, f.sh, f.ie].into_iter().enumerate() {
            coefficient_ids[k] = b.put(&float_bytes(&floats(vals)?))?;
        }
        coefficient_ids[3] = b.put(&float_bytes(&ca))?;
        coefficient_ids[4] = b.put(&float_bytes(&cb))?;
        // Identity profiles have no live history. Their original decay never
        // acts on a nonzero value, regardless of its FP32 representability.
        coefficient_ids[5] = b.put(&float_bytes(&[1., 0., 0.].repeat(rows)))?;
        let pec = b.put(f.pec)?;
        let rank = b.put(&vec![0xff; 4 * rows])?; // all omitted packed slots have rank -1
        let fields = vec![b.zero(4 * ne)?, b.zero(4 * nh)?];
        let finite_flag = b.zero(4)?;
        let coefficients: Vec<_> = coefficient_ids
            .iter()
            .map(|&id| b.pointer(id))
            .collect::<Result<_, _>>()?;
        let y = YeeParams {
            layout: c.layout,
            dt,
            widths: coefficients[0] as _,
            sh: coefficients[1] as _,
            ie: coefficients[2] as _,
            ca: coefficients[3] as _,
            cb: coefficients[4] as _,
            profiles: coefficients[5] as _,
            pec: b.pointer(pec)? as _,
            e: b.pointer(fields[0])? as _,
            h: b.pointer(fields[1])? as _,
            e_history: std::ptr::null_mut(),
            h_history: std::ptr::null_mut(),
            rank: b.pointer(rank)? as _,
            descriptors: [0; 24],
            coordinate_divisors: YeeParams::coordinate_divisors(&c.layout)
                .ok_or_else(|| native("packed integer coordinate layout"))?,
        };
        // SAFETY: Layout and dt fill the first 128 bytes. The pointers, descriptor
        // words and exact dividers have no padding (ABI asserted in stage.rs).
        const {
            assert!(std::mem::size_of::<YeeParams>() == 416);
        }
        let image: [u64; 52] = unsafe { std::mem::transmute(y) };
        let mut pulses = Vec::new();
        let mut states = Vec::new();
        let mut histories = Vec::new();
        let mut descriptors = Vec::new();
        for (k, t) in c.terminals.iter().enumerate() {
            let indices = b.put(&words(
                &t.indices.iter().map(|&i| i as u64).collect::<Vec<_>>(),
            ))?;
            let weights = b.put(&doubles(t.g))?;
            packed.ca_cb[k] = b.put(&sparse[k])?;
            packed.edge_states[k] = b.zero(8 * t.indices.len())?;
            pulses.push(if k == c.driven {
                b.put(&doubles(c.pulse))?
            } else {
                b.zero(8 * steps)?
            });
            states.push(b.zero(40)?);
            histories.push(b.zero(24 * steps)?);
            descriptors.extend_from_slice(&[
                b.pointer(fields[0])?,
                b.pointer(indices)?,
                b.pointer(weights)?,
                b.pointer(packed.ca_cb[k])?,
                b.pointer(packed.edge_states[k])?,
                b.pointer(pulses[k])?,
                b.pointer(states[k])?,
                b.pointer(histories[k])?,
                t.indices.len() as u64,
                steps as u64,
                c.resistances[k].to_bits(),
            ]);
        }
        let terminals = b.put(&words(&descriptors))?;
        if b.bytes != payload {
            return Err(native(format!(
                "packed allocation roster {} != {payload}",
                b.bytes
            )));
        }
        let mut capture = |count| -> Result<usize, TwoPortError> {
            b.arena.begin_capture().map_err(native)?;
            for _ in 0..count {
                // SAFETY: y uses the admitted packed grids. The two terminal
                // descriptors refer to disjoint, in-range, unmasked support.
                unsafe {
                    b.arena
                        .launch_value(module, "harp_mixed_h", &image, nh, 256)
                        .map_err(native)?;
                    b.arena
                        .launch_value(module, "harp_mixed_e", &image, ne, 256)
                        .map_err(native)?;
                    b.arena
                        .launch_descriptor(module, "harp_mixed_terminals", terminals, 2)
                        .map_err(native)?;
                }
            }
            b.arena.end_capture().map_err(native)
        };
        let graph = capture(1)?;
        packed.batch_graph = if steps >= BATCH {
            capture(BATCH)?
        } else {
            graph
        };
        admission.synchronize(b.arena, cells, 1)?;
        Ok((
            module,
            packed,
            graph,
            fields,
            coefficient_ids,
            finite_flag,
            states,
            histories,
            pulses,
            before,
        ))
    })();
    let (
        module,
        packed,
        graph,
        fields,
        coefficient_ids,
        finite_flag,
        states,
        histories,
        pulses,
        before,
    ) = match setup {
        Ok(v) => v,
        Err(error) => {
            return match arena.close() {
                Ok(()) => Err(setup_closed(error)),
                Err(close) => {
                    std::mem::forget(admission);
                    Err(native(format!(
                        "{error}; packed setup close failed: {close:?}"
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
        coefficient_ids,
        pulse: doubles(c.pulse),
        driven: c.driven,
        states,
        histories,
        finite_flag,
        finite: Vec::new(),
        count: 0,
        total: steps,
        state: vec![[0.; 5]; 2],
        history: vec![vec![[0.; 3]; 2]; steps],
        energy: (0., 0.),
        poisoned: false,
        sampled: false,
        excitation_count: 0,
        close_failure: None,
        closed_loss: None,
        closed_module: None,
        packed: Some(packed),
        tiled: None,
        shape: resident::Shape::new(&c),
        grid_slots: 0,
        grid_payload: 0,
        receipt: json!({"device_ordinal":device,"device_name":before.device_name,
            "device_free_bytes_at_admission":before.free_bytes,"device_payload_bytes":payload,
            "device_context_reserve_bytes":CONTEXT_RESERVE,"device_peak_bytes":payload,
            "device_admitted_bytes":required,"yee_working_set_bytes":field_bytes,
            "field_precision":"float32","terminal_edge_precision":"float64","fp64_terminal_edges":support,
            "kernel_image":"harp_packed_two_port_sm86.ptx","yee_operator":"packed_fp32_two_port","yee_kernel_image":"harp_packed_two_port_sm86.ptx",
            "graph_batch_steps":if steps >= BATCH { BATCH } else { 1 },"graph_nodes_per_step":3,
            "cuda_graph_resident":true,"completion_fence":false,"context_closed":false}),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terminal_readback_rejects_projection_overflow_or_mismatch() {
        let edge = 1.0 + f64::EPSILON;
        assert_eq!(checked_terminal_edge(1.0, edge).unwrap(), edge);
        assert!(checked_terminal_edge(0.0, edge).is_err());
        assert!(checked_terminal_edge(f64::INFINITY, 1e50).is_err());
        assert!(checked_terminal_edge(f64::NAN, f64::NAN).is_err());
    }

    #[test]
    fn fp32_rejects_overflow_and_nonzero_underflow() {
        assert!(as_f32(f64::MIN_POSITIVE).is_err());
        assert!(as_f32(f64::MAX).is_err());
        assert!(as_f32(f64::NAN).is_err());
        let least = f32::from_bits(1);
        assert_eq!(as_f32(f64::from(least)).unwrap(), least);
        assert_eq!(as_f32(-0.).unwrap().to_bits(), (-0.0f32).to_bits());
    }

    #[test]
    fn preserves_sparse_coefficients_and_native_port_order() {
        let p = Packed {
            batch_graph: 0,
            indices: [vec![3, 1], vec![0]],
            edge_states: [0; 2],
            ca_cb: [0; 2],
        };
        let ca = [1., 0.98, 0.5, 0.81];
        let cb = [f64::MIN_POSITIVE, 0.3, 0.1, f64::MAX];
        let (a, b, sparse) = p.conduction(&ca, &cb).unwrap();
        assert_eq!(a, [0., 0., 0.5, 0.]);
        assert_eq!(b, [1., 1., 0.1, 1.]);
        assert_eq!(
            decode(sparse[0].clone()).unwrap(),
            [ca[3], cb[3], ca[1], cb[1]]
        );
        assert_eq!(decode(sparse[1].clone()).unwrap(), [ca[0], cb[0]]);
        let mut invalid = cb;
        invalid[2] = f64::MIN_POSITIVE;
        assert!(p.conduction(&ca, &invalid).is_err());
    }
}
