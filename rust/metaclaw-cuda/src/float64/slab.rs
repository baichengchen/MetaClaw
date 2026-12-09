//! FP64 slab owner using the exact Direct stage list.
use super::{CudaNative, Mode, storage::Buffers};
use crate::{
    driver::KernelArena,
    multi_gpu::scene::{
        Compact, FieldArrays, Halo, Links, LocalOwner, capture_descriptors, link_payloads,
    },
};
use metaclaw_contracts::ApiError;
use metaclaw_harp::{multi_gpu::scene_slab::SlabConfig64, tiled_grid::Field};

pub(crate) struct SlabOwner64 {
    native: CudaNative,
    graphs: [usize; 2],
    halo: Halo,
}
impl SlabOwner64 {
    pub(crate) fn new(
        c: &SlabConfig64,
        ptx: &str,
        device: i32,
        cap: usize,
        links: &Links,
        slot: usize,
    ) -> Result<Self, ApiError> {
        let mut arena = KernelArena::create(device)?;
        let result = (|| {
            let module = arena.load_ptx(ptx)?;
            let config = c.config();
            let buffers = Buffers::new(&mut arena, &Mode::Direct(&config), cap)?;
            let [(h, hd, hn), (e, ed, en), (p, pd, pn), (o, od, on)] = buffers.stages.as_slice()
            else {
                return Err(crate::multi_gpu::invalid(
                    "The FP64 Direct stage list is unsupported for slabs.",
                ));
            };
            if [*h, *e, *p, *o]
                != [
                    "harp_f64_h",
                    "harp_f64_e",
                    "harp_f64_port",
                    "harp_f64_observe",
                ]
            {
                return Err(crate::multi_gpu::invalid(
                    "The FP64 Direct stage list is unsupported for slabs.",
                ));
            }
            let mut parts = [
                vec![(*h, *hd, *hn)],
                vec![
                    (*e, *ed, *en),
                    if c.owns_port {
                        (*p, *pd, *pn)
                    } else {
                        ("harp_mgpu_clock64", *pd, 1)
                    },
                    (*o, *od, *on),
                ],
            ];
            let [electric, magnetic, ..] = buffers.field_ids();
            let fields = [magnetic, electric];
            let payloads = link_payloads(&c.map, links, slot, 8)?;
            let mut endpoints = Vec::new();
            for p in payloads {
                let id = arena.upload(&p.indices)?;
                let dev = arena.allocate_zeroed(p.bytes)?;
                let desc = arena.upload(&p.descriptor(&arena, fields[p.field], id, dev, 8)?)?;
                endpoints.push(p.finish(&arena, dev, desc)?);
            }
            for e in endpoints.iter().filter(|e| !e.incoming) {
                parts[e.field].push(("harp_mgpu_pack", e.descriptor, e.count));
            }
            let mut graphs = [0; 2];
            for (i, stages) in parts.iter().enumerate() {
                arena.begin_capture()?;
                let result = stages.iter().try_for_each(|&(entry, desc, count)| {
                    // SAFETY: Exact Direct or transport ABI, checked extents in the arena.
                    unsafe { arena.launch_descriptor(module, entry, desc, count) }
                });
                let graph = arena.end_capture();
                result?;
                graphs[i] = graph?;
            }
            let receive = capture_descriptors(&mut arena, module, &endpoints)?;
            Ok((
                module,
                buffers,
                graphs,
                Halo::new(endpoints, receive),
                config.pulse.len(),
            ))
        })();
        match result {
            Ok((module, buffers, graphs, halo, total)) => Ok(Self {
                native: CudaNative {
                    arena,
                    module,
                    buffers,
                    graph: graphs[0],
                    completed: 0,
                    total,
                    failed: false,
                    solve_counter: 0,
                    wall_s: 0.,
                    gpu_s: 0.,
                    field_dft: None,
                    cap,
                    dt: c.config().dt,
                    field_dft_supported: false,
                    sweep_resistance: None,
                },
                graphs,
                halo,
            }),
            Err(error) => {
                arena.close()?;
                Err(error)
            }
        }
    }
}
impl LocalOwner<f64> for SlabOwner64 {
    fn send(&mut self, f: Field, links: &Links) -> Result<(), ApiError> {
        let i = crate::multi_gpu::slot(f);
        self.native.arena.replay(self.graphs[i])?;
        self.halo.send(&self.native.arena, i, links)
    }
    fn receive(&mut self, f: Field, links: &Links) -> Result<(), ApiError> {
        self.halo
            .receive(&self.native.arena, crate::multi_gpu::slot(f), links)?;
        if f == Field::Electric {
            self.native.completed += 1;
            if self.native.completed == self.native.total {
                self.native.solve_counter += 1;
            }
        }
        Ok(())
    }
    fn fence(&self) -> Result<(), ApiError> {
        self.native.arena.synchronize()
    }
    fn outputs(&self) -> Result<Compact, ApiError> {
        let super::Outputs {
            port,
            port_dft,
            history,
            observer_dft,
            observer_samples,
            completed_steps,
            ..
        } = self.native.outputs()?;
        Ok(Compact {
            port,
            port_dft,
            history,
            observer_dft,
            observer_samples,
            port_electric_endpoint: Vec::new(),
            completed_steps,
        })
    }
    fn fields(&self) -> Result<FieldArrays<f64>, ApiError> {
        Ok(FieldArrays {
            e: self.native.buffers.read64(&self.native.arena, 0)?,
            h: self.native.buffers.read64(&self.native.arena, 1)?,
        })
    }
    fn reset(&mut self) -> Result<(), ApiError> {
        self.halo.reset_clock();
        self.native.reset()
    }
    fn exchange_seconds(&self) -> f64 {
        self.halo.seconds()
    }
    fn allocated_bytes(&self) -> usize {
        self.native.allocated_bytes()
    }
    fn close(self) -> Result<(), ApiError> {
        let a = self.halo.close();
        let b = self.native.close();
        a.and(b)
    }
}
