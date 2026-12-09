//! FP32 slab owner using the exact Direct stage list.
use super::{Outputs, stages::Stage, storage::ResidentStorage};
use crate::multi_gpu::scene::{
    Compact, FieldArrays, Halo, Links, LocalOwner, capture_descriptors, link_payloads,
};
use metaclaw_contracts::ApiError;
use metaclaw_harp::{multi_gpu::scene_slab::SlabConfig32, tiled_grid::Field};

pub(crate) struct SlabOwner32 {
    storage: ResidentStorage,
    graphs: [usize; 2],
    halo: Halo,
}
pub(crate) fn estimate(c: &metaclaw_harp::direct::Config<'_>) -> Result<usize, ApiError> {
    // Conservative dense CPML allowance, including maps, history and coefficients.
    let e = c.layout.count(true);
    let h = c.layout.count(false);
    let nf = c.frequencies.len();
    let obs = c.observer.map_or(0, |o| o.frequencies.len());
    e.checked_mul(33)
        .and_then(|a| a.checked_add(h.checked_mul(24)?))
        .and_then(|a| a.checked_add(c.pulse.len().checked_mul(32 + 32 * (nf + obs))?))
        .ok_or_else(|| crate::multi_gpu::invalid("FP32 slab size overflow."))
}
impl SlabOwner32 {
    pub(crate) fn new(
        c: &SlabConfig32,
        ptx: &str,
        device: i32,
        cap: usize,
        links: &Links,
        slot: usize,
    ) -> Result<Self, ApiError> {
        let mut storage = ResidentStorage::prepare(c.config(), ptx, device, Some(cap))?;
        let result = (|| {
            let stages = storage.field_stages.direct();
            if stages.len() != 4
                || stages[0] != storage.field_stages.magnetic_with_snapshot()
                || stages[1] != storage.field_stages.electric()
                || stages[2].entry != "harp_rust_port_byval"
                || stages[3].entry != "harp_rust_observe"
            {
                return Err(crate::multi_gpu::invalid(
                    "The FP32 Direct stage list is unsupported for slabs.",
                ));
            }
            let fields = [storage.ids[1], storage.ids[0]];
            let mut parts = [
                vec![stages[0].clone()],
                vec![
                    stages[1].clone(),
                    if c.owns_port {
                        stages[2].clone()
                    } else {
                        Stage {
                            entry: "harp_mgpu_clock32",
                            descriptor: storage.field_stages.step,
                            count: 1,
                            module: storage.module,
                        }
                    },
                    stages[3].clone(),
                ],
            ];
            let module = storage.module;
            let payloads = link_payloads(&c.map, links, slot, 4)?;
            let mut endpoints = Vec::new();
            for p in payloads {
                let id = storage.upload(&p.indices, None)?;
                let dev = storage.upload(&vec![0; p.bytes], None)?;
                let raw = p.descriptor(&storage.arena, fields[p.field], id, dev, 4)?;
                let descriptor = storage.upload(&raw, None)?;
                endpoints.push(p.finish(&storage.arena, dev, descriptor)?);
            }
            for e in endpoints.iter().filter(|e| !e.incoming) {
                parts[e.field].push(Stage {
                    module,
                    entry: "harp_mgpu_pack",
                    descriptor: e.descriptor,
                    count: e.count,
                });
            }
            let graphs = [
                storage.capture_stages(&parts[0])?,
                storage.capture_stages(&parts[1])?,
            ];
            let receive = capture_descriptors(&mut storage.arena, module, &endpoints)?;
            storage.graph = Some(graphs[0]);
            Ok((graphs, Halo::new(endpoints, receive)))
        })();
        match result {
            Ok((graphs, halo)) => Ok(Self {
                storage,
                graphs,
                halo,
            }),
            Err(error) => {
                storage.close()?;
                Err(error)
            }
        }
    }
}
impl LocalOwner<f32> for SlabOwner32 {
    fn send(&mut self, f: Field, links: &Links) -> Result<(), ApiError> {
        let i = crate::multi_gpu::slot(f);
        self.storage.arena.replay(self.graphs[i])?;
        self.halo.send(&self.storage.arena, i, links)
    }
    fn receive(&mut self, f: Field, links: &Links) -> Result<(), ApiError> {
        self.halo
            .receive(&self.storage.arena, crate::multi_gpu::slot(f), links)?;
        if f == Field::Electric {
            self.storage.steps += 1;
            if self.storage.steps == self.storage.total_steps {
                self.storage.solve_counter += 1;
            }
        }
        Ok(())
    }
    fn fence(&self) -> Result<(), ApiError> {
        self.storage.arena.synchronize()
    }
    fn outputs(&self) -> Result<Compact, ApiError> {
        self.storage.verify_finite()?;
        let Outputs {
            port,
            port_dft,
            history,
            observer_dft,
            observer_samples,
            port_electric_endpoint,
            completed_steps,
            ..
        } = self.storage.outputs()?;
        if port[4] != completed_steps as f64 {
            return Err(crate::multi_gpu::invalid(
                "FP32 slab device/host clock mismatch.",
            ));
        }
        Ok(Compact {
            port,
            port_dft,
            history,
            observer_dft,
            observer_samples,
            port_electric_endpoint,
            completed_steps,
        })
    }
    fn fields(&self) -> Result<FieldArrays<f32>, ApiError> {
        let s = self.storage.diagnostic_state()?;
        Ok(FieldArrays { e: s.e, h: s.h })
    }
    fn reset(&mut self) -> Result<(), ApiError> {
        self.halo.reset_clock();
        self.storage.reset()
    }
    fn exchange_seconds(&self) -> f64 {
        self.halo.seconds()
    }
    fn allocated_bytes(&self) -> usize {
        self.storage.allocated_bytes()
    }
    fn close(self) -> Result<(), ApiError> {
        let a = self.halo.close();
        let b = self.storage.close();
        a.and(b)
    }
}
