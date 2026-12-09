//! Owned backend used only by the future general scene mode worker. Admission
//! is performed by that worker from fresh complete application outputs.
use super::{
    CudaDirect, Outputs,
    local::{LocalGraph, Ptx},
    storage::{ResidentStorage, invalid},
};
use metaclaw_contracts::ApiError;
use metaclaw_harp::{
    automatic_duration::Readback,
    direct::{Config, ModalReduction, OwnedDirect, Port, Threads},
    local_coupling::qualification::Mode,
    scene::{PreparedScene, SceneDeviceForward, modes::PreparedModes},
};
use std::time::Instant;

enum Owner {
    Direct(CudaDirect),
    Slabs(crate::multi_gpu::scene::SlabDirect32),
    Local(LocalGraph),
    Cpu(Box<CpuDirect>),
}
pub(crate) struct Engine {
    owner: Owner,
}

/// Host Direct owner for the CPU device: the same admission, resident update,
/// reset, clock, fresh-solve counter and compact outputs as [`CudaDirect`],
/// computed by the multithreaded CPU Direct with bitwise-identical FP32/FP64
/// arithmetic. There is no GPU work, so every operation is complete on return.
pub(crate) struct CpuDirect {
    run: OwnedDirect,
    solve_counter: u64,
    propagation_wall_s: f64,
}
impl CpuDirect {
    /// The CUDA Direct's additional construction admission, so a request is
    /// accepted or refused identically on either device.
    fn admit(config: &Config<'_>) -> Result<(), ApiError> {
        if config.frequencies.is_empty() || config.pulse.is_empty() {
            return Err(invalid("empty clock/frequency contract"));
        }
        if let Some(o) = config.observer
            && o.frequencies != config.frequencies
            && (o.frequencies.is_empty() || o.frequencies.windows(2).any(|w| w[0] >= w[1])
                || o.frequencies.iter().any(|f| !config.frequencies.contains(f)))
        {
            return Err(invalid(
                "Direct observer frequencies must be a unique ordered subset of RF frequencies",
            ));
        }
        if let Port::Uniform { reduction, .. } = config.port
            && reduction != ModalReduction::Cuda256
        {
            return Err(invalid("Direct modal source requires Cuda256 reduction"));
        }
        Ok(())
    }
    fn new(prepared: &PreparedScene, threads: Threads, cap: usize) -> Result<Self, ApiError> {
        let config = prepared.config();
        Self::admit(&config)?;
        let bytes = match prepared.dispersive.as_ref() {
            Some(d) => OwnedDirect::estimate_bytes_with_dispersion(&config, d),
            None => OwnedDirect::estimate_bytes(&config),
        }.map_err(|e| invalid(format!("Direct admission: {e:?}")))?;
        if bytes > cap {
            return Err(invalid(format!(
                "explicit host allocation cap: CPU Direct needs {bytes} bytes, cap {cap}"
            )));
        }
        let run = match prepared.dispersive.as_ref() {
            Some(d) => OwnedDirect::new_with_dispersion(config, d, threads),
            None => OwnedDirect::new(config, threads),
        }
            .map_err(|e| invalid(format!("Direct admission: {e:?}")))?;
        Ok(Self {
            run,
            solve_counter: 0,
            propagation_wall_s: 0.,
        })
    }
    fn reset(&mut self) -> Result<(), ApiError> {
        self.run.reset();
        self.propagation_wall_s = 0.;
        Ok(())
    }
    /// Same scope as the CUDA resident update: loss, PEC and frequency values
    /// may change; anything else refuses and the caller rebuilds.
    fn update(&mut self, prepared: &PreparedScene) -> Result<(), ApiError> {
        let config = prepared.config();
        if !self.run.same_structure(&config) {
            return Err(invalid(
                "resident update requires identical structure; rebuild required",
            ));
        }
        Self::admit(&config)?;
        self.run
            .update_with_dispersion(config, prepared.dispersive.as_ref())
            .map_err(|e| invalid(format!("Direct admission: {e:?}")))?;
        self.solve_counter = 0;
        self.reset()
    }
    fn advance(&mut self, count: usize) -> Result<(), ApiError> {
        let fresh = self.run.state().completed_steps == 0;
        let start = Instant::now();
        self.run.advance(count).map_err(|_| invalid("step range"))?;
        self.propagation_wall_s += start.elapsed().as_secs_f64();
        if fresh {
            self.solve_counter += 1;
        }
        Ok(())
    }
    fn verify_finite(&self) -> Result<(), ApiError> {
        if self.run.is_finite() {
            Ok(())
        } else {
            Err(invalid("nonfinite native dynamic state"))
        }
    }
    fn outputs(&self) -> Outputs {
        let s = self.run.state();
        let endpoints = self.run.endpoints();
        Outputs {
            port: s.port,
            port_dft: s.port_dft.clone(),
            history: s.history.clone(),
            observer_dft: s.observer_dft.clone(),
            observer_samples: s.observer_samples.clone(),
            surface_dft: s.surface_dft.clone(),
            lumped_dft: s.lumped.dft.clone(),
            copper_state: s.copper.clone(),
            copper_electric_endpoint: endpoints.copper,
            port_electric_endpoint: endpoints.port,
            zero_electric_endpoint: endpoints.zero,
            completed_steps: s.completed_steps,
            solve_counter: self.solve_counter,
            propagation_wall_s: self.propagation_wall_s,
            // No GPU events exist on this device.
            propagation_gpu_s: 0.,
        }
    }
}

impl Engine {
    pub(crate) fn slabs(
        prepared: &PreparedScene, ptx: &str, cap: usize,
        policy: &metaclaw_harp::scene::multi_device::MultiDevice,
    ) -> Result<Self, ApiError> {
        let options = crate::multi_gpu::scene::PlanOptions {
            axis: policy.axis, max_cut_shift_cells: Some(policy.max_cut_shift_cells),
        };
        crate::multi_gpu::scene::SlabDirect32::new(prepared.config(), options, ptx, &policy.devices, cap)
            .map(|v| Self { owner: Owner::Slabs(v) })
    }
    pub(crate) fn multi_device_report(&self) -> Option<serde_json::Value> {
        match &self.owner {
            Owner::Slabs(v) => Some(v.report()),
            _ => None,
        }
    }
    pub(crate) fn direct_device(
        prepared: &SceneDeviceForward,
        ptx: &str,
        setup_ptx: &[u8],
        fallback: Option<&str>,
        device: i32,
        cap: usize,
    ) -> Result<Self, ApiError> {
        CudaDirect::from_device_forward_with_ptx_fallback(
            prepared,
            ptx,
            setup_ptx,
            fallback,
            device,
            Some(cap),
        )
        .map(|v| Self {
            owner: Owner::Direct(v),
        })
    }

    /// Replace incompatible Direct buffers while retaining the fenced native
    /// context and kernel modules. Allocation/graph costs remain explicit.
    pub(crate) fn rebuild_direct(
        self, prepared: &PreparedScene, ptx: &str, device: i32, cap: usize,
    ) -> Result<Self, ApiError> {
        let recycled = match self.owner {
            Owner::Direct(v) => v.storage.recycle()?,
            Owner::Local(v) => {
                v.close()?;
                return Err(invalid("resident Direct rebuild requires a Direct CUDA owner"));
            }
            Owner::Slabs(v) => {
                v.close()?;
                return Err(invalid("resident Direct rebuild requires a Direct CUDA owner"));
            }
            Owner::Cpu(_) => return Err(invalid("resident Direct rebuild requires a Direct CUDA owner")),
        };
        let storage = ResidentStorage::prepare_recycled(prepared.config(),
            prepared.dispersive.as_ref(), ptx, device, cap, recycled)?;
        CudaDirect::from_storage(storage).map(|v| Self { owner: Owner::Direct(v) })
    }

    pub(crate) fn rebuild_direct_device(
        self, prepared: &SceneDeviceForward, ptx: &str, setup: &[u8],
        fallback: Option<&str>, device: i32, cap: usize,
    ) -> Result<Self, ApiError> {
        let recycled = match self.owner {
            Owner::Direct(v) => v.storage.recycle()?,
            Owner::Local(v) => {
                v.close()?;
                return Err(invalid("resident Direct rebuild requires a Direct CUDA owner"));
            }
            Owner::Slabs(v) => {
                v.close()?;
                return Err(invalid("resident Direct rebuild requires a Direct CUDA owner"));
            }
            Owner::Cpu(_) => return Err(invalid("resident Direct rebuild requires a Direct CUDA owner")),
        };
        let storage = ResidentStorage::prepare_device_recycled(prepared,
            ptx, setup, fallback, device, cap, recycled)?;
        CudaDirect::from_storage(storage).map(|v| Self { owner: Owner::Direct(v) })
    }

    pub(crate) fn setup_timings(&self) -> Option<&serde_json::Value> {
        match &self.owner {
            Owner::Direct(v) => v.setup_timings(),
            _ => None,
        }
    }

    pub(crate) fn preparation_timings(&self) -> Option<&serde_json::Value> {
        match &self.owner {
            Owner::Direct(v) => Some(v.preparation_timings()),
            _ => None,
        }
    }

    pub(crate) fn can_update_device(&self, prepared: &SceneDeviceForward) -> Result<bool, ApiError> {
        match &self.owner {
            Owner::Direct(v) => v.storage.can_update_device(prepared),
            _ => Ok(false),
        }
    }

    /// Admission-only check. A false result permits an explicit close/rebuild;
    /// an update error after a true result is a failure, never a retry signal.
    pub(crate) fn can_update(&self, prepared: &PreparedScene) -> Result<bool, ApiError> {
        match &self.owner {
            Owner::Direct(v) => v.storage.can_update_with_dispersion(
                prepared.config(), prepared.dispersive.as_ref()),
            Owner::Cpu(v) => {
                CpuDirect::admit(&prepared.config())?;
                Ok(v.run.same_structure(&prepared.config()))
            }
            Owner::Local(_) | Owner::Slabs(_) => Ok(false),
        }
    }

    pub(crate) fn update_scene(&mut self, prepared: &PreparedScene) -> Result<(), ApiError> {
        match &mut self.owner {
            Owner::Direct(v) => v.storage.update_scene_with_dispersion(
                prepared.config(), prepared.dispersive.as_ref()),
            Owner::Cpu(v) => v.update(prepared),
            Owner::Local(_) | Owner::Slabs(_) => Err(invalid("Scene reuse requires a Direct owner.")),
        }
    }

    pub(crate) fn update_scene_device(&mut self, prepared: &SceneDeviceForward) -> Result<(), ApiError> {
        match &mut self.owner {
            Owner::Direct(v) => v.storage.update_scene_device(prepared),
            _ => Err(invalid("Scene device reuse requires a Direct CUDA owner.")),
        }
    }

    pub(crate) fn update_device(&mut self, prepared: &SceneDeviceForward) -> Result<(), ApiError> {
        match &mut self.owner {
            Owner::Direct(v) => v.update_device(prepared),
            _ => Err(invalid("device setup update requires a Direct CUDA owner")),
        }
    }

    pub(crate) fn direct(
        prepared: &PreparedScene,
        ptx: &str,
        device: i32,
        cap: usize,
    ) -> Result<Self, ApiError> {
        let run = match &prepared.dispersive {
            Some(d) => CudaDirect::new_with_dispersion(prepared.config(), d, ptx, device, Some(cap)),
            None => CudaDirect::new_with_allocation_cap(prepared.config(), ptx, device, Some(cap)),
        };
        run.map(|v| {
            Self {
                owner: Owner::Direct(v),
            }
        })
    }
    /// Direct on the host CPU; `cap` bounds the owned host arrays.
    pub(crate) fn cpu(
        prepared: &PreparedScene,
        threads: Threads,
        cap: usize,
    ) -> Result<Self, ApiError> {
        CpuDirect::new(prepared, threads, cap).map(|v| Self {
            owner: Owner::Cpu(Box::new(v)),
        })
    }
    pub(crate) fn local(
        prepared: &PreparedModes<'_>,
        mode: Mode,
        ptx: Ptx<'_>,
        device: i32,
        cap: usize,
    ) -> Result<Self, ApiError> {
        if mode == Mode::Direct || (mode == Mode::Reduced && !prepared.is_reduction()) {
            return Err(invalid(
                "local mode has no admitted executable representation",
            ));
        }
        let plan = prepared.plan().map_err(invalid)?;
        let maps = if mode == Mode::Reduced {
            Some(
                plan.project(prepared.basis(), prepared.rank())
                    .map_err(|e| invalid(format!("local projection: {e:?}")))?,
            )
        } else {
            None
        };
        LocalGraph::new(&plan, maps.as_ref(), ptx, device, Some(cap)).map(|v| Self {
            owner: Owner::Local(v),
        })
    }
    /// Retarget one request's fenced common storage. Every mode-specific graph
    /// and allocation is explicitly retired; new factors never inherit state.
    /// An incompatible forward closes the old owner before constructing anew.
    pub(crate) fn reconfigure(
        self,
        prepared: &PreparedScene,
        local: Option<&PreparedModes<'_>>,
        mode: Mode,
        ptx: Ptx<'_>,
        device: i32,
        cap: usize,
    ) -> Result<(Self, bool), ApiError> {
        let mut storage = match self.owner {
            Owner::Direct(v) => v.into_storage()?,
            Owner::Local(v) => v.into_storage()?,
            Owner::Cpu(_) => return Err(invalid("CUDA mode rebind requires a CUDA owner")),
            Owner::Slabs(v) => {
                v.close()?;
                return Err(invalid(metaclaw_harp::scene::multi_device::MODE_REFUSAL));
            }
        };
        let mut config = local.map_or_else(|| prepared.config(), PreparedModes::config);
        if local.is_some() {
            config.packed_cpml = true;
        }
        // Mode bindings omit ca/cb so a legacy owner may otherwise appear
        // compatible with a new dispersive material that needs pole storage.
        if prepared.dispersive.is_some() || !storage.can_rebind_mode(config) {
            storage.close()?;
            return match local {
                None => Self::direct(prepared, ptx.fields, device, cap),
                Some(local) => Self::local(local, mode, ptx, device, cap),
            }
            .map(|engine| (engine, false));
        }
        storage.update_mode(config)?;
        let engine = match local {
            None => CudaDirect::from_storage(storage).map(|v| Self {
                owner: Owner::Direct(v),
            }),
            Some(local) => Self::local_from_storage(local, mode, ptx, storage),
        }?;
        Ok((engine, true))
    }
    fn local_from_storage(
        prepared: &PreparedModes<'_>,
        mode: Mode,
        ptx: Ptx<'_>,
        storage: ResidentStorage,
    ) -> Result<Self, ApiError> {
        if mode == Mode::Direct || (mode == Mode::Reduced && !prepared.is_reduction()) {
            return Err(invalid(
                "local mode has no admitted executable representation",
            ));
        }
        let plan = prepared.plan().map_err(invalid)?;
        let maps = if mode == Mode::Reduced {
            Some(
                plan.project(prepared.basis(), prepared.rank())
                    .map_err(|e| invalid(format!("local projection: {e:?}")))?,
            )
        } else {
            None
        };
        LocalGraph::from_storage(&plan, maps.as_ref(), ptx, storage).map(|v| Self {
            owner: Owner::Local(v),
        })
    }
    pub(crate) fn take_common_preparation_s(&mut self) -> f64 {
        match &mut self.owner {
            Owner::Direct(v) => v.take_common_preparation_s(),
            Owner::Local(v) => v.take_common_preparation_s(),
            Owner::Cpu(_) | Owner::Slabs(_) => 0.,
        }
    }
    /// CPU sweep partitions `[electric, magnetic]`; `None` on a GPU owner.
    pub(crate) fn cpu_partitions(&self) -> Option<[usize; 2]> {
        match &self.owner {
            Owner::Cpu(v) => Some(v.run.sweep_partitions()),
            _ => None,
        }
    }
    pub(crate) fn reset(&mut self) -> Result<(), ApiError> {
        match &mut self.owner {
            Owner::Direct(v) => v.reset(),
            Owner::Slabs(v) => v.reset(),
            Owner::Local(v) => v.reset(),
            Owner::Cpu(v) => v.reset(),
        }
    }

    /// Begin a scene forward with a request-local solve counter.
    pub(crate) fn reset_scene_forward(&mut self) -> Result<(), ApiError> {
        match &mut self.owner {
            Owner::Direct(v) => v.storage.solve_counter = 0,
            Owner::Cpu(v) => v.solve_counter = 0,
            Owner::Local(_) | Owner::Slabs(_) => return Err(invalid("scene forward reset requires Direct mode")),
        }
        self.reset()
    }
    /// Resident Direct update; local modes always rebuild.
    pub(crate) fn update(&mut self, prepared: &PreparedScene) -> Result<(), ApiError> {
        match &mut self.owner {
            Owner::Direct(v) => v.update_with_dispersion(prepared.config(), prepared.dispersive.as_ref()),
            Owner::Local(_) => Err(invalid("local modes rebuild per forward")),
            Owner::Slabs(_) => Err(invalid("Coupled slabs rebuild per changed forward.")),
            Owner::Cpu(v) => v.update(prepared),
        }
    }
    pub(crate) fn advance(&mut self, n: usize) -> Result<(), ApiError> {
        match &mut self.owner {
            Owner::Direct(v) => v.advance(n),
            Owner::Slabs(v) => v.advance(n),
            Owner::Local(v) => v.advance(n),
            Owner::Cpu(v) => v.advance(n),
        }
    }
    pub(crate) fn verify_finite(&self) -> Result<(), ApiError> {
        match &self.owner {
            Owner::Direct(v) => v.verify_finite(),
            Owner::Slabs(_) => Ok(()), // Slab compact output verifies each native owner.
            Owner::Local(v) => v.verify_finite(),
            Owner::Cpu(v) => v.verify_finite(),
        }
    }
    pub(crate) fn outputs(&self) -> Result<Outputs, ApiError> {
        match &self.owner {
            Owner::Direct(v) => v.outputs(),
            Owner::Slabs(v) => v.outputs(),
            Owner::Local(v) => v.outputs(),
            Owner::Cpu(v) => Ok(v.outputs()),
        }
    }
    /// Observe the same completed Direct target on either execution device.
    /// Local modes are refused even when their qualification fell back to
    /// Direct; request-mode admission is performed before owner construction.
    pub(crate) fn duration_readback(&mut self) -> Result<Readback, ApiError> {
        match &mut self.owner {
            Owner::Direct(v) => v.duration_readback(),
            Owner::Slabs(_) => Err(invalid(metaclaw_harp::scene::multi_device::DURATION_REFUSAL)),
            Owner::Local(_) => Err(invalid(
                "Automatic duration requires explicit Direct propagation",
            )),
            Owner::Cpu(v) => {
                let state = v.run.state();
                if state.port[4] != state.completed_steps as f64 {
                    return Err(invalid("automatic-duration native step counter"));
                }
                let mut readback = Readback::from_state(
                    state,
                    v.run.config().frequencies.len(),
                );
                readback.electric_energy += v.run.polarization_energy();
                Ok(readback)
            }
        }
    }
    /// Inspect memory through the resident context, without creating a probe context.
    pub(crate) fn resource_snapshot(&self) -> Result<Option<crate::driver::DeviceResources>, ApiError> {
        match &self.owner {
            Owner::Direct(v) => v.resource_snapshot().map(Some),
            Owner::Local(v) => v.resource_snapshot().map(Some),
            Owner::Cpu(_) | Owner::Slabs(_) => Ok(None),
        }
    }
    pub(crate) fn allocated_bytes(&self) -> usize {
        match &self.owner {
            Owner::Direct(v) => v.allocated_bytes(),
            Owner::Slabs(v) => v.allocated_bytes(),
            Owner::Local(v) => v.allocated_bytes(),
            Owner::Cpu(v) => v.run.owned_bytes(),
        }
    }
    pub(crate) fn limit_retained_allocation(&mut self, cap: usize) -> Result<(), ApiError> {
        match &mut self.owner {
            Owner::Direct(v) => v.storage.limit_retained_allocation(cap),
            Owner::Local(v) if v.allocated_bytes() > cap => Err(invalid("live resident capacity exceeds device cap")),
            Owner::Cpu(v) if v.run.owned_bytes() > cap => Err(invalid("live resident capacity exceeds host cap")),
            Owner::Slabs(_) => Err(invalid("Scene reuse requires a single-device owner.")),
            _ => Ok(()),
        }
    }
    pub(crate) fn initialization_timing(&self) -> Option<crate::driver::InitializationTiming> {
        match &self.owner {
            Owner::Direct(v) => Some(v.initialization_timing()),
            Owner::Local(v) => Some(v.initialization_timing()),
            Owner::Cpu(_) | Owner::Slabs(_) => None,
        }
    }
    pub(crate) fn kernel_loads(&self) -> &[crate::driver::KernelLoad] {
        match &self.owner {
            Owner::Direct(v) => v.kernel_loads(),
            Owner::Local(v) => v.kernel_loads(),
            Owner::Cpu(_) | Owner::Slabs(_) => &[],
        }
    }
    pub(crate) fn close(self) -> Result<(), ApiError> {
        match self.owner {
            Owner::Direct(v) => v.close(),
            Owner::Slabs(v) => v.close(),
            Owner::Local(v) => v.close(),
            // Host arrays only: dropping them is the complete release.
            Owner::Cpu(v) => {
                drop(v);
                Ok(())
            }
        }
    }
}

#[cfg(test)]
mod cpu_tests {
    use super::*;
    use crate::scene_output::SceneOutputs;
    use metaclaw_harp::{
        direct::{Direct, Threads},
        scene::ScenePlan,
    };
    use serde_json::{Value, json};

    fn scene() -> Value {
        let a: Vec<_> = (0..=12).map(|i| i as f64 * 0.001).collect();
        json!({"schema":"metaclaw.antenna-scene/1","id":"cpu-engine-test","revision":0,"name":"CPU engine regression","units":"m","provenance":{"scope":"unqualified small algebra fixture"},
            "materials":[{"id":"substrate","epsilon_r":3.2,"mu_r":1.,"loss":{"kind":"loss_tangent","tan_delta":0.02,"model":"per_frequency"}}],
            "dielectrics":[{"id":"board","material_id":"substrate","bounds_m":[0.002,0.005,0.002,0.005,0.002,0.004]}],
            "conductors":[
                {"id":"negative","kind":"sheet","role":"fixed","bounds_m":[0.002,0.005,0.002,0.003,0.004,0.004]},
                {"id":"positive","kind":"sheet","role":"fixed","bounds_m":[0.002,0.005,0.004,0.005,0.004,0.004]}],
            "initial_conductor_ids":[],"ports":[{"id":"P1","type":"lumped","reference_ohm":50,"positive_conductor_ids":["positive"],"negative_conductor_ids":["negative"],"sheet_bounds_m":[0.004,0.005,0.003,0.004,0.004,0.004],"integration_line_m":[[0.0045,0.004,0.004],[0.0045,0.003,0.004]],"deembed_m":0}],
            "frequencies_hz":[1e9,2e9,3e9],"targets":[{"id":"band","start_hz":1e9,"stop_hz":3e9,"max_s11_db":-10,"weight":1}],"mesh":{"axes_m":{"x":a,"y":a,"z":a},"pml_cells":1},"boundary":{"type":"open","padding_m":0.001}})
    }

    fn bits(a: impl IntoIterator<Item = f64>, b: impl IntoIterator<Item = f64>) -> bool {
        a.into_iter()
            .map(f64::to_bits)
            .eq(b.into_iter().map(f64::to_bits))
    }

    /// Engine::Cpu runs the worker's forward loop (resident update or rebuild,
    /// reset, 16-step blocks); its outputs equal a sequential Direct bit for
    /// bit with the CUDA owner's counters, and the scene collector accepts them.
    #[test]
    fn cpu_engine_outputs_match_sequential_direct_and_collect() {
        let observer = json!({"schema":"metaclaw.harp-field-observer/1","points":[{"id":"p","position_m":[0.0072,0.0072,0.0072]}],"components":["Ex","Ey","Ez","Hx","Hy","Hz"],"frequencies_hz":[2e9],"source_floor_abs_v_s":1e-30,"source_floor_relative":1e-6,"available_power_w":1.0,"max_accumulator_bytes":1048576});
        for (settings, resident) in [
            (json!({"duration_ns":0.05}), [false, true, true]),
            (
                json!({"duration_ns":0.05,"field_observer":observer}),
                [false, false, false],
            ),
        ] {
            let plan = ScenePlan::from_request(&scene(), None, &settings).unwrap();
            assert_eq!(plan.forward_count(), 3);
            let mut collected = SceneOutputs::new(&plan).unwrap();
            let mut engine: Option<Engine> = None;
            for (index, expected_resident) in resident.into_iter().enumerate() {
                let prepared = plan.prepare_forward(index).unwrap();
                let mut reference =
                    Direct::with_threads(prepared.config(), Threads::exact(1).unwrap()).unwrap();
                reference.advance(plan.steps_per_forward()).unwrap();
                let updated = engine.as_mut().is_some_and(|e| e.update(&prepared).is_ok());
                assert_eq!(updated, expected_resident, "{settings} forward {index}");
                if !updated {
                    if let Some(old) = engine.take() {
                        old.close().unwrap();
                    }
                    engine = Some(
                        Engine::cpu(&prepared, Threads::exact(4).unwrap(), usize::MAX).unwrap(),
                    );
                }
                let e = engine.as_mut().unwrap();
                e.reset().unwrap();
                let mut steps = 0;
                while steps < plan.steps_per_forward() {
                    let block = (plan.steps_per_forward() - steps).min(16);
                    e.advance(block).unwrap();
                    steps += block;
                }
                assert!(e.advance(1).is_err());
                e.verify_finite().unwrap();
                assert_eq!(e.cpu_partitions(), Some([4, 4]));
                let raw = e.outputs().unwrap();
                let s = reference.state();
                let ends = reference.endpoints();
                assert!(bits(raw.port, s.port));
                assert!(bits(
                    raw.port_dft.iter().flat_map(|z| [z.re, z.im]),
                    s.port_dft.iter().flat_map(|z| [z.re, z.im])
                ));
                assert!(bits(
                    raw.history.iter().flatten().copied(),
                    s.history.iter().flatten().copied()
                ));
                assert!(bits(
                    raw.observer_dft.iter().flat_map(|z| [z.re, z.im]),
                    s.observer_dft.iter().flat_map(|z| [z.re, z.im])
                ));
                assert!(bits(
                    raw.surface_dft.iter().flat_map(|z| [z.re, z.im]),
                    s.surface_dft.iter().flat_map(|z| [z.re, z.im])
                ));
                assert_eq!(raw.observer_samples, s.observer_samples);
                assert!(bits(raw.copper_state.clone(), s.copper.clone()));
                assert_eq!(raw.copper_electric_endpoint, ends.copper);
                assert_eq!(raw.port_electric_endpoint, ends.port);
                assert_eq!(raw.zero_electric_endpoint, ends.zero);
                assert_eq!(raw.port_electric_endpoint.len(), prepared.indices.len());
                assert_eq!(raw.completed_steps, plan.steps_per_forward());
                assert_eq!(raw.solve_counter, 1);
                assert_eq!(raw.propagation_gpu_s, 0.);
                assert!(raw.propagation_wall_s > 0.);
                collected
                    .collect(
                        &plan,
                        &prepared,
                        &raw,
                        "cpu-engine",
                        0.,
                        e.allocated_bytes(),
                    )
                    .unwrap();
            }
            engine.take().unwrap().close().unwrap();
            let path = std::env::temp_dir().join(format!(
                "metaclaw-cpu-engine-{}-{}",
                std::process::id(),
                settings.get("field_observer").is_some()
            ));
            std::fs::create_dir(&path).unwrap();
            let result = collected.write(&plan, "cpu-engine", &path).unwrap();
            assert_eq!(result["status"], "completed");
            assert_eq!(result["s11"].as_array().unwrap().len(), 3);
            std::fs::remove_dir_all(path).unwrap();
        }
    }

    #[test]
    fn cpu_engine_refuses_cap_and_rebuilds_on_structure_change() {
        let plan = ScenePlan::from_request(&scene(), None, &json!({"duration_ns":0.05})).unwrap();
        let prepared = plan.prepare_forward(0).unwrap();
        let error = Engine::cpu(&prepared, Threads::Auto, 1024).err().unwrap();
        assert!(format!("{error:?}").contains("allocation cap"));
        let mut engine = Engine::cpu(&prepared, Threads::Auto, usize::MAX).unwrap();
        let other = ScenePlan::from_request(&scene(), None, &json!({"duration_ns":0.06})).unwrap();
        assert!(engine.update(&other.prepare_forward(0).unwrap()).is_err());
        engine.close().unwrap();
    }

    #[test]
    fn cpu_duration_readback_preserves_partial_trajectory_and_reset() {
        let plan = ScenePlan::from_request(&scene(), None, &json!({"duration_ns":0.1})).unwrap();
        let prepared = plan.prepare_forward(0).unwrap();
        let mut engine = Engine::cpu(&prepared, Threads::exact(2).unwrap(), usize::MAX).unwrap();
        let bytes = engine.allocated_bytes();
        let mut reference =
            Direct::with_threads(prepared.config(), Threads::exact(1).unwrap()).unwrap();
        for count in [1, 11, 17] {
            engine.advance(count).unwrap();
            reference.advance(count).unwrap();
            let actual = engine.duration_readback().unwrap();
            let expected = Readback::from_state(reference.state(), prepared.frequencies.len());
            assert_eq!(actual, expected);
            assert_eq!(engine.allocated_bytes(), bytes);
        }
        engine.reset().unwrap();
        engine.advance(29).unwrap();
        assert_eq!(
            engine.duration_readback().unwrap(),
            Readback::from_state(reference.state(), prepared.frequencies.len())
        );
        engine.close().unwrap();
    }

    #[test]
    fn cpu_default_dispersion_collects_one_forward_and_monitors_pole_energy() {
        let mut input = scene();
        input["materials"][0]["loss"].as_object_mut().unwrap().remove("model");
        let observer = json!({"schema":"metaclaw.harp-field-observer/1","points":[{"id":"p","position_m":[0.0072,0.0072,0.0072]}],"components":["Ex","Ey","Ez","Hx","Hy","Hz"],"frequencies_hz":[2e9],"source_floor_abs_v_s":1e-30,"source_floor_relative":1e-6,"available_power_w":1.0,"max_accumulator_bytes":1048576});
        for fields in [false, true] {
            let mut settings = json!({"duration_ns":0.1});
            if fields { settings["field_observer"] = observer.clone(); }
            let plan = ScenePlan::from_request(&input, None, &settings).unwrap();
            assert_eq!(plan.forward_count(), 1);
            let prepared = plan.prepare_forward(0).unwrap();
            assert!(prepared.dispersive.is_some());
            if fields { assert_eq!(prepared.observer_frequencies, vec![2e9]); }
            let mut reference = prepared.direct(Threads::exact(1).unwrap()).unwrap();
            let mut engine = Engine::cpu(&prepared, Threads::exact(4).unwrap(), usize::MAX).unwrap();
            let bytes = engine.allocated_bytes();
            for count in [1, 11, 17] {
                engine.advance(count).unwrap();
                reference.advance(count).unwrap();
                let mut expected = Readback::from_state(reference.state(), prepared.frequencies.len());
                expected.electric_energy += reference.polarization_energy();
                assert_eq!(engine.duration_readback().unwrap(), expected);
                assert_eq!(engine.allocated_bytes(), bytes);
            }
            let remaining = plan.steps_per_forward() - 29;
            engine.advance(remaining).unwrap();
            reference.advance(remaining).unwrap();
            engine.verify_finite().unwrap();
            let raw = engine.outputs().unwrap();
            let state = reference.state();
            assert!(bits(raw.port, state.port));
            assert!(bits(raw.port_dft.iter().flat_map(|v|[v.re,v.im]), state.port_dft.iter().flat_map(|v|[v.re,v.im])));
            assert!(bits(raw.history.iter().flatten().copied(), state.history.iter().flatten().copied()));
            assert!(bits(raw.observer_dft.iter().flat_map(|v|[v.re,v.im]), state.observer_dft.iter().flat_map(|v|[v.re,v.im])));
            assert_eq!(raw.observer_samples, state.observer_samples);
            assert_eq!(raw.completed_steps, plan.steps_per_forward());
            assert_eq!(raw.solve_counter, 1);
            let mut collected = SceneOutputs::new(&plan).unwrap();
            collected.collect(&plan, &prepared, &raw, "cpu-default-dispersion", 0., bytes).unwrap();
            let path = std::env::temp_dir().join(format!("metaclaw-cpu-default-dispersion-{}-{fields}", std::process::id()));
            std::fs::create_dir(&path).unwrap();
            let result = collected.write(&plan, "cpu-default-dispersion", &path).unwrap();
            assert_eq!(result["status"], "completed");
            assert_eq!(result["s11"].as_array().unwrap().len(), 3);
            std::fs::remove_dir_all(path).unwrap();
            engine.reset().unwrap();
            reference.reset();
            engine.advance(29).unwrap();
            reference.advance(29).unwrap();
            let mut expected = Readback::from_state(reference.state(), prepared.frequencies.len());
            expected.electric_energy += reference.polarization_energy();
            assert_eq!(engine.duration_readback().unwrap(), expected);
            assert_eq!(engine.allocated_bytes(), bytes);
            engine.close().unwrap();
        }
    }
}
