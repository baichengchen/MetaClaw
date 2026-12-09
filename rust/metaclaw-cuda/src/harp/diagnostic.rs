//! Staged GPU local-mode admission. This API cannot admit production output.
//! Borrows the exact CPU plan/maps and shares Direct's resident GPU owner.
use super::{Outputs, storage::invalid};
use metaclaw_contracts::ApiError;
use metaclaw_harp::{
    direct::Config,
    local_coupling::{
        ReducedMaps,
        hybrid::{Hybrid, InitialFields, Plan},
    },
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Intent {
    Diagnostic,
    Production,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Admission {
    pub local_states: usize,
    pub rank: usize,
    pub reduced: bool,
    pub diagnostic_only: bool,
    pub production_qualified: bool,
}

fn envelope(config: Config<'_>, local_states: usize, intent: Intent) -> Result<(), ApiError> {
    if intent != Intent::Diagnostic {
        return Err(invalid(
            "Hybrid production admission unavailable: no physical input-span/trajectory qualification",
        ));
    }
    if local_states == 0
        || local_states > 32
        || config.layout.count(true) + config.layout.count(false) > 10000
        || config.pulse.is_empty()
        || config.pulse.len() > 32
        || config.frequencies.is_empty()
    {
        return Err(invalid("bounded diagnostic dimensions/clock required"));
    }
    if config
        .observer
        .is_some_and(|o| o.frequencies != config.frequencies)
    {
        return Err(invalid("GPU observers require the same frequency vector"));
    }
    Ok(())
}

/// Source-level preparation only, before CUDA context or allocation creation.
/// A borrowed map must belong to this exact plan; basis shape/orthogonality was
/// checked by Plan::project, and CPU Hybrid checks the operator identity.
pub fn admit<'a>(
    plan: &'a Plan<'a>,
    maps: Option<&'a ReducedMaps<'a>>,
    intent: Intent,
) -> Result<Admission, ApiError> {
    envelope(plan.config(), plan.electric_indices().len(), intent)?;
    drop(Hybrid::new(plan, maps).map_err(|e| invalid(format!("local mode admission: {e:?}")))?);
    Ok(Admission {
        local_states: plan.electric_indices().len(),
        rank: maps.map_or(plan.electric_indices().len(), ReducedMaps::rank),
        reduced: maps.is_some(),
        diagnostic_only: true,
        production_qualified: false,
    })
}

pub use super::local::{DiagnosticState, GpuCheckpoint, NativeMapReadback, Ptx};

/// Bounded diagnostic; arbitrary basis fixtures cannot admit a runtime mode.
pub struct CudaHybridDiagnostic<'a> {
    graph: super::local::LocalGraph,
    validator: Hybrid<'a>,
    admission: Admission,
    layout: metaclaw_harp::Layout,
}
impl<'a> CudaHybridDiagnostic<'a> {
    pub fn new(
        plan: &'a Plan<'a>,
        maps: Option<&'a ReducedMaps<'a>>,
        intent: Intent,
        ptx: Ptx<'_>,
        device: i32,
    ) -> Result<Self, ApiError> {
        let admission = admit(plan, maps, intent)?;
        let validator = Hybrid::new(plan, maps)
            .map_err(|e| invalid(format!("local initial validator: {e:?}")))?;
        let graph =
            super::local::LocalGraph::new(plan, maps, ptx, device, Some(64 * 2usize.pow(20)))?;
        Ok(Self {
            graph,
            validator,
            admission,
            layout: plan.config().layout,
        })
    }
    pub fn admission(&self) -> &Admission {
        &self.admission
    }
    pub fn allocated_bytes(&self) -> usize {
        self.graph.allocated_bytes()
    }
    pub fn native_maps(&self) -> Result<NativeMapReadback, ApiError> {
        self.graph.native_maps()
    }
    pub fn checkpoint(&self) -> Result<GpuCheckpoint, ApiError> {
        self.graph.checkpoint()
    }
    pub fn restore(&mut self, checkpoint: &GpuCheckpoint) -> Result<(), ApiError> {
        self.graph.restore(checkpoint)
    }
    pub fn restore_count(&self) -> u64 {
        self.graph.restore_count()
    }
    pub fn total_advanced_steps(&self) -> u64 {
        self.graph.total_advanced_steps()
    }
    pub fn reset(&mut self) -> Result<(), ApiError> {
        self.graph.reset()?;
        self.validator.reset();
        Ok(())
    }
    pub fn initialize_fields(&mut self, initial: InitialFields<'_>) -> Result<(), ApiError> {
        self.validator
            .initialize_fields(InitialFields {
                e: initial.e,
                h: initial.h,
                he: initial.he,
                hh: initial.hh,
                copper: initial.copper,
                reduced: initial.reduced,
            })
            .map_err(|e| invalid(format!("local initial state: {e:?}")))?;
        self.graph.initialize_fields(initial)
    }
    pub fn advance(&mut self, count: usize) -> Result<(), ApiError> {
        self.graph.advance(count)
    }
    pub fn verify_finite(&self) -> Result<(), ApiError> {
        self.graph.verify_finite()
    }
    pub fn outputs(&self) -> Result<Outputs, ApiError> {
        self.graph.outputs()
    }
    /// Diagnostic readback expands packed history into original dense order.
    pub fn diagnostic_state(&self) -> Result<DiagnosticState, ApiError> {
        let mut state = self.graph.diagnostic_state()?;
        if let Some(packed) = self.validator.packed_cpml() {
            for (electric, values) in [(true, &mut state.fields.he), (false, &mut state.fields.hh)]
            {
                let n = self.layout.count(electric);
                *values = (0..2 * n)
                    .map(|i| {
                        packed
                            .slot(&self.layout, i % n, i / n, electric)
                            .map_or(0., |j| values[j])
                    })
                    .collect();
            }
        }
        Ok(state)
    }
    pub fn close(self) -> Result<(), ApiError> {
        self.graph.close()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use metaclaw_harp::{
        Layout, YeeCoefficients,
        direct::{Copper, Observer, Port, SurfaceMonitor},
        local_coupling::hybrid::Metrics,
    };
    struct Input {
        l: Layout,
        widths: Vec<f32>,
        sh: Vec<f32>,
        ie: Vec<f32>,
        ca: Vec<f32>,
        cb: Vec<f32>,
        profiles: Vec<f32>,
        pec: Vec<u8>,
        fw: Vec<f64>,
        fh: Vec<f64>,
        fi: Vec<f64>,
        loss: Vec<f64>,
    }
    impl Input {
        fn new() -> Self {
            let l = Layout::new([4, 4, 4]).unwrap();
            let ne = l.count(true);
            let nh = l.count(false);
            Self {
                l,
                widths: vec![1.; 12],
                sh: vec![1.; nh],
                ie: vec![1.; ne],
                ca: vec![1.; ne],
                cb: vec![0.01; ne],
                profiles: (0..l.profile_rows()).flat_map(|_| [1., 0., 1.]).collect(),
                pec: vec![0; ne],
                fw: vec![1.; 12],
                fh: vec![1.; nh],
                fi: vec![1.; ne],
                loss: vec![0.; ne],
            }
        }
        fn config(&self) -> Config<'_> {
            Config {
                layout: self.l,
                coefficients: YeeCoefficients {
                    widths: &self.widths,
                    sh: &self.sh,
                    ie: &self.ie,
                    ca: &self.ca,
                    cb: &self.cb,
                    profiles: &self.profiles,
                    pec: &self.pec,
                },
                dt: 0.01,
                pulse: &[0.1, 0.2],
                frequencies: &[1.],
                resistance: 50.,
                port: Port::RankOne {
                    indices: &[0],
                    g: &[0.2],
                },
                copper: None,
                observer: None,
                surface: None,
                packed_cpml: false,
                lumped_elements: &[],
            }
        }
        fn plan(&self) -> Plan<'_> {
            Plan::prepare(
                self.config(),
                &[0],
                Metrics {
                    widths: &self.fw,
                    sh: &self.fh,
                    ie: &self.fi,
                    loss: &self.loss,
                    source: &[0.2],
                },
            )
            .unwrap()
        }
    }
    #[test]
    fn diagnostic_token_never_admits_production_and_borrows_exact_config() {
        let input = Input::new();
        let plan = input.plan();
        let maps = plan.project(&[1.], 1).unwrap();
        let direct = admit(&plan, None, Intent::Diagnostic).unwrap();
        let reduced = admit(&plan, Some(&maps), Intent::Diagnostic).unwrap();
        assert!(!direct.reduced);
        assert!(reduced.reduced);
        assert!(direct.diagnostic_only && reduced.diagnostic_only);
        assert!(!direct.production_qualified && !reduced.production_qualified);
        assert!(admit(&plan, None, Intent::Production).is_err());
        assert!(admit(&plan, Some(&maps), Intent::Production).is_err());
        assert_eq!(plan.config().coefficients.cb.as_ptr(), input.cb.as_ptr());
        assert_eq!(maps.basis(), &[1.]);
    }
    #[test]
    fn cross_plan_and_invalid_bases_refuse_before_any_device_creation() {
        let input = Input::new();
        let a = input.plan();
        let b = input.plan();
        let maps = a.project(&[1.], 1).unwrap();
        assert!(admit(&b, Some(&maps), Intent::Diagnostic).is_err());
        for basis in [&[][..], &[2.][..], &[f64::NAN][..]] {
            assert!(a.project(basis, 1).is_err());
        }
        assert!(a.project(&[1.], 0).is_err());
        assert!(a.project(&[1., 0.], 2).is_err());
    }
    #[test]
    fn supported_outputs_and_unsupported_storage_observer_clocks() {
        let input = Input::new();
        let base = input.config();
        let mut c = base;
        c.copper = Some(Copper {
            indices: &[],
            alpha: &[],
            beta: &[],
            coupling: &[],
        });
        assert!(envelope(c, 1, Intent::Diagnostic).is_ok());
        assert!(metaclaw_harp::direct::Direct::new(c).is_err());
        c = base;
        c.surface = Some(SurfaceMonitor {
            indices: &[],
            magnetic: &[],
            scales: &[],
        });
        assert!(envelope(c, 1, Intent::Diagnostic).is_ok());
        c = base;
        c.packed_cpml = true;
        assert!(envelope(c, 1, Intent::Diagnostic).is_ok());
        c = base;
        c.observer = Some(Observer {
            offsets: &[0],
            indices: &[],
            coefficients: &[],
            magnetic: &[],
            frequencies: &[2.],
        });
        assert!(envelope(c, 1, Intent::Diagnostic).is_err());
        c = base;
        c.pulse = &[];
        assert!(envelope(c, 1, Intent::Diagnostic).is_err());
        assert!(envelope(base, 0, Intent::Diagnostic).is_err());
        assert!(envelope(base, 33, Intent::Diagnostic).is_err());
    }
}
