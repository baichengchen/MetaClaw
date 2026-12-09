//! Physical local-mode selection using fresh same-device full trajectories.
//! Numerical mode equivalence is distinct from antenna/continuum accuracy.
//! Proof is held in memory and bound to the immutable prepared model, PTX,
//! device, storage representation and source floors. No saved proof import.
pub use super::local::Ptx;
pub use super::local::{GpuCheckpoint, NativeMapReadback};
use super::{CudaDirect, Outputs, local::LocalGraph, storage::invalid};
use metaclaw_contracts::ApiError;
use metaclaw_harp::{
    direct::Config,
    local_coupling::{
        physical::PreparedRankOne,
        qualification::{self, Mode, ModeTrial, OutputView, SourceFloors, Spectra},
    },
};
use std::time::Instant;

/// A bounded resource choice, separately admitted by the process coordinator.
/// This library does not inspect or terminate foreign GPU processes.
#[derive(Clone, Copy, Debug)]
pub struct Resources {
    pub device: i32,
    pub maximum_allocation_bytes: usize,
    pub packed_cpml: bool,
}
impl Resources {
    fn validate(self) -> Result<(), ApiError> {
        if self.device < 0 || self.maximum_allocation_bytes == 0 {
            return Err(invalid(
                "explicit device and nonzero allocation cap required",
            ));
        }
        Ok(())
    }
}
struct Kernels {
    fields: String,
    local: String,
    hybrid: String,
}
impl Kernels {
    fn new(ptx: Ptx<'_>) -> Result<Self, ApiError> {
        if [ptx.fields, ptx.local, ptx.hybrid]
            .iter()
            .any(|p| p.is_empty() || p.contains('\0'))
        {
            return Err(invalid("complete Rust field/local/hybrid PTX required"));
        }
        Ok(Self {
            fields: ptx.fields.into(),
            local: ptx.local.into(),
            hybrid: ptx.hybrid.into(),
        })
    }
    fn borrow(&self) -> Ptx<'_> {
        Ptx {
            fields: &self.fields,
            local: &self.local,
            hybrid: &self.hybrid,
        }
    }
}

/// Only `qualify` creates this proof. It runs fresh references and closes each
/// native owner before returning; CPU or diagnostic receipts cannot create it.
pub struct GpuSelection<'a> {
    prepared: &'a PreparedRankOne,
    kernels: Kernels,
    resources: Resources,
    floors: SourceFloors,
    basis: Vec<f64>,
    rank: usize,
    selected: Mode,
    trials: Vec<ModeTrial>,
    qualification_steps: usize,
    qualification_wall_s: f64,
}
impl<'a> GpuSelection<'a> {
    pub fn qualify(
        prepared: &'a PreparedRankOne,
        requested: Mode,
        floors: SourceFloors,
        ptx: Ptx<'_>,
        resources: Resources,
    ) -> Result<Self, ApiError> {
        Self::qualify_with(prepared, requested, floors, ptx, resources, |resident| {
            resident.advance(resident.config.pulse.len())?;
            let output = resident.outputs()?;
            if output.solve_counter != 1 {
                return Err(invalid("fresh reference solve counter is not one"));
            }
            Ok((compact_spectra(resident.config, &output, floors)?, None))
        })
    }
    pub(super) fn qualify_with(
        prepared: &'a PreparedRankOne,
        requested: Mode,
        floors: SourceFloors,
        ptx: Ptx<'_>,
        resources: Resources,
        mut evaluate: impl FnMut(&mut GpuResident<'_>) -> Result<(Spectra, Option<f64>), ApiError>,
    ) -> Result<Self, ApiError> {
        resources.validate()?;
        floors
            .validate()
            .map_err(|e| invalid(format!("source floors: {e:?}")))?;
        prepared
            .validate_power_roster()
            .map_err(|e| invalid(format!("physical powers: {e:?}")))?;
        if requested == Mode::Direct {
            return Err(invalid(
                "Direct uses its existing owner; local qualification requires Hybrid or Reduced",
            ));
        }
        let started = Instant::now();
        let kernels = Kernels::new(ptx)?;
        let plan = prepared
            .plan_with(resources.packed_cpml)
            .map_err(|e| invalid(format!("physical local plan: {e:?}")))?;
        let n = plan.electric_indices().len();
        let mut proof = Self {
            prepared,
            kernels,
            resources,
            floors,
            basis: Vec::new(),
            rank: n,
            selected: Mode::Direct,
            trials: Vec::new(),
            qualification_steps: 0,
            qualification_wall_s: 0.,
        };
        if requested == Mode::Reduced {
            let choice = plan
                .operator()
                .select_basis(!prepared.partition().interior_nodes().is_empty())
                .map_err(|e| invalid(format!("complete input basis: {e:?}")))?;
            if !choice.is_reduction() {
                proof.qualification_wall_s = started.elapsed().as_secs_f64();
                return Ok(proof);
            }
            proof.basis = choice.basis().to_vec();
            proof.rank = choice.rank();
        } else {
            proof.basis = (0..n * n).map(|i| f64::from(i / n == i % n)).collect();
        }
        let mut runs = Vec::new();
        for mode in [Mode::Direct, Mode::Hybrid, Mode::Reduced] {
            if mode == Mode::Reduced && proof.rank == n {
                continue;
            }
            let run_start = Instant::now();
            let mut resident = proof.create(mode)?;
            let output = evaluate(&mut resident);
            let close = resident.close();
            let (values, evaluation_s) = closed_result(output, close)?;
            runs.push((
                mode,
                values,
                evaluation_s.unwrap_or_else(|| run_start.elapsed().as_secs_f64()),
            ));
        }
        let limit = if prepared.partition().interior_nodes().is_empty() {
            0.01
        } else {
            0.03
        };
        let (trials, selected) = select_trials(&runs, requested, limit)?;
        proof.qualification_steps = runs.len() * prepared.direct_config().pulse.len();
        proof.trials = trials;
        proof.selected = selected;
        proof.qualification_wall_s = started.elapsed().as_secs_f64();
        Ok(proof)
    }
    pub fn selected(&self) -> Mode {
        self.selected
    }
    pub fn trials(&self) -> &[ModeTrial] {
        &self.trials
    }
    pub fn qualification_steps(&self) -> usize {
        self.qualification_steps
    }
    /// Preparation, all reference construction/evaluation/readback/close and
    /// comparison; excludes durable user output, transport and physical compile.
    pub fn qualification_wall_s(&self) -> f64 {
        self.qualification_wall_s
    }
    pub fn local_trajectory_admitted(&self) -> bool {
        self.selected != Mode::Direct && !self.trials.is_empty()
    }
    /// Fresh zero-state resident. It cannot import reference or diagnostic state.
    pub fn resident(&self) -> Result<GpuResident<'_>, ApiError> {
        self.create(self.selected)
    }
    // Called only after the complete-output evaluator populated every trial's
    // clock. The ordinary raw qualification API never calls this selector.
    pub(super) fn select_fastest_admitted(&mut self) -> Result<(), ApiError> {
        self.selected = fastest_complete(&self.trials)?;
        Ok(())
    }
    fn create(&self, mode: Mode) -> Result<GpuResident<'_>, ApiError> {
        let resources = self.resources;
        let config = if mode == Mode::Direct {
            self.prepared.direct_config_with(resources.packed_cpml)
        } else {
            let mut c = self.prepared.hybrid_config();
            c.packed_cpml = resources.packed_cpml;
            c
        };
        let owner = if mode == Mode::Direct {
            Owner::Direct(CudaDirect::new_with_allocation_cap(
                config,
                &self.kernels.fields,
                resources.device,
                Some(resources.maximum_allocation_bytes),
            )?)
        } else {
            let plan = self
                .prepared
                .plan_with(resources.packed_cpml)
                .map_err(|e| invalid(format!("bound plan: {e:?}")))?;
            let maps = if mode == Mode::Reduced {
                Some(
                    plan.project(&self.basis, self.rank)
                        .map_err(|e| invalid(format!("bound basis: {e:?}")))?,
                )
            } else {
                None
            };
            Owner::Local(LocalGraph::new(
                &plan,
                maps.as_ref(),
                self.kernels.borrow(),
                resources.device,
                Some(resources.maximum_allocation_bytes),
            )?)
        };
        Ok(GpuResident {
            owner,
            config,
            prepared: self.prepared,
            floors: self.floors,
            mode,
            completed_steps: 0,
            started_solves: 0,
            failed: false,
        })
    }
}

fn fastest_complete(trials: &[ModeTrial]) -> Result<Mode, ApiError> {
    if trials.is_empty() {
        return Ok(Mode::Direct);
    }
    if trials
        .iter()
        .any(|t| !t.measured_evaluation_s.is_finite() || t.measured_evaluation_s <= 0.)
    {
        return Err(invalid(
            "positive complete-output costs required for Adaptive",
        ));
    }
    if !trials.iter().any(|t| t.mode == Mode::Hybrid && t.admitted) {
        return Ok(Mode::Direct);
    }
    Ok(trials
        .iter()
        .filter(|t| t.admitted)
        .min_by(|a, b| a.measured_evaluation_s.total_cmp(&b.measured_evaluation_s))
        .ok_or_else(|| invalid("no admitted mode"))?
        .mode)
}

fn select_trials(
    runs: &[(Mode, Spectra, f64)],
    requested: Mode,
    limit: f64,
) -> Result<(Vec<ModeTrial>, Mode), ApiError> {
    if runs.len() < 2
        || runs[0].0 != Mode::Direct
        || runs[1].0 != Mode::Hybrid
        || (runs.len() == 3 && runs[2].0 != Mode::Reduced)
        || runs.len() > 3
        || ![0.01, 0.03].contains(&limit)
    {
        return Err(invalid(
            "ordered fresh Direct/Hybrid/optional Reduced references required",
        ));
    }
    let mut trials = Vec::new();
    for (mode, values, seconds) in runs {
        if !seconds.is_finite() || *seconds < 0. {
            return Err(invalid("invalid measured evaluation clock"));
        }
        let direct = qualification::compare(&runs[0].1, values)
            .map_err(|e| invalid(format!("Direct mode comparison: {e:?}")))?;
        let hybrid = qualification::compare(&runs[1].1, values)
            .map_err(|e| invalid(format!("Hybrid mode comparison: {e:?}")))?;
        let admitted = *mode == Mode::Direct
            || [&direct, &hybrid]
                .iter()
                .all(|d| d.complex_s11_max <= limit && d.field_group_relative_max <= 0.05);
        trials.push(ModeTrial {
            mode: *mode,
            versus_direct: direct,
            versus_hybrid: hybrid,
            admitted,
            completed_steps: values.completed_steps,
            measured_evaluation_s: *seconds,
        });
    }
    let admitted = |m| trials.iter().any(|t| t.mode == m && t.admitted);
    let selected = if !admitted(Mode::Hybrid) {
        Mode::Direct
    } else if admitted(requested) {
        requested
    } else if requested == Mode::Reduced && admitted(Mode::Hybrid) {
        Mode::Hybrid
    } else {
        Mode::Direct
    };
    Ok((trials, selected))
}
fn compact_spectra(
    config: Config<'_>,
    out: &Outputs,
    floors: SourceFloors,
) -> Result<Spectra, ApiError> {
    qualification::spectra_outputs(
        config,
        OutputView {
            port: &out.port,
            port_dft: &out.port_dft,
            history: &out.history,
            copper: &out.copper_state,
            observer_dft: &out.observer_dft,
            observer_samples: &out.observer_samples,
            surface_dft: &out.surface_dft,
            completed_steps: out.completed_steps,
        },
        floors,
    )
    .map_err(|e| invalid(format!("complete compact outputs: {e:?}")))
}
fn closed_result<T>(
    result: Result<T, ApiError>,
    close: Result<(), ApiError>,
) -> Result<T, ApiError> {
    match (result, close) {
        (Ok(value), Ok(())) => Ok(value),
        (Err(error), Ok(())) => Err(error),
        (value, Err(error)) => Err(invalid(format!(
            "explicit native close failed: {error}; evaluation error: {}",
            value.err().map_or_else(|| "none".into(), |e| e.to_string())
        ))),
    }
}
enum Owner {
    Direct(CudaDirect),
    Local(LocalGraph),
}
/// Resident resources with unchanged Direct/shared local stages. No public
/// state import. Reset is fenced and mandatory before repeating a whole solve.
pub struct GpuResident<'a> {
    owner: Owner,
    config: Config<'a>,
    pub(super) prepared: &'a PreparedRankOne,
    floors: SourceFloors,
    mode: Mode,
    completed_steps: usize,
    started_solves: u64,
    failed: bool,
}
impl GpuResident<'_> {
    pub(super) fn started_solves(&self) -> u64 {
        self.started_solves
    }
    pub(super) fn invalidate(&mut self) {
        self.failed = true;
    }
    pub fn mode(&self) -> Mode {
        self.mode
    }
    pub fn allocated_bytes(&self) -> usize {
        match &self.owner {
            Owner::Direct(x) => x.allocated_bytes(),
            Owner::Local(x) => x.allocated_bytes(),
        }
    }
    pub fn completed_steps(&self) -> usize {
        self.completed_steps
    }
    /// Local-mode-only native readback. Direct remains under its existing API.
    pub fn native_local_maps(&self) -> Result<NativeMapReadback, ApiError> {
        match &self.owner {
            Owner::Local(x) => x.native_maps(),
            Owner::Direct(_) => Err(invalid("local map readback requires a local mode")),
        }
    }
    pub fn checkpoint(&self) -> Result<GpuCheckpoint, ApiError> {
        if self.failed {
            return Err(invalid("cannot checkpoint failed evaluation"));
        }
        match &self.owner {
            Owner::Local(x) => x.checkpoint(),
            Owner::Direct(_) => Err(invalid("checkpoint API currently requires a local mode")),
        }
    }
    /// Restores elapsed numerical state, retaining monotonic work/solve counters.
    /// Callers must label this as continuation, never an independent reference.
    pub fn restore(&mut self, checkpoint: &GpuCheckpoint) -> Result<(), ApiError> {
        let Owner::Local(local) = &mut self.owner else {
            return Err(invalid("checkpoint API currently requires a local mode"));
        };
        match local.restore(checkpoint) {
            Ok(()) => {
                self.completed_steps = checkpoint.completed_steps();
                self.failed = false;
                Ok(())
            }
            Err(error) => {
                // A failed ownership precheck leaves native state untouched;
                // partial driver failure remains poisoned by its local owner.
                self.failed |= local.require_valid().is_err();
                Err(error)
            }
        }
    }
    pub fn continuation_restores(&self) -> u64 {
        match &self.owner {
            Owner::Local(x) => x.restore_count(),
            Owner::Direct(_) => 0,
        }
    }
    pub fn advance(&mut self, count: usize) -> Result<(), ApiError> {
        if self.failed
            || count == 0
            || self
                .completed_steps
                .checked_add(count)
                .is_none_or(|x| x > self.config.pulse.len())
        {
            return Err(invalid("poisoned state or invalid step interval"));
        }
        let new_counter = if self.completed_steps == 0 {
            self.started_solves
                .checked_add(1)
                .ok_or_else(|| invalid("solve counter overflow"))?
        } else {
            self.started_solves
        };
        let result = match &mut self.owner {
            Owner::Direct(x) => x.advance(count),
            Owner::Local(x) => x.advance(count),
        };
        if result.is_err() {
            self.failed = true;
        } else {
            self.started_solves = new_counter;
            self.completed_steps += count;
        }
        result
    }
    pub fn reset(&mut self) -> Result<(), ApiError> {
        self.failed = true;
        match &mut self.owner {
            Owner::Direct(x) => x.reset(),
            Owner::Local(x) => x.reset(),
        }?;
        self.completed_steps = 0;
        self.failed = false;
        Ok(())
    }
    /// Only complete, fenced, finite outputs are admitted. Cu/power arrays and
    /// endpoint states remain independent; no loss is inferred from S11.
    pub fn outputs(&mut self) -> Result<Outputs, ApiError> {
        if self.failed || self.completed_steps != self.config.pulse.len() {
            return Err(invalid("complete fresh horizon required"));
        }
        let result = (|| {
            let out = match &self.owner {
                Owner::Direct(x) => {
                    x.verify_finite()?;
                    x.outputs()?
                }
                Owner::Local(x) => {
                    x.verify_finite()?;
                    x.outputs()?
                }
            };
            if out.completed_steps != self.completed_steps
                || out.solve_counter != self.started_solves
                || out.solve_counter == 0
            {
                return Err(invalid("native counter mismatch"));
            }
            compact_spectra(self.config, &out, self.floors)?;
            Ok(out)
        })();
        if result.is_err() {
            self.failed = true;
        }
        result
    }
    pub fn close(self) -> Result<(), ApiError> {
        match self.owner {
            Owner::Direct(x) => x.close(),
            Owner::Local(x) => x.close(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use metaclaw_harp::observe::Complex64;
    fn values(s: f64) -> Spectra {
        Spectra {
            s11: vec![Complex64 { re: s, im: 0. }],
            fields: vec![Complex64 { re: 1., im: 0. }],
            magnetic: vec![false],
            frequencies: vec![60e9],
            completed_steps: 12,
        }
    }
    #[test]
    fn adaptive_prices_only_complete_admitted_evaluations_and_preserves_ties() {
        let (mut trials, _) = select_trials(
            &[
                (Mode::Direct, values(0.), 2.),
                (Mode::Hybrid, values(0.001), 1.),
                (Mode::Reduced, values(0.2), 0.1),
            ],
            Mode::Reduced,
            0.01,
        )
        .unwrap();
        assert_eq!(fastest_complete(&trials).unwrap(), Mode::Hybrid);
        // A shorter propagation is irrelevant when extraction/delivery makes
        // its complete evaluation longer. Rejected Reduced never participates.
        trials[1].measured_evaluation_s = 3.;
        assert_eq!(fastest_complete(&trials).unwrap(), Mode::Direct);
        trials[1].measured_evaluation_s = 2.;
        assert_eq!(fastest_complete(&trials).unwrap(), Mode::Direct);
        trials[0].measured_evaluation_s = f64::NAN;
        assert!(fastest_complete(&trials).is_err());
        trials[0].measured_evaluation_s = 0.;
        assert!(fastest_complete(&trials).is_err());
        assert_eq!(fastest_complete(&[]).unwrap(), Mode::Direct);
    }
    #[test]
    fn failed_reduction_falls_back_only_to_a_qualified_reference() {
        let runs = [
            (Mode::Direct, values(0.), 1.),
            (Mode::Hybrid, values(0.004), 2.),
            (Mode::Reduced, values(0.02), 3.),
        ];
        let (trials, mode) = select_trials(&runs, Mode::Reduced, 0.01).unwrap();
        assert_eq!(mode, Mode::Hybrid);
        assert!(!trials[2].admitted);
        let runs = [
            (Mode::Direct, values(0.), 1.),
            (Mode::Hybrid, values(0.02), 2.),
            (Mode::Reduced, values(0.021), 3.),
        ];
        assert_eq!(
            select_trials(&runs, Mode::Reduced, 0.01).unwrap().1,
            Mode::Direct
        );
        assert_eq!(
            select_trials(&runs, Mode::Reduced, 0.03).unwrap().1,
            Mode::Reduced
        );
        // A reduced response between two mismatching references cannot bypass
        // the original prerequisite that the full-local reference passes.
        let runs = [
            (Mode::Direct, values(0.), 1.),
            (Mode::Hybrid, values(0.016), 2.),
            (Mode::Reduced, values(0.008), 3.),
        ];
        assert_eq!(
            select_trials(&runs, Mode::Reduced, 0.01).unwrap().1,
            Mode::Direct
        );
    }
    #[test]
    fn missing_mismatched_reference_or_cleanup_failure_cannot_admit() {
        assert!(select_trials(&[(Mode::Direct, values(0.), 1.)], Mode::Hybrid, 0.01).is_err());
        let mut wrong = values(0.);
        wrong.completed_steps = 11;
        assert!(
            select_trials(
                &[(Mode::Direct, values(0.), 1.), (Mode::Hybrid, wrong, 1.)],
                Mode::Hybrid,
                0.01
            )
            .is_err()
        );
        assert!(closed_result(Ok(1), Err(invalid("fence failure"))).is_err());
        assert!(closed_result::<()>(Err(invalid("evaluation failure")), Ok(())).is_err());
        assert_eq!(closed_result(Ok(4), Ok(())).unwrap(), 4);
        assert!(
            Resources {
                device: 0,
                maximum_allocation_bytes: 0,
                packed_cpml: true
            }
            .validate()
            .is_err()
        );
    }
}
