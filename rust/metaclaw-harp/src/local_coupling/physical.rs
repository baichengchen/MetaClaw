//! Explicit physical rank-one local-mode preparation. This entrypoint compiles
//! a selected legacy rank-one Thevenin port; it never converts a prepared
//! uniform/trace-port design or changes the frozen installed Direct profiles.
use super::{
    hybrid::{HybridError, Plan, integer_source},
    partition::Partition,
    preparation::LocalPreparation,
};
use crate::{
    Error,
    compiled::{GaussianSource, PhysicalInput, PreparedPhysical},
    direct::{Config, Port},
};

pub struct PreparedRankOne {
    physical: PreparedPhysical,
    partition: Partition,
    local_pulse: Vec<f64>,
    source: GaussianSource,
    poles: Vec<f64>,
    local_preparation: Option<LocalPreparation>,
}
impl PreparedRankOne {
    /// The caller explicitly selects rank-one physics by this constructor.
    /// A single_trace request fails: its transverse constraint and load are not
    /// the original local Schur equation. Uniform source fields are not imposed.
    pub fn compile(
        input: PhysicalInput<'_>,
        nodes: Option<&[[usize; 3]]>,
    ) -> Result<Self, HybridError> {
        Self::compile_with_cache(input, nodes, None)
    }
    /// Independently compile a candidate; exact compatible local factors may
    /// share storage. Every dynamic state and complete-trajectory proof is new.
    pub fn compile_reusing(
        input: PhysicalInput<'_>,
        nodes: Option<&[[usize; 3]]>,
        previous: &Self,
    ) -> Result<Self, HybridError> {
        Self::compile_with_cache(input, nodes, previous.local_preparation.as_ref())
    }
    fn compile_with_cache(
        input: PhysicalInput<'_>,
        nodes: Option<&[[usize; 3]]>,
        cache: Option<&LocalPreparation>,
    ) -> Result<Self, HybridError> {
        if input.single_trace {
            return Err(HybridError::UnsupportedPort);
        }
        let source = input.source;
        let poles = input.poles.to_vec();
        let local_pulse = integer_source(
            input.steps,
            input.dt,
            source.amplitude,
            source.frequency_hz,
            source.width_hz,
            source.phase,
        )?;
        let mut physical = PreparedPhysical::compile(input)?;
        // Shared preparation registered independent flux, dielectric and Cu
        // samples first. Original rank-one mode has no uniform/zero-mode monitors.
        let end = physical.power.mode_start;
        physical.power.indices.truncate(end);
        physical.power.magnetic.truncate(end);
        physical.power.scales.truncate(end);
        physical.power.zero_start = end;
        if !physical.port.zero_indices.is_empty() {
            return Err(HybridError::UnsupportedPort);
        }
        let partition = Partition::prepare(
            physical.mesh.layout,
            &physical.mesh.pec,
            &physical.port.indices,
            &physical.port.g_geometry,
            nodes,
        )?;
        let mut result = Self {
            physical,
            partition,
            local_pulse,
            source,
            poles,
            local_preparation: cache.cloned(),
        };
        // Includes local Cu/CPML/material/source/output checks. Subsequent plan
        // creation borrows the exact same immutable factors, with no refactor.
        let prepared = result.plan()?.local_preparation();
        result.local_preparation = Some(prepared);
        Ok(result)
    }
    pub fn physical(&self) -> &PreparedPhysical {
        &self.physical
    }
    pub fn local_preparation(&self) -> &LocalPreparation {
        self.local_preparation
            .as_ref()
            .expect("compiled local preparation")
    }
    pub fn source(&self) -> GaussianSource {
        self.source
    }
    pub fn poles(&self) -> &[f64] {
        &self.poles
    }
    pub fn partition(&self) -> &Partition {
        &self.partition
    }
    pub fn direct_config(&self) -> Config<'_> {
        self.direct_config_with(false)
    }
    pub fn direct_config_with(&self, packed_cpml: bool) -> Config<'_> {
        let mut config = self
            .physical
            .config_with(packed_cpml, crate::direct::ModalReduction::Sequential);
        config.port = Port::RankOne {
            indices: &self.physical.port.indices,
            g: &self.physical.port.g,
        };
        config
    }
    pub fn hybrid_config(&self) -> Config<'_> {
        let mut config = self.direct_config();
        config.pulse = &self.local_pulse;
        config
    }
    pub fn plan(&self) -> Result<Plan<'_>, HybridError> {
        self.plan_with(false)
    }
    pub fn plan_with(&self, packed_cpml: bool) -> Result<Plan<'_>, HybridError> {
        let mut config = self.hybrid_config();
        config.packed_cpml = packed_cpml;
        self.partition
            .bind_with_cache(&self.physical.mesh, config, self.local_preparation.as_ref())
    }
    /// Independent power roster remains available through physical().power;
    /// no closure or loss is inferred from the incident/reflected difference.
    pub fn validate_power_roster(&self) -> Result<(), Error> {
        let p = &self.physical.power;
        if p.loss_start > p.skin_start
            || p.skin_start > p.mode_start
            || p.indices.len() != p.mode_start
            || p.zero_start != p.mode_start
        {
            return Err(Error::Shape);
        }
        Ok(())
    }
}
