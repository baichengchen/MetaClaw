//! Original native_response/1 node-star partition, independent of propagation.
//! The physical caller supplies the compiled grid and original FP64 rank-one
//! port geometry. Uniform electric/trace ports are a different equation.
use super::{
    MAX_LOCAL_STATES,
    hybrid::{HybridError, Metrics, Plan},
};
use crate::{
    Error, Layout,
    direct::{Config, Port},
    physical::PhysicalMesh,
};

pub const TRAJECTORY_COMPLEX_S_LIMIT: f64 = 0.03;

#[derive(Clone, Debug)]
pub struct Partition {
    electric: Vec<usize>,
    source: Vec<f64>,
    nodes: Vec<[usize; 3]>,
}
impl Partition {
    /// None keeps the original port-only partition. Some requires 1..512
    /// unique strict-interior nodes. The union, including all feed edges, is
    /// capped at512 electric states exactly as antenna_response.partition.
    pub fn prepare(
        layout: Layout,
        pec: &[u8],
        port_indices: &[usize],
        port_geometry: &[f64],
        nodes: Option<&[[usize; 3]]>,
    ) -> Result<Self, Error> {
        layout.validate()?;
        if pec.len() != layout.count(true)
            || port_indices.is_empty()
            || port_indices.len() != port_geometry.len()
        {
            return Err(Error::Shape);
        }
        if port_geometry.iter().any(|x| !x.is_finite()) {
            return Err(Error::NonFinite);
        }
        let mut electric = port_indices.to_vec();
        electric.sort_unstable();
        if electric.windows(2).any(|w| w[0] == w[1]) {
            return Err(Error::DuplicateIndex);
        }
        if electric.iter().any(|&i| i >= pec.len()) {
            return Err(Error::InvalidIndex);
        }
        if electric.iter().any(|&i| pec[i] != 0) {
            return Err(Error::Overlap);
        }
        let mut retained = Vec::new();
        if let Some(nodes) = nodes {
            if nodes.is_empty() || nodes.len() > MAX_LOCAL_STATES {
                return Err(Error::Shape);
            }
            for &node in nodes {
                if retained.contains(&node) {
                    return Err(Error::DuplicateIndex);
                }
                if node
                    .iter()
                    .enumerate()
                    .any(|(a, &x)| x <= 1 || x >= layout.v[a] as usize - 1)
                {
                    return Err(Error::InvalidGrid);
                }
                retained.push(node);
                for c in 0..3 {
                    for shift in [-1, 0] {
                        let mut grid = node.map(|x| x as i32);
                        grid[c] += shift;
                        let i = layout.electric_index(c, grid).ok_or(Error::InvalidIndex)?;
                        if pec[i] != 0 {
                            return Err(Error::Overlap);
                        }
                        electric.push(i);
                    }
                }
            }
        }
        electric.sort_unstable();
        electric.dedup();
        if electric.len() > MAX_LOCAL_STATES {
            return Err(Error::Shape);
        }
        let mut source = vec![0.; electric.len()];
        for (&i, &g) in port_indices.iter().zip(port_geometry) {
            source[electric.binary_search(&i).expect("retained feed")] = g;
        }
        Ok(Self {
            electric,
            source,
            nodes: retained,
        })
    }
    pub fn electric_indices(&self) -> &[usize] {
        &self.electric
    }
    pub fn source_geometry(&self) -> &[f64] {
        &self.source
    }
    pub fn interior_nodes(&self) -> &[[usize; 3]] {
        &self.nodes
    }

    /// Bind independently compiled SI metrics to the exact provided config.
    /// All FP64->FP32 coefficient, loss, port, CPML, Cu and observer checks run
    /// in Plan::prepare. No mode/source waveform is silently substituted.
    pub fn bind<'a>(
        &self,
        mesh: &PhysicalMesh,
        config: Config<'a>,
    ) -> Result<Plan<'a>, HybridError> {
        self.bind_with_cache(mesh, config, None)
    }
    pub fn bind_with_cache<'a>(
        &self,
        mesh: &PhysicalMesh,
        config: Config<'a>,
        cache: Option<&super::preparation::LocalPreparation>,
    ) -> Result<Plan<'a>, HybridError> {
        if mesh.layout != config.layout || mesh.pec != config.coefficients.pec {
            return Err(HybridError::GeometryBinding);
        }
        if !matches!(config.port, Port::RankOne { .. }) {
            return Err(HybridError::UnsupportedPort);
        }
        Plan::prepare_with_cache(
            config,
            &self.electric,
            Metrics {
                widths: &mesh.widths,
                sh: &mesh.sh,
                ie: &mesh.ie,
                loss: &mesh.loss,
                source: &self.source,
            },
            cache,
        )
    }
}
