//! Immutable Schur preparation reuse, with exact local operator bindings.
//! Reuses no dynamic field, basis admission, trajectory proof or timing result.
use super::{LocalOperator, hybrid::HybridError};
use crate::{Layout, direct::Config};
use std::sync::Arc;

#[derive(Clone, PartialEq)]
pub(super) struct Binding {
    layout: Layout,
    electric: Vec<usize>,
    magnetic: Vec<usize>,
    electric_coefficients: Vec<[u32; 3]>,
    magnetic_coefficients: Vec<u32>,
    loss: Vec<u64>,
}
impl Binding {
    pub(super) fn new(
        config: Config<'_>,
        electric: &[usize],
        magnetic: &[usize],
        loss: &[f64],
    ) -> Self {
        let c = config.coefficients;
        Self {
            layout: config.layout,
            electric: electric.to_vec(),
            magnetic: magnetic.to_vec(),
            electric_coefficients: electric
                .iter()
                .map(|&i| [c.ie[i].to_bits(), c.ca[i].to_bits(), c.cb[i].to_bits()])
                .collect(),
            magnetic_coefficients: magnetic.iter().map(|&i| c.sh[i].to_bits()).collect(),
            loss: loss.iter().map(|x| x.to_bits()).collect(),
        }
    }
}
#[derive(Clone)]
pub struct LocalPreparation {
    pub(super) binding: Binding,
    pub(super) operator: Arc<LocalOperator>,
}
impl LocalPreparation {
    pub fn local_states(&self) -> usize {
        self.operator.n
    }
    pub fn shares_factor_storage(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.operator, &other.operator)
    }
    pub(super) fn reuse(
        &self,
        binding: &Binding,
        dt: f64,
        curl: &[f64],
        source: &[f64],
    ) -> Result<Arc<LocalOperator>, HybridError> {
        let exact = |a: &[f64], b: &[f64]| {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits())
        };
        if binding != &self.binding
            || dt.to_bits() != self.operator.dt.to_bits()
            || !exact(curl, &self.operator.curl)
            || !exact(source, &self.operator.source_geometry)
        {
            return Err(HybridError::FactorBinding);
        }
        Ok(Arc::clone(&self.operator))
    }
}
