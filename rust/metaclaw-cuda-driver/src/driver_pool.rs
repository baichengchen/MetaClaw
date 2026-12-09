//! Pure capacity selection and explicit receipt for the Direct-only reuse pool.
use serde::Serialize;

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct ReusePoolSnapshot {
    pub capacity_bytes: usize,
    pub pooled_bytes: usize,
    pub reused_allocations: usize,
    pub allocated_growth_bytes: usize,
    pub evicted_bytes: usize,
    pub memory_pressure_evictions: usize,
    pub retirement_fence_verified: bool,
}

pub(super) fn best_fit(capacities: impl Iterator<Item = usize>, requested: usize) -> Option<usize> {
    capacities
        .enumerate()
        .filter(|(_, capacity)| *capacity >= requested)
        .min_by_key(|(_, capacity)| *capacity)
        .map(|(index, _)| index)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn best_fit_reuses_only_sufficient_capacity_and_preserves_larger_buffers() {
        assert_eq!(best_fit([64, 8, 32].into_iter(), 9), Some(2));
        assert_eq!(best_fit([64, 8, 32].into_iter(), 8), Some(1));
        assert_eq!(best_fit([64, 8, 32].into_iter(), 65), None);
        assert_eq!(best_fit([].into_iter(), 1), None);
    }
}
