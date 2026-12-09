//! Lossless storage deduplication of solid-slab conductive E spectra only.
//!
//! Full 3D propagation and all plane observations remain unchanged. Every
//! original support must pass a bitwise, every-sample device guard before any
//! compact result is usable. Power virtually expands the original support
//! ordering and weights; this module applies no spectral normalization.
use metaclaw_harp::floquet::{contract::ModelKind, modal::C, solver::Plan};

#[derive(Clone, Debug)]
pub struct UniformLossGroup {
    pub component: usize,
    pub z_index: usize,
    pub representative_original_support: usize,
    pub support_count: usize,
    /// Metadata only. Power deliberately uses each original weight/order.
    pub summed_sigma_dv: f64,
}

#[derive(Clone, Debug)]
pub struct UniformLossPlan {
    /// Original canonical component*Nxyz+cell indices, in original order.
    pub original_indices: Vec<u64>,
    /// First original support of each complete (component,z) group.
    pub representative_indices: Vec<u64>,
    pub support_group: Vec<u32>,
    pub original_weights: Vec<f64>,
    pub groups: Vec<UniformLossGroup>,
    pub nxy: usize,
    /// Unique strided device writers, each scanning at most 256 supports.
    pub guard_groups: usize,
}

impl UniformLossPlan {
    /// Other model kinds remain on the original, uncompressed observer.
    pub fn from_plan(plan: &Plan) -> Result<Option<Self>, String> {
        let g = &plan.request.grid;
        Self::build(plan.request.control, [g.nx, g.ny, g.nz], &plan.loss_indices)
    }

    fn build(
        kind: ModelKind,
        [nx, ny, nz]: [usize; 3],
        supports: &[(usize, usize, f64)],
    ) -> Result<Option<Self>, String> {
        if kind != ModelKind::SolidLossySlab {
            return Ok(None);
        }
        let nxy = nx.checked_mul(ny).ok_or("uniform loss Nxy overflow")?;
        let cells = nxy.checked_mul(nz).ok_or("uniform loss cell overflow")?;
        if nxy == 0 || cells == 0 || cells > u32::MAX as usize {
            return Err("uniform loss requires positive admitted u32 field extent".into());
        }
        if supports.is_empty() || supports.len() > u32::MAX as usize {
            return Err("uniform loss requires positive admitted u32 support extent".into());
        }
        let mut value = Self {
            original_indices: Vec::with_capacity(supports.len()),
            representative_indices: Vec::new(),
            support_group: Vec::with_capacity(supports.len()),
            original_weights: Vec::with_capacity(supports.len()),
            groups: Vec::new(),
            nxy,
            guard_groups: supports.len().div_ceil(256),
        };
        let mut previous = None;
        for (ordinal, &(component, cell, weight)) in supports.iter().enumerate() {
            if component >= 3 || cell >= cells || !weight.is_finite() || weight <= 0.0 {
                return Err("invalid canonical uniform loss support/weight".into());
            }
            if previous.is_some_and(|key| key >= (component, cell)) {
                return Err(
                    "uniform loss supports must be strictly unique canonical c/q order".into(),
                );
            }
            previous = Some((component, cell));
            let z_index = cell / nxy;
            let xy = cell % nxy;
            let flattened = component
                .checked_mul(cells)
                .and_then(|v| v.checked_add(cell))
                .and_then(|v| u64::try_from(v).ok())
                .ok_or("uniform loss flattened index overflow")?;
            if value
                .groups
                .last()
                .is_none_or(|g| (g.component, g.z_index) != (component, z_index))
            {
                if value.groups.last().is_some_and(|g| g.support_count != nxy) || xy != 0 {
                    return Err(
                        "uniform loss group must contain every XY support from its first cell"
                            .into(),
                    );
                }
                value.groups.push(UniformLossGroup {
                    component,
                    z_index,
                    representative_original_support: ordinal,
                    support_count: 0,
                    summed_sigma_dv: 0.0,
                });
                value.representative_indices.push(flattened);
            }
            let group_id = value.groups.len() - 1;
            let group = &mut value.groups[group_id];
            if xy != group.support_count {
                return Err("uniform loss group has missing or repeated XY support".into());
            }
            group.support_count += 1;
            group.summed_sigma_dv += weight;
            if !group.summed_sigma_dv.is_finite() {
                return Err("uniform loss grouped weight overflow".into());
            }
            value.original_indices.push(flattened);
            value
                .support_group
                .push(u32::try_from(group_id).map_err(|_| "uniform loss group overflow")?);
            value.original_weights.push(weight);
        }
        if value.groups.last().is_none_or(|g| g.support_count != nxy)
            || value.groups.len().checked_mul(nxy) != Some(supports.len())
        {
            return Err("uniform loss final group/coverage is incomplete".into());
        }
        Ok(Some(value))
    }

    pub fn compact_entries(&self, frequencies: usize) -> Result<usize, String> {
        if frequencies == 0 {
            return Err("uniform loss requires at least one frequency".into());
        }
        self.groups
            .len()
            .checked_mul(frequencies)
            .ok_or("uniform loss compact extent overflow".into())
    }

    fn validate_compact(&self, compact: &[C], frequencies: usize) -> Result<(), String> {
        if compact.len() != self.compact_entries(frequencies)? {
            return Err("uniform loss compact spectrum shape mismatch".into());
        }
        if compact
            .iter()
            .any(|v| !v.re.is_finite() || !v.im.is_finite())
        {
            return Err("nonfinite uniform loss spectra".into());
        }
        Ok(())
    }

    /// Exact original raw spectral-watts loop: no 2/T, P_inc or second sigma.
    /// This may be called only after all per-step device guard flags are clear.
    pub fn spectral_watts(&self, compact: &[C], frequencies: usize) -> Result<Vec<f64>, String> {
        self.spectral_watts_bounded(compact, frequencies, || Ok(()))
    }

    /// Check cancellation/resources once before each frequency and after all.
    /// There is no per-support callback or change to the raw floating loop.
    pub fn spectral_watts_bounded(
        &self,
        compact: &[C],
        frequencies: usize,
        mut guard: impl FnMut() -> Result<(), String>,
    ) -> Result<Vec<f64>, String> {
        self.validate_compact(compact, frequencies)?;
        let count = self.groups.len();
        let mut output = vec![0.0; frequencies];
        for (fi, watts) in output.iter_mut().enumerate() {
            guard()?;
            for (q, &weight) in self.original_weights.iter().enumerate() {
                let v = compact[fi * count + self.support_group[q] as usize];
                let re = v.re;
                let im = v.im;
                *watts += 0.5 * weight * (re * re + im * im);
            }
            if !watts.is_finite() {
                return Err("nonfinite uniform loss spectral watts".into());
            }
        }
        guard()?;
        Ok(output)
    }

    /// Bounded test-only-use expansion; normal power never allocates this array.
    pub fn expand_for_diagnostic(
        &self,
        compact: &[C],
        frequencies: usize,
        max_entries: usize,
    ) -> Result<Vec<C>, String> {
        self.validate_compact(compact, frequencies)?;
        let total = self
            .original_indices
            .len()
            .checked_mul(frequencies)
            .ok_or("uniform loss diagnostic extent overflow")?;
        if total > max_entries {
            return Err("uniform loss diagnostic expansion exceeds explicit bound".into());
        }
        let mut output = Vec::new();
        output
            .try_reserve_exact(total)
            .map_err(|e| format!("uniform loss diagnostic allocation: {e}"))?;
        for fi in 0..frequencies {
            for &group in &self.support_group {
                output.push(compact[fi * self.groups.len() + group as usize]);
            }
        }
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn supports() -> Vec<(usize, usize, f64)> {
        [(0, 1), (0, 2), (1, 1), (2, 1)]
            .into_iter()
            .flat_map(|(c, z)| {
                (0..6).map(move |xy| (c, z * 6 + xy, (c + z + xy + 1) as f64 * 1e-14))
            })
            .collect()
    }
    fn plan() -> UniformLossPlan {
        UniformLossPlan::build(ModelKind::SolidLossySlab, [3, 2, 5], &supports())
            .unwrap()
            .unwrap()
    }

    #[test]
    fn only_slab_with_complete_unique_ordered_groups_is_eligible() {
        let p = plan();
        assert_eq!(p.groups.len(), 4);
        assert_eq!(p.nxy, 6);
        assert_eq!(p.guard_groups, 1);
        assert_eq!(p.representative_indices, [6, 12, 36, 66]);
        assert_eq!(
            p.support_group,
            (0..4).flat_map(|g| [g; 6]).collect::<Vec<_>>()
        );
        for kind in [ModelKind::Empty, ModelKind::Screen, ModelKind::SolidPec] {
            assert!(
                UniformLossPlan::build(kind, [3, 2, 5], &supports())
                    .unwrap()
                    .is_none()
            );
        }
        let bad = |s: Vec<(usize, usize, f64)>| {
            assert!(UniformLossPlan::build(ModelKind::SolidLossySlab, [3, 2, 5], &s).is_err());
        };
        let mut s = supports();
        s.remove(2);
        bad(s);
        let mut s = supports();
        s.remove(0);
        bad(s);
        let mut s = supports();
        s.pop();
        bad(s);
        let mut s = supports();
        s.swap(1, 2);
        bad(s);
        let mut s = supports();
        s[1] = s[0];
        bad(s);
        let mut s = supports();
        s[0].0 = 3;
        bad(s);
        let mut s = supports();
        s[0].1 = 30;
        bad(s);
        for weight in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let mut s = supports();
            s[0].2 = weight;
            bad(s);
        }
        assert!(UniformLossPlan::build(ModelKind::SolidLossySlab, [0, 2, 5], &supports()).is_err());
        assert!(
            UniformLossPlan::build(ModelKind::SolidLossySlab, [usize::MAX, 2, 5], &supports())
                .is_err()
        );
    }

    #[test]
    fn virtual_power_and_bounded_expansion_preserve_original_bits_and_weights() {
        let p = plan();
        let frequencies = 3;
        let compact: Vec<C> = (0..frequencies * p.groups.len())
            .map(|i| C::new(i as f64 + 0.3, -0.2 - i as f64 * 0.17))
            .collect();
        let full = p.expand_for_diagnostic(&compact, frequencies, 72).unwrap();
        let mut expected = vec![0.0; frequencies];
        for (fi, watts) in expected.iter_mut().enumerate() {
            for (q, &weight) in p.original_weights.iter().enumerate() {
                let v = full[fi * p.original_weights.len() + q];
                let re = v.re;
                let im = v.im;
                *watts += 0.5 * weight * (re * re + im * im);
            }
        }
        assert_eq!(
            p.spectral_watts(&compact, frequencies)
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert!(p.expand_for_diagnostic(&compact, frequencies, 71).is_err());
        assert!(p.spectral_watts(&compact[..11], frequencies).is_err());
        assert!(p.spectral_watts(&[], 0).is_err());
        let mut bad = compact;
        bad[0].re = f64::NAN;
        assert!(p.spectral_watts(&bad, frequencies).is_err());
    }

    #[test]
    fn reduction_callbacks_are_bounded_and_fail_without_mutating_inputs() {
        let p = plan();
        let frequencies = 3;
        let compact: Vec<C> = (0..frequencies * p.groups.len())
            .map(|i| C::new(i as f64 + 0.3, -0.2 - i as f64 * 0.17))
            .collect();
        let original_bits: Vec<_> = compact
            .iter()
            .map(|v| (v.re.to_bits(), v.im.to_bits()))
            .collect();
        let weight_bits: Vec<_> = p.original_weights.iter().map(|v| v.to_bits()).collect();
        let expected = p.spectral_watts(&compact, frequencies).unwrap();
        let mut calls = 0;
        let actual = p
            .spectral_watts_bounded(&compact, frequencies, || {
                calls += 1;
                Ok(())
            })
            .unwrap();
        assert_eq!(calls, frequencies + 1);
        assert_eq!(
            actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        for fail_at in [1, 2, frequencies + 1] {
            let mut calls = 0;
            let error = p
                .spectral_watts_bounded(&compact, frequencies, || {
                    calls += 1;
                    if calls == fail_at {
                        Err("cancelled by test guard".into())
                    } else {
                        Ok(())
                    }
                })
                .unwrap_err();
            assert_eq!(error, "cancelled by test guard");
            assert_eq!(calls, fail_at);
            assert_eq!(
                compact
                    .iter()
                    .map(|v| (v.re.to_bits(), v.im.to_bits()))
                    .collect::<Vec<_>>(),
                original_bits
            );
            assert_eq!(
                p.original_weights
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                weight_bits
            );
        }
    }
}
