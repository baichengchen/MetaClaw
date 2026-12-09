//! Explicit halo-gathered Yee half steps on a legacy-admitted resident grid.
//!
//! Each tile reads copied global-neighbor halos and owns disjoint output samples.
//! CPML profiles retain global coordinates; internal tile faces have no PML.
//! This adapter proves transport/staggering parity. It still keeps the complete
//! fields and coefficients resident, does not support distributed execution,
//! does not lift Layout's limits, and is not a new whole-scene runtime route.
use crate::{
    Error, Layout, YeeCoefficients,
    tiled_grid::{Bounds64, Field, GlobalYee64, TilePlan64},
    yee::convolution,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SweepReceipt {
    pub updated_samples: u64,
    pub copied_samples: u64,
    pub peak_halo_bytes: u64,
}
struct GhostBlock {
    bounds: Bounds64,
    dims: [u64; 3],
    values: Vec<[f32; 2]>,
}
impl GhostBlock {
    fn get(&self, point: [u64; 3]) -> Result<[f32; 2], Error> {
        if !self.bounds.contains(point) {
            return Err(Error::InvalidIndex);
        }
        let q: [u64; 3] = core::array::from_fn(|a| point[a] - self.bounds.start[a]);
        let i = (q[0] * self.dims[1] + q[1]) * self.dims[2] + q[2];
        self.values
            .get(usize::try_from(i).map_err(|_| Error::Overflow)?)
            .copied()
            .ok_or(Error::InvalidIndex)
    }
}
fn each(
    bounds: Bounds64,
    mut action: impl FnMut([u64; 3]) -> Result<(), Error>,
) -> Result<(), Error> {
    for x in bounds.start[0]..bounds.end[0] {
        for y in bounds.start[1]..bounds.end[1] {
            for z in bounds.start[2]..bounds.end[2] {
                action([x, y, z])?;
            }
        }
    }
    Ok(())
}

/// Reusable per-field halo transport. All allocation occurs in new(), before
/// a native time-step can mutate fields. The full domain remains resident.
pub struct HaloSweep32 {
    plan: TilePlan64,
    layout: Layout,
    field: Field,
    ghosts: [GhostBlock; 3],
    copied: u64,
    allocated: u64,
}
impl HaloSweep32 {
    pub fn new(
        plan: TilePlan64,
        layout: Layout,
        field: Field,
        max_halo_bytes: u64,
    ) -> Result<Self, Error> {
        layout.validate()?;
        let grid = plan.grid();
        if grid != GlobalYee64::new([layout.v[0] as u64, layout.v[1] as u64, layout.v[2] as u64])? {
            return Err(Error::InvalidGrid);
        }
        let mut capacity = [0usize; 3];
        let mut copied = 0u64;
        for tile in 0..plan.count() {
            for (c, maximum) in capacity.iter_mut().enumerate() {
                let count = plan
                    .read_halo(tile, field.opposite(), c)
                    .ok_or(Error::InvalidIndex)?
                    .count()?;
                *maximum = (*maximum).max(usize::try_from(count).map_err(|_| Error::Overflow)?);
                copied = copied.checked_add(count).ok_or(Error::Overflow)?;
            }
        }
        let requested = capacity
            .iter()
            .try_fold(0u64, |n, &v| n.checked_add(v as u64).ok_or(Error::Overflow))?
            .checked_mul(8)
            .ok_or(Error::Overflow)?;
        if requested > max_halo_bytes {
            return Err(Error::Shape);
        }
        // Reserve every reusable transport buffer before touching a field. Failed
        // allocation or budget admission therefore cannot leave a partial step.
        let empty = Bounds64 {
            start: [0; 3],
            end: [0; 3],
        };
        let mut ghosts: [GhostBlock; 3] = core::array::from_fn(|_| GhostBlock {
            bounds: empty,
            dims: [0; 3],
            values: Vec::new(),
        });
        for (block, &count) in ghosts.iter_mut().zip(&capacity) {
            block
                .values
                .try_reserve_exact(count)
                .map_err(|_| Error::Shape)?;
        }
        let allocated = ghosts
            .iter()
            .try_fold(0u64, |n, block| {
                n.checked_add(block.values.capacity() as u64)
                    .ok_or(Error::Overflow)
            })?
            .checked_mul(8)
            .ok_or(Error::Overflow)?;
        if allocated > max_halo_bytes {
            return Err(Error::Shape);
        }
        Ok(Self {
            plan,
            layout,
            field,
            ghosts,
            copied,
            allocated,
        })
    }
    pub fn halo_bytes(&self) -> u64 {
        self.allocated
    }
    /// Dense term-major CPML history; source/copper/observers stay caller-owned.
    pub fn run(
        &mut self,
        coefficients: &YeeCoefficients<'_>,
        dt: f32,
        source: &[f32],
        output: &mut [f32],
        history: &mut [f32],
    ) -> Result<SweepReceipt, Error> {
        let layout = &self.layout;
        let plan = &self.plan;
        let field = self.field;
        let grid = plan.grid();
        coefficients.validate(layout)?;
        if grid != GlobalYee64::new([layout.v[0] as u64, layout.v[1] as u64, layout.v[2] as u64])? {
            return Err(Error::InvalidGrid);
        }
        if !dt.is_finite() || dt <= 0. {
            return Err(Error::InvalidClock);
        }
        let electric = field == Field::Electric;
        if source.len() != layout.count(!electric)
            || output.len() != layout.count(electric)
            || history.len() != 2 * output.len()
        {
            return Err(Error::Shape);
        }
        if source
            .iter()
            .chain(output.iter())
            .chain(history.iter())
            .any(|v| !v.is_finite())
        {
            return Err(Error::NonFinite);
        }
        let ghosts = &mut self.ghosts;
        let mut receipt = SweepReceipt {
            updated_samples: 0,
            copied_samples: self.copied,
            peak_halo_bytes: self.allocated,
        };
        for tile in 0..plan.count() {
            for (c, block) in ghosts.iter_mut().enumerate() {
                let bounds = plan
                    .read_halo(tile, field.opposite(), c)
                    .ok_or(Error::InvalidIndex)?;
                block.values.clear();
                block.bounds = bounds;
                block.dims = core::array::from_fn(|a| bounds.end[a] - bounds.start[a]);
                each(bounds, |g| {
                    let i = usize::try_from(
                        grid.index(field.opposite(), c, g)
                            .ok_or(Error::InvalidIndex)?,
                    )
                    .map_err(|_| Error::Overflow)?;
                    let metric = if electric {
                        coefficients.sh[i]
                    } else {
                        coefficients.ie[i]
                    };
                    block.values.push([source[i], metric]);
                    Ok(())
                })?;
            }
            for component in 0..3 {
                each(
                    plan.owned(tile, field, component)
                        .ok_or(Error::InvalidIndex)?,
                    |g| {
                        let index = grid.index(field, component, g).ok_or(Error::InvalidIndex)?;
                        let t = usize::try_from(index).map_err(|_| Error::Overflow)?;
                        let reads = grid.curl_sources(field, index).ok_or(Error::InvalidIndex)?;
                        let mut sum = 0f32;
                        let mut term = 0;
                        if electric {
                            for a in 0..3 {
                                if a == component {
                                    continue;
                                }
                                let b = 3 - a - component;
                                let sign = if component == (a + 2) % 3 { 1. } else { -1. };
                                let width = layout.v[28 + b] as usize + g[b] as usize;
                                let read = |q: usize, w: usize| -> Result<f32, Error> {
                                    match reads[q] {
                                        Some(p) => {
                                            let v = ghosts[p.component].get(p.point)?;
                                            Ok(v[1] * v[0] / coefficients.widths[w])
                                        }
                                        None => Ok(0.),
                                    }
                                };
                                let v0 = read(2 * term, width)?;
                                let v1 = read(2 * term + 1, width - 1)?;
                                let derivative = coefficients.ie[t] * sign * (v1 - v0);
                                let row = layout.profile_row(b, g[b] as usize, true);
                                let (value, next) = convolution(
                                    derivative,
                                    history[term * output.len() + t],
                                    &coefficients.profiles[3 * row..3 * row + 3],
                                );
                                history[term * output.len() + t] = next;
                                sum += value;
                                term += 1;
                            }
                            output[t] = if coefficients.pec[t] != 0 {
                                0.
                            } else {
                                coefficients.ca[t] * output[t] + coefficients.cb[t] * sum
                            };
                        } else {
                            for term in 0..2 {
                                let b = (component + 1 + term) % 3;
                                let read = |q: usize| -> Result<f32, Error> {
                                    match reads[q] {
                                        Some(p) => {
                                            let v = ghosts[p.component].get(p.point)?;
                                            Ok(v[1] * v[0])
                                        }
                                        None => Ok(0.),
                                    }
                                };
                                let v0 = read(2 * term)?;
                                let v1 = read(2 * term + 1)?;
                                let mut derivative = (v1 - v0) * coefficients.sh[t]
                                    / coefficients.widths
                                        [layout.v[28 + b] as usize + g[b] as usize];
                                derivative *= if term == 0 { 1. } else { -1. };
                                let row = layout.profile_row(b, g[b] as usize, false);
                                let (value, next) = convolution(
                                    derivative,
                                    history[term * output.len() + t],
                                    &coefficients.profiles[3 * row..3 * row + 3],
                                );
                                history[term * output.len() + t] = next;
                                sum += value;
                            }
                            output[t] -= dt * sum;
                        }
                        receipt.updated_samples += 1;
                        Ok(())
                    },
                )?;
            }
        }
        debug_assert_eq!(receipt.updated_samples, grid.count(field));
        Ok(receipt)
    }
}
/// One-shot convenience; budget/allocation admission precedes mutation.
#[allow(clippy::too_many_arguments)]
pub fn half_step(
    plan: &TilePlan64,
    layout: &Layout,
    field: Field,
    dt: f32,
    coefficients: &YeeCoefficients<'_>,
    source: &[f32],
    output: &mut [f32],
    history: &mut [f32],
    max_halo_bytes: u64,
) -> Result<SweepReceipt, Error> {
    HaloSweep32::new(*plan, *layout, field, max_halo_bytes)?.run(
        coefficients,
        dt,
        source,
        output,
        history,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::direct::{Config, Direct, Port, Threads};
    use crate::{observe, port};
    fn bits(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        assert!(a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits()));
    }
    #[test]
    fn halo_copied_steps_match_complete_source_driven_direct_state() {
        let l = Layout::new([11, 9, 13]).unwrap();
        let ne = l.count(true);
        let nh = l.count(false);
        let widths: Vec<f32> = (0..33).map(|i| 0.8 + (i % 4) as f32 * 0.1).collect();
        let ie: Vec<f32> = (0..ne).map(|i| 0.7 + (i % 7) as f32 * 0.01).collect();
        let sh: Vec<f32> = (0..nh).map(|i| 0.8 + (i % 5) as f32 * 0.01).collect();
        let ca: Vec<f32> = (0..ne).map(|i| 0.97 + (i % 3) as f32 * 0.003).collect();
        let cb = vec![0.004; ne];
        let mut pec = vec![0; ne];
        pec[19] = 1;
        pec[57] = 1;
        let profiles: Vec<f32> = (0..l.profile_rows())
            .flat_map(|i| {
                if i % 5 == 0 {
                    [0.87, 0.012, 0.91]
                } else {
                    [1., 0., 1.]
                }
            })
            .collect();
        let coeff = YeeCoefficients {
            widths: &widths,
            sh: &sh,
            ie: &ie,
            ca: &ca,
            cb: &cb,
            profiles: &profiles,
            pec: &pec,
        };
        let initial_e: Vec<f32> = (0..ne)
            .map(|i| ((i * 13 % 29) as f32 - 14.) * 0.003)
            .collect();
        let initial_h: Vec<f32> = (0..nh)
            .map(|i| ((i * 7 % 23) as f32 - 11.) * 0.002)
            .collect();
        let pulse: Vec<f64> = (0..12).map(|i| (i as f64 * 0.7).sin() * 0.01).collect();
        let ids = [
            l.electric_index(0, [3, 4, 4]).unwrap(),
            l.electric_index(1, [7, 5, 8]).unwrap(),
        ];
        let g = [0.13, 0.21];
        let frequencies = [0.3, 0.5];
        let config = Config {
            layout: l,
            coefficients: coeff,
            dt: 0.002,
            pulse: &pulse,
            frequencies: &frequencies,
            resistance: 50.,
            port: Port::RankOne {
                indices: &ids,
                g: &g,
            },
            copper: None,
            observer: None,
            surface: None,
            packed_cpml: false,
            lumped_elements: &[],
        };
        for extent in [[1, 1, 1], [3, 4, 5], [20, 20, 20]] {
            let plan = TilePlan64::new(GlobalYee64::new([11, 9, 13]).unwrap(), extent).unwrap();
            let mut reference = Direct::with_threads(config, Threads::exact(1).unwrap()).unwrap();
            reference
                .initialize_fields(
                    &initial_e,
                    &initial_h,
                    &vec![0.; 2 * ne],
                    &vec![0.; 2 * nh],
                    &[],
                )
                .unwrap();
            let mut state = reference.state().clone();
            for (step, &pulse_value) in pulse.iter().enumerate() {
                let h = half_step(
                    &plan,
                    &l,
                    Field::Magnetic,
                    config.dt as f32,
                    &coeff,
                    &state.e,
                    &mut state.h,
                    &mut state.hh,
                    1 << 20,
                )
                .unwrap();
                let e = half_step(
                    &plan,
                    &l,
                    Field::Electric,
                    config.dt as f32,
                    &coeff,
                    &state.h,
                    &mut state.e,
                    &mut state.he,
                    1 << 20,
                )
                .unwrap();
                assert_eq!(h.updated_samples, nh as u64);
                assert_eq!(e.updated_samples, ne as u64);
                port::rank_one(
                    &ids,
                    &g,
                    coeff.cb,
                    &mut state.e,
                    50.,
                    pulse_value,
                    &mut state.port,
                );
                state.history[step] = [state.port[1], state.port[2], state.port[3]];
                for (f, &frequency) in frequencies.iter().enumerate() {
                    let phase = observe::phase(frequency, step, config.dt, true);
                    let scaled = observe::Complex64 {
                        re: phase.re * config.dt,
                        im: phase.im * config.dt,
                    };
                    for a in 0..3 {
                        observe::accumulate(
                            &mut state.port_dft[3 * f + a],
                            state.port[a + 1],
                            scaled,
                        );
                    }
                }
                state.completed_steps += 1;
                reference.advance(1).unwrap();
                let r = reference.state();
                bits(&state.e, &r.e);
                bits(&state.h, &r.h);
                bits(&state.he, &r.he);
                bits(&state.hh, &r.hh);
                assert_eq!(state.port, r.port);
                assert_eq!(state.history, r.history);
                assert_eq!(state.port_dft, r.port_dft);
                assert_eq!(state.completed_steps, r.completed_steps);
                assert_eq!(state.copper, r.copper);
                assert_eq!(state.observer_dft, r.observer_dft);
                assert_eq!(state.observer_samples, r.observer_samples);
                assert_eq!(state.surface_dft, r.surface_dft);
            }
        }
    }
    #[test]
    fn scratch_budget_refuses_before_modifying_outputs() {
        let l = Layout::new([3; 3]).unwrap();
        let ne = l.count(true);
        let nh = l.count(false);
        let widths = vec![1.; 9];
        let ie = vec![1.; ne];
        let sh = vec![1.; nh];
        let ca = vec![1.; ne];
        let cb = vec![0.01; ne];
        let pec = vec![0; ne];
        let profiles: Vec<f32> = (0..l.profile_rows()).flat_map(|_| [1., 0., 1.]).collect();
        let c = YeeCoefficients {
            widths: &widths,
            sh: &sh,
            ie: &ie,
            ca: &ca,
            cb: &cb,
            profiles: &profiles,
            pec: &pec,
        };
        let plan = TilePlan64::new(GlobalYee64::new([3; 3]).unwrap(), [2; 3]).unwrap();
        let source = vec![1.; ne];
        let mut out = vec![2.; nh];
        let mut history = vec![3.; 2 * nh];
        assert_eq!(
            half_step(
                &plan,
                &l,
                Field::Magnetic,
                0.01,
                &c,
                &source,
                &mut out,
                &mut history,
                1
            ),
            Err(Error::Shape)
        );
        assert!(out.iter().all(|&x| x == 2.));
        assert!(history.iter().all(|&x| x == 3.));
    }
}
