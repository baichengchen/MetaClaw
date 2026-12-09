//! Owned slab coefficients and ordered source/observer views.
use super::{
    plan::{CUT_REFUSAL, SlabPlan, choose_cuts, longest_axis},
    staging::Real,
};
use crate::{
    Layout, YeeCoefficients,
    direct::{self, Observer, Port},
    float64::{Coefficients, executor},
    tiled_grid::{Bounds64, Field, GlobalYee64},
};

pub const PORT_REFUSAL: &str = "multi_device supports the rank-one port only.";
pub const PHYSICS_REFUSAL: &str = "multi_device does not support finite_conductor, power_outputs, radiation flux boxes, dispersive materials or thin_conductor_edges.";
pub const OBSERVER_REFUSAL: &str =
    "Multi-device observers require the complete RF frequency roster.";

#[derive(Clone, Copy, Debug)]
pub struct SlabMap {
    pub layout: Layout,
    pub primary: Bounds64,
    pub origin: [u64; 3],
    pub global: GlobalYee64,
    pub local: GlobalYee64,
}
impl SlabMap {
    fn new(global: GlobalYee64, primary: Bounds64) -> Result<Self, String> {
        let origin = primary.start.map(|x| x.saturating_sub(1));
        let dims =
            core::array::from_fn(|a| (primary.end[a] + 1).min(global.cells()[a]) - origin[a]);
        let layout = Layout::new(dims.map(|x| x as usize)).map_err(|e| format!("{e:?}"))?;
        let local = GlobalYee64::new(dims).map_err(|e| format!("{e:?}"))?;
        Ok(Self {
            layout,
            primary,
            origin,
            global,
            local,
        })
    }
    pub fn to_local(&self, field: Field, global: usize) -> Option<usize> {
        let (c, p) = self.global.decode(field, global as u64)?;
        let q = [
            p[0].checked_sub(self.origin[0])?,
            p[1].checked_sub(self.origin[1])?,
            p[2].checked_sub(self.origin[2])?,
        ];
        self.local.index(field, c, q).map(|i| i as usize)
    }
    pub fn to_global(&self, field: Field, local: usize) -> Option<usize> {
        let (c, q) = self.local.decode(field, local as u64)?;
        self.global
            .index(field, c, core::array::from_fn(|a| q[a] + self.origin[a]))
            .map(|i| i as usize)
    }
    pub fn owns(&self, field: Field, global: usize) -> bool {
        self.global
            .decode(field, global as u64)
            .is_some_and(|(_, p)| {
                self.primary.contains(core::array::from_fn(|a| {
                    p[a].min(self.global.cells()[a] - 1)
                }))
            })
    }
    pub fn owned_indices(&self, field: Field) -> impl Iterator<Item = (usize, usize)> + '_ {
        (0..self.local.count(field) as usize).filter_map(move |i| {
            let g = self.to_global(field, i)?;
            self.owns(field, g).then_some((g, i))
        })
    }
}

pub struct SlabConfig<T> {
    pub map: SlabMap,
    pub owns_port: bool,
    pub obs_global: Vec<usize>,
    widths: Vec<T>,
    sh: Vec<T>,
    ie: Vec<T>,
    ca: Vec<T>,
    cb: Vec<T>,
    profiles: Vec<T>,
    pec: Vec<u8>,
    dt: f64,
    pulse: std::sync::Arc<[f64]>,
    frequencies: std::sync::Arc<[f64]>,
    resistance: f64,
    port_indices: Vec<usize>,
    g: Vec<T>,
    obs_offsets: Vec<usize>,
    obs_indices: Vec<usize>,
    obs_coefficients: Vec<f64>,
    obs_magnetic: Vec<bool>,
    obs_frequencies: std::sync::Arc<[f64]>,
    packed_cpml: bool,
}
pub type SlabConfig32 = SlabConfig<f32>;
pub type SlabConfig64 = SlabConfig<f64>;

impl<T> SlabConfig<T> {
    fn observer(&self) -> Option<Observer<'_>> {
        (!self.obs_global.is_empty()).then_some(Observer {
            offsets: &self.obs_offsets,
            indices: &self.obs_indices,
            coefficients: &self.obs_coefficients,
            magnetic: &self.obs_magnetic,
            frequencies: &self.obs_frequencies,
        })
    }
}
impl SlabConfig32 {
    pub fn config(&self) -> direct::Config<'_> {
        direct::Config {
            layout: self.map.layout,
            coefficients: YeeCoefficients {
                widths: &self.widths,
                sh: &self.sh,
                ie: &self.ie,
                ca: &self.ca,
                cb: &self.cb,
                profiles: &self.profiles,
                pec: &self.pec,
            },
            dt: self.dt,
            pulse: &self.pulse,
            frequencies: &self.frequencies,
            resistance: self.resistance,
            port: Port::RankOne {
                indices: &self.port_indices,
                g: &self.g,
            },
            observer: self.observer(),
            copper: None,
            surface: None,
            lumped_elements: &[],
            packed_cpml: self.packed_cpml,
        }
    }
}
impl SlabConfig64 {
    pub fn config(&self) -> executor::Config<'_> {
        executor::Config {
            layout: self.map.layout,
            coefficients: Coefficients {
                widths: &self.widths,
                sh: &self.sh,
                ie: &self.ie,
                ca: &self.ca,
                cb: &self.cb,
                profiles: &self.profiles,
                pec: &self.pec,
            },
            dt: self.dt,
            pulse: &self.pulse,
            frequencies: &self.frequencies,
            resistance: self.resistance,
            indices: &self.port_indices,
            g: &self.g,
            observer: self.observer(),
        }
    }
}
pub fn cells(layout: Layout) -> [u64; 3] {
    core::array::from_fn(|a| layout.v[a] as u64)
}
pub fn choose_plan(
    layout: Layout,
    devices: &[usize],
    axis: Option<usize>,
    shift: u64,
    indices: &[usize],
    observer: Option<Observer<'_>>,
) -> Result<SlabPlan, String> {
    let cells = cells(layout);
    let axis = axis.unwrap_or_else(|| longest_axis(cells));
    if axis >= 3 {
        return Err("Invalid decomposition axis.".into());
    }
    let grid = GlobalYee64::new(cells).map_err(|e| format!("{e:?}"))?;
    let range = |field, ids: &[usize]| -> Result<(u64, u64), String> {
        let mut lo = u64::MAX;
        let mut hi = 0;
        for &i in ids {
            let (_, p) = grid.decode(field, i as u64).ok_or(CUT_REFUSAL)?;
            let x = p[axis].min(cells[axis] - 1);
            lo = lo.min(x);
            hi = hi.max(x);
        }
        if ids.is_empty() {
            return Err(CUT_REFUSAL.into());
        }
        Ok((lo, hi))
    };
    let mut avoid = vec![range(Field::Electric, indices)?];
    if let Some(o) = observer {
        for (m, &magnetic) in o.magnetic.iter().enumerate() {
            let bounds = o.offsets.get(m..m + 2).ok_or(CUT_REFUSAL)?;
            avoid.push(range(
                if magnetic {
                    Field::Magnetic
                } else {
                    Field::Electric
                },
                o.indices.get(bounds[0]..bounds[1]).ok_or(CUT_REFUSAL)?,
            )?);
        }
    }
    let cuts = choose_cuts(cells, axis, devices.len(), &avoid, shift, 0)?;
    Ok(SlabPlan::with_cuts(cells, axis, devices, &cuts)?)
}
struct Input<'a, T> {
    layout: Layout,
    widths: &'a [T],
    sh: &'a [T],
    ie: &'a [T],
    ca: &'a [T],
    cb: &'a [T],
    profiles: &'a [T],
    pec: &'a [u8],
    dt: f64,
    pulse: &'a [f64],
    frequencies: &'a [f64],
    resistance: f64,
    indices: &'a [usize],
    g: &'a [T],
    observer: Option<Observer<'a>>,
    packed_cpml: bool,
}
fn split<'a, T: Real>(c: Input<'a, T>, plan: &SlabPlan) -> Result<Vec<SlabConfig<T>>, String> {
    if plan.grid().cells() != cells(c.layout) {
        return Err("Slab plan and prepared Layout disagree.".into());
    }
    let owner = |f, ids: &[usize]| -> Result<usize, String> {
        let slot = ids
            .first()
            .and_then(|&i| plan.owner(f, i as u64))
            .ok_or(CUT_REFUSAL)?;
        if ids.iter().any(|&i| plan.owner(f, i as u64) != Some(slot)) {
            return Err(CUT_REFUSAL.into());
        }
        Ok(slot)
    };
    let port_owner = owner(Field::Electric, c.indices)?;
    let mut observers = vec![Vec::new(); plan.slabs().len()];
    if let Some(o) = c.observer {
        for (i, &m) in o.magnetic.iter().enumerate() {
            let f = if m { Field::Magnetic } else { Field::Electric };
            observers[owner(f, &o.indices[o.offsets[i]..o.offsets[i + 1]])?].push(i);
        }
    }
    let pulse: std::sync::Arc<[f64]> = c.pulse.into();
    let frequencies: std::sync::Arc<[f64]> = c.frequencies.into();
    let obs_frequencies: std::sync::Arc<[f64]> =
        c.observer.map_or(&[][..], |o| o.frequencies).into();
    plan.slabs()
        .iter()
        .map(|slab| {
            let map = SlabMap::new(plan.grid(), slab.cells)?;
            let l = map.layout;
            let global_indices = |f| {
                (0..map.local.count(f) as usize).map(move |i| {
                    map.to_global(f, i)
                        .expect("padded layout within global grid")
                })
            };
            let copy_e = |a: &[T]| {
                global_indices(Field::Electric)
                    .map(|i| a[i])
                    .collect::<Vec<_>>()
            };
            let pec: Vec<_> = global_indices(Field::Electric).map(|i| c.pec[i]).collect();
            let mut widths = Vec::new();
            let mut profiles = vec![T::default(); 3 * l.profile_rows()];
            for a in 0..3 {
                let start = map.origin[a] as usize;
                let width = l.v[a] as usize;
                let at = c.layout.v[28 + a] as usize + start;
                widths.extend_from_slice(&c.widths[at..at + width]);
                for electric in [true, false] {
                    for q in 0..width + usize::from(electric) {
                        let dst = 3 * l.profile_row(a, q, electric);
                        let src = 3 * c.layout.profile_row(a, q + start, electric);
                        profiles[dst..dst + 3].copy_from_slice(&c.profiles[src..src + 3]);
                    }
                }
            }
            let owns_port = slab.slot == port_owner;
            let (port_indices, g) = if owns_port {
                (
                    c.indices
                        .iter()
                        .map(|&i| map.to_local(Field::Electric, i).ok_or(CUT_REFUSAL))
                        .collect::<Result<Vec<_>, _>>()?,
                    c.g.to_vec(),
                )
            } else {
                let i = map
                    .owned_indices(Field::Electric)
                    .find_map(|(_, i)| (pec[i] == 0).then_some(i))
                    .ok_or("A slab has no owned non-PEC electric edge for port validation.")?;
                (vec![i], vec![T::from_f64(1.)])
            };
            let mut out = SlabConfig {
                map,
                owns_port,
                obs_global: observers[slab.slot].clone(),
                widths,
                sh: global_indices(Field::Magnetic).map(|i| c.sh[i]).collect(),
                ie: copy_e(c.ie),
                ca: copy_e(c.ca),
                cb: copy_e(c.cb),
                profiles,
                pec,
                dt: c.dt,
                pulse: pulse.clone(),
                frequencies: frequencies.clone(),
                resistance: c.resistance,
                port_indices,
                g,
                obs_offsets: vec![0],
                obs_indices: Vec::new(),
                obs_coefficients: Vec::new(),
                obs_magnetic: Vec::new(),
                obs_frequencies: obs_frequencies.clone(),
                packed_cpml: c.packed_cpml,
            };
            if let Some(o) = c.observer {
                for &m in &out.obs_global {
                    let f = if o.magnetic[m] {
                        Field::Magnetic
                    } else {
                        Field::Electric
                    };
                    let qs = o.offsets[m]..o.offsets[m + 1];
                    for q in qs {
                        out.obs_indices
                            .push(map.to_local(f, o.indices[q]).ok_or(CUT_REFUSAL)?);
                        out.obs_coefficients.push(o.coefficients[q]);
                    }
                    out.obs_offsets.push(out.obs_indices.len());
                    out.obs_magnetic.push(o.magnetic[m]);
                }
            }
            Ok(out)
        })
        .collect()
}
pub fn split32<'a>(c: &direct::Config<'a>, plan: &SlabPlan) -> Result<Vec<SlabConfig32>, String> {
    let Port::RankOne { indices, g } = c.port else {
        return Err(PORT_REFUSAL.into());
    };
    if !c.lumped_elements.is_empty() {
        return Err(crate::scene::multi_device::LUMPED_REFUSAL.into());
    }
    if c.copper.is_some() || c.surface.is_some() {
        return Err(PHYSICS_REFUSAL.into());
    }
    if c.observer.is_some_and(|observer| observer.frequencies != c.frequencies) {
        return Err(OBSERVER_REFUSAL.into());
    }
    direct::Direct::validate_config(c).map_err(|e| format!("{e:?}"))?;
    let a = c.coefficients;
    split(
        Input {
            layout: c.layout,
            widths: a.widths,
            sh: a.sh,
            ie: a.ie,
            ca: a.ca,
            cb: a.cb,
            profiles: a.profiles,
            pec: a.pec,
            dt: c.dt,
            pulse: c.pulse,
            frequencies: c.frequencies,
            resistance: c.resistance,
            indices,
            g,
            observer: c.observer,
            packed_cpml: c.packed_cpml,
        },
        plan,
    )
}
pub fn split64<'a>(c: &executor::Config<'a>, plan: &SlabPlan) -> Result<Vec<SlabConfig64>, String> {
    if c.observer.is_some_and(|observer| observer.frequencies != c.frequencies) {
        return Err(OBSERVER_REFUSAL.into());
    }
    c.validate().map_err(|e| format!("{e:?}"))?;
    let a = c.coefficients;
    split(
        Input {
            layout: c.layout,
            widths: a.widths,
            sh: a.sh,
            ie: a.ie,
            ca: a.ca,
            cb: a.cb,
            profiles: a.profiles,
            pec: a.pec,
            dt: c.dt,
            pulse: c.pulse,
            frequencies: c.frequencies,
            resistance: c.resistance,
            indices: c.indices,
            g: c.g,
            observer: c.observer,
            packed_cpml: false,
        },
        plan,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn refuses_split_source_or_observer() {
        let layout = Layout::new([12, 8, 6]).unwrap();
        let grid = GlobalYee64::new([12, 8, 6]).unwrap();
        let edge = |x| grid.index(Field::Electric, 0, [x, 3, 3]).unwrap() as usize;
        assert_eq!(
            choose_plan(layout, &[0, 1], Some(0), 0, &[edge(5), edge(6)], None).unwrap_err(),
            CUT_REFUSAL
        );
        let o = Observer {
            offsets: &[0, 2],
            indices: &[edge(5), edge(6)],
            coefficients: &[0.5, 0.5],
            magnetic: &[false],
            frequencies: &[1.],
        };
        assert_eq!(
            choose_plan(layout, &[0, 1], Some(0), 0, &[edge(2)], Some(o)).unwrap_err(),
            CUT_REFUSAL
        );
        assert_eq!(
            choose_plan(layout, &[0, 1], Some(2), 16, &[edge(2)], None).unwrap_err(),
            super::super::plan::WIDTH_REFUSAL
        );
    }
    #[test]
    fn every_owned_index_round_trips() {
        for axis in 0..3 {
            let plan = SlabPlan::with_cuts([13, 13, 13], axis, &[0, 1, 2], &[5, 9]).unwrap();
            for field in [Field::Electric, Field::Magnetic] {
                let mut seen = vec![false; plan.grid().count(field) as usize];
                for slab in plan.slabs() {
                    let map = SlabMap::new(plan.grid(), slab.cells).unwrap();
                    for (g, i) in map.owned_indices(field) {
                        assert!(!std::mem::replace(&mut seen[g], true));
                        assert_eq!(map.to_local(field, g), Some(i));
                    }
                }
                assert!(seen.into_iter().all(|x| x));
            }
        }
    }
}
