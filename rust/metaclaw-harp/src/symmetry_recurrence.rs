//! Bounded raw CPU quotient recurrence. No production source/observer certificate.
//! Uses full-grid native metrics but evolves only representative field/history values.
use crate::{
    Error, Layout,
    copper_edit::C64,
    float64::Coefficients,
    incident_direct::{Budget, TfsfDirect},
    incident_field::Dipole,
    physical::PhysicalMesh,
    symmetry_storage64::{SymmetryPlan64, SymmetryStorage64},
    tiled_grid::Field,
};
struct Owned {
    widths: Vec<f64>,
    sh: Vec<f64>,
    ie: Vec<f64>,
    ca: Vec<f64>,
    cb: Vec<f64>,
    profiles: Vec<f64>,
    pec: Vec<u8>,
}
impl Owned {
    fn view(&self) -> Coefficients<'_> {
        Coefficients {
            widths: &self.widths,
            sh: &self.sh,
            ie: &self.ie,
            ca: &self.ca,
            cb: &self.cb,
            profiles: &self.profiles,
            pec: &self.pec,
        }
    }
}
fn copy<T: Copy>(s: &[T]) -> Result<Vec<T>, Error> {
    let mut v = Vec::new();
    v.try_reserve_exact(s.len()).map_err(|_| Error::Shape)?;
    v.extend_from_slice(s);
    Ok(v)
}
/// Restrictive raw control only: <=16,000 cells and <=120 steps. The admitted
/// preparation reservation is conservative, not measured process RSS.
pub struct RawSymmetryRun<'p, 'a> {
    plan: &'p SymmetryPlan64<'a>,
    state: SymmetryStorage64<'p, 'a>,
    layout: Layout,
    coefficients: Owned,
    source: [Vec<(usize, C64)>; 2],
    dt: f64,
    frequency: f64,
    step: usize,
    max_steps: usize,
    failed: bool,
    #[cfg(test)]
    injected_updates_remaining: Option<usize>,
    pub preparation_reservation_bytes: u64,
}
fn slot(f: Field) -> usize {
    usize::from(f == Field::Magnetic)
}
impl<'p, 'a> RawSymmetryRun<'p, 'a> {
    pub fn new(
        plan: &'p SymmetryPlan64<'a>,
        dt: f64,
        pml: usize,
        max_steps: usize,
        budget: u64,
    ) -> Result<Self, Error> {
        let grid = plan.grid();
        let cells = grid
            .cells()
            .into_iter()
            .try_fold(1u64, |n, x| n.checked_mul(x).ok_or(Error::Overflow))?;
        let reservation = cells
            .checked_mul(4096)
            .and_then(|v| v.checked_add(48 << 20))
            .and_then(|v| v.checked_add(plan.bytes(1024, 1).ok()?.planned_total))
            .ok_or(Error::Overflow)?;
        if cells > 16_000
            || max_steps == 0
            || max_steps > 120
            || reservation > budget
            || reservation > 256 << 20
        {
            return Err(Error::Shape);
        }
        if !dt.is_finite()
            || dt <= 0.
            || pml == 0
            || grid
                .cells()
                .iter()
                .any(|&n| pml.checked_add(3).is_none_or(|p| p as u64 >= n.div_ceil(2)))
        {
            return Err(Error::Shape);
        }
        let input = plan.input();
        let mesh = PhysicalMesh::compile_with_height_fields(
            input.axes.clone(),
            std::slice::from_ref(input.material),
            &[],
            &[],
            std::slice::from_ref(input.height),
            true,
        )?;
        let dipole = Dipole::new(
            input.source_position_m,
            input.frequency_hz,
            [
                C64::new(input.moment_x_re_im[0], input.moment_x_re_im[1]),
                C64::new(0., 0.),
                C64::new(0., 0.),
            ],
            "raw quotient control",
        )
        .map_err(|_| Error::Shape)?;
        let native = TfsfDirect::new_ideal_dipole(
            &mesh,
            dt,
            pml,
            &dipole,
            input.mask_bounds,
            Budget {
                max_cells: cells as usize,
                max_steps,
                max_bytes: budget as usize,
            },
        )
        .map_err(|_| Error::Shape)?;
        let c = native.physical_coefficients();
        c.validate(&mesh.layout)?;
        // Profiles are bound exactly to native recurrence, not just symmetric metadata.
        for a in 0..3 {
            for (f, rows) in [
                (Field::Electric, &input.profiles.electric[a]),
                (Field::Magnetic, &input.profiles.magnetic[a]),
            ] {
                for (q, p) in rows.iter().enumerate() {
                    let row = mesh.layout.profile_row(a, q, f == Field::Electric);
                    if c.profiles[3 * row..3 * row + 3] != p[..] {
                        return Err(Error::InvalidCoefficient);
                    }
                }
            }
        }
        let mut state = SymmetryStorage64::zeroed(plan, 1024, budget)?;
        let mut source: [Vec<(usize, C64)>; 2] = [Vec::new(), Vec::new()];
        for f in [Field::Electric, Field::Magnetic] {
            let field = if f == Field::Electric {
                native.electric()
            } else {
                native.magnetic()
            };
            let history = if f == Field::Electric {
                native.electric_history()
            } else {
                native.magnetic_history()
            };
            let corrections = if f == Field::Electric {
                native.electric_source_corrections()
            } else {
                native.magnetic_source_corrections()
            };
            if corrections.windows(2).any(|w| w[0].0 >= w[1].0) {
                return Err(Error::Shape);
            }
            let current = |i: usize| {
                corrections
                    .binary_search_by_key(&i, |v| v.0)
                    .map_or(C64::new(0., 0.), |k| corrections[k].1)
            };
            for component in 0..3 {
                let (mut error, mut scale, mut se, mut ss) = (0f64, 0f64, 0f64, 0f64);
                for i in 0..grid.count(f) {
                    let (co, q) = grid.decode(f, i).ok_or(Error::InvalidIndex)?;
                    if co != component {
                        continue;
                    }
                    let r = plan.representative(f, co, q)?;
                    let (expected, source_expected) = if let Some(r) = r {
                        let ri = grid.index(f, co, r.point).ok_or(Error::InvalidIndex)? as usize;
                        // Material coefficients must commute with reflection as well.
                        let pairs = if f == Field::Electric {
                            vec![
                                (c.ie[i as usize], c.ie[ri]),
                                (c.ca[i as usize], c.ca[ri]),
                                (c.cb[i as usize], c.cb[ri]),
                            ]
                        } else {
                            vec![(c.sh[i as usize], c.sh[ri])]
                        };
                        if pairs
                            .iter()
                            .any(|(a, b)| (a - b).abs() > 1e-12 * a.abs().max(b.abs()).max(1e-300))
                        {
                            return Err(Error::InvalidCoefficient);
                        }
                        (r.sign * field[ri], current(ri) * r.sign)
                    } else {
                        (0., C64::new(0., 0.))
                    };
                    error = error.max((field[i as usize] - expected).abs());
                    scale = scale.max(field[i as usize].abs());
                    let v = current(i as usize);
                    se = se.max((v - source_expected).norm());
                    ss = ss.max(v.norm());
                }
                if !scale.is_finite()
                    || !ss.is_finite()
                    || !error.is_finite()
                    || !se.is_finite()
                    || error > 1e-11 * scale.max(1e-300)
                    || se > 1e-11 * ss.max(1e-300)
                {
                    return Err(Error::InvalidCoefficient);
                }
            }
            source[slot(f)]
                .try_reserve_exact(corrections.len())
                .map_err(|_| Error::Shape)?;
            for r in 0..plan.count(f) {
                let (component, q) = plan.decode(f, r)?;
                let i = grid.index(f, component, q).ok_or(Error::InvalidIndex)? as usize;
                state.set(f, component, q, field[i])?;
                for (term, &value) in history[i].iter().enumerate() {
                    let a = axis(f, component, term);
                    state.set_history(f, component, a, q, value)?;
                }
                let v = current(i);
                if v != C64::new(0., 0.) {
                    source[slot(f)].push((i, v));
                }
            }
        }
        let coefficients = Owned {
            widths: copy(c.widths)?,
            sh: copy(c.sh)?,
            ie: copy(c.ie)?,
            ca: copy(c.ca)?,
            cb: copy(c.cb)?,
            profiles: copy(c.profiles)?,
            pec: copy(c.pec)?,
        };
        Ok(Self {
            plan,
            state,
            layout: mesh.layout,
            coefficients,
            source,
            dt,
            frequency: input.frequency_hz,
            step: 0,
            max_steps,
            failed: false,
            #[cfg(test)]
            injected_updates_remaining: None,
            preparation_reservation_bytes: reservation,
        })
    }
    pub fn get(&self, f: Field, c: usize, q: [u64; 3]) -> Result<f64, Error> {
        self.state.get(f, c, q)
    }
    pub fn history(&self, f: Field, c: usize, a: usize, q: [u64; 3]) -> Result<f64, Error> {
        self.state.history(f, c, a, q)
    }
    pub fn completed_steps(&self) -> usize {
        self.step
    }
    pub fn failed(&self) -> bool {
        self.failed
    }
    pub fn advance(&mut self, steps: usize) -> Result<(), Error> {
        if self.failed || steps > self.max_steps - self.step {
            return Err(Error::Shape);
        }
        self.failed = true;
        for _ in 0..steps {
            self.half_step(Field::Magnetic)?;
            self.inject(Field::Magnetic, self.step as f64)?;
            self.half_step(Field::Electric)?;
            self.inject(Field::Electric, self.step as f64 + 0.5)?;
            self.step += 1;
        }
        self.failed = false;
        Ok(())
    }
    fn inject(&mut self, f: Field, clock: f64) -> Result<(), Error> {
        let phase = C64::from_polar(
            1.,
            -std::f64::consts::TAU * self.frequency * clock * self.dt,
        );
        for &(i, v) in &self.source[slot(f)] {
            let (c, q) = self
                .plan
                .grid()
                .decode(f, i as u64)
                .ok_or(Error::InvalidIndex)?;
            self.state
                .set(f, c, q, self.state.get(f, c, q)? + (v * phase).re)?;
        }
        Ok(())
    }
    fn half_step(&mut self, f: Field) -> Result<(), Error> {
        let l = &self.layout;
        let coeff = self.coefficients.view();
        let c = &coeff;
        for r in 0..self.plan.count(f) {
            let (component, q) = self.plan.decode(f, r)?;
            let index = self
                .plan
                .grid()
                .index(f, component, q)
                .ok_or(Error::InvalidIndex)? as usize;
            let (_, coord) = l.decode(index, f == Field::Electric);
            let pos = q.map(|v| v as i32);
            let mut sum = 0.;
            for term in 0..2 {
                let a = axis(f, component, term);
                let source = 3 - a - component;
                let mut other = pos;
                other[a] += if f == Field::Magnetic { 1 } else { -1 };
                let read = |i: Option<usize>| -> Result<f64, Error> {
                    match i {
                        None => Ok(0.),
                        Some(i) => {
                            let (co, point) = self
                                .plan
                                .grid()
                                .decode(f.opposite(), i as u64)
                                .ok_or(Error::InvalidIndex)?;
                            self.state.get(f.opposite(), co, point)
                        }
                    }
                };
                let d = if f == Field::Magnetic {
                    let i0 = l.electric_index(source, pos);
                    let i1 = l.electric_index(source, other);
                    let v0 = read(i0)? * i0.map_or(0., |i| c.ie[i]);
                    let v1 = read(i1)? * i1.map_or(0., |i| c.ie[i]);
                    let mut d = (v1 - v0) * c.sh[index] / c.widths[l.v[28 + a] as usize + coord[a]];
                    d *= if term == 0 { 1. } else { -1. };
                    d
                } else {
                    let i0 = l.magnetic_index(source, pos);
                    let i1 = l.magnetic_index(source, other);
                    let w = l.v[28 + a] as usize + pos[a] as usize;
                    let v0 = i0.map_or(Ok(0.), |i| {
                        Ok::<_, Error>(c.sh[i] * read(Some(i))? / c.widths[w])
                    })?;
                    let v1 = i1.map_or(Ok(0.), |i| {
                        Ok::<_, Error>(c.sh[i] * read(Some(i))? / c.widths[w - 1])
                    })?;
                    c.ie[index]
                        * (if component == (source + 2) % 3 {
                            1.
                        } else {
                            -1.
                        })
                        * (v1 - v0)
                };
                let row = l.profile_row(a, pos[a] as usize, f == Field::Electric);
                let p = &c.profiles[3 * row..3 * row + 3];
                let next = p[2] * self.state.history(f, component, a, q)? + p[1] * d;
                self.state.set_history(f, component, a, q, next)?;
                sum += p[0] * d + next;
            }
            let old = self.state.get(f, component, q)?;
            let value = if f == Field::Magnetic {
                old - self.dt * sum
            } else if c.pec[index] != 0 {
                0.
            } else {
                c.ca[index] * old + c.cb[index] * sum
            };
            self.state.set(f, component, q, value)?;
            #[cfg(test)]
            if let Some(left) = self.injected_updates_remaining.as_mut() {
                *left -= 1;
                if *left == 0 {
                    return Err(Error::NonFinite);
                }
            }
        }
        Ok(())
    }
}
fn axis(f: Field, c: usize, term: usize) -> usize {
    if f == Field::Magnetic {
        (c + 1 + term) % 3
    } else {
        3 - (0..3).filter(|&a| a != c).nth(term).unwrap() - c
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        physical::{CpmlSettings, HeightField, Material, boundary64::exterior_cpml},
        symmetry_storage64::SymmetryInput,
    };
    #[test]
    fn injected_mid_half_step_failure_poison_is_permanent() {
        let n = 22usize;
        let dx = 299792458. / 60e9 / 8.;
        let axes = core::array::from_fn(|a| {
            (0..=n)
                .map(|i| (i as f64 - 11.) * dx + if a == 2 { 0.00125 } else { 0. })
                .collect::<Vec<_>>()
        });
        let dt = 0.7 * dx / (299792458. * 3f64.sqrt());
        let profiles = exterior_cpml(
            &axes,
            dt,
            [[2; 2]; 3],
            CpmlSettings {
                reflection: 1e-8,
                kappa: 3.,
                alpha_rate: 0.,
                grading_order: 3.,
            },
        )
        .unwrap();
        let material = Material {
            id: "poison control".into(),
            epsilon_r: [2.57; 3],
            mu_r: [1.; 3],
            sigma_s_m: 0.15,
        };
        let height = HeightField {
            id: "symmetric steps".into(),
            material: 0,
            origin_m: [-4. * dx, -4. * dx, 0.],
            pitch_m: [2. * dx; 2],
            shape: [4; 2],
            heights_m: vec![0.001; 16],
        };
        let bounds = core::array::from_fn(|a| [axes[a][4] + 0.25 * dx, axes[a][18] - 0.25 * dx]);
        let plan = SymmetryPlan64::new(SymmetryInput {
            axes: &axes,
            profiles: &profiles,
            height: &height,
            material: &material,
            source_position_m: [0., 0., -5.],
            moment_x_re_im: [1e-15, 0.],
            frequency_hz: 60e9,
            mask_bounds: bounds,
        })
        .unwrap();
        let mut run = RawSymmetryRun::new(&plan, dt, 2, 120, 128 << 20).unwrap();
        let before = (0..plan.count(Field::Magnetic))
            .map(|i| {
                let (c, q) = plan.decode(Field::Magnetic, i).unwrap();
                run.get(Field::Magnetic, c, q).unwrap()
            })
            .collect::<Vec<_>>();
        run.injected_updates_remaining = Some(16);
        assert!(matches!(run.advance(1), Err(Error::NonFinite)));
        assert!(run.failed());
        assert_eq!(run.completed_steps(), 0);
        let after = (0..plan.count(Field::Magnetic))
            .map(|i| {
                let (c, q) = plan.decode(Field::Magnetic, i).unwrap();
                run.get(Field::Magnetic, c, q).unwrap()
            })
            .collect::<Vec<_>>();
        assert!(
            before.iter().zip(&after).any(|(a, b)| a != b),
            "failure must follow actual partial mutation"
        );
        assert!(run.advance(1).is_err());
        assert!(run.advance(0).is_err());
        assert!(run.failed());
        for (i, &v) in after.iter().enumerate() {
            let (c, q) = plan.decode(Field::Magnetic, i as u64).unwrap();
            assert_eq!(run.get(Field::Magnetic, c, q).unwrap(), v);
        }
    }
}
