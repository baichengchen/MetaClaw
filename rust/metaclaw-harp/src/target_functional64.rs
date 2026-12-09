//! Private host-only baseline functional. No propagation or new observer authority.
use super::*;
use crate::{
    incident_field::Dipole,
    physical::{CpmlSettings, HeightField, Material, boundary64::exterior_cpml},
    source_transport64::{SourceBudget64, SourceMemory64},
};
use std::time::Instant;
const CAP: u64 = 64 << 20;
const TOL: f64 = 2e-12; // scaled algebraic equivalence, NOT bitwise sparse equivalence
#[derive(Clone, Copy)]
struct Term {
    field: Field,
    index: u64,
    weight: C,
}
struct Functional<'a, 'b> {
    stream: &'a TargetStream64<'b>,
    run: &'a DielectricYee64<'b>,
    source: &'a DipoleTfsf64<'b>,
    terms: Vec<Term>,
    offset: C,
    admitted: u64,
    started: Instant,
}
fn add(a: u64, b: u64) -> Result<u64, Error> {
    a.checked_add(b).ok_or(Error::Overflow)
}
fn multiply(a: u64, b: u64) -> Result<u64, Error> {
    a.checked_mul(b).ok_or(Error::Overflow)
}
fn term_bound(points: u64) -> Result<u64, Error> {
    let n = multiply(points, 48)?;
    if points > 1000 || n > 48000 {
        return Err(Error::Shape);
    }
    Ok(n)
}
impl<'a, 'b> Functional<'a, 'b> {
    fn new(
        stream: &'a TargetStream64<'b>,
        run: &'a DielectricYee64<'b>,
        source: &'a DipoleTfsf64<'b>,
        budget: u64,
    ) -> Result<Self, Error> {
        let started = Instant::now();
        let grid = run.sampler().layout();
        if grid.cells().iter().any(|&n| n > 24)
            || stream.run_identity != run.identity()
            || stream.source_identity != source.identity()
            || stream.axes != run.sampler().axes()
            || stream.dt.to_bits() != run.dt_s().to_bits()
            || stream.frequency.to_bits() != source.dipole().frequency_hz().to_bits()
            || !source.matches_run(run)
        {
            return Err(Error::InvalidCoefficient);
        }
        let n = term_bound(stream.quadrature)?;
        let fields = add(
            run.transport.field(Field::Electric).allocated_bytes(),
            run.transport.field(Field::Magnetic).allocated_bytes(),
        )?;
        let histories = add(
            run.history(Field::Electric).allocated_bytes(),
            run.history(Field::Magnetic).allocated_bytes(),
        )?;
        // Private fixed fixture admits caller axes/material/profiles, all test
        // vectors/transpose work, and preparation scratch in this 16 MiB reserve.
        // This is not a general external geometry-resource admission API.
        let base = add(
            add(fields, histories)?,
            add(source.allocated_preparation_bytes(), 16 << 20)?,
        )?;
        let admitted = add(base, multiply(n, std::mem::size_of::<Term>() as u64)?)?;
        if budget > CAP || admitted > budget {
            return Err(Error::Shape);
        }
        let mut terms = Vec::new();
        terms
            .try_reserve_exact(n as usize)
            .map_err(|_| Error::Shape)?;
        let actual = add(
            base,
            multiply(terms.capacity() as u64, std::mem::size_of::<Term>() as u64)?,
        )?;
        if actual > budget {
            return Err(Error::Shape);
        }
        stream.visit_panels(|p, weights| {
            for (slot, field) in [Field::Electric, Field::Magnetic].into_iter().enumerate() {
                for c in 0..3 {
                    stream.visit_corners(run.sampler(), field, c, p, |index, q, w, divisor| {
                        if field == Field::Electric {
                            let metric = run.sampler().electric(c, q)?;
                            if metric.epsilon != 1. || metric.loss != 0. {
                                return Err(Error::InvalidCoefficient);
                            }
                        }
                        if !divisor.is_finite() || divisor <= 0. {
                            return Err(Error::InvalidCoefficient);
                        }
                        if terms.len() as u64 >= n {
                            return Err(Error::Shape);
                        }
                        let weight = weights[slot * 3 + c].conj() * w / divisor;
                        if !weight.re.is_finite() || !weight.im.is_finite() {
                            return Err(Error::NonFinite);
                        }
                        terms.push(Term {
                            field,
                            index,
                            weight,
                        });
                        Ok(())
                    })?;
                }
            }
            Ok(())
        })?;
        let offset = stream.direct - (stream.incident_surface[0] + stream.incident_surface[1]);
        let out = Self {
            stream,
            run,
            source,
            terms,
            offset,
            admitted: actual,
            started,
        };
        out.fence()?;
        Ok(out)
    }
    fn fence(&self) -> Result<(), Error> {
        if self.started.elapsed().as_secs_f64() >= 120. || !self.source.matches_run(self.run) {
            return Err(Error::InvalidClock);
        }
        Ok(())
    }
    fn grouped(
        &self,
        mut read: impl FnMut(Field, u64) -> Result<C, Error>,
    ) -> Result<[C; 2], Error> {
        self.fence()?;
        let out = self.stream.project_with(|field, c, p| {
            self.stream
                .sample_with(self.run.sampler(), field, c, p, |i, _, _| read(field, i))
        })?;
        self.fence()?;
        Ok(out)
    }
    fn sparse(
        &self,
        mut read: impl FnMut(Field, u64) -> Result<C, Error>,
    ) -> Result<([C; 2], f64), Error> {
        self.fence()?;
        let mut sums = [C::new(0., 0.); 2];
        let mut absolute = 0.;
        for t in &self.terms {
            let v = t.weight * read(t.field, t.index)?;
            sums[usize::from(t.field == Field::Magnetic)] += v;
            absolute += v.re.hypot(v.im);
        }
        if sums.iter().any(|z| !z.re.is_finite() || !z.im.is_finite()) || !absolute.is_finite() {
            return Err(Error::NonFinite);
        }
        self.fence()?;
        Ok((sums, absolute))
    }
}
fn close(a: C, b: C, scale: f64) {
    let denominator = scale.max(a.re.hypot(a.im)).max(b.re.hypot(b.im));
    assert!(denominator.is_finite() && denominator > 0.);
    assert!(
        (a - b).re.hypot((a - b).im) <= TOL * denominator,
        "scaled algebra mismatch: {a:?} vs {b:?}, scale={denominator}"
    );
}
fn value(field: Field, i: u64) -> C {
    let f = if field == Field::Electric { 0.17 } else { 0.41 };
    C::new(
        ((i % 113) as f64 * f).sin(),
        ((i % 97) as f64 * (f + 0.03)).cos(),
    )
}
#[test]
fn checked_admission_and_clocks_no_propagation() {
    assert!(term_bound(u64::MAX).is_err());
    assert!(term_bound(1001).is_err());
    assert_eq!(term_bound(1000).unwrap(), 48000);
    assert!(multiply(u64::MAX, 32).is_err());
    assert!(add(u64::MAX, 1).is_err());
}
#[test]
fn actual_target_baseline_sparse_transposes_and_staggered_fit() {
    let started = Instant::now();
    let dx = 1. / 2048.;
    let dt = 0.4e-12;
    let axes: [Vec<f64>; 3] =
        core::array::from_fn(|_| (0..=24).map(|i| (i as f64 - 12.) * dx).collect());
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
    let materials = [Material {
        id: "baseline assumed PLA".into(),
        epsilon_r: [2.57; 3],
        mu_r: [1.; 3],
        sigma_s_m: 0.1287,
    }];
    let heights = [HeightField {
        id: "baseline compact coupon, not user aperture".into(),
        material: 0,
        origin_m: [-dx; 3],
        pitch_m: [dx; 2],
        shape: [2; 2],
        heights_m: vec![dx * 0.5, dx, dx * 1.5, dx],
    }];
    let sampler = PhysicalSampler64::new(&axes, &materials, &[], &heights, true).unwrap();
    let grid = sampler.layout();
    let source_memory = SourceMemory64::for_node_bounds(grid, [[5, 19]; 3]).unwrap();
    let state_memory = DielectricYee64::required_state_bytes(grid, &profiles, 1024).unwrap();
    let preflight = add(
        add(source_memory.preparation_peak_bytes, state_memory).unwrap(),
        32 << 20,
    )
    .unwrap();
    assert!(preflight < CAP);
    let dipole = Dipole::new(
        [0., 0., -5.],
        60e9,
        [C::new(1e-15, 0.3e-15), C::new(0., 0.), C::new(0., 0.)],
        "complex-phase ideal x dipole; not measured radar",
    )
    .unwrap();
    let mut source = DipoleTfsf64::prepare(
        &axes,
        &sampler,
        &profiles,
        dt,
        dipole,
        [[axes[0][5], axes[0][19]]; 3],
        SourceBudget64 {
            max_candidates: 1_000_000,
            max_bytes: 16 << 20,
            max_steps: 1,
        },
    )
    .unwrap();
    let mut run = DielectricYee64::new(
        sampler,
        &axes,
        &profiles,
        dt,
        [6; 3],
        1024,
        16 << 20,
        1 << 20,
    )
    .unwrap();
    source.initialize(&mut run).unwrap(); // existing fresh-zero source setup; no time step
    let bounds = [[axes[0][8], axes[0][16]]; 3];
    let mut stream =
        TargetStream64::new(&axes, &run, &source, bounds, [0., 0., 3000.], 0, 1000, 64).unwrap();
    let identity = stream.source_identity;
    stream.source_identity = identity.wrapping_add(1);
    assert!(Functional::new(&stream, &run, &source, CAP).is_err());
    stream.source_identity = identity;
    let dt_saved = stream.dt;
    stream.dt *= 0.5;
    assert!(Functional::new(&stream, &run, &source, CAP).is_err());
    stream.dt = dt_saved;
    let frequency = stream.frequency;
    stream.frequency *= 1.01;
    assert!(Functional::new(&stream, &run, &source, CAP).is_err());
    stream.frequency = frequency;
    assert!(TargetStream64::new(&axes, &run, &source, bounds, [0., 0., 0.], 0, 1000, 64).is_err());
    assert!(
        TargetStream64::new(
            &axes,
            &run,
            &source,
            [[axes[0][11], axes[0][13]]; 3],
            [0., 0., 3000.],
            0,
            1000,
            64
        )
        .is_err()
    );
    let mut off_nodes = bounds;
    off_nodes[0][0] += dx / 3.;
    assert!(
        TargetStream64::new(
            &axes,
            &run,
            &source,
            off_nodes,
            [0., 0., 3000.],
            0,
            1000,
            64
        )
        .is_err()
    );
    assert!(Functional::new(&stream, &run, &source, 0).is_err());
    let functional = Functional::new(&stream, &run, &source, CAP).unwrap();
    assert!(Functional::new(&stream, &run, &source, functional.admitted - 1).is_err());
    assert!(functional.sparse(|_, _| Ok(C::new(f64::NAN, 0.))).is_err());
    assert!(
        functional
            .grouped(|_, _| Ok(C::new(f64::INFINITY, 0.)))
            .is_err()
    );
    let (sparse, scale) = functional.sparse(|f, i| Ok(value(f, i))).unwrap();
    let grouped = functional.grouped(|f, i| Ok(value(f, i))).unwrap();
    let legacy = stream
        .legacy_project(|field, c, p| {
            stream.legacy_sample(run.sampler(), field, c, p, |i, _, _| Ok(value(field, i)))
        })
        .unwrap();
    for k in 0..2 {
        assert_eq!(legacy[k].re.to_bits(), grouped[k].re.to_bits());
        assert_eq!(legacy[k].im.to_bits(), grouped[k].im.to_bits());
    }
    for k in 0..2 {
        close(grouped[k], sparse[k], scale);
    }
    // Non-real unit bases on first/middle/last active index of every E/H component.
    let mut bases = 0;
    for field in [Field::Electric, Field::Magnetic] {
        for component in 0..3 {
            let mut indices = functional
                .terms
                .iter()
                .filter(|t| t.field == field && grid.decode(field, t.index).unwrap().0 == component)
                .map(|t| t.index)
                .collect::<Vec<_>>();
            indices.sort_unstable();
            indices.dedup();
            for slot in [0, indices.len() / 2, indices.len() - 1] {
                let index = indices[slot];
                let read = |f, i| {
                    Ok(if f == field && i == index {
                        C::new(0.7, -0.31)
                    } else {
                        C::new(0., 0.)
                    })
                };
                let (a, scale) = functional.sparse(read).unwrap();
                let b = functional.grouped(read).unwrap();
                let scale = scale.max(1e-250);
                close(a[0] + a[1], b[0] + b[1], scale);
                bases += 1;
            }
        }
    }
    assert_eq!(bases, 18);
    // Complex bilinear and Hermitian transposes, not confused with each other.
    let a = C::new(-0.37, 0.81);
    let linear = sparse[0] + sparse[1];
    let mut bilinear = C::new(0., 0.);
    let mut hermitian = C::new(0., 0.);
    for t in &functional.terms {
        let x = value(t.field, t.index);
        bilinear += (a * t.weight) * x;
        hermitian += (t.weight.conj() * a).conj() * x;
    }
    close(a * linear, bilinear, scale * a.norm());
    close(a.conj() * linear, hermitian, scale * a.norm());
    let incident = |field: Field, i: u64| -> Result<C, Error> {
        let (c, q) = grid.decode(field, i).ok_or(Error::InvalidIndex)?;
        let p = core::array::from_fn(|axis| stream.coordinate(field, c, axis, q[axis] as usize));
        let v = source.dipole().field(p).map_err(|_| Error::NonFinite)?;
        let mass = if field == Field::Electric {
            run.sampler().electric(c, q)?.mass.sqrt()
        } else {
            MU0 * run.sampler().magnetic(c, q)?
        };
        Ok((if field == Field::Electric {
            v.e[c]
        } else {
            v.h[c]
        })
        .conj()
            * mass)
    };
    let grouped_inc = functional.grouped(incident).unwrap();
    let (inc, iscale) = functional.sparse(incident).unwrap();
    close(grouped_inc[0], stream.incident_surface[0], iscale);
    close(grouped_inc[1], stream.incident_surface[1], iscale);
    close(
        inc[0] + inc[1] + functional.offset,
        stream.direct,
        iscale + stream.direct.norm(),
    );
    // Manufactured traces are pure inputs to existing Fit; no imported run state.
    let mut fits = [Fit::default(), Fit::default()];
    for n in 1..=37 {
        let phases = [
            2. * std::f64::consts::PI * 60e9 * n as f64 * dt,
            2. * std::f64::consts::PI * 60e9 * (n as f64 - 0.5) * dt,
        ];
        let sample = functional
            .grouped(|field, i| {
                let slot = usize::from(field == Field::Magnetic);
                Ok(C::new(
                    (value(field, i) * C::from_polar(1., phases[slot])).re + 0.023,
                    0.,
                ))
            })
            .unwrap();
        for k in 0..2 {
            fits[k].push(sample[k], phases[k]);
        }
    }
    for k in 0..2 {
        close(fits[k].phasor().unwrap(), grouped[k], scale);
    }
    let mut expired = Functional::new(&stream, &run, &source, CAP).unwrap();
    expired.started -= std::time::Duration::from_secs(121);
    assert!(expired.sparse(|f, i| Ok(value(f, i))).is_err());
    assert!(expired.grouped(|f, i| Ok(value(f, i))).is_err());
    assert_eq!(run.transport.completed_steps(), 0);
    assert!(stream.reading().is_err());
    assert!(started.elapsed().as_secs_f64() < 120.);
    println!(
        "target functional host-only: cells={:?} quadrature={} terms={} preflight={} admitted={} elapsed_s={} no evolution; baseline-only no height-invariance proof",
        grid.cells(),
        stream.quadrature,
        functional.terms.len(),
        preflight,
        functional.admitted,
        started.elapsed().as_secs_f64()
    );
}

// Frozen pre-refactor grouping oracle, copied verbatim except method names.
impl TargetStream64<'_> {
    fn legacy_sample(
        &self,
        sampler: &PhysicalSampler64<'_>,
        field: Field,
        c: usize,
        p: [f64; 3],
        mut read: impl FnMut(u64, [u64; 3], f64) -> Result<C, Error>,
    ) -> Result<C, Error> {
        let grid = sampler.layout();
        let bounds = grid.bounds(field, c).ok_or(Error::InvalidIndex)?;
        let mut lower = [0usize; 3];
        let mut weight = [0.; 3];
        for a in 0..3 {
            let begin = bounds.start[a] as usize;
            let end = bounds.end[a] as usize;
            if p[a] < self.coordinate(field, c, a, begin)
                || p[a] > self.coordinate(field, c, a, end - 1)
            {
                return Err(Error::InvalidIndex);
            }
            let mut lo = begin;
            let mut hi = end - 1;
            while hi - lo > 1 {
                let m = (lo + hi) / 2;
                if self.coordinate(field, c, a, m) <= p[a] {
                    lo = m;
                } else {
                    hi = m;
                }
            }
            lower[a] = lo;
            let x = self.coordinate(field, c, a, lo);
            weight[a] = (p[a] - x) / (self.coordinate(field, c, a, hi) - x);
        }
        let mut total = C::new(0., 0.);
        for bits in 0..8 {
            let q = core::array::from_fn(|a| (lower[a] + ((bits >> a) & 1)) as u64);
            let w = (0..3)
                .map(|a| {
                    if ((bits >> a) & 1) == 0 {
                        1. - weight[a]
                    } else {
                        weight[a]
                    }
                })
                .product::<f64>();
            if w == 0. {
                continue;
            }
            let i = grid.index(field, c, q).ok_or(Error::InvalidIndex)?;
            let mass = if field == Field::Electric {
                sampler.electric(c, q)?.mass.sqrt()
            } else {
                MU0 * sampler.magnetic(c, q)?
            };
            total += w * read(i, q, mass)? / mass;
        }
        Ok(total)
    }
    fn legacy_project(
        &self,
        mut sample: impl FnMut(Field, usize, [f64; 3]) -> Result<C, Error>,
    ) -> Result<[C; 2], Error> {
        let mut sums = [C::new(0., 0.); 2];
        for axis in 0..3 {
            let a = (axis + 1) % 3;
            let b = (axis + 2) % 3;
            for side in 0..2 {
                for i in self.limits[a][0]..self.limits[a][1] {
                    for j in self.limits[b][0]..self.limits[b][1] {
                        let mut p = [0.; 3];
                        p[axis] = self.axes[axis][self.limits[axis][side]];
                        p[a] = (self.axes[a][i] + self.axes[a][i + 1]) / 2.;
                        p[b] = (self.axes[b][j] + self.axes[b][j + 1]) / 2.;
                        let mut normal = [0.; 3];
                        normal[axis] = if side == 0 { -1. } else { 1. };
                        let area = (self.axes[a][i + 1] - self.axes[a][i])
                            * (self.axes[b][j + 1] - self.axes[b][j]);
                        let weights = self
                            .kernel
                            .weights(p, normal, area)
                            .map_err(|_| Error::InvalidCoefficient)?;
                        for (slot, field) in [Field::Electric, Field::Magnetic].iter().enumerate() {
                            for c in 0..3 {
                                sums[slot] += weights[3 * slot + c].conj() * sample(*field, c, p)?;
                            }
                        }
                    }
                }
            }
        }
        if sums.iter().any(|z| !z.re.is_finite() || !z.im.is_finite()) {
            return Err(Error::NonFinite);
        }
        Ok(sums)
    }
}
