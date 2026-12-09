//! Experimental exact orbit quotient. Full-grid metric/stencil authority; no production API.
use metaclaw_harp::{
    Layout,
    copper_edit::C64,
    float64::Coefficients,
    incident_direct::{Budget, TfsfDirect},
    incident_field::Dipole,
    physical::{EPS0, HeightField, Material, PhysicalMesh},
    tiled_grid::{Field, GlobalYee64},
};
use std::collections::BTreeMap;
struct Quotient {
    map: Vec<Option<(usize, f64)>>,
    representatives: Vec<usize>,
    weights: Vec<usize>,
    values: Vec<f64>,
    history: Vec<[f64; 2]>,
}
fn parity(f: Field, c: usize, a: usize) -> f64 {
    let table = match (f, a) {
        (Field::Electric, 0) => [1., -1., -1.],
        (Field::Electric, 1) => [1., -1., 1.],
        (Field::Magnetic, 0) => [-1., 1., 1.],
        (Field::Magnetic, 1) => [-1., 1., -1.],
        _ => unreachable!(),
    };
    table[c]
}
impl Quotient {
    fn new(g: GlobalYee64, f: Field) -> Self {
        let mut canonical = Vec::new();
        let mut slots = BTreeMap::new();
        for i in 0..g.count(f) {
            let (c, mut q) = g.decode(f, i).unwrap();
            let mut sign = 1.;
            let mut zero = false;
            for (a, coordinate) in q.iter_mut().enumerate().take(2) {
                let half = u64::from(if f == Field::Electric { a == c } else { a != c });
                let t = 2 * *coordinate + half;
                let n = g.cells()[a];
                if t == n && parity(f, c, a) < 0. {
                    zero = true;
                }
                if t < n {
                    *coordinate = n - *coordinate - half;
                    sign *= parity(f, c, a);
                }
            }
            let key = g.index(f, c, q).unwrap() as usize;
            canonical.push(if zero { None } else { Some((key, sign)) });
            if !zero {
                slots.insert(key, 0usize);
            }
        }
        let representatives = slots.keys().copied().collect::<Vec<_>>();
        for (i, key) in representatives.iter().enumerate() {
            slots.insert(*key, i);
        }
        let map = canonical
            .into_iter()
            .map(|x| x.map(|(i, s)| (slots[&i], s)))
            .collect::<Vec<_>>();
        let mut weights = vec![0; representatives.len()];
        for (i, _) in map.iter().flatten() {
            weights[*i] += 1;
        }
        let n = representatives.len();
        Self {
            map,
            representatives,
            weights,
            values: vec![0.; n],
            history: vec![[0.; 2]; n],
        }
    }
    fn value(&self, i: Option<usize>) -> f64 {
        i.and_then(|i| self.map[i])
            .map_or(0., |(r, s)| s * self.values[r])
    }
    fn hist(&self, i: usize, k: usize) -> f64 {
        self.map[i].map_or(0., |(r, s)| s * self.history[r][k])
    }
    fn verify(&self, full: &[f64], hist: &[[f64; 2]]) -> [f64; 3] {
        let (mut diff, mut scale, mut hd, mut hs) = (0f64, 0f64, 0f64, 0f64);
        let mut fullnorm = 0.;
        for (i, v) in full.iter().enumerate() {
            diff = diff.max((v - self.value(Some(i))).abs());
            scale = scale.max(v.abs());
            fullnorm += v * v;
            for (k, v) in hist[i].iter().enumerate() {
                hd = hd.max((*v - self.hist(i, k)).abs());
                hs = hs.max(v.abs());
            }
        }
        let qnorm = self
            .values
            .iter()
            .zip(&self.weights)
            .map(|(v, w)| v * v * (*w as f64))
            .sum::<f64>();
        [
            diff / scale.max(1e-300),
            hd / hs.max(1e-300),
            (qnorm - fullnorm).abs() / fullnorm.max(1e-300),
        ]
    }
}
fn step(q: &mut Quotient, input: &Quotient, f: Field, l: &Layout, c: &Coefficients<'_>, dt: f64) {
    for r in 0..q.values.len() {
        let index = q.representatives[r];
        let (component, coord) = l.decode(index, f == Field::Electric);
        let mut pos = coord.map(|x| x as i32);
        if f == Field::Electric {
            for (a, p) in pos.iter_mut().enumerate() {
                if a != component {
                    *p += 1;
                }
            }
        }
        let mut sum = 0.;
        let mut term = 0;
        for loop_index in 0..if f == Field::Magnetic { 2 } else { 3 } {
            if f == Field::Electric && loop_index == component {
                continue;
            }
            let (axis, source) = if f == Field::Magnetic {
                (
                    (component + 1 + loop_index) % 3,
                    (component + 2 - loop_index) % 3,
                )
            } else {
                (3 - loop_index - component, loop_index)
            };
            let mut other = pos;
            other[axis] += if f == Field::Magnetic { 1 } else { -1 };
            let d = if f == Field::Magnetic {
                let a = l.electric_index(source, pos);
                let b = l.electric_index(source, other);
                let v0 = a.map_or(0., |i| c.ie[i] * input.value(Some(i)));
                let v1 = b.map_or(0., |i| c.ie[i] * input.value(Some(i)));
                let mut d =
                    (v1 - v0) * c.sh[index] / c.widths[l.v[28 + axis] as usize + coord[axis]];
                d *= if term == 0 { 1. } else { -1. };
                d
            } else {
                let a = l.magnetic_index(source, pos);
                let b = l.magnetic_index(source, other);
                let width = l.v[28 + axis] as usize + pos[axis] as usize;
                let v0 = a.map_or(0., |i| c.sh[i] * input.value(Some(i)) / c.widths[width]);
                let v1 = b.map_or(0., |i| c.sh[i] * input.value(Some(i)) / c.widths[width - 1]);
                c.ie[index]
                    * (if component == (source + 2) % 3 {
                        1.
                    } else {
                        -1.
                    })
                    * (v1 - v0)
            };
            let row = l.profile_row(axis, pos[axis] as usize, f == Field::Electric);
            let profile = &c.profiles[3 * row..3 * row + 3];
            let next = profile[2] * q.history[r][term] + profile[1] * d;
            q.history[r][term] = next;
            sum += profile[0] * d + next;
            term += 1;
        }
        q.values[r] = if f == Field::Magnetic {
            q.values[r] - dt * sum
        } else if c.pec[index] != 0 {
            0.
        } else {
            c.ca[index] * q.values[r] + c.cb[index] * sum
        };
    }
}
fn source(q: &mut Quotient, corrections: &[(usize, C64)], phase: C64) {
    for r in 0..q.values.len() {
        let i = q.representatives[r];
        if let Ok(k) = corrections.binary_search_by_key(&i, |v| v.0) {
            q.values[r] += (corrections[k].1 * phase).re;
        }
    }
}
fn source_parity(q: &Quotient, corrections: &[(usize, C64)]) -> f64 {
    let mut full = vec![C64::new(0., 0.); q.map.len()];
    for &(i, v) in corrections {
        full[i] = v;
    }
    let (mut error, mut scale) = (0f64, 0f64);
    for (i, v) in full.iter().enumerate() {
        let expected = q.map[i].map_or(C64::new(0., 0.), |(r, s)| full[q.representatives[r]] * s);
        error = error.max((v - expected).norm());
        scale = scale.max(v.norm());
    }
    error / scale.max(1e-300)
}
fn preflight(
    q: &Quotient,
    g: GlobalYee64,
    f: Field,
    field: &[f64],
    corrections: &[(usize, C64)],
) -> Result<(), &'static str> {
    let mut currents = vec![C64::new(0., 0.); q.map.len()];
    for &(i, v) in corrections {
        currents[i] = v;
    }
    for component in 0..3 {
        let (mut error, mut scale, mut source_error, mut source_scale) = (0f64, 0f64, 0f64, 0f64);
        for i in 0..q.map.len() {
            if g.decode(f, i as u64).unwrap().0 != component {
                continue;
            }
            error = error.max((field[i] - q.value(Some(i))).abs());
            scale = scale.max(field[i].abs());
            let expected = q.map[i].map_or(C64::new(0., 0.), |(r, sign)| {
                currents[q.representatives[r]] * sign
            });
            source_error = source_error.max((currents[i] - expected).norm());
            source_scale = source_scale.max(currents[i].norm());
        }
        if !error.is_finite()
            || !source_error.is_finite()
            || error / scale.max(1e-300) > 1e-11
            || source_error / source_scale.max(1e-300) > 1e-11
        {
            return Err("discrete initial mask or source violates component symmetry");
        }
    }
    Ok(())
}
fn run_quotient(
    pml: usize,
    source_margin: usize,
    expect_mask_rejection: bool,
    between_samples: bool,
) {
    let started = std::time::Instant::now();
    let n = if pml == 1 { 20usize } else { 22usize };
    let dx = 299792458. / 60e9 / 8.;
    let pitch = 2. * dx;
    let axes = core::array::from_fn(|a| {
        (0..=n)
            .map(|i| (i as f64 - n as f64 / 2.) * dx + if a == 2 { 0.00125 } else { 0. })
            .collect::<Vec<_>>()
    });
    let m = [Material {
        id: "symmetric assumed PLA".into(),
        epsilon_r: [2.57; 3],
        mu_r: [1.; 3],
        sigma_s_m: std::f64::consts::TAU * 60e9 * EPS0 * 2.57 * 0.015,
    }];
    let heights = (0..16)
        .map(|i| {
            let x = (i % 4usize).min(3 - i % 4);
            let y = (i / 4usize).min(3 - i / 4);
            [0.001, 0.0015, 0.002, 0.0025][2 * y + x]
        })
        .collect();
    let h = [HeightField {
        id: "mirrored 4x4 steps".into(),
        material: 0,
        origin_m: [-2. * pitch, -2. * pitch, 0.],
        pitch_m: [pitch; 2],
        shape: [4, 4],
        heights_m: heights,
    }];
    let mesh =
        PhysicalMesh::compile_with_height_fields(axes.clone(), &m, &[], &[], &h, true).unwrap();
    let dt = 0.7 * mesh.cfl_limit();
    let g = GlobalYee64::new([n as u64; 3]).unwrap();
    // Conservative entire small-test plan; not production/resource admission.
    let plan = 1024 * (g.count(Field::Electric) + g.count(Field::Magnetic));
    assert!(plan < 64 << 20);
    let dipole = Dipole::new(
        [0., 0., -5.],
        60e9,
        [C64::new(1e-15, 0.), C64::new(0., 0.), C64::new(0., 0.)],
        "quotient control",
    )
    .unwrap();
    let bounds = core::array::from_fn(|a| {
        [
            axes[a][source_margin]
                + if (pml > 1 || between_samples) && !expect_mask_rejection {
                    0.25 * dx
                } else {
                    0.
                },
            axes[a][n - source_margin]
                - if (pml > 1 || between_samples) && !expect_mask_rejection {
                    0.25 * dx
                } else {
                    0.
                },
        ]
    });
    let mut full = TfsfDirect::new_ideal_dipole(
        &mesh,
        dt,
        pml,
        &dipole,
        bounds,
        Budget {
            max_cells: n * n * n,
            max_steps: 120,
            max_bytes: 64 << 20,
        },
    )
    .unwrap();
    full.set_threads(1).unwrap();
    let h_geometry_placeholder = h[0].clone();
    let mut e = Quotient::new(g, Field::Electric);
    let mut h = Quotient::new(g, Field::Magnetic);
    // TFSF starts with its masked incident field, not zero fields. Restrict that
    // exact full-grid initial state; retain its native half-step magnetic clock.
    for (r, &i) in e.representatives.iter().enumerate() {
        e.values[r] = full.electric()[i];
        e.history[r] = full.electric_history()[i];
    }
    for (r, &i) in h.representatives.iter().enumerate() {
        h.values[r] = full.magnetic()[i];
        h.history[r] = full.magnetic_history()[i];
    }
    println!(
        "initial parity pml={pml} E={:?} H={:?}",
        e.verify(full.electric(), full.electric_history()),
        h.verify(full.magnetic(), full.magnetic_history())
    );
    let worst = (0..e.map.len())
        .max_by(|&a, &b| {
            (full.electric()[a] - e.value(Some(a)))
                .abs()
                .total_cmp(&(full.electric()[b] - e.value(Some(b))).abs())
        })
        .unwrap();
    println!(
        "worst initial E full index={worst} coordinate={:?} actual={} quotient={}",
        g.decode(Field::Electric, worst as u64),
        full.electric()[worst],
        e.value(Some(worst))
    );
    let admitted = preflight(
        &e,
        g,
        Field::Electric,
        full.electric(),
        full.electric_source_corrections(),
    )
    .and_then(|_| {
        preflight(
            &h,
            g,
            Field::Magnetic,
            full.magnetic(),
            full.magnetic_source_corrections(),
        )
    });
    if expect_mask_rejection {
        assert!(admitted.is_err());
        println!("exact-on-sample symmetry preflight rejected as required: {admitted:?}");
        return;
    }
    admitted.unwrap();
    assert!(
        e.verify(full.electric(), full.electric_history())
            .iter()
            .all(|v| *v < 1e-11)
    );
    assert!(
        h.verify(full.magnetic(), full.magnetic_history())
            .iter()
            .all(|v| *v < 1e-11)
    );
    assert!(e.weights.contains(&2) && e.weights.contains(&4));
    assert!(h.weights.contains(&2) && h.weights.contains(&4));
    let source_error = [
        source_parity(&e, full.electric_source_corrections()),
        source_parity(&h, full.magnetic_source_corrections()),
    ];
    println!("source correction parity {source_error:?}");
    assert!(source_error.iter().all(|v| *v < 1e-11));
    println!(
        "full E/H={}/{} quotient E/H={}/{} test plan bytes={plan}",
        e.map.len(),
        h.map.len(),
        e.values.len(),
        h.values.len()
    );
    let profiles = metaclaw_harp::physical::boundary64::exterior_cpml(
        &axes,
        dt,
        [[pml; 2]; 3],
        metaclaw_harp::physical::CpmlSettings {
            reflection: 1e-8,
            kappa: 3.,
            alpha_rate: 0.,
            grading_order: 3.,
        },
    )
    .unwrap();
    let storage_plan = if pml > 1 || between_samples {
        Some(
            metaclaw_harp::symmetry_storage64::SymmetryPlan64::new(
                metaclaw_harp::symmetry_storage64::SymmetryInput {
                    axes: &axes,
                    profiles: &profiles,
                    height: &h_geometry_placeholder,
                    material: &m[0],
                    source_position_m: [0., 0., -5.],
                    moment_x_re_im: [1e-15, 0.],
                    frequency_hz: 60e9,
                    mask_bounds: bounds,
                },
            )
            .unwrap(),
        )
    } else {
        None
    };
    let mut compact = storage_plan.as_ref().map(|p| {
        metaclaw_harp::symmetry_storage64::SymmetryStorage64::zeroed(p, 1024, 64 << 20).unwrap()
    });
    let mut raw = storage_plan.as_ref().map(|p| {
        assert!(
            metaclaw_harp::symmetry_recurrence::RawSymmetryRun::new(p, dt, pml, 120, 1024).is_err()
        );
        assert!(
            metaclaw_harp::symmetry_recurrence::RawSymmetryRun::new(p, dt, pml, 121, 128 << 20)
                .is_err()
        );
        assert!(
            metaclaw_harp::symmetry_recurrence::RawSymmetryRun::new(
                p,
                f64::NAN,
                pml,
                120,
                128 << 20
            )
            .is_err()
        );
        assert!(
            metaclaw_harp::symmetry_recurrence::RawSymmetryRun::new(p, dt, pml + 1, 120, 128 << 20)
                .is_err()
        );
        assert!(
            metaclaw_harp::symmetry_recurrence::RawSymmetryRun::new(
                p,
                dt,
                usize::MAX,
                120,
                128 << 20
            )
            .is_err()
        );
        metaclaw_harp::symmetry_recurrence::RawSymmetryRun::new(p, dt, pml, 120, 128 << 20).unwrap()
    });
    let mut sampled = storage_plan.as_ref().map(|p| {
        assert!(
            metaclaw_harp::symmetry_sampled::RawSampledSymmetryRun::new(p, dt, 20, 1024).is_err()
        );
        let run = metaclaw_harp::symmetry_sampled::RawSampledSymmetryRun::new(p, dt, 20, 64 << 20)
            .unwrap();
        println!("sampled quotient memory: {:?}", run.memory());
        assert!(run.memory().accounted_live_bytes <= run.memory().planned_payload_peak);
        for f in [Field::Electric, Field::Magnetic] {
            let field = if f == Field::Electric {
                full.electric()
            } else {
                full.magnetic()
            };
            let source = if f == Field::Electric {
                full.electric_source_corrections()
            } else {
                full.magnetic_source_corrections()
            };
            for component in 0..3 {
                let (mut error, mut scale, mut ce, mut cs) = (0f64, 0f64, 0f64, 0f64);
                for i in 0..g.count(f) {
                    let (c, q) = g.decode(f, i).unwrap();
                    if c != component {
                        continue;
                    }
                    let v = run.get(f, c, q).unwrap();
                    error = error.max((v - field[i as usize]).abs());
                    scale = scale.max(field[i as usize].abs());
                    error = error.max(
                        (run.initial_source_sample(f, c, q).unwrap() - field[i as usize]).abs(),
                    );
                    let current = source
                        .binary_search_by_key(&(i as usize), |v| v.0)
                        .map_or(C64::new(0., 0.), |k| source[k].1);
                    ce = ce.max((run.correction(f, c, q).unwrap() - current).norm());
                    cs = cs.max(current.norm());
                }
                println!(
                    "sampled initial/source {f:?} component {component}: {} {}",
                    error / scale.max(1e-300),
                    ce / cs.max(1e-300)
                );
                assert!(error <= 1e-11 * scale.max(1e-300));
                assert!(ce <= 1e-11 * cs.max(1e-300));
            }
        }
        run
    });
    for t in 0..120 {
        assert!(started.elapsed().as_secs_f64() < 120.);
        let c = full.physical_coefficients();
        step(&mut h, &e, Field::Magnetic, &mesh.layout, &c, dt);
        source(
            &mut h,
            full.magnetic_source_corrections(),
            C64::from_polar(1., -std::f64::consts::TAU * 60e9 * t as f64 * dt),
        );
        step(&mut e, &h, Field::Electric, &mesh.layout, &c, dt);
        source(
            &mut e,
            full.electric_source_corrections(),
            C64::from_polar(1., -std::f64::consts::TAU * 60e9 * (t as f64 + 0.5) * dt),
        );
        full.advance(1).unwrap();
        if let Some(raw) = raw.as_mut() {
            raw.advance(1).unwrap();
        }
        if t < 20
            && let Some(sampled) = sampled.as_mut()
        {
            sampled.advance(1).unwrap();
        }
        if [0, 1, 4, 19, 59, 119].contains(&t) {
            let er = e.verify(full.electric(), full.electric_history());
            let hr = h.verify(full.magnetic(), full.magnetic_history());
            println!("step={} E[field,history,norm]={er:?} H={hr:?}", t + 1);
            assert!(er.iter().chain(&hr).all(|v| v.is_finite() && *v < 1e-11));
            if let Some(raw) = raw.as_ref() {
                for field in [Field::Electric, Field::Magnetic] {
                    let (reference, history) = if field == Field::Electric {
                        (full.electric(), full.electric_history())
                    } else {
                        (full.magnetic(), full.magnetic_history())
                    };
                    let (mut error, mut scale, mut he, mut hs, mut fullnorm, mut qnorm) =
                        (0f64, 0f64, 0f64, 0f64, 0f64, 0f64);
                    for i in 0..g.count(field) {
                        let (c, q) = g.decode(field, i).unwrap();
                        let v = raw.get(field, c, q).unwrap();
                        error = error.max((reference[i as usize] - v).abs());
                        scale = scale.max(reference[i as usize].abs());
                        fullnorm += reference[i as usize] * reference[i as usize];
                        for (term, &expected_history) in history[i as usize].iter().enumerate() {
                            let axis = if field == Field::Magnetic {
                                (c + 1 + term) % 3
                            } else {
                                3 - (0..3).filter(|&v| v != c).nth(term).unwrap() - c
                            };
                            let v = raw.history(field, c, axis, q).unwrap();
                            he = he.max((expected_history - v).abs());
                            hs = hs.max(expected_history.abs());
                        }
                    }
                    let p = storage_plan.as_ref().unwrap();
                    for i in 0..p.count(field) {
                        let (c, q) = p.decode(field, i).unwrap();
                        let v = raw.get(field, c, q).unwrap();
                        qnorm += v
                            * v
                            * p.representative(field, c, q).unwrap().unwrap().orbit_weight as f64;
                    }
                    let errors = [
                        error / scale.max(1e-300),
                        he / hs.max(1e-300),
                        (qnorm - fullnorm).abs() / fullnorm.max(1e-300),
                    ];
                    println!(
                        "raw representative recurrence step {} {field:?}: {errors:?}",
                        t + 1
                    );
                    assert!(errors.iter().all(|v| v.is_finite() && *v < 1e-11));
                }
            }
            if t < 20
                && let Some(sampled) = sampled.as_ref()
            {
                for f in [Field::Electric, Field::Magnetic] {
                    let (field, history) = if f == Field::Electric {
                        (full.electric(), full.electric_history())
                    } else {
                        (full.magnetic(), full.magnetic_history())
                    };
                    let (mut error, mut scale, mut he, mut hs) = (0f64, 0f64, 0f64, 0f64);
                    for i in 0..g.count(f) {
                        let (c, q) = g.decode(f, i).unwrap();
                        error =
                            error.max((sampled.get(f, c, q).unwrap() - field[i as usize]).abs());
                        scale = scale.max(field[i as usize].abs());
                        for (term, &expected) in history[i as usize].iter().enumerate() {
                            let a = if f == Field::Magnetic {
                                (c + 1 + term) % 3
                            } else {
                                3 - (0..3).filter(|&a| a != c).nth(term).unwrap() - c
                            };
                            he = he.max((sampled.history(f, c, a, q).unwrap() - expected).abs());
                            hs = hs.max(expected.abs());
                        }
                    }
                    println!(
                        "sampled recurrence step {} {f:?}: {} {}",
                        t + 1,
                        error / scale.max(1e-300),
                        he / hs.max(1e-300)
                    );
                    assert!(error <= 1e-11 * scale.max(1e-300));
                    assert!(he <= 1e-11 * hs.max(1e-300));
                }
            }
            if let Some(storage) = compact.as_mut() {
                for (field, reference) in [(Field::Electric, &e), (Field::Magnetic, &h)] {
                    for (r, &index) in reference.representatives.iter().enumerate() {
                        let (c, q) = g.decode(field, index as u64).unwrap();
                        storage.set(field, c, q, reference.values[r]).unwrap();
                        for term in 0..2 {
                            let axis = if field == Field::Magnetic {
                                (c + 1 + term) % 3
                            } else {
                                3 - (0..3).filter(|&v| v != c).nth(term).unwrap() - c
                            };
                            storage
                                .set_history(field, c, axis, q, reference.history[r][term])
                                .unwrap();
                        }
                    }
                    for i in 0..g.count(field) {
                        let (c, q) = g.decode(field, i).unwrap();
                        assert_eq!(
                            storage.get(field, c, q).unwrap(),
                            reference.value(Some(i as usize))
                        );
                        let rep = storage_plan
                            .as_ref()
                            .unwrap()
                            .representative(field, c, q)
                            .unwrap();
                        if let Some(r) = rep {
                            assert_eq!(
                                r.orbit_weight as usize,
                                reference.weights[reference.map[i as usize].unwrap().0]
                            );
                        }
                        for term in 0..2 {
                            let axis = if field == Field::Magnetic {
                                (c + 1 + term) % 3
                            } else {
                                3 - (0..3).filter(|&v| v != c).nth(term).unwrap() - c
                            };
                            assert_eq!(
                                storage.history(field, c, axis, q).unwrap(),
                                reference.hist(i as usize, term)
                            );
                        }
                    }
                }
            }
        }
    }
    if let Some(sampled) = sampled.as_mut() {
        assert_eq!(sampled.completed_steps(), 20);
        assert!(!sampled.failed());
        assert!(sampled.advance(1).is_err());
    }
    if let Some(raw) = raw.as_mut() {
        assert_eq!(raw.completed_steps(), 120);
        assert!(!raw.failed());
        assert!(raw.advance(1).is_err());
        assert_eq!(raw.completed_steps(), 120);
        assert!(!raw.failed());
    }
    if pml > 1 {
        assert!(full.electric_history().iter().flatten().any(|v| *v != 0.));
    }
    assert!(full.magnetic_history().iter().flatten().any(|v| *v != 0.));
}

#[test]
fn exact_mirror_quotient_matches_full_coupled_fields_histories_and_source() {
    run_quotient(1, 3, false, false);
}
#[test]
fn exact_mirror_quotient_retains_both_active_cpml_histories() {
    run_quotient(2, 4, false, true);
}

#[test]
fn exact_on_sample_mask_is_rejected_by_component_symmetry_preflight() {
    run_quotient(2, 4, true, false);
}

#[test]
fn raw_representative_recurrence_on_second_grid() {
    run_quotient(1, 3, false, true);
}

/// A deliberately exact dyadic lattice control, not a blanket node-mask waiver.
/// Existing conservative SymmetryPlan and production source gates are unchanged.
#[test]
fn exactly_mirrored_node_mask_reuses_unchanged_production_source() {
    node_symmetry_case(24, 5. * 2f64.powi(-13), 20, 127);
}
#[test]
fn prepared_tile_bounded_size_ladder() {
    for n in [20, 22] {
        node_symmetry_case(n, 7. * 2f64.powi(-13), 10, 31);
    }
}
fn node_symmetry_case(n: usize, dx: f64, steps: usize, tile_size: usize) {
    use metaclaw_harp::{
        near_to_far::YeeLattice,
        physical::{CpmlSettings, boundary64::exterior_cpml, sampler64::PhysicalSampler64},
        source_transport64::{DipoleTfsf64, SourceBudget64},
        yee_transport64::DielectricYee64,
    };
    let started = std::time::Instant::now();
    let mut mirrored = vec![0.; n + 1];
    for i in 1..=n / 2 {
        mirrored[n / 2 + i] = i as f64 * dx;
        mirrored[n / 2 - i] = -mirrored[n / 2 + i];
    }
    let axes: [Vec<f64>; 3] = core::array::from_fn(|a| {
        mirrored
            .iter()
            .map(|&x| x + if a == 2 { 2f64.powi(-10) } else { 0. })
            .collect()
    });
    assert!(
        axes.iter()
            .all(|axis| axis.windows(2).all(|w| w[1] - w[0] == dx))
    );
    for axis in &axes[..2] {
        assert!(axis.iter().zip(axis.iter().rev()).all(|(&x, &y)| x == -y));
    }
    let pitch = 299792458. / 60e9 / 4.;
    let materials = [Material {
        id: "node symmetry PLA".into(),
        epsilon_r: [2.57; 3],
        mu_r: [1.; 3],
        sigma_s_m: std::f64::consts::TAU * 60e9 * EPS0 * 2.57 * 0.015,
    }];
    let heights = [HeightField {
        id: "mirrored quarter-wave steps".into(),
        material: 0,
        origin_m: [-2. * pitch, -2. * pitch, 0.],
        pitch_m: [pitch; 2],
        shape: [4; 2],
        heights_m: (0..16)
            .map(|i| {
                let x = (i % 4usize).min(3 - i % 4);
                let y = (i / 4usize).min(3 - i / 4);
                [0.001, 0.0015, 0.002, 0.0025][2 * y + x]
            })
            .collect(),
    }];
    let bounds = core::array::from_fn(|a| [axes[a][5], axes[a][n - 5]]);
    assert_eq!(bounds[0][0], -bounds[0][1]);
    assert_eq!(bounds[1][0], -bounds[1][1]);
    let mesh_started = std::time::Instant::now();
    let mesh = PhysicalMesh::compile_with_height_fields(
        axes.clone(),
        &materials,
        &[],
        &[],
        &heights,
        true,
    )
    .unwrap();
    let mesh_seconds = mesh_started.elapsed().as_secs_f64();
    let dt = 0.7 * mesh.cfl_limit();
    let grid = GlobalYee64::new([n as u64; 3]).unwrap();
    let lattice = YeeLattice::from_physical(&mesh).unwrap();
    let inside = |p: [f64; 3]| (0..3).all(|a| p[a] >= bounds[a][0] && p[a] <= bounds[a][1]);
    let mut checked = [0u64; 2];
    for f in [Field::Electric, Field::Magnetic] {
        let coordinates = if f == Field::Electric {
            &lattice.electric.coordinates
        } else {
            &lattice.magnetic.coordinates
        };
        for i in 0..grid.count(f) {
            let (c, q) = grid.decode(f, i).unwrap();
            for axis in 0..2 {
                let half = u64::from(if f == Field::Electric {
                    axis == c
                } else {
                    axis != c
                });
                let mut reflected = q;
                reflected[axis] = n as u64 - q[axis] - half;
                let j = grid.index(f, c, reflected).unwrap();
                assert_eq!(
                    coordinates[i as usize][axis], -coordinates[j as usize][axis],
                    "actual native coordinate reflection"
                );
                assert_eq!(
                    inside(coordinates[i as usize]),
                    inside(coordinates[j as usize]),
                    "{f:?} component {c} mask at {q:?}"
                );
                checked[usize::from(f == Field::Magnetic)] += 1;
            }
        }
    }
    println!(
        "exact node-mask invariance checks E/H={checked:?}; grid={n}^3, dx={dx} m, physical pitch={pitch} m"
    );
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
    let sampler = PhysicalSampler64::new(&axes, &materials, &[], &heights, true).unwrap();
    let dipole = Dipole::new(
        [0., 0., -5.],
        60e9,
        [C64::new(1e-15, 0.), C64::new(0., 0.), C64::new(0., 0.)],
        "exact node symmetry control",
    )
    .unwrap();
    let input = || metaclaw_harp::symmetry_storage64::SymmetryInput {
        axes: &axes,
        profiles: &profiles,
        height: &heights[0],
        material: &materials[0],
        source_position_m: [0., 0., -5.],
        moment_x_re_im: [1e-15, 0.],
        frequency_hz: 60e9,
        mask_bounds: bounds,
    };
    assert!(metaclaw_harp::symmetry_storage64::SymmetryPlan64::new(input()).is_err());
    let mut perturbed = axes.clone();
    perturbed[0][5] = f64::from_bits(perturbed[0][5].to_bits() + 1);
    let mut bad = input();
    bad.axes = &perturbed;
    assert!(metaclaw_harp::symmetry_storage64::SymmetryPlan64::new_exact_node_source(bad).is_err());
    let mut bad = input();
    bad.mask_bounds[0][0] += dx / 4.;
    assert!(metaclaw_harp::symmetry_storage64::SymmetryPlan64::new_exact_node_source(bad).is_err());
    let plan =
        metaclaw_harp::symmetry_storage64::SymmetryPlan64::new_exact_node_source(input()).unwrap();
    let sampled_started = std::time::Instant::now();
    let mut sampled =
        metaclaw_harp::symmetry_sampled::RawSampledSymmetryRun::new(&plan, dt, steps, 32 << 20)
            .unwrap();
    let sampled_preparation_seconds = sampled_started.elapsed().as_secs_f64();
    assert!(sampled.production_prepared_source_identity().is_some());
    assert!(
        metaclaw_harp::symmetry_sampled::RawSampledSymmetryRun::new(
            &plan,
            dt,
            steps,
            sampled.memory().planned_payload_peak - 1
        )
        .is_err()
    );
    assert!(sampled.advance(steps + 1).is_err());
    assert_eq!(sampled.completed_steps(), 0);
    assert!(!sampled.failed());
    println!(
        "production-prepared compressed source memory: {:?}",
        sampled.memory()
    );
    let preparation_started = std::time::Instant::now();
    let mut tiled = metaclaw_harp::symmetry_sampled::RawSampledSymmetryRun::new_tiled(
        &plan,
        dt,
        steps,
        tile_size,
        64 << 20,
    )
    .unwrap();
    println!(
        "tiled preparation {:?}; memory {:?}; tile size {}",
        preparation_started.elapsed(),
        tiled.memory(),
        tile_size
    );
    let state_bytes = plan.bytes(1024, 1).unwrap();
    let extra_generation = state_bytes.fields + state_bytes.histories + state_bytes.state_metadata;
    println!(
        "additional second state-generation planned bytes={extra_generation}; two-generation retained payload floor={}",
        tiled.memory().accounted_live_bytes + extra_generation
    );
    assert!(
        metaclaw_harp::symmetry_sampled::RawSampledSymmetryRun::new_tiled(
            &plan,
            dt,
            steps,
            tile_size,
            tiled.memory().planned_payload_peak - 1
        )
        .is_err()
    );
    assert!(
        metaclaw_harp::symmetry_sampled::RawSampledSymmetryRun::new_tiled(
            &plan,
            dt,
            steps,
            0,
            64 << 20
        )
        .is_err()
    );
    let template_preparation = std::time::Instant::now();
    let mut templated = metaclaw_harp::symmetry_sampled::RawSampledSymmetryRun::new_templates(
        &plan,
        dt,
        steps,
        tile_size,
        4096,
        64 << 20,
    )
    .unwrap();
    println!(
        "template preparation {:?}; report {:?}; memory {:?}",
        template_preparation.elapsed(),
        templated.template_report().unwrap(),
        templated.memory()
    );
    assert!(
        metaclaw_harp::symmetry_sampled::RawSampledSymmetryRun::new_templates(
            &plan,
            dt,
            steps,
            tile_size,
            1,
            64 << 20
        )
        .is_err()
    );
    assert!(
        metaclaw_harp::symmetry_sampled::RawSampledSymmetryRun::new_templates(
            &plan,
            dt,
            steps,
            tile_size,
            4096,
            templated.memory().planned_payload_peak - 1
        )
        .is_err()
    );
    let streamed_started = std::time::Instant::now();
    let mut streamed = metaclaw_harp::symmetry_sampled::RawSampledSymmetryRun::new_streamed_exact(
        &plan,
        dt,
        steps,
        tile_size,
        64 << 20,
    )
    .unwrap();
    let streamed_preparation_seconds = streamed_started.elapsed().as_secs_f64();
    println!(
        "sampled preparation seconds={sampled_preparation_seconds}; streamed preparation seconds={streamed_preparation_seconds}; streamed memory={:?}",
        streamed.memory()
    );
    let mut streamed_seconds = 0.;
    let mut native_seconds = 0.;
    let mut template_seconds = 0.;
    let mut tiled_seconds = 0.;
    let mut reference_seconds = 0.;

    let mut production_source = DipoleTfsf64::prepare(
        &axes,
        &sampler,
        &profiles,
        dt,
        dipole.clone(),
        bounds,
        SourceBudget64 {
            max_candidates: 100_000,
            max_bytes: 16 << 20,
            max_steps: steps as u64,
        },
    )
    .unwrap();
    let mut production = DielectricYee64::new(
        sampler,
        &axes,
        &profiles,
        dt,
        [8; 3],
        1024,
        16 << 20,
        100_000,
    )
    .unwrap();
    let native_source_started = std::time::Instant::now();
    let mut native = TfsfDirect::new_ideal_dipole(
        &mesh,
        dt,
        2,
        &dipole,
        bounds,
        Budget {
            max_cells: n * n * n,
            max_steps: steps,
            max_bytes: 128 << 20,
        },
    )
    .unwrap();
    native.set_threads(1).unwrap();
    println!(
        "full native preparation seconds={}",
        mesh_seconds + native_source_started.elapsed().as_secs_f64()
    );
    production_source.initialize(&mut production).unwrap();
    assert_eq!(
        production_source.correction_counts(),
        [
            native.electric_source_corrections().len(),
            native.magnetic_source_corrections().len()
        ]
    );
    let mut e = Quotient::new(grid, Field::Electric);
    let mut h = Quotient::new(grid, Field::Magnetic);
    for (r, &i) in e.representatives.iter().enumerate() {
        e.values[r] = native.electric()[i];
        e.history[r] = native.electric_history()[i];
    }
    for (r, &i) in h.representatives.iter().enumerate() {
        h.values[r] = native.magnetic()[i];
        h.history[r] = native.magnetic_history()[i];
    }
    preflight(
        &e,
        grid,
        Field::Electric,
        native.electric(),
        native.electric_source_corrections(),
    )
    .unwrap();
    preflight(
        &h,
        grid,
        Field::Magnetic,
        native.magnetic(),
        native.magnetic_source_corrections(),
    )
    .unwrap();
    let source_errors = [
        source_parity(&e, native.electric_source_corrections()),
        source_parity(&h, native.magnetic_source_corrections()),
    ];
    println!(
        "node-aligned native/quotient correction parity: {source_errors:?}; production correction counts={:?}",
        production_source.correction_counts()
    );
    assert!(source_errors.iter().all(|v| v.is_finite() && *v < 1e-11));
    for t in 0..=steps {
        assert!(started.elapsed().as_secs_f64() < 120.);
        if t > 0 {
            let c = native.physical_coefficients();
            step(&mut h, &e, Field::Magnetic, &mesh.layout, &c, dt);
            source(
                &mut h,
                native.magnetic_source_corrections(),
                C64::from_polar(1., -std::f64::consts::TAU * 60e9 * (t - 1) as f64 * dt),
            );
            step(&mut e, &h, Field::Electric, &mesh.layout, &c, dt);
            source(
                &mut e,
                native.electric_source_corrections(),
                C64::from_polar(1., -std::f64::consts::TAU * 60e9 * (t as f64 - 0.5) * dt),
            );
            let timer = std::time::Instant::now();
            native.advance(1).unwrap();
            native_seconds += timer.elapsed().as_secs_f64();
            production_source.advance(&mut production).unwrap();
            let timer = std::time::Instant::now();
            sampled.advance(1).unwrap();
            reference_seconds += timer.elapsed().as_secs_f64();
            let timer = std::time::Instant::now();
            tiled.advance(1).unwrap();
            tiled_seconds += timer.elapsed().as_secs_f64();
            let timer = std::time::Instant::now();
            templated.advance(1).unwrap();
            template_seconds += timer.elapsed().as_secs_f64();
            let timer = std::time::Instant::now();
            streamed.advance(1).unwrap();
            streamed_seconds += timer.elapsed().as_secs_f64();
        }
        for (f, field, hist) in [
            (
                Field::Electric,
                native.electric(),
                native.electric_history(),
            ),
            (
                Field::Magnetic,
                native.magnetic(),
                native.magnetic_history(),
            ),
        ] {
            let scale = field.iter().fold(0f64, |v, x| v.max(x.abs())).max(1e-300);
            let history_scale = hist
                .iter()
                .flatten()
                .fold(0f64, |v, x| v.max(x.abs()))
                .max(1e-300);
            for (i, &v) in field.iter().enumerate() {
                let (c, q) = grid.decode(f, i as u64).unwrap();
                assert!((sampled.get(f, c, q).unwrap() - v).abs() <= 1e-11 * scale);
                assert_eq!(
                    streamed.get(f, c, q).unwrap().to_bits(),
                    sampled.get(f, c, q).unwrap().to_bits(),
                    "streamed/reference field"
                );
                assert_eq!(
                    templated.get(f, c, q).unwrap().to_bits(),
                    sampled.get(f, c, q).unwrap().to_bits(),
                    "template/reference field"
                );
                assert_eq!(
                    tiled.get(f, c, q).unwrap().to_bits(),
                    sampled.get(f, c, q).unwrap().to_bits(),
                    "cached/native-kernel reference field"
                );
                for (t, &history_value) in hist[i].iter().enumerate() {
                    let axis = if f == Field::Magnetic {
                        (c + 1 + t) % 3
                    } else {
                        3 - (0..3).filter(|&a| a != c).nth(t).unwrap() - c
                    };
                    assert_eq!(
                        streamed.history(f, c, axis, q).unwrap().to_bits(),
                        sampled.history(f, c, axis, q).unwrap().to_bits(),
                        "streamed/reference history"
                    );
                    assert_eq!(
                        templated.history(f, c, axis, q).unwrap().to_bits(),
                        sampled.history(f, c, axis, q).unwrap().to_bits(),
                        "template/reference history"
                    );
                    assert_eq!(
                        tiled.history(f, c, axis, q).unwrap().to_bits(),
                        sampled.history(f, c, axis, q).unwrap().to_bits(),
                        "cached/reference history"
                    );
                    assert!(
                        (sampled.history(f, c, axis, q).unwrap() - history_value).abs()
                            <= 1e-11 * history_scale
                    );
                }
                assert_eq!(
                    production
                        .transport
                        .field(f)
                        .get(i as u64)
                        .unwrap()
                        .to_bits(),
                    v.to_bits(),
                    "production/native {f:?} field at step{t}"
                );
            }
            for (i, terms) in hist.iter().enumerate() {
                for (term, &v) in terms.iter().enumerate() {
                    assert_eq!(
                        production
                            .history(f)
                            .get((term * field.len() + i) as u64)
                            .unwrap()
                            .to_bits(),
                        v.to_bits(),
                        "production/native {f:?} CPML at step{t}"
                    );
                }
            }
        }
        if [0, 1, 2, 5, 20].contains(&t) {
            let er = e.verify(native.electric(), native.electric_history());
            let hr = h.verify(native.magnetic(), native.magnetic_history());
            println!(
                "node-aligned coupled step{t} E={er:?} H={hr:?}; production/native bitwise equal"
            );
            assert!(er.iter().chain(&hr).all(|v| v.is_finite() && *v < 1e-11));
        }
    }
    assert!(native.electric_history().iter().flatten().any(|v| *v != 0.));
    assert!(native.magnetic_history().iter().flatten().any(|v| *v != 0.));
    assert!(production_source.advance(&mut production).is_err());
    println!(
        "tiled size {n}^3: complete {steps}-step recurrence seconds={tiled_seconds}, sampled seconds={reference_seconds}, representative updates/s={}",
        (steps as u64 * (plan.count(Field::Electric) + plan.count(Field::Magnetic))) as f64
            / tiled_seconds
    );
    println!(
        "templates size {n}^3: complete {steps}-step seconds={template_seconds}; representative updates/s={}",
        (steps as u64 * (plan.count(Field::Electric) + plan.count(Field::Magnetic))) as f64
            / template_seconds
    );
    println!(
        "complete cost size {n}^3 steps={steps}: native={native_seconds},sampled={reference_seconds},cached={tiled_seconds},template={template_seconds},streamed={streamed_seconds}; optimized_build={}",
        !cfg!(debug_assertions)
    );
}
