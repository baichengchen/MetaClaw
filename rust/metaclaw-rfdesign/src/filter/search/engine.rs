//! `branched_studio._polish`, `_search_one` and `run_search`.
//!
//! The population search is seeded adaptive differential evolution (JADE current-to-pbest/1) with
//! the source's islands, coarse-to-full grid switch, checkpoint polishes and exact corner pruning,
//! drawing from NumPy's `default_rng(seed)` stream in the source's order.  Wall-clock decisions use
//! the caller's clock; with a frozen clock the run is decided by the generation budget alone.
use super::lsq::least_squares_trf;
use super::rng::Generator;
use super::score::{coarse_context, npmin, objective_corners, rank_key, score};
use super::score::{to_physical, to_unit};
use super::seeds::full_seed_design;
use crate::filter::candidate::{candidate, pairwise_sum, GEOMETRY_PENALTY_WEIGHT, PATH_POWER_PENALTY_WEIGHT};
use crate::filter::context::{context, Ctx};
use crate::filter::pyfmt::{num, round};
use crate::filter::spec::{check_keys, control_specs, integer, number, R};
use serde_json::{json, Map, Value};
use std::cell::{Cell, RefCell};

pub(crate) const RESULT_SCHEMA: &str = "metaclaw.filter-studio.result/1";
const POLISH_CHECKPOINTS: [f64; 2] = [0.35, 0.6];
const INTERMEDIATE_POLISH_FRACTION: f64 = 0.07;
const COARSE_FRACTION: f64 = 0.5;
const ISLAND_FRACTION: f64 = 0.7;
const FINAL_POLISH_FRACTION: f64 = 0.2;
const FINAL_POLISH_STARTS: usize = 2;
const POLISH_TARGET_MARGIN_DB: f64 = 0.5;
const POLISH_TARGET_PATH_SHARE_POINTS: f64 = 0.5;
/// Internal abort marker of the polish callbacks (`_Stopped`).
const STOPPED: &str = "filter-search: polish stopped";

/// Caller-owned job lifecycle: clock (monotonic seconds), stop flag and progress sink.
pub struct SearchControl<'a> {
    /// Monotonic seconds (`time.monotonic`); only differences are used.
    pub clock: &'a dyn Fn() -> f64,
    /// Cooperative stop request (`threading.Event.is_set`).
    pub stop: &'a dyn Fn() -> bool,
    /// Receives every progress event the source emits.
    pub progress: &'a mut dyn FnMut(Value),
}

fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|x| x != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// `_normalize_search`.
pub fn normalize_search(search: &Value) -> R<Value> {
    let empty = Map::new();
    let map = if truthy(search) {
        search.as_object().ok_or_else(|| "search must be an object".to_string())?
    } else {
        &empty
    };
    check_keys(map, &["population", "generations", "max_seconds", "seed", "include_controls"], "search")?;
    let include = match map.get("include_controls") {
        None => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => return Err("search.include_controls must be true or false".into()),
    };
    let population = integer(Some(map.get("population").unwrap_or(&json!(48))), "search.population", 8, 256)?;
    let generations = integer(Some(map.get("generations").unwrap_or(&json!(400))), "search.generations", 1, 100000)?;
    let max_seconds = number(Some(map.get("max_seconds").unwrap_or(&json!(110.0))), "search.max_seconds", Some(1.0), Some(3600.0))?;
    let seed = integer(Some(map.get("seed").unwrap_or(&json!(1))), "search.seed", 0, (1i64 << 31) - 1)?;
    Ok(json!({"population": population, "generations": generations, "max_seconds": num(max_seconds), "seed": seed,
              "include_controls": include}))
}

/// `validate_search_inputs`: the whole proposed search, including each control's realizability.
pub fn validate_search_inputs(spec: &Value, search: &Value) -> R<(Value, Value)> {
    let ctx = context(spec)?;
    let search = normalize_search(search)?;
    if search["include_controls"] == true {
        for (label, control) in control_specs(&ctx.spec)? {
            if let Err(exc) = context(&control) {
                return Err(format!("{label}: {exc}. Adjust the spec or disable controls."));
            }
        }
    }
    Ok((ctx.spec, search))
}

fn clip(x: f64, lo: f64, hi: f64) -> f64 {
    if x.is_nan() {
        x
    } else {
        x.max(lo).min(hi)
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).fold(0.0, |acc, (x, y)| acc + x * y)
}

fn argsort_stable(keys: &[f64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..keys.len()).collect();
    order.sort_by(|&a, &b| match (keys[a].is_nan(), keys[b].is_nan()) {
        (true, true) => std::cmp::Ordering::Equal,
        (true, false) => std::cmp::Ordering::Greater,
        (false, true) => std::cmp::Ordering::Less,
        _ => keys[a].partial_cmp(&keys[b]).unwrap_or(std::cmp::Ordering::Equal),
    });
    order
}

/// `np.argmin` (first minimum; the first NaN wins).
fn argmin(keys: &[f64]) -> usize {
    let mut best = 0;
    for (i, &k) in keys.iter().enumerate() {
        if keys[best].is_nan() {
            return best;
        }
        if k.is_nan() || k < keys[best] {
            best = i;
        }
    }
    best
}

fn mean(v: &[f64]) -> f64 {
    (0.0 + pairwise_sum(v)) / v.len() as f64
}

fn median(mut v: Vec<f64>) -> f64 {
    if v.iter().any(|x| x.is_nan()) {
        return f64::NAN;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (0.0 + pairwise_sum(&[v[n / 2 - 1], v[n / 2]])) / 2.0
    }
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).fold(f64::NEG_INFINITY, |m, (x, y)| {
        let d = (x - y).abs();
        if m.is_nan() || d.is_nan() { f64::NAN } else { m.max(d) }
    })
}

fn round_half_even(x: f64) -> f64 {
    let r = x.round();
    if (r - x).abs() == 0.5 {
        2.0 * (x / 2.0).round()
    } else {
        r
    }
}

/// `_polish_residuals`: hinge residuals of every sample below the target margin, the weighted
/// layout shortfall and (with a path floor) the share gap, per unit row.
fn polish_residuals(work: &Ctx, us: &[Vec<f64>], target: f64) -> R<Vec<Vec<f64>>> {
    let xs: Vec<Vec<f64>> = us.iter().map(|u| to_physical(work, u)).collect();
    let sc = score(work, &xs, None, None)?;
    let conditions = 1 + objective_corners(work).len();
    let floor = if work.cascade { None } else { work.min_path_fraction };
    Ok((0..us.len())
        .map(|i| {
            let mut r: Vec<f64> = sc.margins[i]
                .iter()
                .map(|&m| {
                    let v = -(m - target);
                    if v.is_nan() { f64::NAN } else { v.max(0.0) }
                })
                .collect();
            r.push(GEOMETRY_PENALTY_WEIGHT.sqrt() * sc.shortfall[i]);
            if let Some(frac) = floor {
                let gap = 100.0 * frac + POLISH_TARGET_PATH_SHARE_POINTS - 100.0 * sc.min_path_share[i];
                let g = if gap.is_nan() { f64::NAN } else { gap.max(0.0) };
                r.push((PATH_POWER_PENALTY_WEIGHT * conditions as f64).sqrt() * g);
            }
            r
        })
        .collect())
}

/// `_polish(ctx, u0, deadline, stop, on_step)`: bounded least-squares descent; returns the best
/// point any residual evaluation reached (None when interrupted first) and the evaluations used.
pub(crate) fn polish(
    work: &Ctx,
    u0: &[f64],
    deadline: f64,
    clock: &dyn Fn() -> f64,
    stop: &dyn Fn() -> bool,
    on_step: &mut dyn FnMut(usize),
) -> R<(Option<Vec<f64>>, usize)> {
    let count = Cell::new(1usize);
    let u0: Vec<f64> = u0.iter().map(|&v| clip(v, 0.0, 1.0)).collect();
    let start = score(work, &[to_physical(work, &u0)], None, None)?;
    let target = if start.shortfall[0] <= 1e-9 {
        POLISH_TARGET_MARGIN_DB + 0f64.max(start.margin[0])
    } else {
        POLISH_TARGET_MARGIN_DB
    };
    let best: RefCell<(Option<Vec<f64>>, f64)> = RefCell::new((None, f64::INFINITY));
    let on_step = RefCell::new(on_step);
    let check = || -> Result<(), String> {
        if stop() || clock() > deadline {
            return Err(STOPPED.to_string());
        }
        let mut hook = on_step.borrow_mut();
        (*hook)(count.get());
        Ok(())
    };
    let mut fun = |u: &[f64]| -> Result<Vec<f64>, String> {
        check()?;
        count.set(count.get() + 1);
        let r = polish_residuals(work, &[u.to_vec()], target)?.remove(0);
        let cost = dot(&r, &r);
        let mut b = best.borrow_mut();
        if cost < b.1 {
            *b = (Some(u.to_vec()), cost);
        }
        Ok(r)
    };
    let mut jac = |u: &[f64]| -> Result<Vec<Vec<f64>>, String> {
        check()?;
        let h = 2e-4;
        let step: Vec<f64> = u.iter().map(|&v| if v + h <= 1.0 { h } else { -h }).collect();
        let mut rows = vec![u.to_vec()];
        for j in 0..u.len() {
            let mut row = u.to_vec();
            row[j] += step[j];
            rows.push(row);
        }
        let r = polish_residuals(work, &rows, target)?;
        count.set(count.get() + rows.len());
        let m = r[0].len();
        Ok((0..m).map(|i| (0..u.len()).map(|j| (r[1 + j][i] - r[0][i]) / step[j]).collect()).collect())
    };
    let n = u0.len();
    // Interruptions (stop, deadline, model-domain or numerical errors) end the descent; the best
    // evaluated point is kept, as the source's `except (_Stopped, ValueError, LinAlgError)`.
    let _ = least_squares_trf(&mut fun, &mut jac, &u0, &vec![0.0; n], &vec![1.0; n], 1e-10, 1e-10, 1e-10, 60);
    let (u, _) = best.into_inner();
    Ok((u, count.get()))
}

/// Labels of one search stage (main search or a control).
pub(crate) struct Stage {
    pub phase_label: String,
    pub id_prefix: String,
    pub source: String,
    pub label_prefix: String,
}

struct State {
    u: Vec<Vec<f64>>,
    fit: Vec<f64>,
    mar: Vec<f64>,
    cmar: Vec<Vec<f64>>,
    evaluations: usize,
    solves: usize,
    pruned: usize,
    generation: usize,
    on_coarse: bool,
    best_emitted: Option<f64>,
    last_emit: f64,
    last_polish_note: f64,
}

struct Env<'a> {
    ctx: &'a Ctx,
    coarse: &'a Ctx,
    stage: &'a Stage,
    clock: &'a dyn Fn() -> f64,
    stop: &'a dyn Fn() -> bool,
    started: f64,
    generations: usize,
    conditions: usize,
}

impl Env<'_> {
    fn work(&self, st: &State) -> &Ctx {
        if st.on_coarse { self.coarse } else { self.ctx }
    }
    fn grid(st: &State) -> &'static str {
        if st.on_coarse { "coarse" } else { "full" }
    }
    fn physical(&self, us: &[Vec<f64>]) -> Vec<Vec<f64>> {
        us.iter().map(|u| to_physical(self.ctx, u)).collect()
    }
    fn ranks(st: &State) -> Vec<f64> {
        st.fit.iter().zip(&st.mar).map(|(&f, &m)| rank_key(f, m)).collect()
    }
    fn feasible_fraction(st: &State) -> f64 {
        st.fit.iter().filter(|&&f| f == 0.0).count() as f64 / st.fit.len() as f64
    }

    fn emit(&self, st: &mut State, progress: &mut dyn FnMut(Value), phase: &str, force: bool) -> R<()> {
        let ranks = Self::ranks(st);
        let b = argmin(&ranks);
        let key = ranks[b];
        let now = (self.clock)() - self.started;
        let mut cand: Option<Value> = None;
        let improved = st.best_emitted.is_none_or(|prev| key < prev - 1e-9 && now - st.last_emit > 1.0);
        if force || st.best_emitted.is_none() || improved {
            let x = to_physical(self.ctx, &st.u[b]);
            cand = Some(candidate(
                self.ctx,
                &x,
                &format!("{}-g{}", self.stage.id_prefix, st.generation),
                &self.stage.source,
                &format!("{} best so far", self.stage.label_prefix),
            )?);
            st.best_emitted = Some(key);
            st.last_emit = now;
        }
        let best_full = if let Some(c) = &cand {
            st.solves += self.conditions;
            c["fitness"].as_f64().unwrap_or(f64::NAN)
        } else if !st.on_coarse {
            st.fit[b]
        } else {
            st.solves += self.conditions;
            score(self.ctx, &self.physical(&st.u[b..b + 1]), None, None)?.fitness[0]
        };
        progress(json!({"generation": st.generation, "generations": self.generations, "evaluations": st.evaluations,
                        "elapsed_s": num(round(now, 3)), "best_fitness": num(best_full),
                        "feasible_fraction": num(Self::feasible_fraction(st)), "grid": Self::grid(st),
                        "phase": phase, "best": cand.unwrap_or(Value::Null)}));
        Ok(())
    }

    fn polish_note(&self, st: &mut State, progress: &mut dyn FnMut(Value), used: usize) {
        let now = (self.clock)() - self.started;
        if now - st.last_polish_note >= 1.0 {
            st.last_polish_note = now;
            let best = st.fit.iter().fold(f64::INFINITY, |a, &b| npmin(a, b));
            let phase = if self.stage.phase_label == "controls" { "controls" } else { "polish" };
            progress(json!({"generation": st.generation, "generations": self.generations,
                            "evaluations": st.evaluations + used, "elapsed_s": num(round(now, 3)),
                            "best_fitness": num(best), "feasible_fraction": num(Self::feasible_fraction(st)),
                            "grid": Self::grid(st), "phase": phase, "best": Value::Null}));
        }
    }

    fn polish_into(&self, st: &mut State, progress: &mut dyn FnMut(Value), i: usize, deadline: f64) -> R<()> {
        let work = self.work(st);
        let u0 = st.u[i].clone();
        let (u_new, used) = {
            let mut note = |count: usize| self.polish_note(st, progress, count);
            polish(work, &u0, deadline, self.clock, self.stop, &mut note)?
        };
        st.evaluations += used;
        st.solves += used * self.conditions;
        let Some(u_new) = u_new else {
            return Ok(());
        };
        let work = self.work(st);
        let sc = score(work, &[to_physical(self.ctx, &u_new)], None, None)?;
        st.evaluations += 1;
        st.solves += self.conditions;
        if rank_key(sc.fitness[0], sc.margin[0]) < rank_key(st.fit[i], st.mar[i]) {
            st.u[i] = u_new;
            st.fit[i] = sc.fitness[0];
            st.mar[i] = sc.margin[0];
            st.cmar[i] = sc.condition_margins[0].clone();
        }
        Ok(())
    }

    fn rescore_full(&self, st: &mut State, pop: usize) -> R<()> {
        st.on_coarse = false;
        let rescored = score(self.ctx, &self.physical(&st.u), None, None)?;
        st.evaluations += pop;
        st.solves += pop * self.conditions;
        st.fit = rescored.fitness;
        st.mar = rescored.margin;
        st.cmar = rescored.condition_margins;
        Ok(())
    }
}

/// `_search_one(ctx, search, progress, stop, phase_label, id_prefix, source, label_prefix)`.
pub(crate) fn search_one(
    ctx: &Ctx,
    search: &Value,
    progress: &mut dyn FnMut(Value),
    clock: &dyn Fn() -> f64,
    stop: &dyn Fn() -> bool,
    stage: &Stage,
) -> R<Value> {
    let started = clock();
    let budget = search["max_seconds"].as_f64().unwrap_or(110.0);
    let mut rng = Generator::new(search["seed"].as_u64().unwrap_or(1));
    let pop = search["population"].as_u64().unwrap_or(48) as usize;
    let generations = search["generations"].as_u64().unwrap_or(400) as usize;
    let d = ctx.params.len();
    let (x_seed, seed_score, seed_groups) = full_seed_design(ctx)?;
    let u_seed: Vec<Vec<f64>> = x_seed.iter().map(|x| to_unit(ctx, x)).collect();
    let mut unique: Vec<usize> = seed_groups.clone();
    unique.sort_unstable();
    unique.dedup();
    let mut centre_rows: Vec<usize> = unique.iter().filter_map(|g| seed_groups.iter().position(|x| x == g)).collect();
    centre_rows.sort_unstable();
    centre_rows.truncate(3);
    let n_centres = centre_rows.len();
    if n_centres == 0 {
        return Err("the seed design produced no rows".into());
    }
    let mut u = vec![vec![0.0; d]; pop];
    for (i, &r) in centre_rows.iter().enumerate().take(pop) {
        u[i] = u_seed[r].clone();
    }
    let n_local = round_half_even(pop as f64 * 0.75) as usize;
    let n_perturbed = n_local.saturating_sub(n_centres);
    for j in 0..n_perturbed {
        let centre = centre_rows[j % n_centres];
        let row: Vec<f64> = (0..d).map(|k| clip(u_seed[centre][k] + rng.normal(0.0, 0.03), 0.0, 1.0)).collect();
        if n_centres + j < pop {
            u[n_centres + j] = row;
        }
    }
    for row in u.iter_mut().skip(n_local) {
        *row = (0..d).map(|_| rng.random()).collect();
    }
    let mut island: Vec<usize> = (0..n_centres).collect();
    island.extend((0..n_perturbed).map(|j| j % n_centres));
    island.extend((0..pop.saturating_sub(n_local)).map(|j| j % n_centres));
    let polish_reserve = FINAL_POLISH_FRACTION * budget;
    let isolate_until = ISLAND_FRACTION * (budget - polish_reserve);
    let coarse_until = COARSE_FRACTION * (budget - polish_reserve);
    let coarse = coarse_context(ctx);
    let conditions = 1 + objective_corners(ctx).len();
    let env = Env { ctx, coarse: &coarse, stage, clock, stop, started, generations, conditions };
    let initial = score(&coarse, &env.physical(&u), None, None)?;
    let evaluations = x_seed.len() + pop;
    let mut st = State {
        u,
        fit: initial.fitness,
        mar: initial.margin,
        cmar: initial.condition_margins,
        evaluations,
        solves: evaluations * conditions,
        pruned: 0,
        generation: 0,
        on_coarse: true,
        best_emitted: None,
        last_emit: -1.0,
        last_polish_note: -1.0,
    };
    let (mut mu_f, mut mu_cr) = (0.5f64, 0.5f64);
    let mut history: Vec<Value> = Vec::new();
    let mut checkpoints: Vec<f64> = POLISH_CHECKPOINTS.iter().map(|c| c * budget).collect();
    let mut status = "completed";
    env.emit(&mut st, progress, &stage.phase_label, true)?;
    for generation in 1..=generations {
        st.generation = generation;
        if stop() {
            status = "stopped";
            break;
        }
        if clock() - started > budget - polish_reserve {
            break;
        }
        if st.on_coarse && clock() - started >= coarse_until {
            env.rescore_full(&mut st, pop)?;
        }
        if !checkpoints.is_empty() && clock() - started >= checkpoints[0] {
            checkpoints.remove(0);
            let i = argmin(&Env::ranks(&st));
            env.polish_into(&mut st, progress, i, clock() + INTERMEDIATE_POLISH_FRACTION * budget)?;
            if stop() {
                status = "stopped";
                break;
            }
        }
        let f: Vec<f64> = (0..pop).map(|_| clip(mu_f + 0.1 * rng.standard_cauchy(), 0.05, 1.0)).collect();
        let cr: Vec<f64> = (0..pop).map(|_| clip(rng.normal(mu_cr, 0.1), 0.0, 1.0)).collect();
        let ranks = Env::ranks(&st);
        let (pbest_idx, r1, r2) = if n_centres > 1 && clock() - started < isolate_until {
            let (mut pb, mut a, mut b) = (vec![0usize; pop], vec![0usize; pop], vec![0usize; pop]);
            for g in 0..n_centres {
                let members: Vec<usize> = (0..pop).filter(|&i| island[i] == g).collect();
                let keys: Vec<f64> = members.iter().map(|&i| ranks[i]).collect();
                let ranked: Vec<usize> = argsort_stable(&keys).into_iter().map(|k| members[k]).collect();
                let n_best = 2usize.max((0.15 * members.len() as f64) as usize);
                for (m, pick) in rng.integers_vec(0, n_best, members.len()).into_iter().enumerate() {
                    pb[members[m]] = *ranked.get(pick).ok_or_else(|| format!("index {pick} is out of bounds for axis 0 with size {}", ranked.len()))?;
                }
                for (m, pick) in rng.integers_vec(0, members.len(), members.len()).into_iter().enumerate() {
                    a[members[m]] = members[pick];
                }
                for (m, pick) in rng.integers_vec(0, members.len(), members.len()).into_iter().enumerate() {
                    b[members[m]] = members[pick];
                }
            }
            (pb, a, b)
        } else {
            let order = argsort_stable(&ranks);
            let n_best = 2usize.max((0.15 * pop as f64) as usize);
            let pb: Vec<usize> = rng.integers_vec(0, n_best, pop).into_iter().map(|p| order[p]).collect();
            let a = rng.integers_vec(0, pop, pop);
            let b = rng.integers_vec(0, pop, pop);
            (pb, a, b)
        };
        let mut v: Vec<Vec<f64>> = (0..pop)
            .map(|i| (0..d).map(|k| st.u[i][k] + f[i] * (st.u[pbest_idx[i]][k] - st.u[i][k]) + f[i] * (st.u[r1[i]][k] - st.u[r2[i]][k])).collect())
            .collect();
        for (vi, ui) in v.iter_mut().zip(&st.u[..pop]) {
            for (x, &u) in vi.iter_mut().zip(&ui[..d]) {
                let r = rng.random();
                if *x < 0.0 {
                    *x = u * r;
                }
            }
        }
        for (vi, ui) in v.iter_mut().zip(&st.u[..pop]) {
            for (x, &u) in vi.iter_mut().zip(&ui[..d]) {
                let r = rng.random();
                if *x > 1.0 {
                    *x = u + (1.0 - u) * r;
                }
            }
        }
        let mut cross: Vec<Vec<bool>> = (0..pop).map(|i| (0..d).map(|_| rng.random() < cr[i]).collect()).collect();
        for (i, k) in rng.integers_vec(0, d, pop).into_iter().enumerate() {
            cross[i][k] = true;
        }
        let t: Vec<Vec<f64>> = (0..pop).map(|i| (0..d).map(|k| if cross[i][k] { v[i][k] } else { st.u[i][k] }).collect()).collect();
        let target_rank = ranks;
        let work = env.work(&st);
        let trial = if conditions > 1 {
            let medians: Vec<f64> = (1..conditions).map(|c| median(st.cmar.iter().map(|row| row[c]).collect())).collect();
            let corner_order = argsort_stable(&medians);
            score(work, &env.physical(&t), Some(&target_rank), Some(&corner_order))?
        } else {
            score(work, &env.physical(&t), None, None)?
        };
        st.evaluations += pop;
        st.solves += trial.solves;
        st.pruned += (pop * conditions).saturating_sub(trial.solves);
        let better: Vec<bool> = (0..pop).map(|i| rank_key(trial.fitness[i], trial.margin[i]) <= target_rank[i]).collect();
        if better.iter().any(|&b| b) {
            let fb: Vec<f64> = (0..pop).filter(|&i| better[i]).map(|i| f[i]).collect();
            let fb2: Vec<f64> = fb.iter().map(|x| x * x).collect();
            mu_f = 0.9 * mu_f + 0.1 * ((0.0 + pairwise_sum(&fb2)) / (0.0 + pairwise_sum(&fb)));
            let crb: Vec<f64> = (0..pop).filter(|&i| better[i]).map(|i| cr[i]).collect();
            mu_cr = 0.9 * mu_cr + 0.1 * mean(&crb);
        }
        for i in 0..pop {
            if better[i] {
                st.u[i] = t[i].clone();
                st.fit[i] = trial.fitness[i];
                st.mar[i] = trial.margin[i];
                st.cmar[i] = trial.condition_margins[i].clone();
            }
        }
        let best_fitness = st.fit.iter().fold(f64::INFINITY, |a, &b| npmin(a, b));
        history.push(json!({"generation": generation, "best_fitness": num(best_fitness), "mean_fitness": num(mean(&st.fit)),
                            "feasible_fraction": num(Env::feasible_fraction(&st)),
                            "elapsed_s": num(round(clock() - started, 3)), "grid": Env::grid(&st)}));
        env.emit(&mut st, progress, &stage.phase_label, false)?;
    }
    if st.on_coarse {
        env.rescore_full(&mut st, pop)?;
    }
    if status != "stopped" {
        let mut starts: Vec<usize> = Vec::new();
        for i in argsort_stable(&Env::ranks(&st)) {
            if starts.len() >= FINAL_POLISH_STARTS {
                break;
            }
            if starts.iter().all(|&j| max_abs_diff(&st.u[i], &st.u[j]) > 0.02) {
                starts.push(i);
            }
        }
        env.polish_note(&mut st, progress, 0);
        for (n_done, &i) in starts.iter().enumerate() {
            let remaining = started + budget - clock();
            if remaining < 1.0 || stop() {
                break;
            }
            env.polish_into(&mut st, progress, i, clock() + remaining / (starts.len() - n_done) as f64)?;
        }
        if stop() {
            status = "stopped";
        }
    }
    let mut chosen: Vec<Vec<f64>> = Vec::new();
    for i in argsort_stable(&Env::ranks(&st)) {
        if chosen.len() >= 8 {
            break;
        }
        if chosen.iter().all(|c| max_abs_diff(&st.u[i], c) > 0.02) {
            chosen.push(st.u[i].clone());
        }
    }
    let mut candidates = Vec::new();
    for (rank, uu) in chosen.iter().enumerate() {
        let label = if rank == 0 {
            format!("{} best", stage.label_prefix)
        } else {
            format!("{} candidate {}", stage.label_prefix, rank + 1)
        };
        candidates.push(candidate(ctx, &to_physical(ctx, uu), &format!("{}-{}", stage.id_prefix, rank + 1), &stage.source, &label)?);
    }
    let sort_key = |c: &Value| {
        let fitness = c["fitness"].as_f64().unwrap_or(f64::INFINITY);
        let margin = c["mask_margin_db"].as_f64().unwrap_or(f64::NEG_INFINITY);
        if fitness > 0.0 { (fitness, -margin) } else { (0.0, -margin) }
    };
    candidates.sort_by(|a, b| sort_key(a).partial_cmp(&sort_key(b)).unwrap_or(std::cmp::Ordering::Equal));
    let elapsed = clock() - started;
    let best = candidates.first().cloned().ok_or_else(|| "the search produced no candidates".to_string())?;
    progress(json!({"generation": st.generation, "generations": generations, "evaluations": st.evaluations,
                    "elapsed_s": num(round(elapsed, 3)), "best_fitness": best["fitness"].clone(),
                    "feasible_fraction": num(Env::feasible_fraction(&st)), "grid": "full",
                    "phase": stage.phase_label, "best": best.clone()}));
    st.solves += chosen.len() * conditions;
    Ok(json!({"status": status, "best": best, "candidates": candidates, "history": history,
              "evaluations": st.evaluations, "elapsed_s": num(round(elapsed, 3)),
              "seed_best_fitness": num(seed_score.fitness[0]), "network_solves": st.solves,
              "network_solves_pruned": st.pruned}))
}

/// `run_search(spec, search, progress, stop)`: population search plus polish, then the optional
/// negative controls with the same budget.
pub fn run_search(spec: &Value, search: &Value, control: &mut SearchControl<'_>) -> R<Value> {
    let ctx = context(spec)?;
    let search = normalize_search(search)?;
    let clock = control.clock;
    let stop = control.stop;
    let started = clock();
    let planned = if search["include_controls"] == true { control_specs(&ctx.spec)? } else { Vec::new() };
    let control_count = planned.len();
    let outer = &mut *control.progress;
    let mut job_progress = |event: Value, control_index: Option<usize>, base: usize| {
        let mut event = event;
        let evaluations = event["evaluations"].as_u64().unwrap_or(0) as usize;
        if let Some(map) = event.as_object_mut() {
            map.insert("job_elapsed_s".into(), num(round(clock() - started, 3)));
            map.insert("job_evaluations".into(), json!(base + evaluations));
            map.insert("control_count".into(), json!(control_count));
            if let Some(i) = control_index {
                map.insert("control_index".into(), json!(i));
                map.insert("best".into(), Value::Null);
            }
        }
        outer(event);
    };
    let main_stage = Stage {
        phase_label: "search".into(),
        id_prefix: "search".into(),
        source: "search".into(),
        label_prefix: "Search".into(),
    };
    let main = search_one(&ctx, &search, &mut |e| job_progress(e, None, 0), clock, stop, &main_stage)?;
    let mut total = main["evaluations"].as_u64().unwrap_or(0) as usize;
    let mut status = main["status"].as_str().unwrap_or("completed").to_string();
    let mut controls = Vec::new();
    let mut control_runs = Vec::new();
    if !planned.is_empty() && status != "stopped" {
        for (i, (label, control_spec)) in planned.iter().enumerate() {
            if stop() {
                status = "stopped".into();
                break;
            }
            let cctx = context(control_spec)?;
            let base = total;
            let stage = Stage {
                phase_label: "controls".into(),
                id_prefix: format!("control{i}"),
                source: "control".into(),
                label_prefix: label.clone(),
            };
            let run = search_one(&cctx, &search, &mut |e| job_progress(e, Some(i), base), clock, stop, &stage)?;
            total += run["evaluations"].as_u64().unwrap_or(0) as usize;
            let mut best = run["best"].clone();
            best["label"] = json!(label);
            best["control_spec"] = control_spec.clone();
            best["budget_complete"] = json!(run["status"] == "completed");
            controls.push(best);
            control_runs.push(json!({"label": label, "evaluations": run["evaluations"].clone(),
                                     "elapsed_s": run["elapsed_s"].clone(), "status": run["status"].clone(),
                                     "network_solves": run["network_solves"].clone(),
                                     "objective_mode": cctx.robust_mode}));
            if run["status"] == "stopped" {
                status = "stopped".into();
                break;
            }
        }
    }
    let budget_complete = !planned.is_empty()
        && status == "completed"
        && control_runs.len() == planned.len()
        && control_runs.iter().all(|r| r["status"] == "completed");
    Ok(json!({
        "schema": RESULT_SCHEMA, "status": status, "best": main["best"].clone(), "candidates": main["candidates"].clone(),
        "controls": controls, "history": main["history"].clone(), "evaluations": main["evaluations"].clone(),
        "job_evaluations": total,
        "objective": {"mode": ctx.robust_mode, "conditions_per_evaluation": 1 + objective_corners(&ctx).len(),
                      "network_solves": main["network_solves"].clone(),
                      "network_solves_pruned": main["network_solves_pruned"].clone()},
        "elapsed_s": num(round(clock() - started, 3)), "search": search, "control_runs": control_runs,
        "controls_budget_complete": budget_complete
    }))
}
