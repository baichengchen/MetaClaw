//! Bounded graph discovery experiment. This is a circuit study, not EM qualification.
use super::candidate::{GEOMETRY_PENALTY_WEIGHT, candidate};
use super::context::{Ctx, context, decode, design_from_row};
use super::layout::geometry;
use super::search::rng::Generator;
use super::search::score::{rank_key, score, to_physical, to_unit};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

const EPOCHS: usize = 24;
const EVALS_PER_EPOCH: usize = 500;
const POPULATION: usize = 32;

#[derive(Clone)]
struct Member {
    spec: Value,
    x: Vec<f64>,
    rank: f64,
    margin: f64,
    id: String,
    fabrication_admitted: bool,
}

fn topo(kind: &str, n: &[usize], cross: Value) -> Value {
    json!({"kind":kind,"paths":n.len(),"resonators_per_path":n,"cross_couplings":cross,
        "divider":{"mode":"free","split_percent":null},"phase":{"mode":"free","deg":null},
        "min_path_power_fraction":0.1})
}

/// Fixed conventional serial control: six resonators and two nested nonadjacent bypasses.
pub fn conventional_spec(base: &Value) -> Result<Value, String> {
    let mut spec = base.clone();
    spec["topology"] = topo(
        "cascade",
        &[6],
        json!([
        {"a":{"path":0,"resonator":0},"b":{"path":0,"resonator":5}},
        {"a":{"path":0,"resonator":1},"b":{"path":0,"resonator":4}}]),
    );
    super::normalize_spec(&spec)
}

fn cascade_spec(base: &Value) -> Result<Value, String> {
    let mut spec = base.clone();
    spec["topology"] = topo("cascade", &[6], json!([]));
    super::normalize_spec(&spec)
}

fn draw_index(rng: &mut Generator, n: usize) -> usize {
    rng.integers(0, n as i64) as usize
}

/// Graph operations preserve the resonator resource count. All endpoints are re-admitted by
/// normalize_spec; an invalid proposal is retained in the lineage and does not mutate its parent.
fn mutate(base: &Value, operation: &str, rng: &mut Generator) -> Result<Value, String> {
    let mut spec = base.clone();
    let old = &base["topology"];
    let mut n: Vec<usize> = old["resonators_per_path"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as usize)
        .collect();
    let mut cross = old["cross_couplings"].as_array().unwrap().clone();
    match operation {
        "split_branch" => {
            if n.len() >= 3 {
                return Err("three-path fabrication limit".into());
            }
            let eligible: Vec<usize> = n
                .iter()
                .enumerate()
                .filter(|(_, n)| **n >= 2)
                .map(|(i, _)| i)
                .collect();
            let p = eligible[draw_index(rng, eligible.len())];
            let k = 1 + draw_index(rng, n[p] - 1);
            let tail = n[p] - k;
            n[p] = k;
            n.push(tail);
            cross.clear();
        }
        "merge_branch" => {
            if n.len() <= 1 {
                return Err("one path cannot be merged".into());
            }
            let p = draw_index(rng, n.len());
            let mut q = draw_index(rng, n.len() - 1);
            if q >= p {
                q += 1;
            }
            n[p] += n[q];
            n.remove(q);
            cross.clear();
        }
        "reconnect_resonator" => {
            if n.len() <= 1 {
                return Err("reconnection needs two branches".into());
            }
            let eligible: Vec<usize> = n
                .iter()
                .enumerate()
                .filter(|(_, n)| **n > 1)
                .map(|(i, _)| i)
                .collect();
            let p = eligible[draw_index(rng, eligible.len())];
            let mut q = draw_index(rng, n.len() - 1);
            if q >= p {
                q += 1;
            }
            n[p] -= 1;
            n[q] += 1;
            cross.clear();
        }
        "add_cross" | "rewire_cross" => {
            if operation == "rewire_cross" {
                if cross.is_empty() {
                    return Err("no cross edge to reconnect".into());
                }
                let c = draw_index(rng, cross.len());
                cross.remove(c);
            }
            let pa = draw_index(rng, n.len());
            let pb = if n.len() == 1 {
                0
            } else {
                let mut q = draw_index(rng, n.len() - 1);
                if q >= pa {
                    q += 1;
                }
                q
            };
            let ra = draw_index(rng, n[pa]);
            let rb = draw_index(rng, n[pb]);
            cross.push(json!({"a":{"path":pa,"resonator":ra},"b":{"path":pb,"resonator":rb}}));
        }
        "remove_cross" => {
            if cross.is_empty() {
                return Err("no cross edge to remove".into());
            }
            let c = draw_index(rng, cross.len());
            cross.remove(c);
        }
        "refine_dimensions" => return Ok(base.clone()),
        _ => return Err("unknown graph operation".into()),
    }
    // One path has no branch divider, and is canonically represented as a serial chain.
    spec["topology"] = topo(
        if n.len() == 1 {
            "cascade"
        } else {
            "parallel_paths"
        },
        &n,
        Value::Array(cross),
    );
    super::normalize_spec(&spec).map_err(|e| format!("{e}; proposed_topology={}", spec["topology"]))
}

fn evaluate_rows(ctx: &Ctx, rows: &[Vec<f64>]) -> Result<Vec<(f64, f64, bool)>, String> {
    // No corner pruning: every charged objective evaluation solves all fifteen conditions.
    let scored = score(ctx, rows, None, None)?;
    Ok(rows
        .iter()
        .enumerate()
        .map(|(i, x)| {
            let geo = geometry(ctx, &decode(ctx, x));
            let excess = (geo["board"]["width_mm"].as_f64().unwrap() - 160.0).max(0.0)
                + (geo["board"]["height_mm"].as_f64().unwrap() - 60.0).max(0.0);
            let fit = scored.fitness[i] + GEOMETRY_PENALTY_WEIGHT * excess * excess;
            let rank = if fit.is_finite() && scored.margin[i].is_finite() {
                rank_key(fit, scored.margin[i])
            } else {
                f64::INFINITY
            };
            (
                rank,
                scored.margin[i],
                rank.is_finite()
                    && scored.margin[i].is_finite()
                    && excess <= 1e-9
                    && super::layout::best_placement(ctx, &decode(ctx, x)).0 <= 1e-9,
            )
        })
        .collect())
}

fn optimize(
    spec: &Value,
    inherited: Option<&Member>,
    rng: &mut Generator,
) -> Result<(Vec<f64>, f64, f64, bool), String> {
    let ctx = context(spec)?;
    let mut seeds = super::seed::seed_rows(&ctx)?.0;
    // The same analytic prototype library is available to every family. No retained best design
    // is imported. On a repeated graph its own incumbent is retained as one population member.
    if let Some(parent) = inherited
        && parent.spec["topology"] == spec["topology"] {
            seeds.insert(0, parent.x.clone());
        }
    let mut chosen: Vec<Vec<f64>> = Vec::new();
    if seeds.len() <= POPULATION {
        chosen.extend(seeds);
    } else {
        for i in 0..POPULATION {
            chosen.push(seeds[i * (seeds.len() - 1) / (POPULATION - 1)].clone());
        }
    }
    while chosen.len() < POPULATION {
        let base = chosen[draw_index(rng, chosen.len())].clone();
        let u = to_unit(&ctx, &base)
            .into_iter()
            .map(|v| (v + rng.normal(0.0, 0.025)).clamp(0.0, 1.0))
            .collect::<Vec<_>>();
        chosen.push(to_physical(&ctx, &u));
    }
    let mut values = evaluate_rows(&ctx, &chosen)?;
    let mut admitted: Option<(Vec<f64>, f64, f64)> = None;
    for (x, &(rank, margin, valid)) in chosen.iter().zip(&values) {
        if valid && admitted.as_ref().is_none_or(|b| rank < b.1) {
            admitted = Some((x.clone(), rank, margin));
        }
    }
    let mut u: Vec<Vec<f64>> = chosen.iter().map(|x| to_unit(&ctx, x)).collect();
    let mut used = POPULATION;
    while used < EVALS_PER_EPOCH {
        let best = (0..POPULATION)
            .min_by(|&i, &j| values[i].0.total_cmp(&values[j].0))
            .unwrap();
        let batch = (EVALS_PER_EPOCH - used).min(POPULATION);
        let mut trials = Vec::new();
        let mut trial_u = Vec::new();
        for i in 0..batch {
            let forced = draw_index(rng, ctx.params.len());
            let a = draw_index(rng, POPULATION);
            let mut b = draw_index(rng, POPULATION - 1);
            if b >= a {
                b += 1;
            }
            let f = 0.35 + 0.4 * rng.random();
            let row = (0..ctx.params.len())
                .map(|j| {
                    if j == forced || rng.random() < 0.8 {
                        (u[i][j] + f * (u[best][j] - u[i][j]) + f * (u[a][j] - u[b][j]))
                            .clamp(0.0, 1.0)
                    } else {
                        u[i][j]
                    }
                })
                .collect::<Vec<_>>();
            trials.push(to_physical(&ctx, &row));
            trial_u.push(row);
        }
        let scored = evaluate_rows(&ctx, &trials)?;
        for (x, &(rank, margin, valid)) in trials.iter().zip(&scored) {
            if valid && admitted.as_ref().is_none_or(|b| rank < b.1) {
                admitted = Some((x.clone(), rank, margin));
            }
        }
        for i in 0..batch {
            if scored[i].0 <= values[i].0 {
                u[i] = trial_u[i].clone();
                chosen[i] = trials[i].clone();
                values[i] = scored[i];
            }
        }
        used += batch;
    }
    if let Some((x, rank, margin)) = admitted {
        Ok((x, rank, margin, true))
    } else {
        let best = (0..POPULATION)
            .min_by(|&i, &j| values[i].0.total_cmp(&values[j].0))
            .unwrap();
        Ok((chosen[best].clone(), values[best].0, values[best].1, false))
    }
}

fn write_json(path: &Path, value: &Value) -> Result<(), String> {
    std::fs::write(
        path,
        serde_json::to_vec_pretty(value).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())
}

fn export_selected(dir: &Path, spec: &Value, cand: &Value) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    write_json(&dir.join("spec.json"), spec)?;
    write_json(&dir.join("candidate.json"), cand)?;
    for (format, name) in [
        ("svg", "copper.svg"),
        ("dxf", "copper.dxf"),
        ("s2p", "selected.s2p"),
        ("yaml", "canonical.yaml"),
    ] {
        let (body, _, _) = super::operations::export_candidate(spec, cand, format)?;
        std::fs::write(dir.join(name), body).map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn ablation_response(ctx: &Ctx, row: &super::context::Row) -> Result<Value, String> {
    let mut conditions = vec![super::context::Corner {
        label: "nominal".into(),
        er_delta: 0.0,
        h_fraction: 0.0,
        etch_mm: 0.0,
    }];
    conditions.extend(ctx.corners.clone());
    let mut summaries = Vec::new();
    let mut nominal_s21 = Vec::new();
    for (i, c) in conditions.iter().enumerate() {
        let (s11, s21) = super::model::corner_s(ctx, row, c, &ctx.f)?;
        let margin = super::candidate::margins(ctx, &s11, &s21)
            .into_iter()
            .fold(f64::INFINITY, f64::min);
        summaries.push(json!({"condition":c.label,"margin_db":margin}));
        if i == 0 {
            nominal_s21 = s21.iter().map(|&v| super::candidate::db(v)).collect();
        }
    }
    Ok(
        json!({"condition_margins":summaries,"frequencies_hz":ctx.f,"s21_db":nominal_s21,
        "worst_margin_db":summaries.iter().map(|x|x["margin_db"].as_f64().unwrap()).fold(f64::INFINITY,f64::min)}),
    )
}

fn individual_ablations(ctx: &Ctx, x: &[f64]) -> Result<Value, String> {
    let original = decode(ctx, x);
    let mut reports = Vec::new();
    for c in 0..ctx.cross.len() {
        let mut reduced = ctx.clone();
        let mut row = original.clone();
        let removed = reduced.cross.remove(c);
        row.cross_w.remove(c);
        row.cross_len.remove(c);
        let mut reply = ablation_response(&reduced, &row)?;
        reply["removed_kind"] = json!("cross_edge");
        reply["removed_id"] = json!(format!("cross{c}"));
        reply["removed_endpoints"] = json!(removed);
        reports.push(reply);
    }
    if !ctx.cascade && ctx.paths > 1 {
        for p in 0..ctx.paths {
            let mut reduced = ctx.clone();
            let mut row = original.clone();
            row.branch_w.remove(p);
            row.branch_len.remove(p);
            row.phase_deg.remove(p);
            row.sec_w.remove(p);
            row.sec_g.remove(p);
            row.sec_len.remove(p);
            row.phase_lines = None;
            let remap = |q: usize| if q > p { q - 1 } else { q };
            row.tap_seg = row
                .tap_seg
                .into_iter()
                .filter(|((q, _), _)| *q != p)
                .map(|((q, r), v)| ((remap(q), r), v))
                .collect();
            row.tap_offset = row
                .tap_offset
                .into_iter()
                .filter(|((q, _), _)| *q != p)
                .map(|((q, r), v)| ((remap(q), r), v))
                .collect();
            let mut kept = Vec::new();
            let mut cw = Vec::new();
            let mut cl = Vec::new();
            for (c, &(pa, ra, pb, rb)) in ctx.cross.iter().enumerate() {
                if pa != p && pb != p {
                    kept.push((remap(pa), ra, remap(pb), rb));
                    cw.push(original.cross_w[c]);
                    cl.push(original.cross_len[c]);
                }
            }
            row.cross_w = cw;
            row.cross_len = cl;
            reduced.cross = kept;
            reduced.paths -= 1;
            reduced.n.remove(p);
            let mut reply = ablation_response(&reduced, &row)?;
            reply["removed_kind"] = json!("branch_and_incident_cross_edges");
            reply["removed_id"] = json!(format!("path{p}"));
            reports.push(reply);
        }
    }
    Ok(
        json!({"basis":"fixed design: remove only named edge or branch and its incident edges; retain all remaining dimensions, feeds and tap segments; no reoptimization",
        "original":ablation_response(ctx,&original)?,"ablations":reports}),
    )
}

fn verify_loaded_response(ctx: &Ctx, x: &[f64]) -> Result<Value, String> {
    let row = decode(ctx, x);
    let mut conditions = vec![super::context::Corner {
        label: "nominal".into(),
        er_delta: 0.0,
        h_fraction: 0.0,
        etch_mm: 0.0,
    }];
    conditions.extend(ctx.corners.clone());
    let mut results = Vec::new();
    for c in conditions {
        let (prow, sub) = super::context::perturbed(ctx, &row, &c);
        let mut native = ctx.clone();
        native.sub = sub;
        native.w_ref = prow.ref_w;
        let nodal = super::model::nodal_solve(&native, &prow)?;
        let mut max_error = 0.0_f64;
        for (i, &f) in ctx.f.iter().enumerate() {
            let (a, b) = super::model::fast_s(ctx, &prow, &sub, f)?;
            max_error = max_error
                .max((a - nodal.s11[i]).abs())
                .max((b - nodal.s21[i]).abs());
        }
        if !max_error.is_finite()
            || max_error > 1e-9
            || !nodal.max_abs_residual.is_finite()
            || nodal.max_abs_residual > 1e-8
        {
            return Err(format!("loaded network verification failed at {}", c.label));
        }
        results.push(json!({"condition":c.label,"max_complex_fast_vs_nodal_error":max_error,"contribution_closure_max_abs":nodal.max_abs_residual}));
    }
    Ok(
        json!({"passed":true,"fast_vs_nodal_tolerance":1e-9,"contribution_closure_tolerance":1e-8,"conditions":results}),
    )
}

fn rect_bounds(points: &[[f64; 2]]) -> [f64; 4] {
    [
        points.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min),
        points
            .iter()
            .map(|p| p[0])
            .fold(f64::NEG_INFINITY, f64::max),
        points.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min),
        points
            .iter()
            .map(|p| p[1])
            .fold(f64::NEG_INFINITY, f64::max),
    ]
}
fn rect_distance(a: [f64; 4], b: [f64; 4]) -> f64 {
    let dx = (a[0] - b[1]).max(b[0] - a[1]).max(0.0);
    let dy = (a[2] - b[3]).max(b[2] - a[3]).max(0.0);
    dx.hypot(dy)
}
fn conductor(id: &str, ctx: &Ctx) -> String {
    if id == "feed_in" || id.ends_with(".branch_in") || id.ends_with(".phase") {
        return "input".into();
    }
    if id == "feed_out" || id.ends_with(".branch_out") {
        return "output".into();
    }
    let fields: Vec<&str> = id.split('.').collect();
    if fields.len() >= 2 && fields[0].starts_with("path") {
        let p = fields[0][4..].parse::<usize>().unwrap();
        if let Some(k) = fields[1]
            .strip_prefix("section")
            .and_then(|s| s.parse::<usize>().ok())
        {
            if fields[2] == "input" {
                return if k == 0 {
                    "input".into()
                } else {
                    format!("path{p}.resonator{}", k - 1)
                };
            }
            return if k == ctx.n[p] {
                "output".into()
            } else {
                format!("path{p}.resonator{k}")
            };
        }
        if fields[1].starts_with("resonator") {
            return format!("{}.{}", fields[0], fields[1]);
        }
    }
    id.into()
}

/// Audit the actual selected raw centerlines, not a seed or rounded display polygon. Cross
/// lines may meet copper only in their two declared tap segments; all other copper stays clear.
fn verify_copper(ctx: &Ctx, x: &[f64]) -> Result<Value, String> {
    let row = decode(ctx, x);
    let geo = geometry(ctx, &row);
    let elements = geo["elements"].as_array().unwrap();
    let mut rects = Vec::<(String, [f64; 4])>::new();
    let mut cross_reports = Vec::new();
    for el in elements {
        let id = el["id"].as_str().unwrap().to_string();
        let width = el["width_mm"].as_f64().unwrap();
        let points: Vec<[f64; 2]> = el["centerline"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| [p[0].as_f64().unwrap(), p[1].as_f64().unwrap()])
            .collect();
        if el["kind"] == "line" {
            rects.extend(
                super::layout::polyline_rects(&points, width)
                    .iter()
                    .map(|r| (id.clone(), rect_bounds(r))),
            );
        } else {
            rects.push((
                id.clone(),
                [
                    points[0][0],
                    points[1][0],
                    points[0][1] - width / 2.0,
                    points[0][1] + width / 2.0,
                ],
            ));
        }
        if let Some(c) = id
            .strip_prefix("cross")
            .and_then(|s| s.parse::<usize>().ok())
        {
            let length: f64 = points
                .windows(2)
                .map(|p| (p[1][0] - p[0][0]).hypot(p[1][1] - p[0][1]))
                .sum();
            if (length - row.cross_len[c]).abs() > 1e-8 {
                return Err(format!("cross{c} raw copper length mismatch"));
            }
            let (pa, ra, pb, rb) = ctx.cross[c];
            let target_ids = [
                format!("path{pa}.resonator{ra}.tap_segment"),
                format!("path{pb}.resonator{rb}.tap_segment"),
            ];
            for (point, target) in [
                (points[0], &target_ids[0]),
                (*points.last().unwrap(), &target_ids[1]),
            ] {
                let tap = elements
                    .iter()
                    .find(|el| el["id"] == target.as_str())
                    .ok_or_else(|| format!("missing tap {target}"))?;
                let pts = tap["centerline"].as_array().unwrap();
                let lo = pts[0][0].as_f64().unwrap();
                let hi = pts[1][0].as_f64().unwrap();
                let y = pts[0][1].as_f64().unwrap();
                if (point[1] - y).abs() > 1e-8
                    || point[0] - width / 2.0 < lo + 0.3 - 1e-9
                    || point[0] + width / 2.0 > hi - 0.3 + 1e-9
                {
                    return Err(format!(
                        "cross{c} endpoint is not an admitted tap-only join"
                    ));
                }
            }
            cross_reports.push(json!({"cross_id":id,"requested_length_mm":row.cross_len[c],"raw_copper_length_mm":length,"targets":target_ids}));
        }
    }
    let mut minimum_unrelated_cross_clearance = f64::INFINITY;
    for c in 0..ctx.cross.len() {
        let id = format!("cross{c}");
        let (pa, ra, pb, rb) = ctx.cross[c];
        let allowed = [
            format!("path{pa}.resonator{ra}.tap_segment"),
            format!("path{pb}.resonator{rb}.tap_segment"),
        ];
        for (_, a) in rects.iter().filter(|(name, _)| name == &id) {
            for (name, b) in &rects {
                if name == &id || allowed.contains(name) {
                    continue;
                }
                let d = rect_distance(*a, *b);
                minimum_unrelated_cross_clearance = minimum_unrelated_cross_clearance.min(d);
                if d < 0.3 - 1e-9 {
                    return Err(format!(
                        "cross{c} unintended join/clearance to {name}: {d:.12}mm"
                    ));
                }
            }
        }
    }
    // Coupled strips intentionally approach across the admitted gap; distinct conductor
    // identities must nevertheless never touch. Cross-to-tap contacts were checked above.
    for (i, (a_id, a)) in rects.iter().enumerate() {
        if a_id.starts_with("cross") {
            continue;
        }
        for (b_id, b) in rects.iter().skip(i + 1) {
            if b_id.starts_with("cross") || conductor(a_id, ctx) == conductor(b_id, ctx) {
                continue;
            }
            if rect_distance(*a, *b) <= 1e-9 {
                return Err(format!("unintended copper contact {a_id} to {b_id}"));
            }
        }
    }
    Ok(
        json!({"passed":true,"basis":"raw centerlines regenerated with the exact rectangle sweep used by copper export; cross length, tap-only joins, unrelated cross clearance>=0.3mm, no contact between distinct ordinary conductors",
        "cross_routes":cross_reports,"minimum_unrelated_cross_clearance_mm":if minimum_unrelated_cross_clearance.is_finite(){json!(minimum_unrelated_cross_clearance)}else{Value::Null},
        "existing_cascade_dxf_reader":"does not admit cascade taps; this dedicated audit is the evidence, not a DXF-readback claim"}),
    )
}

/// Execute one independent family/seed with a prospective, already-saved protocol.
/// The parent runner saves the exact contract before calling this function.
pub fn run_family(base: &Value, family: &str, seed: u64, out: &Path) -> Result<Value, String> {
    if !["discovery", "cascade", "conventional_cross"].contains(&family) {
        return Err("unknown family".into());
    }
    std::fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let start = Instant::now();
    let mut rng = Generator::new(seed);
    let initial = if family == "conventional_cross" {
        conventional_spec(base)?
    } else {
        cascade_spec(base)?
    };
    let mut archive: Vec<Member> = Vec::new();
    let mut lineage = Vec::<Value>::new();
    let operations = [
        "split_branch",
        "add_cross",
        "reconnect_resonator",
        "rewire_cross",
        "remove_cross",
        "merge_branch",
    ];
    for epoch in 0..EPOCHS {
        let best = archive.iter().min_by(|a, b| a.rank.total_cmp(&b.rank));
        let parent = if family != "discovery" || epoch % 4 == 0 {
            best.cloned()
        } else if archive.is_empty() {
            None
        } else {
            Some(archive[draw_index(&mut rng, archive.len())].clone())
        };
        let operation = if epoch == 0 {
            "initialize"
        } else if family != "discovery" || epoch % 4 == 0 {
            "refine_dimensions"
        } else {
            operations[(epoch - 1) % operations.len()]
        };
        let parent_spec = parent.as_ref().map(|m| &m.spec).unwrap_or(&initial);
        let mut rejected = Vec::new();
        let mut proposed = if epoch == 0 || operation == "refine_dimensions" {
            Some(parent_spec.clone())
        } else {
            None
        };
        for _ in 0..32 {
            if proposed.is_some() {
                break;
            }
            match mutate(parent_spec, operation, &mut rng) {
                Ok(p) => proposed = Some(p),
                Err(e) => rejected.push(e),
            }
        }
        let spec = proposed.clone().unwrap_or_else(|| parent_spec.clone());
        let (x, rank, margin, fabrication_admitted) = optimize(&spec, parent.as_ref(), &mut rng)?;
        let id = format!("{family}-s{seed}-g{epoch:02}");
        let member = Member {
            spec: spec.clone(),
            x,
            rank,
            margin,
            id: id.clone(),
            fabrication_admitted,
        };
        let epoch_ctx = context(&spec)?;
        let accepted = best.is_none_or(|b| rank < b.rank);
        lineage.push(json!({"candidate_id":id,"parent_id":parent.as_ref().map(|p|&p.id),"epoch":epoch,
            "operation":operation,"proposal_admitted":proposed.is_some(),"rejections":rejected,
            "topology":spec["topology"],"rank":rank,"training_margin_db":margin,
            "spec":spec,"design":design_from_row(&epoch_ctx,&member.x),
            "fabrication_admitted":fabrication_admitted,
            "objective_evaluations":EVALS_PER_EPOCH,"became_global_best":accepted,
            "archive_policy":"retain each evaluated graph for diversity, final winner uses training rank only"}));
        write_json(&out.join("lineage.json"), &json!(lineage))?;
        eprintln!(
            "{family} seed={seed} epoch={} margin={margin:.4} rank={rank:.5} operation={operation}",
            epoch + 1
        );
        archive.push(member);
    }
    let mut ordered: Vec<&Member> = archive.iter().filter(|a| a.fabrication_admitted).collect();
    ordered.sort_by(|a, b| a.rank.total_cmp(&b.rank));
    let mut rejections = Vec::new();
    let mut admitted = None;
    for member in ordered {
        match verify_copper(&context(&member.spec)?,&member.x){Ok(report)=>{admitted=Some((member,report));break;},Err(reason)=>rejections.push(json!({"candidate_id":member.id,"reason":reason,"spec":member.spec,"design":design_from_row(&context(&member.spec)?,&member.x)}))}
    }
    write_json(
        &out.join("final-selection-rejections.json"),
        &json!(rejections),
    )?;
    let (best, copper_audit) = admitted.ok_or_else(|| {
        "NO fabrication-admitted final design in the frozen allowance".to_string()
    })?;
    write_json(&out.join("selected-copper-audit.json"), &copper_audit)?;
    let ctx = context(&best.spec)?;
    write_json(
        &out.join("loaded-network-verification.json"),
        &verify_loaded_response(&ctx, &best.x)?,
    )?;
    let mut selected = candidate(
        &ctx,
        &best.x,
        &best.id,
        "connectivity_discovery",
        "Fresh graph-search result",
    )?;
    selected["design_id"] = json!(best.id);
    selected["experiment_family"] = json!(family);
    export_selected(out, &best.spec, &selected)?;
    // Withheld outcomes never participate in ranking, graph choice, or parameter refinement.
    let mut dense_spec = best.spec.clone();
    dense_spec["points"] = json!(701);
    let mut withheld = super::evaluate(&dense_spec, Some(&design_from_row(&ctx, &best.x)))?;
    withheld["design_id"] = json!(best.id);
    write_json(&out.join("withheld-candidate.json"), &withheld)?;
    write_json(&out.join("withheld-spec.json"), &dense_spec)?;
    let ablation = super::operations::cross_coupling_ablation(&best.spec, &selected["design"])?;
    write_json(&out.join("cross-edge-ablation.json"), &ablation)?;
    write_json(
        &out.join("individual-edge-ablations.json"),
        &individual_ablations(&ctx, &best.x)?,
    )?;
    let counts = archive
        .iter()
        .fold(BTreeMap::<String, usize>::new(), |mut m, a| {
            *m.entry(a.spec["topology"].to_string()).or_default() += 1;
            m
        });
    let result = json!({"schema":"metaclaw.filter-connectivity-family/1","family":family,"seed":seed,
        "candidate_id":best.id,"selected_epoch":archive.iter().position(|a|a.id==best.id),
        "objective_evaluations":EPOCHS*EVALS_PER_EPOCH,"nominal_and_corner_networks_per_evaluation":15,
        "training_rank":best.rank,"training_margin_db":best.margin,"withheld_objective":withheld["objective"],
        "selected_topology":best.spec["topology"],"distinct_topologies_evaluated":counts.len(),
        "wall_seconds":start.elapsed().as_secs_f64(),"lineage_file":"lineage.json",
        "candidate_file":"candidate.json","spec_file":"spec.json","copper_file":"copper.svg",
        "fidelity":"quasi-static loaded circuit; radiation/unmodelled channels uncomputed; no full-wave qualification"});
    write_json(&out.join("result.json"), &result)?;
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn base() -> Value {
        super::super::engine_presets().unwrap()["presets"][0]["spec"].clone()
    }
    #[test]
    fn graph_mutations_change_connectivity_and_preserve_six_resonators() {
        let mut rng = Generator::new(1);
        let c = cascade_spec(&base()).unwrap();
        let a = mutate(&c, "split_branch", &mut rng).unwrap();
        assert_eq!(a["topology"]["paths"], 2);
        let b = mutate(&a, "reconnect_resonator", &mut rng).unwrap();
        assert_ne!(
            a["topology"]["resonators_per_path"],
            b["topology"]["resonators_per_path"]
        );
        let d = mutate(&b, "merge_branch", &mut rng).unwrap();
        assert_eq!(d["topology"]["resonators_per_path"], json!([6]));
    }
    #[test]
    fn conventional_routes_match_requested_lengths_and_have_no_unintended_joins() {
        let spec = conventional_spec(&base()).unwrap();
        let ctx = context(&spec).unwrap();
        let rows = super::super::seed::seed_rows(&ctx).unwrap().0;
        let mut checked = 0;
        for x in rows {
            let row = decode(&ctx, &x);
            let geo = geometry(&ctx, &row);
            if geo["layout_shortfall_mm"].as_f64().unwrap() > 1e-8 {
                continue;
            }
            assert_eq!(verify_copper(&ctx, &x).unwrap()["passed"], true);
            let st = super::super::layout::staircase(&row, 0, 1.0, ctx.w_ref, ctx.w_ref);
            let (_, routes) = super::super::layout::cascade_cross_routes(&ctx, &row, &st);
            for (c, r) in routes.iter().enumerate() {
                let length: f64 = r
                    .windows(2)
                    .map(|p| (p[1].0 - p[0].0).abs() + (p[1].1 - p[0].1).abs())
                    .sum();
                assert!((length - row.cross_len[c]).abs() < 1e-9);
                // Horizontal bypass lies entirely above the original chain's copper envelope.
                assert!(r[1].1 - row.cross_w[c] / 2.0 >= st.hi + 0.3 - 1e-9);
                let (_, ra, _, rb) = ctx.cross[c];
                for (end, res) in [(r[0], ra), (r[3], rb)] {
                    let lo = 5.0 + st.seg_x[&res];
                    let hi = lo + row.tap_seg[&(0, res)];
                    assert!(end.0 - row.cross_w[c] / 2.0 >= lo + 0.3 - 1e-9);
                    assert!(end.0 + row.cross_w[c] / 2.0 <= hi - 0.3 + 1e-9);
                }
            }
            let outer = &routes[0];
            let inner = &routes[1];
            assert!(
                outer[1].1 - row.cross_w[0] / 2.0 >= inner[1].1 + row.cross_w[1] / 2.0 + 0.3 - 1e-9
            );
            checked += 1;
        }
        assert!(checked > 0, "no feasible conventional seed");
    }
    #[test]
    fn conventional_kron_solver_matches_loaded_nodal_solver_at_nominal_and_all_corners() {
        // Prospective pre-run threshold: absolute complex error 1e-9, closure 1e-8.
        let spec = conventional_spec(&base()).unwrap();
        let mut ctx = context(&spec).unwrap();
        ctx.f = vec![2.1e9, 2.4e9, 2.4414e9, 2.4835e9, 2.8e9];
        let rows = super::super::seed::seed_rows(&ctx).unwrap().0;
        let x = rows
            .iter()
            .find(|x| {
                geometry(&ctx, &decode(&ctx, x))["layout_shortfall_mm"]
                    .as_f64()
                    .unwrap()
                    <= 1e-9
            })
            .unwrap();
        let row = decode(&ctx, x);
        let mut conditions = vec![super::super::context::Corner {
            label: "nominal".into(),
            er_delta: 0.0,
            h_fraction: 0.0,
            etch_mm: 0.0,
        }];
        conditions.extend(ctx.corners.clone());
        let mut max_delta = 0.0_f64;
        for c in conditions {
            let (prow, sub) = super::super::context::perturbed(&ctx, &row, &c);
            let mut native = ctx.clone();
            native.sub = sub;
            native.w_ref = prow.ref_w;
            let nodal = super::super::model::nodal_solve(&native, &prow).unwrap();
            assert!(nodal.max_abs_residual <= 1e-8);
            for (i, &f) in ctx.f.iter().enumerate() {
                let (s11, s21) = super::super::model::fast_s(&ctx, &prow, &sub, f).unwrap();
                assert!((s11 - nodal.s11[i]).abs() <= 1e-9);
                assert!((s21 - nodal.s21[i]).abs() <= 1e-9);
                let mut removed = ctx.clone();
                removed.cross.clear();
                let (_, without) = super::super::model::fast_s(&removed, &prow, &sub, f).unwrap();
                max_delta = max_delta.max((s21 - without).abs());
            }
        }
        assert!(
            max_delta > 1e-3,
            "cross lines must actually participate in the solved network"
        );
    }

    #[test]
    fn post_run_atomic_rewire_fixture_is_separate_from_primary_search_coverage() {
        // Prospective fixture seed/bound are recorded separately after the primary discovery
        // runs closed. This is operator verification, never a search retry or a selected winner.
        let mut parent = conventional_spec(&base()).unwrap();
        let nested_parent = std::env::var("METACLAW_FILTER_REWIRE_FIXTURE_PARENT")
            .ok()
            .as_deref()
            == Some("nested");
        if !nested_parent {
            parent["topology"]["cross_couplings"]
                .as_array_mut()
                .unwrap()
                .truncate(1);
        }
        let original_parent = parent.clone();
        let edge_key = |spec: &Value| {
            let mut edges = spec["topology"]["cross_couplings"]
                .as_array()
                .unwrap()
                .iter()
                .map(|edge| {
                    let end = |name: &str| {
                        (
                            edge[name]["path"].as_u64().unwrap(),
                            edge[name]["resonator"].as_u64().unwrap(),
                        )
                    };
                    let (a, b) = (end("a"), end("b"));
                    if a <= b { (a, b) } else { (b, a) }
                })
                .collect::<Vec<_>>();
            edges.sort();
            edges
        };
        let mut rng = Generator::new(20261104);
        let mut proposals = Vec::new();
        let mut chosen = None;
        for attempt in 0..1024 {
            match mutate(&parent, "rewire_cross", &mut rng) {
                Ok(spec) if edge_key(&spec) != edge_key(&parent) => {
                    proposals.push(json!({"attempt":attempt,"status":"changed_admitted_graph","topology":spec["topology"]}));
                    chosen = Some(spec);
                    break;
                }
                Ok(spec) => proposals.push(
                    json!({"attempt":attempt,"status":"same_graph","topology":spec["topology"]}),
                ),
                Err(reason) => {
                    proposals.push(json!({"attempt":attempt,"status":"rejected","reason":reason}))
                }
            }
        }
        let child = chosen.expect("bounded fixture did not produce a changed admitted cross graph");
        assert_eq!(
            parent, original_parent,
            "proposal must not mutate its parent"
        );
        assert_eq!(parent["mask"], child["mask"]);
        assert_eq!(parent["substrate"], child["substrate"]);
        assert_eq!(parent["robustness"], child["robustness"]);
        assert_eq!(child["topology"]["resonators_per_path"], json!([6]));
        assert_eq!(
            child["topology"]["cross_couplings"]
                .as_array()
                .unwrap()
                .len(),
            parent["topology"]["cross_couplings"]
                .as_array()
                .unwrap()
                .len()
        );
        let output =
            std::env::var_os("METACLAW_FILTER_REWIRE_FIXTURE_OUT").map(std::path::PathBuf::from);
        if let Some(output) = &output {
            assert!(
                !output.join("RESULT.json").exists(),
                "closed fixture cannot be overwritten"
            );
            std::fs::create_dir_all(output).unwrap();
            write_json(&output.join("INPUTS.json"), &json!({"parent":parent,"child":child,"proposals":proposals,"parent_mode":if nested_parent{"nested"}else{"single"}})).unwrap();
        }
        let admitted_seed = |ctx: &Ctx, name: &str| {
            let rows = super::super::seed::seed_rows(ctx).unwrap().0;
            if let Some(output) = &output {
                let diagnostics:Vec<Value> = rows.iter().enumerate().map(|(i,x)|{
                    let geo=geometry(ctx,&decode(ctx,x));
                    json!({"seed_index":i,"raw_layout_shortfall_mm":super::super::layout::best_placement(ctx,&decode(ctx,x)).0,"board":geo["board"],"copper_audit_error":verify_copper(ctx,x).err()})
                }).collect();
                write_json(
                    &output.join(format!("{name}-seed-geometry-diagnostics.json")),
                    &json!(diagnostics),
                )
                .unwrap();
            }
            rows.into_iter().find(|x| {
                let geo = geometry(ctx, &decode(ctx, x));
                super::super::layout::best_placement(ctx, &decode(ctx, x)).0 <= 1e-9
                    && geo["board"]["width_mm"].as_f64().unwrap() <= 160.0
                    && geo["board"]["height_mm"].as_f64().unwrap() <= 60.0
                    && verify_copper(ctx, x).is_ok()
            })
        };
        let parent_ctx = context(&parent).unwrap();
        let child_ctx = context(&child).unwrap();
        let parent_x = admitted_seed(&parent_ctx, "parent")
            .expect("fixture parent has no admitted analytic seed");
        let child_x = admitted_seed(&child_ctx, "child")
            .expect("fixture child has no admitted analytic seed");
        let parent_verification = verify_loaded_response(&parent_ctx, &parent_x).unwrap();
        let child_verification = verify_loaded_response(&child_ctx, &child_x).unwrap();
        let report = json!({
            "schema":"metaclaw.filter-atomic-rewire-fixture/1",
            "scope":"post-run operator fixture, not primary search coverage, optimization or a winner",
            "seed":20261104,"proposal_bound":1024,"proposals":proposals,
            "parent_unchanged":true,"resources_preserved":true,
            "parent_topology":parent["topology"],"child_topology":child["topology"],
            "parent_loaded_network_verification":parent_verification,
            "child_loaded_network_verification":child_verification,
            "child_copper_audit":verify_copper(&child_ctx,&child_x).unwrap(),
            "dimension_basis":"each graph uses its own first admitted analytic prototype; this is not a fixed-dimension ablation"
        });
        if let Some(output) = output {
            assert!(
                !output.join("RESULT.json").exists(),
                "closed fixture cannot be overwritten"
            );
            std::fs::create_dir_all(&output).unwrap();
            write_json(&output.join("RESULT.json"), &report).unwrap();
            for (name, spec, ctx, x) in [
                ("parent", &parent, &parent_ctx, &parent_x),
                ("child", &child, &child_ctx, &child_x),
            ] {
                let id = format!("post-run-rewire-fixture-{name}");
                let cand = candidate(
                    ctx,
                    x,
                    &id,
                    "post_run_operator_fixture",
                    "Post-run atomic rewire fixture; not a primary search result",
                )
                .unwrap();
                export_selected(&output.join(name), spec, &cand).unwrap();
            }
        }
    }
}
