//! Bounded stdin/stdout differential driver; no physical/native solver launch.
use metaclaw_rfdesign::flexible_surface::{C, Error, Result, Vec3};
#[path = "../src/flexible_surface/iterative.rs"]
mod iterative;
#[path = "../src/flexible_surface/preconditioner.rs"]
mod preconditioner;
use serde_json::{Value, json};
use std::io::{self, BufRead};

fn vector(value: &Value) -> std::result::Result<Vec<C>, Box<dyn std::error::Error>> {
    let pairs: Vec<[f64; 2]> = serde_json::from_value(value.clone())?;
    Ok(pairs.into_iter().map(|v| C(v[0], v[1])).collect())
}
fn matrix_action(matrix: &[C], x: &[C]) -> Result<Vec<C>> {
    let n = x.len();
    if matrix.len() != n * n {
        return Err(Error::domain("Fixture matrix shape"));
    }
    Ok(matrix
        .chunks(n)
        .map(|r| r.iter().zip(x).fold(C::ZERO, |s, (a, x)| s + *a * *x))
        .collect())
}
fn run(v: Value) -> std::result::Result<Value, Box<dyn std::error::Error>> {
    let action = v["action"].as_str().ok_or("Missing action")?;
    if action == "gmres" {
        let a = vector(&v["matrix"])?;
        let b = vector(&v["rhs"])?;
        let p = if v["preconditioner"].is_null() {
            None
        } else {
            Some(vector(&v["preconditioner"])?)
        };
        let mut op = |x: &[C]| matrix_action(&a, x);
        let mut pc = |x: &[C]| matrix_action(p.as_ref().unwrap(), x);
        let config = iterative::Config {
            restart: v["restart"].as_u64().unwrap() as usize,
            max_iterations: v["max_iterations"].as_u64().unwrap() as usize,
            relative_tolerance: v["rtol"].as_f64().unwrap(),
            max_bytes: 32 * 1024 * 1024,
        };
        let result = iterative::solve(
            &b,
            config,
            &mut op,
            if p.is_some() { Some(&mut pc) } else { None },
            &|| false,
            &mut |_, _| Ok(()),
        )?;
        let independent = iterative::relative_residual(&b, &result.solution, &mut op, &|| false)?;
        return Ok(json!({"result":result,"independent_residual":independent}));
    }
    if action == "plan" {
        let groups: Vec<usize> = serde_json::from_value(v["groups"].clone())?;
        let bounds: Vec<(Vec3, Vec3)> = serde_json::from_value(v["bounds"].clone())?;
        let plan = preconditioner::plan(&preconditioner::PlanInput {
            group_sizes: &groups,
            bounds: &bounds,
            n: groups.iter().sum(),
            budget: v["budget"].as_u64().unwrap() as usize,
            operator_upper: v["operator_upper"].as_u64().unwrap() as usize,
            persistent: v["persistent"].as_u64().unwrap() as usize,
            restart: v["restart"].as_u64().unwrap() as usize,
            thickness: v["thickness"].as_f64().unwrap(),
            operation_workspace: v["operation_workspace"].as_u64().unwrap() as usize,
            direct_blocks: v["direct"].as_bool().unwrap(),
        })?;
        return Ok(serde_json::to_value(plan)?);
    }
    let order: Vec<usize> = serde_json::from_value(v["order"].clone())?;
    let n = order.len();
    let lower = v["lower"].as_u64().unwrap() as usize;
    let upper = v["upper"].as_u64().unwrap() as usize;
    let rhs = vector(&v["rhs"])?;
    if action == "band_entries" {
        let a = vector(&v["matrix"])?;
        let mut entries = vec![];
        for j in 0..n {
            for i in 0..n {
                if a[i * n + j] != C::ZERO {
                    entries.push((i, j, a[i * n + j]));
                }
            }
        }
        let factor = preconditioner::BandedNearFactor::from_entries(
            n,
            &entries,
            &order,
            lower,
            upper,
            32 * 1024 * 1024,
            &|| false,
        )?;
        return Ok(
            json!({"solution":factor.solve(&rhs,&||false)?,"diagnostics":factor.diagnostics}),
        );
    }
    if action != "band_blocks" {
        return Err("Unknown fixture action".into());
    }
    struct Block {
        rows: Vec<usize>,
        columns: Vec<usize>,
        left: Vec<C>,
        right: Option<Vec<C>>,
        rank: usize,
    }
    let blocks: Vec<Block> = v["blocks"]
        .as_array()
        .ok_or("Blocks required")?
        .iter()
        .map(|b| {
            Ok(Block {
                rows: serde_json::from_value(b["rows"].clone())?,
                columns: serde_json::from_value(b["columns"].clone())?,
                left: vector(&b["left"])?,
                right: if b["right"].is_null() {
                    None
                } else {
                    Some(vector(&b["right"])?)
                },
                rank: b["rank"].as_u64().unwrap_or(0) as usize,
            })
        })
        .collect::<std::result::Result<_, Box<dyn std::error::Error>>>()?;
    let views: Vec<_> = blocks
        .iter()
        .map(|b| preconditioner::BlockView {
            rows: &b.rows,
            columns: &b.columns,
            left: &b.left,
            right: b.right.as_deref(),
            rank: b.rank,
        })
        .collect();
    let factor = preconditioner::BandedNearFactor::from_blocks(
        &views,
        &order,
        lower,
        upper,
        32 * 1024 * 1024,
        &|| false,
    )?;
    Ok(
        json!({"solution":factor.solve_equilibrated(&rhs,&||false)?,"raw_solution":factor.solve(&rhs,&||false)?,"row_scale":factor.row_scale,"column_scale":factor.column_scale,"action":preconditioner::band_action_from_blocks(&views,&order,lower,upper,&rhs,&||false)?,"diagnostics":factor.diagnostics}),
    )
}
fn main() {
    for line in io::stdin().lock().lines() {
        match line {
            Ok(line) => {
                let result = serde_json::from_str(&line)
                    .map_err(|e| e.to_string())
                    .and_then(|v| run(v).map_err(|e| e.to_string()));
                println!(
                    "{}",
                    match result {
                        Ok(value) => json!({"ok":true,"value":value}),
                        Err(error) => json!({"ok":false,"error":error}),
                    }
                );
            }
            Err(error) => {
                eprintln!("{error}");
                break;
            }
        }
    }
}
