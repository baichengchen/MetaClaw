#[cfg(not(feature = "flexible-superlu"))]
fn main() {
    eprintln!("This original ILU fixture requires --features flexible-superlu");
    std::process::exit(2);
}
#[cfg(feature = "flexible-superlu")]
use metaclaw_rfdesign::flexible_surface::{C, Vec3, ilu};
#[cfg(feature = "flexible-superlu")]
fn main() {
    use std::io::{self, BufRead};
    for line in io::stdin().lock().lines() {
        match line {
            Ok(line) => {
                let result = serde_json::from_str(&line)
                    .map_err(|e| e.to_string())
                    .and_then(|v| run(v).map_err(|e| e.to_string()));
                println!(
                    "{}",
                    match result {
                        Ok(v) => serde_json::json!({"ok":true,"value":v}),
                        Err(e) =>
                            serde_json::json!({"ok":false,"error":e,"live_native_owners":ilu::live_native_owners()}),
                    }
                );
            }
            Err(e) => {
                eprintln!("{e}");
                break;
            }
        }
    }
}
#[cfg(feature = "flexible-superlu")]
fn run(v: serde_json::Value) -> std::result::Result<serde_json::Value, Box<dyn std::error::Error>> {
    use serde_json::json;
    fn vector(v: &serde_json::Value) -> std::result::Result<Vec<C>, Box<dyn std::error::Error>> {
        Ok(serde_json::from_value::<Vec<[f64; 2]>>(v.clone())?
            .into_iter()
            .map(|v| C(v[0], v[1]))
            .collect())
    }
    if v["action"] == "plan" {
        let sizes: Vec<usize> = serde_json::from_value(v["groups"].clone())?;
        let bounds: Vec<(Vec3, Vec3)> = serde_json::from_value(v["bounds"].clone())?;
        return Ok(serde_json::to_value(ilu::plan(&ilu::PlanInput {
            group_sizes: &sizes,
            bounds: &bounds,
            n: sizes.iter().sum(),
            budget: v["budget"].as_u64().unwrap() as usize,
            operator_upper: v["operator_upper"].as_u64().unwrap() as usize,
            persistent: v["persistent"].as_u64().unwrap() as usize,
            restart: v["restart"].as_u64().unwrap() as usize,
            minimum_separation_m: v["thickness"].as_f64().unwrap(),
            operation_workspace: v["operation_workspace"].as_u64().unwrap() as usize,
        })?)?);
    }
    let matrix = ilu::CscMatrix {
        n: v["n"].as_u64().ok_or("n required")? as usize,
        column_offsets: serde_json::from_value(v["indptr"].clone())?,
        rows: serde_json::from_value(v["indices"].clone())?,
        values: vector(&v["values"])?,
    };
    let rhs = vector(&v["rhs"])?;
    let mut factor = ilu::Factor::build(
        matrix,
        ilu::Policy::parse(v["policy"].as_str().ok_or("policy required")?)?,
        v["fill"].as_u64().unwrap() as usize,
        v["maximum_bytes"].as_u64().unwrap_or(256 * 1024 * 1024) as usize,
        Some(&rhs),
        &|| false,
    )?;
    let solution = factor.solve(&rhs, &|| false)?;
    let permutations = factor.permutations()?;
    let report = factor.allocation_report();
    let probes = serde_json::to_value(&factor.inverse_probes)?;
    let row_scale = factor.row_scale.clone();
    let column_scale = factor.column_scale.clone();
    let first = factor.close()?;
    let again = factor.close()?;
    Ok(
        json!({"solution":solution,"permutations":permutations,"allocation_report":report,"probes":probes,"row_scale":row_scale,"column_scale":column_scale,"close":first,"idempotent_close":again,"live_native_owners":ilu::live_native_owners(),"native_available":ilu::available()}),
    )
}
