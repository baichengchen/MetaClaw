#[cfg(not(feature = "flexible-numerics"))]
fn main() {
    eprintln!("Enable native-only flexible-numerics");
    std::process::exit(2);
}
#[cfg(feature = "flexible-numerics")]
fn main() {
    use metaclaw_rfdesign::flexible_surface::{self as s, C};
    use serde_json::{Value, json};
    use std::io::{self, BufRead};
    fn run(v: Value) -> Result<Value, Box<dyn std::error::Error>> {
        if v["action"] == "rows" {
            let d = s::compile::compile(&serde_json::from_value(v["config"].clone())?)?;
            let rows: Vec<usize> = serde_json::from_value(v["rows"].clone())?;
            let values = s::rows::assemble(
                &d,
                &rows,
                2.4e9,
                C(2.2, -0.0066),
                2,
                192,
                v["formulation"].as_str().ok_or("formulation")?,
                128 * 1024 * 1024,
                &mut s::operator::local,
                &|| false,
            )?;
            let groups = s::compressed::groups(&d, 96)?;
            return Ok(
                json!({"values":values,"groups":groups.groups,"order":groups.order,"bounds":groups.bounds}),
            );
        }
        let m = v["m"].as_u64().ok_or("m")? as usize;
        let n = v["n"].as_u64().ok_or("n")? as usize;
        let pairs: Vec<[f64; 2]> = serde_json::from_value(v["matrix"].clone())?;
        let dense = pairs.iter().map(|v| C(v[0], v[1])).collect();
        let block = s::compressed::store(
            (0..m).collect(),
            (0..n).collect(),
            dense,
            v["near"].as_bool().unwrap_or(false),
            false,
            v["tolerance"].as_f64().unwrap_or(1e-8),
            32 * 1024 * 1024,
            &|| false,
        )?;
        let reconstructed: Vec<C> = (0..m)
            .flat_map(|r| (0..n).map(move |c| (r, c)))
            .map(|(r, c)| block.entry(r, c))
            .collect();
        Ok(
            json!({"rank":block.rank,"compressed":block.right.is_some(),"discarded_relative_frobenius":block.discarded_relative_frobenius,"reconstructed":reconstructed,"bytes":block.bytes()}),
        )
    }
    for line in io::stdin().lock().lines() {
        let result = line
            .map_err(|e| e.to_string())
            .and_then(|v| serde_json::from_str(&v).map_err(|e| e.to_string()))
            .and_then(|v| run(v).map_err(|e| e.to_string()));
        println!(
            "{}",
            match result {
                Ok(v) => json!({"ok":true,"value":v}),
                Err(e) => json!({"ok":false,"error":e}),
            }
        );
    }
}
