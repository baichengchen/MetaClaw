use metaclaw_rfdesign::flexible_surface::{self as surface, C};
use serde_json::{Value, json};
use std::io::{self, BufRead};
fn complex(v: &Value, default: C) -> Result<C, Box<dyn std::error::Error>> {
    if v.is_null() {
        return Ok(default);
    }
    let pair: [f64; 2] = serde_json::from_value(v.clone())?;
    Ok(C(pair[0], pair[1]))
}
fn run(v: Value) -> Result<Value, Box<dyn std::error::Error>> {
    let order = v["order"].as_u64().unwrap_or(4) as usize;
    let cancelled = v["cancel"].as_bool().unwrap_or(false);
    let maximum = v["maximum_bytes"].as_u64().unwrap_or(256 * 1024 * 1024) as usize;
    Ok(match v["action"].as_str().ok_or("Action required")? {
        "rule" => {
            let (barycentric, weights) = surface::quadrature::triangle_rule(order)?;
            json!({"barycentric":barycentric,"weights":weights})
        }
        "integrals" => {
            let points: Vec<[f64; 3]> = serde_json::from_value(v["points"].clone())?;
            let triangles: Vec<[[f64; 3]; 3]> = serde_json::from_value(v["triangles"].clone())?;
            let r = surface::quadrature::radiation_integrals(
                &points,
                &triangles,
                complex(&v["k"], C::ZERO)?,
                order,
            )?;
            json!({"point_count":r.point_count,"triangle_count":r.triangle_count,"scalar":r.scalar,"moment":r.moment,"gradient":r.gradient})
        }
        "adaptive" => {
            let test = serde_json::from_value(v["test"].clone())?;
            let source = serde_json::from_value(v["source"].clone())?;
            let (value, error) = surface::quadrature::adaptive_scalar_pair(
                test,
                source,
                complex(&v["k"], C::ZERO)?,
                order,
                1e-8,
                1e-18,
                8,
                &|| cancelled,
            )?;
            json!({"value":value,"error":error})
        }
        "basis" | "region" => {
            let vertices: Vec<[f64; 3]> = serde_json::from_value(v["vertices"].clone())?;
            let faces: Vec<[usize; 3]> = serde_json::from_value(v["triangles"].clone())?;
            let b =
                surface::basis::build(&vertices, &faces, v["closed"].as_bool().unwrap_or(true))?;
            if v["action"] == "basis" {
                serde_json::to_value(&b)?
            } else {
                serde_json::to_value(surface::operator::region(
                    &b,
                    2.4e9,
                    complex(&v["epsilon_r"], C(1., 0.))?,
                    order,
                    maximum,
                    &|| cancelled,
                )?)?
            }
        }
        "fields" => {
            let config = serde_json::from_value(v.get("config").cloned().unwrap_or(json!({})))?;
            let d = surface::compile::compile(&config)?;
            let electric = v["electric"]
                .as_array()
                .ok_or("Electric coefficients required")?
                .iter()
                .map(|v| complex(v, C::ZERO))
                .collect::<Result<Vec<_>, _>>()?;
            let magnetic = v["magnetic"]
                .as_array()
                .ok_or("Magnetic coefficients required")?
                .iter()
                .map(|v| complex(v, C::ZERO))
                .collect::<Result<Vec<_>, _>>()?;
            let points: Vec<[f64; 3]> = serde_json::from_value(v["points"].clone())?;
            let classification =
                surface::fields::classify(&d.basis, &points, 1e-9, true, &|| cancelled)?;
            let fields = surface::fields::evaluate(
                &d.basis,
                &electric,
                &magnetic,
                &points,
                2.4e9,
                C(1., 0.),
                order,
                Some(&classification.valid),
                &|| cancelled,
            )?;
            let pattern = surface::fields::pattern(
                &d.basis,
                &electric,
                &magnetic,
                2.4e9,
                v["angular_order"].as_u64().unwrap_or(16) as usize,
                order,
                &|| cancelled,
            )?;
            json!({"classification":classification,"fields":fields,"pattern":pattern})
        }
        "compile" | "dense" => {
            let config = serde_json::from_value(v.get("config").cloned().unwrap_or(json!({})))?;
            let d = surface::compile::compile(&config)?;
            if v["action"] == "compile" {
                serde_json::to_value(&d)?
            } else {
                let exterior =
                    surface::operator::region(&d.basis, 2.4e9, C(1., 0.), order, maximum, &|| {
                        cancelled
                    })?;
                let interior = surface::operator::region(
                    &d.basis,
                    2.4e9,
                    complex(&v["epsilon_r"], C(2.2, -0.0066))?,
                    order,
                    maximum,
                    &|| cancelled,
                )?;
                let mut output = json!({"exterior":exterior,"interior":interior});
                for form in ["trace", "direct_sheet"] {
                    let matrix =
                        surface::operator::coupled(&d, &exterior, &interior, form, maximum)?;
                    let solution =
                        surface::dense::solve(&d, &matrix, 1e-6, maximum, &|| cancelled)?;
                    output[form] = json!({"matrix":matrix,"solution":solution});
                }
                output
            }
        }
        _ => return Err("Unknown action".into()),
    })
}
fn main() {
    for line in io::stdin().lock().lines() {
        let r = line
            .map_err(|e| e.to_string())
            .and_then(|line| serde_json::from_str(&line).map_err(|e| e.to_string()))
            .and_then(|v| run(v).map_err(|e| e.to_string()));
        println!(
            "{}",
            match r {
                Ok(v) => json!({"ok":true,"value":v}),
                Err(e) => json!({"ok":false,"error":e}),
            }
        );
    }
}
