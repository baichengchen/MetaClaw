//! One bounded coupled full-wave adjoint ascent step, not a full-array optimizer.
#[allow(dead_code)]
#[path = "open_height_gradient.rs"]
mod control;
use serde_json::{Value, json};
fn number(v: &Value, k: &str) -> Result<f64, Box<dyn std::error::Error>> {
    let x = v[k].as_f64().ok_or("missing numeric result")?;
    if !x.is_finite() {
        return Err("nonfinite result".into());
    }
    Ok(x)
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let started = std::time::Instant::now();
    println!(
        "{}",
        json!({"stage":"predeclared_plan","maximum_optimizer_iterations":1,"maximum_linear_solves":6,"line_search_maximum_candidates":2,"maximum_height_step_m":1e-5,"directional_difference_delta_m":1e-7,"directional_difference_relative_gate":2e-4,"forward_and_adjoint_residual_gate":1e-11,"armijo_fraction":0.1,"minimum_relative_improvement":1e-9,"external_wall_cap_seconds":900,"external_observed_rss_cap_bytes":2147483648u64,"scope":"continuous-height discrete full-wave coupon control; no spatial, surface-quadrature, atmosphere, fabrication or full-array qualification"})
    );
    let initial = [0.001, 0.0015, 0.002, 0.0025];
    let baseline = control::evaluate(initial, true)?;
    println!("{}", json!({"stage":"baseline","result":baseline}));
    let initial_objective = number(&baseline, "objective_abs_Ex_squared")?;
    if initial_objective <= 0. {
        return Err("invalid objective".into());
    }
    let mut gradient = [0.; 4];
    let mut direction = [0.; 4];
    let mut radius = [0.; 4];
    for i in 0..4 {
        gradient[i] = baseline["gradient_per_m"][i]
            .as_f64()
            .ok_or("gradient missing")?;
        radius[i] = baseline["valid_radius_m"][i]
            .as_f64()
            .ok_or("radius missing")?;
        if !gradient[i].is_finite() || !radius[i].is_finite() || radius[i] <= 0. {
            return Err("invalid derivative/radius".into());
        }
    }
    let maximum = gradient.iter().map(|g| g.abs()).fold(0., f64::max);
    if maximum == 0. {
        return Err("zero ascent direction".into());
    }
    for i in 0..4 {
        direction[i] = gradient[i] / maximum;
        if direction[i].abs() * 1e-5 >= 0.25 * radius[i] {
            return Err("predeclared trust region cannot fit".into());
        }
    }
    let slope = gradient
        .iter()
        .zip(direction)
        .map(|(g, d)| g * d)
        .sum::<f64>();
    if !slope.is_finite() || slope <= 0. {
        return Err("invalid ascent slope".into());
    }
    let delta = 1e-7;
    let plus = control::evaluate(
        core::array::from_fn(|i| initial[i] + delta * direction[i]),
        false,
    )?;
    println!("{}", json!({"stage":"directional_plus","result":plus}));
    let minus = control::evaluate(
        core::array::from_fn(|i| initial[i] - delta * direction[i]),
        false,
    )?;
    println!("{}", json!({"stage":"directional_minus","result":minus}));
    let finite_difference = (number(&plus, "objective_abs_Ex_squared")?
        - number(&minus, "objective_abs_Ex_squared")?)
        / (2. * delta);
    let error =
        (finite_difference - slope).abs() / finite_difference.abs().max(slope.abs()).max(1e-30);
    println!(
        "{}",
        json!({"stage":"gradient_check","direction":direction,"analytic_slope_per_m":slope,"finite_difference_slope_per_m":finite_difference,"relative_error":error,"passed":error<=2e-4})
    );
    if !error.is_finite() || error > 2e-4 {
        return Err("directional gradient gate failed".into());
    }
    let mut solves = 4;
    for (candidate_index, step) in [1e-5, 5e-6].into_iter().enumerate() {
        if started.elapsed().as_secs_f64() > 900. {
            return Err("optimizer wall cap".into());
        }
        let candidate = core::array::from_fn(|i| initial[i] + step * direction[i]);
        println!(
            "{}",
            json!({"stage":"candidate_requested","candidate_index":candidate_index,"heights_m":candidate,"step_m":step})
        );
        let result = control::evaluate(candidate, false)?;
        solves += 1;
        let improvement = number(&result, "objective_abs_Ex_squared")? - initial_objective;
        let prediction = step * slope;
        let required = (0.1 * prediction).max(initial_objective * 1e-9);
        let accepted = improvement.is_finite() && improvement > required;
        println!(
            "{}",
            json!({"stage":"candidate_result","candidate_index":candidate_index,"result":result,"actual_improvement":improvement,"predicted_improvement":prediction,"relative_improvement":improvement/initial_objective,"required_improvement":required,"accepted":accepted})
        );
        if accepted {
            println!(
                "{}",
                json!({"stage":"summary","accepted_steps":1,"linear_solves":solves,"elapsed_seconds":started.elapsed().as_secs_f64(),"initial_heights_m":initial,"accepted_heights_m":candidate,"initial_objective":initial_objective,"accepted_objective":initial_objective+improvement,"relative_improvement":improvement/initial_objective,"qualification":"one continuous-height step for the fixed coarse full-wave objective; quantized design requires new solves; no physical or full-array accuracy claim"})
            );
            return Ok(());
        }
    }
    println!(
        "{}",
        json!({"stage":"summary","accepted_steps":0,"linear_solves":solves,"elapsed_seconds":started.elapsed().as_secs_f64()})
    );
    Err("no candidate passed improvement gate".into())
}
