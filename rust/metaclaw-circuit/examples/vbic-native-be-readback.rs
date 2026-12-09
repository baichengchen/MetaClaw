//! Read-only replay of an actual native first backward-Euler step.
//! Existing Network q/f owns all physics; this example never solves a circuit.
use metaclaw_circuit::{
    DaeModel,
    job::{Analysis, Request},
    network::{Element, Network},
};
use serde::Deserialize;
use serde_json::json;
use std::{collections::BTreeSet, fs, io::Write, path::Path};

const GATE: f64 = 1e-8;

#[derive(Deserialize)]
struct Step {
    exact_request: String,
    native_initial_physical37: Vec<f64>,
    native_first_nonzero_physical37: Vec<f64>,
    native_first_h_s: f64,
    source_physical37: Vec<f64>,
    first_step_method: String,
    expected_full_scaled_qincrement_over_h_plus_f_minus_source_gate: f64,
}

#[derive(Deserialize)]
struct Extra {
    alias: String,
    column: String,
    value: f64,
    unit: String,
}

#[derive(Deserialize)]
struct Mapping {
    physical_aliases: Vec<String>,
    physical_columns: Vec<String>,
    physical_units: Vec<String>,
    state_scales: Vec<f64>,
    extra: Vec<Extra>,
    native_unknown_count: usize,
    native_aliases: Vec<String>,
    native_initial_values: Vec<f64>,
}

fn finite(values: &[f64]) -> Result<(), Box<dyn std::error::Error>> {
    if values.iter().any(|v| !v.is_finite()) {
        return Err("nonfinite readback refused".into());
    }
    Ok(())
}

fn expected_mapping(network: &Network) -> (Vec<String>, Vec<String>, Vec<String>) {
    let mut aliases: Vec<_> = (0..network.node_count).map(|i| format!("n{i}")).collect();
    let mut columns: Vec<_> = aliases.iter().map(|n| format!("v({n})")).collect();
    let mut units = vec!["V".to_string(); network.node_count];
    let mut device = 0;
    for (index, element) in network.elements.iter().enumerate() {
        match element {
            Element::Vbic { .. } => {
                for (index, suffix) in ["cx", "ci", "bx", "bi", "ei", "bp", "si", "xf1", "xf2"]
                    .iter()
                    .enumerate()
                {
                    let alias = format!("q:xq{device}:npn13g2_{suffix}");
                    columns.push(format!("n({alias})"));
                    aliases.push(alias);
                    units.push(if index < 7 { "V" } else { "A" }.into());
                }
                for (suffix, unit) in [("t", "K temperature rise"), ("s1", "V")] {
                    let alias = format!("xq{device}:{suffix}");
                    columns.push(format!("v({alias})"));
                    aliases.push(alias);
                    units.push(unit.into());
                }
                device += 1;
            }
            Element::Inductor { .. } | Element::VoltageSource { .. } => {
                let letter = if matches!(element, Element::Inductor { .. }) {
                    "l"
                } else {
                    "v"
                };
                let name = format!("{letter}{index}");
                aliases.push(format!("{name}_branch"));
                columns.push(format!("i({name})"));
                units.push("A".into());
            }
            _ => {}
        }
    }
    (aliases, columns, units)
}

fn residuals(
    network: &Network,
    from: &[f64],
    to: &[f64],
    h: f64,
    source: &[f64],
    scales: &[f64],
) -> Result<(Vec<f64>, Vec<f64>), Box<dyn std::error::Error>> {
    let n = network.dimension();
    if [from.len(), to.len(), source.len(), scales.len()]
        .iter()
        .any(|&m| m != n)
        || !h.is_finite()
        || h <= 0.
        || scales.iter().any(|v| !v.is_finite() || *v <= 0.)
    {
        return Err("finite positive timestep/scales and complete dimensions required".into());
    }
    for v in [from, to, source] {
        finite(v)?;
    }
    let mut dq = vec![0.; n];
    let mut current = vec![0.; n];
    network.charge_increment(from, to, &mut dq)?;
    network.current(to, &mut current)?;
    let physical: Vec<_> = (0..n).map(|i| dq[i] / h + current[i] - source[i]).collect();
    let scaled: Vec<_> = physical.iter().zip(scales).map(|(v, s)| v / s).collect();
    finite(&physical)?;
    finite(&scaled)?;
    Ok((physical, scaled))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.len() != 4 {
        return Err("usage: vbic-native-be-readback EXACT_REQUEST.json FIRST_STEP.json MAPPING.json NEW_RECEIPT.json".into());
    }
    let request: Request = serde_json::from_slice(&fs::read(&args[0])?)?;
    let step: Step = serde_json::from_slice(&fs::read(&args[1])?)?;
    let mapping: Mapping = serde_json::from_slice(&fs::read(&args[2])?)?;
    request.network.validate()?;
    if request.schema != "metaclaw.circuit-request/1"
        || request.em.is_some()
        || request.network.node_count != 8
        || request.network.dimension() != 37
        || request
            .network
            .elements
            .iter()
            .filter(|e| matches!(e, Element::Vbic { .. }))
            .count()
            != 2
        || fs::canonicalize(&args[0])? != fs::canonicalize(&step.exact_request)?
        || step.expected_full_scaled_qincrement_over_h_plus_f_minus_source_gate != GATE
        || !step.first_step_method.contains("BE atfirstacceptedstep")
    {
        return Err("exact two-IHP 37-state request/native-step binding required".into());
    }
    let Analysis::AutonomousRf {
        request: autonomous,
    } = &request.analysis
    else {
        return Err("autonomous exact DC source request required".into());
    };
    let (aliases, columns, units) = expected_mapping(&request.network);
    if mapping.physical_aliases != aliases
        || mapping.physical_columns != columns
        || mapping.physical_units != units
        || mapping.state_scales != request.state_scales
        || mapping.native_unknown_count != 45
        || mapping.native_aliases.len() != 45
        || mapping.native_initial_values.len() != 45
        || mapping.extra.len() != 8
        || mapping.native_aliases[..37] != aliases
        || mapping.native_initial_values[..37] != step.native_initial_physical37
        || mapping.native_aliases.iter().collect::<BTreeSet<_>>().len() != 45
        || step.source_physical37 != autonomous.dc_source
        || request.state_scales.len() != 37
        || request.equation_scales.len() != 37
    {
        return Err("native aliases/units/initial/source/scales differ from exact request".into());
    }
    finite(&mapping.native_initial_values)?;
    if request
        .state_scales
        .iter()
        .any(|v| !v.is_finite() || *v <= 0.)
    {
        return Err("positive finite physical-state scales required".into());
    }
    for (offset, extra) in mapping.extra.iter().enumerate() {
        if mapping.native_aliases[37 + offset] != extra.alias
            || mapping.native_initial_values[37 + offset] != extra.value
            || !matches!(extra.unit.as_str(), "V" | "A")
            || extra.column.is_empty()
        {
            return Err("complete declared auxiliary readback binding required".into());
        }
    }
    let (physical, scaled) = residuals(
        &request.network,
        &step.native_initial_physical37,
        &step.native_first_nonzero_physical37,
        step.native_first_h_s,
        &step.source_physical37,
        &request.equation_scales,
    )?;
    let maximum = scaled.iter().map(|v| v.abs()).fold(0., f64::max);
    let accepted = maximum <= GATE;
    let rows: Vec<_> = (0..37)
        .map(|i| {
            json!({"row":i,"native_alias":aliases[i],
        "state_unit":units[i],"equation_scale":request.equation_scales[i],
        "physical_residual":physical[i],"scaled_residual":scaled[i]})
        })
        .collect();
    let output = json!({"schema":"metaclaw.native-be-full-equation-replay/1",
        "request":Path::new(&args[0]),"native_step_readback":Path::new(&args[1]),
        "native_alias_binding":Path::new(&args[2]),"state_dimension":37,"native_timestep_s":step.native_first_h_s,
        "formula":"Network.charge_increment(x0,x1)/h + Network.current(x1) - exact DC source",
        "existing_Rust_physics_only":true,"rows":rows,"maximum_absolute_scaled_residual":maximum,
        "frozen_absolute_scaled_gate":GATE,"numerical_equation_replay_accepted":accepted,
        "native_initial_Q_history_directly_exported":false,"native_initialization_cause_conditional":true,
        "solver_execution_performed":false,"physical_qualified":false});
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&args[3])?;
    file.write_all(&serde_json::to_vec_pretty(&output)?)?;
    file.write_all(b"\n")?;
    println!("full37 native BE residual {maximum:.6e}; accepted {accepted}");
    if !accepted {
        return Err("frozen original-equation gate failed; raw report retained".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn independent_rc_backward_euler_state_and_wrong_source() {
        let network = Network {
            node_count: 1,
            elements: vec![
                Element::Capacitor {
                    positive: Some(0),
                    negative: None,
                    farads: 1.,
                },
                Element::Resistor {
                    positive: Some(0),
                    negative: None,
                    ohms: 1.,
                },
            ],
        };
        let (_, r) = residuals(&network, &[1.], &[0.5], 1., &[0.], &[1.]).unwrap();
        assert_eq!(r, [0.]);
        let (_, wrong) = residuals(&network, &[1.], &[0.5], 1., &[0.1], &[1.]).unwrap();
        assert!(wrong[0].abs() > GATE);
        assert!(residuals(&network, &[1.], &[0.5], f64::NAN, &[0.], &[1.]).is_err());
        assert!(residuals(&network, &[1.], &[0.5], 1., &[0.], &[0.]).is_err());
    }
}
