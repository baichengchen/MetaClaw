//! Generate bounded, typed actual-device RF jobs without solving or launching engines.
use metaclaw_circuit::{
    DaeModel,
    devices::vbic::{AmplifierCircuit, IhpRecipe},
    hb,
    job::{self, Analysis, Coefficient, HarmonicObservation},
    network::Element,
};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeSet, io::Write, path::Path};

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    id: String,
    recipe: IhpRecipe,
    vbb_v: f64,
    vcc_v: f64,
    emitter_ohms: f64,
    source_ohms: f64,
    load_ohms: f64,
    open_peak_v: f64,
    frequency_hz: f64,
    base_order: usize,
    higher_order: usize,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Plan {
    schema: String,
    cases: Vec<Case>,
    options: hb::AcceleratedOptions,
    aft_tolerance: f64,
    harmonic_tolerance: f64,
}

fn request(case: &Case, plan: &Plan) -> Result<job::Request, Box<dyn std::error::Error>> {
    if !case.frequency_hz.is_finite()
        || case.frequency_hz <= 0.
        || !case.open_peak_v.is_finite()
        || case.open_peak_v <= 0.
        || case.higher_order <= case.base_order
    {
        return Err("finite RF drive and increasing bounded harmonic orders required".into());
    }
    // Validate both declared grids through the exact explicit accelerated policy.
    // The later four-grid refinement retains its own AFT/resource admission.
    let lattice = hb::Lattice::new_accelerated(
        vec![case.frequency_hz],
        vec![case.base_order],
        2,
        &plan.options.limits,
    )?;
    hb::Lattice::new_accelerated(
        vec![case.frequency_hz],
        vec![case.higher_order],
        2,
        &plan.options.limits,
    )?;
    let mut circuit = AmplifierCircuit::ihp_emitter_degenerated(
        &case.recipe,
        case.vbb_v,
        case.vcc_v,
        case.emitter_ohms,
    )?;
    for (port, ohms) in [
        (&circuit.source_port, case.source_ohms),
        (&circuit.load_port, case.load_ohms),
    ] {
        circuit.network.elements.push(Element::Resistor {
            positive: Some(port.positive),
            negative: port.negative,
            ohms,
        });
    }
    circuit.network.validate()?;
    let rf_coefficient = case.open_peak_v / (2. * case.source_ohms);
    if !rf_coefficient.is_finite() {
        return Err("finite physical Norton source coefficient required".into());
    }
    if circuit.network.dimension() != circuit.initial_state.len() {
        return Err("passive terminations changed the core state allocation".into());
    }
    let mut source: Vec<_> = circuit
        .dc_source
        .iter()
        .enumerate()
        .filter(|(_, value)| **value != 0.)
        .map(|(equation, value)| Coefficient {
            equation,
            mode: vec![0],
            re: *value,
            im: 0.,
        })
        .collect();
    source.push(Coefficient {
        equation: circuit.source_port.positive,
        mode: vec![1],
        re: rf_coefficient,
        im: 0.,
    });
    let request = job::Request {
        schema: "metaclaw.circuit-request/1".into(),
        require_operating_limits: false,
        network: circuit.network,
        state_scales: circuit.state_scales,
        equation_scales: circuit.equation_scales,
        em: None,
        analysis: Analysis::HbRefined {
            lattice,
            source,
            initial_physical_state: circuit.initial_state,
            initial_fourier_guess: None,
            options: plan.options.clone(),
            aft_tolerance: plan.aft_tolerance,
            harmonic_tolerance: plan.harmonic_tolerance,
            higher_orders: Some(vec![case.higher_order]),
            refinement_ladder: None,
            require_model_limits: true,
            observations: vec![HarmonicObservation {
                port: circuit.load_port,
                modes: (1..=case.base_order).map(|h| vec![h as i32]).collect(),
                relative_tolerance: 0.001,
                absolute_tolerance_v: 1e-13,
            }],
        },
    };
    Ok(request)
}

fn write_new(path: &Path, value: &impl Serialize) -> Result<(), Box<dyn std::error::Error>> {
    let mut file = std::fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(path)?;
    file.write_all(&serde_json::to_vec_pretty(value)?)?;
    file.write_all(b"\n")?;
    file.sync_all()?;
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.len() != 2 {
        return Err("usage: vbic-rf-request-batch PLAN.json NEW_OUTPUT_DIRECTORY".into());
    }
    let bytes = std::fs::read(&args[0])?;
    if bytes.len() > 1024 * 1024 {
        return Err("bounded RF request-generation plan required".into());
    }
    let plan: Plan = serde_json::from_slice(&bytes)?;
    if plan.schema != "metaclaw.vbic-rf-request-generation/1"
        || plan.cases.is_empty()
        || plan.cases.len() > 32
    {
        return Err("unsupported or unbounded RF request-generation plan".into());
    }
    let mut identifiers = BTreeSet::new();
    let mut requests = Vec::new();
    for case in &plan.cases {
        if case.id.is_empty()
            || case.id.len() > 80
            || !case
                .id
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || b"_-".contains(&c))
            || !identifiers.insert(case.id.clone())
        {
            return Err("unique plain RF case identifiers required".into());
        }
        requests.push(request(case, &plan)?);
    }
    let output = Path::new(&args[1]);
    std::fs::create_dir(output)?;
    write_new(&output.join("GENERATOR_PLAN.json"), &plan)?;
    for (case, request) in plan.cases.iter().zip(requests) {
        write_new(&output.join(format!("{}.json", case.id)), &request)?;
    }
    println!(
        "generated {} typed RF requests; no solves or native launches",
        plan.cases.len()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn explicit_policy_validates_both_typed_lattices_without_solving() {
        let case = Case {
            id: "source-only-high-order".into(),
            recipe: IhpRecipe {
                ambient_temperature_k: 358.15,
                ..Default::default()
            },
            vbb_v: 0.85,
            vcc_v: 0.8,
            emitter_ohms: 0.1,
            source_ohms: 50.,
            load_ohms: 68.,
            open_peak_v: 0.001,
            frequency_hz: 2e9,
            base_order: 79,
            higher_order: 159,
        };
        let mut plan = Plan {
            schema: "metaclaw.vbic-rf-request-generation/1".into(),
            cases: vec![case.clone()],
            options: hb::AcceleratedOptions::default(),
            aft_tolerance: 1e-6,
            harmonic_tolerance: 1e-6,
        };
        assert!(request(&case, &plan).is_err());
        plan.options.limits = plan
            .options
            .limits
            .with_maximum_order_per_axis(255)
            .unwrap();
        let q = request(&case, &plan).unwrap();
        assert_eq!(q.network.dimension(), 22);
        let q: job::Request = serde_json::from_slice(&serde_json::to_vec(&q).unwrap()).unwrap();
        let Analysis::HbRefined {
            lattice,
            higher_orders,
            options,
            ..
        } = q.analysis
        else {
            panic!("typed refined HB request")
        };
        assert_eq!(lattice.orders, vec![79]);
        assert_eq!(higher_orders, Some(vec![159]));
        assert_eq!(options.limits.maximum_order_per_axis, 255);
        plan.options.limits.maximum_order_per_axis = 159;
        assert!(
            request(
                &Case {
                    higher_order: 160,
                    ..case.clone()
                },
                &plan
            )
            .is_err()
        );
        assert!(
            request(
                &Case {
                    base_order: 160,
                    higher_order: 200,
                    ..case
                },
                &plan
            )
            .is_err()
        );
    }
}
