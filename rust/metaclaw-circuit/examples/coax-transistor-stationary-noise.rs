//! Full correlated stationary noise at the actual IHP bias point. No PNOISE/time admission.
use metaclaw_circuit::{
    DaeModel,
    coupling::{
        Binding, CoupledModel, CouplingResourceLimits, PassiveStateSpace, TerminalPair,
        coax::terminal_thermal_csd,
        extraction::{ExtractionSamples, SourceKind},
    },
    derivatives,
    devices::vbic::{AmplifierCircuit, IhpRecipe, NOISE_SEMANTICS_ID},
    linear,
    network::{Element, ScaledModel},
    numerics::NewtonOptions,
    periodic::{NetworkNoise, NoiseModel},
};
use metaclaw_contracts::native_quantity::representation_equal;
use nalgebra::{DMatrix, DVector};
use num_complex::Complex64 as C;
use serde_json::{Value, json};
use std::{fs, path::PathBuf};
fn quadratic(h: &[C], s: &[Vec<C>], start: usize) -> C {
    quadratic_range(h, s, start, h.len())
}
fn quadratic_range(h: &[C], s: &[Vec<C>], start: usize, end: usize) -> C {
    let mut value = C::default();
    for i in start..end {
        for j in start..end {
            value += h[i] * s[i][j] * h[j].conj();
        }
    }
    value
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if !(3..=6).contains(&args.len()) {
        return Err("usage: coax-transistor-stationary-noise COAX_MODEL.json ACTUAL_HB_COMPOSITION.json NEW_OUTPUT.json [NATIVE_INPUT.json FROZEN_NATIVE_NOISE_PLAN.json] [EXPLICIT_RESOURCE_LIMITS.json]".into());
    }
    let resource_limits: CouplingResourceLimits = if matches!(args.len(), 4 | 6) {
        serde_json::from_slice(&fs::read(args.last().unwrap())?)?
    } else {
        Default::default()
    };
    resource_limits.validate()?;
    let reduction: Value = serde_json::from_slice(&fs::read(&args[0])?)?;
    if reduction["schema"] != "metaclaw.uniform-coax-passive-reduction/1"
        && reduction["schema"] != "metaclaw.uniform-coax-planar-completion/1"
    {
        return Err("explicit supported coax source law required".into());
    }
    let model: PassiveStateSpace = serde_json::from_value(reduction["model"].clone())?;
    model.validate_with_limits(&resource_limits)?;
    let native_reference = if args.len() >= 5 {
        let input: Value = serde_json::from_slice(&fs::read(&args[3])?)?;
        let native: ExtractionSamples = serde_json::from_value(input["network"].clone())?;
        native.validate()?;
        let plan: Value = serde_json::from_slice(&fs::read(&args[4])?)?;
        let direct_diagnostic =
            plan["identity"] == "native-Y-transfer-and-terminal-FDT-at-IHP-DC-bias-direct8-01";
        if direct_diagnostic
            && (native.samples.len() != 8
                || plan["native_source_artifact"].as_str()
                    != Some(native.provenance.network_artifact.as_str()))
        {
            return Err(
                "direct-eight diagnostic requires its exact native artifact and frequency count"
                    .into(),
            );
        }
        if (!direct_diagnostic
            && plan["identity"] != "native-Y-transfer-and-terminal-FDT-at-IHP-DC-bias-01")
            || plan["temperature_k"] != 300.
            || plan["maximum_passive_EM_output_noise_relative_error"] != 0.03
            || plan["relative_linear_residual_gate"] != 1e-10
            || !matches!(native.provenance.source_kind, SourceKind::NativeOutput)
            || native.binding.port_names != ["P1", "P2"]
            || native.binding.reference_ohms != [50., 50.]
            || native.binding.geometry_id != native.provenance.geometry_artifact
            || native.provenance.native_run_id.as_deref()
                != Some(native.binding.extraction_id.as_str())
        {
            return Err(
                "exact frozen native transfer+FDT noise reference source/normalization required"
                    .into(),
            );
        }
        Some((native, plan))
    } else {
        None
    };
    let composition: Value = serde_json::from_slice(&fs::read(&args[1])?)?;
    if composition["numerical_composition_accepted"] != true
        || composition["producer"]["controls"]["plan_identity"]
            != reduction["controls"]["plan_identity"]
    {
        return Err("actual accepted HB composition bound to this model required".into());
    }
    let amp = AmplifierCircuit::ihp_emitter_degenerated(&IhpRecipe::default(), 1.16, 1.4, 100.)?;
    let (mut network, map) = amp.network.with_added_nodes(1)?;
    let load = amp.network.node_count;
    for port in [2, load] {
        network.elements.push(Element::Resistor {
            positive: Some(port),
            negative: None,
            ohms: 50.,
        });
    }
    if serde_json::to_value(&network)? != composition["network"] {
        return Err("unchanged actual transistor/network binding differs".into());
    }
    let n = network.dimension() + model.states;
    let mut dc = map.extend(&amp.dc_source, &[0.])?;
    dc.resize(n, 0.);
    let mut state_scales = map.extend(&amp.state_scales, &[1.])?;
    state_scales.resize(n, 1e-8);
    let mut equation_scales = map.extend(&amp.equation_scales, &[0.001])?;
    equation_scales.resize(n, 1e4);
    let binding: Binding = serde_json::from_value(composition["binding"].clone())?;
    let coupled = CoupledModel::new_with_limits(
        network.clone(),
        model.clone(),
        vec![
            TerminalPair {
                positive: 5,
                negative: None,
            },
            TerminalPair {
                positive: load,
                negative: None,
            },
        ],
        binding,
        &[0., 2e9, 14e9],
        resource_limits,
    )?;
    let scaled = ScaledModel {
        model: coupled,
        state_scales: state_scales.clone(),
        equation_scales,
    };
    let previous: linear::OperatingPoint =
        serde_json::from_value(composition["dc_operating_point"].clone())?;
    let options = NewtonOptions {
        absolute_tolerance: 1e-9,
        relative_tolerance: 1e-10,
        max_iterations: 100,
        ..Default::default()
    };
    let point = linear::operating_point(
        &scaled,
        &scaled.scale_source(&dc)?,
        &previous.state,
        &options,
    )?;
    let physical: Vec<_> = point
        .state
        .iter()
        .zip(&state_scales)
        .map(|(v, s)| v * s)
        .collect();
    let inner = NetworkNoise::new(&network, 300.)?;
    let inner_count = inner.channel_names().len();
    let default_refuses = scaled.model.noise(&inner, 300.).is_err();
    let old128_refuses = scaled
        .model
        .noise_with_channel_limit(&inner, 300., 128)
        .is_err();
    let noise = scaled.model.noise_with_channel_limit(
        &inner,
        300.,
        resource_limits.maximum_noise_channels,
    )?;
    let count = noise.channel_names().len();
    let legacy_prepared_refuses =
        linear::PreparedLinearSession::new(&scaled, &point, &options).is_err();
    let maximum_linear_states = if resource_limits.maximum_passive_states > 128 {
        256
    } else {
        128
    };
    let mut prepared = linear::PreparedLinearSession::with_backend_and_state_limit(
        &scaled,
        &point,
        &options,
        linear::LinearBackend::Dense,
        maximum_linear_states,
    )?;
    let matrices = derivatives::dense_jacobians(&scaled, &point.state, options.difference_step)?;
    let frequencies = if let Some((native, plan)) = &native_reference {
        let direct_diagnostic = native.samples.len() == 8;
        if direct_diagnostic
            && plan["identity"] != "native-Y-transfer-and-terminal-FDT-at-IHP-DC-bias-direct8-01"
        {
            return Err(
                "eight direct frequencies require their separate frozen diagnostic plan".into(),
            );
        }
        let mut values = if direct_diagnostic {
            vec![1e8]
        } else {
            vec![1e8, 14.01e9]
        };
        for h in 1..=7 {
            let offsets = if direct_diagnostic {
                vec![0.]
            } else {
                vec![-7e6, -3e6, -1e6, 0., 1e6, 3e6, 7e6]
            };
            for offset in offsets {
                values.push(2e9 * h as f64 + offset);
            }
        }
        values.sort_by(f64::total_cmp);
        values.dedup();
        if values.len() != native.samples.len()
            || values
                .iter()
                .zip(&native.samples)
                .any(|(f, s)| !representation_equal(*f, s.frequency_hz))
        {
            return Err(
                "all exact51 frozen native RFsamples required; no frequency interpolation".into(),
            );
        }
        values
    } else {
        vec![1e8, 2e9, 4e9, 6e9, 8e9, 10e9, 12e9, 14e9]
    };
    let mut rows = Vec::new();
    let mut accepted = true;
    for frequency in frequencies {
        let covariance = noise.stationary_covariance(frequency)?;
        let injection = noise.coupling(0., &physical, frequency)?;
        let negative_covariance = noise.stationary_covariance(-frequency)?;
        let negative_injection = noise.coupling(0., &physical, -frequency)?;
        let mut conjugacy = 0_f64;
        for (a, b) in covariance
            .iter()
            .zip(&negative_covariance)
            .chain(injection.iter().zip(&negative_injection))
        {
            for (a, b) in a.iter().zip(b) {
                let scale = a.norm().max(b.norm());
                if scale > 0. {
                    conjugacy = conjugacy.max((*b - a.conj()).norm() / scale);
                }
            }
        }
        let mut transfer = vec![C::default(); count];
        for (j, value) in transfer.iter_mut().enumerate() {
            let drive: Vec<_> = injection
                .iter()
                .zip(&scaled.equation_scales)
                .map(|(row, s)| row[j] / s)
                .collect();
            *value = prepared.response(frequency, &drive)?[load] * state_scales[load];
        }
        let total = quadratic(&transfer, &covariance, 0);
        let passive = quadratic(&transfer, &covariance, inner_count);
        let transistor_and_other_inner = quadratic_range(&transfer, &covariance, 0, inner_count);
        let mut port_transfer = Vec::new();
        for port in [5, load] {
            let mut drive = vec![C::default(); n];
            drive[port] = C::new(1. / scaled.equation_scales[port], 0.);
            port_transfer.push(prepared.response(frequency, &drive)?[load] * state_scales[load]);
        }
        let y = model.admittance_with_limits(frequency, &resource_limits)?;
        let mut norton = C::default();
        for i in 0..2 {
            for j in 0..2 {
                let csd = 1.380649e-23 * 300. * (y[i * 2 + j] + y[j * 2 + i].conj());
                norton += port_transfer[i] * csd * port_transfer[j].conj();
            }
        }
        let fdt = (passive - norton).norm() / norton.norm();
        let mut valid = total.re > 0.
            && passive.re > 0.
            && total.im.abs() <= 1e-12 * total.re
            && fdt <= 1e-7
            && conjugacy <= 1e-12;
        let native_audit = if let Some((native, plan)) = &native_reference {
            let sample = native
                .samples
                .iter()
                .find(|row| representation_equal(row.frequency_hz, frequency))
                .ok_or("native frequency")?;
            let native_y = sample
                .admittance_s
                .iter()
                .copied()
                .map(C::from)
                .collect::<Vec<_>>();
            let csd = terminal_thermal_csd(&native_y, 300.)?;
            let omega = std::f64::consts::TAU * frequency;
            let mut a = DMatrix::from_fn(n, n, |i, j| {
                C::new(matrices.current[(i, j)], omega * matrices.charge[(i, j)])
            });
            for (i, &port_i) in [5, load].iter().enumerate() {
                for (j, &port_j) in [5, load].iter().enumerate() {
                    a[(port_i, port_j)] += (native_y[i * 2 + j] - y[i * 2 + j])
                        * state_scales[port_j]
                        / scaled.equation_scales[port_i];
                }
            }
            let lu = a.clone().lu();
            let mut maximum_residual = 0_f64;
            let mut solve = |drive: Vec<C>| -> Result<C, Box<dyn std::error::Error>> {
                let rhs = DVector::from_vec(drive);
                let response = lu.solve(&rhs).ok_or("native correctedAC matrix singular")?;
                let residual = (&a * &response - &rhs).norm() / rhs.norm().max(f64::MIN_POSITIVE);
                maximum_residual = maximum_residual.max(residual);
                if !residual.is_finite()
                    || response
                        .iter()
                        .any(|z| !z.re.is_finite() || !z.im.is_finite())
                {
                    return Err("native correctedAC nonfinite".into());
                }
                Ok(response[load] * state_scales[load])
            };
            let mut native_inner_transfer = Vec::new();
            for j in 0..inner_count {
                native_inner_transfer.push(solve(
                    injection
                        .iter()
                        .zip(&scaled.equation_scales)
                        .map(|(row, s)| row[j] / s)
                        .collect(),
                )?);
            }
            let native_inner = quadratic(&native_inner_transfer, &covariance, 0);
            let mut native_ports = Vec::new();
            for port in [5, load] {
                let mut drive = vec![C::default(); n];
                drive[port] = C::new(1. / scaled.equation_scales[port], 0.);
                native_ports.push(solve(drive)?);
            }
            let terminal = csd
                .covariance_a2_hz
                .iter()
                .map(|row| row.iter().copied().map(C::from).collect::<Vec<_>>())
                .collect::<Vec<_>>();
            let native_passive = quadratic(&native_ports, &terminal, 0);
            let native_total = native_inner + native_passive;
            let floor = plan["noise_floor_v2_hz"]
                .as_f64()
                .ok_or("explicit thermal/solver noise floor")?;
            if !floor.is_finite()
                || floor <= 0.
                || !representation_equal(floor, 2. * 1.380649e-23 * 300. * 50. * 1e-20)
            {
                return Err("frozen physically derived noise floor differs".into());
            }
            let scale = passive.re.abs().max(native_passive.re.abs()).max(floor);
            let difference = passive - native_passive;
            let relative = difference.re.abs() / scale;
            if [native_inner, native_passive, native_total, difference]
                .iter()
                .any(|z| !z.re.is_finite() || !z.im.is_finite())
                || !relative.is_finite()
            {
                return Err("native stationary noise output is nonfinite".into());
            }
            let native_valid = csd.positive_semidefinite
                && passive.re >= -floor
                && native_passive.re >= -floor
                && relative <= 0.03
                && maximum_residual <= 1e-10;
            valid &= native_valid;
            json!({"native_run_id":native.provenance.native_run_id,"nativeY_replaces_transfer":true,"nativeY_replaces_covariance":true,
                "native_admittance_s":sample.admittance_s,"native_terminal_CSD":csd,
                "model_admittance_s":y.iter().copied().map(metaclaw_circuit::hb::Fourier::from).collect::<Vec<_>>(),
                "native_port_injection_to_output_v_per_a":native_ports.iter().copied().map(metaclaw_circuit::hb::Fourier::from).collect::<Vec<_>>(),
                "model_port_injection_to_output_v_per_a":port_transfer.iter().copied().map(metaclaw_circuit::hb::Fourier::from).collect::<Vec<_>>(),
                "native_passive_output_two_sided_v2_hz":{"re":native_passive.re,"im":native_passive.im},
                "native_transistor_and_other_inner_output_two_sided_v2_hz":{"re":native_inner.re,"im":native_inner.im},
                "native_total_output_two_sided_v2_hz":{"re":native_total.re,"im":native_total.im},
                "model_minus_native_passive_output_two_sided_v2_hz":{"re":difference.re,"im":difference.im},
                "passive_EM_relative_error":relative,"normalization_v2_hz":scale,"floor_v2_hz":floor,
                "floor_dominated":passive.re.abs().max(native_passive.re.abs())<floor,
                "near_zero_native":native_passive.re.abs()<10.*floor,
                "maximum_native_corrected_AC_relative_residual":maximum_residual,"accepted":native_valid})
        } else {
            Value::Null
        };
        accepted &= valid;
        rows.push(json!({"frequency_hz":frequency,"total_output_two_sided_v2_hz":total.re,"passive_em_output_two_sided_v2_hz":passive.re,
            "model_transistor_and_other_inner_output_two_sided_v2_hz":transistor_and_other_inner.re,"native_frequency_only_reference":native_audit,
            "independent_terminal_norton_output_two_sided_v2_hz":norton.re,"passive_fullstate_vs_terminal_fdt_relative":fdt,
            "negative_frequency_conjugacy_relative":conjugacy,"accepted":valid}));
    }
    let path = PathBuf::from(&args[2]);
    if path.exists() {
        return Err("new output required".into());
    }
    fs::write(
        path,
        serde_json::to_vec_pretty(
            &json!({"schema":"metaclaw.coax-actual-IHP-stationary-correlated-noise/1",
        "numerical_checks_accepted":accepted,"physical_qualified":false,"noise_semantics_id":NOISE_SEMANTICS_ID,"inner_channels":inner_count,"all_channels":count,
        "default64_refused":default_refuses,"old128_refused":old128_refuses,"legacy128_linear_refused":legacy_prepared_refuses,"explicit_linear_state_limit":maximum_linear_states,"explicit_channel_limit":resource_limits.maximum_noise_channels,"explicit_resource_limits":resource_limits,"passive_equilibrium_temperature_k":300.,
        "full_covariance_and_port_state_cross_terms_retained":true,"rows":rows,
        "nativeY_transfer_and_Norton_reference_checked":native_reference.is_some(),
        "native_frequency_plan_identity":native_reference.as_ref().map(|v|&v.1["identity"]),
        "finiteband_time_domain_refused":scaled.admit_time_domain().is_err(),
        "limitation":"Physical admission remains pending native field/loss and independent mesh gates. Stationary DC-bias noise only; no periodic-noise, noise-folding or phase-noise qualification inferred."}),
        )?,
    )?;
    println!(
        "actual IHP+coax stationary noise accepted {accepted}, {count}channels ({inner_count}inner), default64 refused {default_refuses}"
    );
    if !accepted {
        return Err("frozen FDT/conjugacy/stationary-noise gates failed; report retained".into());
    }
    Ok(())
}
