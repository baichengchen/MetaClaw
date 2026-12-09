//! JSON adapters for post-processing, without granting new solver qualification.
use super::{Complex64 as C, Network, NetworkError, PlaneShift, PortLine, Result, WaveConvention};
use nalgebra::DMatrix;
use serde_json::{Value, json};

fn error(message: &str) -> NetworkError {
    NetworkError(message.into())
}

pub fn number(value: &Value, name: &str) -> Result<f64> {
    value
        .as_f64()
        .filter(|v| v.is_finite())
        .ok_or_else(|| error(&format!("{name} must be finite")))
}

pub fn complex(value: &Value) -> Result<C> {
    if value.is_number() {
        return Ok(C::new(number(value, "complex real part")?, 0.));
    }
    if value
        .as_object()
        .is_some_and(|v| v.len() == 2 && v.contains_key("re") && v.contains_key("im"))
    {
        return Ok(C::new(
            number(&value["re"], "complex real part")?,
            number(&value["im"], "complex imaginary part")?,
        ));
    }
    Err(error(
        "A complex value must be a finite number or an object with re and im",
    ))
}

fn array<'a>(value: &'a Value, name: &str) -> Result<&'a Vec<Value>> {
    value
        .as_array()
        .ok_or_else(|| error(&format!("{name} must be an array")))
}

fn complex_array(value: &Value) -> Result<Vec<C>> {
    array(value, "complex values")?
        .iter()
        .map(complex)
        .collect()
}

fn frequency_array(value: &Value) -> Result<Vec<f64>> {
    array(value, "frequencies_hz")?
        .iter()
        .map(|v| number(v, "frequency"))
        .collect()
}

fn convention(value: &Value) -> Result<WaveConvention> {
    match value.as_str() {
        Some("power-rms:+jwt" | "power") => Ok(WaveConvention::Power),
        Some("pseudo-rms:+jwt" | "pseudo") => Ok(WaveConvention::Pseudo),
        _ => Err(error(
            "Declare wave_convention as power-rms:+jwt or pseudo-rms:+jwt",
        )),
    }
}

fn convention_name(value: WaveConvention) -> &'static str {
    match value {
        WaveConvention::Power => "power-rms:+jwt",
        WaveConvention::Pseudo => "pseudo-rms:+jwt",
    }
}

pub fn complex_json(value: C) -> Value {
    json!({"re":value.re,"im":value.im})
}

fn matrix_json(matrix: &DMatrix<C>) -> Value {
    Value::Array(
        (0..matrix.nrows())
            .map(|row| {
                Value::Array(
                    (0..matrix.ncols())
                        .map(|column| complex_json(matrix[(row, column)]))
                        .collect(),
                )
            })
            .collect(),
    )
}

/// Accept the layout worker envelope, a direct layout dataset, or this adapter's output.
pub fn from_json(input: &Value) -> Result<Network> {
    let dataset = if input["schema"] == "metaclaw.layout-em-result/1" {
        &input["dataset"]
    } else {
        input
    };
    if !matches!(
        dataset["schema"].as_str(),
        Some(
            "metahz.layout-em-dataset/2"
                | "metahz.layout-em-dataset/3"
                | "metahz.network-postprocess/1"
        )
    ) {
        return Err(error("Unsupported network JSON schema"));
    }
    let references = if dataset.get("reference_impedances").is_some() {
        &dataset["reference_impedances"]
    } else {
        &dataset["reference_ohms"]
    };
    let reference_impedances = complex_array(references)?;
    let ports = reference_impedances.len();
    if ports == 0 || ports > 256 {
        return Err(error("Network JSON requires between 1 and 256 ports"));
    }
    if let Some(declared) = dataset.get("ports")
        && declared.as_u64() != Some(ports as u64)
    {
        return Err(error("Declared port count differs from reference count"));
    }
    let frequencies_hz = frequency_array(&dataset["frequencies_hz"])?;
    let wave = convention(&dataset["wave_convention"])?;
    let s = array(&dataset["s"], "s")?
        .iter()
        .map(|point| {
            let rows = array(point, "S matrix")?;
            if rows.len() != ports {
                return Err(error("S matrix row count differs from port count"));
            }
            let mut entries = Vec::with_capacity(ports * ports);
            for row in rows {
                let values = array(row, "S matrix row")?;
                if values.len() != ports {
                    return Err(error("S matrix column count differs from port count"));
                }
                entries.extend(values.iter().map(complex).collect::<Result<Vec<_>>>()?);
            }
            Ok(DMatrix::from_row_slice(ports, ports, &entries))
        })
        .collect::<Result<Vec<_>>>()?;
    let network = Network {
        ports,
        frequencies_hz,
        reference_impedances,
        convention: wave,
        s,
    };
    network.validate()?;
    Ok(network)
}

/// Keep qualification as source provenance; algebra never upgrades its authority.
pub fn provenance(input: &Value, source_path: &str) -> Value {
    let dataset = input.get("dataset").unwrap_or(input);
    json!({"source_path":source_path,"source_schema":input.get("schema"),
        "dataset_schema":dataset.get("schema"),"source_engine":dataset.get("engine"),
        "source_physical_qualified":dataset.get("physical_qualified"),
        "source_circuit_export_ready":dataset.get("circuit_export_ready"),
        "source_operator_id":dataset.get("operator_id"),
        "source_port_names":dataset.get("port_names"),
        "source_reference_layer_ids":dataset.get("reference_layer_ids"),
        "source_mixed_mode_order":dataset.get("mixed_mode_order"),
        "source_provenance":dataset.get("provenance"),
        "source_operations":dataset.get("operations"),
        "note":"Post-processing preserves source evidence and does not qualify a solver result."})
}

/// Track mode labels through successive transforms. Differential outputs come
/// first, followed by common outputs, then untouched ports in their old order.
pub fn mixed_mode_order(
    ports: usize,
    inherited: Option<&Value>,
    operations: &Value,
) -> Result<Option<Value>> {
    let mut changed = inherited.is_some_and(|value| !value.is_null());
    let mut order = if let Some(value) = inherited.filter(|value| !value.is_null()) {
        let rows = array(value, "mixed_mode_order")?;
        if rows.len() != ports {
            return Err(error(
                "Mixed-mode order differs from the network port count",
            ));
        }
        rows.clone()
    } else {
        (0..ports)
            .map(|p| json!({"mode":"single_ended","source_port":p}))
            .collect()
    };
    for operation in array(operations, "operations")? {
        if operation["kind"] != "mixed_mode" {
            continue;
        }
        changed = true;
        let mut used = vec![false; ports];
        let mut differential = Vec::new();
        let mut common = Vec::new();
        for pair in array(&operation["pairs"], "pairs")? {
            let pair = array(pair, "port pair")?;
            if pair.len() != 2 {
                return Err(error("A mixed-mode pair contains exactly two port indices"));
            }
            let (p, n) = (port(&pair[0])?, port(&pair[1])?);
            if p >= ports || n >= ports || p == n || used[p] || used[n] {
                return Err(error("Mixed-mode pairs must be distinct and disjoint"));
            }
            used[p] = true;
            used[n] = true;
            differential
                .push(json!({"mode":"differential","positive":order[p],"negative":order[n]}));
            common.push(json!({"mode":"common","positive":order[p],"negative":order[n]}));
        }
        differential.extend(common);
        differential.extend(
            order
                .iter()
                .enumerate()
                .filter(|(p, _)| !used[*p])
                .map(|(_, label)| label.clone()),
        );
        order = differential;
    }
    Ok(changed.then_some(Value::Array(order)))
}

pub fn to_json(
    network: &Network,
    provenance: Value,
    operations: Value,
    representation: &str,
) -> Result<Value> {
    network.validate()?;
    let mode_order = mixed_mode_order(
        network.ports,
        provenance.get("source_mixed_mode_order"),
        &operations,
    )?;
    let mut output = json!({"schema":"metahz.network-postprocess/1","ports":network.ports,
        "frequencies_hz":network.frequencies_hz,"reference_impedances":network.reference_impedances.iter().copied().map(complex_json).collect::<Vec<_>>(),
        "wave_convention":convention_name(network.convention),"phasor_convention":"exp(+j omega t)",
        "s":network.s.iter().map(matrix_json).collect::<Vec<_>>(),
        "diagnostic_reference":"real 50 ohm power waves",
        "operations":operations,"provenance":provenance,"physical_qualified":false,"new_solver_execution":false});
    if let Some(order) = mode_order {
        output["mixed_mode_order"] = order;
    }
    match network.diagnostics(1e-10) {
        Ok(diagnostics) => {
            output["diagnostics"] = Value::Array(diagnostics.into_iter().map(|d| json!({"max_singular_value":d.max_singular_value,"passive":d.passive,"max_reciprocity_error":d.max_reciprocity_error,"reciprocal":d.reciprocal})).collect());
        }
        Err(error) => {
            output["diagnostics"] = Value::Null;
            output["diagnostics_error"] = json!(error.to_string());
        }
    }
    match representation {
        "s" => {}
        "z" => {
            output["z_ohm"] = Value::Array(network.impedances()?.iter().map(matrix_json).collect())
        }
        "y" => {
            output["y_siemens"] =
                Value::Array(network.admittances()?.iter().map(matrix_json).collect())
        }
        _ => return Err(error("Output representation must be s, z or y")),
    }
    Ok(output)
}

fn only_keys(value: &Value, allowed: &[&str]) -> Result<()> {
    let object = value
        .as_object()
        .ok_or_else(|| error("Operation must be an object"))?;
    if let Some(key) = object.keys().find(|key| !allowed.contains(&key.as_str())) {
        return Err(error(&format!("Unsupported operation field {key}")));
    }
    Ok(())
}

fn port(value: &Value) -> Result<usize> {
    value
        .as_u64()
        .and_then(|v| usize::try_from(v).ok())
        .ok_or_else(|| error("Port index must be a nonnegative integer"))
}

/// Operations execute in the declared order; all port indices are zero based.
pub fn apply_operations(input: &Network, operations: &Value) -> Result<Network> {
    input.validate()?;
    let mut output = input.clone();
    for operation in array(operations, "operations")? {
        let kind = operation["kind"]
            .as_str()
            .ok_or_else(|| error("Operation kind is required"))?;
        match kind {
            "renormalize" => {
                only_keys(
                    operation,
                    &["kind", "reference_impedances", "wave_convention"],
                )?;
                let wave = operation
                    .get("wave_convention")
                    .map(convention)
                    .transpose()?
                    .unwrap_or(output.convention);
                output = output
                    .renormalize(&complex_array(&operation["reference_impedances"])?, wave)?;
            }
            "embed" | "deembed" => {
                only_keys(
                    operation,
                    &["kind", "port", "length_m", "gamma_per_m", "zc_ohm"],
                )?;
                let line = PortLine {
                    port: port(&operation["port"])?,
                    length_m: number(&operation["length_m"], "line length")?,
                    gamma_per_m: complex_array(&operation["gamma_per_m"])?,
                    zc_ohm: complex_array(&operation["zc_ohm"])?,
                };
                output = output.shift_reference_planes(
                    &[line],
                    if kind == "embed" {
                        PlaneShift::Embed
                    } else {
                        PlaneShift::Deembed
                    },
                )?;
            }
            "embed_delay" | "deembed_delay" => {
                only_keys(operation, &["kind", "port", "delay_s", "zc_ohm"])?;
                let index = port(&operation["port"])?;
                let delay = number(&operation["delay_s"], "delay_s")?;
                if delay < 0. {
                    return Err(error("Ideal delay must be nonnegative"));
                }
                let reference = *output
                    .reference_impedances
                    .get(index)
                    .ok_or_else(|| error("Delay port is out of range"))?;
                let zc = operation
                    .get("zc_ohm")
                    .map(complex)
                    .transpose()?
                    .unwrap_or(reference);
                let line = PortLine::ideal_delay(index, delay, &output.frequencies_hz, zc)?;
                output = output.shift_reference_planes(
                    &[line],
                    if kind == "embed_delay" {
                        PlaneShift::Embed
                    } else {
                        PlaneShift::Deembed
                    },
                )?;
            }
            "mixed_mode" => {
                only_keys(
                    operation,
                    &["kind", "pairs", "reference_impedances", "wave_convention"],
                )?;
                let pairs = array(&operation["pairs"], "pairs")?
                    .iter()
                    .map(|pair| {
                        let pair = array(pair, "port pair")?;
                        if pair.len() != 2 {
                            return Err(error(
                                "A mixed-mode pair contains exactly two port indices",
                            ));
                        }
                        Ok((port(&pair[0])?, port(&pair[1])?))
                    })
                    .collect::<Result<Vec<_>>>()?;
                let wave = operation
                    .get("wave_convention")
                    .map(convention)
                    .transpose()?
                    .unwrap_or(output.convention);
                output = output.mixed_mode(
                    &pairs,
                    &complex_array(&operation["reference_impedances"])?,
                    wave,
                )?;
            }
            _ => return Err(error(&format!("Unsupported network operation {kind}"))),
        }
    }
    Ok(output)
}

fn complex_rows(value: &Value) -> Result<Vec<Vec<C>>> {
    array(value, "frequency rows")?
        .iter()
        .map(complex_array)
        .collect()
}

fn required_text(value: &Value, key: &str) -> Result<String> {
    value[key]
        .as_str()
        .filter(|v| !v.trim().is_empty())
        .map(str::to_owned)
        .ok_or_else(|| error(&format!("Source metadata requires {key}")))
}

fn strings(value: &Value, name: &str) -> Result<Vec<String>> {
    array(value, name)?
        .iter()
        .map(|v| {
            v.as_str()
                .map(str::to_owned)
                .ok_or_else(|| error(&format!("{name} must contain strings")))
        })
        .collect()
}

/// Independent stored-response request; no inferred operator identity or initial state.
pub fn reweight_json(request: &Value) -> Result<Value> {
    use super::sources::{ExcitationResponse, OperatorMetadata, reweight};
    only_keys(request, &["responses", "coefficients"])?;
    let responses = array(&request["responses"], "responses")?
        .iter()
        .map(|entry| {
            only_keys(
                entry,
                &[
                    "metadata",
                    "excited_port",
                    "incident",
                    "reflected",
                    "observables",
                ],
            )?;
            let m = &entry["metadata"];
            only_keys(
                m,
                &[
                    "operator_id",
                    "geometry_id",
                    "material_id",
                    "grid_id",
                    "time_id",
                    "boundary_id",
                    "solver_id",
                    "source_normalization",
                    "port_ids",
                    "frequencies_hz",
                    "reference_impedances",
                    "wave_convention",
                    "observable_ids",
                    "observable_normalization",
                    "zero_initial_state",
                ],
            )?;
            let metadata = OperatorMetadata {
                operator_id: required_text(m, "operator_id")?,
                geometry_id: required_text(m, "geometry_id")?,
                material_id: required_text(m, "material_id")?,
                grid_id: required_text(m, "grid_id")?,
                time_id: required_text(m, "time_id")?,
                boundary_id: required_text(m, "boundary_id")?,
                solver_id: required_text(m, "solver_id")?,
                source_normalization: required_text(m, "source_normalization")?,
                port_ids: strings(&m["port_ids"], "port_ids")?,
                frequencies_hz: frequency_array(&m["frequencies_hz"])?,
                reference_impedances: complex_array(&m["reference_impedances"])?,
                convention: convention(&m["wave_convention"])?,
                observable_ids: strings(&m["observable_ids"], "observable_ids")?,
                observable_normalization: m["observable_normalization"]
                    .as_str()
                    .ok_or_else(|| error("Source metadata requires observable_normalization"))?
                    .into(),
                zero_initial_state: m["zero_initial_state"]
                    .as_bool()
                    .ok_or_else(|| error("Source metadata requires zero_initial_state"))?,
            };
            Ok(ExcitationResponse {
                metadata,
                excited_port: port(&entry["excited_port"])?,
                incident: complex_rows(&entry["incident"])?,
                reflected: complex_rows(&entry["reflected"])?,
                observables: entry
                    .get("observables")
                    .filter(|v| !v.is_null())
                    .map(complex_rows)
                    .transpose()?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let output = reweight(&responses, &complex_array(&request["coefficients"])?)?;
    let rows = |rows: Vec<Vec<C>>| {
        Value::Array(
            rows.into_iter()
                .map(|row| Value::Array(row.into_iter().map(complex_json).collect()))
                .collect(),
        )
    };
    let active = output
        .active_reflection
        .into_iter()
        .map(|row| {
            row.into_iter()
                .map(|value| value.map(complex_json).unwrap_or(Value::Null))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let contributions = output
        .active_s_contributions
        .into_iter()
        .map(|row| {
            row.into_iter()
                .map(|value| value.map(|v| v.into_iter().map(complex_json).collect::<Vec<_>>()))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    Ok(
        json!({"schema":"metahz.network-source-reweight/1","metadata":request["responses"][0]["metadata"],"coefficients":request["coefficients"],"incident":rows(output.incident),"reflected":rows(output.reflected),"observables":output.observables.map(rows),"active_reflection":active,"active_s_contributions":contributions,"accepted_power_by_port":output.accepted_power_by_port,"total_accepted_power":output.total_accepted_power,"physical_qualified":false,"new_solver_execution":false}),
    )
}

/// The CLI also binds the saved basis to its input network, rather than silently
/// accepting source responses from a different file with compatible dimensions.
pub fn reweight_for_network_json(network: &Network, request: &Value) -> Result<Value> {
    network.validate()?;
    for entry in array(&request["responses"], "responses")? {
        let metadata = &entry["metadata"];
        if frequency_array(&metadata["frequencies_hz"])? != network.frequencies_hz
            || complex_array(&metadata["reference_impedances"])? != network.reference_impedances
            || convention(&metadata["wave_convention"])? != network.convention
        {
            return Err(error(
                "Stored source responses differ from the input network frequencies, references or convention",
            ));
        }
        let incident = complex_rows(&entry["incident"])?;
        let reflected = complex_rows(&entry["reflected"])?;
        if incident.len() != network.s.len() || reflected.len() != network.s.len() {
            return Err(error(
                "Stored source responses differ from the input frequency count",
            ));
        }
        for (f, s) in network.s.iter().enumerate() {
            if incident[f].len() != network.ports || reflected[f].len() != network.ports {
                return Err(error(
                    "Stored source responses differ from the input port count",
                ));
            }
            for p in 0..network.ports {
                let expected = (0..network.ports)
                    .map(|q| s[(p, q)] * incident[f][q])
                    .sum::<C>();
                let scale = (0..network.ports)
                    .map(|q| (s[(p, q)] * incident[f][q]).norm())
                    .sum::<f64>()
                    .max(reflected[f][p].norm())
                    .max(f64::MIN_POSITIVE);
                let difference = (expected - reflected[f][p]).norm();
                if !super::finite(expected) || !scale.is_finite() || !difference.is_finite() {
                    return Err(error(
                        "Stored source comparison overflowed the finite numeric range",
                    ));
                }
                if difference > 1e-10 * scale {
                    return Err(error(
                        "Stored source responses do not reproduce the input network within relative error 1e-10",
                    ));
                }
            }
        }
    }
    reweight_json(request)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dataset() -> Value {
        json!({"schema":"metahz.layout-em-dataset/2","reference_ohms":[50.,75.],"frequencies_hz":[1e9],"wave_convention":"power-rms:+jwt","s":[[[{"re":0.1,"im":0.2},{"re":0.3,"im":0.1}],[{"re":0.3,"im":0.1},{"re":-0.1,"im":0.}]]]})
    }

    #[test]
    fn json_layout_and_envelope_round_trip() {
        for schema in ["metahz.layout-em-dataset/2", "metahz.layout-em-dataset/3"] {
            let mut value = dataset();
            value["schema"] = json!(schema);
            let network =
                from_json(&json!({"schema":"metaclaw.layout-em-result/1","dataset":value}))
                    .unwrap();
            let output = to_json(&network, json!({}), json!([]), "s").unwrap();
            let restored = from_json(&output).unwrap();
            assert_eq!(network.s, restored.s);
            assert_eq!(network.reference_impedances, restored.reference_impedances);
            assert_eq!(output["physical_qualified"], false);
        }
    }

    #[test]
    fn refuses_incomplete_or_unknown_json() {
        let mut value = dataset();
        value["wave_convention"] = json!("unknown");
        assert!(from_json(&value).is_err());
        let network = from_json(&dataset()).unwrap();
        assert!(
            apply_operations(
                &network,
                &json!([{"kind":"renormalize","reference_impedances":[50,50],"typo":true}])
            )
            .is_err()
        );
        assert!(
            apply_operations(
                &network,
                &json!([{"kind":"embed_delay","port":3,"delay_s":1e-9}])
            )
            .is_err()
        );
        let mut value = dataset();
        value["s"][0][0] = json!([]);
        assert!(from_json(&value).is_err());
    }

    #[test]
    fn json_operations_chain_returns_to_input() {
        let network = from_json(&dataset()).unwrap();
        let result = apply_operations(
            &network,
            &json!([
                {"kind":"renormalize","reference_impedances":[{"re":43,"im":11},{"re":81,"im":-9}]},
                {"kind":"renormalize","reference_impedances":[50,75]},
                {"kind":"embed_delay","port":0,"delay_s":1e-10},
                {"kind":"deembed_delay","port":0,"delay_s":1e-10}
            ]),
        )
        .unwrap();
        assert!((&network.s[0] - &result.s[0]).norm() < 1e-10);
    }

    #[test]
    fn stored_source_json_requires_matching_input_network() {
        let network = from_json(&dataset()).unwrap();
        let metadata = json!({"operator_id":"operator-1","geometry_id":"geometry-1","material_id":"material-1","grid_id":"grid-1","time_id":"time-1","boundary_id":"boundary-1","solver_id":"harp-1","source_normalization":"unit incident","port_ids":["p0","p1"],"frequencies_hz":[1e9],"reference_impedances":[50,75],"wave_convention":"power-rms:+jwt","observable_ids":[],"observable_normalization":"","zero_initial_state":true});
        let mut request = json!({"coefficients":[1,0],"responses":[
            {"metadata":metadata,"excited_port":0,"incident":[[1,0]],"reflected":[[complex_json(network.s[0][(0,0)]),complex_json(network.s[0][(1,0)])]]},
            {"metadata":metadata,"excited_port":1,"incident":[[0,1]],"reflected":[[complex_json(network.s[0][(0,1)]),complex_json(network.s[0][(1,1)])]]}
        ]});
        let weighted = reweight_for_network_json(&network, &request).unwrap();
        assert_eq!(weighted["schema"], "metahz.network-source-reweight/1");
        let expected = 1. - network.s[0][(0, 0)].norm_sqr() - network.s[0][(1, 0)].norm_sqr();
        assert!((weighted["total_accepted_power"][0].as_f64().unwrap() - expected).abs() < 1e-12);
        request["responses"][0]["reflected"][0][0] = json!(0.9);
        assert!(reweight_for_network_json(&network, &request).is_err());
        request["responses"][0]["metadata"]["unrecognized_physics_id"] = json!("different");
        assert!(reweight_json(&request).is_err());
    }

    #[test]
    fn source_binding_refuses_overflow_even_with_zero_coefficients() {
        let mut network = from_json(&dataset()).unwrap();
        network.s[0] = DMatrix::from_element(2, 2, C::new(f64::MAX, 0.));
        let metadata = json!({"operator_id":"operator-1","geometry_id":"geometry-1","material_id":"material-1","grid_id":"grid-1","time_id":"time-1","boundary_id":"boundary-1","solver_id":"harp-1","source_normalization":"unit incident","port_ids":["p0","p1"],"frequencies_hz":[1e9],"reference_impedances":[50,75],"wave_convention":"power-rms:+jwt","observable_ids":[],"observable_normalization":"","zero_initial_state":true});
        let request = json!({"coefficients":[0,0],"responses":[
            {"metadata":metadata,"excited_port":0,"incident":[[1,1]],"reflected":[[0,0]]},
            {"metadata":metadata,"excited_port":1,"incident":[[1,-1]],"reflected":[[0,0]]}
        ]});
        let error = reweight_for_network_json(&network, &request).unwrap_err();
        assert!(error.to_string().contains("overflowed"));
    }

    #[test]
    fn mode_order_survives_json_reload() {
        let network = from_json(&dataset()).unwrap();
        let operations =
            json!([{"kind":"mixed_mode","pairs":[[0,1]],"reference_impedances":[100,25]}]);
        let transformed = apply_operations(&network, &operations).unwrap();
        let output = to_json(&transformed, json!({}), operations, "s").unwrap();
        assert_eq!(output["mixed_mode_order"][0]["mode"], "differential");
        assert_eq!(output["mixed_mode_order"][1]["mode"], "common");
        let loaded = from_json(&output).unwrap();
        let again = to_json(
            &loaded,
            provenance(&output, "previous.json"),
            json!([]),
            "s",
        )
        .unwrap();
        assert_eq!(output["mixed_mode_order"], again["mixed_mode_order"]);
    }

    #[test]
    fn source_provenance_and_operations_survive_json_reload() {
        let mut source = dataset();
        source["engine"] = json!("harp_fdtd");
        source["operator_id"] = json!("original-operator");
        source["physical_qualified"] = json!(true);
        let network = from_json(&source).unwrap();
        let operations = json!([{
            "kind":"renormalize", "reference_impedances":[50,75]
        }]);
        let output = to_json(
            &apply_operations(&network, &operations).unwrap(),
            provenance(&source, "original.json"),
            operations,
            "s",
        )
        .unwrap();
        let loaded = from_json(&output).unwrap();
        let again = to_json(
            &loaded,
            provenance(&output, "previous.json"),
            json!([]),
            "s",
        )
        .unwrap();
        assert_eq!(
            again["provenance"]["source_provenance"],
            output["provenance"]
        );
        assert_eq!(
            again["provenance"]["source_operations"],
            output["operations"]
        );
        assert_eq!(
            again["provenance"]["source_provenance"]["source_operator_id"],
            "original-operator"
        );
        assert_eq!(
            again["provenance"]["source_provenance"]["source_physical_qualified"],
            true
        );
        assert_eq!(again["physical_qualified"], false);
    }

    #[test]
    fn unavailable_diagnostics_do_not_discard_valid_active_s() {
        let network = Network {
            ports: 1,
            frequencies_hz: vec![1e9],
            reference_impedances: vec![C::new(100., 0.)],
            convention: WaveConvention::Power,
            s: vec![DMatrix::from_element(1, 1, C::new(-3., 0.))],
        };
        let output = to_json(&network, json!({}), json!([]), "s").unwrap();
        assert!(output["diagnostics"].is_null());
        assert!(
            output["diagnostics_error"]
                .as_str()
                .unwrap()
                .contains("condition number")
        );
        assert_eq!(from_json(&output).unwrap().s, network.s);
    }
}
