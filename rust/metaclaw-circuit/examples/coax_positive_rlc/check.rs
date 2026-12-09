//! Read only the fixed three-deck NOINDEX schema. Not a generic native parser.
use super::*;
use std::collections::BTreeMap;

// Public primitive identifiers from official Xyce Release-7.10.0,
// N_DEV_ADMSvbic13_4t.C:8301-8394 (level12 registration:9661-9670).
// N_ANP_NOISE.C:2066-2090 defines their inventory-file spelling.
pub(super) const INTRINSIC_TYPES: [&str; 15] = [
    "white_bi_ei_ibei_shot_noise",
    "flicker_bi_ei_ibei_flicker_noise",
    "white_bx_ei_ibex_shot_noise",
    "flicker_bx_ei_ibex_flicker_noise",
    "white_ci_ei_transport_current_shot_noise",
    "white_bx_bp_ibep_shot_noise",
    "flicker_bx_bp_ibep_flicker_noise",
    "white_c_cx_rcx_thermal_noise",
    "white_cx_ci_rci_thermal_noise",
    "white_b_bx_rbx_thermal_noise",
    "white_bx_bi_rbi_thermal_noise",
    "white_e_ei_re_thermal_noise",
    "white_bp_cx_rbp_thermal_noise",
    "white_bx_si_parasitic_transport_current_shot_noise",
    "white_s_si_rs_thermal_noise",
];

pub(super) fn gates() -> Value {
    json!({
    "all8_exact_finite_rows":true,"nonnegative_each_DNO":true,"positive_total_and_EM_noise":true,
    "DNO_sum_relative_to_ONOISE":1e-10,"intrinsic_primitive_sum_relative_to_Q_DNO":1e-10,
    "all15_intrinsic_primitive_DNO_relative":1e-5,"total_ONOISE_and_INOISE_relative":0.001,
    "complex_gain_relative":1e-5,"EM_two_sided_vs_fixed_k_ratio_times_Rust_relative":1e-5,
    "Rt_DNO_over_raw_ONOISE":1e-6,"each_passive_operator_column_relative":1e-5,
    "each_passive_state_relative":1e-5,"state_floor_sqrt_J":1e-16,
    "original_equation_RHS_relative_residual":1e-10,"fresh_source_DC_absolute_residual":1e-9,
    "native_allstate_DC_readback":"required separately against retained .OP/-r raw output before native qualification",
    "existing_FDT_1e-7_and_physical_3percent":"unchanged, separate"})
}
type TableRow = BTreeMap<String, f64>;
pub(super) fn table(text: &str, required: &BTreeSet<String>) -> Result<Vec<TableRow>> {
    let mut lines = text.lines().filter(|s| !s.trim().is_empty());
    let headers = lines
        .next()
        .ok_or("missing NOINDEX header")?
        .split_whitespace()
        .map(str::to_ascii_uppercase)
        .collect::<Vec<_>>();
    let actual = headers.iter().cloned().collect::<BTreeSet<_>>();
    require(actual.len() == headers.len(), "duplicate NOINDEX column")?;
    let mut expected = required.clone();
    let frequency = if actual.contains("FREQ") {
        "FREQ"
    } else {
        "FREQUENCY"
    };
    expected.insert(frequency.into());
    require(
        actual == expected,
        "fixed deck NOINDEX column roster differs",
    )?;
    let mut rows = Vec::new();
    for line in lines {
        // Some Xyce files terminate with this documented normal-end trailer.
        if line.trim() == "End of Xyce(TM) Simulation" {
            continue;
        }
        let words = line.split_whitespace().collect::<Vec<_>>();
        require(words.len() == headers.len(), "NOINDEX row dimension")?;
        let mut row = BTreeMap::new();
        for (header, value) in headers.iter().zip(words) {
            let v = value.parse::<f64>()?;
            require(v.is_finite(), "nonfinite native table value")?;
            row.insert(header.clone(), v);
        }
        require(
            rows.len() < 8 && row[frequency] == FREQUENCIES[rows.len()],
            "exact ordered eight-frequency native roster required",
        )?;
        rows.push(row);
    }
    require(rows.len() == 8, "all eight native rows required")?;
    Ok(rows)
}
fn complex(row: &TableRow, expression: &str) -> C {
    let tail = &expression[1..];
    C::new(
        row[&format!("{}R{}", &expression[..1], tail).to_ascii_uppercase()],
        row[&format!("{}I{}", &expression[..1], tail).to_ascii_uppercase()],
    )
}
fn relative(actual: C, reference: C, floor: f64) -> Result<f64> {
    require(
        [actual.re, actual.im, reference.re, reference.im]
            .iter()
            .all(|v| v.is_finite()),
        "finite complex comparisons required",
    )?;
    if actual == C::default() && reference == C::default() && floor == 0. {
        return Ok(0.);
    }
    let value = (actual - reference).norm() / reference.norm().max(floor);
    require(value.is_finite(), "unrepresentable comparison refused")?;
    Ok(value)
}
fn passive_columns(rlc: &Rlc) -> BTreeSet<String> {
    let mut result = [
        "VR(P1)", "VI(P1)", "VR(P2)", "VI(P2)", "IR(VP1)", "II(VP1)", "IR(VP2)", "II(VP2)",
    ]
    .map(str::to_string)
    .into_iter()
    .collect::<BTreeSet<_>>();
    for probe in &rlc.states {
        let tail = &probe.expression[1..];
        result.insert(format!("{}R{}", &probe.expression[..1], tail).to_ascii_uppercase());
        result.insert(format!("{}I{}", &probe.expression[..1], tail).to_ascii_uppercase());
    }
    result
}
fn noise_columns(rlc: &Rlc) -> BTreeSet<String> {
    let mut result = ["INOISE", "ONOISE", "VR(LOAD)", "VI(LOAD)"]
        .map(str::to_string)
        .into_iter()
        .collect::<BTreeSet<_>>();
    for name in rlc.noise_roster() {
        result.insert(format!("DNO({name})").to_ascii_uppercase());
    }
    for primitive in INTRINSIC_TYPES {
        result.insert(format!("DNO(XQ:Qnpn13G2,{primitive})").to_ascii_uppercase());
    }
    result
}
pub(super) fn passive_check(rows: &[TableRow], refs: &References, port: usize) -> Result<Value> {
    let mut output = Vec::new();
    let mut passed = true;
    for (row, reference) in rows.iter().zip(&refs.passive) {
        let mut z = vec![C::default(); STATES];
        for probe in &refs.rlc.states {
            z[probe.index] = complex(row, &probe.expression) * probe.scale_sqrt_j_per_si;
        }
        let target = &reference.columns[port];
        let mut state_error = 0_f64;
        for (actual, expected) in z.iter().zip(&target.state) {
            state_error = state_error.max(relative(*actual, C::from(*expected), 1e-16)?);
        }
        let mut y_error = 0_f64;
        for p in 0..2 {
            let current = -complex(row, &format!("I(VP{})", p + 1));
            y_error = y_error.max(relative(
                current,
                C::from(target.entering_current_a[p]),
                0.,
            )?);
            let voltage = complex(row, &format!("V(P{})", p + 1));
            require(
                relative(voltage, C::new(f64::from(p == port), 0.), 1.)? <= 1e-12,
                "native unit-voltage source readback changed",
            )?;
        }
        let residual = reference::residual(&refs.source_model, &z, port, reference.frequency_hz)?;
        let valid = state_error <= 1e-5 && y_error <= 1e-5 && residual <= 1e-10;
        passed &= valid;
        output.push(json!({"frequency_hz":reference.frequency_hz,"maximum_each_state_relative_error":state_error,
            "maximum_operator_column_relative_error":y_error,"original_equation_RHS_relative_residual":residual,"passed":valid}));
    }
    Ok(json!({"passed":passed,"rows":output}))
}
pub(super) fn noise_check(rows: &[TableRow], refs: &References) -> Result<Value> {
    require(
        rows.len() == 8 && refs.noise.len() == 8,
        "complete eight-row noise check required",
    )?;
    let em = refs
        .rlc
        .em_resistors()
        .iter()
        .map(|n| format!("DNO({n})").to_ascii_uppercase())
        .collect::<BTreeSet<_>>();
    let mut output = Vec::new();
    let mut passed = true;
    for (index, (row, reference)) in rows.iter().zip(&refs.noise).enumerate() {
        require(
            reference.frequency_hz == FREQUENCIES[index]
                && row.get("FREQ").or_else(|| row.get("FREQUENCY")) == Some(&FREQUENCIES[index]),
            "exact native/reference noise frequency binding required",
        )?;
        let raw_total = positive(row["ONOISE"])?;
        let raw_input = positive(row["INOISE"])?;
        let all_dno = row
            .iter()
            .filter(|(k, _)| k.starts_with("DNO("))
            .map(|(k, v)| (k.clone(), *v))
            .collect::<BTreeMap<_, _>>();
        let contributions = all_dno
            .iter()
            .filter(|(k, _)| !k.contains(','))
            .map(|(k, v)| (k.clone(), *v))
            .collect::<BTreeMap<_, _>>();
        let primitive_dno = all_dno
            .iter()
            .filter(|(k, _)| k.contains(','))
            .map(|(k, v)| (k.clone(), *v))
            .collect::<BTreeMap<_, _>>();
        require(
            contributions.keys().cloned().collect::<BTreeSet<_>>()
                == refs
                    .rlc
                    .noise_roster()
                    .iter()
                    .map(|n| format!("DNO({n})").to_ascii_uppercase())
                    .collect(),
            "complete nonduplicated216-device DNO roster required",
        )?;
        require(
            all_dno.values().all(|v| v.is_finite() && *v >= 0.),
            "negative/nonfinite native component PSD refused",
        )?;
        let sum = contributions.values().sum::<f64>();
        let native_em = positive(
            contributions
                .iter()
                .filter(|(k, _)| em.contains(*k))
                .map(|(_, v)| *v)
                .sum::<f64>(),
        )?;
        let gain = complex(row, "V(LOAD)");
        let target_gain = C::from(reference.gain);
        let closure = relative(C::new(sum, 0.), C::new(raw_total, 0.), 0.)?;
        let total_error = relative(
            C::new(raw_total, 0.),
            C::new(2. * reference.total_two_sided_v2_hz, 0.),
            0.,
        )?;
        let input_error = relative(
            C::new(raw_input, 0.),
            C::new(
                2. * reference.total_two_sided_v2_hz / target_gain.norm_sqr(),
                0.,
            ),
            0.,
        )?;
        let gain_error = relative(gain, target_gain, 0.)?;
        let em_error = relative(
            C::new(native_em / 2., 0.),
            C::new(K_RATIO * reference.em_two_sided_v2_hz, 0.),
            0.,
        )?;
        let rt_fraction = contributions["DNO(XQ:RT)"] / raw_total;
        require(
            primitive_dno.keys().cloned().collect::<BTreeSet<_>>()
                == INTRINSIC_TYPES
                    .iter()
                    .map(|n| format!("DNO(XQ:Qnpn13G2,{n})").to_ascii_uppercase())
                    .collect()
                && reference
                    .intrinsic_two_sided_v2_hz
                    .keys()
                    .cloned()
                    .collect::<BTreeSet<_>>()
                    == INTRINSIC_TYPES.iter().map(|s| s.to_string()).collect(),
            "all15 exact intrinsic primitive DNO/reference columns required",
        )?;
        let primitive_sum = primitive_dno.values().sum::<f64>();
        let intrinsic_closure = relative(
            C::new(primitive_sum, 0.),
            C::new(contributions["DNO(XQ:QNPN13G2)"], 0.),
            0.,
        )?;
        let mut primitive_errors = BTreeMap::new();
        for primitive in INTRINSIC_TYPES {
            let measured =
                primitive_dno[&format!("DNO(XQ:Qnpn13G2,{primitive})").to_ascii_uppercase()];
            let error = relative(
                C::new(measured, 0.),
                C::new(2. * reference.intrinsic_two_sided_v2_hz[primitive], 0.),
                0.,
            )?;
            primitive_errors.insert(primitive, error);
        }
        let valid = closure <= 1e-10
            && total_error <= 0.001
            && input_error <= 0.001
            && gain_error <= 1e-5
            && em_error <= 1e-5
            && rt_fraction <= 1e-6
            && intrinsic_closure <= 1e-10
            && primitive_errors.values().all(|v| *v <= 1e-5);
        passed &= valid;
        output.push(json!({"frequency_hz":reference.frequency_hz,"raw_ONOISE_one_sided_v2_hz":raw_total,
            "raw_INOISE_one_sided_v2_hz":raw_input,"raw_DNO_device_groups_one_sided_v2_hz":contributions,
            "raw_DNO_intrinsic_primitives_one_sided_v2_hz":primitive_dno,"raw_gain":Fourier::from(gain),
            "DNO_sum_relative_error":closure,"total_relative_error":total_error,"input_relative_error":input_error,
            "complex_gain_relative_error":gain_error,"isolated_EM_fixed_k_ratio_relative_error":em_error,
            "intrinsic_primitive_sum_relative_error":intrinsic_closure,"intrinsic_primitive_relative_errors":primitive_errors,
            "unrepresented_Rt_fraction_of_raw_total":rt_fraction,"passed":valid}));
    }
    Ok(json!({"passed":passed,"rows":output}))
}
fn canonical_inventory_device(value: &str) -> String {
    let upper = value.to_ascii_uppercase();
    // Xyce's expanded device names carry a primitive prefix; the .PRINT
    // hierarchy spelling omits it. These are the only two admitted spellings.
    if upper.starts_with("R:") || upper.starts_with("Q:") {
        upper[2..].to_string()
    } else {
        upper
    }
}
pub(super) fn inventory(text: &str, rlc: &Rlc) -> Result<Value> {
    let expected = rlc
        .noise_roster()
        .iter()
        .map(|s| s.to_ascii_uppercase())
        .collect::<BTreeSet<_>>();
    let mut in_table = false;
    let mut records = BTreeSet::new();
    let mut groups = BTreeSet::new();
    let mut intrinsic = Vec::new();
    for line in text.lines() {
        let words = line.split_whitespace().collect::<Vec<_>>();
        if words.is_empty() {
            continue;
        }
        if words.len() == 2
            && words[0].eq_ignore_ascii_case("deviceName")
            && words[1].eq_ignore_ascii_case("noiseType")
        {
            require(!in_table, "duplicate noise inventory header")?;
            in_table = true;
            continue;
        }
        if !in_table {
            continue;
        }
        require(words.len() <= 2, "unexpected native noise inventory record")?;
        let device = canonical_inventory_device(words[0]);
        require(
            expected.contains(&device),
            "unexpected/unbound native noise device",
        )?;
        let source = words.get(1).unwrap_or(&"").to_ascii_uppercase();
        require(
            records.insert((device.clone(), source.clone())),
            "duplicate native noise inventory record",
        )?;
        if source.is_empty() {
            groups.insert(device.clone());
        }
        if device == "XQ:QNPN13G2" && !source.is_empty() {
            intrinsic.push(source);
        } else {
            require(
                source.is_empty(),
                "unexpected resistor multi-source inventory",
            )?;
        }
    }
    require(
        in_table
            && groups == expected
            && intrinsic.iter().cloned().collect::<BTreeSet<_>>()
                == INTRINSIC_TYPES
                    .iter()
                    .map(|s| s.to_ascii_uppercase())
                    .collect(),
        "complete215 physical resistor entities and exact15 original intrinsic noiseTypes required",
    )?;
    Ok(
        json!({"device_groups":groups,"original_intrinsic_noise_source_names":intrinsic,"raw_text":text}),
    )
}
pub(super) fn run(
    directory: &Path,
    p1: &Path,
    p2: &Path,
    noise: &Path,
    names: &Path,
    out: &Path,
) -> Result<()> {
    run_profile(
        [directory, p1, p2, noise, names, out],
        Representation::DirectRlc,
        None,
    )
}

pub(super) fn run_grounded(
    directory: &Path,
    p1: &Path,
    p2: &Path,
    noise: &Path,
    names: &Path,
    native_names: &Path,
    out: &Path,
) -> Result<()> {
    run_profile(
        [directory, p1, p2, noise, names, out],
        Representation::GroundedTransformer,
        Some(native_names),
    )
}

pub(super) fn physical_preparation(
    directory: &Path,
    rlc: &Rlc,
    binding: &Value,
    representation: Representation,
) -> Result<()> {
    for (name, expected) in physical_files(rlc, binding, representation)? {
        require(
            bounded_read(&directory.join(name))? == expected,
            "prepared physical source/deck/profile changed",
        )?;
    }
    if representation == Representation::GroundedTransformer {
        let manifest: Value =
            serde_json::from_slice(&bounded_read(&directory.join("PREPARATION.json"))?)?;
        require(
            manifest["schema"] == "metaclaw.grounded-transformer-native-preparation/1"
                && manifest["representation_profile"] == transformer::PROFILE
                && manifest["native_go"] == false
                && manifest["states"] == 207
                && manifest["core_states"] == 23
                && manifest["total_states"] == 230
                && manifest["rust_noise_channels"] == 221
                && manifest["em_parts"] == json!({"R":208,"L":200,"C":9})
                && manifest["native_topology_preflight"]["native_unknowns_ceiling"] == 1280
                && manifest["native_topology_preflight"]["coupled_unknowns_predicted"] == 1280
                && manifest["native_topology_preflight"]["passive_unknowns_predicted"] == 1251
                && manifest["gates"] == gates()
                && manifest["noise_primitive_accounting"] == transformer::noise_accounting()
                && manifest["transformer_proof"] == transformer::metadata(),
            "explicit grounded profile, exact1251/1280 bounds and unchanged gates required",
        )?;
        require(
            bounded_read(&directory.join("FULL230_STATE_READBACK_BINDING.json"))?
                == serde_json::to_vec_pretty(binding)?,
            "grounded profile full230 state readback binding changed",
        )?;
    }
    Ok(())
}

fn run_profile(
    paths: [&Path; 6],
    representation: Representation,
    native_names: Option<&Path>,
) -> Result<()> {
    let [directory, p1, p2, noise, names, out] = paths;
    require(!out.exists(), "new report path required")?;
    let refs: References =
        serde_json::from_slice(&bounded_read(&directory.join("references.json"))?)?;
    let model_bytes = bounded_read(&directory.join("source-model.json"))?;
    let composition_bytes = bounded_read(&directory.join("source-composition.json"))?;
    retained_source(&model_bytes, &composition_bytes)?;
    let source: PlanarCoaxReduction = serde_json::from_slice(&model_bytes)?;
    let rlc = Rlc::from_reduction(&source)?;
    require(
        serde_json::to_value(&rlc)? == serde_json::to_value(&refs.rlc)?
            && serde_json::to_value(&source.model)? == serde_json::to_value(&refs.source_model)?
            && refs.passive.len() == 8
            && refs.noise.len() == 8,
        "prepared reference binding changed",
    )?;
    let composition: Value = serde_json::from_slice(&composition_bytes)?;
    let fresh = reference::prepare(&source, &composition, &rlc)?;
    require(
        serde_json::to_value(&fresh)? == serde_json::to_value(&refs)?,
        "frozen targets differ from fresh source equations/reference",
    )?;
    let binding = full_state_binding(&refs)?;
    physical_preparation(directory, &rlc, &binding, representation)?;
    let native_roster = if representation == Representation::GroundedTransformer {
        Some(transformer::check_native_names(
            std::str::from_utf8(&bounded_read(
                native_names.ok_or("grounded native solution-name inventory required")?,
            )?)?,
            &transformer::name_roster(&rlc, &binding)?,
        )?)
    } else {
        None
    };
    original_cards(&directory.join("cards"))?;
    let read_table = |path: &Path, columns: &BTreeSet<String>| {
        table(std::str::from_utf8(&bounded_read(path)?)?, columns)
    };
    let a = passive_check(&read_table(p1, &passive_columns(&rlc))?, &refs, 0)?;
    let b = passive_check(&read_table(p2, &passive_columns(&rlc))?, &refs, 1)?;
    let n = noise_check(&read_table(noise, &noise_columns(&rlc))?, &refs)?;
    let roster = inventory(std::str::from_utf8(&bounded_read(names)?)?, &rlc)?;
    let passed = a["passed"] == true && b["passed"] == true && n["passed"] == true;
    let mut report = json!({"schema":"metaclaw.positive-rlc-numerical-readback/1","numeric_checks_passed":passed,
        "native_qualified":false,"native_go":false,"passive_port1":a,"passive_port2":b,"stationary_noise":n,
        "native_noise_inventory":roster,"gates":gates(),
        "remaining_required_evidence":["native executable/source closure and owned lifecycle/resource receipts",
            "fresh original-card all-state native DC readback against retained reference; .OP/-r output must remain raw"],
        "scope":"exact rational n8 stationary model only; original HFSS and physical-model failures retained"});
    if let Some(native_roster) = native_roster {
        report["representation_profile"] = json!(transformer::PROFILE);
        report["native_solution_inventory"] = native_roster;
        report["noise_primitive_accounting"] = transformer::noise_accounting();
    }
    write_new(out, &serde_json::to_vec_pretty(&report)?)?;
    require(passed, "native numerical gate failed; full report retained")
}
