//! Complete original 58/60/62 GHz direct-versus-four-terminal composition.
//! Numerical qualification is conditional on unchanged native compact-model data.
use crate::{
    Result,
    coupling::{self, Block, Element, Input},
    t1::{
        circuit,
        protocol::{closed, finite},
    },
    terminal, validation,
};
use nalgebra::DMatrix;
use num_complex::Complex64 as C;
use serde_json::{Value, json};
pub const FREQUENCIES: [f64; 3] = [58e9, 60e9, 62e9];
pub const COMPOSITION_RELATIVE_TOLERANCE: f64 = 1e-6;
pub const SCHEMA: &str = "metahz.rfic-60ghz-circuit-study/1";
/// Frozen original two-case study declaration; callers own its durable ledger.
pub fn plan(value: &Value, campaign_id: &str, created_at: &str) -> Result<Value> {
    use crate::t1::{campaign, protocol};
    proposal(value)?;
    if !protocol::identifier(campaign_id) {
        return Err("Exact study campaign identity required".into());
    }
    campaign::timestamp(created_at)?;
    Ok(json!({
        "schema":SCHEMA,"campaign_id":campaign_id,"created_at":created_at,
        "status":"running","proposal":value,"frequencies_Hz":FREQUENCIES,
        "phase_convention":coupling::CONVENTION,"reference_impedances_ohm":[50.,50.],
        "active_model":{"name":"npn13G2","Nx":10,"revision":protocol::MODEL_REVISION,"temperature_C":27,"unchanged":true,"self_heating":true,"electrical_terminal_order":terminal::TERMINALS},
        "experimental_matching_bounds":{"cq_ff":[25.,60.],"lq_ph":[50.,130.],"vcc_v":[1.2,1.5],"vbias_v":[1.05,1.15]},
        "assumptions":[
            "L/C proposal bounds are experimental search assumptions, not source-admitted physical realizations.",
            "Baseline preserves source 45 fF / 96 pH and fixed series losses calculated from Q=13 at 50 GHz.",
            "S1 series losses assume Q=13 at 60 GHz; R1/C13, return/substrate fixtures and ideal bias tees remain fixed.",
            "Both cases use numerical return 0.2 ohm / 2 pH and substrate 10 ohm fixtures, not extracted die boundaries.",
            "58/60/62 GHz lie within retained HBT measurements through 65 GHz; this does not qualify complete physical passives.",
            "Matched small-signal gain and DC power do not establish driven efficiency, compression or all-frequency stability."
        ],"physical_EM_qualified":false,"cases":[]
    }))
}
/// Complete only the unchanged baseline and exact proposed case, both qualified.
pub fn finish_study(p: &Value, cases: &[Value]) -> Result<Value> {
    use crate::t1::protocol::text;
    if *p
        != plan(
            &p["proposal"],
            text(&p["campaign_id"])?,
            text(&p["created_at"])?,
        )?
        || cases.len() != 2
    {
        return Err("Complete original two-case study plan required".into());
    }
    for (case, name, fixture) in [
        (&cases[0], "baseline", baseline()?),
        (&cases[1], "s1", proposal(&p["proposal"])?),
    ] {
        if case["case_id"] != name
            || !crate::same_data(&case["fixture"], &fixture)
            || case["composition"]["passed"] != true
            || case["composition"]["relative_tolerance"] != COMPOSITION_RELATIVE_TOLERANCE
            || finite(&case["composition"]["complete_S_relative_error"])?
                > COMPOSITION_RELATIVE_TOLERANCE
        {
            return Err("Both exact original cases must pass full-network composition".into());
        }
    }
    let gains = (0..3)
        .map(|i| {
            let a = &cases[0]["metrics"][i]["matched_transducer_gain_dB"];
            let b = &cases[1]["metrics"][i]["matched_transducer_gain_dB"];
            if a.is_null() || b.is_null() {
                Ok(Value::Null)
            } else {
                Ok(json!(finite(b)? - finite(a)?))
            }
        })
        .collect::<Result<Vec<_>>>()?;
    let mut report = p.clone();
    report["cases"] = json!(cases);
    report["comparison"] = json!({"s1_minus_baseline_gain_dB":gains,"s1_minus_baseline_dc_power_W":finite(&cases[1]["Pdc_total_W"])?-finite(&cases[0]["Pdc_total_W"])? ,"candidate_selected":false,"selection_scope":"A two-case comparison does not establish an optimum or a physically qualified design"});
    report["status"] = json!("completed");
    Ok(report)
}
pub fn proposal(value: &Value) -> Result<Value> {
    circuit::fixture_values(value, 60e9)
}
pub fn baseline() -> Result<Value> {
    let mut fixture = circuit::fixture_values(
        &json!({"cq_ff":45.,"lq_ph":96.,"vcc_v":1.5,"vbias_v":1.1}),
        50e9,
    )?;
    // Original reference_fixture declares SI literals. Multiplying 45 by
    // 1e-15 produces a different binary64 value and hence a different deck.
    fixture["elements"][0]["value"] = json!(1. / (2. * std::f64::consts::PI * 50e9 * 45e-15 * 13.));
    fixture["elements"][1]["value"] = json!(45e-15);
    fixture["elements"][2]["value"] = json!(2. * std::f64::consts::PI * 50e9 * 96e-12 / 13.);
    fixture["elements"][3]["value"] = json!(96e-12);
    Ok(fixture)
}
pub fn dc_agreement(direct: &Value, active: &Value) -> Result<Value> {
    closed(direct, &terminal::TERMINALS)?;
    closed(active, &terminal::TERMINALS)?;
    let mut errors = json!({});
    let mut maximum = 0f64;
    for n in terminal::TERMINALS {
        let e = finite(&active[n])? - finite(&direct[n])?;
        if !e.is_finite() {
            return Err("Nonfinite native DC readback difference".into());
        }
        maximum = maximum.max(e.abs());
        errors[n] = json!(e);
    }
    Ok(
        json!({"policy":"native_voltage_source_readback_vntol_v1","direct_terminal_voltages_V":direct,"active_terminal_voltages_V":active,"active_minus_direct_V":errors,"maximum_absolute_error_V":maximum,"absolute_tolerance_V":1e-12,"relative_tolerance":0.,"tolerance_basis":"The original native decks specify vntol=1e-12 V; raw 17-digit values remain retained","passed":maximum<=1e-12}),
    )
}
fn scattering(value: &Value) -> Result<Vec<DMatrix<C>>> {
    value
        .as_array()
        .filter(|a| a.len() == 3)
        .ok_or("Complete three-frequency two-port network required")?
        .iter()
        .map(|m| coupling::decode_matrix(m, 2, 2))
        .collect()
}
pub fn metrics(value: &Value) -> Result<Value> {
    let mut rows = vec![];
    for (frequency, s) in FREQUENCIES.into_iter().zip(scattering(value)?) {
        let magnitudes = [
            s[(0, 0)].norm(),
            s[(0, 1)].norm(),
            s[(1, 0)].norm(),
            s[(1, 1)].norm(),
        ];
        let db = magnitudes.map(|v| if v > 0. { Some(20. * v.log10()) } else { None });
        let delta = s[(0, 0)] * s[(1, 1)] - s[(0, 1)] * s[(1, 0)];
        let denominator = 2. * (s[(0, 1)] * s[(1, 0)]).norm();
        let k = if denominator > 1e-15 {
            Some(
                (1. - s[(0, 0)].norm_sqr() - s[(1, 1)].norm_sqr() + delta.norm_sqr()) / denominator,
            )
        } else {
            None
        };
        if !delta.norm().is_finite()
            || !magnitudes[2].powi(2).is_finite()
            || k.is_some_and(|v| !v.is_finite())
            || magnitudes.iter().any(|v| !v.is_finite())
        {
            return Err("Nonfinite network metrics".into());
        }
        let zeros = ["S11", "S12", "S21", "S22"]
            .into_iter()
            .zip(magnitudes)
            .filter(|(_, v)| *v == 0.)
            .map(|(k, _)| k)
            .collect::<Vec<_>>();
        rows.push(json!({"frequency_Hz":frequency,"matched_transducer_gain_linear":magnitudes[2].powi(2),"matched_transducer_gain_dB":db[2],"reverse_transmission_dB":db[1],"s11_dB":db[0],"s22_dB":db[3],"input_return_loss_dB":db[0].map(|v|-v),"output_return_loss_dB":db[3].map(|v|-v),"magnitudes":{"S11":magnitudes[0],"S12":magnitudes[1],"S21":magnitudes[2],"S22":magnitudes[3]},"zero_magnitude_entries":zeros,"k_factor":k,"delta_magnitude":delta.norm(),"k_denominator":denominator,"k_defined":k.is_some(),"unconditionally_stable":k.map(|k|k>1.&&delta.norm()<1.),"stability_scope":"Frequency-local linearized K>1 and abs(Delta)<1; undefined K is not a stability pass"}));
    }
    Ok(json!(rows))
}
pub fn compose(fixture: &Value, active: &Value) -> Result<Value> {
    let mut parts: Vec<Element> =
        serde_json::from_value(fixture["elements"].clone()).map_err(|e| e.to_string())?;
    for (id, p, n) in [
        ("VCC_SOURCE", "VCC", "0"),
        ("VBIAS_SOURCE", "VBIAS", "0"),
        ("VC", "COLLECTOR_FEED", "COLLECTOR"),
        ("VB", "BASE_FEED", "BASE"),
    ] {
        parts.push(Element {
            id: id.into(),
            kind: "V".into(),
            p: p.into(),
            n: n.into(),
            value: 0.,
        });
    }
    let ports = terminal::TERMINALS
        .into_iter()
        .map(|n| {
            Ok([
                fixture["terminal_nodes"][n]
                    .as_str()
                    .ok_or("Terminal node missing")?
                    .into(),
                "0".into(),
            ])
        })
        .collect::<Result<Vec<_>>>()?;
    let block = Block {
        id: "npn13G3".into(),
        ports,
        kind: "Y".into(),
        data: active["Y_S"].clone(),
        reference_ohm: json!(50.),
        convention: coupling::CONVENTION.into(),
        current_direction: coupling::CURRENT_DIRECTION.into(),
    };
    coupling::compose(&Input {
        frequencies: FREQUENCIES.to_vec(),
        blocks: vec![block],
        elements: parts,
        external_ports: serde_json::from_value(fixture["external_ports"].clone())
            .map_err(|e| e.to_string())?,
        reference_ohm: json!(50.),
        incident_waves: None,
        condition_limit: 1e12,
    })
}
pub fn check_active(active: &Value, direct: &Value) -> Result<Value> {
    if !crate::same_data(&active["frequencies_Hz"], &json!(FREQUENCIES))
        || active["terminal_order"] != json!(terminal::TERMINALS)
        || active["convention"] != coupling::CONVENTION
        || active["current_direction"] != coupling::CURRENT_DIRECTION
    {
        return Err("Active terminal basis frequency, order or convention mismatch".into());
    }
    let ys = active["Y_S"]
        .as_array()
        .filter(|a| a.len() == 3)
        .ok_or("Complete four-terminal frequency roster required")?;
    for y in ys {
        coupling::decode_matrix(y, 4, 4)?;
    }
    let dc = &active["dc"];
    let agreement = dc_agreement(&direct["terminal_voltages_V"], &dc["terminal_voltages_V"])?;
    if agreement["passed"] != true {
        return Err("Active terminal characterization uses a different native DC point".into());
    }
    let violations = validation::limits(
        finite(&dc["VBE_V"])?,
        finite(&dc["VCE_V"])?,
        finite(&dc["terminal_currents_into_A"]["c"])?,
    )?;
    if !violations.is_empty()
        || !dc["violations"].as_array().is_some_and(|a| a.is_empty())
        || !(-40. ..=125.).contains(&finite(&dc["temperature_C"])?)
    {
        return Err("Native DC point violates compact-model limits".into());
    }
    Ok(agreement)
}
/// Return all original case artifacts even if comparison fails. The caller must
/// retain diagnostics and reject `composition.passed == false` as qualification.
pub fn finish_case(
    fixture: &Value,
    direct: &Value,
    active: &Value,
    case_id: &str,
    q_reference: f64,
) -> Result<Value> {
    if !["baseline", "s1"].contains(&case_id)
        || q_reference != if case_id == "baseline" { 50e9 } else { 60e9 }
    {
        return Err("Original case and fixed Q reference required".into());
    }
    let ds = scattering(&direct["S"])?;
    let agreement = check_active(active, direct)?;
    let composed = compose(fixture, active)?;
    let cs = scattering(&composed["S"])?;
    let numerator = cs
        .iter()
        .zip(&ds)
        .map(|(a, b)| (a - b).norm_squared())
        .sum::<f64>()
        .sqrt();
    let denominator = ds
        .iter()
        .map(|s| s.norm_squared())
        .sum::<f64>()
        .sqrt()
        .max(1e-15);
    let relative = numerator / denominator;
    if !relative.is_finite() {
        return Err("Nonfinite full-network comparison".into());
    }
    let maximum = cs
        .iter()
        .zip(&ds)
        .flat_map(|(a, b)| a.iter().zip(b.iter()).map(|(a, b)| (*a - *b).norm()))
        .fold(0., f64::max);
    let max_value = |key: &str| -> Result<f64> {
        Ok(composed[key]
            .as_array()
            .ok_or("Composition diagnostics missing")?
            .iter()
            .map(finite)
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .fold(0., f64::max))
    };
    let comparison = json!({"complete_S_relative_error":relative,"max_absolute_complex_S_error":maximum,"relative_tolerance":COMPOSITION_RELATIVE_TOLERANCE,"maximum_MNA_residual":max_value("normalized_residual")?,"maximum_scaled_condition":max_value("equilibrated_condition")?,"passed":relative<=COMPOSITION_RELATIVE_TOLERANCE});
    let report = json!({"case_id":case_id,"fixture":fixture,"q_reference_Hz":q_reference,"q_assumption":13,"frequencies_Hz":FREQUENCIES,"s_matrix":direct["S"],"metrics":metrics(&direct["S"])? ,"dc":active["dc"],"dc_agreement":agreement,"model_limits_passed":true,"supply_powers_delivered_W":direct["supply_powers_delivered_W"],"Pdc_total_W":direct["Pdc_total_W"],"composition":comparison,"native_solvers":{"direct":direct["solver"],"active":active["solver"]},"artifacts":{"fixture":"fixture.yaml","direct":"direct-response.yaml","active":"active-response.yaml","composition":"composition-response.yaml","arrays":"network-arrays.npz","dc_agreement":"dc-agreement.yaml","direct_native_directory":"direct","active_native_directory":"active"},"physical_EM_qualified":false});
    let arrays = json!({"frequencies_Hz":FREQUENCIES,"direct_S":direct["S"],"active_Y_S":active["Y_S"],"composed_S":composed["S"],"direct_voltage_basis_rms_V":direct["voltage_basis_rms_V"],"direct_current_basis_into_rms_A":direct["current_basis_into_rms_A"]});
    Ok(json!({"report":report,"composition":composed,"dc_agreement":agreement,"arrays":arrays}))
}
