//! Readback of original native circuit samples. These functions do not launch work.
use crate::{
    Result, deck,
    raw::Raw,
    source,
    validation::{self, complex},
};
use nalgebra::Matrix2;
use num_complex::Complex64 as C;
use serde_json::{Value, json};
use std::collections::BTreeMap;
pub fn series<'a>(raw: &'a Raw, name: &str) -> Result<&'a [C]> {
    raw.get(name)
        .filter(|v| !v.is_empty())
        .map(Vec::as_slice)
        .ok_or_else(|| format!("Missing native vector {name}"))
}
fn value(raw: &Raw, name: &str) -> Result<f64> {
    Ok(series(raw, name)?[0].re)
}
pub fn dc(raw: &Raw) -> Result<Value> {
    if raw
        .values()
        .any(|v| v.len() != 1 || !v[0].re.is_finite() || !v[0].im.is_finite())
    {
        return Err("Native DC output must contain one finite operating point".into());
    }
    let vbe = value(raw, "v(base)")? - value(raw, "v(emitter)")?;
    let vce = value(raw, "v(collector)")? - value(raw, "v(emitter)")?;
    let ic = value(raw, "i(vc)")?;
    let rise = value(raw, "v(xnpn13g3.t)")?;
    let mut violations = validation::limits(vbe, vce, ic)?;
    if !(-40. ..=125.).contains(&(27. + rise)) {
        violations.push("Junction temperature outside model-valid -40..125 C".into());
    }
    let nodes: BTreeMap<_, _> = raw
        .iter()
        .filter(|(n, _)| n.starts_with("v(") && n.as_str() != "v(xnpn13g3.t)")
        .map(|(n, v)| (n[2..n.len() - 1].to_ascii_uppercase(), v[0].re))
        .collect();
    let branches: BTreeMap<_, _> = raw
        .iter()
        .filter(|(n, _)| n.starts_with("i("))
        .map(|(n, v)| (n[2..n.len() - 1].to_ascii_uppercase(), v[0].re))
        .collect();
    Ok(
        json!({"node_voltages_V":nodes,"branch_currents_A":branches,"supply_powers_delivered_W":{"V1":-value(raw,"v(vcc)")?*value(raw,"i(v1)")?,"V3":-value(raw,"v(vbias)")?*value(raw,"i(v3)")?},"devices":[{"instance_id":"npn13G3","model":"npn13G2","terminal_nodes":{"c":"COLLECTOR","b":"BASE","e":"EMITTER","bn":"SUBSTRATE"},"terminal_voltages_V":{"c":value(raw,"v(collector)")?,"b":value(raw,"v(base)")?,"e":value(raw,"v(emitter)")?,"bn":value(raw,"v(substrate)")?},"terminal_currents_into_A":{"c":ic,"b":value(raw,"i(vb)")?,"e":-value(raw,"i(ve)")?,"bn":-value(raw,"i(vs)")?},"VBE_V":vbe,"VCE_V":vce,"collector_current_A":ic,"junction_temperature_C":27.+rise,"self_heating_temperature_rise_K":rise,"model_limit_violations":violations}]}),
    )
}
fn gain(output: f64, input: f64) -> Option<f64> {
    (input > 0. && output > 0.).then(|| 10. * (output / input).log10())
}
pub fn small_signal(raw1: &Raw, raw2: &Raw, project: &Value) -> Result<Value> {
    source::validate_project(project)?;
    let frequencies: Vec<_> = series(raw1, "frequency")?.iter().map(|z| z.re).collect();
    if frequencies.len() > 1001
        || frequencies.iter().any(|f| !f.is_finite() || *f <= 0.)
        || frequencies.windows(2).any(|w| w[1] <= w[0])
        || frequencies
            != series(raw2, "frequency")?
                .iter()
                .map(|z| z.re)
                .collect::<Vec<_>>()
    {
        return Err("Independent native excitations have inconsistent frequencies".into());
    }
    let mut voltage = Vec::new();
    let mut current = Vec::new();
    let mut s = Vec::new();
    for raw in [raw1, raw2] {
        if raw.values().any(|v| v.len() != frequencies.len()) {
            return Err("Native AC vector length differs".into());
        }
        for n in ["v(rf_in)", "v(rf_out)", "i(vip)", "i(vop)"] {
            series(raw, n)?;
        }
    }
    for i in 0..frequencies.len() {
        let v = Matrix2::new(
            raw1["v(rf_in)"][i],
            raw2["v(rf_in)"][i],
            raw1["v(rf_out)"][i],
            raw2["v(rf_out)"][i],
        );
        let c = Matrix2::new(
            raw1["i(vip)"][i],
            raw2["i(vip)"][i],
            raw1["i(vop)"][i],
            raw2["i(vop)"][i],
        );
        s.push(validation::matrix(&v, &c)?);
        voltage.push(v);
        current.push(c);
    }
    let f = project["analysis"]["frequency_Hz"].as_f64().unwrap();
    let carrier = frequencies
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| (*a - f).abs().total_cmp(&(*b - f).abs()))
        .unwrap()
        .0;
    if (frequencies[carrier] - f).abs() > 1e-12 * f.abs().max(frequencies[carrier].abs()) {
        return Err("Native AC output does not contain requested carrier".into());
    }
    let enabled = project["source"]["enabled"] == true;
    let power = project["source"]["available_power_dBm"].as_f64().unwrap();
    let scale = if enabled {
        deck::source_peak(power) / 2f64.sqrt()
    } else {
        0.
    };
    let available = if enabled {
        1e-3 * 10f64.powf(power / 10.)
    } else {
        0.
    };
    let v = voltage[carrier].column(0) * C::new(scale, 0.);
    let i = current[carrier].column(0) * C::new(scale, 0.);
    let pin = (v[0] * i[0].conj()).re;
    let pout = -(v[1] * i[1].conj()).re;
    let mut terminals = serde_json::Map::new();
    for (terminal, probe, sign) in [
        ("c", "vc", 1.),
        ("b", "vb", 1.),
        ("e", "ve", -1.),
        ("bn", "vs", -1.),
    ] {
        terminals.insert(
            terminal.into(),
            complex(series(raw1, &format!("i({probe})"))?[carrier] * scale * sign),
        );
    }
    let nodes: BTreeMap<_, _> = raw1
        .iter()
        .filter(|(n, _)| n.starts_with("v(") && n.as_str() != "v(xnpn13g3.t)")
        .map(|(n, v)| {
            (
                n[2..n.len() - 1].to_ascii_uppercase(),
                complex(v[carrier] * scale),
            )
        })
        .collect();
    let matrices: Vec<_> = s
        .iter()
        .map(|s| {
            json!([
                [complex(s[(0, 0)]), complex(s[(0, 1)])],
                [complex(s[(1, 0)]), complex(s[(1, 1)])]
            ])
        })
        .collect();
    let mut result = json!({"frequencies_Hz":frequencies,"s_matrix":matrices,"reference_resistances_ohm":[50.,50.],"s21_gain_dB":s.iter().map(|s|20.*s[(1,0)].norm().max(1e-300).log10()).collect::<Vec<_>>(),"phasor_convention":"RMS, exp(+j omega t), current into network","carrier":{"frequency_Hz":frequencies[carrier],"available_source_power_W":available,"net_input_fundamental_W":pin,"output_fundamental_W":pout,"transducer_gain_dB":gain(pout,available),"operating_gain_dB":gain(pout,pin),"port_voltages_rms_V":[complex(v[0]),complex(v[1])],"port_currents_into_rms_A":[complex(i[0]),complex(i[1])],"transistor_terminal_currents_into_rms_A":terminals,"node_voltages_rms_V":nodes}});
    result
        .as_object_mut()
        .unwrap()
        .extend(validation::stability(&s).as_object().unwrap().clone());
    Ok(result)
}
fn z(v: &Value) -> Result<C> {
    Ok(C::new(
        v["re"].as_f64().ok_or("Missing native complex real")?,
        v["im"].as_f64().ok_or("Missing native complex imaginary")?,
    ))
}
pub fn linearized_limits(dc: &Value, signal: &mut Value) -> Result<Vec<String>> {
    let carrier = &mut signal["carrier"];
    let nodes = &carrier["node_voltages_rms_V"];
    let d = &dc["devices"][0];
    let be = 2f64.sqrt() * (z(&nodes["BASE"])? - z(&nodes["EMITTER"])?).norm();
    let ce = 2f64.sqrt() * (z(&nodes["COLLECTOR"])? - z(&nodes["EMITTER"])?).norm();
    let ic = 2f64.sqrt() * z(&carrier["transistor_terminal_currents_into_rms_A"]["c"])?.norm();
    let mut extrema = serde_json::Map::new();
    for (key, delta) in [("VBE_V", be), ("VCE_V", ce), ("collector_current_A", ic)] {
        let value = d[key].as_f64().ok_or("Missing native DC value")?;
        extrema.insert(key.into(), json!([value - delta, value + delta]));
    }
    let mut violations = vec![];
    for i in 0..2 {
        violations.extend(validation::limits(
            extrema["VBE_V"][i].as_f64().unwrap(),
            extrema["VCE_V"][i].as_f64().unwrap(),
            extrema["collector_current_A"][i].as_f64().unwrap(),
        )?);
    }
    violations.sort();
    violations.dedup();
    carrier["linearized_device_extrema"] = json!(extrema);
    carrier["linearized_model_limit_violations"] = json!(violations);
    carrier["drive_scope"] =
        json!("Linearized response around the native DC point; not a large-signal stability claim");
    Ok(violations)
}
