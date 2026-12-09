//! Fixed reviewed source topology. The caller supplies only admitted scalar inputs.
use crate::{Result, source};
use serde_json::Value;
pub fn powers(project: &Value) -> Result<Vec<f64>> {
    source::validate_project(project)?;
    let maximum = project["source"]["available_power_dBm"].as_f64().unwrap();
    let mut powers: Vec<_> = [-50., -40., -30., -25., -20.]
        .into_iter()
        .filter(|p| *p <= maximum)
        .collect();
    if powers.last() != Some(&maximum) {
        powers.push(maximum);
    }
    Ok(powers)
}
pub fn source_peak(power_dbm: f64) -> f64 {
    (8. * 50. * 1e-3 * 10f64.powf(power_dbm / 10.)).sqrt()
}
/// Equivalent to the original Python `.16g` formatting for finite deck scalars.
pub fn scalar(value: f64) -> String {
    let scientific = format!("{value:.15e}");
    let (mantissa, exponent) = scientific.split_once('e').unwrap();
    let exponent = exponent.parse::<i32>().unwrap();
    if !(-4..16).contains(&exponent) {
        format!(
            "{}e{}{:02}",
            mantissa.trim_end_matches('0').trim_end_matches('.'),
            if exponent < 0 { '-' } else { '+' },
            exponent.abs()
        )
    } else {
        let digits = (15 - exponent).max(0) as usize;
        let fixed = format!("{value:.digits$}");
        if fixed.contains('.') {
            fixed.trim_end_matches('0').trim_end_matches('.').into()
        } else {
            fixed
        }
    }
}
fn substitute(template: &str, values: &[String]) -> String {
    let mut s = template.to_string();
    for (i, v) in values.iter().enumerate() {
        s = s.replace(&format!("{{{{{i}}}}}"), v);
    }
    s
}
pub fn compile(project: &Value, refined: bool) -> Result<String> {
    source::validate_project(project)?;
    let p = &project["parameters"];
    let rc = 1. / (2. * std::f64::consts::PI * 50e9 * 45e-15 * 13.);
    let rl = 2. * std::f64::consts::PI * 50e9 * 96e-12 / 13.;
    let common = substitute(
        include_str!("assets/common.cir"),
        &[
            scalar(p["collector_supply_V"].as_f64().unwrap()),
            scalar(p["base_bias_supply_V"].as_f64().unwrap()),
            scalar(rc),
            scalar(rl),
        ],
    );
    let frequency = project["analysis"]["frequency_Hz"].as_f64().unwrap();
    let lo = scalar(frequency * 0.9);
    let hi = scalar(frequency * 1.1);
    let commands = if project["analysis"]["kind"] == "nonlinear" {
        let period = 1. / frequency;
        let step = scalar(period / if refined { 128. } else { 64. });
        let stop = scalar(period * if refined { 1024. } else { 512. });
        let f = scalar(frequency);
        let mut commands = vec![];
        for (index, power) in powers(project)?.into_iter().enumerate() {
            let amplitude = scalar(if project["source"]["enabled"] == true {
                source_peak(power)
            } else {
                0.
            });
            commands.extend([format!("alter @vport1[sin] = [ 0 {amplitude} {f} ]"),format!("tran {step} {stop} 0 {step}"),format!("write tran{index}.raw v(rf_in) v(rf_out) v(base) v(collector) v(emitter) v(substrate) v(xnpn13g3.t) i(vip) i(vop) i(vc) i(vb) i(ve) i(vs) i(v1) i(v3)"),"destroy $curplot".into()]);
        }
        substitute(
            include_str!("assets/transient.cir"),
            &[f, lo.clone(), hi.clone(), lo, hi, commands.join("\n")],
        )
    } else {
        substitute(
            include_str!("assets/ac.cir"),
            &[lo.clone(), hi.clone(), lo, hi],
        )
    };
    Ok(common + &commands)
}
