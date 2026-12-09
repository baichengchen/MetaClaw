//! Original 64-cycle, 256-sample/cycle Fourier readback of native time samples.
use crate::{
    Result,
    analysis::series,
    raw::Raw,
    source,
    validation::{self, complex},
};
use num_complex::Complex64 as C;
use serde_json::{Value, json};
use std::collections::BTreeMap;
fn minmax(values: impl Iterator<Item = f64>) -> [f64; 2] {
    values.fold([f64::INFINITY, f64::NEG_INFINITY], |[lo, hi], v| {
        [lo.min(v), hi.max(v)]
    })
}
fn gain(out: f64, input: f64) -> Option<f64> {
    (input > 0. && out > 0.).then(|| 10. * (out / input).log10())
}
fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}
pub fn summarize(raw: &Raw, project: &Value, power: f64) -> Result<Value> {
    source::validate_project(project)?;
    if !power.is_finite() || !(-50. ..=-20.).contains(&power) {
        return Err("Transient power outside admitted sweep".into());
    }
    let f = project["analysis"]["frequency_Hz"].as_f64().unwrap();
    let times: Vec<_> = series(raw, "time")?.iter().map(|z| z.re).collect();
    if times.len() < 100
        || times.windows(2).any(|w| w[1] <= w[0])
        || raw.values().any(|v| v.len() != times.len())
    {
        return Err("Incomplete or unordered transient output".into());
    }
    let count = 64 * 256;
    let end = *times.last().unwrap();
    let grid: Vec<_> = (0..count)
        .map(|n| end - 64. / f + n as f64 / (256. * f))
        .collect();
    if grid[0] < times[0] {
        return Err("Transient did not cover the Fourier window".into());
    }
    let mut values = BTreeMap::new();
    for (name, v) in raw.iter().filter(|(name, _)| name.as_str() != "time") {
        let samples: Vec<_> = grid
            .iter()
            .map(|x| {
                let i = times.partition_point(|t| t <= x);
                if i == 0 {
                    v[0].re
                } else if i == times.len() {
                    v[i - 1].re
                } else {
                    let slope = (v[i].re - v[i - 1].re) / (times[i] - times[i - 1]);
                    slope * (x - times[i - 1]) + v[i - 1].re
                }
            })
            .collect();
        values.insert(name.as_str(), samples);
    }
    let phases: Vec<_> = grid
        .iter()
        .map(|t| C::from_polar(1., -2. * std::f64::consts::PI * f * t))
        .collect();
    let phasor = |name: &str, h: u32, start: usize, stop: usize| -> Result<C> {
        let v = values
            .get(name)
            .ok_or_else(|| format!("Missing native transient vector {name}"))?;
        Ok(
            (start..stop).map(|i| v[i] * phases[i].powu(h)).sum::<C>() / (stop - start) as f64
                * 2f64.sqrt(),
        )
    };
    let vin = phasor("v(rf_in)", 1, 0, count)?;
    let iin = phasor("i(vip)", 1, 0, count)?;
    let vout = phasor("v(rf_out)", 1, 0, count)?;
    let pin = (vin * iin.conj()).re;
    let pout = vout.norm_sqr() / 50.;
    let enabled = project["source"]["enabled"] == true;
    let available = if enabled {
        1e-3 * 10f64.powf(power / 10.)
    } else {
        0.
    };
    let supply = |key: &str, param: &str| -> Result<f64> {
        Ok(-project["parameters"][param].as_f64().unwrap()
            * mean(values.get(key).ok_or("Missing native supply current")?))
    };
    let p1 = supply("i(v1)", "collector_supply_V")?;
    let p3 = supply("i(v3)", "base_bias_supply_V")?;
    let pdc = p1 + p3;
    let emitter = series(raw, "v(emitter)")?;
    let be = minmax(
        series(raw, "v(base)")?
            .iter()
            .zip(emitter)
            .map(|(b, e)| b.re - e.re),
    );
    let ce = minmax(
        series(raw, "v(collector)")?
            .iter()
            .zip(emitter)
            .map(|(c, e)| c.re - e.re),
    );
    let ic = minmax(series(raw, "i(vc)")?.iter().map(|v| v.re));
    let temperature = minmax(series(raw, "v(xnpn13g3.t)")?.iter().map(|v| 27. + v.re));
    let mut violations = validation::limits(be[0], ce[0], ic[0])?;
    violations.extend(validation::limits(be[1], ce[1], ic[1])?);
    violations.sort();
    violations.dedup();
    if temperature[1] > 125. || temperature[0] < -40. {
        violations.push("Junction temperature outside model-valid -40..125 C".into());
    }
    let first = phasor("v(rf_out)", 1, 0, count / 2)?;
    let last = phasor("v(rf_out)", 1, count / 2, count)?;
    let settling = (first - last).norm() / last.norm().max(1e-12);
    let valid = violations.is_empty() && pdc > 0. && settling < 0.01;
    let harmonics = (1..=5)
        .map(|h| {
            let v = phasor("v(rf_out)", h, 0, count)?;
            Ok(json!({"order":h,"voltage_rms_V":complex(v),"power_W":v.norm_sqr()/50.}))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(
        json!({"available_source_power_dBm":if enabled{Some(power)}else{None},"available_source_power_W":available,"net_input_fundamental_W":pin,"output_fundamental_W":pout,"dc_supply_powers_delivered_W":{"V1":p1,"V3":p3},"dc_total_delivered_W":pdc,"transducer_gain_dB":gain(pout,available),"operating_gain_dB":gain(pout,pin),"fundamental_efficiency":valid.then(||pout/pdc),"fundamental_PAE":valid.then(||(pout-pin)/pdc),"port_voltages_rms_V":[complex(vin),complex(vout)],"port_currents_into_rms_A":[complex(iin),complex(phasor("i(vop)",1,0,count)?)],"output_harmonics":harmonics,"device_extrema":{"VBE_V":be,"VCE_V":ce,"collector_current_A":ic,"junction_temperature_C":temperature},"model_limit_violations":violations,"model_limits_passed":violations.is_empty(),"settling_relative_change":settling,"settling_passed":settling<0.01,"performance_valid":valid,"phasor_convention":"RMS, exp(+j omega t), current into network"}),
    )
}
