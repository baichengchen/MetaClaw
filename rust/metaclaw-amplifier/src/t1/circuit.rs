//! Unchanged study60 proposal fixture and complete DC/two-excitation readback.
//! Process and byte ownership are supplied by the runtime, never inferred here.
use super::{metrics, protocol::*};
use crate::{Result, raw::Raw, validation};
use nalgebra::Matrix2;
use num_complex::Complex64 as C;
use serde_json::{Value, json};
/// Original `.17g` deck formatting, separate from the older amplifier `.16g`.
pub(crate) fn scalar(v: f64) -> String {
    let s = format!("{v:.16e}");
    let (m, e) = s.split_once('e').unwrap();
    let e = e.parse::<i32>().unwrap();
    if !(-4..17).contains(&e) {
        format!(
            "{}e{}{:02}",
            m.trim_end_matches('0').trim_end_matches('.'),
            if e < 0 { '-' } else { '+' },
            e.abs()
        )
    } else {
        let n = (16 - e).max(0) as usize;
        let s = format!("{v:.n$}");
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').into()
        } else {
            s
        }
    }
}
pub fn fixture(indices: &Value) -> Result<Value> {
    let p = point(indices)?;
    fixture_values(&p, 60e9)
}
pub(crate) fn fixture_values(p: &Value, q_reference: f64) -> Result<Value> {
    closed(p, &["cq_ff", "lq_ph", "vcc_v", "vbias_v"])?;
    for (name, low, high) in [
        ("cq_ff", 25., 60.),
        ("lq_ph", 50., 130.),
        ("vcc_v", 1.2, 1.5),
        ("vbias_v", 1.05, 1.15),
    ] {
        if !(low..=high).contains(&finite(&p[name])?) {
            return Err(format!("{name} lies outside original proposal bounds"));
        }
    }
    if ![50e9, 60e9].contains(&q_reference) {
        return Err("Original fixed Q reference required".into());
    }
    let c = finite(&p["cq_ff"])? * 1e-15;
    let l = finite(&p["lq_ph"])? * 1e-12;
    let rc = 1. / (2. * std::f64::consts::PI * q_reference * c * 13.);
    let rl = 2. * std::f64::consts::PI * q_reference * l / 13.;
    let entries = [
        ("RCQ", "R", "RF_IN", "CIN", rc),
        ("CQ", "C", "CIN", "MATCH", c),
        ("RLQ", "R", "MATCH", "LIN", rl),
        ("LQ", "L", "LIN", "VBIAS", l),
        ("R1", "R", "MATCH", "BASE_FEED", 5000.),
        ("C13", "C", "MATCH", "BASE_FEED", 100e-15),
        ("L8", "L", "VCC", "COLLECTOR_FEED", 1e-6),
        ("C12", "C", "COLLECTOR_FEED", "RF_OUT", 1e-6),
        ("RE", "R", "EMITTER", "RETURN", 0.2),
        ("LE", "L", "RETURN", "0", 2e-12),
        ("RSUB", "R", "SUBSTRATE", "0", 10.),
    ];
    Ok(
        json!({"elements":entries.into_iter().map(|(i,k,p,n,v)|json!({"id":i,"kind":k,"p":p,"n":n,"value":v})).collect::<Vec<_>>(),"supplies":{"VCC":p["vcc_v"],"VBIAS":p["vbias_v"]},"terminal_nodes":{"c":"COLLECTOR","b":"BASE","e":"EMITTER","bn":"SUBSTRATE"},"external_ports":[["RF_IN","0"],["RF_OUT","0"]]}),
    )
}
pub fn deck(indices: &Value) -> Result<String> {
    let f = fixture(indices)?;
    let mut lines=vec!["IHP unchanged VBIC native terminal-network characterization\n.lib \"models/cornerHBT.lib\" hbt_typ\n.temp 27\n.options reltol=1e-9 abstol=1e-15 vntol=1e-12 itl1=200\n".to_string()];
    for p in f["elements"].as_array().unwrap() {
        lines.push(format!(
            "{} {} {} {}",
            text(&p["id"])?,
            text(&p["p"])?,
            text(&p["n"])?,
            scalar(finite(&p["value"])?)
        ));
    }
    for n in ["VCC", "VBIAS"] {
        lines.push(format!(
            "{n}_SOURCE {n} 0 {}",
            scalar(finite(&f["supplies"][n])?)
        ));
    }
    lines.extend(
        [
            "VT0 COLLECTOR_FEED COLLECTOR 0",
            "VT1 BASE_FEED BASE 0",
            "XQ COLLECTOR BASE EMITTER SUBSTRATE npn13G2 Nx=10",
            "RPORT1 EXC1 RF_IN 50",
            "RPORT2 EXC2 RF_OUT 50",
            "VP0 EXC1 0 DC 0 AC 0",
            "VP1 EXC2 0 DC 0 AC 0",
            ".control",
            "set filetype=ascii",
            "set numdgt=17",
            "op",
            "write op.raw all",
        ]
        .map(String::from),
    );
    for col in 0..2 {
        for source in 0..2 {
            lines.push(format!(
                "alter @VP{source}[acmag] = {}",
                usize::from(source == col)
            ));
        }
        for (i, f) in FREQUENCIES.into_iter().enumerate() {
            lines.extend([
                format!("ac lin 1 {f} {f}"),
                format!("write reference_{i}_{col}.raw all"),
                "destroy $curplot".into(),
            ]);
        }
    }
    lines.extend(["quit", ".endc", ".end", ""].map(String::from));
    Ok(lines.join("\n"))
}
pub(crate) fn probe(raw: &Raw, key: &str) -> Result<C> {
    let values = raw
        .get(key)
        .ok_or_else(|| format!("Native probe missing: {key}"))?;
    if values.len() != 1 || !values[0].re.is_finite() || !values[0].im.is_finite() {
        return Err(format!(
            "Native probe {key} must contain exactly one finite point"
        ));
    }
    Ok(values[0])
}
fn measured(v: Matrix2<C>, i: Matrix2<C>) -> Result<Matrix2<C>> {
    let denominator = 2. * 50f64.sqrt();
    let a = (v + i.scale(50.)).map(|z| z / denominator);
    let b = (v - i.scale(50.)).map(|z| z / denominator);
    let singular = a.svd(false, false).singular_values;
    let condition = singular[0].max(singular[1]) / singular[0].min(singular[1]);
    if !condition.is_finite() || condition > 1e12 {
        return Err("Rank-deficient or ill-conditioned incident-wave basis".into());
    }
    let s = a
        .transpose()
        .lu()
        .solve(&b.transpose())
        .ok_or("Singular incident-wave basis")?
        .transpose();
    if s.iter().any(|z| !z.re.is_finite() || !z.im.is_finite()) {
        return Err("Nonfinite complete two-port result".into());
    }
    Ok(s)
}
pub fn finish(
    indices: &Value,
    op: &Raw,
    mut read: impl FnMut(usize, usize) -> Result<Raw>,
) -> Result<Value> {
    fixture(indices)?;
    let mut voltages = json!({});
    for (terminal, node) in [
        ("c", "collector"),
        ("b", "base"),
        ("e", "emitter"),
        ("bn", "substrate"),
    ] {
        voltages[terminal] = json!(probe(op, &format!("v({node})"))?.re);
    }
    let (collector, base, rise) = (
        probe(op, "i(vt0)")?.re,
        probe(op, "i(vt1)")?.re,
        probe(op, "v(xq.t)")?.re,
    );
    let vbe = finite(&voltages["b"])? - finite(&voltages["e"])?;
    let vce = finite(&voltages["c"])? - finite(&voltages["e"])?;
    let temperature = 27. + rise;
    let mut violations = validation::limits(vbe, vce, collector)?;
    if !(-40. ..=125.).contains(&temperature) {
        violations.push("Junction temperature outside model-valid -40..125 C".into());
    }
    let mut supplies = json!({});
    let mut pdc = 0.;
    for n in ["VCC", "VBIAS"] {
        let lower = n.to_ascii_lowercase();
        let power =
            -probe(op, &format!("v({lower})"))?.re * probe(op, &format!("i({lower}_source)"))?.re;
        supplies[n] = json!(power);
        pdc += power;
    }
    let mut matrices = vec![];
    for (fi, f) in FREQUENCIES.into_iter().enumerate() {
        let (mut v, mut i) = (Matrix2::zeros(), Matrix2::zeros());
        for col in 0..2 {
            let raw = read(fi, col)?;
            if (probe(&raw, "frequency")?.re - f as f64).abs() > 1e-12 * f as f64 {
                return Err("Direct-native frequency binding failed".into());
            }
            for (r, n) in ["rf_in", "rf_out"].into_iter().enumerate() {
                v[(r, col)] = probe(&raw, &format!("v({n})"))?;
                i[(r, col)] = -probe(&raw, &format!("i(vp{r})"))?;
            }
        }
        matrices.push(measured(v, i)?);
    }
    let dc = json!({"terminal_voltages_V":voltages,"VBE_V":vbe,"VCE_V":vce,"collector_current_A":collector,"base_current_A":base,"self_heating_rise_K":rise,"junction_temperature_C":temperature,"model_limit_violations":violations,"current_probes":"VT0 collector and VT1 base zero-volt probes into the device; emitter and substrate currents are not probed in this deck and are not claimed","supply_powers_delivered_W":supplies,"Pdc_total_W":pdc});
    let m = metrics::from_network(&matrices, pdc)?;
    let status = metrics::classify(&dc["model_limit_violations"], &m)?;
    let eligible = status == "completed";
    Ok(
        json!({"status":status,"dc":dc,"metrics":m,"S":metrics::transport(&matrices)?,"frequencies_Hz":FREQUENCIES,"eligible":eligible,"feasible":eligible && m["feasible"]==true,"rank":if eligible{metrics::rank(&m)?}else{Value::Null}}),
    )
}
pub fn log_outcome(text: &str) -> &'static str {
    let text = text.to_ascii_lowercase();
    if [
        "unknown model",
        "unknown subckt",
        "syntax error",
        "error on line",
        "could not find",
        "no such vector",
        "singular matrix",
        "fatal error",
        "unknown parameter",
        "unrecognized parameter",
        "unknown device",
        "timestep too small",
        "simulation interrupted",
    ]
    .iter()
    .any(|s| text.contains(s))
    {
        return "fatal";
    }
    if [
        "gmin stepping failed",
        "source stepping failed",
        "iteration limit reached",
    ]
    .iter()
    .any(|s| text.contains(s))
    {
        "native_nonconvergence"
    } else {
        "fatal"
    }
}
