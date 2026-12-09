//! Unchanged npn13G2 four-terminal characterization and direct fixture readback.
//! Inputs are measured native phasors; this module does not execute a solver.
use crate::{
    Result, coupling,
    raw::Raw,
    t1::{
        circuit::{probe, scalar},
        protocol::{MODEL_REVISION, closed, finite, text},
    },
    validation,
};
use nalgebra::DMatrix;
use num_complex::Complex64 as C;
use serde_json::{Value, json};
pub const TERMINALS: [&str; 4] = ["c", "b", "e", "bn"];
pub const REVISION: &str = "ihp-vbic-terminal-boundary-20260921-v1";
fn single(raw: &Raw, ac: bool) -> Result<()> {
    if raw.is_empty()
        || raw.values().any(|v| {
            v.len() != 1 || !v[0].re.is_finite() || !v[0].im.is_finite() || !ac && v[0].im != 0.
        })
    {
        return Err(
            "Native raw must contain exactly one finite operating point; DC values must be real"
                .into(),
        );
    }
    Ok(())
}
const COMMON: &str = "IHP unchanged VBIC native terminal-network characterization\n.lib \"models/cornerHBT.lib\" hbt_typ\n.temp 27\n.options reltol=1e-9 abstol=1e-15 vntol=1e-12 itl1=200\n";
fn commands(f: &[f64], count: usize, source: &str, file: &str) -> Vec<String> {
    let mut v = vec![];
    for col in 0..count {
        for s in 0..count {
            v.push(format!(
                "alter @{source}{s}[acmag] = {}",
                usize::from(s == col)
            ));
        }
        for (fi, f) in f.iter().enumerate() {
            v.extend([
                format!("ac lin 1 {} {}", scalar(*f), scalar(*f)),
                format!("write {file}_{fi}_{col}.raw all"),
                "destroy $curplot".into(),
            ]);
        }
    }
    v
}
pub fn compile(voltage: &Value, frequencies: &[f64]) -> Result<String> {
    coupling::frequencies(frequencies)?;
    closed(voltage, &TERMINALS)?;
    for n in TERMINALS {
        finite(&voltage[n])?;
    }
    let vbe = finite(&voltage["b"])? - finite(&voltage["e"])?;
    let vce = finite(&voltage["c"])? - finite(&voltage["e"])?;
    if !(0.65..=0.96).contains(&vbe) || !(0.4..=1.6).contains(&vce) {
        return Err("Native boundary bias lies outside the admitted VBIC voltage range".into());
    }
    let mut lines = vec![COMMON.to_owned(), "XQ c b e bn npn13G2 Nx=10".into()];
    for (i, n) in TERMINALS.iter().enumerate() {
        lines.push(format!(
            "VT{i} {n} 0 DC {} AC 0",
            scalar(finite(&voltage[n])?)
        ));
    }
    lines.extend(
        [
            ".control",
            "set filetype=ascii",
            "set numdgt=17",
            "op",
            "write op.raw all",
        ]
        .map(String::from),
    );
    lines.extend(commands(frequencies, 4, "VT", "terminal"));
    lines.extend(["quit", ".endc", ".end", ""].map(String::from));
    Ok(lines.join("\n"))
}
pub fn reference_deck(fixture: &Value, frequencies: &[f64]) -> Result<String> {
    coupling::frequencies(frequencies)?;
    let mut lines = vec![COMMON.to_owned()];
    let parts: Vec<coupling::Element> =
        serde_json::from_value(fixture["elements"].clone()).map_err(|e| e.to_string())?;
    if parts.len() != 11 {
        return Err("Original reference fixture requires its eleven elements".into());
    }
    for e in parts {
        coupling::ports(&[[e.p.clone(), e.n.clone()]])?;
        if !e.value.is_finite()
            || e.value <= 0.
            || !["R", "L", "C"].contains(&e.kind.as_str())
            || !e.id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
            || !e.id.starts_with(&e.kind)
        {
            return Err("Invalid fixed fixture element".into());
        }
        lines.push(format!("{} {} {} {}", e.id, e.p, e.n, scalar(e.value)));
    }
    closed(&fixture["supplies"], &["VCC", "VBIAS"])?;
    for n in ["VCC", "VBIAS"] {
        lines.push(format!(
            "{n}_SOURCE {n} 0 {}",
            scalar(finite(&fixture["supplies"][n])?)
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
    lines.extend(commands(frequencies, 2, "VP", "reference"));
    lines.extend(["quit", ".endc", ".end", ""].map(String::from));
    Ok(lines.join("\n"))
}
pub fn dc(op: &Raw) -> Result<Value> {
    single(op, false)?;
    let mut voltages = json!({});
    let mut currents = json!({});
    let mut total = 0.;
    for (index, name) in TERMINALS.iter().enumerate() {
        voltages[name] = json!(probe(op, &format!("v({name})"))?.re);
        let i = -probe(op, &format!("i(vt{index})"))?.re;
        currents[name] = json!(i);
        total += i;
    }
    let temperature = 27. + probe(op, "v(xq.t)")?.re;
    let vbe = finite(&voltages["b"])? - finite(&voltages["e"])?;
    let vce = finite(&voltages["c"])? - finite(&voltages["e"])?;
    if !temperature.is_finite() || !total.is_finite() {
        return Err("Nonfinite derived terminal DC values".into());
    }
    let mut violations = validation::limits(vbe, vce, finite(&currents["c"])?)?;
    if !(-40. ..=125.).contains(&temperature) {
        violations.push("Junction temperature outside model-valid -40..125 C".into());
    }
    Ok(
        json!({"terminal_voltages_V":voltages,"terminal_currents_into_A":currents,"temperature_C":temperature,"VBE_V":vbe,"VCE_V":vce,"violations":violations,"terminal_KCL_residual_A":total.abs()}),
    )
}
fn frequency(raw: &Raw, target: f64) -> Result<()> {
    single(raw, true)?;
    let observed = probe(raw, "frequency")?;
    if observed.im != 0. {
        return Err("Native AC frequency must be real".into());
    }
    let actual = observed.re;
    if (actual - target).abs() > 1e-12 * target {
        return Err("Native frequency differs from requested frequency".into());
    }
    Ok(())
}
pub fn readback(
    frequencies: &[f64],
    op: &Raw,
    mut read: impl FnMut(usize, usize) -> Result<Raw>,
    solver: &Value,
) -> Result<Value> {
    coupling::frequencies(frequencies)?;
    let dc = dc(op)?;
    if !dc["violations"].as_array().unwrap().is_empty() {
        return Err("Native active block violates its compact-model limits".into());
    }
    let mut voltages = vec![];
    let mut currents = vec![];
    let mut gauges = vec![];
    let mut kcls = vec![];
    for (fi, target) in frequencies.iter().enumerate() {
        let mut voltage = DMatrix::zeros(4, 4);
        let mut current = DMatrix::zeros(4, 4);
        for col in 0..4 {
            let raw = read(fi, col)?;
            frequency(&raw, *target)?;
            for (row, name) in TERMINALS.iter().enumerate() {
                voltage[(row, col)] = probe(&raw, &format!("v({name})"))?;
                current[(row, col)] = -probe(&raw, &format!("i(vt{row})"))?;
            }
        }
        if (0..4).any(|r| {
            (0..4).any(|c| {
                (voltage[(r, c)] - C::new(if r == c { 1. } else { 0. }, 0.)).norm() > 1e-12
            })
        }) {
            return Err("Native independent terminal-voltage basis is incomplete".into());
        }
        let norm = current.norm().max(1e-30);
        let gauge = (0..4)
            .map(|r| (0..4).map(|c| current[(r, c)]).sum::<C>().norm_sqr())
            .sum::<f64>()
            .sqrt()
            / norm;
        let kcl = (0..4)
            .map(|c| (0..4).map(|r| current[(r, c)]).sum::<C>().norm_sqr())
            .sum::<f64>()
            .sqrt()
            / norm;
        if !gauge.is_finite() || !kcl.is_finite() || gauge > 1e-7 || kcl > 1e-7 {
            return Err("Native terminal response violates gauge or electrical KCL".into());
        }
        voltages.push(coupling::encode_matrix(&voltage)?);
        currents.push(coupling::encode_matrix(&current)?);
        gauges.push(gauge);
        kcls.push(kcl);
    }
    Ok(
        json!({"schema":"metahz.rfic-native-terminal-network/1","revision":REVISION,"model_revision":MODEL_REVISION,"solver":solver,"dc":dc,"frequencies_Hz":frequencies,"terminal_order":TERMINALS,"Y_S":currents,"voltage_basis_rms_V":voltages,"current_basis_into_rms_A":currents,"gauge_residual":gauges,"KCL_residual":kcls,"convention":coupling::CONVENTION,"current_direction":coupling::CURRENT_DIRECTION,"coverage":"Unchanged four-terminal npn13G2 Nx=10, including native self-heating and internal substrate parasitics; external access excluded"}),
    )
}
pub fn reference_readback(
    fixture: &Value,
    frequencies: &[f64],
    op: &Raw,
    mut read: impl FnMut(usize, usize) -> Result<Raw>,
    solver: &Value,
) -> Result<Value> {
    coupling::frequencies(frequencies)?;
    single(op, false)?;
    let mut dc = json!({});
    for name in TERMINALS {
        let node = text(&fixture["terminal_nodes"][name])?.to_ascii_lowercase();
        dc[name] = json!(probe(op, &format!("v({node})"))?.re);
    }
    let mut voltages = vec![];
    let mut currents = vec![];
    for (fi, target) in frequencies.iter().enumerate() {
        let mut v = DMatrix::zeros(2, 2);
        let mut i = DMatrix::zeros(2, 2);
        for col in 0..2 {
            let raw = read(fi, col)?;
            frequency(&raw, *target)?;
            for (row, node) in ["rf_in", "rf_out"].iter().enumerate() {
                v[(row, col)] = probe(&raw, &format!("v({node})"))?;
                i[(row, col)] = -probe(&raw, &format!("i(vp{row})"))?;
            }
        }
        voltages.push(v);
        currents.push(i);
    }
    let measured = coupling::measured(&voltages, &currents, &json!(50.), 1e12)?;
    let mut powers = json!({});
    let mut total = 0.;
    for name in ["VCC", "VBIAS"] {
        let node = name.to_ascii_lowercase();
        let power =
            -probe(op, &format!("v({node})"))?.re * probe(op, &format!("i({node}_source)"))?.re;
        if !power.is_finite() {
            return Err("Nonfinite supply power".into());
        }
        powers[name] = json!(power);
        total += power;
    }
    if !total.is_finite() {
        return Err("Nonfinite total DC power".into());
    }
    Ok(
        json!({"solver":solver,"terminal_voltages_V":dc,"S":measured["S"],"supply_powers_delivered_W":powers,"Pdc_total_W":total,"voltage_basis_rms_V":voltages.iter().map(coupling::encode_matrix).collect::<Result<Vec<_>>>()?,"current_basis_into_rms_A":currents.iter().map(coupling::encode_matrix).collect::<Result<Vec<_>>>()?}),
    )
}
