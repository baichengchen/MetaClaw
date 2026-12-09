//! Original augmented-MNA composition. RMS phasors use exp(+j omega t), with
//! currents into each block. No grounding shortcut, conductance or regularizer.
use crate::{
    Result,
    t1::protocol::{closed, finite},
    validation::complex,
};
use nalgebra::DMatrix;
use num_complex::Complex64 as C;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
pub const CONVENTION: &str = "RMS_exp_positive_j_omega_t";
pub const CURRENT_DIRECTION: &str = "into_block";
pub type Port = [String; 2];
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Block {
    pub id: String,
    pub ports: Vec<Port>,
    pub kind: String,
    pub data: Value,
    pub reference_ohm: Value,
    pub convention: String,
    pub current_direction: String,
}
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Element {
    pub id: String,
    pub kind: String,
    pub p: String,
    pub n: String,
    pub value: f64,
}
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Input {
    #[serde(rename = "frequencies_Hz")]
    pub frequencies: Vec<f64>,
    pub blocks: Vec<Block>,
    pub elements: Vec<Element>,
    pub external_ports: Vec<Port>,
    pub reference_ohm: Value,
    pub incident_waves: Option<Value>,
    pub condition_limit: f64,
}
pub fn frequencies(f: &[f64]) -> Result<()> {
    if f.is_empty()
        || f.len() > 65536
        || f.iter().any(|f| !f.is_finite() || *f <= 0.)
        || f.windows(2).any(|f| f[0] >= f[1])
    {
        return Err(
            "Frequencies must be finite, positive, unique and increasing (at most 65536)".into(),
        );
    }
    Ok(())
}
fn node(n: &str) -> bool {
    n == "0"
        || n.len() <= 128
            && n.as_bytes()
                .first()
                .is_some_and(|b| b.is_ascii_alphabetic() || *b == b'_')
            && n.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
}
pub fn ports(p: &[Port]) -> Result<()> {
    if p.is_empty()
        || p.len() > 4096
        || p.iter().any(|p| p[0] == p[1] || p.iter().any(|n| !node(n)))
    {
        return Err("Explicit distinct positive/negative terminal names required".into());
    }
    Ok(())
}
pub fn references(v: &Value, n: usize) -> Result<Vec<f64>> {
    let r = if let Some(a) = v.as_array() {
        if a.len() != n && a.len() != 1 {
            return Err("Port resistance basis differs".into());
        }
        if a.len() == 1 {
            vec![finite(&a[0])?; n]
        } else {
            a.iter().map(finite).collect::<Result<Vec<_>>>()?
        }
    } else {
        vec![finite(v)?; n]
    };
    if r.iter().any(|v| *v <= 0.) {
        return Err("Real positive port reference resistances required".into());
    }
    Ok(r)
}
pub fn decode_complex(v: &Value) -> Result<C> {
    if v.is_number() {
        return Ok(C::new(finite(v)?, 0.));
    }
    closed(v, &["re", "im"])?;
    Ok(C::new(finite(&v["re"])?, finite(&v["im"])?))
}
pub fn decode_matrix(v: &Value, rows: usize, cols: usize) -> Result<DMatrix<C>> {
    if rows.checked_mul(cols).is_none_or(|n| n > 16_777_216) {
        return Err("Network matrix exceeds bounded interface size".into());
    }
    let a = v
        .as_array()
        .filter(|a| a.len() == rows)
        .ok_or("Network row count differs")?;
    let mut m = DMatrix::zeros(rows, cols);
    for (r, row) in a.iter().enumerate() {
        let row = row
            .as_array()
            .filter(|a| a.len() == cols)
            .ok_or("Network column count differs")?;
        for (c, z) in row.iter().enumerate() {
            m[(r, c)] = decode_complex(z)?;
        }
    }
    Ok(m)
}
pub fn encode_matrix(m: &DMatrix<C>) -> Result<Value> {
    if m.iter().any(|z| !z.re.is_finite() || !z.im.is_finite()) {
        return Err("Nonfinite computed network matrix".into());
    }
    Ok(json!(
        (0..m.nrows())
            .map(|r| (0..m.ncols())
                .map(|c| complex(m[(r, c)]))
                .collect::<Vec<_>>())
            .collect::<Vec<_>>()
    ))
}
fn condition(m: DMatrix<C>) -> Result<f64> {
    let svd = m.svd(false, false).singular_values;
    let lo = svd
        .iter()
        .copied()
        .reduce(f64::min)
        .ok_or("Empty network matrix")?;
    let hi = svd.iter().copied().reduce(f64::max).unwrap();
    let c = hi / lo;
    if !c.is_finite() {
        return Err("Network is singular or has nonfinite condition".into());
    }
    Ok(c)
}
/// Recover the full power-wave network from independent measured V/I columns.
pub fn measured(
    voltage: &[DMatrix<C>],
    current: &[DMatrix<C>],
    reference: &Value,
    condition_limit: f64,
) -> Result<Value> {
    if voltage.is_empty()
        || voltage.len() != current.len()
        || !condition_limit.is_finite()
        || condition_limit <= 0.
    {
        return Err("Complete finite measured basis required".into());
    }
    let n = voltage[0].nrows();
    if n == 0
        || n > 4096
        || voltage
            .len()
            .checked_mul(n * n)
            .is_none_or(|n| n > 4_000_000)
    {
        return Err("Measured basis exceeds bounded interface size".into());
    }
    let refs = references(reference, n)?;
    let mut networks = vec![];
    let mut incidents = vec![];
    let mut outgoing = vec![];
    let mut conditions = vec![];
    let mut power_error = 0f64;
    for (v, i) in voltage.iter().zip(current) {
        if v.shape() != (n, n)
            || i.shape() != (n, n)
            || v.iter()
                .chain(i.iter())
                .any(|z| !z.re.is_finite() || !z.im.is_finite())
        {
            return Err("Incomplete independent port observations".into());
        }
        let a = DMatrix::from_fn(n, n, |row, col| {
            (v[(row, col)] + refs[row] * i[(row, col)]) / (2. * refs[row].sqrt())
        });
        let b = DMatrix::from_fn(n, n, |row, col| {
            (v[(row, col)] - refs[row] * i[(row, col)]) / (2. * refs[row].sqrt())
        });
        let cond = condition(a.clone())?;
        if cond > condition_limit {
            return Err("Rank-deficient or ill-conditioned incident-wave basis".into());
        }
        let s = a
            .transpose()
            .lu()
            .solve(&b.transpose())
            .ok_or("Singular incident-wave basis")?
            .transpose();
        for col in 0..n {
            power_error = power_error.max(
                (0..n)
                    .map(|row| {
                        a[(row, col)].norm_sqr()
                            - b[(row, col)].norm_sqr()
                            - (v[(row, col)] * i[(row, col)].conj()).re
                    })
                    .sum::<f64>()
                    .abs(),
            );
        }
        networks.push(encode_matrix(&s)?);
        incidents.push(encode_matrix(&a)?);
        outgoing.push(encode_matrix(&b)?);
        conditions.push(cond);
    }
    if !power_error.is_finite() {
        return Err("Nonfinite measured power identity".into());
    }
    Ok(
        json!({"S":networks,"incident":incidents,"outgoing":outgoing,"condition":conditions,"power_identity_absolute_error_W":power_error}),
    )
}
pub fn checked_solve(
    a: &DMatrix<C>,
    b: &DMatrix<C>,
    condition_limit: f64,
) -> Result<(DMatrix<C>, f64, f64)> {
    if a.nrows() == 0
        || a.nrows() != a.ncols()
        || a.nrows() != b.nrows()
        || b.ncols() == 0
        || a.nrows() > 4096
        || !condition_limit.is_finite()
        || condition_limit <= 0.
        || a.iter()
            .chain(b.iter())
            .any(|z| !z.re.is_finite() || !z.im.is_finite())
    {
        return Err("Invalid bounded finite network equations".into());
    }
    let n = a.nrows();
    let rows = (0..n)
        .map(|r| (0..n).map(|c| a[(r, c)].norm()).fold(0., f64::max))
        .collect::<Vec<_>>();
    if rows.contains(&0.) {
        return Err("Network has a missing equation or floating terminal".into());
    }
    let row_scaled = DMatrix::from_fn(n, n, |r, c| a[(r, c)] / rows[r]);
    let cols = (0..n)
        .map(|c| (0..n).map(|r| row_scaled[(r, c)].norm()).fold(0., f64::max))
        .collect::<Vec<_>>();
    if cols.contains(&0.) {
        return Err("Network has an unconstrained unknown".into());
    }
    let scaled = DMatrix::from_fn(n, n, |r, c| row_scaled[(r, c)] / cols[c]);
    let cond = condition(scaled.clone())?;
    if cond > condition_limit {
        return Err("Network is singular or exceeds the declared condition limit".into());
    }
    let rhs = DMatrix::from_fn(n, b.ncols(), |r, c| b[(r, c)] / rows[r]);
    let x = scaled.lu().solve(&rhs).ok_or("Network solve is singular")?;
    let x = DMatrix::from_fn(n, b.ncols(), |r, c| x[(r, c)] / cols[r]);
    let denominator = a.norm() * x.norm() + b.norm();
    let residual = (a * &x - b).norm() / denominator.max(f64::MIN_POSITIVE);
    if !residual.is_finite()
        || residual > 1e-10
        || x.iter().any(|z| !z.re.is_finite() || !z.im.is_finite())
    {
        return Err("Network equation residual exceeds the declared limit".into());
    }
    Ok((x, cond, residual))
}
fn incidence(ports: &[Port], nodes: &[String]) -> DMatrix<C> {
    let index = nodes
        .iter()
        .enumerate()
        .map(|(i, n)| (n.as_str(), i))
        .collect::<BTreeMap<_, _>>();
    let mut t = DMatrix::zeros(nodes.len(), ports.len());
    for (c, p) in ports.iter().enumerate() {
        for (n, sign) in [(&p[0], 1.), (&p[1], -1.)] {
            if n != "0" {
                t[(index[n.as_str()], c)] += C::new(sign, 0.);
            }
        }
    }
    t
}
fn relation(b: &Block, m: &DMatrix<C>) -> Result<(DMatrix<C>, DMatrix<C>)> {
    let n = b.ports.len();
    let identity = DMatrix::identity(n, n);
    Ok(match b.kind.as_str() {
        "Y" => (-m, identity),
        "Z" => (identity, -m),
        "S" => {
            let roots = references(&b.reference_ohm, n)?
                .into_iter()
                .map(f64::sqrt)
                .collect::<Vec<_>>();
            (
                DMatrix::from_fn(n, n, |r, c| (identity[(r, c)] - m[(r, c)]) / roots[c]),
                DMatrix::from_fn(n, n, |r, c| -(identity[(r, c)] + m[(r, c)]) * roots[c]),
            )
        }
        _ => return Err("Original Y, Z or S network relation required".into()),
    })
}
pub fn compose(input: &Input) -> Result<Value> {
    frequencies(&input.frequencies)?;
    ports(&input.external_ports)?;
    let r = references(&input.reference_ohm, input.external_ports.len())?;
    let mut identities = BTreeSet::new();
    let mut pairs = input.external_ports.clone();
    let mut count = 0usize;
    for b in &input.blocks {
        if b.id.is_empty()
            || b.id.len() > 128
            || !identities.insert(&b.id)
            || !["Y", "Z", "S"].contains(&b.kind.as_str())
            || b.convention != CONVENTION
            || b.current_direction != CURRENT_DIRECTION
        {
            return Err("Invalid or duplicate network identity, relation or convention".into());
        }
        ports(&b.ports)?;
        references(&b.reference_ohm, b.ports.len())?;
        let values = b
            .data
            .as_array()
            .filter(|a| a.len() == input.frequencies.len())
            .ok_or("Complete ordered network matrix required at every frequency")?;
        count = count
            .checked_add(
                values
                    .len()
                    .checked_mul(b.ports.len().pow(2))
                    .ok_or("Network size overflow")?,
            )
            .ok_or("Network size overflow")?;
        if count > 4_000_000 {
            return Err("Network input exceeds four million complex values".into());
        }
        for m in values {
            decode_matrix(m, b.ports.len(), b.ports.len())?;
        }
        pairs.extend(b.ports.iter().cloned());
    }
    for e in &input.elements {
        if e.id.is_empty()
            || !identities.insert(&e.id)
            || !["R", "L", "C", "V"].contains(&e.kind.as_str())
            || !e.value.is_finite()
            || e.value < 0.
            || e.kind == "R" && e.value == 0.
            || e.kind == "V" && e.value != 0.
        {
            return Err("Invalid or repeated passive/zero-AC supply branch".into());
        }
        ports(&[[e.p.clone(), e.n.clone()]])?;
        pairs.push([e.p.clone(), e.n.clone()]);
    }
    let nodes = pairs
        .iter()
        .flat_map(|p| p.iter())
        .filter(|n| n.as_str() != "0")
        .cloned()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect::<Vec<_>>();
    let n = nodes.len();
    let nv = input.blocks.iter().map(|b| b.ports.len()).sum::<usize>();
    let constraints = input
        .elements
        .iter()
        .filter(|e| e.kind == "V" || e.kind == "L" && e.value == 0.)
        .count();
    let size = n
        .checked_add(nv)
        .and_then(|n| n.checked_add(constraints))
        .ok_or("Network size overflow")?;
    if size == 0 || size > 4096 {
        return Err("MNA scope is empty or exceeds the bounded interface size".into());
    }
    if input
        .frequencies
        .len()
        .checked_mul(n + 4 * nv + input.external_ports.len())
        .and_then(|n| n.checked_mul(input.external_ports.len()))
        .is_none_or(|n| n > 4_000_000)
    {
        return Err("Network output exceeds four million complex values".into());
    }
    let te = incidence(&input.external_ports, &nodes);
    let ts = input
        .blocks
        .iter()
        .map(|b| incidence(&b.ports, &nodes))
        .collect::<Vec<_>>();
    let mut node_basis = vec![];
    let mut external_s = vec![];
    let mut conditions = vec![];
    let mut residuals = vec![];
    let mut interfaces = BTreeMap::new();
    for b in &input.blocks {
        interfaces.insert(b.id.clone(),json!({"voltage_rms_V":[],"current_into_rms_A":[],"incident_sqrt_W":[],"outgoing_sqrt_W":[]}));
    }
    for (fi, frequency) in input.frequencies.iter().enumerate() {
        let mut a = DMatrix::zeros(size, size);
        let mut rhs = DMatrix::zeros(size, r.len());
        for row in 0..n {
            for c in 0..r.len() {
                rhs[(row, c)] = te[(row, c)] * (2. / r[c].sqrt());
            }
            for col in 0..n {
                a[(row, col)] = (0..r.len())
                    .map(|c| te[(row, c)] / r[c] * te[(col, c)])
                    .sum();
            }
        }
        let mut cursor = n;
        for (b, t) in input.blocks.iter().zip(&ts) {
            let count = b.ports.len();
            let matrix = decode_matrix(&b.data[fi], count, count)?;
            let (mv, mi) = relation(b, &matrix)?;
            let lower = mv * t.transpose();
            for row in 0..n {
                for col in 0..count {
                    a[(row, cursor + col)] = t[(row, col)];
                }
            }
            for row in 0..count {
                for col in 0..n {
                    a[(cursor + row, col)] = lower[(row, col)];
                }
                for col in 0..count {
                    a[(cursor + row, cursor + col)] = mi[(row, col)];
                }
            }
            cursor += count;
        }
        for e in &input.elements {
            let t = incidence(&[[e.p.clone(), e.n.clone()]], &nodes);
            if e.kind == "V" || e.kind == "L" && e.value == 0. {
                for row in 0..n {
                    a[(row, cursor)] = t[(row, 0)];
                    a[(cursor, row)] = t[(row, 0)];
                }
                cursor += 1;
            } else {
                let y = match e.kind.as_str() {
                    "R" => C::new(1. / e.value, 0.),
                    "C" => C::new(0., 2. * std::f64::consts::PI * frequency * e.value),
                    _ => {
                        C::new(1., 0.) / C::new(0., 2. * std::f64::consts::PI * frequency * e.value)
                    }
                };
                for row in 0..n {
                    for col in 0..n {
                        a[(row, col)] += y * t[(row, 0)] * t[(col, 0)];
                    }
                }
            }
        }
        let (x, condition, residual) = checked_solve(&a, &rhs, input.condition_limit)?;
        let xn = x.rows(0, n).into_owned();
        let v = te.transpose() * &xn;
        let i = DMatrix::from_fn(r.len(), r.len(), |row, col| {
            (C::new(if row == col { 2. * r[row].sqrt() } else { 0. }, 0.) - v[(row, col)]) / r[row]
        });
        external_s.push(encode_matrix(&DMatrix::from_fn(
            r.len(),
            r.len(),
            |row, col| (v[(row, col)] - r[row] * i[(row, col)]) / (2. * r[row].sqrt()),
        ))?);
        node_basis.push(encode_matrix(&xn)?);
        conditions.push(condition);
        residuals.push(residual);
        cursor = n;
        for (b, t) in input.blocks.iter().zip(&ts) {
            let count = b.ports.len();
            let vb = t.transpose() * &xn;
            let ib = x.rows(cursor, count).into_owned();
            let roots = references(&b.reference_ohm, count)?
                .into_iter()
                .map(f64::sqrt)
                .collect::<Vec<_>>();
            let incident = DMatrix::from_fn(count, r.len(), |row, col| {
                (vb[(row, col)] / roots[row] + roots[row] * ib[(row, col)]) / 2.
            });
            let outgoing = DMatrix::from_fn(count, r.len(), |row, col| {
                (vb[(row, col)] / roots[row] - roots[row] * ib[(row, col)]) / 2.
            });
            for (key, m) in [
                ("voltage_rms_V", vb),
                ("current_into_rms_A", ib),
                ("incident_sqrt_W", incident),
                ("outgoing_sqrt_W", outgoing),
            ] {
                interfaces.get_mut(&b.id).unwrap()[key]
                    .as_array_mut()
                    .unwrap()
                    .push(encode_matrix(&m)?);
            }
            cursor += count;
        }
    }
    let mut result = json!({"frequencies_Hz":input.frequencies,"S":external_s,"node_order":nodes,"node_voltage_basis_rms_V":node_basis,"interfaces":interfaces,"equilibrated_condition":conditions,"normalized_residual":residuals,"convention":CONVENTION,"external_port_order":input.external_ports});
    if let Some(incident) = &input.incident_waves {
        let incident = decode_matrix(incident, input.frequencies.len(), r.len())?;
        let mut excited = json!({});
        for b in &input.blocks {
            for key in [
                "voltage_rms_V",
                "current_into_rms_A",
                "incident_sqrt_W",
                "outgoing_sqrt_W",
            ] {
                let mut frames = vec![];
                for fi in 0..input.frequencies.len() {
                    let m = decode_matrix(
                        &result["interfaces"][&b.id][key][fi],
                        b.ports.len(),
                        r.len(),
                    )?;
                    let frame = DMatrix::from_fn(1, b.ports.len(), |_, row| {
                        (0..r.len())
                            .map(|col| m[(row, col)] * incident[(fi, col)])
                            .sum()
                    });
                    frames.push(encode_matrix(&frame)?[0].clone());
                }
                excited[&b.id][key] = json!(frames);
            }
        }
        result["excited_interfaces"] = excited;
    }
    Ok(result)
}
