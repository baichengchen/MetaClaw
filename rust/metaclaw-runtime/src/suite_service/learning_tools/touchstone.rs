use super::{Result, Value, json};
fn round(v: f64, p: usize) -> f64 {
    format!("{v:.p$}").parse().unwrap_or(v)
}
pub(super) fn parse(body: &Value) -> Result<Value> {
    let text = body["content"]
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .ok_or("Provide non-empty Touchstone text")?;
    let network = metaclaw_contracts::touchstone::parse(text)?;
    if !(1..=2).contains(&network.port_count) || network.frequencies_ghz.is_empty() {
        return Err("Viewer requires a complete one- or two-port S-parameter network".into());
    }
    let (_, hz) =
        metaclaw_contracts::touchstone::parse_with_si_frequencies(text, network.port_count)?;
    let n = hz.len();
    let z0 = network.reference_impedance_ohm;
    let ghz: Vec<_> = network
        .frequencies_ghz
        .iter()
        .map(|v| round(*v, 6))
        .collect();
    let mut result = json!({"n_ports":network.port_count,"freq_hz":hz,"freq_ghz":ghz,"format":network.format,"parameter_type":"S","option_line_seen":text.lines().any(|l|l.trim_start().starts_with('#')),"parse_complete":true,"parse_errors":[],"data_row_count":n,"z0":z0,"n_points":n,"S_matrices":network.s_pairs});
    for (name, row, col) in [("S11", 0, 0), ("S21", 1, 0), ("S12", 0, 1), ("S22", 1, 1)] {
        if row >= network.port_count || col >= network.port_count {
            continue;
        }
        let pairs: Vec<_> = network.s_pairs.iter().map(|s| s[row][col]).collect();
        result[format!("{name}_real")] =
            json!(pairs.iter().map(|p| round(p[0], 6)).collect::<Vec<_>>());
        result[format!("{name}_imag")] =
            json!(pairs.iter().map(|p| round(p[1], 6)).collect::<Vec<_>>());
        result[format!("{name}_mag_db")] = json!(
            pairs
                .iter()
                .map(|p| round(
                    20. * (p[0] * p[0] + p[1] * p[1]).sqrt().max(1e-15).log10(),
                    4
                ))
                .collect::<Vec<_>>()
        );
        result[format!("{name}_phase_deg")] = json!(
            pairs
                .iter()
                .map(|p| round(p[1].atan2(p[0]).to_degrees(), 4))
                .collect::<Vec<_>>()
        );
    }
    let mut zr = Vec::new();
    let mut zi = Vec::new();
    let mut smith = Vec::new();
    for (i, s) in network.s_pairs.iter().enumerate() {
        let [r, j] = s[0][0];
        let d = ((1. - r).powi(2) + j * j).max(1e-30);
        let re = round(z0 * ((1. + r) * (1. - r) - j * j) / d, 4);
        let im = round(z0 * (j * (1. - r) + (1. + r) * j) / d, 4);
        zr.push(re);
        zi.push(im);
        smith.push(json!({"freq_ghz":ghz[i],"S11_real":round(r,6),"S11_imag":round(j,6),"Z_norm_real":round(re/z0,5),"Z_norm_imag":round(im/z0,5)}));
    }
    result["Z11_real"] = json!(zr);
    result["Z11_imag"] = json!(zi);
    result["gamma_real"] = result["S11_real"].clone();
    result["gamma_imag"] = result["S11_imag"].clone();
    result["smith_data"] = json!(smith);
    let db: Vec<_> = result["S11_mag_db"]
        .as_array()
        .ok_or("Missing S11")?
        .iter()
        .filter_map(Value::as_f64)
        .collect();
    let lowest = db
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.total_cmp(b.1))
        .ok_or("Empty S11")?
        .0;
    let below: Vec<_> = db
        .iter()
        .enumerate()
        .filter_map(|(i, v)| (*v <= -10.).then_some(i))
        .collect();
    let mut summary = json!({"min_S11_db":round(db[lowest],2),"max_S11_db":round(db.iter().copied().fold(f64::NEG_INFINITY,f64::max),2),"resonance_freq_ghz":ghz[lowest],"bw_minus10db_ghz":if below.len()>=2{Some(round(ghz[*below.last().unwrap()]-ghz[below[0]],6))}else{None},"n_points":n,"freq_range_ghz":[ghz[0],ghz[n-1]],"z0":z0});
    if let Some(db) = result["S21_mag_db"].as_array() {
        let v: Vec<_> = db.iter().filter_map(Value::as_f64).collect();
        summary["S21_max_db"] = json!(round(
            v.iter().copied().fold(f64::NEG_INFINITY, f64::max),
            2
        ));
        summary["S21_min_db"] = json!(round(v.iter().copied().fold(f64::INFINITY, f64::min), 2));
    }
    result["summary"] = summary;
    Ok(json!({"success":true,"result":result}))
}
