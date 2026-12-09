//! Reproducible retained-design replay and review exports, without an optimizer or native EM solve.
//! Run from the repository root:
//! cargo run -p metaclaw-rfdesign --example filter_stage1 --release --locked --offline -- <output>
use metaclaw_rfdesign::filter;
mod filter_demo_support;
use serde_json::{Value, json};
use std::{f64::consts::PI, fs, path::Path};

const DESIGN_ID: &str = "retained-three-path-seed1-rust-replay";
const RAW_CLOSURE_LIMIT: f64 = 1e-10;
const DISPLAY_CLOSURE_LIMIT: f64 = 2e-7;
const RETAINED_GRID_DB_LIMIT: f64 = 2e-5;

fn read(path: impl AsRef<Path>) -> Result<Value, String> {
    serde_json::from_slice(&fs::read(path).map_err(|e| e.to_string())?).map_err(|e| e.to_string())
}
fn write(path: impl AsRef<Path>, value: &Value) -> Result<(), String> {
    fs::write(
        path,
        serde_json::to_vec_pretty(value).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())
}
fn number(v: &Value) -> f64 {
    v.as_f64()
        .expect("validated finite numeric candidate field")
}
/// The Touchstone export recomputes unrounded complex S from the exact physical design.
fn complex_response(spec: &Value, candidate: &Value) -> Result<Value, String> {
    let (bytes, _, _) = filter::operations::export_candidate(spec, candidate, "s2p")?;
    let text = String::from_utf8(bytes).map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    for line in text
        .lines()
        .filter(|s| !s.starts_with(['!', '#']) && !s.trim().is_empty())
    {
        let cells = line
            .split_whitespace()
            .map(str::parse::<f64>)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| e.to_string())?;
        if cells.len() != 9 {
            return Err("Touchstone row must have frequency and four complex S values".into());
        }
        let reflected = cells[1].powi(2) + cells[2].powi(2);
        let transmitted = cells[3].powi(2) + cells[4].powi(2);
        out.push(json!({"frequency_hz": cells[0], "s11": {"re":cells[1], "im":cells[2]},
            "s21": {"re":cells[3], "im":cells[4]}, "reflected_fraction": reflected,
            "transmitted_fraction": transmitted, "modeled_material_loss_fraction": 1.0-reflected-transmitted,
            "radiation_fraction": null, "radiation_status": "unmodeled"}));
    }
    Ok(Value::Array(out))
}

fn export(out: &Path, spec: &Value, candidate: &Value, stem: &str) -> Result<Value, String> {
    let mut files = Vec::new();
    for fmt in ["s2p", "yaml", "svg", "dxf"] {
        let (bytes, media_type, _) = filter::operations::export_candidate(spec, candidate, fmt)?;
        let name = format!("{stem}.{fmt}");
        fs::write(out.join(&name), &bytes).map_err(|e| e.to_string())?;
        files.push(json!({"path":name,"media_type":media_type,"bytes":bytes.len()}));
    }
    let canonical_name = format!("{stem}.canonical.json");
    write(
        out.join(&canonical_name),
        &json!({"schema":"metaclaw.filter-review-design/1","design_id":candidate["id"],"spec":spec,"candidate":candidate}),
    )?;
    files.push(json!({"path":canonical_name,"media_type":"application/json"}));
    Ok(
        json!({"files":files,"unsupported_formats":["Gerber","Excellon"],"unsupported_reason":"The branched distributed Filter Studio grammar exports Touchstone, YAML, SVG and DXF. Gerber/Excellon from the separate Designer grammar do not establish support for this exact design."}),
    )
}

fn main() -> Result<(), String> {
    let output = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "J:/MetaClaw/Experiments/filter-discovery-20261104/stage1".into());
    let out = Path::new(&output);
    fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let source = Path::new("research/filter_platform/artifacts/filter-studio-three-path-2g45");
    let original_spec = read(source.join("spec.json"))?;
    let retained = read(source.join("best_candidate.json"))?;
    let retained_grid_replay = filter::evaluate(&original_spec, Some(&retained["design"]))?;
    let max_db_difference = |key: &str| -> Result<f64, String> {
        let old = retained[key].as_array().ok_or("retained response absent")?;
        let fresh = retained_grid_replay[key]
            .as_array()
            .ok_or("replay response absent")?;
        if old.len() != fresh.len() {
            return Err("retained grid response count changed".into());
        }
        Ok(old
            .iter()
            .zip(fresh)
            .map(|(a, b)| (number(a) - number(b)).abs())
            .fold(0.0f64, f64::max))
    };
    let retained_s11_difference = max_db_difference("s11_db")?;
    let retained_s21_difference = max_db_difference("s21_db")?;
    if retained_s11_difference > RETAINED_GRID_DB_LIMIT
        || retained_s21_difference > RETAINED_GRID_DB_LIMIT
    {
        return Err(format!(
            "fixed historical design replay exceeds frozen {RETAINED_GRID_DB_LIMIT} dB response agreement"
        ));
    }
    let mut dense_spec = original_spec.clone();
    // Prospective replay check: four times the retained intervals, including every mask edge.
    // This is verification of fixed historical dimensions, not an optimization or a changed mask.
    dense_spec["points"] = json!(701);
    let spec = filter::normalize_spec(&dense_spec)?;
    let mut candidate = filter::evaluate(&spec, Some(&retained["design"]))?;
    candidate["id"] = json!(DESIGN_ID);
    candidate["source"] = json!("fresh_rust_replay_of_retained_dimensions");
    candidate["label"] = json!("Retained seed 1 - fresh Rust circuit replay");
    let raw_closure = number(&candidate["contribution_closure_max_abs"]);
    if !raw_closure.is_finite() || raw_closure > RAW_CLOSURE_LIMIT {
        return Err(format!(
            "unrounded nodal contribution closure exceeds frozen {RAW_CLOSURE_LIMIT}"
        ));
    }
    let complex = complex_response(&spec, &candidate)?;
    let response = complex.as_array().expect("response");
    let paths = candidate["path_contributions"]
        .as_array()
        .expect("contributions");
    let mut vectors = Vec::new();
    let mut display_max = 0.0f64;
    let mut power_closure_max = 0.0f64;
    for (i, point) in response.iter().enumerate() {
        let mut contributions = Vec::new();
        let (mut re, mut im) = (0.0f64, 0.0f64);
        for p in paths {
            let mag = number(&p["magnitude"][i]);
            let phase = number(&p["phase_deg"][i]) * PI / 180.0;
            let (r, q) = (mag * phase.cos(), mag * phase.sin());
            re += r;
            im += q;
            contributions.push(json!({"path":p["path"],"re":r,"im":q,"magnitude":mag,"phase_deg":p["phase_deg"][i]}));
        }
        let residual = ((re - number(&point["s21"]["re"])).powi(2)
            + (im - number(&point["s21"]["im"])).powi(2))
        .sqrt();
        display_max = display_max.max(residual);
        power_closure_max = power_closure_max.max(
            (number(&point["reflected_fraction"])
                + number(&point["transmitted_fraction"])
                + number(&point["modeled_material_loss_fraction"])
                - 1.0)
                .abs(),
        );
        vectors.push(json!({"frequency_hz":point["frequency_hz"],"contributions":contributions,"sum":{"re":re,"im":im},"s21":point["s21"],"display_closure_abs":residual}));
    }
    if display_max > DISPLAY_CLOSURE_LIMIT {
        return Err(format!(
            "rounded-display closure exceeds frozen {DISPLAY_CLOSURE_LIMIT}"
        ));
    }
    let center = (2.4e9 * 2.4835e9f64).sqrt();
    let pb = response
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            (number(&a["frequency_hz"]) - center)
                .abs()
                .total_cmp(&(number(&b["frequency_hz"]) - center).abs())
        })
        .map(|(i, _)| i)
        .expect("passband");
    let notch = response
        .iter()
        .enumerate()
        .filter(|(_, p)| number(&p["frequency_hz"]) < 2.35e9)
        .min_by(|(_, a), (_, b)| {
            let amp = |p: &Value| number(&p["s21"]["re"]).hypot(number(&p["s21"]["im"]));
            amp(a).total_cmp(&amp(b))
        })
        .map(|(i, _)| i)
        .expect("notch");
    let selected = [
        json!({"label":"Passband coherent addition","index":pb,"frequency_hz":response[pb]["frequency_hz"],"vector":vectors[pb],"power":response[pb]}),
        json!({"label":"Lower transmission notch cancellation","index":notch,"frequency_hz":response[notch]["frequency_hz"],"vector":vectors[notch],"power":response[notch]}),
    ];
    let exports = export(out, &spec, &candidate, "selected")?;
    fs::write(
        out.join("schematic.svg"),
        filter_demo_support::schematic(&spec, &candidate, DESIGN_ID),
    )
    .map_err(|e| e.to_string())?;
    fs::copy(out.join("selected.svg"), out.join("copper.svg")).map_err(|e| e.to_string())?;
    let dxf = fs::read(out.join("selected.dxf")).map_err(|e| e.to_string())?;
    let readback = filter::operations::read_candidate_geometry(&dxf, "dxf", Some(&spec))?;
    write(out.join("copper-readback.json"), &readback)?;
    let retained_controls = read(source.join("control_candidates.json"))?;
    let mut controls = Vec::new();
    for (i, c) in retained_controls["controls"]
        .as_array()
        .expect("controls")
        .iter()
        .enumerate()
    {
        let mut control_spec = retained_controls["control_specs"][i].clone();
        control_spec["points"] = json!(701);
        let mut replay = filter::evaluate(&control_spec, Some(&c["design"]))?;
        replay["id"] = json!(format!("retained-control-{i}-rust-replay"));
        replay["source"] = json!("fresh_rust_replay_of_retained_control_dimensions");
        replay["label"] = c["label"].clone();
        let files = export(out, &control_spec, &replay, &format!("control-{i}"))?;
        fs::write(
            out.join(format!("control-{i}-schematic.svg")),
            filter_demo_support::schematic(
                &control_spec,
                &replay,
                replay["id"].as_str().expect("control id"),
            ),
        )
        .map_err(|e| e.to_string())?;
        controls.push(json!({"spec":control_spec,"candidate":replay,"exports":files}));
    }
    let point_count = response.len();
    let replay = json!({"schema":"metaclaw.filter-stage1-replay/1","design_id":DESIGN_ID,
        "execution":"fresh Rust evaluation of historical fixed dimensions; no fresh optimization",
        "historical_source":source.to_string_lossy(),"spec":spec,"candidate":candidate,"complex_response":complex,
        "complex_branch_vectors":vectors,"selected_frequencies":selected,"controls":controls,"exports":exports,
        "checks":{"retained_grid_s11_max_abs_difference_db":retained_s11_difference,
            "retained_grid_s21_max_abs_difference_db":retained_s21_difference,"retained_grid_db_limit":RETAINED_GRID_DB_LIMIT,
            "unrounded_solver_contribution_closure_max_abs":raw_closure,"unrounded_closure_limit":RAW_CLOSURE_LIMIT,
            "rounded_display_contribution_closure_max_abs":display_max,"rounded_display_closure_limit":DISPLAY_CLOSURE_LIMIT,
            "power_accounting_closure_max_abs":power_closure_max,"cad_readback":"passed"},
        "display_precision":"Public candidate contributions are rounded to 9 decimals in magnitude and 6 decimals in degrees; re/im display vectors reconstructed from them. The separate unrounded nodal closure is checked before rounding.",
        "power_accounting":"R=|S11|², T=|S21|², modeled combined conductor+dielectric loss=1-R-T. This is a circuit power accounting identity, not an independent volume-loss integral or measurement. Radiation and other omitted channels are unmodeled, not measured or declared zero.",
        "qualification":"quasi-static circuit-model result; no full-wave solve, fabrication, or measured validation"});
    write(out.join("replay.json"), &replay)?;
    write(
        out.join("RECEIPT.json"),
        &json!({"schema":"metaclaw.filter-stage1-receipt/1","design_id":DESIGN_ID,
        "output":output,"candidate_points":point_count,"nominal_margin_db":replay["candidate"]["objective"]["nominal_margin_db"],
        "worst_corner_margin_db":replay["candidate"]["objective"]["worst_corner_margin_db"],"checks":replay["checks"],
        "selected_frequencies":replay["selected_frequencies"],"qualification":replay["qualification"]}),
    )?;
    println!("{}",serde_json::to_string_pretty(&json!({"output":output,"design_id":DESIGN_ID,"checks":replay["checks"],"nominal_margin_db":replay["candidate"]["objective"]["nominal_margin_db"],"worst_corner_margin_db":replay["candidate"]["objective"]["worst_corner_margin_db"]})).map_err(|e|e.to_string())?);
    Ok(())
}
