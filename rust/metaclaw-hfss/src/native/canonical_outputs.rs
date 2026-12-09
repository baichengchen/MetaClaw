//! Complete original filter/hollow-cell network and named S11 exports. These
//! preserve observed native default sources, including grouped Floquet modes.
use super::{
    scene,
    scripting::{Client, Positional},
    wire as w,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    io::{Read, Write},
    path::Path,
};
pub const SCHEMA: &str = "metaclaw.hfss.canonical-design-outputs/1";
pub const RESULT_SCHEMA: &str = "metaclaw.hfss.canonical-design-output-result/1";
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub schema: String,
    pub scene: scene::Preparation,
    pub original_solve_id: String,
    pub output_scope: String,
    /// Actual original native source readback, not invented default amplitudes.
    pub expected_source: Value,
    pub matrix_port_names: Vec<String>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Plan {
    pub original_solve_id: String,
    pub solution: String,
    pub network_file: String,
    pub csv_file: String,
    pub report_name: String,
    pub expression: String,
    pub port_names: Vec<String>,
    pub frequencies_hz: Vec<f64>,
}
impl Request {
    pub fn plan(&self) -> Result<Plan, String> {
        if self.schema != SCHEMA
            || self.output_scope != "all_declared_canonical_network_outputs"
            || !crate::protocol::is_identifier(&self.original_solve_id)
        {
            return Err(
                "Exact canonical output schema, complete scope and original solve required".into(),
            );
        }
        let p = self.scene.plan()?;
        let policy = p
            .canonical
            .as_ref()
            .ok_or("Original canonical family required")?;
        scene::validate_source(&p, &self.expected_source)?;
        let allowed = if policy.kind == "planar_filter" {
            vec![vec!["P1", "P2"], vec!["P1:1", "P2:1"]]
        } else {
            vec![vec!["P1:1", "P1:2"]]
        };
        if !allowed.iter().any(|a| *a == self.matrix_port_names) {
            return Err("Canonical original network matrix order or modes differ".into());
        }
        let sw = &p.setup.sweeps[0];
        Ok(Plan {
            original_solve_id: self.original_solve_id.clone(),
            solution: format!("{} : {}", p.setup.id, sw.name),
            network_file: format!("{}_full_network_0.s2p", p.setup.id),
            csv_file: "Design_S11.csv".into(),
            report_name: "MetaClaw_Canonical_S11".into(),
            expression: format!(
                "dB(S({},{}))",
                self.matrix_port_names[0], self.matrix_port_names[0]
            ),
            port_names: self.matrix_port_names.clone(),
            frequencies_hz: (0..sw.points)
                .map(|i| {
                    sw.start_hz + (sw.stop_hz - sw.start_hz) * i as f64 / (sw.points - 1) as f64
                })
                .collect(),
        })
    }
    pub fn validate_source(&self, source: &Value) -> Result<(), String> {
        scene::validate_source(&self.scene.plan()?, source)?;
        if !super::saved_outputs::source_readback_equal(source, &self.expected_source) {
            return Err(
                "Observed native source defaults differ from original bound solution".into(),
            );
        }
        Ok(())
    }
    pub fn network_arguments(&self, path: &Path) -> Result<Positional, String> {
        let p = self.plan()?;
        Ok(Positional(vec![
            json!(""),
            json!([p.solution.replace(" : ", ":")]),
            json!(3),
            json!(path
                .to_str()
                .ok_or("Native output path encoding")?
                .replace('\\', "/")),
            json!(["all"]),
            json!(false),
            json!(50),
            json!("S"),
            json!(-1),
            json!(0),
            json!(15),
            json!(false),
            json!(true),
            json!(false),
        ]))
    }
    pub fn report_arguments(&self) -> Result<Positional, String> {
        let p = self.plan()?;
        Ok(Positional(vec![
            json!(p.report_name),
            json!("Modal Solution Data"),
            json!("Rectangular Plot"),
            json!(p.solution),
            json!(["Domain:=", "Sweep"]),
            json!(["Freq:=", ["All"]]),
            json!(["X Component:=", "Freq", "Y Component:=", [p.expression]]),
        ]))
    }
}
fn text(path: &Path, limit: u64) -> Result<String, String> {
    super::reject_links(path)?;
    let mut bytes = vec![];
    std::fs::File::open(path)
        .map_err(|e| e.to_string())?
        .take(limit + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    if bytes.len() as u64 > limit {
        return Err("Canonical output exceeds byte bound".into());
    }
    String::from_utf8(bytes).map_err(|e| e.to_string())
}
fn save(path: &Path, value: &Value) -> Result<(), String> {
    let mut f = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| e.to_string())?;
    serde_json::to_writer(&mut f, value).map_err(|e| e.to_string())?;
    f.write_all(b"\n").map_err(|e| e.to_string())?;
    f.sync_all().map_err(|e| e.to_string())
}
pub fn files(request: &Request) -> Result<Vec<(String, String)>, String> {
    let p = request.plan()?;
    Ok(vec![
        (
            "production_native_saved_canonical_network".into(),
            "CANONICAL_OUTPUTS.json".into(),
        ),
        ("native_s".into(), p.network_file),
        ("native_s11_db".into(), p.csv_file),
        ("source_before".into(), "SOURCE_BEFORE.json".into()),
        ("source_after".into(), "SOURCE_AFTER.json".into()),
    ])
}
pub fn parse_s11(text: &str, p: &Plan) -> Result<Vec<f64>, String> {
    let mut lines = text
        .trim_start_matches('\u{feff}')
        .lines()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let header = lines.next().ok_or("S11 CSV header absent")?;
    let split = |line: &str| -> Result<Vec<String>, String> { super::far_field::cells(line, ',') };
    let columns = split(header)?;
    if columns.len() != 2 || columns[1] != format!("{} []", p.expression) {
        return Err("Native named S11 expression/column differs".into());
    }
    let unit = columns[0]
        .strip_prefix("Freq [")
        .and_then(|v| v.strip_suffix(']'))
        .ok_or("S11 frequency column units absent")?;
    let scale = match unit {
        "Hz" => 1.,
        "kHz" => 1e3,
        "MHz" => 1e6,
        "GHz" => 1e9,
        _ => return Err("Unsupported native S11 frequency units".into()),
    };
    let mut values = vec![];
    for (i, line) in lines.enumerate() {
        let row = split(line)?;
        if row.len() != 2 || i >= p.frequencies_hz.len() {
            return Err("S11 row count/shape differs".into());
        }
        let f = super::power::parse_scalar(&row[0])? * scale;
        let value = super::power::parse_scalar(&row[1])?;
        if !f.is_finite()
            || !value.is_finite()
            || (f - p.frequencies_hz[i]).abs() > 1e-9 * f.abs().max(1.)
        {
            return Err("S11 exact ordered frequency differs or value nonfinite".into());
        }
        values.push(value);
    }
    if values.len() != p.frequencies_hz.len() {
        return Err("S11 frequency coverage incomplete".into());
    }
    Ok(values)
}
pub fn capture(
    root: &Path,
    request: &Request,
    before: &Value,
    after: &Value,
) -> Result<Value, String> {
    let p = request.plan()?;
    request.validate_source(before)?;
    request.validate_source(after)?;
    let (network, raw) = super::touchstone::ReadRequest {
        exports_root: root.join("exports"),
        relative_file: p.network_file.clone(),
        expected_port_count: 2,
        expected_port_names: Some(p.port_names.clone()),
        expected_frequencies_hz: p.frequencies_hz.clone(),
        require_native_medium_rows: true,
        declared_original_solve_id: p.original_solve_id.clone(),
        declared_solution: p.solution.replace(" : ", ":"),
    }
    .read()
    .map_err(|e| e.message)?;
    if network.format != "MA" || network.reference_impedance_ohm != 50. {
        return Err("Original native MA/50ohm export contract differs".into());
    }
    let csv = text(&root.join("exports").join(&p.csv_file), 512 * 1024)?;
    let s11 = parse_s11(&csv, &p)?;
    Ok(
        json!({"schema":RESULT_SCHEMA,"request":request,"plan":p,"network":network,"s11_db":s11,"raw_network":raw,"raw_s11_csv":csv,"source_before":before,"source_after":after,"original_solve_id":request.original_solve_id,"output_scope":request.output_scope,"all_declared_outputs":true,"fresh_solve":false,"analyze_calls":0,"independent_reference_qualification":false}),
    )
}
pub fn verify_saved(root: &Path, request: &Request, result: &Value) -> Result<(), String> {
    let saved: Value = serde_json::from_str(&text(
        &root.join("exports/CANONICAL_OUTPUTS.json"),
        4 * 1024 * 1024,
    )?)
    .map_err(|e| e.to_string())?;
    if saved != *result {
        return Err("Canonical output receipt changed".into());
    }
    for (f, key) in [
        ("SOURCE_BEFORE.json", "source_before"),
        ("SOURCE_AFTER.json", "source_after"),
    ] {
        let value: Value = serde_json::from_str(&text(&root.join("exports").join(f), 65536)?)
            .map_err(|e| e.to_string())?;
        if value != saved[key] {
            return Err("Canonical saved native source changed".into());
        }
    }
    if capture(
        root,
        request,
        &saved["source_before"],
        &saved["source_after"],
    )? != saved
    {
        return Err("Canonical scientific artifact or owner changed".into());
    }
    Ok(())
}
pub async fn extract(
    c: &mut Client,
    design: &w::Service,
    root: &Path,
    request: &Request,
) -> Result<Value, String> {
    use w::Method as M;
    let p = request.plan()?;
    super::reject_links(root)?;
    let out = root.join("exports");
    std::fs::create_dir(&out).map_err(|e| e.to_string())?;
    let module: w::Returned = c.call(design, M::GetModule, w::text("Solutions")).await?;
    let solutions = module.service("aedt.module.Native")?;
    let before = super::saved_outputs::source(c, &solutions).await?;
    save(&out.join("SOURCE_BEFORE.json"), &before)?;
    request.validate_source(&before)?;
    let network = out.join(&p.network_file);
    super::network::dispatch(
        c,
        &solutions,
        &network,
        request.network_arguments(&network)?,
    )
    .await?;
    let module: w::Returned = c.call(design, M::GetModule, w::text("ReportSetup")).await?;
    let reports = module.service("aedt.module.Native")?;
    let names: w::Returned = c.call(&reports, M::GetAllReportNames, w::Empty {}).await?;
    let names = names.array()?;
    if names
        .as_array()
        .is_none_or(|a| a.contains(&json!(p.report_name)))
    {
        return Err("Named S11 report exists or native report roster missing; no overwrite".into());
    }
    let _: w::Empty = c
        .call(&reports, M::CreateReport, request.report_arguments()?)
        .await?;
    let csv = out.join(&p.csv_file);
    let exported: Result<w::Empty, String> = c
        .call(
            &reports,
            M::ExportToFile,
            Positional(vec![json!(p.report_name), json!(csv), json!(false)]),
        )
        .await;
    // Attempt explicit cleanup even when export fails. Only this operation's
    // new report is removed; the owned project copy is never saved.
    let cleanup: Result<w::Empty, String> = c
        .call(
            &reports,
            M::DeleteReports,
            Positional(vec![json!([p.report_name])]),
        )
        .await;
    match (exported, cleanup) {
        (Ok(_), Ok(_)) => {}
        (Err(error), Ok(_)) => return Err(error),
        (result, Err(error)) => {
            return Err(format!(
                "Report outcome {}; owned cleanup failed: {error}",
                result.err().unwrap_or_else(|| "exported".into())
            ));
        }
    }
    let names: w::Returned = c.call(&reports, M::GetAllReportNames, w::Empty {}).await?;
    if names
        .array()?
        .as_array()
        .is_none_or(|a| a.contains(&json!(p.report_name)))
    {
        return Err("Owned canonical report cleanup unverified".into());
    }
    for file in [&network, &csv] {
        super::reject_links(file)?;
        std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(file)
            .map_err(|e| e.to_string())?
            .sync_all()
            .map_err(|e| e.to_string())?;
    }
    let after = super::saved_outputs::source(c, &solutions).await?;
    save(&out.join("SOURCE_AFTER.json"), &after)?;
    let result = capture(root, request, &before, &after)?;
    save(&out.join("CANONICAL_OUTPUTS.json"), &result)?;
    verify_saved(root, request, &result)?;
    Ok(result)
}
pub fn admit(input: &super::retained::Inspection, native: &Value) -> Result<Value, String> {
    input.validate()?;
    input.verify_saved_scene(native)?;
    let request = input
        .canonical_outputs
        .as_ref()
        .ok_or("Canonical outputs absent")?;
    let readback = &native["readback"];
    if native["success"] != true
        || native["analyze_calls"] != 0
        || readback["source_project"] != json!(input.source_project)
        || readback["design"] != input.design_name
        || readback["source_byte_identical_after_readback"] != true
    {
        return Err("Canonical output native ownership differs".into());
    }
    let result = &readback["canonical_outputs"];
    verify_saved(&input.run_root, request, result)?;
    Ok(
        json!({"schema":RESULT_SCHEMA,"output_scope":request.output_scope,"original_solve_id":request.original_solve_id,"network":result["network"],"s11_db":result["s11_db"],"all_declared_outputs":true,"fresh_solve":false,"analyze_calls":0,"independent_reference_qualification":false}),
    )
}
