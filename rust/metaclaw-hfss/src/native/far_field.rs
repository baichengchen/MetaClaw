//! Original procedural antenna report selection and bounded native CSV export.
//! A report is saved-solution postprocessing, never a new solve or power proof.
use super::{
    radiation::Sphere,
    scene,
    scripting::{Client, Positional},
    wire as w,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{io::Read, path::Path};
/// Only this temporary report in the operation's owned project copy is removed.
/// The original user's Directivity report is never overwritten or deleted.
pub const OWNED_REPORT: &str = "MetaClaw_Extract_Directivity";

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub scene: scene::Preparation,
    pub output_index: usize,
    pub original_solve_id: String,
    pub output_scope: String,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Plan {
    pub original_solve_id: String,
    pub output_index: usize,
    pub report_name: String,
    pub expression: String,
    pub solution: String,
    pub frequency_hz: f64,
    pub frequency_expression: String,
    pub source_context: String,
    pub sphere: Sphere,
    pub theta_deg: Vec<f64>,
    pub phi_deg: Vec<f64>,
}
fn samples(range: [f64; 3]) -> Result<Vec<f64>, String> {
    let count = (range[1] - range[0]) / range[2];
    if !count.is_finite() || count < 1. || count > 10000. || (count - count.round()).abs() > 1e-9 {
        return Err("Far-field grid must have exact bounded integral step count".into());
    }
    Ok((0..=count.round() as usize)
        .map(|i| range[0] + i as f64 * range[2])
        .collect())
}
impl Request {
    pub fn plan(&self) -> Result<Plan, String> {
        if self.output_scope != "far_field_directivity_only"
            || !crate::protocol::is_identifier(&self.original_solve_id)
        {
            return Err("Explicit original solve and directivity-only scope required".into());
        }
        let plan = self.scene.plan()?;
        if plan.unit_cell.is_some() || plan.ports.len() != 1 {
            return Err("Original single-mode procedural antenna report required".into());
        }
        let output = plan
            .requested_outputs
            .as_array()
            .and_then(|v| v.get(self.output_index))
            .ok_or("Original far-field output index missing")?;
        let sphere = Sphere::from_output(output)?;
        if !plan.far_field_spheres.contains(&sphere) {
            return Err("Selected radiation sphere absent from source plan".into());
        }
        let theta_deg = samples(sphere.theta_deg)?;
        let phi_deg = samples(sphere.phi_deg)?;
        if theta_deg
            .len()
            .checked_mul(phi_deg.len())
            .is_none_or(|n| n > 200_000)
        {
            return Err(
                "Declared far-field grid exceeds 200000 samples; no coarsening performed".into(),
            );
        }
        let f = &self.scene.simir["studies"][0]["frequency"];
        let unit = f["unit"]
            .as_str()
            .ok_or("Explicit source frequency unit required")?;
        let number = f["value"]
            .as_f64()
            .ok_or("Literal source frequency required")?;
        let scale = match unit {
            "Hz" => 1.,
            "kHz" => 1e3,
            "MHz" => 1e6,
            "GHz" => 1e9,
            _ => return Err("Unsupported source frequency unit".into()),
        };
        if number * scale != plan.setup.frequency_hz {
            return Err("Report frequency differs from source adaptive solution".into());
        }
        let literal = if number.fract() == 0. {
            format!("{number:.1}")
        } else {
            number.to_string()
        };
        Ok(Plan {
            original_solve_id: self.original_solve_id.clone(),
            output_index: self.output_index,
            report_name: "Directivity".into(),
            expression: "db(DirectivityTotal)".into(),
            solution: format!("{} : LastAdaptive", plan.setup.id),
            frequency_hz: plan.setup.frequency_hz,
            frequency_expression: format!("{literal}{unit}"),
            source_context: format!("{}:1", plan.ports[0].id),
            sphere,
            theta_deg,
            phi_deg,
        })
    }
}
impl Plan {
    pub fn arguments(&self) -> Value {
        json!([
            self.report_name,
            "Far Fields",
            "Radiation Pattern",
            self.solution,
            [
                "Context:=",
                self.sphere.name,
                "SourceContext:=",
                self.source_context
            ],
            [
                "Phi:=",
                ["All"],
                "Theta:=",
                ["All"],
                "Freq:=",
                [self.frequency_expression]
            ],
            [
                "Ang Component:=",
                "Phi",
                "Mag Component:=",
                [self.expression]
            ]
        ])
    }
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Pattern {
    pub frequency_hz: f64,
    pub quantity: String,
    pub units: String,
    /// Phi outer, Theta inner; values are unmodified native decibels.
    pub values_db: Vec<Vec<f64>>,
    pub theta_deg: Vec<f64>,
    pub phi_deg: Vec<f64>,
    pub csv_layout: String,
    pub fresh_solve: bool,
    pub independent_reference_qualification: bool,
}
pub(super) fn cells(line: &str, delimiter: char) -> Result<Vec<String>, String> {
    if line.len() > 1024 * 1024 || line.contains('\0') {
        return Err("Bounded native CSV line required".into());
    }
    let mut out = vec![];
    let mut value = String::new();
    let mut it = line.chars().peekable();
    let mut quoted = false;
    let mut closed = false;
    while let Some(c) = it.next() {
        if quoted {
            if c == '"' {
                if it.peek() == Some(&'"') {
                    it.next();
                    value.push('"');
                } else {
                    quoted = false;
                    closed = true;
                }
            } else {
                value.push(c);
            }
        } else if c == delimiter {
            out.push(value.trim().into());
            value.clear();
            closed = false;
        } else if c == '"' {
            if closed || !value.trim().is_empty() {
                return Err("Malformed CSV quoting".into());
            }
            value.clear();
            quoted = true;
        } else if closed && !c.is_whitespace() {
            return Err("Content after quoted CSV cell".into());
        } else {
            value.push(c);
        }
    }
    if quoted {
        return Err("Unterminated CSV quote".into());
    }
    out.push(value.trim().into());
    if out.iter().any(String::is_empty) {
        return Err("Empty native CSV cell".into());
    }
    Ok(out)
}
fn number(s: &str) -> Result<f64, String> {
    super::power::parse_scalar(s)
}
fn frequency(s: &str) -> Result<f64, String> {
    let value = super::quantity::converted(s, "Hz", false)?;
    if value <= 0. {
        return Err("Explicit positive native frequency required".into());
    }
    Ok(value)
}

fn index(value: f64, axis: &[f64]) -> Result<usize, String> {
    let matches: Vec<_> = axis
        .iter()
        .enumerate()
        .filter(|(_, v)| (value - **v).abs() <= 1e-9)
        .map(|(i, _)| i)
        .collect();
    if matches.len() != 1 {
        return Err("CSV angle outside exact requested sampling grid".into());
    }
    Ok(matches[0])
}
pub fn parse_csv(text: &str, plan: &Plan) -> Result<Pattern, String> {
    if text.is_empty() || text.len() > 16 * 1024 * 1024 {
        return Err("Bounded nonempty native far-field CSV required".into());
    }
    plan.sphere.validate()?;
    if plan.theta_deg != samples(plan.sphere.theta_deg)?
        || plan.phi_deg != samples(plan.sphere.phi_deg)?
        || plan.expression != "db(DirectivityTotal)"
        || !plan.frequency_hz.is_finite()
        || plan.frequency_hz <= 0.
        || plan.theta_deg.len() * plan.phi_deg.len() > 200000
    {
        return Err("Exact declared directivity sampling plan required".into());
    }
    let mut lines = text
        .trim_start_matches('\u{feff}')
        .lines()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let head = lines.next().ok_or("Missing far-field CSV header")?;
    let delimiter = if head.matches(';').count() > head.matches(',').count() {
        ';'
    } else {
        ','
    };
    let header = cells(head, delimiter)?;
    let quantity = "dB(DirectivityTotal) []";
    let mut values = vec![vec![None; plan.theta_deg.len()]; plan.phi_deg.len()];
    let layout = if header.len() == 4
        && header[1] == "Theta [deg]"
        && header[2] == "Phi [deg]"
        && header[3] == quantity
    {
        let unit = header[0]
            .strip_prefix("Freq [")
            .and_then(|v| v.strip_suffix(']'))
            .ok_or("Explicit CSV frequency header required")?;
        for line in lines {
            let row = cells(line, delimiter)?;
            if row.len() != 4 {
                return Err("Far-field CSV row length differs".into());
            }
            let f = frequency(&format!("{}{unit}", row[0]))?;
            if (f - plan.frequency_hz).abs() > plan.frequency_hz * 1e-12 {
                return Err("CSV frequency differs from requested solve".into());
            }
            let t = index(number(&row[1])?, &plan.theta_deg)?;
            let p = index(number(&row[2])?, &plan.phi_deg)?;
            if values[p][t].replace(number(&row[3])?).is_some() {
                return Err("Duplicate far-field direction".into());
            }
        }
        "native_long"
    } else if header.first().is_some_and(|h| h == "Phi [deg]")
        && header.len() == plan.theta_deg.len() + 1
    {
        for (i, h) in header.iter().skip(1).enumerate() {
            let suffix = h
                .strip_prefix(&format!("{quantity} - Freq='"))
                .ok_or("Wrong trace quantity")?;
            let (f, t) = suffix
                .split_once("' Theta='")
                .ok_or("Explicit trace frequency/theta required")?;
            let t = t
                .strip_suffix("deg'")
                .ok_or("Trace angle must use degrees")?;
            if (frequency(f)? - plan.frequency_hz).abs() > plan.frequency_hz * 1e-12
                || index(number(t)?, &plan.theta_deg)? != i
            {
                return Err("Native trace ordering or frequency differs".into());
            }
        }
        for (count, line) in lines.enumerate() {
            let row = cells(line, delimiter)?;
            if row.len() != header.len()
                || count >= plan.phi_deg.len()
                || index(number(&row[0])?, &plan.phi_deg)? != count
            {
                return Err("Native wide row order or count differs".into());
            }
            for (t, v) in row.iter().skip(1).enumerate() {
                values[count][t] = Some(number(v)?);
            }
        }
        "native_wide"
    } else {
        return Err("Unsupported or mismatched native directivity CSV headers".into());
    };
    let values_db = values
        .into_iter()
        .map(|row| {
            row.into_iter()
                .map(|v| v.ok_or("Required far-field direction missing".to_string()))
                .collect::<Result<Vec<_>, _>>()
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Pattern {
        frequency_hz: plan.frequency_hz,
        quantity: "DirectivityTotal".into(),
        units: "dB".into(),
        values_db,
        theta_deg: plan.theta_deg.clone(),
        phi_deg: plan.phi_deg.clone(),
        csv_layout: layout.into(),
        fresh_solve: false,
        independent_reference_qualification: false,
    })
}

/// Native ReportSetup primitive. Owning worker must first verify the retained
/// solved scene and its saved radiation sphere. No construction/Analyze here.
pub async fn export(
    client: &mut Client,
    design: &w::Service,
    root: &Path,
    request: &Request,
) -> Result<Value, String> {
    let plan = request.plan()?;
    let physical = request.scene.plan()?;
    super::reject_links(root)?;
    if !root.is_absolute() || !root.is_dir() {
        return Err("Owned absolute report directory required".into());
    }
    let path = root.join(format!("{}.csv", plan.report_name));
    if path.exists() {
        return Err("Existing far-field output refused".into());
    }
    let sol: w::Returned = client
        .call(design, w::Method::GetModule, w::text("Solutions"))
        .await?;
    let sol = sol.service("aedt.module.Native")?;
    let before = super::saved_outputs::source(client, &sol).await?;
    scene::validate_source(&physical, &before)?;
    let reports: w::Returned = client
        .call(design, w::Method::GetModule, w::text("ReportSetup"))
        .await?;
    let reports = reports.service("aedt.module.Native")?;
    let names: w::Returned = client
        .call(&reports, w::Method::GetAllReportNames, w::Empty {})
        .await?;
    let names = names.array()?;
    let names = names
        .as_array()
        .ok_or("Native report inventory must be an array")?;
    if names.iter().any(|v| v.as_str().is_none()) {
        return Err("Native report inventory contains a non-text name".into());
    }
    if names.iter().any(|v| v.as_str() == Some(OWNED_REPORT)) {
        return Err("Report name already exists; owned report will not overwrite it".into());
    }
    let mut arguments = plan.arguments();
    arguments[0] = json!(OWNED_REPORT);
    let _: w::Empty = client
        .call(
            &reports,
            w::Method::CreateReport,
            Positional(arguments.as_array().expect("constructed").clone()),
        )
        .await?;
    let result=async {
        let _:w::Empty=client.call(&reports,w::Method::ExportToFile,Positional(vec![json!(OWNED_REPORT),json!(path),json!(false)])).await?;
        super::reject_links(&path)?;let mut file=std::fs::File::open(&path).map_err(|e|e.to_string())?;
        let before_file=file.metadata().map_err(|e|e.to_string())?;
        if before_file.len()==0 || before_file.len()>16*1024*1024{return Err("Native CSV missing or exceeds 16 MiB".into());}
        let mut text=String::new();(&mut file).take(16*1024*1024+1).read_to_string(&mut text).map_err(|e|e.to_string())?;
        let after_file=file.metadata().map_err(|e|e.to_string())?;
        if before_file.len()!=after_file.len() || before_file.modified().ok()!=after_file.modified().ok(){return Err("Native CSV changed while reading".into());}
        let pattern=parse_csv(&text,&plan)?;
        std::fs::OpenOptions::new().write(true).open(&path).map_err(|e|e.to_string())?.sync_all().map_err(|e|e.to_string())?;
        let after=super::saved_outputs::source(client,&sol).await?;scene::validate_source(&physical,&after)?;
        if before!=after{return Err("Source changed during far-field report export".into());}
        Ok(json!({"schema":"metaclaw.hfss.native-directivity-export/1","plan":plan,"pattern":pattern,"owned_report_name":OWNED_REPORT,"source_before":before,"source_after":after,"csv_path":path,"fresh_solve":false,"analyze_calls":0,"full_power_outputs":false,"independent_reference_qualification":false}))
    }.await;
    // Only the report this operation just created may be removed. The owning
    // project copy is not saved and unrelated pre-existing reports remain.
    let cleanup: Result<w::Empty, String> = client
        .call(
            &reports,
            w::Method::DeleteReports,
            Positional(vec![json!([OWNED_REPORT])]),
        )
        .await;
    match (result, cleanup) {
        (Ok(mut v), Ok(_)) => {
            v["report_cleanup_verified"] = json!(true);
            Ok(v)
        }
        (Err(e), Ok(_)) => Err(e),
        (r, Err(e)) => Err(format!(
            "Report outcome {}; owned report cleanup failed: {e}",
            r.err().unwrap_or_else(|| "exported".into())
        )),
    }
}

fn raw_csv(path: &Path) -> Result<String, String> {
    super::reject_links(path)?;
    let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let before = file.metadata().map_err(|e| e.to_string())?;
    if !before.is_file() || before.len() == 0 || before.len() > 16 * 1024 * 1024 {
        return Err("Bounded native CSV file required".into());
    }
    let mut text = String::new();
    (&mut file)
        .take(16 * 1024 * 1024 + 1)
        .read_to_string(&mut text)
        .map_err(|e| e.to_string())?;
    let after = file.metadata().map_err(|e| e.to_string())?;
    let current = std::fs::metadata(path).map_err(|e| e.to_string())?;
    if before.len() != after.len()
        || before.len() != current.len()
        || before.modified().ok() != after.modified().ok()
        || before.modified().ok() != current.modified().ok()
    {
        return Err("Native far-field CSV changed during read".into());
    }
    Ok(text)
}
fn read_json(path: &Path) -> Result<Value, String> {
    serde_json::from_str(&raw_csv(path)?).map_err(|e| e.to_string())
}
/// Preserve the original CSV alongside the parsed contract. Synthetic protocol
/// fixtures call this same serializer but retain their separate native owner.
pub fn capture(root: &Path, request: &Request, result: &Value) -> Result<(), String> {
    let plan = request.plan()?;
    let exports = root.join("exports");
    let path = exports.join(format!("{}.csv", plan.report_name));
    let pattern = parse_csv(&raw_csv(&path)?, &plan)?;
    let physical = request.scene.plan()?;
    scene::validate_source(&physical, &result["source_before"])?;
    scene::validate_source(&physical, &result["source_after"])?;
    if result["schema"] != "metaclaw.hfss.native-directivity-export/1"
        || result["owned_report_name"] != OWNED_REPORT
        || result["plan"] != json!(plan)
        || result["pattern"] != json!(pattern)
        || !super::saved_outputs::source_readback_equal(
            &result["source_before"],
            &result["source_after"],
        )
        || result["csv_path"] != json!(path)
        || result["fresh_solve"] != false
        || result["analyze_calls"] != 0
        || result["full_power_outputs"] != false
        || result["independent_reference_qualification"] != false
        || result["report_cleanup_verified"] != true
    {
        return Err(
            "Directivity output does not match its source, native CSV or report cleanup".into(),
        );
    }
    for (file, value) in [
        ("SOURCE_BEFORE.json", &result["source_before"]),
        ("SOURCE_AFTER.json", &result["source_after"]),
        ("FAR_FIELD_EXPORT.json", result),
    ] {
        metaclaw_runtime::atomic_json_new(&exports.join(file), value).map_err(|e| e.to_string())?;
    }
    Ok(())
}
pub fn verify_saved(root: &Path, request: &Request, result: &Value) -> Result<(), String> {
    let plan = request.plan()?;
    let exports = root.join("exports");
    let path = exports.join(format!("{}.csv", plan.report_name));
    if read_json(&exports.join("FAR_FIELD_EXPORT.json"))? != *result
        || result["owned_report_name"] != OWNED_REPORT
        || result["schema"] != "metaclaw.hfss.native-directivity-export/1"
        || result["plan"] != json!(plan)
        || result["pattern"] != json!(parse_csv(&raw_csv(&path)?, &plan)?)
        || result["csv_path"] != json!(path)
        || result["report_cleanup_verified"] != true
        || result["fresh_solve"] != false
        || result["analyze_calls"] != 0
        || result["full_power_outputs"] != false
        || result["independent_reference_qualification"] != false
    {
        return Err("Saved directivity result/source/native CSV contract differs".into());
    }
    let physical = request.scene.plan()?;
    for (file, key) in [
        ("SOURCE_BEFORE.json", "source_before"),
        ("SOURCE_AFTER.json", "source_after"),
    ] {
        let v = read_json(&exports.join(file))?;
        if v != result[key] {
            return Err("Saved directivity source readback changed".into());
        }
        scene::validate_source(&physical, &v)?;
    }
    if !super::saved_outputs::source_readback_equal(
        &result["source_before"],
        &result["source_after"],
    ) {
        return Err("Directivity source changed during export".into());
    }
    Ok(())
}
pub fn admit(input: &super::retained::Inspection, native: &Value) -> Result<Value, String> {
    input.validate()?;
    input.verify_saved_scene(native)?;
    let output = input
        .far_field_outputs
        .as_ref()
        .ok_or("No explicit far-field output")?;
    let r = &native["readback"];
    if native["success"] != true
        || native["analyze_calls"] != 0
        || r["source_project"] != json!(input.source_project)
        || r["source_byte_identical_after_readback"] != true
        || r["design"] != input.design_name
        || r["saved_far_field_extracted"] != true
        || r["saved_solution_fields_extracted"] != false
        || !r["network_outputs"].is_null()
        || !r["saved_outputs"].is_null()
        || !r["grid_outputs"].is_null()
    {
        return Err("Far-field extraction lacks exact owned scene/output binding".into());
    }
    verify_saved(&input.run_root, output, &r["far_field_outputs"])?;
    Ok(
        json!({"schema":"metaclaw.hfss.selected-directivity-admission/1","output_scope":"far_field_directivity_only","request":output,"pattern":r["far_field_outputs"]["pattern"],"native_pattern_extracted":true,"network_outputs":false,"power_outputs":false,"complex_fields":false,"complete_physical_outputs":false,"fresh_solve":false,"independent_reference_qualification":false}),
    )
}
pub async fn extract(
    c: &mut Client,
    design: &w::Service,
    root: &Path,
    request: &Request,
) -> Result<Value, String> {
    request.plan()?;
    let exports = root.join("exports");
    super::reject_links(&exports)?;
    std::fs::create_dir(&exports).map_err(|e| e.to_string())?;
    let result = export(c, design, &exports, request).await?;
    capture(root, request, &result)?;
    Ok(result)
}
