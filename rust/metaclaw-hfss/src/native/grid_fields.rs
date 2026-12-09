//! Original procedural Cartesian ComplexVector_EH output contract. This is
//! ExportOnGrid's twelve-file dialect, separate from the frozen patch's
//! ExportToFile point sampler. Parsing is bounded and never implies a solve.
use super::{
    scene,
    scripting::{Client, Positional},
    wire as w,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, BufWriter, Read, Write},
    path::{Path, PathBuf},
};

pub const CONTRACT: &str = "complex_vector_eh_ri_v1";
pub const CHANNELS: [&str; 12] = [
    "Ex_real", "Ex_imag", "Ey_real", "Ey_imag", "Ez_real", "Ez_imag", "Hx_real", "Hx_imag",
    "Hy_real", "Hy_imag", "Hz_real", "Hz_imag",
];
const MAX_LINE: usize = 1024;
fn output_name(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 192
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Grid {
    pub unit: String,
    pub origin: [f64; 3],
    pub spacing: [f64; 3],
    pub counts: [usize; 3],
}
impl Grid {
    pub fn validate(&self) -> Result<usize, String> {
        if self.unit != "mm"
            || self.origin.iter().any(|v| !v.is_finite())
            || self.spacing.iter().any(|v| !v.is_finite() || *v <= 0.)
            || self.counts.iter().any(|v| !(2..=201).contains(v))
            || self.stop().iter().any(|v| !v.is_finite())
        {
            return Err(
                "Explicit finite mm Cartesian grid with 2..201 samples per axis required".into(),
            );
        }
        let tolerance = self.tolerance_m();
        if self.spacing.iter().any(|v| *v / 1000. <= tolerance) {
            return Err("Grid spacing cannot resolve original coordinate-order tolerance".into());
        }
        Ok(self.counts.iter().product())
    }
    pub fn stop(&self) -> [f64; 3] {
        std::array::from_fn(|i| {
            self.origin[i] + self.spacing[i] * self.counts[i].saturating_sub(1) as f64
        })
    }
    pub fn tolerance_m(&self) -> f64 {
        (self.spacing.iter().copied().fold(f64::INFINITY, f64::min) * 1e-9).max(1e-12)
    }
    /// Checked public coordinate lookup; malformed caller grids cannot divide
    /// by zero or overflow. Parsing uses the already-admitted private helper.
    pub fn point_m(&self, row: usize) -> Result<[f64; 3], String> {
        if row >= self.validate()? {
            return Err("Grid row exceeds admitted sample count".into());
        }
        Ok(self.admitted_point_m(row))
    }
    fn admitted_point_m(&self, row: usize) -> [f64; 3] {
        let indices = [
            row / (self.counts[1] * self.counts[2]),
            (row / self.counts[2]) % self.counts[1],
            row % self.counts[2],
        ];
        std::array::from_fn(|i| {
            self.origin[i] / 1000. + indices[i] as f64 * (self.spacing[i] / 1000.)
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub scene: scene::Preparation,
    pub output_index: usize,
    pub original_solve_id: String,
    /// Required acknowledgement that this output does not provide network or powers.
    pub output_scope: String,
    /// Caller-owned unique expression namespace. It is not a source checksum.
    pub expression_namespace: String,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Plan {
    pub grid: Grid,
    pub frequency_hz: f64,
    pub solution: String,
    pub output_prefix: String,
    pub quantity_names: [String; 12],
    pub original_solve_id: String,
    pub output_index: usize,
}
impl Request {
    pub fn plan(&self) -> Result<Plan, String> {
        if self.output_scope != "complex_eh_grid_only"
            || !super::name(&self.expression_namespace)
            || self.expression_namespace.len() > 48
            || !crate::protocol::is_identifier(&self.original_solve_id)
            || self.original_solve_id.len() > 128
        {
            return Err("Explicit complex_eh_grid_only scope, safe expression namespace and original solve identity required".into());
        }
        let plan = self.scene.plan()?;
        if plan.unit_cell.is_some() {
            return Err("Floquet field/source basis remains a separate contract".into());
        }
        let out = plan
            .requested_outputs
            .as_array()
            .and_then(|v| v.get(self.output_index))
            .ok_or("Original field output index absent")?;
        scene::keys(out, &["kind", "format", "target", "properties"])?;
        if out["kind"] != "near_field"
            || out["format"] != "volume"
            || out["target"] != "study_target_nodes"
        {
            return Err("Explicit original study_target_nodes near_field/volume required".into());
        }
        let p = &out["properties"];
        scene::keys(
            p,
            &[
                "canonical_grid",
                "coordinate_system",
                "grid_type",
                "is_vector",
                "export_with_sample_points",
                "export_in_si_system",
                "export_field_in_reference",
                "quantity",
                "field_contract",
                "channel_order",
            ],
        )?;
        if p["quantity"] != "ComplexVector_EH"
            || p["field_contract"] != CONTRACT
            || p["channel_order"] != json!(CHANNELS)
            || p["coordinate_system"] != "Global"
            || p["grid_type"] != "Cartesian"
            || p["is_vector"] != false
            || p["export_with_sample_points"] != true
            || p["export_in_si_system"] != true
            || p["export_field_in_reference"] != true
        {
            return Err("Original twelve-channel SI Global Cartesian field options differ".into());
        }
        let grid: Grid =
            serde_json::from_value(p["canonical_grid"].clone()).map_err(|e| e.to_string())?;
        grid.validate()?;
        if self.scene.simir["units"]["length"] != grid.unit {
            return Err("Field grid and source model units differ".into());
        }
        Ok(Plan {
            grid,
            frequency_hz: plan.setup.frequency_hz,
            solution: format!("{} : LastAdaptive", plan.setup.id),
            output_prefix: format!(
                "{}_study_target_nodes_{}_{}",
                plan.setup.id, CONTRACT, self.output_index
            ),
            quantity_names: std::array::from_fn(|i| {
                format!("MCV1_{}_{}", self.expression_namespace, CHANNELS[i])
            }),
            original_solve_id: self.original_solve_id.clone(),
            output_index: self.output_index,
        })
    }
}

/// Explicit resource admission; a refusal does not change the requested grid.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Budget {
    pub max_points: usize,
    pub max_working_bytes: usize,
    pub max_file_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OutputRequest {
    pub request: Request,
    pub budget: Budget,
}
impl OutputRequest {
    pub fn validate(&self) -> Result<Plan, String> {
        let plan = self.request.plan()?;
        let points = self.budget.admit(&plan.grid)?;
        if self.budget.max_file_bytes > 16 * 1024 * 1024
            || points
                .checked_mul(160)
                .and_then(|n| n.checked_add(2048))
                .is_none_or(|n| n as u64 > self.budget.max_file_bytes)
            || points.checked_mul(96).is_none_or(|v| v > 16 * 1024 * 1024)
        {
            return Err("Selected Cartesian field artifacts exceed the canonical 16 MiB per-file bound; no grid reduction".into());
        }
        Ok(plan)
    }
}
impl Budget {
    pub fn admit(&self, grid: &Grid) -> Result<usize, String> {
        let n = grid.validate()?;
        let memory = n
            // Capture rechecks the raw bundle before committing the output.
            .checked_mul(2 * std::mem::size_of::<[f64; 12]>())
            .and_then(|v| v.checked_add(12 * (8192 + MAX_LINE)))
            .ok_or("Grid memory count overflow")?;
        if n > self.max_points
            || memory > self.max_working_bytes
            || self.max_file_bytes == 0
            || self.max_file_bytes > 1024 * 1024 * 1024
        {
            return Err(format!(
                "Field resource admission refused: {n} points, {memory} parser bytes; no grid reduction"
            ));
        }
        Ok(n)
    }
}
#[derive(Debug, Serialize)]
pub struct Bundle {
    pub schema: &'static str,
    pub grid: Grid,
    pub channel_order: [&'static str; 12],
    pub point_order: &'static str,
    /// Exact logical order [point][Ex_re, Ex_im, ... Hz_im]; SI field units.
    pub values: Vec<[f64; 12]>,
    pub files: [PathBuf; 12],
    pub bytes: [u64; 12],
    pub fresh_solve: bool,
    pub scientific_qualification: bool,
}
fn number(s: &str) -> Result<f64, String> {
    // Reject nondecimal Rust extensions, NaN/Inf, locale commas and units.
    if s.is_empty()
        || !s
            .bytes()
            .all(|b| b.is_ascii_digit() || b"+-.eE".contains(&b))
    {
        return Err("Nondecimal field scalar".into());
    }
    let n: f64 = s.parse().map_err(|_| "Malformed field scalar")?;
    if !n.is_finite() {
        return Err("Nonfinite field scalar".into());
    }
    Ok(n)
}
fn triplet(s: &str) -> Result<[f64; 3], String> {
    let values = s
        .split_ascii_whitespace()
        .map(|v| {
            number(
                v.strip_suffix("meter")
                    .ok_or("Grid header requires exact SI meter units")?,
            )
        })
        .collect::<Result<Vec<_>, String>>()?;
    values
        .try_into()
        .map_err(|_| "Grid header requires exactly three coordinates".into())
}
fn header(line: &str, grid: &Grid) -> Result<(), String> {
    let mut rest = line;
    let mut found = [[0.; 3]; 3];
    for (i, tag) in ["Grid Output Min:", "Max:", "Grid Size:"]
        .iter()
        .enumerate()
    {
        rest = rest
            .trim_start()
            .strip_prefix(tag)
            .ok_or("Exact native Cartesian header required")?
            .trim_start()
            .strip_prefix('[')
            .ok_or("Missing grid header bracket")?;
        let (part, tail) = rest.split_once(']').ok_or("Unclosed grid header bracket")?;
        found[i] = triplet(part)?;
        rest = tail;
    }
    if !rest.trim().is_empty() {
        return Err("Extra grid header data".into());
    }
    for (observed, expected) in found
        .into_iter()
        .zip([grid.origin, grid.stop(), grid.spacing])
    {
        if (0..3).any(|i| (observed[i] - expected[i] / 1000.).abs() > grid.tolerance_m()) {
            return Err("Grid header contradicts requested coordinates".into());
        }
    }
    Ok(())
}
fn data_header(line: &str, quantity: &str, channel: &str) -> Result<(), String> {
    let columns: Vec<_> = line.splitn(4, ',').collect();
    if columns.len() != 4 || columns[..3].iter().map(|s| s.trim()).ne(["X", "Y", "Z"]) {
        return Err("Exact X,Y,Z scalar columns required".into());
    }
    let declaration = columns[3].trim();
    let tail = declaration
        .strip_prefix("Scalar")
        .filter(|s| s.starts_with(char::is_whitespace))
        .ok_or("Scalar field header required")?
        .trim_start();
    let tail = tail
        .strip_prefix("data")
        .filter(|s| s.starts_with(char::is_whitespace))
        .ok_or("Scalar data header required")?
        .trim_start();
    if tail != format!("\"{quantity}\"") || !quantity.ends_with(&format!("_{channel}")) {
        return Err("Exact distinct channel quantity required".into());
    }
    Ok(())
}
fn line<R: BufRead>(reader: &mut R) -> Result<Option<String>, String> {
    let mut bytes = vec![];
    reader
        .take((MAX_LINE + 1) as u64)
        .read_until(b'\n', &mut bytes)
        .map_err(|e| e.to_string())?;
    if bytes.is_empty() {
        return Ok(None);
    }
    if bytes.len() > MAX_LINE || !bytes.is_ascii() || bytes.contains(&0) {
        return Err("Native field row exceeds ASCII/length policy".into());
    }
    Ok(Some(
        String::from_utf8(bytes)
            .map_err(|e| e.to_string())?
            .trim_end_matches(['\r', '\n'])
            .to_owned(),
    ))
}
fn row<R: BufRead>(reader: &mut R) -> Result<Option<String>, String> {
    while let Some(s) = line(reader)? {
        if !s.trim().is_empty() {
            return Ok(Some(s));
        }
    }
    Ok(None)
}
/// Parse all twelve streams together so coordinate tokens are directly equal,
/// without a hash or a second giant coordinate array. Headers may use their
/// native whitespace dialect; per-row coordinates must have identical tokens.
pub fn parse_readers<R: BufRead>(
    readers: &mut [R; 12],
    plan: &Plan,
    budget: &Budget,
) -> Result<Vec<[f64; 12]>, String> {
    let n = budget.admit(&plan.grid)?;
    for (i, r) in readers.iter_mut().enumerate() {
        header(&line(r)?.ok_or("Missing Cartesian header")?, &plan.grid)?;
        data_header(
            &line(r)?.ok_or("Missing scalar header")?,
            &plan.quantity_names[i],
            CHANNELS[i],
        )?;
    }
    let mut values = Vec::new();
    values
        .try_reserve_exact(n)
        .map_err(|e| format!("Field allocation refused: {e}"))?;
    for index in 0..n {
        let expected = plan.grid.admitted_point_m(index);
        let mut output = [0.; 12];
        let mut first = String::new();
        for (channel, reader) in readers.iter_mut().enumerate() {
            let text = row(reader)?.ok_or("Missing exact grid row")?;
            let tokens = text.split_ascii_whitespace().collect::<Vec<_>>();
            if tokens.len() != 4 {
                return Err("Exactly x y z scalar columns required".into());
            }
            for axis in 0..3 {
                if (number(tokens[axis])? - expected[axis]).abs() > plan.grid.tolerance_m() {
                    return Err("Field point or z-fastest row order differs".into());
                }
            }
            let coordinates = tokens[..3].join("\x1f");
            if channel == 0 {
                first = coordinates;
            } else if first != coordinates {
                return Err("Channels do not share exact coordinate tokens".into());
            }
            output[channel] = number(tokens[3])?;
        }
        values.push(output);
    }
    for reader in readers {
        if row(reader)?.is_some() {
            return Err("Excess native field rows".into());
        }
    }
    Ok(values)
}
pub fn read_bundle(root: &Path, plan: &Plan, budget: &Budget) -> Result<Bundle, String> {
    budget.admit(&plan.grid)?;
    if !root.is_absolute() || !root.is_dir() || !output_name(&plan.output_prefix) {
        return Err("Owned absolute field root and safe prefix required".into());
    }
    super::reject_links(root)?;
    let files =
        std::array::from_fn(|i| root.join(format!("{}_{}.fld", plan.output_prefix, CHANNELS[i])));
    let mut metadata = vec![];
    let mut opened = vec![];
    for path in &files {
        super::reject_links(path)?;
        let file = fs::File::open(path).map_err(|e| e.to_string())?;
        let m = file.metadata().map_err(|e| e.to_string())?;
        if !m.is_file() || m.len() == 0 || m.len() > budget.max_file_bytes {
            return Err("Field file exceeds declared byte policy".into());
        }
        metadata.push((m.len(), m.modified().map_err(|e| e.to_string())?));
        opened.push(BufReader::new(file.take(budget.max_file_bytes + 1)));
    }
    let mut readers: [_; 12] = opened
        .try_into()
        .map_err(|_| "Field channel count differs")?;
    let values = parse_readers(&mut readers, plan, budget)?;
    for (i, reader) in readers.iter().enumerate() {
        let m = reader
            .get_ref()
            .get_ref()
            .metadata()
            .map_err(|e| e.to_string())?;
        let current = fs::metadata(&files[i]).map_err(|e| e.to_string())?;
        super::reject_links(&files[i])?;
        if (m.len(), m.modified().map_err(|e| e.to_string())?) != metadata[i]
            || (
                current.len(),
                current.modified().map_err(|e| e.to_string())?,
            ) != metadata[i]
        {
            return Err("Native field changed during parsing".into());
        }
    }
    Ok(Bundle {
        schema: "metaclaw.hfss.cartesian-complex-eh/1",
        grid: plan.grid.clone(),
        channel_order: CHANNELS,
        point_order: "z_fastest_then_y_then_x",
        values,
        files,
        bytes: std::array::from_fn(|i| metadata[i].0),
        fresh_solve: false,
        scientific_qualification: false,
    })
}

/// Closed vendor argument builder, preserving the original ExportOnGrid call.
pub fn export_arguments(plan: &Plan, root: &Path, channel: usize) -> Result<Vec<Value>, String> {
    plan.grid.validate()?;
    if channel >= 12
        || !root.is_absolute()
        || !output_name(&plan.output_prefix)
        || !plan.frequency_hz.is_finite()
        || plan.frequency_hz <= 0.
    {
        return Err("Invalid field export identity".into());
    }
    let quantity = |v: [f64; 3]| json!(v.map(scene::mm));
    Ok(vec![
        json!(root.join(format!("{}_{}.fld", plan.output_prefix, CHANNELS[channel]))),
        quantity(plan.grid.origin),
        quantity(plan.grid.stop()),
        quantity(plan.grid.spacing),
        json!(plan.solution),
        json!([
            "Freq:=",
            format!("{}Hz", plan.frequency_hz),
            "Phase:=",
            "0deg"
        ]),
        json!([
            "NAME:ExportOption",
            "IncludePtInOutput:=",
            true,
            "RefCSName:=",
            "Global",
            "PtInSI:=",
            true,
            "FieldInRefCS:=",
            true
        ]),
        json!("Cartesian"),
        quantity([0.; 3]),
        json!(false),
    ])
}

/// Callable owned-session primitive; the worker must independently bind the
/// retained scene/solution and resource/ownership admission before calling it.
/// This function does not create, solve, save or close a vendor project.
pub async fn export(
    c: &mut Client,
    design: &w::Service,
    request: &Request,
    root: &Path,
    budget: &Budget,
) -> Result<(Bundle, Value), String> {
    use w::Method as M;
    let plan = request.plan()?;
    budget.admit(&plan.grid)?;
    if !root.is_absolute() || !root.is_dir() {
        return Err("Pre-owned output directory required".into());
    }
    super::reject_links(root)?;
    for channel in CHANNELS {
        if root
            .join(format!("{}_{}.fld", plan.output_prefix, channel))
            .exists()
        {
            return Err("Refusing to replace retained field file".into());
        }
    }
    let r: w::Returned = c
        .call(design, M::GetModule, w::text("FieldsReporter"))
        .await?;
    let fields = r.service("aedt.module.Native")?;
    let r: w::Returned = c.call(design, M::GetModule, w::text("Solutions")).await?;
    let solutions = r.service("aedt.module.Native")?;
    let before = super::saved_outputs::source(c, &solutions).await?;
    scene::validate_source(&request.scene.plan()?, &before)?;
    for (i, name) in plan.quantity_names.iter().enumerate() {
        // Fresh names only: deleting an existing expression could mutate a
        // foreign analysis expression. The caller owns a unique namespace.
        let exists: w::Boolean = c
            .call(&fields, M::DoesNamedExpressionExists, w::text(name))
            .await?;
        if exists.value {
            return Err("Field expression namespace collision; no deletion performed".into());
        }
        for (method, value) in [
            (M::CalcStack, "clear"),
            (M::EnterQty, if i < 6 { "E" } else { "H" }),
            (M::CalcOp, ["ScalarX", "ScalarY", "ScalarZ"][(i % 6) / 2]),
            (M::CalcOp, if i % 2 == 0 { "Real" } else { "Imag" }),
        ] {
            let _: w::Empty = c.call(&fields, method, w::text(value)).await?;
        }
        let _: w::Empty = c
            .call(
                &fields,
                M::AddNamedExpression,
                Positional(vec![json!(name), json!("Fields")]),
            )
            .await?;
        let exists: w::Boolean = c
            .call(&fields, M::DoesNamedExpressionExists, w::text(name))
            .await?;
        if !exists.value {
            return Err("Native field expression registration failed".into());
        }
        let _: w::Empty = c.call(&fields, M::CalcStack, w::text("clear")).await?;
        let _: w::Empty = c
            .call(&fields, M::CopyNamedExprToStack, w::text(name))
            .await?;
        let _: w::Empty = c
            .call(
                &fields,
                M::ExportOnGrid,
                Positional(export_arguments(&plan, root, i)?),
            )
            .await?;
        let path = root.join(format!("{}_{}.fld", plan.output_prefix, CHANNELS[i]));
        super::reject_links(&path)?;
        fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .map_err(|e| e.to_string())?
            .sync_all()
            .map_err(|e| e.to_string())?;
    }
    let after = super::saved_outputs::source(c, &solutions).await?;
    scene::validate_source(&request.scene.plan()?, &after)?;
    if !super::saved_outputs::source_readback_equal(&before, &after) {
        return Err("Native source changed while exporting fields".into());
    }
    let bundle = read_bundle(root, &plan, budget)?;
    Ok((
        bundle,
        json!({"original_solve_id":request.original_solve_id,"request":request,"plan":plan,"source_before":before,"source_after":after,"native_export_calls":12,"analyze_calls":0,"network_outputs":false,"power_outputs":false,"scientific_qualification":false}),
    ))
}

fn record(path: &Path, value: &Value) -> Result<(), String> {
    metaclaw_runtime::atomic_json_new(path, value).map_err(|e| e.to_string())
}
fn read_json(path: &Path) -> Result<Value, String> {
    super::reject_links(path)?;
    let mut bytes = vec![];
    fs::File::open(path)
        .map_err(|e| e.to_string())?
        .take(4 * 1024 * 1024 + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    if bytes.len() > 4 * 1024 * 1024 {
        return Err("Cartesian receipt exceeds 4 MiB".into());
    }
    serde_json::from_slice(&bytes).map_err(|e| e.to_string())
}
/// Durable output serialization after a real export, also used by explicit
/// synthetic protocol tests. The caller's result retains its execution owner.
pub fn capture(
    root: &Path,
    output: &OutputRequest,
    bundle: &Bundle,
    before: &Value,
    after: &Value,
) -> Result<Value, String> {
    let plan = output.validate()?;
    let source = output.request.scene.plan()?;
    scene::validate_source(&source, before)?;
    scene::validate_source(&source, after)?;
    if !super::saved_outputs::source_readback_equal(before, after)
        || bundle.grid != plan.grid
        || bundle.values.len() != plan.grid.validate()?
        || bundle.channel_order != CHANNELS
        || bundle.point_order != "z_fastest_then_y_then_x"
        || bundle.fresh_solve
        || bundle.scientific_qualification
    {
        return Err("Cartesian capture source/grid contract differs".into());
    }
    let exports = root.join("exports");
    super::reject_links(&exports)?;
    let original = read_bundle(&exports, &plan, &output.budget)?;
    if original.files != bundle.files
        || original.bytes != bundle.bytes
        || original
            .values
            .iter()
            .flatten()
            .zip(bundle.values.iter().flatten())
            .any(|(a, b)| a.to_bits() != b.to_bits())
    {
        return Err("Parsed Cartesian bundle changed before durable capture".into());
    }
    drop(original);
    let mut stream = BufWriter::new(
        fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(exports.join("field-values.f64le"))
            .map_err(|e| e.to_string())?,
    );
    for v in bundle.values.iter().flatten() {
        stream
            .write_all(&v.to_le_bytes())
            .map_err(|e| e.to_string())?;
    }
    stream.flush().map_err(|e| e.to_string())?;
    stream.get_ref().sync_all().map_err(|e| e.to_string())?;
    let result = json!({"schema":"metaclaw.hfss.native-cartesian-export/1","output_scope":"complex_eh_grid_only","request":output,"plan":plan,"source_before":before,"source_after":after,"field_file":"field-values.f64le","dtype":"float64_le","shape":[bundle.values.len(),12],"channel_order":CHANNELS,"point_order":bundle.point_order,"raw_files":bundle.files,"raw_bytes":bundle.bytes,"network_outputs":false,"power_outputs":false,"fresh_solve":false,"analyze_calls":0,"independent_reference_qualification":false});
    record(&exports.join("SOURCE_BEFORE.json"), before)?;
    record(&exports.join("SOURCE_AFTER.json"), after)?;
    record(&exports.join("GRID_EXPORT.json"), &result)?;
    Ok(result)
}
pub fn verify_saved(root: &Path, output: &OutputRequest, result: &Value) -> Result<(), String> {
    let plan = output.validate()?;
    let exports = root.join("exports");
    if read_json(&exports.join("GRID_EXPORT.json"))? != *result
        || result["output_scope"] != "complex_eh_grid_only"
        || result["schema"] != "metaclaw.hfss.native-cartesian-export/1"
        || result["request"] != json!(output)
        || result["plan"] != json!(plan)
        || result["field_file"] != "field-values.f64le"
        || result["dtype"] != "float64_le"
        || result["channel_order"] != json!(CHANNELS)
        || result["point_order"] != "z_fastest_then_y_then_x"
        || result["fresh_solve"] != false
        || result["analyze_calls"] != 0
        || result["network_outputs"] != false
        || result["power_outputs"] != false
        || result["independent_reference_qualification"] != false
    {
        return Err("Retained Cartesian receipt differs from exact output request".into());
    }
    for (file, key) in [
        ("SOURCE_BEFORE.json", "source_before"),
        ("SOURCE_AFTER.json", "source_after"),
    ] {
        let value = read_json(&exports.join(file))?;
        if value != result[key] {
            return Err("Retained Cartesian source readback differs".into());
        }
        scene::validate_source(&output.request.scene.plan()?, &value)?;
    }
    if !super::saved_outputs::source_readback_equal(
        &result["source_before"],
        &result["source_after"],
    ) {
        return Err("Cartesian source changed during export".into());
    }
    let bundle = read_bundle(&exports, &plan, &output.budget)?;
    if result["shape"] != json!([bundle.values.len(), 12])
        || result["raw_files"] != json!(bundle.files)
        || result["raw_bytes"] != json!(bundle.bytes)
    {
        return Err("Cartesian raw artifact identities differ".into());
    }
    let path = exports.join("field-values.f64le");
    super::reject_links(&path)?;
    let file = fs::File::open(&path).map_err(|e| e.to_string())?;
    let before = file.metadata().map_err(|e| e.to_string())?;
    if before.len() != bundle.values.len() as u64 * 96 {
        return Err("Cartesian binary field shape differs".into());
    }
    let mut file = BufReader::new(file);
    let mut bits = [0u8; 8];
    for value in bundle.values.iter().flatten() {
        file.read_exact(&mut bits).map_err(|e| e.to_string())?;
        if bits != value.to_le_bytes() {
            return Err("Cartesian binary fields differ from retained raw channels".into());
        }
    }
    let after = file.get_ref().metadata().map_err(|e| e.to_string())?;
    let current = fs::metadata(&path).map_err(|e| e.to_string())?;
    if after.len() != before.len()
        || current.len() != before.len()
        || after.modified().ok() != before.modified().ok()
        || current.modified().ok() != before.modified().ok()
    {
        return Err("Cartesian binary field changed during readback".into());
    }
    Ok(())
}
pub fn admit(input: &super::retained::Inspection, native: &Value) -> Result<Value, String> {
    input.validate()?;
    input.verify_saved_scene(native)?;
    let output = input
        .grid_outputs
        .as_ref()
        .ok_or("No selected Cartesian field output")?;
    let r = &native["readback"];
    if native["success"] != true
        || native["analyze_calls"] != 0
        || r["source_project"] != json!(input.source_project)
        || r["source_byte_identical_after_readback"] != true
        || r["design"] != input.design_name
        || r["saved_solution_fields_extracted"] != true
        || !r["network_outputs"].is_null()
        || !r["saved_outputs"].is_null()
    {
        return Err("Cartesian output lacks exact owned scene/output binding".into());
    }
    verify_saved(&input.run_root, output, &r["grid_outputs"])?;
    Ok(
        json!({"schema":"metaclaw.hfss.selected-cartesian-admission/1","output_scope":"complex_eh_grid_only","request":output,"shape":r["grid_outputs"]["shape"],"native_fields_extracted":true,"network_outputs":false,"power_outputs":false,"complete_physical_outputs":false,"fresh_solve":false,"independent_reference_qualification":false}),
    )
}
pub async fn extract(
    c: &mut Client,
    design: &w::Service,
    root: &Path,
    output: &OutputRequest,
) -> Result<Value, String> {
    output.validate()?;
    let exports = root.join("exports");
    super::reject_links(&exports)?;
    fs::create_dir(&exports).map_err(|e| e.to_string())?;
    let (bundle, metadata) = export(c, design, &output.request, &exports, &output.budget).await?;
    capture(
        root,
        output,
        &bundle,
        &metadata["source_before"],
        &metadata["source_after"],
    )
}
