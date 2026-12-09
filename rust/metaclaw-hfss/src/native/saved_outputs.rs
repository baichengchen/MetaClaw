//! Re-export an explicitly retained solution from a private copy. No analysis
//! entrypoint, Python process, field fitting or result synthesis is available.
use super::{
    scripting::{Client, Positional},
    wire as w,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    io::{Read, Write},
    path::{Path, PathBuf},
    time::Instant,
};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Scope {
    #[default]
    Complete,
    NetworkOnly,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    /// Explicit diagnostic subset. The default preserves the full RF/E/H/power
    /// contract; a network-only request never claims field/power extraction.
    #[serde(default)]
    pub scope: Scope,
    pub original_run_id: String,
    pub solution: String,
    pub frequency_hz: f64,
    pub points_m: Vec<[f64; 3]>,
    pub flux_bounds_m: [f64; 6],
    pub flux_samples_per_axis: Vec<usize>,
    pub copper_objects: Vec<String>,
    pub dielectric_objects: Vec<String>,
}
impl Request {
    pub fn validate(&self) -> Result<(), String> {
        let unique: std::collections::BTreeSet<_> = self
            .copper_objects
            .iter()
            .chain(&self.dielectric_objects)
            .collect();
        if self.original_run_id.is_empty()
            || self.original_run_id.len() > 100
            || self.solution != "study_design : DesignSweep"
            || self.frequency_hz != 60e9
            || self.points_m.len() != 5038
            || self
                .points_m
                .iter()
                .flatten()
                .any(|v| !v.is_finite() || v.abs() > 1.)
            || self.flux_samples_per_axis != [64, 128]
            || self
                .flux_bounds_m
                .iter()
                .any(|v| !v.is_finite() || v.abs() > 1.)
            || (0..3).any(|a| self.flux_bounds_m[2 * a] >= self.flux_bounds_m[2 * a + 1])
            || self.copper_objects.is_empty()
            || self.dielectric_objects.is_empty()
            || self.copper_objects.len() + self.dielectric_objects.len() > 32
            || unique.len() != self.copper_objects.len() + self.dielectric_objects.len()
            || self
                .copper_objects
                .iter()
                .chain(&self.dielectric_objects)
                .any(|s| !super::name(s))
        {
            return Err("Retained outputs require the explicit 60 GHz / 5038 point / 64,128 flux contract and named physical objects".into());
        }
        Ok(())
    }
}
fn create(path: &Path) -> Result<std::fs::File, String> {
    std::fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(path)
        .map_err(|e| e.to_string())
}
fn write_json(path: &Path, value: &Value) -> Result<(), String> {
    let mut f = create(path)?;
    serde_json::to_writer(&mut f, value).map_err(|e| e.to_string())?;
    f.write_all(b"\n").map_err(|e| e.to_string())?;
    f.sync_all().map_err(|e| e.to_string())
}
/// Copy complete native solution files, retaining names and refusing links,
/// overwrites and >2 GiB inventories. Only the copied project is opened.
pub fn stage(source_project: &Path, target_project: &Path, root: &Path) -> Result<Value, String> {
    let source = source_project.with_extension("aedtresults");
    let target = target_project.with_extension("aedtresults");
    super::reject_links(&source)?;
    if !source.is_dir() {
        return Err("Saved native result directory missing".into());
    }
    let mut todo = vec![PathBuf::new()];
    let mut files = vec![];
    let mut total = 0u64;
    while let Some(relative) = todo.pop() {
        if relative.components().count() > 16 {
            return Err("Result depth exceeds bound".into());
        }
        let from = source.join(&relative);
        let to = target.join(&relative);
        std::fs::create_dir(&to).map_err(|e| e.to_string())?;
        for entry in std::fs::read_dir(&from).map_err(|e| e.to_string())? {
            let entry = entry.map_err(|e| e.to_string())?;
            let path = entry.path();
            super::reject_links(&path)?;
            let rel = relative.join(entry.file_name());
            let meta = entry.metadata().map_err(|e| e.to_string())?;
            if meta.is_dir() {
                todo.push(rel);
                continue;
            }
            if !meta.is_file() {
                return Err("Nonregular saved result refused".into());
            }
            total = total
                .checked_add(meta.len())
                .ok_or("Saved result size overflow")?;
            if total > 2 * 1024 * 1024 * 1024 || files.len() >= 10000 {
                return Err("Saved result inventory exceeds copy bound".into());
            }
            let mut reader = std::fs::File::open(&path).map_err(|e| e.to_string())?;
            let mut out = create(&target.join(&rel))?;
            let copied = std::io::copy(&mut reader, &mut out).map_err(|e| e.to_string())?;
            out.sync_all().map_err(|e| e.to_string())?;
            let after = reader.metadata().map_err(|e| e.to_string())?;
            if copied != meta.len()
                || after.len() != meta.len()
                || after.modified().ok() != meta.modified().ok()
            {
                return Err("Saved source changed while copied".into());
            }
            files.push(json!({"relative_path":rel,"bytes":copied}));
        }
    }
    let result = json!({"source":source,"target":target,"files":files,"bytes":total,"source_opened_by_aedt":false,"fresh_solve":false});
    write_json(&root.join("saved-result-copy.json"), &result)?;
    Ok(result)
}
fn read_bounded(path: &Path, max: u64) -> Result<String, String> {
    super::reject_links(path)?;
    let mut s = String::new();
    std::fs::File::open(path)
        .map_err(|e| e.to_string())?
        .take(max + 1)
        .read_to_string(&mut s)
        .map_err(|e| e.to_string())?;
    if s.is_empty() || s.len() as u64 > max {
        return Err("Native output empty or oversized".into());
    }
    Ok(s)
}
pub fn parse_scalar(text: &str, points: &[[f64; 3]]) -> Result<Vec<f64>, String> {
    let mut lines = text.lines().filter(|s| !s.trim().is_empty());
    if !lines.next().is_some_and(|s| s.starts_with("Scalar data ")) {
        return Err("Missing native scalar header".into());
    }
    let mut values = Vec::with_capacity(points.len());
    for expected in points {
        let line = lines.next().ok_or("Native field sample count differs")?;
        let vals: Vec<f64> = line
            .split_whitespace()
            .map(|s| {
                s.parse::<f64>()
                    .map_err(|_| "Malformed field scalar".to_string())
            })
            .collect::<Result<_, _>>()?;
        if vals.len() != 4
            || vals.iter().any(|v| !v.is_finite())
            || (0..3).any(|a| (vals[a] - expected[a]).abs() > 1e-12)
        {
            return Err("Native field coordinates or finite values differ".into());
        }
        values.push(vals[3]);
    }
    if values.len() != points.len() || lines.next().is_some() {
        return Err("Native field sample count differs".into());
    }
    Ok(values)
}
fn write_points(path: &Path, points: &[[f64; 3]]) -> Result<(), String> {
    let mut f = create(path)?;
    writeln!(f, "Unit=meter").map_err(|e| e.to_string())?;
    for p in points {
        writeln!(f, "{:.17e} {:.17e} {:.17e}", p[0], p[1], p[2]).map_err(|e| e.to_string())?;
    }
    f.sync_all().map_err(|e| e.to_string())
}
struct FieldSampleSet<'a> {
    root: &'a Path,
    base: &'a str,
    point_file: &'a Path,
    points: &'a [[f64; 3]],
}
async fn field(
    client: &mut Client,
    calc: &w::Service,
    sample: &FieldSampleSet<'_>,
    quantity: &str,
    axis: usize,
    request: &Request,
) -> Result<Vec<[f64; 2]>, String> {
    use w::Method as M;
    let FieldSampleSet {
        root,
        base,
        point_file: pts,
        points,
    } = sample;
    let mut parts = vec![];
    for part in ["Real", "Imag"] {
        let path = root.join(format!("{base}-{quantity}{axis}-{part}.fld"));
        for (method, arg) in [
            (M::CalcStack, "clear"),
            (M::EnterQty, quantity),
            (M::CalcOp, ["ScalarX", "ScalarY", "ScalarZ"][axis]),
            (M::CalcOp, part),
        ] {
            let _: w::Empty = client.call(calc, method, w::text(arg)).await?;
        }
        let _: w::Empty = client
            .call(
                calc,
                M::ExportToFile,
                Positional(vec![
                    json!(path),
                    json!(pts),
                    json!(request.solution),
                    json!(["Freq:=", "60000000000Hz", "Phase:=", "0deg"]),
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
                ]),
            )
            .await?;
        let _: w::Empty = client.call(calc, M::CalcStack, w::text("clear")).await?;
        let text = read_bounded(&path, 32 * 1024 * 1024)?;
        let vector = if quantity == "E" {
            "<Ex,Ey,Ez>"
        } else {
            "<Hx,Hy,Hz>"
        };
        let expected_header = format!(
            "Scalar data \"{part}({}({vector}))\"",
            ["ScalarX", "ScalarY", "ScalarZ"][axis]
        );
        if text.lines().next() != Some(expected_header.as_str()) {
            return Err("Native field expression header differs from requested component".into());
        }
        parts.push(parse_scalar(&text, points)?);
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .map_err(|e| e.to_string())?
            .sync_all()
            .map_err(|e| e.to_string())?;
    }
    Ok(parts[0]
        .iter()
        .zip(&parts[1])
        .map(|(r, i)| [*r, *i])
        .collect())
}
pub async fn source(client: &mut Client, solutions: &w::Service) -> Result<Value, String> {
    use w::Method as M;
    let mut values = serde_json::Map::new();
    for (key, method) in [
        ("sources", M::GetAllSources),
        ("modes", M::GetAllSourceModes),
        ("magnitudes", M::GetAllSourceMagnitudes),
        ("phases", M::GetAllSourcePhases),
        ("port_post_processing", M::GetIncludePortPostProcessing),
    ] {
        let r: w::Returned = client.call(solutions, method, w::Empty {}).await?;
        values.insert(key.into(), r.array()?);
    }
    Ok(Value::Object(values))
}
/// Compare independent native source observations while preserving every
/// ordered identity/flag and exact numerical power/phase. Receipt-to-file
/// binding still uses strict JSON equality elsewhere.
pub fn source_readback_equal(actual: &Value, expected: &Value) -> bool {
    let (Some(actual), Some(expected)) = (actual.as_object(), expected.as_object()) else {
        return false;
    };
    if [
        "sources",
        "modes",
        "magnitudes",
        "phases",
        "port_post_processing",
    ]
    .iter()
    .any(|key| !actual.contains_key(*key) || !expected.contains_key(*key))
    {
        return false;
    }
    actual.len() == expected.len()
        && expected.iter().all(|(key, expected)| {
            let Some(actual) = actual.get(key) else {
                return false;
            };
            let unit = match key.as_str() {
                "magnitudes" => "W",
                "phases" => "deg",
                _ => return actual == expected,
            };
            let (Some(actual), Some(expected)) = (actual.as_array(), expected.as_array()) else {
                return false;
            };
            actual.len() == expected.len()
                && actual.iter().zip(expected).all(|(actual, expected)| {
                    let (Some(actual), Some(expected)) = (actual.as_str(), expected.as_str())
                    else {
                        return false;
                    };
                    match (
                        super::quantity::exact(actual, unit),
                        super::quantity::exact(expected, unit),
                    ) {
                        (Ok(actual), Ok(expected)) => actual == expected,
                        _ => false,
                    }
                })
        })
}
pub fn validate_source(value: &Value) -> Result<(), String> {
    // v242 scripting exposes this flag as an integer, while the typed IDL may
    // return a Boolean. Admit only the two explicit false encodings.
    let post_off = value["port_post_processing"] == json!(false)
        || value["port_post_processing"].as_f64() == Some(0.);
    let scalar = |key: &str, unit: &str| {
        value[key]
            .as_array()
            .filter(|v| v.len() == 1)
            .and_then(|v| v[0].as_str())
            .and_then(|raw| super::quantity::exact(raw, unit).ok())
    };
    if scalar("magnitudes", "W") != Some(1.)
        || scalar("phases", "deg") != Some(0.)
        || value["sources"] != json!(["P1"])
        || value["modes"] != json!(["1"])
        || !post_off
    {
        return Err(
            "Saved native source is not exactly 1 W, zero phase with port post-processing disabled"
                .into(),
        );
    }
    Ok(())
}
pub fn parse_touchstone(text: &str) -> Result<[f64; 2], String> {
    let network = super::touchstone::parse(text)?;
    if network.frequency_unit != "GHZ"
        || network.format != "RI"
        || network.reference_impedance_ohm != 50.
        || network.port_count != 1
        || network.frequencies_ghz != [60.]
    {
        return Err(
            "Native Touchstone differs from single 60 GHz/GHz/S/RI/50 ohm S11 contract".into(),
        );
    }
    Ok(network.s_pairs[0][0][0])
}
async fn loss_roster(
    client: &mut Client,
    calc: &w::Service,
    root: &Path,
    quantity: &str,
    owners: &[String],
    surface: bool,
    request: &Request,
) -> Result<f64, String> {
    let kind = match (quantity, surface) {
        ("SurfaceLossDensity", true) => super::power::Kind::CopperSurface,
        ("VolumeLossDensity", false) => super::power::Kind::DielectricVolume,
        _ => return Err("Unsupported frozen patch loss integral".into()),
    };
    let spec = super::power::LossBatch {
        kind,
        owners: owners.to_vec(),
        filenames: owners
            .iter()
            .map(|object| format!("{quantity}-{object}.fld"))
            .collect(),
        solution: request.solution.clone(),
        frequency_hz: request.frequency_hz,
        require_each_nonnegative: true,
    };
    super::power::export_losses(client, calc, root, &spec)
        .await
        .map(|(total, _)| total)
}

pub fn face_points(bounds: [f64; 6], axis: usize, side: usize, n: usize) -> (Vec<[f64; 3]>, f64) {
    let u = (axis + 1) % 3;
    let v = (axis + 2) % 3;
    let du = (bounds[2 * u + 1] - bounds[2 * u]) / n as f64;
    let dv = (bounds[2 * v + 1] - bounds[2 * v]) / n as f64;
    let mut points = Vec::with_capacity(n * n);
    for i in 0..n {
        for j in 0..n {
            let mut p = [0.; 3];
            p[axis] = bounds[2 * axis + side];
            p[u] = bounds[2 * u] + (i as f64 + 0.5) * du;
            p[v] = bounds[2 * v] + (j as f64 + 0.5) * dv;
            points.push(p);
        }
    }
    (points, du * dv)
}
pub async fn extract(
    client: &mut Client,
    design: &w::Service,
    root: &Path,
    request: &Request,
) -> Result<Value, String> {
    use w::Method as M;
    request.validate()?;
    let began = Instant::now();
    let export = root.join("exports");
    std::fs::create_dir(&export).map_err(|e| e.to_string())?;
    let sol: w::Returned = client
        .call(design, M::GetModule, w::text("Solutions"))
        .await?;
    let sol = sol.service("aedt.module.Native")?;
    let before = source(client, &sol).await?;
    write_json(&export.join("source-before.json"), &before)?;
    validate_source(&before)?;
    let network = export.join("network.s1p");
    super::network::export(client, &sol, &network, &request.solution, "S").await?;
    let s = parse_touchstone(&read_bounded(&network, 1024 * 1024)?)?;
    std::fs::OpenOptions::new()
        .write(true)
        .open(&network)
        .map_err(|e| e.to_string())?
        .sync_all()
        .map_err(|e| e.to_string())?;
    let zin = super::network::from_s(s)?;
    let z_path = export.join("native-impedance.tab");
    super::network::export(client, &sol, &z_path, &request.solution, "Z").await?;
    std::fs::OpenOptions::new()
        .write(true)
        .open(&z_path)
        .map_err(|e| e.to_string())?
        .sync_all()
        .map_err(|e| e.to_string())?;
    let z_readback = super::network::read_z_tab(&read_bounded(&z_path, 1024 * 1024)?)?;
    let native_z = z_readback.impedance_ohm;
    let consistency = super::network::comparison(native_z, zin);
    let network_result = json!({"schema":"metaclaw.hfss.rust-saved-network/1",
        "original_run_id":request.original_run_id,"solution":request.solution,
        "frequency_hz":request.frequency_hz,"reference_ohm":50.,"source":before,
        "s11":s,"zin_s_derived_ohm":zin,"native_zin_ohm":native_z,
        "native_z_file":z_path,"s_file":network,"consistency":consistency,"native_z_readback":z_readback,
        "native_z_separately_exported":true,"fresh_solve":false,"analyze_calls":0,
        "independent_reference_qualification":false});
    write_json(&export.join("NETWORK_READBACK.json"), &network_result)?;
    if consistency["passed"] != json!(true) {
        return Err(
            "Native Z and S-derived impedance disagree; both retained in NETWORK_READBACK.json"
                .into(),
        );
    }
    if request.scope == Scope::NetworkOnly {
        let after = source(client, &sol).await?;
        if !source_readback_equal(&after, &before) {
            return Err("Saved source changed during network extraction".into());
        }
        let mut result = network_result;
        result["output_scope"] = json!("network_only");
        result["source_unchanged"] = json!(true);
        result["field_and_power_outputs_extracted"] = json!(false);
        result["seconds"] = json!(began.elapsed().as_secs_f64());
        write_json(&export.join("SAVED_NETWORK_OUTPUTS.json"), &result)?;
        return Ok(result);
    }
    let calc: w::Returned = client
        .call(design, M::GetModule, w::text("FieldsReporter"))
        .await?;
    let calc = calc.service("aedt.module.Native")?;
    let pts = export.join("sample-points.pts");
    write_points(&pts, &request.points_m)?;
    let near = FieldSampleSet {
        root: &export,
        base: "near",
        point_file: &pts,
        points: &request.points_m,
    };
    let mut fields = serde_json::Map::new();
    for quantity in ["E", "H"] {
        let mut values = vec![[[0.; 2]; 3]; request.points_m.len()];
        for axis in 0..3 {
            let component = field(client, &calc, &near, quantity, axis, request).await?;
            for (row, value) in values.iter_mut().zip(component) {
                row[axis] = value;
            }
        }
        fields.insert(quantity.into(), json!(values));
    }
    write_json(
        &export.join("field-samples.json"),
        &json!({"points_m":request.points_m,"fields":fields,"frequency_hz":request.frequency_hz,"original_run_id":request.original_run_id,"fresh_solve":false}),
    )?;
    let copper = loss_roster(
        client,
        &calc,
        &export,
        "SurfaceLossDensity",
        &request.copper_objects,
        true,
        request,
    )
    .await?;
    let dielectric = loss_roster(
        client,
        &calc,
        &export,
        "VolumeLossDensity",
        &request.dielectric_objects,
        false,
        request,
    )
    .await?;
    let mut quadratures = vec![];
    for &n in &request.flux_samples_per_axis {
        let mut faces = vec![];
        let mut power = 0.;
        for axis in 0..3 {
            for side in 0..2 {
                let base = format!("flux-{n}-{axis}-{side}");
                let (points, weight) = face_points(request.flux_bounds_m, axis, side, n);
                let pts = export.join(format!("{base}.pts"));
                write_points(&pts, &points)?;
                let u = (axis + 1) % 3;
                let v = (axis + 2) % 3;
                let samples = FieldSampleSet {
                    root: &export,
                    base: &base,
                    point_file: &pts,
                    points: &points,
                };
                let eu = field(client, &calc, &samples, "E", u, request).await?;
                let ev = field(client, &calc, &samples, "E", v, request).await?;
                let hu = field(client, &calc, &samples, "H", u, request).await?;
                let hv = field(client, &calc, &samples, "H", v, request).await?;
                let signed = super::power::signed_flux(side, weight, &eu, &ev, &hu, &hv)?;
                power += signed;
                faces.push(json!({"axis":axis,"side":side,"points":points.len(),"weight_m2":weight,"signed_power_w":signed}));
            }
        }
        quadratures.push(json!({"samples_per_axis":n,"faces":faces,"outward_power_w":power}));
    }
    let radiation = quadratures
        .last()
        .and_then(|v| v["outward_power_w"].as_f64())
        .ok_or("Missing finite radiation integral")?;
    let after = source(client, &sol).await?;
    if !source_readback_equal(&after, &before) {
        return Err("Saved source changed during extraction".into());
    }
    let closure = (1. - s[0] * s[0] - s[1] * s[1] - radiation - copper - dielectric).abs();
    let result = json!({"schema":"metaclaw.hfss.rust-saved-output/1","output_scope":"complete","original_run_id":request.original_run_id,"solution":request.solution,"frequency_hz":request.frequency_hz,"s11":s,"zin_ohm":zin,"zin_method":"50*(1+native S11)/(1-native S11)","native_zin_ohm":native_z,"native_z_separately_exported":true,"native_z_consistency":consistency,"native_z_consistency_verified":true,"E_H_path":export.join("field-samples.json"),"point_count":request.points_m.len(),"source":before,"source_unchanged":true,"incident_power_w":1.,"copper_loss_w":copper,"dielectric_loss_w":dielectric,"radiated_power_w":radiation,"closure_over_incident":closure,"quadratures":quadratures,"fresh_solve":false,"analyze_calls":0,"independent_reference_qualification":false,"seconds":began.elapsed().as_secs_f64()});
    write_json(&export.join("SAVED_OUTPUTS.json"), &result)?;
    Ok(result)
}
