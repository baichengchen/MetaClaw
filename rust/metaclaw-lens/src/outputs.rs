//! Bounded six-artifact compatibility export with verified bytes and a last-written
//! result marker. Files are flushed explicitly; this is not a power-loss guarantee.
use metaclaw_contracts::{ApiError, ErrorCode, hemisphere as contract};
use serde_json::{Value, json};
use std::{
    fs,
    io::{Cursor, Read, Write},
    path::Path,
};
use zip::{CompressionMethod, ZipWriter, write::SimpleFileOptions};
type Result<T> = std::result::Result<T, ApiError>;
fn invalid(e: impl std::fmt::Display) -> ApiError {
    ApiError::new(ErrorCode::Io, e.to_string())
}
fn write_new(path: &Path, bytes: &[u8]) -> Result<()> {
    {
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)?;
        file.write_all(bytes)?;
        file.sync_all()?;
    }
    if fs::read(path)? != bytes {
        return Err(invalid("Artifact readback differs"));
    }
    Ok(())
}
fn yaml(v: &Value) -> Result<Vec<u8>> {
    metaclaw_contracts::yaml_output::encode(v, 2 * 1024 * 1024).map(String::into_bytes)
}
fn npy(dtype: &str, shape: &[usize], payload: &[u8]) -> Vec<u8> {
    let shape = if shape.is_empty() {
        "()".into()
    } else {
        format!(
            "({},)",
            shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        )
    };
    let mut header = format!("{{'descr': '{dtype}', 'fortran_order': False, 'shape': {shape}, }}");
    let padding = (64 - (10 + header.len() + 1) % 64) % 64;
    header.push_str(&" ".repeat(padding));
    header.push('\n');
    let mut out = b"\x93NUMPY\x01\x00".to_vec();
    out.extend((header.len() as u16).to_le_bytes());
    out.extend(header.bytes());
    out.extend(payload);
    out
}
fn string_npy(v: &str) -> Vec<u8> {
    let mut bytes = Vec::new();
    for c in v.chars() {
        bytes.extend((c as u32).to_le_bytes());
    }
    npy(&format!("<U{}", v.chars().count()), &[], &bytes)
}
fn doubles_npy(shape: &[usize], values: impl IntoIterator<Item = f64>, complex: bool) -> Vec<u8> {
    let mut bytes = Vec::new();
    for x in values {
        bytes.extend(x.to_le_bytes());
    }
    npy(if complex { "<c16" } else { "<f8" }, shape, &bytes)
}
/// Requires an exact service-bound analytical evaluation. Controls are kept in
/// numerical diagnostics and cannot masquerade as a design-evaluation result.
pub fn save(directory: &Path, result: &mut Value) -> Result<()> {
    save_scalar(
        directory,
        result,
        "metahz.lens-hemisphere-fields/v2",
        contract::validate_result,
        &contract::ARTIFACTS,
    )
}
/// Both scalar models retain the same six logical containers. Their immutable
/// physical/result validators and NPZ schemas remain separate.
pub(crate) fn save_scalar(
    directory: &Path,
    result: &mut Value,
    fields_schema: &str,
    validate: fn(&Value, Option<&str>, Option<&Value>) -> Result<()>,
    artifacts: &[&str],
) -> Result<()> {
    result["artifacts"] = json!(artifacts);
    validate(result, None, None)?;
    if result["search_mode"] != "ado" {
        return Err(ApiError::invalid("Missing declared search protocol"));
    }
    fs::create_dir(directory)?;
    if artifacts.contains(&"trace.yaml") {
        let trace = metaclaw_contracts::yaml_output::encode(&result["search"], 8 * 1024 * 1024)?;
        write_new(&directory.join("trace.yaml"), trace.as_bytes())?;
    }
    for (name, key) in [
        ("scene.yaml", "scene"),
        ("candidate.yaml", "candidate"),
        ("metrics.yaml", "metrics"),
    ] {
        write_new(&directory.join(name), &yaml(&result[key])?)?;
    }
    let observation = &result["observation"];
    let points = observation["points_m"].as_array().unwrap();
    let n = points.len();
    let mut arrays = vec![
        ("schema", string_npy(fields_schema)),
        ("run_id", string_npy(result["run_id"].as_str().unwrap())),
        (
            "candidate_id",
            string_npy(result["candidate_id"].as_str().unwrap()),
        ),
        (
            "points_m",
            doubles_npy(
                &[n, 3],
                points
                    .iter()
                    .flat_map(|p| p.as_array().unwrap().iter().map(|x| x.as_f64().unwrap())),
                false,
            ),
        ),
    ];
    for name in ["bare", "lens"] {
        arrays.push((
            name,
            doubles_npy(
                &[n],
                (0..n).flat_map(|i| {
                    [
                        observation[name]["real"][i].as_f64().unwrap(),
                        observation[name]["imag"][i].as_f64().unwrap(),
                    ]
                }),
                true,
            ),
        ));
    }
    let mut zip = ZipWriter::new(Cursor::new(Vec::new()));
    let options = SimpleFileOptions::default()
        .compression_method(CompressionMethod::Deflated)
        .compression_level(Some(1));
    for (name, bytes) in &arrays {
        zip.start_file(format!("{name}.npy"), options)
            .map_err(invalid)?;
        zip.write_all(bytes)?;
    }
    let bytes = zip.finish().map_err(invalid)?.into_inner();
    write_new(&directory.join("fields.npz"), &bytes)?;
    let mut check = zip::ZipArchive::new(Cursor::new(fs::read(directory.join("fields.npz"))?))
        .map_err(invalid)?;
    if check.len() != arrays.len() {
        return Err(invalid("Numerical array roster differs"));
    }
    for (name, expected) in &arrays {
        let mut data = Vec::new();
        check
            .by_name(&format!("{name}.npy"))
            .map_err(invalid)?
            .take(1024 * 1024 + 1)
            .read_to_end(&mut data)?;
        if &data != expected {
            return Err(invalid("Numerical array readback differs"));
        }
    }
    let mut csv = String::from("x_m,y_m,z_m,bare_real,bare_imag,lens_real,lens_imag\n");
    for (i, point) in points.iter().enumerate() {
        let row = [
            point[0].as_f64().unwrap(),
            point[1].as_f64().unwrap(),
            point[2].as_f64().unwrap(),
            observation["bare"]["real"][i].as_f64().unwrap(),
            observation["bare"]["imag"][i].as_f64().unwrap(),
            observation["lens"]["real"][i].as_f64().unwrap(),
            observation["lens"]["imag"][i].as_f64().unwrap(),
        ];
        csv.push_str(&row.iter().map(f64::to_string).collect::<Vec<_>>().join(","));
        csv.push('\n');
    }
    write_new(&directory.join("fields.csv"), csv.as_bytes())?;
    let marker = directory.join("result.partial");
    let output = metaclaw_contracts::yaml_output::encode(
        result,
        if artifacts.contains(&"trace.yaml") {
            8 * 1024 * 1024
        } else {
            2 * 1024 * 1024
        },
    )?;
    write_new(&marker, output.as_bytes())?;
    let parsed: Value = serde_yaml_ng::from_slice(&fs::read(&marker)?).map_err(invalid)?;
    validate(&parsed, result["run_id"].as_str(), Some(&result["scene"]))?;
    fs::rename(marker, directory.join("result.yaml"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn old_result_cannot_be_overwritten_and_partial_is_not_completion() {
        let mut scene = contract::default_scene();
        scene["shell"]["inner_radius_m"] = json!(0.02);
        scene["shell"]["nominal_pitch_m"] = json!(0.002);
        let c = crate::hemisphere::candidate(&scene, "test", "design").unwrap();
        let mut r = crate::hemisphere::evaluate(&scene, &c, true, || false, |_| {}).unwrap();
        r["run_id"] = json!("test-result");
        r["requested_solver"] = json!("analytical");
        r["action"] = json!("evaluate");
        r["search_mode"] = json!("ado");
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tmp/lens-output-fixtures");
        fs::create_dir_all(&root).unwrap();
        let dir = root.join(format!(
            "{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        save(&dir, &mut r).unwrap();
        assert!(dir.join("result.yaml").is_file());
        assert!(!dir.join("result.partial").exists());
        assert!(save(&dir, &mut r).is_err());
        // Only this uniquely created successful fixture is removed.
        assert!(
            dir.canonicalize()
                .unwrap()
                .starts_with(root.canonicalize().unwrap())
        );
        fs::remove_dir_all(dir).unwrap();
    }
}
