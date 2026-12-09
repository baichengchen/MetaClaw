//! Exact distant-field export and no-solve reopening through the planar owner.
use crate::{
    distant_result::{Arrays, Complete, Result, Values, require},
    planar_outputs as export,
};
use metaclaw_contracts::ApiError;
use num_complex::Complex64 as C;
use serde_json::{Value, json};
use std::{
    io::{Cursor, Read},
    path::Path,
};
const ARRAY_LIMIT: usize = 48 << 20;
const ARCHIVE_LIMIT: usize = 50 << 20;
const SCHEMA: &str = "metahz.lens-distant-focus-fields/v1";
fn invalid(v: impl std::fmt::Display) -> ApiError {
    ApiError::invalid(v.to_string())
}
pub fn build(result: &Value, arrays: &Arrays) -> Result<export::Bundle> {
    crate::distant_validation::validate_arrays(result,arrays)?;
    require(
        result["distant_focus"].is_object(),
        "Distant result metadata required",
    )?;
    require(
        !arrays.arrays.is_empty() && arrays.bytes <= ARRAY_LIMIT,
        "Required bounded distant arrays are absent",
    )?;
    let run = result["run_id"]
        .as_str()
        .ok_or_else(|| invalid("Run identity absent"))?;
    let candidate = result["candidate_id"]
        .as_str()
        .ok_or_else(|| invalid("Candidate identity absent"))?;
    require(
        result["candidate"]["id"] == candidate
            && result["distant_focus"]["run_id"] == run
            && result["distant_focus"]["candidate_id"] == candidate,
        "Distant array/result owner differs",
    )?;
    let mut members = vec![
        ("schema".into(), export::text_npy(SCHEMA)?),
        ("run_id".into(), export::text_npy(run)?),
        ("candidate_id".into(), export::text_npy(candidate)?),
    ];
    let mut manifest = Vec::new();
    let mut admitted = Arrays::default();
    for a in &arrays.arrays {
        // Public Array fields cannot bypass name/shape/finiteness/size admission.
        admitted.insert(&a.name, a.shape.clone(), a.values.clone())?;
        let (dtype, npy) = match &a.values {
            Values::Real(v) => ("float64", export::f64_npy(&a.shape, v.iter().copied())),
            Values::Complex(v) => {
                let payload = v
                    .iter()
                    .flat_map(|c| [c.re, c.im])
                    .flat_map(f64::to_le_bytes)
                    .collect::<Vec<_>>();
                ("complex128", export::npy("<c16", &a.shape, &payload))
            }
        };
        manifest.push(json!({"name":a.name,"shape":a.shape,"dtype":dtype}));
        members.push((a.name.clone(), npy));
    }
    drop(admitted);
    let bytes = export::npz(&members)?;
    require(
        bytes.len() <= ARCHIVE_LIMIT,
        "Distant archive exceeds bounded encoded size",
    )?;
    drop(members);
    let mut source = result.clone();
    source["distant_focus"]["field_artifact"] =
        json!({"name":"distant-focus.npz","run_id":run,"candidate_id":candidate,"arrays":manifest});
    let mut bundle = export::build(&source)?;
    let artifacts = bundle.result["artifacts"]
        .as_array_mut()
        .ok_or_else(|| invalid("Artifact roster absent"))?;
    let position = artifacts
        .iter()
        .position(|v| v == "geometry.npz")
        .map_or(9, |n| n + 1)
        .min(artifacts.len());
    artifacts.insert(position, json!("distant-focus.npz"));
    bundle.files.retain(|(name, _)| *name != "result.yaml");
    bundle.files.insert(0, ("distant-focus.npz", bytes));
    bundle.files.push((
        "result.yaml",
        export::yaml_checked(&bundle.result, export::MAX_RESULT_BYTES)?,
    ));
    Ok(bundle)
}
pub fn save(directory: &Path, complete: &mut Complete) -> Result<()> {
    let bundle = build(&complete.result, &complete.arrays)?;
    export::publish(directory, &bundle)?;
    complete.result = bundle.result;
    Ok(())
}
fn member(
    z: &mut zip::ZipArchive<Cursor<Vec<u8>>>,
    index: usize,
    name: &str,
    limit: usize,
) -> Result<Vec<u8>> {
    let mut file = z.by_index(index).map_err(invalid)?;
    require(
        file.name().map_err(invalid)? == format!("{name}.npy") && file.size() <= limit as u64,
        "Distant archive member name/size differs",
    )?;
    let mut data = Vec::with_capacity(file.size() as usize);
    file.by_ref()
        .take(limit as u64 + 1)
        .read_to_end(&mut data)?;
    require(data.len() <= limit, "Expanded distant member too large")?;
    Ok(data)
}
pub fn read_arrays(directory: &Path, result: &Value) -> Result<Arrays> {
    let metadata = &result["distant_focus"]["field_artifact"];
    require(
        metadata["name"] == "distant-focus.npz"
            && metadata["run_id"] == result["run_id"]
            && metadata["candidate_id"] == result["candidate_id"],
        "Distant archive binding differs",
    )?;
    let manifest = metadata["arrays"]
        .as_array()
        .filter(|v| !v.is_empty() && v.len() <= 1024)
        .ok_or_else(|| invalid("Bounded array manifest required"))?;
    let bytes = export::read_bounded(&directory.join("distant-focus.npz"), ARCHIVE_LIMIT)?;
    let mut z = zip::ZipArchive::new(Cursor::new(bytes)).map_err(invalid)?;
    require(
        z.len() == manifest.len() + 3,
        "Distant archive roster differs",
    )?;
    for (i, (key, want)) in [
        ("schema", SCHEMA),
        (
            "run_id",
            result["run_id"]
                .as_str()
                .ok_or_else(|| invalid("Missing run"))?,
        ),
        (
            "candidate_id",
            result["candidate_id"]
                .as_str()
                .ok_or_else(|| invalid("Missing candidate"))?,
        ),
    ]
    .into_iter()
    .enumerate()
    {
        require(
            member(&mut z, i, key, 4096)? == export::text_npy(want)?,
            "Distant archive identity differs",
        )?;
    }
    let mut arrays = Arrays::default();
    for (i, row) in manifest.iter().enumerate() {
        let name = row["name"]
            .as_str()
            .ok_or_else(|| invalid("Array name absent"))?;
        let shape: Vec<usize> = serde_json::from_value(row["shape"].clone()).map_err(invalid)?;
        require(
            shape.len() <= 4,
            "Distant array rank exceeds supported evidence",
        )?;
        let dtype = row["dtype"]
            .as_str()
            .ok_or_else(|| invalid("Array dtype absent"))?;
        let (descr, width) = match dtype {
            "float64" => ("<f8", 8),
            "complex128" => ("<c16", 16),
            _ => return Err(invalid("Unsupported distant numerical dtype")),
        };
        let n = shape
            .iter()
            .try_fold(1usize, |a, b| a.checked_mul(*b))
            .ok_or_else(|| invalid("Array shape overflow"))?;
        let size = n
            .checked_mul(width)
            .filter(|v| *v <= ARRAY_LIMIT - arrays.bytes)
            .ok_or_else(|| invalid("Expanded distant evidence exceeds48MiB"))?;
        let header = export::npy(descr, &shape, &[]);
        let data = member(&mut z, i + 3, name, header.len() + size)?;
        require(
            data.len() == header.len() + size && data[..header.len()] == header,
            "Distant numerical header/shape/dtype differs",
        )?;
        let values = data[header.len()..]
            .as_chunks::<8>().0.iter()
            .map(|v| f64::from_le_bytes(*v))
            .collect::<Vec<_>>();
        let values = if width == 8 {
            Values::Real(values)
        } else {
            Values::Complex(values.as_chunks::<2>().0.iter().map(|v| C::new(v[0], v[1])).collect())
        };
        arrays.insert(name, shape, values)?;
    }
    Ok(arrays)
}
pub(crate) fn verified_bundle(directory: &Path, parsed: Value) -> Result<export::Bundle> {
    let arrays = read_arrays(directory, &parsed)?;
    let mut source = parsed.clone();
    let object = source
        .as_object_mut()
        .ok_or_else(|| invalid("Result object required"))?;
    for key in export::EXPORT_KEYS {
        object.remove(key);
    }
    source["distant_focus"]
        .as_object_mut()
        .ok_or_else(|| invalid("Distant metadata absent"))?
        .remove("field_artifact");
    let bundle = build(&source, &arrays)?;
    require(
        bundle.result == parsed,
        "Distant export metadata differs from retained evidence",
    )?;
    require(
        !directory.join("result.yaml.partial").exists(),
        "Unpublished result staging file present",
    )?;
    for (name, bytes) in &bundle.files {
        require(
            export::read_bounded(&directory.join(name), bytes.len())? == *bytes,
            "Saved distant output differs from retained evidence",
        )?;
    }
    Ok(bundle)
}
