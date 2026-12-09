use super::*;
use std::{
    io::Write,
    path::PathBuf,
    sync::atomic::{AtomicUsize, Ordering},
};
use zip::{ZipWriter, write::SimpleFileOptions};

static SERIAL: AtomicUsize = AtomicUsize::new(0);
struct Scratch(PathBuf);
impl Scratch {
    fn new() -> Self {
        let parent = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tmp/field-view-tests");
        fs::create_dir_all(&parent).unwrap();
        let root = parent.canonicalize().unwrap().join(format!(
            "{}-{}",
            std::process::id(),
            SERIAL.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&root).unwrap();
        Self(root)
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let parent = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tmp/field-view-tests")
            .canonicalize()
            .unwrap();
        assert_eq!(
            self.0.canonicalize().unwrap().parent(),
            Some(parent.as_path())
        );
        fs::remove_dir_all(&self.0).unwrap();
    }
}

fn model() -> Value {
    json!({"scene":{"id":"test", "revision":1}, "source":{"frequency_hz":60e9}, "output_contract":{
        "physics_id":"physics", "design_id":"D0", "source_id":"source", "output_contract_id":"fields",
        "normalization_id":"one_watt_incident_phase_zero", "phasor":"exp(+jwt)", "field_amplitude":"peak", "component_order":"xyz",
        "points_m":vec![[1.,2.,3.];5038], "weights_m2":vec![1.;5038], "region_ids":vec!["air_near";5038], "point_ids":vec!["p";5038]}})
}
fn job(model: &Value) -> Value {
    json!({"id":"0123456789abcdef0123456789abcdef", "scene":model["scene"]})
}
fn npy(z: &mut ZipWriter<File>, name: &str, dtype: &str, shape: &str, bytes: &[u8]) {
    z.start_file(format!("{name}.npy"), SimpleFileOptions::default())
        .unwrap();
    let header = format!("{{'descr': '{dtype}', 'fortran_order': False, 'shape': {shape}, }}\n");
    z.write_all(b"\x93NUMPY\x01\x00").unwrap();
    z.write_all(&(header.len() as u16).to_le_bytes()).unwrap();
    z.write_all(header.as_bytes()).unwrap();
    z.write_all(bytes).unwrap();
}
fn strings(z: &mut ZipWriter<File>, name: &str, shape: &str, values: &[&str]) {
    let width = values
        .iter()
        .map(|s| s.chars().count())
        .max()
        .unwrap()
        .max(1);
    let raw = values
        .iter()
        .flat_map(|s| {
            s.chars()
                .map(u32::from)
                .chain(std::iter::repeat(0))
                .take(width)
        })
        .flat_map(u32::to_le_bytes)
        .collect::<Vec<_>>();
    npy(z, name, &format!("<U{width}"), shape, &raw);
}
fn numbers(z: &mut ZipWriter<File>, name: &str, dtype: &str, shape: &str, values: &[f64]) {
    npy(
        z,
        name,
        dtype,
        shape,
        &values
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    );
}
fn fixture(root: &Path, model: &Value, changed: Option<&str>) {
    fs::write(root.join("case.json"), serde_json::to_vec(model).unwrap()).unwrap();
    let contract = &model["output_contract"];
    let mut z = ZipWriter::new(File::create(root.join("payload.npz")).unwrap());
    for key in IDENTITIES {
        let value = if changed == Some(key) {
            "wrong"
        } else {
            contract[key].as_str().unwrap()
        };
        strings(&mut z, key, "()", &[value]);
    }
    for key in [
        "frequencies_hz",
        "field_frequencies_hz",
        "power_frequencies_hz",
        "pinc",
    ] {
        let value = if changed == Some(key) {
            2.
        } else if key == "pinc" {
            1.
        } else {
            60e9
        };
        numbers(&mut z, key, "<f8", "(1,)", &[value]);
    }
    for key in ["region_ids", "point_ids"] {
        let mut values = contract[key]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| s.as_str().unwrap())
            .collect::<Vec<_>>();
        if changed == Some(key) {
            values[0] = "wrong";
        }
        strings(&mut z, key, "(5038,)", &values);
    }
    let weights = vec![
        if changed == Some("weights_m2") {
            2.
        } else {
            1.
        };
        5038
    ];
    numbers(&mut z, "weights_m2", "<f8", "(5038,)", &weights);
    let mut points = [1., 2., 3.].repeat(5038);
    if changed == Some("points_m") {
        points[0] = 2.;
    }
    numbers(&mut z, "points_m", "<f8", "(5038,3)", &points);
    let mut fields = [3., 4., 0., 0., 0., 0.].repeat(5038);
    if changed == Some("nonfinite") {
        fields[0] = f64::NAN;
    }
    numbers(&mut z, "E", "<c16", "(1,5038,3)", &fields);
    numbers(&mut z, "H", "<c16", "(1,5038,3)", &fields);
    z.finish().unwrap();
}

#[test]
fn preserves_display_values_for_exact_owned_frozen_output() {
    let tmp = Scratch::new();
    let model = model();
    fixture(&tmp.0, &model, None);
    let value = load(&tmp.0, &job(&model), &model).unwrap();
    assert_eq!(value["E_magnitude_v_m"][0], 5.);
    assert_eq!(value["H_magnitude_a_m"][5037], 5.);
    metaclaw_studio::model::validate_field_view(&value, &job(&model)).unwrap();
}

#[test]
fn refuses_changed_payload_metadata_order_weights_points_and_nonfinite_fields() {
    let tmp = Scratch::new();
    let model = model();
    for key in IDENTITIES.into_iter().chain([
        "frequencies_hz",
        "field_frequencies_hz",
        "power_frequencies_hz",
        "pinc",
        "region_ids",
        "point_ids",
        "weights_m2",
        "points_m",
        "nonfinite",
    ]) {
        fixture(&tmp.0, &model, Some(key));
        assert!(
            load(&tmp.0, &job(&model), &model).is_err(),
            "accepted altered {key}"
        );
    }
}

#[test]
fn saved_case_cannot_redefine_installed_scene_or_contract() {
    let tmp = Scratch::new();
    let model = model();
    fixture(&tmp.0, &model, None);
    for key in ["scene", "output_contract", "source"] {
        let mut changed = model.clone();
        changed[key] = Value::Null;
        fs::write(
            tmp.0.join("case.json"),
            serde_json::to_vec(&changed).unwrap(),
        )
        .unwrap();
        assert!(load(&tmp.0, &job(&model), &model).is_err());
    }
}

#[test]
fn rejects_oversized_case_payload_and_nonregular_artifact_before_reading() {
    let tmp = Scratch::new();
    let model = model();
    fixture(&tmp.0, &model, None);
    File::options()
        .write(true)
        .open(tmp.0.join("case.json"))
        .unwrap()
        .set_len(CASE_LIMIT + 1)
        .unwrap();
    assert!(
        load(&tmp.0, &job(&model), &model)
            .unwrap_err()
            .to_string()
            .contains("size")
    );
    fixture(&tmp.0, &model, None);
    File::options()
        .write(true)
        .open(tmp.0.join("payload.npz"))
        .unwrap()
        .set_len(PAYLOAD_LIMIT + 1)
        .unwrap();
    assert!(
        load(&tmp.0, &job(&model), &model)
            .unwrap_err()
            .to_string()
            .contains("size")
    );
    fs::remove_file(tmp.0.join("case.json")).unwrap();
    fs::create_dir(tmp.0.join("case.json")).unwrap();
    assert!(load(&tmp.0, &job(&model), &model).is_err());
}

#[cfg(windows)]
#[test]
fn rejects_windows_junction_as_output_and_as_ancestor() {
    let tmp = Scratch::new();
    let target = tmp.0.join("original");
    fs::create_dir(&target).unwrap();
    let model = model();
    fixture(&target, &model, None);
    let link = tmp.0.join("replaced");
    let status = std::process::Command::new("cmd.exe")
        .args(["/c", "mklink", "/J"])
        .arg(&link)
        .arg(&target)
        .output()
        .unwrap();
    assert!(status.status.success(), "junction fixture unavailable");
    assert!(
        load(&link, &job(&model), &model)
            .unwrap_err()
            .to_string()
            .contains("reparse")
    );
    assert!(no_links(&link.join("case.json")).is_err());
    fs::remove_dir(&link).unwrap();
    assert!(target.join("case.json").is_file());
}

#[cfg(unix)]
#[test]
fn rejects_linked_display_files() {
    let tmp = Scratch::new();
    let model = model();
    fixture(&tmp.0, &model, None);
    fs::rename(tmp.0.join("payload.npz"), tmp.0.join("other.npz")).unwrap();
    std::os::unix::fs::symlink(tmp.0.join("other.npz"), tmp.0.join("payload.npz")).unwrap();
    assert!(load(&tmp.0, &job(&model), &model).is_err());
}

#[test]
#[ignore = "explicit retained output binding; read-only, no native execution"]
fn retained_output_compatibility() {
    let root = PathBuf::from(std::env::var("METACLAW_TEST_FIELD_ROOT").unwrap());
    let model: Value = serde_json::from_slice(
        &fs::read(std::env::var("METACLAW_TEST_FIELD_MODEL").unwrap()).unwrap(),
    )
    .unwrap();
    let value = load(&root, &job(&model), &model).unwrap();
    metaclaw_studio::model::validate_field_view(&value, &job(&model)).unwrap();
}
