use metaclaw_runtime::session::validate_session;
use serde_json::json;
use std::{
    fs,
    path::PathBuf,
    time::{SystemTime, UNIX_EPOCH},
};

fn fixture() -> PathBuf {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tmp/rust-session-tests")
        .join(format!(
            "{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
    fs::create_dir_all(root.join("executable")).unwrap();
    fs::create_dir_all(root.join("retained")).unwrap();
    fs::create_dir_all(root.join("inputs")).unwrap();
    let source = (0..(3 * 64 * 1024 + 17))
        .map(|n| (n % 251) as u8)
        .collect::<Vec<_>>();
    fs::write(root.join("executable/large.bin"), &source).unwrap();
    fs::write(root.join("retained/large.bin"), &source).unwrap();
    fs::write(root.join("original.json"), "input").unwrap();
    fs::write(root.join("inputs/copy.json"), "input").unwrap();
    write_manifest(
        &root,
        json!({"unknown_future_field":true,"inputs":[{
        "original":root.join("original.json"), "retained":"inputs/copy.json"}]}),
    );
    root
}

fn write_manifest(root: &std::path::Path, value: serde_json::Value) {
    let bytes = serde_json::to_vec(&value).unwrap();
    fs::write(root.join("session.json"), &bytes).unwrap();
    fs::write(root.join("session.retained.json"), &bytes).unwrap();
}

#[test]
fn streams_multiple_chunks_and_preserves_unknown_manifest_fields() {
    let root = fixture();
    let receipt = validate_session(&root).unwrap();
    assert_eq!(receipt.source_bytes, 3 * 64 * 1024 + 17);
    assert_eq!(receipt.source_files, 1);
    assert_eq!(receipt.input_files, 1);
    assert_eq!(receipt.input_bytes, 5);
    assert_eq!(receipt.manifest["unknown_future_field"], true);
    assert_eq!(receipt.comparison_buffer_bytes, 128 * 1024);
}

#[test]
fn detects_same_length_change_at_last_byte_and_roster_changes() {
    let root = fixture();
    let path = root.join("retained/large.bin");
    let mut bytes = fs::read(&path).unwrap();
    *bytes.last_mut().unwrap() ^= 1;
    fs::write(path, bytes).unwrap();
    assert!(
        validate_session(&root)
            .unwrap_err()
            .message
            .contains("bytes changed")
    );
    let root = fixture();
    fs::write(root.join("retained/extra"), "").unwrap();
    assert!(
        validate_session(&root)
            .unwrap_err()
            .message
            .contains("roster changed")
    );
}

#[test]
fn preserves_python_ignore_rules_and_empty_directories() {
    let root = fixture();
    fs::create_dir(root.join("executable/__pycache__")).unwrap();
    fs::write(root.join("executable/__pycache__/anything.py"), "ignored").unwrap();
    fs::write(root.join("executable/ignored.pyc"), "ignored").unwrap();
    fs::create_dir(root.join("executable/empty")).unwrap();
    for side in ["executable", "retained"] {
        fs::create_dir(root.join(side).join("directory.pyc")).unwrap();
        fs::write(
            root.join(side).join("directory.pyc/included.py"),
            "included",
        )
        .unwrap();
    }
    assert_eq!(validate_session(&root).unwrap().source_files, 2);
}

#[test]
fn rejects_changed_manifest_and_input_bytes() {
    let root = fixture();
    fs::write(root.join("session.json"), "{}").unwrap();
    assert!(
        validate_session(&root)
            .unwrap_err()
            .message
            .contains("manifest changed")
    );
    let root = fixture();
    fs::write(root.join("original.json"), "alter").unwrap();
    assert!(
        validate_session(&root)
            .unwrap_err()
            .message
            .contains("Frozen input")
    );
}

#[test]
fn rejects_retained_escape_and_explicit_manifest_resource_excess() {
    let root = fixture();
    write_manifest(
        &root,
        json!({"inputs":[{"original":root.join("original.json"),
        "retained":"../escape"}]}),
    );
    assert!(
        validate_session(&root)
            .unwrap_err()
            .message
            .contains("inside its session")
    );
    let root = fixture();
    fs::OpenOptions::new()
        .write(true)
        .open(root.join("session.json"))
        .unwrap()
        .set_len(16 * 1024 * 1024 + 1)
        .unwrap();
    assert_eq!(
        validate_session(&root).unwrap_err().code,
        metaclaw_contracts::ErrorCode::ResourceUnavailable
    );
}

#[test]
fn cannot_write_validation_receipt_into_frozen_session() {
    let root = fixture();
    let target = root.join("executable/new.json");
    let error = metaclaw_runtime::session::validate_session_to_file(&root, &target).unwrap_err();
    assert!(error.message.contains("outside the frozen session"));
    assert!(!target.exists());
    assert_eq!(validate_session(&root).unwrap().source_files, 1);
}
