//! Read-only, bounded direct-byte validation of an existing Python executable session.
//!
//! This is an explicit private operation, not a production delegation or a security
//! boundary against a concurrent filesystem attacker. Callers retain ownership of
//! the frozen session while this operation runs. No checksums or timestamps identify
//! content. Links/reparse points and retained paths escaping the session are rejected.
use metaclaw_contracts::{ApiError, ErrorCode};
use serde::Serialize;
use serde_json::Value;
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::Read,
    path::{Component, Path, PathBuf},
    time::Instant,
};

const BUFFER_BYTES: usize = 64 * 1024;
const MANIFEST_BYTES: u64 = 16 * 1024 * 1024;
const MAX_FILES: usize = 250_000;
const MAX_NAMES_BYTES: usize = 64 * 1024 * 1024;
const MAX_DEPTH: usize = 256;

#[derive(Debug, Serialize)]
pub struct SessionValidation {
    pub schema: &'static str,
    pub valid: bool,
    pub manifest: Value,
    pub source_files: usize,
    pub source_bytes: u64,
    pub input_files: usize,
    pub input_bytes: u64,
    pub manifest_s: f64,
    pub roster_s: f64,
    pub source_comparison_s: f64,
    pub input_comparison_s: f64,
    pub validation_s: f64,
    pub comparison_buffer_bytes: usize,
    pub stricter_link_policy: &'static str,
    pub concurrent_mutation_protection: bool,
}

/// Validate and save a new receipt outside the frozen session being checked.
pub fn validate_session_to_file(
    directory: &Path,
    output: &Path,
) -> Result<SessionValidation, ApiError> {
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    no_links(directory)?;
    no_links(parent)?;
    let directory = fs::canonicalize(directory)?;
    if fs::canonicalize(parent)?.starts_with(&directory) {
        return Err(ApiError::invalid(
            "validation receipt must be outside the frozen session",
        ));
    }
    let receipt = validate_session(&directory)?;
    crate::atomic_json_new(output, &receipt)?;
    Ok(receipt)
}

fn limit(message: &str) -> ApiError {
    ApiError::new(ErrorCode::ResourceUnavailable, message)
}

fn is_link(metadata: &fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        // Windows junctions are reparse points even when not reported as symlinks.
        metadata.file_attributes() & 0x400 != 0
    }
    #[cfg(not(windows))]
    {
        metadata.file_type().is_symlink()
    }
}

fn no_links(path: &Path) -> Result<(), ApiError> {
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()?.join(path)
    };
    let mut prefix = PathBuf::new();
    for component in absolute.components() {
        prefix.push(component.as_os_str());
        if matches!(component, Component::Prefix(_) | Component::RootDir) {
            continue;
        }
        let metadata = fs::symlink_metadata(&prefix)?;
        if is_link(&metadata) {
            return Err(ApiError::invalid(format!(
                "session validation rejects links/reparse points: {}",
                prefix.display()
            )));
        }
    }
    Ok(())
}

fn fill(file: &mut File, buffer: &mut [u8]) -> Result<usize, ApiError> {
    let mut count = 0;
    while count < buffer.len() {
        match file.read(&mut buffer[count..]) {
            Ok(0) => break,
            Ok(n) => count += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e.into()),
        }
    }
    Ok(count)
}

fn equal_bytes(left: &Path, right: &Path, failure: &str) -> Result<u64, ApiError> {
    let mut a = File::open(left)?;
    let mut b = File::open(right)?;
    if !a.metadata()?.is_file() || !b.metadata()?.is_file() {
        return Err(ApiError::invalid("session content must be a regular file"));
    }
    if a.metadata()?.len() != b.metadata()?.len() {
        return Err(ApiError::invalid(failure));
    }
    let mut a_buffer = vec![0; BUFFER_BYTES];
    let mut b_buffer = vec![0; BUFFER_BYTES];
    let mut compared: u64 = 0;
    loop {
        let a_count = fill(&mut a, &mut a_buffer)?;
        let b_count = fill(&mut b, &mut b_buffer)?;
        if a_count != b_count || a_buffer[..a_count] != b_buffer[..b_count] {
            return Err(ApiError::invalid(failure));
        }
        if a_count == 0 {
            return Ok(compared);
        }
        compared = compared
            .checked_add(a_count as u64)
            .ok_or_else(|| limit("session byte count overflow"))?;
    }
}

fn roster(root: &Path) -> Result<BTreeMap<String, PathBuf>, ApiError> {
    let mut result = BTreeMap::new();
    // Python rglob on a missing root yields no files; preserve that roster rule.
    let metadata = match fs::symlink_metadata(root) {
        Ok(value) => value,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(result),
        Err(error) => return Err(error.into()),
    };
    no_links(root)?;
    if !metadata.is_dir() {
        return Ok(result);
    }
    if root.components().any(|x| x.as_os_str() == "__pycache__") {
        return Ok(result);
    }
    let mut pending = vec![(root.to_path_buf(), 0)];
    let mut names_bytes = 0usize;
    while let Some((directory, depth)) = pending.pop() {
        if depth > MAX_DEPTH {
            return Err(limit("session directory depth exceeds 256"));
        }
        for entry in fs::read_dir(directory)? {
            let entry = entry?;
            let name = entry.file_name();
            if name == "__pycache__" {
                continue;
            }
            let path = entry.path();
            if path.extension().is_some_and(|x| x == "pyc") {
                // Python includes descendants of directories named *.pyc.
                if !entry.file_type()?.is_dir() {
                    continue;
                }
            }
            let metadata = fs::symlink_metadata(&path)?;
            if is_link(&metadata) {
                return Err(ApiError::invalid(format!(
                    "session validation rejects links/reparse points: {}",
                    path.display()
                )));
            }
            if metadata.is_dir() {
                pending.push((path, depth + 1));
                if pending.len() > MAX_FILES {
                    return Err(limit("session pending-directory limit exceeded"));
                }
            } else if metadata.is_file() {
                let relative = path
                    .strip_prefix(root)
                    .map_err(|_| ApiError::invalid("invalid session roster path"))?;
                let key = relative
                    .to_str()
                    .ok_or_else(|| ApiError::invalid("session path is not Unicode"))?;
                #[cfg(windows)]
                let key = key.replace('\\', "/");
                #[cfg(not(windows))]
                let key = key.to_owned();
                names_bytes = names_bytes
                    .checked_add(key.len())
                    .ok_or_else(|| limit("session names overflow"))?;
                if result.len() >= MAX_FILES || names_bytes > MAX_NAMES_BYTES {
                    return Err(limit(
                        "session roster exceeds explicit file/name memory budget",
                    ));
                }
                result.insert(key, path);
            }
        }
    }
    Ok(result)
}

/// Preserve Python file-roster and byte equality, with explicit input/resource limits.
/// Unknown manifest fields are retained unchanged. No native solver is started.
pub fn validate_session(directory: &Path) -> Result<SessionValidation, ApiError> {
    let started = Instant::now();
    no_links(directory)?;
    let directory = fs::canonicalize(directory)?;
    let manifest_path = directory.join("session.json");
    let retained_manifest = directory.join("session.retained.json");
    no_links(&manifest_path)?;
    no_links(&retained_manifest)?;
    if fs::metadata(&manifest_path)?.len() > MANIFEST_BYTES {
        return Err(limit("session manifest exceeds 16 MiB"));
    }
    equal_bytes(
        &manifest_path,
        &retained_manifest,
        "Session manifest changed",
    )?;
    let mut raw = Vec::new();
    File::open(&manifest_path)?
        .take(MANIFEST_BYTES + 1)
        .read_to_end(&mut raw)?;
    if raw.len() as u64 > MANIFEST_BYTES {
        return Err(limit("session manifest exceeds 16 MiB"));
    }
    let manifest: Value = serde_json::from_slice(&raw)?;
    let inputs = manifest["inputs"]
        .as_array()
        .ok_or_else(|| ApiError::invalid("session inputs must be an array"))?;
    let manifest_s = started.elapsed().as_secs_f64();
    let phase = Instant::now();
    let executable = roster(&directory.join("executable"))?;
    let retained = roster(&directory.join("retained"))?;
    if executable.keys().ne(retained.keys()) {
        return Err(ApiError::invalid("Executable snapshot file roster changed"));
    }
    let roster_s = phase.elapsed().as_secs_f64();
    let phase = Instant::now();
    let mut source_bytes = 0u64;
    for (name, left) in &executable {
        source_bytes = source_bytes
            .checked_add(equal_bytes(
                left,
                &retained[name],
                &format!("Executable snapshot bytes changed: {name}"),
            )?)
            .ok_or_else(|| limit("source byte count overflow"))?;
    }
    let source_comparison_s = phase.elapsed().as_secs_f64();
    let phase = Instant::now();
    let mut input_bytes = 0u64;
    for item in inputs {
        let original = item["original"]
            .as_str()
            .ok_or_else(|| ApiError::invalid("original input path must be a string"))?;
        let retained = Path::new(
            item["retained"]
                .as_str()
                .ok_or_else(|| ApiError::invalid("retained input path must be a string"))?,
        );
        if retained.as_os_str().is_empty()
            || retained
                .components()
                .any(|x| !matches!(x, Component::Normal(_) | Component::CurDir))
        {
            return Err(ApiError::invalid(
                "retained input must stay inside its session",
            ));
        }
        let retained = directory.join(retained);
        no_links(Path::new(original))?;
        no_links(&retained)?;
        input_bytes = input_bytes
            .checked_add(equal_bytes(
                Path::new(original),
                &retained,
                &format!("Frozen input bytes changed: {original}"),
            )?)
            .ok_or_else(|| limit("input byte count overflow"))?;
    }
    Ok(SessionValidation {
        schema: "metaclaw.session.validation/1",
        valid: true,
        source_files: executable.len(),
        source_bytes,
        input_files: inputs.len(),
        input_bytes,
        manifest,
        manifest_s,
        roster_s,
        source_comparison_s,
        input_comparison_s: phase.elapsed().as_secs_f64(),
        validation_s: started.elapsed().as_secs_f64(),
        comparison_buffer_bytes: 2 * BUFFER_BYTES,
        stricter_link_policy: "reject non-ignored links/reparse points and escaping retained inputs",
        concurrent_mutation_protection: false,
    })
}
