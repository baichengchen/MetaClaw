//! Folder helpers for the command-line tool and tests (feature `std-fs`). The rest of the crate does no I/O.

use std::io;
use std::path::Path;

use crate::path::normalize;
use crate::workspace::{Limits, Workspace};

fn invalid(m: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, m)
}

/// Every file below `root` as `(workspace path, bytes)`, in path order, skipping folders whose name is in
/// `skip_folders` (for example `__pycache__`). Symbolic links are not followed. Paths are relative to `root`.
pub fn read_folder(
    root: &Path,
    skip_folders: &[&str],
    limits: &Limits,
) -> io::Result<Vec<(String, Vec<u8>)>> {
    let mut out = Vec::new();
    let mut total = 0u64;
    walk(root, "", skip_folders, limits, &mut total, &mut out)?;
    out.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(out)
}

fn walk(
    dir: &Path,
    prefix: &str,
    skip: &[&str],
    limits: &Limits,
    total: &mut u64,
    out: &mut Vec<(String, Vec<u8>)>,
) -> io::Result<()> {
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry
            .file_name()
            .into_string()
            .map_err(|n| invalid(format!("{n:?} is not a UTF-8 file name")))?;
        let rel = if prefix.is_empty() {
            name.clone()
        } else {
            format!("{prefix}/{name}")
        };
        let kind = entry.file_type()?;
        if kind.is_symlink() {
            continue;
        }
        if kind.is_dir() {
            if !skip.contains(&name.as_str()) {
                walk(&entry.path(), &rel, skip, limits, total, out)?;
            }
            continue;
        }
        let len = entry.metadata()?.len();
        if len > limits.max_file_bytes {
            return Err(invalid(format!(
                "{rel}: {len} bytes, over the limit of {}",
                limits.max_file_bytes
            )));
        }
        *total += len;
        if *total > limits.max_total_bytes || out.len() >= limits.max_files {
            return Err(invalid(format!(
                "{}: over the workspace limits",
                dir.display()
            )));
        }
        out.push((rel, std::fs::read(entry.path())?));
    }
    Ok(())
}

/// A workspace from several sub-folders of `root` (`["board", "lib"]`), keeping their names as
/// the first path segment.
pub fn read_workspace(
    root: &Path,
    folders: &[&str],
    skip_folders: &[&str],
    limits: &Limits,
) -> io::Result<Workspace> {
    let mut entries = Vec::new();
    for f in folders {
        for (p, b) in read_folder(&root.join(f), skip_folders, limits)? {
            entries.push((format!("{f}/{p}"), b));
        }
    }
    Workspace::from_entries(entries, limits).map_err(|e| invalid(e.to_string()))
}

/// Write files below `root`, creating folders. Each path is normalized first, so nothing lands outside `root`.
pub fn write_files<'a>(
    root: &Path,
    files: impl IntoIterator<Item = (&'a str, &'a [u8])>,
) -> io::Result<usize> {
    let mut n = 0;
    for (p, bytes) in files {
        let rel = normalize(p).map_err(|e| invalid(e.to_string()))?;
        let target = root.join(&rel);
        if let Some(dir) = target.parent() {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(&target, bytes)?;
        n += 1;
    }
    Ok(n)
}
