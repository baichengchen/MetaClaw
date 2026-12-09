use super::Result;
use serde_json::Value;
use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::Path,
};
pub const DOCUMENT: u64 = 16 << 20;
pub const ARTIFACT: u64 = 128 << 20;
pub fn safe(path: &Path) -> Result<()> {
    crate::field_view::no_links(path).map_err(|e| e.to_string())
}
pub fn directory(path: &Path) -> Result<()> {
    if !path.is_absolute() {
        return Err("Amplifier paths must be absolute".into());
    }
    for ancestor in path.ancestors() {
        match fs::symlink_metadata(ancestor) {
            Ok(_) => {
                safe(ancestor)?;
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.to_string()),
        }
    }
    fs::create_dir_all(path).map_err(|e| e.to_string())?;
    safe(path)?;
    if !path.is_dir() {
        return Err("Amplifier root is not a directory".into());
    }
    Ok(())
}
pub fn bytes(path: &Path, max: u64) -> Result<Vec<u8>> {
    safe(path)?;
    let f = File::open(path).map_err(|e| e.to_string())?;
    let m = f.metadata().map_err(|e| e.to_string())?;
    if !m.is_file() || m.len() > max {
        return Err("Amplifier artifact is not a bounded regular file".into());
    }
    let mut b = Vec::new();
    f.take(max + 1)
        .read_to_end(&mut b)
        .map_err(|e| e.to_string())?;
    if b.len() as u64 > max {
        return Err("Amplifier artifact grew past its limit".into());
    }
    Ok(b)
}
pub fn yaml(path: &Path, max: u64) -> Result<Value> {
    serde_yaml_ng::from_slice(&bytes(path, max)?)
        .map_err(|e| format!("Invalid amplifier YAML: {e}"))
}
pub fn json(path: &Path, max: u64) -> Result<Value> {
    serde_json::from_slice(&bytes(path, max)?).map_err(|e| format!("Invalid amplifier JSON: {e}"))
}
pub fn new(path: &Path, v: &Value) -> Result<()> {
    safe(path.parent().ok_or("Missing amplifier parent")?)?;
    crate::atomic_json_new(path, v).map_err(|e| e.to_string())
}
pub fn save_yaml(path: &Path, v: &Value, replace: bool) -> Result<()> {
    let encoded =
        metaclaw_contracts::yaml_output::encode(v, DOCUMENT as usize).map_err(|e| e.to_string())?;
    save(path, encoded.as_bytes(), replace)
}
pub fn save(path: &Path, bytes: &[u8], replace: bool) -> Result<()> {
    safe(path.parent().ok_or("Missing amplifier parent")?)?;
    if path.exists() {
        safe(path)?;
        if !replace {
            return Err("Amplifier output already exists".into());
        }
    }
    let temporary = path.with_extension("partial");
    let mut f = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)
        .map_err(|e| e.to_string())?;
    f.write_all(bytes)
        .and_then(|()| f.sync_all())
        .map_err(|e| e.to_string())?;
    drop(f);
    if replace {
        fs::rename(&temporary, path).map_err(|e| e.to_string())?;
    } else {
        fs::hard_link(&temporary, path).map_err(|e| e.to_string())?;
        fs::remove_file(&temporary).map_err(|e| e.to_string())?;
    }
    Ok(())
}
pub fn id() -> Result<String> {
    let mut b = [0; 6];
    getrandom::fill(&mut b).map_err(|e| e.to_string())?;
    Ok(b.iter().map(|b| format!("{b:02x}")).collect())
}
pub fn now() -> Result<String> {
    let ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|e| e.to_string())?
        .as_millis();
    crate::lens_jobs::utc_iso(u64::try_from(ms).map_err(|_| "Timestamp overflow")?)
        .map_err(|e| e.to_string())
}
pub fn tree_bytes(root: &Path) -> Result<u64> {
    let mut dirs = vec![(root.to_path_buf(), 0)];
    let mut count = 0usize;
    let mut total = 0u64;
    while let Some((dir, depth)) = dirs.pop() {
        safe(&dir)?;
        if depth > 3 {
            return Err("Amplifier output depth exceeds bound".into());
        }
        for entry in fs::read_dir(dir).map_err(|e| e.to_string())? {
            count += 1;
            if count > 256 {
                return Err("Amplifier artifact count exceeds bound".into());
            }
            let entry = entry.map_err(|e| e.to_string())?;
            let p = entry.path();
            let temporary = p
                .file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|s| s.ends_with(".partial"));
            // Inspect the enumerated entry without following links. Windows
            // supplies this metadata with its directory enumeration: reopening
            // a concurrently removed/replaced .partial path can instead report
            // NotFound or AccessDenied. This is a live size snapshot; final
            // artifact admission still opens and validates each owned file.
            let m = match entry.metadata() {
                Ok(m) => m,
                Err(e) if temporary && e.kind() == std::io::ErrorKind::NotFound => continue,
                Err(e) => {
                    return Err(format!(
                        "Amplifier byte monitor metadata {}: {e}",
                        p.display()
                    ));
                }
            };
            #[cfg(windows)]
            let linked = {
                use std::os::windows::fs::MetadataExt;
                m.file_attributes() & 0x400 != 0
            };
            #[cfg(not(windows))]
            let linked = m.file_type().is_symlink();
            if linked {
                return Err("Amplifier artifact contains a link or reparse point".into());
            }
            if m.is_dir() {
                dirs.push((p, depth + 1));
            } else if m.is_file() {
                total = total.checked_add(m.len()).ok_or("Artifact size overflow")?;
            } else {
                return Err("Nonregular amplifier artifact".into());
            }
        }
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn live_monitor_accepts_owned_atomic_publication() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("tmp/amplifier-monitor-tests")
            .join(id().unwrap());
        directory(&root).unwrap();
        let writer_root = root.clone();
        let thread = std::thread::spawn(move || {
            for i in 0..250 {
                save(&writer_root.join("input.yaml"), &[i as u8; 4096], i > 0).unwrap();
            }
        });
        let mut error = None;
        while !thread.is_finished() {
            if let Err(e) = tree_bytes(&root) {
                error = Some(e);
                break;
            }
        }
        thread.join().unwrap();
        if let Some(e) = error {
            panic!("{e}; retained {}", root.display());
        }
        assert_eq!(tree_bytes(&root).unwrap(), 4096);
        fs::remove_dir_all(&root).unwrap();
    }
}
