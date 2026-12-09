use super::Result;
use serde::{Serialize, de::DeserializeOwned};
use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::Path,
};
pub fn safe(path: &Path) -> Result<()> {
    crate::field_view::no_links(path).map_err(|e| e.to_string())
}
pub fn directory(path: &Path) -> Result<()> {
    if !path.is_absolute() {
        return Err("Circuit paths must be absolute".into());
    }
    for parent in path.ancestors() {
        match fs::symlink_metadata(parent) {
            Ok(_) => {
                safe(parent)?;
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.to_string()),
        }
    }
    fs::create_dir_all(path).map_err(|e| e.to_string())?;
    safe(path)?;
    if !path.is_dir() {
        return Err("Circuit root is not a directory".into());
    }
    Ok(())
}
pub fn bytes(path: &Path, max: u64) -> Result<Vec<u8>> {
    safe(path)?;
    let file = File::open(path).map_err(|e| e.to_string())?;
    let meta = file.metadata().map_err(|e| e.to_string())?;
    if !meta.is_file() || meta.len() > max {
        return Err("Circuit artifact exceeds regular-file bound".into());
    }
    let mut bytes = Vec::new();
    file.take(max + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    if bytes.len() as u64 > max {
        return Err("Circuit artifact grew beyond bound".into());
    }
    Ok(bytes)
}
pub fn json<T: DeserializeOwned>(path: &Path, max: u64) -> Result<T> {
    serde_json::from_slice(&bytes(path, max)?).map_err(|e| format!("Invalid circuit record: {e}"))
}
pub fn write(path: &Path, bytes: &[u8], replace: bool) -> Result<()> {
    safe(path.parent().ok_or("Circuit parent missing")?)?;
    if path.exists() {
        safe(path)?;
        if !replace {
            return Err("Circuit record already exists".into());
        }
    }
    let temporary = path.with_extension("partial");
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)
        .map_err(|e| e.to_string())?;
    file.write_all(bytes)
        .and_then(|()| file.sync_all())
        .map_err(|e| e.to_string())?;
    drop(file);
    if replace {
        fs::rename(temporary, path).map_err(|e| e.to_string())?;
    } else {
        fs::hard_link(&temporary, path).map_err(|e| e.to_string())?;
        fs::remove_file(temporary).map_err(|e| e.to_string())?;
    }
    Ok(())
}
pub fn save(path: &Path, value: &impl Serialize, replace: bool) -> Result<()> {
    write(
        path,
        &serde_json::to_vec_pretty(value).map_err(|e| e.to_string())?,
        replace,
    )
}
pub fn id() -> Result<String> {
    let mut bytes = [0; 12];
    getrandom::fill(&mut bytes).map_err(|e| e.to_string())?;
    Ok(bytes.iter().map(|v| format!("{v:02x}")).collect())
}
pub fn now() -> Result<String> {
    let n = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|e| e.to_string())?
        .as_millis();
    crate::lens_jobs::utc_iso(u64::try_from(n).map_err(|_| "Circuit timestamp overflow")?)
        .map_err(|e| e.to_string())
}
pub fn tree_bytes(root: &Path) -> Result<u64> {
    let mut dirs = vec![(root.to_path_buf(), 0)];
    let mut count = 0;
    let mut total = 0u64;
    while let Some((path, depth)) = dirs.pop() {
        safe(&path)?;
        if depth > 4 {
            return Err("Circuit artifact depth exceeds bound".into());
        }
        for child in fs::read_dir(path).map_err(|e| e.to_string())? {
            let path = child.map_err(|e| e.to_string())?.path();
            // Atomic worker publication can rename a .partial file between
            // enumeration and inspection. Its absence is not an escape or a
            // resource violation; every extant entry still rejects links.
            let meta = match fs::symlink_metadata(&path) {
                Ok(meta) => meta,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                Err(e) => return Err(e.to_string()),
            };
            #[cfg(windows)]
            let linked = {
                use std::os::windows::fs::MetadataExt;
                meta.file_attributes() & 0x400 != 0
            };
            #[cfg(not(windows))]
            let linked = meta.file_type().is_symlink();
            if linked {
                return Err("Circuit artifact links are refused".into());
            }
            count += 1;
            if count > 128 {
                return Err("Circuit artifact count exceeds bound".into());
            }
            if meta.is_dir() {
                dirs.push((path, depth + 1));
            } else if meta.is_file() {
                total = total
                    .checked_add(meta.len())
                    .ok_or("Circuit byte overflow")?;
            } else {
                return Err("Unsupported circuit artifact type".into());
            }
        }
    }
    Ok(total)
}
