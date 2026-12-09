//! Stable source-owner identity. Call only while holding the root's exclusive
//! lease, after validating all retained journal entries. A missing identity may
//! be initialized only when the caller has established a consistent source root.
use serde_json::{Value, json};
use std::{fs, io::Read, path::Path};
pub(crate) fn open(root: &Path, schema: &str, initialize: bool) -> Result<String, String> {
    crate::field_view::no_links(root).map_err(|e| e.to_string())?;
    let path = root.join("namespace.json");
    if !path.exists() {
        if !initialize {
            return Err("Cannot assign a source namespace to an unresolved journal".into());
        }
        let mut bytes = [0u8; 16];
        getrandom::fill(&mut bytes).map_err(|e| e.to_string())?;
        let id = bytes.iter().map(|b| format!("{b:02x}")).collect::<String>();
        crate::atomic_json_new(&path, &json!({"schema":schema,"namespace_id":id}))
            .map_err(|e| e.to_string())?;
    }
    crate::field_view::no_links(&path).map_err(|e| e.to_string())?;
    let metadata = fs::symlink_metadata(&path).map_err(|e| e.to_string())?;
    if !metadata.is_file() || metadata.len() > 1024 {
        return Err("Source namespace is not a bounded regular document".into());
    }
    let mut raw = Vec::new();
    fs::File::open(&path)
        .map_err(|e| e.to_string())?
        .take(1025)
        .read_to_end(&mut raw)
        .map_err(|e| e.to_string())?;
    if raw.len() > 1024 {
        return Err("Source namespace grew past its bound".into());
    }
    let owner: Value = serde_json::from_slice(&raw).map_err(|e| e.to_string())?;
    let id = owner["namespace_id"].as_str().unwrap_or_default();
    if owner.as_object().is_none_or(|o| o.len() != 2)
        || owner["schema"] != schema
        || id.len() != 32
        || !id
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err("Invalid retained source namespace identity".into());
    }
    Ok(id.into())
}
