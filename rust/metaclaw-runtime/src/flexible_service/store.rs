use super::{Result, hex};
use serde_json::Value;
use std::path::Path;
pub const SMALL: u64 = 128 << 10;
pub const FRAME: u64 = 8 << 20;
pub fn safe(p: &Path) -> Result<()> {
    crate::field_view::no_links(p).map_err(|e| e.to_string())
}
pub fn directory(p: &Path) -> Result<()> {
    crate::amplifier_service::storage::directory(p)
}
pub fn json(p: &Path, max: u64) -> Result<Value> {
    crate::amplifier_service::storage::json(p, max)
}
pub fn job(p: &Path) -> Result<Value> {
    let v = json(p, super::sweep::MAX_BYTES)?;
    if v["operation"] != "sweep" && std::fs::metadata(p).map_err(|e| e.to_string())?.len() > SMALL {
        return Err("Fixed-frame metadata exceeds its original128KiB bound".into());
    }
    Ok(v)
}
pub fn input(p: &Path) -> Result<Value> {
    let v = json(p, super::sweep::MAX_BYTES)?;
    if v["job"]["operation"] != "sweep"
        && std::fs::metadata(p).map_err(|e| e.to_string())?.len() > SMALL
    {
        return Err("Fixed-frame worker input exceeds its original128KiB bound".into());
    }
    Ok(v)
}
pub fn save(p: &Path, v: &Value, replace: bool) -> Result<()> {
    let b = serde_json::to_vec(v).map_err(|e| e.to_string())?;
    if b.len() as u64 > FRAME {
        return Err("Flexible artifact exceeds 8 MiB".into());
    }
    crate::amplifier_service::storage::save(p, &b, replace)
}
pub fn ids(p: &Path, n: usize) -> Result<Vec<String>> {
    safe(p)?;
    let mut out = Vec::new();
    for item in std::fs::read_dir(p).map_err(|e| e.to_string())? {
        let item = item.map_err(|e| e.to_string())?;
        let name = item
            .file_name()
            .into_string()
            .map_err(|_| "Non-Unicode Flexible entry")?;
        if !hex(&name, n) {
            return Err("Unexpected Flexible journal entry".into());
        }
        safe(&item.path())?;
        out.push(name);
        if out.len() > 10000 {
            return Err("Flexible journal exceeds bounded inventory".into());
        }
    }
    out.sort();
    Ok(out)
}
