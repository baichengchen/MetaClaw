//! Shared metasurface workspace contracts and the persisted container of the
//! hemisphere and procedural (radome) pages. No numerical evaluator or runtime
//! admission is implied.
//!
//! The general (planar) lens workspace was retired on 2026-11-29 by owner
//! decision (TEST-016). Its saved fields are carried through restore and
//! persist unchanged and unvalidated, so an autosave never destroys them.
use crate::model::Result;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;

/// The record key and schema are unchanged, so existing hemisphere and radome
/// state restores from the same stored envelope.
pub const STORAGE_KEY: &str = "metaclaw.rust-studio.lens.v1";
pub const SCHEMA: &str = "metaclaw.rust-lens-session/1";
// The internal envelope retains both independent portable families and drafts.
const SESSION_BYTES: usize = 72 * 1024 * 1024;
/// Fields of the retired planar lens workspace that a saved envelope may carry.
pub const RETIRED_FIELDS: [&str; 10] = [
    "workspace",
    "pending",
    "section",
    "pane",
    "record",
    "quantity",
    "scene_camera",
    "scene_overlay",
    "runtime_owner",
    "runtime_job",
];
pub type Draft = BTreeMap<String, String>;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Session {
    pub schema: String,
    #[serde(default)]
    pub hemisphere: crate::hemisphere::Session,
    #[serde(default)]
    pub procedural: crate::procedural::Session,
    /// Retired planar lens fields, retained byte-for-byte as JSON values.
    #[serde(flatten)]
    pub retired: BTreeMap<String, Value>,
}
impl Default for Session {
    fn default() -> Self {
        Self {
            schema: SCHEMA.into(),
            hemisphere: crate::hemisphere::Session::default(),
            procedural: crate::procedural::Session::default(),
            retired: BTreeMap::new(),
        }
    }
}
impl Session {
    pub fn validate(&self) -> Result<()> {
        self.hemisphere.validate()?;
        self.procedural.validate()?;
        if self.schema != SCHEMA {
            return Err("Saved lens view is invalid".into());
        }
        if let Some(key) = self
            .retired
            .keys()
            .find(|key| !RETIRED_FIELDS.contains(&key.as_str()))
        {
            return Err(format!("Saved lens session has an unknown field: {key}"));
        }
        Ok(())
    }
    pub fn restore(raw: &str) -> Result<Self> {
        let value = crate::document::decode(raw, SESSION_BYTES, 4_500_000)?;
        let session: Self =
            serde_json::from_value(value).map_err(|_| "Saved lens session is incomplete")?;
        session.validate()?;
        Ok(session)
    }
    pub fn persist(&self) -> Result<String> {
        self.validate()?;
        let raw = serde_json::to_string(self).map_err(|_| "Lens session serialization failed")?;
        if raw.len() > SESSION_BYTES {
            return Err("Combined lens session exceeds 72 MiB; export each workspace before opening a smaller record".into());
        }
        Ok(raw)
    }
}

pub fn run_id(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 128
        && s.bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"_-".contains(&c))
}

#[derive(Clone, Debug)]
pub struct Field {
    pub path: String,
    pub label: String,
    pub section: String,
    pub kind: &'static str,
    pub options: Vec<&'static str>,
}
impl Field {
    pub fn parse(&self, raw: &str) -> Result<Value> {
        let invalid = || format!("{}: enter a valid {}", self.label, self.kind);
        match self.kind {
            "text" => Ok(json!(raw)),
            "choice" if self.options.contains(&raw) => Ok(json!(raw)),
            "boolean" => raw.parse::<bool>().map(|n| json!(n)).map_err(|_| invalid()),
            "integer" => raw.parse::<u64>().map(|n| json!(n)).map_err(|_| invalid()),
            "number" => raw
                .parse::<f64>()
                .ok()
                .filter(|n| n.is_finite())
                .map(|n| json!(n))
                .ok_or_else(invalid),
            "numbers" => {
                let numbers = raw
                    .split(|c: char| c == ',' || c.is_whitespace())
                    .filter(|s| !s.is_empty())
                    .map(|s| {
                        s.parse::<f64>()
                            .ok()
                            .filter(|n| n.is_finite())
                            .ok_or_else(invalid)
                    })
                    .collect::<Result<Vec<_>>>()?;
                Ok(json!(numbers))
            }
            _ => Err(invalid()),
        }
    }
}
