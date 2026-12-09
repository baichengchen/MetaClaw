//! Exact static-export roster. It never grants arbitrary reads below web/.
use super::Result;
use serde::Deserialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
};
pub(crate) const MANIFEST: &str = "STATIC_EXPORT.json";
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Export {
    schema: String,
    files: BTreeSet<String>,
    routes: BTreeMap<String, String>,
}
fn relative(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 512
        && name.split('/').all(|s| {
            !s.is_empty()
                && !s.starts_with('.')
                && !s.ends_with('.')
                && s.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
                && !matches!(
                    s.split('.')
                        .next()
                        .unwrap_or_default()
                        .to_ascii_lowercase()
                        .as_str(),
                    "con"
                        | "prn"
                        | "aux"
                        | "nul"
                        | "com0"
                        | "com1"
                        | "com2"
                        | "com3"
                        | "com4"
                        | "com5"
                        | "com6"
                        | "com7"
                        | "com8"
                        | "com9"
                        | "lpt0"
                        | "lpt1"
                        | "lpt2"
                        | "lpt3"
                        | "lpt4"
                        | "lpt5"
                        | "lpt6"
                        | "lpt7"
                        | "lpt8"
                        | "lpt9"
                )
        })
}
impl Export {
    pub(crate) fn load(root: &Path) -> Result<Option<Self>> {
        let manifest = root.join(MANIFEST);
        if !manifest.exists() {
            return Ok(None);
        }
        crate::field_view::no_links(&manifest)?;
        if fs::metadata(&manifest)?.len() > 1024 * 1024 {
            return Err("Static export manifest exceeds bound".into());
        }
        let raw: serde_json::Value = serde_json::from_slice(&fs::read(manifest)?)?;
        let value: Self = serde_json::from_value(raw.clone())?;
        if raw["files"].as_array().map(Vec::len) != Some(value.files.len()) {
            return Err("Repeated static export file".into());
        }
        value.validate()?;
        for name in &value.files {
            let file = root.join(name);
            crate::field_view::no_links(&file)?;
            if !file.is_file() || fs::metadata(file)?.len() > 64 * 1024 * 1024 {
                return Err("Static export file missing or oversized".into());
            }
        }
        Ok(Some(value))
    }
    fn validate(&self) -> Result<()> {
        if self.schema != "metaclaw.static-export/1"
            || self.files.is_empty()
            || self.files.len() > 2048
            || self.routes.len() > 4096
            || self.routes.get("/").map(String::as_str) != Some("index.html")
        {
            return Err("Static export identity differs".into());
        }
        for name in &self.files {
            if !relative(name) || media(name).is_none() || name == MANIFEST {
                return Err("Invalid public static asset".into());
            }
        }
        for (route, name) in &self.routes {
            let segment = route
                .strip_prefix('/')
                .ok_or("Invalid static route")?
                .trim_end_matches('/');
            if (!segment.is_empty() && !relative(segment))
                || route.starts_with("/api/")
                || route == "/api"
                || !name.ends_with(".html")
                || !self.files.contains(name)
            {
                return Err("Unsafe static export route".into());
            }
        }
        Ok(())
    }
    pub(crate) fn files(&self) -> impl Iterator<Item = &str> {
        self.files.iter().map(String::as_str)
    }
    pub(super) fn file(&self, path: &str) -> Option<&str> {
        if path.len() > 4096 {
            return None;
        }
        let path = path.split('?').next()?;
        if path == "/api" || path.starts_with("/api/") {
            return None;
        }
        self.routes.get(path).map(String::as_str).or_else(|| {
            let member = path.strip_prefix('/')?;
            self.files.get(member).map(String::as_str)
        })
    }
}
pub(super) fn media(name: &str) -> Option<&'static str> {
    Some(match name.rsplit('.').next()? {
        "html" => "text/html; charset=utf-8",
        "js" | "mjs" => "text/javascript",
        "css" => "text/css",
        "wasm" => "application/wasm",
        "json" => "application/json",
        "yaml" | "yml" => "application/yaml",
        "csv" => "text/csv; charset=utf-8",
        "zip" => "application/zip",
        "npz" | "stl" => "application/octet-stream",
        "webmanifest" => "application/manifest+json",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "gif" => "image/gif",
        "webp" => "image/webp",
        "ico" => "image/x-icon",
        "woff" => "font/woff",
        "woff2" => "font/woff2",
        "ttf" => "font/ttf",
        "txt" => "text/plain; charset=utf-8",
        // KS-1: bundled KiCad example files of RFIC Studio are S-expression text; text/plain keeps a browser from
        // executing or sniffing them. Which of them an export may list is decided by its preparer's exact catalog.
        "kicad_sch" | "kicad_pcb" => "text/plain; charset=utf-8",
        "glb" => "model/gltf-binary",
        "step" => "model/step",
        "3mf" => "model/3mf",
        _ => return None,
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn static_export_preserves_pages_and_exact_assets_without_api_or_file_fallback() {
        let mut v:Export=serde_json::from_value(serde_json::json!({"schema":"metaclaw.static-export/1","files":["index.html","antenna.html","_next/static/chunk.js","static/logo.png"],"routes":{"/":"index.html","/antenna":"antenna.html","/antenna/":"antenna.html"}})).unwrap();
        v.validate().unwrap();
        assert_eq!(v.file("/antenna"), Some("antenna.html"));
        assert_eq!(v.file("/antenna/?mode=model"), Some("antenna.html"));
        assert_eq!(
            v.file("/_next/static/chunk.js?v=1"),
            Some("_next/static/chunk.js")
        );
        for route in [
            "/api/hello",
            "/api/private.json",
            "/../private/AUTH.json",
            "/%2e%2e/private",
            "/missing",
            "/STATIC_EXPORT.json",
        ] {
            assert_eq!(v.file(route), None);
        }
        v.routes.insert("/api/hello".into(), "index.html".into());
        assert!(v.validate().is_err());
        assert_eq!(media("static/logo.png"), Some("image/png"));
        assert_eq!(media("lens/radome.step"), Some("model/step"));
        assert_eq!(media("lens/radome.3mf"), Some("model/3mf"));
        // KS-1: bundled KiCad example files of RFIC Studio are served as text.
        assert_eq!(
            media("rfic-examples/rx32/rx32_board/rx32_board.kicad_pcb"),
            Some("text/plain; charset=utf-8")
        );
        assert_eq!(
            media("rfic-examples/rx32/rx32_board/rx32_board.kicad_sch"),
            Some("text/plain; charset=utf-8")
        );
        assert_eq!(media("rfic-examples/rx32/rx32_board/rx32_board.kicad_pro"), None);
        assert_eq!(media("hidden.env"), None);
    }
    #[test]
    fn static_export_serves_listed_kicad_example_files_and_refuses_other_kicad_types() {
        let files = [
            "index.html",
            "rfic.html",
            "rfic-examples/rx32/manifest.json",
            "rfic-examples/rx32/rx32_board/rx32_board.kicad_sch",
            "rfic-examples/rx32/rx32_board/rx32_board.kicad_pcb",
        ];
        let v: Export = serde_json::from_value(serde_json::json!({"schema":"metaclaw.static-export/1","files":files,"routes":{"/":"index.html","/rfic":"rfic.html"}})).unwrap();
        v.validate().unwrap();
        assert_eq!(
            v.file("/rfic-examples/rx32/rx32_board/rx32_board.kicad_pcb"),
            Some("rfic-examples/rx32/rx32_board/rx32_board.kicad_pcb")
        );
        assert_eq!(
            v.file("/rfic-examples/rx32/rx32_board/rx32_board.kicad_sch?v=1"),
            Some("rfic-examples/rx32/rx32_board/rx32_board.kicad_sch")
        );
        assert_eq!(v.file("/rfic-examples/rx32/rx32_board/other.kicad_sch"), None);
        let other: Export = serde_json::from_value(serde_json::json!({"schema":"metaclaw.static-export/1","files":["index.html","rfic-examples/rx32/rx32_board/rx32_board.kicad_pro"],"routes":{"/":"index.html"}})).unwrap();
        assert!(other.validate().is_err());
    }
}
