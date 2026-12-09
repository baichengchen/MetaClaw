//! Original Unit Cell page. Only its explicit, package-owned assets are public.
use std::sync::LazyLock;

static ASSETS: LazyLock<Vec<String>> = LazyLock::new(|| {
    serde_json::from_str(include_str!("../../resources/unit-cell-assets.json"))
        .expect("checked-in Unit Cell asset roster")
});

pub(crate) fn assets() -> &'static [String] {
    &ASSETS
}

pub(super) fn file(path: &str) -> Option<&str> {
    if matches!(path, "/3d" | "/3d/" | "/3d.html" | "/unitcell" | "/unitcell/") {
        Some("3d.html")
    } else {
        let name = path.strip_prefix('/')?;
        assets().iter().any(|asset| asset == name).then_some(name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn original_unit_cell_routes_are_exact_and_bounded() {
        for path in ["/3d", "/3d/", "/3d.html", "/unitcell", "/unitcell/"] {
            assert_eq!(file(path), Some("3d.html"));
        }
        for asset in assets() {
            assert_eq!(file(&format!("/{asset}")), Some(asset.as_str()));
            assert!(!asset.contains(".."));
        }
        for path in [
            "/static/../private/AUTH.json",
            "/static/%2e%2e/AUTH.json",
            "/static/control-auth.js",
            "/static/three/",
            "/3d/other",
            "/unitcell/other",
            "/unitcell.html",
            "/unitcell?x=1",
            "/3d?file=private",
            "/static/unit-cell-runtime.js/extra",
            "/static\\unit-cell-runtime.js",
        ] {
            assert_eq!(file(path), None, "{path}");
        }
    }
}
