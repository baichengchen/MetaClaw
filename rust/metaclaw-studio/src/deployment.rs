//! Public desktop entry routes. Runtime access remains separately paired and
//! checked against the installed host's exact-origin policy.
pub fn admitted_origin(protocol: &str, host: &str) -> bool {
    if ["localhost", "127.0.0.1", "[::1]"].contains(&host) {
        return matches!(protocol, "http:" | "https:");
    }
    protocol == "https:"
        && (matches!(host, "metahz.ai" | "www.metahz.ai" | "metaclaw-ds8.pages.dev")
            || host.strip_suffix(".metaclaw-ds8.pages.dev").is_some_and(|label| {
                !label.is_empty() && label.len() <= 63
                    && label.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
            }))
}

pub fn page_for_path(path: &str) -> Option<&'static str> {
    match path.trim_end_matches('/') {
        "" => Some("home"),
        "/dashboard" | "/dashboard/index.html" | "/dashboard/workspace" => Some("dashboard"),
        "/antenna" | "/antenna/pngf" | "/antenna/demos/metarayban" => Some("antenna"),
        "/antenna/reduced" => Some("prepared-family"),
        "/filter" => Some("filter"),
        "/antenna/flexible" => Some("flexible"),
        // The general lens workspace was retired (TEST-016); its addresses stay bookmarkable.
        "/metasurface" | "/metasurface/lens" | "/metasurface/hemisphere" => Some("hemisphere"),
        "/metasurface/unit-cell" => Some("unit-cell"),
        "/metasurface/radome" => Some("procedural"),
        "/rfic" => Some("array"),
        "/rfic/board" => Some("rfic"),
        "/rfic/amplifier" => Some("amplifier"),
        "/rfic/study" => Some("rfic60"),
        "/learning" => Some("learning"),
        "/closed-form" | "/learning-studio/closed-form" => Some("closed-form"),
        "/rfic/circuit-t1" => Some("circuit-t1"),
        _ => crate::learning_tools::page_for_path(path),
    }
}

pub fn path_for_page(page: &str) -> Option<&'static str> {
    match page {
        "home" => Some("/"), "dashboard" => Some("/dashboard"), "antenna" => Some("/antenna"),
        "filter" => Some("/filter"),
        "flexible"=>Some("/antenna/flexible"),
        "prepared-family"=>Some("/antenna/reduced"),
        "hemisphere" => Some("/metasurface/hemisphere"),
        "unit-cell" => Some("/metasurface/unit-cell"),
        "procedural" => Some("/metasurface/radome"), "array" => Some("/rfic"),
        "rfic" => Some("/rfic/board"), "amplifier" => Some("/rfic/amplifier"),
        "rfic60" => Some("/rfic/study"), "learning"=>Some("/learning"),
        "closed-form"=>Some("/learning-studio/closed-form"),"circuit-t1"=>Some("/rfic/circuit-t1"),_ => crate::learning_tools::path_for_page(page),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn public_entry_requires_exact_owned_https_host() {
        for host in ["metahz.ai", "www.metahz.ai", "metaclaw-ds8.pages.dev", "release-12.metaclaw-ds8.pages.dev"] {
            assert!(admitted_origin("https:", host));
            assert!(!admitted_origin("http:", host));
        }
        for host in ["metahz.ai.example.com", "x.y.metaclaw-ds8.pages.dev", "metaclaw-ds8.pages.dev.evil.com"] {
            assert!(!admitted_origin("https:", host));
        }
        assert!(admitted_origin("http:", "127.0.0.1"));
    }
    #[test]
    fn studio_deep_links_return_the_same_workspace() {
        for page in ["home", "dashboard", "antenna", "hemisphere", "procedural", "array", "rfic", "amplifier", "rfic60"] {
            assert_eq!(page_for_path(path_for_page(page).unwrap()), Some(page));
        }
        assert_eq!(page_for_path("/antenna/"), Some("antenna"));
        assert_eq!(page_for_path("/"), Some("home"));
        for alias in ["/dashboard", "/dashboard/", "/dashboard/index.html", "/dashboard/workspace/"] {
            assert_eq!(page_for_path(alias), Some("dashboard"));
        }
        for retired in ["/metasurface", "/metasurface/", "/metasurface/lens", "/metasurface/lens/"] {
            assert_eq!(page_for_path(retired), Some("hemisphere"));
        }
        assert_eq!(path_for_page("lens"), None);
        assert_eq!(page_for_path("/unknown"), None);
    }
}
