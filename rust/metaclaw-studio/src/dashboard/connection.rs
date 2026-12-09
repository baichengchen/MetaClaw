//! Connection failures retain what was observed. Unknown browser policy is not
//! reported as a refused permission, and diagnostics never retry a request.
pub fn transport_failure(base: &str, site: &str, permission: &str, timed_out: bool) -> String {
    if permission == "denied" {
        return format!("This browser has denied local-network access for {site}. Allow local-network access in this site's browser settings, then connect again. You can also open the local runtime dashboard at {base}.");
    }
    if timed_out {
        return format!("Connection to {base} exceeded 15 seconds. Confirm that MetaClaw is running at this address. Browser local-network permission: {permission}.");
    }
    format!("The browser could not reach {base}. Browser local-network permission: {permission}. Open the local runtime dashboard to check the address and whether this exact website origin ({site}) is allowed. No HTTP response was received.")
}

pub fn refusal(status: u16, detail: Option<&str>) -> String {
    let detail = detail.filter(|v| !v.is_empty() && v.len() <= 512)
        .unwrap_or("The runtime did not provide a bounded explanation");
    format!("Pairing refused (HTTP {status}): {detail}. Use the current runtime code and its approved website setting.")
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_observed_denial_is_labelled_denied() {
        assert!(transport_failure("http://127.0.0.1:8517", "https://metahz.ai", "denied", false).contains("has denied"));
        for permission in ["unknown", "prompt", "granted"] {
            let text = transport_failure("http://127.0.0.1:8517", "https://example.test", permission, false);
            assert!(!text.contains("has denied"));
            assert!(text.contains("No HTTP response"));
        }
        assert!(transport_failure("local", "site", "unknown", true).contains("15 seconds"));
    }
    #[test]
    fn refusal_retains_real_status_and_bounded_server_reason() {
        assert!(refusal(403, Some("pairing code expired")).contains("HTTP 403): pairing code expired"));
        assert!(!refusal(500, Some(&"x".repeat(513))).contains(&"x".repeat(513)));
    }
}
