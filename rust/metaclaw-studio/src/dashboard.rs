//! Desktop product dashboard. Network state is supplied by the paired runtime;
//! loading this view starts neither inventory connections nor numerical jobs.
use crate::view::escape;
use serde_json::{Value, json};
use std::fmt::Write;
pub mod connections;
pub mod profiles;
pub mod connection;

fn display(value: &Value) -> String {
    value
        .as_str()
        .map(escape)
        .unwrap_or_else(|| "Not reported".into())
}
fn disabled(value: bool) -> &'static str {
    if value { "" } else { " disabled" }
}
pub fn render(status: &Value, jobs: &Value, error: Option<&str>) -> String {
    render_with_address(status, jobs, error, None)
}
pub fn render_with_address(
    status: &Value,
    jobs: &Value,
    error: Option<&str>,
    address: Option<&str>,
) -> String {
    let connected = status["schema"] == "metaclaw.suite-status/1";
    let mut out = format!(
        "<main class=\"suite-dashboard\"><header class=\"titlebar suite-page-banner\"><div class=\"brand suite-page-heading\">{}</div><button data-action=\"dashboard-refresh\">Refresh runtime and jobs</button></header>",
        crate::shell::banner_title("dashboard").expect("Dashboard banner")
    );
    if let Some(address) = address {
        let _ = write!(
            out,
            "<section class=\"runtime-connection\"><h2>Connect MetaClaw Runtime</h2><label>Local runtime address <input id=\"dashboard-runtime-address\" value=\"{}\"></label><label>Pairing code, when required <input id=\"dashboard-pair-code\" autocomplete=\"off\" maxlength=\"6\"></label><button data-action=\"dashboard-connect\">Connect runtime</button><p>The website stays public. Solvers and saved files run on your connected computer.</p></section>",
            escape(address)
        );
        if let Some(base) = crate::shell::loopback_hint(address) {
            let _ = write!(out, "<p><a href=\"{}/dashboard\" target=\"_blank\" rel=\"noopener noreferrer\">Open local runtime dashboard</a></p>", escape(base.trim_end_matches('/')));
        }
    }
    if let Some(error) = error {
        let _ = write!(out, "<p role=\"alert\">{}</p>", escape(error));
    }
    if let Ok(release) = serde_yaml_ng::from_str::<Value>(include_str!(
        "../../../sites/metahz/runtime-installer.yaml"
    )) && let Some(url) = release["url"]
        .as_str()
        .filter(|u| u.starts_with("https://downloads.metahz.ai/"))
    {
        let _ = write!(
            out,
            "<section class=\"runtime-install\"><h2>Install or update MetaClaw Runtime</h2><p>Install the Windows runtime, open MetaClaw, then connect this page to its local address. Your solver and model availability depend on that computer's installed tools.</p><a class=\"button\" href=\"{}\">Download Windows installer</a><p>Current download: {} · Windows x64</p></section>",
            escape(url),
            display(&release["version"])
        );
    }
    out.push_str("<nav aria-label=\"Product workspaces\"><button data-action=\"page-antenna\">EM Studio</button><button data-action=\"page-hemisphere\">Metasurface Studio</button><button data-action=\"page-rfic\">RFIC Studio</button><button data-action=\"page-array\">4 × 4 transmitter</button><button data-action=\"page-amplifier\">IHP amplifier</button><button data-action=\"page-rfic60\">60 GHz circuit study</button></nav>");
    if !connected {
        out.push_str("<section><h2>Runtime</h2><p>No current runtime observation. Connect using this tab’s runtime pairing, then refresh. No worker or model is started by opening the dashboard.</p></section></main>");
        return out;
    }
    let runtime = &status["runtime"];
    let _ = write!(
        out,
        "<section><h2>Runtime</h2><dl><dt>Product</dt><dd>{}</dd><dt>Version</dt><dd>{}</dd><dt>Connection</dt><dd>{}</dd><dt>Installation</dt><dd>{}</dd></dl>",
        display(&runtime["product"]),
        display(&runtime["version"]),
        display(&runtime["status"]),
        display(&runtime["installation_status"])
    );
    if runtime["installation_status"] == "installed" {
        let i = &runtime["installation"];
        let _ = write!(
            out,
            "<dl><dt>Installed package</dt><dd>{}</dd><dt>Installed at</dt><dd>{}</dd><dt>Activation</dt><dd>{}</dd></dl>",
            display(&i["candidate"]),
            display(&i["installed_at_utc"]),
            display(&i["activation"])
        );
    }
    out.push_str("<p>Installation and worker availability are separate from numerical qualification.</p></section><section><h2>Workers and supported scope</h2>");
    for row in status["owners"].as_array().into_iter().flatten() {
        let _ = write!(
            out,
            "<article><h3>{}</h3><dl><dt>Configured</dt><dd>{}</dd><dt>Worker</dt><dd>{}</dd><dt>Owner busy</dt><dd>{}</dd><dt>Profile</dt><dd>{}</dd></dl><p>{}</p><details><summary>Declared capabilities</summary><pre>{}</pre></details></article>",
            display(&row["label"]),
            if row["configured"] == true {
                "Yes"
            } else {
                "No"
            },
            display(&row["worker_status"]),
            if row["busy"] == true { "Yes" } else { "No" },
            display(&row["profile"]),
            display(&row["scope"]),
            escape(&crate::view::pretty(&row["capabilities"]))
        );
    }
    out.push_str("</section>");
    out.push_str(&models(&status["models"], &Value::Null));
    out.push_str("<section><h2>Jobs and saved results</h2><p>Reopen checks saved outputs without starting a solve. Cancel requests the original owner to stop; completion must still be confirmed.</p>");
    if jobs["schema"] != "metaclaw.suite-jobs/1" {
        out.push_str("<p>Job inventory has not been read successfully.</p>");
    } else if jobs["jobs"].as_array().is_some_and(Vec::is_empty) {
        out.push_str("<p>No jobs reported by the configured owners.</p>");
    } else {
        out.push_str("<table><thead><tr><th>Owner</th><th>Job</th><th>Status</th><th>Actions</th></tr></thead><tbody>");
        for row in jobs["jobs"].as_array().into_iter().flatten() {
            let (Some(owner), Some(id)) = (row["owner"].as_str(), row["id"].as_str()) else {
                continue;
            };
            if action(owner, id, "reopen").is_err() {
                continue;
            }
            let _ = write!(
                out,
                "<tr><td>{}</td><td>{}<br><small>{}</small></td><td>{}</td><td><button data-action=\"dashboard-reopen\" data-owner=\"{}\" data-job-id=\"{}\"{}>Reopen</button><button data-action=\"dashboard-cancel\" data-owner=\"{}\" data-job-id=\"{}\"{}>Cancel</button></td></tr>",
                escape(owner),
                display(&row["label"]),
                escape(id),
                display(&row["status"]),
                escape(owner),
                escape(id),
                disabled(row["actions"]["reopen"] == true),
                escape(owner),
                escape(id),
                disabled(row["actions"]["cancel"] == true)
            );
        }
        out.push_str("</tbody></table>");
    }
    out.push_str("</section></main>");
    out
}

/// Render separately after an explicit model inventory action. Inventory is an
/// observation; only the Save control changes the selected default.
pub fn models(saved: &Value, inventory: &Value) -> String {
    let mut out = String::from("<section id=\"dashboard-models\"><h2>Model connection</h2>");
    if saved["schema"] != "metaclaw.suite-models/1" {
        out.push_str("<p>Saved model settings are unavailable in this runtime.</p></section>");
        return out;
    }
    let _ = write!(
        out,
        "<p>Saved default: {} · {}. Explicit tool overrides are preserved.</p><label>Provider <select id=\"dashboard-provider\">",
        display(&saved["default_llm"]["provider"]),
        display(&saved["default_llm"]["model"])
    );
    for p in saved["providers"].as_array().into_iter().flatten() {
        let Some(id) = p["id"]
            .as_str()
            .filter(|id| matches!(*id, "ollama" | "remote_ollama"))
        else {
            continue;
        };
        let _ = write!(
            out,
            "<option value=\"{}\"{}{}>{}</option>",
            escape(id),
            if saved["default_llm"]["provider"] == id {
                " selected"
            } else {
                ""
            },
            disabled(p["configured"] == true),
            display(&p["label"])
        );
    }
    out.push_str("</select></label><button data-action=\"dashboard-model-inventory\">Check connection and list installed models</button><p>This action lists installed models. It does not run inference or download a model.</p><label>Installed model <select id=\"dashboard-model\">");
    let observed = inventory["models"].as_array();
    for model in observed.into_iter().flatten().filter_map(Value::as_str) {
        let _ = write!(
            out,
            "<option value=\"{}\"{}>{}</option>",
            escape(model),
            if saved["default_llm"]["model"] == model {
                " selected"
            } else {
                ""
            },
            escape(model)
        );
    }
    let _ = write!(
        out,
        "</select></label><button data-action=\"dashboard-model-select\"{}>Save model default</button><p>Stored passwords and trust files stay on the runtime computer.</p></section>",
        disabled(observed.is_some_and(|v| !v.is_empty()))
    );
    out
}

pub fn action(owner: &str, id: &str, action: &str) -> Result<Value, String> {
    if !matches!(
        owner,
        "antenna"
            | "lens"
            | "hfss"
            | "discovery"
            | "reduced"
            | "amplifier"
            | "t1"
            | "rfic"
            | "filter"
    ) || id.len()
        != if ["t1", "rfic"].contains(&owner) {
            12
        } else if owner == "filter" {
            16
        } else {
            32
        }
        || !id
            .bytes()
            .all(|v| v.is_ascii_digit() || (b'a'..=b'f').contains(&v))
        || !matches!(action, "reopen" | "cancel")
    {
        return Err("Invalid owner-qualified dashboard action".into());
    }
    Ok(json!({"path":format!("/api/suite/jobs/{owner}/{id}/{action}"),"method":"POST","body":{}}))
}
pub fn model_inventory(provider: &str) -> Result<Value, String> {
    if !matches!(provider, "ollama" | "remote_ollama") {
        return Err("Unsupported saved provider".into());
    }
    Ok(json!({"path":"/api/suite/models/inventory","method":"POST","body":{"provider":provider}}))
}
pub fn model_selection(
    saved: &Value,
    inventory: &Value,
    provider: &str,
    model: &str,
) -> Result<Value, String> {
    model_inventory(provider)?;
    if saved["schema"] != "metaclaw.suite-models/1"
        || saved["revision"].as_u64().is_none()
        || inventory["selection"]["provider"] != provider
        || !inventory["models"]
            .as_array()
            .is_some_and(|v| v.iter().any(|m| m.as_str() == Some(model)))
        || model.is_empty()
        || model.len() > 256
        || model.chars().any(char::is_control)
    {
        return Err("Refresh this provider's model inventory before selecting".into());
    }
    Ok(
        json!({"path":"/api/suite/models/select","method":"POST","body":{"revision":saved["revision"],"provider":provider,"model":model}}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn disconnected_view_has_no_invented_readiness() {
        let s = render(&Value::Null, &Value::Null, None);
        assert!(s.contains("No current runtime observation"));
        assert!(!s.contains("Ready"));
        assert!(s.contains("page-antenna"));
        // The retired general lens page (TEST-016) is not a workspace destination.
        assert!(s.contains("data-action=\"page-hemisphere\"") && !s.contains("page-lens"));
    }
    #[test]
    fn recovery_link_only_targets_an_exact_loopback_origin() {
        let valid = render_with_address(&Value::Null, &Value::Null, None, Some("http://127.0.0.1:8517"));
        assert!(valid.contains("href=\"http://127.0.0.1:8517/dashboard\""));
        for address in ["javascript:alert(1)", "https://example.com", "http://127.0.0.1:8517/?token=secret"] {
            let invalid = render_with_address(&Value::Null, &Value::Null, None, Some(address));
            assert!(!invalid.contains("Open local runtime dashboard"));
        }
    }
    #[test]
    fn rendering_escapes_owner_model_and_error_text() {
        let s = render(
            &json!({"schema":"metaclaw.suite-status/1","runtime":{},"owners":[{"label":"<script>","scope":"<img>","capabilities":{"x":"<secret>"}}]}),
            &Value::Null,
            Some("<svg>"),
        );
        assert!(!s.contains("<script>"));
        assert!(s.contains("&lt;script&gt;"));
        assert!(!s.contains("<svg>"));
    }
    #[test]
    fn actions_cannot_address_other_routes() {
        for id in ["../a", "a/b", "a?token=x"] {
            assert!(action("lens", id, "cancel").is_err());
        }
        assert!(action("lens", &"a".repeat(32), "solve").is_err());
        assert_eq!(
            action("lens", &"a".repeat(32), "reopen").unwrap()["body"],
            json!({})
        );
    }
    #[test]
    fn model_inventory_cannot_be_reused_for_another_provider() {
        let s = json!({"schema":"metaclaw.suite-models/1","revision":1});
        let i = json!({"selection":{"provider":"ollama"},"models":["a"]});
        assert!(model_selection(&s, &i, "remote_ollama", "a").is_err());
        assert!(model_selection(&s, &i, "ollama", "b").is_err());
        assert!(model_selection(&s, &i, "ollama", "a").is_ok());
    }
}
