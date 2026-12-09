//! Explicit desktop circuit configuration. Saving binds paths and policy only;
//! executable, model and numerical readiness still belong to the runtime owners.
use crate::view::escape;
use serde_json::{Value, json};
use std::{collections::BTreeMap, fmt::Write};

pub const API: &str = "/api/suite/circuits";
pub const SCHEMA: &str = "metaclaw.suite-circuits/1";
pub const FIELDS: [&str; 10] = [
    "t1.ngspice_executable",
    "t1.expected_version",
    "t1.model_root",
    "t1.model_endpoint",
    "t1.default_model",
    "amplifier.ngspice_executable",
    "amplifier.model_root",
    "amplifier.qualification_root",
    "amplifier.allocation_plan",
    "amplifier.allocation_ledger",
];
type Result<T> = std::result::Result<T, String>;

#[derive(Clone, Debug, Default)]
pub struct Draft {
    pub revision: u64,
    pub t1_enabled: bool,
    pub amplifier_enabled: bool,
    pub fields: BTreeMap<String, String>,
}
impl Draft {
    fn from_response(v: &Value) -> Result<Self> {
        response(v)?;
        let mut out = Self {
            revision: v["revision"].as_u64().ok_or("Circuit revision missing")?,
            t1_enabled: v["settings"]["t1"].is_object(),
            amplifier_enabled: v["settings"]["amplifier"].is_object(),
            fields: BTreeMap::new(),
        };
        for key in FIELDS {
            let (service, field) = key.split_once('.').ok_or("Circuit field missing")?;
            if let Some(value) = v["settings"][service][field].as_str() {
                out.fields.insert(key.into(), value.into());
            }
        }
        Ok(out)
    }
    pub fn body(&self) -> Result<Value> {
        let mut body = json!({"revision":self.revision,"t1":null,"amplifier":null});
        for (service, enabled) in [
            ("t1", self.t1_enabled),
            ("amplifier", self.amplifier_enabled),
        ] {
            if !enabled {
                continue;
            }
            let mut values = serde_json::Map::new();
            for key in FIELDS
                .iter()
                .filter(|f| f.starts_with(&format!("{service}.")))
            {
                let field = key.split_once('.').ok_or("Circuit field missing")?.1;
                let value = self.fields.get(*key).map(String::as_str).unwrap_or("");
                if value.is_empty()
                    || value.len() > 4096
                    || value.trim() != value
                    || value.chars().any(char::is_control)
                {
                    return Err(format!(
                        "{} needs an explicit value without leading/trailing whitespace or control characters",
                        label(key)
                    ));
                }
                values.insert(field.into(), json!(value));
            }
            body[service] = Value::Object(values);
        }
        Ok(body)
    }
}

#[derive(Clone, Default)]
pub struct State {
    pub observed: Option<Value>,
    pub validation: Option<Value>,
    pub draft: Draft,
    pub dirty: bool,
    /// In-memory pairing only. Never serialized, rendered or logged.
    #[cfg(target_arch = "wasm32")]
    pub(crate) connection: Option<(String, String)>,
}
fn response(v: &Value) -> Result<()> {
    if let Some(error) = v["settings_error"].as_str() {
        return Err(format!(
            "Saved circuit configuration was refused: {error}. Existing bytes remain unchanged."
        ));
    }
    if v["schema"] != SCHEMA
        || !v["revision"].is_u64()
        || !v["settings"]
            .as_object()
            .is_some_and(|m| m.len() == 2 && m.contains_key("t1") && m.contains_key("amplifier"))
        || !v["restart_required"].is_boolean()
        || v["execution_started"] != false
        || !v["scope"].is_string()
    {
        return Err("Runtime circuit configuration contract is missing or differs".into());
    }
    for service in ["t1", "amplifier"] {
        let s = &v["settings"][service];
        let status = &v["services"][service];
        if !(s.is_null() || s.is_object())
            || status["configured"].as_bool() != Some(s.is_object())
            || !status["structurally_valid"].is_boolean()
            || status["ready"] != false
            || !(status["error"].is_null() || status["error"].is_string())
        {
            return Err(format!(
                "Runtime {service} settings/status contract differs"
            ));
        }
        if let Some(map) = s.as_object() {
            let keys: Vec<_> = FIELDS
                .iter()
                .filter_map(|f| f.strip_prefix(&format!("{service}.")))
                .collect();
            if map.len() != keys.len()
                || keys
                    .iter()
                    .any(|k| !map.get(*k).is_some_and(Value::is_string))
            {
                return Err(format!("Runtime {service} configuration fields differ"));
            }
        }
    }
    Ok(())
}
impl State {
    /// Reading observations never silently discards a user's unsaved form.
    pub fn observe(&mut self, v: Value) -> Result<()> {
        response(&v)?;
        if !self.dirty {
            self.draft = Draft::from_response(&v)?;
        }
        self.observed = Some(v);
        self.validation = None;
        Ok(())
    }
    pub fn input(&mut self, field: &str, value: String) -> Result<()> {
        if self.observed.is_none() {
            return Err("Read the connected runtime's circuit settings first".into());
        }
        match field {
            "t1.enabled" | "amplifier.enabled" => {
                let enabled = match value.as_str() {
                    "true" => true,
                    "false" => false,
                    _ => return Err("Invalid circuit enabled value".into()),
                };
                if field == "t1.enabled" {
                    self.draft.t1_enabled = enabled;
                } else {
                    self.draft.amplifier_enabled = enabled;
                }
            }
            _ if FIELDS.contains(&field)
                && value.len() <= 4096
                && !value.chars().any(char::is_control) =>
            {
                self.draft.fields.insert(field.into(), value);
            }
            _ => return Err("Unknown or oversized circuit setting".into()),
        }
        self.dirty = true;
        self.validation = None;
        Ok(())
    }
    pub fn revert(&mut self) -> Result<()> {
        self.draft = Draft::from_response(
            self.observed
                .as_ref()
                .ok_or("No observed circuit settings")?,
        )?;
        self.dirty = false;
        self.validation = None;
        Ok(())
    }
    pub fn request(&self, action: &str) -> Result<Value> {
        if self.observed.is_none() {
            return Err("Read circuit settings before changing them".into());
        }
        if !matches!(action, "validate" | "save") {
            return Err("Unknown circuit setting operation".into());
        }
        Ok(json!({"path":format!("{API}/{action}"),"body":self.draft.body()?}))
    }
    pub fn validation(&mut self, v: Value, submitted: &Value) -> Result<()> {
        response(&v)?;
        if !v["valid"].is_boolean()
            || v["revision"] != submitted["revision"]
            || !crate::model::same_data(
                &v["settings"],
                &json!({"t1":submitted["t1"],"amplifier":submitted["amplifier"]}),
            )
        {
            return Err(
                "Validation response differs from this exact submitted circuit configuration"
                    .into(),
            );
        }
        self.validation = Some(v);
        Ok(())
    }
    pub fn saved(&mut self, v: Value, submitted: &Value) -> Result<()> {
        response(&v)?;
        let previous = submitted["revision"]
            .as_u64()
            .ok_or("Submitted revision missing")?;
        if previous.checked_add(1) != v["revision"].as_u64()
            || v["restart_required"] != true
            || !crate::model::same_data(
                &v["settings"],
                &json!({"t1":submitted["t1"],"amplifier":submitted["amplifier"]}),
            )
        {
            return Err(
                "Save response differs from this exact circuit configuration or revision".into(),
            );
        }
        self.draft = Draft::from_response(&v)?;
        self.observed = Some(v);
        self.dirty = false;
        self.validation = None;
        Ok(())
    }
}
fn label(field: &str) -> &'static str {
    match field {
        "t1.ngspice_executable" | "amplifier.ngspice_executable" => "Local ngspice executable",
        "t1.expected_version" => "Expected ngspice version",
        "t1.model_root" | "amplifier.model_root" => "Local IHP model folder",
        "t1.model_endpoint" => "Local model service URL",
        "t1.default_model" => "Installed model name",
        "amplifier.qualification_root" => "Numerical qualification folder",
        "amplifier.allocation_plan" => "Approved allocation plan file",
        "amplifier.allocation_ledger" => "Allocation ledger file",
        _ => "Circuit setting",
    }
}
fn hint(field: &str) -> &'static str {
    match field {
        "t1.expected_version" => "ngspice-44.2 (use the actual installed version)",
        "t1.model_endpoint" => "http://127.0.0.1:11434",
        "t1.default_model" => "Exact locally installed model name",
        _ => "Absolute path on the runtime computer",
    }
}
fn service_status(out: &mut String, name: &str, state: &State) {
    let v = state.validation.as_ref().or(state.observed.as_ref());
    let Some(v) = v else {
        return;
    };
    let s = &v["services"][name];
    let _ = write!(
        out,
        "<p>Saved/configured: {} · Structural check: {} · Numerical readiness: not established here.</p>",
        if s["configured"] == true { "Yes" } else { "No" },
        if s["structurally_valid"] == true {
            "Passed"
        } else {
            "Not passed"
        }
    );
    if let Some(error) = s["error"].as_str().filter(|s| !s.is_empty()) {
        let _ = write!(out, "<p role=\"alert\">{}</p>", escape(error));
    }
}
pub fn render(state: &State, busy: bool) -> String {
    let mut out = String::from(
        "<section id=\"dashboard-circuits\"><h2>Local circuit tools</h2><p>Configure the external tools used by the 60 GHz circuit study and IHP amplifier. Paths refer to the runtime computer.</p>",
    );
    let _ = write!(
        out,
        "<button data-action=\"dashboard-circuits-refresh\"{}>Read circuit settings</button>",
        if busy { " disabled" } else { "" }
    );
    if state.observed.is_none() {
        out.push_str("<p>Connect the runtime, then read its settings. Opening this panel does not scan folders or start ngspice.</p></section>");
        return out;
    }
    if state
        .observed
        .as_ref()
        .is_some_and(|v| v["restart_required"] == true)
    {
        out.push_str("<p role=\"status\">Saved changes require a runtime restart. Current service availability is shown separately under Workers.</p>");
    }
    if state.dirty {
        let _ = write!(
            out,
            "<p>Unsaved form · based on revision {}. Reading settings preserves these edits.</p>",
            state.draft.revision
        );
    }
    for (service, title, enabled) in [
        ("t1", "60 GHz circuit study", state.draft.t1_enabled),
        ("amplifier", "IHP amplifier", state.draft.amplifier_enabled),
    ] {
        let _ = write!(
            out,
            "<fieldset><legend>{title}</legend><label><input type=\"checkbox\" data-circuit-field=\"{service}.enabled\"{}{}> Configure this service</label>",
            if enabled { " checked" } else { "" },
            if busy { " disabled" } else { "" }
        );
        service_status(&mut out, service, state);
        for field in FIELDS
            .iter()
            .filter(|f| f.starts_with(&format!("{service}.")))
        {
            let value = state
                .draft
                .fields
                .get(*field)
                .map(String::as_str)
                .unwrap_or("");
            let _ = write!(
                out,
                "<label>{}<input type=\"text\" data-circuit-field=\"{}\" value=\"{}\" placeholder=\"{}\" spellcheck=\"false\" autocomplete=\"off\"{}></label>",
                label(field),
                field,
                escape(value),
                escape(hint(field)),
                if busy || !enabled { " disabled" } else { "" }
            );
        }
        if service == "amplifier" {
            out.push_str("<p>Use the existing qualification and approved allocation files. Saving paths does not create numerical qualification or approve a run budget.</p>");
        }
        out.push_str("</fieldset>");
    }
    let off = if busy { " disabled" } else { "" };
    let _ = write!(
        out,
        "<div><button data-action=\"dashboard-circuits-validate\"{off}>Check configuration</button><button data-action=\"dashboard-circuits-save\"{off}>Save for next restart</button><button data-action=\"dashboard-circuits-revert\"{off}>Revert unsaved edits</button></div>"
    );
    out.push_str("<p>These checks validate configuration and files only. They do not run inference or ngspice. After restarting, use each circuit workspace’s explicit readiness and run controls. Clearing a service checkbox disables only that saved service.</p></section>");
    out
}
