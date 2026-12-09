//! Explicit retained 1..32-port network export using the original general
//! HFSS exporter settings. This is separate from the frozen C03 S/Z contract.
use super::{scripting::Positional, touchstone, wire as w};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::BTreeSet,
    io::{Read, Write},
    path::Path,
};

pub const SCHEMA: &str = "metaclaw.hfss.retained-network-export/1";
pub const RESULT_SCHEMA: &str = "metaclaw.hfss.retained-network-output/1";
const MAX_EXPORT: usize = 512 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Variation {
    pub name: String,
    pub value: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Source {
    pub name: String,
    pub power_w: f64,
    pub phase_deg: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub schema: String,
    pub original_solve_id: String,
    pub setup_name: String,
    pub sweep_name: String,
    /// Ordered, explicit nominal variation values. Empty means the caller has
    /// admitted a nonparametric saved design; it never means query a default.
    pub nominal_variations: Vec<Variation>,
    pub output_file: String,
    pub port_names: Vec<String>,
    pub frequencies_hz: Vec<f64>,
    /// Ordered source names, one mode per source. Floquet/multimode remains out
    /// of scope until its distinct source and matrix ordering is admitted.
    pub sources: Vec<Source>,
    /// Absent retains the original schema-1 requirement (disabled). Canonical
    /// ordinary RFIC explicitly preserves its source's enabled postprocessing;
    /// this never changes renormalization in ExportNetworkData.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub include_port_post_processing: Option<bool>,
}

fn identifier(s: &str) -> bool {
    !s.is_empty() && s.len() <= 128 && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
}
impl Request {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema != SCHEMA
            || !crate::protocol::is_identifier(&self.original_solve_id)
            || self.original_solve_id.len() > 128
            || !identifier(&self.setup_name)
            || !identifier(&self.sweep_name)
            || !(1..=touchstone::MAX_PORTS).contains(&self.port_names.len())
            || self.sources.len() != self.port_names.len()
            || self.output_file.len() > 128
            || !self
                .output_file
                .ends_with(&format!(".s{}p", self.port_names.len()))
            || !identifier(self.output_file.split('.').next().unwrap_or(""))
            || self.output_file.matches('.').count() != 1
            || self.frequencies_hz.is_empty()
            || self.frequencies_hz.len() > 4096
            || self
                .frequencies_hz
                .iter()
                .any(|f| !f.is_finite() || *f <= 0.)
            || self.frequencies_hz.windows(2).any(|p| p[0] >= p[1])
            || self.nominal_variations.len() > 64
        {
            return Err("Explicit bounded 1..32-port saved-network contract required".into());
        }
        let mut source_names = BTreeSet::new();
        for (source, port) in self.sources.iter().zip(&self.port_names) {
            if !identifier(&source.name)
                || !source_names.insert(&source.name)
                || !(port == &source.name || port == &format!("{}:1", source.name))
                || !source.power_w.is_finite()
                || source.power_w < 0.
                || !source.phase_deg.is_finite()
            {
                return Err("Native single-mode source/matrix identity is ambiguous".into());
            }
        }
        let mut variations = BTreeSet::new();
        for v in &self.nominal_variations {
            if !identifier(v.name.strip_prefix('$').unwrap_or(&v.name))
                || !variations.insert(&v.name)
                || v.value.is_empty()
                || v.value.len() > 256
                || v.value
                    .chars()
                    .any(|c| c.is_control() || matches!(c, '\'' | '"' | '='))
            {
                return Err("Variation must preserve one explicit safe native value".into());
            }
        }
        Ok(())
    }

    pub fn solution(&self) -> String {
        format!("{}:{}", self.setup_name, self.sweep_name)
    }

    /// Actual installed PyAEDT Analysis._export_touchstone HFSS arguments.
    /// No renormalization; MA/15 digits; Gamma and port impedance comments.
    pub fn arguments(&self, path: &Path) -> Result<Positional, String> {
        self.validate()?;
        let variation = self
            .nominal_variations
            .iter()
            .map(|v| format!("{}='{}'", v.name, v.value))
            .collect::<Vec<_>>()
            .join(" ");
        let path = path
            .to_str()
            .ok_or("Non-Unicode export path")?
            .replace("//", "/")
            .replace('\\', "/");
        Ok(Positional(vec![
            json!(variation),
            json!([self.solution()]),
            json!(3),
            json!(path),
            json!(["all"]),
            json!(false),
            json!(50),
            json!("S"),
            json!(-1),
            json!(0),
            json!(15),
            json!(false),
            json!(true),
            json!(false),
        ]))
    }

    pub fn plan(&self, root: &Path) -> Result<Value, String> {
        self.validate()?;
        Ok(json!({"schema":SCHEMA,"request":self,
            "arguments":self.arguments(&root.join("exports").join(&self.output_file))?.0,
            "native_calls":0,"analyze_calls":0,"fresh_solve":false,
            "native_general_export_verified":false,
            "scope":"Explicit single-mode network only; no E/H, power or independent-reference qualification"}))
    }

    pub fn validate_source(&self, source: &Value) -> Result<(), String> {
        self.validate()?;
        for key in ["sources", "modes", "magnitudes", "phases"] {
            if source[key].as_array().map(Vec::len) != Some(self.sources.len()) {
                return Err(format!("Native {key} roster differs"));
            }
        }
        let required = self.include_port_post_processing.unwrap_or(false);
        if !(source["port_post_processing"] == required
            || source["port_post_processing"] == if required { 1. } else { 0. })
        {
            return Err("Native port postprocessing differs from explicit source contract".into());
        }
        for (i, expected) in self.sources.iter().enumerate() {
            let scalar = |key: &str, suffix: &str| -> Option<f64> {
                super::quantity::exact(source[key][i].as_str()?, suffix).ok()
            };
            if source["sources"][i] != expected.name
                || source["modes"][i] != "1"
                || scalar("magnitudes", "W") != Some(expected.power_w)
                || scalar("phases", "deg") != Some(expected.phase_deg)
            {
                return Err("Native ordered source/mode/amplitude/phase differs".into());
            }
        }
        Ok(())
    }

    pub(super) fn read_network(
        &self,
        root: &Path,
    ) -> Result<(touchstone::Network, String), String> {
        self.validate()?;
        let request = touchstone::ReadRequest {
            exports_root: root.join("exports"),
            relative_file: self.output_file.clone(),
            expected_port_count: self.port_names.len(),
            expected_port_names: Some(self.port_names.clone()),
            expected_frequencies_hz: self.frequencies_hz.clone(),
            require_native_medium_rows: true,
            declared_original_solve_id: self.original_solve_id.clone(),
            declared_solution: self.solution(),
        };
        let (network, text) = request.read().map_err(|e| e.message)?;
        if text.len() > MAX_EXPORT
            || network.format != "MA"
            || network.reference_impedance_ohm != 50.
        {
            return Err(
                "Export differs from original MA/15-digit native reference header or size bound"
                    .into(),
            );
        }
        Ok((network, text))
    }

    /// Pure output admission shared by native export and saved recovery. The
    /// exact raw text is retained so later byte changes cannot pass by parsing
    /// to an equivalent numerical response. No additional hash gate is used.
    pub fn capture(&self, root: &Path, before: &Value, after: &Value) -> Result<Value, String> {
        self.validate_source(before)?;
        self.validate_source(after)?;
        if !super::saved_outputs::source_readback_equal(before, after) {
            return Err("Native sources changed during network export".into());
        }
        let (network, text) = self.read_network(root)?;
        Ok(
            json!({"schema":RESULT_SCHEMA,"request":self,"network":network,
            "raw_export_text":text,"export_bytes":text.len(),"source_before":before,"source_after":after,
            "source_unchanged":true,"export_network_calls":1,"analyze_calls":0,"fresh_solve":false,
            "independent_reference_qualification":false,"complete_physical_outputs":false}),
        )
    }

    pub fn verify(&self, root: &Path, result: &Value) -> Result<(), String> {
        let current = self.capture(root, &result["source_before"], &result["source_after"])?;
        if current != *result {
            return Err("Retained network bytes or source/result binding changed".into());
        }
        Ok(())
    }
}

fn save(path: &Path, value: &Value) -> Result<(), String> {
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| e.to_string())?;
    serde_json::to_writer(&mut file, value).map_err(|e| e.to_string())?;
    file.write_all(b"\n").map_err(|e| e.to_string())?;
    file.sync_all().map_err(|e| e.to_string())
}

pub fn verify_saved(root: &Path, request: &Request, result: &Value) -> Result<(), String> {
    let path = root.join("exports/NETWORK_EXPORT.json");
    super::reject_links(&path)?;
    let mut bytes = vec![];
    std::fs::File::open(path)
        .map_err(|e| e.to_string())?
        .take(4 * 1024 * 1024 + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    if bytes.len() > 4 * 1024 * 1024 {
        return Err("Network receipt exceeds bound".into());
    }
    let saved: Value = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
    if saved != *result {
        return Err("Native network receipt differs from saved output".into());
    }
    for (file, key) in [
        ("SOURCE_BEFORE.json", "source_before"),
        ("SOURCE_AFTER.json", "source_after"),
    ] {
        let path = root.join("exports").join(file);
        super::reject_links(&path)?;
        let mut bytes = vec![];
        std::fs::File::open(path)
            .map_err(|e| e.to_string())?
            .take(65537)
            .read_to_end(&mut bytes)
            .map_err(|e| e.to_string())?;
        if bytes.len() > 65536 {
            return Err("Native source readback exceeds bound".into());
        }
        let source: Value = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
        if source != saved[key] {
            return Err("Saved native source readback changed".into());
        }
    }
    request.verify(root, &saved)
}

pub fn admit(input: &super::retained::Inspection, native: &Value) -> Result<Value, String> {
    input.validate()?;
    input.verify_saved_scene(native)?;
    let request = input
        .network_outputs
        .as_ref()
        .ok_or("No general network request")?;
    let readback = &native["readback"];
    if native["success"] != true
        || native["analyze_calls"] != 0
        || readback["source_project"] != json!(input.source_project)
        || readback["source_byte_identical_after_readback"] != true
        || readback["design"] != input.design_name
        || readback["saved_solution_fields_extracted"] != false
        || !readback["saved_outputs"].is_null()
        || !readback["setups"]
            .as_array()
            .is_some_and(|a| a.contains(&json!(request.setup_name)))
    {
        return Err("Native network result is not bound to the owned retained inspection".into());
    }
    let result = &readback["network_outputs"];
    verify_saved(&input.run_root, request, result)?;
    if let Some(rfic) = input.rfic_preparation() {
        rfic.verify_network_output(request, result)?;
    }
    Ok(
        json!({"schema":RESULT_SCHEMA,"output_scope":"network_only", "request":request,
        "network":result["network"],"export_bytes":result["export_bytes"],
        "fresh_solve":false,"analyze_calls":0,"complete_physical_outputs":false,
        "independent_reference_qualification":false,"source_unchanged":true}),
    )
}

/// Caller owns the admitted desktop/design and explicit cleanup. No retry and
/// no Analyze path exists here. Failed partial exports remain evidence.
pub async fn extract(
    client: &mut super::scripting::Client,
    design: &w::Service,
    root: &Path,
    request: &Request,
) -> Result<Value, String> {
    request.validate()?;
    super::reject_links(root)?;
    let out = root.join("exports");
    std::fs::create_dir(&out).map_err(|e| e.to_string())?;
    let solutions: w::Returned = client
        .call(design, w::Method::GetModule, w::text("Solutions"))
        .await?;
    let solutions = solutions.service("aedt.module.Native")?;
    let before = super::saved_outputs::source(client, &solutions).await?;
    save(&out.join("SOURCE_BEFORE.json"), &before)?;
    request.validate_source(&before)?;
    let path = out.join(&request.output_file);
    super::network::dispatch(client, &solutions, &path, request.arguments(&path)?).await?;
    // Read before any success receipt; verify and durably save the vendor file.
    request.read_network(root)?;
    std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&path)
        .map_err(|e| e.to_string())?
        .sync_all()
        .map_err(|e| e.to_string())?;
    let after = super::saved_outputs::source(client, &solutions).await?;
    save(&out.join("SOURCE_AFTER.json"), &after)?;
    let result = request.capture(root, &before, &after)?;
    save(&out.join("NETWORK_EXPORT.json"), &result)?;
    verify_saved(root, request, &result)?;
    Ok(result)
}
