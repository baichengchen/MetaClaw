//! Rust port of the canonical production-role/source-output selector.
//! Selection proves consistency of retained bytes and declared source ownership;
//! it neither reruns HFSS nor independently verifies scientific correctness.
use metaclaw_contracts::{ApiError, ErrorCode};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::Read,
    path::{Path, PathBuf},
};

const CONTRACT: &str = "metaclaw.hfss.output-contract/1";
const DECLARATION: &str = "metaclaw.hfss.production-export/1";
const SCOPE: &str = "run_exports_root";
const MAX_RECORD: usize = 16 * 1024 * 1024;
const MAX_EXPORT: u64 = 512 * 1024 * 1024;
const MAX_TOTAL: u64 = 2 * 1024 * 1024 * 1024;
fn require(ok: bool, code: ErrorCode, message: &str) -> Result<(), ApiError> {
    if ok {
        Ok(())
    } else {
        Err(ApiError::new(code, message))
    }
}
fn protocol(ok: bool, message: &str) -> Result<(), ApiError> {
    require(ok, ErrorCode::ProtocolMismatch, message)
}
fn owner(ok: bool, message: &str) -> Result<(), ApiError> {
    require(ok, ErrorCode::OwnershipMismatch, message)
}
fn unsupported(ok: bool, message: &str) -> Result<(), ApiError> {
    require(ok, ErrorCode::Unsupported, message)
}
fn string<'a>(v: &'a Value, key: &str) -> Result<&'a str, ApiError> {
    v[key]
        .as_str()
        .ok_or_else(|| ApiError::invalid(format!("Missing text field {key}")))
}
fn array<'a>(v: &'a Value, key: &str) -> Result<&'a Vec<Value>, ApiError> {
    v[key]
        .as_array()
        .ok_or_else(|| ApiError::invalid(format!("Missing array {key}")))
}
fn safe(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 128
        && s.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
        && s.as_bytes()[0].is_ascii_alphanumeric()
        && s.as_bytes()[s.len() - 1].is_ascii_alphanumeric()
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct OutputContract {
    pub schema: String,
    pub family: String,
    pub variant: String,
    pub role: Option<String>,
    pub relative_path: Option<String>,
    pub payload_kind: Option<String>,
    pub payload_schemas: Vec<String>,
    pub references: Option<String>,
    pub binding: Value,
}
impl OutputContract {
    pub fn mapping(&self) -> Value {
        json!({"schema":self.schema,"family":self.family,"variant":self.variant,"role":self.role,
            "relative_path":self.relative_path,"payload_kind":self.payload_kind,"payload_schemas":self.payload_schemas,"references":self.references})
    }
}
// Mirrors the closed original OutputContract record; callers enumerate all
// fields explicitly so a variant cannot inherit another variant's defaults.
#[allow(clippy::too_many_arguments)]
fn contract(
    family: &str,
    variant: &str,
    role: Option<&str>,
    path: Option<&str>,
    kind: Option<&str>,
    schemas: &[&str],
    refs: Option<&str>,
    binding: Value,
) -> OutputContract {
    OutputContract {
        schema: CONTRACT.into(),
        family: family.into(),
        variant: variant.into(),
        role: role.map(str::to_owned),
        relative_path: path.map(str::to_owned),
        payload_kind: kind.map(str::to_owned),
        payload_schemas: schemas.iter().map(|s| s.to_string()).collect(),
        references: refs.map(str::to_owned),
        binding,
    }
}
fn quantity(v: &Value) -> Result<f64, ApiError> {
    let scale = match v["unit"].as_str() {
        Some("Hz") => 1.,
        Some("kHz") => 1e3,
        Some("MHz") => 1e6,
        Some("GHz") => 1e9,
        Some("THz") => 1e12,
        _ => return Err(ApiError::invalid("Explicit frequency unit required")),
    };
    let n = v["value"]
        .as_f64()
        .filter(|v| v.is_finite() && *v > 0.)
        .ok_or_else(|| ApiError::invalid("Positive frequency required"))?;
    unsupported(
        v.as_object().is_some_and(|v| v.len() == 2) && (n * scale).is_finite(),
        "Invalid frequency quantity",
    )?;
    Ok(n * scale)
}
fn study(simir: &Value) -> Result<&Value, ApiError> {
    let studies = array(simir, "studies")?;
    unsupported(
        studies.len() == 1 && studies[0]["sweeps"].is_array(),
        "Exactly one canonical study required",
    )?;
    Ok(&studies[0])
}
fn frequencies(sweep: &Value) -> Result<Vec<f64>, ApiError> {
    unsupported(sweep["sweep_type"] == "Discrete", "Discrete sweep required")?;
    let values = if let Some(v) = sweep.get("frequencies") {
        v.as_array()
            .ok_or_else(|| ApiError::invalid("Frequency list required"))?
            .iter()
            .map(quantity)
            .collect::<Result<Vec<_>, _>>()?
    } else {
        let (a, b) = (quantity(&sweep["start"])?, quantity(&sweep["stop"])?);
        let n = sweep["points"]
            .as_u64()
            .filter(|n| (2..=100000).contains(n))
            .ok_or_else(|| ApiError::invalid("Bounded sweep points required"))?;
        unsupported(b > a, "Increasing frequency band required")?;
        (0..n)
            .map(|i| a + (b - a) * i as f64 / (n - 1) as f64)
            .collect()
    };
    unsupported(
        !values.is_empty() && values.len() <= 100000 && values.windows(2).all(|w| w[0] < w[1]),
        "Bounded increasing frequency roster required",
    )?;
    Ok(values)
}
fn rfic_frequencies(simir: &Value) -> Result<Value, ApiError> {
    let sweeps = array(study(simir)?, "sweeps")?;
    unsupported(sweeps.len() == 1, "One RFIC sweep required")?;
    let f = array(&sweeps[0], "frequencies")?;
    unsupported(
        !f.is_empty() && f.iter().all(|v| v["unit"] == "Hz"),
        "Explicit RFIC Hz roster required",
    )?;
    Ok(Value::Array(f.iter().map(|v| v["value"].clone()).collect()))
}
fn pick(v: &Value, keys: &[&str]) -> Value {
    Value::Object(
        keys.iter()
            .map(|k| (k.to_string(), v[*k].clone()))
            .collect(),
    )
}

pub fn expected_output_contract(simir: &Value) -> Result<Option<OutputContract>, ApiError> {
    let m = &simir["metadata"];
    let d = &m["canonical_design"];
    let family = string(d, "kind")?;
    let request = &d["request"];
    unsupported(request.is_object(), "Frozen canonical request required")?;
    match family {
        "antenna_scene" => {
            if request["hfss_numerics"]["retained_export"]["action"]
                == "reopen_adaptive_pass_snapshot_only"
            {
                Ok(Some(contract(
                    family,
                    "retained_adaptive_pass_snapshot",
                    None,
                    Some("retained-adaptive-pass-rf.yaml"),
                    Some("mapping"),
                    &["metaclaw.hfss-antenna-complex-rf/1"],
                    None,
                    json!({}),
                )))
            } else {
                Ok(None)
            }
        }
        "planar_filter" | "hollow_cube_unit_cell" => {
            let s = study(simir)?;
            let outputs = array(s, "outputs")?;
            let rows: Vec<_> = outputs
                .iter()
                .enumerate()
                .filter(|(_, v)| {
                    v["format"]
                        .as_str()
                        .is_some_and(|v| v.eq_ignore_ascii_case("touchstone"))
                })
                .collect();
            unsupported(rows.len() == 1, "Exactly one Touchstone output required")?;
            let (index, output) = rows[0];
            let (id, target, sweep) = (
                string(s, "id")?,
                string(output, "target")?,
                string(&output["properties"], "sweep")?,
            );
            unsupported(
                safe(id) && safe(target),
                "Output names outside exporter grammar",
            )?;
            let matches: Vec<_> = array(s, "sweeps")?
                .iter()
                .filter(|v| v["name"] == sweep)
                .collect();
            unsupported(matches.len() == 1, "Output must name one declared sweep")?;
            let (rosters, source) = if family == "planar_filter" {
                (json!([["P1", "P2"], ["P1:1", "P2:1"]]), "two_lumped_ports")
            } else {
                (json!([["P1:1", "P1:2"]]), "two_modes_of_one_floquet_port")
            };
            Ok(Some(contract(
                family,
                &format!("{family}_full_network"),
                Some("production_full_network"),
                Some(&format!("{id}_{target}_{index}.s2p")),
                Some("touchstone"),
                &[],
                None,
                json!({"port_count":2,"port_rosters":rosters,"source_kind":source,"reference_plane":"native_port_unrenormalized","sweep":sweep,"frequencies_hz":frequencies(matches[0])?}),
            )))
        }
        "rfic_array" => {
            let p = &m["rfic_array"]["export_plan"];
            let n = [
                "design_binding",
                "port_ids",
                "frequency_hz",
                "reference_plane_ids",
            ];
            let c = [
                "design_binding",
                "simir_id",
                "port_ids",
                "frequency_hz",
                "setup_sweep",
                "phase_origin_m",
            ];
            unsupported(
                n.iter().chain(c.iter()).all(|k| p.get(k).is_some()),
                "Array frozen export plan required",
            )?;
            Ok(Some(contract(
                family,
                "rfic_array_vector_basis",
                Some("production_array_basis"),
                Some("array-vector-basis.yaml"),
                Some("mapping"),
                &["metahz.rfdesign-native-array-fields/v1"],
                None,
                json!({"network":pick(p,&n),"context":pick(p,&c)}),
            )))
        }
        "rfic60" => {
            let r = &m["rfic60"];
            let e = &request["execution"];
            if m.get("rfic60_conditional").is_some() {
                return Ok(Some(contract(
                    family,
                    "rfic60_conditional_undesignated",
                    None,
                    None,
                    None,
                    &[],
                    None,
                    json!({}),
                )));
            }
            unsupported(r.is_object(), "Frozen RFIC metadata required")?;
            match r["physics_profile"].as_str() {
                Some("analytic_modal_sheet_discrimination_v1") => {
                    if e.get("retained_export").is_some() {
                        return Ok(Some(contract(
                            family,
                            "rfic60_modal_retained_diagnostic",
                            None,
                            None,
                            None,
                            &[],
                            None,
                            json!({}),
                        )));
                    }
                    let scene = &r["modal_calibration"];
                    unsupported(scene["design"].is_string(), "Modal fixture design required")?;
                    let coherent =
                        e["field_protocol"] == "network_then_basis_and_fixed_coherent_v1";
                    Ok(Some(contract(
                        family,
                        "rfic60_modal_calibration",
                        Some("production_rfic_basis"),
                        Some("calibration/readback.yaml"),
                        Some("mapping"),
                        &[if coherent {
                            "metaclaw.hfss-modal-calibration-exports/3"
                        } else {
                            "metaclaw.hfss-modal-calibration-exports/2"
                        }],
                        Some("calibration"),
                        json!({"design":scene["design"],"numerical_profile":scene["numerical_profile"],"coherent_source":coherent}),
                    )))
                }
                Some("floating_contact_current_v1") => {
                    if e["retained_export"]["diagnostic"] == "h_curl_linearity_v1" {
                        return Ok(Some(contract(
                            family,
                            "rfic60_current_representation_diagnostic",
                            None,
                            None,
                            None,
                            &[],
                            None,
                            json!({}),
                        )));
                    }
                    let f = rfic_frequencies(simir)?;
                    unsupported(
                        f.as_array().is_some_and(|f| f.len() == 1)
                            && r["current_fixture"]["study_id"].is_string(),
                        "Current fixture and one frequency required",
                    )?;
                    unsupported(
                        r.get("excitation_mode").is_none()
                            || r["excitation_mode"] == "composite_original_coherent_v1",
                        "Unknown current excitation mode",
                    )?;
                    let composite = r["excitation_mode"] == "composite_original_coherent_v1";
                    Ok(Some(contract(
                        family,
                        if composite {
                            "rfic60_current_composite"
                        } else {
                            "rfic60_current_basis"
                        },
                        Some(if composite {
                            "production_rfic_response"
                        } else {
                            "production_rfic_basis"
                        }),
                        Some(if composite {
                            "rfic60-current-composite/exports.yaml"
                        } else {
                            "rfic60-current/exports.yaml"
                        }),
                        Some("mapping"),
                        &[if composite {
                            "metaclaw.hfss-floating-current-composite-exports/1"
                        } else {
                            "metaclaw.hfss-floating-current-exports/1"
                        }],
                        Some(if composite {
                            "rfic60-current-composite"
                        } else {
                            "rfic60-current"
                        }),
                        json!({"candidate_id":r["current_fixture"]["study_id"],"source_basis_id":r["source_basis_id"],"frequency_hz":f[0]}),
                    )))
                }
                None if r["physics_profile"].is_null() => {
                    let scene = &request["scene"];
                    unsupported(
                        scene.is_object() && e["purpose"].is_string(),
                        "Frozen RFIC scene/purpose required",
                    )?;
                    Ok(Some(contract(
                        family,
                        "rfic60_standard_basis",
                        Some("production_rfic_basis"),
                        Some("rfic60/exports.yaml"),
                        Some("mapping"),
                        &["metaclaw.rfic60-hfss-native-exports/1"],
                        Some("rfic60"),
                        json!({"candidate_id":scene["candidate_id"],"geometry_revision":scene["revision"],"purpose":e["purpose"],"source_basis_id":r["source_basis_id"],"port_manifest":r["port_manifest"],"frequencies_hz":rfic_frequencies(simir)?}),
                    )))
                }
                _ => Err(ApiError::new(
                    ErrorCode::Unsupported,
                    "Unknown RFIC profile",
                )),
            }
        }
        _ => Err(ApiError::invalid("Unknown canonical family")),
    }
}

fn role_spec(role: &str) -> Option<(&'static str, &'static [&'static str])> {
    match role {
        "production_complex_rf" => Some(("antenna_complex_rf", &["antenna_scene"])),
        "production_full_network" => Some((
            "full_complex_network",
            &["planar_filter", "hollow_cube_unit_cell"],
        )),
        "production_array_basis" => Some(("array_vector_basis", &["rfic_array"])),
        "production_rfic_basis" => Some(("rfic_basis_record", &["rfic60"])),
        "production_rfic_response" => Some(("rfic_response_record", &["rfic60"])),
        _ => None,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct FileRecord {
    pub path: PathBuf,
    pub sha256: String,
    pub size: u64,
}
impl FileRecord {
    /// Original exporter descriptor format. This is a producer operation,
    /// not source/process ownership or scientific admission.
    pub fn capture(path: &Path) -> Result<Self, ApiError> {
        let path = canonical_file(path)?;
        protocol(path.is_file(), "Regular export file required")?;
        let size = fs::metadata(&path)?.len();
        protocol(size <= MAX_EXPORT, "Export exceeds 512 MiB")?;
        let mut bytes = vec![];
        fs::File::open(&path)?
            .take(MAX_EXPORT + 1)
            .read_to_end(&mut bytes)?;
        owner(bytes.len() as u64 == size, "Export changed during capture")?;
        Ok(Self {
            path,
            sha256: crate::session::sha256_hex(&bytes),
            size,
        })
    }
    fn checked(v: &Value) -> Result<Self, ApiError> {
        let r: Self = serde_json::from_value(v.clone())?;
        protocol(
            r.path.is_absolute()
                && r.sha256.len() == 64
                && r.sha256
                    .bytes()
                    .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c)),
            "Malformed sealed file descriptor",
        )?;
        Ok(r)
    }
    fn read(&self) -> Result<Vec<u8>, ApiError> {
        super::reject_links(&self.path).map_err(ApiError::invalid)?;
        protocol(
            self.size <= MAX_EXPORT && self.path.is_file(),
            "Regular bounded export required",
        )?;
        let mut bytes = vec![];
        fs::File::open(&self.path)?
            .take(self.size + 1)
            .read_to_end(&mut bytes)?;
        // Preserves the original product's sealed-descriptor validation.
        owner(
            bytes.len() as u64 == self.size && crate::session::sha256_hex(&bytes) == self.sha256,
            "Export bytes differ from sealed descriptor",
        )?;
        Ok(bytes)
    }
}

pub fn designate(
    c: &OutputContract,
    exports: &[FileRecord],
    export_root: &Path,
    run_id: &str,
) -> Result<Value, ApiError> {
    let role = c
        .role
        .as_deref()
        .ok_or_else(|| ApiError::invalid("Diagnostic has no production role"))?;
    let (kind, families) =
        role_spec(role).ok_or_else(|| ApiError::invalid("Unknown production role"))?;
    owner(
        families.contains(&c.family.as_str()),
        "Contract family does not own role",
    )?;
    let wanted = canonical_file(
        &export_root.join(
            c.relative_path
                .as_deref()
                .ok_or_else(|| ApiError::invalid("Production path required"))?,
        ),
    )?;
    let matches = exports
        .iter()
        .filter(|r| canonical_file(&r.path).is_ok_and(|p| p == wanted))
        .collect::<Vec<_>>();
    owner(
        matches.len() == 1,
        "Exactly one source-selected exported file required",
    )?;
    Ok(
        json!({"schema":DECLARATION,"role":role,"type":kind,"file":matches[0],"binding":{"run_id":run_id,"family":c.family,"output_scope":SCOPE,"output_contract":CONTRACT,"variant":c.variant}}),
    )
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProductionPlan {
    pub family: String,
    pub run_id: String,
    pub required: Vec<String>,
    pub designated: BTreeMap<String, FileRecord>,
    pub status: BTreeMap<String, String>,
    pub contract: Option<OutputContract>,
    pub exports_root: PathBuf,
    pub exported: BTreeMap<PathBuf, FileRecord>,
    pub observed_source_order: Value,
}
impl ProductionPlan {
    pub fn receipt(&self, selected: &Map<String, Value>) -> Value {
        let selected_records: Map<_, _> = self
            .designated
            .iter()
            .filter(|(r, _)| selected.contains_key(*r))
            .map(|(r, v)| {
                (
                    r.clone(),
                    serde_json::to_value(v).expect("file record serializes"),
                )
            })
            .collect();
        let mut out = json!({"schema":"metaclaw.hfss.production-selection/1","family":self.family,"run_id":self.run_id,"required_roles":self.required,"status":self.status,"selected":selected_records});
        if let Some(c) = &self.contract {
            out["output_contract"] = c.mapping();
            out["designations"] = Value::Object(
                selected
                    .iter()
                    .filter(|(k, _)| *k != "production_complex_rf")
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect(),
            );
        }
        out
    }
}
fn canonical_file(path: &Path) -> Result<PathBuf, ApiError> {
    super::reject_links(path).map_err(ApiError::invalid)?;
    Ok(path.canonicalize()?)
}

pub fn plan(
    source: &Value,
    report: &Value,
    manifest: &Value,
    run_root: &Path,
    run_id: &str,
) -> Result<ProductionPlan, ApiError> {
    let family = string(&source["metadata"]["canonical_design"], "kind")?.to_owned();
    let c = expected_output_contract(source)?;
    protocol(
        report.is_object() && manifest.is_object() && crate::protocol::is_identifier(run_id),
        "Bound report, manifest and run ID required",
    )?;
    owner(
        manifest.get("run_id").is_none_or(|v| v == run_id),
        "Manifest belongs to another run",
    )?;
    let root = canonical_file(&run_root.join("exports"))?;
    let mut declarations: BTreeMap<String, (FileRecord, Option<Value>)> = BTreeMap::new();
    if let Some(rows) = report.get("production_exports") {
        for d in rows
            .as_array()
            .filter(|r| r.len() <= 32)
            .ok_or_else(|| ApiError::invalid("Bounded declaration roster required"))?
        {
            protocol(
                d.as_object().is_some_and(|o| o.len() == 5)
                    && d["schema"] == DECLARATION
                    && d["binding"].is_object(),
                "Malformed production declaration",
            )?;
            let role = string(d, "role")?;
            let (kind, families) = role_spec(role).ok_or_else(|| {
                ApiError::new(ErrorCode::ProtocolMismatch, "Unknown production role")
            })?;
            protocol(d["type"] == kind, "Production type differs from role")?;
            owner(
                families.contains(&family.as_str()),
                "Production role belongs to another family",
            )?;
            owner(
                !declarations.contains_key(role),
                "Duplicate production declaration",
            )?;
            declarations.insert(
                role.into(),
                (FileRecord::checked(&d["file"])?, Some(d["binding"].clone())),
            );
        }
    }
    if let Some(v) = report.get("antenna_complex_rf") {
        owner(
            family == "antenna_scene",
            "Compatibility antenna output belongs to another family",
        )?;
        let file = FileRecord::checked(v)?;
        if let Some((original, _)) = declarations.get("production_complex_rf") {
            owner(
                original == &file,
                "Explicit and compatibility descriptors conflict",
            )?;
        } else {
            declarations.insert("production_complex_rf".into(), (file, None));
        }
    }
    for path in [
        "/plan/scope/source_scope/design_kind",
        "/resource_contract/canonical_design_binding/source_scope/design_kind",
    ] {
        if let Some(f) = report.pointer(path) {
            owner(f == &family, "Native report belongs to another family")?;
        }
    }
    if let Some(d) = report.get("diagnostic_extraction") {
        protocol(
            matches!(
                d["subtype"].as_str(),
                Some("retained_auxiliary_terminals" | "retained_adaptive_pass_snapshot")
            ),
            "Unknown diagnostic extraction",
        )?;
        owner(
            declarations.is_empty(),
            "Diagnostic extraction cannot declare production output",
        )?;
    }
    let active = report["success"] == true && report.get("diagnostic_extraction").is_none();
    let mut required = vec![];
    if active && family == "antenna_scene" {
        required.push("production_complex_rf".into());
    }
    if active {
        if let Some(role) = c.as_ref().and_then(|c| c.role.clone()) {
            required.push(role);
        }
    }
    let exported_rows = array(report, "exported_files")?;
    protocol(
        exported_rows.len() <= 512,
        "Export roster exceeds 512 files",
    )?;
    let manifest_rows = array(manifest, "exports")?;
    let mut exported = BTreeMap::new();
    let mut total = 0u64;
    for v in exported_rows {
        let record = FileRecord::checked(v)?;
        total = total
            .checked_add(record.size)
            .ok_or_else(|| ApiError::invalid("Export sizes overflow"))?;
        protocol(total <= MAX_TOTAL, "Export set exceeds 2 GiB read budget")?;
        let path = canonical_file(&record.path)?;
        owner(
            path.starts_with(&root) && path != root,
            "Export escapes owned exports directory",
        )?;
        if let Some(prior) = exported.insert(path, record.clone()) {
            owner(
                prior == record,
                "One export path has conflicting identities",
            )?;
        }
    }
    let mut result = ProductionPlan {
        family: family.clone(),
        run_id: run_id.into(),
        required,
        designated: BTreeMap::new(),
        status: BTreeMap::new(),
        contract: c,
        exports_root: root,
        exported,
        observed_source_order: report["s11_source_binding"]["native_source_order"].clone(),
    };
    for role in &result.required {
        require(
            declarations.contains_key(role),
            ErrorCode::NativeFailure,
            "Missing required production descriptor",
        )?;
    }
    for (role, (record, binding)) in declarations {
        let relative = if role == "production_complex_rf" {
            "antenna-complex-rf.yaml"
        } else {
            let c = result
                .contract
                .as_ref()
                .ok_or_else(|| ApiError::invalid("Source contract unavailable"))?;
            owner(
                c.role.as_deref() == Some(&role),
                "Production declaration differs from source variant",
            )?;
            c.relative_path
                .as_deref()
                .ok_or_else(|| ApiError::invalid("Diagnostic has no production path"))?
        };
        let matches = exported_rows
            .iter()
            .filter(|v| **v == serde_json::to_value(&record).expect("file record serializes"))
            .count();
        if matches == 0 {
            require(
                !result.required.contains(&role),
                ErrorCode::NativeFailure,
                "Designated output not exported",
            )?;
            result.status.insert(role, "declared_not_exported".into());
            continue;
        }
        owner(matches == 1, "Duplicate designated exported file")?;
        owner(
            canonical_file(&record.path)? == canonical_file(&result.exports_root.join(relative))?,
            "Designated output outside source production path",
        )?;
        owner(
            report["run_id"] == run_id,
            "Native report belongs to another run",
        )?;
        if let Some(b) = binding {
            owner(
                b["run_id"] == run_id && b["family"] == family && b["output_scope"] == SCOPE,
                "Production binding names another owner",
            )?;
            if role != "production_complex_rf" {
                let c = result.contract.as_ref().expect("checked contract");
                owner(
                    b["output_contract"] == CONTRACT && b["variant"] == c.variant,
                    "Production output contract differs",
                )?;
            }
        } else {
            owner(
                role == "production_complex_rf",
                "Contract output requires explicit binding",
            )?;
        }
        owner(
            manifest_rows
                .iter()
                .filter(|v| **v == serde_json::to_value(&record).expect("file record serializes"))
                .count()
                == 1,
            "Manifest does not uniquely bind designated output",
        )?;
        result.status.insert(role.clone(), "designated".into());
        result.designated.insert(role, record);
    }
    Ok(result)
}

fn equal_fields(v: &Value, expected: &Value) -> Result<(), ApiError> {
    for (key, wanted) in expected
        .as_object()
        .ok_or_else(|| ApiError::invalid("Mapping binding required"))?
    {
        owner(
            v.get(key) == Some(wanted),
            &format!("Production payload differs from frozen source: {key}"),
        )?;
    }
    Ok(())
}
fn references(v: &Value, c: &OutputContract, p: &ProductionPlan) -> Result<Value, ApiError> {
    let names = v
        .as_array()
        .filter(|v| !v.is_empty())
        .ok_or_else(|| ApiError::invalid("Referenced export files required"))?;
    let root = p.exports_root.join(
        c.references
            .as_deref()
            .ok_or_else(|| ApiError::invalid("Reference directory missing"))?,
    );
    let mut output = BTreeSet::new();
    for name in names {
        let path = canonical_file(Path::new(
            name.as_str()
                .ok_or_else(|| ApiError::invalid("Reference path required"))?,
        ))?;
        owner(
            path.starts_with(&root) && path != root && p.exported.contains_key(&path),
            "Reference outside exported source-variant files",
        )?;
        output.insert(
            path.strip_prefix(&p.exports_root)
                .map_err(|e| ApiError::invalid(e.to_string()))?
                .to_string_lossy()
                .replace('\\', "/"),
        );
    }
    Ok(json!(output))
}
fn bind_mapping(v: &Value, c: &OutputContract, p: &ProductionPlan) -> Result<Value, ApiError> {
    let e = &c.binding;
    match c.variant.as_str() {
        "rfic_array_vector_basis" => {
            protocol(
                v["scientific_qualified"] == false,
                "Array must remain unqualified",
            )?;
            let n = &v["network"];
            let ctx = &n["native_context"];
            owner(
                n["run_id"] == p.run_id && ctx["run_id"] == p.run_id,
                "Array context belongs to another run",
            )?;
            equal_fields(n, &e["network"])?;
            equal_fields(ctx, &e["context"])?;
            let count = array(&e["network"], "port_ids")?.len();
            protocol(
                v["columns"].as_array().is_some_and(|v| v.len() == count)
                    && v["field_bundle"].is_object(),
                "Array columns/bundle missing",
            )?;
            let mut b = pick(n, &["port_ids", "frequency_hz", "reference_plane_ids"]);
            b["run_id"] = json!(p.run_id);
            b["column_count"] = json!(count);
            Ok(b)
        }
        "rfic60_standard_basis" => {
            equal_fields(v, e)?;
            protocol(
                v["scientific_validation_verified"] == false,
                "RFIC must remain unqualified",
            )?;
            let mut b = pick(
                v,
                &[
                    "candidate_id",
                    "geometry_revision",
                    "purpose",
                    "source_basis_id",
                    "frequencies_hz",
                ],
            );
            b["referenced_files"] = references(&v["files"], c, p)?;
            Ok(b)
        }
        "rfic60_modal_calibration" => {
            owner(
                v["design"] == e["design"]
                    && (v.get("numerical_profile").is_some() != e["numerical_profile"].is_null())
                    && v["numerical_profile"] == e["numerical_profile"],
                "Modal design/numerical profile differs",
            )?;
            let coherent = e["coherent_source"] == true;
            owner(
                v.get("coherent_source").is_some() == coherent
                    && (v["actual_simultaneous_source_exported"] == true) == coherent,
                "Coherent source differs",
            )?;
            protocol(
                v["scientific_validation_verified"] == false
                    && v["independent_calibration_verified"] == false,
                "Modal record must remain unqualified",
            )?;
            Ok(
                json!({"design":v["design"],"numerical_profile":v["numerical_profile"],"coherent_source":coherent,"referenced_files":references(&json!([v["npz"],v["touchstone"]]),c,p)?}),
            )
        }
        "rfic60_current_basis" | "rfic60_current_composite" => {
            equal_fields(v, e)?;
            protocol(
                v["scientific_validation_verified"] == false
                    && v["current_normalization_qualified"] == false,
                "Current record must remain unqualified",
            )?;
            let mut b = pick(v, &["candidate_id", "source_basis_id", "frequency_hz"]);
            b["referenced_files"] = references(&v["files"], c, p)?;
            Ok(b)
        }
        _ => Err(ApiError::new(
            ErrorCode::Unsupported,
            "Unknown mapping variant",
        )),
    }
}
fn bind_network(bytes: &[u8], c: &OutputContract, p: &ProductionPlan) -> Result<Value, ApiError> {
    let n = super::touchstone::parse(
        std::str::from_utf8(bytes).map_err(|e| ApiError::invalid(e.to_string()))?,
    )
    .map_err(|e| ApiError::new(ErrorCode::ProtocolMismatch, e))?;
    let e = &c.binding;
    let names = json!(n.port_names);
    let rosters = array(e, "port_rosters")?;
    protocol(n.port_count == 2, "Full complex two-port network required")?;
    owner(
        n.port_names_declared && rosters.contains(&names),
        "Network port/mode roster differs from source",
    )?;
    owner(
        rosters.contains(&p.observed_source_order),
        "Native source order differs from source",
    )?;
    let observed: Vec<_> = p
        .observed_source_order
        .as_array()
        .ok_or_else(|| ApiError::invalid("Observed source order required"))?
        .iter()
        .filter_map(Value::as_str)
        .map(|s| s.split(':').next())
        .collect();
    owner(
        observed
            == n.port_names
                .iter()
                .map(|s| s.split(':').next())
                .collect::<Vec<_>>(),
        "Native source order differs from network",
    )?;
    let wanted = array(e, "frequencies_hz")?;
    owner(
        n.frequencies_ghz.len() == wanted.len()
            && n.frequencies_ghz
                .iter()
                .zip(wanted)
                .all(|(a, b)| b.as_f64().is_some_and(|b| (*a * 1e9 - b).abs() <= 1e-9 * b)),
        "Network frequency roster differs from source",
    )?;
    protocol(
        n.gamma_pairs_per_m.len() == wanted.len()
            && n.port_impedance_pairs_ohm.len() == wanted.len(),
        "Native per-frequency medium rows missing",
    )?;
    Ok(
        json!({"source_kind":e["source_kind"],"reference_plane":e["reference_plane"],"port_count":n.port_count,"port_names":n.port_names,"native_source_order":p.observed_source_order,"frequencies_hz":e["frequencies_hz"],"reference_impedance_ohm":n.reference_impedance_ohm,"format":n.format}),
    )
}
fn parse_mapping(bytes: &[u8]) -> Result<Value, ApiError> {
    protocol(
        bytes.len() <= MAX_RECORD,
        "Production mapping exceeds 16 MiB",
    )?;
    serde_yaml_ng::from_slice(bytes)
        .map_err(|e| ApiError::new(ErrorCode::ProtocolMismatch, e.to_string()))
}
pub fn bind(p: &ProductionPlan, source: &Value) -> Result<Map<String, Value>, ApiError> {
    let mut selected = Map::new();
    // Every exported file remains verified, including auxiliary files and mapping references.
    for record in p.exported.values() {
        record.read()?;
    }
    for (role, record) in &p.designated {
        let raw = record.read()?;
        let output = if role == "production_complex_rf" {
            let v = parse_mapping(&raw)?;
            let request = &source["metadata"]["canonical_design"]["request"];
            protocol(
                v["schema"] == "metaclaw.hfss-antenna-complex-rf/1",
                "Antenna RF schema differs",
            )?;
            owner(
                request["scene"].is_object()
                    && v["scene"] == request["scene"]
                    && v["candidate"] == request["candidate"]
                    && v["frequencies_hz"] == request["scene"]["frequencies_hz"],
                "Antenna RF scene/candidate/frequency differs",
            )?;
            v
        } else {
            let c = p
                .contract
                .as_ref()
                .ok_or_else(|| ApiError::invalid("Contract unavailable"))?;
            let binding = if c.payload_kind.as_deref() == Some("touchstone") {
                bind_network(&raw, c, p)?
            } else {
                let v = parse_mapping(&raw)?;
                protocol(
                    c.payload_schemas.iter().any(|s| v["schema"] == s.as_str()),
                    "Production payload schema differs",
                )?;
                bind_mapping(&v, c, p)?
            };
            json!({"schema":"metaclaw.hfss.designated-output/1","role":role,"variant":c.variant,"output_contract":CONTRACT,"payload_kind":c.payload_kind,"path":record.path,"sha256":record.sha256,"size":record.size,"binding":binding,"scientific_qualified":false})
        };
        selected.insert(role.clone(), output);
    }
    Ok(selected)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RetainedRequest {
    pub run_root: PathBuf,
    pub run_id: String,
}

/// Mirrors the original native report classification. `host_accepted` must
/// come from the upstream process-owner gate, never a result-file flag.
pub fn classify_execution(report: &Value, host_accepted: bool) -> Result<Value, ApiError> {
    protocol(report.is_object(), "Native report mapping required")?;
    let extraction = report["retained_solution_export_only"] == true
        || report["antenna_retained_solution_export_only"] == true;
    let claimed = report["solver_execution_verified"] == true;
    let mut auxiliary = vec![];
    let mut calls = 0u64;
    for (request_key, key, count_key, work) in [
        (
            "trace_rank_diagnostic",
            "auxiliary_trace_rank",
            "auxiliary_analyze_calls",
            "fresh_auxiliary_solve",
        ),
        (
            "mesh_only_diagnostic",
            "mesh_only_diagnostic",
            "analyze_calls",
            "native_mesh_generation",
        ),
        (
            "algebraic_diagnostic",
            "algebraic_diagnostic",
            "auxiliary_analyze_calls",
            "fresh_auxiliary_solve",
        ),
        (
            "adaptive_continuation",
            "adaptive_continuation",
            "auxiliary_analyze_calls",
            "fresh_auxiliary_solve",
        ),
    ] {
        if let Some(v) = report.get(key) {
            let n = v[count_key].as_u64().ok_or_else(|| {
                ApiError::new(
                    ErrorCode::ProtocolMismatch,
                    "Auxiliary native record lacks nonnegative Analyze count",
                )
            })?;
            calls = calls
                .checked_add(n)
                .ok_or_else(|| ApiError::invalid("Analyze count overflow"))?;
            let meshes = if work == "native_mesh_generation" {
                v["cases"].as_array().map_or(0, |rows| {
                    rows.iter()
                        .filter(|r| r.get("generate_mesh").is_some())
                        .count()
                })
            } else {
                0
            };
            auxiliary.push(json!({"diagnostic":request_key,"native_record":key,"declared_work":work,"status":v["status"],"analyze_calls":n,"fresh_auxiliary_solve_performed":n>0,"native_mesh_generations":meshes,"production_output":false,"timing_eligible":false}));
        }
    }
    let primary = report["setups"].as_array().is_some_and(|rows| {
        rows.iter().any(|v| {
            v["analyze_setup_returned_true"] == true
                || v["resource_solve"]["native_analyze_completed"] == true
        })
    });
    let original = if extraction {
        report["construction"]["original_native_run_id"]
            .as_str()
            .filter(|s| !s.is_empty())
    } else {
        None
    };
    Ok(json!({"schema":"metaclaw.hfss.execution-classification/1",
        "execution_kind":if extraction{"extraction_only"}else{"fresh_solve"},
        "fresh_solve_performed":host_accepted&&claimed&&!extraction,"solver_execution_verified":host_accepted&&claimed&&!extraction,
        "retained_solution_export_verified":host_accepted&&extraction&&report["success"]==true&&(report["retained_solution_export_verified"]==true||claimed),
        "original_solve_id":original,"native_flag_contradiction":if extraction&&claimed{Some("Native report claims solver_execution_verified for a retained-solution export; it is classified extraction-only and not promoted to a fresh solve")}else{None},
        "auxiliary_native_work":auxiliary,"auxiliary_fresh_analyze_calls":calls,"primary_analyze_observed":primary,
        "execution_ownership":if !extraction{"fresh_solve"}else if calls>0{"extraction_with_auxiliary_fresh_solve"}else{"extraction_only"}}))
}
impl RetainedRequest {
    pub fn read(&self) -> Result<Value, ApiError> {
        protocol(
            self.run_root.is_absolute() && crate::protocol::is_identifier(&self.run_id),
            "Absolute run root and original run ID required",
        )?;
        let root = canonical_file(&self.run_root)?;
        let load = |relative: &str| -> Result<Value, ApiError> {
            let path = canonical_file(&root.join(relative))?;
            owner(path.starts_with(&root), "Retained record escapes run root")?;
            let mut bytes = vec![];
            fs::File::open(path)?
                .take((MAX_RECORD + 1) as u64)
                .read_to_end(&mut bytes)?;
            parse_mapping(&bytes)
        };
        let sources = [
            "runtime/hfss/simir_input.yaml",
            "bound-runtime/hfss/simir_input.yaml",
        ]
        .into_iter()
        .filter(|p| root.join(p).exists())
        .collect::<Vec<_>>();
        protocol(
            sources.len() == 1,
            "Exactly one supported frozen runtime source layout required",
        )?;
        let source = load(sources[0])?;
        let report = load("evidence/hfss-run-report.yaml")?;
        let manifest = load("evidence/hfss-output-manifest.yaml")?;
        let p = plan(&source, &report, &manifest, &root, &self.run_id)?;
        let selected = bind(&p, &source)?;
        let classification = classify_execution(&report, false)?;
        Ok(
            json!({"schema":"metaclaw.hfss.retained-production-selection/1","run_id":self.run_id,
            "run_root":root,"selection":p.receipt(&selected),"selected_payloads":selected,
            "source":source,"report":report,"manifest":manifest,"historical_report_classification_without_host_admission":classification,
            "execution_kind":"saved_artifact_readback","fresh_solve":false,"native_calls":0,"python_calls":0,
            "upstream_process_owner_independently_verified":false,"scientific_qualification":false,
            "binding_scope":"Frozen source/output role, run, manifest, source-order and actual byte consistency; upstream process ownership remains the caller's separate gate"}),
        )
    }
}
