//! Source-profile projection of existing RFIC family hooks. This does not lower
//! geometry, reconstruct the canonical design, assign native sources or solve.
//! In particular, current amplitude is never interpreted as incident watts.
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

pub const SCHEMA: &str = "metaclaw.hfss.rfic-source-plan/1";
const CURRENT: &str = "floating_contact_current_v1";
const COMPOSITE: &str = "composite_original_coherent_v1";
const CALIBRATION: &str = "analytic_modal_sheet_discrimination_v1";

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub simir: Value,
    /// Optional coherent RMS power waves for ordinary RFIC modal ports only.
    /// Calibration and impressed-current profiles have distinct source rules.
    #[serde(default)]
    pub incident_waves: Option<Vec<[f64; 2]>>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Plan {
    pub schema: String,
    pub family: String,
    pub profile: String,
    pub required_solution_type: String,
    pub native_source_order: Vec<String>,
    pub canonical_port_order: Vec<String>,
    pub expected_registry: Vec<String>,
    pub native_solved_rhs_count: Option<usize>,
    pub normalization: Value,
    pub source_settings: Value,
    pub full_geometry_admitted: bool,
    pub native_execution_verified: bool,
    pub scientific_qualification: bool,
}
fn array(v: &Value) -> Result<&Vec<Value>, String> {
    v.as_array().ok_or("Required source array absent".into())
}
fn name(v: &Value, modal: bool) -> Result<String, String> {
    let s = v.as_str().ok_or("Required source name absent")?;
    let valid = !s.is_empty()
        && s.len() <= 128
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || (modal && b == b':'));
    if !valid {
        return Err("Invalid explicit RFIC source name".into());
    }
    Ok(s.into())
}
fn unique(v: &[String]) -> Result<(), String> {
    if v.is_empty() || v.len() > 32 || v.iter().collect::<BTreeSet<_>>().len() != v.len() {
        return Err("One to 32 distinct RFIC sources required".into());
    }
    Ok(())
}
impl Request {
    pub fn plan(&self) -> Result<Plan, String> {
        let s = &self.simir;
        if s["schema"] != json!({"name":"metaclaw.simir","version":"0.1"}) {
            return Err("Canonical SimIR schema required for RFIC source projection".into());
        }
        let family = s["metadata"]["canonical_design"]["kind"]
            .as_str()
            .ok_or("Canonical RFIC family absent")?;
        if !matches!(family, "rfic60" | "rfic_array") {
            return Err("Only canonical RFIC source profiles admitted".into());
        }
        let excitations = array(&s["excitations"])?;
        let ids = excitations
            .iter()
            .map(|e| name(&e["id"], false))
            .collect::<Result<Vec<_>, _>>()?;
        unique(&ids)?;
        let hints = &s["studies"][0]["solver_hints"]["hfss_solution_type"];
        if hints != "modal" && !(family == "rfic_array" && hints.is_null()) {
            return Err("RFIC source projection requires explicit modal solution hint".into());
        }
        let meta = &s["metadata"]["rfic60"];
        let profile = meta["physics_profile"].as_str().unwrap_or("");
        if !meta["physics_profile"].is_null() && !matches!(profile, CURRENT | CALIBRATION) {
            return Err("Unknown RFIC physics profile".into());
        }
        let mut plan = Plan {
            schema: SCHEMA.into(),
            family: family.into(),
            profile: String::new(),
            required_solution_type: super::V242_MODAL_SOLUTION.into(),
            native_source_order: vec![],
            canonical_port_order: vec![],
            expected_registry: vec![],
            native_solved_rhs_count: None,
            normalization: Value::Null,
            source_settings: Value::Null,
            full_geometry_admitted: false,
            native_execution_verified: false,
            scientific_qualification: false,
        };
        if family == "rfic60" && profile == CURRENT {
            if self.incident_waves.is_some() {
                return Err("Impressed current cannot use modal power-wave normalization".into());
            }
            let mode = meta["excitation_mode"].as_str();
            if !meta["excitation_mode"].is_null() && mode != Some(COMPOSITE) {
                return Err("Unknown impressed-current excitation mode".into());
            }
            plan.profile = if mode.is_some() { COMPOSITE } else { CURRENT }.into();
            plan.native_source_order = ids.clone();
            plan.canonical_port_order = ids.clone();
            plan.native_solved_rhs_count = mode.map(|_| 1);
            let mut settings = Vec::new();
            for e in excitations {
                if e["kind"] != "custom"
                    || e["waveform"]["schema"] != "metaclaw.hfss-rectangular-current-sheet/1"
                {
                    return Err(
                        "Impressed-current profile requires explicit rectangular current sources"
                            .into(),
                    );
                }
                let amp = e["waveform"]["native_current_A"]
                    .as_f64()
                    .filter(|x| x.is_finite() && *x >= 0.)
                    .ok_or("Finite nonnegative native current amplitude required")?;
                let phase = e["waveform"]["native_phase_deg"]
                    .as_f64()
                    .filter(|x| x.is_finite())
                    .ok_or("Finite native current phase required")?;
                settings.push(
                    json!({"source":e["id"],"native_current_A":amp,"native_phase_deg":phase}),
                );
            }
            plan.source_settings = json!(settings);
            if mode.is_some() {
                if ids != ["P1", "P2"]
                    || plan.source_settings
                        != json!([
                            {"source":"P1","native_current_A":1.,"native_phase_deg":0.},
                            {"source":"P2","native_current_A":1.,"native_phase_deg":60.}
                        ])
                {
                    return Err(
                        "Composite requires the original fixed P1/P2 peak-current vector".into(),
                    );
                }
                plan.required_solution_type = "HFSS Modal Composite".into();
            }
            plan.normalization = json!({"native_current_convention":"peak_gap_current_A","include_port_post_processing":false,"independent_absolute_normalization_qualified":false,"modal_power_wave_conversion_performed":false});
            if mode.is_some() {
                plan.normalization["post_solve_source_edits_permitted"] = json!(false);
            }
            plan.expected_registry = ids
                .iter()
                .flat_map(|id| [id.clone(), "Current".into()])
                .collect();
        } else if family == "rfic60" && profile == CALIBRATION {
            if self.incident_waves.is_some() {
                return Err(
                    "Calibration uses its frozen source columns, not arbitrary coherent waves"
                        .into(),
                );
            }
            let model = &meta["modal_calibration"];
            let order = array(&model["source_order"])?
                .iter()
                .map(|v| name(v, true))
                .collect::<Result<Vec<_>, _>>()?;
            unique(&order)?;
            let mut expected = vec!["L:1", "L:2", "R:1", "R:2"];
            if ids.iter().any(|id| id == "P") {
                expected.push("P:1");
            }
            if order != expected {
                return Err(
                    "Calibration requires the original two modes per wave port and optional P:1"
                        .into(),
                );
            }
            let bases: BTreeSet<_> = order
                .iter()
                .map(|p| p.split(':').next().unwrap_or(""))
                .collect();
            if bases != ids.iter().map(String::as_str).collect() {
                return Err("Calibration source modes differ from physical excitation IDs".into());
            }
            for e in excitations {
                if e["id"] == "P" {
                    if e["kind"] != "lumped_port" {
                        return Err("Calibration P must remain a lumped port".into());
                    }
                } else if e["kind"] != "wave_port" || e["waveform"]["modes"] != 2 {
                    return Err("Calibration L/R must preserve two wave-port modes".into());
                }
            }
            plan.profile = CALIBRATION.into();
            plan.native_source_order = order.clone();
            plan.canonical_port_order = order.clone();
            plan.expected_registry = order
                .iter()
                .flat_map(|p| {
                    [
                        p.clone(),
                        if p == "P:1" {
                            "Lumped Port"
                        } else {
                            "Wave Port"
                        }
                        .into(),
                    ]
                })
                .collect();
            plan.source_settings = model["source_columns"].clone();
            if array(&plan.source_settings)?.len() != order.len() {
                return Err("Calibration source columns absent".into());
            }
            for (i, col) in array(&plan.source_settings)?.iter().enumerate() {
                if col["id"] != order[i] {
                    return Err("Calibration column identity differs".into());
                }
                for (key, sign) in [
                    ("native_incident_power_W", 1.),
                    ("native_phase_deg", 0.),
                    ("canonical_incident_rms_sqrtW", -1.),
                ] {
                    let expected: Vec<_> = (0..order.len())
                        .map(|j| if i == j { sign } else { 0. })
                        .collect();
                    if col[key] != json!(expected) {
                        return Err(
                            "Frozen calibration source-column amplitude or sign differs".into()
                        );
                    }
                }
            }
            plan.normalization = json!({"native_power_unit":"W","native_phase_unit":"deg","canonical_to_native_sign":"preserved explicit negative canonical unit-wave columns","postprocessing_admission":"required from native calibration extraction contract","independent_absolute_normalization_qualified":false});
        } else {
            if family == "rfic_array" && !meta.is_null() {
                return Err("RFIC array cannot carry a competing rfic60 profile".into());
            }
            if excitations.iter().any(|e| e["kind"] != "lumped_port") {
                return Err("Ordinary RFIC sources must be lumped ports".into());
            }
            plan.profile = if family == "rfic_array" {
                "array_unit_incident_basis"
            } else {
                "rms_incident_power_waves"
            }
            .into();
            plan.native_source_order = ids.iter().map(|id| format!("{id}:1")).collect();
            plan.expected_registry = plan
                .native_source_order
                .iter()
                .flat_map(|id| [id.clone(), "Lumped Port".into()])
                .collect();
            if family == "rfic_array" {
                if self.incident_waves.is_some() {
                    return Err("Array basis export requires explicit unit-source columns".into());
                }
                plan.canonical_port_order = ids.clone();
                plan.source_settings=json!(ids.iter().enumerate().map(|(i,id)|json!({"source":id,"powers_w":(0..ids.len()).map(|j|if i==j{1.}else{0.}).collect::<Vec<_>>(),"phases_deg":vec![0.;ids.len()]})).collect::<Vec<_>>());
                plan.normalization = json!({"native_power_unit":"W","basis_incident_power_w":1.,"all_other_sources_zero":true,"include_port_post_processing":false,"field_convention":"peak_exp_positive_jwt_radius_phase_removed","independent_absolute_normalization_qualified":false});
            } else {
                plan.canonical_port_order = array(&meta["canonical_scene"]["ports"])?
                    .iter()
                    .map(|v| name(&v["id"], false))
                    .collect::<Result<Vec<_>, _>>()?;
                unique(&plan.canonical_port_order)?;
                let manifest = array(&meta["port_manifest"])?;
                if manifest.len() != ids.len() || plan.canonical_port_order.len() != ids.len() {
                    return Err("Canonical/native RFIC port counts differ".into());
                }
                for (i, p) in manifest.iter().enumerate() {
                    if p["native_excitation"] != ids[i]
                        || p["canonical_port_id"] != plan.canonical_port_order[i]
                    {
                        return Err("Canonical/native source map differs".into());
                    }
                }
                plan.source_settings = if let Some(waves) = &self.incident_waves {
                    modal_settings(&ids, waves)?
                } else {
                    Value::Null
                };
                plan.normalization = json!({"source_convention":"rms_incident_power_waves","native_power_unit":"W","native_phase_unit":"deg","include_port_post_processing":true,"use_incident_voltage":false,"independent_absolute_normalization_qualified":false});
            }
        }
        Ok(plan)
    }
}

fn modal_settings(ids: &[String], waves: &[[f64; 2]]) -> Result<Value, String> {
    if waves.len() != ids.len() {
        return Err("One coherent wave per physical port required".into());
    }
    let mut rows = Vec::new();
    for (id, [re, im]) in ids.iter().zip(waves) {
        let power = re * re + im * im;
        if !re.is_finite() || !im.is_finite() || !power.is_finite() {
            return Err("Incident-wave power overflow/nonfinite".into());
        }
        let phase = if power == 0. {
            0.
        } else {
            im.atan2(*re).to_degrees()
        };
        rows.push(json!({"native_source":format!("{id}:1"),"power_w":power,"phase_deg":phase}));
    }
    Ok(json!(rows))
}
impl Plan {
    /// Shared pure check for the actual native BoundarySetup.GetExcitations
    /// roster. Calling it with a fixture is not a native observation.
    pub fn bind_registry(&self, registry: &[String]) -> Result<Value, String> {
        if registry.len() != self.expected_registry.len() || !registry.len().is_multiple_of(2) {
            return Err("Complete RFIC source registry required".into());
        }
        fn map(v: &[String]) -> BTreeMap<&str, &str> {
            v.as_chunks::<2>()
                .0
                .iter()
                .map(|r| (r[0].as_str(), r[1].as_str()))
                .collect()
        }
        let actual = map(registry);
        let expected = map(&self.expected_registry);
        if actual.len() * 2 != registry.len() || actual != expected {
            return Err("RFIC source names/modes/types differ".into());
        }
        let mut result = json!({"native_source_order":self.native_source_order,"canonical_port_order":self.canonical_port_order,"native_excitation_registry":registry});
        if let Some(rhs) = self.native_solved_rhs_count {
            result["native_solved_rhs_count"] = json!(rhs);
        }
        Ok(result)
    }
}
