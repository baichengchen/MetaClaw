//! Python-free v242 native operations with separately authorized fresh solving.
//!
//! The existing Python client remains separate. This module implements strict
//! preparation inputs and the vendor protobuf wire subset; the native worker
//! binary owns Windows process handles and the explicit close lifecycle.
pub mod analysis;
pub mod canonical_design;
pub mod canonical_outputs;
pub mod client;
pub mod coordinator;
pub mod design_builder;
pub mod design_trace;
pub mod design_yaml;
pub mod extract;
pub mod far_field;
pub mod fresh;
pub mod fresh_resources;
pub mod generic_geometry;
pub mod generic_scene;
pub mod grid_fields;
pub mod managed_host;
pub mod materials;
pub mod network;
pub mod network_export;
pub mod patch;
pub mod power;
pub mod power_bundle;
pub mod power_extract;
pub mod power_faces;
pub mod power_replay;
pub mod quantity;
pub mod radiation;
pub mod resident_state;
pub mod resource_config;
pub mod resource_control;
pub mod resource_journal;
pub mod resources;
pub mod retained;
pub mod reuse;
pub mod rfic_geometry;
pub mod rfic_native;
pub mod rfic_sources;
pub mod saved_caller;
pub mod saved_outputs;
pub mod scene;
pub mod scripting;
pub mod selection;
pub mod session;
pub mod simir_far_field;
pub mod simir_grid;
pub mod simir_network;
pub mod touchstone;
pub mod unit_cell_retained;
pub mod unit_sources;
pub mod unitcell;
pub mod wire;

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

pub const AEDT: &str = "C:/Program Files/AnsysEM/v242/Win64/ansysedt.exe";
pub const LICENSE_CLIENT: &str =
    "C:/Program Files/ANSYS Inc/v242/licensingclient/winx64/ansysli_util.exe";
pub const PREPARATION_SCHEMA: &str = "metaclaw.hfss.rust-native-preparation/1";
/// Installed PyAEDT 1.0.1 maps requested DrivenModal to Modal and then this
/// v242 solution identifier. Legacy InsertDesign("DrivenModal") may silently
/// create HFSS Hybrid Modal Network; new constructors must never use it.
pub const V242_MODAL_SOLUTION: &str = "HFSS Modal Network";

pub fn require_constructed_modal(actual: &str) -> Result<(), String> {
    if actual != V242_MODAL_SOLUTION {
        return Err(format!(
            "Constructed solution type must be {V242_MODAL_SOLUTION}; got {actual}"
        ));
    }
    Ok(())
}

pub async fn read_constructed_modal(
    c: &mut scripting::Client,
    design: &wire::Service,
) -> Result<String, String> {
    let value: wire::Text = c
        .call(design, wire::Method::GetSolutionType, wire::Empty {})
        .await?;
    require_constructed_modal(&value.value)?;
    Ok(value.value)
}

#[derive(Debug, Clone, Serialize)]
#[serde(untagged)]
pub enum Request {
    Build(Preparation),
    Inspect(Box<retained::Inspection>),
    Patch(Box<patch::Preparation>),
    Extract(Box<extract::Request>),
    Materials(Box<materials::Preparation>),
    Scene(Box<scene::Preparation>),
    GenericModel(Box<generic_scene::Preparation>),
    RficProjection(Box<rfic_geometry::Projection>),
    Rfic(Box<rfic_native::Preparation>),
    Fresh(Box<fresh::Request>),
}
// Several capabilities intentionally wrap the same canonical SimIR fields.
// Deserialization must select the declared schema, not the first shape that
// happens to fit an untagged enum.
impl<'de> Deserialize<'de> for Request {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let v = serde_json::Value::deserialize(d)?;
        let schema = v["schema"]
            .as_str()
            .ok_or_else(|| serde::de::Error::custom("Native request schema absent"))?;
        let result = match schema {
            PREPARATION_SCHEMA => serde_json::from_value(v).map(Self::Build),
            retained::SCHEMA => serde_json::from_value(v).map(Self::Inspect),
            patch::SCHEMA => serde_json::from_value(v).map(Self::Patch),
            extract::SCHEMA
            | extract::NETWORK_SCHEMA
            | extract::GRID_SCHEMA
            | extract::POWER_SCHEMA
            | extract::CANONICAL_SCHEMA
            | extract::FAR_FIELD_SCHEMA => serde_json::from_value(v).map(Self::Extract),
            materials::SCHEMA => serde_json::from_value(v).map(Self::Materials),
            scene::SCHEMA => serde_json::from_value(v).map(Self::Scene),
            generic_scene::SCHEMA => serde_json::from_value(v).map(Self::GenericModel),
            rfic_native::SCHEMA => serde_json::from_value(v).map(Self::Rfic),
            fresh::SCHEMA => serde_json::from_value(v).map(Self::Fresh),
            rfic_geometry::PAYLOAD_SCHEMA => serde_json::from_value(v).map(Self::RficProjection),
            _ => {
                return Err(serde::de::Error::custom(
                    "Unsupported native request schema",
                ));
            }
        };
        result.map_err(serde::de::Error::custom)
    }
}
impl Request {
    pub fn validate(&self) -> Result<(), String> {
        match self {
            Self::Build(p) => p.validate(),
            Self::Inspect(p) => p.validate(),
            Self::Patch(p) => p.validate(),
            Self::Extract(p) => p.validate(),
            Self::Materials(p) => p.validate(),
            Self::Scene(p) => p.validate(),
            Self::GenericModel(p) => p.validate(),
            Self::RficProjection(p) => p.validate(),
            Self::Rfic(p) => p.validate(),
            Self::Fresh(p) => p.validate(),
        }
    }
    pub fn root(&self) -> &Path {
        match self {
            Self::Build(p) => &p.run_root,
            Self::Inspect(p) => &p.run_root,
            Self::Patch(p) => &p.run_root,
            Self::Extract(p) => &p.inspection.run_root,
            Self::Materials(p) => &p.run_root,
            Self::Scene(p) => &p.run_root,
            Self::GenericModel(p) => &p.run_root,
            Self::RficProjection(p) => &p.run_root,
            Self::Rfic(p) => &p.run_root,
            Self::Fresh(p) => p.root(),
        }
    }
    pub fn saved_inspection(&self) -> Option<&retained::Inspection> {
        match self {
            Self::Inspect(p) => Some(p),
            Self::Extract(p) => Some(&p.inspection),
            _ => None,
        }
    }
    pub fn prepared_project(&self) -> Option<PathBuf> {
        match self {
            Self::Build(p) => Some(p.project_path()),
            Self::Patch(p) => Some(p.project_path()),
            Self::Materials(p) => Some(p.model().project_path()),
            Self::Scene(p) => Some(p.project_path()),
            Self::GenericModel(p) => Some(p.project_path()),
            Self::Rfic(p) => Some(p.project_path()),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct BoxSpec {
    pub name: String,
    pub origin_m: [f64; 3],
    pub size_m: [f64; 3],
    /// Explicit built-in material, never inferred from geometry.
    pub material: String,
    pub solve_inside: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Preparation {
    pub schema: String,
    pub run_root: PathBuf,
    pub project_name: String,
    pub design_name: String,
    pub solution_type: String,
    pub objects: Vec<BoxSpec>,
}

fn name(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 48
        && s.as_bytes()[0].is_ascii_alphabetic()
        && s.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
}

impl Preparation {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema != PREPARATION_SCHEMA {
            return Err("Unsupported native preparation schema".into());
        }
        if !self.run_root.is_absolute() || !name(&self.project_name) || !name(&self.design_name) {
            return Err("Absolute new run root and bounded native names required".into());
        }
        if self.run_root.components().any(|c| {
            matches!(
                c,
                std::path::Component::ParentDir | std::path::Component::CurDir
            )
        }) || self
            .run_root
            .to_string_lossy()
            .split(['/', '\\'])
            .any(|c| matches!(c, "." | ".."))
        {
            return Err("Traversal components in native run root refused".into());
        }
        if self.solution_type != "DrivenModal" {
            return Err("Only explicit DrivenModal preparation is implemented".into());
        }
        if self.objects.is_empty() || self.objects.len() > 32 {
            return Err("Native preparation requires 1..32 explicit boxes".into());
        }
        let mut names = std::collections::BTreeSet::new();
        for object in &self.objects {
            if !name(&object.name) || !names.insert(&object.name) {
                return Err("Object names must be unique bounded native identifiers".into());
            }
            if !object
                .origin_m
                .iter()
                .all(|x| x.is_finite() && x.abs() <= 1.)
                || !object
                    .size_m
                    .iter()
                    .all(|x| x.is_finite() && *x > 0. && *x <= 1.)
            {
                return Err("Finite SI origins and positive bounded dimensions required".into());
            }
            if !matches!(object.material.as_str(), "vacuum" | "copper") {
                return Err("Only explicitly selected built-in vacuum/copper preparation is implemented; custom materials are not substituted".into());
            }
        }
        let projected = self.run_root.join(format!(
            "{}.aedtresults/{}.results/DV16_S15_V99_F99/matrixReordering_1x1_CotreeOff_Full.datx",
            self.project_name, self.design_name
        ));
        if projected
            .as_os_str()
            .to_string_lossy()
            .encode_utf16()
            .count()
            > 240
        {
            return Err("Projected native result path exceeds 240 UTF-16 units".into());
        }
        reject_links(&self.run_root)?;
        Ok(())
    }

    pub fn project_path(&self) -> PathBuf {
        self.run_root.join(format!("{}.aedt", self.project_name))
    }
}

/// Check existing ancestors without following a link or junction. A trusted
/// exclusive run owner is still required to prevent concurrent path mutation.
pub fn reject_links(path: &Path) -> Result<(), String> {
    for ancestor in path.ancestors() {
        match std::fs::symlink_metadata(ancestor) {
            Ok(metadata) => {
                if metadata.file_type().is_symlink() {
                    return Err("Linked run path refused".into());
                }
                #[cfg(windows)]
                {
                    use std::os::windows::fs::MetadataExt;
                    if metadata.file_attributes() & 0x400 != 0 {
                        return Err("Reparse run path refused".into());
                    }
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
            Err(e) => return Err(e.to_string()),
        }
    }
    Ok(())
}
