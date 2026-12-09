//! Named physical inputs and independent demo ownership. No saved solver result is
//! bundled or imported implicitly. Browser keys are exact, never prefix matched.
pub mod storage;
pub mod portable;
use crate::{
    model::{Result, Workspace, same_data},
    properties::Drafts,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;

pub const STORAGE_KEY: &str = "metaclaw.rust-studio.antenna-presets.v1";
pub const CUSTOM: &str = "custom";
pub const METAMATERIAL: &str = "metamaterial-antenna";
pub const METARAYBAN: &str = "metarayban";
const MAX_SESSION: usize = 4 * 1024 * 1024;

pub fn named(id: &str) -> bool {
    [METAMATERIAL, METARAYBAN].contains(&id)
}
pub fn label(id: &str) -> &'static str {
    match id {
        METAMATERIAL => "Metamaterial",
        METARAYBAN => "MetaRayBan",
        _ => "Custom / runtime profiles",
    }
}
pub fn seed(id: &str) -> Result<Workspace> {
    let raw = match id {
        METAMATERIAL => include_str!("metamaterial.json"),
        METARAYBAN => include_str!("metarayban.json"),
        _ => return Err("Unknown named antenna preset".into()),
    };
    let scene = serde_json::from_str(raw).map_err(|e| format!("Preset input: {e}"))?;
    let w = Workspace {
        scene,
        selected: Some("P1".into()),
        ..Workspace::default()
    };
    w.request()?;
    Ok(w)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Slot {
    pub workspace: Workspace,
    pub drafts: Drafts,
    pub document: String,
    pub section: String,
    pub generation: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub discovery: Option<crate::discovery_state::Saved>,
}
impl Slot {
    pub fn from_workspace(workspace: Workspace) -> Self {
        let section = crate::properties::selected_section(&workspace).into();
        let document = crate::view::pretty(&workspace.scene);
        Self {
            workspace,
            drafts: Drafts::new(),
            document,
            section,
            generation: 0,
            discovery: None,
        }
    }
    fn validate(&self) -> Result<()> {
        Workspace::restore(&self.workspace.persist()?)?;
        if let Some(saved) = &self.discovery { saved.validate(self.generation)?; }
        if self.document.len() > crate::model::MAX_DOCUMENT
            || self.drafts.len() > 4096
            || self.drafts.values().any(|draft| {
                draft.len() > 128 || draft.iter().any(|(k, v)| k.len() > 256 || v.len() > 32768)
            })
            || ![
                "conductors",
                "dielectrics",
                "materials",
                "ports",
                "excitations",
                "boundary",
                "mesh",
                "setup",
                "frequencies",
            ]
            .contains(&self.section.as_str())
        {
            return Err("Saved preset property drafts exceed their supported bounds".into());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Session {
    pub schema: String,
    pub selected: String,
    pub slots: BTreeMap<String, Slot>,
}
impl Default for Session {
    fn default() -> Self {
        Self {
            schema: "metaclaw.rust-antenna-presets/1".into(),
            selected: CUSTOM.into(),
            slots: BTreeMap::new(),
        }
    }
}
impl Session {
    pub fn restore(raw: &str) -> Result<Self> {
        if raw.len() > MAX_SESSION {
            return Err("Named preset save exceeds 4 MiB; original data retained".into());
        }
        let s: Self =
            serde_json::from_str(raw).map_err(|e| format!("Invalid named preset save: {e}"))?;
        if s.schema != "metaclaw.rust-antenna-presets/1"
            || (!named(&s.selected) && s.selected != CUSTOM)
            || s.slots.keys().any(|k| !named(k))
            || (named(&s.selected) && !s.slots.contains_key(&s.selected))
        {
            return Err(
                "Named preset identity differs; custom work cannot occupy a demo slot".into(),
            );
        }
        for (id, slot) in &s.slots {
            if slot.discovery.is_some() && id != METAMATERIAL {return Err("Discovery owner cannot occupy another preset slot".into());}
            slot.validate()?;
        }
        Ok(s)
    }
    pub fn persist(&self) -> Result<String> {
        let raw = serde_json::to_string(self).map_err(|e| e.to_string())?;
        if raw.len() > MAX_SESSION {
            return Err(
                "Named preset save exceeds 4 MiB; export the workspace to retain it".into(),
            );
        }
        Ok(raw)
    }
    pub fn select(&mut self, id: &str) -> Result<()> {
        if id != CUSTOM && !named(id) {
            return Err("Unknown antenna preset; selection retained".into());
        }
        if named(id) && !self.slots.contains_key(id) {
            self.slots
                .insert(id.into(), Slot::from_workspace(seed(id)?));
        }
        self.selected = id.into();
        Ok(())
    }
    /// Idempotent for an already clean demo. Raw runtime evidence is never touched.
    pub fn reset(&mut self, id: &str) -> Result<bool> {
        if !named(id) {
            return Err(
                "Reset is restricted to the two named demos; custom work is preserved".into(),
            );
        }
        let mut fresh = Slot::from_workspace(seed(id)?);
        if let Some(old) = self.slots.get(id) {
            old.workspace.editable()?;
            if old.discovery.as_ref().is_some_and(|d|d.active()) {return Err("Reconcile or stop the owned discovery before resetting this preset".into());}
            // Pane selection is independent from the physical preset and survives reset.
            fresh.workspace.pane = old.workspace.pane.clone();
            fresh.generation = old.generation;
            if same_data(
                &serde_json::to_value(old).map_err(|e| e.to_string())?,
                &serde_json::to_value(&fresh).map_err(|e| e.to_string())?,
            ) {
                return Ok(false);
            }
            fresh.generation = old
                .generation
                .checked_add(1)
                .ok_or("Preset generation exhausted")?;
        }
        self.slots.insert(id.into(), fresh);
        Ok(true)
    }
    pub fn owner(&self) -> Result<(String, u64)> {
        let generation = if self.selected == CUSTOM {
            0
        } else {
            self.slots
                .get(&self.selected)
                .ok_or("Preset owner absent")?
                .generation
        };
        Ok((self.selected.clone(), generation))
    }
    pub fn check_owner(&self, owner: &(String, u64)) -> Result<()> {
        if self.owner()? != *owner {
            return Err("Result belongs to a prior preset or reset generation".into());
        }
        Ok(())
    }
}

/// Change the material partition only. Existing geometry/material overrides are
/// not overwritten by a hidden recreation of the preset.
pub fn support(workspace: &mut Workspace, choice: &str) -> Result<()> {
    workspace.editable()?;
    if workspace.scene["provenance"]["preset"] != METAMATERIAL {
        return Err("PLA shell controls require the Metamaterial scene".into());
    }
    let (support, panels) = partition(choice)?;
    let mut next = workspace.scene.clone();
    let original = next["dielectrics"].as_array().ok_or("Dielectrics absent")?;
    if original.iter().enumerate().any(|(i, d)| {
        d["id"] != format!("dielectric-{i}")
            || d["material_id"] != if i == 0 { "fr4" } else { "pla" }
    }) {
        return Err("Shell topology was edited; use the existing solid property controls or explicitly reset this demo".into());
    }
    let old_support = &next["provenance"]["support"];
    let old_choice = if old_support["kind"] == "solid" {
        "solid".into()
    } else {
        old_support["wall_thickness_mm"].to_string()
    };
    let (_, old_panels) = partition(&old_choice)?;
    if original.len() != old_panels.len() + 1
        || old_panels.iter().enumerate().any(|(i, p)| {
            let expected: Vec<f64> = p.iter().map(|x| (x * 1e6_f64).round() / 1e9).collect();
            !same_data(&original[i + 1]["bounds_m"], &json!(expected))
        })
    {
        return Err("PLA solids were edited independently; use their property forms or explicitly reset before regenerating the shell".into());
    }
    let mut dielectrics = vec![original[0].clone()];
    for (i, panel) in panels.iter().enumerate() {
        let bounds: Vec<f64> = panel.iter().map(|x| (x * 1e6_f64).round() / 1e9).collect();
        dielectrics
            .push(json!({"id":format!("dielectric-{}",i+1),"material_id":"pla","bounds_m":bounds}));
    }
    next["dielectrics"] = json!(dielectrics);
    next["provenance"]["support"] = support;
    if same_data(&next, &workspace.scene) {
        return Ok(());
    }
    next["revision"] = json!(
        next["revision"]
            .as_u64()
            .ok_or("Revision absent")?
            .checked_add(1)
            .ok_or("Revision exhausted")?
    );
    workspace.replace_scene(next)
}

fn partition(choice: &str) -> Result<(Value, Vec<[f64; 6]>)> {
    Ok(if choice == "solid" {
        (
            json!({"kind":"solid"}),
            vec![[-2.5, 2.5, -2.5, 2.5, 0., 5.]],
        )
    } else {
        let t: f64 = choice
            .parse()
            .map_err(|_| "Choose solid or 0.5, 1, 1.5, 2 mm walls")?;
        if ![0.5, 1., 1.5, 2.].contains(&t) {
            return Err("Hollow PLA walls must be 0.5, 1, 1.5 or 2 mm".into());
        }
        let h = 2.5;
        let s = 5.;
        (
            json!({"kind":"hollow","wall_thickness_mm":t}),
            vec![
                [-h, -h + t, -h, h, 0., s],
                [h - t, h, -h, h, 0., s],
                [-h + t, h - t, -h, -h + t, 0., s],
                [-h + t, h - t, h - t, h, 0., s],
                [-h + t, h - t, -h + t, h - t, 0., t],
                [-h + t, h - t, -h + t, h - t, s - t, s],
            ],
        )
    })
}
