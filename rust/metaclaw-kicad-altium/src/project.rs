//! Altium project (.PrjPcb, INI text, CRLF, UTF-8 BOM) and the writer of the whole project folder.

use crate::common::{IdSource, Warning, WriteError, check_value};
use crate::pcb::Board;
use crate::pcb_write::write_pcb_ascii;
use crate::sch::{ComponentKind, Sheet};
use crate::sch_write::write_sch_ascii;
use serde::{Deserialize, Serialize};

/// The `[Design]` settings FORMAT_NOTES section 3 lists. Values as Altium writes them.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProjectSettings {
    /// Net identifier scope (`HierarchyMode`): see FORMAT_NOTES section 3 for the measured meaning of each value.
    pub hierarchy_mode: u8,
    pub allow_port_net_names: bool,
    pub allow_sheet_entry_net_names: bool,
    pub append_sheet_number_to_local_nets: bool,
    pub netlist_single_pin_nets: bool,
    pub power_port_names_take_priority: bool,
    pub channel_designator_format: String,
    pub channel_room_naming_style: u8,
    pub channel_room_level_separator: String,
    /// Per sheet, Altium's "Generate component class" and "Generate room" (`ClassGenCCAutoEnabled`,
    /// `ClassGenCCAutoRoomEnabled`). Off by default: with them on, Altium's Import Changes proposes one component
    /// class and one room per sheet instance (measured on the RX32 board-v2, 2026-11-15: "Add Component Classes
    /// (51)"), which a KiCad board does not have.
    #[serde(default)]
    pub sheet_component_classes: bool,
}

impl Default for ProjectSettings {
    fn default() -> Self {
        ProjectSettings {
            hierarchy_mode: 0,
            allow_port_net_names: false,
            allow_sheet_entry_net_names: true,
            append_sheet_number_to_local_nets: false,
            netlist_single_pin_nets: false,
            power_port_names_take_priority: false,
            channel_designator_format: "$Component_$RoomName".into(),
            channel_room_naming_style: 0,
            channel_room_level_separator: "_".into(),
            sheet_component_classes: false,
        }
    }
}

/// A project variant (`[ProjectVariant<k>]`): the parts it leaves unfitted. Measured in Altium Designer 24 (polish
/// probe, 2026-11-15): `Variation<k>=Designator=R5|UniqueId=\<id>|Kind=1|AlternatePart=` reads back through
/// `IProjectVariant.DM_Variations` with the designator and variation kind 1 (not fitted).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Variant {
    pub unique_id: String,
    pub description: String,
    /// Not-fitted parts: (designator, the component's unique-id path as the PCB link carries it, `\<id>`).
    pub not_fitted: Vec<(String, String)>,
}

/// A whole project: sheets (one .SchDoc each), at most one board.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Project {
    /// Project name: `<name>.PrjPcb`, `<name>.PcbDoc`.
    pub name: String,
    pub settings: ProjectSettings,
    pub sheets: Vec<Sheet>,
    #[serde(default)]
    pub board: Option<Board>,
    /// DocumentUniqueId of the board document.
    #[serde(default)]
    pub board_unique_id: String,
    /// Further `[Section] key=value` lines, written after the generated ones (for settings not modelled above).
    #[serde(default)]
    pub extra: Vec<(String, String, String)>,
    /// Project variants (`[ProjectVariant<k>]`). No `[Electrical Rules Check]` section is written: a hand-written
    /// one made Altium Designer 24 fail on opening the project ("Index was outside the bounds of the array", then
    /// runtime error 217) in every form tried on 2026-11-15 (one entry; Altium's own example section; with its
    /// connection matrix), so a project keeps Altium's default error levels.
    #[serde(default)]
    pub variants: Vec<Variant>,
}

impl Project {
    pub fn board_file(&self) -> String {
        format!("{}.PcbDoc", self.name)
    }
}

/// Files of a project: (relative path, bytes) and the warnings of every document.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ProjectOutput {
    pub files: Vec<(String, Vec<u8>)>,
    pub warnings: Vec<Warning>,
}

fn flag(b: bool) -> &'static str {
    if b { "1" } else { "0" }
}

fn check_name(object: &str, v: &str) -> Result<(), WriteError> {
    check_value(object, "name", v)?;
    if v.is_empty() || v.contains(['/', '\\', ':', '*', '?', '"', '<', '>']) {
        return Err(WriteError::new(
            object,
            format!("{v:?} is not a usable file name"),
        ));
    }
    Ok(())
}

/// The .PrjPcb text.
pub fn write_prjpcb(p: &Project) -> Result<Vec<u8>, WriteError> {
    check_name("Project", &p.name)?;
    let s = &p.settings;
    let mut t = String::new();
    t.push_str("[Design]\nVersion=1.0\n");
    t.push_str(&format!("HierarchyMode={}\n", s.hierarchy_mode));
    t.push_str(&format!(
        "ChannelRoomNamingStyle={}\n",
        s.channel_room_naming_style
    ));
    check_value(
        "Project settings",
        "ChannelDesignatorFormatString",
        &s.channel_designator_format,
    )?;
    t.push_str(&format!(
        "ChannelDesignatorFormatString={}\n",
        s.channel_designator_format
    ));
    t.push_str(&format!(
        "ChannelRoomLevelSeperator={}\n",
        s.channel_room_level_separator
    ));
    t.push_str(&format!(
        "AllowPortNetNames={}\n",
        flag(s.allow_port_net_names)
    ));
    t.push_str(&format!(
        "AllowSheetEntryNetNames={}\n",
        flag(s.allow_sheet_entry_net_names)
    ));
    t.push_str(&format!(
        "AppendSheetNumberToLocalNets={}\n",
        flag(s.append_sheet_number_to_local_nets)
    ));
    t.push_str(&format!(
        "NetlistSinglePinNets={}\n",
        flag(s.netlist_single_pin_nets)
    ));
    t.push_str(&format!(
        "PowerPortNamesTakePriority={}\n",
        flag(s.power_port_names_take_priority)
    ));
    let mut k = 0;
    for sh in &p.sheets {
        check_name(&format!("Sheet {}", sh.file_name), &sh.file_name)?;
        k += 1;
        let cc = flag(s.sheet_component_classes);
        t.push_str(&format!(
            "\n[Document{k}]\nDocumentPath={}\nAnnotationEnabled=1\nClassGenCCAutoEnabled={cc}\nClassGenCCAutoRoomEnabled={cc}\n\
             ClassGenNCAutoScope=None\nGenerateClassCluster=0\nDocumentUniqueId={}\n",
            sh.file_name, sh.unique_id
        ));
    }
    if p.board.is_some() {
        k += 1;
        t.push_str(&format!(
            "\n[Document{k}]\nDocumentPath={}\nDocumentUniqueId={}\n",
            p.board_file(),
            p.board_unique_id
        ));
    }
    t.push_str(
        "\n[PrjClassGen]\nCompClassManualEnabled=0\nCompClassManualRoomEnabled=0\nNetClassAutoBusEnabled=1\n\
         NetClassAutoCompEnabled=0\nNetClassAutoNamedHarnessEnabled=0\nNetClassManualEnabled=1\nNetClassSeparateForBusSections=0\n",
    );
    for (vi, v) in p.variants.iter().enumerate() {
        check_value("Project variant", "Description", &v.description)?;
        check_value("Project variant", "UniqueId", &v.unique_id)?;
        t.push_str(&format!(
            "\n[ProjectVariant{}]\nUniqueId={}\nDescription={}\nAllowFabrication=0\nParameterCount=0\nVariationCount={}\n",
            vi + 1,
            v.unique_id,
            v.description,
            v.not_fitted.len()
        ));
        for (k, (des, uid)) in v.not_fitted.iter().enumerate() {
            check_value("Project variant", "Designator", des)?;
            check_value("Project variant", "UniqueId", uid)?;
            t.push_str(&format!(
                "Variation{}=Designator={des}|UniqueId={uid}|Kind=1|AlternatePart=\n",
                k + 1
            ));
        }
    }
    let mut cur = String::new();
    for (sec, key, val) in &p.extra {
        check_value("Project extra setting", key, val)?;
        if *sec != cur {
            t.push_str(&format!("\n[{sec}]\n"));
            cur = sec.clone();
        }
        t.push_str(&format!("{key}={val}\n"));
    }
    let mut out = vec![0xEF, 0xBB, 0xBF];
    out.extend_from_slice(t.replace('\n', "\r\n").as_bytes());
    Ok(out)
}

/// Whether `name` is a plain file name (no folder, no drive, nothing Windows refuses): the project's files are
/// handed to the caller as relative paths and must stay inside the folder (or archive) the caller writes.
pub fn plain_file_name(name: &str) -> bool {
    !name.is_empty()
        && name != "."
        && name != ".."
        && !name.ends_with(['.', ' '])
        && !name
            .chars()
            .any(|c| c.is_control() || "<>:\"/\\|?*".contains(c))
}

/// Every file of the project: `<name>.PrjPcb`, each sheet, `<name>.PcbDoc`.
pub fn write_project(p: &Project) -> Result<ProjectOutput, WriteError> {
    let mut out = ProjectOutput::default();
    if !plain_file_name(&p.name) {
        return Err(WriteError::new(
            "Project",
            format!(
                "name {:?} is not a plain file name (no folders, none of <>:\"/\\|?*)",
                p.name
            ),
        ));
    }
    let mut names = std::collections::HashSet::new();
    for sh in &p.sheets {
        if !plain_file_name(&sh.file_name) {
            return Err(WriteError::new(
                format!("Sheet {}", sh.file_name),
                "the sheet's file name is not a plain file name (no folders, none of <>:\"/\\|?*)",
            ));
        }
        if !names.insert(sh.file_name.to_ascii_lowercase()) {
            return Err(WriteError::new(
                format!("Sheet {}", sh.file_name),
                "two sheets with the same file name",
            ));
        }
    }
    out.files
        .push((format!("{}.PrjPcb", p.name), write_prjpcb(p)?));
    for sh in &p.sheets {
        let o = write_sch_ascii(sh)?;
        out.warnings.extend(o.warnings);
        out.files.push((sh.file_name.clone(), o.bytes));
    }
    if let Some(b) = &p.board {
        let o = write_pcb_ascii(b)?;
        out.warnings.extend(o.warnings);
        out.files.push((p.board_file(), o.bytes));
    }
    Ok(out)
}

/// Fill every empty UNIQUEID of the project (sheets, schematic components, sheet symbols, ports, the board) from
/// `ids`, in document order. Ids already set are kept.
pub fn assign_unique_ids(p: &mut Project, ids: &mut dyn IdSource) {
    for sh in &mut p.sheets {
        if sh.unique_id.is_empty() {
            sh.unique_id = ids.next_id();
        }
        for c in &mut sh.components {
            if c.unique_id.is_empty() {
                c.unique_id = ids.next_id();
            }
        }
        for s in &mut sh.sheet_symbols {
            if s.unique_id.is_empty() {
                s.unique_id = ids.next_id();
            }
        }
        for port in &mut sh.ports {
            if port.unique_id.is_none() {
                port.unique_id = Some(ids.next_id());
            }
        }
    }
    if p.board.is_some() && p.board_unique_id.is_empty() {
        p.board_unique_id = ids.next_id();
    }
    if let Some(b) = &mut p.board {
        for c in &mut b.components {
            if c.unique_id.is_none() {
                c.unique_id = Some(ids.next_id());
            }
        }
    }
}

/// Make the schematic's and the board's component kinds agree, as Altium's Import Changes compares them (measured
/// on the RX32 board-v2 export, 2026-11-15: "Change Component Type (123)" = 31 "Net Tie (In BOM) -> Standard" and
/// 92 "Standard -> Standard (No BOM)"). A board net-tie component makes its schematic part a net tie (in or out of
/// the BOM as the part was); a schematic part out of the BOM makes its board component "Standard (No BOM)" (5) or
/// "Net Tie (No BOM)" (4). Matched by designator. Returns (schematic parts changed, board components changed).
pub fn align_component_kinds(sheets: &mut [Sheet], board: &mut Board) -> (usize, usize) {
    use std::collections::HashMap;
    let mut sch: HashMap<String, ComponentKind> = HashMap::new();
    for sh in sheets.iter() {
        for c in &sh.components {
            sch.insert(c.designator.text.clone(), c.kind);
        }
    }
    let mut net_tie: HashMap<String, bool> = HashMap::new();
    let mut changed_board = 0;
    for c in &mut board.components {
        let no_bom = matches!(
            sch.get(&c.designator),
            Some(ComponentKind::StandardNoBom) | Some(ComponentKind::NetTieNoBom)
        );
        let tie = matches!(c.kind, 3 | 4);
        if tie {
            net_tie.insert(c.designator.clone(), no_bom);
        }
        let want = match (c.kind, no_bom) {
            (0, true) => 5,
            (3, true) => 4,
            (k, _) => k,
        };
        if want != c.kind {
            c.kind = want;
            changed_board += 1;
        }
    }
    let mut changed_sch = 0;
    for sh in sheets.iter_mut() {
        for c in &mut sh.components {
            if let Some(&no_bom) = net_tie.get(&c.designator.text) {
                let want = if no_bom {
                    ComponentKind::NetTieNoBom
                } else {
                    ComponentKind::NetTie
                };
                if matches!(
                    c.kind,
                    ComponentKind::Standard | ComponentKind::StandardNoBom
                ) && c.kind != want
                {
                    c.kind = want;
                    changed_sch += 1;
                }
            }
        }
    }
    (changed_sch, changed_board)
}

/// Give every board component the parameters of its schematic part other than Comment (KiCad's own symbol fields
/// such as Note, Near, Side), so Altium's Import Changes has none to add (measured on the RX32 board-v2 export,
/// 2026-11-15: "Change Component Parameters (1426)"). Matched by designator; a multi-part component's first part
/// with parameters gives them. Returns the number of components that received parameters.
pub fn copy_component_parameters(sheets: &[Sheet], board: &mut Board) -> usize {
    use std::collections::HashMap;
    let mut params: HashMap<&str, Vec<(String, String)>> = HashMap::new();
    for sh in sheets {
        for c in &sh.components {
            let p: Vec<(String, String)> = c
                .parameters
                .iter()
                .filter(|p| p.name != "Comment")
                .map(|p| (p.name.clone(), p.text.clone()))
                .collect();
            let e = params.entry(c.designator.text.as_str()).or_default();
            if e.is_empty() {
                *e = p;
            }
        }
    }
    let mut n = 0;
    for c in &mut board.components {
        if let Some(p) = params.get(c.designator.as_str())
            && !p.is_empty()
            && c.parameters != *p
        {
            c.parameters = p.clone();
            n += 1;
        }
    }
    n
}
