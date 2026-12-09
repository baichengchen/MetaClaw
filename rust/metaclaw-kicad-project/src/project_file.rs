//! The `.kicad_pro` file: its rules as data, and edits that change only what they change.

use std::collections::BTreeMap;

use crate::error::ProjectError;
use crate::json::{JsonEditError, JsonNode, JsonText, JsonValue, Key};

/// The numeric fields of a net class KiCad writes, in its order. `priority` is an integer and kept separately.
pub const NET_CLASS_NUMBERS: [&str; 12] = [
    "clearance",
    "track_width",
    "via_diameter",
    "via_drill",
    "microvia_diameter",
    "microvia_drill",
    "diff_pair_width",
    "diff_pair_gap",
    "diff_pair_via_gap",
    "bus_width",
    "wire_width",
    "line_style",
];

/// One net class. A field that the file does not have is `None` (KiCad 9+ leaves unset fields of non-default
/// classes out); units are millimetres, `bus_width` / `wire_width` are mils as KiCad stores them.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct NetClass {
    pub name: String,
    pub clearance: Option<f64>,
    pub track_width: Option<f64>,
    pub via_diameter: Option<f64>,
    pub via_drill: Option<f64>,
    pub microvia_diameter: Option<f64>,
    pub microvia_drill: Option<f64>,
    pub diff_pair_width: Option<f64>,
    pub diff_pair_gap: Option<f64>,
    pub diff_pair_via_gap: Option<f64>,
    pub bus_width: Option<f64>,
    pub wire_width: Option<f64>,
    pub line_style: Option<f64>,
    pub priority: Option<i64>,
    pub pcb_color: Option<String>,
    pub schematic_color: Option<String>,
}

impl NetClass {
    pub fn named(name: impl Into<String>) -> Self {
        NetClass {
            name: name.into(),
            ..NetClass::default()
        }
    }

    fn number(&self, field: &str) -> Option<f64> {
        match field {
            "clearance" => self.clearance,
            "track_width" => self.track_width,
            "via_diameter" => self.via_diameter,
            "via_drill" => self.via_drill,
            "microvia_diameter" => self.microvia_diameter,
            "microvia_drill" => self.microvia_drill,
            "diff_pair_width" => self.diff_pair_width,
            "diff_pair_gap" => self.diff_pair_gap,
            "diff_pair_via_gap" => self.diff_pair_via_gap,
            "bus_width" => self.bus_width,
            "wire_width" => self.wire_width,
            "line_style" => self.line_style,
            _ => None,
        }
    }

    fn number_mut(&mut self, field: &str) -> Option<&mut Option<f64>> {
        Some(match field {
            "clearance" => &mut self.clearance,
            "track_width" => &mut self.track_width,
            "via_diameter" => &mut self.via_diameter,
            "via_drill" => &mut self.via_drill,
            "microvia_diameter" => &mut self.microvia_diameter,
            "microvia_drill" => &mut self.microvia_drill,
            "diff_pair_width" => &mut self.diff_pair_width,
            "diff_pair_gap" => &mut self.diff_pair_gap,
            "diff_pair_via_gap" => &mut self.diff_pair_via_gap,
            "bus_width" => &mut self.bus_width,
            "wire_width" => &mut self.wire_width,
            "line_style" => &mut self.line_style,
            _ => return None,
        })
    }

    fn read(node: &JsonNode) -> Self {
        let mut c = NetClass::named(
            node.get("name")
                .and_then(JsonNode::as_str)
                .unwrap_or_default(),
        );
        for f in NET_CLASS_NUMBERS {
            *c.number_mut(f).expect("known field") = node.get(f).and_then(JsonNode::as_f64);
        }
        c.priority = node.get("priority").and_then(JsonNode::as_i64);
        c.pcb_color = node
            .get("pcb_color")
            .and_then(JsonNode::as_str)
            .map(str::to_string);
        c.schematic_color = node
            .get("schematic_color")
            .and_then(JsonNode::as_str)
            .map(str::to_string);
        c
    }

    /// The fields this value sets, as JSON members in KiCad's order (name first).
    fn members(&self) -> Vec<(String, JsonValue)> {
        let mut m = vec![("name".to_string(), JsonValue::str(&self.name))];
        for f in NET_CLASS_NUMBERS {
            if let Some(v) = self.number(f) {
                m.push((f.to_string(), number_value(f, v)));
            }
        }
        if let Some(p) = self.priority {
            m.push(("priority".to_string(), JsonValue::Int(p)));
        }
        if let Some(c) = &self.pcb_color {
            m.push(("pcb_color".to_string(), JsonValue::str(c)));
        }
        if let Some(c) = &self.schematic_color {
            m.push(("schematic_color".to_string(), JsonValue::str(c)));
        }
        m
    }
}

/// KiCad writes the schematic widths and the line style as integers.
fn number_value(field: &str, v: f64) -> JsonValue {
    if matches!(field, "bus_width" | "wire_width" | "line_style")
        && v.fract() == 0.0
        && v.abs() < 1e15
    {
        JsonValue::Int(v as i64)
    } else {
        JsonValue::Float(v)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NetClassPattern {
    pub pattern: String,
    pub netclass: String,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViaDimension {
    pub diameter: f64,
    pub drill: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiffPairDimension {
    pub width: f64,
    pub gap: f64,
    pub via_gap: f64,
}

/// `board.design_settings.rules`: numbers (millimetres, counts) and flags by KiCad's names.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DesignRules {
    pub numbers: BTreeMap<String, f64>,
    pub flags: BTreeMap<String, bool>,
}

impl DesignRules {
    pub fn get(&self, name: &str) -> Option<f64> {
        self.numbers.get(name).copied()
    }
    pub fn min_clearance(&self) -> Option<f64> {
        self.get("min_clearance")
    }
    pub fn min_track_width(&self) -> Option<f64> {
        self.get("min_track_width")
    }
    pub fn min_via_diameter(&self) -> Option<f64> {
        self.get("min_via_diameter")
    }
    pub fn min_via_annular_width(&self) -> Option<f64> {
        self.get("min_via_annular_width")
    }
    pub fn min_through_hole_diameter(&self) -> Option<f64> {
        self.get("min_through_hole_diameter")
    }
    pub fn min_hole_clearance(&self) -> Option<f64> {
        self.get("min_hole_clearance")
    }
    pub fn min_hole_to_hole(&self) -> Option<f64> {
        self.get("min_hole_to_hole")
    }
    pub fn min_copper_edge_clearance(&self) -> Option<f64> {
        self.get("min_copper_edge_clearance")
    }
    pub fn min_microvia_diameter(&self) -> Option<f64> {
        self.get("min_microvia_diameter")
    }
    pub fn min_microvia_drill(&self) -> Option<f64> {
        self.get("min_microvia_drill")
    }
}

/// What a `.kicad_pro` says about rules, classes and variables.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ProjectSettings {
    pub net_classes: Vec<NetClass>,
    pub netclass_patterns: Vec<NetClassPattern>,
    /// Explicit net -> class assignments (`netclass_assignments`; one class or several per net).
    pub netclass_assignments: Vec<(String, Vec<String>)>,
    pub rules: DesignRules,
    /// `rule_severities` of the board (`"ignore"`, `"warning"`, `"error"`).
    pub rule_severities: BTreeMap<String, String>,
    /// The user track widths (KiCad's list starts with a 0.0 placeholder, kept as written).
    pub track_widths: Vec<f64>,
    pub via_dimensions: Vec<ViaDimension>,
    pub diff_pair_dimensions: Vec<DiffPairDimension>,
    pub text_variables: BTreeMap<String, String>,
    /// `sheets`: (uuid, name) pairs.
    pub sheets: Vec<(String, String)>,
}

impl ProjectSettings {
    pub fn net_class(&self, name: &str) -> Option<&NetClass> {
        self.net_classes.iter().find(|c| c.name == name)
    }
}

/// A `.kicad_pro` file. [`ProjectFile::bytes`] is the original text until an edit changes it, and after edits it
/// differs only in the edited values.
#[derive(Debug, Clone, PartialEq)]
pub struct ProjectFile {
    bom: bool,
    json: JsonText,
    original: Vec<u8>,
}

const CLASSES: [Key<'static>; 2] = [Key::Name("net_settings"), Key::Name("classes")];
const RULES: [Key<'static>; 3] = [
    Key::Name("board"),
    Key::Name("design_settings"),
    Key::Name("rules"),
];

fn edit_error(e: JsonEditError) -> ProjectError {
    ProjectError::Session {
        message: format!("project file: {e}"),
    }
}

impl ProjectFile {
    /// Parse a `.kicad_pro`; `path` names it in errors.
    pub fn parse(path: &str, bytes: &[u8]) -> Result<Self, ProjectError> {
        let text = std::str::from_utf8(bytes).map_err(|e| ProjectError::Json {
            path: path.to_string(),
            message: "not UTF-8".to_string(),
            offset: e.valid_up_to(),
        })?;
        let (bom, body) = match text.strip_prefix('\u{feff}') {
            Some(rest) => (true, rest),
            None => (false, text),
        };
        let json = JsonText::parse(body).map_err(|e| ProjectError::Json {
            path: path.to_string(),
            message: e.message,
            offset: e.offset + if bom { 3 } else { 0 },
        })?;
        if json.root().as_object().is_none() {
            return Err(ProjectError::Json {
                path: path.to_string(),
                message: "a project file is a JSON object".to_string(),
                offset: 0,
            });
        }
        Ok(ProjectFile {
            bom,
            json,
            original: bytes.to_vec(),
        })
    }

    /// The file's bytes now (the original bytes when nothing changed).
    pub fn bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.json.text().len() + 3);
        if self.bom {
            out.extend_from_slice("\u{feff}".as_bytes());
        }
        out.extend_from_slice(self.json.text().as_bytes());
        out
    }

    pub fn is_changed(&self) -> bool {
        self.bytes() != self.original
    }

    pub fn json(&self) -> &JsonText {
        &self.json
    }

    pub fn get(&self, path: &[Key<'_>]) -> Option<&JsonNode> {
        self.json.at(path)
    }

    /// Set any value (see [`JsonText::set`]). Returns whether the text changed.
    pub fn set(&mut self, path: &[Key<'_>], value: JsonValue) -> Result<bool, ProjectError> {
        self.json.set(path, value).map_err(edit_error)
    }

    pub fn remove(&mut self, path: &[Key<'_>]) -> Result<bool, ProjectError> {
        self.json.remove(path).map_err(edit_error)
    }

    pub fn settings(&self) -> ProjectSettings {
        let root = self.json.root();
        let mut s = ProjectSettings::default();
        let ns = root.get("net_settings");
        if let Some(classes) = ns
            .and_then(|n| n.get("classes"))
            .and_then(JsonNode::as_array)
        {
            s.net_classes = classes.iter().map(NetClass::read).collect();
        }
        if let Some(p) = ns
            .and_then(|n| n.get("netclass_patterns"))
            .and_then(JsonNode::as_array)
        {
            s.netclass_patterns = p
                .iter()
                .filter_map(|e| {
                    Some(NetClassPattern {
                        pattern: e.get("pattern")?.as_str()?.to_string(),
                        netclass: e.get("netclass")?.as_str()?.to_string(),
                    })
                })
                .collect();
        }
        if let Some(a) = ns
            .and_then(|n| n.get("netclass_assignments"))
            .and_then(JsonNode::as_object)
        {
            s.netclass_assignments = a
                .iter()
                .map(|m| {
                    let classes = match (m.value.as_str(), m.value.as_array()) {
                        (Some(one), _) => vec![one.to_string()],
                        (_, Some(many)) => many
                            .iter()
                            .filter_map(|c| c.as_str().map(str::to_string))
                            .collect(),
                        _ => Vec::new(),
                    };
                    (m.key.clone(), classes)
                })
                .collect();
        }
        let ds = root.get("board").and_then(|b| b.get("design_settings"));
        if let Some(rules) = ds
            .and_then(|d| d.get("rules"))
            .and_then(JsonNode::as_object)
        {
            for m in rules {
                if let Some(v) = m.value.as_f64() {
                    s.rules.numbers.insert(m.key.clone(), v);
                } else if let Some(b) = m.value.as_bool() {
                    s.rules.flags.insert(m.key.clone(), b);
                }
            }
        }
        if let Some(sev) = ds
            .and_then(|d| d.get("rule_severities"))
            .and_then(JsonNode::as_object)
        {
            for m in sev {
                if let Some(v) = m.value.as_str() {
                    s.rule_severities.insert(m.key.clone(), v.to_string());
                }
            }
        }
        if let Some(t) = ds
            .and_then(|d| d.get("track_widths"))
            .and_then(JsonNode::as_array)
        {
            s.track_widths = t.iter().filter_map(JsonNode::as_f64).collect();
        }
        if let Some(v) = ds
            .and_then(|d| d.get("via_dimensions"))
            .and_then(JsonNode::as_array)
        {
            s.via_dimensions = v
                .iter()
                .filter_map(|e| {
                    Some(ViaDimension {
                        diameter: e.get("diameter")?.as_f64()?,
                        drill: e.get("drill")?.as_f64()?,
                    })
                })
                .collect();
        }
        if let Some(v) = ds
            .and_then(|d| d.get("diff_pair_dimensions"))
            .and_then(JsonNode::as_array)
        {
            s.diff_pair_dimensions = v
                .iter()
                .filter_map(|e| {
                    Some(DiffPairDimension {
                        width: e.get("width")?.as_f64()?,
                        gap: e.get("gap")?.as_f64()?,
                        via_gap: e.get("via_gap")?.as_f64()?,
                    })
                })
                .collect();
        }
        if let Some(t) = root.get("text_variables").and_then(JsonNode::as_object) {
            for m in t {
                if let Some(v) = m.value.as_str() {
                    s.text_variables.insert(m.key.clone(), v.to_string());
                }
            }
        }
        if let Some(sh) = root.get("sheets").and_then(JsonNode::as_array) {
            s.sheets = sh
                .iter()
                .filter_map(|e| {
                    Some((
                        e.index(0)?.as_str()?.to_string(),
                        e.index(1)?.as_str()?.to_string(),
                    ))
                })
                .collect();
        }
        s
    }

    fn class_index(&self, name: &str) -> Option<usize> {
        self.json
            .at(&CLASSES)?
            .as_array()?
            .iter()
            .position(|c| c.get("name").and_then(JsonNode::as_str) == Some(name))
    }

    /// Create or update a net class. An existing class gets only the fields `class` sets (`Some`), each written
    /// only when its value differs; fields set to `None` stay as they are. A new class is a copy of the
    /// `Default` class (so KiCad finds every field) with the given fields, appended to the list. Returns whether
    /// the text changed.
    pub fn set_net_class(&mut self, class: &NetClass) -> Result<bool, ProjectError> {
        if class.name.is_empty() {
            return Err(ProjectError::Session {
                message: "a net class needs a name".to_string(),
            });
        }
        if let Some(i) = self.class_index(&class.name) {
            let mut changed = false;
            for (field, value) in class.members().into_iter().skip(1) {
                let path = [CLASSES[0], CLASSES[1], Key::Index(i), Key::Name(&field)];
                changed |= self.set(&path, value)?;
            }
            return Ok(changed);
        }
        let mut members: Vec<(String, JsonValue)> = match self.class_index("Default") {
            Some(d) => match self
                .json
                .at(&[CLASSES[0], CLASSES[1], Key::Index(d)])
                .map(JsonNode::to_value)
            {
                Some(JsonValue::Object(m)) => m,
                _ => Vec::new(),
            },
            None => Vec::new(),
        };
        for (field, value) in class.members() {
            match members.iter_mut().find(|(k, _)| *k == field) {
                Some(slot) => slot.1 = value,
                None => members.push((field, value)),
            }
        }
        let object = JsonValue::Object(members);
        match self
            .json
            .at(&CLASSES)
            .and_then(JsonNode::as_array)
            .map(<[JsonNode]>::len)
        {
            Some(n) => self.set(&[CLASSES[0], CLASSES[1], Key::Index(n)], object),
            None => self.set(&CLASSES, JsonValue::Array(vec![object])),
        }
    }

    /// Remove a net class (not `Default`). Returns whether one was removed. Patterns naming it stay (KiCad then
    /// falls back to `Default` for those nets); change them with [`ProjectFile::set_netclass_patterns`].
    pub fn remove_net_class(&mut self, name: &str) -> Result<bool, ProjectError> {
        if name == "Default" {
            return Err(ProjectError::Session {
                message: "the Default net class cannot be removed".to_string(),
            });
        }
        match self.class_index(name) {
            Some(i) => self.remove(&[CLASSES[0], CLASSES[1], Key::Index(i)]),
            None => Ok(false),
        }
    }

    /// Replace the net-to-class patterns (only written when they differ).
    pub fn set_netclass_patterns(
        &mut self,
        patterns: &[NetClassPattern],
    ) -> Result<bool, ProjectError> {
        let value = JsonValue::Array(
            patterns
                .iter()
                .map(|p| {
                    JsonValue::Object(vec![
                        ("netclass".to_string(), JsonValue::str(&p.netclass)),
                        ("pattern".to_string(), JsonValue::str(&p.pattern)),
                    ])
                })
                .collect(),
        );
        self.set(
            &[Key::Name("net_settings"), Key::Name("netclass_patterns")],
            value,
        )
    }

    /// Set a design-rule minimum (`min_clearance`, `min_track_width`, ...), millimetres.
    pub fn set_rule(&mut self, name: &str, value: f64) -> Result<bool, ProjectError> {
        self.set(
            &[RULES[0], RULES[1], RULES[2], Key::Name(name)],
            JsonValue::Float(value),
        )
    }

    pub fn set_text_variable(&mut self, name: &str, value: &str) -> Result<bool, ProjectError> {
        self.set(
            &[Key::Name("text_variables"), Key::Name(name)],
            JsonValue::str(value),
        )
    }

    pub fn remove_text_variable(&mut self, name: &str) -> Result<bool, ProjectError> {
        self.remove(&[Key::Name("text_variables"), Key::Name(name)])
    }

    pub fn set_track_widths(&mut self, widths: &[f64]) -> Result<bool, ProjectError> {
        let v = JsonValue::Array(widths.iter().map(|w| JsonValue::Float(*w)).collect());
        self.set(&[RULES[0], RULES[1], Key::Name("track_widths")], v)
    }

    pub fn set_via_dimensions(&mut self, vias: &[ViaDimension]) -> Result<bool, ProjectError> {
        let v = JsonValue::Array(
            vias.iter()
                .map(|d| {
                    JsonValue::Object(vec![
                        ("diameter".to_string(), JsonValue::Float(d.diameter)),
                        ("drill".to_string(), JsonValue::Float(d.drill)),
                    ])
                })
                .collect(),
        );
        self.set(&[RULES[0], RULES[1], Key::Name("via_dimensions")], v)
    }

    pub fn set_diff_pair_dimensions(
        &mut self,
        pairs: &[DiffPairDimension],
    ) -> Result<bool, ProjectError> {
        let v = JsonValue::Array(
            pairs
                .iter()
                .map(|d| {
                    JsonValue::Object(vec![
                        ("gap".to_string(), JsonValue::Float(d.gap)),
                        ("via_gap".to_string(), JsonValue::Float(d.via_gap)),
                        ("width".to_string(), JsonValue::Float(d.width)),
                    ])
                })
                .collect(),
        );
        self.set(&[RULES[0], RULES[1], Key::Name("diff_pair_dimensions")], v)
    }
}
