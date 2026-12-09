//! Project rules from a `.kicad_pro` (JSON): net classes, net-to-class patterns and assignments, board
//! minimum values and the predefined track / via / differential pair sizes.

use std::collections::BTreeMap;

use serde_json::Value;

use crate::pattern::Matcher;

#[derive(Clone, Debug, Default, PartialEq)]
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
    /// Schematic values (mils / KiCad's line style number); read so a class that leaves them unset is known.
    pub wire_width: Option<f64>,
    pub bus_width: Option<f64>,
    pub line_style: Option<f64>,
    /// Lower is stronger; KiCad gives Default `i32::MAX`.
    pub priority: Option<i64>,
    pub pcb_color: Option<String>,
}

/// Values a net gets from its classes: each field from the strongest matching class that sets it, then
/// from Default, then KiCad's built-in default.
#[derive(Clone, Debug, PartialEq)]
pub struct EffectiveClass {
    /// KiCad's name of the effective class: the matching classes, strongest first, joined by ",", with
    /// "Default" last when the matching classes leave a value unset; "Default" when none matches.
    pub name: String,
    pub classes: Vec<String>,
    pub clearance: f64,
    pub track_width: f64,
    pub via_diameter: f64,
    pub via_drill: f64,
    pub microvia_diameter: f64,
    pub microvia_drill: f64,
    pub diff_pair_width: f64,
    pub diff_pair_gap: f64,
    pub diff_pair_via_gap: f64,
}

/// `board.design_settings.rules` of the project.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Minimums {
    pub min_clearance: Option<f64>,
    pub min_track_width: Option<f64>,
    pub min_connection: Option<f64>,
    pub min_via_diameter: Option<f64>,
    pub min_via_annular_width: Option<f64>,
    pub min_through_hole_diameter: Option<f64>,
    pub min_microvia_diameter: Option<f64>,
    pub min_microvia_drill: Option<f64>,
    pub min_hole_clearance: Option<f64>,
    pub min_hole_to_hole: Option<f64>,
    pub min_copper_edge_clearance: Option<f64>,
    pub min_silk_clearance: Option<f64>,
    pub min_text_height: Option<f64>,
    pub min_text_thickness: Option<f64>,
    pub min_groove_width: Option<f64>,
    pub min_resolved_spokes: Option<f64>,
    pub solder_mask_to_copper_clearance: Option<f64>,
    pub max_error: Option<f64>,
    pub allow_blind_buried_vias: Option<bool>,
    pub allow_microvias: Option<bool>,
    /// Every number of the rules object, including the ones not named above.
    pub all: BTreeMap<String, f64>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ProjectRules {
    pub classes: Vec<NetClass>,
    /// (pattern, class) in file order.
    pub patterns: Vec<(String, String)>,
    /// Explicit net -> classes (`netclass_assignments`, and the `nets` lists of KiCad 6 classes).
    pub assignments: BTreeMap<String, Vec<String>>,
    pub minimums: Minimums,
    /// Predefined track widths (`design_settings.track_widths`; KiCad keeps a 0 first for "use netclass").
    pub track_widths: Vec<f64>,
    /// (diameter, drill).
    pub via_dimensions: Vec<(f64, f64)>,
    /// (width, gap, via_gap).
    pub diff_pair_dimensions: Vec<(f64, f64, f64)>,
    /// `net_settings.meta.version`.
    pub version: Option<i64>,
    matchers: Vec<(Matcher, usize)>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RulesError(pub String);

impl std::fmt::Display for RulesError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for RulesError {}

/// KiCad's built-in Default class (used when a project defines none).
pub fn kicad_default_class() -> NetClass {
    NetClass {
        name: "Default".into(),
        clearance: Some(0.2),
        track_width: Some(0.2),
        via_diameter: Some(0.6),
        via_drill: Some(0.3),
        microvia_diameter: Some(0.3),
        microvia_drill: Some(0.1),
        diff_pair_width: Some(0.2),
        diff_pair_gap: Some(0.25),
        diff_pair_via_gap: Some(0.25),
        wire_width: Some(6.0),
        bus_width: Some(12.0),
        line_style: Some(0.0),
        priority: Some(i32::MAX as i64),
        pcb_color: None,
    }
}

type Field<'a> = &'a dyn Fn(&NetClass) -> Option<f64>;

fn f(v: &Value, key: &str) -> Option<f64> {
    v.get(key)?.as_f64()
}

impl ProjectRules {
    /// Rules of a project that has no `.kicad_pro`: only KiCad's Default class.
    pub fn kicad_defaults() -> ProjectRules {
        let mut r = ProjectRules {
            classes: vec![kicad_default_class()],
            ..ProjectRules::default()
        };
        r.compile();
        r
    }

    /// Read the rules of a `.kicad_pro` text (KiCad 6 to 10).
    pub fn parse(json: &str) -> Result<ProjectRules, RulesError> {
        let v: Value = serde_json::from_str(json).map_err(|e| RulesError(format!("{e}")))?;
        let mut r = ProjectRules::default();
        let ns = v.get("net_settings");
        if let Some(ns) = ns {
            r.version = ns
                .get("meta")
                .and_then(|m| m.get("version"))
                .and_then(Value::as_i64);
            for c in ns
                .get("classes")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                let name = c
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                for n in c
                    .get("nets")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                {
                    if let Some(n) = n.as_str() {
                        r.assignments
                            .entry(n.to_string())
                            .or_default()
                            .push(name.clone());
                    }
                }
                r.classes.push(NetClass {
                    name,
                    clearance: f(c, "clearance"),
                    track_width: f(c, "track_width"),
                    via_diameter: f(c, "via_diameter"),
                    via_drill: f(c, "via_drill"),
                    microvia_diameter: f(c, "microvia_diameter"),
                    microvia_drill: f(c, "microvia_drill"),
                    diff_pair_width: f(c, "diff_pair_width"),
                    diff_pair_gap: f(c, "diff_pair_gap"),
                    diff_pair_via_gap: f(c, "diff_pair_via_gap"),
                    wire_width: f(c, "wire_width"),
                    bus_width: f(c, "bus_width"),
                    line_style: f(c, "line_style"),
                    priority: c.get("priority").and_then(Value::as_i64),
                    pcb_color: c.get("pcb_color").and_then(Value::as_str).map(String::from),
                });
            }
            for p in ns
                .get("netclass_patterns")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                if let (Some(pat), Some(class)) = (
                    p.get("pattern").and_then(Value::as_str),
                    p.get("netclass").and_then(Value::as_str),
                ) {
                    r.patterns.push((pat.to_string(), class.to_string()));
                }
            }
            if let Some(a) = ns.get("netclass_assignments").and_then(Value::as_object) {
                for (net, classes) in a {
                    let list: Vec<String> = match classes {
                        Value::String(s) => vec![s.clone()],
                        Value::Array(xs) => xs
                            .iter()
                            .filter_map(|x| x.as_str().map(String::from))
                            .collect(),
                        _ => Vec::new(),
                    };
                    r.assignments.entry(net.clone()).or_default().extend(list);
                }
            }
        }
        if !r.classes.iter().any(|c| c.name == "Default") {
            r.classes.insert(0, kicad_default_class());
        }
        let ds = v.get("board").and_then(|b| b.get("design_settings"));
        if let Some(ds) = ds {
            if let Some(rules) = ds.get("rules").and_then(Value::as_object) {
                let m = &mut r.minimums;
                for (k, val) in rules {
                    if let Some(x) = val.as_f64() {
                        m.all.insert(k.clone(), x);
                    }
                }
                let g = |k: &str| rules.get(k).and_then(Value::as_f64);
                m.min_clearance = g("min_clearance");
                m.min_track_width = g("min_track_width");
                m.min_connection = g("min_connection");
                m.min_via_diameter = g("min_via_diameter");
                m.min_via_annular_width = g("min_via_annular_width");
                m.min_through_hole_diameter = g("min_through_hole_diameter");
                m.min_microvia_diameter = g("min_microvia_diameter");
                m.min_microvia_drill = g("min_microvia_drill");
                m.min_hole_clearance = g("min_hole_clearance");
                m.min_hole_to_hole = g("min_hole_to_hole");
                m.min_copper_edge_clearance = g("min_copper_edge_clearance");
                m.min_silk_clearance = g("min_silk_clearance");
                m.min_text_height = g("min_text_height");
                m.min_text_thickness = g("min_text_thickness");
                m.min_groove_width = g("min_groove_width");
                m.min_resolved_spokes = g("min_resolved_spokes");
                m.solder_mask_to_copper_clearance = g("solder_mask_to_copper_clearance");
                m.max_error = g("max_error");
                m.allow_blind_buried_vias = rules
                    .get("allow_blind_buried_vias")
                    .and_then(Value::as_bool);
                m.allow_microvias = rules.get("allow_microvias").and_then(Value::as_bool);
            }
            r.track_widths = ds
                .get("track_widths")
                .and_then(Value::as_array)
                .map(|a| a.iter().filter_map(Value::as_f64).collect())
                .unwrap_or_default();
            for d in ds
                .get("via_dimensions")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                if let (Some(a), Some(b)) = (f(d, "diameter"), f(d, "drill")) {
                    r.via_dimensions.push((a, b));
                }
            }
            for d in ds
                .get("diff_pair_dimensions")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                if let (Some(w), Some(g), Some(vg)) = (f(d, "width"), f(d, "gap"), f(d, "via_gap"))
                {
                    r.diff_pair_dimensions.push((w, g, vg));
                }
            }
        }
        r.compile();
        Ok(r)
    }

    fn compile(&mut self) {
        self.matchers = self
            .patterns
            .iter()
            .enumerate()
            .map(|(i, (p, _))| (Matcher::new(p), i))
            .collect();
    }

    pub fn class(&self, name: &str) -> Option<&NetClass> {
        self.classes.iter().find(|c| c.name == name)
    }

    /// Names of the classes a net belongs to (explicit assignments and matching patterns), strongest
    /// first, without Default. KiCad matches a pattern as an anchored wildcard (`*`, `?`) or an anchored
    /// regular expression; either is enough.
    pub fn classes_for(&self, net: &str) -> Vec<String> {
        let mut names: Vec<String> = Vec::new();
        if let Some(a) = self.assignments.get(net) {
            for n in a {
                if !names.contains(n) {
                    names.push(n.clone());
                }
            }
        }
        for (m, i) in &self.matchers {
            if m.matches(net) {
                let n = &self.patterns[*i].1;
                if !names.contains(n) {
                    names.push(n.clone());
                }
            }
        }
        names.retain(|n| n != "Default" && self.class(n).is_some());
        names.sort_by_key(|n| self.class(n).and_then(|c| c.priority).unwrap_or(i64::MAX));
        names
    }

    pub fn effective(&self, net: &str) -> EffectiveClass {
        let mut names = self.classes_for(net);
        let complete = |g: &dyn Fn(&NetClass) -> Option<f64>| {
            names
                .iter()
                .filter_map(|n| self.class(n))
                .any(|c| g(c).is_some())
        };
        // The values whose absence makes KiCad complete the class from Default (measured against pcbnew on
        // KiCad's demos: an unset differential pair via gap alone does not).
        let fields: [Field; 11] = [
            &|c| c.clearance,
            &|c| c.track_width,
            &|c| c.via_diameter,
            &|c| c.via_drill,
            &|c| c.microvia_diameter,
            &|c| c.microvia_drill,
            &|c| c.diff_pair_width,
            &|c| c.diff_pair_gap,
            &|c| c.wire_width,
            &|c| c.bus_width,
            &|c| c.line_style,
        ];
        let uses_default = !names.is_empty() && !fields.iter().all(|g| complete(*g));
        let label = if names.is_empty() {
            "Default".to_string()
        } else if uses_default {
            format!("{},Default", names.join(","))
        } else {
            names.join(",")
        };
        let builtin = kicad_default_class();
        let default = self.class("Default").unwrap_or(&builtin);
        let chain: Vec<&NetClass> = names
            .iter()
            .filter_map(|n| self.class(n))
            .chain([default, &builtin])
            .collect();
        let pick =
            |g: &dyn Fn(&NetClass) -> Option<f64>| chain.iter().find_map(|c| g(c)).unwrap_or(0.0);
        EffectiveClass {
            name: label,
            clearance: pick(&|c| c.clearance),
            track_width: pick(&|c| c.track_width),
            via_diameter: pick(&|c| c.via_diameter),
            via_drill: pick(&|c| c.via_drill),
            microvia_diameter: pick(&|c| c.microvia_diameter),
            microvia_drill: pick(&|c| c.microvia_drill),
            diff_pair_width: pick(&|c| c.diff_pair_width),
            diff_pair_gap: pick(&|c| c.diff_pair_gap),
            diff_pair_via_gap: pick(&|c| c.diff_pair_via_gap),
            classes: {
                if uses_default {
                    names.push("Default".into());
                }
                names
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classes_and_patterns() {
        let json = r#"{"net_settings":{"classes":[
            {"name":"Default","clearance":0.075,"track_width":0.1,"priority":2147483647},
            {"name":"RF","clearance":0.125,"track_width":0.214,"priority":0},
            {"name":"CLK","clearance":0.1,"priority":1}],
          "netclass_patterns":[{"netclass":"RF","pattern":"*/RF_CHIP"},{"netclass":"CLK","pattern":"CLK_?"},
                               {"netclass":"RF","pattern":"INJ?"}],
          "netclass_assignments":{"X1":["CLK"]}},
          "board":{"design_settings":{"rules":{"min_clearance":0.075,"allow_microvias":false},
            "track_widths":[0.0,0.2],"via_dimensions":[{"diameter":0.0,"drill":0.0},{"diameter":0.4,"drill":0.2}]}}}"#;
        let r = ProjectRules::parse(json).unwrap();
        assert_eq!(r.classes.len(), 3);
        assert_eq!(r.effective("/E3/RF_CHIP").name, "RF,Default");
        assert_eq!(r.effective("/E3/RF_CHIP").clearance, 0.125);
        assert_eq!(r.effective("CLK_A").name, "CLK,Default");
        // CLK sets no track width: Default's applies.
        assert_eq!(r.effective("CLK_A").track_width, 0.1);
        assert_eq!(r.effective("CLK_AB").name, "Default");
        assert_eq!(r.effective("INJ1").name, "RF,Default");
        // As a regular expression INJ? also matches "IN" (KiCad tries both).
        assert_eq!(r.effective("IN").classes, vec!["RF", "Default"]);
        assert_eq!(r.effective("X1").name, "CLK,Default");
        assert_eq!(r.minimums.min_clearance, Some(0.075));
        assert_eq!(r.minimums.allow_microvias, Some(false));
        assert_eq!(r.track_widths, vec![0.0, 0.2]);
        assert_eq!(r.via_dimensions[1], (0.4, 0.2));
        // A class that leaves values unset takes them from Default, and KiCad names the result "X,Default".
        let partial = r#"{"net_settings":{"classes":[{"name":"Default","clearance":0.1,"track_width":0.1,
            "via_diameter":0.4,"via_drill":0.2,"microvia_diameter":0.3,"microvia_drill":0.1,"diff_pair_width":0.1,
            "diff_pair_gap":0.1,"diff_pair_via_gap":0.25,"wire_width":6,"bus_width":12,"line_style":0},
            {"name":"HS","wire_width":6,"bus_width":12,"line_style":0,"priority":1}],
            "netclass_assignments":{"D+":["HS"]}}}"#;
        let p = ProjectRules::parse(partial).unwrap();
        assert_eq!(p.effective("D+").name, "HS,Default");
        assert_eq!(p.effective("D+").clearance, 0.1);
        assert_eq!(p.effective("X").name, "Default");
        assert!(ProjectRules::parse("{").is_err());
        assert_eq!(
            ProjectRules::parse("{}").unwrap().effective("A").clearance,
            0.2
        );
    }
}
