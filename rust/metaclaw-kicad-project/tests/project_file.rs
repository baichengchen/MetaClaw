//! The `.kicad_pro` reader and writer: byte-identical round trips, KiCad's formatting, minimal edits, and
//! pcbnew reading the edited rules.

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;

use metaclaw_kicad_project::json::{JsonKind, JsonNode, format_number};
use metaclaw_kicad_project::{NetClass, NetClassPattern, ProjectFile};
use serde_json::{Value, json};

fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<PathBuf> = rd.filter_map(Result::ok).map(|e| e.path()).collect();
    entries.sort();
    for p in entries {
        if p.is_dir() {
            walk(&p, out);
        } else if p.extension().is_some_and(|e| e == "kicad_pro") {
            out.push(p);
        }
    }
}

fn corpus() -> Vec<PathBuf> {
    let mut out = Vec::new();
    walk(&common::demos_dir(), &mut out);
    walk(&common::reference_dir(), &mut out);
    walk(&common::fixtures(), &mut out);
    out
}

fn numbers(n: &JsonNode, out: &mut Vec<String>) {
    match &n.kind {
        JsonKind::Number(raw) => out.push(raw.clone()),
        JsonKind::Array(a) => a.iter().for_each(|x| numbers(x, out)),
        JsonKind::Object(m) => m.iter().for_each(|x| numbers(&x.value, out)),
        _ => {}
    }
}

#[test]
fn every_project_file_round_trips_and_reads() {
    let files = corpus();
    let demos = files
        .iter()
        .filter(|p| p.starts_with(common::demos_dir()))
        .count();
    if demos == 0 {
        common::skip(
            "every_project_file_round_trips_and_reads (demos)",
            "KiCad demos absent",
        );
    }
    let (mut same_layout, mut numbers_total, mut numbers_same) = (0, 0, 0);
    let mut layout_differs = Vec::new();
    for path in &files {
        let bytes = std::fs::read(path).unwrap();
        let name = path.display().to_string();
        let pf = ProjectFile::parse(&name, &bytes).unwrap();
        assert!(pf.bytes() == bytes, "{name} does not print back");
        assert!(!pf.is_changed());
        // The settings agree with an independent JSON reader.
        let v: Value = serde_json::from_slice(&bytes).unwrap();
        let s = pf.settings();
        let classes = v["net_settings"]["classes"].as_array().map_or(0, Vec::len);
        assert_eq!(s.net_classes.len(), classes, "{name}");
        for (c, j) in s.net_classes.iter().zip(
            v["net_settings"]["classes"]
                .as_array()
                .into_iter()
                .flatten(),
        ) {
            assert_eq!(c.name, j["name"].as_str().unwrap());
            assert_eq!(c.clearance, j["clearance"].as_f64(), "{name}");
            assert_eq!(c.track_width, j["track_width"].as_f64(), "{name}");
            assert_eq!(c.via_diameter, j["via_diameter"].as_f64(), "{name}");
            assert_eq!(c.diff_pair_gap, j["diff_pair_gap"].as_f64(), "{name}");
            assert_eq!(c.priority, j["priority"].as_i64(), "{name}");
        }
        let rules = &v["board"]["design_settings"]["rules"];
        for (k, n) in &s.rules.numbers {
            assert_eq!(Some(*n), rules[k].as_f64(), "{name} {k}");
        }
        let patterns = v["net_settings"]["netclass_patterns"]
            .as_array()
            .map_or(0, Vec::len);
        assert_eq!(s.netclass_patterns.len(), patterns, "{name}");
        let vars = v["text_variables"].as_object().map_or(0, |o| o.len());
        assert_eq!(s.text_variables.len(), vars, "{name}");
        // Written again from its values with this crate's writer: KiCad's layout, byte for byte.
        let text = std::str::from_utf8(&bytes).unwrap();
        let again = pf
            .json()
            .root()
            .to_value()
            .to_text_with(pf.json().newline())
            .unwrap();
        if again == text.trim_end_matches(['\r', '\n']) {
            same_layout += 1;
        } else {
            layout_differs.push(name.clone());
        }
        let mut raws = Vec::new();
        numbers(pf.json().root(), &mut raws);
        for raw in raws {
            numbers_total += 1;
            let written = if raw.contains(['.', 'e', 'E']) {
                format_number(raw.parse().unwrap()).unwrap()
            } else {
                raw.parse::<i64>().unwrap().to_string()
            };
            if written == raw {
                numbers_same += 1;
            } else {
                println!("number {raw} written as {written} ({name})");
            }
        }
    }
    println!(
        "{} project files ({demos} KiCad demos): all print back; {same_layout} re-written from values byte for byte; \
         {numbers_same}/{numbers_total} numbers written as in the file",
        files.len()
    );
    for d in &layout_differs {
        println!("layout differs: {d}");
    }
    assert_eq!(numbers_same, numbers_total);
    // Every KiCad-written demo project lays out exactly as this writer does.
    assert!(
        layout_differs.iter().all(|d| !d.contains("share")),
        "{layout_differs:?}"
    );
}

/// The net-class fixture project: a KiCad-saved `.kicad_pro` with four net classes, fifteen class patterns and
/// CRLF line ends. It was copied on 2026-11-14 from the project file of a design removed on 2026-11-16; since
/// 2026-11-17 the file name it stores about itself (`meta.filename`) is its own, and nothing else changed. The
/// single RX32 board's project file cannot stand in: it has no custom track widths, via sizes or ignored severities.
fn netclass_project() -> Option<(String, Vec<u8>)> {
    let p = common::fixtures().join("saved_pro/netclasses.kicad_pro");
    Some((p.display().to_string(), std::fs::read(p).ok()?))
}

fn changed_lines(a: &str, b: &str) -> Vec<(String, String)> {
    let (la, lb): (Vec<&str>, Vec<&str>) = (a.lines().collect(), b.lines().collect());
    assert_eq!(la.len(), lb.len());
    la.iter()
        .zip(&lb)
        .filter(|(x, y)| x != y)
        .map(|(x, y)| (x.to_string(), y.to_string()))
        .collect()
}

/// The edits on the net-class fixture project; returns the edited bytes.
fn edit_netclass_project(pf: &mut ProjectFile) {
    let mut rf = NetClass::named("RF");
    rf.clearance = Some(0.15);
    assert!(pf.set_net_class(&rf).unwrap());
    let mut hs = NetClass::named("HS");
    hs.clearance = Some(0.2);
    hs.track_width = Some(0.12);
    hs.priority = Some(3);
    assert!(pf.set_net_class(&hs).unwrap());
    let mut patterns = pf.settings().netclass_patterns;
    patterns.push(NetClassPattern {
        pattern: "USB_*".to_string(),
        netclass: "HS".to_string(),
    });
    assert!(pf.set_netclass_patterns(&patterns).unwrap());
    assert!(pf.set_rule("min_clearance", 0.08).unwrap());
    assert!(pf.set_text_variable("REV", "B").unwrap());
}

#[test]
fn netclass_project_edits_change_only_what_changed() {
    let (name, bytes) = netclass_project().unwrap();
    let original = String::from_utf8(bytes.clone()).unwrap();
    let mut pf = ProjectFile::parse(&name, &bytes).unwrap();

    // Values equal to the file's change nothing.
    let mut same = NetClass::named("RF");
    same.clearance = Some(0.125);
    same.track_width = Some(0.214);
    assert!(!pf.set_net_class(&same).unwrap());
    assert!(!pf.set_rule("min_clearance", 0.075).unwrap());
    assert!(
        !pf.set_netclass_patterns(&pf.settings().netclass_patterns)
            .unwrap()
    );
    assert!(pf.bytes() == bytes);

    // One value: one line.
    let mut rf = NetClass::named("RF");
    rf.clearance = Some(0.15);
    pf.set_net_class(&rf).unwrap();
    let text = String::from_utf8(pf.bytes()).unwrap();
    assert_eq!(
        changed_lines(&original, &text),
        [(
            "        \"clearance\": 0.125,".to_string(),
            "        \"clearance\": 0.15,".to_string()
        )]
    );

    let mut pf = ProjectFile::parse(&name, &bytes).unwrap();
    edit_netclass_project(&mut pf);
    let edited: Value = serde_json::from_slice(&pf.bytes()).unwrap();
    let mut want: Value = serde_json::from_slice(&bytes).unwrap();
    want["net_settings"]["classes"][1]["clearance"] = json!(0.15);
    let mut hs = want["net_settings"]["classes"][0].clone();
    hs["name"] = json!("HS");
    hs["clearance"] = json!(0.2);
    hs["track_width"] = json!(0.12);
    hs["priority"] = json!(3);
    want["net_settings"]["classes"]
        .as_array_mut()
        .unwrap()
        .push(hs);
    want["net_settings"]["netclass_patterns"]
        .as_array_mut()
        .unwrap()
        .push(json!({"netclass": "HS", "pattern": "USB_*"}));
    want["board"]["design_settings"]["rules"]["min_clearance"] = json!(0.08);
    want["text_variables"]["REV"] = json!("B");
    assert_eq!(edited, want);
    let text = String::from_utf8(pf.bytes()).unwrap();
    // The fixture uses CRLF line ends, and inserted lines do too; the last line has no line break.
    assert_eq!(text.matches('\n').count(), text.matches("\r\n").count());
    let text = text.replace("\r\n", "\n");
    assert!(
        text.ends_with("  \"text_variables\": {\n    \"REV\": \"B\"\n  }\n}"),
        "{}",
        &text[text.len() - 120..]
    );
    assert!(text.contains(
        "        \"name\": \"HS\",\n        \"clearance\": 0.2,\n        \"track_width\": 0.12,"
    ));
    let s = pf.settings();
    assert_eq!(s.net_class("HS").unwrap().priority, Some(3));
    assert_eq!(s.rules.min_clearance(), Some(0.08));

    // Undoing every edit by hand gives the original bytes back.
    let mut rf = NetClass::named("RF");
    rf.clearance = Some(0.125);
    pf.set_net_class(&rf).unwrap();
    assert!(pf.remove_net_class("HS").unwrap());
    let mut patterns = pf.settings().netclass_patterns;
    patterns.pop();
    pf.set_netclass_patterns(&patterns).unwrap();
    pf.set_rule("min_clearance", 0.075).unwrap();
    assert!(pf.remove_text_variable("REV").unwrap());
    assert!(
        pf.bytes() == bytes,
        "{}",
        String::from_utf8_lossy(&pf.bytes())
    );
    assert!(!pf.is_changed());
    assert!(pf.remove_net_class("Default").is_err());
}

#[test]
fn fixture_project_settings() {
    let (name, bytes) = netclass_project().unwrap();
    let s = ProjectFile::parse(&name, &bytes).unwrap().settings();
    let names: Vec<&str> = s.net_classes.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(names, ["Default", "RF", "CLK", "PWR"]);
    let rf = s.net_class("RF").unwrap();
    assert_eq!(
        (rf.clearance, rf.track_width, rf.priority),
        (Some(0.125), Some(0.214), Some(0))
    );
    assert_eq!(rf.diff_pair_width, Some(0.1));
    assert_eq!(s.netclass_patterns.len(), 15);
    assert_eq!(
        s.netclass_patterns[11],
        NetClassPattern {
            pattern: "CLK_?".into(),
            netclass: "CLK".into()
        }
    );
    assert_eq!(s.rules.min_clearance(), Some(0.075));
    assert_eq!(s.rules.min_via_diameter(), Some(0.35));
    assert_eq!(
        s.rules.flags.get("use_height_for_length_calcs"),
        Some(&true)
    );
    assert_eq!(s.track_widths, [0.0, 0.075, 0.1, 0.2]);
    assert_eq!(s.via_dimensions.len(), 1);
    assert_eq!(
        s.rule_severities.get("silk_overlap").map(String::as_str),
        Some("ignore")
    );
    assert_eq!(
        s.sheets,
        [(
            "f989f35d-f184-4d22-9fd6-66b096bc9002".to_string(),
            "Root".to_string()
        )]
    );
    let second = std::fs::read(common::fixtures().join("saved_pro/one_class.kicad_pro")).unwrap();
    let h = ProjectFile::parse("second", &second).unwrap().settings();
    assert_eq!(h.rules.min_clearance(), Some(0.09));
    assert_eq!(h.rules.min_track_width(), Some(0.09));
    assert_eq!(h.net_classes.len(), 1);
    assert_eq!(h.net_classes[0].via_drill, Some(0.2));
    assert!(h.netclass_assignments.is_empty());
}

/// pcbnew loads a board next to the edited project file and reports the edited rules.
#[test]
fn pcbnew_reads_edited_rules() {
    let py = common::kicad_python();
    if !py.is_file() {
        return common::skip("pcbnew_reads_edited_rules", "KiCad's python is absent");
    }
    let (name, bytes) = netclass_project().unwrap();
    let mut pf = ProjectFile::parse(&name, &bytes).unwrap();
    edit_netclass_project(&mut pf);
    let tmp = common::TempDir::new("pcbnew-pro");
    std::fs::write(tmp.0.join("t.kicad_pro"), pf.bytes()).unwrap();
    std::fs::write(
        tmp.0.join("t.kicad_pcb"),
        "(kicad_pcb (version 20241229) (generator \"pcbnew\") (general (thickness 1.6)) (paper \"A4\")\n\
         (layers (0 \"F.Cu\" signal) (2 \"B.Cu\" signal) (25 \"Edge.Cuts\" user)) (setup) (net 0 \"\"))\n",
    )
    .unwrap();
    let script = "import wx\nwx.Log.SetActiveTarget(wx.LogStderr())\nimport sys, pcbnew\n\
        b = pcbnew.LoadBoard(sys.argv[1])\n\
        ds = b.GetDesignSettings()\n\
        ns = ds.m_NetSettings\n\
        print('min', round(pcbnew.ToMM(ds.m_MinClearance), 6))\n\
        for n, c in sorted(ns.GetNetclasses().items(), key=lambda kv: str(kv[0])):\n\
        \x20   print('class', n, round(pcbnew.ToMM(c.GetClearance()), 6), round(pcbnew.ToMM(c.GetTrackWidth()), 6), c.GetPriority())\n\
        print('usb', ns.GetEffectiveNetClass('USB_DP').GetName(), 'clk', ns.GetEffectiveNetClass('CLK_A').GetName())\n\
        print('rev', pcbnew.ExpandTextVars('${REV}', b.GetProject()))\n";
    let out = Command::new(&py)
        .arg("-c")
        .arg(script)
        .arg(tmp.0.join("t.kicad_pcb"))
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    assert!(
        out.status.success(),
        "{}{}",
        stdout,
        String::from_utf8_lossy(&out.stderr)
    );
    println!("{stdout}");
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(
        lines,
        [
            "min 0.08",
            "class CLK 0.1 0.075 1",
            "class HS 0.2 0.12 3",
            "class PWR 0.075 0.3 2",
            "class RF 0.15 0.214 0",
            "usb HS clk CLK",
            "rev B",
        ]
    );
    tmp.done();
}
