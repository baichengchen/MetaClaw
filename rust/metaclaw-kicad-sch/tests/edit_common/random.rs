//! Random valid commands over whatever a project holds now, for the replay tests.

use metaclaw_kicad_sch::{Mirror, NewLabelKind, Pt, SchCommand, SchEditor, SymbolFlag};

/// splitmix64.
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    pub fn below(&mut self, n: usize) -> usize {
        if n == 0 {
            0
        } else {
            (self.next() % n as u64) as usize
        }
    }
    pub fn pick<'a, T>(&mut self, v: &'a [T]) -> Option<&'a T> {
        if v.is_empty() {
            None
        } else {
            Some(&v[self.below(v.len())])
        }
    }
    pub fn coin(&mut self) -> bool {
        self.next() & 1 == 1
    }
    /// A grid point of the sheet area.
    pub fn point(&mut self) -> Pt {
        Pt::new(
            1.27 * (20 + self.below(300)) as f64,
            1.27 * (20 + self.below(200)) as f64,
        )
    }
    pub fn delta(&mut self) -> Pt {
        Pt::new(
            1.27 * (self.below(21) as f64 - 10.0),
            1.27 * (self.below(21) as f64 - 10.0),
        )
    }
}

const TEXTS: [&str; 5] = ["A", "x \"quoted\" y", "é ü 中", "back\\slash", "two words"];

/// Uuids of the movable items of a file.
fn items(ed: &SchEditor, file: &str, sheets: bool) -> Vec<String> {
    let s = &ed.project().files[file];
    let mut v: Vec<String> = Vec::new();
    v.extend(s.symbols.iter().map(|x| x.uuid.clone()));
    v.extend(s.labels.iter().map(|x| x.uuid.clone()));
    v.extend(s.lines.iter().map(|x| x.uuid.clone()));
    v.extend(s.junctions.iter().map(|x| x.uuid.clone()));
    v.extend(s.no_connects.iter().map(|x| x.uuid.clone()));
    v.extend(s.texts.iter().map(|x| x.uuid.clone()));
    if sheets {
        v.extend(s.sheets.iter().map(|x| x.uuid.clone()));
    }
    v.retain(|u| !u.is_empty());
    v
}

/// A random command for the project as it is; `None` when the chosen kind has no target.
pub fn command(
    ed: &SchEditor,
    rng: &mut Rng,
    k: usize,
    library: Option<(&str, &[&str])>,
) -> Option<SchCommand> {
    let files: Vec<&String> = ed.project().files.keys().collect();
    let file = (*rng.pick(&files)?).clone();
    let sch = &ed.project().files[&file];
    let sym = rng.pick(&sch.symbols).map(|s| s.uuid.clone());
    let f = file.clone();
    Some(match rng.below(21) {
        0 | 1 => {
            let all = items(ed, &file, true);
            let n = 1 + rng.below(3);
            let chosen: Vec<String> = (0..n).filter_map(|_| rng.pick(&all).cloned()).collect();
            if chosen.is_empty() {
                return None;
            }
            SchCommand::Move {
                file: f,
                items: chosen,
                delta: rng.delta(),
                snap: rng.coin().then_some(1.27),
            }
        }
        2 => SchCommand::Rotate {
            file: f,
            symbol: sym?,
            ccw: rng.coin(),
        },
        3 => SchCommand::Mirror {
            file: f,
            symbol: sym?,
            axis: if rng.coin() { Mirror::X } else { Mirror::Y },
        },
        4 => SchCommand::SetField {
            file: f,
            symbol: sym?,
            name: "Value".into(),
            value: format!("{} {k}", rng.pick(&TEXTS)?),
        },
        5 => {
            let s = rng.pick(&sch.symbols)?;
            let inst = rng.pick(&s.instances)?;
            SchCommand::SetReference {
                file: f,
                symbol: s.uuid.clone(),
                path: Some(inst.path.clone()),
                reference: format!("RND{k}"),
            }
        }
        6 => SchCommand::AddField {
            file: f,
            symbol: sym?,
            name: format!("F{k}"),
            value: rng.pick(&TEXTS)?.to_string(),
            visible: rng.coin(),
        },
        7 => {
            let s = rng.pick(&sch.symbols)?;
            let user: Vec<String> = s
                .fields
                .iter()
                .map(|x| x.name.clone())
                .filter(|n| {
                    ![
                        "Reference",
                        "Value",
                        "Footprint",
                        "Datasheet",
                        "Description",
                    ]
                    .contains(&n.as_str())
                })
                .collect();
            SchCommand::RemoveField {
                file: f,
                symbol: s.uuid.clone(),
                name: rng.pick(&user)?.clone(),
            }
        }
        8 => {
            let s = rng.pick(&sch.symbols)?;
            let names: Vec<String> = s.fields.iter().map(|x| x.name.clone()).collect();
            SchCommand::SetFieldVisible {
                file: f,
                symbol: s.uuid.clone(),
                name: rng.pick(&names)?.clone(),
                visible: rng.coin(),
            }
        }
        9 => {
            let flag = *rng.pick(&[
                SymbolFlag::Dnp,
                SymbolFlag::ExcludeFromBom,
                SymbolFlag::ExcludeFromBoard,
                SymbolFlag::ExcludeFromSim,
            ])?;
            SchCommand::SetFlag {
                file: f,
                symbol: sym?,
                flag,
                value: rng.coin(),
            }
        }
        10 => {
            let all = items(ed, &file, rng.below(4) == 0);
            let chosen: Vec<String> = (0..1 + rng.below(2))
                .filter_map(|_| rng.pick(&all).cloned())
                .collect();
            if chosen.is_empty() {
                return None;
            }
            SchCommand::Delete {
                file: f,
                items: chosen,
            }
        }
        11 => {
            let start = rng.point();
            let mut pts = vec![start];
            for _ in 0..1 + rng.below(3) {
                let last = *pts.last()?;
                pts.push(if rng.coin() {
                    Pt::new(last.x + 1.27 * (1 + rng.below(20)) as f64, last.y)
                } else {
                    Pt::new(last.x, last.y + 1.27 * (1 + rng.below(20)) as f64)
                });
            }
            SchCommand::AddWire {
                file: f,
                points: pts,
                bus: false,
            }
        }
        12 => SchCommand::AddJunction {
            file: f,
            at: rng.point(),
        },
        13 => SchCommand::AddNoConnect {
            file: f,
            at: rng.point(),
        },
        14 => {
            let kind = *rng.pick(&[
                NewLabelKind::Local,
                NewLabelKind::Global,
                NewLabelKind::Hierarchical,
            ])?;
            SchCommand::AddLabel {
                file: f,
                kind,
                text: format!("N{k}_{}", rng.pick(&TEXTS)?),
                at: rng.point(),
                angle: 90.0 * rng.below(4) as f64,
                shape: "bidirectional".into(),
            }
        }
        15 => SchCommand::AddText {
            file: f,
            text: rng.pick(&TEXTS)?.to_string(),
            at: rng.point(),
            angle: 0.0,
        },
        16 => {
            let lib = rng.pick(&sch.lib_symbols)?;
            SchCommand::AddSymbol {
                file: f,
                lib_id: lib.id.clone(),
                library: None,
                at: rng.point(),
                angle: 90.0 * rng.below(4) as f64,
                mirror: None,
                unit: 1 + rng.below(lib.unit_count as usize) as u32,
                annotate: rng.below(5) != 0,
            }
        }
        17 => {
            let (nick, names) = library?;
            let name = rng.pick(names)?;
            SchCommand::AddSymbol {
                file: f,
                lib_id: format!("{nick}:{name}"),
                library: Some(nick.to_string()),
                at: rng.point(),
                angle: 0.0,
                mirror: rng.coin().then_some(Mirror::Y),
                unit: 1,
                annotate: true,
            }
        }
        18 => {
            let all = items(ed, &file, false);
            let chosen: Vec<String> = (0..1 + rng.below(2))
                .filter_map(|_| rng.pick(&all).cloned())
                .collect();
            if chosen.is_empty() {
                return None;
            }
            SchCommand::Duplicate {
                file: f,
                items: chosen,
                delta: rng.delta(),
            }
        }
        19 => {
            let l = rng.pick(&sch.labels)?;
            SchCommand::RenameLabel {
                file: f,
                label: l.uuid.clone(),
                text: format!("REN{k}"),
            }
        }
        _ => {
            // On a file that holds sheet symbols.
            let with: Vec<&String> = files
                .iter()
                .copied()
                .filter(|x| !ed.project().files[*x].sheets.is_empty())
                .collect();
            let pf = (*rng.pick(&with)?).clone();
            let sh = rng.pick(&ed.project().files[&pf].sheets)?;
            let at = Pt::new(
                sh.at.x + if rng.coin() { 0.0 } else { sh.size.x },
                sh.at.y + 1.27 * rng.below((sh.size.y / 1.27) as usize + 1) as f64,
            );
            SchCommand::AddSheetPin {
                file: pf.clone(),
                sheet: sh.uuid.clone(),
                name: format!("SP{k}"),
                shape: "passive".into(),
                at,
                label_at: rng.point(),
                label_angle: 0.0,
            }
        }
    })
}
