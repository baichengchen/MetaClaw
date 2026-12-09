//! The board's layer table and layer sets.

use std::collections::HashMap;

use metaclaw_kicad::{Document, NodeId};

use crate::sx;

/// Index of a layer in `Layers::list` (not KiCad's ordinal).
pub type LayerIdx = u8;

/// A set of layers as a bit mask over `LayerIdx` (at most 128 layers).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct LayerSet(pub u128);

impl LayerSet {
    pub const EMPTY: LayerSet = LayerSet(0);
    pub const ALL: LayerSet = LayerSet(u128::MAX);
    pub fn single(l: LayerIdx) -> LayerSet {
        LayerSet(1u128 << l)
    }
    pub fn insert(&mut self, l: LayerIdx) {
        self.0 |= 1u128 << l;
    }
    pub fn contains(&self, l: LayerIdx) -> bool {
        self.0 & (1u128 << l) != 0
    }
    pub fn intersects(&self, o: LayerSet) -> bool {
        self.0 & o.0 != 0
    }
    pub fn is_empty(&self) -> bool {
        self.0 == 0
    }
    pub fn union(self, o: LayerSet) -> LayerSet {
        LayerSet(self.0 | o.0)
    }
    pub fn iter(&self) -> impl Iterator<Item = LayerIdx> + '_ {
        let bits = self.0;
        (0..128u8).filter(move |&i| bits & (1u128 << i) != 0)
    }
    pub fn len(&self) -> usize {
        self.0.count_ones() as usize
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct LayerInfo {
    /// KiCad's ordinal in the file (KiCad 9+: F.Cu 0, B.Cu 2, In1.Cu 4 ...; earlier: B.Cu 31). -1 for a
    /// layer that items name but the `(layers ...)` table does not declare.
    pub ordinal: i32,
    /// Canonical name as items refer to it ("F.SilkS").
    pub name: String,
    /// "signal", "power", "mixed", "jumper" or "user".
    pub kind: String,
    /// The name the designer gave it ("F.Silkscreen", "Stiffener").
    pub user_name: Option<String>,
    pub node: Option<NodeId>,
    /// Position among copper layers, 0 = top (F.Cu).
    pub copper_index: Option<u8>,
}

impl LayerInfo {
    pub fn is_copper(&self) -> bool {
        self.copper_index.is_some()
    }
    pub fn display_name(&self) -> &str {
        self.user_name.as_deref().unwrap_or(&self.name)
    }
}

#[derive(Clone, Debug, Default)]
pub struct Layers {
    pub list: Vec<LayerInfo>,
    /// Copper layers from top to bottom.
    pub copper: Vec<LayerIdx>,
    by_name: HashMap<String, LayerIdx>,
    pub node: Option<NodeId>,
}

fn copper_rank(name: &str) -> Option<u32> {
    if name == "F.Cu" {
        return Some(0);
    }
    if name == "B.Cu" {
        return Some(u32::MAX);
    }
    let n = name.strip_prefix("In")?.strip_suffix(".Cu")?;
    n.parse::<u32>().ok()
}

impl Layers {
    pub(crate) fn read(doc: &Document, root: NodeId) -> Result<Layers, String> {
        let mut layers = Layers::default();
        if let Some(table) = sx::sub(doc, root, "layers") {
            layers.node = Some(table);
            for l in doc.child_lists(table) {
                let ordinal = doc.i64_at(l, 0).or_else(|| {
                    doc.raw(doc.child(l, 0)?)
                        .and_then(|r| r.parse::<i64>().ok())
                });
                let (Some(ordinal), Some(name)) = (ordinal, sx::str_at(doc, l, 1)) else {
                    continue;
                };
                let kind = sx::str_at(doc, l, 2).unwrap_or_default();
                let user_name = sx::str_at(doc, l, 3);
                let idx = layers.push(LayerInfo {
                    ordinal: ordinal as i32,
                    name: name.clone(),
                    kind,
                    user_name: user_name.clone(),
                    node: Some(l),
                    copper_index: None,
                })?;
                if let Some(u) = user_name {
                    layers.by_name.entry(u).or_insert(idx);
                }
            }
        }
        layers.order_copper();
        Ok(layers)
    }

    fn push(&mut self, info: LayerInfo) -> Result<LayerIdx, String> {
        if let Some(&i) = self.by_name.get(&info.name) {
            return Ok(i);
        }
        if self.list.len() >= 128 {
            return Err(format!("more than 128 layers (at \"{}\")", info.name));
        }
        let i = self.list.len() as LayerIdx;
        self.by_name.insert(info.name.clone(), i);
        self.list.push(info);
        Ok(i)
    }

    fn order_copper(&mut self) {
        let mut cu: Vec<(u32, LayerIdx)> = self
            .list
            .iter()
            .enumerate()
            .filter_map(|(i, l)| copper_rank(&l.name).map(|r| (r, i as LayerIdx)))
            .collect();
        cu.sort();
        self.copper = cu.iter().map(|&(_, i)| i).collect();
        for l in self.list.iter_mut() {
            l.copper_index = None;
        }
        for (k, &i) in self.copper.iter().enumerate() {
            self.list[i as usize].copper_index = Some(k as u8);
        }
    }

    pub fn get(&self, name: &str) -> Option<LayerIdx> {
        self.by_name.get(name).copied()
    }

    pub fn info(&self, l: LayerIdx) -> &LayerInfo {
        &self.list[l as usize]
    }

    pub fn name(&self, l: LayerIdx) -> &str {
        &self.list[l as usize].name
    }

    pub fn is_copper(&self, l: LayerIdx) -> bool {
        self.list
            .get(l as usize)
            .is_some_and(|i| i.copper_index.is_some())
    }

    pub fn copper_set(&self) -> LayerSet {
        let mut s = LayerSet::EMPTY;
        for &l in &self.copper {
            s.insert(l);
        }
        s
    }

    pub fn set_of(&self, names: &[&str]) -> LayerSet {
        let mut s = LayerSet::EMPTY;
        for n in names {
            if let Some(l) = self.get(n) {
                s.insert(l);
            }
        }
        s
    }

    /// A layer named by an item; undeclared names are added (ordinal -1) so nothing is lost.
    pub(crate) fn intern(&mut self, name: &str) -> Result<LayerIdx, String> {
        if let Some(i) = self.get(name) {
            return Ok(i);
        }
        let i = self.push(LayerInfo {
            ordinal: -1,
            name: name.to_string(),
            kind: String::new(),
            user_name: None,
            node: None,
            copper_index: None,
        })?;
        if copper_rank(name).is_some() {
            self.order_copper();
        }
        Ok(i)
    }

    /// Expand the names of a `(layers ...)` list: `*.Cu` (every copper layer of the board), `F&B.Cu`,
    /// `*.Mask` and the other `*.X` forms (F.X and B.X), `*In.Cu` / `In*.Cu` (inner copper).
    pub(crate) fn expand(&mut self, names: &[String]) -> Result<LayerSet, String> {
        let mut s = LayerSet::EMPTY;
        for n in names {
            match n.as_str() {
                "*.Cu" => s = s.union(self.copper_set()),
                "*In.Cu" | "In*.Cu" => {
                    for (k, &l) in self.copper.iter().enumerate() {
                        if k != 0 && k + 1 != self.copper.len() {
                            s.insert(l);
                        }
                    }
                }
                _ if n.starts_with("F&B.") => {
                    let suffix = &n[4..];
                    s.insert(self.intern(&format!("F.{suffix}"))?);
                    s.insert(self.intern(&format!("B.{suffix}"))?);
                }
                _ if n.starts_with("*.") => {
                    let suffix = &n[2..];
                    s.insert(self.intern(&format!("F.{suffix}"))?);
                    s.insert(self.intern(&format!("B.{suffix}"))?);
                }
                _ => s.insert(self.intern(n)?),
            }
        }
        Ok(s)
    }

    /// Copper layers from `a` to `b` inclusive (in stack order, either way round).
    pub fn copper_span(&self, a: LayerIdx, b: LayerIdx) -> LayerSet {
        let (Some(ia), Some(ib)) = (
            self.list.get(a as usize).and_then(|l| l.copper_index),
            self.list.get(b as usize).and_then(|l| l.copper_index),
        ) else {
            return LayerSet::EMPTY;
        };
        let (lo, hi) = (ia.min(ib), ia.max(ib));
        let mut s = LayerSet::EMPTY;
        for k in lo..=hi {
            s.insert(self.copper[k as usize]);
        }
        s
    }

    pub fn names(&self, s: LayerSet) -> Vec<&str> {
        s.iter().map(|l| self.name(l)).collect()
    }
}
