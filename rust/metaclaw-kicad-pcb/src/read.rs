//! Building the board model from the tree.

use std::collections::HashMap;

use metaclaw_kicad::{Document, NodeId, ParseError, PointList};

use crate::geom::{ARC_TOLERANCE, BBox, Placement, Pt, arc_points};
use crate::layers::{LayerIdx, LayerSet, Layers};
use crate::model::*;
use crate::outline::Outline;
use crate::rules::ProjectRules;
use crate::stackup::Stackup;
use crate::sx;

#[derive(Clone, Debug, PartialEq)]
pub struct BoardError(pub String);

impl std::fmt::Display for BoardError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for BoardError {}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BuildOptions {
    /// Chord tolerance for arcs and circles (mm).
    pub tolerance: f64,
}

impl Default for BuildOptions {
    fn default() -> Self {
        BuildOptions {
            tolerance: ARC_TOLERANCE,
        }
    }
}

struct Builder<'a> {
    doc: &'a Document,
    b: Board,
    net_codes: HashMap<i64, NetIdx>,
    top_ordinals: HashMap<String, usize>,
    tol: f64,
    /// Key of a top-level item without a uuid read on its own (`Board::read_item`).
    key_override: Option<ItemKey>,
}

type Owner<'p> = Option<(u32, &'p Placement)>;

impl Board {
    /// Read a board from its tree with the default options.
    pub fn build(doc: &Document) -> Result<Board, BoardError> {
        Board::build_with(doc, &BuildOptions::default())
    }

    pub fn build_with(doc: &Document, opts: &BuildOptions) -> Result<Board, BoardError> {
        let root = doc.root();
        if !doc.has_head(root, "kicad_pcb") {
            return Err(BoardError(format!(
                "not a KiCad board: the file starts with ({} ...)",
                doc.head(root).unwrap_or("")
            )));
        }
        let layers = Layers::read(doc, root).map_err(BoardError)?;
        let mut bl = Builder {
            doc,
            b: Board {
                tolerance: opts.tolerance,
                layers,
                ..Board::default()
            },
            net_codes: HashMap::new(),
            top_ordinals: HashMap::new(),
            tol: opts.tolerance,
            key_override: None,
        };
        bl.b.nets.push(Net::default());
        bl.b.net_index.insert(String::new(), 0);
        bl.b.stackup = Stackup::read(doc, root, &bl.b.layers);
        bl.read_all(root)?;
        let mut b = bl.b;
        b.finish();
        Ok(b)
    }

    /// Set every net's effective class from the project rules.
    pub fn apply_rules(&mut self, rules: &ProjectRules) {
        for n in self.nets.iter_mut().skip(1) {
            n.class = Some(rules.effective(&n.name));
        }
    }

    /// The points of a zone fill, decoded from the tree now (fills are not decoded while building).
    pub fn fill_point_list(&self, doc: &Document, fill: &FillRef) -> Result<PointList, ParseError> {
        doc.read_points(fill.pts)
    }

    /// The ring of a zone fill (KiCad writes each filled polygon as one ring whose holes are joined to the
    /// outline by zero-width cuts).
    pub fn fill_points(&self, doc: &Document, fill: &FillRef) -> Vec<Pt> {
        sx::polyline(doc, fill.pts, self.tolerance)
    }

    fn finish(&mut self) {
        // Group members resolved by key.
        for gi in 0..self.groups.len() {
            let items: Vec<ItemRef> = self.groups[gi]
                .members
                .iter()
                .filter_map(|k| self.keys.get(k).copied())
                .collect();
            self.groups[gi].items = items;
        }
        for fi in 0..self.footprints.len() {
            self.footprint_bbox(fi);
        }
        self.rebuild_outline();
    }

    pub(crate) fn footprint_bbox(&mut self, fi: usize) {
        let mut bb = BBox::empty();
        let f = &self.footprints[fi];
        for p in &self.pads[f.pads.start as usize..f.pads.end as usize] {
            let r = p.size.0.max(p.size.1) / 2.0 + p.offset.x.abs().max(p.offset.y.abs());
            bb.union(&BBox::around(p.pos, r));
        }
        for g in &self.graphics[f.graphics.start as usize..f.graphics.end as usize] {
            bb.union(&g.shape.bbox().inflate(g.width / 2.0));
        }
        if bb.is_empty() {
            bb = BBox::around(f.at, 0.0);
        }
        self.footprints[fi].bbox = bb;
    }

    /// The outline from the live Edge.Cuts graphics.
    pub(crate) fn rebuild_outline(&mut self) {
        let edge = self.layers.get("Edge.Cuts");
        let shapes: Vec<(u32, &Shape)> = self
            .graphics
            .iter()
            .enumerate()
            .filter(|(i, g)| Some(g.layer) == edge && self.live(ItemKind::Graphic, *i))
            .map(|(i, g)| (i as u32, &g.shape))
            .collect();
        self.outline = Outline::build(&shapes, self.tolerance);
    }

    /// Read one top-level item (a footprint, track, via, zone, graphic, text, dimension or group) into a
    /// board of its own that shares this board's layers and nets: its lists hold only that item (and a
    /// footprint's children), indexed from 0; nets it names that this board lacks are appended after this
    /// board's. `key` is used for an item without a uuid. Takes the layers and nets out of `self` while it
    /// reads and gives back the read board's (a superset); `self` keeps everything else.
    pub(crate) fn read_item(
        &mut self,
        doc: &Document,
        node: NodeId,
        key: Option<ItemKey>,
    ) -> Result<Board, BoardError> {
        let mut net_codes = HashMap::new();
        for (i, n) in self.nets.iter().enumerate() {
            if let Some(c) = n.code {
                net_codes.insert(c as i64, i as NetIdx);
            }
        }
        let mut bl = Builder {
            doc,
            b: Board {
                tolerance: self.tolerance,
                layers: std::mem::take(&mut self.layers),
                nets: std::mem::take(&mut self.nets),
                net_index: std::mem::take(&mut self.net_index),
                ..Board::default()
            },
            net_codes,
            top_ordinals: HashMap::new(),
            tol: self.tolerance,
            key_override: key,
        };
        let r = bl.read_one(node);
        let mut b = bl.b;
        self.layers = std::mem::take(&mut b.layers);
        self.nets = std::mem::take(&mut b.nets);
        self.net_index = std::mem::take(&mut b.net_index);
        r?;
        for gi in 0..b.groups.len() {
            b.groups[gi].items.clear();
        }
        for fi in 0..b.footprints.len() {
            b.footprint_bbox(fi);
        }
        Ok(b)
    }
}

fn layer_list(doc: &Document, node: NodeId) -> Vec<String> {
    sx::atoms(doc, node)
}

impl Builder<'_> {
    fn err<T>(&self, node: NodeId, what: &str) -> Result<T, BoardError> {
        Err(BoardError(format!(
            "{what} at {}",
            self.doc.describe_path(node)
        )))
    }

    fn layer(&mut self, name: &str) -> Result<LayerIdx, BoardError> {
        self.b.layers.intern(name).map_err(BoardError)
    }

    fn layers_in(&mut self, k: &sx::Kids) -> Result<LayerSet, BoardError> {
        let doc = self.doc;
        let mut s = LayerSet::EMPTY;
        if let Some(l) = k.get("layers") {
            s = self
                .b
                .layers
                .expand(&layer_list(doc, l))
                .map_err(BoardError)?;
        }
        if let Some(l) = k.str("layer") {
            s = s.union(
                self.b
                    .layers
                    .expand(std::slice::from_ref(&l))
                    .map_err(BoardError)?,
            );
        }
        Ok(s)
    }

    fn net_name(&mut self, name: &str, code: Option<i64>) -> NetIdx {
        if let Some(&i) = self.b.net_index.get(name) {
            if let (Some(c), true) = (code, self.b.nets[i as usize].code.is_none()) {
                self.b.nets[i as usize].code = Some(c as i32);
                self.net_codes.insert(c, i);
            }
            return i;
        }
        let i = self.b.nets.len() as NetIdx;
        self.b.nets.push(Net {
            name: name.to_string(),
            code: code.map(|c| c as i32),
            node: None,
            class: None,
        });
        self.b.net_index.insert(name.to_string(), i);
        if let Some(c) = code {
            self.net_codes.insert(c, i);
        }
        i
    }

    /// The net of an item: `(net "name")` (KiCad 10), `(net code "name")`, `(net code)` with the file's net
    /// table, or `(net_name "name")` of an older zone.
    fn net_in(&mut self, net: Option<NodeId>, net_name: Option<NodeId>) -> NetIdx {
        let doc = self.doc;
        let name_of = |l: Option<NodeId>| l.and_then(|l| doc.str_at(l, 1));
        if let Some(n) = net {
            if doc.len(n) >= 3 {
                let code = doc.i64_at(n, 1);
                let name = doc.str_at(n, 2).unwrap_or_default();
                return self.net_name(&name, code);
            }
            if let Some(a) = doc.atom_at(n, 1) {
                if doc.is_quoted(a) {
                    let name = doc.value(a).unwrap_or_default();
                    return self.net_name(&name, None);
                }
                if let Some(code) = doc.i64_at(n, 1) {
                    if let Some(&i) = self.net_codes.get(&code) {
                        return i;
                    }
                    if code == 0 {
                        return 0;
                    }
                    if let Some(nn) = name_of(net_name) {
                        return self.net_name(&nn, Some(code));
                    }
                    return self.net_name(&format!("<net {code}>"), Some(code));
                }
                let name = doc.value(a).unwrap_or_default();
                return self.net_name(&name, None);
            }
        }
        if let Some(nn) = name_of(net_name) {
            return self.net_name(&nn, None);
        }
        0
    }

    fn register(&mut self, key: ItemKey, r: ItemRef) -> ItemKey {
        if self.b.keys.contains_key(&key) {
            self.b.duplicate_keys.push(key.clone());
            let text = key.to_string();
            let mut k = 2;
            loop {
                let alt = ItemKey::Derived(format!("{text}~{k}"));
                if !self.b.keys.contains_key(&alt) {
                    self.b.keys.insert(alt.clone(), r);
                    return alt;
                }
                k += 1;
            }
        }
        self.b.keys.insert(key.clone(), r);
        key
    }

    /// The uuid, or `<parent>/<head>#<n>` for the n-th item of that head under the same parent.
    fn key_for(
        &mut self,
        uuid: Option<ItemKey>,
        parent: Option<&ItemKey>,
        head: &str,
        ordinal: usize,
        r: ItemRef,
    ) -> ItemKey {
        let key = match uuid {
            Some(u) => u,
            None if parent.is_none() && self.key_override.is_some() => self
                .key_override
                .clone()
                .unwrap_or(ItemKey::Derived(String::new())),
            None => ItemKey::Derived(match parent {
                Some(p) => format!("{p}/{head}#{ordinal}"),
                None => format!("{head}#{ordinal}"),
            }),
        };
        self.register(key, r)
    }

    fn top_ordinal(&mut self, head: &str) -> usize {
        let n = self.top_ordinals.entry(head.to_string()).or_insert(0);
        *n += 1;
        *n - 1
    }

    fn read_all(&mut self, root: NodeId) -> Result<(), BoardError> {
        let doc = self.doc;
        // The net table comes before the items that use its codes.
        for n in doc.lists_with_head(root, "net") {
            if let (Some(code), Some(name)) = (doc.i64_at(n, 1), sx::str_at(doc, n, 2)) {
                let i = if code == 0 && name.is_empty() {
                    0
                } else {
                    self.net_name(&name, Some(code))
                };
                self.net_codes.insert(code, i);
                self.b.nets[i as usize].node = Some(n);
                if i != 0 {
                    self.b.nets[i as usize].code = Some(code as i32);
                }
            }
        }
        let children: Vec<NodeId> = doc.child_lists(root).collect();
        for c in children {
            let Some(head) = doc.head(c) else { continue };
            match head {
                "version" => self.b.version = doc.i64_at(c, 1),
                "generator" => self.b.generator = sx::str_at(doc, c, 1),
                "generator_version" => self.b.generator_version = sx::str_at(doc, c, 1),
                "general" => self.b.thickness = sx::sub_num(doc, c, "thickness"),
                "paper" | "page" => self.b.paper = sx::str_at(doc, c, 1),
                "title_block" => self.title_block(c),
                "setup" => self.setup(c),
                "footprint" | "module" => self.footprint(c)?,
                "segment" | "arc" => self.track(c, head == "arc")?,
                "via" => self.via(c)?,
                "zone" => {
                    let o = self.top_ordinal("zone");
                    self.zone(c, None, None, o)?
                }
                "gr_line" | "gr_arc" | "gr_circle" | "gr_rect" | "gr_poly" | "gr_curve"
                | "gr_bezier" => {
                    let o = self.top_ordinal(head);
                    self.graphic(c, head, None, None, o)?
                }
                "gr_text" | "gr_text_box" => {
                    let o = self.top_ordinal(head);
                    let kind = if head == "gr_text" {
                        TextKind::Board
                    } else {
                        TextKind::TextBox
                    };
                    self.text(c, head, kind, None, None, o)?;
                }
                "dimension" => {
                    let o = self.top_ordinal(head);
                    self.dimension(c, None, None, o)?
                }
                "group" => self.group(c),
                _ => {}
            }
        }
        Ok(())
    }

    fn read_one(&mut self, c: NodeId) -> Result<(), BoardError> {
        let Some(head) = self.doc.head(c) else {
            return Ok(());
        };
        match head {
            "footprint" | "module" => self.footprint(c)?,
            "segment" | "arc" => self.track(c, head == "arc")?,
            "via" => self.via(c)?,
            "zone" => self.zone(c, None, None, 0)?,
            "gr_line" | "gr_arc" | "gr_circle" | "gr_rect" | "gr_poly" | "gr_curve"
            | "gr_bezier" => self.graphic(c, head, None, None, 0)?,
            "gr_text" | "gr_text_box" => {
                let kind = if head == "gr_text" {
                    TextKind::Board
                } else {
                    TextKind::TextBox
                };
                self.text(c, head, kind, None, None, 0)?;
            }
            "dimension" => self.dimension(c, None, None, 0)?,
            "group" => self.group(c),
            _ => {}
        }
        Ok(())
    }

    fn title_block(&mut self, c: NodeId) {
        let doc = self.doc;
        let t = &mut self.b.title_block;
        t.node = Some(c);
        for l in doc.child_lists(c) {
            match doc.head(l) {
                Some("title") => t.title = sx::str_at(doc, l, 1),
                Some("date") => t.date = sx::str_at(doc, l, 1),
                Some("rev") => t.rev = sx::str_at(doc, l, 1),
                Some("company") => t.company = sx::str_at(doc, l, 1),
                Some("comment") => {
                    if let (Some(n), Some(s)) = (doc.i64_at(l, 1), sx::str_at(doc, l, 2)) {
                        t.comments.push((n, s));
                    }
                }
                _ => {}
            }
        }
    }

    fn setup(&mut self, c: NodeId) {
        let doc = self.doc;
        let s = &mut self.b.setup;
        s.node = Some(c);
        for l in doc.child_lists(c) {
            match doc.head(l) {
                Some("pad_to_mask_clearance") => s.pad_to_mask_clearance = sx::num(doc, l, 1),
                Some("solder_mask_min_width") => s.solder_mask_min_width = sx::num(doc, l, 1),
                Some("pad_to_paste_clearance") => s.pad_to_paste_clearance = sx::num(doc, l, 1),
                Some("pad_to_paste_clearance_ratio") => {
                    s.pad_to_paste_clearance_ratio = sx::num(doc, l, 1)
                }
                Some("allow_soldermask_bridges_in_footprints") => {
                    s.allow_soldermask_bridges_in_footprints = Some(sx::flag_of(doc, l))
                }
                Some("aux_axis_origin") => s.aux_axis_origin = sx::xy(doc, l),
                Some("grid_origin") => s.grid_origin = sx::xy(doc, l),
                Some("tenting") => {
                    let front = sx::sub_flag(doc, l, "front");
                    let back = sx::sub_flag(doc, l, "back");
                    s.tenting = match (front, back) {
                        (Some(f), Some(b)) => Some((f, b)),
                        _ => Some((
                            sx::has_symbol(doc, l, "front"),
                            sx::has_symbol(doc, l, "back"),
                        )),
                    };
                }
                _ => {}
            }
        }
    }

    fn locked(&self, node: NodeId, k: &sx::Kids) -> bool {
        sx::has_symbol(self.doc, node, "locked") || k.flag("locked") == Some(true)
    }

    fn track(&mut self, c: NodeId, arc: bool) -> Result<(), BoardError> {
        let k = sx::Kids::of(self.doc, c);
        let (Some(start), Some(end)) = (k.xy("start"), k.xy("end")) else {
            return self.err(c, "track without start or end");
        };
        let mid = if arc { k.xy("mid") } else { None };
        let layer = match k.cow("layer") {
            Some(n) => self.layer(&n)?,
            None => return self.err(c, "track without layer"),
        };
        let net = self.net_in(k.get("net"), None);
        let idx = self.b.tracks.len() as u32;
        let head = if arc { "arc" } else { "segment" };
        let o = self.top_ordinal(head);
        let key = self.key_for(
            k.uuid(),
            None,
            head,
            o,
            ItemRef {
                kind: ItemKind::Track,
                index: idx,
            },
        );
        self.b.tracks.push(Track {
            node: c,
            key,
            start,
            mid: if arc {
                Some(mid.unwrap_or(start.plus(end).scale(0.5)))
            } else {
                None
            },
            end,
            width: k.num("width").unwrap_or(0.0),
            layer,
            net,
            locked: self.locked(c, &k),
        });
        Ok(())
    }

    fn via(&mut self, c: NodeId) -> Result<(), BoardError> {
        let doc = self.doc;
        let k = sx::Kids::of(doc, c);
        let Some(at) = k.xy("at") else {
            return self.err(c, "via without position");
        };
        let names = k
            .get("layers")
            .map(|l| layer_list(doc, l))
            .unwrap_or_default();
        let cu = self.b.layers.copper.clone();
        let (from, to) = match names.as_slice() {
            [a, b, ..] => (self.layer(a)?, self.layer(b)?),
            _ => match (cu.first(), cu.last()) {
                (Some(&a), Some(&b)) => (a, b),
                _ => (self.layer("F.Cu")?, self.layer("B.Cu")?),
            },
        };
        let span = self.b.layers.copper_span(from, to);
        let outer = |l: LayerIdx| cu.first() == Some(&l) || cu.last() == Some(&l);
        let kind = if sx::has_symbol(doc, c, "micro") {
            ViaKind::Micro
        } else if sx::has_symbol(doc, c, "buried") {
            ViaKind::Buried
        } else if sx::has_symbol(doc, c, "blind") {
            if outer(from) || outer(to) {
                ViaKind::Blind
            } else {
                ViaKind::Buried
            }
        } else {
            ViaKind::Through
        };
        let net = self.net_in(k.get("net"), None);
        let idx = self.b.vias.len() as u32;
        let o = self.top_ordinal("via");
        let key = self.key_for(
            k.uuid(),
            None,
            "via",
            o,
            ItemRef {
                kind: ItemKind::Via,
                index: idx,
            },
        );
        let flag = |h: &str| k.flag(h).unwrap_or(false) || sx::has_symbol(doc, c, h);
        self.b.vias.push(Via {
            node: c,
            key,
            kind,
            at,
            size: k.num("size").unwrap_or(0.0),
            drill: k.num("drill").unwrap_or(0.0),
            from,
            to,
            span,
            net,
            locked: self.locked(c, &k),
            free: flag("free"),
            remove_unused_layers: flag("remove_unused_layers"),
            keep_end_layers: flag("keep_end_layers"),
        });
        Ok(())
    }

    fn width_of(&self, k: &sx::Kids) -> f64 {
        k.get("stroke")
            .and_then(|s| sx::sub_num(self.doc, s, "width"))
            .or_else(|| k.num("width"))
            .unwrap_or(0.0)
    }

    fn fill_of(&self, k: &sx::Kids, poly: bool) -> bool {
        let doc = self.doc;
        match k.get("fill") {
            Some(f) => !matches!(
                doc.child(f, 1).and_then(|a| doc.raw(a)),
                Some("none") | Some("no")
            ),
            None => poly,
        }
    }

    /// The geometry of a `gr_*` / `fp_*` shape in the frame it is written in.
    fn shape(&self, k: &sx::Kids, kind: &str) -> Option<Shape> {
        let doc = self.doc;
        Some(match kind {
            "line" => Shape::Line {
                a: k.xy("start")?,
                b: k.xy("end")?,
            },
            "arc" => {
                let start = k.xy("start")?;
                let end = k.xy("end")?;
                match k.xy("mid") {
                    Some(mid) => Shape::Arc { start, mid, end },
                    None => {
                        // KiCad 5 form: (start centre) (end first point) (angle sweep).
                        let sweep = k.num("angle")?;
                        let center = start;
                        let first = end;
                        let mid = first.minus(center).rotated(-sweep / 2.0).plus(center);
                        let last = first.minus(center).rotated(-sweep).plus(center);
                        Shape::Arc {
                            start: first,
                            mid,
                            end: last,
                        }
                    }
                }
            }
            "circle" => {
                let center = k.xy("center")?;
                let end = k.xy("end")?;
                Shape::Circle {
                    center,
                    radius: center.dist(end),
                }
            }
            "rect" => Shape::Rect {
                a: k.xy("start")?,
                b: k.xy("end")?,
            },
            "poly" => Shape::Poly {
                points: sx::polyline(doc, k.get("pts")?, self.tol),
            },
            "curve" | "bezier" => {
                let p = sx::polyline(doc, k.get("pts")?, self.tol);
                if p.len() < 4 {
                    return None;
                }
                Shape::Bezier {
                    points: [p[0], p[1], p[2], p[3]],
                }
            }
            _ => return None,
        })
    }

    fn graphic(
        &mut self,
        c: NodeId,
        head: &str,
        owner: Owner,
        parent_key: Option<&ItemKey>,
        ordinal: usize,
    ) -> Result<(), BoardError> {
        let kind = &head[3..];
        let k = sx::Kids::of(self.doc, c);
        let Some(local) = self.shape(&k, kind) else {
            return Ok(());
        };
        let Some(layer) = k.cow("layer") else {
            return Ok(());
        };
        let layer = self.layer(&layer)?;
        let shape = match owner {
            Some((_, p)) => local.placed(p),
            None => local.clone(),
        };
        let idx = self.b.graphics.len() as u32;
        let key = self.key_for(
            k.uuid(),
            parent_key,
            head,
            ordinal,
            ItemRef {
                kind: ItemKind::Graphic,
                index: idx,
            },
        );
        let net = match k.get("net") {
            Some(n) => self.net_in(Some(n), None),
            None => 0,
        };
        self.b.graphics.push(Graphic {
            node: c,
            key,
            owner: owner.map(|o| o.0),
            head: static_head(head),
            layer,
            local,
            shape,
            width: self.width_of(&k),
            fill: self.fill_of(&k, kind == "poly"),
            net,
            locked: self.locked(c, &k),
        });
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn text(
        &mut self,
        c: NodeId,
        head: &str,
        kind: TextKind,
        owner: Owner,
        parent_key: Option<&ItemKey>,
        ordinal: usize,
    ) -> Result<Option<u32>, BoardError> {
        let doc = self.doc;
        let k = sx::Kids::of(doc, c);
        // Value index: gr_text "t", fp_text kind "t", property "name" "t".
        let value_at = match kind {
            TextKind::Footprint(_) | TextKind::Property(_) => 2,
            _ => 1,
        };
        let text = sx::str_at(doc, c, value_at).unwrap_or_default();
        let at = k.get("at");
        let local = at.and_then(|a| sx::xy(doc, a)).unwrap_or_default();
        let angle = at.and_then(|a| sx::num(doc, a, 3)).unwrap_or(0.0);
        let layer_node = k.get("layer");
        let Some(layer_name) = layer_node.and_then(|l| sx::str_at(doc, l, 1)) else {
            return Ok(None);
        };
        let layer = self.layer(&layer_name)?;
        let knockout = layer_node.is_some_and(|l| sx::has_symbol(doc, l, "knockout"));
        let effects = k.get("effects");
        let font = effects.and_then(|e| sx::sub(doc, e, "font"));
        let size = font
            .and_then(|f| sx::sub(doc, f, "size"))
            .and_then(|s| Some((sx::num(doc, s, 2)?, sx::num(doc, s, 1)?)))
            .unwrap_or((1.0, 1.0));
        let thickness = font.and_then(|f| sx::sub_num(doc, f, "thickness"));
        let bold = font.is_some_and(|f| {
            sx::sub_flag(doc, f, "bold") == Some(true) || sx::has_symbol(doc, f, "bold")
        });
        let italic = font.is_some_and(|f| {
            sx::sub_flag(doc, f, "italic") == Some(true) || sx::has_symbol(doc, f, "italic")
        });
        let face = font.and_then(|f| sx::sub_str(doc, f, "face"));
        let justify = effects
            .and_then(|e| sx::sub(doc, e, "justify"))
            .map(|j| sx::atoms(doc, j))
            .unwrap_or_default();
        let hidden = k.flag("hide") == Some(true)
            || sx::has_symbol(doc, c, "hide")
            || effects.is_some_and(|e| {
                sx::sub_flag(doc, e, "hide") == Some(true) || sx::has_symbol(doc, e, "hide")
            });
        let mut box_points = Vec::new();
        if matches!(kind, TextKind::TextBox) {
            if let Some(p) = k.get("pts") {
                box_points = sx::polyline(doc, p, self.tol);
            } else if let (Some(a), Some(b)) = (k.xy("start"), k.xy("end")) {
                box_points = vec![a, Pt::new(b.x, a.y), b, Pt::new(a.x, b.y)];
            }
        }
        let (pos, box_points) = match owner {
            Some((_, p)) => (
                p.apply(local),
                box_points.iter().map(|&q| p.apply(q)).collect(),
            ),
            None => (local, box_points),
        };
        let idx = self.b.texts.len() as u32;
        let key_head = match &kind {
            TextKind::Property(n) => format!("property:{n}"),
            TextKind::Footprint(k) => format!("fp_text:{k}"),
            _ => head.to_string(),
        };
        let key = self.key_for(
            k.uuid(),
            parent_key,
            &key_head,
            ordinal,
            ItemRef {
                kind: ItemKind::Text,
                index: idx,
            },
        );
        self.b.texts.push(Text {
            node: c,
            key,
            owner: owner.map(|o| o.0),
            kind,
            text,
            local,
            pos,
            angle,
            layer,
            size,
            thickness,
            bold,
            italic,
            face,
            justify,
            hidden,
            knockout,
            box_points,
        });
        Ok(Some(idx))
    }

    fn dimension(
        &mut self,
        c: NodeId,
        owner: Owner,
        parent_key: Option<&ItemKey>,
        ordinal: usize,
    ) -> Result<(), BoardError> {
        let doc = self.doc;
        let k = sx::Kids::of(doc, c);
        let Some(layer) = k.cow("layer") else {
            return Ok(());
        };
        let layer = self.layer(&layer)?;
        let points = k
            .get("pts")
            .map(|p| sx::polyline(doc, p, self.tol))
            .unwrap_or_default();
        let idx = self.b.dimensions.len() as u32;
        let key = self.key_for(
            k.uuid(),
            parent_key,
            "dimension",
            ordinal,
            ItemRef {
                kind: ItemKind::Dimension,
                index: idx,
            },
        );
        self.b.dimensions.push(Dimension {
            node: c,
            key,
            owner: owner.map(|o| o.0),
            kind: k
                .get("type")
                .and_then(|t| doc.raw(doc.child(t, 1)?).map(String::from))
                .unwrap_or_default(),
            layer,
            points,
            height: k.num("height"),
            text: k.get("gr_text").and_then(|t| sx::str_at(doc, t, 1)),
        });
        Ok(())
    }

    fn group(&mut self, c: NodeId) {
        let doc = self.doc;
        let k = sx::Kids::of(doc, c);
        let idx = self.b.groups.len() as u32;
        let o = self.top_ordinal("group");
        let key = match k.uuid().or_else(|| {
            k.str("id")
                .filter(|s| !s.is_empty())
                .map(|s| ItemKey::parse(&s))
        }) {
            Some(u) => u,
            None => self
                .key_override
                .clone()
                .unwrap_or_else(|| ItemKey::Derived(format!("group#{o}"))),
        };
        let key = self.register(
            key,
            ItemRef {
                kind: ItemKind::Group,
                index: idx,
            },
        );
        let name = doc
            .atom_at(c, 1)
            .and_then(|a| doc.value(a))
            .map(|v| v.into_owned())
            .filter(|s| !s.is_empty());
        self.b.groups.push(Group {
            node: c,
            key,
            name,
            locked: self.locked(c, &k),
            members: k
                .get("members")
                .map(|m| {
                    sx::atoms(doc, m)
                        .iter()
                        .map(|a| ItemKey::parse(a))
                        .collect()
                })
                .unwrap_or_default(),
            items: Vec::new(),
        });
    }

    fn zone(
        &mut self,
        c: NodeId,
        owner: Owner,
        parent_key: Option<&ItemKey>,
        ordinal: usize,
    ) -> Result<(), BoardError> {
        let doc = self.doc;
        let k = sx::Kids::of(doc, c);
        let net = self.net_in(k.get("net"), k.get("net_name"));
        let layers = self.layers_in(&k)?;
        let mut z = Zone {
            node: c,
            key: ItemKey::Derived(String::new()),
            owner: owner.map(|o| o.0),
            net,
            layers,
            name: None,
            priority: 0,
            polygons: Vec::new(),
            keepout: None,
            connect_pads: None,
            connect_clearance: None,
            min_thickness: None,
            hatch: None,
            fill: ZoneFillSettings::default(),
            fills: Vec::new(),
            locked: self.locked(c, &k),
            bbox: BBox::empty(),
        };
        let children: Vec<NodeId> = doc.child_lists(c).collect();
        for l in children {
            match doc.head(l) {
                Some("name") => z.name = sx::str_at(doc, l, 1),
                Some("priority") => z.priority = doc.i64_at(l, 1).unwrap_or(0),
                Some("hatch") => {
                    z.hatch = Some((
                        sx::str_at(doc, l, 1).unwrap_or_default(),
                        sx::num(doc, l, 2).unwrap_or(0.0),
                    ))
                }
                Some("connect_pads") => {
                    z.connect_pads = doc.atom_at(l, 1).and_then(|a| doc.raw(a)).map(String::from);
                    z.connect_clearance = sx::sub_num(doc, l, "clearance");
                }
                Some("min_thickness") => z.min_thickness = sx::num(doc, l, 1),
                Some("keepout") => {
                    let na = |h: &str| {
                        sx::sub(doc, l, h).and_then(|x| doc.raw(doc.child(x, 1)?))
                            == Some("not_allowed")
                    };
                    z.keepout = Some(Keepout {
                        tracks: na("tracks"),
                        vias: na("vias"),
                        pads: na("pads"),
                        copperpour: na("copperpour"),
                        footprints: na("footprints"),
                    });
                }
                Some("fill") => {
                    let f = &mut z.fill;
                    f.filled = doc.child(l, 1).and_then(|a| doc.raw(a)) == Some("yes");
                    f.mode = sx::sub(doc, l, "mode").and_then(|m| sx::str_at(doc, m, 1));
                    f.thermal_gap = sx::sub_num(doc, l, "thermal_gap");
                    f.thermal_bridge_width = sx::sub_num(doc, l, "thermal_bridge_width");
                    f.smoothing = sx::sub(doc, l, "smoothing").and_then(|m| sx::str_at(doc, m, 1));
                    f.radius = sx::sub_num(doc, l, "radius");
                    f.island_removal_mode =
                        sx::sub(doc, l, "island_removal_mode").and_then(|m| doc.i64_at(m, 1));
                    f.island_area_min = sx::sub_num(doc, l, "island_area_min");
                    f.hatch_thickness = sx::sub_num(doc, l, "hatch_thickness");
                    f.hatch_gap = sx::sub_num(doc, l, "hatch_gap");
                    f.hatch_orientation = sx::sub_num(doc, l, "hatch_orientation");
                }
                Some("polygon") => {
                    // Footprint zones are written in board coordinates, like board zones.
                    if let Some(p) = sx::sub(doc, l, "pts") {
                        let ring = sx::polyline(doc, p, self.tol);
                        for &q in &ring {
                            z.bbox.add(q);
                        }
                        z.polygons.push(ring);
                    }
                }
                Some("filled_polygon") => {
                    let (Some(pts), Some(ln)) =
                        (sx::sub(doc, l, "pts"), sx::sub_str(doc, l, "layer"))
                    else {
                        continue;
                    };
                    let layer = self.layer(&ln)?;
                    z.fills.push(FillRef {
                        node: l,
                        pts,
                        layer,
                        island: sx::sub(doc, l, "island").is_some(),
                    });
                }
                _ => {}
            }
        }
        let idx = self.b.zones.len() as u32;
        z.key = self.key_for(
            k.uuid(),
            parent_key,
            "zone",
            ordinal,
            ItemRef {
                kind: ItemKind::Zone,
                index: idx,
            },
        );
        self.b.zones.push(z);
        Ok(())
    }

    fn model(&self, m: NodeId) -> Model3d {
        let doc = self.doc;
        let offset = sx::sub_xyz(doc, m, "offset")
            .or_else(|| sx::sub_xyz(doc, m, "at").map(|v| v.map(|x| x * 25.4)))
            .unwrap_or([0.0; 3]);
        Model3d {
            node: m,
            path: sx::str_at(doc, m, 1).unwrap_or_default(),
            offset,
            scale: sx::sub_xyz(doc, m, "scale").unwrap_or([1.0; 3]),
            rotate: sx::sub_xyz(doc, m, "rotate").unwrap_or([0.0; 3]),
            hide: sx::has_symbol(doc, m, "hide") || sx::sub_flag(doc, m, "hide") == Some(true),
            opacity: sx::sub_num(doc, m, "opacity"),
        }
    }

    fn footprint(&mut self, f: NodeId) -> Result<(), BoardError> {
        let doc = self.doc;
        let k = sx::Kids::of(doc, f);
        let fi = self.b.footprints.len() as u32;
        let o = self.top_ordinal("footprint");
        let at_node = k.get("at");
        let at = at_node.and_then(|a| sx::xy(doc, a)).unwrap_or_default();
        let rotation = at_node.and_then(|a| sx::num(doc, a, 3)).unwrap_or(0.0);
        let layer_name = k.str("layer").unwrap_or_else(|| "F.Cu".into());
        let layer = self.layer(&layer_name)?;
        let side = if layer_name.starts_with("B.") {
            Side::Back
        } else {
            Side::Front
        };
        let place = Placement::new(at, rotation);
        let key = self.key_for(
            k.uuid(),
            None,
            "footprint",
            o,
            ItemRef {
                kind: ItemKind::Footprint,
                index: fi,
            },
        );
        let mut fp = Footprint {
            node: f,
            key: key.clone(),
            lib_id: sx::str_at(doc, f, 1).unwrap_or_default(),
            reference: String::new(),
            value: String::new(),
            properties: Vec::new(),
            descr: None,
            tags: None,
            at,
            rotation,
            side,
            layer,
            locked: self.locked(f, &k),
            placed: sx::has_symbol(doc, f, "placed") || k.flag("placed") == Some(true),
            attributes: Attributes::default(),
            path: None,
            sheetname: None,
            sheetfile: None,
            clearance: None,
            solder_mask_margin: None,
            solder_paste_margin: None,
            solder_paste_margin_ratio: None,
            zone_connect: None,
            net_tie_pad_groups: Vec::new(),
            pads: 0..0,
            graphics: 0..0,
            texts: 0..0,
            zones: Vec::new(),
            dimensions: Vec::new(),
            models: Vec::new(),
            bbox: BBox::empty(),
        };
        let pads0 = self.b.pads.len() as u32;
        let graphics0 = self.b.graphics.len() as u32;
        let texts0 = self.b.texts.len() as u32;
        let mut ordinals: HashMap<String, usize> = HashMap::new();
        let mut next = |h: &str| {
            let n = ordinals.entry(h.to_string()).or_insert(0);
            *n += 1;
            *n - 1
        };
        let owner = Some((fi, &place));
        let children: Vec<NodeId> = doc.child_lists(f).collect();
        for c in children {
            let Some(head) = doc.head(c) else { continue };
            match head {
                "descr" => fp.descr = sx::str_at(doc, c, 1),
                "tags" => fp.tags = sx::str_at(doc, c, 1),
                "path" => fp.path = sx::str_at(doc, c, 1),
                "sheetname" => fp.sheetname = sx::str_at(doc, c, 1),
                "sheetfile" => fp.sheetfile = sx::str_at(doc, c, 1),
                "clearance" => fp.clearance = sx::num(doc, c, 1),
                "solder_mask_margin" => fp.solder_mask_margin = sx::num(doc, c, 1),
                "solder_paste_margin" => fp.solder_paste_margin = sx::num(doc, c, 1),
                "solder_paste_margin_ratio" | "solder_paste_ratio" => {
                    fp.solder_paste_margin_ratio = sx::num(doc, c, 1)
                }
                "zone_connect" => fp.zone_connect = doc.i64_at(c, 1),
                "net_tie_pad_groups" => {
                    fp.net_tie_pad_groups = sx::atoms(doc, c)
                        .iter()
                        .map(|g| {
                            g.split(',')
                                .map(|s| s.trim().to_string())
                                .filter(|s| !s.is_empty())
                                .collect()
                        })
                        .collect()
                }
                "attr" => {
                    let words = sx::atoms(doc, c);
                    let a = &mut fp.attributes;
                    for w in &words {
                        match w.as_str() {
                            "smd" | "through_hole" => a.kind = Some(w.clone()),
                            "board_only" => a.board_only = true,
                            "exclude_from_pos_files" => a.exclude_from_pos_files = true,
                            "exclude_from_bom" => a.exclude_from_bom = true,
                            "allow_missing_courtyard" => a.allow_missing_courtyard = true,
                            "dnp" => a.dnp = true,
                            "allow_soldermask_bridges" => a.allow_soldermask_bridges = true,
                            _ => {}
                        }
                    }
                    a.words = words;
                }
                "property" => {
                    let name = sx::str_at(doc, c, 1).unwrap_or_default();
                    let value = sx::str_at(doc, c, 2).unwrap_or_default();
                    match name.as_str() {
                        "Reference" => fp.reference = value.clone(),
                        "Value" => fp.value = value.clone(),
                        _ => {}
                    }
                    let text = if doc.find_list(c, "layer").is_some() {
                        let n = next(&format!("property:{name}"));
                        self.text(
                            c,
                            head,
                            TextKind::Property(name.clone()),
                            owner,
                            Some(&key),
                            n,
                        )?
                    } else {
                        None
                    };
                    fp.properties.push(Property {
                        name,
                        value,
                        node: c,
                        text,
                    });
                }
                "fp_text" => {
                    let kind = sx::str_at(doc, c, 1).unwrap_or_default();
                    let value = sx::str_at(doc, c, 2).unwrap_or_default();
                    if kind == "reference" && fp.reference.is_empty() {
                        fp.reference = value;
                    } else if kind == "value" && fp.value.is_empty() {
                        fp.value = value;
                    }
                    let n = next(&format!("fp_text:{kind}"));
                    self.text(c, head, TextKind::Footprint(kind), owner, Some(&key), n)?;
                }
                "fp_text_box" => {
                    let n = next(head);
                    self.text(c, head, TextKind::TextBox, owner, Some(&key), n)?;
                }
                "fp_line" | "fp_arc" | "fp_circle" | "fp_rect" | "fp_poly" | "fp_curve" => {
                    let n = next(head);
                    self.graphic(c, head, owner, Some(&key), n)?;
                }
                "pad" => {
                    let n = next(head);
                    self.pad(c, fi, &place, &key, n)?;
                }
                "zone" => {
                    let n = next(head);
                    fp.zones.push(self.b.zones.len() as u32);
                    self.zone(c, owner, Some(&key), n)?;
                }
                "dimension" => {
                    let n = next(head);
                    fp.dimensions.push(self.b.dimensions.len() as u32);
                    self.dimension(c, owner, Some(&key), n)?;
                }
                "model" => {
                    let m = self.model(c);
                    fp.models.push(m);
                }
                _ => {}
            }
        }
        // A footprint's pads, graphics and texts were pushed one after another, so each is a range.
        fp.pads = pads0..self.b.pads.len() as u32;
        fp.graphics = graphics0..self.b.graphics.len() as u32;
        fp.texts = texts0..self.b.texts.len() as u32;
        self.b.footprints.push(fp);
        Ok(())
    }

    fn pad(
        &mut self,
        c: NodeId,
        fi: u32,
        place: &Placement,
        fkey: &ItemKey,
        ordinal: usize,
    ) -> Result<(), BoardError> {
        let doc = self.doc;
        let k = sx::Kids::of(doc, c);
        let number = sx::str_at(doc, c, 1).unwrap_or_default();
        let kind = match doc.child(c, 2).and_then(|a| doc.raw(a)) {
            Some("smd") => PadKind::Smd,
            Some("thru_hole") => PadKind::ThruHole,
            Some("np_thru_hole") => PadKind::NpThruHole,
            Some("connect") => PadKind::Connect,
            _ => return self.err(c, "pad of unknown type"),
        };
        let shape = match doc.child(c, 3).and_then(|a| doc.raw(a)) {
            Some("circle") => PadShape::Circle,
            Some("rect") => PadShape::Rect,
            Some("oval") => PadShape::Oval,
            Some("trapezoid") => PadShape::Trapezoid,
            Some("roundrect") => PadShape::RoundRect,
            Some("custom") => PadShape::Custom,
            _ => return self.err(c, "pad of unknown shape"),
        };
        let at = k.get("at");
        let local = at.and_then(|a| sx::xy(doc, a)).unwrap_or_default();
        let angle = at.and_then(|a| sx::num(doc, a, 3)).unwrap_or(0.0);
        let size = k
            .get("size")
            .and_then(|s| {
                let w = sx::num(doc, s, 1)?;
                Some((w, sx::num(doc, s, 2).unwrap_or(w)))
            })
            .unwrap_or((0.0, 0.0));
        let mut drill = None;
        let mut offset = Pt::default();
        if let Some(d) = k.get("drill") {
            let oval = sx::has_symbol(doc, d, "oval");
            let nums: Vec<f64> = doc
                .iter_children(d)
                .skip(1)
                .filter(|&a| doc.is_atom(a))
                .filter_map(|a| doc.raw(a)?.parse::<f64>().ok())
                .collect();
            if let Some(&w) = nums.first() {
                drill = Some(Drill {
                    oval,
                    width: w,
                    height: nums.get(1).copied().unwrap_or(w),
                });
            }
            offset = sx::sub_xy(doc, d, "offset").unwrap_or_default();
        }
        let layers = self.layers_in(&k)?;
        let net = match k.get("net") {
            Some(n) => self.net_in(Some(n), None),
            None => 0,
        };
        let mut chamfer = 0u8;
        if let Some(ch) = k.get("chamfer") {
            for w in sx::atoms(doc, ch) {
                chamfer |= match w.as_str() {
                    "top_left" => 1,
                    "top_right" => 2,
                    "bottom_left" => 4,
                    "bottom_right" => 8,
                    _ => 0,
                };
            }
        }
        let options = k.get("options");
        let mut primitives = Vec::new();
        if let Some(prim) = k.get("primitives") {
            for g in doc.child_lists(prim).collect::<Vec<_>>() {
                let Some(h) = doc.head(g) else { continue };
                let Some(kind) = h.strip_prefix("gr_") else {
                    continue;
                };
                let kind = if kind == "vector" { "line" } else { kind };
                let gk = sx::Kids::of(doc, g);
                if let Some(shape) = self.shape(&gk, kind) {
                    primitives.push(Primitive {
                        shape,
                        width: self.width_of(&gk),
                        fill: self.fill_of(&gk, kind == "poly"),
                    });
                }
            }
        }
        let idx = self.b.pads.len() as u32;
        let key = self.key_for(
            k.uuid(),
            Some(fkey),
            &format!("pad:{number}"),
            ordinal,
            ItemRef {
                kind: ItemKind::Pad,
                index: idx,
            },
        );
        let n = |h: &str| k.num(h);
        self.b.pads.push(Pad {
            node: c,
            key,
            footprint: fi,
            number,
            kind,
            shape,
            local,
            pos: place.apply(local),
            angle,
            size,
            rect_delta: k
                .get("rect_delta")
                .and_then(|d| Some((sx::num(doc, d, 1)?, sx::num(doc, d, 2)?))),
            drill,
            offset,
            layers,
            net,
            pinfunction: k.str("pinfunction"),
            pintype: k.str("pintype"),
            roundrect_rratio: n("roundrect_rratio"),
            chamfer_ratio: n("chamfer_ratio"),
            chamfer,
            solder_mask_margin: n("solder_mask_margin"),
            solder_paste_margin: n("solder_paste_margin"),
            solder_paste_margin_ratio: n("solder_paste_margin_ratio"),
            clearance: n("clearance"),
            zone_connect: k.get("zone_connect").and_then(|z| doc.i64_at(z, 1)),
            thermal_bridge_width: n("thermal_bridge_width").or_else(|| n("thermal_width")),
            thermal_gap: n("thermal_gap"),
            thermal_bridge_angle: n("thermal_bridge_angle"),
            anchor: options
                .and_then(|o| sx::sub(doc, o, "anchor"))
                .and_then(|a| sx::str_at(doc, a, 1)),
            custom_clearance: options
                .and_then(|o| sx::sub(doc, o, "clearance"))
                .and_then(|a| sx::str_at(doc, a, 1)),
            primitives,
            property: k.str("property"),
            die_length: n("die_length"),
            locked: self.locked(c, &k),
            padstack_mode: k
                .get("padstack")
                .and_then(|p| sx::sub(doc, p, "mode"))
                .and_then(|m| sx::str_at(doc, m, 1)),
        });
        Ok(())
    }
}

/// Points of the arc of a track (tessellated with the board's tolerance).
pub fn track_points(b: &Board, t: &Track) -> Vec<Pt> {
    match t.mid {
        Some(m) => arc_points(t.start, m, t.end, b.tolerance),
        None => vec![t.start, t.end],
    }
}

/// The graphic heads as static strings (one allocation less per graphic).
fn static_head(h: &str) -> &'static str {
    const HEADS: [&str; 14] = [
        "gr_line",
        "gr_arc",
        "gr_circle",
        "gr_rect",
        "gr_poly",
        "gr_curve",
        "gr_bezier",
        "fp_line",
        "fp_arc",
        "fp_circle",
        "fp_rect",
        "fp_poly",
        "fp_curve",
        "fp_bezier",
    ];
    HEADS
        .iter()
        .find(|&&x| x == h)
        .copied()
        .unwrap_or("graphic")
}
