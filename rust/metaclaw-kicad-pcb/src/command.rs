//! Board edit commands as data (serde, so the browser can send them) and their translation into undoable
//! tree commands (`metaclaw_kicad::TreeCommand`): each command is planned from the model and the tree as
//! they are (a list of tree edits on node ids), then applied as one recorded command whose revert gives
//! back the exact previous bytes. Run the command in the session, then `BoardEditor::refresh`
//! (`BoardEditor::execute`, `undo` and `redo` do both).
//!
//! Items are named by their key (`Board::key_of`, KiCad's uuid). Lengths are millimetres, angles degrees
//! (positive counter-clockwise on screen, KiCad's sense), points `[x, y]` in the board frame.

use metaclaw_kicad::{
    Document, EditCommand, EditError, Layout, NodeId, PointList, Recording, TreeCommand,
};
use metaclaw_kicad::{format_kicad_number, quote_kicad_string};
use serde::{Deserialize, Serialize};

use crate::geom::Pt;
use crate::live::BoardEditor;
use crate::model::*;

type P2 = [f64; 2];

fn pt(p: P2) -> Pt {
    Pt::new(p[0], p[1])
}

/// The flip axis, as KiCad's `FLIP_DIRECTION`: `TopBottom` mirrors y (KiCad's default), `LeftRight`
/// mirrors x.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FlipDirection {
    #[default]
    TopBottom,
    LeftRight,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrackEnd {
    Start,
    End,
}

/// What a keep-out (rule area) forbids; `true` = not allowed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeepoutRules {
    pub tracks: bool,
    pub vias: bool,
    pub pads: bool,
    pub copperpour: bool,
    pub footprints: bool,
}

impl Default for KeepoutRules {
    fn default() -> Self {
        KeepoutRules {
            tracks: true,
            vias: true,
            pads: true,
            copperpour: true,
            footprints: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum GraphicShape {
    Line { start: P2, end: P2 },
    Arc { start: P2, mid: P2, end: P2 },
    Circle { center: P2, radius: f64 },
    Rect { start: P2, end: P2 },
    Poly { points: Vec<P2> },
}

/// One user edit of a board. See the module documentation for units and item names.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum BoardCommand {
    MoveFootprints {
        footprints: Vec<String>,
        by: P2,
    },
    /// About the footprint's own origin.
    RotateFootprint {
        footprint: String,
        angle: f64,
    },
    /// To the other side about the footprint's origin, with KiCad's flip (layers F <-> B mirrored, inner
    /// copper reversed, the mirrored axis and the angles as pcbnew's `FOOTPRINT::Flip`).
    FlipFootprint {
        footprint: String,
        #[serde(default)]
        direction: FlipDirection,
    },
    /// A property ("Reference", "Value" or any field); added (hidden, on the Fab layer) when absent.
    SetFootprintField {
        footprint: String,
        name: String,
        value: String,
    },
    /// Footprints, tracks, vias, zones and board graphics.
    SetLocked {
        items: Vec<String>,
        locked: bool,
    },
    AddTrack {
        start: P2,
        end: P2,
        /// Set for an arc track through this point.
        #[serde(default)]
        mid: Option<P2>,
        width: f64,
        layer: String,
        net: String,
    },
    /// Items of any kind (a footprint with its children; a pad, graphic or text inside a footprint on its
    /// own). Their uuids are taken out of groups.
    Delete {
        items: Vec<String>,
    },
    /// Move one end of a track; with `drag`, ends of other tracks of the net on the layer at the same
    /// point follow.
    MoveTrackEnd {
        track: String,
        end: TrackEnd,
        to: P2,
        #[serde(default)]
        drag: bool,
    },
    /// Move whole tracks (arcs with their middle); with `drag`, ends of other tracks at the moved ends
    /// follow.
    MoveTracks {
        tracks: Vec<String>,
        by: P2,
        #[serde(default)]
        drag: bool,
    },
    SetTrackWidth {
        tracks: Vec<String>,
        width: f64,
    },
    SetTrackLayer {
        tracks: Vec<String>,
        layer: String,
    },
    /// Tracks, vias and zones.
    SetNet {
        items: Vec<String>,
        net: String,
    },
    /// A via from `from` to `to` (the outer copper layers when absent; blind or buried otherwise).
    AddVia {
        at: P2,
        size: f64,
        drill: f64,
        #[serde(default)]
        from: Option<String>,
        #[serde(default)]
        to: Option<String>,
        net: String,
    },
    /// With `drag`, track ends of the net at a via's old place follow it.
    MoveVias {
        vias: Vec<String>,
        by: P2,
        #[serde(default)]
        drag: bool,
    },
    RenameNet {
        from: String,
        to: String,
    },
    /// `net` "" leaves the pad without a net.
    SetPadNet {
        pad: String,
        net: String,
    },
    /// Replace a zone's outline: the first ring is the outline, the others holes.
    SetZoneOutline {
        zone: String,
        polygons: Vec<Vec<P2>>,
    },
    MoveZoneVertex {
        zone: String,
        polygon: usize,
        index: usize,
        to: P2,
    },
    /// Outline and fill moved together (the fill then needs a refill like any zone edit).
    MoveZone {
        zone: String,
        by: P2,
    },
    SetZonePriority {
        zone: String,
        priority: i64,
    },
    SetZoneLayers {
        zone: String,
        layers: Vec<String>,
    },
    AddKeepout {
        layers: Vec<String>,
        polygon: Vec<P2>,
        #[serde(default)]
        rules: KeepoutRules,
        #[serde(default)]
        name: Option<String>,
    },
    /// A board graphic on any layer (Edge.Cuts edits change the outline).
    AddGraphic {
        layer: String,
        shape: GraphicShape,
        width: f64,
        #[serde(default)]
        fill: bool,
    },
    /// Replace the geometry of a board graphic.
    SetGraphicShape {
        item: String,
        shape: GraphicShape,
    },
    /// Board graphics, board texts and dimensions.
    MoveGraphics {
        items: Vec<String>,
        by: P2,
    },
    AddText {
        layer: String,
        text: String,
        at: P2,
        #[serde(default)]
        angle: f64,
        #[serde(default)]
        size: Option<f64>,
        #[serde(default)]
        thickness: Option<f64>,
    },
}

/// Uuids for new items, supplied by the caller.
pub trait UuidSource {
    /// A new uuid in KiCad's lower-case 8-4-4-4-12 form.
    fn next_uuid(&mut self) -> String;
}

/// Deterministic uuids (version-4 layout) from a seed and a counter, for tests and reproducible scripts.
#[derive(Clone, Debug)]
pub struct SequentialUuids {
    seed: u64,
    n: u64,
}

impl SequentialUuids {
    pub fn new(seed: u64) -> Self {
        SequentialUuids { seed, n: 0 }
    }
}

impl UuidSource for SequentialUuids {
    fn next_uuid(&mut self) -> String {
        self.n += 1;
        let a = self.seed;
        let b = self.n;
        format!(
            "{:08x}-{:04x}-4{:03x}-8{:03x}-{:012x}",
            (a >> 32) as u32,
            (a >> 16) as u16,
            (a & 0xfff) as u16,
            (b >> 48) as u16 & 0xfff,
            b & 0xffff_ffff_ffff
        )
    }
}

/// A refused command (nothing was changed).
#[derive(Clone, Debug, PartialEq)]
pub struct CommandError(pub String);

impl std::fmt::Display for CommandError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for CommandError {}

impl From<EditError> for CommandError {
    fn from(e: EditError) -> Self {
        CommandError(format!("{e:?}"))
    }
}

impl From<crate::read::BoardError> for CommandError {
    fn from(e: crate::read::BoardError) -> Self {
        CommandError(e.0)
    }
}

/// One tree edit of a plan.
#[derive(Clone, Debug)]
enum Op {
    /// Number atom `index` of a list.
    Num(NodeId, usize, f64, Option<u32>),
    Str(NodeId, usize, String),
    /// Replace an atom's raw text.
    Raw(NodeId, String),
    /// Parse the text and insert it after the sibling.
    After(NodeId, String),
    /// Parse the text and insert it as child `index` of the list.
    At(NodeId, usize, String),
    /// A new atom (raw text) at the end of a list.
    AtomEnd(NodeId, String),
    Remove(NodeId),
    Replace(NodeId, String),
    Pts(NodeId, PointList),
}

fn apply(rec: &mut Recording<'_>, key: &str, ops: Vec<Op>) -> Result<(), EditError> {
    for op in ops {
        match op {
            Op::Num(l, i, v, d) => rec.edit(key, |doc| doc.set_number_at(l, i, v, d))?,
            Op::Str(l, i, s) => rec.edit(key, |doc| doc.set_string_at(l, i, &s))?,
            Op::Raw(a, s) => rec.edit(key, |doc| doc.set_atom(a, &s))?,
            Op::After(sib, text) => rec.edit(key, |doc| {
                let parent = doc.parent(sib).ok_or(EditError::NotAttached)?;
                let index = doc.index_of(sib).ok_or(EditError::NotAttached)? + 1;
                let n = doc.parse_node(&text)?;
                doc.insert_child(parent, index, n, Layout::Kicad)
            })?,
            Op::At(parent, index, text) => rec.edit(key, |doc| {
                let n = doc.parse_node(&text)?;
                let index = index.min(doc.len(parent));
                doc.insert_child(parent, index, n, Layout::Kicad)
            })?,
            Op::AtomEnd(list, raw) => rec.edit(key, |doc| {
                let a = doc.new_atom(&raw)?;
                doc.append_child(list, a, Layout::Kicad)
            })?,
            Op::Remove(n) => rec.edit(key, |doc| doc.remove_node(n))?,
            Op::Replace(old, text) => rec.edit(key, |doc| {
                let n = doc.parse_node(&text)?;
                doc.replace_node(old, n, Layout::Kicad)
            })?,
            Op::Pts(old, list) => rec.edit(key, |doc| {
                let n = doc.pts_node_like(old, &list, Some(6))?;
                doc.replace_node(old, n, Layout::Keep)
            })?,
        }
    }
    Ok(())
}

fn num(v: f64) -> String {
    format_kicad_number(v, Some(6)).unwrap_or_else(|| "0".into())
}

fn q(s: &str) -> String {
    quote_kicad_string(s)
}

/// Footprint orientation as KiCad keeps it: (-180, 180].
fn norm180(a: f64) -> f64 {
    let mut a = a.rem_euclid(360.0);
    if a > 180.0 {
        a -= 360.0;
    }
    clean(a)
}

/// Pad and text angles as KiCad writes them: [0, 360).
fn norm360(a: f64) -> f64 {
    let a = clean(a.rem_euclid(360.0));
    if a >= 360.0 { 0.0 } else { a }
}

fn clean(a: f64) -> f64 {
    let r = (a * 1e6).round() / 1e6;
    if r == 0.0 { 0.0 } else { r }
}

/// The layer on the other side: F.x <-> B.x, inner copper reversed (`copper` copper layers).
pub fn flip_layer_name(name: &str, copper: usize) -> String {
    if let Some(s) = name.strip_prefix("F.") {
        return format!("B.{s}");
    }
    if let Some(s) = name.strip_prefix("B.") {
        return format!("F.{s}");
    }
    if let Some(k) = name
        .strip_prefix("In")
        .and_then(|s| s.strip_suffix(".Cu"))
        .and_then(|s| s.parse::<usize>().ok())
        && copper >= 3
        && k < copper - 1
    {
        return format!("In{}.Cu", copper - 1 - k);
    }
    name.to_string()
}

/// The planner: reads the model and the tree, writes ops.
struct Plan<'a> {
    e: &'a BoardEditor,
    doc: &'a Document,
    ops: Vec<Op>,
}

impl<'a> Plan<'a> {
    fn b(&self) -> &'a Board {
        self.e.board()
    }

    fn item(&self, key: &str) -> Result<ItemRef, CommandError> {
        let r = self
            .b()
            .find_key(key)
            .ok_or_else(|| CommandError(format!("no item {key}")))?;
        if !self.b().is_live(r) {
            return Err(CommandError(format!("item {key} was removed")));
        }
        Ok(r)
    }

    fn of_kind(&self, key: &str, kind: ItemKind) -> Result<u32, CommandError> {
        let r = self.item(key)?;
        if r.kind != kind {
            return Err(CommandError(format!(
                "{key} is a {:?}, not a {kind:?}",
                r.kind
            )));
        }
        Ok(r.index)
    }

    fn layer(&self, name: &str) -> Result<(), CommandError> {
        self.b()
            .layers
            .get(name)
            .map(|_| ())
            .ok_or_else(|| CommandError(format!("no layer {name}")))
    }

    fn copper_layer(&self, name: &str) -> Result<(), CommandError> {
        match self.b().layers.get(name) {
            Some(l) if self.b().layers.is_copper(l) => Ok(()),
            _ => Err(CommandError(format!("{name} is not a copper layer"))),
        }
    }

    fn sub(&self, list: NodeId, head: &str) -> Option<NodeId> {
        self.doc.find_list(list, head)
    }

    fn xy(&self, list: NodeId) -> Option<Pt> {
        Some(Pt::new(
            self.doc.f64_at(list, 1)?,
            self.doc.f64_at(list, 2)?,
        ))
    }

    fn set_xy(&mut self, list: NodeId, p: Pt) {
        self.ops.push(Op::Num(list, 1, p.x, Some(6)));
        self.ops.push(Op::Num(list, 2, p.y, Some(6)));
    }

    /// The angle atom of an `(at x y [a])` list: set, added or (when `omit_zero`) removed.
    fn set_angle(&mut self, at: NodeId, a: f64, omit_zero: bool) {
        match self.doc.atom_at(at, 3) {
            Some(atom) if a == 0.0 && omit_zero => self.ops.push(Op::Remove(atom)),
            Some(atom) => self.ops.push(Op::Raw(
                atom,
                format_kicad_number(a, Some(6)).unwrap_or_else(|| "0".into()),
            )),
            None if a == 0.0 && omit_zero => {}
            None => self.ops.push(Op::AtomEnd(
                at,
                format_kicad_number(a, Some(6)).unwrap_or_else(|| "0".into()),
            )),
        }
    }

    fn angle_of(&self, at: NodeId) -> f64 {
        self.doc.f64_at(at, 3).unwrap_or(0.0)
    }

    /// Transform every point of a `(pts ...)` list.
    fn map_pts(&mut self, pts: NodeId, f: &dyn Fn(Pt) -> Pt) -> Result<(), CommandError> {
        let mut list = self
            .doc
            .read_points(pts)
            .map_err(|e| CommandError(e.to_string()))?;
        for c in list.coords.chunks_mut(2) {
            let p = f(Pt::new(c[0], c[1]));
            c[0] = p.x;
            c[1] = p.y;
        }
        self.ops.push(Op::Pts(pts, list));
        Ok(())
    }

    /// Transform the points of a zone (outline and fill) or dimension written in board coordinates.
    fn map_board_item(&mut self, node: NodeId, f: &dyn Fn(Pt) -> Pt) -> Result<(), CommandError> {
        let doc = self.doc;
        for l in doc.child_lists(node).collect::<Vec<_>>() {
            match doc.head(l) {
                Some("polygon") | Some("filled_polygon") => {
                    if let Some(p) = self.sub(l, "pts") {
                        self.map_pts(p, f)?;
                    }
                }
                Some("pts") => self.map_pts(l, f)?,
                Some("gr_text") => {
                    if let Some(at) = self.sub(l, "at")
                        && let Some(p) = self.xy(at)
                    {
                        self.set_xy(at, f(p));
                    }
                    if let Some(rc) = self.sub(l, "render_cache") {
                        self.map_board_item(rc, f)?;
                    }
                }
                Some("render_cache") => self.map_board_item(l, f)?,
                _ => {}
            }
        }
        Ok(())
    }

    /// Every `(start|end|mid|center|xy x y)` below `node` (point lists included one by one): for small
    /// local geometry (footprint graphics, pad primitives).
    fn points_below(&self, node: NodeId, out: &mut Vec<NodeId>) {
        let doc = self.doc;
        for l in doc.child_lists(node) {
            match doc.head(l) {
                Some("start") | Some("end") | Some("mid") | Some("center") | Some("xy") => {
                    out.push(l)
                }
                Some("stroke") | Some("effects") | Some("uuid") | Some("layer") => {}
                Some("arc") => {
                    self.points_below(l, out);
                }
                _ => self.points_below(l, out),
            }
        }
    }

    fn flip_layers_of(&mut self, list: NodeId) {
        let n = self.b().layers.copper.len();
        for k in 1..self.doc.len(list) {
            if let Some(a) = self.doc.atom_at(list, k)
                && let Some(v) = self.doc.value(a)
            {
                let f = flip_layer_name(&v, n);
                if f != *v {
                    self.ops.push(Op::Str(list, k, f));
                }
            }
        }
    }

    fn net_expr(&self, name: &str) -> String {
        let b = self.b();
        let table = b.nets.iter().any(|n| n.node.is_some() && n.code.is_some());
        if table {
            let code = b.net_by_name(name).and_then(|i| b.net(i).code).unwrap_or(0);
            format!("(net {code})")
        } else if name.is_empty() {
            String::new()
        } else {
            format!("(net {})", q(name))
        }
    }

    fn check_net(&self, name: &str) -> Result<(), CommandError> {
        let b = self.b();
        let table = b.nets.iter().any(|n| n.node.is_some() && n.code.is_some());
        if table && !name.is_empty() && b.net_by_name(name).and_then(|i| b.net(i).code).is_none() {
            return Err(CommandError(format!(
                "net {name} is not in this board's net table (an older board names nets by number; \
                 add the net first)"
            )));
        }
        Ok(())
    }

    /// Set the net of an item list (`(net ..)` and an older zone's `(net_name ..)`).
    fn set_net_of(&mut self, node: NodeId, name: &str) {
        let b = self.b();
        let table = b.nets.iter().any(|n| n.node.is_some() && n.code.is_some());
        let expr = self.net_expr(name);
        match self.sub(node, "net") {
            Some(n) => {
                if table {
                    let code = b.net_by_name(name).and_then(|i| b.net(i).code).unwrap_or(0);
                    self.ops.push(Op::Raw(
                        self.doc.atom_at(n, 1).unwrap_or(n),
                        code.to_string(),
                    ));
                    if self.doc.len(n) >= 3 {
                        self.ops.push(Op::Str(n, 2, name.to_string()));
                    }
                } else if name.is_empty() {
                    self.ops.push(Op::Remove(n));
                } else {
                    self.ops.push(Op::Replace(n, expr));
                }
            }
            None if !expr.is_empty() => {
                let after = self
                    .sub(node, "layers")
                    .or_else(|| self.sub(node, "layer"))
                    .or_else(|| self.sub(node, "width"));
                match after {
                    Some(a) => self.ops.push(Op::After(a, expr)),
                    // At the end: index 1 would push a pad's number and type out of their places.
                    None => self.ops.push(Op::At(node, self.doc.len(node), expr)),
                }
            }
            None => {}
        }
        if let Some(nn) = self.sub(node, "net_name") {
            self.ops.push(Op::Str(nn, 1, name.to_string()));
        }
    }

    /// The top-level node after which a new item of this head goes (KiCad's order of kinds).
    fn insert_point(&self, heads: &[&str], before: &[&str]) -> (NodeId, Option<NodeId>) {
        let doc = self.doc;
        let root = doc.root();
        let kids = doc.children(root);
        if let Some(&n) = kids
            .iter()
            .rev()
            .find(|&&n| doc.head(n).is_some_and(|h| heads.contains(&h)))
        {
            return (root, Some(n));
        }
        if let Some(&n) = kids
            .iter()
            .find(|&&n| doc.head(n).is_some_and(|h| before.contains(&h)))
        {
            let i = doc.index_of(n).unwrap_or(0);
            if i > 0 {
                return (root, doc.child(root, i - 1));
            }
        }
        (root, kids.last().copied())
    }

    fn insert_top(&mut self, heads: &[&str], before: &[&str], text: String) {
        let (root, after) = self.insert_point(heads, before);
        match after {
            Some(a) => self.ops.push(Op::After(a, text)),
            None => self.ops.push(Op::At(root, self.doc.len(root), text)),
        }
    }

    fn locked_ok(&self, r: ItemRef, what: &str) -> Result<(), CommandError> {
        let b = self.b();
        let i = r.index as usize;
        let locked = match r.kind {
            ItemKind::Footprint => b.footprints[i].locked,
            ItemKind::Track => b.tracks[i].locked,
            ItemKind::Via => b.vias[i].locked,
            ItemKind::Zone => b.zones[i].locked,
            ItemKind::Graphic => b.graphics[i].locked,
            _ => false,
        };
        if locked {
            return Err(CommandError(format!(
                "{} is locked; unlock it to {what}",
                b.key_of(r)
            )));
        }
        Ok(())
    }

    // ------------------------------------------------------------------------------- footprints

    fn move_footprint(&mut self, fi: u32, by: Pt) -> Result<(), CommandError> {
        let f = &self.b().footprints[fi as usize];
        let node = f.node;
        let at = self
            .sub(node, "at")
            .ok_or_else(|| CommandError("footprint without (at ...)".into()))?;
        self.set_xy(at, f.at.plus(by));
        let doc = self.doc;
        for c in doc.child_lists(node).collect::<Vec<_>>() {
            match doc.head(c) {
                Some("zone") | Some("dimension") => self.map_board_item(c, &|p| p.plus(by))?,
                Some("property") | Some("fp_text") | Some("fp_text_box") => {
                    self.move_render_cache(c, by)?
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// KiCad writes the glyph polygons of an outline-font text (`render_cache`) in board coordinates and
    /// draws them instead of the font while text and angle are unchanged, so a moved text must take
    /// its cache along (otherwise KiCad draws the text where it was).
    fn move_render_cache(&mut self, text: NodeId, by: Pt) -> Result<(), CommandError> {
        if let Some(rc) = self.sub(text, "render_cache") {
            self.map_board_item(rc, &|p| p.plus(by))?;
        }
        Ok(())
    }

    /// After a turn or a flip the cached glyphs are wrong (and the text's draw angle may even equal the
    /// cached one): drop the cache, as KiCad itself does; KiCad builds it again from the font.
    fn drop_render_cache(&mut self, text: NodeId) {
        if let Some(rc) = self.sub(text, "render_cache") {
            self.ops.push(Op::Remove(rc));
        }
    }

    fn rotate_footprint(&mut self, fi: u32, a: f64) -> Result<(), CommandError> {
        let f = &self.b().footprints[fi as usize];
        let (node, origin) = (f.node, f.at);
        let at = self
            .sub(node, "at")
            .ok_or_else(|| CommandError("footprint without (at ...)".into()))?;
        self.set_angle(at, norm180(f.rotation + a), true);
        let doc = self.doc;
        for c in doc.child_lists(node).collect::<Vec<_>>() {
            match doc.head(c) {
                Some("pad") => {
                    if let Some(pa) = self.sub(c, "at") {
                        self.set_angle(pa, norm360(self.angle_of(pa) + a), true);
                    }
                }
                Some("property") | Some("fp_text") => {
                    if let Some(ta) = self.sub(c, "at") {
                        let na = norm360(self.angle_of(ta) + a);
                        self.upright(c, ta, na);
                    }
                    self.drop_render_cache(c);
                }
                Some("fp_text_box") => self.drop_render_cache(c),
                Some("zone") | Some("dimension") => {
                    let f = move |p: Pt| p.minus(origin).rotated(a).plus(origin);
                    self.map_board_item(c, &f)?;
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn flip_footprint(&mut self, fi: u32, dir: FlipDirection) -> Result<(), CommandError> {
        let f = &self.b().footprints[fi as usize];
        let (node, origin, rot) = (f.node, f.at, f.rotation);
        let doc = self.doc;
        let at = self
            .sub(node, "at")
            .ok_or_else(|| CommandError("footprint without (at ...)".into()))?;
        let lr = dir == FlipDirection::LeftRight;
        self.set_angle(at, norm180(if lr { 180.0 - rot } else { -rot }), true);
        if let Some(l) = self.sub(node, "layer") {
            self.flip_layers_of(l);
        }
        // Children are written in the footprint frame (mirrored y there); zones and dimensions in board
        // coordinates (mirrored about the footprint's origin across the flip axis).
        let local = |p: Pt| Pt::new(p.x, -p.y);
        let board = move |p: Pt| {
            if lr {
                Pt::new(2.0 * origin.x - p.x, p.y)
            } else {
                Pt::new(p.x, 2.0 * origin.y - p.y)
            }
        };
        for c in doc.child_lists(node).collect::<Vec<_>>() {
            let head = doc.head(c).unwrap_or("");
            match head {
                "pad" => self.flip_pad(c, lr)?,
                "property" | "fp_text" | "fp_text_box" => {
                    self.flip_text(c, lr, &local)?;
                    self.drop_render_cache(c);
                }
                "fp_line" | "fp_arc" | "fp_circle" | "fp_rect" | "fp_poly" | "fp_curve" => {
                    self.flip_graphic(c, &local)?
                }
                "zone" | "dimension" => {
                    self.map_board_item(c, &board)?;
                    for l in ["layer", "layers"] {
                        if let Some(n) = self.sub(c, l) {
                            self.flip_layers_of(n);
                        }
                    }
                    for fp in doc.find_lists(c, "filled_polygon") {
                        if let Some(n) = self.sub(fp, "layer") {
                            self.flip_layers_of(n);
                        }
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn flip_pad(&mut self, pad: NodeId, lr: bool) -> Result<(), CommandError> {
        let doc = self.doc;
        if let Some(at) = self.sub(pad, "at")
            && let Some(p) = self.xy(at)
        {
            self.set_xy(at, Pt::new(p.x, -p.y));
            let a = self.angle_of(at);
            self.set_angle(at, norm360(if lr { 180.0 - a } else { -a }), true);
        }
        if let Some(l) = self.sub(pad, "layers") {
            self.flip_layers_of(l);
        }
        // KiCad 9+ padstack: per-layer entries `(layer "F.Cu" (shape ..) (size ..) ..)` change side.
        if let Some(ps) = self.sub(pad, "padstack") {
            for l in doc.find_lists(ps, "layer") {
                self.flip_layers_of(l);
            }
        }
        if let Some(d) = self.sub(pad, "drill")
            && let Some(o) = self.sub(d, "offset")
            && let Some(p) = self.xy(o)
        {
            self.set_xy(o, Pt::new(p.x, -p.y));
        }
        if let Some(rd) = self.sub(pad, "rect_delta")
            && let Some(dy) = doc.f64_at(rd, 2)
        {
            self.ops.push(Op::Num(rd, 2, -dy, Some(6)));
        }
        if let Some(ch) = self.sub(pad, "chamfer") {
            for k in 1..doc.len(ch) {
                let Some(a) = doc.atom_at(ch, k) else {
                    continue;
                };
                let new = match doc.raw(a) {
                    Some("top_left") => "bottom_left",
                    Some("bottom_left") => "top_left",
                    Some("top_right") => "bottom_right",
                    Some("bottom_right") => "top_right",
                    _ => continue,
                };
                self.ops.push(Op::Raw(a, new.into()));
            }
        }
        if let Some(prim) = self.sub(pad, "primitives") {
            let mut pts = Vec::new();
            self.points_below(prim, &mut pts);
            for l in pts {
                if let Some(y) = doc.f64_at(l, 2) {
                    self.ops.push(Op::Num(l, 2, -y, Some(6)));
                }
            }
            for a in doc.child_lists(prim).collect::<Vec<_>>() {
                if doc.has_head(a, "gr_arc") {
                    self.swap_arc_ends(a);
                }
            }
        }
        Ok(())
    }

    /// After mirroring, KiCad keeps an arc's direction by exchanging its start and end.
    fn swap_arc_ends(&mut self, arc: NodeId) {
        let doc = self.doc;
        if let (Some(s), Some(e)) = (self.sub(arc, "start"), self.sub(arc, "end"))
            && self.sub(arc, "mid").is_some()
            && let (Some(ps), Some(pe)) = (self.xy(s), self.xy(e))
        {
            // The y of both was already negated by an earlier op; write the mirrored values swapped.
            let _ = doc;
            self.ops.push(Op::Num(s, 1, pe.x, Some(6)));
            self.ops.push(Op::Num(s, 2, -pe.y, Some(6)));
            self.ops.push(Op::Num(e, 1, ps.x, Some(6)));
            self.ops.push(Op::Num(e, 2, -ps.y, Some(6)));
        }
    }

    fn flip_text(
        &mut self,
        t: NodeId,
        lr: bool,
        local: &dyn Fn(Pt) -> Pt,
    ) -> Result<(), CommandError> {
        let doc = self.doc;
        if let Some(at) = self.sub(t, "at")
            && let Some(p) = self.xy(at)
        {
            self.set_xy(at, local(p));
            let a = self.angle_of(at);
            // PCB_TEXT::Flip top-bottom: 180 - a. A left-right flip is that and a turn of 180 degrees,
            // after which KiCad keeps the text upright.
            if lr {
                self.upright(t, at, norm360(-a));
            } else {
                self.set_angle(at, norm360(180.0 - a), false);
            }
        }
        for h in ["start", "end"] {
            if let Some(l) = self.sub(t, h)
                && let Some(p) = self.xy(l)
            {
                self.set_xy(l, local(p));
            }
        }
        // KiCad mirrors only side-specific text (`BOARD_ITEM::IsSideSpecific`: a front or back layer);
        // text on a user or inner layer keeps its reading direction.
        let side_specific = self
            .sub(t, "layer")
            .and_then(|l| doc.atom_at(l, 1))
            .and_then(|a| doc.value(a))
            .is_none_or(|v| v.starts_with("F.") || v.starts_with("B."));
        if let Some(l) = self.sub(t, "layer") {
            self.flip_layers_of(l);
        }
        if !side_specific {
            return Ok(());
        }
        if let Some(e) = self.sub(t, "effects") {
            match self.sub(e, "justify") {
                Some(j) => {
                    let words: Vec<String> = (1..doc.len(j))
                        .filter_map(|k| {
                            doc.atom_at(j, k).and_then(|a| doc.raw(a)).map(String::from)
                        })
                        .collect();
                    if let Some(k) = words.iter().position(|w| w == "mirror") {
                        if words.len() == 1 {
                            self.ops.push(Op::Remove(j));
                        } else if let Some(a) = doc.atom_at(j, k + 1) {
                            self.ops.push(Op::Remove(a));
                        }
                    } else {
                        self.ops.push(Op::AtomEnd(j, "mirror".into()));
                    }
                }
                None => self
                    .ops
                    .push(Op::At(e, doc.len(e), "(justify mirror)".into())),
            }
        }
        Ok(())
    }

    /// Write a footprint text's angle after a turn as KiCad's `PCB_TEXT::KeepUpright`: an angle of 180
    /// degrees or more loses 180 and the text's justification turns with it (left <-> right,
    /// top <-> bottom).
    /// A field marked `(unlocked yes)` keeps the angle as turned.
    fn upright(&mut self, text: NodeId, at: NodeId, a: f64) {
        let unlocked = self
            .sub(text, "unlocked")
            .is_some_and(|u| self.doc.raw(self.doc.child(u, 1).unwrap_or(u)) != Some("no"));
        if a < 180.0 || unlocked {
            self.set_angle(at, a, false);
            return;
        }
        self.set_angle(at, norm360(a - 180.0), false);
        let doc = self.doc;
        if let Some(e) = self.sub(text, "effects")
            && let Some(j) = self.sub(e, "justify")
        {
            for k in 1..doc.len(j) {
                let Some(w) = doc.atom_at(j, k) else { continue };
                let new = match doc.raw(w) {
                    Some("left") => "right",
                    Some("right") => "left",
                    Some("top") => "bottom",
                    Some("bottom") => "top",
                    _ => continue,
                };
                self.ops.push(Op::Raw(w, new.into()));
            }
        }
    }

    fn flip_graphic(&mut self, g: NodeId, local: &dyn Fn(Pt) -> Pt) -> Result<(), CommandError> {
        let doc = self.doc;
        for h in ["start", "end", "mid", "center"] {
            if let Some(l) = self.sub(g, h)
                && let Some(p) = self.xy(l)
            {
                self.set_xy(l, local(p));
            }
        }
        if let Some(p) = self.sub(g, "pts") {
            self.map_pts(p, local)?;
        }
        if doc.has_head(g, "fp_arc") {
            self.swap_arc_ends(g);
        }
        if let Some(l) = self.sub(g, "layer") {
            self.flip_layers_of(l);
        }
        Ok(())
    }

    fn set_field(&mut self, fi: u32, name: &str, value: &str, uuid: String) {
        let doc = self.doc;
        let f = &self.b().footprints[fi as usize];
        let node = f.node;
        for p in doc.find_lists(node, "property") {
            if doc.str_at(p, 1).as_deref() == Some(name) {
                self.ops.push(Op::Str(p, 2, value.to_string()));
                return;
            }
        }
        let old_kind = match name {
            "Reference" => Some("reference"),
            "Value" => Some("value"),
            _ => None,
        };
        if let Some(k) = old_kind {
            for t in doc.find_lists(node, "fp_text") {
                if doc.raw(doc.child(t, 1).unwrap_or(t)) == Some(k) {
                    self.ops.push(Op::Str(t, 2, value.to_string()));
                    return;
                }
            }
        }
        let layer = if f.side == Side::Back {
            "B.Fab"
        } else {
            "F.Fab"
        };
        let mirror = if f.side == Side::Back {
            " (justify mirror)"
        } else {
            ""
        };
        let text = format!(
            "(property {} {} (at 0 0 0) (layer {}) (hide yes) (uuid {}) (effects (font (size 1 1) (thickness 0.15)){mirror}))",
            q(name),
            q(value),
            q(layer),
            q(&uuid)
        );
        let last = doc.find_lists(node, "property").last().copied();
        match last.or_else(|| self.sub(node, "at")) {
            Some(a) => self.ops.push(Op::After(a, text)),
            None => self.ops.push(Op::At(node, doc.len(node), text)),
        }
    }

    fn set_locked(&mut self, r: ItemRef, locked: bool) -> Result<(), CommandError> {
        let doc = self.doc;
        let node = self.b().node_of(r);
        let list = self.sub(node, "locked");
        let atom = (1..doc.len(node))
            .filter_map(|k| doc.atom_at(node, k))
            .find(|&a| doc.raw(a) == Some("locked"));
        if locked {
            match list {
                Some(l) => self
                    .ops
                    .push(Op::Raw(doc.atom_at(l, 1).unwrap_or(l), "yes".into())),
                None if atom.is_some() => {}
                None => {
                    let index = if r.kind == ItemKind::Footprint { 2 } else { 1 };
                    self.ops.push(Op::At(node, index, "(locked yes)".into()));
                }
            }
        } else {
            if let Some(l) = list {
                self.ops.push(Op::Remove(l));
            }
            if let Some(a) = atom {
                self.ops.push(Op::Remove(a));
            }
        }
        Ok(())
    }

    // ------------------------------------------------------------------------------- tracks and vias

    /// Ends of live tracks of `net` on `layers` (other than `skip`) at `p`: (track node, `start`/`end` list).
    fn ends_at(
        &self,
        p: Pt,
        net: NetIdx,
        layers: crate::layers::LayerSet,
        skip: &[u32],
    ) -> Vec<NodeId> {
        let b = self.b();
        let mut out = Vec::new();
        for (i, t) in b.tracks.iter().enumerate() {
            if t.net != net
                || !layers.contains(t.layer)
                || skip.contains(&(i as u32))
                || !b.is_live(ItemRef {
                    kind: ItemKind::Track,
                    index: i as u32,
                })
            {
                continue;
            }
            for (h, q) in [("start", t.start), ("end", t.end)] {
                if q.dist(p) < 1e-6
                    && let Some(l) = self.sub(t.node, h)
                {
                    out.push(l);
                }
            }
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn add_track(
        &mut self,
        start: Pt,
        mid: Option<Pt>,
        end: Pt,
        width: f64,
        layer: &str,
        net: &str,
        uuid: String,
    ) -> Result<(), CommandError> {
        self.copper_layer(layer)?;
        self.check_net(net)?;
        if width <= 0.0 || !width.is_finite() {
            return Err(CommandError("track width must be positive".into()));
        }
        let head = if mid.is_some() { "arc" } else { "segment" };
        let mid = mid
            .map(|m| format!(" (mid {} {})", num(m.x), num(m.y)))
            .unwrap_or_default();
        let net = self.net_expr(net);
        let text = format!(
            "({head} (start {} {}){mid} (end {} {}) (width {}) (layer {}) {net} (uuid {}))",
            num(start.x),
            num(start.y),
            num(end.x),
            num(end.y),
            num(width),
            q(layer),
            q(&uuid)
        );
        self.insert_top(&["segment", "arc", "via"], &["zone", "group"], text);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn add_via(
        &mut self,
        at: Pt,
        size: f64,
        drill: f64,
        from: &str,
        to: &str,
        net: &str,
        uuid: String,
    ) -> Result<(), CommandError> {
        self.copper_layer(from)?;
        self.copper_layer(to)?;
        self.check_net(net)?;
        if !(size > drill && drill > 0.0) {
            return Err(CommandError("a via needs size > drill > 0".into()));
        }
        let b = self.b();
        let cu = &b.layers.copper;
        let outer = |n: &str| {
            b.layers
                .get(n)
                .is_some_and(|l| cu.first() == Some(&l) || cu.last() == Some(&l))
        };
        let kind = match (outer(from), outer(to)) {
            (true, true) => "",
            (false, false) => " buried",
            _ => " blind",
        };
        let text = format!(
            "(via{kind} (at {} {}) (size {}) (drill {}) (layers {} {}) {} (uuid {}))",
            num(at.x),
            num(at.y),
            num(size),
            num(drill),
            q(from),
            q(to),
            self.net_expr(net),
            q(&uuid)
        );
        self.insert_top(&["segment", "arc", "via"], &["zone", "group"], text);
        Ok(())
    }

    // ------------------------------------------------------------------------------- zones

    fn pts_text(points: &[P2]) -> String {
        let mut s = String::from("(pts");
        for p in points {
            s.push_str(&format!(" (xy {} {})", num(p[0]), num(p[1])));
        }
        s.push(')');
        s
    }
}

fn shape_text(
    head_prefix: &str,
    shape: &GraphicShape,
    width: f64,
    fill: bool,
    layer: &str,
    uuid: &str,
    stroke: Option<String>,
) -> String {
    let stroke = stroke.unwrap_or_else(|| format!("(stroke (width {}) (type solid))", num(width)));
    let fill = if fill { "(fill yes)" } else { "(fill no)" };
    let (head, geom, closed) = shape_geometry(shape);
    let geom = geom.join(" ");
    let fill = if closed {
        format!(" {fill}")
    } else {
        String::new()
    };
    format!(
        "({head_prefix}{head} {geom} {stroke}{fill} (layer {}) (uuid {}))",
        q(layer),
        q(uuid)
    )
}

/// The KiCad head (without `gr_` / `fp_`), the geometry lists and whether the shape is closed.
fn shape_geometry(shape: &GraphicShape) -> (&'static str, Vec<String>, bool) {
    let xy = |h: &str, p: &P2| format!("({h} {} {})", num(p[0]), num(p[1]));
    match shape {
        GraphicShape::Line { start, end } => {
            ("line", vec![xy("start", start), xy("end", end)], false)
        }
        GraphicShape::Arc { start, mid, end } => (
            "arc",
            vec![xy("start", start), xy("mid", mid), xy("end", end)],
            false,
        ),
        GraphicShape::Circle { center, radius } => (
            "circle",
            vec![
                xy("center", center),
                xy("end", &[center[0] + radius, center[1]]),
            ],
            true,
        ),
        GraphicShape::Rect { start, end } => {
            ("rect", vec![xy("start", start), xy("end", end)], true)
        }
        GraphicShape::Poly { points } => ("poly", vec![Plan::pts_text(points)], true),
    }
}

fn shape_ok(shape: &GraphicShape) -> Result<(), CommandError> {
    let fin = |p: &P2| coord_ok(p[0]) && coord_ok(p[1]);
    let ok = match shape {
        GraphicShape::Line { start, end } => fin(start) && fin(end) && pt(*start) != pt(*end),
        GraphicShape::Rect { start, end } => {
            fin(start) && fin(end) && start[0] != end[0] && start[1] != end[1]
        }
        GraphicShape::Arc { start, mid, end } => {
            fin(start)
                && fin(mid)
                && fin(end)
                && pt(*start) != pt(*end)
                && crate::geom::circle_through(pt(*start), pt(*mid), pt(*end)).is_some()
        }
        GraphicShape::Circle { center, radius } => {
            fin(center) && length_ok(*radius) && coord_ok(center[0] + radius)
        }
        GraphicShape::Poly { points } => {
            points.len() >= 3
                && points.iter().all(fin)
                && crate::geom::signed_area(&points.iter().map(|&q| pt(q)).collect::<Vec<_>>())
                    != 0.0
        }
    };
    if ok {
        Ok(())
    } else {
        Err(CommandError(
            "invalid shape (non-finite or out-of-range point, a line or arc of no length, an arc \
             through three points on one line, a circle without radius or a polygon without area)"
                .into(),
        ))
    }
}

/// KiCad keeps board coordinates as 32-bit integers of nanometres: |v| <= 2147.483647 mm.
pub const COORD_LIMIT: f64 = 2147.0;

fn coord_ok(v: f64) -> bool {
    v.is_finite() && v.abs() <= COORD_LIMIT
}

/// A width, size or drill: positive, finite and within KiCad's range.
fn length_ok(v: f64) -> bool {
    v.is_finite() && v > 0.0 && v <= COORD_LIMIT
}

fn bad(what: &str) -> CommandError {
    CommandError(format!(
        "{what}: numbers must be finite, coordinates within +-{COORD_LIMIT} mm, lengths positive"
    ))
}

/// Arguments every caller can get wrong (a browser sends data): checked before planning.
fn validate(cmd: &BoardCommand) -> Result<(), CommandError> {
    use BoardCommand as C;
    let p_ok = |p: &P2| coord_ok(p[0]) && coord_ok(p[1]);
    let nonempty = |v: &Vec<String>, what: &str| {
        if v.is_empty() {
            Err(CommandError(format!("{what}: no items given")))
        } else {
            Ok(())
        }
    };
    match cmd {
        C::MoveFootprints { footprints, by } => {
            nonempty(footprints, "move_footprints")?;
            if !p_ok(by) {
                return Err(bad("move_footprints"));
            }
        }
        C::RotateFootprint { angle, .. } => {
            if !angle.is_finite() {
                return Err(bad("rotate_footprint"));
            }
        }
        C::SetLocked { items, .. } => nonempty(items, "set_locked")?,
        C::AddTrack {
            start,
            end,
            mid,
            width,
            ..
        } => {
            if !p_ok(start) || !p_ok(end) || !length_ok(*width) || mid.is_some_and(|m| !p_ok(&m)) {
                return Err(bad("add_track"));
            }
            if pt(*start) == pt(*end) {
                return Err(CommandError(
                    "add_track: start and end are the same point".into(),
                ));
            }
            if let Some(m) = mid
                && crate::geom::circle_through(pt(*start), pt(*m), pt(*end)).is_none()
            {
                return Err(CommandError(
                    "add_track: the arc's middle point lies on the line through its ends".into(),
                ));
            }
        }
        C::Delete { items } => nonempty(items, "delete")?,
        C::MoveTrackEnd { to, .. } => {
            if !p_ok(to) {
                return Err(bad("move_track_end"));
            }
        }
        C::MoveTracks { tracks, by, .. } => {
            nonempty(tracks, "move_tracks")?;
            if !p_ok(by) {
                return Err(bad("move_tracks"));
            }
        }
        C::SetTrackWidth { tracks, width } => {
            nonempty(tracks, "set_track_width")?;
            if !length_ok(*width) {
                return Err(bad("set_track_width"));
            }
        }
        C::SetTrackLayer { tracks, .. } => nonempty(tracks, "set_track_layer")?,
        C::SetNet { items, .. } => nonempty(items, "set_net")?,
        C::AddVia {
            at,
            size,
            drill,
            from,
            to,
            ..
        } => {
            if !p_ok(at) || !length_ok(*size) || !length_ok(*drill) {
                return Err(bad("add_via"));
            }
            if from.is_some() && from == to {
                return Err(CommandError(
                    "add_via: a via needs two different layers".into(),
                ));
            }
        }
        C::MoveVias { vias, by, .. } => {
            nonempty(vias, "move_vias")?;
            if !p_ok(by) {
                return Err(bad("move_vias"));
            }
        }
        C::RenameNet { from, to } => {
            if from == to {
                return Err(CommandError(
                    "rename_net: the new name is the old one".into(),
                ));
            }
        }
        C::SetZoneOutline { polygons, .. } => {
            if polygons.iter().flatten().any(|p| !p_ok(p)) {
                return Err(bad("set_zone_outline"));
            }
        }
        C::MoveZoneVertex { to, .. } => {
            if !p_ok(to) {
                return Err(bad("move_zone_vertex"));
            }
        }
        C::MoveZone { by, .. } => {
            if !p_ok(by) {
                return Err(bad("move_zone"));
            }
        }
        C::SetZonePriority { priority, .. } => {
            if !(0..=u32::MAX as i64).contains(priority) {
                return Err(CommandError(
                    "set_zone_priority: KiCad's zone priority is 0 or more (32 bits)".into(),
                ));
            }
        }
        C::AddKeepout { polygon, .. } => {
            if polygon.iter().any(|p| !p_ok(p)) {
                return Err(bad("add_keepout"));
            }
        }
        C::AddGraphic { width, .. } => {
            if !(width.is_finite() && *width >= 0.0 && *width <= COORD_LIMIT) {
                return Err(bad("add_graphic"));
            }
        }
        C::MoveGraphics { items, by } => {
            nonempty(items, "move_graphics")?;
            if !p_ok(by) {
                return Err(bad("move_graphics"));
            }
        }
        C::AddText {
            text,
            at,
            angle,
            size,
            thickness,
            ..
        } => {
            if text.is_empty() {
                return Err(CommandError("add_text: the text is empty".into()));
            }
            if !p_ok(at)
                || !angle.is_finite()
                || size.is_some_and(|v| !length_ok(v))
                || thickness.is_some_and(|v| !length_ok(v))
            {
                return Err(bad("add_text"));
            }
        }
        C::FlipFootprint { .. }
        | C::SetFootprintField { .. }
        | C::SetPadNet { .. }
        | C::SetZoneLayers { .. }
        | C::SetGraphicShape { .. } => {}
    }
    Ok(())
}

/// Every number a plan writes must be one KiCad can read back (moves and turns can leave the range).
fn ops_ok(ops: &[Op]) -> Result<(), CommandError> {
    for op in ops {
        let ok = match op {
            Op::Num(_, _, v, _) => coord_ok(*v),
            Op::Pts(_, list) => list.coords.iter().all(|&v| coord_ok(v)),
            _ => true,
        };
        if !ok {
            return Err(CommandError(format!(
                "refused: the edit would put a point or size outside KiCad's range (+-{COORD_LIMIT} mm)"
            )));
        }
    }
    Ok(())
}

impl BoardEditor {
    /// Plan a command on the board as it is now and make it an undoable tree command (not applied yet:
    /// run it with `Session::execute`, then `refresh`). Refused commands change nothing.
    pub fn command(
        &self,
        doc: &Document,
        cmd: &BoardCommand,
        uuids: &mut dyn UuidSource,
    ) -> Result<TreeCommand, CommandError> {
        let mut p = Plan {
            e: self,
            doc,
            ops: Vec::new(),
        };
        validate(cmd)?;
        let label = plan(&mut p, cmd, uuids)?;
        let ops = p.ops;
        ops_ok(&ops)?;
        let key = self.key().to_string();
        let k2 = key.clone();
        Ok(TreeCommand::new(label, &[key.as_str()], move |rec| {
            apply(rec, &k2, ops)
        }))
    }

    /// Plan, execute in the session and refresh.
    pub fn execute(
        &mut self,
        session: &mut metaclaw_kicad::Session,
        cmd: &BoardCommand,
        uuids: &mut dyn UuidSource,
    ) -> Result<crate::live::Refresh, CommandError> {
        let doc = session
            .document(self.key())
            .ok_or_else(|| CommandError(format!("{} is not open", self.key())))?;
        let c = self.command(doc, cmd, uuids)?;
        // The command runs in a group of its own so that it can be taken back without a trace when the
        // edited board cannot be read (a hostile file can make an item unreadable after an edit).
        let own_group = !session.history().is_grouping();
        if own_group {
            session.begin_group(c.label())?;
        }
        if let Err(e) = session.execute(Box::new(c)) {
            if own_group {
                session.end_group()?;
            }
            return Err(e.into());
        }
        match self.after_step(session) {
            Ok(r) => {
                if own_group {
                    session.end_group()?;
                }
                Ok(r)
            }
            Err(err) if own_group => {
                session.cancel_group()?;
                let doc = session
                    .document(self.key())
                    .ok_or_else(|| CommandError(format!("{} is not open", self.key())))?;
                self.rebuild(doc)?;
                Err(CommandError(format!(
                    "refused: the edited board could not be read ({err})"
                )))
            }
            Err(err) => Err(CommandError(format!(
                "the edited board could not be read ({err}); cancel the open group, then refresh"
            ))),
        }
    }

    pub fn undo(
        &mut self,
        session: &mut metaclaw_kicad::Session,
    ) -> Result<crate::live::Refresh, CommandError> {
        session.undo()?;
        self.after_step(session)
    }

    pub fn redo(
        &mut self,
        session: &mut metaclaw_kicad::Session,
    ) -> Result<crate::live::Refresh, CommandError> {
        session.redo()?;
        self.after_step(session)
    }

    fn after_step(
        &mut self,
        session: &metaclaw_kicad::Session,
    ) -> Result<crate::live::Refresh, CommandError> {
        let doc = session
            .document(self.key())
            .ok_or_else(|| CommandError(format!("{} is not open", self.key())))?;
        Ok(self.refresh(doc)?)
    }
}

fn plan(
    p: &mut Plan<'_>,
    cmd: &BoardCommand,
    uuids: &mut dyn UuidSource,
) -> Result<String, CommandError> {
    use BoardCommand as C;
    let b = p.b();
    let doc = p.doc;
    Ok(match cmd {
        C::MoveFootprints { footprints, by } => {
            for k in footprints {
                let fi = p.of_kind(k, ItemKind::Footprint)?;
                p.locked_ok(
                    ItemRef {
                        kind: ItemKind::Footprint,
                        index: fi,
                    },
                    "move it",
                )?;
                p.move_footprint(fi, pt(*by))?;
            }
            format!("Move {} footprint(s)", footprints.len())
        }
        C::RotateFootprint { footprint, angle } => {
            let fi = p.of_kind(footprint, ItemKind::Footprint)?;
            p.locked_ok(
                ItemRef {
                    kind: ItemKind::Footprint,
                    index: fi,
                },
                "rotate it",
            )?;
            if !angle.is_finite() {
                return Err(CommandError("angle not finite".into()));
            }
            p.rotate_footprint(fi, *angle)?;
            format!("Rotate {}", b.footprints[fi as usize].reference)
        }
        C::FlipFootprint {
            footprint,
            direction,
        } => {
            let fi = p.of_kind(footprint, ItemKind::Footprint)?;
            p.locked_ok(
                ItemRef {
                    kind: ItemKind::Footprint,
                    index: fi,
                },
                "flip it",
            )?;
            p.flip_footprint(fi, *direction)?;
            format!("Flip {}", b.footprints[fi as usize].reference)
        }
        C::SetFootprintField {
            footprint,
            name,
            value,
        } => {
            let fi = p.of_kind(footprint, ItemKind::Footprint)?;
            if name.is_empty() {
                return Err(CommandError("a field needs a name".into()));
            }
            p.set_field(fi, name, value, uuids.next_uuid());
            format!("Set {name} of {}", b.footprints[fi as usize].reference)
        }
        C::SetLocked { items, locked } => {
            for k in items {
                let r = p.item(k)?;
                if !matches!(
                    r.kind,
                    ItemKind::Footprint
                        | ItemKind::Track
                        | ItemKind::Via
                        | ItemKind::Zone
                        | ItemKind::Graphic
                ) {
                    return Err(CommandError(format!(
                        "{k}: a {:?} cannot be locked",
                        r.kind
                    )));
                }
                p.set_locked(r, *locked)?;
            }
            if *locked {
                "Lock".into()
            } else {
                "Unlock".into()
            }
        }
        C::AddTrack {
            start,
            end,
            mid,
            width,
            layer,
            net,
        } => {
            p.add_track(
                pt(*start),
                mid.map(pt),
                pt(*end),
                *width,
                layer,
                net,
                uuids.next_uuid(),
            )?;
            "Add track".into()
        }
        C::Delete { items } => {
            let mut nodes: Vec<NodeId> = Vec::new();
            let mut keys: Vec<String> = Vec::new();
            for k in items {
                let r = p.item(k)?;
                let node = b.node_of(r);
                // Children of a removed footprint go with it.
                let owner = match r.kind {
                    ItemKind::Pad => Some(b.pads[r.index as usize].footprint),
                    ItemKind::Graphic => b.graphics[r.index as usize].owner,
                    ItemKind::Text => b.texts[r.index as usize].owner,
                    ItemKind::Zone => b.zones[r.index as usize].owner,
                    ItemKind::Dimension => b.dimensions[r.index as usize].owner,
                    _ => None,
                };
                if let Some(o) = owner
                    && items.iter().any(|x| {
                        b.find_key(x)
                            == Some(ItemRef {
                                kind: ItemKind::Footprint,
                                index: o,
                            })
                    })
                {
                    continue;
                }
                if matches!(r.kind, ItemKind::Text)
                    && owner.is_some()
                    && doc.has_head(node, "property")
                {
                    return Err(CommandError(format!(
                        "{k} is a footprint field: set it empty instead"
                    )));
                }
                if !nodes.contains(&node) {
                    nodes.push(node);
                    keys.push(b.key_of(r).to_string());
                }
            }
            for n in &nodes {
                p.ops.push(Op::Remove(*n));
            }
            // Groups and generated items (tuning patterns) name their members by uuid.
            let owners: Vec<NodeId> = b
                .groups
                .iter()
                .map(|g| g.node)
                .chain(
                    doc.child_lists(doc.root())
                        .filter(|&c| doc.has_head(c, "generated")),
                )
                .collect();
            for g in owners {
                let Some(m) = doc.find_list(g, "members") else {
                    continue;
                };
                for k in 1..doc.len(m) {
                    if let Some(a) = doc.atom_at(m, k)
                        && doc.value(a).is_some_and(|v| keys.iter().any(|x| *x == *v))
                    {
                        p.ops.push(Op::Remove(a));
                    }
                }
            }
            format!("Delete {} item(s)", nodes.len())
        }
        C::MoveTrackEnd {
            track,
            end,
            to,
            drag,
        } => {
            let ti = p.of_kind(track, ItemKind::Track)?;
            p.locked_ok(
                ItemRef {
                    kind: ItemKind::Track,
                    index: ti,
                },
                "move it",
            )?;
            let t = &b.tracks[ti as usize];
            let (h, old) = match end {
                TrackEnd::Start => ("start", t.start),
                TrackEnd::End => ("end", t.end),
            };
            let l = p
                .sub(t.node, h)
                .ok_or_else(|| CommandError("track without its end".into()))?;
            p.set_xy(l, pt(*to));
            if *drag {
                for o in p.ends_at(old, t.net, crate::layers::LayerSet::single(t.layer), &[ti]) {
                    p.set_xy(o, pt(*to));
                }
            }
            "Move track end".into()
        }
        C::MoveTracks { tracks, by, drag } => {
            let by = pt(*by);
            let mut idx = Vec::new();
            for k in tracks {
                let ti = p.of_kind(k, ItemKind::Track)?;
                p.locked_ok(
                    ItemRef {
                        kind: ItemKind::Track,
                        index: ti,
                    },
                    "move it",
                )?;
                idx.push(ti);
            }
            for &ti in &idx {
                let t = &b.tracks[ti as usize];
                for h in ["start", "mid", "end"] {
                    if let Some(l) = p.sub(t.node, h)
                        && let Some(q) = p.xy(l)
                    {
                        p.set_xy(l, q.plus(by));
                    }
                }
                if *drag {
                    for q in [t.start, t.end] {
                        for o in p.ends_at(q, t.net, crate::layers::LayerSet::single(t.layer), &idx)
                        {
                            p.set_xy(o, q.plus(by));
                        }
                    }
                }
            }
            format!("Move {} track(s)", idx.len())
        }
        C::SetTrackWidth { tracks, width } => {
            if width.is_nan() || *width <= 0.0 {
                return Err(CommandError("track width must be positive".into()));
            }
            for k in tracks {
                let ti = p.of_kind(k, ItemKind::Track)?;
                let w = p
                    .sub(b.tracks[ti as usize].node, "width")
                    .ok_or_else(|| CommandError("track without width".into()))?;
                p.ops.push(Op::Num(w, 1, *width, Some(6)));
            }
            "Set track width".into()
        }
        C::SetTrackLayer { tracks, layer } => {
            p.copper_layer(layer)?;
            for k in tracks {
                let ti = p.of_kind(k, ItemKind::Track)?;
                let l = p
                    .sub(b.tracks[ti as usize].node, "layer")
                    .ok_or_else(|| CommandError("track without layer".into()))?;
                p.ops.push(Op::Str(l, 1, layer.clone()));
            }
            format!("Move track(s) to {layer}")
        }
        C::SetNet { items, net } => {
            p.check_net(net)?;
            for k in items {
                let r = p.item(k)?;
                if !matches!(r.kind, ItemKind::Track | ItemKind::Via | ItemKind::Zone) {
                    return Err(CommandError(format!(
                        "{k}: set the net of a pad with set_pad_net"
                    )));
                }
                p.set_net_of(b.node_of(r), net);
            }
            format!("Set net {net}")
        }
        C::AddVia {
            at,
            size,
            drill,
            from,
            to,
            net,
        } => {
            let cu = &b.layers.copper;
            let first = cu
                .first()
                .map(|&l| b.layers.name(l).to_string())
                .unwrap_or("F.Cu".into());
            let last = cu
                .last()
                .map(|&l| b.layers.name(l).to_string())
                .unwrap_or("B.Cu".into());
            let from = from.clone().unwrap_or(first);
            let to = to.clone().unwrap_or(last);
            p.add_via(pt(*at), *size, *drill, &from, &to, net, uuids.next_uuid())?;
            "Add via".into()
        }
        C::MoveVias { vias, by, drag } => {
            let by = pt(*by);
            for k in vias {
                let vi = p.of_kind(k, ItemKind::Via)?;
                p.locked_ok(
                    ItemRef {
                        kind: ItemKind::Via,
                        index: vi,
                    },
                    "move it",
                )?;
                let v = &b.vias[vi as usize];
                let at = p
                    .sub(v.node, "at")
                    .ok_or_else(|| CommandError("via without (at)".into()))?;
                p.set_xy(at, v.at.plus(by));
                if *drag {
                    for o in p.ends_at(v.at, v.net, v.span, &[]) {
                        p.set_xy(o, v.at.plus(by));
                    }
                }
            }
            format!("Move {} via(s)", vias.len())
        }
        C::RenameNet { from, to } => {
            let ni = b
                .net_by_name(from)
                .ok_or_else(|| CommandError(format!("no net {from}")))?;
            if to.is_empty() || ni == 0 {
                return Err(CommandError("net names must not be empty".into()));
            }
            let table = b.net(ni).node.filter(|_| b.net(ni).code.is_some());
            if let Some(n) = table {
                if b.net_by_name(to).is_some() {
                    return Err(CommandError(format!(
                        "net {to} exists; this board names nets by number, so nets cannot be merged here"
                    )));
                }
                p.ops.push(Op::Str(n, 2, to.clone()));
            }
            let mut nodes: Vec<NodeId> = Vec::new();
            let live = |k, i: usize| {
                b.is_live(ItemRef {
                    kind: k,
                    index: i as u32,
                })
            };
            for (i, x) in b.pads.iter().enumerate() {
                if x.net == ni && live(ItemKind::Pad, i) {
                    nodes.push(x.node);
                }
            }
            for (i, x) in b.tracks.iter().enumerate() {
                if x.net == ni && live(ItemKind::Track, i) {
                    nodes.push(x.node);
                }
            }
            for (i, x) in b.vias.iter().enumerate() {
                if x.net == ni && live(ItemKind::Via, i) {
                    nodes.push(x.node);
                }
            }
            for (i, x) in b.zones.iter().enumerate() {
                if x.net == ni && live(ItemKind::Zone, i) {
                    nodes.push(x.node);
                }
            }
            for (i, x) in b.graphics.iter().enumerate() {
                if x.net == ni && live(ItemKind::Graphic, i) {
                    nodes.push(x.node);
                }
            }
            for n in nodes {
                if let Some(nl) = p.sub(n, "net") {
                    if doc.len(nl) >= 3 {
                        p.ops.push(Op::Str(nl, 2, to.clone()));
                    } else if doc.atom_at(nl, 1).is_some_and(|a| doc.is_quoted(a)) {
                        p.ops.push(Op::Str(nl, 1, to.clone()));
                    }
                }
                if let Some(nn) = p.sub(n, "net_name") {
                    p.ops.push(Op::Str(nn, 1, to.clone()));
                }
            }
            format!("Rename net {from} to {to}")
        }
        C::SetPadNet { pad, net } => {
            let pi = p.of_kind(pad, ItemKind::Pad)?;
            p.check_net(net)?;
            p.set_net_of(b.pads[pi as usize].node, net);
            format!("Set pad net {net}")
        }
        C::SetZoneOutline { zone, polygons } => {
            let zi = p.of_kind(zone, ItemKind::Zone)?;
            if polygons.is_empty() || polygons.iter().any(|r| r.len() < 3) {
                return Err(CommandError(
                    "a zone outline needs rings of 3 or more points".into(),
                ));
            }
            let z = &b.zones[zi as usize];
            let existing = doc.find_lists(z.node, "polygon");
            for (k, ring) in polygons.iter().enumerate() {
                match existing.get(k) {
                    Some(&pl) => match p.sub(pl, "pts") {
                        Some(pts) => {
                            let coords: Vec<f64> = ring.iter().flat_map(|q| [q[0], q[1]]).collect();
                            let list = PointList::from_xy(&coords)?;
                            p.ops.push(Op::Pts(pts, list));
                        }
                        None => p.ops.push(Op::Replace(
                            pl,
                            format!("(polygon {})", Plan::pts_text(ring)),
                        )),
                    },
                    None => {
                        let text = format!("(polygon {})", Plan::pts_text(ring));
                        match existing.last() {
                            Some(&l) => p.ops.push(Op::After(l, text)),
                            None => p.ops.push(Op::At(z.node, doc.len(z.node), text)),
                        }
                    }
                }
            }
            for &extra in existing.iter().skip(polygons.len()) {
                p.ops.push(Op::Remove(extra));
            }
            "Edit zone outline".into()
        }
        C::MoveZoneVertex {
            zone,
            polygon,
            index,
            to,
        } => {
            let zi = p.of_kind(zone, ItemKind::Zone)?;
            let z = &b.zones[zi as usize];
            let pl = *doc
                .find_lists(z.node, "polygon")
                .get(*polygon)
                .ok_or_else(|| CommandError("no such polygon".into()))?;
            let pts = p
                .sub(pl, "pts")
                .ok_or_else(|| CommandError("polygon without points".into()))?;
            let mut list = doc
                .read_points(pts)
                .map_err(|e| CommandError(e.to_string()))?;
            if *index >= list.count() || list.kinds[*index] != metaclaw_kicad::POINT_XY {
                return Err(CommandError("no such (xy) vertex".into()));
            }
            let o = list.offsets[*index] as usize;
            list.coords[o] = to[0];
            list.coords[o + 1] = to[1];
            p.ops.push(Op::Pts(pts, list));
            "Move zone corner".into()
        }
        C::MoveZone { zone, by } => {
            let zi = p.of_kind(zone, ItemKind::Zone)?;
            p.locked_ok(
                ItemRef {
                    kind: ItemKind::Zone,
                    index: zi,
                },
                "move it",
            )?;
            let by = pt(*by);
            p.map_board_item(b.zones[zi as usize].node, &|q| q.plus(by))?;
            "Move zone".into()
        }
        C::SetZonePriority { zone, priority } => {
            let zi = p.of_kind(zone, ItemKind::Zone)?;
            let node = b.zones[zi as usize].node;
            match p.sub(node, "priority") {
                Some(l) if *priority == 0 => p.ops.push(Op::Remove(l)),
                Some(l) => p.ops.push(Op::Raw(
                    doc.atom_at(l, 1).unwrap_or(l),
                    priority.to_string(),
                )),
                None if *priority == 0 => {}
                None => {
                    let text = format!("(priority {priority})");
                    match p
                        .sub(node, "hatch")
                        .or_else(|| p.sub(node, "name"))
                        .or_else(|| p.sub(node, "uuid"))
                    {
                        Some(a) => p.ops.push(Op::After(a, text)),
                        None => p.ops.push(Op::At(node, 1, text)),
                    }
                }
            }
            format!("Set zone priority {priority}")
        }
        C::SetZoneLayers { zone, layers } => {
            let zi = p.of_kind(zone, ItemKind::Zone)?;
            if layers.is_empty() {
                return Err(CommandError("a zone needs a layer".into()));
            }
            for l in layers {
                p.layer(l)?;
            }
            let z = &b.zones[zi as usize];
            let text = if layers.len() == 1 {
                format!("(layer {})", q(&layers[0]))
            } else {
                format!(
                    "(layers {})",
                    layers.iter().map(|l| q(l)).collect::<Vec<_>>().join(" ")
                )
            };
            let old: Vec<NodeId> = ["layer", "layers"]
                .iter()
                .filter_map(|h| p.sub(z.node, h))
                .collect();
            match old.first() {
                Some(&o) => {
                    p.ops.push(Op::Replace(o, text));
                    for &x in &old[1..] {
                        p.ops.push(Op::Remove(x));
                    }
                }
                None => p.ops.push(Op::At(z.node, 1, text)),
            }
            for f in doc.find_lists(z.node, "filled_polygon") {
                let keep = p
                    .sub(f, "layer")
                    .and_then(|l| doc.str_at(l, 1))
                    .is_some_and(|n| layers.iter().any(|x| *x == *n));
                if !keep {
                    p.ops.push(Op::Remove(f));
                }
            }
            "Set zone layers".into()
        }
        C::AddKeepout {
            layers,
            polygon,
            rules,
            name,
        } => {
            if layers.is_empty() || polygon.len() < 3 {
                return Err(CommandError(
                    "a keep-out needs a layer and 3 or more points".into(),
                ));
            }
            for l in layers {
                p.layer(l)?;
            }
            let lay = if layers.len() == 1 {
                format!("(layer {})", q(&layers[0]))
            } else {
                format!(
                    "(layers {})",
                    layers.iter().map(|l| q(l)).collect::<Vec<_>>().join(" ")
                )
            };
            let na = |x: bool| if x { "not_allowed" } else { "allowed" };
            let name = name
                .as_ref()
                .map(|n| format!(" (name {})", q(n)))
                .unwrap_or_default();
            let text = format!(
                "(zone {lay} (uuid {}){name} (hatch edge 0.5) (connect_pads (clearance 0)) (min_thickness 0.25) \
                 (keepout (tracks {}) (vias {}) (pads {}) (copperpour {}) (footprints {})) \
                 (placement (enabled no) (sheetname \"\")) (fill (thermal_gap 0.5) (thermal_bridge_width 0.5)) \
                 (polygon {}))",
                q(&uuids.next_uuid()),
                na(rules.tracks),
                na(rules.vias),
                na(rules.pads),
                na(rules.copperpour),
                na(rules.footprints),
                Plan::pts_text(polygon)
            );
            p.insert_top(&["zone"], &["group"], text);
            "Add keep-out".into()
        }
        C::AddGraphic {
            layer,
            shape,
            width,
            fill,
        } => {
            p.layer(layer)?;
            shape_ok(shape)?;
            let text = shape_text("gr_", shape, *width, *fill, layer, &uuids.next_uuid(), None);
            p.insert_top(
                &[
                    "gr_line",
                    "gr_arc",
                    "gr_circle",
                    "gr_rect",
                    "gr_poly",
                    "gr_curve",
                    "gr_text",
                    "gr_text_box",
                    "dimension",
                ],
                &["segment", "arc", "via", "zone", "group"],
                text,
            );
            "Add graphic".into()
        }
        C::SetGraphicShape { item, shape } => {
            let gi = p.of_kind(item, ItemKind::Graphic)?;
            shape_ok(shape)?;
            let g = &b.graphics[gi as usize];
            if g.owner.is_some() {
                return Err(CommandError(
                    "footprint graphics are edited in the footprint".into(),
                ));
            }
            p.locked_ok(
                ItemRef {
                    kind: ItemKind::Graphic,
                    index: gi,
                },
                "edit it",
            )?;
            // Only the head and the geometry lists change: stroke, fill, layer, net, uuid, lock and any
            // list this crate does not know stay as written.
            let (head, geom, closed) = shape_geometry(shape);
            let node = g.node;
            if let Some(h) = doc.child(node, 0)
                && doc.raw(h) != Some(&format!("gr_{head}")[..])
            {
                p.ops.push(Op::Raw(h, format!("gr_{head}")));
            }
            let mut first: Option<usize> = None;
            for c in doc.child_lists(node).collect::<Vec<_>>() {
                if matches!(
                    doc.head(c),
                    Some("start")
                        | Some("mid")
                        | Some("end")
                        | Some("center")
                        | Some("pts")
                        | Some("angle")
                ) {
                    first = first.or(doc.index_of(c));
                    p.ops.push(Op::Remove(c));
                }
            }
            // Geometry goes where it was (KiCad's order: right after the head and a `locked`).
            let at = first.unwrap_or(1);
            for text in geom.into_iter().rev() {
                p.ops.push(Op::At(node, at, text));
            }
            match (closed, p.sub(node, "fill")) {
                (true, None) => {
                    let f = if g.fill { "(fill yes)" } else { "(fill no)" };
                    match p.sub(node, "stroke") {
                        Some(st) => p.ops.push(Op::After(st, f.into())),
                        None => p.ops.push(Op::At(node, doc.len(node), f.into())),
                    }
                }
                (false, Some(f)) => p.ops.push(Op::Remove(f)),
                _ => {}
            }
            "Edit graphic".into()
        }
        C::MoveGraphics { items, by } => {
            let by = pt(*by);
            for k in items {
                let r = p.item(k)?;
                let node = b.node_of(r);
                let owned = match r.kind {
                    ItemKind::Graphic => b.graphics[r.index as usize].owner.is_some(),
                    ItemKind::Text => b.texts[r.index as usize].owner.is_some(),
                    ItemKind::Dimension => b.dimensions[r.index as usize].owner.is_some(),
                    _ => {
                        return Err(CommandError(format!(
                            "{k}: move_graphics moves graphics, texts and dimensions"
                        )));
                    }
                };
                if owned {
                    return Err(CommandError(format!("{k} belongs to a footprint")));
                }
                p.locked_ok(r, "move it")?;
                for h in ["start", "end", "mid", "center", "at"] {
                    if let Some(l) = p.sub(node, h)
                        && let Some(q) = p.xy(l)
                    {
                        p.set_xy(l, q.plus(by));
                    }
                }
                p.map_board_item(node, &|q| q.plus(by))?;
            }
            format!("Move {} item(s)", items.len())
        }
        C::AddText {
            layer,
            text,
            at,
            angle,
            size,
            thickness,
        } => {
            p.layer(layer)?;
            let s = size.unwrap_or(1.0);
            let th = thickness.unwrap_or(s * 0.15);
            let mirror = if layer.starts_with("B.") {
                " (justify mirror)"
            } else {
                ""
            };
            let t = format!(
                "(gr_text {} (at {} {} {}) (layer {}) (uuid {}) (effects (font (size {} {}) (thickness {})){mirror}))",
                q(text),
                num(at[0]),
                num(at[1]),
                format_kicad_number(norm360(*angle), Some(6)).unwrap_or_else(|| "0".into()),
                q(layer),
                q(&uuids.next_uuid()),
                num(s),
                num(s),
                num(th)
            );
            p.insert_top(
                &[
                    "gr_line",
                    "gr_arc",
                    "gr_circle",
                    "gr_rect",
                    "gr_poly",
                    "gr_curve",
                    "gr_text",
                    "gr_text_box",
                    "dimension",
                ],
                &["segment", "arc", "via", "zone", "group"],
                t,
            );
            "Add text".into()
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn angles_and_layers() {
        assert_eq!(norm180(270.0), -90.0);
        assert_eq!(norm180(-180.0), 180.0);
        assert_eq!(norm360(-90.0), 270.0);
        assert_eq!(norm360(360.0000000001), 0.0);
        assert_eq!(flip_layer_name("F.Cu", 6), "B.Cu");
        assert_eq!(flip_layer_name("B.SilkS", 6), "F.SilkS");
        assert_eq!(flip_layer_name("In1.Cu", 6), "In4.Cu");
        assert_eq!(flip_layer_name("In2.Cu", 4), "In1.Cu");
        assert_eq!(flip_layer_name("*.Cu", 4), "*.Cu");
        assert_eq!(flip_layer_name("User.1", 4), "User.1");
        let mut u = SequentialUuids::new(7);
        let a = u.next_uuid();
        assert_eq!(a.len(), 36);
        assert_ne!(a, u.next_uuid());
        assert!(matches!(
            crate::model::ItemKey::parse(&a),
            crate::model::ItemKey::Uuid(_)
        ));
    }

    #[test]
    fn commands_serialise() {
        let c = BoardCommand::MoveFootprints {
            footprints: vec!["a".into()],
            by: [1.0, 2.0],
        };
        let s = serde_json::to_string(&c).unwrap_or_default();
        assert_eq!(
            s,
            r#"{"op":"move_footprints","footprints":["a"],"by":[1.0,2.0]}"#
        );
        let back: BoardCommand =
            serde_json::from_str(r#"{"op":"flip_footprint","footprint":"x"}"#).unwrap_or(c.clone());
        assert_eq!(
            back,
            BoardCommand::FlipFootprint {
                footprint: "x".into(),
                direction: FlipDirection::TopBottom
            }
        );
    }
}
