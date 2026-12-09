//! Group 3 (feature `pcb`) wasm-bindgen methods: the board of a `KicadProject`. Small answers are JSON; every
//! array sized by the board leaves in a `KicadArrays` carrier (one copy out of linear memory per array, taken
//! once and transferred by the worker). Conventions as `wasm.rs`.

use serde::Serialize;
use serde_json::{Value, json as j};
use wasm_bindgen::prelude::*;

use crate::board::{CrossProbe, Scene3dBuffers, Slot};
use crate::board_edit::{BoardStepPart, DragTransform};
use crate::error::{ApiError, ErrorKind};
use crate::wasm::{json, thrown};
use crate::wasm_project::KicadProject;

/// Typed arrays and the JSON that places them. `meta()` is JSON in which every array is a marker object
/// `{"$a": "f32" | "u32" | "u16" | "u8", "k": n}`; `take_<type>(n)` moves array n of that type out (a second
/// take gives an empty array). The worker replaces each marker by its array and frees the carrier at once.
#[wasm_bindgen]
#[derive(Default)]
pub struct KicadArrays {
    meta: String,
    f32s: Vec<Vec<f32>>,
    u32s: Vec<Vec<u32>>,
    u16s: Vec<Vec<u16>>,
    u8s: Vec<Vec<u8>>,
}

impl KicadArrays {
    fn f32(&mut self, v: Vec<f32>) -> Value {
        self.f32s.push(v);
        j!({ "$a": "f32", "k": self.f32s.len() - 1 })
    }
    fn u32(&mut self, v: Vec<u32>) -> Value {
        self.u32s.push(v);
        j!({ "$a": "u32", "k": self.u32s.len() - 1 })
    }
    fn u16(&mut self, v: Vec<u16>) -> Value {
        self.u16s.push(v);
        j!({ "$a": "u16", "k": self.u16s.len() - 1 })
    }
    fn u8(&mut self, v: Vec<u8>) -> Value {
        self.u8s.push(v);
        j!({ "$a": "u8", "k": self.u8s.len() - 1 })
    }

    /// A `SlotBuffers` value: `layer`, `cls`, `count` and the arrays of its class under their signed names.
    fn slot(&mut self, s: Slot) -> Value {
        let f = Slot::fields(s.cls);
        let mut o = serde_json::Map::new();
        o.insert("layer".into(), Value::from(s.layer));
        o.insert("cls".into(), Value::from(s.cls));
        o.insert("count".into(), Value::from(s.count));
        o.insert(f.floats.into(), self.f32(s.floats));
        o.insert(f.items.into(), self.u32(s.items));
        if let Some(n) = f.indices {
            o.insert(n.into(), self.u32(s.indices));
        }
        if let Some(n) = f.bytes {
            o.insert(n.into(), self.u8(s.bytes));
        }
        if let Some(n) = f.flags {
            o.insert(n.into(), self.u16(s.flags));
        }
        Value::Object(o)
    }

    fn scene3d(&mut self, s: Scene3dBuffers) -> Result<Value, String> {
        #[derive(Serialize)]
        #[serde(rename_all = "camelCase")]
        struct Head<'a> {
            laminate_bottom: f64,
            laminate_top: f64,
            total_thickness: f64,
            stack_assumed: bool,
            copper: &'a [crate::board::LayerZRow],
            masks: &'a [crate::board::LayerZRow],
            dielectrics: &'a [crate::board::DielectricRow],
        }
        let head = Head {
            laminate_bottom: s.laminate_bottom,
            laminate_top: s.laminate_top,
            total_thickness: s.total_thickness,
            stack_assumed: s.stack_assumed,
            copper: &s.copper,
            masks: &s.masks,
            dielectrics: &s.dielectrics,
        };
        let mut v = serde_json::to_value(&head)
            .map_err(|e| ApiError::new(ErrorKind::Panic, format!("serialising: {e}")).to_json())?;
        let o = v
            .as_object_mut()
            .ok_or_else(|| ApiError::new(ErrorKind::Panic, "scene head").to_json())?;
        o.insert("substratePositions".into(), self.f32(s.substrate_positions));
        o.insert("substrateIndices".into(), self.u32(s.substrate_indices));
        o.insert("wallCoords".into(), self.f32(s.wall_coords));
        o.insert("wallStarts".into(), self.u32(s.wall_starts));
        o.insert("wallHole".into(), self.u8(s.wall_hole));
        o.insert("drills".into(), self.f32(s.drills));
        o.insert("drillFlags".into(), self.u8(s.drill_flags));
        o.insert("drillItems".into(), self.u32(s.drill_items));
        o.insert("bodies".into(), self.f32(s.bodies));
        o.insert("bodyFlags".into(), self.u8(s.body_flags));
        o.insert("bodyItems".into(), self.u32(s.body_items));
        Ok(v)
    }

    /// A `BoardStepPart` value (camelCase as signed; `staleZones` is W2's addition).
    fn step_part(&mut self, p: BoardStepPart) -> Value {
        let slots: Vec<Value> = p.slots.iter().map(|&(l, m)| j!([l, m])).collect();
        let buffers: Vec<Value> = p.buffers.into_iter().map(|s| self.slot(s)).collect();
        j!({
            "slots": slots,
            "buffers": buffers,
            "added": self.u32(p.added),
            "changed": self.u32(p.changed),
            "removed": self.u32(p.removed),
            "itemCapacity": p.item_capacity,
            "drills": p.drills,
            "outline": p.outline,
            "ratsnest": p.ratsnest,
            "scene3d": p.scene3d,
            "markersStale": p.markers_stale,
            "staleZones": self.u32(p.stale_zones),
        })
    }

    /// One parts3d array (INTERFACE.md 3) under its marker.
    #[cfg(feature = "parts3d")]
    fn parts3d_array(&mut self, a: metaclaw_kicad_parts3d::scene::ArrayRef<'_>) -> Value {
        use metaclaw_kicad_parts3d::scene::ArrayRef;
        match a {
            ArrayRef::F32(v) => self.f32(v.to_vec()),
            ArrayRef::U32(v) => self.u32(v.to_vec()),
            ArrayRef::U8(v) => self.u8(v.to_vec()),
        }
    }

    /// `Parts3dBuffers` / `Parts3dDelta`: `meta` (the crate's meta JSON) and every named array.
    #[cfg(feature = "parts3d")]
    fn parts3d<'a, M: Serialize>(
        &mut self,
        meta: &M,
        named: Vec<(
            &'static str,
            metaclaw_kicad_parts3d::scene::ArrayRef<'a>,
            usize,
        )>,
    ) -> Result<Value, String> {
        let mut o = serde_json::Map::new();
        o.insert(
            "meta".into(),
            serde_json::to_value(meta).map_err(|e| {
                ApiError::new(ErrorKind::Panic, format!("serialising: {e}")).to_json()
            })?,
        );
        for (name, arr, _) in named {
            let m = self.parts3d_array(arr);
            o.insert(name.into(), m);
        }
        Ok(Value::Object(o))
    }

    fn with_meta(mut self, meta: &Value) -> Result<KicadArrays, String> {
        self.meta = json(meta)?;
        Ok(self)
    }
}

#[wasm_bindgen]
impl KicadArrays {
    /// JSON with array markers (see the struct).
    pub fn meta(&self) -> String {
        self.meta.clone()
    }

    pub fn take_f32(&mut self, k: u32) -> Vec<f32> {
        self.f32s
            .get_mut(k as usize)
            .map(std::mem::take)
            .unwrap_or_default()
    }

    pub fn take_u32(&mut self, k: u32) -> Vec<u32> {
        self.u32s
            .get_mut(k as usize)
            .map(std::mem::take)
            .unwrap_or_default()
    }

    pub fn take_u16(&mut self, k: u32) -> Vec<u16> {
        self.u16s
            .get_mut(k as usize)
            .map(std::mem::take)
            .unwrap_or_default()
    }

    pub fn take_u8(&mut self, k: u32) -> Vec<u8> {
        self.u8s
            .get_mut(k as usize)
            .map(std::mem::take)
            .unwrap_or_default()
    }
}

fn bad(message: String) -> String {
    ApiError::new(ErrorKind::BadCommand, message).to_json()
}

#[wasm_bindgen]
impl KicadProject {
    /// `BoardSummary` JSON.
    pub fn board_summary(&self) -> Result<String, String> {
        json(&thrown(self.inner.board_summary())?)
    }

    /// `SlotBuffers[]` (meta is the list).
    pub fn board_layers(&self, layers: &[u8], class_mask: u32) -> Result<KicadArrays, String> {
        let slots = thrown(self.inner.board_layers(layers, class_mask))?;
        let mut a = KicadArrays::default();
        let list: Vec<Value> = slots.into_iter().map(|s| a.slot(s)).collect();
        a.with_meta(&Value::Array(list))
    }

    /// `DrillSlot`.
    pub fn board_drills(&self) -> Result<KicadArrays, String> {
        let s = thrown(self.inner.board_drills())?;
        let mut a = KicadArrays::default();
        let v = a.slot(s);
        a.with_meta(&v)
    }

    /// `SegmentSlot` of the outline.
    pub fn board_outline(&self) -> Result<KicadArrays, String> {
        let s = thrown(self.inner.board_outline())?;
        let mut a = KicadArrays::default();
        let v = a.slot(s);
        a.with_meta(&v)
    }

    pub fn board_set_view(&self, visible: &[u8], active: u32) -> Result<(), String> {
        thrown(self.inner.board_set_view(visible, active))
    }

    /// An item id or `NO_ITEM` (`0xFFFFFFFF`).
    pub fn board_hover(&self, x: f64, y: f64, tol: f64) -> Result<u32, String> {
        thrown(self.inner.board_hover(x, y, tol))
    }

    /// `PickResult` (meta `{ ids, top }`).
    pub fn board_pick(&self, x: f64, y: f64, tol: f64) -> Result<KicadArrays, String> {
        let (ids, top) = thrown(self.inner.board_pick(x, y, tol))?;
        let mut a = KicadArrays::default();
        let ids = a.u32(ids);
        let top = serde_json::to_value(top).map_err(|e| bad(e.to_string()))?;
        a.with_meta(&j!({ "ids": ids, "top": top }))
    }

    pub fn board_rect(
        &self,
        x0: f64,
        y0: f64,
        x1: f64,
        y1: f64,
        touching: bool,
    ) -> Result<Vec<u32>, String> {
        thrown(self.inner.board_rect(x0, y0, x1, y1, touching))
    }

    /// `BoardAnchor` JSON or `null`.
    pub fn board_anchor(&self, x: f64, y: f64, radius: f64) -> Result<String, String> {
        json(&thrown(self.inner.board_anchor(x, y, radius))?)
    }

    /// `PropertySheet` JSON.
    pub fn board_properties(&self, ids: &[u32]) -> Result<String, String> {
        json(&thrown(self.inner.board_properties(ids))?)
    }

    pub fn board_members(&self, id: u32) -> Result<Vec<u32>, String> {
        thrown(self.inner.board_members(id))
    }

    pub fn board_owners(&self, ids: &[u32]) -> Result<Vec<u32>, String> {
        thrown(self.inner.board_owners(ids))
    }

    /// `NetRow[]` JSON.
    pub fn board_nets(&self) -> Result<String, String> {
        json(&thrown(self.inner.board_nets())?)
    }

    /// `net_json`: a JSON number (net code) or string (net name).
    pub fn board_net_items(&self, net_json: &str) -> Result<Vec<u32>, String> {
        let net: Value = serde_json::from_str(net_json).map_err(|e| bad(format!("net: {e}")))?;
        thrown(self.inner.board_net_items(&net))
    }

    /// `FindRow[]` JSON.
    pub fn board_find(&self, query: &str) -> Result<String, String> {
        json(&thrown(self.inner.board_find(query))?)
    }

    /// `PartRow[]` JSON.
    pub fn board_parts(&self) -> Result<String, String> {
        json(&thrown(self.inner.board_parts())?)
    }

    /// `Scene3dBuffers`.
    pub fn board_scene3d(&self) -> Result<KicadArrays, String> {
        let s = thrown(self.inner.board_scene3d())?;
        let mut a = KicadArrays::default();
        let v = a.scene3d(s)?;
        a.with_meta(&v)
    }

    /// `Parts3dBuffers` (feature `parts3d`): the board's closest-match part models; the scene is kept for
    /// `board_parts3d_update`.
    #[cfg(feature = "parts3d")]
    pub fn board_parts3d(&self) -> Result<KicadArrays, String> {
        let s = thrown(self.inner.board_parts3d())?;
        let mut a = KicadArrays::default();
        let v = a.parts3d(&s.meta, s.named())?;
        a.with_meta(&v)
    }

    /// `Parts3dDelta` (feature `parts3d`): the kept scene brought to the board as it is now.
    #[cfg(feature = "parts3d")]
    pub fn board_parts3d_update(&self) -> Result<KicadArrays, String> {
        let d = thrown(self.inner.board_parts3d_update())?;
        let mut a = KicadArrays::default();
        let v = a.parts3d(&d.meta, d.named())?;
        a.with_meta(&v)
    }

    /// `probe_json` is a `CrossProbe`; an item id or `NO_ITEM`.
    pub fn board_locate(&self, probe_json: &str) -> Result<u32, String> {
        let probe: CrossProbe =
            serde_json::from_str(probe_json).map_err(|e| bad(format!("probe: {e}")))?;
        thrown(self.inner.board_locate(&probe))
    }

    /// `CrossProbe` JSON or `null`.
    pub fn board_probe_of(&self, id: u32) -> Result<String, String> {
        json(&thrown(self.inner.board_probe_of(id))?)
    }

    /// One unit of the background zone build; true while more layers are queued.
    pub fn board_zone_step(&self) -> Result<bool, String> {
        thrown(self.inner.board_zone_step())
    }

    /// Zone layers still queued for the background build (status and tests; not a page method).
    pub fn board_zones_pending(&self) -> u32 {
        self.inner.board_zones_pending() as u32
    }

    /// `RatsnestBuffers` (meta `{ lines, nets, open }`).
    pub fn board_ratsnest(&self) -> Result<KicadArrays, String> {
        let r = thrown(self.inner.board_ratsnest())?;
        let mut a = KicadArrays::default();
        let lines = a.f32(r.lines);
        let nets = a.u32(r.nets);
        a.with_meta(&j!({ "lines": lines, "nets": nets, "open": r.open }))
    }

    /// `ratsnestOf(ids, transform)`: x1 y1 x2 y2 per line, the first point untransformed.
    #[allow(clippy::too_many_arguments)]
    pub fn board_ratsnest_of(
        &self,
        ids: &[u32],
        dx: f64,
        dy: f64,
        angle: f64,
        pivot_x: f64,
        pivot_y: f64,
    ) -> Result<Vec<f32>, String> {
        thrown(self.inner.board_ratsnest_of(
            ids,
            DragTransform {
                dx,
                dy,
                angle,
                pivot_x,
                pivot_y,
            },
        ))
    }

    /// Whether the board is editable now (status for tests; not a page method).
    pub fn board_editing(&self) -> bool {
        self.inner.board_editing()
    }

    /// The board part of the last step reply (`step`, `end_group`, `cancel_group`) as a carrier whose meta is
    /// the `BoardStepPart`, or `null` when that reply had none. The worker calls it right after the reply.
    pub fn take_step_part(&self) -> Result<KicadArrays, String> {
        let part = self.last_part.borrow_mut().take();
        let mut a = KicadArrays::default();
        let v = match part {
            Some(p) => a.step_part(p),
            None => Value::Null,
        };
        a.with_meta(&v)
    }
}
