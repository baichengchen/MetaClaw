//! The parts scene (INTERFACE.md 3, 4): build, arrays, incremental update.

use std::collections::{HashMap, HashSet};

use serde::Serialize;

use crate::PARTS3D_VERSION;
use crate::classify::{FAMILY_NAMES, Family};
use crate::input::{PadIn, PartIn, PartsInput};
use crate::material::{CLASS_COUNT, PALETTE, rgba};
use crate::mesh::{catalogue, id, triangles_of};
use crate::recipes::{Inst, PartGeom, build_part, flag};

/// `PART_FLAG` bits (INTERFACE.md 3.3).
pub mod part_flag {
    pub const DELETED: u8 = 1;
    pub const BACK: u8 = 2;
    pub const BOX: u8 = 4;
    pub const NOBODY: u8 = 8;
}

/// Board budgets (DESIGN.md 4.3).
pub const BOARD_TRIANGLE_BUDGET: usize = 1_500_000;
pub const BOARD_INSTANCE_BUDGET: usize = 100_000;

pub const BATCH_COUNT: usize = id::COUNT * 2;

#[derive(Clone, Debug, Default)]
pub struct BuildOptions {
    /// None = the crate's choice by budget.
    pub lod: Option<u8>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Counts {
    pub parts: u32,
    pub instances: u32,
    pub vertices: u32,
    /// Of the catalogue.
    pub triangles: u32,
    /// Sum over instances.
    pub drawn_triangles: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct Extent {
    pub top: f64,
    pub below: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct MeshMeta {
    pub name: &'static str,
    pub first_vertex: u32,
    pub vertex_count: u32,
    pub first_index: u32,
    pub index_count: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct BatchMeta {
    pub mesh: u32,
    pub translucent: bool,
    pub first: u32,
    pub count: u32,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct PaletteEntry {
    pub name: &'static str,
    pub rgba: [f64; 4],
}

#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Parts3dMeta {
    pub version: u32,
    pub counts: Counts,
    pub lod: u8,
    pub extent: Extent,
    pub meshes: Vec<MeshMeta>,
    pub batches: Vec<BatchMeta>,
    pub palette: Vec<PaletteEntry>,
    pub families: Vec<&'static str>,
    pub build_ms: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct ChangedBatch {
    pub batch: u32,
    pub first: u32,
    pub count: u32,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Parts3dDeltaMeta {
    pub version: u32,
    /// "none" | "placement" | "batches".
    pub kind: &'static str,
    pub counts: Counts,
    pub lod: u8,
    pub extent: Extent,
    pub batches: Vec<BatchMeta>,
    pub changed: Vec<ChangedBatch>,
    pub build_ms: f64,
}

/// The instance arrays (INTERFACE.md 3.2).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct InstanceArrays {
    pub instances: Vec<f32>,
    pub instance_item: Vec<u32>,
    pub instance_part: Vec<u32>,
    pub instance_class: Vec<u8>,
}

/// The part table (INTERFACE.md 3.3).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PartTable {
    pub parts: Vec<f32>,
    pub part_item: Vec<u32>,
    pub part_family: Vec<u8>,
    pub part_confidence: Vec<u8>,
}

/// Everything `parts3d()` hands over.
#[derive(Clone, Debug, PartialEq)]
pub struct PartsArrays {
    pub meta: Parts3dMeta,
    pub vertex_positions: Vec<f32>,
    pub vertex_normals: Vec<f32>,
    pub vertex_material: Vec<u8>,
    pub indices: Vec<u32>,
    pub inst: InstanceArrays,
    pub table: PartTable,
}

/// What `parts3dUpdate()` hands over.
#[derive(Clone, Debug, PartialEq)]
pub struct PartsDelta {
    pub meta: Parts3dDeltaMeta,
    pub table: PartTable,
    pub inst: InstanceArrays,
}

/// A borrowed typed array.
#[derive(Clone, Copy, Debug)]
pub enum ArrayRef<'a> {
    F32(&'a [f32]),
    U32(&'a [u32]),
    U8(&'a [u8]),
}

impl ArrayRef<'_> {
    pub fn type_name(&self) -> &'static str {
        match self {
            ArrayRef::F32(_) => "f32",
            ArrayRef::U32(_) => "u32",
            ArrayRef::U8(_) => "u8",
        }
    }
    pub fn len(&self) -> usize {
        match self {
            ArrayRef::F32(v) => v.len(),
            ArrayRef::U32(v) => v.len(),
            ArrayRef::U8(v) => v.len(),
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Little-endian bytes.
    pub fn bytes(&self) -> Vec<u8> {
        match self {
            ArrayRef::F32(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            ArrayRef::U32(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            ArrayRef::U8(v) => v.to_vec(),
        }
    }
}

impl PartsArrays {
    /// Every array with its name and stride, in the order of INTERFACE.md 3.
    pub fn named(&self) -> Vec<(&'static str, ArrayRef<'_>, usize)> {
        vec![
            ("vertexPositions", ArrayRef::F32(&self.vertex_positions), 3),
            ("vertexNormals", ArrayRef::F32(&self.vertex_normals), 3),
            ("vertexMaterial", ArrayRef::U8(&self.vertex_material), 1),
            ("indices", ArrayRef::U32(&self.indices), 3),
            ("instances", ArrayRef::F32(&self.inst.instances), 12),
            ("instanceItem", ArrayRef::U32(&self.inst.instance_item), 1),
            ("instancePart", ArrayRef::U32(&self.inst.instance_part), 1),
            ("instanceClass", ArrayRef::U8(&self.inst.instance_class), 4),
            ("parts", ArrayRef::F32(&self.table.parts), 8),
            ("partItem", ArrayRef::U32(&self.table.part_item), 1),
            ("partFamily", ArrayRef::U8(&self.table.part_family), 1),
            (
                "partConfidence",
                ArrayRef::U8(&self.table.part_confidence),
                1,
            ),
        ]
    }
}

impl PartsDelta {
    pub fn named(&self) -> Vec<(&'static str, ArrayRef<'_>, usize)> {
        vec![
            ("parts", ArrayRef::F32(&self.table.parts), 8),
            ("partItem", ArrayRef::U32(&self.table.part_item), 1),
            ("partFamily", ArrayRef::U8(&self.table.part_family), 1),
            (
                "partConfidence",
                ArrayRef::U8(&self.table.part_confidence),
                1,
            ),
            ("instances", ArrayRef::F32(&self.inst.instances), 12),
            ("instanceItem", ArrayRef::U32(&self.inst.instance_item), 1),
            ("instancePart", ArrayRef::U32(&self.inst.instance_part), 1),
            ("instanceClass", ArrayRef::U8(&self.inst.instance_class), 4),
        ]
    }
}

/// What one part's record says (for the dump, the classification table and tests).
#[derive(Clone, Debug, PartialEq)]
pub struct PartInfo {
    pub index: u32,
    pub item: u32,
    pub reference: String,
    pub lib: String,
    pub family: Family,
    pub kind: &'static str,
    pub confidence: f32,
    pub rule: &'static str,
    pub top: f64,
    pub height_from: &'static str,
    /// Body rectangle size (w, h) in the part frame, mm; (0, 0) when none.
    pub size: (f64, f64),
    pub fallback: &'static str,
    pub deleted: bool,
    pub instances: u32,
}

#[derive(Clone, Debug)]
struct PartState {
    input: PartIn,
    pads: Vec<PadIn>,
    geom: PartGeom,
    deleted: bool,
    /// Per level of detail: instances, triangles, highest point, deepest THROUGH point.
    stats: [LodStats; 3],
}

#[derive(Clone, Copy, Debug, Default)]
struct LodStats {
    instances: u32,
    triangles: u64,
    top: f64,
    below: f64,
}

fn stats_of(g: &PartGeom) -> [LodStats; 3] {
    let area = g.rect.map(|r| r.area()).unwrap_or(0.0);
    let mut out = [LodStats::default(); 3];
    for (lod, st) in out.iter_mut().enumerate() {
        for i in g.insts.iter().filter(|i| kept(i, lod as u8, area)) {
            st.instances += 1;
            st.triangles += triangles_of(i.mesh) as u64;
            let (lo, hi) = i.bounds();
            st.top = st.top.max(hi[2]);
            if i.flags & flag::THROUGH != 0 {
                st.below = st.below.max(-lo[2]);
            }
        }
    }
    out
}

/// A board's parts: their inputs, classification, instances and records.
#[derive(Clone, Debug)]
pub struct PartsScene {
    parts: Vec<PartState>,
    by_item: HashMap<u32, u32>,
    lod: u8,
    fixed_lod: Option<u8>,
    /// The batch list of the last arrays or delta (reused while no instance changes).
    batch_meta: Option<Vec<BatchMeta>>,
}

fn now_ms() -> f64 {
    #[cfg(not(target_arch = "wasm32"))]
    {
        use std::time::{SystemTime, UNIX_EPOCH};
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs_f64() * 1e3)
            .unwrap_or(0.0)
    }
    #[cfg(target_arch = "wasm32")]
    {
        0.0
    }
}

fn fin(v: f64) -> f64 {
    if v.is_finite() {
        v.clamp(-crate::dims::MAX_MM, crate::dims::MAX_MM)
    } else {
        0.0
    }
}

fn bits_eq(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits()
}

fn opt_box_eq(a: &Option<[f64; 4]>, b: &Option<[f64; 4]>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(a), Some(b)) => a.iter().zip(b).all(|(x, y)| bits_eq(*x, *y)),
        _ => false,
    }
}

fn pad_eq(a: &PadIn, b: &PadIn) -> bool {
    bits_eq(a.at[0], b.at[0])
        && bits_eq(a.at[1], b.at[1])
        && bits_eq(a.size[0], b.size[0])
        && bits_eq(a.size[1], b.size[1])
        && bits_eq(a.angle, b.angle)
        && bits_eq(a.drill[0], b.drill[0])
        && bits_eq(a.drill[1], b.drill[1])
        && bits_eq(a.rratio, b.rratio)
        && a.kind == b.kind
        && a.shape == b.shape
        && a.layers == b.layers
        && a.number == b.number
}

/// The shape fields of INTERFACE.md 4 (plus `reference`, see INTERFACE-ISSUES.md), bit-identical.
fn same_shape(a: &PartIn, ap: &[PadIn], b: &PartIn, bp: &[PadIn]) -> bool {
    a.lib_id == b.lib_id
        && a.model == b.model
        && a.value == b.value
        && a.reference == b.reference
        && a.side == b.side
        && a.attr == b.attr
        && opt_box_eq(&a.fab, &b.fab)
        && opt_box_eq(&a.courtyard, &b.courtyard)
        && ap.len() == bp.len()
        && ap.iter().zip(bp).all(|(x, y)| pad_eq(x, y))
}

impl PartState {
    fn record(&self) -> [f32; 8] {
        let p = &self.input;
        let mut flags = 0u8;
        if self.deleted {
            flags |= part_flag::DELETED;
        }
        if p.side < 0 {
            flags |= part_flag::BACK;
        }
        match self.geom.class.family {
            Family::Box => flags |= part_flag::BOX,
            Family::Nobody => flags |= part_flag::NOBODY,
            _ => {}
        }
        [
            fin(p.at[0]) as f32,
            fin(p.at[1]) as f32,
            fin(p.rotation) as f32,
            fin(p.z_base) as f32,
            fin(p.z_far) as f32,
            if p.side < 0 { -1.0 } else { 1.0 },
            flags as f32,
            self.geom.top as f32,
        ]
    }
}

/// Whether level of detail `lod` keeps an instance of a part whose body has area `area` (mm^2).
fn kept(i: &Inst, lod: u8, area: f64) -> bool {
    match lod {
        0 => true,
        1 => i.flags & flag::LEAD == 0 || area >= 4.0,
        _ => i.flags & (flag::LEAD | flag::MARK) == 0,
    }
}

impl PartsScene {
    pub fn build(input: &PartsInput, opts: &BuildOptions) -> PartsScene {
        let mut s = PartsScene {
            parts: Vec::with_capacity(input.parts.len()),
            by_item: HashMap::new(),
            lod: 0,
            fixed_lod: opts.lod.map(|l| l.min(2)),
            batch_meta: None,
        };
        for p in &input.parts {
            let pads = p.pads_in(&input.pads).to_vec();
            s.push_part(p, pads);
        }
        s.lod = s.choose_lod();
        s.batch_meta = Some(s.batches(Some(&[])).0);
        s
    }

    fn push_part(&mut self, p: &PartIn, pads: Vec<PadIn>) -> u32 {
        let geom = build_part(p, &pads);
        let idx = self.parts.len() as u32;
        self.by_item.entry(p.item).or_insert(idx);
        self.parts.push(PartState {
            input: p.clone(),
            pads,
            stats: stats_of(&geom),
            geom,
            deleted: false,
        });
        idx
    }

    fn choose_lod(&self) -> u8 {
        if let Some(l) = self.fixed_lod {
            return l;
        }
        for lod in 0..2u8 {
            let (mut n, mut t) = (0usize, 0u64);
            for p in self.parts.iter().filter(|p| !p.deleted) {
                n += p.stats[lod as usize].instances as usize;
                t += p.stats[lod as usize].triangles;
            }
            if n <= BOARD_INSTANCE_BUDGET && t <= BOARD_TRIANGLE_BUDGET as u64 {
                return lod;
            }
        }
        2
    }

    pub fn lod(&self) -> u8 {
        self.lod
    }

    pub fn part_of(&self, item: u32) -> Option<u32> {
        self.by_item.get(&item).copied()
    }

    pub fn len(&self) -> usize {
        self.parts.len()
    }

    pub fn is_empty(&self) -> bool {
        self.parts.is_empty()
    }

    /// The instances of part `i` kept at the scene's level of detail (part frame).
    pub fn instances_of(&self, i: u32) -> Vec<Inst> {
        let Some(p) = self.parts.get(i as usize) else {
            return Vec::new();
        };
        let area = p.geom.rect.map(|r| r.area()).unwrap_or(0.0);
        p.geom
            .insts
            .iter()
            .filter(|x| kept(x, self.lod, area))
            .copied()
            .collect()
    }

    /// The geometry of part `i` (classification, height, all instances before level of detail).
    pub fn geom_of(&self, i: u32) -> Option<&PartGeom> {
        self.parts.get(i as usize).map(|p| &p.geom)
    }

    /// The input the scene holds for part `i` (the last one for deleted parts).
    pub fn input_of(&self, i: u32) -> Option<(&PartIn, &[PadIn])> {
        self.parts
            .get(i as usize)
            .map(|p| (&p.input, p.pads.as_slice()))
    }

    pub fn record_of(&self, i: u32) -> Option<[f32; 8]> {
        self.parts.get(i as usize).map(|p| p.record())
    }

    pub fn is_deleted(&self, i: u32) -> bool {
        self.parts.get(i as usize).is_some_and(|p| p.deleted)
    }

    pub fn info(&self, i: u32) -> Option<PartInfo> {
        let p = self.parts.get(i as usize)?;
        let g = &p.geom;
        Some(PartInfo {
            index: i,
            item: p.input.item,
            reference: p.input.reference.clone(),
            lib: p.input.lib_id.clone(),
            family: g.class.family,
            kind: g.class.kind,
            confidence: g.class.confidence,
            rule: g.class.rule,
            top: g.top,
            height_from: g.height.from,
            size: g.rect.map(|r| (r.w(), r.h())).unwrap_or((0.0, 0.0)),
            fallback: g.fallback,
            deleted: p.deleted,
            instances: self.instances_of(i).len() as u32,
        })
    }

    fn table(&self) -> PartTable {
        let n = self.parts.len();
        let mut t = PartTable {
            parts: Vec::with_capacity(n * 8),
            part_item: Vec::with_capacity(n),
            part_family: Vec::with_capacity(n),
            part_confidence: Vec::with_capacity(n),
        };
        for p in &self.parts {
            t.parts.extend_from_slice(&p.record());
            t.part_item.push(p.input.item);
            t.part_family.push(p.geom.class.family as u8);
            t.part_confidence
                .push((p.geom.class.confidence.clamp(0.0, 1.0) * 255.0).round() as u8);
        }
        t
    }

    /// Instances of every batch in `want` (all when None), sorted by batch then part; returns per-batch
    /// (first, count) of every batch and the arrays of the wanted ones, concatenated in batch order.
    fn batches(&self, want: Option<&[usize]>) -> (Vec<BatchMeta>, InstanceArrays, Vec<(u32, u32)>) {
        let mut buckets: Vec<Vec<(u32, &Inst)>> = vec![Vec::new(); BATCH_COUNT];
        let mut counts = [0u32; BATCH_COUNT];
        for (pi, p) in self.parts.iter().enumerate() {
            let area = p.geom.rect.map(|r| r.area()).unwrap_or(0.0);
            for i in p.geom.insts.iter().filter(|i| kept(i, self.lod, area)) {
                let b = i.batch().min(BATCH_COUNT - 1);
                counts[b] += 1;
                if want.is_none_or(|w| w.contains(&b)) {
                    buckets[b].push((pi as u32, i));
                }
            }
        }
        let mut meta = Vec::with_capacity(BATCH_COUNT);
        let mut first = 0u32;
        for (b, &c) in counts.iter().enumerate() {
            meta.push(BatchMeta {
                mesh: (b / 2) as u32,
                translucent: b % 2 == 1,
                first,
                count: c,
            });
            first += c;
        }
        let order: Vec<usize> = match want {
            Some(w) => w.to_vec(),
            None => (0..BATCH_COUNT).collect(),
        };
        let total: usize = order.iter().map(|&b| buckets[b].len()).sum();
        let mut a = InstanceArrays {
            instances: Vec::with_capacity(total * 12),
            instance_item: Vec::with_capacity(total),
            instance_part: Vec::with_capacity(total),
            instance_class: Vec::with_capacity(total * 4),
        };
        let mut ranges = Vec::with_capacity(order.len());
        for &b in &order {
            let start = a.instance_item.len() as u32;
            for (pi, i) in &buckets[b] {
                a.instances.extend_from_slice(&i.xf.rows());
                a.instance_item.push(self.parts[*pi as usize].input.item);
                a.instance_part.push(*pi);
                a.instance_class
                    .extend_from_slice(&[i.class, i.flags, 0, 0]);
            }
            ranges.push((start, a.instance_item.len() as u32 - start));
        }
        (meta, a, ranges)
    }

    fn extent(&self) -> Extent {
        let mut e = Extent::default();
        for p in self.parts.iter().filter(|p| !p.deleted) {
            let st = &p.stats[self.lod as usize];
            e.top = e.top.max(st.top);
            e.below = e.below.max(st.below);
        }
        e
    }

    fn counts(&self, batches: &[BatchMeta]) -> Counts {
        let cat = catalogue();
        let mut drawn = 0u64;
        for b in batches {
            drawn += b.count as u64 * triangles_of(b.mesh as u8) as u64;
        }
        Counts {
            parts: self.parts.len() as u32,
            instances: batches.iter().map(|b| b.count).sum(),
            vertices: cat.iter().map(|m| m.positions.len() as u32).sum(),
            triangles: cat.iter().map(|m| m.indices.len() as u32).sum(),
            drawn_triangles: drawn,
        }
    }

    pub fn arrays(&self) -> PartsArrays {
        let t0 = now_ms();
        let cat = catalogue();
        let mut a = PartsArrays {
            meta: Parts3dMeta {
                version: PARTS3D_VERSION,
                counts: Counts::default(),
                lod: self.lod,
                extent: self.extent(),
                meshes: Vec::new(),
                batches: Vec::new(),
                palette: palette(),
                families: FAMILY_NAMES.to_vec(),
                build_ms: 0.0,
            },
            vertex_positions: Vec::new(),
            vertex_normals: Vec::new(),
            vertex_material: Vec::new(),
            indices: Vec::new(),
            inst: InstanceArrays::default(),
            table: self.table(),
        };
        for m in cat {
            a.meta.meshes.push(MeshMeta {
                name: m.name,
                first_vertex: (a.vertex_material.len()) as u32,
                vertex_count: m.positions.len() as u32,
                first_index: a.indices.len() as u32,
                index_count: (m.indices.len() * 3) as u32,
            });
            for p in &m.positions {
                a.vertex_positions.extend_from_slice(p);
            }
            for n in &m.normals {
                a.vertex_normals.extend_from_slice(n);
            }
            a.vertex_material.extend_from_slice(&m.material);
            for t in &m.indices {
                a.indices.extend_from_slice(t);
            }
        }
        let (batches, inst, _) = self.batches(None);
        a.meta.counts = self.counts(&batches);
        a.meta.batches = batches;
        a.inst = inst;
        a.meta.build_ms = (now_ms() - t0).max(0.0);
        a
    }

    /// Compare the new input with the one held, part by part by item id (INTERFACE.md 4). Never panics.
    /// A second part with an item id already seen in this input is ignored.
    pub fn update(&mut self, input: &PartsInput) -> PartsDelta {
        let t0 = now_ms();
        let mut changed: HashSet<usize> = HashSet::new();
        let mut records = false;
        let mut seen: HashSet<u32> = HashSet::new();
        let old_lod = self.lod;
        let batches_of =
            |g: &PartGeom| -> Vec<usize> { g.insts.iter().map(|i| i.batch()).collect() };
        for p in &input.parts {
            if !seen.insert(p.item) {
                continue;
            }
            let pads = p.pads_in(&input.pads);
            match self.by_item.get(&p.item).copied() {
                Some(i) => {
                    let st = &mut self.parts[i as usize];
                    let before = st.record();
                    if !same_shape(&st.input, &st.pads, p, pads) {
                        let geom = build_part(p, pads);
                        if geom.insts != st.geom.insts {
                            changed.extend(batches_of(&st.geom));
                            changed.extend(batches_of(&geom));
                        }
                        st.stats = stats_of(&geom);
                        st.geom = geom;
                        st.input = p.clone();
                        st.pads = pads.to_vec();
                    } else {
                        // Placement fields only (the shape fields are equal).
                        st.input.at = p.at;
                        st.input.rotation = p.rotation;
                        st.input.z_base = p.z_base;
                        st.input.z_far = p.z_far;
                        st.input.pads = p.pads.clone();
                    }
                    st.deleted = false;
                    if st
                        .record()
                        .iter()
                        .zip(before.iter())
                        .any(|(a, b)| a.to_bits() != b.to_bits())
                    {
                        records = true;
                    }
                }
                None => {
                    let i = self.push_part(p, pads.to_vec());
                    changed.extend(batches_of(&self.parts[i as usize].geom));
                    records = true;
                }
            }
        }
        for p in &mut self.parts {
            if !p.deleted && !seen.contains(&p.input.item) {
                p.deleted = true;
                records = true;
            }
        }
        self.lod = self.choose_lod();
        let mut want: Vec<usize> = if self.lod != old_lod {
            (0..BATCH_COUNT).collect()
        } else {
            changed.into_iter().filter(|&b| b < BATCH_COUNT).collect()
        };
        want.sort_unstable();
        let (batches, inst, ranges) = match (&self.batch_meta, want.is_empty()) {
            (Some(m), true) => (m.clone(), InstanceArrays::default(), Vec::new()),
            _ => self.batches(Some(&want)),
        };
        self.batch_meta = Some(batches.clone());
        let kind = if !want.is_empty() {
            "batches"
        } else if records {
            "placement"
        } else {
            "none"
        };
        let counts = self.counts(&batches);
        let changed = want
            .iter()
            .zip(ranges)
            .map(|(&b, (first, count))| ChangedBatch {
                batch: b as u32,
                first,
                count,
            })
            .collect();
        PartsDelta {
            meta: Parts3dDeltaMeta {
                version: PARTS3D_VERSION,
                kind,
                counts,
                lod: self.lod,
                extent: self.extent(),
                batches,
                changed,
                build_ms: (now_ms() - t0).max(0.0),
            },
            table: self.table(),
            inst,
        }
    }
}

/// The palette of INTERFACE.md 3.4 (32 entries).
pub fn palette() -> Vec<PaletteEntry> {
    (0..CLASS_COUNT)
        .map(|c| PaletteEntry {
            name: PALETTE[c].0,
            rgba: rgba(c as u8),
        })
        .collect()
}
