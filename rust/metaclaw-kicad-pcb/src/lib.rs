//! KiCad board model on the lossless tree (`metaclaw-kicad`): layers, stackup with z positions, project
//! rules from the `.kicad_pro`, nets, footprints with pads, graphics, texts and 3D model references,
//! tracks, vias, zones with lazily decoded fills, dimensions, groups and the board outline; render
//! geometry as flat buffers (zone fills and pads triangulated), a 3D description and a pick index.
//!
//! The model reads the tree and never changes it: every item keeps the `NodeId` it was read from, so edit
//! commands work on the tree and the model is rebuilt (or refreshed from the tree's journal). No I/O: the
//! caller passes the document and the `.kicad_pro` text. See README.md.
#![forbid(unsafe_code)]

pub mod checks;
pub mod command;
pub mod connect;
pub mod copper;
pub mod earcut;
pub mod geom;
pub mod layers;
pub mod live;
pub mod liverender;
pub mod model;
pub mod outline;
mod pattern;
pub mod pick;
mod read;
pub mod render;
pub mod route;
pub mod rules;
pub mod scene3d;
pub mod shapes;
pub mod stackup;
mod sx;
pub mod verify;

pub use checks::{CheckOptions, Marker, Rule, coupled_net_name};
pub use command::{
    BoardCommand, CommandError, FlipDirection, GraphicShape, KeepoutRules, SequentialUuids,
    TrackEnd, UuidSource, flip_layer_name,
};
pub use connect::{
    Connectivity, DanglingEnd, Island, NetConnectivity, RatsEdge, RatsnestLines, Untrusted,
    dangling_track_ends, dangling_vias, links, net_connectivity,
};
pub use copper::{Copper, CuGeom, CuItem, RingIndex, copper_of, gap};
pub use earcut::{earcut, triangle_area};
pub use geom::{ARC_TOLERANCE, BBox, Placement, Pt};
pub use layers::{LayerIdx, LayerInfo, LayerSet, Layers};
pub use live::{BoardEditor, FillPolicy, Refresh, Top};
pub use liverender::LiveRender;
pub use model::*;
pub use outline::{Outline, OutlinePolygon};
pub use pick::{Anchor, AnchorKind, Hit, PickIndex, RectMode};
pub use read::{BoardError, BuildOptions, track_points};
pub use render::{
    DRAW_ORDER, Drills, ItemGeometry, LayerGeometry, Mesh, Polylines, RenderGeometry,
    RenderOptions, RenderStats, TextRun, fill_mesh, zone_fill_mesh,
};
pub use route::{Posture, RouteCandidate, RouteRequest, RouteSnap, RouteStart, corner};
pub use rules::{EffectiveClass, Minimums, NetClass, ProjectRules, RulesError};
pub use scene3d::{
    Body, BodySource, Drill3d, FootprintModels, HoleOf, LayerZ, Scene3d, body_height,
};
pub use shapes::{Area, PadOutline, pad_outline};
pub use stackup::{StackKind, StackLayer, Stackup};
