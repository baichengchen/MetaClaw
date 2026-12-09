//! Support for an interactive routing tool (no autorouter): from a start (pad, via or track end) towards
//! the cursor on one copper layer, a two-segment candidate path with one straight (horizontal or
//! vertical) and one 45-degree segment at the net class width, ending on the nearest pad, via or track
//! end of the same net near the cursor, with a clearance verdict against the copper of other nets.

use serde::{Deserialize, Serialize};

use crate::checks::{Marker, Rule};
use crate::command::TrackEnd;
use crate::copper::{CuGeom, CuItem, gap};
use crate::geom::{BBox, Pt};
use crate::layers::LayerSet;
use crate::live::BoardEditor;
use crate::model::*;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RouteStart {
    Pad { pad: String },
    Via { via: String },
    TrackEnd { track: String, end: TrackEnd },
}

/// Which segment comes first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Posture {
    StraightFirst,
    DiagonalFirst,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RouteRequest {
    pub start: RouteStart,
    pub cursor: [f64; 2],
    pub layer: String,
    /// The net class track width when absent.
    #[serde(default)]
    pub width: Option<f64>,
    /// How far from the cursor a pad, via or track end of the net is snapped to (default: the larger of
    /// 0.5 mm and twice the width).
    #[serde(default)]
    pub snap_radius: Option<f64>,
    /// The posture with fewer violations (straight first on a tie) when absent.
    #[serde(default)]
    pub posture: Option<Posture>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct RouteSnap {
    pub item: String,
    /// "pad", "via" or "track_end".
    pub kind: &'static str,
    pub pos: [f64; 2],
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct RouteCandidate {
    /// Start, corner (left out when the path is one segment), end.
    pub points: Vec<[f64; 2]>,
    pub width: f64,
    pub layer: String,
    pub net: String,
    pub posture: Posture,
    pub snapped: Option<RouteSnap>,
    /// No clearance violation.
    pub clear: bool,
    pub violations: Vec<Marker>,
}

/// The corner of a two-segment path from `a` to `b` with one straight and one 45-degree segment.
pub fn corner(a: Pt, b: Pt, posture: Posture) -> Pt {
    let d = b.minus(a);
    let (ax, ay) = (d.x.abs(), d.y.abs());
    let diag = ax.min(ay);
    let diag_v = Pt::new(diag * d.x.signum(), diag * d.y.signum());
    match posture {
        Posture::DiagonalFirst => a.plus(diag_v),
        Posture::StraightFirst => b.minus(diag_v),
    }
}

impl BoardEditor {
    /// A candidate path for an interactive routing step (see the module documentation).
    pub fn route_candidate(&self, req: &RouteRequest) -> Result<RouteCandidate, String> {
        let b = self.board();
        let layer = b
            .layers
            .get(&req.layer)
            .filter(|&l| b.layers.is_copper(l))
            .ok_or_else(|| format!("{} is not a copper layer", req.layer))?;
        let find = |k: &str| {
            b.find_key(k)
                .filter(|&r| b.is_live(r))
                .ok_or_else(|| format!("no item {k}"))
        };
        let (start_item, start, net) = match &req.start {
            RouteStart::Pad { pad } => {
                let r = find(pad)?;
                if r.kind != ItemKind::Pad {
                    return Err(format!("{pad} is not a pad"));
                }
                let p = &b.pads[r.index as usize];
                if !p.layers.contains(layer) {
                    return Err(format!("pad {pad} is not on {}", req.layer));
                }
                (r, p.pos, p.net)
            }
            RouteStart::Via { via } => {
                let r = find(via)?;
                if r.kind != ItemKind::Via {
                    return Err(format!("{via} is not a via"));
                }
                let v = &b.vias[r.index as usize];
                if !v.span.contains(layer) {
                    return Err(format!("via {via} does not reach {}", req.layer));
                }
                (r, v.at, v.net)
            }
            RouteStart::TrackEnd { track, end } => {
                let r = find(track)?;
                if r.kind != ItemKind::Track {
                    return Err(format!("{track} is not a track"));
                }
                let t = &b.tracks[r.index as usize];
                if t.layer != layer {
                    return Err(format!("track {track} is on another layer"));
                }
                (
                    r,
                    match end {
                        TrackEnd::Start => t.start,
                        TrackEnd::End => t.end,
                    },
                    t.net,
                )
            }
        };
        let class = b
            .net(net)
            .class
            .clone()
            .unwrap_or_else(|| self.rules().effective(&b.net(net).name));
        let width = req.width.unwrap_or(class.track_width);
        let limit = crate::command::COORD_LIMIT;
        if !(width.is_finite() && width > 0.0 && width <= limit) {
            return Err("the track width must be positive and finite".into());
        }
        // A NaN cursor would give a path of NaN points that meets nothing and so looked clear.
        if !req.cursor.iter().all(|v| v.is_finite() && v.abs() <= limit) {
            return Err(format!(
                "the cursor must be a finite point within +-{limit} mm"
            ));
        }
        let cursor = Pt::new(req.cursor[0], req.cursor[1]);
        let radius = req.snap_radius.unwrap_or((2.0 * width).max(0.5));
        if !(radius.is_finite() && radius >= 0.0) {
            return Err("the snap radius must be finite and not negative".into());
        }
        // Snap to the nearest pad, via or track end of the net on the layer.
        let mut snapped: Option<(f64, RouteSnap, Pt)> = None;
        if net != 0 {
            self.copper().query(
                &BBox::around(cursor, radius),
                LayerSet::single(layer),
                |_, c| {
                    if c.net != net || c.item == start_item || c.is_fill() {
                        return;
                    }
                    let i = c.item.index as usize;
                    let cands: Vec<(Pt, &'static str)> = match c.item.kind {
                        ItemKind::Pad => vec![(b.pads[i].pos, "pad")],
                        ItemKind::Via => vec![(b.vias[i].at, "via")],
                        ItemKind::Track => vec![
                            (b.tracks[i].start, "track_end"),
                            (b.tracks[i].end, "track_end"),
                        ],
                        _ => Vec::new(),
                    };
                    for (q, kind) in cands {
                        let d = q.dist(cursor);
                        if d <= radius && snapped.as_ref().is_none_or(|s| d < s.0) {
                            snapped = Some((
                                d,
                                RouteSnap {
                                    item: b.key_of(c.item).to_string(),
                                    kind,
                                    pos: [q.x, q.y],
                                },
                                q,
                            ));
                        }
                    }
                },
            );
        }
        let end = snapped.as_ref().map(|s| s.2).unwrap_or(cursor);
        let try_posture = |posture: Posture| {
            let c = corner(start, end, posture);
            let mut pts = vec![start];
            if c.dist(start) > 1e-9 && c.dist(end) > 1e-9 {
                pts.push(c);
            }
            if end.dist(start) > 1e-9 {
                pts.push(end);
            }
            let v = self.path_violations(&pts, width, layer, net);
            (posture, pts, v)
        };
        let (posture, pts, violations) = match req.posture {
            Some(p) => try_posture(p),
            None => {
                let a = try_posture(Posture::StraightFirst);
                let d = try_posture(Posture::DiagonalFirst);
                if d.2.len() < a.2.len() { d } else { a }
            }
        };
        Ok(RouteCandidate {
            points: pts.iter().map(|p| [p.x, p.y]).collect(),
            width,
            layer: req.layer.clone(),
            net: b.net(net).name.clone(),
            posture,
            snapped: snapped.map(|s| s.1),
            clear: violations.is_empty(),
            violations,
        })
    }

    /// Clearance violations of a path of tracks (width `w` on `layer`, net `net`) against the copper of
    /// other nets and the board edge.
    pub fn path_violations(
        &self,
        pts: &[Pt],
        w: f64,
        layer: crate::layers::LayerIdx,
        net: NetIdx,
    ) -> Vec<Marker> {
        let b = self.board();
        let mut out = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for s in pts.windows(2) {
            let seg = CuItem {
                item: ItemRef {
                    kind: ItemKind::Track,
                    index: u32::MAX,
                },
                fill: None,
                net,
                layers: LayerSet::single(layer),
                geom: CuGeom::Round {
                    pts: vec![s[0], s[1]],
                    r: w / 2.0,
                },
                bbox: BBox::of_points(s).inflate(w / 2.0),
            };
            let radius = self.search_clearance();
            self.copper()
                .query(&seg.bbox.inflate(radius), seg.layers, |id, o| {
                    if (o.net == net && net != 0)
                        || (o.is_fill() && self.stale_zones().contains(&o.item.index))
                    {
                        return;
                    }
                    let req = self.required_clearance(&seg, o);
                    let (d, at) = gap(&seg, o, req);
                    if d < req - 0.0005 && seen.insert(id) {
                        out.push(Marker {
                            rule: Rule::Clearance,
                            pos: [at.x, at.y],
                            layer: Some(b.layers.name(layer).to_string()),
                            items: vec![b.key_of(o.item).to_string()],
                            measured: Some(d),
                            limit: Some(req),
                            message: format!(
                                "clearance {d:.4} mm < {req:.4} mm to {}",
                                b.net(o.net).name
                            ),
                        });
                    }
                });
        }
        out
    }
}
