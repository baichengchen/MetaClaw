//! Point lists. `read_points` decodes `(pts (xy ..) (arc (start ..) (mid ..) (end ..)) ..)` straight from the
//! text into a `Vec<f64>`, without a node per number; `pts_node` builds a new point list laid out as KiCad
//! writes it for its depth.

use crate::doc::{Document, NodeId};
use crate::error::{EditError, ParseError};
use crate::layout::layout_text;
use crate::number::format_kicad_number;
use crate::scan::{CLOSE, OPEN, bare_end, is_ws};

/// An `(xy x y)` entry.
pub const POINT_XY: u8 = 0;
/// An `(arc (start x y) (mid x y) (end x y))` entry.
pub const POINT_ARC: u8 = 1;

/// The entries of a `(pts ...)` list in order. An xy entry takes 2 numbers in `coords`, an arc entry 6;
/// `offsets[k]` is where entry k starts in `coords`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PointList {
    pub kinds: Vec<u8>,
    pub offsets: Vec<u32>,
    pub coords: Vec<f64>,
    /// Number of arc entries; 0 for a plain polyline, where `coords` is x0 y0 x1 y1 ...
    pub arcs: usize,
}

impl PointList {
    /// Number of entries.
    pub fn count(&self) -> usize {
        self.kinds.len()
    }

    /// A polyline from `x0 y0 x1 y1 ...`.
    pub fn from_xy(coords: &[f64]) -> Result<PointList, EditError> {
        if !coords.len().is_multiple_of(2) {
            return Err(EditError::Points(
                "points need an even number of coordinates".into(),
            ));
        }
        let n = coords.len() / 2;
        Ok(PointList {
            kinds: vec![POINT_XY; n],
            offsets: (0..n as u32).map(|k| 2 * k).collect(),
            coords: coords.to_vec(),
            arcs: 0,
        })
    }
}

struct Reader<'a> {
    b: &'a [u8],
    at: usize,
    end: usize,
}

impl<'a> Reader<'a> {
    fn skip(&mut self) {
        while self.at < self.end && is_ws(self.b[self.at]) {
            self.at += 1;
        }
    }
    fn fail(&self, what: &str) -> ParseError {
        ParseError::at(format!("Point list: expected {what}"), self.b, self.at)
    }
    fn word(&mut self) -> &'a [u8] {
        let b = self.b;
        let stop = if self.at < self.end {
            bare_end(b, self.at, self.end)
        } else {
            self.at
        };
        let w = &b[self.at..stop];
        self.at = stop;
        w
    }
    fn open(&mut self, head: &str) -> Result<(), ParseError> {
        self.skip();
        if self.b.get(self.at) != Some(&OPEN) {
            return Err(self.fail(&format!("({head}")));
        }
        self.at += 1;
        self.skip();
        if self.word() != head.as_bytes() {
            return Err(self.fail(&format!("({head}")));
        }
        Ok(())
    }
    /// The head of the next list, or `None` at the closing parenthesis.
    fn next(&mut self) -> Result<Option<&'a [u8]>, ParseError> {
        self.skip();
        match self.b.get(self.at) {
            Some(&CLOSE) => Ok(None),
            Some(&OPEN) => {
                self.at += 1;
                self.skip();
                Ok(Some(self.word()))
            }
            _ => Err(self.fail("a point")),
        }
    }
    fn number(&mut self) -> Result<f64, ParseError> {
        self.skip();
        let start = self.at;
        let w = self.word();
        let v = std::str::from_utf8(w)
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|v| v.is_finite());
        v.ok_or_else(|| ParseError::at("Point list: expected a number", self.b, start))
    }
    fn close(&mut self) -> Result<(), ParseError> {
        self.skip();
        if self.b.get(self.at) != Some(&CLOSE) {
            return Err(self.fail(")"));
        }
        self.at += 1;
        Ok(())
    }
    fn pair(&mut self, head: &str, out: &mut PointList) -> Result<(), ParseError> {
        self.open(head)?;
        out.coords.push(self.number()?);
        out.coords.push(self.number()?);
        self.close()
    }
}

fn read(b: &[u8], start: usize, end: usize) -> Result<PointList, ParseError> {
    let mut r = Reader { b, at: start, end };
    // About 20 bytes per point in KiCad files.
    let mut out = PointList {
        coords: Vec::with_capacity((end - start) / 10),
        ..PointList::default()
    };
    r.open("pts")?;
    loop {
        let head = match r.next()? {
            None => break,
            Some(h) => h,
        };
        if head == b"xy" {
            out.kinds.push(POINT_XY);
            out.offsets.push(out.coords.len() as u32);
            out.coords.push(r.number()?);
            out.coords.push(r.number()?);
            r.close()?;
        } else if head == b"arc" {
            out.kinds.push(POINT_ARC);
            out.offsets.push(out.coords.len() as u32);
            out.arcs += 1;
            r.pair("start", &mut out)?;
            r.pair("mid", &mut out)?;
            r.pair("end", &mut out)?;
            r.close()?;
        } else {
            return Err(r.fail("xy or arc"));
        }
    }
    r.close()?;
    out.coords.shrink_to_fit();
    Ok(out)
}

impl Document {
    /// Decode a `(pts ...)` list. A pristine list (lazy or not) is read straight from its text and stays as
    /// it is; an edited one is read from its printed text. Error offsets count from the list's '('.
    pub fn read_points(&self, pts: NodeId) -> Result<PointList, ParseError> {
        if !self.has_head(pts, "pts") {
            return Err(ParseError {
                message: format!(
                    "Expected (pts ...), found ({} ...)",
                    self.head(pts).unwrap_or("")
                ),
                offset: 0,
                line: 1,
            });
        }
        match self.span_text(pts) {
            Some(span) => read(span.as_bytes(), 0, span.len()),
            None => {
                let text = self.print_bare(pts);
                read(text.as_bytes(), 0, text.len())
            }
        }
    }

    /// A new detached `(pts ...)` list holding `points`, laid out as KiCad writes it for a list with `depth`
    /// enclosing lists (e.g. 3 for `kicad_pcb > zone > polygon > pts`). The node stays lazy over the
    /// generated text; insert it with `Layout::Keep`.
    pub fn pts_node(
        &mut self,
        points: &PointList,
        depth: usize,
        decimals: Option<u32>,
    ) -> Result<NodeId, EditError> {
        let f = |v: f64| format_kicad_number(v, decimals).ok_or(EditError::NotFinite(v));
        let mut text = String::with_capacity(points.coords.len() * 12 + 8);
        text.push_str("(pts");
        for k in 0..points.count() {
            let o = *points
                .offsets
                .get(k)
                .ok_or_else(|| EditError::Points("fewer offsets than entry kinds".into()))?
                as usize;
            let c =
                |i: usize| {
                    points.coords.get(o + i).copied().ok_or_else(|| {
                        EditError::Points("an entry runs past the coordinates".into())
                    })
                };
            if points.kinds[k] == POINT_ARC {
                text.push_str(&format!(
                    " (arc (start {} {}) (mid {} {}) (end {} {}))",
                    f(c(0)?)?,
                    f(c(1)?)?,
                    f(c(2)?)?,
                    f(c(3)?)?,
                    f(c(4)?)?,
                    f(c(5)?)?
                ));
            } else {
                text.push_str(&format!(" (xy {} {})", f(c(0)?)?, f(c(1)?)?));
            }
        }
        text.push(')');
        let laid = layout_text(&text, depth, self.newline());
        self.parse_node(&laid)
    }

    /// `pts_node` laid out for the place of an existing list (its current depth). For a list inside a
    /// detached copy (a cloned zone) that depth is less than in the file: build with `pts_node` and the file
    /// depth instead, or insert the copy with `Layout::Kicad`.
    pub fn pts_node_like(
        &mut self,
        existing: NodeId,
        points: &PointList,
        decimals: Option<u32>,
    ) -> Result<NodeId, EditError> {
        let depth = self.depth_of(existing);
        self.pts_node(points, depth, decimals)
    }
}
