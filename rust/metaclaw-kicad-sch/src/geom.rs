//! Schematic geometry: millimetre points as written in the file, KiCad's integer units (100 nm) for exact
//! connectivity, KiCad's symbol transform, rectangles.

use std::ops::{Add, Sub};

use serde::{Deserialize, Serialize};

/// KiCad's schematic internal unit is 100 nm: 10,000 per millimetre.
pub const IU_PER_MM: f64 = 10_000.0;

/// A point in millimetres, sheet frame (x right, y down) unless a type says otherwise.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Pt {
    pub x: f64,
    pub y: f64,
}

impl Pt {
    pub const fn new(x: f64, y: f64) -> Pt {
        Pt { x, y }
    }
    /// The same point in KiCad's integer units.
    pub fn iu(self) -> IPt {
        IPt::from_mm(self)
    }
    pub fn dist(self, o: Pt) -> f64 {
        ((self.x - o.x).powi(2) + (self.y - o.y).powi(2)).sqrt()
    }
}

impl Add for Pt {
    type Output = Pt;
    fn add(self, o: Pt) -> Pt {
        Pt::new(self.x + o.x, self.y + o.y)
    }
}

impl Sub for Pt {
    type Output = Pt;
    fn sub(self, o: Pt) -> Pt {
        Pt::new(self.x - o.x, self.y - o.y)
    }
}

/// A point in KiCad's integer units (100 nm). Two items connect when these are equal.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
pub struct IPt {
    pub x: i64,
    pub y: i64,
}

impl IPt {
    pub const fn new(x: i64, y: i64) -> IPt {
        IPt { x, y }
    }
    pub fn from_mm(p: Pt) -> IPt {
        IPt::new(mm_to_iu(p.x), mm_to_iu(p.y))
    }
    pub fn mm(self) -> Pt {
        Pt::new(self.x as f64 / IU_PER_MM, self.y as f64 / IU_PER_MM)
    }
}

/// Largest magnitude of a coordinate in KiCad units (about 110 km): values read from a damaged file are
/// held to it, so differences and products of coordinates cannot overflow.
pub const IU_LIMIT: i64 = 1 << 40;

/// Millimetres to KiCad units, rounded as KiCad's parser does (to the nearest unit); non-finite values
/// give 0 and huge ones are held to `IU_LIMIT`.
pub fn mm_to_iu(v: f64) -> i64 {
    let u = (v * IU_PER_MM).round();
    if u.is_nan() {
        0
    } else {
        u.clamp(-(IU_LIMIT as f64), IU_LIMIT as f64) as i64
    }
}

impl Add for IPt {
    type Output = IPt;
    fn add(self, o: IPt) -> IPt {
        IPt::new(self.x + o.x, self.y + o.y)
    }
}

/// Mirror of a placed symbol, applied after its rotation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Mirror {
    /// `(mirror x)`: top and bottom swap.
    X,
    /// `(mirror y)`: left and right swap.
    Y,
}

/// KiCad's `TRANSFORM`: maps a library point (y down, as KiCad holds it internally after negating the file's
/// y) to the sheet: `x' = x1*x + y1*y`, `y' = x2*x + y2*y`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Transform {
    pub x1: i32,
    pub y1: i32,
    pub x2: i32,
    pub y2: i32,
}

impl Transform {
    pub const IDENTITY: Transform = Transform {
        x1: 1,
        y1: 0,
        x2: 0,
        y2: 1,
    };

    /// The transform of `(at x y angle)` followed by `(mirror ..)`, exactly as KiCad's reader builds it.
    pub fn of(angle: f64, mirror: Option<Mirror>) -> Transform {
        let turn = (((angle / 90.0).round() as i64) % 4 + 4) % 4;
        let rot = match turn {
            0 => Transform::IDENTITY,
            1 => Transform {
                x1: 0,
                y1: 1,
                x2: -1,
                y2: 0,
            },
            2 => Transform {
                x1: -1,
                y1: 0,
                x2: 0,
                y2: -1,
            },
            _ => Transform {
                x1: 0,
                y1: -1,
                x2: 1,
                y2: 0,
            },
        };
        let temp = match mirror {
            None => return rot,
            Some(Mirror::X) => Transform {
                x1: 1,
                y1: 0,
                x2: 0,
                y2: -1,
            },
            Some(Mirror::Y) => Transform {
                x1: -1,
                y1: 0,
                x2: 0,
                y2: 1,
            },
        };
        // SCH_SYMBOL::SetOrientation composes the mirror this way.
        Transform {
            x1: rot.x1 * temp.x1 + rot.x2 * temp.y1,
            y1: rot.y1 * temp.x1 + rot.y2 * temp.y1,
            x2: rot.x1 * temp.x2 + rot.x2 * temp.y2,
            y2: rot.y1 * temp.x2 + rot.y2 * temp.y2,
        }
    }

    pub fn apply_iu(&self, p: IPt) -> IPt {
        IPt::new(
            self.x1 as i64 * p.x + self.y1 as i64 * p.y,
            self.x2 as i64 * p.x + self.y2 as i64 * p.y,
        )
    }

    pub fn apply(&self, p: Pt) -> Pt {
        Pt::new(
            self.x1 as f64 * p.x + self.y1 as f64 * p.y,
            self.x2 as f64 * p.x + self.y2 as f64 * p.y,
        )
    }

    /// A library angle (degrees, counter-clockwise, y up) as it appears on the sheet.
    pub fn apply_angle(&self, degrees: f64) -> f64 {
        let r = degrees.to_radians();
        // Library y up -> internal y down: (cos, -sin).
        let v = self.apply(Pt::new(r.cos(), -r.sin()));
        let a = (-v.y).atan2(v.x).to_degrees();
        let a = (a / 90.0).round() * 90.0;
        a.rem_euclid(360.0)
    }

    /// Whether the transform flips handedness (one mirror).
    pub fn is_mirrored(&self) -> bool {
        self.x1 * self.y2 - self.y1 * self.x2 < 0
    }

    /// `temp` applied after `self`, composed as `SCH_SYMBOL::SetOrientation` does
    /// (`new_m_transform = temp * old_m_transform`).
    pub fn then(&self, temp: &Transform) -> Transform {
        Transform {
            x1: self.x1 * temp.x1 + self.x2 * temp.y1,
            y1: self.y1 * temp.x1 + self.y2 * temp.y1,
            x2: self.x1 * temp.x2 + self.x2 * temp.y2,
            y2: self.y1 * temp.x2 + self.y2 * temp.y2,
        }
    }

    /// KiCad's `SYM_ROTATE_COUNTERCLOCKWISE` / `SYM_ROTATE_CLOCKWISE` step.
    pub fn rotate_step(ccw: bool) -> Transform {
        if ccw {
            Transform {
                x1: 0,
                y1: 1,
                x2: -1,
                y2: 0,
            }
        } else {
            Transform {
                x1: 0,
                y1: -1,
                x2: 1,
                y2: 0,
            }
        }
    }

    /// KiCad's `SYM_MIRROR_X` / `SYM_MIRROR_Y` step.
    pub fn mirror_step(axis: Mirror) -> Transform {
        match axis {
            Mirror::X => Transform {
                x1: 1,
                y1: 0,
                x2: 0,
                y2: -1,
            },
            Mirror::Y => Transform {
                x1: -1,
                y1: 0,
                x2: 0,
                y2: 1,
            },
        }
    }

    /// The `(at .. angle)` and `(mirror ..)` KiCad writes for this transform: the first match in
    /// `SCH_SYMBOL::GetOrientation`'s list (so a mirror about x at 180 degrees is written as a mirror about y).
    pub fn orientation(&self) -> Option<(f64, Option<Mirror>)> {
        const LIST: [(f64, Option<Mirror>); 12] = [
            (0.0, None),
            (90.0, None),
            (180.0, None),
            (270.0, None),
            (0.0, Some(Mirror::X)),
            (90.0, Some(Mirror::X)),
            (270.0, Some(Mirror::X)),
            (0.0, Some(Mirror::Y)),
            (0.0, Some(Mirror::Y)),
            (90.0, Some(Mirror::Y)),
            (180.0, Some(Mirror::Y)),
            (270.0, Some(Mirror::Y)),
        ];
        LIST.into_iter()
            .find(|&(a, m)| Transform::of(a, m) == *self)
    }
}

/// An axis-aligned rectangle in millimetres.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Rect {
    pub min: Pt,
    pub max: Pt,
}

impl Rect {
    pub fn empty() -> Rect {
        Rect {
            min: Pt::new(f64::INFINITY, f64::INFINITY),
            max: Pt::new(f64::NEG_INFINITY, f64::NEG_INFINITY),
        }
    }
    pub fn from_points(a: Pt, b: Pt) -> Rect {
        Rect {
            min: Pt::new(a.x.min(b.x), a.y.min(b.y)),
            max: Pt::new(a.x.max(b.x), a.y.max(b.y)),
        }
    }
    pub fn is_empty(&self) -> bool {
        self.min.x > self.max.x || self.min.y > self.max.y
    }
    pub fn include(&mut self, p: Pt) {
        self.min.x = self.min.x.min(p.x);
        self.min.y = self.min.y.min(p.y);
        self.max.x = self.max.x.max(p.x);
        self.max.y = self.max.y.max(p.y);
    }
    pub fn union(&mut self, o: &Rect) {
        if !o.is_empty() {
            self.include(o.min);
            self.include(o.max);
        }
    }
    pub fn inflate(&self, d: f64) -> Rect {
        Rect {
            min: Pt::new(self.min.x - d, self.min.y - d),
            max: Pt::new(self.max.x + d, self.max.y + d),
        }
    }
    pub fn contains(&self, p: Pt) -> bool {
        p.x >= self.min.x && p.x <= self.max.x && p.y >= self.min.y && p.y <= self.max.y
    }
    pub fn contains_rect(&self, o: &Rect) -> bool {
        !o.is_empty() && self.contains(o.min) && self.contains(o.max)
    }
    pub fn intersects(&self, o: &Rect) -> bool {
        !self.is_empty()
            && !o.is_empty()
            && self.min.x <= o.max.x
            && o.min.x <= self.max.x
            && self.min.y <= o.max.y
            && o.min.y <= self.max.y
    }
}

/// Distance from `p` to the segment `a`-`b`.
pub fn dist_to_segment(p: Pt, a: Pt, b: Pt) -> f64 {
    let d = b - a;
    let len2 = d.x * d.x + d.y * d.y;
    if len2 == 0.0 {
        return p.dist(a);
    }
    let t = (((p.x - a.x) * d.x + (p.y - a.y) * d.y) / len2).clamp(0.0, 1.0);
    p.dist(Pt::new(a.x + t * d.x, a.y + t * d.y))
}

/// Whether `p` lies on the segment `a`-`b` (integer units, exact).
pub fn on_segment(p: IPt, a: IPt, b: IPt) -> bool {
    let cross =
        (b.x - a.x) as i128 * (p.y - a.y) as i128 - (b.y - a.y) as i128 * (p.x - a.x) as i128;
    cross == 0
        && p.x >= a.x.min(b.x)
        && p.x <= a.x.max(b.x)
        && p.y >= a.y.min(b.y)
        && p.y <= a.y.max(b.y)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotations_follow_kicad() {
        // A pin one unit to the right of the origin (internal y down).
        let p = IPt::new(10, 0);
        assert_eq!(Transform::of(0.0, None).apply_iu(p), IPt::new(10, 0));
        // 90 is counter-clockwise on the screen: right goes up (negative y).
        assert_eq!(Transform::of(90.0, None).apply_iu(p), IPt::new(0, -10));
        assert_eq!(Transform::of(180.0, None).apply_iu(p), IPt::new(-10, 0));
        assert_eq!(Transform::of(270.0, None).apply_iu(p), IPt::new(0, 10));
        assert_eq!(
            Transform::of(0.0, Some(Mirror::Y)).apply_iu(p),
            IPt::new(-10, 0)
        );
        let q = IPt::new(0, 10);
        assert_eq!(
            Transform::of(0.0, Some(Mirror::X)).apply_iu(q),
            IPt::new(0, -10)
        );
        // Mirror after rotation: rotate right->up, then mirror x flips up->down.
        assert_eq!(
            Transform::of(90.0, Some(Mirror::X)).apply_iu(p),
            IPt::new(0, 10)
        );
        assert!(Transform::of(90.0, Some(Mirror::Y)).is_mirrored());
        assert!(!Transform::of(270.0, None).is_mirrored());
    }

    #[test]
    fn orientation_round_trips_and_steps_compose() {
        for a in [0.0, 90.0, 180.0, 270.0] {
            for m in [None, Some(Mirror::X), Some(Mirror::Y)] {
                let t = Transform::of(a, m);
                let (a2, m2) = t.orientation().expect("every orientation is listed");
                assert_eq!(Transform::of(a2, m2), t);
            }
        }
        // Mirror x at 180 degrees is written as mirror y at 0.
        assert_eq!(
            Transform::of(180.0, Some(Mirror::X)).orientation(),
            Some((0.0, Some(Mirror::Y)))
        );
        // Four counter-clockwise steps from any orientation come back; one step from 0 gives 90.
        let ccw = Transform::rotate_step(true);
        assert_eq!(
            Transform::IDENTITY.then(&ccw).orientation(),
            Some((90.0, None))
        );
        let t0 = Transform::of(90.0, Some(Mirror::Y));
        let t4 = t0.then(&ccw).then(&ccw).then(&ccw).then(&ccw);
        assert_eq!(t4, t0);
        // A mirror step is what the reader composes.
        assert_eq!(
            Transform::of(90.0, None).then(&Transform::mirror_step(Mirror::X)),
            Transform::of(90.0, Some(Mirror::X))
        );
    }

    #[test]
    fn angles_and_segments() {
        assert_eq!(Transform::of(90.0, None).apply_angle(0.0), 90.0);
        assert_eq!(Transform::of(0.0, Some(Mirror::Y)).apply_angle(0.0), 180.0);
        assert!(on_segment(IPt::new(5, 0), IPt::new(0, 0), IPt::new(10, 0)));
        assert!(!on_segment(IPt::new(5, 1), IPt::new(0, 0), IPt::new(10, 0)));
        assert_eq!(mm_to_iu(1.27), 12700);
        assert_eq!(mm_to_iu(-0.0001), -1);
    }
}
