//! Ear-clipping triangulation of polygons with holes, written after the algorithm of mapbox/earcut
//! (Vladimir Agafonkin, ISC licence): holes are bridged into the outer ring, ears are cut with a z-order
//! curve index for large rings, and self-touching rings (KiCad's fill polygons, whose holes are joined to
//! the outline by zero-width cuts) are handled by the cure and split passes.

const NIL: u32 = u32::MAX;

#[derive(Clone, Copy, Debug)]
struct Node {
    i: u32,
    x: f64,
    y: f64,
    prev: u32,
    next: u32,
    z: u32,
    prev_z: u32,
    next_z: u32,
    steiner: bool,
}

struct Ear {
    n: Vec<Node>,
    tri: Vec<u32>,
    min_x: f64,
    min_y: f64,
    inv_size: f64,
}

/// Triangulate a polygon given as flat `x y` coordinates: the outer ring first, then each hole, holes
/// starting at the vertex indices in `holes`. Returns vertex indices, three per triangle. Ring orientation
/// does not matter.
pub fn earcut(coords: &[f64], holes: &[usize]) -> Vec<u32> {
    let n_pts = coords.len() / 2;
    let outer_len = holes.first().copied().unwrap_or(n_pts).min(n_pts);
    let mut e = Ear {
        n: Vec::with_capacity(n_pts + 2 * holes.len() + 8),
        tri: Vec::with_capacity(n_pts.saturating_sub(2) * 3 + holes.len() * 6),
        min_x: 0.0,
        min_y: 0.0,
        inv_size: 0.0,
    };
    let mut outer = e.linked_list(coords, 0, outer_len, true);
    if outer == NIL || e.n[outer as usize].next == e.n[outer as usize].prev {
        return e.tri;
    }
    if !holes.is_empty() {
        outer = e.eliminate_holes(coords, holes, outer);
    }
    if n_pts > 80 {
        let (mut min_x, mut min_y, mut max_x, mut max_y) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
        for k in 0..outer_len {
            let (x, y) = (coords[2 * k], coords[2 * k + 1]);
            min_x = min_x.min(x);
            min_y = min_y.min(y);
            max_x = max_x.max(x);
            max_y = max_y.max(y);
        }
        let size = (max_x - min_x).max(max_y - min_y);
        e.min_x = min_x;
        e.min_y = min_y;
        e.inv_size = if size != 0.0 { 32767.0 / size } else { 0.0 };
    }
    e.earcut_linked(outer, 0);
    e.tri
}

fn area(p: &Node, q: &Node, r: &Node) -> f64 {
    (q.y - p.y) * (r.x - q.x) - (q.x - p.x) * (r.y - q.y)
}

fn equals(p: &Node, q: &Node) -> bool {
    p.x == q.x && p.y == q.y
}

#[allow(clippy::too_many_arguments)]
fn point_in_triangle(
    ax: f64,
    ay: f64,
    bx: f64,
    by: f64,
    cx: f64,
    cy: f64,
    px: f64,
    py: f64,
) -> bool {
    (cx - px) * (ay - py) >= (ax - px) * (cy - py)
        && (ax - px) * (by - py) >= (bx - px) * (ay - py)
        && (bx - px) * (cy - py) >= (cx - px) * (by - py)
}

#[allow(clippy::too_many_arguments)]
fn point_in_triangle_except_first(
    ax: f64,
    ay: f64,
    bx: f64,
    by: f64,
    cx: f64,
    cy: f64,
    px: f64,
    py: f64,
) -> bool {
    !(ax == px && ay == py) && point_in_triangle(ax, ay, bx, by, cx, cy, px, py)
}

fn sign(v: f64) -> i32 {
    if v > 0.0 {
        1
    } else if v < 0.0 {
        -1
    } else {
        0
    }
}

fn on_segment(p: &Node, q: &Node, r: &Node) -> bool {
    q.x <= p.x.max(r.x) && q.x >= p.x.min(r.x) && q.y <= p.y.max(r.y) && q.y >= p.y.min(r.y)
}

fn intersects(p1: &Node, q1: &Node, p2: &Node, q2: &Node) -> bool {
    let o1 = sign(area(p1, q1, p2));
    let o2 = sign(area(p1, q1, q2));
    let o3 = sign(area(p2, q2, p1));
    let o4 = sign(area(p2, q2, q1));
    (o1 != o2 && o3 != o4)
        || (o1 == 0 && on_segment(p1, p2, q1))
        || (o2 == 0 && on_segment(p1, q2, q1))
        || (o3 == 0 && on_segment(p2, p1, q2))
        || (o4 == 0 && on_segment(p2, q1, q2))
}

fn z_order(x: f64, y: f64, min_x: f64, min_y: f64, inv_size: f64) -> u32 {
    let mut x = ((x - min_x) * inv_size) as u32;
    let mut y = ((y - min_y) * inv_size) as u32;
    x = (x | (x << 8)) & 0x00FF_00FF;
    x = (x | (x << 4)) & 0x0F0F_0F0F;
    x = (x | (x << 2)) & 0x3333_3333;
    x = (x | (x << 1)) & 0x5555_5555;
    y = (y | (y << 8)) & 0x00FF_00FF;
    y = (y | (y << 4)) & 0x0F0F_0F0F;
    y = (y | (y << 2)) & 0x3333_3333;
    y = (y | (y << 1)) & 0x5555_5555;
    x | (y << 1)
}

impl Ear {
    fn nd(&self, i: u32) -> &Node {
        &self.n[i as usize]
    }

    fn insert_node(&mut self, i: u32, x: f64, y: f64, last: u32) -> u32 {
        let p = self.n.len() as u32;
        let mut node = Node {
            i,
            x,
            y,
            prev: p,
            next: p,
            z: 0,
            prev_z: NIL,
            next_z: NIL,
            steiner: false,
        };
        if last != NIL {
            let ln = self.n[last as usize].next;
            node.next = ln;
            node.prev = last;
            self.n.push(node);
            self.n[ln as usize].prev = p;
            self.n[last as usize].next = p;
        } else {
            self.n.push(node);
        }
        p
    }

    fn remove_node(&mut self, p: u32) {
        let Node {
            prev,
            next,
            prev_z,
            next_z,
            ..
        } = self.n[p as usize];
        self.n[next as usize].prev = prev;
        self.n[prev as usize].next = next;
        if prev_z != NIL {
            self.n[prev_z as usize].next_z = next_z;
        }
        if next_z != NIL {
            self.n[next_z as usize].prev_z = prev_z;
        }
    }

    fn linked_list(&mut self, c: &[f64], start: usize, end: usize, clockwise: bool) -> u32 {
        let mut last = NIL;
        let mut s = 0.0;
        if end > start {
            let mut j = end - 1;
            for i in start..end {
                s += (c[2 * j] - c[2 * i]) * (c[2 * i + 1] + c[2 * j + 1]);
                j = i;
            }
        }
        if clockwise == (s > 0.0) {
            for i in start..end {
                last = self.insert_node(i as u32, c[2 * i], c[2 * i + 1], last);
            }
        } else {
            for i in (start..end).rev() {
                last = self.insert_node(i as u32, c[2 * i], c[2 * i + 1], last);
            }
        }
        if last != NIL && equals(self.nd(last), self.nd(self.nd(last).next)) {
            let nx = self.nd(last).next;
            self.remove_node(last);
            last = nx;
        }
        last
    }

    /// Remove duplicate and collinear points between `start` and `end`.
    fn filter_points(&mut self, start: u32, end: u32) -> u32 {
        if start == NIL {
            return start;
        }
        let mut end = if end == NIL { start } else { end };
        let mut p = start;
        loop {
            let mut again = false;
            let (pp, pn) = (self.nd(p).prev, self.nd(p).next);
            if !self.nd(p).steiner
                && (equals(self.nd(p), self.nd(pn))
                    || area(self.nd(pp), self.nd(p), self.nd(pn)) == 0.0)
            {
                self.remove_node(p);
                p = pp;
                end = pp;
                if p == self.nd(p).next {
                    break;
                }
                again = true;
            } else {
                p = pn;
            }
            if !(again || p != end) {
                break;
            }
        }
        end
    }

    fn earcut_linked(&mut self, ear: u32, pass: u8) {
        let mut ear = ear;
        if ear == NIL {
            return;
        }
        if pass == 0 && self.inv_size != 0.0 {
            self.index_curve(ear);
        }
        let mut stop = ear;
        while self.nd(ear).prev != self.nd(ear).next {
            let prev = self.nd(ear).prev;
            let next = self.nd(ear).next;
            let is_ear = if self.inv_size != 0.0 {
                self.is_ear_hashed(ear)
            } else {
                self.is_ear(ear)
            };
            if is_ear {
                self.tri
                    .extend([self.nd(prev).i, self.nd(ear).i, self.nd(next).i]);
                self.remove_node(ear);
                ear = self.nd(next).next;
                stop = ear;
                continue;
            }
            ear = next;
            if ear == stop {
                if pass == 0 {
                    let f = self.filter_points(ear, NIL);
                    self.earcut_linked(f, 1);
                } else if pass == 1 {
                    let f = self.filter_points(ear, NIL);
                    let cured = self.cure_local_intersections(f);
                    self.earcut_linked(cured, 2);
                } else if pass == 2 {
                    self.split_earcut(ear);
                }
                break;
            }
        }
    }

    fn is_ear(&self, ear: u32) -> bool {
        let b = self.nd(ear);
        let a = self.nd(b.prev);
        let c = self.nd(b.next);
        if area(a, b, c) >= 0.0 {
            return false;
        }
        let (x0, x1) = (a.x.min(b.x).min(c.x), a.x.max(b.x).max(c.x));
        let (y0, y1) = (a.y.min(b.y).min(c.y), a.y.max(b.y).max(c.y));
        let mut p = c.next;
        while p != b.prev {
            let pn = self.nd(p);
            if pn.x >= x0
                && pn.x <= x1
                && pn.y >= y0
                && pn.y <= y1
                && point_in_triangle_except_first(a.x, a.y, b.x, b.y, c.x, c.y, pn.x, pn.y)
                && area(self.nd(pn.prev), pn, self.nd(pn.next)) >= 0.0
            {
                return false;
            }
            p = pn.next;
        }
        true
    }

    fn is_ear_hashed(&self, ear: u32) -> bool {
        let b = self.nd(ear);
        let a = self.nd(b.prev);
        let c = self.nd(b.next);
        if area(a, b, c) >= 0.0 {
            return false;
        }
        let (x0, x1) = (a.x.min(b.x).min(c.x), a.x.max(b.x).max(c.x));
        let (y0, y1) = (a.y.min(b.y).min(c.y), a.y.max(b.y).max(c.y));
        let min_z = z_order(x0, y0, self.min_x, self.min_y, self.inv_size);
        let max_z = z_order(x1, y1, self.min_x, self.min_y, self.inv_size);
        let (ai, ci) = (b.prev, b.next);
        let blocks = |p: u32| -> bool {
            let pn = self.nd(p);
            pn.x >= x0
                && pn.x <= x1
                && pn.y >= y0
                && pn.y <= y1
                && p != ai
                && p != ci
                && point_in_triangle_except_first(a.x, a.y, b.x, b.y, c.x, c.y, pn.x, pn.y)
                && area(self.nd(pn.prev), pn, self.nd(pn.next)) >= 0.0
        };
        let mut p = b.prev_z;
        let mut n = b.next_z;
        while p != NIL && self.nd(p).z >= min_z && n != NIL && self.nd(n).z <= max_z {
            if blocks(p) {
                return false;
            }
            p = self.nd(p).prev_z;
            if blocks(n) {
                return false;
            }
            n = self.nd(n).next_z;
        }
        while p != NIL && self.nd(p).z >= min_z {
            if blocks(p) {
                return false;
            }
            p = self.nd(p).prev_z;
        }
        while n != NIL && self.nd(n).z <= max_z {
            if blocks(n) {
                return false;
            }
            n = self.nd(n).next_z;
        }
        true
    }

    fn cure_local_intersections(&mut self, start: u32) -> u32 {
        let mut start = start;
        let mut p = start;
        loop {
            let a = self.nd(p).prev;
            let pn = self.nd(p).next;
            let b = self.nd(pn).next;
            if !equals(self.nd(a), self.nd(b))
                && intersects(self.nd(a), self.nd(p), self.nd(pn), self.nd(b))
                && self.locally_inside(a, b)
                && self.locally_inside(b, a)
            {
                self.tri.extend([self.nd(a).i, self.nd(p).i, self.nd(b).i]);
                self.remove_node(p);
                self.remove_node(pn);
                p = b;
                start = b;
            }
            p = self.nd(p).next;
            if p == start {
                break;
            }
        }
        self.filter_points(p, NIL)
    }

    fn split_earcut(&mut self, start: u32) {
        let mut a = start;
        loop {
            let mut b = self.nd(self.nd(a).next).next;
            while b != self.nd(a).prev {
                if self.nd(a).i != self.nd(b).i && self.is_valid_diagonal(a, b) {
                    let mut c = self.split_polygon(a, b);
                    let an = self.nd(a).next;
                    a = self.filter_points(a, an);
                    let cn = self.nd(c).next;
                    c = self.filter_points(c, cn);
                    self.earcut_linked(a, 0);
                    self.earcut_linked(c, 0);
                    return;
                }
                b = self.nd(b).next;
            }
            a = self.nd(a).next;
            if a == start {
                break;
            }
        }
    }

    fn eliminate_holes(&mut self, c: &[f64], holes: &[usize], outer: u32) -> u32 {
        let n_pts = c.len() / 2;
        let mut queue = Vec::with_capacity(holes.len());
        for (k, &h) in holes.iter().enumerate() {
            let start = h.min(n_pts);
            let end = holes.get(k + 1).copied().unwrap_or(n_pts).min(n_pts);
            if end <= start {
                continue;
            }
            let list = self.linked_list(c, start, end, false);
            if list == NIL {
                continue;
            }
            if list == self.nd(list).next {
                self.n[list as usize].steiner = true;
            }
            queue.push(self.get_leftmost(list));
        }
        queue.sort_by(|&a, &b| {
            let (na, nb) = (self.nd(a), self.nd(b));
            na.x.total_cmp(&nb.x).then_with(|| {
                na.y.total_cmp(&nb.y).then_with(|| {
                    // Same leftmost point: the hole whose first edge has the smaller slope goes first.
                    let sa = (self.nd(na.next).y - na.y) / (self.nd(na.next).x - na.x);
                    let sb = (self.nd(nb.next).y - nb.y) / (self.nd(nb.next).x - nb.x);
                    sa.total_cmp(&sb)
                })
            })
        });
        let mut outer = outer;
        for h in queue {
            outer = self.eliminate_hole(h, outer);
        }
        outer
    }

    fn eliminate_hole(&mut self, hole: u32, outer: u32) -> u32 {
        let bridge = self.find_hole_bridge(hole, outer);
        if bridge == NIL {
            return outer;
        }
        let rev = self.split_polygon(bridge, hole);
        let rn = self.nd(rev).next;
        self.filter_points(rev, rn);
        let bn = self.nd(bridge).next;
        self.filter_points(bridge, bn)
    }

    fn find_hole_bridge(&self, hole: u32, outer: u32) -> u32 {
        let mut p = outer;
        let (hx, hy) = (self.nd(hole).x, self.nd(hole).y);
        let mut qx = f64::NEG_INFINITY;
        let mut m = NIL;
        if equals(self.nd(hole), self.nd(p)) {
            return p;
        }
        loop {
            let pn = self.nd(p);
            let nx = self.nd(pn.next);
            if equals(self.nd(hole), nx) {
                return pn.next;
            }
            if hy <= pn.y && hy >= nx.y && nx.y != pn.y {
                let x = pn.x + (hy - pn.y) * (nx.x - pn.x) / (nx.y - pn.y);
                if x <= hx && x > qx {
                    qx = x;
                    m = if pn.x < nx.x { p } else { pn.next };
                    if x == hx {
                        return m;
                    }
                }
            }
            p = pn.next;
            if p == outer {
                break;
            }
        }
        if m == NIL {
            return NIL;
        }
        let stop = m;
        let (mx, my) = (self.nd(m).x, self.nd(m).y);
        let mut tan_min = f64::INFINITY;
        p = m;
        loop {
            let pn = self.nd(p);
            if hx >= pn.x
                && pn.x >= mx
                && hx != pn.x
                && point_in_triangle(
                    if hy < my { hx } else { qx },
                    hy,
                    mx,
                    my,
                    if hy < my { qx } else { hx },
                    hy,
                    pn.x,
                    pn.y,
                )
            {
                let tan = (hy - pn.y).abs() / (hx - pn.x);
                if self.locally_inside(p, hole)
                    && (tan < tan_min
                        || (tan == tan_min
                            && (pn.x > self.nd(m).x
                                || (pn.x == self.nd(m).x && self.sector_contains_sector(m, p)))))
                {
                    m = p;
                    tan_min = tan;
                }
            }
            p = pn.next;
            if p == stop {
                break;
            }
        }
        m
    }

    fn sector_contains_sector(&self, m: u32, p: u32) -> bool {
        let (mn, pn) = (self.nd(m), self.nd(p));
        area(self.nd(mn.prev), mn, self.nd(pn.prev)) < 0.0
            && area(self.nd(pn.next), mn, self.nd(mn.next)) < 0.0
    }

    fn index_curve(&mut self, start: u32) {
        let mut p = start;
        loop {
            let (x, y) = (self.nd(p).x, self.nd(p).y);
            if self.nd(p).z == 0 {
                self.n[p as usize].z = z_order(x, y, self.min_x, self.min_y, self.inv_size);
            }
            let (pp, pn) = (self.nd(p).prev, self.nd(p).next);
            self.n[p as usize].prev_z = pp;
            self.n[p as usize].next_z = pn;
            p = pn;
            if p == start {
                break;
            }
        }
        let pz = self.nd(p).prev_z;
        self.n[pz as usize].next_z = NIL;
        self.n[p as usize].prev_z = NIL;
        self.sort_linked(p);
    }

    /// Simon Tatham's merge sort of the z-order list.
    fn sort_linked(&mut self, list: u32) -> u32 {
        let mut list = list;
        let mut in_size = 1usize;
        loop {
            let mut p = list;
            list = NIL;
            let mut tail = NIL;
            let mut merges = 0;
            while p != NIL {
                merges += 1;
                let mut q = p;
                let mut p_size = 0;
                for _ in 0..in_size {
                    p_size += 1;
                    q = self.nd(q).next_z;
                    if q == NIL {
                        break;
                    }
                }
                let mut q_size = in_size;
                while p_size > 0 || (q_size > 0 && q != NIL) {
                    let e;
                    if p_size != 0 && (q_size == 0 || q == NIL || self.nd(p).z <= self.nd(q).z) {
                        e = p;
                        p = self.nd(p).next_z;
                        p_size -= 1;
                    } else {
                        e = q;
                        q = self.nd(q).next_z;
                        q_size -= 1;
                    }
                    if tail != NIL {
                        self.n[tail as usize].next_z = e;
                    } else {
                        list = e;
                    }
                    self.n[e as usize].prev_z = tail;
                    tail = e;
                }
                p = q;
            }
            if tail != NIL {
                self.n[tail as usize].next_z = NIL;
            }
            in_size *= 2;
            if merges <= 1 {
                break;
            }
        }
        list
    }

    fn get_leftmost(&self, start: u32) -> u32 {
        let mut p = start;
        let mut left = start;
        loop {
            let (pn, ln) = (self.nd(p), self.nd(left));
            if pn.x < ln.x || (pn.x == ln.x && pn.y < ln.y) {
                left = p;
            }
            p = pn.next;
            if p == start {
                break;
            }
        }
        left
    }

    fn is_valid_diagonal(&self, a: u32, b: u32) -> bool {
        let (an, bn) = (self.nd(a), self.nd(b));
        self.nd(an.next).i != bn.i
            && self.nd(an.prev).i != bn.i
            && !self.intersects_polygon(a, b)
            && ((self.locally_inside(a, b)
                && self.locally_inside(b, a)
                && self.middle_inside(a, b)
                && (area(self.nd(an.prev), an, self.nd(bn.prev)) != 0.0
                    || area(an, self.nd(bn.prev), bn) != 0.0))
                || (equals(an, bn)
                    && area(self.nd(an.prev), an, self.nd(an.next)) > 0.0
                    && area(self.nd(bn.prev), bn, self.nd(bn.next)) > 0.0))
    }

    fn intersects_polygon(&self, a: u32, b: u32) -> bool {
        let (ai, bi) = (self.nd(a).i, self.nd(b).i);
        let mut p = a;
        loop {
            let pn = self.nd(p);
            let nx = self.nd(pn.next);
            if pn.i != ai
                && nx.i != ai
                && pn.i != bi
                && nx.i != bi
                && intersects(pn, nx, self.nd(a), self.nd(b))
            {
                return true;
            }
            p = pn.next;
            if p == a {
                break;
            }
        }
        false
    }

    fn locally_inside(&self, a: u32, b: u32) -> bool {
        let (an, bn) = (self.nd(a), self.nd(b));
        let (ap, ax) = (self.nd(an.prev), self.nd(an.next));
        if area(ap, an, ax) < 0.0 {
            area(an, bn, ax) >= 0.0 && area(an, ap, bn) >= 0.0
        } else {
            area(an, bn, ap) < 0.0 || area(an, ax, bn) < 0.0
        }
    }

    fn middle_inside(&self, a: u32, b: u32) -> bool {
        let (an, bn) = (self.nd(a), self.nd(b));
        let (px, py) = ((an.x + bn.x) / 2.0, (an.y + bn.y) / 2.0);
        let mut inside = false;
        let mut p = a;
        loop {
            let pn = self.nd(p);
            let nx = self.nd(pn.next);
            if ((pn.y > py) != (nx.y > py))
                && nx.y != pn.y
                && px < (nx.x - pn.x) * (py - pn.y) / (nx.y - pn.y) + pn.x
            {
                inside = !inside;
            }
            p = pn.next;
            if p == a {
                break;
            }
        }
        inside
    }

    /// Link `a` to `b` with a bridge: two rings sharing the diagonal. Returns the copy of `b`.
    fn split_polygon(&mut self, a: u32, b: u32) -> u32 {
        let (an, bn) = (self.n[a as usize], self.n[b as usize]);
        let a2 = self.n.len() as u32;
        self.n.push(Node {
            prev: NIL,
            next: NIL,
            z: an.z,
            prev_z: NIL,
            next_z: NIL,
            steiner: false,
            ..an
        });
        let b2 = self.n.len() as u32;
        self.n.push(Node {
            prev: NIL,
            next: NIL,
            z: bn.z,
            prev_z: NIL,
            next_z: NIL,
            steiner: false,
            ..bn
        });
        let an_next = an.next;
        let bp = bn.prev;
        self.n[a as usize].next = b;
        self.n[b as usize].prev = a;
        self.n[a2 as usize].next = an_next;
        self.n[an_next as usize].prev = a2;
        self.n[b2 as usize].next = a2;
        self.n[a2 as usize].prev = b2;
        self.n[bp as usize].next = b2;
        self.n[b2 as usize].prev = bp;
        b2
    }
}

/// Signed area of triangle `t` (three vertex indices) over flat coordinates.
pub fn triangle_area(coords: &[f64], a: u32, b: u32, c: u32) -> f64 {
    let (a, b, c) = (a as usize, b as usize, c as usize);
    ((coords[2 * b] - coords[2 * a]) * (coords[2 * c + 1] - coords[2 * a + 1])
        - (coords[2 * c] - coords[2 * a]) * (coords[2 * b + 1] - coords[2 * a + 1]))
        / 2.0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn total(coords: &[f64], tri: &[u32]) -> (f64, f64) {
        let mut pos = 0.0;
        let mut neg = 0.0;
        for t in tri.chunks(3) {
            let a = triangle_area(coords, t[0], t[1], t[2]);
            if a > 0.0 {
                pos += a;
            } else {
                neg -= a;
            }
        }
        (pos, neg)
    }

    #[test]
    fn square_with_hole() {
        let c = [
            0.0, 0.0, 10.0, 0.0, 10.0, 10.0, 0.0, 10.0, // outer
            2.0, 2.0, 2.0, 8.0, 8.0, 8.0, 8.0, 2.0, // hole
        ];
        let t = earcut(&c, &[4]);
        let (pos, neg) = total(&c, &t);
        // All triangles turn the same way; their area is outer minus hole.
        assert!(
            (pos.max(neg) - 64.0).abs() < 1e-9 && pos.min(neg) == 0.0,
            "{pos} {neg}"
        );
    }

    #[test]
    fn keyhole_ring_as_kicad_writes_fills() {
        // A 10 x 10 square with a 4 x 4 hole joined by a zero-width cut from (0,5) to (3,5).
        let ring = [
            0.0, 0.0, 10.0, 0.0, 10.0, 10.0, 0.0, 10.0, 0.0, 5.0, 3.0, 5.0, 3.0, 7.0, 7.0, 7.0,
            7.0, 3.0, 3.0, 3.0, 3.0, 5.0, 0.0, 5.0,
        ];
        let t = earcut(&ring, &[]);
        let (pos, neg) = total(&ring, &t);
        assert!(
            (pos.max(neg) - 84.0).abs() < 1e-9 && pos.min(neg) == 0.0,
            "{pos} {neg}"
        );
    }

    #[test]
    fn many_points_use_the_curve_index() {
        let n = 500;
        let mut c = Vec::new();
        for i in 0..n {
            let a = std::f64::consts::TAU * i as f64 / n as f64;
            let r = if i % 2 == 0 { 10.0 } else { 7.0 };
            c.extend([r * a.cos(), r * a.sin()]);
        }
        let t = earcut(&c, &[]);
        assert_eq!(t.len(), 3 * (n - 2));
        let ring: Vec<crate::geom::Pt> = c
            .chunks(2)
            .map(|p| crate::geom::Pt::new(p[0], p[1]))
            .collect();
        let (pos, neg) = total(&c, &t);
        assert!((pos.max(neg) - crate::geom::signed_area(&ring).abs()).abs() < 1e-9);
        assert_eq!(pos.min(neg), 0.0);
    }

    #[test]
    fn degenerate_input_gives_nothing() {
        assert!(earcut(&[], &[]).is_empty());
        assert!(earcut(&[0.0, 0.0, 1.0, 1.0], &[]).is_empty());
        assert!(earcut(&[0.0, 0.0, 1.0, 1.0, 2.0, 2.0], &[]).is_empty());
    }
}
