//! Circuit of the drawn design: `_path_pieces`, `_build_network` + nodal solve and
//! `cut_contributions`, `_fast_s`, path power shares and the tolerance-corner responses.
use super::complex::{solve, C64, M2, ONE, ZERO};
use super::context::{perturbed, Corner, Ctx, Row};
use super::network::{
    abcd_to_s11_s21, abcd_to_y, cascade_abcd, check_length, check_line_domain, coupled_section_y2, line_abcd, line_y,
    y_to_abcd, Nodal, Sub,
};
use super::spec::R;

pub(crate) const FEED_MM: f64 = 5.0;

pub(crate) struct Piece {
    pub name: String,
    pub a: String,
    pub b: String,
    pub path: usize,
    pub abcd: M2,
}

fn phase_len_mm(ctx: &Ctx, row: &Row, p: usize) -> f64 {
    row.phase_deg[p].max(0.0) / 360.0 * ctx.lam_g
}

/// ABCD chains between kept nodes (J1, J2 and cross-coupling taps) at one frequency.
pub(crate) fn path_pieces(ctx: &Ctx, row: &Row, sub: &Sub, f: f64) -> R<Vec<Piece>> {
    let mut pieces = Vec::new();
    for p in 0..row.sec_w.len() {
        let mut blocks: Vec<M2> = Vec::new();
        let mut branch = None;
        if !ctx.cascade {
            let b = line_abcd(f, row.branch_w[p] * 1e-3, row.branch_len[p] * 1e-3, sub);
            blocks.push(b);
            branch = Some(b);
            let phase_len = phase_len_mm(ctx, row, p);
            if row.phase_lines.as_ref().map_or(phase_len > 0.0, |flags| flags[p]) {
                blocks.push(line_abcd(f, row.ref_w * 1e-3, phase_len.max(1e-9) * 1e-3, sub));
            }
        }
        let mut node = "J1".to_string();
        let mut piece = 0;
        let n = row.sec_w[p].len();
        for k in 0..n {
            let w = row.sec_w[p][k];
            let y = coupled_section_y2(f, w * 1e-3, row.sec_g[p][k] * 1e-3, row.sec_len[p][k] * 1e-3, sub)?;
            blocks.push(y_to_abcd(&y));
            if k < n - 1
                && let Some(&seg) = row.tap_seg.get(&(p, k)) {
                    let offset = row.tap_offset[&(p, k)];
                    let w_seg = (w + row.sec_w[p][k + 1]) / 2.0;
                    blocks.push(line_abcd(f, w_seg * 1e-3, (seg / 2.0 + offset).max(1e-9) * 1e-3, sub));
                    let tap = format!("X{p}_{k}");
                    pieces.push(Piece {
                        name: format!("path{p}.piece{piece}"),
                        a: node.clone(),
                        b: tap.clone(),
                        path: p,
                        abcd: cascade_abcd(&blocks),
                    });
                    piece += 1;
                    node = tap;
                    blocks = vec![line_abcd(f, w_seg * 1e-3, (seg / 2.0 - offset).max(1e-9) * 1e-3, sub)];
                }
        }
        if let Some(b) = branch {
            blocks.push(b);
        }
        pieces.push(Piece { name: format!("path{p}.piece{piece}"), a: node, b: "J2".into(), path: p, abcd: cascade_abcd(&blocks) });
    }
    Ok(pieces)
}

fn stamp(y: &mut [Vec<C64>], ia: usize, ib: usize, block: &M2) {
    y[ia][ia] = y[ia][ia] + block.a;
    y[ia][ib] = y[ia][ib] + block.b;
    y[ib][ia] = y[ib][ia] + block.c;
    y[ib][ib] = y[ib][ib] + block.d;
}

fn tap_nodes(pieces: &[Piece]) -> Vec<String> {
    let mut taps: Vec<String> = pieces
        .iter()
        .flat_map(|pc| [pc.a.clone(), pc.b.clone()])
        .filter(|n| n != "J1" && n != "J2")
        .collect();
    taps.sort();
    taps.dedup();
    taps
}

fn matmul(a: &[Vec<C64>], b: &[Vec<C64>]) -> Vec<Vec<C64>> {
    let (n, m, r) = (a.len(), b.len(), b.first().map_or(0, Vec::len));
    (0..n)
        .map(|i| {
            (0..r)
                .map(|j| {
                    let mut acc = ZERO;
                    for k in 0..m {
                        acc = acc + a[i][k] * b[k][j];
                    }
                    acc
                })
                .collect()
        })
        .collect()
}

/// `_fast_s`: S11 and S21 of the same circuit by exact Kron reduction of the tap nodes.
pub(crate) fn fast_s(ctx: &Ctx, row: &Row, sub: &Sub, f: f64) -> R<(C64, C64)> {
    let feed = line_abcd(f, row.ref_w * 1e-3, FEED_MM * 1e-3, sub);
    let pieces = path_pieces(ctx, row, sub, f)?;
    let taps = tap_nodes(&pieces);
    let core = if taps.is_empty() && pieces.len() == 1 {
        pieces[0].abcd
    } else {
        let idx = |name: &str| match name {
            "J1" => 0,
            "J2" => 1,
            other => 2 + taps.iter().position(|t| t == other).unwrap_or(0),
        };
        let n = 2 + taps.len();
        let mut y = vec![vec![ZERO; n]; n];
        for pc in &pieces {
            stamp(&mut y, idx(&pc.a), idx(&pc.b), &abcd_to_y(&pc.abcd));
        }
        for (c, &(pa, ra, pb, rb)) in ctx.cross.iter().enumerate() {
            let block = line_y(f, row.cross_w[c] * 1e-3, row.cross_len[c] * 1e-3, sub);
            stamp(&mut y, idx(&format!("X{pa}_{ra}")), idx(&format!("X{pb}_{rb}")), &block);
        }
        let mut ext = [vec![y[0][0], y[0][1]], vec![y[1][0], y[1][1]]];
        if n > 2 {
            let internal: Vec<Vec<C64>> = (2..n).map(|i| y[i][2..].to_vec()).collect();
            let coupling: Vec<Vec<C64>> = (2..n).map(|i| y[i][..2].to_vec()).collect();
            let reduced = if n == 4 {
                let (a11, a12, a21, a22) = (internal[0][0], internal[0][1], internal[1][0], internal[1][1]);
                let det = a11 * a22 - a12 * a21;
                let inv = vec![vec![a22 / det, -a12 / det], vec![-a21 / det, a11 / det]];
                matmul(&inv, &coupling)
            } else {
                solve(internal, coupling)
            };
            let left: Vec<Vec<C64>> = (0..2).map(|i| y[i][2..].to_vec()).collect();
            let corr = matmul(&left, &reduced);
            for i in 0..2 {
                for j in 0..2 {
                    ext[i][j] = ext[i][j] - corr[i][j];
                }
            }
        }
        y_to_abcd(&M2 { a: ext[0][0], b: ext[0][1], c: ext[1][0], d: ext[1][1] })
    };
    Ok(abcd_to_s11_s21(&cascade_abcd(&[feed, core, feed]), ctx.z0))
}

/// Nominal nodal solve of `_build_network` over the grid with `cut_contributions` at J2.
pub(crate) struct NodalResult {
    pub s11: Vec<C64>,
    pub s21: Vec<C64>,
    /// Per path (group label order "0", "1", ...), per frequency.
    pub contributions: Vec<Vec<C64>>,
    pub max_abs_residual: f64,
}

/// `_build_network` at one frequency (feeds use the context's nominal reference width).
fn build_network(ctx: &Ctx, row: &Row, f: f64, f_min: f64) -> R<(Nodal, Vec<Piece>)> {
    let sub = &ctx.sub;
    // NodalNetwork.add_line admission for both feeds, then the chains, then the cross lines.
    check_line_domain(ctx.w_ref * 1e-3, sub, f_min)?;
    check_length(FEED_MM * 1e-3)?;
    let mut net = Nodal::new();
    net.add2("feed_in", "P1", "J1", &line_y(f, ctx.w_ref * 1e-3, FEED_MM * 1e-3, sub));
    net.add2("feed_out", "J2", "P2", &line_y(f, ctx.w_ref * 1e-3, FEED_MM * 1e-3, sub));
    let pieces = path_pieces(ctx, row, sub, f)?;
    for pc in &pieces {
        net.add2(&pc.name, &pc.a, &pc.b, &abcd_to_y(&pc.abcd));
    }
    for (c, &(pa, ra, pb, rb)) in ctx.cross.iter().enumerate() {
        check_line_domain(row.cross_w[c] * 1e-3, sub, f_min)?;
        check_length(row.cross_len[c] * 1e-3)?;
        net.add2(
            &format!("cross{c}"),
            &format!("X{pa}_{ra}"),
            &format!("X{pb}_{rb}"),
            &line_y(f, row.cross_w[c] * 1e-3, row.cross_len[c] * 1e-3, sub),
        );
    }
    Ok((net, pieces))
}

pub(crate) fn nodal_solve(ctx: &Ctx, row: &Row) -> R<NodalResult> {
    let f_min = ctx.f.iter().cloned().fold(f64::INFINITY, f64::min);
    let groups = row.sec_w.len();
    let mut out = NodalResult {
        s11: Vec::new(),
        s21: Vec::new(),
        contributions: vec![Vec::new(); groups],
        max_abs_residual: f64::NAN,
    };
    let mut residual: Option<f64> = None;
    for &f in &ctx.f {
        let (net, pieces) = build_network(ctx, row, f, f_min)?;
        let (p1, p2, j2) = (net.index("P1"), net.index("P2"), net.index("J2"));
        let v = net.solve_port1(ctx.z0, p1, p2);
        let s11 = v[p1].scale(2.0) - 1.0;
        let s21 = v[p2].scale(2.0) - 0.0;
        // Downstream subnetwork {feed_out} with its port termination: transfer impedance J2 -> P2.
        let (_, _, y) = net.element("feed_out");
        let system = vec![
            vec![C64::real(ctx.z0) * y[0][0], C64::real(ctx.z0) * y[0][1]],
            vec![C64::real(ctx.z0) * y[1][0], C64::real(ctx.z0) * y[1][1] + ONE],
        ];
        let transfer = solve(system, vec![vec![ONE], vec![ZERO]])[1][0];
        let mut total = ZERO;
        for p in 0..groups {
            let last = pieces.iter().rfind(|pc| pc.path == p && pc.b == "J2").map(|pc| pc.name.clone());
            let mut current = ZERO;
            if let Some(name) = last {
                let (_, idx, _) = net.element(&name);
                let terminal = idx.iter().position(|&i| i == j2).unwrap_or(1);
                current = current + -net.terminal_currents(&name, &v)[terminal];
            }
            let contribution = transfer.scale(2.0) * C64::real(ctx.z0) * current;
            out.contributions[p].push(contribution);
            total = total + contribution;
        }
        let r = (total - s21).abs();
        if !r.is_nan() {
            residual = Some(residual.map_or(r, |m: f64| m.max(r)));
        }
        out.s11.push(s11);
        out.s21.push(s21);
    }
    out.max_abs_residual = residual.unwrap_or(f64::NAN);
    Ok(out)
}

/// Net real power entering each path at J1 for one row at the frequencies `fs`, fraction of the total.
pub(crate) fn path_power_shares_at(ctx: &Ctx, row: &Row, sub: &Sub, fs: &[f64]) -> R<Vec<Vec<f64>>> {
    if ctx.cascade {
        return Ok(fs.iter().map(|_| vec![1.0]).collect());
    }
    let mut out = Vec::new();
    for &f in fs {
        let pieces = path_pieces(ctx, row, sub, f)?;
        let mut nodes: Vec<String> = ["P1", "P2", "J1", "J2"].iter().map(|s| s.to_string()).collect();
        nodes.extend(tap_nodes(&pieces));
        let idx = |name: &str| nodes.iter().position(|n| n == name).unwrap_or(0);
        let n = nodes.len();
        let mut y = vec![vec![ZERO; n]; n];
        let feed = line_y(f, row.ref_w * 1e-3, FEED_MM * 1e-3, sub);
        stamp(&mut y, idx("P1"), idx("J1"), &feed);
        stamp(&mut y, idx("J2"), idx("P2"), &feed);
        let mut first: Vec<Option<(usize, M2)>> = vec![None; ctx.paths];
        for pc in &pieces {
            let block = abcd_to_y(&pc.abcd);
            stamp(&mut y, idx(&pc.a), idx(&pc.b), &block);
            if pc.a == "J1" {
                first[pc.path] = Some((idx(&pc.b), block));
            }
        }
        for (c, &(pa, ra, pb, rb)) in ctx.cross.iter().enumerate() {
            let block = line_y(f, row.cross_w[c] * 1e-3, row.cross_len[c] * 1e-3, sub);
            stamp(&mut y, idx(&format!("X{pa}_{ra}")), idx(&format!("X{pb}_{rb}")), &block);
        }
        let mut system: Vec<Vec<C64>> = y.iter().map(|r| r.iter().map(|v| C64::real(ctx.z0) * *v).collect()).collect();
        for port in ["P1", "P2"] {
            let i = idx(port);
            system[i][i] = system[i][i] + ONE;
        }
        let mut rhs = vec![vec![ZERO]; n];
        rhs[idx("P1")][0] = ONE;
        let v: Vec<C64> = solve(system, rhs).into_iter().map(|r| r[0]).collect();
        let vj = v[idx("J1")];
        let mut powers = Vec::new();
        for slot in first.iter().take(ctx.paths) {
            let (node_b, block) = slot.expect("every path starts at J1");
            let current = block.a * vj + block.b * v[node_b];
            powers.push(0.5 * (vj * current.conj()).re);
        }
        let total = np_sum(&powers);
        out.push(powers.iter().map(|&pw| if total.abs() < 1e-15 { 0.0 } else { pw / total }).collect());
    }
    Ok(out)
}

/// NumPy float `sum` of fewer than eight values: the identity 0 plus a sequential pass.
pub(crate) fn np_sum(xs: &[f64]) -> f64 {
    xs.iter().fold(0.0, |acc, v| acc + v)
}

/// `_junction_power_split`: percent of net real power into each path at J1 from the nodal solve at band centre.
pub(crate) fn junction_power_split(ctx: &Ctx, row: &Row) -> R<Vec<f64>> {
    let f0 = ctx.f_center;
    let (net, _) = build_network(ctx, row, f0, f0)?;
    let (p1, p2, j1) = (net.index("P1"), net.index("P2"), net.index("J1"));
    let v = net.solve_port1(ctx.z0, p1, p2);
    let vj = v[j1];
    let mut powers = Vec::new();
    for (name, idx, _) in &net.elements {
        if !name.ends_with(".piece0") {
            continue;
        }
        let terminal = idx.iter().position(|&i| i == j1).unwrap_or(0);
        let i_in = net.terminal_currents(name, &v)[terminal];
        powers.push(0.5 * (vj * i_in.conj()).re);
    }
    let total = powers.iter().fold(0.0, |acc, v| acc + v);
    if total.abs() < 1e-15 {
        return Ok(powers.iter().map(|_| 0.0).collect());
    }
    Ok(powers.iter().map(|v| 100.0 * v / total).collect())
}

/// S11/S21 of one design at one corner over `fs` (`_corner_s` for a single corner).
pub(crate) fn corner_s(ctx: &Ctx, row: &Row, corner: &Corner, fs: &[f64]) -> R<(Vec<C64>, Vec<C64>)> {
    let (prow, sub) = perturbed(ctx, row, corner);
    let mut s11 = Vec::with_capacity(fs.len());
    let mut s21 = Vec::with_capacity(fs.len());
    for &f in fs {
        let (a, b) = fast_s(ctx, &prow, &sub, f)?;
        s11.push(a);
        s21.push(b);
    }
    Ok((s11, s21))
}

/// Per corner: S11, S21 and the note for a corner outside the model domain.
pub(crate) type CornerResponses = (Vec<Vec<C64>>, Vec<Vec<C64>>, Vec<Option<String>>);

/// `_corner_responses`: every context corner; a corner outside the model domain gets non-finite
/// responses and a note.
pub(crate) fn corner_responses(ctx: &Ctx, row: &Row) -> CornerResponses {
    let (mut s11, mut s21, mut notes) = (Vec::new(), Vec::new(), Vec::new());
    for corner in &ctx.corners {
        match corner_s(ctx, row, corner, &ctx.f) {
            Ok((a, b)) => {
                s11.push(a);
                s21.push(b);
                notes.push(None);
            }
            Err(e) => {
                s11.push(vec![C64::nan(); ctx.f.len()]);
                s21.push(vec![C64::nan(); ctx.f.len()]);
                notes.push(Some(format!("outside the model domain: {e}").chars().take(200).collect()));
            }
        }
    }
    (s11, s21, notes)
}
