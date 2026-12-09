//! Original bounded source-order, outer-order and best-first near integration.
//! Static source singularity extraction stays in the common quadrature kernel.
use super::{
    C, Error, Result, Triangle, Vec3,
    basis::Basis,
    math::*,
    operator::{self, Local},
    quadrature,
};
use serde::Serialize;
use serde_json::json;
use std::collections::BTreeMap;
const ETA: f64 = 4e-7 * std::f64::consts::PI * 299792458.;
type Raw = [C; 27];
#[derive(Clone, Copy)]
pub struct Config {
    pub relative_tolerance: f64,
    pub absolute_ratio: f64,
    pub max_depth: usize,
    pub max_panels: usize,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            relative_tolerance: 1e-4,
            absolute_ratio: 1e-10,
            max_depth: 6,
            max_panels: 4096,
        }
    }
}
#[derive(Default, Serialize)]
pub struct Diagnostics {
    pub classes: BTreeMap<String, usize>,
    pub order_escalations: usize,
    pub source_order_escalations: usize,
    pub maximum_source_order: usize,
    pub maximum_outer_order: usize,
    pub subdivisions: usize,
    pub maximum_depth: usize,
    pub evaluated_test_panels: usize,
}
fn diameter(t: Triangle) -> f64 {
    (0..3)
        .flat_map(|a| (0..3).map(move |b| (a, b)))
        .map(|(a, b)| norm(sub(t[a], t[b])))
        .fold(0., f64::max)
}
pub fn pair_class(test: Triangle, source: Triangle) -> Result<&'static str> {
    if test
        .iter()
        .flatten()
        .chain(source.iter().flatten())
        .any(|v| !v.is_finite())
    {
        return Err(Error::domain("Adaptive triangles must be finite"));
    }
    let scale = diameter(test).max(diameter(source));
    if scale <= 0. {
        return Err(Error::domain("Adaptive triangles are degenerate"));
    }
    let shared = test
        .iter()
        .filter(|p| source.iter().any(|q| norm(sub(**p, *q)) <= 1e-12 * scale))
        .count();
    let lo = |t: Triangle| {
        std::array::from_fn::<_, 3, _>(|i| t.iter().map(|p| p[i]).fold(f64::INFINITY, f64::min))
    };
    let hi = |t: Triangle| {
        std::array::from_fn::<_, 3, _>(|i| t.iter().map(|p| p[i]).fold(f64::NEG_INFINITY, f64::max))
    };
    let (a, b, c, d) = (lo(test), hi(test), lo(source), hi(source));
    let gap = norm(std::array::from_fn(|i| {
        (a[i] - d[i]).max(c[i] - b[i]).max(0.)
    }));
    Ok(match shared {
        3 => "self",
        2 => "shared_edge",
        1 => "shared_vertex",
        _ if gap <= scale => "close_disjoint",
        _ => "far",
    })
}
fn check(cancel: &dyn Fn() -> bool) -> Result<()> {
    if cancel() {
        Err(Error {
            code: "cancelled",
            message: "Surface adaptive interaction integration cancelled".into(),
        })
    } else {
        Ok(())
    }
}
fn norms(v: &Raw) -> [f64; 3] {
    std::array::from_fn(|k| {
        v[k * 9..(k + 1) * 9]
            .iter()
            .map(|v| v.abs().powi(2))
            .sum::<f64>()
            .sqrt()
    })
}
fn limits(v: &Raw, c: Config) -> [f64; 3] {
    let n = norms(v);
    let m = n.iter().copied().fold(1e-300, f64::max);
    n.map(|v| c.relative_tolerance * v + c.absolute_ratio * m)
}
fn difference(a: &Raw, b: &Raw) -> Raw {
    std::array::from_fn(|i| a[i] - b[i])
}
fn plus(a: &mut Raw, b: &Raw, sign: f64) {
    for i in 0..27 {
        a[i] = a[i] + b[i] * sign;
    }
}
fn below(a: [f64; 3], b: [f64; 3], fraction: f64) -> bool {
    (0..3).all(|i| a[i] <= fraction * b[i])
}
fn samples(
    panel: Triangle,
    order: usize,
    edge: Option<[Vec3; 2]>,
) -> Result<(Vec<Vec3>, Vec<f64>)> {
    if let Some([a, b]) = edge {
        let tangent = sub(b, a);
        let length2 = dot(tangent, tangent);
        let on = panel.map(|p| {
            let v = sub(p, a);
            let t = dot(v, tangent) / length2;
            norm(sub(v, scale(tangent, t))) <= 1e-12 * length2.sqrt()
                && (-1e-12..=1. + 1e-12).contains(&t)
        });
        if on.iter().filter(|v| **v).count() == 2 {
            let reordered: Vec<_> = (0..3)
                .filter(|i| on[*i])
                .chain((0..3).filter(|i| !on[*i]))
                .map(|i| panel[i])
                .collect();
            let (x, w) = crate::flexible_wire::gauss_rule(order)
                .map_err(|e| Error::numerical(e.to_string()))?;
            let twice = norm(cross(
                sub(reordered[1], reordered[0]),
                sub(reordered[2], reordered[0]),
            ));
            let mut points = Vec::with_capacity(order * order);
            let mut weights = Vec::with_capacity(order * order);
            for (i, &u) in x.iter().enumerate() {
                for (j, &t) in x.iter().enumerate() {
                    let v = t * t;
                    points.push(add(
                        add(
                            scale(reordered[0], (1. - u) * (1. - v)),
                            scale(reordered[1], u),
                        ),
                        scale(reordered[2], (1. - u) * v),
                    ));
                    weights.push(twice * w[i] * w[j] * (1. - u) * 2. * t);
                }
            }
            return Ok((points, weights));
        }
    }
    let (mut p, mut w) = quadrature::triangle_samples(&[panel], order)?;
    Ok((p.remove(0), w.remove(0)))
}
fn children(t: Triangle) -> [Triangle; 4] {
    let ab = scale(add(t[0], t[1]), 0.5);
    let bc = scale(add(t[1], t[2]), 0.5);
    let ca = scale(add(t[2], t[0]), 0.5);
    [[t[0], ab, ca], [ab, t[1], bc], [ca, bc, t[2]], [ab, bc, ca]]
}
struct Pair<'a> {
    basis: &'a Basis,
    test: usize,
    source: usize,
    class: &'static str,
    edge: Option<[Vec3; 2]>,
    frequency: f64,
    epsilon: C,
    config: Config,
    calls: usize,
    diagnostics: &'a mut Diagnostics,
    cancel: &'a dyn Fn() -> bool,
}
impl Pair<'_> {
    fn fail(&self, message: &str) -> Error {
        Error::numerical(format!(
            "{message}; triangle pair context={}",
            json!({"test_triangle_m":self.basis.triangle_vertices_m[self.test],"source_triangle_m":self.basis.triangle_vertices_m[self.source],"test_triangle_index":self.test,"source_triangle_index":self.source,"pair_class":self.class,"evaluated_panels":self.calls})
        ))
    }
    fn evaluate(&mut self, panel: Triangle, outer: usize, source: usize) -> Result<Raw> {
        check(self.cancel)?;
        self.calls += 1;
        if self.calls > self.config.max_panels {
            return Err(
                self.fail("Surface pair adaptive integration exceeded its panel-work limit")
            );
        }
        let (p, w) = samples(panel, outer, self.edge)?;
        let local = operator::local_samples(
            self.basis,
            self.test,
            &[self.source],
            self.frequency,
            self.epsilon,
            source,
            &p,
            &w,
        )?;
        let raw = std::array::from_fn(|i| match i / 9 {
            0 => local.electric[i] / ETA,
            1 => local.magnetic[i - 9] * ETA,
            _ => local.curl[i - 18],
        });
        if raw.iter().any(|v| !v.finite()) {
            return Err(self.fail("Surface pair adaptive integration produced nonfinite blocks"));
        }
        self.diagnostics.evaluated_test_panels += 1;
        self.diagnostics.maximum_source_order = self.diagnostics.maximum_source_order.max(source);
        self.diagnostics.maximum_outer_order = self.diagnostics.maximum_outer_order.max(outer);
        Ok(raw)
    }
}
struct Leaf {
    score: f64,
    serial: usize,
    depth: usize,
    total: Raw,
    error: [f64; 3],
    children: [Triangle; 4],
    values: [Raw; 4],
}
fn leaf(
    pair: &mut Pair<'_>,
    panel: Triangle,
    parent: Raw,
    depth: usize,
    source: usize,
    coarse: &Raw,
    serial: &mut usize,
) -> Result<Leaf> {
    let children = children(panel);
    let mut values = [[C::ZERO; 27]; 4];
    let mut total = [C::ZERO; 27];
    for (i, child) in children.iter().enumerate() {
        values[i] = pair.evaluate(*child, 24, source)?;
        plus(&mut total, &values[i], 1.);
    }
    let error = norms(&difference(&total, &parent));
    let bounds = limits(coarse, pair.config);
    *serial += 1;
    let score = (0..3)
        .map(|i| error[i] / bounds[i].max(1e-300))
        .fold(0., f64::max);
    Ok(Leaf {
        score,
        serial: *serial,
        depth,
        total,
        error,
        children,
        values,
    })
}
#[allow(clippy::too_many_arguments)]
pub fn local(
    basis: &Basis,
    test: usize,
    sources: &[usize],
    frequency: f64,
    epsilon: C,
    order: usize,
    config: Config,
    diagnostics: &mut Diagnostics,
    cancel: &dyn Fn() -> bool,
) -> Result<Local> {
    if test >= basis.triangles.len()
        || sources.len() > 192
        || sources.iter().any(|i| *i >= basis.triangles.len())
        || !config.relative_tolerance.is_finite()
        || !(0.0..1.0).contains(&config.relative_tolerance)
        || config.relative_tolerance == 0.
        || !config.absolute_ratio.is_finite()
        || !(0.0..1.0).contains(&config.absolute_ratio)
        || config.absolute_ratio == 0.
        || config.max_depth > 6
        || !(5..=4096).contains(&config.max_panels)
        || !(2..=32).contains(&order)
    {
        return Err(Error::domain(
            "Invalid adaptive block tolerances, geometry indices, order or work limits",
        ));
    }
    check(cancel)?;
    let triangle = basis.triangle_vertices_m[test];
    let classes: Vec<_> = sources
        .iter()
        .map(|s| pair_class(triangle, basis.triangle_vertices_m[*s]))
        .collect::<Result<_>>()?;
    for class in &classes {
        *diagnostics.classes.entry(class.to_string()).or_default() += 1;
    }
    let n = sources.len();
    let mut result = Local {
        source_count: n,
        electric: vec![C::ZERO; 9 * n],
        magnetic: vec![C::ZERO; 9 * n],
        curl: vec![C::ZERO; 9 * n],
    };
    for (slot, &source) in sources.iter().enumerate() {
        check(cancel)?;
        let final_raw = if classes[slot] == "far" {
            let v = operator::local(basis, test, &[source], frequency, epsilon, order)?;
            std::array::from_fn(|i| match i / 9 {
                0 => v.electric[i] / ETA,
                1 => v.magnetic[i - 9] * ETA,
                _ => v.curl[i - 18],
            })
        } else {
            let edge = if classes[slot] == "shared_edge" {
                let s = basis.triangle_vertices_m[source];
                let tol = 1e-12 * diameter(triangle).max(diameter(s));
                let shared: Vec<_> = triangle
                    .iter()
                    .filter(|p| s.iter().any(|q| norm(sub(**p, *q)) <= tol))
                    .copied()
                    .collect();
                Some([shared[0], shared[1]])
            } else {
                None
            };
            let mut pair = Pair {
                basis,
                test,
                source,
                class: classes[slot],
                edge,
                frequency,
                epsilon,
                config,
                calls: 0,
                diagnostics,
                cancel,
            };
            let orders: Vec<_> = std::iter::once(order)
                .chain([8, 12, 16, 24, 32].into_iter().filter(|q| *q > order))
                .collect();
            let source_orders = if orders.len() > 1 {
                orders.clone()
            } else {
                vec![24, 32]
            };
            let mut coarse_source = pair.evaluate(triangle, 12, source_orders[0])?;
            let mut source_order = 0;
            for &q in &source_orders[1..] {
                let fine = pair.evaluate(triangle, 12, q)?;
                pair.diagnostics.source_order_escalations += 1;
                if below(
                    norms(&difference(&fine, &coarse_source)),
                    limits(&fine, config),
                    0.1,
                ) {
                    source_order = q;
                    break;
                }
                coarse_source = fine;
            }
            if source_order == 0 {
                return Err(pair.fail("Surface pair source remainder reached maximum order before its block gates passed"));
            }
            let mut coarse = pair.evaluate(triangle, orders[0], source_order)?;
            let mut accepted = None;
            for &q in &orders[1..] {
                let fine = pair.evaluate(triangle, q, source_order)?;
                pair.diagnostics.order_escalations += 1;
                if below(
                    norms(&difference(&fine, &coarse)),
                    limits(&fine, config),
                    0.4,
                ) {
                    accepted = Some(fine);
                    break;
                }
                coarse = fine;
            }
            if let Some(fine) = accepted {
                fine
            } else {
                if config.max_depth < 1 {
                    return Err(pair.fail("Surface pair adaptive integration reached maximum depth before its block gates passed"));
                }
                let mut serial = 0;
                let parent = pair.evaluate(triangle, 24, source_order)?;
                let initial = leaf(
                    &mut pair,
                    triangle,
                    parent,
                    0,
                    source_order,
                    &coarse,
                    &mut serial,
                )?;
                let mut final_value = initial.total;
                let mut error = initial.error;
                let mut leaves = vec![initial];
                while !below(error, limits(&final_value, config), 0.4) {
                    check(cancel)?;
                    let i = (0..leaves.len())
                        .max_by(|&a, &b| {
                            leaves[a]
                                .score
                                .total_cmp(&leaves[b].score)
                                .then_with(|| leaves[b].serial.cmp(&leaves[a].serial))
                        })
                        .unwrap();
                    let previous = leaves.swap_remove(i);
                    if previous.depth + 1 >= config.max_depth {
                        return Err(pair.fail("Surface pair adaptive integration reached maximum depth before its block gates passed"));
                    }
                    plus(&mut final_value, &previous.total, -1.);
                    for (i, v) in error.iter_mut().enumerate() {
                        *v -= previous.error[i];
                    }
                    for i in 0..4 {
                        let next = leaf(
                            &mut pair,
                            previous.children[i],
                            previous.values[i],
                            previous.depth + 1,
                            source_order,
                            &coarse,
                            &mut serial,
                        )?;
                        plus(&mut final_value, &next.total, 1.);
                        for (i, v) in error.iter_mut().enumerate() {
                            *v += next.error[i];
                        }
                        leaves.push(next);
                    }
                    error = error.map(|v| v.max(0.));
                    pair.diagnostics.subdivisions += 1;
                    pair.diagnostics.maximum_depth =
                        pair.diagnostics.maximum_depth.max(previous.depth + 2);
                }
                final_value
            }
        };
        for a in 0..3 {
            for b in 0..3 {
                let i = a * n * 3 + slot * 3 + b;
                let j = a * 3 + b;
                result.electric[i] = final_raw[j] * ETA;
                result.magnetic[i] = final_raw[9 + j] / ETA;
                result.curl[i] = final_raw[18 + j];
            }
        }
    }
    Ok(result)
}
