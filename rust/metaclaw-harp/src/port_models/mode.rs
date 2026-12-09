//! Uniform tangential electric and single-trace port modes
//! (`port_mode.compile_mode`): physical E=sign*V/L on every driven Yee edge,
//! reaction current u^T J in energy coordinates.
use super::{
    PortMesh, Real, Result, SINGLE_TRACE, UNIFORM_E, crank_nicolson_close, electric_nodes, fail,
    numeric::{pairwise_sum, sequential_dot},
};
use crate::Error;
use serde_json::{Value, json};

pub const ZERO_TRANSVERSE_MATERIAL_SCOPE: &str = "Dielectric coefficients remain installed; zero midpoint transverse E gives exactly zero dielectric dissipation on these edges";
pub const ZERO_TRANSVERSE_POLICY: &str =
    "midpoint E=0 strictly away from copper contact lines; normal E remains unconstrained";
pub const COVERAGE_CONSTRAINED: &str = "interior transverse Yee edges constrained";
pub const COVERAGE_UNREPRESENTED: &str = "no interior transverse Yee edges on this grid; transverse trace remains spatially unrepresented";
pub const COVERAGE_UNCONSTRAINED: &str = "transverse trace unconstrained by this port model";

/// Compiled port mode, field for field the `compile_mode` dictionary.
#[derive(Clone, Debug, PartialEq)]
pub struct PortMode {
    pub single_trace: bool,
    pub u: Vec<f64>,
    pub metric: f64,
    pub axis: usize,
    pub length_m: f64,
    pub sign: f64,
    pub normal_axis: usize,
    pub transverse_axis: usize,
    pub zero_indices: Vec<usize>,
    pub zero_transverse_copper_loss_rate_max_per_s: f64,
    pub voltage_functional_normalization: f64,
    pub complete_parallel_lines: usize,
    pub cn_coefficient_max_absolute_residual_s: f64,
}

impl PortMode {
    pub fn transverse_trace_represented(&self) -> Option<bool> {
        self.single_trace.then_some(!self.zero_indices.is_empty())
    }

    pub fn transverse_trace_coverage(&self) -> &'static str {
        match (self.single_trace, self.zero_indices.is_empty()) {
            (false, _) => COVERAGE_UNCONSTRAINED,
            (true, false) => COVERAGE_CONSTRAINED,
            (true, true) => COVERAGE_UNREPRESENTED,
        }
    }

    /// The complete `compile_mode` return dictionary.
    pub fn record(&self) -> Value {
        json!({
            "u": self.u,
            "metric": self.metric,
            "axis": self.axis,
            "length_m": self.length_m,
            "sign": self.sign,
            "normal_axis": self.normal_axis,
            "transverse_axis": self.transverse_axis,
            "zero_indices": self.zero_indices,
            "zero_transverse_edge_count": self.zero_indices.len(),
            "zero_transverse_copper_loss_rate_max_per_s": self.zero_transverse_copper_loss_rate_max_per_s,
            "zero_transverse_material_scope": ZERO_TRANSVERSE_MATERIAL_SCOPE,
            "transverse_trace_represented": self.transverse_trace_represented(),
            "transverse_trace_coverage": self.transverse_trace_coverage(),
            "zero_transverse_policy": ZERO_TRANSVERSE_POLICY,
            "voltage_functional_normalization": self.voltage_functional_normalization,
            "complete_parallel_lines": self.complete_parallel_lines,
            "cn_coefficient_max_absolute_residual_s": self.cn_coefficient_max_absolute_residual_s,
        })
    }

    /// `Evaluator.preparation['port_mode']`.
    pub fn preparation(&self) -> Value {
        let mut value = self.record();
        let map = value.as_object_mut().expect("record is an object");
        map.remove("u");
        map.remove("zero_indices");
        map.insert(
            "constraint".into(),
            json!(if self.single_trace {
                "single-mode tangential midpoint trace: uniform driven E and zero transverse E away from contacts; normal E free"
            } else {
                "driven tangential electric component only is spatially uniform at the source midpoint"
            }),
        );
        map.insert(
            "hfss_source_equivalence".into(),
            json!("unqualified; native independent-RHS trace-rank evidence required"),
        );
        map.insert(
            "integer_clock_limit".into(),
            json!(
                "Midpoint constraint leaves an undamped orthogonal Nyquist component; zero reset removes its initial state, finite-precision rounding may regenerate it; endpoint energy is monitored"
            ),
        );
        value
    }
}

fn line_of(port: &Value) -> Option<[[f64; 3]; 2]> {
    let list = port.get("integration_line_m")?.as_array()?;
    if list.len() != 2 {
        return None;
    }
    Some([
        super::number_array::<3>(list.first())?,
        super::number_array::<3>(list.get(1))?,
    ])
}

/// `port_mode.compile_mode(scene, mesh, cb, g, ca, dt, skin_indices, local_indices)`
/// for `scene.ports[0]` given as `port`. `g` is aligned with
/// `mesh.port_indices`. Returns `None` for any other representation.
#[allow(
    clippy::too_many_arguments,
    reason = "Mirrors the reference compiler's explicit inputs"
)]
pub fn compile_mode<R: Real>(
    port: &Value,
    mesh: &PortMesh<'_>,
    cb: &[R],
    g: &[R],
    ca: &[R],
    dt: f64,
    skin_indices: &[usize],
    local_indices: &[usize],
) -> Result<Option<PortMode>> {
    let representation = match port.get("representation") {
        None => super::LEGACY,
        Some(value) => value.as_str().unwrap_or(""),
    };
    let single_trace = representation == SINGLE_TRACE;
    if representation != UNIFORM_E && !single_trace {
        return Ok(None);
    }
    mesh.validate()?;
    if cb.len() != mesh.ne() || ca.len() != mesh.ne() {
        return fail(
            Error::Shape,
            "Uniform electric port coefficients do not match the mesh",
        );
    }
    let line = match line_of(port) {
        Some(line) if line.iter().flatten().all(|x| x.is_finite()) => line,
        _ => {
            return fail(
                Error::Shape,
                "Uniform electric port requires two finite three-dimensional endpoints",
            );
        }
    };
    let difference: [f64; 3] = core::array::from_fn(|a| line[1][a] - line[0][a]);
    let varying: Vec<usize> = (0..3).filter(|&a| difference[a] != 0.).collect();
    if varying.len() != 1 {
        return fail(
            Error::InvalidGrid,
            "Uniform electric port requires exactly one integration axis",
        );
    }
    let axis = varying[0];
    let length = difference[axis].abs();
    let sign = difference[axis].signum();
    let ids = mesh.port_indices;
    let mut sorted = ids.to_vec();
    sorted.sort_unstable();
    if ids.is_empty() || sorted.windows(2).any(|w| w[0] == w[1]) {
        return fail(
            Error::DuplicateIndex,
            "Uniform electric port requires unique nonempty source edges",
        );
    }
    if ids.iter().any(|&i| i >= mesh.ne() || mesh.pec[i] != 0) {
        return fail(
            Error::InvalidIndex,
            "Uniform electric port indices must be unconstrained electric edges",
        );
    }
    if ids.iter().any(|i| skin_indices.contains(i)) {
        return fail(
            Error::Overlap,
            "Uniform electric driven roster overlaps installed copper surface states",
        );
    }
    if ids.iter().any(|i| local_indices.contains(i)) {
        return fail(
            Error::Overlap,
            "Uniform electric driven roster overlaps executed local implicit or reduced states",
        );
    }
    if ids.iter().any(|&i| mesh.copper_loss[i] != 0.) {
        return fail(
            Error::Overlap,
            "Uniform electric driven roster overlaps finite volume copper loss",
        );
    }
    let bounds = match super::number_array::<6>(port.get("sheet_bounds_m")) {
        Some(b) => b,
        None => {
            return fail(
                Error::Shape,
                "Uniform electric port requires six sheet_bounds_m",
            );
        }
    };
    let tolerance_m = 1e-12;
    let degenerate: Vec<usize> = (0..3)
        .filter(|&q| bounds[2 * q] == bounds[2 * q + 1])
        .collect();
    if degenerate.len() != 1 || degenerate[0] == axis {
        return fail(
            Error::InvalidGrid,
            "Uniform electric port requires one degenerate sheet-normal bound",
        );
    }
    let normal = degenerate[0];
    let width = 3 - axis - normal;
    let line_min = line[0][axis].min(line[1][axis]);
    let line_max = line[0][axis].max(line[1][axis]);
    if (bounds[2 * axis] - line_min).abs() > tolerance_m
        || (bounds[2 * axis + 1] - line_max).abs() > tolerance_m
    {
        return fail(
            Error::InvalidGrid,
            "Uniform electric sheet axis bounds must match the integration-line endpoints",
        );
    }
    if (line[0][normal] - bounds[2 * normal]).abs() > tolerance_m
        || !(bounds[2 * width] - tolerance_m <= line[0][width]
            && line[0][width] <= bounds[2 * width + 1] + tolerance_m)
    {
        return fail(
            Error::InvalidGrid,
            "Uniform electric integration line must be on its declared sheet",
        );
    }
    let inside =
        |q: usize, x: f64| bounds[2 * q] - tolerance_m <= x && x <= bounds[2 * q + 1] + tolerance_m;
    let nodes: [Vec<usize>; 3] = core::array::from_fn(|q| {
        (0..mesh.axes[q].len())
            .filter(|&i| inside(q, mesh.axes[q][i]))
            .collect()
    });
    if nodes[normal].len() != 1 || nodes[width].len() < 2 {
        return fail(
            Error::InvalidGrid,
            "Uniform electric sheet requires exact normal and width grid nodes",
        );
    }
    // Insertion-ordered transverse lines, as the reference dictionary.
    let mut lines: Vec<([usize; 2], Vec<usize>)> = Vec::new();
    let others: Vec<usize> = (0..3).filter(|&q| q != axis).collect();
    for &index in ids {
        let (component, coords) = electric_nodes(&mesh.layout, index);
        if component != axis {
            return fail(
                Error::InvalidGrid,
                "Uniform electric port index has the wrong electric component",
            );
        }
        if (0..3).any(|q| !inside(q, mesh.axes[q][coords[q]])) {
            return fail(
                Error::InvalidGrid,
                "Uniform electric port edge is outside the declared sheet",
            );
        }
        let key = [coords[others[0]], coords[others[1]]];
        match lines.iter_mut().find(|(k, _)| *k == key) {
            Some((_, spans)) => spans.push(coords[axis]),
            None => lines.push((key, vec![coords[axis]])),
        }
    }
    let mut expected: Vec<[usize; 2]> = nodes[width]
        .iter()
        .map(|&transverse| {
            let mut coords = [0; 3];
            coords[normal] = nodes[normal][0];
            coords[width] = transverse;
            [coords[others[0]], coords[others[1]]]
        })
        .collect();
    expected.sort_unstable();
    let mut actual: Vec<[usize; 2]> = lines.iter().map(|(k, _)| *k).collect();
    actual.sort_unstable();
    if actual != expected {
        return fail(
            Error::InvalidGrid,
            "Uniform electric port is missing complete parallel lines in the sheet footprint",
        );
    }
    let axis_nodes = mesh.axes[axis];
    for (_, spans) in &lines {
        let mut spans = spans.clone();
        spans.sort_unstable();
        let span_widths: Vec<f64> = spans
            .iter()
            .map(|&s| axis_nodes[s + 1] - axis_nodes[s])
            .collect();
        if spans.windows(2).any(|w| w[1] != w[0] + 1)
            || (axis_nodes[spans[0]] - line_min).abs() > tolerance_m
            || (axis_nodes[spans[spans.len() - 1] + 1] - line_max).abs() > tolerance_m
            || (pairwise_sum(&span_widths) - length).abs() > tolerance_m
        {
            return fail(
                Error::InvalidGrid,
                "Every uniform electric port line must span the complete gap exactly once",
            );
        }
    }
    let mass: Vec<f64> = ids.iter().map(|&i| mesh.mass[i]).collect();
    let step: Vec<f64> = ids.iter().map(|&i| cb[i].to_f64()).collect();
    if mass.iter().any(|m| !m.is_finite() || *m <= 0.)
        || step.iter().any(|s| !s.is_finite() || *s <= 0.)
    {
        return fail(
            Error::InvalidCoefficient,
            "Uniform electric port requires finite positive electric mass and step coefficients",
        );
    }
    if !dt.is_finite()
        || dt <= 0.
        || ids
            .iter()
            .zip(&step)
            .any(|(&i, &s)| !crank_nicolson_close(s, ca[i].to_f64(), dt, R::EPSILON))
    {
        return fail(
            Error::InvalidCoefficient,
            "Uniform electric port requires Crank-Nicolson ca/cb conduction coefficients",
        );
    }
    let u: Vec<f64> = mass.iter().map(|m| sign * m.sqrt() / length).collect();
    // `g` is read only here, as the reference's np.dot(g, u) is.
    if g.len() != ids.len() {
        return fail(
            Error::Shape,
            "Uniform electric port voltage functional does not match its source edges",
        );
    }
    let g64: Vec<f64> = g.iter().map(|x| x.to_f64()).collect();
    // np.dot is a BLAS reduction; this sequential sum agrees to rounding.
    let normalization = sequential_dot(&g64, &u);
    let normalization_tolerance = if R::EPSILON > f64::EPSILON {
        2e-6
    } else {
        2e-12
    };
    if (normalization - 1.).abs() > normalization_tolerance {
        return fail(
            Error::InvalidCoefficient,
            "Uniform electric port voltage functional does not integrate its physical mode to one",
        );
    }
    let ratio: Vec<f64> = u.iter().zip(&step).map(|(x, s)| x / s).collect();
    let metric = sequential_dot(&u, &ratio);
    if !metric.is_finite() || metric <= 0. {
        return fail(
            Error::InvalidCoefficient,
            "Uniform electric port metric must be finite and positive",
        );
    }
    let mut zero = Vec::new();
    if single_trace {
        let along_nodes = &nodes[axis];
        let width_nodes = &nodes[width];
        let interior = if along_nodes.len() >= 2 {
            &along_nodes[1..along_nodes.len() - 1]
        } else {
            &along_nodes[..0]
        };
        for &along in interior {
            for &transverse in &width_nodes[..width_nodes.len() - 1] {
                let mut coords = [0i32; 3];
                coords[axis] = along as i32;
                coords[width] = transverse as i32;
                coords[normal] = nodes[normal][0] as i32;
                let index = mesh.layout.electric_index(width, coords).ok_or_else(|| {
                    super::PortError::new(Error::InvalidIndex, "invalid entry in coordinates array")
                })?;
                zero.push(index);
            }
        }
        if zero.iter().any(|&i| mesh.pec[i] != 0 || ids.contains(&i)) {
            return fail(
                Error::Overlap,
                "Modal zero-transverse roster overlaps physical PEC or driven edges",
            );
        }
        if zero.iter().any(|i| skin_indices.contains(i)) {
            return fail(
                Error::Overlap,
                "Modal zero-transverse roster overlaps installed copper surface states",
            );
        }
        if zero.iter().any(|i| local_indices.contains(i)) {
            return fail(
                Error::Overlap,
                "Modal zero-transverse roster overlaps local implicit or reduced states",
            );
        }
        if zero.iter().any(|&i| mesh.copper_loss[i] != 0.) {
            return fail(
                Error::Overlap,
                "Modal zero-transverse roster overlaps finite volume copper loss",
            );
        }
        if zero.iter().any(|&i| {
            let s = cb[i].to_f64();
            let a = ca[i].to_f64();
            !s.is_finite()
                || s <= 0.
                || !a.is_finite()
                || !crank_nicolson_close(s, a, dt, R::EPSILON)
        }) {
            return fail(
                Error::InvalidCoefficient,
                "Modal zero-transverse roster requires finite dielectric Crank-Nicolson coefficients",
            );
        }
    }
    let mut copper_max = 0f64;
    for &i in &zero {
        let x = mesh.copper_loss[i];
        if x.is_nan() || copper_max.is_nan() {
            copper_max = f64::NAN;
        } else if x > copper_max {
            copper_max = x;
        }
    }
    let mut residual = f64::NEG_INFINITY;
    for (&i, &s) in ids.iter().zip(&step) {
        let r = (s - dt * (1. + ca[i].to_f64()) / 2.).abs();
        residual = if r.is_nan() || residual.is_nan() {
            f64::NAN
        } else {
            residual.max(r)
        };
    }
    Ok(Some(PortMode {
        single_trace,
        u,
        metric,
        axis,
        length_m: length,
        sign,
        normal_axis: normal,
        transverse_axis: width,
        zero_indices: zero,
        zero_transverse_copper_loss_rate_max_per_s: copper_max,
        voltage_functional_normalization: normalization,
        complete_parallel_lines: lines.len(),
        cn_coefficient_max_absolute_residual_s: residual,
    }))
}
