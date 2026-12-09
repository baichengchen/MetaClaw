//! Sparse, passive circuit terminals on the scene's existing Yee incidence.
//!
//! Geometry uses the same uniform-current profile as a lumped source port.
//! Capacitance is additive: the electric-field energy already present in the
//! gap is retained. No negative electric mass is introduced to cancel it.
use super::{Metal, Result, geometry};
use crate::{
    lumped::{Coefficients, Topology},
    physical::{MetricSampler, Solid},
};
use serde_json::{Value, json};
use std::collections::BTreeSet;

/// Immutable support and companion coefficients; circuit state lives in the
/// executor. `weights` are power-conjugate B/sqrt(mass), not raw edge lengths.
#[derive(Clone, Debug, PartialEq)]
pub struct PreparedElement {
    pub id: String,
    pub indices: Vec<usize>,
    pub weights: Vec<f64>,
    /// Installed time-coefficient response cb*weights, prepared once.
    pub response: Vec<f64>,
    pub beta: f64,
    pub inverse_denominator: f64,
    pub coefficients: Coefficients,
    /// Effective capacitance of the unmodified grid along this terminal mode.
    pub cell_capacitance_f: f64,
}

impl PreparedElement {
    /// Compile any admitted power-conjugate terminal without scene ownership.
    /// `cb` contains the installed time coefficients at `indices`, in the same
    /// order as `weights`; pass widened binary32 values for binary32 fields.
    /// Geometry, PEC, CPML and cross-element exclusions remain caller-owned
    /// and are checked again by the executor before allocation.
    pub fn from_pattern(
        id: impl Into<String>,
        indices: Vec<usize>,
        weights: Vec<f64>,
        coefficients: Coefficients,
        cb: &[f64],
    ) -> Result<Self> {
        let id = id.into();
        identifier(&Value::String(id.clone()))?;
        if indices.is_empty()
            || indices.len() != weights.len()
            || weights.len() != cb.len()
            || indices.iter().collect::<BTreeSet<_>>().len() != indices.len()
            || weights.iter().any(|w| !w.is_finite() || *w == 0.)
            || cb.iter().any(|c| !c.is_finite() || *c <= 0.)
        {
            return Err("Lumped element patterns require unique edges and finite matching weights and time coefficients.".into());
        }
        let response: Vec<_> = cb.iter().zip(&weights).map(|(c, b)| c * b).collect();
        let metric: f64 = weights.iter().map(|v| v * v).sum();
        if !metric.is_finite() || metric <= 0. {
            return Err("Lumped element electric metric must be finite and positive.".into());
        }
        let beta = weights.iter().zip(&response).map(|(b, r)| b * r).sum();
        let inverse_denominator = coefficients
            .inverse_denominator(beta)
            .map_err(str::to_owned)?;
        Ok(Self {
            id,
            indices,
            weights,
            response,
            beta,
            inverse_denominator,
            coefficients,
            cell_capacitance_f: 1. / metric,
        })
    }

    pub fn metadata(&self) -> Value {
        json!({"id":self.id,"edge_count":self.indices.len(),
            "cell_capacitance_f":self.cell_capacitance_f,
            "capacitance_convention":"added_to_grid_gap_capacitance",
            "voltage_current_clock":"electric_midpoint",
            "current_profile":"uniform_current_profile_v1"})
    }
}

pub(super) struct ElementGeometry {
    id: String,
    source: Vec<geometry::Edge>,
    weights: Vec<f64>,
    topology: Topology,
    r: Option<f64>,
    l: Option<f64>,
    c: Option<f64>,
}

#[derive(Default)]
pub(super) struct ResourceEstimate {
    pub host: usize,
    pub device: usize,
    pub storage: usize,
    pub edges: usize,
}

/// Conservative allocation/transport allowance. Host support includes both
/// retained geometry and prepared arrays; device arrays are resident for one
/// forward. JSON output allowance covers every independent forward.
pub(super) fn resource_estimate(
    elements: &[ElementGeometry],
    frequencies_per_forward: usize,
    forwards: usize,
) -> Result<ResourceEstimate> {
    if elements.is_empty() {
        return Ok(ResourceEstimate::default());
    }
    let fail = || "Lumped element resource estimate overflow.".to_owned();
    let count = elements.len();
    let edges = elements.iter().try_fold(0usize, |n, e| {
        n.checked_add(e.source.len()).ok_or_else(fail)
    })?;
    let nf = count
        .checked_mul(frequencies_per_forward)
        .ok_or_else(fail)?;
    let host = count
        .checked_mul(384)
        .and_then(|n| n.checked_add(edges.checked_mul(64)?))
        .and_then(|n| n.checked_add(nf.checked_mul(64)?))
        .ok_or_else(fail)?;
    let device = count
        .checked_mul(112)
        .and_then(|n| n.checked_add(edges.checked_mul(24)?))
        .and_then(|n| n.checked_add(nf.checked_mul(64)?))
        // Include the optional 16-byte rank-one port/element fused descriptor.
        .and_then(|n| n.checked_add(240))
        .ok_or_else(fail)?;
    let storage = nf
        .checked_mul(1024)
        .and_then(|n| n.checked_add(count.checked_mul(512)?))
        .and_then(|n| n.checked_mul(forwards))
        .ok_or_else(fail)?;
    Ok(ResourceEstimate {
        host,
        device,
        storage,
        edges,
    })
}

fn point(value: &Value) -> Result<[f64; 3]> {
    let a = value
        .as_array()
        .filter(|a| a.len() == 3)
        .ok_or("Lumped element endpoints must be three finite metre coordinates.")?;
    let mut out = [0.; 3];
    for i in 0..3 {
        out[i] = a[i]
            .as_f64()
            .filter(|v| v.is_finite() && v.abs() <= 100.)
            .ok_or("Lumped element endpoints must be three finite metre coordinates.")?;
    }
    Ok(out)
}

fn inside(point: [f64; 3], b: [f64; 6]) -> bool {
    (0..3).all(|a| b[2 * a] - 1e-12 <= point[a] && point[a] <= b[2 * a + 1] + 1e-12)
}

fn identifier(value: &Value) -> Result<String> {
    let id = value
        .as_str()
        .ok_or("Lumped element identifiers must be bounded strings.")?;
    if id.is_empty()
        || id.len() > 128
        || !id.as_bytes()[0].is_ascii_alphanumeric()
        || !id
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"_.:-".contains(&c))
    {
        return Err("Lumped element identifiers must be bounded strings.".into());
    }
    Ok(id.into())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn parse(
    scene: &Value,
    axes: &[Vec<f64>; 3],
    metals: &[Metal],
    finite: &[Solid],
    selected: &[String],
    layers: [[usize; 2]; 3],
    pmc_faces: [bool; 6],
    pec_faces: [bool; 6],
    port: &geometry::Incidence,
) -> Result<Vec<ElementGeometry>> {
    let Some(value) = scene.get("lumped_elements") else {
        return Ok(Vec::new());
    };
    let entries = value
        .as_array()
        .filter(|a| a.len() <= 1024)
        .ok_or("Lumped elements must be an array of at most 1024 entries.")?;
    let mut seen_ids = BTreeSet::new();
    let mut occupied: BTreeSet<_> = port.source.iter().copied().collect();
    let mut out = Vec::with_capacity(entries.len());
    let chosen = selected.iter().cloned().collect();
    let finite_named = finite
        .iter()
        .map(|v| (v.id.clone(), v.bounds))
        .collect::<Vec<_>>();
    for item in entries {
        let o = item
            .as_object()
            .ok_or("Each lumped element must be an object.")?;
        if o.keys().any(|k| {
            ![
                "id",
                "kind",
                "r_ohm",
                "l_h",
                "c_f",
                "from",
                "to",
                "sheet_bounds_m",
                "integration_line_m",
                "positive_conductor_ids",
                "negative_conductor_ids",
            ]
            .contains(&k.as_str())
        }) {
            return Err("Lumped element has an unsupported field.".into());
        }
        let id = identifier(&item["id"])?;
        if !seen_ids.insert(id.clone()) {
            return Err("Lumped element identifiers must be unique.".into());
        }
        let value = |key: &str| -> Result<Option<f64>> {
            item.get(key)
                .map(|v| {
                    v.as_f64()
                        .filter(|n| n.is_finite() && *n > 0.)
                        .ok_or_else(|| "Lumped element values must be finite and positive.".into())
                })
                .transpose()
        };
        let (r, l, c) = (value("r_ohm")?, value("l_h")?, value("c_f")?);
        let topology = match item["kind"].as_str() {
            Some("r") if r.is_some() && l.is_none() && c.is_none() => Topology::Series,
            Some("l") if r.is_none() && l.is_some() && c.is_none() => Topology::Series,
            Some("c") if r.is_none() && l.is_none() && c.is_some() => Topology::Series,
            Some("series_rlc") if r.is_some() || l.is_some() || c.is_some() => Topology::Series,
            Some("parallel_rlc") if r.is_some() || l.is_some() || c.is_some() => Topology::Parallel,
            _ => {
                return Err(
                    "Lumped element kind must match its positive R, L and C members.".into(),
                );
            }
        };
        let line = match (
            item.get("from"),
            item.get("to"),
            item.get("integration_line_m"),
        ) {
            (Some(a), Some(b), None) => [point(a)?, point(b)?],
            (None, None, Some(v)) => {
                let a = v
                    .as_array()
                    .filter(|a| a.len() == 2)
                    .ok_or("Lumped element integration line needs two endpoints.")?;
                [point(&a[0])?, point(&a[1])?]
            }
            _ => return Err("Lumped element needs either from/to or an integration line.".into()),
        };
        if (0..3).filter(|&a| line[0][a] != line[1][a]).count() != 1 {
            return Err("Lumped element integration line must be nonzero and axis aligned.".into());
        }
        let bounds = if let Some(v) = item.get("sheet_bounds_m") {
            let a = v
                .as_array()
                .filter(|a| a.len() == 6)
                .ok_or("Lumped element sheet bounds need six finite metre coordinates.")?;
            let mut b = [0.; 6];
            for i in 0..6 {
                b[i] = a[i]
                    .as_f64()
                    .filter(|n| n.is_finite() && n.abs() <= 100.)
                    .ok_or("Lumped element sheet bounds need six finite metre coordinates.")?;
            }
            if (0..3).any(|a| b[2 * a] > b[2 * a + 1]) || (0..3).all(|a| b[2 * a] != b[2 * a + 1]) {
                return Err("Lumped element support must be a sheet or edge segment.".into());
            }
            b
        } else {
            core::array::from_fn(|i| {
                if i % 2 == 0 {
                    line[0][i / 2].min(line[1][i / 2])
                } else {
                    line[0][i / 2].max(line[1][i / 2])
                }
            })
        };
        if !line.iter().all(|&p| inside(p, bounds)) {
            return Err("Lumped element integration line lies outside its support.".into());
        }
        let mut terminals: [Vec<String>; 2] = core::array::from_fn(|_| Vec::new());
        for side in 0..2 {
            let key = ["positive_conductor_ids", "negative_conductor_ids"][side];
            terminals[side] = if let Some(v) = item.get(key) {
                let ids = v
                    .as_array()
                    .filter(|a| !a.is_empty() && a.len() <= 4096)
                    .ok_or("Lumped element terminals need nonempty conductor identifiers.")?;
                ids.iter().map(identifier).collect::<Result<Vec<_>>>()?
            } else {
                metals
                    .iter()
                    .filter(|m| {
                        (m.fixed || selected.contains(&m.id)) && inside(line[side], m.bounds)
                    })
                    .map(|m| m.id.clone())
                    .chain(
                        finite
                            .iter()
                            .filter(|m| inside(line[side], m.bounds))
                            .map(|m| m.id.clone()),
                    )
                    .collect()
            };
            if terminals[side].is_empty()
                || terminals[side].iter().collect::<BTreeSet<_>>().len() != terminals[side].len()
                || !terminals[side].iter().all(|id| {
                    metals
                        .iter()
                        .any(|m| (m.fixed || selected.contains(&m.id)) && m.id == *id)
                        || finite.iter().any(|m| m.id == *id)
                })
                || !metals
                    .iter()
                    .map(|m| (&m.id, m.bounds))
                    .chain(finite.iter().map(|m| (&m.id, m.bounds)))
                    .any(|(id, b)| terminals[side].contains(id) && inside(line[side], b))
            {
                return Err(
                    "Lumped element endpoints must contact active terminal conductors.".into(),
                );
            }
        }
        if terminals[0].iter().any(|id| terminals[1].contains(id)) {
            return Err("Lumped element terminal conductors must be distinct.".into());
        }
        let incidence = geometry::lower(
            axes,
            metals,
            &chosen,
            bounds,
            line,
            terminals,
            layers,
            pmc_faces,
            pec_faces,
            &finite_named,
        )?;
        if incidence.source.iter().any(|e| !occupied.insert(*e)) {
            return Err("Lumped elements and ports must occupy disjoint Yee edges.".into());
        }
        out.push(ElementGeometry {
            id,
            source: incidence.source,
            weights: incidence.weights,
            topology,
            r,
            l,
            c,
        });
    }
    Ok(out)
}

pub(super) fn compile(
    geometry: &[ElementGeometry],
    sampler: &MetricSampler<'_>,
    dt: f64,
    skin: &[usize],
    fp32: bool,
) -> Result<Vec<PreparedElement>> {
    geometry
        .iter()
        .map(|element| {
            let mut indices = Vec::with_capacity(element.source.len());
            let mut weights = Vec::with_capacity(element.source.len());
            let mut coefficients_at_edges = Vec::with_capacity(element.source.len());
            for (edge, weight) in element.source.iter().zip(&element.weights) {
                let index = geometry::index(&sampler.layout(), *edge)?;
                let sample = sampler
                    .electric(index)
                    .ok_or("Lumped element edge is outside the grid.")?;
                if sample.pec || skin.contains(&index) || sample.copper_loss != 0. {
                    return Err("Lumped elements cannot occupy PEC or finite-copper edges.".into());
                }
                if !sample.mass.is_finite()
                    || sample.mass <= 0.
                    || !sample.loss.is_finite()
                    || sample.loss < 0.
                {
                    return Err(
                        "Lumped elements require positive electric mass and passive material loss."
                            .into(),
                    );
                }
                indices.push(index);
                let b = weight / sample.mass.sqrt();
                weights.push(b);
                let cb = dt / (1. + dt * sample.loss / 2.);
                coefficients_at_edges.push(if fp32 { f64::from(cb as f32) } else { cb });
            }
            let coefficients =
                Coefficients::new(element.topology, element.r, element.l, element.c, dt)
                    .map_err(str::to_owned)?;
            PreparedElement::from_pattern(
                element.id.clone(),
                indices,
                weights,
                coefficients,
                &coefficients_at_edges,
            )
        })
        .collect()
}
