//! HARP antenna cases on the harmonic operator route (Python
//! `harp_axis_specs`, `HarpHarmonicProblem`).
//!
//! Wiring: the discrete-time harmonic operator is assembled by the HARP
//! harmonic executor (Python `copper_edit_operator.assemble_operator` on
//! `pec_toggle_bank.operator_context(case, frequency)`), which is being ported
//! into `crate::copper_edit`; the distributed_edges port plan comes from
//! `crate::port_models`. Implement [`HarmonicOperatorAssembler`] on that
//! executor: it receives the regenerated case (`HarpHarmonicProblem::case_for`)
//! and returns the reduced operator, its lift, the compiled mesh facts and the
//! port functionals. This module only maps that operator onto a [`System`].
use serde_json::{Map, Value};

use super::axis::{AxisRule, AxisSpec, axis_spec, py_repr};
use super::driver::AdaptiveProblem;
use super::indicator::System;
use super::marking::mesh_work;
use super::numeric::{C64, argmin_distance, ptp, unique};
use super::prolongation::MeshFacts;
use super::sparse::Csr;
use super::{Result, error};
use crate::cpml_admission::{CpmlCase, face_cpml_layers};

/// Thevenin source resistance of the HARP one-port (Python
/// `copper_edit_operator.SOURCE_RESISTANCE_OHM`).
pub const SOURCE_RESISTANCE_OHM: f64 = 50.;

const POINT_KEYS: [&str; 2] = ["integration_line_m", "terminal_path_m"];

fn number(value: &Value) -> Result<f64> {
    match value {
        Value::Number(n) => n
            .as_f64()
            .ok_or_else(|| error("geometry coordinate is not a finite float")),
        Value::Bool(b) => Ok(f64::from(u8::from(*b))),
        _ => Err(error(format!(
            "geometry coordinate {value} is not a number"
        ))),
    }
}

fn is_point_pair(value: &Value) -> bool {
    value.as_array().is_some_and(|rows| {
        rows.len() == 2
            && rows.iter().all(|row| {
                row.as_array()
                    .is_some_and(|r| r.len() == 3 && r.iter().all(|x| !x.is_array()))
            })
    })
}

/// Every declared box bound (`*bounds_m` with six values) and port line
/// coordinate, per axis; `mesh` and `axes_m` subtrees are skipped.
pub fn geometry_coordinates(node: &Value, out: &mut [Vec<f64>; 3]) -> Result<()> {
    match node {
        Value::Object(map) => {
            for (key, value) in map {
                if key == "mesh" || key == "axes_m" {
                    continue;
                }
                if key.ends_with("bounds_m") && value.as_array().is_some_and(|v| v.len() == 6) {
                    let v = value.as_array().expect("checked array");
                    for a in 0..3 {
                        out[a].push(number(&v[2 * a])?);
                        out[a].push(number(&v[2 * a + 1])?);
                    }
                } else if POINT_KEYS.contains(&key.as_str()) && is_point_pair(value) {
                    for point in value.as_array().expect("checked array") {
                        let point = point.as_array().expect("checked point");
                        for a in 0..3 {
                            out[a].push(number(&point[a])?);
                        }
                    }
                } else {
                    geometry_coordinates(value, out)?;
                }
            }
        }
        Value::Array(items) => {
            for value in items {
                geometry_coordinates(value, out)?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn float_list(value: &Value, what: &str) -> Result<Vec<f64>> {
    value
        .as_array()
        .ok_or_else(|| error(format!("{what} must be a list")))?
        .iter()
        .map(|v| {
            v.as_f64()
                .ok_or_else(|| error(format!("{what} must hold numbers")))
        })
        .collect()
}

fn case_axes(case: &Value) -> Result<[Vec<f64>; 3]> {
    let axes = &case["scene"]["mesh"]["axes_m"];
    let mut out: [Vec<f64>; 3] = Default::default();
    for (a, key) in ["x", "y", "z"].iter().enumerate() {
        out[a] = float_list(&axes[*key], "scene.mesh.axes_m")?;
    }
    Ok(out)
}

/// Anchors and rules from a compiled HARP antenna case.
///
/// Every declared box bound, port sheet bound and port line coordinate is an
/// anchor and must already be a node of the case mesh. CPML layers are frozen
/// cells. The anchor interval spanned by the first port's integration line
/// gets `port_gap_rule` (odd uniform cells keep the current plane mid-gap).
pub fn harp_axis_specs(
    case: &Value,
    port_gap_rule: AxisRule,
    extra_anchors: [&[f64]; 3],
) -> Result<[AxisSpec; 3]> {
    let axes = case_axes(case)?;
    let scene = &case["scene"];
    let mut coordinates: [Vec<f64>; 3] = Default::default();
    geometry_coordinates(scene, &mut coordinates)?;
    let line: Option<[[f64; 3]; 2]> = match scene.get("ports").and_then(Value::as_array) {
        Some(ports) if !ports.is_empty() => match ports[0].get("integration_line_m") {
            Some(value) => {
                let rows = value
                    .as_array()
                    .filter(|r| r.len() == 2)
                    .ok_or_else(|| error("integration_line_m must hold two points"))?;
                let mut line = [[0.; 3]; 2];
                for (p, row) in rows.iter().enumerate() {
                    let row = float_list(row, "integration_line_m")?;
                    if row.len() != 3 {
                        return Err(error("integration_line_m must hold two points"));
                    }
                    line[p].copy_from_slice(&row);
                }
                Some(line)
            }
            None => None,
        },
        _ => None,
    };
    let layers = face_cpml_layers(&CpmlCase::from_case(case).map_err(error)?).map_err(error)?;
    let mut specs = Vec::with_capacity(3);
    for (a, (nodes, [left, right])) in axes.iter().zip(layers).enumerate() {
        let n = nodes.len();
        if n < 2 || left >= n || right >= n {
            return Err(error("CPML layers must fit inside the case axis"));
        }
        let (first, last) = (nodes[0], nodes[n - 1]);
        let mut values: Vec<f64> = coordinates[a]
            .iter()
            .chain(extra_anchors[a])
            .copied()
            .filter(|&v| first <= v && v <= last)
            .collect();
        values.extend_from_slice(&nodes[..=left]);
        values.extend_from_slice(&nodes[n - 1 - right..]);
        let tolerance = 1e-9 * ptp(nodes);
        let mut snapped = Vec::new();
        for value in unique(values) {
            let k = argmin_distance(nodes, value);
            if (nodes[k] - value).abs() > tolerance {
                return Err(error(format!(
                    "axis {}: geometry coordinate {} is not a mesh node",
                    ["x", "y", "z"][a],
                    py_repr(value)
                )));
            }
            snapped.push(nodes[k]);
        }
        let anchors = unique(snapped);
        let mut rules = vec![AxisRule::Graded; anchors.len().saturating_sub(1)];
        for k in 0..rules.len() {
            if anchors[k + 1] <= nodes[left] + tolerance
                || anchors[k] >= nodes[n - 1 - right] - tolerance
            {
                rules[k] = AxisRule::Frozen;
            }
        }
        if let Some(line) = line
            && (line[1][a] - line[0][a]).abs() > tolerance
        {
            let (lo, hi) = if line[0][a] <= line[1][a] {
                (line[0][a], line[1][a])
            } else {
                (line[1][a], line[0][a])
            };
            for k in 0..rules.len() {
                if anchors[k] >= lo - tolerance && anchors[k + 1] <= hi + tolerance {
                    rules[k] = port_gap_rule;
                }
            }
        }
        specs.push(axis_spec(nodes, &anchors, Some(&rules))?);
    }
    Ok(specs.try_into().expect("three axis specs"))
}

/// Port functionals of an assembled harmonic operator.
#[derive(Clone, Debug)]
pub enum HarmonicPort {
    /// Legacy/modal lumped port: reduced port vector; the goal is the
    /// midpoint voltage `cosine * projected_g . x` (`V + 50 I = 1 V`).
    Lumped { projected_g: Vec<f64> },
    /// distributed_edges port: reduced centre-line voltage and dual H-loop
    /// current functionals; the goal is the ratio `V/(V + 50 I)`.
    Distributed {
        voltage: Vec<f64>,
        current: Vec<C64>,
    },
}

/// Reduced discrete-time harmonic operator (Python `DiscreteOperator`
/// fields the estimator reads).
#[derive(Clone, Debug)]
pub struct HarmonicOperator {
    pub matrix: Csr<C64>,
    pub rhs: Vec<C64>,
    pub cosine: f64,
    pub lift: Csr<f64>,
    pub mesh: MeshFacts,
    pub port: HarmonicPort,
}

/// Harmonic operator assembly of a HARP case at one frequency (Python
/// `assemble_operator(operator_context(case, frequency))`).
pub trait HarmonicOperatorAssembler {
    fn assemble(&self, case: &Value, frequency: f64) -> Result<HarmonicOperator>;
}

/// Time-step policy of regenerated meshes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DtPolicy {
    /// Keep the declared dt on every mesh, so S changes are spatial only.
    Case,
    /// Scale dt with each mesh's CFL limit at the declared Courant fraction.
    Cfl,
}

/// HARP discrete-time harmonic operator (S11 goal) on regenerated axes.
///
/// Both port kinds give `S11 = 2 J - 1`.
pub struct HarpHarmonicProblem<A> {
    pub case: Value,
    pub frequencies: Vec<f64>,
    pub dt_policy: DtPolicy,
    pub courant: f64,
    pub assembler: A,
}

impl<A: HarmonicOperatorAssembler> HarpHarmonicProblem<A> {
    pub fn new(
        case: Value,
        frequencies: &[f64],
        dt_policy: DtPolicy,
        assembler: A,
    ) -> Result<Self> {
        let axes = case_axes(&case)?;
        let dt = case["resource"]["dt_seconds"]
            .as_f64()
            .ok_or_else(|| error("case resource.dt_seconds must be a number"))?;
        let courant = dt * mesh_work(&axes).steps_per_second;
        Ok(Self {
            case,
            frequencies: frequencies.to_vec(),
            dt_policy,
            courant,
            assembler,
        })
    }

    /// The declared case with these axes (and, for [`DtPolicy::Cfl`], a dt at
    /// the declared Courant fraction).
    pub fn case_for(&self, axes: &[Vec<f64>; 3]) -> Result<Value> {
        let mut case = self.case.clone();
        let mut map = Map::new();
        for (key, axis) in ["x", "y", "z"].iter().zip(axes) {
            map.insert(
                (*key).to_owned(),
                Value::Array(axis.iter().map(|&v| Value::from(v)).collect()),
            );
        }
        let mesh = case
            .pointer_mut("/scene/mesh")
            .and_then(Value::as_object_mut)
            .ok_or_else(|| error("case scene.mesh must be an object"))?;
        mesh.insert("axes_m".to_owned(), Value::Object(map));
        if self.dt_policy == DtPolicy::Cfl {
            let dt = self.courant / mesh_work(axes).steps_per_second;
            let resource = case
                .get_mut("resource")
                .and_then(Value::as_object_mut)
                .ok_or_else(|| error("case resource must be an object"))?;
            resource.insert("dt_seconds".to_owned(), Value::from(dt));
        }
        Ok(case)
    }
}

impl<A: HarmonicOperatorAssembler> AdaptiveProblem for HarpHarmonicProblem<A> {
    fn frequencies(&self) -> &[f64] {
        &self.frequencies
    }

    fn assemble(&self, axes: &[Vec<f64>; 3], frequency: f64) -> Result<System> {
        let op = self.assembler.assemble(&self.case_for(axes)?, frequency)?;
        let mut system = match op.port {
            HarmonicPort::Lumped { projected_g } => {
                let functional = projected_g
                    .iter()
                    .map(|g| C64::new(op.cosine * g, 0.))
                    .collect();
                System::new(op.matrix, op.rhs, functional, op.lift, op.mesh)
            }
            HarmonicPort::Distributed { voltage, current } => {
                if voltage.len() != current.len() {
                    return Err(error("distributed port functionals disagree in length"));
                }
                let denominator = voltage
                    .iter()
                    .zip(&current)
                    .map(|(v, i)| {
                        C64::new(
                            v + SOURCE_RESISTANCE_OHM * i.re,
                            SOURCE_RESISTANCE_OHM * i.im,
                        )
                    })
                    .collect();
                let functional = voltage.iter().map(|v| C64::new(*v, 0.)).collect();
                let mut system = System::new(op.matrix, op.rhs, functional, op.lift, op.mesh);
                system.denominator = Some(denominator);
                system
            }
        };
        system.s_scale = C64::new(2., 0.);
        system.s_offset = C64::new(-1., 0.);
        system.validate()?;
        Ok(system)
    }
}
