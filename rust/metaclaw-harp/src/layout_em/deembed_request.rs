//! Request binding of the optional `deembed` block to the layout input and result (CIR-004).
//!
//! A layout input may carry a top-level `deembed` object. It lists every layout port once, in
//! port order, with the direction and distance its reference plane moves along the feed trace,
//! the feed rectangle the plane must stay on and the caller-stated uniform feed line:
//!
//! ```json
//! {"schema": "metaclaw.layout-em-deembed/1",
//!  "passivity_tolerance": 0.001,
//!  "ports": [{"id": "P1", "toward": "+x", "shift_mm": 1.0,
//!             "feed_bounds_mm": [0.0, 4.0, -0.5, 0.5],
//!             "line": {"z0_ohms": 50.0, "eps_eff": 1.87, "loss_db_per_m": 0.0}}]}
//! ```
//!
//! [`plan`] refuses a bad block before any propagation. [`Plan::apply`] removes the feed lines
//! from the solved gap-port matrices. The dataset keeps `s` at the gap ports unchanged and gains
//! a `deembed` block: `status` is `applied` with the de-embedded `s`, or `refused` with the
//! reason and no de-embedded matrix (non-passive solved matrix, or a matrix left non-passive
//! after removal). A request without the block is not touched by this module.
use super::deembed::{self, C64, FeedLine, LayoutPort, Matrix, ReferencePlane, Toward};
use super::*;
use crate::observe::Complex64;
use serde_json::json;

pub(super) const KEY: &str = "deembed";
const METHOD: &str = "analytic uniform feed-line fixture removal";
pub(super) const LIMITATION: &str = "Reference planes are moved by removing caller-stated uniform feed lines (fixture model, not TRL or multiline calibration); gap-source parasitics remain, and s stays at the drawn gap ports.";

/// An admitted de-embedding request, bound to the layout ports.
pub(super) struct Plan {
    ports: Vec<LayoutPort>,
    planes: Vec<ReferencePlane>,
    passivity_tolerance: f64,
}

fn finite(value: &Value, port: &str, name: &str) -> Result<f64> {
    value
        .as_f64()
        .filter(|x| x.is_finite())
        .ok_or_else(|| format!("Port {port}: de-embedding {name} must be a finite number"))
}

fn toward(value: &Value, port: &str) -> Result<(Toward, &'static str)> {
    match value.as_str() {
        Some("+x") => Ok((Toward::PlusX, "x")),
        Some("-x") => Ok((Toward::MinusX, "x")),
        Some("+y") => Ok((Toward::PlusY, "y")),
        Some("-y") => Ok((Toward::MinusY, "y")),
        _ => Err(format!(
            "Port {port}: de-embedding toward must be +x, -x, +y or -y"
        )),
    }
}

fn toward_name(direction: Toward) -> &'static str {
    match direction {
        Toward::PlusX => "+x",
        Toward::MinusX => "-x",
        Toward::PlusY => "+y",
        Toward::MinusY => "-y",
    }
}

fn ring(value: &Value) -> Result<Vec<[f64; 2]>> {
    value
        .as_array()
        .ok_or("Polygon ring required")?
        .iter()
        .map(numbers)
        .collect()
}

/// Whether an orthogonal ring edge passes through the open interior of `r`. An edge that is not
/// axis-aligned counts as crossing, so artwork this check cannot decide is refused.
fn crosses(ring: &[[f64; 2]], r: [f64; 4]) -> bool {
    let t = deembed::GEOMETRY_TOLERANCE_MM;
    ring.iter()
        .zip(ring.iter().cycle().skip(1))
        .take(ring.len())
        .any(|(a, b)| {
            let axis = if a[0] == b[0] {
                0
            } else if a[1] == b[1] {
                1
            } else {
                return true;
            };
            let along = 1 - axis;
            let lo = a[along].min(b[along]).max(r[2 * along]);
            let hi = a[along].max(b[along]).min(r[2 * along + 1]);
            a[axis] > r[2 * axis] + t && a[axis] < r[2 * axis + 1] - t && lo + t < hi
        })
}

/// The feed rectangle must be metal of the port's own signal polygon: inside its outer ring,
/// outside every hole, with no polygon edge through it.
fn on_metal(input: &Value, port: &Value, r: [f64; 4]) -> Result<()> {
    let id = port["id"].as_str().unwrap_or_default();
    let stack = input["schema"] == STACK_INPUT_SCHEMA;
    let mut owners = input["polygons"]
        .as_array()
        .ok_or("Layout polygons are required for de-embedding")?
        .iter()
        .filter(|p| p["id"] == port["polygon_id"] && (!stack || p["layer_id"] == port["layer_id"]));
    let (Some(polygon), None) = (owners.next(), owners.next()) else {
        return Err(format!(
            "Port {id}: its signal polygon is missing or listed twice"
        ));
    };
    let outer = ring(&polygon["points_mm"])?;
    let holes = match polygon.get("holes_mm") {
        None => Vec::new(),
        Some(holes) => holes
            .as_array()
            .ok_or("Polygon holes must be an array")?
            .iter()
            .map(ring)
            .collect::<Result<Vec<_>>>()?,
    };
    let centre = [(r[0] + r[1]) / 2., (r[2] + r[3]) / 2.];
    if !geometry::inside(centre, &outer)
        || holes.iter().any(|hole| geometry::inside(centre, hole))
        || std::iter::once(&outer)
            .chain(&holes)
            .any(|ring| crosses(ring, r))
    {
        return Err(format!(
            "Port {id}: feed_bounds_mm is not wholly on the port's signal polygon metal"
        ));
    }
    Ok(())
}

/// Reads and admits the optional `deembed` block; `None` when the input has none.
pub(super) fn plan(input: &Value) -> Result<Option<Plan>> {
    let Some(spec) = input.get(KEY) else {
        return Ok(None);
    };
    let mut keys = vec!["schema", "ports"];
    if spec.get("passivity_tolerance").is_some() {
        keys.push("passivity_tolerance");
    }
    object(spec, &keys).map_err(|_| "Unknown or missing de-embedding field")?;
    if spec["schema"] != deembed::SCHEMA {
        return Err(format!("De-embedding schema must be {}", deembed::SCHEMA));
    }
    if base_mesh_only(input)? || input["settings"].get("excitation_ports").is_some() {
        return Err(
            "De-embedding needs the full three-mesh S matrix; it is not available with base_mesh_only or excitation_ports."
                .into(),
        );
    }
    let source_ports = input["ports"]
        .as_array()
        .ok_or("Layout ports are required for de-embedding")?;
    if source_ports.iter().any(|p| p.get("line_mode").is_some()) {
        return Err(
            "De-embedding does not support line-mode ports; their references are complex.".into(),
        );
    }
    let rows = spec["ports"]
        .as_array()
        .filter(|rows| rows.len() == source_ports.len())
        .ok_or("De-embedding lists every layout port exactly once, in port order")?;
    let passivity_tolerance = match spec.get("passivity_tolerance") {
        None => solve::passivity_limit(input)? - 1.,
        Some(value) => number(value, 0., 0.01)
            .map_err(|_| "De-embedding passivity_tolerance must be finite and in [0, 0.01]")?,
    };
    let mut ports = Vec::with_capacity(rows.len());
    for (row, port) in rows.iter().zip(source_ports) {
        let id = port["id"]
            .as_str()
            .filter(|id| row.get("id").and_then(Value::as_str) == Some(*id))
            .ok_or("De-embedding lists every layout port exactly once, in port order")?;
        object(
            row,
            &["id", "toward", "shift_mm", "feed_bounds_mm", "line"],
        )
        .map_err(|_| format!("Port {id}: unknown or missing de-embedding field"))?;
        let (direction, axis) = toward(&row["toward"], id)?;
        if port["axis"] != axis {
            return Err(format!(
                "Port {id}: the reference plane moves along the port axis only"
            ));
        }
        let line = &row["line"];
        object(line, &["z0_ohms", "eps_eff", "loss_db_per_m"])
            .map_err(|_| format!("Port {id}: unknown or missing feed line field"))?;
        let bounds = row["feed_bounds_mm"]
            .as_array()
            .filter(|values| values.len() == 4)
            .ok_or_else(|| format!("Port {id}: feed_bounds_mm must be [xmin, xmax, ymin, ymax]"))?;
        let mut feed_bounds_mm = [0.; 4];
        for (out, value) in feed_bounds_mm.iter_mut().zip(bounds) {
            *out = finite(value, id, "feed_bounds_mm")?;
        }
        ports.push(LayoutPort {
            id: id.to_string(),
            position_mm: numbers(&port["at_mm"])?,
            toward: direction,
            feed_bounds_mm,
            shift_mm: finite(&row["shift_mm"], id, "shift_mm")?,
            line: FeedLine {
                z0_ohms: finite(&line["z0_ohms"], id, "z0_ohms")?,
                eps_eff: finite(&line["eps_eff"], id, "eps_eff")?,
                loss_db_per_m: finite(&line["loss_db_per_m"], id, "loss_db_per_m")?,
            },
            reference_ohms: board::reference_ohms(port)?,
        });
    }
    let planes = deembed::reference_planes(&ports)?;
    for (layout_port, port) in ports.iter().zip(source_ports) {
        on_metal(input, port, layout_port.feed_bounds_mm)?;
    }
    Ok(Some(Plan {
        ports,
        planes,
        passivity_tolerance,
    }))
}

fn matrix_json(s: &[Matrix]) -> Value {
    json!(
        s.iter()
            .map(|m| m
                .iter()
                .map(|row| row
                    .iter()
                    .map(|z| json!({"re":z.re,"im":z.im}))
                    .collect::<Vec<_>>())
                .collect::<Vec<_>>())
            .collect::<Vec<_>>()
    )
}

impl Plan {
    /// The dataset `deembed` block for the solved gap-port matrices `s`, one per frequency.
    /// Never an error: a refused removal is recorded with its reason and no matrix.
    pub(super) fn apply(&self, frequencies_hz: &[f64], s: &[Vec<Vec<Complex64>>]) -> Value {
        let measured: Vec<Matrix> = s
            .iter()
            .map(|m| {
                m.iter()
                    .map(|row| row.iter().map(|z| C64::new(z.re, z.im)).collect())
                    .collect()
            })
            .collect();
        let planes: Vec<Value> = self
            .ports
            .iter()
            .zip(&self.planes)
            .map(|(port, plane)| {
                json!({"port":plane.port,"gap_position_mm":port.position_mm,
                    "position_mm":plane.position_mm,"toward":toward_name(port.toward),
                    "shift_mm":port.shift_mm,"feed_bounds_mm":port.feed_bounds_mm,
                    "line":{"z0_ohms":plane.line.z0_ohms,"eps_eff":plane.line.eps_eff,
                        "loss_db_per_m":plane.line.loss_db_per_m},
                    "reference_ohms":plane.reference_ohms})
            })
            .collect();
        let mut block = json!({"schema":deembed::SCHEMA,"method":METHOD,"raw_s":"s",
            "passivity_tolerance":self.passivity_tolerance,"reference_planes":planes});
        match deembed::deembed(
            &self.planes,
            frequencies_hz,
            &measured,
            self.passivity_tolerance,
        ) {
            Ok(result) => {
                let largest = result.sigma_deembedded.iter().copied().fold(0., f64::max);
                block["status"] = json!("applied");
                block["s"] = matrix_json(&result.s);
                block["max_singular_value_raw"] = json!(result.sigma_measured);
                block["max_singular_value"] = json!(result.sigma_deembedded);
                block["passivity"] = json!({"max_singular_value":largest,
                    "limit":1. + self.passivity_tolerance,"passed":true});
            }
            Err(error) => {
                block["status"] = json!("refused");
                block["error"] = json!(error);
            }
        }
        block
    }
}

#[cfg(test)]
mod tests;
