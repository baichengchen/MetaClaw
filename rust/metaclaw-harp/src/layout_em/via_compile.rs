//! Opt-in via geometry admission. No new per-step solver state is installed.
use super::super::*;
use super::{
    via,
    via_calibrate::{self, Calibration},
    via_round::{self, Circle, LayerCuts, Rect},
};
use serde_json::json;
use std::collections::BTreeSet;

pub(crate) struct Model {
    pub side: f64,
    pub tolerance: f64,
    pub report: Option<Value>,
    pub round: Option<Round>,
}

pub(crate) struct Round {
    pub drill: f64,
    pub pads: Vec<(String, f64)>,
    pub antipads: Vec<(String, f64)>,
    pub pitch: Option<f64>,
    pub report: Value,
}

fn circles(spec: &Value, key: &str, id: &str, drill: f64) -> Result<Vec<(String, f64)>> {
    let Some(value) = spec.get(key) else {
        return Ok(Vec::new());
    };
    let rows = value
        .as_array()
        .filter(|a| a.len() <= 64)
        .ok_or("Via requires at most 64 pads or antipads")?;
    let mut seen = BTreeSet::new();
    rows.iter()
        .map(|row| {
            object(row, &["layer_id", "diameter_mm"])?;
            let layer = identifier(&row["layer_id"])?;
            if !seen.insert(layer) {
                return Err(format!(
                    "Via {id} declares two pads or two antipads on layer {layer}"
                ));
            }
            let d = number(&row["diameter_mm"], 0.01, 100.)?;
            if key == "pads" && d + 1e-9 < 1.2 * drill {
                return Err(format!(
                    "Pad of via {id} on layer {layer} must be at least 1.2 times the drill diameter"
                ));
            }
            Ok((layer.to_string(), d))
        })
        .collect()
}

fn round_model(spec: &Value, id: &str, stack: bool, fmin: f64) -> Result<Model> {
    let reference = spec["kind"] == "staircase_reference_v1";
    if reference && !stack {
        return Err("Staircase reference vias require the multilayer /4 board route".into());
    }
    if !stack && spec.get("antipads").is_some() {
        return Err("Antipads require the multilayer /4 board route".into());
    }
    let mut keys = vec!["kind", "drill_diameter_mm"];
    if reference {
        keys.push("cells_per_diameter");
    } else {
        keys.extend(["plating_thickness_mm", "core"]);
    }
    for key in ["pads", "antipads"] {
        if spec.get(key).is_some() {
            keys.push(key);
        }
    }
    object(spec, &keys)?;
    let drill = number(&spec["drill_diameter_mm"], 0.05, 5.)?;
    let pads = circles(spec, "pads", id, drill)?;
    let antipads = circles(spec, "antipads", id, drill)?;
    for (layer, d) in &antipads {
        let pad = pads
            .iter()
            .find(|(l, _)| l == layer)
            .map_or(drill, |(_, d)| *d);
        if *d + 1e-9 < pad + 0.02 {
            return Err(format!(
                "Antipad of via {id} on layer {layer} must exceed its pad there by at least 0.02 mm"
            ));
        }
    }
    let equivalent = via::equivalent_square(drill / 2.)?;
    let mut report = json!({"id":id,"kind":spec["kind"],"drill_diameter_mm":drill,
        "equivalent_square_side_mm":equivalent.square_side_mm,"physical_qualified":false});
    let pitch = if reference {
        let n = integer(&spec["cells_per_diameter"], 16, 64)?;
        let p = drill / n as f64;
        if pads
            .iter()
            .chain(&antipads)
            .any(|(_, d)| (d / p - (d / p).round()).abs() > 1e-8)
        {
            return Err(format!(
                "Reference circle diameters of via {id} must be integer multiples of the lattice pitch"
            ));
        }
        report["cells_per_diameter"] = json!(n);
        Some(p)
    } else {
        let t = number(&spec["plating_thickness_mm"], 0.005, drill / 2.)?;
        let core = match spec["core"].as_str() {
            Some(c @ ("air" | "filled")) => c,
            _ => return Err(format!("Via {id}: core must be air or filled")),
        };
        let sigma = 5.8e7;
        let delta = 1. / (std::f64::consts::PI * fmin * crate::physical::MU0 * sigma).sqrt();
        if t < 3. * delta * 1e3 {
            return Err(format!(
                "Via {id}: plating {t} mm is thinner than three skin depths at {fmin} Hz; a semi-transparent barrel wall is not modelled"
            ));
        }
        if core == "air" && t >= drill / 2. {
            return Err(format!(
                "Via {id}: an air core requires plating thinner than the drill radius"
            ));
        }
        report["core"] = json!(core);
        report["plating_thickness_mm"] = json!(t);
        report["skin_depth_mm_at_f_min"] = json!(delta * 1e3);
        report["wall_resistance_ohm_per_mm_at_f_min"] =
            json!(1. / (sigma * delta * std::f64::consts::PI * drill));
        None
    };
    Ok(Model {
        side: equivalent.square_side_mm,
        tolerance: 0.,
        report: None,
        round: Some(Round {
            drill,
            pads,
            antipads,
            pitch,
            report,
        }),
    })
}

impl Round {
    pub fn circles(&self, at: [f64; 2]) -> impl Iterator<Item = (&str, Circle, bool)> {
        self.pads
            .iter()
            .map(move |(l, d)| {
                (
                    l.as_str(),
                    Circle {
                        center: at,
                        radius: d / 2.,
                    },
                    true,
                )
            })
            .chain(self.antipads.iter().map(move |(l, d)| {
                (
                    l.as_str(),
                    Circle {
                        center: at,
                        radius: d / 2.,
                    },
                    false,
                )
            }))
    }

    pub fn check_layers(
        &self,
        id: &str,
        layers: &[(&str, f64)],
        nominal: [f64; 2],
        span: [f64; 2],
    ) -> Result<()> {
        for (layer, _, pad) in self.circles([0.; 2]) {
            let z = layers
                .iter()
                .find(|(l, _)| *l == layer)
                .ok_or_else(|| format!("Unknown copper layer {layer}"))?
                .1;
            if pad && (z < nominal[0] || z > nominal[1]) {
                return Err(format!(
                    "Pad of via {id} on layer {layer} lies outside the barrel span"
                ));
            }
            if pad && (z < span[0] || z > span[1]) {
                return Err(format!(
                    "Back-drilled layer {layer} cannot carry a pad of via {id}"
                ));
            }
        }
        Ok(())
    }

    pub fn add_cuts(
        &self,
        id: &str,
        center: [f64; 2],
        board: Rect,
        layers: &[(&str, f64)],
        cuts: &mut [LayerCuts],
    ) -> Result<()> {
        for (layer, circle, pad) in self.circles(center) {
            let index = layers
                .iter()
                .position(|(l, _)| *l == layer)
                .ok_or_else(|| format!("Unknown copper layer {layer}"))?;
            if (0..2).any(|a| {
                center[a] - circle.radius < board[2 * a] - 1e-9
                    || center[a] + circle.radius > board[2 * a + 1] + 1e-9
            }) {
                return Err(format!("Via {id} circle lies outside the board"));
            }
            if pad {
                cuts[index].pads.push(circle);
            } else {
                cuts[index].antipads.push(circle);
            }
        }
        Ok(())
    }

    pub fn check_windows(
        &self,
        id: &str,
        center: [f64; 2],
        axes: &[Vec<f64>; 3],
        layers: &[(&str, f64)],
        apertures: &[[f64; 6]],
    ) -> Result<()> {
        for (layer, circle, pad) in self.circles(center) {
            let mut cuts = LayerCuts::default();
            if pad {
                cuts.pads.push(circle);
            } else {
                cuts.antipads.push(circle);
            }
            cuts.add_windows(axes)?;
            let z = layers
                .iter()
                .find(|(l, _)| *l == layer)
                .ok_or_else(|| format!("Unknown copper layer {layer}"))?
                .1;
            check_ports(
                id,
                via_round::bounds(axes, cuts.windows[0]),
                [z, z],
                apertures,
            )?;
        }
        Ok(())
    }
}

pub(crate) fn check_ports(id: &str, xy: Rect, z: [f64; 2], apertures: &[[f64; 6]]) -> Result<()> {
    for (i, p) in apertures.iter().enumerate() {
        if p[4] <= z[1] + 1e-9
            && p[5] >= z[0] - 1e-9
            && (0..2).all(|a| p[2 * a] <= xy[2 * a + 1] + 1e-9 && p[2 * a + 1] >= xy[2 * a] - 1e-9)
        {
            return Err(format!(
                "Via {id} pad, antipad or barrel region touches port P{}",
                i + 1
            ));
        }
    }
    Ok(())
}

pub(crate) fn layer_node(axis: &[f64], z: f64) -> Result<usize> {
    let i = axis.partition_point(|&v| v < z - 1e-9);
    if axis.get(i).is_some_and(|&v| (v - z).abs() <= 1e-9) {
        Ok(i)
    } else {
        Err("Barrel plane is missing from the board mesh".into())
    }
}

pub(crate) fn bind_round(
    round: &Round,
    id: &str,
    at: [f64; 2],
    span: [f64; 2],
    board: Rect,
    axes: &[Vec<f64>; 3],
    apertures: &[[f64; 6]],
) -> Result<Calibration> {
    let result = via_calibrate::calibrate(axes, board, at, round.drill / 2., id)?;
    let [i0, i1, j0, j1] = result.nodes;
    let n = if result.second_shell_weight > 1. {
        2
    } else {
        1
    };
    let halo = via_round::bounds(axes, [i0 - n, i1 + n, j0 - n, j1 + n]);
    check_ports(id, halo, span, apertures)?;
    Ok(result)
}

pub(crate) fn all_nodes_on_copper(
    cal: &Calibration,
    axes: &[Vec<f64>; 3],
    cuts: &LayerCuts,
    metal: &[Rect],
) -> bool {
    let [i0, i1, j0, j1] = cal.nodes;
    (i0..=i1).all(|i| (j0..=j1).all(|j| cuts.contains(metal, [axes[0][i], axes[1][j]])))
}

pub(crate) fn layer_contact(
    cal: &Calibration,
    axes: &[Vec<f64>; 3],
    cuts: &LayerCuts,
    metal: &[Rect],
    expected: bool,
    id: &str,
    layer: &str,
) -> Result<bool> {
    let [i0, i1, j0, j1] = cal.nodes;
    let mut any = false;
    let mut all = true;
    for i in i0..=i1 {
        for j in j0..=j1 {
            let covered = cuts.contains(metal, [axes[0][i], axes[1][j]]);
            any |= covered;
            all &= covered;
        }
    }
    if expected && !all {
        return Err(format!(
            "Barrel {id} does not land on copper of layer {layer}"
        ));
    }
    if !expected
        && (any
            || via_calibrate::planar_edges(cal.nodes, 0)
                .filter_map(|(edge, internal)| (!internal).then_some(edge))
                .chain(cal.outer_edges(0))
                .any(|[c, i, j, _]| {
                    let q = [i, j];
                    cuts.covered(
                        metal,
                        c,
                        axes[1 - c][q[1 - c]],
                        [axes[c][q[c]], axes[c][q[c] + 1]],
                    ) > 1e-9
                }))
    {
        return Err(format!(
            "Barrel {id} touches copper of layer {layer} inside its antipad clearance"
        ));
    }
    Ok(expected)
}

/// Where one round barrel sits: its centre, its vertical span, the layers it
/// connects and its first and last node planes.
pub(crate) struct RoundPlacement<'a> {
    pub(crate) at: [f64; 2],
    pub(crate) span: [f64; 2],
    pub(crate) connected: &'a [usize],
    pub(crate) planes: [usize; 2],
}

pub(crate) fn round_report(
    round: &Round,
    placement: RoundPlacement<'_>,
    axes: &[Vec<f64>; 3],
    cal: &Calibration,
    entries: &via_round::Entries,
) -> Value {
    let RoundPlacement {
        at,
        span,
        connected,
        planes,
    } = placement;
    let actual = via_round::bounds(axes, cal.nodes);
    let half = round.drill / (4. * via::SQUARE_LOG_CAPACITY_PER_SIDE);
    let raw = [at[0] - half, at[0] + half, at[1] - half, at[1] + half];
    let mut row = round.report.clone();
    row["node_rectangle_mm"] = json!(actual);
    row["span_mm"] = json!(span);
    row["ring_weight"] = json!(cal.w);
    if cal.second_shell_weight > 1. {
        row["second_shell_weight"] = json!(cal.second_shell_weight);
        row["second_shell_limit_q_ratio"] = json!(cal.second_shell_limit);
    }
    row["shrink_grow_steps"] = json!(cal.k);
    row["maximum_bound_displacement_mm"] = json!(
        (0..4)
            .map(|i| (actual[i] - raw[i]).abs())
            .fold(0., f64::max)
    );
    row["calibration"] = json!({"box_mm":via_round::bounds(axes,cal.region),"R0_mm":cal.r0,
        "Q_over_Qc_unweighted":cal.unweighted,"residual":cal.residual});
    row["connected_layer_indices"] = json!(connected);
    let mut pec = 0;
    let mut ring = 0;
    let mut ring2 = 0;
    let mut partial = 0;
    let [i0, i1, j0, j1] = cal.nodes;
    for z in planes[0]..=planes[1] {
        if z < planes[1] {
            pec += (i1 - i0 + 1) * (j1 - j0 + 1);
        }
        for (edge, internal) in via_calibrate::planar_edges(cal.nodes, z) {
            if internal {
                pec += 1;
            } else if entries.electric.get(&edge).copied().flatten() == Some(cal.w) {
                ring += 1;
            }
        }
        ring2 += cal
            .outer_edges(z)
            .filter(|edge| {
                entries.electric.get(edge).copied().flatten() == Some(cal.second_shell_weight)
            })
            .count();
    }
    for (_, circle, _) in round.circles(at) {
        let mut cut = LayerCuts {
            pads: vec![circle],
            ..Default::default()
        };
        if cut.add_windows(axes).is_ok() {
            let [lo, hi, bot, top] = cut.windows[0];
            partial += entries
                .electric
                .iter()
                .filter(|(edge, m)| {
                    let [_, i, j, k] = **edge;
                    m.is_some_and(|w| w != cal.w)
                        && (lo..=hi).contains(&i)
                        && (bot..=top).contains(&j)
                        && (planes[0]..=planes[1]).contains(&k)
                })
                .count();
        }
    }
    row["edge_counts"] = json!({"pec":pec,"ring":ring,"partial":partial});
    if cal.second_shell_weight > 1. {
        row["edge_counts"]["ring2"] = json!(ring2);
    }
    row
}

/// The legacy row is checked with its original exact key roster by the caller.
/// Modern rows replace size_mm with via_model, never mix two size owners.
pub(crate) fn model(row: &Value, legacy_keys: &[&str], stack: bool, fmin: f64) -> Result<Model> {
    if row.get("via_model").is_none() && row.get("backdrill_mm").is_none() {
        object(row, legacy_keys)?;
        return Ok(Model {
            side: number(&row["size_mm"], 0.01, 100.)?,
            tolerance: 0.,
            report: None,
            round: None,
        });
    }
    let mut keys: Vec<&str> = legacy_keys
        .iter()
        .copied()
        .filter(|k| *k != "size_mm")
        .collect();
    if row.get("via_model").is_some() {
        if row.get("size_mm").is_some() {
            return Err(format!(
                "Via {} declares both size_mm and via_model; give one size owner",
                identifier(&row["id"])?
            ));
        }
        keys.push("via_model");
    } else {
        keys.push("size_mm");
    }
    if row.get("backdrill_mm").is_some() {
        if !stack {
            return Err("Back-drill requires the multilayer /4 board route".into());
        }
        keys.push("backdrill_mm");
    }
    object(row, &keys)?;
    let Some(spec) = row.get("via_model") else {
        return Ok(Model {
            side: number(&row["size_mm"], 0.01, 100.)?,
            tolerance: 0.,
            report: None,
            round: None,
        });
    };
    match spec["kind"].as_str().unwrap_or("<missing>") {
        "round_plated_v1" | "staircase_reference_v1" => {
            return round_model(spec, identifier(&row["id"])?, stack, fmin);
        }
        "external_inductance_square_pec" => {}
        kind => {
            return Err(format!(
                "Via model kind {kind} is not supported; use round_plated_v1, staircase_reference_v1 or external_inductance_square_pec"
            ));
        }
    }
    let mut keys = vec!["kind", "outer_diameter_mm"];
    if spec.get("snap_tolerance_mm").is_some() {
        keys.push("snap_tolerance_mm");
    }
    object(spec, &keys)?;
    let diameter = number(&spec["outer_diameter_mm"], 0.02, 100.)?;
    let equivalent = via::equivalent_square(diameter / 2.)?;
    let tolerance = spec
        .get("snap_tolerance_mm")
        .map(|v| number(v, 0., diameter / 8.))
        .transpose()?
        .unwrap_or(0.);
    Ok(Model {
        side: equivalent.square_side_mm,
        tolerance,
        round: None,
        report: Some(json!({"kind":"external_inductance_square_pec",
            "outer_diameter_mm":diameter,"equivalent_square_side_mm":equivalent.square_side_mm,
            "log_capacity_radius_mm":equivalent.log_capacity_radius_mm,
            "log_capacity_applies_to":"unsnapped_square",
            "snap_tolerance_mm":tolerance,"physical_qualified":false,
            "validity":"Leading-log external inductance of a long prismatic conductor with remote return; excludes internal inductance and pad/antipad discontinuities"})),
    })
}

pub(crate) fn has_snap(rows: &[Value]) -> bool {
    rows.iter().any(|r| {
        r["via_model"]["snap_tolerance_mm"]
            .as_f64()
            .is_some_and(|v| v > 0.)
    })
}

/// Freeze a base mesh without vias. It is independent of via ordering and of
/// requested half-step refinement. Existing polygon/port coordinates never move.
pub(crate) fn snap_lines(points: [Vec<f64>; 2], step: f64) -> Result<[Vec<f64>; 2]> {
    let mut result = [Vec::new(), Vec::new()];
    for (axis, mut p) in points.into_iter().enumerate() {
        p.sort_by(f64::total_cmp);
        p.dedup_by(|a, b| (*a - *b).abs() < 1e-9);
        if p.windows(2).any(|w| w[1] - w[0] < 0.01) {
            return Err("Minimum supported planar feature/gap is 0.01 mm".into());
        }
        let lo = p[0];
        let hi = *p.last().unwrap();
        let required = p.clone();
        result[axis] = super::super::board_mesh::axis(p, step, 0., 0, 1., step)?
            .lines
            .into_iter()
            .map(|x| super::super::board::snap_bound(x * 1e3, &required))
            .filter(|x| *x >= lo - 1e-9 && *x <= hi + 1e-9)
            .collect();
    }
    Ok(result)
}

pub(crate) fn bounds(
    at: [f64; 2],
    model: &Model,
    authored: &[Vec<f64>; 2],
    snap: &Option<[Vec<f64>; 2]>,
) -> Result<([f64; 4], [f64; 4])> {
    let raw = [
        at[0] - model.side / 2.,
        at[0] + model.side / 2.,
        at[1] - model.side / 2.,
        at[1] + model.side / 2.,
    ];
    let mut b = std::array::from_fn(|i| super::super::board::snap_bound(raw[i], &authored[i / 2]));
    if model.tolerance > 0. {
        let lines = snap.as_ref().ok_or("Via snap grid was not prepared")?;
        for i in 0..4 {
            b[i] = via::snap_coordinate_mm(raw[i], &lines[i / 2], model.tolerance)?;
        }
    }
    if model.tolerance > 0. && (b[1] - b[0] < 0.01 || b[3] - b[2] < 0.01) {
        return Err("Via snapping collapsed the supported barrel width".into());
    }
    Ok((raw, b))
}

pub(crate) fn span(row: &Value, low: f64, high: f64) -> Result<[f64; 2]> {
    let Some(value) = row.get("backdrill_mm") else {
        return Ok([low, high]);
    };
    let depth: [f64; 2] = numbers(value)?;
    let span = via::backdrilled_span(low, high, depth[0], depth[1])?;
    if span.z_max_mm - span.z_min_mm < 0.01 {
        return Err("Back-drill must retain at least 0.01 mm of barrel".into());
    }
    Ok([span.z_min_mm, span.z_max_mm])
}

pub(crate) fn report(row: &Value, model: &Model, raw: [f64; 4], actual: [f64; 6]) -> Option<Value> {
    if model.report.is_none() && row.get("backdrill_mm").is_none() {
        return None;
    }
    Some(
        json!({"id":row["id"],"model":model.report,"raw_bounds_mm":raw,
        "actual_bounds_mm":actual,"backdrill_mm":row.get("backdrill_mm"),
        "maximum_bound_displacement_mm":(0..4).map(|i| (actual[i]-raw[i]).abs()).fold(0.,f64::max),
        "physical_qualified":false}),
    )
}
