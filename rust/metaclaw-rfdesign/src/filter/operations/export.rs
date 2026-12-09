//! `export_candidate`: Touchstone recomputed from the candidate's design by the nodal solve, the
//! YAML export document, and the SVG / DXF drawings of the candidate's geometry.
use super::super::candidate::MODEL_ID;
use super::super::context::{context, decode, row_from_design, Ctx};
use super::super::pyfmt::{fmt_g, py_str};
use super::py::{
    ascii, exp, fixed, format_fixed, get, int_of, item, iterate, length, mul, sub, type_name, unpack2, R,
};
use super::reports::nodal_two_port;
use super::yaml::{dumps, EXPORT};
use serde_json::{json, Value};

/// `export_candidate(spec, candidate, fmt)`.
pub(super) fn export_candidate(spec: &Value, candidate: &Value, fmt: &str) -> R<(Vec<u8>, String, String)> {
    let ctx = context(spec)?;
    let fmt = fmt.to_lowercase();
    let stem = format!("filter-studio-{}", get(candidate, "id")?.map_or_else(|| "candidate".to_string(), py_str));
    match fmt.as_str() {
        "s2p" => Ok((ascii(touchstone(&ctx, candidate)?)?, "text/plain; charset=us-ascii".into(), format!("{stem}.s2p"))),
        "yaml" => {
            let doc = json!({"spec": ctx.spec, "candidate": candidate});
            Ok((dumps(&doc, &EXPORT)?.into_bytes(), "application/yaml; charset=utf-8".into(), format!("{stem}.yaml")))
        }
        "svg" => Ok((svg(item(candidate, "geometry")?)?.into_bytes(), "image/svg+xml".into(), format!("{stem}.svg"))),
        "dxf" => Ok((ascii(dxf(item(candidate, "geometry")?)?)?, "application/dxf".into(), format!("{stem}.dxf"))),
        _ => Err("format must be s2p, yaml, svg or dxf".into()),
    }
}

/// `_touchstone`: full two-port S (RI) of the candidate's design at every grid frequency.
fn touchstone(ctx: &Ctx, candidate: &Value) -> R<String> {
    let x = row_from_design(ctx, item(candidate, "design")?)?;
    let row = decode(ctx, &x);
    let s = nodal_two_port(ctx, &row, true, true)?;
    let text = |key: &str| -> R<String> { Ok(get(candidate, key)?.map_or_else(String::new, py_str)) };
    let mut lines = vec![
        "! MetaClaw Filter Studio two-port S-parameters".to_string(),
        format!("! candidate {}: {}", text("id")?, text("label")?),
        format!("! model {MODEL_ID}; full-wave validation not run"),
        format!("# HZ S RI R {}", fmt_g(ctx.z0, 6, false)),
    ];
    for (i, &f) in ctx.f.iter().enumerate() {
        let vals = [s.s11[i], s.s21[i], s.s12[i], s.s22[i]];
        let cells: Vec<String> = vals.iter().map(|v| format!("{} {}", exp(v.re, 12), exp(v.im, 12))).collect();
        lines.push(format!("{} {}", fixed(f, 6), cells.join(" ")));
    }
    Ok(lines.join("\n") + "\n")
}

fn color_of(role: &Value) -> R<&'static str> {
    match role {
        Value::Array(_) | Value::Object(_) => Err(format!("TypeError: unhashable type: '{}'", type_name(role))),
        Value::String(s) => Ok(match s.as_str() {
            "feed" => "#8a8f98",
            "divider" | "combiner" => "#c47f17",
            "phase_line" => "#2f7fbf",
            "resonator" => "#b5651d",
            "cross_coupling" => "#9b3fb5",
            _ => "#b87333",
        }),
        _ => Ok("#b87333"),
    }
}

/// `_svg(geometry)`: board, copper polygons (y flipped) and port labels.
fn svg(geometry: &Value) -> R<String> {
    let board = item(geometry, "board")?;
    let w = item(board, "width_mm")?.clone();
    let h = item(board, "height_mm")?.clone();
    let mut out = vec![format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {} {}\" width=\"{}\" height=\"{}\">",
        format_fixed(&w, 4)?,
        format_fixed(&h, 4)?,
        format_fixed(&mul(&w, 8)?, 0)?,
        format_fixed(&mul(&h, 8)?, 0)?
    )];
    out.push(format!(
        "<rect x=\"0\" y=\"0\" width=\"{}\" height=\"{}\" fill=\"#1f3d2b\"/>",
        format_fixed(&w, 4)?,
        format_fixed(&h, 4)?
    ));
    for poly in iterate(item(geometry, "polygons")?)? {
        let mut pts = Vec::new();
        for point in iterate(item(&poly, "points")?)? {
            let (px, py) = unpack2(&point)?;
            pts.push(format!("{},{}", format_fixed(&px, 4)?, format_fixed(&sub(&h, &py)?, 4)?));
        }
        let color = color_of(item(&poly, "role")?)?;
        let role = py_str(item(&poly, "role")?);
        out.push(format!("<polygon points=\"{}\" fill=\"{color}\" data-role=\"{role}\"/>", pts.join(" ")));
    }
    for port in iterate(item(geometry, "ports")?)? {
        let x = format_fixed(item(&port, "x")?, 3)?;
        let y = format_fixed(&sub(&h, item(&port, "y")?)?, 3)?;
        let name = py_str(item(&port, "name")?);
        out.push(format!("<text x=\"{x}\" y=\"{y}\" font-size=\"1.6\" fill=\"#ffffff\">{name}</text>"));
    }
    out.push("</svg>".into());
    Ok(out.join("\n") + "\n")
}

/// `_dxf_layer(poly)`: `TOP_<ROLE>` plus `_PATH<n>` for elements that belong to a drawn path.
fn dxf_layer(poly: &Value) -> R<String> {
    let mut layer = format!("TOP_{}", py_str(item(poly, "role")?).to_uppercase());
    if let Some(path) = get(poly, "path")?
        && !path.is_null() {
            layer.push_str(&format!("_PATH{}", int_of(path)?));
        }
    Ok(layer)
}

/// `_dxf(geometry)`: R2000 ASCII DXF, one closed LWPOLYLINE per copper rectangle plus the board.
fn dxf(geometry: &Value) -> R<String> {
    let mut lines: Vec<String> = [
        "0", "SECTION", "2", "HEADER", "9", "$ACADVER", "1", "AC1015", "9", "$INSUNITS", "70", "4", "0", "ENDSEC", "0",
        "SECTION", "2", "ENTITIES",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    let board = item(geometry, "board")?;
    let w = item(board, "width_mm")?.clone();
    let h = item(board, "height_mm")?.clone();
    let mut shapes: Vec<(String, Value)> = vec![("BOARD".into(), json!([[0, 0], [w, 0], [w, h], [0, h]]))];
    for poly in iterate(item(geometry, "polygons")?)? {
        let layer = dxf_layer(&poly)?;
        shapes.push((layer, item(&poly, "points")?.clone()));
    }
    for (layer, pts) in shapes {
        let count = length(&pts)?;
        for s in ["0", "LWPOLYLINE", "100", "AcDbEntity", "8"] {
            lines.push(s.into());
        }
        lines.push(layer);
        for s in ["100", "AcDbPolyline", "90"] {
            lines.push(s.into());
        }
        lines.push(count.to_string());
        lines.push("70".into());
        lines.push("1".into());
        for point in iterate(&pts)? {
            let (px, py) = unpack2(&point)?;
            let (x, y) = (format_fixed(&px, 6)?, format_fixed(&py, 6)?);
            lines.extend(["10".to_string(), x, "20".to_string(), y]);
        }
    }
    for s in ["0", "ENDSEC", "0", "EOF"] {
        lines.push(s.into());
    }
    Ok(lines.join("\n") + "\n")
}
