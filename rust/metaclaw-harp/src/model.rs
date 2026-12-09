//! Strict physical-model JSON adapter. It calls native Rust preparation only.
//! The explicit retained passive-pole table is a constitutive input, not a
//! prepared field/operator buffer or a reference numerical answer.
use crate::{
    Error,
    compiled::{GaussianSource, PhysicalInput, PreparedPhysical},
    physical::{CpmlSettings, Material, Solid},
};
use serde_json::Value;

fn number(v: &Value) -> Result<f64, Error> {
    v.as_f64().filter(|x| x.is_finite()).ok_or(Error::NonFinite)
}
fn numbers(v: &Value) -> Result<Vec<f64>, Error> {
    v.as_array()
        .ok_or(Error::Shape)?
        .iter()
        .map(number)
        .collect()
}
fn array<const N: usize>(v: &Value) -> Result<[f64; N], Error> {
    numbers(v)?.try_into().map_err(|_| Error::Shape)
}
fn text(v: &Value) -> Result<&str, Error> {
    v.as_str().ok_or(Error::Shape)
}
fn uint(v: &Value) -> Result<usize, Error> {
    usize::try_from(v.as_u64().ok_or(Error::Shape)?).map_err(|_| Error::Overflow)
}

impl PreparedPhysical {
    pub fn from_model_json(v: &Value) -> Result<Self, Error> {
        if !matches!(
            text(&v["schema"])?,
            "metaclaw.harp.physical-model/1" | "metaclaw.harp.physical-oracle-input/1"
        ) {
            return Err(Error::Shape);
        }
        let scene = &v["scene"];
        if text(&scene["schema"])? != "metaclaw.antenna-scene/1" || text(&scene["units"])? != "m" {
            return Err(Error::Shape);
        }
        let rows = scene["materials"].as_array().ok_or(Error::Shape)?;
        let mut materials = Vec::new();
        for m in rows {
            let diagonal = |key: &str| -> Result<[f64; 3], Error> {
                let d = format!("{key}_diagonal");
                if m.get(key).is_some() == m.get(&d).is_some() {
                    return Err(Error::Shape);
                }
                if m.get(key).is_some() {
                    Ok([number(&m[key])?; 3])
                } else {
                    array(&m[d])
                }
            };
            if text(&m["loss"]["kind"])? != "conductivity" {
                return Err(Error::InvalidCoefficient);
            }
            let id = text(&m["id"])?;
            if materials.iter().any(|m: &Material| m.id == id) {
                return Err(Error::DuplicateIndex);
            }
            materials.push(Material {
                id: id.into(),
                epsilon_r: diagonal("epsilon_r")?,
                mu_r: diagonal("mu_r")?,
                sigma_s_m: number(&m["loss"]["sigma_s_m"])?,
            });
        }
        let boxes = |key: &str| -> Result<Vec<Solid>, Error> {
            scene[key]
                .as_array()
                .ok_or(Error::Shape)?
                .iter()
                .map(|s| {
                    if key == "conductors"
                        && (text(&s["kind"])? != "solid"
                            || text(&s["role"])? != "fixed"
                            || text(&s["constitutive_model"])? != "finite_conductivity")
                    {
                        return Err(Error::InvalidCoefficient);
                    }
                    let material = materials
                        .iter()
                        .position(|m| m.id == s["material_id"].as_str().unwrap_or(""))
                        .ok_or(Error::InvalidIndex)?;
                    Ok(Solid {
                        id: text(&s["id"])?.into(),
                        material,
                        bounds: array(&s["bounds_m"])?,
                    })
                })
                .collect()
        };
        let dielectrics = boxes("dielectrics")?;
        let conductors = boxes("conductors")?;
        let axes = [
            numbers(&scene["mesh"]["axes_m"]["x"])?,
            numbers(&scene["mesh"]["axes_m"]["y"])?,
            numbers(&scene["mesh"]["axes_m"]["z"])?,
        ];
        let frequencies = numbers(&scene["frequencies_hz"])?;
        let ports = scene["ports"].as_array().ok_or(Error::Shape)?;
        if ports.len() != 1 {
            return Err(Error::Shape);
        }
        let port = &ports[0];
        let representation = text(&port["representation"])?;
        if text(&port["type"])? != "lumped"
            || number(&port["reference_ohm"])? != 50.
            || number(&port["deembed_m"])? != 0.
            || !matches!(
                representation,
                "single_mode_tangential_trace_v1" | "uniform_tangential_electric_mode_v1"
            )
        {
            return Err(Error::InvalidCoefficient);
        }
        let source = GaussianSource {
            amplitude: number(&v["source"]["amplitude"])?,
            phase: number(&v["source"]["phase"])?,
            frequency_hz: number(&v["source"]["frequency_hz"])?,
            width_hz: number(&v["source"]["width_hz"])?,
        };
        let excitations = scene["excitations"].as_array().ok_or(Error::Shape)?;
        if excitations.len() != 1 || text(&excitations[0]["port_id"])? != text(&port["id"])? {
            return Err(Error::Shape);
        }
        let excitation = &excitations[0];
        let amplitude = match text(&excitation["kind"])? {
            "lumped_voltage" => number(&excitation["amplitude_v"])?,
            "lumped_current" => number(&excitation["amplitude_a"])? * 50.,
            _ => return Err(Error::InvalidCoefficient),
        };
        if (amplitude - source.amplitude).abs() > 1e-12 * amplitude.abs()
            || (number(&excitation["phase_rad"])? - source.phase).abs() > 1e-12
        {
            return Err(Error::InvalidCoefficient);
        }
        let layer_rows = v["face_cpml_layers"].as_array().ok_or(Error::Shape)?;
        if layer_rows.len() != 3 {
            return Err(Error::Shape);
        }
        let mut layers = [[0; 2]; 3];
        for (a, row) in layer_rows.iter().enumerate() {
            let row = row.as_array().ok_or(Error::Shape)?;
            if row.len() != 2 {
                return Err(Error::Shape);
            }
            layers[a] = [uint(&row[0])?, uint(&row[1])?];
        }
        let p = &v["cpml_parameters"];
        let cpml = CpmlSettings {
            reflection: number(&p["reflection"])?,
            kappa: number(&p["kappa"])?,
            alpha_rate: number(&p["alpha_rate"])?,
            grading_order: number(&p["grading_order"])?,
        };
        let fit = &v["constitutive"];
        let poles = numbers(&fit["poles_per_s"])?;
        let residues = numbers(&fit["residues_siemens_per_s"])?;
        if uint(&fit["order"])? != poles.len() {
            return Err(Error::Shape);
        }
        let request = &v["field_request"];
        if text(&request["schema"])? != "metaclaw.harp-field-observer/1"
            || numbers(&request["frequencies_hz"])? != frequencies
        {
            return Err(Error::Shape);
        }
        let point_rows = request["points"].as_array().ok_or(Error::Shape)?;
        let mut point_ids = Vec::new();
        let mut points = Vec::new();
        for point in point_rows {
            let id = text(&point["id"])?;
            if id.is_empty()
                || id.len() > 128
                || !id.as_bytes()[0].is_ascii_alphanumeric()
                || !id
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"_.:-".contains(&b))
                || point_ids.contains(&id)
            {
                return Err(Error::Shape);
            }
            let position: [f64; 3] = array(&point["position_m"])?;
            if position.iter().any(|x| x.abs() > 100.) {
                return Err(Error::InvalidCoefficient);
            }
            point_ids.push(id);
            points.push(position);
        }
        let components: Vec<_> = request["components"]
            .as_array()
            .ok_or(Error::Shape)?
            .iter()
            .map(|x| {
                ["Ex", "Ey", "Ez", "Hx", "Hy", "Hz"]
                    .iter()
                    .position(|c| Some(*c) == x.as_str())
                    .ok_or(Error::Shape)
            })
            .collect::<Result<_, _>>()?;
        let accumulator = points
            .len()
            .checked_mul(components.len())
            .and_then(|x| x.checked_mul(frequencies.len()))
            .and_then(|x| x.checked_mul(16))
            .ok_or(Error::Overflow)?;
        if accumulator > uint(&request["max_accumulator_bytes"])?.min(64 * 1024 * 1024) {
            return Err(Error::Overflow);
        }
        let flux_boxes: Vec<[f64; 6]> = match v.get("radiation_flux_boxes_m") {
            Some(b) => b
                .as_array()
                .ok_or(Error::Shape)?
                .iter()
                .map(array)
                .collect::<Result<_, _>>()?,
            None => Vec::new(),
        };
        Self::compile(PhysicalInput {
            axes,
            materials: &materials,
            dielectrics: &dielectrics,
            conductors: &conductors,
            dt: number(&v["dt"])?,
            steps: uint(&v["steps"])?,
            source,
            frequencies: &frequencies,
            layers,
            cpml,
            poles: &poles,
            residues: &residues,
            fit_band_hz: array(&fit["fit_band_hz"])?,
            conductor_sigma_s_m: number(&fit["sigma_s_m"])?,
            port_bounds: array(&port["sheet_bounds_m"])?,
            port_line: [
                array(&port["integration_line_m"][0])?,
                array(&port["integration_line_m"][1])?,
            ],
            single_trace: representation == "single_mode_tangential_trace_v1",
            field_points: &points,
            field_components: &components,
            flux_boxes: &flux_boxes,
        })
    }
}
