//! Display reads exact saved nodes and reconstructs physical unit-flux currents.
use super::*;
pub fn field(
    f: &Value,
    d: &frame::Decoded,
    x: usize,
    z: usize,
    display: &Display,
) -> Result<Value> {
    display.validate(validate_project(&f["project"])?)?;
    require(
        x < 129 && z < 129,
        "Choose an integer saved grid node from 0 to 128",
    )?;
    let index = z * 129 + x;
    let data = if display.field == "e" { &d.e } else { &d.h };
    let angle = display.phase * std::f64::consts::PI / 180.;
    let mut value = json!({"index":index,"xIndex":x,"zIndex":z,"position":[-0.045+x as f64*0.09/128.,0.,-0.035+z as f64*0.07/128.],"count":129,"field":display.field,"phase":display.phase,"instantaneous":display.instantaneous,"units":if display.field=="e"{"V/m"}else{"A/m"},"state":f["state_index"],"curvature":f["curvature_m_inv"],"model":f["project"]["model"],"run":f["run_id"],"solution":f["solution_id"],"geometrySolution":f["geometry_solution_id"],"fieldSolution":f["field_solution_id"],"valid":d.valid[index]==1,"savedReason":null,"phasor":null,"instantaneousVector":null,"rmsMagnitude":null,"instantaneousMagnitude":null,"displayedMagnitude":null});
    if let Some(reasons) = f["diagnostics"]["observation_reason"]
        .as_array()
        .filter(|a| [16641, 16647].contains(&a.len()))
        && reasons[index].is_string()
    {
        value["savedReason"] = reasons[index].clone();
    }
    if d.valid[index] == 1 {
        let a = &data[6 * index..6 * index + 6];
        let phasor: Vec<[f64; 2]> = a.as_chunks::<2>().0.to_vec();
        let instantaneous: Vec<f64> = phasor
            .iter()
            .map(|v| v[0] * angle.cos() - v[1] * angle.sin())
            .collect();
        let rms = a.iter().fold(0.0_f64, |a, b| a.hypot(*b)) / 2.0_f64.sqrt();
        let magnitude = instantaneous.iter().fold(0.0_f64, |a, b| a.hypot(*b));
        require(
            rms.is_finite() && magnitude.is_finite(),
            "Saved field magnitude overflows display range",
        )?;
        value["phasor"] = json!(phasor);
        value["instantaneousVector"] = json!(instantaneous);
        value["rmsMagnitude"] = json!(rms);
        value["instantaneousMagnitude"] = json!(magnitude);
        value["displayedMagnitude"] = json!(if display.instantaneous {
            magnitude
        } else {
            rms
        });
    }
    Ok(value)
}
pub struct Currents {
    pub values: Vec<f64>,
    pub mask: Vec<u8>,
    pub components: usize,
    pub units: &'static str,
}
impl Currents {
    pub fn magnitudes(&self, phase: f64, instantaneous: bool) -> Vec<f64> {
        let angle = phase * std::f64::consts::PI / 180.;
        self.mask
            .iter()
            .enumerate()
            .map(|(i, m)| {
                if *m == 0 {
                    0.
                } else {
                    (0..self.components)
                        .map(|j| {
                            let k = (i * self.components + j) * 2;
                            let re = self.values[k];
                            let im = self.values[k + 1];
                            if instantaneous {
                                (re * angle.cos() - im * angle.sin()).powi(2)
                            } else {
                                (re * re + im * im) / 2.
                            }
                        })
                        .sum::<f64>()
                        .sqrt()
                }
            })
            .collect()
    }
}
pub fn currents(f: &Value, d: &frame::Decoded, layer: &str) -> Result<Currents> {
    require(
        ["conductor", "electric", "magnetic"].contains(&layer),
        "Unknown current layer",
    )?;
    if f["project"]["model"] == "wire" {
        require(layer == "conductor", "Wire has no dielectric current layer")?;
        let n = d.vertices.len() / 3;
        let mut values = vec![0.; n * 2];
        values[2..2 + d.currents.len()].copy_from_slice(&d.currents);
        return Ok(Currents {
            values,
            mask: vec![1; n],
            components: 1,
            units: "A",
        });
    }
    let b = &f["current_basis"];
    let nc = integer(&b["block_counts"][0], 200000)?;
    let nd = integer(&b["block_counts"][1], 200000)?;
    let nt = d.indices.len() / 3;
    let edges = arrays::ints(&b["basis_edges"], Some(&[nd, 2]))?;
    let supports = arrays::ints(&b["basis_triangles"], Some(&[nd, 2]))?;
    let selected = arrays::ints(&b["conductor_basis_indices"], Some(&[nc]))?;
    let mut centroid = vec![[0.; 3]; nt];
    let mut area = vec![0.; nt];
    for t in 0..nt {
        let a = d.indices[3 * t] as usize;
        let b = d.indices[3 * t + 1] as usize;
        let c = d.indices[3 * t + 2] as usize;
        let ab: [f64; 3] = std::array::from_fn(|k| d.vertices[3 * b + k] - d.vertices[3 * a + k]);
        let ac: [f64; 3] = std::array::from_fn(|k| d.vertices[3 * c + k] - d.vertices[3 * a + k]);
        area[t] = (ab[1] * ac[2] - ab[2] * ac[1])
            .hypot(ab[2] * ac[0] - ab[0] * ac[2])
            .hypot(ab[0] * ac[1] - ab[1] * ac[0]);
        require(
            area[t] > 0.,
            "Current density requires nondegenerate triangles",
        )?;
        centroid[t] = std::array::from_fn(|k| {
            (d.vertices[3 * a + k] + d.vertices[3 * b + k] + d.vertices[3 * c + k]) / 3.
        });
    }
    let (count, offset) = match layer {
        "conductor" => (nc, 0),
        "electric" => (nd, nc),
        _ => (nd, nc + nd),
    };
    let mut values = vec![0.; nt * 6];
    let mut mask = vec![0; nt];
    let edge_of = |n: usize| {
        if layer == "conductor" {
            selected[n] as usize
        } else {
            n
        }
    };
    for n in 0..count {
        let edge = edge_of(n);
        for side in 0..2 {
            let t = supports[2 * edge + side] as usize;
            let free = *d.indices[3 * t..3 * t + 3]
                .iter()
                .find(|v| **v != edges[2 * edge] && **v != edges[2 * edge + 1])
                .ok_or("Current edge lacks free vertex")? as usize;
            mask[t] = 1;
            for k in 0..3 {
                let weight = if side == 0 { 1. } else { -1. }
                    * (centroid[t][k] - d.vertices[3 * free + k])
                    / area[t];
                for part in 0..2 {
                    values[t * 6 + k * 2 + part] += d.currents[(offset + n) * 2 + part] * weight;
                }
            }
        }
    }
    require(
        values.iter().all(|v| v.is_finite()),
        "Current density exceeds finite display range",
    )?;
    Ok(Currents {
        values,
        mask,
        components: 3,
        units: if layer == "magnetic" { "V/m" } else { "A/m" },
    })
}
