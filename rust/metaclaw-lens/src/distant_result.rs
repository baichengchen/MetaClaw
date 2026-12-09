//! Shared exact numerical arrays and result helpers for the original distant lens protocols.
use crate::{distant_model, planar_fields, planar_material, planar_weights};
use metaclaw_contracts::ApiError;
use num_complex::Complex64 as C;
use serde_json::{Value, json};
pub(crate) type Result<T> = std::result::Result<T, ApiError>;
pub(crate) fn require(ok: bool, message: &str) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(ApiError::invalid(message))
    }
}
pub(crate) fn number(v: &Value) -> Result<f64> {
    v.as_f64()
        .filter(|v| v.is_finite())
        .ok_or_else(|| ApiError::invalid("Finite number required"))
}
pub(crate) fn vector<const N: usize>(v: &Value) -> Result<[f64; N]> {
    let x: Vec<f64> =
        serde_json::from_value(v.clone()).map_err(|e| ApiError::invalid(e.to_string()))?;
    require(x.iter().all(|v| v.is_finite()), "Non-finite vector")?;
    x.try_into()
        .map_err(|_| ApiError::invalid("Vector shape differs"))
}
pub fn complex(v: &[C]) -> Value {
    json!({"real":v.iter().map(|v|v.re).collect::<Vec<_>>(),"imag":v.iter().map(|v|v.im).collect::<Vec<_>>()})
}
pub fn complex_vectors(v: &[[C; 3]]) -> Value {
    json!({"real":v.iter().map(|v|v.map(|c|c.re)).collect::<Vec<_>>(),"imag":v.iter().map(|v|v.map(|c|c.im)).collect::<Vec<_>>()})
}
pub(crate) fn linspace(low: f64, high: f64, n: usize) -> Vec<f64> {
    let step = (high - low) / (n - 1) as f64;
    (0..n)
        .map(|i| {
            if i == n - 1 {
                high
            } else {
                low + i as f64 * step
            }
        })
        .collect()
}
pub(crate) fn relative_error(a: &[[C; 3]], b: &[[C; 3]]) -> f64 {
    let delta = a
        .iter()
        .zip(b)
        .flat_map(|(a, b)| a.iter().zip(b))
        .map(|(a, b)| (*a - *b).norm_sqr())
        .sum::<f64>();
    let norm = b.iter().flatten().map(C::norm_sqr).sum::<f64>();
    delta.sqrt() / norm.sqrt().max(1e-30)
}
pub(crate) fn radar(a: &[[C; 3]], b: &[[C; 3]]) -> Vec<f64> {
    a.iter()
        .zip(b)
        .map(|(a, b)| a.iter().zip(b).map(|(a, b)| a * b).sum::<C>().norm_sqr())
        .collect()
}

#[derive(Clone, Debug)]
pub enum Values {
    Real(Vec<f64>),
    Complex(Vec<C>),
}
#[derive(Clone, Debug)]
pub struct Array {
    pub name: String,
    pub shape: Vec<usize>,
    pub values: Values,
}
#[derive(Default)]
pub struct Arrays {
    pub arrays: Vec<Array>,
    pub bytes: usize,
}
impl Arrays {
    pub fn insert(&mut self, name: &str, shape: Vec<usize>, values: Values) -> Result<()> {
        require(
            !name.is_empty() && name.bytes().all(|v| v.is_ascii_alphanumeric() || v == b'_'),
            "Invalid numerical array name",
        )?;
        require(
            !["schema", "run_id", "candidate_id"].contains(&name)
                && !self.arrays.iter().any(|a| a.name == name),
            "Duplicate/reserved numerical array name",
        )?;
        let (n, bytes, finite) = match &values {
            Values::Real(v) => (v.len(), v.len() * 8, v.iter().all(|c| c.is_finite())),
            Values::Complex(v) => (
                v.len(),
                v.len() * 16,
                v.iter().all(|c| c.re.is_finite() && c.im.is_finite()),
            ),
        };
        let count = shape
            .iter()
            .try_fold(1usize, |a, b| a.checked_mul(*b))
            .ok_or_else(|| ApiError::invalid("Array size overflow"))?;
        require(n == count && finite, "Array shape/non-finite values")?;
        require(
            self.bytes + bytes <= 48 << 20,
            "Distant numerical arrays exceed original48MiB bound",
        )?;
        self.bytes += bytes;
        self.arrays.push(Array {
            name: name.into(),
            shape,
            values,
        });
        Ok(())
    }
    pub fn real(&mut self, name: &str, v: Vec<f64>) -> Result<()> {
        self.insert(name, vec![v.len()], Values::Real(v))
    }
    pub fn points(&mut self, name: &str, v: &[[f64; 3]]) -> Result<()> {
        self.insert(
            name,
            vec![v.len(), 3],
            Values::Real(v.iter().flatten().copied().collect()),
        )
    }
    pub fn fields(&mut self, name: &str, v: &[[C; 3]]) -> Result<()> {
        self.insert(
            name,
            vec![v.len(), 3],
            Values::Complex(v.iter().flatten().copied().collect()),
        )
    }
    pub fn complex(&mut self, name: &str, v: Vec<C>) -> Result<()> {
        self.insert(name, vec![v.len()], Values::Complex(v))
    }
    pub fn oracle(&self) -> Value {
        json!(self.arrays.iter().map(|a|{let value=match &a.values{Values::Real(v)=>json!(v),Values::Complex(v)=>json!(v.iter().map(|c|[c.re,c.im]).collect::<Vec<_>>())};json!({"name":a.name,"shape":a.shape,"dtype":match a.values {Values::Real(_)=>"float64",Values::Complex(_)=>"complex128"},"values":value})}).collect::<Vec<_>>())
    }
}
pub struct Complete {
    pub result: Value,
    pub arrays: Arrays,
}
pub(crate) fn cell_surface(
    scene: &Value,
    lens: &Value,
    tx: &[C],
    rx: &[C],
    arrays: &mut Arrays,
    model: &str,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<Value> {
    let frequency = number(&scene["reference_frequency_Hz"])?;
    let grid = distant_model::surface(lens)?;
    let (points, cells, _) = grid.grid(grid.cells[0])?;
    let tx_fields =
        planar_fields::weighted_source_fields_with(&scene["tx"], &points, frequency, tx, check)?;
    let rx_fields =
        planar_fields::weighted_source_fields_with(&scene["rx"], &points, frequency, rx, check)?;
    let thickness: Vec<f64> = serde_json::from_value(lens["thickness_m"].clone())
        .map_err(|e| ApiError::invalid(e.to_string()))?;
    let phase: Vec<f64> = serde_json::from_value(lens["phase_rad"].clone())
        .map_err(|e| ApiError::invalid(e.to_string()))?;
    let transmission =
        planar_material::slab_transmission(&thickness, frequency, &lens["material"])?;
    let errors = transmission
        .iter()
        .zip(&phase)
        .map(|(t, p)| (*t * C::from_polar(1., -*p)).arg())
        .collect::<Vec<_>>();
    let offset = errors
        .iter()
        .map(|e| C::from_polar(1., *e))
        .sum::<C>()
        .arg();
    let rms = (errors
        .iter()
        .map(|e| C::from_polar(1., *e - offset).arg().powi(2))
        .sum::<f64>()
        / errors.len() as f64)
        .sqrt();
    arrays.real("physical_phase_rad", phase)?;
    arrays.points("incident_cell_points_m", &points)?;
    arrays.fields("incident_cell_tx_E", &tx_fields)?;
    arrays.fields("incident_cell_rx_E", &rx_fields)?;
    arrays.complex("physical_cell_transmission", transmission.clone())?;
    Ok(
        json!({"lens_id":lens["id"],"beam_id":scene["beams"][0]["id"],"frequency_Hz":frequency,"points_m":points,"cell_indices":cells,"incident_tx":complex_vectors(&tx_fields),"incident_rx":complex_vectors(&rx_fields),"transmission":complex(&transmission),"phase_realization_rms_rad":rms,"local_transmitted_power_fraction":transmission.iter().map(C::norm_sqr).sum::<f64>()/transmission.len() as f64,"not_system_efficiency":true,"fidelity":"analytical","model":model}),
    )
}
pub(crate) fn weights(scene: &Value, receive: bool) -> Result<Vec<C>> {
    let f = number(&scene["reference_frequency_Hz"])?;
    let key = if receive { "rx" } else { "tx" };
    planar_weights::excitation_weights(&scene[key], &scene["beams"][0][key], f, Some(f), receive)
}
