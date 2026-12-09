//! Compile admitted discrete HARP experiments without changing physical scope
//! (`compiler.py`). Source clocks are `(n+1/2) dt`; the pulse is evaluated in
//! FP64 and rounded once to the field precision.
use super::contract::{self, validate_case};
use super::error::{GenericError, GenericResult};
use super::memory::plan_case_memory;
use super::mesh::{Boundary, MeshSpec, YeeMesh, build_mesh};
use super::native::PulseArray;
use super::state::YeeState;
use crate::local_coupling::scalar::Real;
use serde_json::Value;
use std::sync::Arc;

/// `CompiledStudy` in field precision `T`.
#[derive(Clone, Debug)]
pub struct CompiledStudy<T> {
    pub case: Value,
    pub mesh: Arc<YeeMesh>,
    pub state: YeeState<T>,
    /// `(ne, lanes)` row-major source patterns.
    pub source_patterns: Vec<T>,
    pub pulse: PulseArray<T>,
    pub memory_plan: Option<Value>,
}

impl<T: Real> CompiledStudy<T> {
    pub fn lanes(&self) -> usize {
        self.state.lanes
    }
    pub fn steps(&self) -> usize {
        self.case["steps"].as_u64().unwrap_or(0) as usize
    }
    pub fn dt_s(&self) -> f64 {
        self.case["dt_s"].as_f64().unwrap_or(f64::NAN)
    }
    pub fn patterns_nonzero(&self) -> bool {
        self.source_patterns.iter().any(|&x| x != T::ZERO)
    }
}

/// Precision of a validated case.
pub fn case_precision(case: &Value) -> &str {
    case["execution"]["precision"].as_str().unwrap_or("float32")
}

/// `compile_case(project, mode)` for a case whose precision is `T`.
pub fn compile_case<T: Real>(project: &Value, mode: &str) -> GenericResult<CompiledStudy<T>> {
    let case = validate_case(project)?;
    if case_precision(&case) != T::NAME {
        return Err(GenericError::value(
            "Compiled field precision differs from execution.precision",
        ));
    }
    let memory_plan = plan_case_memory(&case, mode, "csr")?;
    let mesh = Arc::new(build_mesh(&MeshSpec::from_case(&case["mesh"])?)?);
    let empty = Vec::new();
    let sources = case
        .get("sources")
        .and_then(Value::as_array)
        .unwrap_or(&empty);
    if sources.len() > 32 {
        return Err(GenericError::value(
            "At most 32 independent source directions admitted",
        ));
    }
    let lanes = sources.len().max(1);
    let mut state = YeeState::<T>::zeros(&mesh, lanes)?;
    let mut patterns = vec![T::ZERO; mesh.ne() * lanes];
    for (col, source) in sources.iter().enumerate() {
        let (ii, amplitudes): (Vec<usize>, Vec<f64>) = if source.get("electric_indices").is_some() {
            (
                contract::index_list(source, "electric_indices"),
                contract::f64_list(source, "amplitudes"),
            )
        } else {
            (
                vec![source["electric_index"].as_u64().unwrap_or(0) as usize],
                vec![source["amplitude"].as_f64().unwrap_or(0.)],
            )
        };
        if ii.iter().any(|&i| i >= mesh.ne()) {
            return Err(GenericError::value(
                "Source outside actual independent electric states",
            ));
        }
        for (&i, &a) in ii.iter().zip(&amplitudes) {
            patterns[i * lanes + col] = T::from_f64(a);
        }
    }
    let init = case
        .get("initialization")
        .cloned()
        .unwrap_or(serde_json::json!({"kind": "zero"}));
    match init["kind"].as_str() {
        Some("pec_tm110") => {
            if mesh.boundary != Boundary::Pec {
                return Err(GenericError::value(
                    "PEC cavity initialization requires PEC boundary",
                ));
            }
            let lx = *mesh.axes_m[0].last().unwrap_or(&1.);
            let ly = *mesh.axes_m[1].last().unwrap_or(&1.);
            let amplitude = init
                .get("amplitude_v_m")
                .and_then(Value::as_f64)
                .unwrap_or(1.);
            let pi = core::f64::consts::PI;
            for i in 0..mesh.ne() {
                let [x, y, _] = mesh.electric_coordinates_m[i];
                let mut electric = amplitude * (pi * x / lx).sin() * (pi * y / ly).sin();
                if mesh.electric_components[i] != 2 {
                    electric = 0.;
                }
                let value = T::from_f64(electric * mesh.electric_mass[i].sqrt());
                for l in 0..lanes {
                    state.e[i * lanes + l] = value;
                }
            }
            // Stored H[-1/2]=0: a staggered initial condition, not H(t=0)=0.
        }
        Some("arrays") => {
            for (field, target) in [("e", &mut state.e), ("h", &mut state.h)] {
                let rows = init[field].as_array().ok_or_else(|| {
                    GenericError::value("Initial arrays must match finite normalized dynamic state")
                })?;
                let values: Vec<T> = rows
                    .iter()
                    .flat_map(|r| r.as_array().into_iter().flatten())
                    .map(|v| T::from_f64(v.as_f64().unwrap_or(f64::NAN)))
                    .collect();
                if values.len() != target.len() || values.iter().any(|x| !x.is_finite()) {
                    return Err(GenericError::value(
                        "Initial arrays must match finite normalized dynamic state",
                    ));
                }
                *target = values;
            }
        }
        _ => {}
    }
    let steps = case["steps"].as_u64().unwrap_or(0) as usize;
    let dt = case["dt_s"].as_f64().unwrap_or(f64::NAN);
    let times: Vec<f64> = (0..steps).map(|n| (n as f64 + 0.5) * dt).collect();
    let (values, stride) = source_pulses(&case, &times);
    let pulse = PulseArray {
        values: values.iter().map(|&v| T::from_f64(v)).collect(),
        stride,
    };
    for key in ["implicit_e_indices", "monitor_e_indices"] {
        if contract::index_list(&case, key)
            .iter()
            .any(|&i| i >= mesh.ne())
        {
            return Err(GenericError::value("Index outside compiled mesh"));
        }
    }
    Ok(CompiledStudy {
        case,
        mesh,
        state,
        source_patterns: patterns,
        pulse,
        memory_plan: Some(memory_plan),
    })
}

fn gaussian(wave: &Value, t: f64) -> f64 {
    let center = wave["center_s"].as_f64().unwrap_or(f64::NAN);
    let width = wave["width_s"].as_f64().unwrap_or(f64::NAN);
    let z = (t - center) / width;
    (-0.5 * (z * z)).exp()
}

/// `source_pulses(case, times)`: FP64 samples and their stride. Independent
/// lane waveforms never share one pulse: `(times, sources)` when any source
/// carries its own waveform, otherwise one shared `(times,)` pulse.
pub fn source_pulses(case: &Value, times: &[f64]) -> (Vec<f64>, usize) {
    let empty = Vec::new();
    let sources = case
        .get("sources")
        .and_then(Value::as_array)
        .unwrap_or(&empty);
    if sources.is_empty() {
        return (vec![0.; times.len()], 1);
    }
    if sources.iter().any(|s| s.get("waveform").is_some()) {
        let waves: Vec<&Value> = sources
            .iter()
            .map(|s| s.get("waveform").unwrap_or(&case["waveform"]))
            .collect();
        let mut out = Vec::with_capacity(times.len() * waves.len());
        for &t in times {
            for w in &waves {
                out.push(gaussian(w, t));
            }
        }
        return (out, waves.len());
    }
    (
        times
            .iter()
            .map(|&t| gaussian(&case["waveform"], t))
            .collect(),
        1,
    )
}

/// `default_local_indices`: bounded interior box (35%-65% of every axis); a
/// numerical partition, not a fabricated device.
pub fn default_local_indices(mesh: &YeeMesh) -> GenericResult<Vec<usize>> {
    let low: Vec<f64> = mesh.axes_m.iter().map(|a| a[a.len() - 1] * 0.35).collect();
    let high: Vec<f64> = mesh.axes_m.iter().map(|a| a[a.len() - 1] * 0.65).collect();
    let mut chosen: Vec<usize> = (0..mesh.ne())
        .filter(|&i| {
            (0..3).all(|a| {
                mesh.electric_coordinates_m[i][a] >= low[a]
                    && mesh.electric_coordinates_m[i][a] <= high[a]
            })
        })
        .collect();
    if chosen.is_empty() {
        chosen = (0..3.min(mesh.ne() - 1)).collect();
    }
    if chosen.len() > 512 {
        return Err(GenericError::value(
            "Automatic local region requires repartition above 512 E states",
        ));
    }
    Ok(chosen)
}
