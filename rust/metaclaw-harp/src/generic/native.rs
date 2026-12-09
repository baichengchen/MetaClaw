//! Direct explicit Yee execution (`yee_reference.YeeReference`,
//! `yee_native.YeeNative`, `yee_native._NativeExecution`).
//!
//! The sparse reference and the native C++ loop perform the same field
//! arithmetic (`h -= dt*(C e)`, `e = ca*e + cb*(C^T h + drive)`), so one Rust
//! owner serves both. Coefficients use the field precision exactly as NumPy:
//! `x = (dt*rate)/2`, `ca = (1-x)/(1+x)`, `cb = dt/(1+x)`.
use super::csr::Csr;
use super::error::{GenericError, GenericResult};
use super::kernel::{self, Explicit, MAX_LANES, Pulse};
use super::mesh::YeeMesh;
use super::observations::ObservationState;
use super::state::{YeeState, modified_energy};
use crate::local_coupling::scalar::Real;
use serde_json::{Value, json};
use std::sync::Arc;

pub const NATIVE_LIBRARY: &str = "metaclaw-harp Rust generic::kernel (in-process)";

/// `(ca, cb)` in field precision.
pub fn loss_coefficients<T: Real>(loss_rate: &[f64], dt_s: f64) -> (Vec<T>, Vec<T>) {
    let dt = T::from_f64(dt_s);
    let two = T::from_f64(2.);
    loss_rate
        .iter()
        .map(|&rate| {
            let x = dt * T::from_f64(rate) / two;
            ((T::ONE - x) / (T::ONE + x), dt / (T::ONE + x))
        })
        .unzip()
}

/// Owned pulse samples: `(steps,)` (stride 1) or `(steps, lanes)`.
#[derive(Clone, Debug, PartialEq)]
pub struct PulseArray<T> {
    pub values: Vec<T>,
    pub stride: usize,
}
impl<T: Real> PulseArray<T> {
    pub fn shared(values: Vec<T>) -> Self {
        Self { values, stride: 1 }
    }
    pub fn steps(&self) -> usize {
        self.values.len() / self.stride.max(1)
    }
    pub fn view(&self) -> Pulse<'_, T> {
        Pulse {
            values: &self.values,
            stride: self.stride,
        }
    }
    pub fn slice(&self, begin: usize, count: usize) -> Pulse<'_, T> {
        Pulse {
            values: &self.values[begin * self.stride..(begin + count) * self.stride],
            stride: self.stride,
        }
    }
    pub fn ones(steps: usize) -> Self {
        Self::shared(vec![T::ONE; steps])
    }
    pub fn is_zero(&self) -> bool {
        self.values.iter().all(|&x| x == T::ZERO)
    }
}

/// `_pulse`: shape `(steps,)` or `(steps, lanes)` and finite.
pub fn check_pulse<T: Real>(pulse: Pulse<'_, T>, lanes: usize) -> GenericResult<()> {
    if (pulse.stride != 1 && pulse.stride != lanes) || pulse.values.len() % pulse.stride != 0 {
        return Err(GenericError::value(
            "Pulse must have shape (steps,) or (steps, source_lanes)",
        ));
    }
    if pulse.values.iter().any(|x| !x.is_finite()) {
        return Err(GenericError::value("Finite source pulse required"));
    }
    Ok(())
}

/// Native receipt recorded in `preparation` (`build_native`'s receipt).
pub fn native_receipt() -> Value {
    json!({
        "source": "rust/metaclaw-harp/src/generic/kernel.rs",
        "library": NATIVE_LIBRARY,
        "precisions": ["float32", "float64"],
        "provenance": "MetaClaw-owned independent Yee CSR update (Rust port of native/yee_cpu.cpp)",
        "upstream_kernel_copy": false, "build_seconds": 0.0, "rebuilt": false,
        "compiler": "rustc; no floating-point contraction",
        "direct_abi": kernel::DIRECT_IDENTITY, "sparse_abi": kernel::SPARSE_IDENTITY
    })
}

/// Shared native preparation fields of `_NativeExecution._load`.
pub fn native_preparation<T: Real>(preparation: &mut serde_json::Map<String, Value>) {
    let abi = if T::BYTES == 4 {
        "harp_advance_f32"
    } else {
        "harp_advance_f64"
    };
    for (k, v) in [
        ("native_library", json!(NATIVE_LIBRARY)),
        ("native_build", native_receipt()),
        ("native_abi", json!(abi)),
        ("precision", json!(T::NAME)),
        ("coefficient_precision", json!(T::NAME)),
        (
            "spectral_precision",
            json!(if T::BYTES == 4 {
                "complex64"
            } else {
                "complex128"
            }),
        ),
        (
            "clock_phase_precision",
            json!("float64 argument and trigonometric evaluation; cast to accumulator precision"),
        ),
        (
            "finite_checks",
            json!(
                "Native per-step whole-field reduction with confirming scan, every observation output, latched failed state; Python boundary validation"
            ),
        ),
        ("native_thread_count", json!(1)),
    ] {
        preparation.insert(k.into(), v);
    }
}

/// Common boundary checks of `_NativeExecution._call`.
pub fn check_call<T: Real>(
    mesh: &YeeMesh,
    state: &YeeState<T>,
    patterns: &[T],
    pulse: Pulse<'_, T>,
) -> GenericResult<()> {
    state.validate(mesh, true)?;
    if patterns.len() != state.e.len() || patterns.iter().any(|x| !x.is_finite()) {
        return Err(GenericError::value(
            "Finite electric-state-shaped source patterns required",
        ));
    }
    if state.lanes > MAX_LANES {
        return Err(GenericError::value(
            "At most 32 independent source lanes admitted",
        ));
    }
    check_pulse(pulse, state.lanes)
}

/// Native outcome handling: advance the cursor, latch failures.
pub fn finish<T>(
    state: &mut YeeState<T>,
    outcome: Result<usize, kernel::Failure>,
    steps: usize,
) -> GenericResult<()> {
    match outcome {
        Ok(completed) => {
            state.step += completed;
            if completed != steps {
                state.failed = true;
                return Err(GenericError::arithmetic(
                    "Native HARP completed an unexpected step count",
                ));
            }
            Ok(())
        }
        Err(failure) => {
            state.step += failure.completed;
            state.failed = true;
            Err(GenericError::arithmetic(format!(
                "Native HARP chunk failed finite checking (code {}); state cannot resume or publish",
                failure.code
            )))
        }
    }
}

/// `YeeNative`: compiled whole-domain explicit stepping.
#[derive(Clone, Debug)]
pub struct DirectStepper<T> {
    pub mesh: Arc<YeeMesh>,
    pub dt_s: f64,
    pub ca: Vec<T>,
    pub cb: Vec<T>,
    /// `mesh.curl.astype(dtype)` and its sorted transpose.
    pub curl: Csr<T>,
    pub curl_t: Csr<T>,
    pub preparation: serde_json::Map<String, Value>,
}

impl<T: Real> DirectStepper<T> {
    pub fn new(mesh: Arc<YeeMesh>, dt_s: f64) -> GenericResult<Self> {
        if !dt_s.is_finite() || dt_s <= 0. || dt_s >= mesh.cfl_dt_s {
            return Err(GenericError::value(
                "direct timestep must be below the certified explicit CFL bound",
            ));
        }
        let (ca, cb) = loss_coefficients::<T>(&mesh.loss_rate, dt_s);
        let curl = mesh.curl.cast::<T>();
        let curl_t = curl.transpose();
        let mut preparation = serde_json::Map::new();
        preparation.insert("implementation".into(), json!(kernel::DIRECT_IDENTITY));
        preparation.insert("factorization_count".into(), json!(0));
        preparation.insert(
            "actual_region_modes".into(),
            json!([{"region": "whole", "representation": "explicit_bulk"}]),
        );
        preparation.insert(
            "observation_implementation".into(),
            json!("compiled_absolute_clock_no_accumulator_broadcast"),
        );
        native_preparation::<T>(&mut preparation);
        Ok(Self {
            mesh,
            dt_s,
            ca,
            cb,
            curl,
            curl_t,
            preparation,
        })
    }

    pub fn zero_state(&self, lanes: usize) -> GenericResult<YeeState<T>> {
        YeeState::zeros(&self.mesh, lanes)
    }

    /// `advance_observed`: one native chunk with optional monitors.
    pub fn advance_observed(
        &self,
        state: &mut YeeState<T>,
        patterns: &[T],
        pulse: Pulse<'_, T>,
        observer: Option<&mut ObservationState<T>>,
        local_pulse: Option<Pulse<'_, T>>,
    ) -> GenericResult<()> {
        check_call(&self.mesh, state, patterns, pulse)?;
        let steps = pulse.steps();
        let lanes = state.lanes;
        let mut bound = match observer {
            Some(o) => Some(o.bind(self.mesh.ne(), lanes, state.step, steps)?),
            None => None,
        };
        if local_pulse.is_some() {
            return Err(GenericError::value(
                "Direct stepping has no separate implicit pulse clock",
            ));
        }
        let op = Explicit {
            h: &self.curl,
            e: &self.curl_t,
            ca: &self.ca,
            cb: &self.cb,
        };
        let outcome = kernel::advance_direct(
            op,
            &mut state.e,
            &mut state.h,
            lanes,
            state.step,
            self.dt_s,
            patterns,
            pulse,
            bound.as_mut(),
        );
        finish(state, outcome, steps)
    }

    pub fn advance(
        &self,
        state: &mut YeeState<T>,
        patterns: &[T],
        pulse: Pulse<'_, T>,
    ) -> GenericResult<()> {
        self.advance_observed(state, patterns, pulse, None, None)
    }

    /// One step with an optional normalized drive (pulse sample one).
    pub fn step(&self, state: &mut YeeState<T>, drive: Option<&[T]>) -> GenericResult<()> {
        let zeros;
        let drive = match drive {
            Some(d) => d,
            None => {
                zeros = vec![T::ZERO; state.e.len()];
                &zeros
            }
        };
        let one = [T::ONE];
        self.advance(
            state,
            drive,
            Pulse {
                values: &one,
                stride: 1,
            },
        )
    }

    /// FP64 diagnostic modified energy (curl in field precision, widened).
    pub fn energy(&self, state: &YeeState<T>) -> Vec<f64> {
        modified_energy(&self.curl, state, self.dt_s)
    }

    /// `collocated_magnetic`: `h - dt/2 C e` (FP64 curl, field arithmetic).
    pub fn collocated_magnetic(&self, state: &YeeState<T>) -> Vec<f64> {
        let e: Vec<f64> = state.e.iter().map(|x| x.to_f64()).collect();
        let ce = self.mesh.curl.matvec_lanes(&e, state.lanes);
        state
            .h
            .iter()
            .zip(ce)
            .map(|(h, c)| h.to_f64() - 0.5 * self.dt_s * c)
            .collect()
    }

    pub fn electric_time_offsets_s(&self) -> Vec<f64> {
        vec![0.; self.mesh.ne()]
    }

    pub fn source_sample_times_s(&self, completed_step: usize) -> Vec<f64> {
        vec![(completed_step as f64 + 0.5) * self.dt_s; self.mesh.ne()]
    }
}
