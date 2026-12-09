//! Bounded monitor observations shared by the native chunk loops
//! (`observations.py`). Monitors are electric states; the DFT convention is
//! `Integral E(t) exp(-i omega t) dt` at each monitor's actual E timestamp.
use super::error::{GenericError, GenericResult};
use super::kernel::Observer;
use super::mesh::YeeMesh;
use crate::local_coupling::scalar::Real;
use serde_json::{Value, json};

pub const CONVENTION: &str = "Integral E(t) exp(-i omega t) dt at actual E observation timestamps";
pub const OUTPUT_CEILING_BYTES: usize = 8 * 1024 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Spectral {
    Complex64,
    Complex128,
}
impl Spectral {
    pub fn parse(text: &str) -> GenericResult<Self> {
        match text {
            "complex64" => Ok(Self::Complex64),
            "complex128" => Ok(Self::Complex128),
            _ => Err(GenericError::value(
                "Explicit complex64 or complex128 spectral precision required",
            )),
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Complex64 => "complex64",
            Self::Complex128 => "complex128",
        }
    }
    pub fn bytes(self) -> usize {
        match self {
            Self::Complex64 => 8,
            Self::Complex128 => 16,
        }
    }
    /// The spectral precision matching a field precision.
    pub fn for_field<T: Real>() -> Self {
        if T::BYTES == 4 {
            Self::Complex64
        } else {
            Self::Complex128
        }
    }
}

/// Monitor state. `dft` holds interleaved (re, im) in `(f, m, lane)` order in
/// field precision (the native accumulator); `spectral` records the declared
/// precision, which the native binding requires to match the field.
#[derive(Clone, Debug, PartialEq)]
pub struct ObservationState<T> {
    pub indices: Vec<usize>,
    pub scales: Vec<T>,
    pub frequencies_hz: Vec<f64>,
    pub dft: Vec<T>,
    pub history: Option<Vec<T>>,
    pub history_steps: usize,
    pub offsets_steps: Vec<f64>,
    pub lanes: usize,
    pub spectral: Spectral,
}

impl<T: Real> ObservationState<T> {
    pub fn create(
        mesh: &YeeMesh,
        indices: &[usize],
        frequencies_hz: &[f64],
        lanes: usize,
        total_steps: usize,
        offsets_steps: Option<&[f64]>,
        spectral: Option<Spectral>,
    ) -> GenericResult<Self> {
        let mut seen = std::collections::BTreeSet::new();
        if indices.iter().any(|&i| i >= mesh.ne() || !seen.insert(i)) {
            return Err(GenericError::value(
                "Unique bounded observation indices required",
            ));
        }
        if frequencies_hz.iter().any(|f| !f.is_finite() || *f <= 0.) {
            return Err(GenericError::value(
                "Positive finite observation frequencies required",
            ));
        }
        if lanes < 1 {
            return Err(GenericError::value(
                "Finite observation lane/horizon dimensions required",
            ));
        }
        let offsets = offsets_steps.map_or_else(|| vec![0.; indices.len()], <[f64]>::to_vec);
        if offsets.len() != indices.len() || offsets.iter().any(|x| !x.is_finite()) {
            return Err(GenericError::value(
                "One finite clock offset per observation required",
            ));
        }
        let spectral = spectral.unwrap_or_else(Spectral::for_field::<T>);
        let dft_bytes = frequencies_hz.len() * indices.len() * lanes * spectral.bytes();
        let history_bytes = total_steps * indices.len() * lanes * T::BYTES;
        if dft_bytes + history_bytes > OUTPUT_CEILING_BYTES {
            return Err(GenericError::memory(
                "Observation outputs alone exceed the 8 GiB admission ceiling",
            ));
        }
        Ok(Self {
            indices: indices.to_vec(),
            scales: indices
                .iter()
                .map(|&i| T::from_f64(1. / mesh.electric_mass[i].sqrt()))
                .collect(),
            frequencies_hz: frequencies_hz.to_vec(),
            dft: vec![T::ZERO; 2 * frequencies_hz.len() * indices.len() * lanes],
            history: (total_steps > 0).then(|| vec![T::ZERO; total_steps * indices.len() * lanes]),
            history_steps: total_steps,
            offsets_steps: offsets,
            lanes,
            spectral,
        })
    }

    pub fn dft_bytes(&self) -> usize {
        self.frequencies_hz.len() * self.indices.len() * self.lanes * self.spectral.bytes()
    }
    pub fn history_bytes(&self) -> usize {
        self.history.as_ref().map_or(0, |h| h.len() * T::BYTES)
    }

    /// `(real, imag)` as FP64 arrays in `(f, m, lane)` order.
    pub fn dft_parts(&self) -> (Vec<f64>, Vec<f64>) {
        (
            self.dft.iter().step_by(2).map(|x| x.to_f64()).collect(),
            self.dft
                .iter()
                .skip(1)
                .step_by(2)
                .map(|x| x.to_f64())
                .collect(),
        )
    }

    pub fn metadata(&self) -> Value {
        json!({
            "field_dtype": T::NAME, "spectral_dtype": self.spectral.name(),
            "phase_clock_precision": "float64", "dft_bytes": self.dft_bytes(),
            "history_bytes": self.history_bytes(), "convention": CONVENTION
        })
    }

    /// Native binding (`yee_native._observer`): the spectral accumulator must
    /// be in field precision and the history must cover the absolute range.
    pub fn bind(
        &mut self,
        ne: usize,
        lanes: usize,
        start: usize,
        steps: usize,
    ) -> GenericResult<Observer<'_, T>> {
        if self.indices.iter().any(|&i| i >= ne)
            || self.scales.iter().any(|x| !x.is_finite())
            || self.frequencies_hz.iter().any(|x| !x.is_finite())
            || self.offsets_steps.iter().any(|x| !x.is_finite())
            || self.spectral != Spectral::for_field::<T>()
            || lanes != self.lanes
        {
            return Err(GenericError::value(
                "Observer indices/scales/clocks/spectral precision or dimensions disagree",
            ));
        }
        if self.history.is_some() && self.history_steps < start + steps {
            return Err(GenericError::value(
                "Writable state-precision observation history must cover the absolute step range",
            ));
        }
        Ok(Observer {
            indices: &self.indices,
            scales: &self.scales,
            frequencies_hz: &self.frequencies_hz,
            offsets_steps: &self.offsets_steps,
            dft: &mut self.dft,
            history: self.history.as_deref_mut(),
        })
    }
}
