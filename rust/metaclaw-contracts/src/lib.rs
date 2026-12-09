//! Versioned local contracts. These types do not confer scientific qualification.
#![forbid(unsafe_code)]

pub mod hemisphere;
pub mod materials;
pub mod native_quantity;
pub mod touchstone;
pub mod yaml_output;

use serde::{Deserialize, Serialize};
use std::{fmt, path::PathBuf};

/// Stable error categories shared by local clients and workers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorCode {
    InvalidInput,
    Unsupported,
    OwnershipMismatch,
    ProtocolMismatch,
    ResourceUnavailable,
    NativeFailure,
    UnknownCompletion,
    Cancelled,
    CleanupFailed,
    Io,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ApiError {
    pub code: ErrorCode,
    pub message: String,
}

impl ApiError {
    pub fn new(code: ErrorCode, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }
    pub fn invalid(message: impl Into<String>) -> Self {
        Self::new(ErrorCode::InvalidInput, message)
    }
}
impl fmt::Display for ApiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}: {}", self.code, self.message)
    }
}
impl std::error::Error for ApiError {}
impl From<std::io::Error> for ApiError {
    fn from(value: std::io::Error) -> Self {
        Self::new(ErrorCode::Io, value.to_string())
    }
}
impl From<serde_json::Error> for ApiError {
    fn from(value: serde_json::Error) -> Self {
        Self::new(ErrorCode::ProtocolMismatch, value.to_string())
    }
}

/// Finite, nonnegative duration. Serialization cannot introduce NaN or infinity.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(try_from = "f64", into = "f64")]
pub struct Seconds(f64);
impl Seconds {
    pub fn new(value: f64) -> Result<Self, ApiError> {
        Self::try_from(value)
    }
    pub fn get(self) -> f64 {
        self.0
    }
}
impl TryFrom<f64> for Seconds {
    type Error = ApiError;
    fn try_from(value: f64) -> Result<Self, Self::Error> {
        if value.is_finite() && value >= 0.0 {
            Ok(Self(value))
        } else {
            Err(ApiError::invalid("duration must be finite and nonnegative"))
        }
    }
}
impl From<Seconds> for f64 {
    fn from(value: Seconds) -> Self {
        value.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "f64", into = "f64")]
pub struct Hertz(f64);
impl Hertz {
    pub fn new(value: f64) -> Result<Self, ApiError> {
        Self::try_from(value)
    }
    pub fn get(self) -> f64 {
        self.0
    }
}
impl TryFrom<f64> for Hertz {
    type Error = ApiError;
    fn try_from(value: f64) -> Result<Self, Self::Error> {
        if value.is_finite() && value > 0.0 {
            Ok(Self(value))
        } else {
            Err(ApiError::invalid(
                "frequency must be finite and positive Hz",
            ))
        }
    }
}
impl From<Hertz> for f64 {
    fn from(value: Hertz) -> Self {
        value.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "[f64; 2]", into = "[f64; 2]")]
pub struct ComplexValue {
    re: f64,
    im: f64,
}
impl ComplexValue {
    pub fn new(re: f64, im: f64) -> Result<Self, ApiError> {
        [re, im].try_into()
    }
    pub fn components(self) -> [f64; 2] {
        self.into()
    }
}
impl TryFrom<[f64; 2]> for ComplexValue {
    type Error = ApiError;
    fn try_from(value: [f64; 2]) -> Result<Self, Self::Error> {
        if value.iter().all(|v| v.is_finite()) {
            Ok(Self {
                re: value[0],
                im: value[1],
            })
        } else {
            Err(ApiError::invalid("complex scientific value must be finite"))
        }
    }
}
impl From<ComplexValue> for [f64; 2] {
    fn from(value: ComplexValue) -> Self {
        [value.re, value.im]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionKind {
    PlanOnly,
    FreshSolve,
    ExtractionOnly,
    SoftwareDiagnostic,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OwnerIdentity {
    pub case_id: String,
    pub run_id: String,
    pub source_id: String,
    pub output_scope_id: String,
}
impl OwnerIdentity {
    pub fn validate(&self) -> Result<(), ApiError> {
        for (name, value) in [
            ("case_id", &self.case_id),
            ("run_id", &self.run_id),
            ("source_id", &self.source_id),
            ("output_scope_id", &self.output_scope_id),
        ] {
            if value.trim().is_empty() || value.chars().any(char::is_control) {
                return Err(ApiError::invalid(format!(
                    "{name} must be nonempty without control characters"
                )));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArtifactRef {
    pub role: String,
    pub path: PathBuf,
    pub owner: OwnerIdentity,
    pub size_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PhaseInterval {
    pub name: String,
    pub start_s: Seconds,
    pub end_s: Seconds,
}
impl PhaseInterval {
    pub fn new(name: impl Into<String>, start_s: f64, end_s: f64) -> Result<Self, ApiError> {
        let value = Self {
            name: name.into(),
            start_s: start_s.try_into()?,
            end_s: end_s.try_into()?,
        };
        value.validate()?;
        Ok(value)
    }
    pub fn validate(&self) -> Result<(), ApiError> {
        if self.name.is_empty() || self.end_s < self.start_s {
            Err(ApiError::invalid("invalid phase interval"))
        } else {
            Ok(())
        }
    }
    pub fn duration_s(&self) -> f64 {
        self.end_s.get() - self.start_s.get()
    }
}

/// Cleanup is a separate receipt; worker exit cannot assert vendor/GPU cleanup.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CleanupReceipt {
    pub worker_reaped: bool,
    pub cancellation_requested: bool,
    pub forced_root_termination: bool,
    pub descendant_cleanup_verified: bool,
    pub gpu_completion_verified: bool,
    pub duration_s: Seconds,
    pub limitations: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScalarType {
    F32,
    F64,
    Complex32,
    Complex64,
}
impl ScalarType {
    pub fn bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F64 | Self::Complex32 => 8,
            Self::Complex64 => 16,
        }
    }
}

/// Checks allocation arithmetic before allocating or crossing a foreign boundary.
pub fn checked_array_bytes(shape: &[usize], dtype: ScalarType) -> Result<usize, ApiError> {
    if shape.is_empty() || shape.contains(&0) {
        return Err(ApiError::invalid("shape must have nonzero extents"));
    }
    shape
        .iter()
        .try_fold(dtype.bytes(), |size, n| size.checked_mul(*n))
        .ok_or_else(|| ApiError::invalid("array byte count overflows address space"))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn units_reject_nonphysical_values() {
        for x in [f64::NAN, f64::INFINITY, -1.0] {
            assert!(Seconds::new(x).is_err());
            assert!(Hertz::new(x).is_err());
        }
        assert!(Hertz::new(0.0).is_err());
        assert!(Seconds::new(0.0).is_ok());
        assert!(serde_json::from_str::<Seconds>("-1").is_err());
        assert!(serde_json::from_str::<Hertz>("0").is_err());
    }
    #[test]
    fn complex_round_trip() {
        let value = ComplexValue::new(0.3, -0.04).unwrap();
        assert_eq!(
            serde_json::from_str::<ComplexValue>(&serde_json::to_string(&value).unwrap()).unwrap(),
            value
        );
        assert!(ComplexValue::new(f64::NAN, 0.0).is_err());
    }
    #[test]
    fn allocation_overflow_rejected() {
        assert_eq!(
            checked_array_bytes(&[2, 3, 4], ScalarType::Complex64).unwrap(),
            384
        );
        assert!(checked_array_bytes(&[usize::MAX, 2], ScalarType::F32).is_err());
        assert!(checked_array_bytes(&[0], ScalarType::F32).is_err());
    }
    #[test]
    fn unknown_states_are_errors() {
        assert!(serde_json::from_str::<ExecutionKind>("\"cached_solve\"").is_err());
        assert!(PhaseInterval::new("backwards", 3.0, 1.0).is_err());
    }
}
