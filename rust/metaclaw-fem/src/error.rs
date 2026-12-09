//! Error type shared by every module.

/// Failure classes. `Invalid`: the caller broke a documented contract.
/// `Refused`: admitted input exceeds an explicit limit or precondition.
/// `Numerical`: singular, nonfinite or non-converged arithmetic.
/// `Geometry`: a mesher could not produce a valid mesh.
#[derive(Clone, Debug, PartialEq)]
pub enum FemError {
    Invalid(String),
    Refused(String),
    Numerical(String),
    Geometry(String),
    Io(String),
    Cancelled,
}

impl core::fmt::Display for FemError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Invalid(m) => write!(f, "invalid input: {m}"),
            Self::Refused(m) => write!(f, "refused: {m}"),
            Self::Numerical(m) => write!(f, "numerical failure: {m}"),
            Self::Geometry(m) => write!(f, "geometry failure: {m}"),
            Self::Io(m) => write!(f, "io failure: {m}"),
            Self::Cancelled => write!(f, "cancelled"),
        }
    }
}

impl std::error::Error for FemError {}

impl From<std::io::Error> for FemError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e.to_string())
    }
}

pub type Result<T> = std::result::Result<T, FemError>;
