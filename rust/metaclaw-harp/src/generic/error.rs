//! Refusal kinds of the generic route, mirroring the Python exception classes.
//!
//! Python raises `ValueError`, `MemoryError`, `ArithmeticError`,
//! `FileExistsError` and `OSError`; the message text is retained so callers
//! and parity tests can match the same refusal reasons.
use core::fmt;

#[derive(Clone, Debug, PartialEq)]
pub enum GenericError {
    /// Python `ValueError`/`TypeError`: invalid input or failed admission.
    Value(String),
    /// Python `MemoryError`: a declared bounded-resource admission failed.
    Memory(String),
    /// Python `ArithmeticError`/`FloatingPointError`: nonfinite propagation.
    Arithmetic(String),
    /// Python `FileExistsError`/`OSError`: artifact boundary failure.
    Io(String),
}

impl GenericError {
    pub fn value(message: impl Into<String>) -> Self {
        Self::Value(message.into())
    }
    pub fn memory(message: impl Into<String>) -> Self {
        Self::Memory(message.into())
    }
    pub fn arithmetic(message: impl Into<String>) -> Self {
        Self::Arithmetic(message.into())
    }
    pub fn io(message: impl Into<String>) -> Self {
        Self::Io(message.into())
    }
    pub fn message(&self) -> &str {
        match self {
            Self::Value(m) | Self::Memory(m) | Self::Arithmetic(m) | Self::Io(m) => m,
        }
    }
    pub fn is_value(&self) -> bool {
        matches!(self, Self::Value(_))
    }
}

impl fmt::Display for GenericError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Value(m) => write!(f, "ValueError: {m}"),
            Self::Memory(m) => write!(f, "MemoryError: {m}"),
            Self::Arithmetic(m) => write!(f, "ArithmeticError: {m}"),
            Self::Io(m) => write!(f, "OSError: {m}"),
        }
    }
}

impl std::error::Error for GenericError {}

impl From<crate::local_coupling::dense::LocalError> for GenericError {
    fn from(e: crate::local_coupling::dense::LocalError) -> Self {
        use crate::local_coupling::dense::LocalError;
        match e {
            LocalError::Value(m) => Self::Value(m.into()),
            LocalError::Memory(m) => Self::Memory(m.into()),
            LocalError::Arithmetic(m) => Self::Arithmetic(m.into()),
        }
    }
}

impl From<std::io::Error> for GenericError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e.to_string())
    }
}

pub type GenericResult<T> = Result<T, GenericError>;
