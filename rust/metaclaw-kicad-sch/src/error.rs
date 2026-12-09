use std::fmt;

/// A schematic that cannot be read or a project whose hierarchy cannot be built.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SchError {
    pub message: String,
    /// The project-relative file the problem is in, when known.
    pub file: Option<String>,
}

impl SchError {
    pub fn new(message: impl Into<String>) -> SchError {
        SchError {
            message: message.into(),
            file: None,
        }
    }
    pub fn in_file(message: impl Into<String>, file: &str) -> SchError {
        SchError {
            message: message.into(),
            file: Some(file.to_string()),
        }
    }
}

impl fmt::Display for SchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.file {
            Some(file) => write!(f, "{file}: {}", self.message),
            None => f.write_str(&self.message),
        }
    }
}

impl std::error::Error for SchError {}
