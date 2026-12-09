use std::fmt;

use crate::path::PathError;

/// Everything that can refuse an import, an export or a session step. Every variant says which file and why.
#[derive(Debug, Clone, PartialEq)]
pub enum ProjectError {
    Path {
        path: String,
        error: PathError,
    },
    /// Two entries with the same path, or with paths that differ only in case.
    Duplicate {
        path: String,
        existing: String,
    },
    /// A path is also used as a folder of another entry (`a` and `a/b`).
    FileIsFolder {
        path: String,
        inside: String,
    },
    TooManyFiles {
        limit: usize,
    },
    FileTooLarge {
        path: String,
        bytes: u64,
        limit: u64,
    },
    TotalTooLarge {
        bytes: u64,
        limit: u64,
    },
    ArchiveTooLarge {
        bytes: u64,
        limit: u64,
    },
    /// The bytes are not a zip archive (no end-of-central-directory record).
    NotZip,
    Zip64,
    MultiDisk,
    Encrypted {
        path: String,
    },
    SymbolicLink {
        path: String,
    },
    UnsupportedCompression {
        path: String,
        method: u16,
    },
    /// A structural error in an archive: offsets, lengths, signatures, data that does not inflate or whose CRC
    /// does not match.
    CorruptArchive {
        reason: String,
    },
    Manifest {
        reason: String,
    },
    /// A file the manifest lists was not supplied.
    ManifestFileMissing {
        path: String,
    },
    /// A file was supplied that the manifest does not list.
    ManifestFileUnlisted {
        path: String,
    },
    UnknownFile {
        path: String,
    },
    UnknownProject {
        name: String,
    },
    /// A KiCad document that does not parse.
    Parse {
        path: String,
        message: String,
        offset: usize,
        line: usize,
    },
    /// A `.kicad_pro` or manifest that is not valid JSON.
    Json {
        path: String,
        message: String,
        offset: usize,
    },
    Session {
        message: String,
    },
    /// An export option outside what the format can hold (for example a zip timestamp before 1980).
    Export {
        reason: String,
    },
}

impl fmt::Display for ProjectError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use ProjectError::*;
        match self {
            Path { error, .. } => write!(f, "{error}"),
            Duplicate { path, existing } if path == existing => write!(f, "{path:?} occurs twice"),
            Duplicate { path, existing } => {
                write!(
                    f,
                    "{path:?} and {existing:?} differ only in case; a folder cannot hold both"
                )
            }
            FileIsFolder { path, inside } => {
                write!(f, "{path:?} is a file and also the folder of {inside:?}")
            }
            TooManyFiles { limit } => write!(f, "more than {limit} files"),
            FileTooLarge { path, bytes, limit } => {
                write!(
                    f,
                    "{path:?} has {bytes} bytes; the limit for one file is {limit}"
                )
            }
            TotalTooLarge { bytes, limit } => {
                write!(
                    f,
                    "the files hold {bytes} bytes together; the limit is {limit}"
                )
            }
            ArchiveTooLarge { bytes, limit } => {
                write!(f, "the archive has {bytes} bytes; the limit is {limit}")
            }
            NotZip => write!(f, "not a zip archive (no end of central directory record)"),
            Zip64 => write!(f, "zip64 archives are not accepted"),
            MultiDisk => write!(f, "archives split over several disks are not accepted"),
            Encrypted { path } => write!(
                f,
                "{path:?} is encrypted; encrypted archives are not accepted"
            ),
            SymbolicLink { path } => {
                write!(f, "{path:?} is a symbolic link; links are not accepted")
            }
            UnsupportedCompression { path, method } => write!(
                f,
                "{path:?} uses compression method {method}; only stored (0) and deflate (8) are accepted"
            ),
            CorruptArchive { reason } => write!(f, "damaged zip archive: {reason}"),
            Manifest { reason } => write!(f, "example manifest: {reason}"),
            ManifestFileMissing { path } => {
                write!(f, "the manifest lists {path:?}, which was not supplied")
            }
            ManifestFileUnlisted { path } => write!(f, "{path:?} is not listed in the manifest"),
            UnknownFile { path } => write!(f, "{path:?} is not in the workspace"),
            UnknownProject { name } => write!(f, "no project {name:?} in the workspace"),
            Parse {
                path,
                message,
                line,
                ..
            } => write!(f, "{path}:{line}: {message}"),
            Json {
                path,
                message,
                offset,
            } => write!(f, "{path}: {message} at byte {offset}"),
            Session { message } => write!(f, "{message}"),
            Export { reason } => write!(f, "{reason}"),
        }
    }
}

impl std::error::Error for ProjectError {}

impl ProjectError {
    pub(crate) fn path(path: &str, error: PathError) -> Self {
        ProjectError::Path {
            path: path.to_string(),
            error,
        }
    }

    pub(crate) fn corrupt(reason: impl Into<String>) -> Self {
        ProjectError::CorruptArchive {
            reason: reason.into(),
        }
    }

    pub(crate) fn manifest(reason: impl Into<String>) -> Self {
        ProjectError::Manifest {
            reason: reason.into(),
        }
    }
}
