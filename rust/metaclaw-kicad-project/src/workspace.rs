//! A workspace: files with workspace-relative paths, holding one or more KiCad projects.

use std::collections::BTreeMap;

use crate::error::ProjectError;
use crate::kind::{FileKind, classify};
use crate::path::{self, fold, normalize};

/// Size limits of an import. Every import checks them before it copies or inflates anything it can measure
/// first (declared zip sizes, entry lengths).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Limits {
    /// Files in the workspace (folder entries of an archive do not count).
    pub max_files: usize,
    /// Bytes of one file.
    pub max_file_bytes: u64,
    /// Bytes of all files together.
    pub max_total_bytes: u64,
    /// Bytes of a zip archive or of a manifest's own JSON.
    pub max_archive_bytes: u64,
    /// Bytes of one path.
    pub max_path_bytes: usize,
}

impl Default for Limits {
    /// 20,000 files, 64 MiB per file, 512 MiB in all, 512 MiB per archive, 1,024-byte paths. A large
    /// two-project workspace measured on 2026-11-14 was 85 files and 41.4 MB.
    fn default() -> Self {
        Limits {
            max_files: 20_000,
            max_file_bytes: 64 << 20,
            max_total_bytes: 512 << 20,
            max_archive_bytes: 512 << 20,
            max_path_bytes: 1024,
        }
    }
}

/// Title and description of a workspace that came from an example manifest.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WorkspaceInfo {
    pub id: String,
    pub title: String,
    pub description: String,
}

/// A set of files keyed by normalized path, in byte order of the path.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Workspace {
    files: BTreeMap<String, Vec<u8>>,
    folded: BTreeMap<String, String>,
    total: u64,
    pub info: Option<WorkspaceInfo>,
}

impl Workspace {
    pub fn new() -> Self {
        Self::default()
    }

    /// A workspace from `(path, bytes)` entries. Paths are normalized ([`crate::path::normalize`]); duplicates
    /// (also by case), a path used as a file and as a folder, and every limit are refused.
    pub fn from_entries<P, B>(
        entries: impl IntoIterator<Item = (P, B)>,
        limits: &Limits,
    ) -> Result<Self, ProjectError>
    where
        P: AsRef<str>,
        B: Into<Vec<u8>>,
    {
        let mut ws = Workspace::new();
        for (p, b) in entries {
            ws.insert(p.as_ref(), b.into(), limits)?;
        }
        Ok(ws)
    }

    /// Add a file. Refused when the path is taken (also by case) or a limit is exceeded.
    pub fn insert(
        &mut self,
        path: &str,
        bytes: Vec<u8>,
        limits: &Limits,
    ) -> Result<String, ProjectError> {
        let p = normalize(path).map_err(|e| ProjectError::path(path, e))?;
        if p.len() > limits.max_path_bytes {
            return Err(ProjectError::path(
                path,
                path::PathError::TooLong {
                    path: p,
                    limit: limits.max_path_bytes,
                },
            ));
        }
        let key = fold(&p);
        if let Some(existing) = self.folded.get(&key) {
            return Err(ProjectError::Duplicate {
                path: p,
                existing: existing.clone(),
            });
        }
        self.check_folders(&p)?;
        if self.files.len() >= limits.max_files {
            return Err(ProjectError::TooManyFiles {
                limit: limits.max_files,
            });
        }
        let n = bytes.len() as u64;
        if n > limits.max_file_bytes {
            return Err(ProjectError::FileTooLarge {
                path: p,
                bytes: n,
                limit: limits.max_file_bytes,
            });
        }
        if self.total + n > limits.max_total_bytes {
            return Err(ProjectError::TotalTooLarge {
                bytes: self.total + n,
                limit: limits.max_total_bytes,
            });
        }
        self.total += n;
        self.folded.insert(key, p.clone());
        self.files.insert(p.clone(), bytes);
        Ok(p)
    }

    /// `a` and `a/b` cannot both be files (compared by case-folded path).
    fn check_folders(&self, p: &str) -> Result<(), ProjectError> {
        let key = fold(p);
        let mut folder = path::parent(&key);
        while !folder.is_empty() {
            if let Some(file) = self.folded.get(folder) {
                return Err(ProjectError::FileIsFolder {
                    path: file.clone(),
                    inside: p.to_string(),
                });
            }
            folder = path::parent(folder);
        }
        let prefix = format!("{key}/");
        if let Some((_, inside)) = self
            .folded
            .range(prefix.clone()..)
            .next()
            .filter(|(k, _)| k.starts_with(&prefix))
        {
            return Err(ProjectError::FileIsFolder {
                path: p.to_string(),
                inside: inside.clone(),
            });
        }
        Ok(())
    }

    /// Replace the bytes of an existing file (a save). The per-file limit is not applied: a saved file may grow.
    pub fn replace(&mut self, path: &str, bytes: Vec<u8>) -> Result<(), ProjectError> {
        let Some(slot) = self.files.get_mut(path) else {
            return Err(ProjectError::UnknownFile {
                path: path.to_string(),
            });
        };
        self.total = self.total - slot.len() as u64 + bytes.len() as u64;
        *slot = bytes;
        Ok(())
    }

    pub fn remove(&mut self, path: &str) -> Option<Vec<u8>> {
        let bytes = self.files.remove(path)?;
        self.folded.remove(&fold(path));
        self.total -= bytes.len() as u64;
        Some(bytes)
    }

    pub fn get(&self, path: &str) -> Option<&[u8]> {
        self.files.get(path).map(Vec::as_slice)
    }

    /// The stored path equal to `path` (borrowed from the workspace).
    pub fn key(&self, path: &str) -> Option<&str> {
        self.files.get_key_value(path).map(|(k, _)| k.as_str())
    }

    pub fn contains(&self, path: &str) -> bool {
        self.files.contains_key(path)
    }

    /// The spelling of a path that matches `path` only when case is ignored (for "missing" hints).
    pub fn case_variant(&self, path: &str) -> Option<&str> {
        self.folded
            .get(&fold(path))
            .map(String::as_str)
            .filter(|p| *p != path)
    }

    pub fn paths(&self) -> impl Iterator<Item = &str> {
        self.files.keys().map(String::as_str)
    }

    pub fn files(&self) -> impl Iterator<Item = (&str, &[u8])> {
        self.files.iter().map(|(p, b)| (p.as_str(), b.as_slice()))
    }

    /// Files whose path starts with `folder/` (all files for `""`), in path order.
    pub fn files_in<'a>(&'a self, folder: &str) -> impl Iterator<Item = (&'a str, &'a [u8])> + 'a {
        let folder = folder.to_string();
        let start = if folder.is_empty() {
            String::new()
        } else {
            format!("{folder}/")
        };
        self.files
            .range(start.clone()..)
            .take_while(move |(p, _)| p.starts_with(&start))
            .map(|(p, b)| (p.as_str(), b.as_slice()))
            .filter(move |(p, _)| path::is_inside(p, &folder))
    }

    pub fn len(&self) -> usize {
        self.files.len()
    }

    pub fn is_empty(&self) -> bool {
        self.files.is_empty()
    }

    pub fn total_bytes(&self) -> u64 {
        self.total
    }

    pub fn kind(&self, path: &str) -> FileKind {
        classify(path)
    }

    /// Paths of one kind, in path order.
    pub fn paths_of(&self, kind: FileKind) -> Vec<&str> {
        self.paths().filter(|p| classify(p) == kind).collect()
    }

    /// The files as `(path, bytes)` in path order (copies).
    pub fn to_entries(&self) -> Vec<(String, Vec<u8>)> {
        self.files
            .iter()
            .map(|(p, b)| (p.clone(), b.clone()))
            .collect()
    }

    /// A workspace with only the named files (each must exist).
    pub fn subset<'a>(
        &self,
        paths: impl IntoIterator<Item = &'a str>,
    ) -> Result<Workspace, ProjectError> {
        let mut out = Workspace {
            info: self.info.clone(),
            ..Workspace::default()
        };
        let unlimited = Limits {
            max_files: usize::MAX,
            max_file_bytes: u64::MAX,
            max_total_bytes: u64::MAX,
            max_archive_bytes: u64::MAX,
            max_path_bytes: usize::MAX,
        };
        for p in paths {
            let Some(bytes) = self.files.get(p) else {
                return Err(ProjectError::UnknownFile {
                    path: p.to_string(),
                });
            };
            if !out.contains(p) {
                out.insert(p, bytes.clone(), &unlimited)?;
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refuses_collisions_and_limits() {
        let l = Limits::default();
        let mut ws = Workspace::new();
        ws.insert("a/b.kicad_sch", b"x".to_vec(), &l).unwrap();
        assert!(matches!(
            ws.insert("A/B.kicad_sch", vec![], &l),
            Err(ProjectError::Duplicate { .. })
        ));
        assert!(matches!(
            ws.insert("a\\b.kicad_sch", vec![], &l),
            Err(ProjectError::Duplicate { .. })
        ));
        assert!(matches!(
            ws.insert("a/b.kicad_sch/c", vec![], &l),
            Err(ProjectError::FileIsFolder { .. })
        ));
        assert!(matches!(
            ws.insert("a", vec![], &l),
            Err(ProjectError::FileIsFolder { .. })
        ));
        assert!(matches!(
            ws.insert("../x", vec![], &l),
            Err(ProjectError::Path { .. })
        ));
        assert_eq!(ws.case_variant("A/b.kicad_sch"), Some("a/b.kicad_sch"));
        let small = Limits {
            max_files: 2,
            max_file_bytes: 4,
            max_total_bytes: 6,
            ..Limits::default()
        };
        let mut ws = Workspace::new();
        assert!(matches!(
            ws.insert("x", vec![0; 5], &small),
            Err(ProjectError::FileTooLarge { .. })
        ));
        ws.insert("x", vec![0; 4], &small).unwrap();
        assert!(matches!(
            ws.insert("y", vec![0; 3], &small),
            Err(ProjectError::TotalTooLarge { .. })
        ));
        ws.insert("y", vec![0; 2], &small).unwrap();
        assert!(matches!(
            ws.insert("z", vec![], &small),
            Err(ProjectError::TooManyFiles { .. })
        ));
        assert_eq!(ws.total_bytes(), 6);
        ws.replace("y", vec![1; 10]).unwrap();
        assert_eq!(ws.total_bytes(), 14);
        ws.remove("x");
        assert_eq!(ws.total_bytes(), 10);
    }
}
