//! Fixed-extent opt-in diagnostic publication, independent of device equations.
use super::*;
use metaclaw_circuit::numerics::diagnostics::{DiagnosticSession, ErrorEvidence, MAX_BYTES};
use std::io::{Seek, SeekFrom, Write};
#[path = "periodic_diagnostics/compact.rs"]
mod compact;
pub const PROFILE_SCHEMA: &str = "metaclaw.periodic-existing-work-profile/2";
pub const PROFILE_BYTES: usize = 4 * 1024 * 1024;
pub struct Files {
    trace: fs::File,
    profile: fs::File,
    profile_buffer: std::cell::RefCell<Vec<u8>>,
}
#[derive(Clone, Debug, Serialize)]
pub struct Status {
    pub trace_finalized: bool,
    pub profile_finalized: bool,
    pub evidence_complete: bool,
    pub refusal: Option<String>,
    pub qualification_claim: bool,
}
fn reserve(path: &Path, bytes: usize) -> Result<fs::File> {
    let mut f = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| invalid(&e.to_string()))?;
    let spaces = [b' '; 4096];
    for _ in 0..bytes / 4096 {
        f.write_all(&spaces).map_err(|e| invalid(&e.to_string()))?;
    }
    f.sync_all().map_err(|e| invalid(&e.to_string()))?;
    Ok(f)
}
fn finish(file: &fs::File, extent: usize, bytes: &[u8]) -> Result<()> {
    if bytes.len() > extent
        || file.metadata().map_err(|e| invalid(&e.to_string()))?.len() != extent as u64
    {
        return Err(Error::Budget);
    }
    let mut f = file;
    f.seek(SeekFrom::Start(0))
        .map_err(|e| invalid(&e.to_string()))?;
    f.write_all(bytes).map_err(|e| invalid(&e.to_string()))?;
    let spaces = [b' '; 4096];
    let mut left = extent - bytes.len();
    while left > 0 {
        let n = left.min(spaces.len());
        f.write_all(&spaces[..n])
            .map_err(|e| invalid(&e.to_string()))?;
        left -= n;
    }
    f.sync_all().map_err(|e| invalid(&e.to_string()))
}
struct Limited<'a> {
    bytes: &'a mut Vec<u8>,
}
impl std::io::Write for Limited<'_> {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        if b.len() > PROFILE_BYTES.saturating_sub(self.bytes.len()) {
            return Err(std::io::Error::other("profile diagnostic extent"));
        }
        self.bytes.extend_from_slice(b);
        Ok(b.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}
#[derive(Serialize)]
pub struct ProfileWitness<'a> {
    pub schema: &'static str,
    pub source_binding: Option<&'a Value>,
    pub operation_profile: Option<&'a profile::OperationProfile>,
    pub last_admission_context: Option<&'a Value>,
    #[serde(rename = "fresh_initialization_C_G")]
    pub fresh_initialization_c_g: &'a [Value],
    pub primary_math_error: Option<&'a ErrorEvidence>,
    pub missing_profile_is_unobserved: bool,
}
impl Files {
    pub fn new(dir: &Path) -> Result<Self> {
        let mut buffer = Vec::new();
        buffer
            .try_reserve_exact(PROFILE_BYTES)
            .map_err(|_| Error::Budget)?;
        Ok(Self {
            trace: reserve(&dir.join("NEWTON_DIAGNOSTICS.json"), MAX_BYTES)?,
            profile: reserve(&dir.join("FAILURE_OR_SUCCESS_PROFILE.json"), PROFILE_BYTES)?,
            profile_buffer: std::cell::RefCell::new(buffer),
        })
    }
    pub fn capture(&self, session: &DiagnosticSession, witness: &ProfileWitness<'_>) -> Status {
        let mut status = Status {
            trace_finalized: false,
            profile_finalized: false,
            evidence_complete: session.complete()
                && !witness.missing_profile_is_unobserved
                && witness
                    .primary_math_error
                    .is_none_or(|e| !e.message_truncated),
            refusal: None,
            qualification_claim: false,
        };
        match session.snapshot_bytes() {
            Ok(bytes) => match finish(&self.trace, MAX_BYTES, &bytes) {
                Ok(()) => status.trace_finalized = true,
                Err(e) => status.refusal = Some(e.to_string()),
            },
            Err(e) => {
                status.evidence_complete = false;
                status.refusal = Some(e.to_string());
                let fallback = json!({"schema":"metaclaw.newton-periodic-diagnostics/1","status":"incomplete_serialization_budget","complete":false,"primary_math_error":witness.primary_math_error,"qualification_claim":false});
                if let Ok(bytes) = serde_json::to_vec(&fallback) {
                    status.trace_finalized = finish(&self.trace, MAX_BYTES, &bytes).is_ok();
                }
            }
        }
        let mut buffer = self.profile_buffer.borrow_mut();
        buffer.clear();
        let encoded = compact::Witness::new(witness).and_then(|value| {
            serde_json::to_writer(&mut Limited { bytes: &mut buffer }, &value).map_err(|e| {
                if e.is_io() {
                    Error::Budget
                } else {
                    invalid(&e.to_string())
                }
            })
        });
        if let Err(error) = encoded {
            status.evidence_complete = false;
            status.refusal = Some(format!(
                "profile/C-G diagnostic serialization refused: {error}"
            ));
            buffer.clear();
            let reason = if matches!(error, Error::Budget) {
                "profile_overflow_no_recomputation"
            } else {
                "profile_encoding_refused"
            };
            let fallback = json!({"schema":"metaclaw.periodic-existing-work-profile/1","complete":false,"status":reason,"primary_math_error":witness.primary_math_error,"qualification_claim":false});
            if serde_json::to_writer(&mut Limited { bytes: &mut buffer }, &fallback).is_err() {
                status.profile_finalized = false;
                return status;
            }
        }
        match finish(&self.profile, PROFILE_BYTES, &buffer) {
            Ok(()) => status.profile_finalized = true,
            Err(e) => {
                status.evidence_complete = false;
                status.refusal = Some(e.to_string());
            }
        }
        status.evidence_complete &= status.trace_finalized && status.profile_finalized;
        status
    }
}
/// An original mathematical error always takes precedence over diagnostic IO.
pub fn preserve_primary<T>(outcome: Result<T>, status: &Status) -> Result<T> {
    match outcome {
        Err(e) => Err(e),
        Ok(value) => {
            if status.evidence_complete {
                Ok(value)
            } else {
                Err(Error::Unsupported("incomplete/refused diagnostic publication; mathematical success is not admitted by this diagnostic action".into()))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    pub(super) fn directory() -> std::path::PathBuf {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tmp")
            .join(format!(
                "metaclaw-diag-json-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
        fs::create_dir(&path).unwrap();
        path
    }
    pub(super) fn clean(files: Files, path: &Path) {
        drop(files);
        fs::remove_file(path.join("NEWTON_DIAGNOSTICS.json")).unwrap();
        fs::remove_file(path.join("FAILURE_OR_SUCCESS_PROFILE.json")).unwrap();
        fs::remove_dir(path).unwrap();
    }
    #[test]
    fn actual_json_extents_roundtrip_and_both_serialization_caps_fail_closed() {
        let path = directory();
        let files = Files::new(&path).unwrap();
        let session = DiagnosticSession::new(1, Default::default()).unwrap();
        metaclaw_circuit::numerics::solve_newton_with_jacobian_observed(
            &[0.],
            &Default::default(),
            |x| Ok(vec![x[0] - 1.]),
            |_| Ok(nalgebra::DMatrix::identity(1, 1)),
            &session,
        )
        .unwrap();
        let source = json!({"manufactured_source_test_only":true});
        let profile = profile::OperationProfile::default();
        let mut witness = ProfileWitness {
            schema: PROFILE_SCHEMA,
            source_binding: Some(&source),
            operation_profile: Some(&profile),
            last_admission_context: None,
            fresh_initialization_c_g: &[],
            primary_math_error: None,
            missing_profile_is_unobserved: false,
        };
        let status = files.capture(&session, &witness);
        assert!(status.evidence_complete);
        let trace: Value =
            serde_json::from_slice(&fs::read(path.join("NEWTON_DIAGNOSTICS.json")).unwrap())
                .unwrap();
        assert_eq!(trace["counts"]["newton_successes"], 1);
        assert_eq!(trace["qualification_claim"], false);
        let saved: Value = serde_json::from_slice(
            &fs::read(path.join("FAILURE_OR_SUCCESS_PROFILE.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(saved["source_binding"], source);
        let oversized = json!({"test_padding":"x".repeat(PROFILE_BYTES)});
        witness.source_binding = Some(&oversized);
        let status = files.capture(&session, &witness);
        assert!(!status.evidence_complete);
        assert!(status.profile_finalized);
        let saved: Value = serde_json::from_slice(
            &fs::read(path.join("FAILURE_OR_SUCCESS_PROFILE.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(saved["status"], "profile_overflow_no_recomputation");
        witness.source_binding = Some(&source);
        let tiny = DiagnosticSession::new(
            1,
            metaclaw_circuit::numerics::diagnostics::DiagnosticLimits {
                maximum_bytes: 64,
                ..Default::default()
            },
        )
        .unwrap();
        let status = files.capture(&tiny, &witness);
        assert!(!status.evidence_complete);
        assert!(status.trace_finalized);
        let saved: Value =
            serde_json::from_slice(&fs::read(path.join("NEWTON_DIAGNOSTICS.json")).unwrap())
                .unwrap();
        assert_eq!(saved["status"], "incomplete_serialization_budget");
        assert_eq!(files.trace.metadata().unwrap().len(), MAX_BYTES as u64);
        assert_eq!(
            files.profile.metadata().unwrap().len(),
            PROFILE_BYTES as u64
        );
        assert!(preserve_primary(Ok(()), &status).is_err());
        clean(files, &path);
    }
    #[test]
    fn real_extent_refusal_preserves_primary_error() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tmp")
            .join(format!(
                "metaclaw-diagnostic-io-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
        fs::create_dir(&path).unwrap();
        let files = Files::new(&path).unwrap();
        files.trace.set_len(1).unwrap();
        let session = DiagnosticSession::new(1, Default::default()).unwrap();
        let primary = ErrorEvidence::bounded(&Error::NonConverged {
            stage: "original".into(),
            residual: 3.,
        })
        .unwrap();
        let witness = ProfileWitness {
            schema: PROFILE_SCHEMA,
            source_binding: None,
            operation_profile: None,
            last_admission_context: None,
            fresh_initialization_c_g: &[],
            primary_math_error: Some(&primary),
            missing_profile_is_unobserved: true,
        };
        let status = files.capture(&session, &witness);
        assert!(!status.evidence_complete);
        let error = preserve_primary::<()>(
            Err(Error::NonConverged {
                stage: "original".into(),
                residual: 3.,
            }),
            &status,
        )
        .unwrap_err();
        assert!(
            matches!(error,Error::NonConverged{stage,residual}if stage=="original"&&residual==3.)
        );
        assert_eq!(files.trace.metadata().unwrap().len(), 1);
        assert_eq!(
            files.profile.metadata().unwrap().len(),
            PROFILE_BYTES as u64
        );
        drop(files);
        fs::remove_file(path.join("NEWTON_DIAGNOSTICS.json")).unwrap();
        fs::remove_file(path.join("FAILURE_OR_SUCCESS_PROFILE.json")).unwrap();
        fs::remove_dir(&path).unwrap();
    }
}
