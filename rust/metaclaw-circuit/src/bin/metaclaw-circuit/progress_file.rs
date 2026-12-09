//! Private diagnostic sink. Fixed extent, bounded stack encoder, no fallback.
use metaclaw_circuit::{Error, Result, hb::ProgressRecord};
use std::{
    fs::{File, OpenOptions},
    io::{Cursor, Seek, SeekFrom, Write},
    path::Path,
};

pub const RECORD_BYTES: usize = 4096;
pub const FILE_BYTES: u64 = (RECORD_BYTES * metaclaw_circuit::hb::MAX_PROGRESS_RECORDS) as u64;
pub struct ProgressFile {
    file: File,
    written: usize,
    offset: u64,
}
fn io_error(error: impl std::fmt::Display) -> Error {
    Error::InvalidInput(format!("HB progress IO refused: {error}"))
}
impl ProgressFile {
    pub fn create(path: &Path) -> Result<Self> {
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(path)
            .map_err(io_error)?;
        // The allocated remainder is whitespace, so complete records remain
        // ordinary JSONL even while the process is running or after a timeout.
        let spaces = [b' '; RECORD_BYTES];
        for _ in 0..metaclaw_circuit::hb::MAX_PROGRESS_RECORDS {
            file.write_all(&spaces).map_err(io_error)?;
        }
        file.sync_all().map_err(io_error)?;
        file.seek(SeekFrom::Start(0)).map_err(io_error)?;
        Ok(Self {
            file,
            written: 0,
            offset: 0,
        })
    }
    pub fn write_record(&mut self, record: &ProgressRecord<'_>) -> Result<()> {
        record.validate()?;
        if self.written >= metaclaw_circuit::hb::MAX_PROGRESS_RECORDS
            || self.file.metadata().map_err(io_error)?.len() != FILE_BYTES
        {
            return Err(Error::InvalidInput(
                "HB progress extent/record cap refused".into(),
            ));
        }
        let mut buffer = [0u8; RECORD_BYTES];
        let mut cursor = Cursor::new(&mut buffer[..RECORD_BYTES - 1]);
        serde_json::to_writer(&mut cursor, record).map_err(io_error)?;
        let length = usize::try_from(cursor.position()).map_err(io_error)?;
        let end = self
            .offset
            .checked_add(length as u64 + 1)
            .ok_or(Error::Budget)?;
        if end > FILE_BYTES {
            return Err(Error::Budget);
        }
        buffer[length] = b'\n';
        self.file.write_all(&buffer[..=length]).map_err(io_error)?;
        self.file.sync_data().map_err(io_error)?;
        self.offset = end;
        self.written += 1;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use metaclaw_circuit::hb::{self, ProgressEvent};
    struct Scratch(std::path::PathBuf);
    impl Scratch {
        fn new() -> Self {
            let base = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../tmp/hb-progress-file-tests");
            std::fs::create_dir_all(&base).unwrap();
            let base = base.canonicalize().unwrap();
            let id = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let p = base.join(format!("{}-{id}", std::process::id()));
            std::fs::create_dir(&p).unwrap();
            Self(p)
        }
    }
    impl Drop for Scratch {
        fn drop(&mut self) {
            let base = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../tmp/hb-progress-file-tests")
                .canonicalize()
                .unwrap();
            let target = self.0.canonicalize().unwrap();
            assert!(target.starts_with(&base) && target != base);
            std::fs::remove_dir_all(&target).unwrap();
        }
    }
    fn record(l: &hb::Lattice) -> ProgressRecord<'_> {
        ProgressRecord {
            schema: "metaclaw.hb-progress/1",
            sequence: 1,
            solve_index: 1,
            continuation_stage: 1,
            lattice: l,
            nonlinear_samples: 12,
            solve_wall_s: 0.,
            event: ProgressEvent::StageBegin,
            statistics: Default::default(),
            qualification_claim: false,
        }
    }
    #[test]
    fn fixed_extent_contains_exact_json_and_whitespace_without_append_growth() {
        let temp = Scratch::new();
        let path = temp.0.join("progress.jsonl");
        let mut sink = ProgressFile::create(&path).unwrap();
        assert_eq!(std::fs::metadata(&path).unwrap().len(), FILE_BYTES);
        let l = hb::Lattice::new(vec![1.], vec![1], 4).unwrap();
        let r = record(&l);
        sink.write_record(&r).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        let value: serde_json::Value = serde_json::from_str(text.trim_end()).unwrap();
        assert_eq!(value, serde_json::to_value(&r).unwrap());
        assert_eq!(text.len() as u64, FILE_BYTES);
        assert_eq!(sink.written, 1);
        drop(sink);
    }
    #[test]
    fn existing_file_and_oversized_record_refuse_without_fallback_or_growth() {
        let temp = Scratch::new();
        let path = temp.0.join("progress.jsonl");
        let mut sink = ProgressFile::create(&path).unwrap();
        assert!(ProgressFile::create(&path).is_err());
        let l = hb::Lattice::new(vec![1.], vec![1], 4).unwrap();
        let mut r = record(&l);
        r.event = ProgressEvent::StageEnd {
            success: false,
            failure: Some("x".repeat(RECORD_BYTES * 2)),
        };
        assert!(sink.write_record(&r).is_err());
        assert_eq!(sink.written, 0);
        assert!(std::fs::read(&path).unwrap().iter().all(|b| *b == b' '));
        drop(sink);
    }
    #[test]
    fn extent_change_record_cap_and_actual_read_only_io_refuse() {
        let temp = Scratch::new();
        let path = temp.0.join("progress.jsonl");
        let mut sink = ProgressFile::create(&path).unwrap();
        let l = hb::Lattice::new(vec![1.], vec![1], 4).unwrap();
        let r = record(&l);
        sink.written = hb::MAX_PROGRESS_RECORDS;
        assert!(sink.write_record(&r).is_err());
        drop(sink);
        let mut sink = ProgressFile {
            file: OpenOptions::new().read(true).open(&path).unwrap(),
            written: 0,
            offset: 0,
        };
        assert!(sink.write_record(&r).is_err());
        drop(sink);
        let mut sink = ProgressFile {
            file: OpenOptions::new()
                .read(true)
                .write(true)
                .open(&path)
                .unwrap(),
            written: 0,
            offset: 0,
        };
        sink.file.set_len(32).unwrap();
        assert!(sink.write_record(&r).is_err());
        assert_eq!(std::fs::metadata(&path).unwrap().len(), 32);
        drop(sink);
    }
    #[test]
    fn nonfinite_metric_cannot_serialize_as_null_progress() {
        let temp = Scratch::new();
        let path = temp.0.join("progress.jsonl");
        let mut sink = ProgressFile::create(&path).unwrap();
        let l = hb::Lattice::new(vec![1.], vec![1], 4).unwrap();
        let mut r = record(&l);
        r.event = ProgressEvent::NewtonBegin {
            iteration: 0,
            current_true_residual_norm: f64::NAN,
            target_residual_norm: 1e-11,
        };
        assert!(sink.write_record(&r).is_err());
        assert_eq!(sink.written, 0);
        drop(sink);
    }
}
