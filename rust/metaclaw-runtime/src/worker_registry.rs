//! Explicit process-owner lifecycle for configured optional workers. This module
//! performs no spawn and never infers a cleanup fence from process absence.
use serde::Serialize;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    Unconfigured,
    Configured,
    Starting,
    Running,
    Closed,
    StartupFailed,
    CompletionUnknown,
    /// The failed process has exited. This is not a GPU completion fence.
    RetiredAfterFailure,
}
pub struct Owner<T> {
    phase: Phase,
    value: Option<T>,
}
impl<T> Owner<T> {
    pub fn new(configured: bool) -> Self {
        Self {
            phase: if configured {
                Phase::Configured
            } else {
                Phase::Unconfigured
            },
            value: None,
        }
    }
    pub fn phase(&self) -> Phase {
        self.phase
    }
    pub fn current(&self) -> Option<&T> {
        self.value.as_ref()
    }
    pub fn current_mut(&mut self) -> Option<&mut T> {
        self.value.as_mut()
    }
    pub fn begin(&mut self) -> Result<(), String> {
        if self.phase != Phase::Configured {
            return Err(
                "Worker is unconfigured, already started or requires explicit reconciliation"
                    .into(),
            );
        }
        self.phase = Phase::Starting;
        Ok(())
    }
    pub fn attach(&mut self, value: T) -> Result<(), String> {
        if self.phase != Phase::Starting || self.value.is_some() {
            return Err("Worker owner cannot be replaced".into());
        }
        self.value = Some(value);
        Ok(())
    }
    pub fn ready(&mut self) -> Result<(), String> {
        if self.phase != Phase::Starting || self.value.is_none() {
            return Err("No started worker identity".into());
        }
        self.phase = Phase::Running;
        Ok(())
    }
    pub fn startup_failed(&mut self, cleanup_verified: bool) {
        self.phase = if cleanup_verified {
            Phase::StartupFailed
        } else {
            Phase::CompletionUnknown
        };
    }
    pub fn closed(&mut self, verified: bool) {
        self.phase = if verified {
            Phase::Closed
        } else {
            Phase::CompletionUnknown
        };
    }
    pub fn poison(&mut self) {
        self.phase = Phase::CompletionUnknown;
    }
    pub fn retire_failed(&mut self) { self.phase=Phase::RetiredAfterFailure; }
    pub fn dispatchable(&self) -> bool {
        matches!(self.phase, Phase::Configured | Phase::Running)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reads_do_not_start_or_invent_owner() {
        let r = Owner::<u32>::new(false);
        assert_eq!(r.phase(), Phase::Unconfigured);
        assert!(r.current().is_none());
        assert!(!r.dispatchable());
    }
    #[test]
    fn exact_owner_survives_failure_and_no_retry() {
        let mut r = Owner::new(true);
        r.begin().unwrap();
        r.attach(42).unwrap();
        r.startup_failed(false);
        assert_eq!(r.phase(), Phase::CompletionUnknown);
        assert_eq!(r.current(), Some(&42));
        assert!(r.begin().is_err());
        assert!(!r.dispatchable());
    }
    #[test]
    fn verified_close_and_failed_start_are_distinct() {
        let mut r = Owner::<u32>::new(true);
        r.begin().unwrap();
        r.startup_failed(true);
        assert_eq!(r.phase(), Phase::StartupFailed);
        assert!(r.begin().is_err());
        let mut r = Owner::new(true);
        r.begin().unwrap();
        r.attach(1).unwrap();
        r.ready().unwrap();
        r.closed(true);
        assert_eq!(r.phase(), Phase::Closed);
        assert_eq!(r.current(), Some(&1));
    }
}
