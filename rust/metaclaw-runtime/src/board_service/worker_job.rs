//! Ownership of everything the Python board worker starts.
//!
//! The worker runs `kicad-cli` (DRC, zone refill, silkscreen export), some of
//! it on background threads while no request is in flight. On a normal close
//! the worker ends those children itself. If the host has to kill the worker
//! (no exit within its close bound, a request past its deadline), the children
//! would outlive it. Each worker generation is therefore placed in its own
//! private kill-on-close Job Object, the same owner the claude-code provider
//! uses for its steps: after the worker's own close the Job is terminated and
//! confirmed empty, and closing the last handle (also when the runtime itself
//! dies) ends whatever is still in it.
//!
//! The worker is assigned right after it is spawned, before it has answered
//! its greeting. Anything it started before the assignment (nothing, in
//! practice: the interpreter is still loading) would not be in the Job.
#[cfg(windows)]
use super::assistant::claude_code::job::Job;

/// The Job of one worker generation. On other systems it owns nothing: the
/// shared worker spawn does not create a process group there.
pub(super) struct WorkerJob {
    #[cfg(windows)]
    job: Job,
}

/// After the worker itself is gone, its descendants get this long to end
/// once the Job is terminated.
#[cfg(windows)]
const DRAIN_SECONDS: f64 = 5.;

impl WorkerJob {
    /// Places the running worker `pid` in a new private Job.
    #[cfg(windows)]
    pub(super) fn adopt(pid: u32) -> Result<Self, String> {
        let job = Job::new()?;
        job.adopt_running(pid)?;
        Ok(Self { job })
    }
    #[cfg(not(windows))]
    pub(super) fn adopt(_pid: u32) -> Result<Self, String> {
        Ok(Self {})
    }

    /// Ends every process still in the Job and confirms none is left.
    #[cfg(windows)]
    pub(super) fn end(self) -> Result<(), String> {
        self.job.terminate()?;
        self.job.drained(DRAIN_SECONDS)
    }
    #[cfg(not(windows))]
    pub(super) fn end(self) -> Result<(), String> {
        Ok(())
    }

    /// Processes currently in the Job (the worker and its descendants).
    #[cfg(all(test, windows))]
    pub(super) fn active(&self) -> u32 {
        self.job.active().unwrap_or(u32::MAX)
    }
}
