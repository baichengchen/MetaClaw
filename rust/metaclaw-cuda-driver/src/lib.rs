//! Shared CUDA driver and completion ownership. No HARP dependency.
use metaclaw_contracts::ApiError;
use std::sync::atomic::{AtomicUsize, Ordering};

pub mod driver;

#[doc(hidden)]
pub static QUARANTINED: AtomicUsize = AtomicUsize::new(0);

/// A successful wait means every operation using the associated resources ended.
/// Implementations must include every stream/async copy that uses those resources.
pub trait CompletionFence {
    fn wait(&mut self) -> Result<(), ApiError>;
}

/// Owns resources while work is pending. No resource access or release API exists.
/// Explicit `finish` is preferred. Drop waits; on a failed fence it intentionally
/// quarantines (leaks) resources and fence together instead of freeing live memory.
///
/// Rust also prevents mutation through a borrowed workspace while the token lives:
/// ```compile_fail
/// use metaclaw_cuda_driver::{CompletionFence, InFlight};
/// use metaclaw_contracts::ApiError;
/// struct Fence;
/// impl CompletionFence for Fence { fn wait(&mut self)->Result<(),ApiError>{Ok(())} }
/// let mut workspace=vec![0u8;4];
/// let pending=InFlight::new(&mut workspace,Fence);
/// workspace[0]=3; // Cannot mutate a workspace borrowed by pending work.
/// let _=pending.finish();
/// ```
pub struct InFlight<R, F: CompletionFence> {
    resources: Option<R>,
    fence: Option<F>,
}

impl<R, F: CompletionFence> InFlight<R, F> {
    /// The caller transfers the complete allocation/stream/context ownership set.
    pub fn new(resources: R, fence: F) -> Self {
        Self {
            resources: Some(resources),
            fence: Some(fence),
        }
    }

    /// Failure returns the still-owning pending token for inspection or retry.
    #[allow(clippy::result_large_err)]
    pub fn finish(mut self) -> Result<Completed<R>, CompletionFailure<R, F>> {
        if let Err(error) = self.fence.as_mut().expect("live fence").wait() {
            return Err(CompletionFailure {
                error,
                pending: self,
            });
        }
        let resources = self.resources.take().expect("live resources");
        Ok(Completed { resources })
    }
}

pub struct CompletionFailure<R, F: CompletionFence> {
    pub error: ApiError,
    pub pending: InFlight<R, F>,
}
pub struct Completed<R> {
    resources: R,
}
impl<R> Completed<R> {
    pub fn resources(&self) -> &R {
        &self.resources
    }
    pub fn into_resources(self) -> R {
        self.resources
    }
}

impl<R, F: CompletionFence> Drop for InFlight<R, F> {
    fn drop(&mut self) {
        if self.resources.is_none() {
            return;
        }
        if let Some(fence) = self.fence.as_mut()
            && fence.wait().is_err()
        {
            if let Some(resources) = self.resources.take() {
                std::mem::forget(resources);
            }
            if let Some(fence) = self.fence.take() {
                std::mem::forget(fence);
            }
            QUARANTINED.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Process lifetime quarantine count, not bytes or evidence of a successful close.
pub fn quarantined_operation_count() -> usize {
    QUARANTINED.load(Ordering::Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use metaclaw_contracts::ErrorCode;
    use std::{cell::Cell, rc::Rc};
    struct Resource(Rc<Cell<bool>>, Rc<Cell<bool>>);
    impl Drop for Resource {
        fn drop(&mut self) {
            assert!(self.0.get());
            self.1.set(true);
        }
    }
    struct Fence(Rc<Cell<bool>>, bool);
    impl CompletionFence for Fence {
        fn wait(&mut self) -> Result<(), ApiError> {
            if self.1 {
                return Err(ApiError::new(
                    ErrorCode::NativeFailure,
                    "injected fence failure",
                ));
            }
            self.0.set(true);
            Ok(())
        }
    }
    #[test]
    fn resources_are_retained_until_finish() {
        let done = Rc::new(Cell::new(false));
        let freed = Rc::new(Cell::new(false));
        let pending = InFlight::new(
            Resource(done.clone(), freed.clone()),
            Fence(done.clone(), false),
        );
        assert!(!freed.get());
        assert!(!done.get());
        let completed = pending.finish().ok().unwrap();
        assert!(done.get());
        assert!(!freed.get());
        drop(completed);
        assert!(freed.get());
    }
    #[test]
    fn drop_drains_before_release() {
        let done = Rc::new(Cell::new(false));
        let freed = Rc::new(Cell::new(false));
        drop(InFlight::new(
            Resource(done.clone(), freed.clone()),
            Fence(done.clone(), false),
        ));
        assert!(done.get());
        assert!(freed.get());
    }
    #[test]
    fn failed_fence_preserves_pending_until_retry() {
        let done = Rc::new(Cell::new(false));
        let freed = Rc::new(Cell::new(false));
        let pending = InFlight::new(Resource(done.clone(), freed.clone()), Fence(done, false));
        let mut pending = pending;
        pending.fence.as_mut().unwrap().1 = true;
        let mut failure = pending.finish().err().unwrap();
        assert!(!freed.get());
        failure.pending.fence.as_mut().unwrap().1 = false;
        drop(failure.pending.finish().ok().unwrap());
        assert!(freed.get());
    }
    #[test]
    fn failed_drop_quarantines_instead_of_freeing() {
        let before = quarantined_operation_count();
        let done = Rc::new(Cell::new(false));
        let freed = Rc::new(Cell::new(false));
        drop(InFlight::new(
            Resource(done.clone(), freed.clone()),
            Fence(done, true),
        ));
        assert!(!freed.get());
        assert!(quarantined_operation_count() > before);
    }
}

pub mod canonical;

pub mod temporal;

pub mod fixed_image;

pub mod resident;

pub mod resident_observation;

pub mod resident_window_admission;

#[cfg(feature = "resident-persistent")]
pub mod resident_persistent;
