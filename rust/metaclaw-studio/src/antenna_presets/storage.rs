//! Bounded, ordered writes of complete preset sessions. A queued write is not a
//! durable save. The browser adapter completes it only after IndexedDB commits.
use crate::model::Result;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Write {
    pub expected: Option<String>,
    pub serialized: String,
}

#[derive(Default, Debug)]
pub struct State {
    pub loaded: bool,
    durable: Option<String>,
    pending: Option<String>,
    active: Option<Write>,
    pub error: Option<String>,
}
impl State {
    pub fn loaded(durable: Option<String>) -> Self {
        Self {
            loaded: true,
            durable,
            ..Self::default()
        }
    }
    pub fn enqueue(&mut self, serialized: String) -> Result<()> {
        if !self.loaded {
            return Err("Named preset storage is still opening".into());
        }
        if let Some(error) = &self.error {
            return Err(error.clone());
        }
        if serialized.len() > super::MAX_SESSION {
            return Err("Named preset session exceeds its 4 MiB storage bound; complete data remains in this tab".into());
        }
        let current = self
            .active
            .as_ref()
            .map(|w| &w.serialized)
            .or(self.durable.as_ref());
        self.pending = if current == Some(&serialized) {
            None
        } else {
            Some(serialized)
        };
        Ok(())
    }
    pub fn begin(&mut self) -> Option<Write> {
        if !self.loaded || self.error.is_some() || self.active.is_some() {
            return None;
        }
        let write = Write {
            expected: self.durable.clone(),
            serialized: self.pending.take()?,
        };
        self.active = Some(write.clone());
        Some(write)
    }
    pub fn complete(&mut self, result: Result<()>) {
        match result {
            Ok(()) => {
                if let Some(write) = self.active.take() {
                    self.durable = Some(write.serialized);
                }
            }
            Err(error) => {
                self.error = Some(error);
            }
        }
    }
    pub fn dirty(&self) -> bool {
        self.active.is_some() || self.pending.is_some()
    }
    pub fn settled(&self) -> Result<bool> {
        if let Some(error) = &self.error {
            return Err(error.clone());
        }
        Ok(self.loaded && !self.dirty())
    }
}

/// A surviving legacy value may be a concurrent old tab. Never choose one
/// differing copy silently or remove it merely because IndexedDB exists.
pub fn migration(durable: Option<&str>, legacy: Option<&str>) -> Result<Option<String>> {
    match (durable, legacy) {
        (Some(a), Some(b)) if a != b => Err("Named preset copies differ between IndexedDB and legacy storage. Both are retained; close older tabs and export their work before resolving the conflict".into()),
        (Some(a), _) | (None, Some(a)) => Ok(Some(a.into())),
        (None, None) => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn older_completion_cannot_replace_latest_candidate_or_return_to_original() {
        let mut s = State::loaded(Some("C12 full E/H".into()));
        s.enqueue("C18 full E/H".into()).unwrap();
        let first = s.begin().unwrap();
        s.enqueue("C12 full E/H".into()).unwrap();
        s.complete(Ok(()));
        assert!(!s.settled().unwrap());
        let second = s.begin().unwrap();
        assert_eq!(second.expected, Some(first.serialized));
        assert_eq!(second.serialized, "C12 full E/H");
        s.complete(Ok(()));
        assert!(s.settled().unwrap());
        assert_eq!(s.durable.as_deref(), Some("C12 full E/H"));
    }
    #[test]
    fn quota_and_conflict_keep_complete_pending_data_and_original_durable_copy() {
        for error in [
            "QuotaExceededError: transaction aborted",
            "Another tab changed the saved workspace",
        ] {
            let full = format!("native/run/candidate/RF/E/H:{}", "x".repeat(1_000_000));
            let mut s = State::loaded(Some("original complete session".into()));
            s.enqueue(full.clone()).unwrap();
            s.begin().unwrap();
            s.enqueue(format!("{full}:later draft")).unwrap();
            s.complete(Err(error.into()));
            assert_eq!(s.durable.as_deref(), Some("original complete session"));
            assert_eq!(s.active.as_ref().unwrap().serialized, full);
            assert!(s.pending.as_ref().unwrap().ends_with(":later draft"));
            assert_eq!(s.settled(), Err(error.into()));
            assert!(s.begin().is_none());
            assert!(s.enqueue("cannot overwrite".into()).is_err());
        }
    }
    #[test]
    fn pending_snapshots_coalesce_but_active_write_must_commit() {
        let mut s = State::loaded(None);
        s.enqueue("one".into()).unwrap();
        s.begin().unwrap();
        s.enqueue("two".into()).unwrap();
        s.enqueue("three".into()).unwrap();
        assert!(!s.settled().unwrap());
        assert!(s.begin().is_none());
        s.complete(Ok(()));
        assert_eq!(s.begin().unwrap().serialized, "three");
    }
    #[test]
    fn initialization_bounds_and_conflicting_migration_fail_closed() {
        assert!(State::default().enqueue("early".into()).is_err());
        let mut s = State::loaded(None);
        assert!(
            s.enqueue("x".repeat(super::super::MAX_SESSION + 1))
                .is_err()
        );
        assert!(!s.dirty());
        assert_eq!(
            migration(None, Some("complete legacy")).unwrap(),
            Some("complete legacy".into())
        );
        assert_eq!(
            migration(Some("same"), Some("same")).unwrap(),
            Some("same".into())
        );
        assert!(migration(Some("newer"), Some("old tab edit")).is_err());
    }
}
