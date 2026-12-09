//! The change journal of a document: which top-level items (children of the root list) changed, were
//! inserted or removed, in order. Applying, reverting and replaying a change all write to it, so a model that
//! keeps derived data (a spatial index, a netlist) reads the entries since its last position after every
//! session step and updates only what they name.

use std::collections::BTreeMap;

use crate::doc::{Document, NodeId};

/// What happened to a top-level item. `index` is the item's index in the root at that moment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TopLevelEvent {
    /// The item was put into the root (a new item, a moved item, or a removal being undone).
    Inserted { node: NodeId, index: usize },
    /// The item was taken out of the root (its node and subtree stay valid for undo).
    Removed { node: NodeId, index: usize },
    /// Something inside the item, or its leading whitespace, changed; the item kept its identity.
    Changed { node: NodeId },
    /// The root's own atoms, leading whitespace or closing whitespace changed.
    Root,
}

/// One journal entry with its sequence number (sequence numbers increase by one per entry).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JournalEntry {
    pub seq: u64,
    pub event: TopLevelEvent,
}

/// The entries a reader asked for were dropped by `trim_journal`; the reader must rebuild from the tree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JournalTrimmed {
    pub first_kept: u64,
}

#[derive(Debug, Default)]
pub(crate) struct Journal {
    entries: Vec<JournalEntry>,
    /// Sequence number of `entries[0]`.
    first: u64,
    /// Entries from here on belong to the operation in progress; repeated `Changed` entries are merged only
    /// among them, because no reader can stand between two entries of one operation.
    barrier: u64,
}

impl Journal {
    pub(crate) fn push(&mut self, event: TopLevelEvent) {
        if let (Some(last), TopLevelEvent::Changed { .. }) = (self.entries.last(), event)
            && last.event == event
            && last.seq >= self.barrier
        {
            return;
        }
        let seq = self.first + self.entries.len() as u64;
        self.entries.push(JournalEntry { seq, event });
    }

    /// Start an operation (an edit, an apply or a revert).
    pub(crate) fn begin(&mut self) {
        self.barrier = self.end();
    }

    pub(crate) fn end(&self) -> u64 {
        self.first + self.entries.len() as u64
    }

    pub(crate) fn heap_bytes(&self) -> usize {
        self.entries.capacity() * std::mem::size_of::<JournalEntry>()
    }
}

/// The net effect of a run of journal entries on the set of top-level items.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NetChanges {
    /// Items in the root now that were not in it before the run.
    pub inserted: Vec<NodeId>,
    /// Items that were in the root before the run and are not now.
    pub removed: Vec<NodeId>,
    /// Items in the root before and after the run whose content or position may differ.
    pub changed: Vec<NodeId>,
    /// The root's own atoms or whitespace changed.
    pub root: bool,
}

impl NetChanges {
    /// Fold entries in order. An item inserted and removed again inside the run is left out; one removed
    /// and put back counts as changed (it may have moved).
    pub fn of(entries: &[JournalEntry]) -> NetChanges {
        // Per node: (was in the root before the run, is in it now, touched).
        let mut state: BTreeMap<NodeId, (bool, bool)> = BTreeMap::new();
        let mut order: Vec<NodeId> = Vec::new();
        let mut root = false;
        for e in entries {
            let (node, now) = match e.event {
                TopLevelEvent::Inserted { node, .. } => (node, Some(true)),
                TopLevelEvent::Removed { node, .. } => (node, Some(false)),
                TopLevelEvent::Changed { node } => (node, None),
                TopLevelEvent::Root => {
                    root = true;
                    continue;
                }
            };
            let entry = state.entry(node).or_insert_with(|| {
                order.push(node);
                // An item first seen being inserted was not there before; otherwise it was.
                let before = !matches!(now, Some(true));
                (before, before)
            });
            if let Some(present) = now {
                entry.1 = present;
            }
        }
        let mut net = NetChanges {
            root,
            ..NetChanges::default()
        };
        for node in order {
            match state[&node] {
                (false, true) => net.inserted.push(node),
                (true, false) => net.removed.push(node),
                (true, true) => net.changed.push(node),
                (false, false) => {}
            }
        }
        net
    }
}

impl Document {
    /// The sequence number the next journal entry will get; a reader stores it as its position.
    pub fn journal_end(&self) -> u64 {
        self.journal.end()
    }

    /// The entries from sequence number `seq` on.
    pub fn journal_since(&self, seq: u64) -> Result<&[JournalEntry], JournalTrimmed> {
        let j = &self.journal;
        if seq < j.first {
            return Err(JournalTrimmed {
                first_kept: j.first,
            });
        }
        let from = ((seq - j.first) as usize).min(j.entries.len());
        Ok(&j.entries[from..])
    }

    /// Drop the entries before `seq` (once every reader has passed it).
    pub fn trim_journal(&mut self, seq: u64) {
        let j = &mut self.journal;
        let k = (seq.saturating_sub(j.first) as usize).min(j.entries.len());
        j.entries.drain(..k);
        j.first += k as u64;
    }
}
