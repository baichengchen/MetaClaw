//! Undoable commands over a set of open documents, shared by the schematic and board crates, and the edit
//! session that runs them with an undo history.
//!
//! Contract of a command: `apply` either succeeds or leaves every document as it was; after `revert` every
//! document it names prints exactly as before `apply`; a later `apply` (redo) gives the same bytes and the same
//! node ids as the first one. Models keeping derived data follow the documents' change journals (see the
//! crate README, "Keeping derived data consistent").

use std::collections::BTreeMap;

use crate::doc::Document;
use crate::edit::Change;
use crate::error::EditError;

/// The open documents, by project-relative path (e.g. `board/usb.kicad_sch`).
#[derive(Debug, Default)]
pub struct Documents {
    docs: BTreeMap<String, Document>,
}

impl Documents {
    pub fn new() -> Self {
        Self::default()
    }

    /// Add or replace a document; returns the one it replaced.
    pub fn insert(&mut self, key: impl Into<String>, doc: Document) -> Option<Document> {
        self.docs.insert(key.into(), doc)
    }

    pub fn remove(&mut self, key: &str) -> Option<Document> {
        self.docs.remove(key)
    }

    pub fn get(&self, key: &str) -> Option<&Document> {
        self.docs.get(key)
    }

    pub fn get_mut(&mut self, key: &str) -> Option<&mut Document> {
        self.docs.get_mut(key)
    }

    /// The document or `EditError::UnknownDocument`.
    pub fn require(&self, key: &str) -> Result<&Document, EditError> {
        self.docs
            .get(key)
            .ok_or_else(|| EditError::UnknownDocument(key.to_string()))
    }

    pub fn require_mut(&mut self, key: &str) -> Result<&mut Document, EditError> {
        self.docs
            .get_mut(key)
            .ok_or_else(|| EditError::UnknownDocument(key.to_string()))
    }

    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.docs.keys().map(String::as_str)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &Document)> {
        self.docs.iter().map(|(k, d)| (k.as_str(), d))
    }

    pub fn len(&self) -> usize {
        self.docs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.docs.is_empty()
    }
}

/// One user-visible, undoable edit of one or more documents.
pub trait EditCommand: Send {
    /// Short text for the undo history, e.g. "Move R12".
    fn label(&self) -> &str;
    /// Keys of the documents the command changes.
    fn documents(&self) -> Vec<String>;
    /// Do the command (the first time) or redo it. On error nothing is changed.
    fn apply(&mut self, docs: &mut Documents) -> Result<(), EditError>;
    /// Undo it; every document it names prints exactly as before `apply`.
    fn revert(&mut self, docs: &mut Documents) -> Result<(), EditError>;
}

/// Gives a command's body access to the documents and records the changes it makes, so they can be
/// reverted and replayed. Edits must go through `edit` (or their `Change` through `record`); `doc_mut` is for
/// building detached nodes, which changes no text.
pub struct Recording<'a> {
    docs: &'a mut Documents,
    changes: Vec<(String, Change)>,
}

impl Recording<'_> {
    pub fn doc(&self, key: &str) -> Result<&Document, EditError> {
        self.docs.require(key)
    }

    pub fn doc_mut(&mut self, key: &str) -> Result<&mut Document, EditError> {
        self.docs.require_mut(key)
    }

    pub fn documents(&self) -> &Documents {
        self.docs
    }

    /// Make one edit on a document and record its change.
    pub fn edit<F>(&mut self, key: &str, f: F) -> Result<(), EditError>
    where
        F: FnOnce(&mut Document) -> Result<Change, EditError>,
    {
        let change = f(self.docs.require_mut(key)?)?;
        self.record(key, change)
    }

    /// Record a change made on document `key` through `doc_mut`. Refused (`WrongDocument`) when the change
    /// belongs to another document, or `NotApplied` when it is not applied: undo could not revert it.
    pub fn record(&mut self, key: &str, change: Change) -> Result<(), EditError> {
        if change.is_empty() {
            return Ok(());
        }
        if self.docs.require(key)?.id() != change.document() {
            return Err(EditError::WrongDocument);
        }
        if !change.is_applied() {
            return Err(EditError::NotApplied);
        }
        self.changes.push((key.to_string(), change));
        Ok(())
    }

    fn rollback(self) {
        let Recording { docs, changes } = self;
        for (key, mut change) in changes.into_iter().rev() {
            if let Some(doc) = docs.get_mut(&key) {
                let _ = doc.revert(&mut change);
            }
        }
    }
}

fn replay(
    docs: &mut Documents,
    changes: &mut [(String, Change)],
    forward: bool,
) -> Result<(), EditError> {
    let n = changes.len();
    let order: Vec<usize> = if forward {
        (0..n).collect()
    } else {
        (0..n).rev().collect()
    };
    for (done, &k) in order.iter().enumerate() {
        let (key, change) = &mut changes[k];
        let result = docs.require_mut(key).and_then(|doc| {
            if forward {
                doc.apply(change)
            } else {
                doc.revert(change)
            }
        });
        if let Err(e) = result {
            for &j in order[..done].iter().rev() {
                let (key, change) = &mut changes[j];
                if let Some(doc) = docs.get_mut(key) {
                    let _ = if forward {
                        doc.revert(change)
                    } else {
                        doc.apply(change)
                    };
                }
            }
            return Err(e);
        }
    }
    Ok(())
}

type Perform = Box<dyn FnOnce(&mut Recording<'_>) -> Result<(), EditError> + Send>;

/// A command made of tree edits. Its body runs on the first `apply` and records its changes; `revert` and
/// later `apply` calls replay those changes, so redo gives the same nodes and bytes. If the body fails, what
/// it recorded is reverted and the command cannot be applied again (build a new one).
pub struct TreeCommand {
    label: String,
    documents: Vec<String>,
    perform: Option<Perform>,
    changes: Vec<(String, Change)>,
    applied: bool,
}

impl TreeCommand {
    pub fn new<F>(label: impl Into<String>, documents: &[&str], perform: F) -> Self
    where
        F: FnOnce(&mut Recording<'_>) -> Result<(), EditError> + Send + 'static,
    {
        TreeCommand {
            label: label.into(),
            documents: documents.iter().map(|d| d.to_string()).collect(),
            perform: Some(Box::new(perform)),
            changes: Vec::new(),
            applied: false,
        }
    }

    /// A command over changes that were already made (e.g. by a model's own edit code); it starts applied,
    /// so put it in the history with `History::push_applied`.
    pub fn from_changes(label: impl Into<String>, changes: Vec<(String, Change)>) -> Self {
        let mut documents: Vec<String> = Vec::new();
        for (k, _) in &changes {
            if !documents.contains(k) {
                documents.push(k.clone());
            }
        }
        TreeCommand {
            label: label.into(),
            documents,
            perform: None,
            changes,
            applied: true,
        }
    }
}

impl EditCommand for TreeCommand {
    fn label(&self) -> &str {
        &self.label
    }

    fn documents(&self) -> Vec<String> {
        let mut out = self.documents.clone();
        for (k, _) in &self.changes {
            if !out.contains(k) {
                out.push(k.clone());
            }
        }
        out
    }

    fn apply(&mut self, docs: &mut Documents) -> Result<(), EditError> {
        if self.applied {
            return Err(EditError::AlreadyApplied);
        }
        if let Some(perform) = self.perform.take() {
            let mut rec = Recording {
                docs,
                changes: Vec::new(),
            };
            if let Err(e) = perform(&mut rec) {
                rec.rollback();
                return Err(e);
            }
            self.changes = rec.changes;
        } else {
            replay(docs, &mut self.changes, true)?;
        }
        self.applied = true;
        Ok(())
    }

    fn revert(&mut self, docs: &mut Documents) -> Result<(), EditError> {
        if !self.applied {
            return Err(EditError::NotApplied);
        }
        replay(docs, &mut self.changes, false)?;
        self.applied = false;
        Ok(())
    }
}

/// Several commands as one step: applied in order and reverted in reverse order. If one fails while
/// applying, those already applied are reverted before the error is returned.
pub struct Composite {
    label: String,
    parts: Vec<Box<dyn EditCommand>>,
}

impl Composite {
    pub fn new(label: impl Into<String>, parts: Vec<Box<dyn EditCommand>>) -> Self {
        Composite {
            label: label.into(),
            parts,
        }
    }

    pub fn parts(&self) -> &[Box<dyn EditCommand>] {
        &self.parts
    }
}

impl EditCommand for Composite {
    fn label(&self) -> &str {
        &self.label
    }

    fn documents(&self) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for p in &self.parts {
            for d in p.documents() {
                if !out.contains(&d) {
                    out.push(d);
                }
            }
        }
        out
    }

    fn apply(&mut self, docs: &mut Documents) -> Result<(), EditError> {
        for k in 0..self.parts.len() {
            if let Err(e) = self.parts[k].apply(docs) {
                for j in (0..k).rev() {
                    let _ = self.parts[j].revert(docs);
                }
                return Err(e);
            }
        }
        Ok(())
    }

    fn revert(&mut self, docs: &mut Documents) -> Result<(), EditError> {
        let n = self.parts.len();
        for k in (0..n).rev() {
            if let Err(e) = self.parts[k].revert(docs) {
                for j in k + 1..n {
                    let _ = self.parts[j].apply(docs);
                }
                return Err(e);
            }
        }
        Ok(())
    }
}

/// What a history step did: its label and the documents to refresh.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Step {
    pub label: String,
    pub documents: Vec<String>,
}

fn step_of(cmd: &dyn EditCommand) -> Step {
    Step {
        label: cmd.label().to_string(),
        documents: cmd.documents(),
    }
}

/// Undo and redo stacks with grouping (several commands undone as one step).
pub struct History {
    undo: Vec<Box<dyn EditCommand>>,
    redo: Vec<Box<dyn EditCommand>>,
    group: Option<(String, Vec<Box<dyn EditCommand>>)>,
    limit: usize,
}

impl Default for History {
    fn default() -> Self {
        History {
            undo: Vec::new(),
            redo: Vec::new(),
            group: None,
            limit: usize::MAX,
        }
    }
}

impl History {
    pub fn new() -> Self {
        Self::default()
    }

    /// Keep at most `limit` undo steps (the oldest are dropped).
    pub fn set_limit(&mut self, limit: usize) {
        self.limit = limit.max(1);
        self.trim();
    }

    fn trim(&mut self) {
        if self.undo.len() > self.limit {
            let extra = self.undo.len() - self.limit;
            self.undo.drain(..extra);
        }
    }

    fn push(&mut self, cmd: Box<dyn EditCommand>) {
        self.redo.clear();
        match &mut self.group {
            Some((_, parts)) => parts.push(cmd),
            None => {
                self.undo.push(cmd);
                self.trim();
            }
        }
    }

    /// Apply a command and record it (in the open group, if any). Clears the redo stack.
    pub fn execute(
        &mut self,
        docs: &mut Documents,
        mut cmd: Box<dyn EditCommand>,
    ) -> Result<Step, EditError> {
        cmd.apply(docs)?;
        let step = step_of(cmd.as_ref());
        self.push(cmd);
        Ok(step)
    }

    /// Record a command that is already applied (e.g. `TreeCommand::from_changes`).
    pub fn push_applied(&mut self, cmd: Box<dyn EditCommand>) -> Step {
        let step = step_of(cmd.as_ref());
        self.push(cmd);
        step
    }

    pub fn undo(&mut self, docs: &mut Documents) -> Result<Step, EditError> {
        if self.group.is_some() {
            return Err(EditError::History(
                "close the open group before undoing".into(),
            ));
        }
        let mut cmd = self
            .undo
            .pop()
            .ok_or_else(|| EditError::History("nothing to undo".into()))?;
        if let Err(e) = cmd.revert(docs) {
            self.undo.push(cmd);
            return Err(e);
        }
        let step = step_of(cmd.as_ref());
        self.redo.push(cmd);
        Ok(step)
    }

    pub fn redo(&mut self, docs: &mut Documents) -> Result<Step, EditError> {
        if self.group.is_some() {
            return Err(EditError::History(
                "close the open group before redoing".into(),
            ));
        }
        let mut cmd = self
            .redo
            .pop()
            .ok_or_else(|| EditError::History("nothing to redo".into()))?;
        if let Err(e) = cmd.apply(docs) {
            self.redo.push(cmd);
            return Err(e);
        }
        let step = step_of(cmd.as_ref());
        self.undo.push(cmd);
        Ok(step)
    }

    /// Start collecting commands into one step (a drag that issues many moves).
    pub fn begin_group(&mut self, label: impl Into<String>) -> Result<(), EditError> {
        if self.group.is_some() {
            return Err(EditError::History("a group is already open".into()));
        }
        self.group = Some((label.into(), Vec::new()));
        Ok(())
    }

    /// Close the open group into one undo step; `None` when it holds no command.
    pub fn end_group(&mut self) -> Result<Option<Step>, EditError> {
        let (label, parts) = self
            .group
            .take()
            .ok_or_else(|| EditError::History("no group is open".into()))?;
        if parts.is_empty() {
            return Ok(None);
        }
        let cmd: Box<dyn EditCommand> = Box::new(Composite::new(label, parts));
        let step = step_of(cmd.as_ref());
        self.undo.push(cmd);
        self.trim();
        Ok(Some(step))
    }

    /// Revert the commands of the open group and drop it. If one of them cannot be reverted, those already
    /// reverted are applied again and the group stays open, so the documents are as before the call.
    pub fn cancel_group(&mut self, docs: &mut Documents) -> Result<Vec<String>, EditError> {
        let (label, mut parts) = self
            .group
            .take()
            .ok_or_else(|| EditError::History("no group is open".into()))?;
        let mut touched = Vec::new();
        for k in (0..parts.len()).rev() {
            if let Err(e) = parts[k].revert(docs) {
                for part in parts[k + 1..].iter_mut() {
                    let _ = part.apply(docs);
                }
                self.group = Some((label, parts));
                return Err(e);
            }
            for d in parts[k].documents() {
                if !touched.contains(&d) {
                    touched.push(d);
                }
            }
        }
        Ok(touched)
    }

    pub fn can_undo(&self) -> bool {
        self.group.is_none() && !self.undo.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        self.group.is_none() && !self.redo.is_empty()
    }

    pub fn undo_label(&self) -> Option<&str> {
        self.undo.last().map(|c| c.label())
    }

    pub fn redo_label(&self) -> Option<&str> {
        self.redo.last().map(|c| c.label())
    }

    pub fn undo_len(&self) -> usize {
        self.undo.len()
    }

    pub fn redo_len(&self) -> usize {
        self.redo.len()
    }

    pub fn is_grouping(&self) -> bool {
        self.group.is_some()
    }

    pub fn clear(&mut self) {
        self.undo.clear();
        self.redo.clear();
        self.group = None;
    }
}

/// The edit session: the open documents and their shared history.
#[derive(Default)]
pub struct Session {
    docs: Documents,
    history: History,
}

impl Session {
    pub fn new() -> Self {
        Self::default()
    }

    /// Open a document under `key`. Refused when the key is open (close it first).
    pub fn open(&mut self, key: impl Into<String>, doc: Document) -> Result<(), EditError> {
        let key = key.into();
        if self.docs.get(&key).is_some() {
            return Err(EditError::Command(format!("{key:?} is already open")));
        }
        self.docs.insert(key, doc);
        Ok(())
    }

    /// Close a document. The history is cleared, since its steps may refer to the closed document.
    pub fn close(&mut self, key: &str) -> Option<Document> {
        let doc = self.docs.remove(key)?;
        self.history.clear();
        Some(doc)
    }

    pub fn documents(&self) -> &Documents {
        &self.docs
    }

    pub fn document(&self, key: &str) -> Option<&Document> {
        self.docs.get(key)
    }

    pub fn history(&self) -> &History {
        &self.history
    }

    pub fn execute(&mut self, cmd: Box<dyn EditCommand>) -> Result<Step, EditError> {
        self.history.execute(&mut self.docs, cmd)
    }

    /// Run tree edits as one undoable command.
    pub fn edit<F>(
        &mut self,
        label: &str,
        documents: &[&str],
        perform: F,
    ) -> Result<Step, EditError>
    where
        F: FnOnce(&mut Recording<'_>) -> Result<(), EditError> + Send + 'static,
    {
        self.execute(Box::new(TreeCommand::new(label, documents, perform)))
    }

    pub fn undo(&mut self) -> Result<Step, EditError> {
        self.history.undo(&mut self.docs)
    }

    pub fn redo(&mut self) -> Result<Step, EditError> {
        self.history.redo(&mut self.docs)
    }

    pub fn begin_group(&mut self, label: &str) -> Result<(), EditError> {
        self.history.begin_group(label)
    }

    pub fn end_group(&mut self) -> Result<Option<Step>, EditError> {
        self.history.end_group()
    }

    pub fn cancel_group(&mut self) -> Result<Vec<String>, EditError> {
        self.history.cancel_group(&mut self.docs)
    }

    pub fn is_dirty(&self, key: &str) -> bool {
        self.docs.get(key).is_some_and(Document::is_dirty)
    }

    /// Keys of the documents whose text differs from their saved state.
    pub fn dirty_documents(&self) -> Vec<String> {
        self.docs
            .iter()
            .filter(|(_, d)| d.is_dirty())
            .map(|(k, _)| k.to_string())
            .collect()
    }

    /// The bytes to write for a document (its original bytes when it was never changed).
    pub fn serialize(&self, key: &str) -> Result<Vec<u8>, EditError> {
        Ok(self.docs.require(key)?.serialize())
    }

    /// Record that the document's current bytes were written.
    pub fn mark_saved(&mut self, key: &str) -> Result<(), EditError> {
        self.docs.require_mut(key)?.mark_saved();
        Ok(())
    }
}
